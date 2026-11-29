"""KV cache size for llama-server, from the GGUF header and ggml block sizes.

The growing cache is only the K and V tensors. Weights and the fixed recurrent state
are not in this number.

    k_elements = n_kv_layers * n_kv_heads * key_length
    v_elements = n_kv_layers * n_kv_heads * value_length
    bytes = n_ctx * n_parallel * (k_elements * k_type_size / k_block
                                + v_elements * v_type_size / v_block)

n_kv_layers follows llama.cpp. A hybrid trunk marks layer i recurrent when
i < n_layer and (i + 1) % full_attention_interval != 0. n_layer is
block_count - nextn_predict_layers. MTP / nextn layers are dense and do store KV.
An explicit attention.recurrent_layers array wins over the interval. With neither,
every block stores KV. qwen35, qwen35moe, qwen3next, and qwen4exp default the
interval to 4 when the file omits both, matching those loaders.

Type sizes are ggml's type_size and blck_size (ggml-common.h static_asserts):
f32 4/1, f16 2/1, bf16 2/1, q8_0 34/32, q5_1 24/32, q5_0 22/32,
q4_1 20/32, q4_0 18/32, iq4_nl 18/32. llama-server accepts only these for KV.
"""
import json
import os
import struct
from pathlib import Path

# Order matches llama.cpp common/arg.cpp kv_cache_types.
KV_TYPES = {
    "f32": (4, 1),
    "f16": (2, 1),
    "bf16": (2, 1),
    "q8_0": (34, 32),
    "q4_0": (18, 32),
    "q4_1": (20, 32),
    "iq4_nl": (18, 32),
    "q5_0": (22, 32),
    "q5_1": (24, 32),
}
KV_TYPE_ORDER = list(KV_TYPES)
CTX_MIN = 256
CTX_MAX = 1_048_576
# Above the model's layer count means every layer is on the GPU. 0 keeps them on the CPU.
NGL_MIN = 0
NGL_MAX = 999
GPU_LAYER_FLAGS = ("-ngl", "--gpu-layers", "--n-gpu-layers")
CARD_MIB = 16303
# Warmup buffers are not in the weight-plus-KV sum. A load that still showed a
# few hundred MiB free has failed when only about 76 MiB more KV was added.
# A remainder under this cushion is treated as tight, not as a comfortable fit.
HEADROOM_MIB = 800
# Loaders that default full_attention_interval to 4 when the GGUF omits it.
HYBRID_DEFAULT_INTERVAL = {"qwen35", "qwen35moe", "qwen3next", "qwen4exp"}

_GGUF_MAGIC = b"GGUF"
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
_FIXED = {_U8: 1, _I8: 1, _U16: 2, _I16: 2, _U32: 4, _I32: 4, _F32: 4, _BOOL: 1, _U64: 8, _I64: 8, _F64: 8}
_INT_TYPES = {_U8, _I8, _U16, _I16, _U32, _I32, _U64, _I64, _BOOL}
_WANTED = {
    "block_count",
    "context_length",
    "attention.head_count_kv",
    "attention.key_length",
    "attention.value_length",
    "attention.recurrent_layers",
    "full_attention_interval",
    "nextn_predict_layers",
}
_shape_cache: dict[tuple, dict] = {}


class SettingsError(ValueError):
    """A settings write the catalog must not accept."""


def bytes_per_value(type_name: str) -> tuple[int, int]:
    """(type_size, block_size) for one KV dtype. block_size values share type_size bytes."""
    try:
        return KV_TYPES[type_name]
    except KeyError:
        raise SettingsError(f"ชนิด KV ต้องเป็นหนึ่งใน {', '.join(KV_TYPE_ORDER)}") from None


def kv_layer_count(block_count: int, nextn: int, interval: int | None,
                   recurrent: list | None, architecture: str) -> tuple[int, int | None]:
    """How many blocks store a growing KV cache, and the interval that was used."""
    if recurrent is not None:
        if len(recurrent) != block_count:
            raise SettingsError("attention.recurrent_layers ยาวไม่เท่ากับ block_count")
        return sum(1 for flag in recurrent if not flag), interval
    used = interval
    if used is None and architecture in HYBRID_DEFAULT_INTERVAL:
        used = 4
    if used is None:
        return block_count, None
    if used <= 0:
        raise SettingsError("full_attention_interval ต้องมากกว่า 0")
    trunk = block_count - nextn
    if trunk < 0:
        raise SettingsError("nextn_predict_layers มากกว่า block_count")
    full = sum(1 for i in range(trunk) if (i + 1) % used == 0)
    return full + nextn, used


def kv_bytes(k_elements: int, v_elements: int, n_ctx: int, n_parallel: int,
             k_type: str, v_type: str) -> int:
    """Bytes of K and V for the whole window. Raises if a length is not a whole number of blocks."""
    if n_ctx < 1 or n_parallel < 1:
        raise SettingsError("บริบทและจำนวนสล็อตต้องมากกว่า 0")
    ks, kb = bytes_per_value(k_type)
    vs, vb = bytes_per_value(v_type)
    if k_elements % kb or v_elements % vb:
        raise SettingsError("ความยาว KV หารด้วยขนาดบล็อกของชนิดที่เลือกไม่ลงตัว")
    per_token = (k_elements * ks) // kb + (v_elements * vs) // vb
    return n_ctx * n_parallel * per_token


def kv_mib(nbytes: int) -> float:
    """MiB as a whole number when the division is exact, otherwise one decimal."""
    whole, rem = divmod(nbytes, 1024 * 1024)
    if rem == 0:
        return float(whole)
    return round(nbytes / (1024 * 1024), 1)


def flag_value(argv: list[str], flag: str) -> str | None:
    try:
        index = argv.index(flag)
    except ValueError:
        return None
    if index + 1 >= len(argv):
        return None
    return argv[index + 1]


def set_flag(argv: list[str], flag: str, value: str) -> None:
    """Replace the value of a flag that is already in argv. Does not add flags."""
    try:
        index = argv.index(flag)
    except ValueError:
        raise SettingsError(f"คำสั่งเปิดไม่มี {flag} จึงไม่เพิ่มธงใหม่") from None
    if index + 1 >= len(argv):
        raise SettingsError(f"{flag} ไม่มีค่าตามหลัง")
    argv[index + 1] = value


def model_path(argv: list[str]) -> str | None:
    return flag_value(argv, "-m") or flag_value(argv, "--model")


def _path_mib(path: str | None) -> float | None:
    if not path:
        return None
    try:
        size = os.path.getsize(path)
    except OSError:
        return None
    return size / (1024 * 1024)


def gpu_layer_flag(argv: list[str]) -> str | None:
    """The GPU-layer flag already present, if any. Settings never add one."""
    for flag in GPU_LAYER_FLAGS:
        if flag_value(argv, flag) is not None:
            return flag
    return None


def gpu_layers(argv: list[str]) -> int | None:
    """How many layers -ngl asks to put on the GPU. None when the flag is absent."""
    flag = gpu_layer_flag(argv)
    if flag is None:
        return None
    raw = flag_value(argv, flag)
    if raw and raw.isdigit():
        return int(raw)
    return None


def parse_ngl(value) -> int:
    """Layers requested on the GPU. A number above the model still means full offload."""
    number = _as_int(value, "เลเยอร์จีพียู")
    if number < NGL_MIN or number > NGL_MAX:
        raise SettingsError(f"เลเยอร์จีพียูต้องอยู่ระหว่าง {NGL_MIN} กับ {NGL_MAX}")
    return number


def experts_on_cpu(argv: list[str]) -> bool:
    """True when --n-cpu-moe keeps expert tensors in RAM. The GGUF size is not VRAM then."""
    raw = flag_value(argv, "--n-cpu-moe")
    return bool(raw and raw.isdigit() and int(raw) > 0)


def trunk_layers(shape: dict | None) -> int | None:
    """Layers -ngl scales. The nextn block is not part of that count."""
    if not shape:
        return None
    block = shape.get("block_count")
    nextn = shape.get("nextn") or 0
    if isinstance(block, bool) or not isinstance(block, int):
        return None
    if isinstance(nextn, bool) or not isinstance(nextn, int) or block <= nextn:
        return None
    return block - nextn


def fit_inputs(argv: list[str], shape: dict | None) -> dict:
    """Numbers the settings page needs to recompute a card fit as the fields change.

    file_mib is the GGUF on -m. mmproj_mib is added whole, not scaled by -ngl.
    experts_on_cpu means the file size must not be treated as card memory.
    """
    path = model_path(argv)
    mmproj = flag_value(argv, "--mmproj")
    mmproj_mib = None
    if mmproj and "--no-mmproj" not in argv:
        mmproj_mib = _path_mib(mmproj)
    return {
        "file_mib": _path_mib(path) if path else None,
        "mmproj_mib": mmproj_mib,
        "n_layer": trunk_layers(shape),
        "ngl": gpu_layers(argv),
        "experts_on_cpu": experts_on_cpu(argv),
        "headroom_mib": HEADROOM_MIB,
    }


def card_fit(file_mib: float | None, n_layer: int | None, ngl: int | None, kv_mib: float | None, *,
             mmproj_mib: float | None = 0, experts_on_cpu: bool = False,
             card_mib: int = CARD_MIB, headroom_mib: int = HEADROOM_MIB) -> dict:
    """Weights on the GPU plus KV, compared with the card.

    Dense estimate: file_mib * min(ngl, n_layer) / n_layer + mmproj + kv.
    kind is ok, tight, overflow, or unknown. tight means the remainder is inside
    the warmup cushion, so the process can still OOM while opening.
    """
    if experts_on_cpu:
        if kv_mib is not None and kv_mib > card_mib:
            return {"kind": "overflow", "free_mib": card_mib - kv_mib, "kv_mib": kv_mib,
                    "weight_mib": None, "total_mib": None, "card_mib": card_mib}
        return {"kind": "unknown", "free_mib": None, "kv_mib": kv_mib,
                "weight_mib": None, "total_mib": None, "card_mib": card_mib}
    if file_mib is None or not n_layer or ngl is None or kv_mib is None:
        return {"kind": "unknown", "free_mib": None, "kv_mib": kv_mib,
                "weight_mib": None, "total_mib": None, "card_mib": card_mib}
    on = min(ngl, n_layer)
    weight = file_mib * on / n_layer + (mmproj_mib or 0)
    total = weight + kv_mib
    free = card_mib - total
    if free < 0:
        kind = "overflow"
    elif free < headroom_mib:
        kind = "tight"
    else:
        kind = "ok"
    return {
        "kind": kind,
        "weight_mib": weight,
        "kv_mib": kv_mib,
        "total_mib": total,
        "free_mib": free,
        "layers_on_gpu": on,
        "n_layer": n_layer,
        "card_mib": card_mib,
    }


def parallel_of(argv: list[str]) -> int | None:
    raw = flag_value(argv, "--parallel")
    if raw is None:
        raw = flag_value(argv, "-np")
    if raw is None:
        return 1
    if raw.isdigit():
        return int(raw)
    return None


def _as_int(value, label: str) -> int:
    if isinstance(value, bool):
        raise SettingsError(f"{label} ต้องเป็นจำนวนเต็ม")
    if isinstance(value, int):
        return value
    if isinstance(value, str) and value.strip().lstrip("-").isdigit():
        return int(value.strip())
    raise SettingsError(f"{label} ต้องเป็นจำนวนเต็ม")


def parse_rank(value):
    """A positive rank, or None when the model is not a text substitute."""
    if value is None or value == "":
        return None
    number = _as_int(value, "อันดับ")
    if number < 1:
        raise SettingsError("อันดับต้องเป็นจำนวนเต็มบวก หรือเว้นว่างเมื่อไม่ใช้แทนรุ่นอื่น")
    return number


def parse_context(value) -> int:
    number = _as_int(value, "บริบท")
    if number < CTX_MIN or number > CTX_MAX:
        raise SettingsError(f"บริบทต้องอยู่ระหว่าง {CTX_MIN} กับ {CTX_MAX}")
    return number


class _Reader:
    """Sequential GGUF reader. Skips values it does not need and stops before tensor data."""

    def __init__(self, path: str):
        self.f = open(path, "rb", buffering=0)
        self.size = os.fstat(self.f.fileno()).st_size
        self.abs = 0
        self.buf = b""
        self.pos = 0

    def close(self):
        self.f.close()

    def _fill(self, n: int):
        avail = len(self.buf) - self.pos
        if avail >= n:
            return
        if self.pos:
            self.buf = self.buf[self.pos:]
            self.pos = 0
        missing = n - len(self.buf)
        while missing > 0:
            chunk = self.f.read(max(missing, 1 << 20))
            if not chunk:
                raise SettingsError("หัวไฟล์ GGUF สั้นกว่าที่โครงสร้างบอก")
            self.buf += chunk
            missing -= len(chunk)

    def take(self, n: int) -> bytes:
        if self.abs + n > self.size:
            raise SettingsError("หัวไฟล์ GGUF สั้นกว่าที่โครงสร้างบอก")
        self._fill(n)
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        self.abs += n
        return out

    def skip(self, n: int):
        if n < 0 or self.abs + n > self.size:
            raise SettingsError("หัวไฟล์ GGUF ข้ามค่าไม่ได้")
        avail = len(self.buf) - self.pos
        if n <= avail:
            self.pos += n
            self.abs += n
            return
        self.buf = b""
        self.pos = 0
        self.abs += n
        self.f.seek(self.abs)

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def _string(self, keep: bool) -> str | None:
        length = self.u64()
        if length > self.size:
            raise SettingsError("สตริงในหัว GGUF ยาวผิดปกติ")
        if not keep:
            self.skip(length)
            return None
        return self.take(length).decode("utf-8", "replace")

    def _scalar(self, kind: int, keep: bool):
        size = _FIXED[kind]
        raw = self.take(size)
        if not keep:
            return None
        if kind == _BOOL:
            return raw[0] != 0
        if kind in (_U8, _U16, _U32, _U64):
            return int.from_bytes(raw, "little", signed=False)
        if kind in (_I8, _I16, _I32, _I64):
            return int.from_bytes(raw, "little", signed=True)
        if kind == _F32:
            return struct.unpack("<f", raw)[0]
        return struct.unpack("<d", raw)[0]

    def value(self, kind: int, keep: bool):
        if kind in _FIXED:
            return self._scalar(kind, keep)
        if kind == _STR:
            return self._string(keep)
        if kind != _ARR:
            raise SettingsError(f"ชนิดข้อมูล GGUF ที่ไม่รู้จัก: {kind}")
        elem = self.u32()
        count = self.u64()
        if count > self.size:
            raise SettingsError("อาเรย์ในหัว GGUF ยาวผิดปกติ")
        if elem in _FIXED and not keep:
            self.skip(count * _FIXED[elem])
            return None
        if elem == _STR and not keep:
            for _ in range(count):
                self._string(False)
            return None
        items = [self.value(elem, True) for _ in range(count)]
        return items if keep else None


def _wanted(key: str, arch: str | None) -> bool:
    if key == "general.architecture":
        return True
    if not arch or not key.startswith(arch + "."):
        return False
    return key[len(arch) + 1:] in _WANTED


def _ready(found: dict, arch: str | None) -> bool:
    if not arch:
        return False
    prefix = arch + "."
    return all(prefix + name in found for name in (
        "block_count", "context_length", "attention.head_count_kv",
        "attention.key_length", "attention.value_length"))


def read_gguf_keys(path: str) -> dict:
    """Architecture fields from the header. Stops at the tokenizer once those fields are in hand."""
    reader = _Reader(path)
    try:
        if reader.take(4) != _GGUF_MAGIC:
            raise SettingsError("ไฟล์นี้ไม่ใช่ GGUF")
        version = reader.u32()
        if version < 2:
            raise SettingsError(f"GGUF รุ่น {version} ยังไม่อ่าน")
        reader.u64()  # tensor count, after the metadata
        pairs = reader.u64()
        found: dict = {}
        arch = None
        for _ in range(pairs):
            key = reader._string(True)
            kind = reader.u32()
            keep = _wanted(key, arch)
            value = reader.value(kind, keep)
            if keep:
                found[key] = value
                if key == "general.architecture" and isinstance(value, str):
                    arch = value
            if key.startswith("tokenizer.") and _ready(found, arch):
                break
        if not _ready(found, arch):
            raise SettingsError("หัว GGUF ไม่มีจำนวนชั้น บริบทที่ฝึก หรือขนาด attention")
        found["general.architecture"] = arch
        return found
    finally:
        reader.close()


def _int_field(found: dict, key: str, default: int | None = None) -> int | None:
    if key not in found:
        return default
    value = found[key]
    if isinstance(value, bool) or not isinstance(value, int):
        raise SettingsError(f"{key} ไม่ใช่จำนวนเต็ม")
    return value


def _kv_mask(block_count: int, nextn: int, interval: int | None,
             recurrent, architecture: str) -> tuple[int, int | None, list[bool], str]:
    """True where that block stores a growing cache.

    A recurrent_layers array of length block_count is used as written. An array that
    covers only the trunk (block_count - nextn) leaves the MTP layers as dense KV,
    which is how llama.cpp saves them. Any other length is ignored in favour of the
    interval rule.
    """
    flags = None
    if isinstance(recurrent, list):
        flags = [bool(item) for item in recurrent]
        if len(flags) == block_count - nextn and nextn > 0:
            flags = flags + [False] * nextn
        elif len(flags) != block_count:
            flags = None
    elif isinstance(recurrent, (bool, int)):
        flags = [bool(recurrent)] * block_count
    if flags is not None:
        layers = sum(1 for flag in flags if not flag)
        return layers, interval, [not flag for flag in flags], "array"
    layers, used = kv_layer_count(block_count, nextn, interval, None, architecture)
    if used is None:
        return layers, None, [True] * block_count, "all"
    trunk = block_count - nextn
    mask = [not (i < trunk and (i + 1) % used != 0) for i in range(block_count)]
    return layers, used, mask, "interval"


def shape_from_keys(found: dict) -> dict:
    arch = found["general.architecture"]
    block_count = _int_field(found, f"{arch}.block_count")
    train = _int_field(found, f"{arch}.context_length")
    key_length = _int_field(found, f"{arch}.attention.key_length")
    value_length = _int_field(found, f"{arch}.attention.value_length")
    nextn = _int_field(found, f"{arch}.nextn_predict_layers", 0) or 0
    interval = _int_field(found, f"{arch}.full_attention_interval", None)
    if None in (block_count, train, key_length, value_length):
        raise SettingsError("หัว GGUF ไม่ครบสำหรับคำนวณ KV")
    raw_heads = found[f"{arch}.attention.head_count_kv"]
    layers, used, mask, rule = _kv_mask(
        block_count, nextn, interval, found.get(f"{arch}.attention.recurrent_layers"), arch)
    if isinstance(raw_heads, list):
        if not all(isinstance(item, int) and not isinstance(item, bool) for item in raw_heads):
            raise SettingsError("attention.head_count_kv ต้องเป็นจำนวนเต็ม")
        if len(raw_heads) == block_count - nextn and nextn > 0:
            raw_heads = list(raw_heads) + [raw_heads[-1]] * nextn
        if len(raw_heads) != block_count:
            raise SettingsError("attention.head_count_kv ยาวไม่เท่ากับ block_count")
        if all(item == raw_heads[0] for item in raw_heads):
            head_out = raw_heads[0]
            k_elements = layers * head_out * key_length
            v_elements = layers * head_out * value_length
        else:
            head_out = None
            k_elements = sum(raw_heads[i] * key_length for i, keep in enumerate(mask) if keep)
            v_elements = sum(raw_heads[i] * value_length for i, keep in enumerate(mask) if keep)
    elif isinstance(raw_heads, bool) or not isinstance(raw_heads, int):
        raise SettingsError("attention.head_count_kv ต้องเป็นจำนวนเต็ม")
    else:
        head_out = raw_heads
        k_elements = layers * head_out * key_length
        v_elements = layers * head_out * value_length
    return {
        "architecture": arch,
        "block_count": block_count,
        "nextn": nextn,
        "interval": used,
        "n_kv_layers": layers,
        "n_kv_heads": head_out,
        "key_length": key_length,
        "value_length": value_length,
        "n_ctx_train": train,
        "k_elements": k_elements,
        "v_elements": v_elements,
        "kv_rule": rule,
    }


def read_shape(path: str) -> dict:
    """Cached attention shape. The cache key is path, mtime, and size, so a replaced file is reread."""
    st = os.stat(path)
    key = (path, st.st_mtime_ns, st.st_size)
    cached = _shape_cache.get(key)
    if cached is not None:
        return cached
    shape = shape_from_keys(read_gguf_keys(path))
    _shape_cache[key] = shape
    return shape


def launch_kv(argv: list[str], context: int | None = None, k_type: str | None = None,
              v_type: str | None = None) -> dict:
    """KV figures for one llama argv. context and types default to the flags already in argv."""
    ctx_raw = flag_value(argv, "-c") if context is None else str(context)
    k_raw = flag_value(argv, "--cache-type-k") if k_type is None else k_type
    v_raw = flag_value(argv, "--cache-type-v") if v_type is None else v_type
    slots = parallel_of(argv)
    out = {
        "context": int(ctx_raw) if ctx_raw and ctx_raw.isdigit() else None,
        "cache_k": k_raw,
        "cache_v": v_raw,
        "parallel": slots,
        "shape": None,
        "bytes": None,
        "mib": None,
        "bytes_per_token": None,
        "error": None,
    }
    path = model_path(argv)
    if not path or not path.endswith(".gguf"):
        out["error"] = "ไม่มีไฟล์ GGUF ในคำสั่งเปิด"
        return out
    if not os.path.isfile(path):
        out["error"] = "หาไฟล์ GGUF ไม่เจอ"
        return out
    try:
        shape = read_shape(path)
    except (OSError, SettingsError, ValueError) as exc:
        out["error"] = str(exc) or exc.__class__.__name__
        return out
    out["shape"] = shape
    if out["context"] is None or slots is None or k_raw not in KV_TYPES or v_raw not in KV_TYPES:
        if k_raw not in KV_TYPES or v_raw not in KV_TYPES:
            out["error"] = "ชนิด KV ในคำสั่งเปิดไม่ใช่ชนิดที่ llama-server รับ"
        return out
    try:
        nbytes = kv_bytes(shape["k_elements"], shape["v_elements"], out["context"], slots, k_raw, v_raw)
    except SettingsError as exc:
        out["error"] = str(exc)
        return out
    out["bytes"] = nbytes
    out["mib"] = kv_mib(nbytes)
    out["bytes_per_token"] = nbytes // (out["context"] * slots)
    return out


def ranks_from_catalog(catalog: dict) -> dict[str, int] | None:
    """None when no model has a rank key, so the caller keeps the built-in text order.

    A present key with null drops that model out of substitution. An empty dict means
    the file asked for no substitutes. Only positive integers are kept.
    """
    if not any(isinstance(cfg, dict) and "rank" in cfg for cfg in catalog.values()):
        return None
    ranks: dict[str, int] = {}
    for name, cfg in catalog.items():
        if not isinstance(cfg, dict) or "rank" not in cfg or cfg["rank"] is None:
            continue
        number = parse_rank(cfg["rank"])
        if number is None:
            continue
        if number in ranks.values():
            raise SettingsError(f"อันดับ {number} ซ้ำ")
        ranks[name] = number
    return ranks


def apply_updates(catalog: dict, updates: dict, rank_names: set[str]) -> dict:
    """Change rank, -c, GPU layers, and the two cache types. Other fields stay.

    `updates` is {model: {rank, context, ngl, cache_k, cache_v}}. Omitted models are unchanged.
    Rank is accepted only for `rank_names`. Context, GPU layers, and cache types are
    accepted only when that flag is already in argv.
    """
    if not isinstance(updates, dict):
        raise SettingsError("ข้อมูลที่ส่งมาต้องเป็นออบเจ็กต์ของแต่ละโมเดล")
    merged: dict[str, int | None] = {}
    for name, cfg in catalog.items():
        if isinstance(cfg, dict) and "rank" in cfg and name in rank_names:
            merged[name] = parse_rank(cfg.get("rank"))
    planned: list[tuple[str, list[tuple[str, str]], int | None]] = []
    changed: list[str] = []
    for name, patch in updates.items():
        if name not in catalog or not isinstance(catalog[name], dict):
            raise SettingsError(f"ไม่มีโมเดล {name} ในสารบบ")
        if not isinstance(patch, dict):
            raise SettingsError(f"ค่าของ {name} ต้องเป็นออบเจ็กต์")
        argv = catalog[name].get("argv")
        if not isinstance(argv, list):
            raise SettingsError(f"{name} ไม่มี argv")
        flags: list[tuple[str, str]] = []
        rank_value = None
        touched = False
        if "rank" in patch:
            if name not in rank_names:
                raise SettingsError(f"{name} ไม่ได้อยู่ในอันดับข้อความที่ใช้แทนกัน")
            rank_value = parse_rank(patch["rank"])
            merged[name] = rank_value
            touched = True
        if "context" in patch:
            if flag_value(argv, "-c") is None:
                raise SettingsError(f"{name} ไม่มี -c จึงไม่เพิ่มธงใหม่")
            flags.append(("-c", str(parse_context(patch["context"]))))
            touched = True
        if "ngl" in patch:
            flag = gpu_layer_flag(argv)
            if flag is None:
                raise SettingsError(f"{name} ไม่มี -ngl จึงไม่เพิ่มธงใหม่")
            flags.append((flag, str(parse_ngl(patch["ngl"]))))
            touched = True
        if "cache_k" in patch:
            if flag_value(argv, "--cache-type-k") is None:
                raise SettingsError(f"{name} ไม่มี --cache-type-k จึงไม่เพิ่มธงใหม่")
            bytes_per_value(str(patch["cache_k"]))
            flags.append(("--cache-type-k", str(patch["cache_k"])))
            touched = True
        if "cache_v" in patch:
            if flag_value(argv, "--cache-type-v") is None:
                raise SettingsError(f"{name} ไม่มี --cache-type-v จึงไม่เพิ่มธงใหม่")
            bytes_per_value(str(patch["cache_v"]))
            flags.append(("--cache-type-v", str(patch["cache_v"])))
            touched = True
        if touched:
            changed.append(name)
            planned.append((name, flags, rank_value if "rank" in patch else None))
    seen: dict[int, str] = {}
    for name, number in merged.items():
        if number is None:
            continue
        if number in seen:
            raise SettingsError(f"อันดับ {number} ซ้ำระหว่าง {seen[number]} กับ {name}")
        seen[number] = name
    for name, flags, _rank in planned:
        argv = catalog[name]["argv"]
        for flag, value in flags:
            set_flag(argv, flag, value)
        if any(key in updates[name] for key in ("rank",)):
            catalog[name]["rank"] = merged[name]
    return {"changed": changed, "ranks": {name: number for name, number in merged.items() if number is not None}}


def write_catalog(path: Path, catalog: dict) -> None:
    """Replace the catalog atomically. Key order of the loaded dict is kept."""
    text = json.dumps(catalog, indent=2, ensure_ascii=False) + "\n"
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(text)
    os.replace(tmp, path)
