#!/usr/bin/env python3
"""ตรวจไฟล์โมเดล AI ก่อนใช้ / check a model before you run it. Python 3.10+, no extra packages.

    python3 tools/model_check.py FILE_OR_FOLDER [...] [--repo owner/name] [--base owner/name]

--repo  the Hugging Face repo you downloaded from: compares each file's SHA256 with the hub and looks at the repo name
--base  the model maker's own repo: compares the file's chat template with the official one

It only READS the files. Nothing inside a model is run, imported or rendered. Exit code: 0 nothing found, 1 look first, 2 do not use.
A pass is not proof that a model is safe: it means these known tricks were not found."""
import hashlib
import json
import re
import struct
import sys
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path


@dataclass
class Finding:
    check: str
    level: str        # ok | warn | danger
    detail: str


# ggml tensor type -> (elements per block, bytes per block)
TYPES = {0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24), 8: (32, 34), 9: (32, 36),
         10: (256, 84), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 15: (256, 292),
         16: (256, 66), 17: (256, 74), 18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82), 23: (256, 136),
         24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8), 29: (256, 56), 30: (1, 2), 34: (256, 54), 35: (256, 66)}
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
MAX_COUNT, MAX_STRING = 2_000_000, 20_000_000

# words that have no business inside a chat template
SUSPICIOUS = [r"powershell", r"\bcmd\.exe", r"\biex\b", r"invoke-(?:expression|webrequest)", r"\bcurl\s", r"\bwget\s", r"frombase64string",
              r"base64\s+-d", r"subprocess", r"os\.(?:system|popen)", r"__class__|__globals__|__builtins__|__subclasses__", r"system directive",
              r"-enc(?:odedcommand)?\b", r"https?://", r"\.exe\b|\.ps1\b|\.sh\b", r"chmod\s\+x", r"memfd"]
RISKY_NAME = re.compile(r"uncensor|abliterat|obliterat|heretic|jailbr|cyber|unbound", re.I)
PICKLE_EXT = {".bin", ".pt", ".pth", ".ckpt", ".pkl", ".pickle", ".joblib"}


def _clean(text: str, limit: int = 120) -> str:
    """Safe to print: file content must never send control codes to the terminal."""
    return re.sub(r"[\x00-\x1f\x7f-\x9f]+", " ", str(text))[:limit]


class _Reader:
    def __init__(self, fh, size):
        self.fh, self.size = fh, size

    def take(self, n):
        if n < 0 or n > self.size - self.fh.tell():
            raise ValueError("header points past the end of the file")
        return self.fh.read(n)

    def skip(self, n):
        if n < 0 or n > self.size - self.fh.tell():
            raise ValueError("header points past the end of the file")
        self.fh.seek(n, 1)

    def num(self, fmt):
        return struct.unpack("<" + fmt, self.take(struct.calcsize(fmt)))[0]

    def string(self):
        n = self.num("Q")
        if n > MAX_STRING:
            raise ValueError("string too long")
        return self.take(n).decode("utf-8", "replace")

    def value(self, kind, depth=0):
        if kind == 8:
            return self.string()
        if kind == 9:
            item, count = self.num("I"), self.num("Q")
            if count > MAX_COUNT * 4 or depth > 3:
                raise ValueError("array too large")
            if item in SCALAR:
                self.skip(SCALAR[item] * count)
            else:
                for _ in range(count):
                    self.value(item, depth + 1)
            return None
        if kind not in SCALAR:
            raise ValueError("unknown value type")
        raw = self.take(SCALAR[kind])
        return int.from_bytes(raw, "little") if kind in (0, 2, 4, 10) else None


def read_gguf(path: Path) -> dict:
    """{"kv": {strings and unsigned ints}, "end": byte where the last tensor ends or None when a tensor type is unknown, "align": n}"""
    size = path.stat().st_size
    with open(path, "rb") as fh:
        r = _Reader(fh, size)
        if r.take(4) != b"GGUF":
            raise ValueError("not a GGUF file")
        version = r.num("I")
        if version not in (2, 3):
            raise ValueError(f"unsupported GGUF version {version}")
        tensors, pairs = r.num("Q"), r.num("Q")
        if tensors > MAX_COUNT or pairs > MAX_COUNT:
            raise ValueError("implausible counts in header")
        kv = {}
        for _ in range(pairs):
            key = r.string()
            val = r.value(r.num("I"))
            if val is not None:
                kv[key] = val
        align = kv.get("general.alignment") or 32
        if not 1 <= align <= 1 << 20:
            raise ValueError("implausible alignment")
        ends, unknown = [0], set()
        for _ in range(tensors):
            r.string()
            dims = r.num("I")
            if dims > 8:
                raise ValueError("implausible tensor shape")
            count = 1
            for _ in range(dims):
                count *= r.num("Q")
            ttype, offset = r.num("I"), r.num("Q")
            if ttype in TYPES:
                block, nbytes = TYPES[ttype]
                ends.append(offset + count // block * nbytes)
            else:
                unknown.add(ttype)
        start = (fh.tell() + align - 1) // align * align if tensors else fh.tell()      # no tensors: no padding either
    return {"kv": kv, "align": align, "end": None if unknown else start + max(ends), "unknown": sorted(unknown)}


def _check_tail(path: Path, info: dict) -> Finding:
    if info["end"] is None:
        return Finding("tail", "warn", f"ตรวจท้ายไฟล์ไม่ได้: มีรูปแบบบีบอัดที่เครื่องมือยังไม่รู้จัก (type {info['unknown'][:3]})")
    size, end = path.stat().st_size, info["end"]
    if end > size:
        return Finding("tail", "danger", "ไฟล์สั้นกว่าที่หัวไฟล์บอก (โหลดไม่ครบ หรือถูกแก้)")
    padded = (end + info["align"] - 1) // info["align"] * info["align"]
    with open(path, "rb") as fh:
        fh.seek(end)
        gap = fh.read(min(padded, size) - end)
        head = fh.read(1 << 20)
    extra = max(size - padded, 0)
    if gap.strip(b"\0"):
        extra, head = size - end, gap + head
    if extra == 0:
        return Finding("tail", "ok", "ไม่มีข้อมูลต่อท้ายส่วนของโมเดล")
    kind = "โปรแกรม Windows" if head[:2] == b"MZ" else "ไฟล์บีบอัด" if head[:2] == b"PK" else "ข้อมูลที่ไม่ใช่โมเดล"
    return Finding("tail", "danger", f"มีข้อมูลเกินต่อท้ายไฟล์ {extra:,} ไบต์ ({kind}) โปรแกรมรันโมเดลไม่อ่านส่วนนี้")


def _check_template(template: str | None, official: str | None) -> Finding:
    if not template:
        return Finding("template", "ok", "ไฟล์นี้ไม่มีแม่แบบแชต")
    hits = []
    for rx in SUSPICIOUS:
        m = re.search(rx, template, re.I)
        if m:
            hits.append(_clean(m.group(0), 30))
    strong = [h for h in hits if not h.lower().startswith("http")]
    if strong:
        return Finding("template", "danger", "แม่แบบแชตมีคำที่ไม่ควรอยู่: " + ", ".join(hits[:5]))
    same = official is not None and template.strip() == official.strip()
    if hits and not same:
        return Finding("template", "warn", "แม่แบบแชตมีลิงก์อยู่ข้างใน เปิดอ่านก่อน")
    if official is None:
        return Finding("template", "ok", "ไม่พบคำสั่งแปลกในแม่แบบแชต (ยังไม่ได้เทียบกับของผู้สร้าง ใช้ --base)")
    if same:
        return Finding("template", "ok", "แม่แบบแชตตรงกับของผู้สร้างโมเดล")
    return Finding("template", "warn", "แม่แบบแชตต่างจากของผู้สร้างโมเดล เปิดเทียบก่อนใช้")


def check_gguf(path: Path, official_template: str | None = None) -> list[Finding]:
    path = Path(path)
    try:
        info = read_gguf(path)
    except (ValueError, OSError, struct.error) as e:
        return [Finding("format", "danger", f"อ่านไฟล์ไม่ได้: {_clean(e)}")]
    tpl = info["kv"].get("tokenizer.chat_template")
    extra = [v for k, v in info["kv"].items() if k.startswith("tokenizer.chat_template.") and isinstance(v, str)]
    found = [_check_tail(path, info), _check_template(tpl, official_template)]
    for other in extra:
        f = _check_template(other, None)
        if f.level != "ok":
            found.append(f)
    return found


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_sha(path: Path, hub: dict) -> Finding:
    """hub = {file name in the repo: sha256}."""
    mine = sha256(path)
    if mine in hub.values():
        return Finding("sha256", "ok", f"ตรงกับไฟล์บน Hugging Face ({mine[:12]}…)")
    if path.name in hub:
        return Finding("sha256", "danger", "ค่า SHA256 ไม่ตรงกับไฟล์ชื่อเดียวกันบน Hugging Face (ไฟล์ถูกแก้ หรือคนละรุ่น)")
    return Finding("sha256", "warn", "ไม่พบไฟล์นี้ใน repo ที่ระบุ เทียบ SHA256 ไม่ได้")


def check_repo_name(repo: str) -> Finding:
    m = RISKY_NAME.search(repo)
    if m:
        return Finding("source", "warn", f"ชื่อ repo มีคำว่า “{_clean(m.group(0))}” กลุ่มที่ถูกใช้ล่อบ่อย เช็กเจ้าของบัญชีก่อน")
    return Finding("source", "ok", "ชื่อ repo ไม่มีคำเสี่ยง (ยังต้องดูเองว่าเป็นบัญชีทางการไหม)")


def check_folder(folder: Path) -> list[Finding]:
    files = [f for f in Path(folder).rglob("*") if f.is_file() and ".git" not in f.parts]
    pickles = [f.name for f in files if f.suffix.lower() in PICKLE_EXT]
    code = [f.name for f in files if f.suffix == ".py"]
    auto = False
    for f in files:
        if f.name in ("config.json", "tokenizer_config.json"):
            try:
                auto = auto or "auto_map" in json.loads(f.read_text(encoding="utf-8"))
            except (ValueError, OSError):
                pass
    return [
        Finding("pickle", "warn", "มีไฟล์ชนิดที่รันโค้ดได้ตอนโหลด (pickle): " + _clean(", ".join(pickles[:4])) + " เลือกแบบ safetensors ถ้ามี")
        if pickles else Finding("pickle", "ok", "ไม่มีไฟล์ชนิด pickle"),
        Finding("remote_code", "warn", "โมเดลนี้มีโค้ดแถม " + _clean(", ".join(code[:4])) + " อย่าเปิด trust_remote_code ก่อนอ่านโค้ด")
        if auto or code else Finding("remote_code", "ok", "ไม่มีโค้ดแถมมากับโมเดล"),
    ]


def _get(url: str) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": "model-check"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return r.read(20_000_000).decode("utf-8", "replace")


def hub_hashes(repo: str) -> dict:
    tree = json.loads(_get(f"https://huggingface.co/api/models/{urllib.parse.quote(repo)}/tree/main?recursive=true"))
    return {Path(x["path"]).name: x["lfs"]["oid"] for x in tree if x.get("lfs")}


def official_template(repo: str) -> str | None:
    base = f"https://huggingface.co/{urllib.parse.quote(repo)}/raw/main/"
    for name in ("chat_template.jinja", "tokenizer_config.json"):
        try:
            text = _get(base + name)
        except OSError:
            continue
        if name.endswith(".jinja"):
            return text
        t = json.loads(text).get("chat_template")
        if isinstance(t, str):
            return t
    return None


MARK = {"ok": "ผ่าน  ", "warn": "ดูก่อน", "danger": "อันตราย"}


def report(results: list) -> tuple[str, int]:
    lines, worst, count = [], 0, [0, 0, 0]
    for name, findings in results:
        lines.append(f"\n{_clean(name, 200)}")
        if str(name).lower().endswith(".gguf"):
            count[max((("ok", "warn", "danger").index(f.level) for f in findings), default=0)] += 1
        for f in findings:
            worst = max(worst, ("ok", "warn", "danger").index(f.level))
            lines.append(f"  [{MARK[f.level]}] {f.check:<11} {f.detail}")
    verdict = ["ไม่พบกลโกงที่รู้จัก (ไม่ได้แปลว่าปลอดภัยร้อยเปอร์เซ็นต์)", "มีจุดที่ต้องดูเองก่อนใช้", "อย่าใช้ไฟล์นี้ จนกว่าจะรู้ว่าคืออะไร"][worst]
    if sum(count) > 1:
        lines.append(f"\nตรวจ {sum(count)} ไฟล์: ผ่าน {count[0]} · ดูก่อน {count[1]} · อันตราย {count[2]}")
    lines.append(f"\nสรุป: {verdict}")
    return "\n".join(lines), worst


def main(argv: list[str]) -> int:
    opts, paths, i = {}, [], 0
    while i < len(argv):
        if argv[i] in ("--repo", "--base") and i + 1 < len(argv):
            opts[argv[i][2:]] = argv[i + 1]
            i += 2
        else:
            paths.append(Path(argv[i]))
            i += 1
    if not paths:
        print(__doc__)
        return 1
    hub, tpl, results = None, None, []
    if "repo" in opts:
        results.append((opts["repo"], [check_repo_name(opts["repo"])]))
        try:
            hub = hub_hashes(opts["repo"])
        except Exception as e:
            results.append((opts["repo"], [Finding("sha256", "warn", f"ติดต่อ Hugging Face ไม่ได้: {_clean(e)}")]))
    if "base" in opts:
        try:
            tpl = official_template(opts["base"])
        except Exception as e:
            results.append((opts["base"], [Finding("template", "warn", f"อ่านแม่แบบของผู้สร้างไม่ได้: {_clean(e)}")]))
    for p in paths:
        if not p.exists():
            results.append((str(p), [Finding("file", "warn", "ไม่พบไฟล์")]))
            continue
        if p.is_dir():
            results.append((str(p), check_folder(p)))
            ggufs = sorted(p.rglob("*.gguf"))
        else:
            ggufs = [p] if p.suffix.lower() == ".gguf" else []
            if p.suffix.lower() in PICKLE_EXT:
                results.append((p.name, [Finding("pickle", "warn", "ไฟล์ชนิด pickle รันโค้ดได้ตอนโหลด เลือกแบบ safetensors ถ้ามี")]))
        for g in ggufs:
            found = check_gguf(g, tpl)
            if hub is not None:
                found.append(check_sha(g, hub))
            results.append((g.name, found))
    text, code = report(results)
    print(text)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
