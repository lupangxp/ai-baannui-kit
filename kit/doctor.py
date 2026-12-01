"""Check this machine, pick the model set that fits, size the context, download the models, write config/catalog.json.

    python -m kit.doctor [--dry-run] [--catalog NAME]"""
import argparse
import json
import platform as _platform
import shutil
import subprocess
import urllib.error
import sys
import urllib.request
from pathlib import Path

from modelctl import kvcalc
from . import download as dl
from .llama import render_catalog

KIT = Path(__file__).resolve().parents[1]
CONTEXTS = [4096, 8192, 16384, 32768, 65536]
OVERHEAD_GB = 1.0           # compute buffers, MTP drafter state, the OS's share of the card
UNMEASURED = "ยังไม่ได้วัดบนเครื่องแบบนี้ ใช้ชุดที่ใกล้ที่สุดแทน ถ้าช้าหรือไม่พอ บอกได้ใน issue"


class DoctorError(RuntimeError):
    pass


def _out(run, cmd):
    return run(cmd, capture_output=True, text=True, check=True).stdout.strip()


def detect(run=subprocess.run, system=None, machine=None) -> dict:
    system = system or _platform.system()
    machine = machine or _platform.machine()
    if system == "Darwin":
        if machine != "arm64":
            raise DoctorError("Mac ต้องเป็นชิป Apple Silicon (M1 ขึ้นไป)")
        mem = int(_out(run, ["sysctl", "-n", "hw.memsize"]))
        return {"platform": "mac", "name": _out(run, ["sysctl", "-n", "machdep.cpu.brand_string"]), "mem_gb": round(mem / 2**30, 1), "gpus": 1}
    try:
        rows = _out(run, ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"]).splitlines()
    except (FileNotFoundError, subprocess.CalledProcessError) as e:
        raise DoctorError("ไม่เจอการ์ดจอ NVIDIA (คำสั่ง nvidia-smi) ติดตั้งไดรเวอร์ NVIDIA ก่อน") from e
    name, mib = [x.strip() for x in rows[0].rsplit(",", 1)]
    return {"platform": "linux-nvidia", "name": name, "mem_gb": round(int(float(mib)) / 1024, 2), "gpus": len(rows)}


def pick(hw: dict, catalogs: dict) -> tuple[str, str | None]:
    mine = sorted(((c["mem_gb"], n) for n, c in catalogs.items() if c["platform"] == hw["platform"]))
    fits = [(m, n) for m, n in mine if hw["mem_gb"] >= m * 0.95]
    notes = []
    if hw.get("gpus", 1) > 1:
        notes.append("มีการ์ดหลายใบ ชุดนี้ใช้การ์ดใบแรกใบเดียว")
    if not fits:
        if hw["platform"] == "mac":
            m, n = mine[0]
            notes.insert(0, UNMEASURED)
            return n, " · ".join(notes)
        raise DoctorError(f"การ์ดจอ {hw['mem_gb']:.0f}GB น้อยกว่าที่ชุดนี้รองรับ (ต้อง 8GB ขึ้นไป)")
    m, n = fits[-1]
    if hw["mem_gb"] > m * 1.1:
        notes.insert(0, UNMEASURED)
    return n, (" · ".join(notes) or None)


def budget_gb(hw: dict) -> float:
    """Memory the model may use: the card minus 0.5 GB, or about 70% of a Mac's unified memory (macOS keeps the rest)."""
    return round(hw["mem_gb"] * 0.70, 2) if hw["platform"] == "mac" else round(hw["mem_gb"] - 0.5, 2)


def kv_gb(shape: dict, ctx: int, kv_type: str = "q8_0") -> float:
    return kvcalc.kv_bytes(shape["k_elements"], shape["v_elements"], ctx, 1, kv_type, kv_type) / 2**30


def fit_context(shape: dict, weights_gb: float, budget: float) -> int | None:
    best = None
    for c in CONTEXTS:
        if c <= shape.get("n_ctx_train", c) and weights_gb + kv_gb(shape, c) + OVERHEAD_GB <= budget:
            best = c
    return best


def set_context(argv: list[str], ctx: int) -> list[str]:
    out = list(argv)
    out[out.index("-c") + 1] = str(ctx)
    for flag in ("--cache-type-k", "--cache-type-v"):
        if flag in out:
            out[out.index(flag) + 1] = "q8_0"
        else:
            out += [flag, "q8_0"]
    return out


def hf_sizes(url: str) -> int:
    req = urllib.request.Request(url, method="HEAD", headers={"User-Agent": "ai-baannui-kit/0.1"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return int(r.headers.get("X-Linked-Size") or r.headers["Content-Length"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="ตรวจเครื่อง เลือกโมเดล แล้วโหลด")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--image", action="store_true", help="โหลดตัวทำรูป FLUX.2 Klein 4B เพิ่ม (ราว 16GB, Linux + การ์ด 16GB)")
    ap.add_argument("--catalog")
    ap.add_argument("--models", default=str(Path("~/ai-baannui/models").expanduser()))
    ap.add_argument("--config", default=str(KIT / "config"), help="where catalog.json and hardware.json are written")
    a = ap.parse_args(argv)
    cats = {p.stem: json.loads(p.read_text()) for p in (KIT / "catalogs").glob("*.json")}
    if a.catalog and a.catalog not in cats:
        print(f"✗ ไม่มีชุด {a.catalog} (มี: {', '.join(sorted(cats))})")
        return 1
    try:
        return _run(a, cats)
    except dl.DownloadError as e:
        print("✗", e)
    except (urllib.error.URLError, OSError) as e:
        print(f"✗ ติดต่อ Hugging Face ไม่ได้ ({e}) ตรวจอินเทอร์เน็ตแล้วสั่งใหม่")
    return 1


def _run(a, cats) -> int:
    try:
        hw = detect()
        name, warn = (a.catalog, None) if a.catalog else pick(hw, cats)
    except DoctorError as e:
        print("✗", e)
        return 1
    print(f"เครื่องนี้: {hw['name']} · {hw['mem_gb']:.0f}GB → ใช้ชุด {name}")
    if warn:
        print("⚠", warn)
    models, budget, cat = Path(a.models), budget_gb(hw), cats[name]
    if a.image:
        img = json.loads((KIT / "catalogs" / "image" / f"{name}.json").read_text()) if (KIT / "catalogs" / "image" / f"{name}.json").is_file() else None
        if not img:
            print("✗ ตัวทำรูปยังรองรับเฉพาะ Linux + การ์ดจอ NVIDIA 16GB (วัดบน RTX 5080 ใช้การ์ดราว 14GB ขณะทำรูป) เครื่องนี้ยังไม่ได้วัด")
            return 1
        cat = dict(cat, models={**cat["models"], **img["models"]})
    sizes_of = {k: [hf_sizes(f["url"]) for f in e["files"]] for k, e in cat["models"].items()}
    need = sum(s for k, e in cat["models"].items() for f, s in zip(e["files"], sizes_of[k])
               if not Path(f["path"].replace("{models}", str(models))).is_file())
    models.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(models).free
    if not a.dry_run and need > free - 2 * 2**30:
        print(f"✗ ดิสก์เหลือ {free / 2**30:.0f}GB ต้องใช้ราว {need / 2**30:.0f}GB (+2GB เผื่อ) ลบไฟล์ที่ไม่ใช้หรือย้าย --models ไปดิสก์อื่น")
        return 1
    chosen = {}
    for key, e in cat["models"].items():
        sizes = sizes_of[key]
        weights = e["vram_gb"] if e.get("vram_gb") else sum(sizes) / 2**30
        if weights + OVERHEAD_GB > budget:
            print(f"  ข้าม {e['title']}: ไฟล์ {weights:.1f}GB ใหญ่เกินหน่วยความจำ {budget:.1f}GB")
            continue
        if a.dry_run:
            print(f"  จะโหลด {e['title']} {weights:.1f}GB")
            chosen[key] = e
            continue
        for f, size in zip(e["files"], sizes):
            dest = Path(f["path"].replace("{models}", str(models)))
            done = dest.is_file() and dest.stat().st_size == size
            print(f"  {'มีแล้ว' if done else 'โหลด'} {dest.name} ({size / 2**30:.1f}GB)")
            dl.download(f["url"], dest, size=size)
        if e.get("api") == "image":
            print(f"  ✓ {e['title']}")
            chosen[key] = e
            continue
        main_file = Path(e["files"][0]["path"].replace("{models}", str(models)))
        ctx = fit_context(kvcalc.read_shape(str(main_file)), weights, budget)
        if ctx is None:
            print(f"  ข้าม {e['title']}: เหลือที่ไม่พอแม้ context 4096")
            continue
        e = dict(e, argv=set_context(e["argv"], ctx))
        print(f"  ✓ {e['title']} · context {ctx:,}")
        chosen[key] = e
    if not chosen:
        print("✗ ไม่มีโมเดลที่ใส่เครื่องนี้ได้")
        return 1
    if not a.dry_run:
        out = Path(a.config)
        out.mkdir(parents=True, exist_ok=True)
        (out / "catalog.json").write_text(json.dumps(render_catalog(chosen, hw["platform"], KIT, models), ensure_ascii=False, indent=1))
        (out / "hardware.json").write_text(json.dumps(dict(hw, catalog=name, default=cat["default"] if cat["default"] in chosen else next(iter(chosen))), ensure_ascii=False, indent=1))
        print(f"บันทึก {out.name}/catalog.json แล้ว")
    return 0


if __name__ == "__main__":
    sys.exit(main())
