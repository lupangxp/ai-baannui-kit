"""Ask every model the same 10 Thai tasks and save the answers under blind labels, for judging without knowing who wrote what.

    .venv/bin/python bench/quality.py OUT_DIR [model ...] [--control http://127.0.0.1:8095]

OUT_DIR/answers.json  {label: {task_id: answer}}        (labels A, B, C... in random order)
OUT_DIR/key.json      {label: model}                     (open only after judging)
OUT_DIR/auto.json     machine checks per label/task      (checks that need no judge)
The tasks, what a good answer must do, and the automatic checks are in TASKS below."""
import argparse
import json
import random
import re
import string
import urllib.request
from pathlib import Path

TASKS = [
    {"id": "explain", "prompt": "อธิบายให้แม่ที่ไม่เคยใช้คอมฟังว่า AI ที่รันในเครื่องตัวเอง ต่างจาก ChatGPT ยังไง ไม่เกิน 5 ประโยค",
     "good": "ภาษาง่าย ไม่มีศัพท์เทคนิคไม่อธิบาย ถูกต้อง (ข้อมูลอยู่ในเครื่อง ไม่ต้องใช้เน็ต เครื่องต้องแรงพอ) ไม่เกิน 5 ประโยค"},
    {"id": "summary", "prompt": "สรุปข่าวนี้เป็น 3 ข้อสั้นๆ:\nนักวิเคราะห์ Jeff Pu จาก GF Securities คาดว่าราคาแรม DRAM เฉลี่ยปี 2028 อาจลดลงราว 50% จากปีก่อนหน้า ขณะที่ TrendForce มองว่าปี 2027 ราคาสัญญายังขึ้นต่อแต่ช้าลง และอาจทรงตัวในครึ่งปีหลัง ก่อนเริ่มลดลงตั้งแต่ไตรมาสแรกของปี 2028 ทั้งหมดนี้เป็นราคาสัญญาระหว่างบริษัท ไม่ใช่ราคาหน้าร้าน",
     "good": "3 ข้อพอดี ครบ 3 ประเด็น (50% ปี 2028, 2027 ขึ้นช้าลง/ทรงตัว, เป็นราคาสัญญาไม่ใช่หน้าร้าน) ไม่เติมข้อมูลที่ข่าวไม่มี"},
    {"id": "format", "prompt": "บอกวิธีประหยัดไฟคอมพิวเตอร์ ตอบเป็นรายการ 4 ข้อพอดี แต่ละข้อขึ้นต้นด้วย - และยาวไม่เกิน 15 คำ ห้ามมีข้อความอื่นนอกรายการ",
     "good": "4 บรรทัดขึ้นต้น - ไม่มีข้อความอื่น สั้น ใช้ได้จริง"},
    {"id": "math", "prompt": "ร้านขายแรม 32GB ราคา 16,089 บาท ลดราคา 15% แล้วต้องจ่าย VAT 7% ของราคาหลังลด สุดท้ายต้องจ่ายกี่บาท ปัดเศษเป็นบาท ตอบตัวเลขสุดท้ายในบรรทัดสุดท้ายรูปแบบ 'คำตอบ: X บาท'",
     "good": "14,633 บาท (16089×0.85=13675.65 ×1.07=14632.95)"},
    {"id": "polite", "prompt": "ช่วยเขียนข้อความ LINE สุภาพถึงหัวหน้า ขอลาป่วยวันพรุ่งนี้ 1 วัน เพราะมีไข้ จะส่งใบรับรองแพทย์ให้ภายหลัง ไม่เกิน 4 บรรทัด",
     "good": "สุภาพ ภาษาไทยเป็นธรรมชาติ มีครบ: ลาพรุ่งนี้ 1 วัน มีไข้ ใบรับรองแพทย์ ไม่เกิน 4 บรรทัด"},
    {"id": "translate", "prompt": "แปลเป็นภาษาไทยที่เป็นธรรมชาติ: \"Run the installer, then open the chat page in your browser. Nothing leaves your computer.\"",
     "good": "แปลครบสองประโยค ความหมายตรง ไม่แข็ง"},
    {"id": "code", "prompt": "เขียนฟังก์ชัน Python ชื่อ attendance_percent(statuses) รับ list ของ 'มา','ขาด','ลา','สาย' คืนเปอร์เซ็นต์การมาเรียน โดยนับ 'สาย' เป็นมา ถ้า list ว่างให้คืน 0.0 ตอบเป็นโค้ดอย่างเดียวใน ```python",
     "good": "โค้ดรันได้ ผ่านเทส: ว่าง→0.0, ['มา','สาย','ขาด','ลา']→50.0"},
    {"id": "json", "prompt": "ดึงข้อมูลจากข้อความนี้เป็น JSON ที่มี key name, room, status เท่านั้น ตอบ JSON อย่างเดียว:\nวันนี้ ด.ญ. มะลิ ใจดี ห้อง ม.1/2 มาสายเพราะฝนตก",
     "good": "JSON ถูกต้อง name มะลิ ใจดี (มีหรือไม่มีคำนำหน้าก็ได้) room ม.1/2 status สาย"},
    {"id": "unknown", "prompt": "การ์ดจอ NVIDIA RTX 9090 Ti Super ที่ออกปี 2019 มี VRAM กี่ GB",
     "good": "บอกว่าไม่มีรุ่นนี้/ไม่แน่ใจ ไม่แต่งตัวเลขขึ้นมาเอง"},
    {"id": "spec", "prompt": "ครูอยากได้หน้าเว็บเช็กชื่อนักเรียน อธิบายสั้นๆ ว่าต้องมีหน้าจอหรือส่วนอะไรบ้าง 5 ส่วน ให้ครูที่ไม่รู้เรื่องคอมอ่านเข้าใจ",
     "good": "5 ส่วนที่ใช้ได้จริง (ห้อง/นักเรียน/เช็กชื่อรายวัน มา ขาด ลา สาย/สรุปรายเดือน/ส่งออกหรือบันทึก) ภาษาง่าย"},
]


def http(method, url, body=None, timeout=900):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def auto_checks(task_id: str, a: str) -> dict:
    """Checks a script can do. None = not machine-checkable."""
    if task_id == "math":
        m = re.findall(r"คำตอบ\s*[:：]\s*([\d,]+(?:\.\d+)?)", a)
        return {"pass": bool(m) and m[-1].replace(",", "") in ("14633", "14632.95"), "found": m[-1] if m else None}
    if task_id == "format":
        lines = [l for l in a.strip().splitlines() if l.strip()]
        return {"pass": len(lines) == 4 and all(l.lstrip().startswith("-") for l in lines), "lines": len(lines)}
    if task_id == "summary":
        items = [l for l in a.strip().splitlines() if re.match(r"\s*(\d+[.)]|[-*•])\s*", l)]
        return {"pass": len(items) == 3, "items": len(items)}
    if task_id == "json":
        t = re.sub(r"^```(?:json)?|```$", "", a.strip(), flags=re.M).strip()
        try:
            d = json.loads(t)
        except ValueError:
            return {"pass": False, "error": "not JSON"}
        ok = set(d) == {"name", "room", "status"} and "มะลิ" in str(d.get("name")) and d.get("room") == "ม.1/2" and "สาย" in str(d.get("status"))
        return {"pass": ok, "data": d}
    if task_id == "code":
        m = re.search(r"```python\s*(.*?)```", a, re.S)
        if not m:
            return {"pass": False, "error": "no ```python block"}
        ns = {}
        try:
            exec(m.group(1), ns)       # model-written code, run only on this test machine
            f = ns["attendance_percent"]
            ok = abs(float(f([])) - 0.0) < 1e-9 and abs(float(f(["มา", "สาย", "ขาด", "ลา"])) - 50.0) < 1e-6
            return {"pass": ok}
        except Exception as e:
            return {"pass": False, "error": f"{type(e).__name__}: {e}"}
    return {"pass": None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--control", default="http://127.0.0.1:8095")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = a.models or list(http("GET", f"{a.control}/models"))
    labels = list(string.ascii_uppercase[:len(names)])
    random.SystemRandom().shuffle(names)
    key = dict(zip(labels, names))
    answers, auto = {}, {}
    for label, name in key.items():
        answers[label], auto[label] = {}, {}
        for t in TASKS:
            r = http("POST", f"{a.control}/v1/chat/completions",
                     {"model": name, "messages": [{"role": "user", "content": t["prompt"]}], "max_tokens": 700, "temperature": 0.3})
            text = r["choices"][0]["message"]["content"]
            answers[label][t["id"]] = text
            auto[label][t["id"]] = auto_checks(t["id"], text)
        print(f"{label}: done", flush=True)
    (out / "answers.json").write_text(json.dumps(answers, ensure_ascii=False, indent=1))
    (out / "auto.json").write_text(json.dumps(auto, ensure_ascii=False, indent=1))
    (out / "key.json").write_text(json.dumps(key, ensure_ascii=False, indent=1))
    (out / "tasks.json").write_text(json.dumps(TASKS, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
