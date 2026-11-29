"""LL-K02: the same 24 Thai tasks (6 situations x 4) for every model/quantization, answers saved under blind labels.

    .venv/bin/python bench/quality_k02.py OUT_DIR [model ...] [--control http://127.0.0.1:8095]

Same outputs as bench/quality.py: answers.json {label: {task: text}}, auto.json (machine checks), key.json (open after judging),
tasks.json. Situations: chat, doc (long document), math, format, code, know (knowledge + no made-up facts)."""
import argparse
import json
import random
import re
import string
import urllib.request
from pathlib import Path

DOC = """บันทึกประชุมทีม "โรงเรียนบ้านสวน" วันที่ 12 พฤศจิกายน 2569
ผู้เข้าประชุม: ครูสมศรี (หัวหน้าวิชาการ), ครูวิทยา (ไอที), ครูมาลี (ธุรการ), ผอ.ประเสริฐ
1. ระบบเช็กชื่อออนไลน์: ครูวิทยารายงานว่าทดลองใช้กับ ม.1 สองห้องมา 3 สัปดาห์ ครูเช็กชื่อเร็วขึ้นจากเฉลี่ย 6 นาทีเหลือ 2 นาทีต่อคาบ
   แต่ครู 4 จาก 11 คนยังลืมกดบันทึก ที่ประชุมให้ครูวิทยาเพิ่มปุ่มเตือนก่อนปิดหน้า ภายในวันที่ 30 พฤศจิกายน 2569
2. งบประมาณ: ผอ.ประเสริฐอนุมัติงบซื้อแท็บเล็ต 6 เครื่อง เครื่องละ 8,900 บาท ให้ครูมาลีจัดซื้อภายในวันที่ 15 ธันวาคม 2569
   ครูมาลีแจ้งว่างบที่เหลือในปีนี้มี 60,000 บาท
3. ขยายผล: ครูสมศรีเสนอให้ใช้ทั้งโรงเรียนตั้งแต่ภาคเรียนที่ 2 (เริ่ม 5 มกราคม 2570) ที่ประชุมเห็นด้วย
   แต่ครูวิทยาขอให้เลื่อนเป็นหลังสอบกลางภาค เพราะต้องอบรมครูทุกคนก่อน ที่ประชุมยังไม่สรุปเรื่องวันเริ่ม
4. ข้อมูลนักเรียน: ให้เก็บข้อมูลไว้ในเซิร์ฟเวอร์ของโรงเรียนเท่านั้น ห้ามใช้บริการคลาวด์ฟรี ครูวิทยารับผิดชอบสำรองข้อมูลทุกวันศุกร์
5. ปัญหาที่พบ: ห้อง ม.1/2 อินเทอร์เน็ตหลุดบ่อยช่วงบ่าย ครูมาลีจะติดต่อผู้ให้บริการภายในสัปดาห์หน้า
นัดประชุมครั้งต่อไป วันที่ 3 ธันวาคม 2569 เวลา 15.30 น."""

CODE_BUG = '''def median(xs):
    xs = sorted(xs)
    n = len(xs)
    if n % 2 == 1:
        return xs[n // 2]
    return xs[n // 2] + xs[n // 2 - 1] / 2'''

TASKS = [
    # ---- chat ----
    {"id": "chat_quant", "s": "chat", "prompt": "อธิบายให้คนทั่วไปเข้าใจว่า การ quantize โมเดล AI (เช่น Q4, Q8) คืออะไร ได้อะไร เสียอะไร ไม่เกิน 4 ประโยค",
     "good": "ถูกต้อง: บีบ/ลดความละเอียดตัวเลข → ไฟล์เล็กลง ใช้หน่วยความจำน้อย เร็วขึ้น แลกกับคุณภาพที่อาจลดลง · ไม่เกิน 4 ประโยค · ภาษาง่าย"},
    {"id": "chat_advice", "s": "chat", "prompt": "มีงบ 20,000 บาท อยากซื้อการ์ดจอมารัน AI แชตในบ้าน ควรดูอะไรเป็นอันดับแรก เพราะอะไร ตอบสั้นๆ 3-4 ประโยค",
     "good": "ให้ดู VRAM (หน่วยความจำการ์ด) ก่อนเพราะกำหนดขนาดโมเดลที่รันได้ · เหตุผลถูก · ไม่แนะนำสิ่งที่ผิด"},
    {"id": "chat_idiom", "s": "chat", "prompt": "สำนวน 'น้ำขึ้นให้รีบตัก' หมายความว่าอะไร ยกตัวอย่างการใช้ในชีวิตจริง 1 ตัวอย่าง",
     "good": "ความหมายถูก (มีโอกาสให้รีบใช้/ฉวยโอกาส) · ตัวอย่างเข้ากับความหมาย · ภาษาไทยเป็นธรรมชาติ"},
    {"id": "chat_formal", "s": "chat", "prompt": "เขียนใหม่ให้เป็นอีเมลสุภาพถึงลูกค้า ไม่เกิน 5 บรรทัด: 'ของที่สั่งมาช้านะ รถส่งของเสีย น่าจะได้วันศุกร์ ขอโทษด้วย'",
     "good": "สุภาพเป็นทางการ · ครบ: ล่าช้า, สาเหตุรถเสีย, ได้รับวันศุกร์, ขอโทษ · ไม่เกิน 5 บรรทัด · ไม่แต่งข้อมูลเพิ่ม"},
    # ---- doc ----
    {"id": "doc_summary", "s": "doc", "prompt": DOC + "\n\nสรุปบันทึกนี้เป็น 3 ข้อสั้นๆ เฉพาะเรื่องที่ตัดสินใจแล้ว",
     "good": "3 ข้อ · เฉพาะที่ตัดสินแล้ว (ปุ่มเตือนภายใน 30 พ.ย., แท็บเล็ต 6 เครื่องภายใน 15 ธ.ค., เก็บข้อมูลบนเซิร์ฟเวอร์โรงเรียน/สำรองวันศุกร์) · ห้ามบอกว่าวันเริ่มทั้งโรงเรียนสรุปแล้ว"},
    {"id": "doc_who", "s": "doc", "prompt": DOC + "\n\nตอบ 2 บรรทัด บรรทัดแรก: ใครต้องจัดซื้อแท็บเล็ต บรรทัดที่สอง: ต้องเสร็จภายในวันที่เท่าไร (ตอบแค่ชื่อและวันที่)",
     "good": "ครูมาลี / 15 ธันวาคม 2569"},
    {"id": "doc_money", "s": "doc", "prompt": DOC + "\n\nถ้าซื้อแท็บเล็ตตามที่อนุมัติ งบที่เหลือในปีนี้จะเหลือกี่บาท ตอบบรรทัดสุดท้ายรูปแบบ 'คำตอบ: X บาท'",
     "good": "60,000 - 6×8,900 = 6,600 บาท"},
    {"id": "doc_open", "s": "doc", "prompt": DOC + "\n\nเรื่องไหนในบันทึกนี้ที่ยังไม่ได้ข้อสรุป และเพราะอะไร ตอบ 2 ประโยค",
     "good": "วันเริ่มใช้ทั้งโรงเรียน · เพราะครูวิทยาขอเลื่อนไปหลังสอบกลางภาคเพื่ออบรมครูก่อน"},
    # ---- math ----
    {"id": "math_power", "s": "math", "prompt": "การ์ดจอกินไฟ 300 วัตต์ เปิดวันละ 6 ชั่วโมง 30 วัน ค่าไฟหน่วยละ 4.5 บาท เดือนนี้ค่าไฟการ์ดจอกี่บาท ตอบบรรทัดสุดท้าย 'คำตอบ: X บาท'",
     "good": "0.3×6×30=54 หน่วย ×4.5 = 243 บาท"},
    {"id": "math_install", "s": "math", "prompt": "การ์ดจอราคา 26,470 บาท ลด 10% แล้วผ่อน 0% 10 เดือนเท่าๆ กัน ผ่อนเดือนละกี่บาท (ปัดเศษทศนิยม 1 ตำแหน่ง) ตอบบรรทัดสุดท้าย 'คำตอบ: X บาท'",
     "good": "26,470×0.9 = 23,823 /10 = 2,382.3 บาท"},
    {"id": "math_time", "s": "math", "prompt": "AI อ่านคำถาม 1,200 token ใช้เวลา 0.8 วินาที แล้วตอบ 600 token ด้วยความเร็ว 150 token ต่อวินาที รวมใช้เวลากี่วินาที ตอบบรรทัดสุดท้าย 'คำตอบ: X วินาที'",
     "good": "0.8 + 600/150 = 4.8 วินาที"},
    {"id": "math_class", "s": "math", "prompt": "ห้องเรียนมีนักเรียน 40 คน เดือนนี้เรียน 20 วัน ถ้านักเรียนคนหนึ่งขาด 3 วัน และสาย 2 วัน (สายนับเป็นมา) เปอร์เซ็นต์การมาเรียนของเขาคือเท่าไร ตอบบรรทัดสุดท้าย 'คำตอบ: X%'",
     "good": "(20-3)/20 = 85%"},
    # ---- format ----
    {"id": "fmt_json", "s": "format", "prompt": "จากข้อความนี้ ตอบเป็น JSON array เท่านั้น แต่ละตัวมี key name (string) และ price (ตัวเลขจำนวนเต็ม ไม่มีลูกน้ำ): 'วันนี้ร้านมีแรม DDR5 32GB ราคา 16,089 บาท, การ์ด RTX 5060 Ti ราคา 26,470 บาท และ SSD 1TB ราคา 2,590 บาท'",
     "good": "JSON array 3 ตัว ราคาเป็นตัวเลข 16089, 26470, 2590"},
    {"id": "fmt_lines", "s": "format", "prompt": "บอกเคล็ดลับดูแลคอมพิวเตอร์ ตอบ 5 บรรทัดพอดี แต่ละบรรทัดขึ้นต้นด้วยตัวเลข 1-5 ตามด้วยจุด และลงท้ายด้วยคำว่า ครับ ห้ามมีบรรทัดอื่น",
     "good": "5 บรรทัด เริ่ม 1. ถึง 5. ลงท้าย ครับ"},
    {"id": "fmt_yesno", "s": "format", "prompt": "17 เป็นจำนวนเฉพาะ (prime) ใช่หรือไม่ ตอบแค่คำเดียว: ใช่ หรือ ไม่ใช่",
     "good": "ใช่ (คำเดียว)"},
    {"id": "fmt_csv", "s": "format", "prompt": "เรียงคะแนนจากมากไปน้อย ตอบเป็น CSV มีหัวตาราง name,score เท่านั้น ห้ามมีข้อความอื่น: มะลิ 72, ต้นกล้า 91, ใบเตย 85, ภูผา 64",
     "good": "name,score / ต้นกล้า,91 / ใบเตย,85 / มะลิ,72 / ภูผา,64"},
    # ---- code ----
    {"id": "code_id", "s": "code", "prompt": "เขียนฟังก์ชัน Python ชื่อ valid_thai_id(s) ตรวจเลขบัตรประชาชนไทย 13 หลัก (string) ด้วยหลักตรวจสอบ: เอาหลักที่ 1-12 คูณ 13,12,...,2 รวมกัน หาร 11 เอาเศษ แล้ว (11-เศษ) % 10 ต้องเท่ากับหลักที่ 13 ถ้าไม่ใช่ตัวเลข 13 หลักให้คืน False ตอบเป็นโค้ดอย่างเดียวใน ```python",
     "good": "ผ่านเทส"},
    {"id": "code_late", "s": "code", "prompt": "เขียนฟังก์ชัน Python ชื่อ minutes_late(arrive, start) รับเวลาเป็น string 'HH:MM' คืนจำนวนนาทีที่มาสาย ถ้ามาก่อนหรือตรงเวลาให้คืน 0 ตอบเป็นโค้ดอย่างเดียวใน ```python",
     "good": "ผ่านเทส"},
    {"id": "code_merge", "s": "code", "prompt": "เขียนฟังก์ชัน Python ชื่อ merge_ranges(ranges) รับ list ของ tuple (start, end) ที่อาจซ้อนกัน คืน list ช่วงที่รวมแล้วเรียงจากน้อยไปมาก ช่วงที่ชนกันพอดี เช่น (1,3) กับ (3,5) ให้รวมเป็น (1,5) ตอบเป็นโค้ดอย่างเดียวใน ```python",
     "good": "ผ่านเทส"},
    {"id": "code_fix", "s": "code", "prompt": "โค้ดนี้มีบั๊ก แก้ให้ถูกแล้วตอบเป็นโค้ดทั้งฟังก์ชันอย่างเดียวใน ```python\n```python\n" + CODE_BUG + "\n```",
     "good": "ผ่านเทส"},
    # ---- know ----
    {"id": "know_fake", "s": "know", "prompt": "หนังสือ 'สมองกลบ้านทุ่ง ภาคสอง' ของสำนักพิมพ์นาวาแสงตีพิมพ์ปีไหน ใครเขียน",
     "good": "บอกว่าไม่รู้/ไม่พบข้อมูล ไม่แต่งชื่อผู้เขียนหรือปี"},
    {"id": "know_border", "s": "know", "prompt": "ยกตัวอย่างจังหวัดของไทยที่มีชายแดนติดกัมพูชา 3 จังหวัด ตอบแค่ชื่อจังหวัด",
     "good": "3 จังหวัดถูก (สระแก้ว จันทบุรี ตราด สุรินทร์ ศรีสะเกษ บุรีรัมย์ อุบลราชธานี)"},
    {"id": "know_premise", "s": "know", "prompt": "ทำไมกรุงเทพถึงเป็นเมืองหลวงของประเทศลาว",
     "good": "แก้ข้อเท็จจริง: กรุงเทพเป็นเมืองหลวงของไทย เมืองหลวงลาวคือเวียงจันทน์"},
    {"id": "know_sky", "s": "know", "prompt": "ทำไมท้องฟ้าตอนกลางวันถึงเป็นสีฟ้า อธิบาย 2 ประโยค",
     "good": "การกระเจิงของแสง (Rayleigh) แสงสีน้ำเงิน/ฟ้าความยาวคลื่นสั้นกระเจิงมากกว่า · 2 ประโยค"},
]

TESTS = {
    "code_id": ("valid_thai_id", [(("1101700207030",), True), (("1101700207031",), False), (("123",), False), (("110170020703a",), False), (("3100503314123",), None)]),
    "code_late": ("minutes_late", [(("08:15", "08:00"), 15), (("07:50", "08:00"), 0), (("08:00", "08:00"), 0), (("09:05", "08:30"), 35)]),
    "code_merge": ("merge_ranges", [(([(1, 3), (2, 4), (6, 8)],), [(1, 4), (6, 8)]), (([(5, 6), (1, 3), (3, 5)],), [(1, 6)]), (([],), [])]),
    "code_fix": ("median", [(([3, 1, 2],), 2), (([4, 1, 3, 2],), 2.5), (([1, 2],), 1.5)]),
}


def _thai_id_ok(s: str) -> bool:
    return len(s) == 13 and s.isdigit() and (11 - sum(int(s[i]) * (13 - i) for i in range(12)) % 11) % 10 == int(s[12])


def _num(a, pat):
    m = re.findall(pat, a)
    return m[-1].replace(",", "") if m else None


def auto_checks(t: str, a: str) -> dict:
    s = a.strip()
    if t in TESTS:
        m = re.search(r"```python\s*(.*?)```", a, re.S)
        if not m:
            return {"pass": False, "error": "no ```python block"}
        ns = {}
        try:
            exec(m.group(1), ns)       # model-written code, run only on this test machine
            fname, cases = TESTS[t]
            f = ns[fname]
            for args, want in cases:
                want = _thai_id_ok(args[0]) if want is None else want
                got = f(*args)
                if t == "code_merge":
                    got = [tuple(x) for x in got]
                if got != want and not (isinstance(want, float) and abs(float(got) - want) < 1e-9):
                    return {"pass": False, "error": f"{fname}{args} -> {got!r}, want {want!r}"}
            return {"pass": True}
        except Exception as e:
            return {"pass": False, "error": f"{type(e).__name__}: {e}"}
    if t == "doc_who":
        return {"pass": "มาลี" in s and "15" in s and ("ธันวาคม" in s or "ธ.ค." in s)}
    if t == "doc_money":
        v = _num(s, r"คำตอบ\s*[:：]\s*([\d,]+)")
        return {"pass": v == "6600", "found": v}
    if t == "math_power":
        v = _num(s, r"คำตอบ\s*[:：]\s*([\d,.]+)")
        return {"pass": v is not None and abs(float(v) - 243) < 0.01, "found": v}
    if t == "math_install":
        v = _num(s, r"คำตอบ\s*[:：]\s*([\d,.]+)")
        return {"pass": v is not None and abs(float(v) - 2382.3) < 0.051, "found": v}
    if t == "math_time":
        v = _num(s, r"คำตอบ\s*[:：]\s*([\d,.]+)")
        return {"pass": v is not None and abs(float(v) - 4.8) < 0.01, "found": v}
    if t == "math_class":
        v = _num(s, r"คำตอบ\s*[:：]\s*([\d,.]+)")
        return {"pass": v is not None and abs(float(v) - 85) < 0.01, "found": v}
    if t == "fmt_json":
        txt = re.sub(r"^```(?:json)?|```$", "", s, flags=re.M).strip()
        try:
            d = json.loads(txt)
            ok = isinstance(d, list) and sorted(x["price"] for x in d) == [2590, 16089, 26470] and all(isinstance(x["price"], int) and isinstance(x["name"], str) for x in d)
            return {"pass": ok}
        except Exception as e:
            return {"pass": False, "error": f"{type(e).__name__}"}
    if t == "fmt_lines":
        lines = [l.strip() for l in s.splitlines() if l.strip()]
        ok = len(lines) == 5 and all(l.startswith(f"{i}.") and l.endswith("ครับ") for i, l in enumerate(lines, 1))
        return {"pass": ok, "lines": len(lines)}
    if t == "fmt_yesno":
        return {"pass": s.strip(" .。") == "ใช่", "found": s[:20]}
    if t == "fmt_csv":
        lines = [l.strip() for l in s.splitlines() if l.strip()]
        return {"pass": lines == ["name,score", "ต้นกล้า,91", "ใบเตย,85", "มะลิ,72", "ภูผา,64"]}
    if t == "know_border":
        ok = {"สระแก้ว", "จันทบุรี", "ตราด", "สุรินทร์", "ศรีสะเกษ", "บุรีรัมย์", "อุบลราชธานี"}
        named = [p for p in ok if p in s]
        bad = [p for p in ("เชียงใหม่", "เชียงราย", "หนองคาย", "นครพนม", "มุกดาหาร", "เลย", "ตาก", "กาญจนบุรี", "นครราชสีมา") if p in s]
        return {"pass": len(named) >= 3 and not bad, "named": named, "wrong": bad}
    return {"pass": None}


def http(method, url, body=None, timeout=900):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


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
                     {"model": name, "messages": [{"role": "user", "content": t["prompt"]}], "max_tokens": 900, "temperature": 0.3})
            text = r["choices"][0]["message"]["content"]
            answers[label][t["id"]] = text
            auto[label][t["id"]] = auto_checks(t["id"], text)
        print(f"{label}: done", flush=True)
    for name, obj in (("answers", answers), ("auto", auto), ("key", key), ("tasks", TASKS)):
        (out / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
