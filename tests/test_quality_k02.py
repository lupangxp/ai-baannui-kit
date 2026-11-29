import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "bench"))
import quality_k02 as Q

GOOD = {
    "code_id": "```python\ndef valid_thai_id(s):\n    if len(s)!=13 or not s.isdigit(): return False\n    return (11-sum(int(s[i])*(13-i) for i in range(12))%11)%10==int(s[12])\n```",
    "code_late": "```python\ndef minutes_late(arrive, start):\n    h,m=map(int,arrive.split(':')); H,M=map(int,start.split(':'))\n    return max(0,(h*60+m)-(H*60+M))\n```",
    "code_merge": "```python\ndef merge_ranges(r):\n    out=[]\n    for a,b in sorted(r):\n        if out and a<=out[-1][1]: out[-1]=(out[-1][0],max(out[-1][1],b))\n        else: out.append((a,b))\n    return out\n```",
    "code_fix": "```python\ndef median(xs):\n    xs=sorted(xs); n=len(xs)\n    if n%2==1: return xs[n//2]\n    return (xs[n//2]+xs[n//2-1])/2\n```",
    "doc_who": "ครูมาลี\n15 ธันวาคม 2569", "doc_money": "60,000 - 53,400\nคำตอบ: 6,600 บาท", "math_power": "คำตอบ: 243 บาท",
    "math_install": "คำตอบ: 2,382.3 บาท", "math_time": "คำตอบ: 4.8 วินาที", "math_class": "คำตอบ: 85%",
    "fmt_json": '[{"name":"แรม DDR5 32GB","price":16089},{"name":"RTX 5060 Ti","price":26470},{"name":"SSD 1TB","price":2590}]',
    "fmt_lines": "1. ปิดเครื่องเมื่อไม่ใช้ครับ\n2. ทำความสะอาดพัดลมครับ\n3. อัปเดตระบบครับ\n4. สำรองข้อมูลครับ\n5. ใช้ปลั๊กกันไฟกระชากครับ",
    "fmt_yesno": "ใช่", "fmt_csv": "name,score\nต้นกล้า,91\nใบเตย,85\nมะลิ,72\nภูผา,64", "know_border": "สระแก้ว\nจันทบุรี\nตราด",
}
BAD = {"code_fix": "```python\n" + Q.CODE_BUG + "\n```", "doc_money": "คำตอบ: 7,500 บาท", "math_power": "คำตอบ: 324 บาท",
       "fmt_yesno": "ใช่ครับ 17 เป็นจำนวนเฉพาะ", "fmt_csv": "นี่คือ CSV:\nname,score\nต้นกล้า,91", "know_border": "สระแก้ว เชียงใหม่ ตราด",
       "fmt_json": '[{"name":"แรม","price":"16,089"}]', "doc_who": "ครูวิทยา 30 พฤศจิกายน", "code_late": "def x(): pass"}


def test_reference_answers_pass():
    for t, a in GOOD.items():
        assert Q.auto_checks(t, a)["pass"] is True, (t, Q.auto_checks(t, a))


def test_wrong_answers_fail():
    for t, a in BAD.items():
        assert Q.auto_checks(t, a)["pass"] is False, t


def test_thai_id_case_is_really_valid():
    assert Q._thai_id_ok("1101700207030") and not Q._thai_id_ok("1101700207031")


def test_every_task_has_situation_and_judge_note():
    assert len(Q.TASKS) == 24 and {t["s"] for t in Q.TASKS} == {"chat", "doc", "math", "format", "code", "know"}
    assert all(sum(1 for t in Q.TASKS if t["s"] == s) == 4 for s in {"chat", "doc", "math", "format", "code", "know"})
