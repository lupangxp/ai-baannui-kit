# ใช้ API ของ AI บ้านนุ้ย Kit

modelctl เปิด API แบบ OpenAI ที่ `http://127.0.0.1:8095/v1` ชื่อโมเดลคือชื่อใน `config/catalog.json` (เช่น `gemma4-12b`)
ทุกคำขอเปิดโมเดลให้เอง (ครั้งแรกรอเปิดราว 2–10 วินาที) และคืนเมื่อตอบเสร็จ

## curl
```bash
curl http://127.0.0.1:8095/v1/models
curl http://127.0.0.1:8095/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"gemma4-12b","messages":[{"role":"user","content":"สวัสดี"}]}'
```

## Python (OpenAI SDK)
```python
from openai import OpenAI
c = OpenAI(base_url="http://127.0.0.1:8095/v1", api_key="local")
r = c.chat.completions.create(model="gemma4-12b", messages=[{"role": "user", "content": "สรุปข่าวนี้ให้หน่อย ..."}])
print(r.choices[0].message.content)
```

## ถือโมเดลไว้ใช้นานๆ (lease)
สำหรับงานที่เรียกหลายครั้งติดกัน ให้เช่าไว้ก่อน โมเดลจะไม่ถูกปิดระหว่างนั้น
```bash
curl -X POST 'http://127.0.0.1:8095/models/gemma4-12b/acquire?ttl=900'        # → {"lease": "...", ...}
curl -X POST 'http://127.0.0.1:8095/models/gemma4-12b/renew?lease=ID&ttl=900'
curl -X POST 'http://127.0.0.1:8095/models/gemma4-12b/release?lease=ID'
curl http://127.0.0.1:8095/models                                              # สถานะทุกตัว
```
lease หมดเวลาเองถ้าโปรแกรมที่ถือไว้ตาย · ขอโมเดลอื่นระหว่างมีคนถือ → รอ (หรือ 409 ถ้า `wait=0`)

## ปัญหาที่เจอบ่อย
- `unavailable` ใน `/models` → ไฟล์โมเดลยังไม่ครบ สั่ง `.venv/bin/python -m kit.doctor` ใหม่ (โหลดต่อจากเดิม)
- เปิดโมเดลไม่ขึ้น → ดู `logs/<ชื่อโมเดล>.log`
- Linux: `docker: could not select device driver` → ยังไม่ได้ติดตั้ง NVIDIA Container Toolkit
