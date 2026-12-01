# AI บ้านนุ้ย Kit · แชต AI ใช้เองที่บ้าน

เครื่องมือ AI ที่รันบนเครื่องของคุณเอง ไม่ส่งข้อมูลออกอินเทอร์เน็ต · ตอนที่ 1: **ข้อความ** (หน้าแชตภาษาไทย + API แบบ OpenAI)
จากช่อง YouTube **AI บ้านนุ้ย** — ลองใช้ AI กับงานจริงบนเครื่องที่บ้าน แล้ววัดผลให้ดู ไม่เดาตัวเลข

## ติดตั้ง 3 ขั้น

```bash
git clone https://github.com/lupangxp/ai-baannui-kit && cd ai-baannui-kit
./install.sh        # ตรวจเครื่อง เลือกโมเดลที่พอดี แล้วโหลด (ดูก่อนได้: ./install.sh --dry-run)
./start.sh          # เปิดแล้วเข้า http://127.0.0.1:8200
```
ปิด: `./stop.sh` · ทุกอย่างเปิดแค่ในเครื่อง (127.0.0.1) คนอื่นในวงแลนเข้าไม่ได้

**ต้องมีก่อน**
- Linux + การ์ด NVIDIA 8GB ขึ้นไป: ไดรเวอร์ NVIDIA, Docker, NVIDIA Container Toolkit, Python 3.11+
- Mac ชิป Apple Silicon (M1 ขึ้นไป): Python 3.11+ (ไม่ต้องใช้ Docker เพราะ Docker บน Mac ใช้ชิปกราฟิกไม่ได้)
- Windows: **ยังไม่ได้ทดสอบ**

## เครื่องไหนได้โมเดลอะไร (วัดจริง)

โจทย์ไทยเดียวกัน ตอบ 400 token 3 รอบ เอาค่ากลาง · llama.cpp b12464 ทุกเครื่อง · วัด 28–29 พ.ย. 2569

| ชุด | โมเดล | ความเร็ว (token/วิ) | VRAM ที่ใช้ | context | วัดบน |
|---|---|---|---|---|---|
| การ์ด 8GB | **Gemma 4 E4B** (ตัวเริ่มต้น) | 176.5 | 4.0 GB | 64k | RTX 5080 * |
| การ์ด 8GB | Qwen3.5 9B | 149.2 | 6.2 GB | 64k | RTX 5080 * |
| การ์ด 12GB | **Gemma 4 12B + MTP** | 164.7 | 8.4 GB | 16k | RTX 5080 * |
| การ์ด 16GB | **Gemma 4 12B + MTP** (ตัวเริ่มต้น) | 164.7 | 8.4 GB | 16k | RTX 5080 16GB |
| การ์ด 16GB | Gemma 4 26B-A4B | 180.8 | 14.4 GB | 4k | RTX 5080 16GB |
| Mac 24GB | **Gemma 4 26B-A4B** (ตัวเริ่มต้น) | 50.6 | ไฟล์ 13.4 GB | 8k | Mac mini M6 24GB |
| Mac 24GB | Gemma 4 12B + MTP | 30.7 | ไฟล์ 6.9 GB | 16k | Mac mini M6 24GB |

\* เราไม่มีการ์ด 8GB / 12GB จริง: ตัวเลข VRAM ยืนยันว่า **ใส่การ์ดขนาดนั้นได้** ส่วนความเร็ววัดบน RTX 5080 การ์ดเล็กจริงจะช้ากว่านี้
ผลดิบ: [bench/results](bench/results) · วัดเองได้: `.venv/bin/python bench/bench.py out.json`

- **MTP** = ตัวช่วยเดาคำล่วงหน้า โมเดลหลักตรวจทุกคำ คำตอบเหมือนเดิมแต่เร็วขึ้น (บน 5080 เร็วขึ้นราวเท่าตัว บน Mac ช่วยน้อยกว่า)
- **26B-A4B** เป็นแบบ MoE: มี 26B แต่ใช้จริงครั้งละ 4B เลยเร็ว แต่กินหน่วยความจำมาก context จึงเหลือน้อยบนการ์ด 16GB
- เครื่องที่ไม่อยู่ในตาราง (การ์ด 24GB, Mac 16/36GB, การ์ด 2 ใบ): `doctor` เลือกชุดที่ใกล้ที่สุดและเตือนว่ายังไม่ได้วัด · การ์ดต่ำกว่า 8GB ยังไม่รองรับ

## เปลี่ยนโมเดล / ตรวจเครื่องใหม่
```bash
.venv/bin/python -m kit.doctor --dry-run              # ดูว่าเครื่องนี้จะได้อะไร
.venv/bin/python -m kit.doctor --catalog nvidia-8gb   # บังคับใช้ชุดอื่น
```
รายชื่อโมเดลแต่ละชุดอยู่ใน [catalogs/](catalogs) แก้ได้เอง (คำสั่งเปิด llama-server ทั้งหมดอยู่ในไฟล์)

## ใช้กับโปรแกรมอื่น (API แบบ OpenAI)
ดู [HELP.md](HELP.md) — `http://127.0.0.1:8095/v1` ใช้กับ OpenAI SDK, ตัวช่วยเขียนโค้ด หรือแอปที่ตั้ง base URL ได้

## ข้างในทำงานยังไง
```
หน้าแชต :8200 ──▶ modelctl :8095 ──เปิดเมื่อมีคนใช้──▶ llama-server (โมเดลเดียวต่อครั้ง)
                    └─ ไม่มีใครใช้ → ปิดเอง คืนหน่วยความจำ
```
- **modelctl** เปิดโมเดลเมื่อมีคนเรียก และปิดเมื่อไม่มีใครใช้ (ระบบเช่าโมเดล: lease) ขอโมเดลอื่นจะปิดตัวเดิมก่อน
- **llama.cpp** ล็อกรุ่น b12464 ทุกเครื่อง: Linux ใช้ Docker image ทางการ (CUDA), Mac ใช้ไฟล์ release ทางการ (Metal) — [kit/versions.json](kit/versions.json)

## โมเดลและสัญญาอนุญาต
ทุกโมเดลใช้เชิงพาณิชย์ได้ · โหลดจาก Hugging Face โดยไม่ต้องล็อกอิน

| โมเดล | ไฟล์จาก | สัญญาอนุญาต |
|---|---|---|
| Gemma 4 E4B / 12B / 26B-A4B (QAT Q4_0) | [google](https://huggingface.co/google) (ทางการ) | Apache-2.0 |
| ตัวช่วย MTP ของ Gemma 4 12B (Q8_0) | [Janvitos](https://huggingface.co/Janvitos/gemma-4-12B-it-qat-assistant-MTP-Q8_0-GGUF) | Apache-2.0 |
| Qwen3.5 9B (IQ4_XS) | [unsloth](https://huggingface.co/unsloth/Qwen3.5-9B-GGUF) | Apache-2.0 |

โค้ดใน repo นี้: [MIT](LICENSE)

## ทำรูป (ตอนที่ 2 · Linux + NVIDIA 16GB เท่านั้น)

```bash
./install.sh --image      # โหลดเพิ่มราว 16GB + สร้างตัวทำรูป (ครั้งแรกใช้เวลาหลายนาที)
./start.sh                # หน้าทำรูป: http://127.0.0.1:8201
```
หน้าเดียว: พิมพ์ prompt · แนบรูปอ้างอิง 1–4 รูป (1 รูป = แก้รูป, 2–4 รูป = รวมรูป เช่น ห้อง + คน + สัตว์ + ของ ใน prompt เดียว) · เลือก LoRA · รูปเก็บในโฟลเดอร์ `images/`

| ของ | ไฟล์จาก | สัญญาอนุญาต |
|---|---|---|
| FLUX.2 Klein 4B | [black-forest-labs](https://huggingface.co/black-forest-labs/FLUX.2-klein-4B) (ทางการ) | Apache-2.0 |
| LoRA ลบฉากหลัง | [fal](https://huggingface.co/fal/flux-2-klein-4B-background-remove-lora) | Apache-2.0 |
| LoRA ต้นฉบับยุคกลาง | [stephenbtl](https://huggingface.co/stephenbtl/marginalia-drolleries-klein-4b-lora) | Apache-2.0 |
| LoRA ตำนาน นามธรรม | [kasimakpinar](https://huggingface.co/kasimakpinar/mythograph-atelier-flux2-klein-lora) | Apache-2.0 |

วัดบน RTX 5080 16GB: การ์ดใช้สูงสุด 14.2GB · รูป 1024×1024 ราว 4 วินาทีหลังโหลดโมเดล (รวมสี่รูปอ้างอิง 1344×768 ราว 14 วินาที) · **ยังไม่ได้ทดสอบ** การ์ด 8/12GB, Mac, Windows
ข้อจำกัด: เขียนข้อความไทยในรูปไม่ได้ · เวลาแก้รูป โมเดลเปลี่ยนหน้าคนได้ · แชตกับทำรูปใช้การ์ดพร้อมกันไม่ได้ ตัวที่ไม่ได้ใช้จะถูกปิดให้เอง

## ตอนต่อไป
วิดีโอ (ทีละตอน บนโครงเดียวกันนี้)

## ตรวจโมเดลก่อนใช้

```bash
python3 tools/model_check.py โมเดล.gguf --repo เจ้าของ/ชื่อ-repo --base ผู้สร้าง/ชื่อโมเดล
```

ใส่โฟลเดอร์ได้ด้วย ต้องมีแค่ Python เครื่องมืออ่านไฟล์อย่างเดียว ไม่รันอะไรในไฟล์ และตรวจ 5 อย่าง:

1. ชื่อ repo มีคำเสี่ยงไหม (uncensored, abliterated, cyber ฯลฯ)
2. SHA256 ตรงกับไฟล์บน Hugging Face ไหม
3. มีข้อมูลต่อท้ายส่วนของโมเดลไหม
4. แม่แบบแชตในไฟล์มีคำสั่งแปลก หรือต่างจากของผู้สร้างไหม
5. มีไฟล์ pickle หรือโค้ดแถม (trust_remote_code) ไหม

ผ่าน = ไม่พบกลโกงที่รู้จัก **ไม่ได้แปลว่าปลอดภัยร้อยเปอร์เซ็นต์** และคำสั่งที่ AI บอกให้ก๊อปไปรัน ต้องอ่านเองทุกครั้ง
