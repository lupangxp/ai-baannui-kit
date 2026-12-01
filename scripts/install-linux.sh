# Linux + NVIDIA: modelctl on the host (systemd --user), llama-server from the pinned CUDA image, chat page in Docker.
step "ตรวจเครื่อง"
need nvidia-smi "ไม่เจอไดรเวอร์ NVIDIA (nvidia-smi) ติดตั้งไดรเวอร์การ์ดจอก่อน"
need docker "ไม่เจอ Docker ติดตั้ง Docker Engine ก่อน"
docker info >/dev/null 2>&1 || die "ผู้ใช้นี้ยังสั่ง Docker ไม่ได้: sudo usermod -aG docker \$USER แล้วออกจากระบบ-เข้าใหม่"
need nvidia-ctk "ไม่เจอ NVIDIA Container Toolkit (nvidia-ctk) ติดตั้งก่อน Docker ถึงจะใช้การ์ดจอได้"
check_python "Ubuntu 24.04 มี 3.12 อยู่แล้ว: sudo apt install python3"
python3 -c 'import ensurepip' >/dev/null 2>&1 || die "Python ยังสร้าง venv ไม่ได้: sudo apt install python3-venv"
step "เตรียม Python"
run python3 -m venv "$KIT/.venv"
run "$KIT/.venv/bin/pip" install -q fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1
step "โหลด llama.cpp $(ver llama_tag)"
run docker pull "$(ver image)"
step "ตรวจเครื่องและโหลดโมเดล"
DOC_ARGS=(--models "$KIT_MODELS"); [ "$IMG" = 1 ] && DOC_ARGS+=(--image)
run env KIT_MODELS="$KIT_MODELS" "$PY" -m kit.doctor "${DOC_ARGS[@]}"
step "ตั้ง modelctl เป็นบริการ"
UNIT="$HOME/.config/systemd/user/kit-modelctl.service"
run mkdir -p "$(dirname "$UNIT")"
if [ "$DRY" = 1 ]; then echo "+ write $UNIT"; else
  sed -e "s#@KIT@#$KIT#g" -e "s#@PORT@#$KIT_PORT#g" -e "s#@MODELS@#$KIT_MODELS#g" "$KIT/scripts/kit-modelctl.service" > "$UNIT"; fi
run systemctl --user daemon-reload
run systemctl --user enable kit-modelctl.service
step "สร้างหน้าแชต"
run docker compose -f "$KIT/docker-compose.yml" build
if [ "$IMG" = 1 ]; then
  step "สร้างตัวทำรูป (ครั้งแรกโหลด PyTorch ราว 5GB ใช้เวลาหลายนาที)"
  run docker build -f "$KIT/image/Dockerfile" -t kit-image-model:1 "$KIT"
  run docker compose -f "$KIT/docker-compose.yml" --profile image build image
fi
