# Mac Apple Silicon: everything runs on the machine (Docker on Mac cannot use the GPU).
step "ตรวจเครื่อง"
[ "$ARCH" = "arm64" ] || die "Mac ต้องเป็นชิป Apple Silicon (M1 ขึ้นไป)"
check_python "Python ของ macOS เป็นรุ่นเก่า ติดตั้ง Homebrew แล้วสั่ง brew install python@3.12"
step "เตรียม Python"
run python3 -m venv "$KIT/.venv"
run "$KIT/.venv/bin/pip" install -q fastapi==0.115.12 uvicorn==0.34.2 httpx==0.28.1
step "โหลด llama.cpp $(ver llama_tag) สำหรับ Mac"
run mkdir -p "$KIT/bin"
run curl -fL "$(ver mac_tarball)" -o "$KIT/bin/llama.tar.gz"
run tar -xzf "$KIT/bin/llama.tar.gz" -C "$KIT/bin" --strip-components=1
run xattr -dr com.apple.quarantine "$KIT/bin"
step "ตรวจเครื่องและโหลดโมเดล"
run env KIT_MODELS="$KIT_MODELS" "$PY" -m kit.doctor --models "$KIT_MODELS"
step "ตั้งบริการ modelctl และหน้าแชต"
LA="$HOME/Library/LaunchAgents"
run mkdir -p "$LA"
for name in modelctl text; do
  P="$LA/com.aibaannui.$name.plist"
  if [ "$DRY" = 1 ]; then echo "+ write $P"; else
    sed -e "s#@KIT@#$KIT#g" -e "s#@PORT@#$KIT_PORT#g" -e "s#@TEXT_PORT@#$TEXT_PORT#g" -e "s#@MODELS@#$KIT_MODELS#g" \
      "$KIT/scripts/com.aibaannui.$name.plist" > "$P"; fi
done
echo "+ launchctl จะเปิดบริการตอน ./start.sh"
