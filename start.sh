#!/usr/bin/env bash
# เปิด modelctl + หน้าแชต แล้วเข้า http://127.0.0.1:8200
set -euo pipefail
. "$(dirname "$0")/scripts/common.sh"
run mkdir -p "$KIT/logs"
if [ "$OS" = "Darwin" ]; then
  for n in modelctl text; do run launchctl load -w "$HOME/Library/LaunchAgents/com.aibaannui.$n.plist"; done
else
  run systemctl --user start kit-modelctl.service
  PROFILE=(); has_image && PROFILE=(--profile image)
  run env KIT_PORT="$KIT_PORT" TEXT_PORT="$TEXT_PORT" IMAGE_PORT="$IMAGE_PORT" docker compose -f "$KIT/docker-compose.yml" "${PROFILE[@]}" up -d
fi
echo "✓ เปิดแล้ว: http://127.0.0.1:$TEXT_PORT  (API: http://127.0.0.1:$KIT_PORT/v1)"
if [ "$OS" != "Darwin" ] && has_image; then echo "  ทำรูป: http://127.0.0.1:$IMAGE_PORT"; fi
