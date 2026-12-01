#!/usr/bin/env bash
# ปิดหน้าแชต modelctl และโมเดลที่เปิดค้าง
set -uo pipefail
. "$(dirname "$0")/scripts/common.sh"
if [ "$OS" = "Darwin" ]; then
  for n in text modelctl; do run launchctl unload "$HOME/Library/LaunchAgents/com.aibaannui.$n.plist"; done
  run pkill -f "$KIT/bin/llama-server"
else
  run docker compose -f "$KIT/docker-compose.yml" --profile image down
  run docker rm -f kit-text kit-image
  run systemctl --user stop kit-modelctl.service
  if [ "$DRY" = 1 ]; then echo "+ docker rm -f \$(docker ps -q --filter name=kit-llama- --filter name=kit-image-)"; else
    ids=$(docker ps -q --filter name=kit-llama- --filter name=kit-image-); [ -n "$ids" ] && docker rm -f $ids; fi
fi
echo "✓ ปิดแล้ว"
