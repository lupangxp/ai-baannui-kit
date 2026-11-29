#!/usr/bin/env bash
# ติดตั้ง AI บ้านนุ้ย Kit: ./install.sh   (ดูขั้นตอนอย่างเดียว: ./install.sh --dry-run)
set -euo pipefail
. "$(dirname "$0")/scripts/common.sh"
case "$OS" in
  Linux)  . "$KIT/scripts/install-linux.sh" ;;
  Darwin) . "$KIT/scripts/install-mac.sh" ;;
  *) die "ระบบ $OS ยังไม่รองรับ (รองรับ Linux + NVIDIA และ Mac Apple Silicon · Windows ยังไม่ได้ทดสอบ)" ;;
esac
echo "✓ ติดตั้งเสร็จ ต่อไป: ./start.sh"
