# Shared by install/start/stop. DRY=1 prints each command instead of running it.
KIT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OS="${KIT_OS:-$(uname -s)}"
ARCH="${KIT_ARCH:-$(uname -m)}"
KIT_PORT="${KIT_PORT:-8095}"
TEXT_PORT="${TEXT_PORT:-8200}"
IMAGE_PORT="${IMAGE_PORT:-8201}"
KIT_MODELS="${KIT_MODELS:-$HOME/ai-baannui/models}"
DRY=0
IMG=0
for a in "$@"; do [ "$a" = "--dry-run" ] && DRY=1; [ "$a" = "--image" ] && IMG=1; done
step() { echo "== $*"; }
run() { if [ "$DRY" = 1 ]; then echo "+ $*"; else "$@"; fi; }
die() { echo "✗ $*"; exit 1; }
need() { command -v "$1" >/dev/null 2>&1 || die "$2"; }
ver() { sed -n "s/.*\"$1\": *\"\([^\"]*\)\".*/\1/p" "$KIT/kit/versions.json"; }
PY="$KIT/.venv/bin/python"
check_python() {   # $1 = hint shown when python3 is too old
  command -v python3 >/dev/null 2>&1 || die "ไม่เจอ python3 · $1"
  python3 -c 'import sys; sys.exit(0 if sys.version_info >= (3, 11) else 1)' || die "ต้องใช้ Python 3.11 ขึ้นไป · $1"
}
has_image() { [ -f "$KIT/config/catalog.json" ] && [[ "$(<"$KIT/config/catalog.json")" == *'"flux2-klein-4b"'* ]]; }   # --image was installed
