"""Download one model file with resume. The final name appears only when the file is complete."""
import errno
import urllib.request
from pathlib import Path


class DownloadError(RuntimeError):
    pass


def download(url: str, dest: Path, size: int | None = None, progress=None) -> Path:
    dest = Path(dest)
    if dest.is_file() and (size is None or dest.stat().st_size == size):
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have == size:      # finished before an interrupted rename
        part.replace(dest)
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "ai-baannui-kit/0.1", **({"Range": f"bytes={have}-"} if have else {})})
    try:
        with urllib.request.urlopen(req, timeout=60) as r:
            mode = "ab" if have and r.status == 206 else "wb"
            if mode == "wb":
                have = 0
            with open(part, mode) as f:
                while chunk := r.read(1 << 20):
                    f.write(chunk)
                    have += len(chunk)
                    if progress:
                        progress(have, size)
    except OSError as e:
        if getattr(e, "errno", None) == errno.ENOSPC:
            raise DownloadError(f"ดิสก์เต็มระหว่างโหลด {dest.name} ลบไฟล์ที่ไม่ใช้แล้วสั่งใหม่ (จะโหลดต่อจากเดิม)") from e
        raise DownloadError(f"โหลด {dest.name} ไม่สำเร็จ ({e}) สั่งใหม่จะโหลดต่อจากเดิม") from e
    if size is not None and part.stat().st_size != size:
        raise DownloadError(f"{dest.name} ได้ {part.stat().st_size:,} ไบต์ จาก {size:,} ยังไม่ครบ สั่งใหม่จะโหลดต่อจากเดิม")
    part.replace(dest)
    return dest
