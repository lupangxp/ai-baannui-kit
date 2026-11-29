import json
import shutil
import subprocess
from pathlib import Path

import pytest

JS = Path(__file__).resolve().parents[1] / "text" / "static" / "app.js"


@pytest.mark.skipif(not shutil.which("node"), reason="needs node")
def test_markdown_escapes_html_and_bolds():
    code = ("const s=require('fs').readFileSync(%s,'utf8');const f=new Function(s.match(/function md[\\s\\S]*?\\n}\\n/)[0]+';return md;')();"
            "console.log(JSON.stringify(f('**หนา** <img src=x onerror=1>\\n- ข้อ')))") % json.dumps(str(JS))
    out = json.loads(subprocess.run(["node", "-e", code], capture_output=True, text=True, check=True).stdout)
    assert "<b>หนา</b>" in out and "<img" not in out and "&lt;img" in out and "• ข้อ" in out
