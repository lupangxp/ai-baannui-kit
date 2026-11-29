import subprocess
import sys
import tempfile
from pathlib import Path

TOOL = Path(__file__).resolve().parents[1] / "tools" / "scrub_check.py"
WORD = "zorblatquux"          # a made-up private word: the real ones live only in an untracked file on the owner's machine


def run(*args, words=None, tmp=None):
    cmd = [sys.executable, str(TOOL), *map(str, args)]
    if words is not None:
        f = Path(tempfile.mkdtemp()) / "private-words.txt"      # outside the scanned folder
        f.write_text("\n".join(words) + "\n")
        cmd += ["--words", str(f)]
    return subprocess.run(cmd, capture_output=True, text=True)


def test_scrub_flags_private_word_from_list(tmp_path):
    (tmp_path / "a.py").write_text(f"x = 1\nP = '/srv/{WORD}/model'\n")
    r = run(tmp_path / "a.py", words=[WORD], tmp=tmp_path)
    assert r.returncode == 1 and "a.py:2" in r.stdout


def test_scrub_flags_keys_and_lan(tmp_path):
    (tmp_path / "b.md").write_text("token hf_" + "A" * 24 + "\nhost " + "192." + "168.1.5\n")
    r = run(tmp_path / "b.md")
    assert r.returncode == 1 and "b.md:1" in r.stdout and "b.md:2" in r.stdout


def test_scrub_flags_any_home_path(tmp_path):
    (tmp_path / "c.sh").write_text("cd /home/" + "someone/stack\n")
    assert run(tmp_path / "c.sh").returncode == 1


def test_scrub_passes_clean_tree(tmp_path):
    (tmp_path / "README.md").write_text("hello\n")
    assert run(tmp_path).returncode == 0


def test_scrub_skips_git_dir(tmp_path):
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "config").write_text(f"/srv/{WORD}\n")
    assert run(tmp_path, words=[WORD], tmp=tmp_path).returncode == 0


def test_scrub_git_mode_skips_ignored_files(tmp_path):
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("notes/\nprivate-words.txt\n")
    (tmp_path / "notes").mkdir()
    (tmp_path / "notes" / "plan.md").write_text(WORD + "\n")
    assert run("--git", tmp_path, words=[WORD], tmp=tmp_path).returncode == 0
    (tmp_path / "bad.md").write_text(WORD + "\n")
    r = run("--git", tmp_path, words=[WORD], tmp=tmp_path)
    assert r.returncode == 1 and "bad.md:1" in r.stdout


def test_tool_holds_no_word_from_the_local_private_list():
    words_file = TOOL.parents[1] / ".scrub-private"
    words = [w.strip().lower() for w in words_file.read_text().splitlines() if w.strip() and not w.startswith("#")] if words_file.is_file() else []
    text = TOOL.read_text().lower()
    assert not [w for w in words if w in text]
