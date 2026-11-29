"""Refuse to publish private details. Exit 0 when clean, 1 with `path:line: rule` per hit.

    python tools/scrub_check.py [--words FILE] [paths ...]     scan these paths
    python tools/scrub_check.py [--words FILE] --git [repo]    scan what git would publish (tracked + untracked, not ignored); the default

Generic rules (home paths, LAN addresses, keys, tokens, e-mail) are built in. Words that are private to one machine (user names,
host names, internal service names) are NOT written in this repo: put one per line in `.scrub-private` at the repo root
(git-ignored) or pass --words FILE. Patterns are assembled from pieces so this file does not match itself."""
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RULES = {
    "home path": re.compile(r"/home/" + r"[a-z_][a-z0-9_-]*/", re.I),
    "mac home path": re.compile(r"/Users/" + r"[A-Za-z0-9_.-]+/"),
    "e-mail": re.compile(r"[A-Za-z0-9._%+-]+@(?:gmail|hotmail|outlook|yahoo|icloud)\.[a-z.]+", re.I),
    "API key": re.compile(r"sk-[A-Za-z0-9]{16,}"),
    "Hugging Face token": re.compile(r"hf_[A-Za-z0-9]{20,}"),
    "GitHub token": re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    "LAN address": re.compile(r"\b(?:192\." + r"168|10\.\d{1,3}|172\.(?:1[6-9]|2\d|3[01]))\.\d{1,3}\.\d{1,3}\b"),
    "local host name": re.compile(r"\b[a-z0-9-]+\.(?:lan|local|internal|home\.arpa)\b", re.I),
}
SKIP_DIRS = {".git", "__pycache__", ".venv", "node_modules", ".superpowers", ".pytest_cache", "models", "logs"}
SKIP_EXT = {".gguf", ".png", ".jpg", ".jpeg", ".mp4", ".zip", ".gz", ".pyc", ".ico", ".woff", ".woff2", ".ttf"}


def private_rules(words_file):
    f = Path(words_file) if words_file else ROOT / ".scrub-private"
    if not f.is_file():
        return {}
    words = [w.strip() for w in f.read_text().splitlines() if w.strip() and not w.startswith("#")]
    return {f"private word {i + 1}": re.compile(re.escape(w), re.I) for i, w in enumerate(words)}


def files(paths):
    for p in paths:
        p = Path(p)
        if p.is_file():
            yield p
            continue
        for f in sorted(p.rglob("*")):
            if f.is_file() and not (set(f.relative_to(p).parts[:-1]) & SKIP_DIRS) and f.suffix.lower() not in SKIP_EXT:
                yield f


def git_files(repo):
    out = subprocess.run(["git", "-C", str(repo), "ls-files", "-z", "--cached", "--others", "--exclude-standard"],
                         capture_output=True, text=True, check=True).stdout
    return [Path(repo) / f for f in out.split("\0") if f and Path(f).suffix.lower() not in SKIP_EXT and (Path(repo) / f).is_file()]


def scan(paths, rules):
    hits = []
    for f in files(paths):
        try:
            text = f.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for n, line in enumerate(text.splitlines(), 1):
            for rule, rx in rules.items():
                if rx.search(line):
                    hits.append(f"{f}:{n}: {rule}")
    return hits


def main(argv):
    words = None
    if "--words" in argv:
        i = argv.index("--words")
        words = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    rules = {**RULES, **private_rules(words)}
    if not argv or argv[0] == "--git":
        repo = argv[1] if len(argv) > 1 else ROOT
        hits = scan(git_files(repo), rules)
    else:
        hits = scan(argv, rules)
    print("\n".join(hits) if hits else "scrub: clean")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
