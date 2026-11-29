import json
from pathlib import Path

import pytest

CAT = Path(__file__).resolve().parents[1] / "catalogs"
FILES = sorted(CAT.glob("*.json"))


def test_four_catalogs_exist():
    assert {f.stem for f in FILES} == {"nvidia-8gb", "nvidia-12gb", "nvidia-16gb", "mac-24gb"}


@pytest.mark.parametrize("f", FILES, ids=lambda f: f.stem)
def test_every_entry_has_license_source_and_files(f):
    cat = json.loads(f.read_text())["models"]
    assert cat
    for name, e in cat.items():
        assert e["license"] in {"Apache-2.0", "MIT", "Gemma"}, name
        assert e["source_url"].startswith("https://huggingface.co/"), name
        assert e["files"] and all(x["url"].startswith("https://huggingface.co/") and x["path"].startswith("{models}/") for x in e["files"])
        assert set(e["requires"]) == {x["path"] for x in e["files"]}
        assert e["argv"][0] == "{llama}"


@pytest.mark.parametrize("f", FILES, ids=lambda f: f.stem)
def test_catalog_ports_unique_and_local(f):
    cat = json.loads(f.read_text())["models"]
    ports = [e["port"] for e in cat.values()]
    assert len(ports) == len(set(ports)) and all(8301 <= p < 8400 for p in ports)
    for e in cat.values():
        a = e["argv"]
        assert a[a.index("--host") + 1] == "127.0.0.1"
        assert a[a.index("--port") + 1] == str(e["port"])
        assert e["health_url"] == f"http://127.0.0.1:{e['port']}/health"


@pytest.mark.parametrize("f", FILES, ids=lambda f: f.stem)
def test_catalog_has_default_and_mem(f):
    d = json.loads(f.read_text())
    assert d["default"] in d["models"] and d["mem_gb"] > 0
