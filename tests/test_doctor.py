import subprocess

import pytest

from kit import doctor


class Run:
    def __init__(self, table):
        self.table = table

    def __call__(self, cmd, **kw):
        key = " ".join(cmd)
        for k, v in self.table.items():
            if key.startswith(k):
                if isinstance(v, Exception):
                    raise v
                return subprocess.CompletedProcess(cmd, 0, stdout=v, stderr="")
        raise FileNotFoundError(cmd[0])


def test_detect_parses_nvidia_smi():
    hw = doctor.detect(run=Run({"nvidia-smi": "NVIDIA GeForce RTX 4060, 8188\n"}), system="Linux")
    assert hw == {"platform": "linux-nvidia", "name": "NVIDIA GeForce RTX 4060", "mem_gb": pytest.approx(8.0, abs=0.01), "gpus": 1}


def test_detect_counts_two_gpus_uses_first():
    hw = doctor.detect(run=Run({"nvidia-smi": "RTX 3060, 12288\nRTX 3060, 12288\n"}), system="Linux")
    assert hw["gpus"] == 2 and hw["mem_gb"] == pytest.approx(12.0)


def test_detect_mac():
    hw = doctor.detect(run=Run({"sysctl -n hw.memsize": "25769803776\n", "sysctl -n machdep.cpu.brand_string": "Apple M6\n"}),
                       system="Darwin", machine="arm64")
    assert hw == {"platform": "mac", "name": "Apple M6", "mem_gb": 24.0, "gpus": 1}


def test_detect_linux_without_nvidia_refuses():
    with pytest.raises(doctor.DoctorError, match="NVIDIA"):
        doctor.detect(run=Run({}), system="Linux")


CATS = {"nvidia-8gb": {"mem_gb": 8, "platform": "linux-nvidia"}, "nvidia-12gb": {"mem_gb": 12, "platform": "linux-nvidia"},
        "nvidia-16gb": {"mem_gb": 16, "platform": "linux-nvidia"}, "mac-24gb": {"mem_gb": 24, "platform": "mac"}}


def test_pick_exact_card_no_warning():
    assert doctor.pick({"platform": "linux-nvidia", "mem_gb": 15.9, "gpus": 1}, CATS) == ("nvidia-16gb", None)


def test_pick_6gb_card_refuses():
    with pytest.raises(doctor.DoctorError, match="8GB"):
        doctor.pick({"platform": "linux-nvidia", "mem_gb": 6.0, "gpus": 1}, CATS)


def test_pick_24gb_card_uses_16gb_with_warning():
    name, warn = doctor.pick({"platform": "linux-nvidia", "mem_gb": 24.0, "gpus": 1}, CATS)
    assert name == "nvidia-16gb" and "ยังไม่ได้วัด" in warn


def test_pick_two_gpus_warns():
    name, warn = doctor.pick({"platform": "linux-nvidia", "mem_gb": 12.0, "gpus": 2}, CATS)
    assert name == "nvidia-12gb" and "ใบแรก" in warn


def test_pick_mac_16gb_warns():
    name, warn = doctor.pick({"platform": "mac", "mem_gb": 16.0, "gpus": 1}, CATS)
    assert name == "mac-24gb" and "ยังไม่ได้วัด" in warn


def test_budget_mac_is_part_of_ram():
    assert doctor.budget_gb({"platform": "mac", "mem_gb": 24.0}) == pytest.approx(16.8)
    assert doctor.budget_gb({"platform": "linux-nvidia", "mem_gb": 8.0}) == pytest.approx(7.5)


SHAPE = {"k_elements": 48 * 8 * 128, "v_elements": 48 * 8 * 128, "n_ctx_train": 131072}


def test_fit_context_stays_under_budget():
    ctx = doctor.fit_context(SHAPE, weights_gb=7.5, budget=10.0)
    assert ctx in doctor.CONTEXTS
    kv = doctor.kv_gb(SHAPE, ctx)
    assert 7.5 + kv + doctor.OVERHEAD_GB <= 10.0
    bigger = [c for c in doctor.CONTEXTS if c > ctx]
    assert not bigger or 7.5 + doctor.kv_gb(SHAPE, bigger[0]) + doctor.OVERHEAD_GB > 10.0


def test_fit_context_none_when_weights_do_not_fit():
    assert doctor.fit_context(SHAPE, weights_gb=9.8, budget=10.0) is None


def test_set_context_rewrites_flags():
    argv = ["x", "-c", "16384", "-ngl", "100"]
    out = doctor.set_context(argv, 8192)
    assert out[out.index("-c") + 1] == "8192" and out[-4:] == ["--cache-type-k", "q8_0", "--cache-type-v", "q8_0"]


def _fake_env(monkeypatch, tmp_path, free=10**13):
    import shutil as sh
    monkeypatch.setattr(doctor, "detect", lambda: {"platform": "linux-nvidia", "name": "RTX", "mem_gb": 16.0, "gpus": 1})
    monkeypatch.setattr(doctor, "hf_sizes", lambda url: 2**30)
    monkeypatch.setattr(doctor.shutil, "disk_usage", lambda p: sh._ntuple_diskusage(10**13, 0, free))


def test_main_reports_download_error_in_thai(monkeypatch, tmp_path, capsys):
    _fake_env(monkeypatch, tmp_path)
    def boom(*a, **k):
        raise doctor.dl.DownloadError("โหลด x ไม่สำเร็จ")
    monkeypatch.setattr(doctor.dl, "download", boom)
    assert doctor.main(["--models", str(tmp_path)]) == 1
    out = capsys.readouterr().out
    assert "✗" in out and "โหลด x ไม่สำเร็จ" in out


def test_main_refuses_when_disk_too_small(monkeypatch, tmp_path, capsys):
    _fake_env(monkeypatch, tmp_path, free=2**30)
    called = []
    monkeypatch.setattr(doctor.dl, "download", lambda *a, **k: called.append(1))
    assert doctor.main(["--models", str(tmp_path)]) == 1
    assert "ดิสก์" in capsys.readouterr().out and not called


def test_main_unknown_catalog(monkeypatch, tmp_path, capsys):
    _fake_env(monkeypatch, tmp_path)
    assert doctor.main(["--catalog", "nope", "--models", str(tmp_path)]) == 1
    assert "nope" in capsys.readouterr().out


def test_main_network_down_is_thai(monkeypatch, tmp_path, capsys):
    _fake_env(monkeypatch, tmp_path)
    import urllib.error
    def down(url):
        raise urllib.error.URLError("no route")
    monkeypatch.setattr(doctor, "hf_sizes", down)
    assert doctor.main(["--dry-run", "--models", str(tmp_path)]) == 1
    assert "Hugging Face" in capsys.readouterr().out


def test_main_says_already_there_for_complete_files(monkeypatch, tmp_path, capsys):
    _fake_env(monkeypatch, tmp_path)
    monkeypatch.setattr(doctor.dl, "download", lambda *a, **k: None)
    monkeypatch.setattr(doctor.kvcalc, "read_shape", lambda p: {"k_elements": 1024, "v_elements": 1024, "n_ctx_train": 8192})
    for f in ("gemma-4-12b/gemma-4-12b-it-qat-q4_0.gguf", "gemma-4-12b/gemma-4-12B-it-qat-assistant-MTP-Q8_0.gguf"):
        (tmp_path / f).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / f).write_bytes(b"x" * 10)
    monkeypatch.setattr(doctor, "hf_sizes", lambda url: 10)
    doctor.main(["--catalog", "nvidia-12gb", "--models", str(tmp_path), "--config", str(tmp_path / "cfg")])
    assert (tmp_path / "cfg" / "hardware.json").is_file()
    out = capsys.readouterr().out
    assert "มีแล้ว gemma-4-12b-it-qat-q4_0.gguf" in out and "โหลด gemma-4-12b-it-qat-q4_0.gguf" not in out
