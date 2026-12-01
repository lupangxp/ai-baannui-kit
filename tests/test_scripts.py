import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def stubs(tmp_path, names, custom=None):
    """Fake commands first (never write through a symlink to a real tool), then links to the basic tools."""
    b = tmp_path / "stubbin"
    b.mkdir(exist_ok=True)
    for n in names:
        (b / n).write_text("#!/bin/sh\necho stub-$0 \"$@\"\n")
        (b / n).chmod(0o755)
    for n, body in (custom or {}).items():
        (b / n).write_text("#!/bin/sh\n" + body + "\n")
        (b / n).chmod(0o755)
    for n in ("sed", "dirname", "uname", "python3", "mkdir", "env", "cat"):
        if not (b / n).exists():
            (b / n).symlink_to(shutil.which(n))
    return b


def run(script, tmp_path, os_name, arch="x86_64", tools=(), *args, custom=None):
    b = stubs(tmp_path, tools, custom)
    env = {"HOME": str(tmp_path), "PATH": str(b), "KIT_OS": os_name, "KIT_ARCH": arch}
    return subprocess.run([shutil.which("bash"), str(ROOT / script), "--dry-run", *args], capture_output=True, text=True, env=env, cwd=ROOT)


def test_install_dry_run_linux_lists_steps(tmp_path):
    r = run("install.sh", tmp_path, "Linux", tools=["nvidia-smi", "docker", "nvidia-ctk"])
    assert r.returncode == 0, r.stdout + r.stderr
    out = r.stdout
    assert "docker pull ghcr.io/ggml-org/llama.cpp:server-cuda-b12464" in out
    assert "kit.doctor" in out and "systemctl --user" in out and "docker compose" in out


def test_install_refuses_without_nvidia_smi(tmp_path):
    r = run("install.sh", tmp_path, "Linux", tools=["docker"])
    assert r.returncode != 0 and "NVIDIA" in r.stdout + r.stderr


def test_install_refuses_without_container_toolkit(tmp_path):
    r = run("install.sh", tmp_path, "Linux", tools=["nvidia-smi", "docker"])
    assert r.returncode != 0 and "Container Toolkit" in r.stdout + r.stderr


def test_install_dry_run_mac(tmp_path):
    r = run("install.sh", tmp_path, "Darwin", arch="arm64", tools=["curl"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "llama-b12464-bin-macos-arm64.tar.gz" in r.stdout and "launchctl" in r.stdout and "kit.doctor" in r.stdout


def test_install_refuses_intel_mac(tmp_path):
    r = run("install.sh", tmp_path, "Darwin", arch="x86_64")
    assert r.returncode != 0 and "Apple Silicon" in r.stdout + r.stderr


def test_start_prints_url(tmp_path):
    r = run("start.sh", tmp_path, "Linux", tools=["docker"])
    assert r.returncode == 0, r.stdout + r.stderr
    assert "http://127.0.0.1:8200" in r.stdout


def test_stop_removes_kit_containers(tmp_path):
    r = run("stop.sh", tmp_path, "Linux", tools=["docker"])
    assert r.returncode == 0 and "name=kit-llama-" in r.stdout and "kit-text" in r.stdout


def test_install_refuses_old_python(tmp_path):
    r = run("install.sh", tmp_path, "Linux", tools=["nvidia-smi", "docker", "nvidia-ctk"],
            custom={"python3": 'case "$*" in *version_info*) exit 1;; esac; exit 0'})
    assert r.returncode != 0 and "3.11" in r.stdout + r.stderr


def test_install_refuses_python_without_venv(tmp_path):
    r = run("install.sh", tmp_path, "Linux", tools=["nvidia-smi", "docker", "nvidia-ctk"],
            custom={"python3": 'case "$*" in *ensurepip*) exit 1;; esac; exit 0'})
    assert r.returncode != 0 and "python3-venv" in r.stdout + r.stderr


def test_install_refuses_when_docker_needs_sudo(tmp_path):
    r = run("install.sh", tmp_path, "Linux", tools=["nvidia-smi", "nvidia-ctk"],
            custom={"docker": '[ "$1" = info ] && exit 1; exit 0'})
    assert r.returncode != 0 and "usermod -aG docker" in r.stdout + r.stderr


def test_mac_refuses_old_python(tmp_path):
    r = run("install.sh", tmp_path, "Darwin", arch="arm64", tools=["curl"],
            custom={"python3": 'case "$*" in *version_info*) exit 1;; esac; exit 0'})
    assert r.returncode != 0 and "brew install python" in r.stdout + r.stderr


def test_start_shows_image_url_only_when_installed(tmp_path):
    assert "ทำรูป:" not in run("start.sh", tmp_path, "Linux", tools=["docker"]).stdout
