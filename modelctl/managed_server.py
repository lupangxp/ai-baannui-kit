"""Start a local model server on demand and stop it when the last user is done.

acquire()/release() are refcounted so overlapping users share one server. A server that is
already healthy when acquire() is called (started by someone else) is used as is and never
stopped. If it can't be started, acquire() returns False and the caller falls back.

llama-server still answers /health after CUDA init fails: it ignores --gpu-layers and loads
the weights on CPU. A start whose argv asked for GPU layers is stopped and retried when the
log shows that failure, and it is not left running on CPU.
"""
import atexit
import subprocess
import sys
import threading
import time
from pathlib import Path

import httpx

# First start plus two retries. A third CUDA init failure stops the process.
_GPU_START_ATTEMPTS = 3
_GPU_LAYER_FLAGS = {"-ngl", "--gpu-layers", "--n-gpu-layers"}
_CUDA_FAIL_MARKERS = ("failed to initialize CUDA", "no usable GPU found")


class ManagedServer:
    def __init__(self, name, health_url, command, log_path, start_timeout=180.0, enabled=True, cwd=None,
                 persist=False, health_ready=None):
        """command: callable -> argv list, or None when this machine can't start the server.

        persist: leave the process up after the last release. The caller stops it with force_stop.
        health_ready: JSON fields that must match before /health counts. HTTP 200 alone is not ready.
        """
        self.name, self.health_url, self.command = name, health_url, command
        self.log_path, self.start_timeout, self.enabled, self.cwd = log_path, start_timeout, enabled, cwd
        self.persist = persist
        self.health_ready = dict(health_ready or {})
        self._lock = threading.Lock()
        self._proc = None  # only set when we started it
        self._users = 0
        self.health_details = {}
        atexit.register(self.shutdown)  # don't orphan the server if this process exits

    @property
    def users(self) -> int:
        return self._users

    @property
    def started_by_us(self) -> bool:
        return self._proc is not None

    def _health_response(self):
        try:
            return httpx.get(self.health_url, timeout=2)
        except Exception:
            return None

    def _body_ready(self, response) -> bool:
        if not self.health_ready:
            return True
        try:
            body = response.json()
        except Exception:
            return False
        if not isinstance(body, dict):
            return False
        return all(body.get(key) == value for key, value in self.health_ready.items())

    def healthy(self) -> bool:
        self.health_details = {}
        response = self._health_response()
        if response is None or response.status_code != 200:
            return False
        try:
            body = response.json()
            if isinstance(body, dict):
                self.health_details = body
        except (ValueError, TypeError):
            pass
        return self._body_ready(response)

    def _listening_not_ready(self) -> bool:
        """True when something already answers HTTP 200 but health_ready does not match.

        A second process would only lose the port. A closed port is not this case.
        """
        if not self.health_ready:
            return False
        response = self._health_response()
        if response is None or response.status_code != 200:
            return False
        return not self._body_ready(response)

    def running(self) -> bool:
        return self.enabled and self.healthy()

    def available(self) -> bool:
        """True if it is up or we could start it."""
        return self.enabled and (self.healthy() or self.command() is not None)

    def _stop_locked(self):
        if self._proc is None:
            return
        self._proc.terminate()
        try:
            self._proc.wait(timeout=15)
        except subprocess.TimeoutExpired:
            self._proc.kill()
            self._proc.wait()
        self._proc = None

    def _start_once(self, argv) -> bool:
        """Spawn argv and wait until health answers. The log is replaced on each start."""
        with open(self.log_path, "wb") as log:
            self._proc = subprocess.Popen(argv, stdout=log, stderr=subprocess.STDOUT, cwd=self.cwd)
        deadline = time.time() + self.start_timeout
        while not self.healthy():
            if self._proc.poll() is not None or time.time() > deadline:  # crashed or too slow
                self._stop_locked()
                return False
            time.sleep(0.5)
        return True

    def _cuda_init_failed(self) -> bool:
        try:
            text = Path(self.log_path).read_text(errors="replace")
        except OSError:
            return False
        return any(marker in text for marker in _CUDA_FAIL_MARKERS)

    def acquire(self) -> bool:
        with self._lock:  # held while loading so concurrent users wait for one start, not race
            if not self.enabled:
                return False
            if not self.healthy():
                if self._listening_not_ready():
                    print(f"{self.name}: {self.health_url} answered but is not ready; "
                          "a second process was not started", file=sys.stderr, flush=True)
                    return False
                argv = self.command()
                if argv is None:
                    return False
                wants_gpu = any(arg in _GPU_LAYER_FLAGS for arg in argv)
                attempts = _GPU_START_ATTEMPTS if wants_gpu else 1
                loaded = False
                for attempt in range(attempts):
                    became_healthy = self._start_once(argv)
                    # Health stays 200 when llama-server ignores --gpu-layers and uses CPU.
                    gpu_rejected = wants_gpu and self._cuda_init_failed()
                    if became_healthy and not gpu_rejected:
                        loaded = True
                        break
                    if became_healthy:
                        self._stop_locked()
                    if not gpu_rejected:
                        return False
                    if attempt + 1 < attempts:
                        print(f"{self.name}: CUDA init failed, retrying start "
                              f"({attempt + 1}/{attempts})", file=sys.stderr, flush=True)
                        time.sleep(1)
                if not loaded:
                    print(f"{self.name}: CUDA init failed {attempts} times, "
                          "server was stopped", file=sys.stderr, flush=True)
                    return False
            self._users += 1
            return True

    def release(self):
        with self._lock:
            self._users = max(0, self._users - 1)
            if self._users == 0 and not self.persist:
                self._stop_locked()

    def shutdown(self):
        with self._lock:
            self._stop_locked()

    def force_stop(self):
        """Drop every user and stop the process. Used when another model must take the GPU."""
        with self._lock:
            self._users = 0
            self._stop_locked()


def process_in_use(leases: int, slot_busy: bool | None) -> bool:
    """True when a lease is held or llama-server is inside a forward pass.

    slot_busy None means /slots could not be read. That alone does not count as in use.
    Whether a confirmed-idle slot may still be stopped is card_can_move, not this function.
    """
    return leases > 0 or slot_busy is True


def card_can_move(leases: int, slot_busy: bool | None, *, known: bool,
                  chat_active: bool = False, jobs_active: bool = False) -> bool:
    """True when a model this controller started may be stopped so another can take the GPU.

    A forward pass, an open chat reply on this model, or an unfinished image, story, or
    voice job never moves. When those probes are not known, only a process with zero
    leases and a slot that is not processing moves. A confirmed-idle llama slot moves
    even if a lease remains. An unreadable slot moves only when nobody holds a lease.
    """
    if slot_busy is True or chat_active or jobs_active:
        return False
    if not known:
        return leases == 0 and slot_busy is not True
    if slot_busy is False:
        return True
    return leases == 0
