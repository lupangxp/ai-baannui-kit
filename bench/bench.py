"""Measure the text models of this kit: load time, tokens per second, memory. Same Thai prompt, 400 tokens, 3 runs.

    .venv/bin/python bench/bench.py OUT.json [model ...]   [--control http://127.0.0.1:8095]

Linux: VRAM from nvidia-smi every 0.5 s. Mac: memory of the llama-server process (RSS) every 0.5 s,
plus the machine's used memory before the model starts."""
import argparse
import datetime
import json
import platform
import subprocess
import threading
import time
import urllib.request

PROMPT = "อธิบายให้คนไม่เคยใช้ฟังว่า VRAM กับ RAM ต่างกันยังไง และทำไมการ์ดจอ 16GB ถึงรันโมเดล AI ได้จำกัด ตอบเป็นภาษาไทย 3 ย่อหน้า"
MAXTOK = 400
MAC = platform.system() == "Darwin"


def http(method, url, body=None, timeout=900):
    req = urllib.request.Request(url, method=method, data=json.dumps(body).encode() if body is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def mem_mib() -> float:
    if MAC:
        out = subprocess.run(["ps", "-axo", "rss=,command="], capture_output=True, text=True).stdout
        return sum(int(l.split(None, 1)[0]) for l in out.splitlines() if "llama-server" in l) / 1024
    return float(subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"], text=True).split()[0])


class Sampler(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.rows, self.on = [], True

    def run(self):
        while self.on:
            try:
                self.rows.append(mem_mib())
            except Exception:
                pass
            time.sleep(0.5)


def one(ctl, name, runs):
    base = mem_mib()
    res = {"model": name, "mem_before_mib": round(base), "runs": []}
    s = Sampler()
    s.start()
    t0 = time.time()
    lease = http("POST", f"{ctl}/models/{name}/acquire?ttl=1800&wait=900")["lease"]
    res["load_s"] = round(time.time() - t0, 1)
    try:
        for _ in range(runs):
            body = {"model": name, "messages": [{"role": "user", "content": PROMPT}], "max_tokens": MAXTOK, "temperature": 0.7}
            t = time.time()
            r = http("POST", f"{ctl}/v1/chat/completions", body)
            dt = time.time() - t
            tm, u = r.get("timings", {}), r.get("usage", {})
            res["runs"].append({"elapsed_s": round(dt, 2), "tokens": u.get("completion_tokens"),
                                "decode_tok_s": round(tm.get("predicted_per_second", 0), 1),
                                "draft": {k: v for k, v in tm.items() if "draft" in k}})
    finally:
        http("POST", f"{ctl}/models/{name}/release?lease={lease}")
        time.sleep(3)
        s.on = False
    rates = sorted(x["decode_tok_s"] for x in res["runs"])
    res["decode_tok_s_median"] = rates[len(rates) // 2]
    res["mem_peak_mib"] = round(max(s.rows or [base]))
    res["mem_used_by_model_mib"] = round(max(s.rows or [base]) - (0 if MAC else base))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("models", nargs="*")
    ap.add_argument("--control", default="http://127.0.0.1:8095")
    ap.add_argument("--runs", type=int, default=3)
    ap.add_argument("--label", default="", help="machine name for the README, e.g. 'RTX 5080 16GB'")
    a = ap.parse_args()
    names = a.models or list(http("GET", f"{a.control}/models"))
    out = {"date": datetime.date.today().isoformat(), "machine": a.label or platform.machine(), "prompt": PROMPT,
           "max_tokens": MAXTOK, "results": []}
    for n in names:
        r = one(a.control, n, a.runs)
        print(json.dumps(r, ensure_ascii=False), flush=True)
        out["results"].append(r)
    with open(a.out, "w") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
