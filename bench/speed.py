"""How fast is the service here? speed.py [--runs 5] [--binary FILE] [--model FOLDER] [--out FILE]

Only Python itself is needed. Every run starts the service anew, warms it up, and asks the
alerts of data/review.csv one after the other, twice. On Linux the runs take turns: free to use
all cores, and tied to one core with 512 MB. The machine has to be quiet before each run and
during it: otherwise the run doesn't count and is done again. README.md here explains it.
"""

import argparse
import csv
import ctypes
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LINUX = sys.platform == "linux"
PORT = 18093

parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--binary", default=str(ROOT / "target/release/alertfold-classifier"))
parser.add_argument("--model", default=str(ROOT / "models/small"))
parser.add_argument("--alerts", default=str(ROOT / "data/review.csv"))
parser.add_argument("--runs", type=int, default=5, help="of each kind")
parser.add_argument("--wait", type=int, default=120, help="seconds to wait for a quiet machine, before each run")
parser.add_argument("--quiet", type=float, default=0.9, help="share of the CPU that nobody else may use")
parser.add_argument("--out")
options = parser.parse_args()
command = options.binary.split()     # may be a loader, its options and the file


def run(*args: str) -> str:
    return subprocess.run(args, capture_output=True, text=True).stdout.strip()


def machine() -> dict:
    if not LINUX:
        return {"cpu": run("sysctl", "-n", "machdep.cpu.brand_string"), "cores": os.cpu_count(), "system": f"macOS {platform.mac_ver()[0]}"}
    fields = dict(re.findall(r"^\s*([^:\n]+?):\s+(.+)$", run("lscpu"), re.M))
    board = Path("/proc/device-tree/model")
    system = re.search(r'PRETTY_NAME="(.+)"', Path("/etc/os-release").read_text())[1]
    return {"board": board.read_text().strip("\0") if board.exists() else None, "cpu": fields.get("Model name"),
            "family": fields.get("CPU family"), "model": fields.get("Model"), "stepping": fields.get("Stepping"),
            "max_mhz": fields.get("CPU max MHz"), "cores": os.cpu_count(), "threads_per_core": fields.get("Thread(s) per core"),
            "virtual": fields.get("Hypervisor vendor"), "system": system, "kernel": platform.release()}


def ticks() -> tuple[int, int]:
    """Of all cores since the start: what was idle, and everything."""
    if LINUX:
        used = [int(x) for x in Path("/proc/stat").read_text().split("\n")[0].split()[1:9]]
        return used[3] + used[4], sum(used)
    counts, size = (ctypes.c_uint32 * 4)(), ctypes.c_uint32(4)
    system = ctypes.CDLL(None)
    system.host_statistics(system.mach_host_self(), 3, counts, ctypes.byref(size))
    return counts[2], sum(counts)


def wait_until_quiet() -> None:
    deadline = time.time() + options.wait
    while True:
        before = ticks()
        time.sleep(3)
        after = ticks()
        free = (after[0] - before[0]) / max(1, after[1] - before[1])
        if free >= options.quiet:
            return
        if time.time() > deadline:
            raise SystemExit(f"not quiet: only {free:.0%} of the CPU is idle")


def cpu_seconds(pid: int) -> float:
    if LINUX:
        fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
        return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")
    minutes, seconds = run("ps", "-o", "time=", "-p", str(pid)).split(":")[-2:]
    return int(minutes) * 60 + float(seconds)


def memory(pid: int) -> int:
    if LINUX:
        return int(re.search(r"VmHWM:\s+(\d+)", Path(f"/proc/{pid}/status").read_text())[1]) // 1024
    return int(run("ps", "-o", "rss=", "-p", str(pid))) // 1024


def ask(connection, alert: dict) -> tuple[int, float]:
    start = time.perf_counter()
    connection.request("POST", "/v1/classify", json.dumps(alert), {"Content-Type": "application/json"})
    response = connection.getresponse()
    response.read()
    return response.status, (time.perf_counter() - start) * 1000


def one_by_one(alerts: list[dict]) -> list[tuple[int, float]]:
    connection = http.client.HTTPConnection("127.0.0.1", PORT)
    return [ask(connection, alert) for alert in alerts]


def measure(before: list[str]) -> dict:
    environment = os.environ | {"CLASSIFIER_MODEL": options.model, "CLASSIFIER_LISTEN": f"127.0.0.1:{PORT}"}
    start = time.time()
    with tempfile.TemporaryFile() as log:
        service = subprocess.Popen(before + command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            while True:
                try:
                    ask(http.client.HTTPConnection("127.0.0.1", PORT), {"title": "x"})
                    break
                except OSError:
                    if service.poll() is not None or time.time() - start > 60:
                        log.seek(0)
                        raise SystemExit(f"the service doesn't start: {log.read().decode()[-500:]}")
                    time.sleep(0.02)
            ready = time.time() - start
            one_by_one(alerts[:50])
            first, used, own, began = ticks(), cpu_seconds(service.pid), time.process_time(), time.time()
            answers = one_by_one(alerts) + one_by_one(alerts)
            took, last = time.time() - began, ticks()
            used, own = cpu_seconds(service.pid) - used, time.process_time() - own
            if any(status != 200 for status, _ in answers):
                raise SystemExit("not every alert got an answer")
            # What was neither idle nor ours. A virtual server also counts what its host took.
            others = 1 - (last[0] - first[0]) / (last[1] - first[1]) - (used + own) / took / os.cpu_count()
            crowd: list[tuple[int, float]] = []
            began = time.time()
            threads = [threading.Thread(target=lambda: crowd.extend(one_by_one(alerts[:40]))) for _ in range(4)]
            [t.start() for t in threads]
            [t.join() for t in threads]
            busy = time.time() - began
            times = sorted(t for _, t in answers)
            at = lambda share: round(times[int(len(times) * share)], 2)
            return {"median_ms": at(0.5), "p95_ms": at(0.95), "p99_ms": at(0.99), "cpu_ms": round(used * 1000 / len(times), 2),
                    "per_second_with_4_clients": round(sum(s == 200 for s, _ in crowd) / busy, 1), "refused": sum(s != 200 for s, _ in crowd),
                    "ready_s": round(ready, 2), "memory_mb": memory(service.pid), "others": round(max(0, others), 3)}
        finally:
            service.terminate()
            service.wait(10)


alerts = [{"title": r["title"], "summary": r["summary"]} for r in csv.DictReader(open(options.alerts, newline=""))]
kinds, limited = {"all_cores": []}, False
if LINUX and shutil.which("taskset"):
    os.sched_setaffinity(0, {0})     # this script, away from the core of the service
    limit = ["systemd-run", "--user", "--scope", "-q", "-p", "MemoryMax=512M", "-p", "MemorySwapMax=0"]
    limited = subprocess.run([*limit, "true"], capture_output=True).returncode == 0
    last_core = ["taskset", "-c", str(os.cpu_count() - 1)]
    kinds = {"all_cores": ["taskset", "-c", f"0-{os.cpu_count() - 1}"], "one_core": [*(limit if limited else []), *last_core]}

runs: dict[str, list[dict]] = {kind: [] for kind in kinds}
disturbed = 0
while any(len(done) < options.runs for done in runs.values()):
    for kind, before in kinds.items():
        if len(runs[kind]) == options.runs:
            continue
        wait_until_quiet()
        one = measure(before)
        if one["others"] > 1 - options.quiet:
            disturbed += 1
            if disturbed > 2 * options.runs:
                raise SystemExit("disturbed too often: something else runs here")
            continue
        runs[kind].append(one)
        print(kind, one, file=sys.stderr, flush=True)

middle = {kind: {name: round(statistics.median(r[name] for r in done), 2) for name in done[0]}
          | {"median_ms_range": [min(r["median_ms"] for r in done), max(r["median_ms"] for r in done)]} for kind, done in runs.items()}
result = {"machine": machine(), "date": time.strftime("%Y-%m-%d"), "alerts": len(alerts), "runs_of_each": options.runs,
          "disturbed_runs": disturbed, "memory_limit": limited, "model_sha256": hashlib.sha256((Path(options.model) / "model.onnx").read_bytes()).hexdigest(),
          "result": middle, "runs": runs}
print(json.dumps(result | {"runs": "..."}, indent=1))
if options.out:
    Path(options.out).write_text(json.dumps(result, indent=1) + "\n")
