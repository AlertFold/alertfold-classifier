"""Writes the results of results/speed/*.json as a table: table.py"""

import json
from pathlib import Path

files = (Path(__file__).resolve().parent.parent / "results/speed").glob("*.json")
results = sorted(((f.stem.replace("-", " "), json.loads(f.read_text())) for f in files), key=lambda r: r[1]["result"]["all_cores"]["median_ms"])
print("| Machine | CPU | Cores used | One alert | 95% under | 99% under | CPU time | 4 clients | Memory |")
print("|---|---|---|---|---|---|---|---|---|")
for name, data in results:
    m = data["machine"]
    details = [f"family {m['family']}, model {m['model']}, stepping {m['stepping']}" if m.get("family") else m.get("stepping"),
               f"{float(m['max_mhz']) / 1000:.1f} GHz" if m.get("max_mhz") else None]
    cpu = ", ".join([m["cpu"].replace("(R)", "").replace("(TM)", ""), *(d for d in details if d)])
    for kind, r in data["result"].items():
        low, high = r["median_ms_range"]
        cores = f"any of {m['cores']}" if kind == "all_cores" else "1, with 512 MB" if data["memory_limit"] else "1"
        print(f"| {name} | {cpu} | {cores} | **{r['median_ms']:.1f} ms** ({low:.1f} to {high:.1f}) | {r['p95_ms']:.0f} ms | "
              f"{r['p99_ms']:.0f} ms | {r['cpu_ms']:.1f} ms | {r['per_second_with_4_clients']:.0f}/s | {r['memory_mb']:.0f} MB |")
