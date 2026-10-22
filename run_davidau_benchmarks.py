#!/usr/bin/env python3
"""DavidAU Qwen3.8-27B Turbo Brilliance 50X (NEO-MAX-MTP Q4_K_M).

Same arms as Dirk (§19) so the two fine-tunes compare directly: decode rate,
T1/T2 at native/off/low effort, T3/T4/T5 at off/low, and native tool calling.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "harness"))

import llama_server as ls
import mlx_server as mx
import bench_extended as bx
import bench_decode_rate as bdr

MODEL_PATH = Path.home() / "models" / "gguf" / "Qwen3.8-27B-Turbo-Brilliance-50X-RI-NEO-MAX-MTP-Q4_K_M.gguf"
LABEL = "davidau-turbo-qwen3.8-27b-mtp"
PORT = 8095
RESULTS_DIR = ROOT / "results"

if not MODEL_PATH.exists():
    sys.exit(f"Missing model: {MODEL_PATH}")

summary = {
    "model": MODEL_PATH.stem,
    "gguf": str(MODEL_PATH),
    "size_gb": round(MODEL_PATH.stat().st_size / (1024**3), 2),
    "started": time.strftime("%Y-%m-%d %H:%M:%S"),
    "decode_rates": [],
    "t12_scores": {},
    "extended_scores": {},
}


def ensure_clean_fixture():
    bx.ensure_orig()
    bx.restore_all()
    base = bx.tsc_errors()
    if len(base) != 2:
        sys.exit(f"Fixture not pristine (expected 2 baseline errors, got {len(base)})")


def score_of(path, key):
    if not path.exists():
        return None
    d = json.loads(path.read_text())
    runs = d.get("runs", [])
    return {
        "score": d.get("score"),
        "total_tokens": d.get("total_tokens") or sum(r.get("completion_tokens", 0) for r in runs),
        "total_s": d.get("total_s") or round(sum(r.get("elapsed_s", 0) for r in runs), 1),
    }


def run_suite(suite, effort):
    ensure_clean_fixture()
    out = RESULTS_DIR / f"results-{suite}-{LABEL}-{effort}.json"
    if effort == "native":
        if suite != "t12":
            raise ValueError("native arm only defined for t12")
        cmd = [sys.executable, str(ROOT / "harness" / "bench_t12_external.py"),
               "--port", str(PORT), "--label", f"{LABEL}-native", "--out", str(out)]
    else:
        cmd = [sys.executable, str(ROOT / "harness" / "bench_effort.py"),
               "--port", str(PORT), "--suite", suite, "--effort", effort,
               "--label", LABEL, "--out", str(out)]
    subprocess.run(cmd, check=True)
    res = score_of(out, effort)
    (summary["t12_scores"] if suite == "t12" else summary["extended_scores"])[effort] = res
    print(f"  -> {suite} effort={effort}: {res}", flush=True)


print("[Phase 1] llama-server with MTP (n-max=3), --jinja", flush=True)
proc = ls.start_server(
    MODEL_PATH, PORT,
    extra_args=["--spec-type", "draft-mtp", "--spec-draft-n-max", "3",
                "--temp", "0", "--top-k", "1", "--jinja"],
)
try:
    ready_s = ls.wait_ready(PORT, proc)
    summary["mtp_rss_gib"] = mx.rss_gib(proc.pid)
    print(f"Server ready in {ready_s:.1f}s | RSS {summary['mtp_rss_gib']} GiB", flush=True)

    print("\n[Phase 2] Decode rate", flush=True)
    bdr.run(PORT, 64)  # warm-up
    for label, effort in [("native template", None), ("thinking off", "off"), ("effort=medium", "medium")]:
        r = bdr.run(PORT, 900, effort=effort) if effort else bdr.run(PORT, 900)
        summary["decode_rates"].append({"label": f"MTP n-max=3 ({label})", "effort": effort, **r})
        print(f"  {label}: {r['tok_per_s']} tok/s ({r['completion_tokens']} tok in {r['elapsed_s']}s, finish={r['finish']})", flush=True)

    print("\n[Phase 3] T1/T2", flush=True)
    for effort in ["native", "off", "low"]:
        run_suite("t12", effort)

    print("\n[Phase 4] T3/T4/T5", flush=True)
    for effort in ["off", "low"]:
        run_suite("extended", effort)

    print("\n[Phase 5] Native tool calling (control_real)", flush=True)
    tc_out = RESULTS_DIR / f"results-toolcall-{LABEL}.json"
    subprocess.run([sys.executable, str(ROOT / "harness" / "bench_toolcall.py"),
                    "--port", str(PORT), "--label", LABEL, "--arm", "control_real",
                    "--out", str(tc_out)], check=False)
    summary["toolcall_result_file"] = str(tc_out)
finally:
    print("\nStopping MTP llama-server...", flush=True)
    ls.stop_server(proc)
    time.sleep(3)

print("\n[Phase 6] Baseline decode rate without MTP", flush=True)
proc = ls.start_server(MODEL_PATH, PORT, extra_args=["--temp", "0", "--top-k", "1"])
try:
    ls.wait_ready(PORT, proc)
    bdr.run(PORT, 64)
    r = bdr.run(PORT, 900)
    summary["decode_rates"].append({"label": "no MTP baseline", "effort": None, **r})
    print(f"  No MTP: {r['tok_per_s']} tok/s", flush=True)
finally:
    ls.stop_server(proc)

summary["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
out = RESULTS_DIR / f"results-{LABEL}-summary.json"
out.write_text(json.dumps(summary, indent=2))
print(f"\nSummary written to {out}")
