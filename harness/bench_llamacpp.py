#!/usr/bin/env python3
"""
llama.cpp arm: isolate RUNTIME from QUANTIZATION.

Bonsai-27B is Qwen3.6-27B compressed end-to-end to 1-bit / ternary. Comparing it
directly against our MLX 4-bit result would change two variables at once
(quantization AND runtime), so a same-runtime control is required:

  Qwen3.6-27B MLX 4-bit   vs  Qwen3.6-27B GGUF Q4_0   -> isolates RUNTIME
  Qwen3.6-27B GGUF Q4_0   vs  Bonsai-27B Q1_0         -> isolates QUANTIZATION
  Bonsai Q1_0             vs  Ternary-Bonsai Q2_0     -> compression scheme

Ternary-Bonsai-2-27B repeats the same experiment on a newer base: Qwen3.8-27B
(hybrid attention) compressed end-to-end to ternary g128 with a Hadamard
rotation folded into the weights. Its same-base control is qwen3.8-27b-gguf-q4_0
below, already measured, not rerun here. It also needs a different runtime --
see LLAMA_SERVER_BIN in llama_server.py.

Same five graded tasks throughout. Correctness is comparable across runtimes;
raw timings are not strictly comparable, so treat those as indicative.

MLX reference (already measured, plain autoregressive decoding):
    Qwen3.6-27B-4bit : 3/5, 1462s, 14.8 tok/s, 14.6 GiB resident
"""

import json
import sys
import time
from pathlib import Path

import llama_server as ls
import mlx_server as mx
import bench_extended as bx

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results" / "results-llamacpp.json"
GGUF = Path.home() / "models" / "gguf"
BONSAI_Q1 = next(iter((Path.home() / ".cache/huggingface/hub").glob(
    "models--prism-ml--Bonsai-27B-gguf/snapshots/*/Bonsai-27B-Q1_0.gguf")), None)

PORT = 8095

MODELS = [
    # (label, gguf path, extra llama-server args)
    # Muse-Glimmer-30B (Meta, 2026-08-10). Dense 30B + 1.8B vision encoder, no MLX
    # support in mlx-lm 0.31.3 (model_type `muse_glimmer`), so llama.cpp is the only
    # runtime available here. --jinja is required: it is a tool-calling model whose
    # chat template carries the tool/function-call grammar.
    #
    # SAMPLING WARNING, and it applies to every llama.cpp arm in this file.
    # llama-server's defaults are temp 0.8 / top_k 40 / top_p 0.95 / min_p 0.05
    # with a random seed -- confirmed via GET /props. mlx_lm.server defaults to
    # --temp 0.0, and neither llama_server.start_server nor mlx_server.chat sends
    # any sampling parameter. So the MLX arms in this project are greedy and
    # reproducible while the llama.cpp arms (Qwen3.6-27B Q4_0, both Bonsai builds,
    # the MTP runs) were NOT -- contrary to the reproducibility caveat recorded
    # with them. Caught when an identical T1 prompt replayed at 3,658 then 4,313
    # completion tokens.
    ("muse-glimmer-30b-ud-q2_k_xl",           # llama-server defaults (temp 0.8)
     GGUF / "Muse-Glimmer-30B-UD-Q2_K_XL.gguf", ["--jinja"]),
    ("muse-glimmer-30b-ud-q2_k_xl-greedy",    # comparable to the MLX arms
     GGUF / "Muse-Glimmer-30B-UD-Q2_K_XL.gguf", ["--jinja", "--temp", "0", "--top-k", "1"]),
    ("qwen3.8-27b-gguf-q4_0", GGUF / "Qwen3.8-27B-Q4_0.gguf", ["--temp", "0", "--top-k", "1"]),
    ("qwen3.8-27b-gguf-q4_0-mtp", GGUF / "Qwen3.8-27B-Q4_0.gguf", ["--spec-type", "draft-mtp", "--temp", "0", "--top-k", "1"]),
    ("qwen3.6-27b-gguf-q4_0", GGUF / "Qwen3.6-27B-Q4_0.gguf", []),
    ("bonsai-27b-1bit-q1_0", BONSAI_Q1, []),
    # NB: use the _g64 (group-64) build. Bonsai's plain Q2_0 is group-128 and
    # loads only on their forked llama.cpp binaries; Q2_0_g64 is the
    # mainline-compatible layout. Q1_0 is merged upstream and works either way.
    ("ternary-bonsai-27b-q2_g64", GGUF / "Ternary-Bonsai-27B-Q2_g64.gguf", []),
    # Ternary-Bonsai-2-27B (PrismML, 2026-09-17): Qwen3.8-27B (hybrid attention,
    # base of qwen3.8-27b-gguf-q4_0 above) compressed to ternary g128 with a
    # Hadamard rotation folded into the weights. Unlike Q2_g64 above, stock
    # llama.cpp does not load this at all -- PQ2_0/PTQ1_0 are unknown quant
    # types and there is no Hadamard activation runtime -- so this arm requires
    # PrismML's fork (LLAMA_SERVER_BIN=~/llama.cpp-prismml/bin/llama-server).
    # Their recommended flags are -ngl 99 -fa on -c 32768; -ngl is already the
    # start_server() default (-1, offload all), -c 32768 is left at this
    # file's 16384 default like every other arm here, so only -fa is added.
    ("ternary-bonsai-2-27b-pq2_0", GGUF / "Ternary-Bonsai-2-27B-PQ2_0.gguf",
     ["--temp", "0", "--top-k", "1", "-fa", "on"]),
    ("ternary-bonsai-2-27b-ptq1_0", GGUF / "Ternary-Bonsai-2-27B-PTQ1_0.gguf",
     ["--temp", "0", "--top-k", "1", "-fa", "on"]),
]

CANARY_PROMPT = ("Count from 1 to 20. Output only the numbers separated by commas, "
                 "nothing else.")


def canary(port):
    import re
    r = mx.chat_stream(port, [{"role": "user", "content": CANARY_PROMPT}],
                       max_tokens=200, stall_timeout=180, hard_timeout=600)
    if not r.get("ok"):
        return {"ok": False, "error": r.get("error")}
    text = bx.strip_reasoning(r["text"]) or bx.strip_reasoning(r["reasoning"])
    nums = re.findall(r"\d+", text)
    return {"ok": True, "missing": [i for i in range(1, 21) if str(i) not in nums],
            "text": text[:200],
            "tok_per_s": round((r["usage"].get("completion_tokens") or 0)
                               / max(r["elapsed"], .01), 1)}


def main():
    if not (bx.FIXTURE / "node_modules").exists():
        sys.exit("fixture deps missing")
    bx.ensure_orig(); bx.restore_all()
    base = bx.tsc_errors()
    print(f"baseline tsc errors: {len(base)}", flush=True)
    if len(base) != 2:
        sys.exit("fixture not pristine")

    only = sys.argv[1] if len(sys.argv) > 1 else None
    # MERGE with any existing results rather than overwriting: this script is
    # normally invoked once per model (to keep one model resident at a time), and
    # a plain overwrite silently destroys the previous arm's data.
    results = {"started": time.strftime("%Y-%m-%d %H:%M:%S"),
               "mlx_reference": {"model": "Qwen3.6-27B-4bit (MLX)",
                                 "score": "3/5", "total_s": 1462, "tok_per_s": 14.8},
               "models": []}
    if RESULTS.exists():
        try:
            prev = json.loads(RESULTS.read_text())
            keep = [m for m in prev.get("models", [])
                    if m.get("runs") and (not only or only.lower() not in
                                          m.get("label", "").lower())]
            results["models"] = keep
            print(f"merging with {len(keep)} existing arm(s)", flush=True)
        except Exception:
            pass

    for label, path, args in MODELS:
        if only and only.lower() not in label.lower():
            continue
        if path is None or not Path(path).exists():
            print(f"\n=== {label} === SKIP (missing {path})", flush=True)
            results["models"].append({"label": label, "skipped": str(path)})
            continue

        print(f"\n=== {label} ===", flush=True)
        entry = {"label": label, "gguf": str(path),
                 "size_gb": round(Path(path).stat().st_size / 1024**3, 2), "runs": []}
        proc = None
        try:
            proc = ls.start_server(path, PORT, args)
            ls.wait_ready(PORT, proc)
            entry["rss_gib"] = mx.rss_gib(proc.pid)
            print(f"  {entry['size_gb']} GB on disk, {entry['rss_gib']} GiB resident",
                  flush=True)
            c = canary(PORT)
            entry["canary"] = c
            print(f"  canary: missing={c.get('missing')} {c.get('tok_per_s')} tok/s",
                  flush=True)

            for task in bx.TASKS:
                for arm in task["arms"]:
                    rec = bx.run_task(PORT, task, arm)
                    entry["runs"].append(rec)
                    print(f"  {rec['task']}/{arm}: passed={rec['passed']} "
                          f"lines={rec.get('lines_changed')} "
                          f"tok={rec.get('completion_tokens')} "
                          f"{rec.get('elapsed_s')}s", flush=True)
                    RESULTS.write_text(json.dumps(results | {"models": results["models"] + [entry]}, indent=2))
        except Exception as e:
            entry["fatal"] = f"{type(e).__name__}: {e}"
            print(f"  FATAL {e}", flush=True)
        finally:
            if proc:
                ls.stop_server(proc)
            bx.restore_all()

        p = sum(1 for r in entry["runs"] if r.get("passed"))
        sec = sum(r.get("elapsed_s") or 0 for r in entry["runs"])
        tok = sum(r.get("completion_tokens") or 0 for r in entry["runs"])
        entry["score"] = f"{p}/{len(entry['runs'])}"
        entry["total_s"] = round(sec, 1)
        entry["tok_per_s"] = round(tok / sec, 1) if sec else None
        print(f"  -> {entry['score']} in {sec:.0f}s ({entry['tok_per_s']} tok/s)",
              flush=True)
        results["models"].append(entry)
        RESULTS.write_text(json.dumps(results, indent=2))

    results["finished"] = time.strftime("%Y-%m-%d %H:%M:%S")
    RESULTS.write_text(json.dumps(results, indent=2))
    print(f"\nDONE -> {RESULTS}", flush=True)


if __name__ == "__main__":
    try:
        main()
    finally:
        ls._kill_all()
        try:
            bx.restore_all()
        except Exception:
            pass
