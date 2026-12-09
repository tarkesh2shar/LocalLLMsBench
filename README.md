# Local LLM Coding Benchmarks

I built this harness to find out how much coding work a local model can handle.
It applies model edits to a small TypeScript app and scores the result with
`tsc` and Vitest.

[Full benchmark notes](BENCHMARK-NOTES.md) · [Reproduction guide](REPRODUCE.md) · [Historical result files](results/)

<a id="23-qwen4-35b-a3b-on-metal"></a>

## Qwen4-35B-A3B on Metal

These runs used an Apple M5 Pro with 48 GiB of unified memory and llama.cpp
`b12977`. Coding and tool-repair trials ran with thinking disabled.

| Configuration | Warm generation | Coding trials | Native tool repair |
| --- | ---: | ---: | ---: |
| DavidAU Qwen3.8-27B, MTP off | 14.8 tok/s | 8/9 in 432.5 s | 26/26 in 90.8 s |
| Qwen4-35B-A3B, MTP off | 57.9 tok/s | 9/9 in 102.7 s | 26/26 in 26.1 s |
| Qwen4-35B-A3B, MTP on | 91.6 tok/s | 9/9 in 54.0 s | 25/26 in 18.7 s |

MTP sped up Qwen4 by 58% on the 900-token generation probe. In the single
MTP tool-repair run, the temperature-toggle test still failed.
[Full results and settings](BENCHMARK-NOTES.md#23-qwen4-35b-a3b-on-metal)

## Latest code generation

**Daybreak** is a weather app built in OpenCode with local Qwen4-35B-A3B, MTP
enabled, and a 65,536-token context. The screenshot shows the running production
preview with Bengaluru's current conditions, hourly forecast, and seven-day forecast.

![Daybreak weather app showing Bengaluru's current weather and forecasts](assets/daybreak-qwen4.jpg)

## What the harness measures

- **Compiler repairs.** Two TypeScript errors, each tested with a whole-file reply
  and a search-and-replace edit.
- **Runtime behavior and restraint.** Five trials cover a runtime bug, a function
  implementation, and a fabricated error that calls for leaving the file alone.
- **Native tool use.** The model inspects and edits a separate copy of the app,
  starting with three failing tests. The grader checks the final test suite.

These results come from one app and one attempt per configuration and trial.
[Benchmark limitations](BENCHMARK-NOTES.md#limitations)

## Run the benchmark

Start with the [fixture setup and runner commands](REPRODUCE.md). See the
[Qwen4 runtime settings](BENCHMARK-NOTES.md#reproduction-settings) for the
quantization, context size, and MTP flags used in the comparison above.

[MIT License](LICENSE)
