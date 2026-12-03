---
description: Measure FPS and per-stage latency, find the bottleneck, propose optimizations
argument-hint: "[seconds] [--enhance] [--video path]"
allowed-tools: Bash(uv run *), Read, Grep, Glob
---

Profile the processing pipeline and find the bottleneck. Target: ≥25 FPS at 720p without enhancement.

1. If `scripts/benchmark.py` exists, run it: `uv run python scripts/benchmark.py $ARGUMENTS`.
   Otherwise, read `src/faceswap/core/pipeline.py` and `src/faceswap/utils/` to see what timing data
   is available, and propose (don't silently create) a minimal benchmark script.
2. Collect, after warm-up (ignore the first ~30 frames — CoreML compiles models on first run):
   - overall FPS (processed) vs camera FPS (captured), dropped frames;
   - p50 / p95 ms per stage: capture wait, detection, tracking, swap (incl. paste-back),
     mouth mask, enhancement, UI conversion, output sinks;
   - which onnxruntime providers each session actually uses (`session.get_providers()`), and
     whether CoreML partitions the graph (fallback to CPU).
3. Identify the bottleneck stage and explain why in 2–3 sentences.
4. Propose up to 5 optimizations ranked by expected gain / effort, e.g. detection interval,
   detection input size, ROI-only paste-back, avoiding copies/color conversions, CoreML options
   (`MLProgram`, compute units), thread layout. Delegate deep analysis to the `perf-optimizer`
   subagent if needed.
5. Report in Ukrainian as a table + recommendations. Do not change code without the user's "ок".
