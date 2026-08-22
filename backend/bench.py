"""backend/bench.py — LLM Benchmark Lab engine.

Actively benchmarks ollama models (unlike the rest of the monitor, which is
passive/read-only). Everything network-touching is *injected* as a callable so
the orchestration is fully unit-testable without a GPU or a live ollama:

    run_model_benchmark(model, cfg, generate_fn, ps_fn, smi_fn, ...)

Pure helpers (parse_generate_timing, resident_for, classify_fit, parse_smi_gpus,
attribute_gpu, summarize, plan_ctx_list, build_prompt) carry the real logic and
are covered by tests/test_bench.py.

Measured per (model × context-size × gpu-layers):
  • generation tokens/sec, prompt-eval tokens/sec, time-to-first-token, load time
  • VRAM resident vs RAM offload (ollama /api/ps size vs size_vram)
  • fit verdict (fully in VRAM / partial spill / CPU) and the offloaded MB
  • which physical GPU the weights landed on (nvidia-smi mem.used delta)
  • power / energy / cost for the run window (priced by the cost engine)
"""
import math
import statistics
import time

# Context sizes we sweep by default (tokens). Filtered to <= the model's native
# context, with the native size appended so the ceiling is always probed.
DEFAULT_CTX_LADDER = (2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)
DEFAULT_GEN_TOKENS = 128
DEFAULT_PROMPT_TOKENS = 512
MAX_MODELS_PER_JOB = 12
MAX_CTX_PER_MODEL = 10
# Absolute ceiling on any probed context, enforced even when a model's native
# context can't be resolved — so a user-supplied num_ctx can't reach ollama
# unbounded and ask it to allocate an absurd KV cache. 256k covers today's
# long-context models (Qwen3/Llama YaRN, etc.); the per-model native clamp in
# plan_ctx_list still drops rungs a given model can't actually do.
MAX_CTX = 262144
MIN_CTX = 256

# Fit thresholds on the VRAM-resident fraction (size_vram / size).
_FIT_FULL = 0.999
_FIT_CPU = 0.02


# ── pure helpers ──────────────────────────────────────────────────────────────
def build_prompt(approx_tokens):
    """A deterministic filler prompt of roughly `approx_tokens` tokens (~0.75
    words/token heuristic). Used to give prompt-eval speed something to chew on."""
    n = max(8, int(approx_tokens))
    words = max(1, int(n * 0.75))
    base = ("Summarize the following homelab telemetry note in one sentence. "
            "The GPU served several models while power and memory were sampled. ").split()
    out = []
    i = 0
    while len(out) < words:
        out.append(base[i % len(base)])
        i += 1
    return " ".join(out)


def plan_ctx_list(requested, native_ctx):
    """Resolve the context ladder for one model. `requested` may be None (use the
    default ladder) or an explicit list. Always clamps to the model's native
    context (when known) and guarantees the native size is probed. Returns a
    sorted, de-duped list capped at MAX_CTX_PER_MODEL."""
    native = None
    try:
        native = int(native_ctx) if native_ctx else None
    except (TypeError, ValueError):
        native = None
    explicit = bool(requested)
    ladder = list(requested) if explicit else list(DEFAULT_CTX_LADDER)
    # Never probe above the model's native context, and never above the absolute
    # MAX_CTX ceiling even when the native size is unknown.
    ceiling = min(native, MAX_CTX) if native else MAX_CTX
    vals = set()
    for v in ladder:
        try:
            iv = int(v)
        except (TypeError, ValueError):
            continue
        if iv < MIN_CTX or iv > ceiling:
            continue
        vals.add(iv)
    # For the default sweep, always probe the model's native ceiling too (capped
    # at MAX_CTX) — the whole point is to find how far context can grow before it
    # spills. An explicit user list is respected as-is.
    if native and not explicit:
        vals.add(ceiling)
    if not vals:
        vals.add(min(native or 4096, MAX_CTX))
    ordered = sorted(vals)
    if len(ordered) <= MAX_CTX_PER_MODEL:
        return ordered
    # Too many: downsample evenly but keep both ends — the largest sizes (closest
    # to spilling) are the whole point, so we must not just truncate them off.
    step = (len(ordered) - 1) / (MAX_CTX_PER_MODEL - 1)
    idxs = sorted({round(i * step) for i in range(MAX_CTX_PER_MODEL)})
    return [ordered[i] for i in idxs]


def parse_generate_timing(resp):
    """Pure: turn an ollama /api/generate (stream=false) response into a timing
    dict. ollama reports nanoseconds. Missing fields degrade to None, never raise."""
    d = resp or {}

    def ns_ms(k):
        v = d.get(k)
        return round(v / 1e6, 2) if isinstance(v, (int, float)) and v else None

    def tps(count_k, dur_k):
        c = d.get(count_k)
        dur = d.get(dur_k)
        if isinstance(c, (int, float)) and isinstance(dur, (int, float)) and dur > 0:
            return round(c / (dur / 1e9), 2)
        return None

    load_ms = ns_ms("load_duration")
    prompt_ms = ns_ms("prompt_eval_duration")
    # Time to first token ≈ load + prompt-eval (the user waits for both before
    # the first generated token appears).
    ttft_ms = None
    if load_ms is not None or prompt_ms is not None:
        ttft_ms = round((load_ms or 0) + (prompt_ms or 0), 2)
    return {
        "gen_tps": tps("eval_count", "eval_duration"),
        "prompt_tps": tps("prompt_eval_count", "prompt_eval_duration"),
        "load_ms": load_ms,
        "ttft_ms": ttft_ms,
        "total_ms": ns_ms("total_duration"),
        "eval_count": d.get("eval_count"),
        "prompt_eval_count": d.get("prompt_eval_count"),
        "timing_source": "ollama-native",
        "raw_timing": {k: d.get(k) for k in (
            "load_duration", "prompt_eval_count", "prompt_eval_duration",
            "eval_count", "eval_duration", "total_duration") if k in d},
    }


def extract_timing_metadata(payload):
    """Keep only provider timing/usage evidence required to audit metrics."""
    if not isinstance(payload, dict):
        return {}
    out = {}
    for key in ("timings", "usage", "tokens_predicted", "tokens_evaluated",
                "generation_settings", "model"):
        value = payload.get(key)
        if value is not None:
            out[key] = value
    return out


def _number(value):
    return float(value) if isinstance(value, (int, float)) and math.isfinite(value) else None


def parse_openai_timing(payload, generated_text, ttft_ms, total_ms):
    """Derive truthful OpenAI/llama.cpp timing without word-count token guesses.

    llama.cpp native timing wins when internally consistent. Otherwise an exact
    usage token count may be divided by the client-observed generation window.
    If neither source exposes exact tokens, token throughput stays unavailable
    and a separately-labelled characters/second value is returned.
    """
    data = payload if isinstance(payload, dict) else {}
    timings = data.get("timings") if isinstance(data.get("timings"), dict) else {}
    usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
    predicted_n = _number(timings.get("predicted_n"))
    predicted_ms = _number(timings.get("predicted_ms"))
    predicted_per_second = _number(timings.get("predicted_per_second"))
    prompt_n = _number(timings.get("prompt_n"))
    prompt_ms = _number(timings.get("prompt_ms"))
    prompt_per_second = _number(timings.get("prompt_per_second"))
    completion_tokens = _number(usage.get("completion_tokens"))
    prompt_tokens = _number(usage.get("prompt_tokens"))

    gen_tps = prompt_tps = None
    timing_source = "unavailable"
    generated_tokens = (int(predicted_n) if predicted_n is not None and predicted_n >= 0
                        else (int(completion_tokens) if completion_tokens is not None and
                              completion_tokens >= 0 else None))
    if predicted_n is not None and predicted_n >= 2 and predicted_per_second and predicted_per_second > 0:
        gen_tps = round(predicted_per_second, 3)
        timing_source = "llama.cpp-native"
    elif (predicted_n is not None and predicted_n >= 2 and predicted_ms and
          predicted_ms >= 1.0):
        # Older llama.cpp builds may omit predicted_per_second.  Derive it only
        # from a meaningful multi-token window: some builds report 0.001 ms for
        # a one-token completion, which would fabricate a million tok/s.
        gen_tps = round(predicted_n / (predicted_ms / 1000.0), 3)
        generated_tokens = int(predicted_n)
        timing_source = "llama.cpp-native"
    elif completion_tokens is not None and completion_tokens >= 2 and total_ms and total_ms > 0:
        duration_ms = total_ms - (ttft_ms or 0)
        if duration_ms < 1.0:
            duration_ms = total_ms
        if duration_ms >= 1.0:
            gen_tps = round(completion_tokens / (duration_ms / 1000.0), 3)
            timing_source = "client-stream" if ttft_ms is not None else "client-total"
    if prompt_n is not None and prompt_n >= 0 and prompt_per_second and prompt_per_second > 0:
        prompt_tps = round(prompt_per_second, 3)
        prompt_tokens = int(prompt_n)
    elif prompt_n is not None and prompt_n >= 0 and prompt_ms and prompt_ms > 0:
        prompt_tps = round(prompt_n / (prompt_ms / 1000.0), 3)
        prompt_tokens = int(prompt_n)
    elif prompt_tokens is not None:
        prompt_tokens = int(prompt_tokens)

    text = generated_text if isinstance(generated_text, str) else ""
    char_per_s = None
    if gen_tps is None and text and total_ms and total_ms > 0:
        duration_ms = total_ms - (ttft_ms or 0)
        if duration_ms < 1.0:
            duration_ms = total_ms
        if duration_ms >= 1.0:
            char_per_s = round(len(text) / (duration_ms / 1000.0), 3)
            timing_source = "client-stream" if ttft_ms is not None else "client-total"
    load_ms = _number(timings.get("load_ms"))
    return {
        "gen_tps": gen_tps,
        "prompt_tps": prompt_tps,
        "char_per_s": char_per_s,
        "load_ms": round(load_ms, 3) if load_ms is not None else None,
        "ttft_ms": round(ttft_ms, 3) if ttft_ms is not None else None,
        "total_ms": round(total_ms, 3) if total_ms is not None else None,
        "eval_count": generated_tokens,
        "prompt_eval_count": prompt_tokens,
        "generated_tokens": generated_tokens,
        "prompt_tokens": prompt_tokens,
        "generated_characters": len(text),
        "timing_source": timing_source,
    }


def metric_stats(values):
    """Median/min/max/p95/CV for finite measurements; p95 needs >=2 values."""
    vals = sorted(float(v) for v in values
                  if isinstance(v, (int, float)) and math.isfinite(v))
    if not vals:
        return {"count": 0, "median": None, "min": None, "max": None,
                "p95": None, "cv": None}
    p95 = None
    if len(vals) >= 2:
        rank = 0.95 * (len(vals) - 1)
        lo, hi = int(math.floor(rank)), int(math.ceil(rank))
        p95 = vals[lo] if lo == hi else vals[lo] + (vals[hi] - vals[lo]) * (rank - lo)
    mean = statistics.fmean(vals)
    cv = (statistics.pstdev(vals) / mean) if len(vals) >= 2 and mean else None
    return {
        "count": len(vals),
        "median": round(statistics.median(vals), 3),
        "min": round(vals[0], 3),
        "max": round(vals[-1], 3),
        "p95": round(p95, 3) if p95 is not None else None,
        "cv": round(cv, 4) if cv is not None else None,
    }


def aggregate_repetitions(repetitions):
    successful = [r for r in repetitions if r.get("ok")]
    metrics = {}
    for key in ("gen_tps", "prompt_tps", "char_per_s", "load_ms", "ttft_ms", "total_ms"):
        metrics[key] = metric_stats([r.get(key) for r in successful])
    return {
        "successful": len(successful),
        "failed": len(repetitions) - len(successful),
        "count": len(repetitions),
        "metrics": metrics,
        "timing_sources": sorted({r.get("timing_source") for r in successful if r.get("timing_source")}),
    }


def run_fixed_benchmark(model, cfg, generate_fn, on_point=None,
                        on_repetition=None, should_cancel=None,
                        context_mode="fixed-runtime", runtime_context=None):
    """Warm then repeatedly measure one fixed-runtime OpenAI-compatible target."""
    repetitions = max(1, min(20, int(cfg.get("repetitions") or 3)))
    gen_tokens = max(1, int(cfg.get("gen_tokens") or DEFAULT_GEN_TOKENS))
    requested_prompt_tokens = max(1, int(cfg.get("prompt_tokens") or DEFAULT_PROMPT_TOKENS))
    prompt = build_prompt(requested_prompt_tokens)
    measured = []

    if not (should_cancel and should_cancel()):
        try:
            warm = generate_fn(model, "warm up", min(gen_tokens, 16))
            warm_row = dict(warm or {})
            warm_row.update({"phase": "warmup", "repetition": 0,
                             "ok": bool((warm or {}).get("gen_tps") is not None or
                                        (warm or {}).get("char_per_s") is not None),
                             "err": None, "ctx": runtime_context})
        except Exception as exc:
            warm_row = {"phase": "warmup", "repetition": 0, "ok": False,
                        "err": _friendly_err(str(exc)), "ctx": runtime_context}
        if on_repetition:
            on_repetition(warm_row)

    for index in range(1, repetitions + 1):
        if should_cancel and should_cancel():
            break
        try:
            result = dict(generate_fn(model, prompt, gen_tokens) or {})
            ok = (result.get("gen_tps") is not None or result.get("char_per_s") is not None)
            row = dict(result)
            row.update({"phase": "measured", "repetition": index, "ok": ok,
                        "err": None if ok else "exact token timing and generated content were unavailable",
                        "ctx": runtime_context,
                        "requested_prompt_tokens": requested_prompt_tokens,
                        "prompt_characters": len(prompt),
                        "requested_gen_tokens": gen_tokens})
        except Exception as exc:
            row = {"phase": "measured", "repetition": index, "ok": False,
                   "err": _friendly_err(str(exc)), "ctx": runtime_context,
                   "requested_prompt_tokens": requested_prompt_tokens,
                   "prompt_characters": len(prompt),
                   "requested_gen_tokens": gen_tokens}
        measured.append(row)
        if on_repetition:
            on_repetition(row)

    stats = aggregate_repetitions(measured)
    med = stats["metrics"]
    point = {
        "ctx": runtime_context, "num_gpu": None,
        "gen_tps": med["gen_tps"]["median"],
        "prompt_tps": med["prompt_tps"]["median"],
        "char_per_s": med["char_per_s"]["median"],
        "load_ms": med["load_ms"]["median"],
        "ttft_ms": med["ttft_ms"]["median"],
        "total_ms": med["total_ms"]["median"],
        "eval_count": None, "prompt_eval_count": None,
        "vram_mb": None, "ram_offload_mb": None, "total_size_mb": None,
        "gpu_fraction": None, "fit": None, "gpus": [],
        "ok": stats["successful"] > 0,
        "err": (None if stats["successful"] else
                next((r.get("err") for r in measured if r.get("err")), "all repetitions failed")),
        "oom": any(_is_oom(r.get("err")) for r in measured),
        "timing_source": (stats["timing_sources"][0] if len(stats["timing_sources"]) == 1
                          else ("mixed" if stats["timing_sources"] else "unavailable")),
        "stats": stats,
        "context_mode": context_mode,
    }
    if on_point:
        on_point(point)
    summary = {
        "best_gen_tps": point["gen_tps"],
        "best_prompt_tps": point["prompt_tps"],
        "characters_per_second": point["char_per_s"],
        "best_ctx": runtime_context,
        "min_load_ms": point["load_ms"],
        "max_fit_ctx": None,
        "recommended_ctx": None,
        "fit": None,
        "vram_mb": None,
        "ram_offload_mb": None,
        "total_size_mb": None,
        "points": 1,
        "ok_points": 1 if point["ok"] else 0,
        "context_mode": context_mode,
        "runtime_context": runtime_context,
        "timing_source": point["timing_source"],
        "repetitions": stats,
    }
    return [point], summary


def classify_fit(size, size_vram):
    """'vram' (fully resident), 'partial' (some spilled to RAM), or 'cpu'."""
    if not size or size <= 0:
        return None
    frac = (size_vram or 0) / size
    if frac >= _FIT_FULL:
        return "vram"
    if frac <= _FIT_CPU:
        return "cpu"
    return "partial"


def resident_for(ps_resp, model):
    """Pure: locate `model` in an ollama /api/ps payload and derive the VRAM/RAM
    split. Returns a dict (or None if the model isn't resident)."""
    for m in (ps_resp or {}).get("models", []) if isinstance(ps_resp, dict) else []:
        name = m.get("name") or m.get("model")
        if name != model:
            continue
        size = m.get("size") or 0
        vram = m.get("size_vram") or 0
        offload = max(0, size - vram)
        return {
            "total_size_mb": round(size / 1048576) if size else None,
            "vram_mb": round(vram / 1048576) if vram else 0,
            "ram_offload_mb": round(offload / 1048576) if size else None,
            "gpu_fraction": round(vram / size, 4) if size > 0 else None,
            "fit": classify_fit(size, vram),
        }
    return None


def parse_smi_gpus(text):
    """Pure: parse `nvidia-smi --query-gpu=index,name,memory.used,memory.total,
    power.draw --format=csv,noheader,nounits` output into a list of dicts.
    Tolerates '[N/A]' fields. Never raises."""
    out = []
    for ln in (text or "").splitlines():
        parts = [p.strip() for p in ln.split(",")]
        if len(parts) < 3 or not parts[0]:
            continue

        def num(x):
            try:
                return float(x)
            except (TypeError, ValueError):
                return None
        try:
            idx = int(parts[0])
        except (TypeError, ValueError):
            continue
        out.append({
            "idx": idx,
            "name": parts[1] if len(parts) > 1 else None,
            "mem_used": num(parts[2]) if len(parts) > 2 else None,
            "mem_total": num(parts[3]) if len(parts) > 3 else None,
            "power_w": num(parts[4]) if len(parts) > 4 else None,
        })
    return out


def attribute_gpu(before, after, min_delta_mb=64):
    """Pure: given per-GPU memory.used snapshots (parse_smi_gpus lists) from before
    and after a model load, return the cards whose VRAM grew — i.e. where the
    weights actually landed. Each entry: {idx, name, delta_mb}. Sorted biggest
    first. This is how we answer "which GPU did it use?" on a multi-card box."""
    by_idx = {g["idx"]: g for g in (before or [])}
    landed = []
    for g in (after or []):
        b = by_idx.get(g["idx"])
        if not b:
            continue
        delta = (g.get("mem_used") or 0) - (b.get("mem_used") or 0)
        if delta >= min_delta_mb:
            landed.append({"idx": g["idx"], "name": g.get("name"),
                           "delta_mb": round(delta)})
    landed.sort(key=lambda x: -x["delta_mb"])
    return landed


def gpu_advice(landed, gpus):
    """Pure: one-line recommendation about GPU placement, or None. On a multi-GPU
    box, warn when weights spread onto a small/slow secondary card."""
    if not landed or not gpus or len(gpus) < 2:
        return None
    if len(landed) < 2:
        return None
    # Smallest card by total VRAM is the likely weak link.
    smallest = min(gpus, key=lambda g: (g.get("mem_total") or 0))
    if any(l["idx"] == smallest["idx"] for l in landed):
        nm = smallest.get("name") or f"GPU {smallest['idx']}"
        return (f"Weights spread onto {nm} — pin ollama to your larger card "
                f"(CUDA_VISIBLE_DEVICES) for steadier throughput.")
    return None


def summarize(points, native_ctx=None):
    """Pure: fold the per-config points into a headline summary for a model.
    Picks the fastest usable config, the largest context that still fits fully in
    VRAM (the recommended cap), and the overall fit verdict."""
    ok = [p for p in points if p.get("ok") and p.get("gen_tps")]
    summary = {
        "best_gen_tps": None, "best_prompt_tps": None, "best_ctx": None,
        "min_load_ms": None, "max_fit_ctx": None, "recommended_ctx": None,
        "fit": None, "vram_mb": None, "ram_offload_mb": None,
        "total_size_mb": None, "points": len(points), "ok_points": len(ok),
    }
    if not ok:
        return summary
    best = max(ok, key=lambda p: p["gen_tps"])
    summary["best_gen_tps"] = best["gen_tps"]
    summary["best_ctx"] = best.get("ctx")
    summary["best_prompt_tps"] = max((p.get("prompt_tps") or 0) for p in ok) or None
    loads = [p["load_ms"] for p in ok if p.get("load_ms")]
    summary["min_load_ms"] = round(min(loads), 1) if loads else None
    summary["total_size_mb"] = next((p.get("total_size_mb") for p in points
                                     if p.get("total_size_mb")), None)
    fitting = [p for p in points if p.get("fit") == "vram" and p.get("ctx")]
    if fitting:
        top = max(fitting, key=lambda p: p["ctx"])
        summary["max_fit_ctx"] = top["ctx"]
        summary["recommended_ctx"] = top["ctx"]
        summary["vram_mb"] = top.get("vram_mb")
        summary["ram_offload_mb"] = top.get("ram_offload_mb")
        summary["fit"] = "vram"
    else:
        # Nothing fits fully — report the least-offloaded config we saw.
        spill = [p for p in points if p.get("ram_offload_mb") is not None]
        if spill:
            least = min(spill, key=lambda p: p["ram_offload_mb"])
            summary["recommended_ctx"] = least.get("ctx")
            summary["vram_mb"] = least.get("vram_mb")
            summary["ram_offload_mb"] = least.get("ram_offload_mb")
            summary["fit"] = least.get("fit") or "partial"
    return summary


# ── orchestration (I/O injected) ─────────────────────────────────────────────
def run_model_benchmark(model, cfg, generate_fn, ps_fn, smi_fn,
                        on_point=None, should_cancel=None, sleep_fn=None,
                        meta=None, on_repetition=None):
    """Benchmark one model across its context ladder. All external effects are
    injected:
      generate_fn(model, prompt, num_ctx, num_predict, num_gpu, keep_alive) -> resp dict
      ps_fn() -> ollama /api/ps dict
      smi_fn() -> raw nvidia-smi csv text (or "" when no GPU)
      on_point(point_dict)            optional per-point sink (persist/progress)
      should_cancel() -> bool         optional cooperative cancel
      sleep_fn(seconds)               optional (defaults to time.sleep)

    Returns (points, summary). Each point is a fully-formed row dict. A failed
    config yields a point with ok=False and an err string rather than aborting
    the whole model — one bad context size never sinks the run."""
    sleep = sleep_fn or time.sleep
    meta = meta or {}
    native = meta.get("ctx")
    ctx_list = plan_ctx_list(cfg.get("ctx_list"), native)
    gen_tokens = int(cfg.get("gen_tokens") or DEFAULT_GEN_TOKENS)
    repetitions = max(1, min(20, int(cfg.get("repetitions") or 1)))
    prompt = build_prompt(cfg.get("prompt_tokens") or DEFAULT_PROMPT_TOKENS)
    num_gpu = cfg.get("num_gpu")  # None -> ollama auto; int -> forced layer count
    points = []

    for ctx in ctx_list:
        if should_cancel and should_cancel():
            break
        point = {"ctx": ctx, "num_gpu": num_gpu, "ok": False, "err": None, "oom": False}
        try:
            before = parse_smi_gpus(smi_fn() if smi_fn else "")
            # Warm-up load at this context (also forces a reload when num_ctx
            # changed). This call pays the real cold-load cost, so we keep its
            # load_duration; its throughput (num_predict=8) is discarded.
            warm = parse_generate_timing(generate_fn(model, "warm up", ctx, 8, num_gpu, "5m"))
            if should_cancel and should_cancel():
                break
            if on_repetition:
                warm_row = dict(warm)
                warm_row.update({"phase": "warmup", "repetition": 0, "ctx": ctx,
                                 "ok": True, "err": None})
                on_repetition(warm_row)
            # Measured runs — model already resident, so throughput and a
            # steady-state TTFT come from provider-native timing.
            measured = []
            for rep in range(1, repetitions + 1):
                if should_cancel and should_cancel():
                    break
                try:
                    resp = generate_fn(model, prompt, ctx, gen_tokens, num_gpu, "5m")
                    timing = parse_generate_timing(resp)
                    row = dict(timing)
                    row.update({"phase": "measured", "repetition": rep, "ctx": ctx,
                                "ok": timing.get("gen_tps") is not None,
                                "err": None if timing.get("gen_tps") is not None else "no timing returned"})
                except Exception as exc:
                    row = {"phase": "measured", "repetition": rep, "ctx": ctx,
                           "ok": False, "err": _friendly_err(str(exc)),
                           "oom": _is_oom(str(exc)), "timing_source": "ollama-native"}
                measured.append(row)
                if on_repetition:
                    on_repetition(row)
                if row.get("oom"):
                    break
            stats = aggregate_repetitions(measured)
            timing = {
                "gen_tps": stats["metrics"]["gen_tps"]["median"],
                "prompt_tps": stats["metrics"]["prompt_tps"]["median"],
                "char_per_s": None,
                "load_ms": stats["metrics"]["load_ms"]["median"],
                "ttft_ms": stats["metrics"]["ttft_ms"]["median"],
                "total_ms": stats["metrics"]["total_ms"]["median"],
                "eval_count": next((r.get("eval_count") for r in measured if r.get("eval_count") is not None), None),
                "prompt_eval_count": next((r.get("prompt_eval_count") for r in measured if r.get("prompt_eval_count") is not None), None),
                "timing_source": "ollama-native",
                "stats": stats,
            }
            after = parse_smi_gpus(smi_fn() if smi_fn else "")
            resident = resident_for(ps_fn() if ps_fn else {}, model) or {}
            landed = attribute_gpu(before, after)
            point.update(timing)
            # Prefer the cold-load time from the warm-up call.
            if warm.get("load_ms"):
                point["load_ms"] = warm["load_ms"]
            point.update({
                "vram_mb": resident.get("vram_mb"),
                "ram_offload_mb": resident.get("ram_offload_mb"),
                "total_size_mb": resident.get("total_size_mb"),
                "gpu_fraction": resident.get("gpu_fraction"),
                "fit": resident.get("fit"),
                "gpus": landed,
                "ok": stats["successful"] > 0,
                "oom": any(r.get("oom") for r in measured),
            })
            if not point["ok"] and point["err"] is None:
                point["err"] = "no timing returned"
        except Exception as e:  # one context failing must not sink the model
            raw = str(e)
            point["oom"] = _is_oom(raw)
            point["err"] = _friendly_err(raw)
        points.append(point)
        if on_point:
            on_point(point)
        if point.get("oom"):
            # OOM is a hard ceiling on an ascending sweep: the KV cache didn't fit
            # (ollama returns HTTP 500), so every larger context will fail too —
            # stop rather than hammer the box with doomed allocations. A non-OOM
            # failure (e.g. a malformed response) is transient: skip to the next
            # context instead, so one bad point never sinks the whole sweep.
            break
        sleep(0.2)

    summary = summarize(points, native)
    summary["context_mode"] = "per-request-configurable"
    summary["timing_source"] = "ollama-native"
    best_point = next((p for p in points if p.get("ctx") == summary.get("best_ctx")), None)
    summary["repetitions"] = ((best_point or {}).get("stats") or {
        "requested": repetitions, "successful": 0, "failed": repetitions,
        "metrics": {}, "timing_sources": ["ollama-native"],
    })
    return points, summary


def _is_oom(msg):
    """True when ollama's error indicates it couldn't allocate the KV cache."""
    m = (msg or "").lower()
    markers = ("out of memory", "cannot allocate", "failed to allocate",
               "cuda error: out of memory", "vk_error_out_of_device_memory",
               "kv cache" , "not enough memory")
    return any(marker in m for marker in markers)


def _friendly_err(msg):
    """Map ollama's opaque allocation failure to something a human can act on."""
    m = (msg or "")[:200]
    if _is_oom(m):
        return "context too large for available memory — the runtime could not allocate it"
    return m
