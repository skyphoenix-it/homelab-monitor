"""Persistence for target-aware LLM benchmark runs, points and repetitions."""
from backend.db import connection


INVALID_TOKEN_TIMING_REASON = (
    "historical result quarantined: token throughput was derived only from "
    "one-token completion windows; raw repetition evidence is preserved"
)


RUN_COLUMNS = (
    "id,host,endpoint,model,family,param_size,quant,size_bytes,status,"
    "config,summary,gpu,error,created_at,started_at,ended_at,energy_kwh,cost,avg_w,"
    "target_id,adapter_type,model_display_name,context_mode,timing_source,"
    "target_snapshot,hardware_snapshot,provenance,runtime_version,harness_version,"
    "benchmark_mode,repetitions,peak_w"
)


def insert_run(id, host, endpoint, model, family, param_size, quant, size_bytes,
               status, config, gpu, created_at, started_at, metadata=None, conn=None):
    """Insert a queued/running row with an immutable target/runtime snapshot."""
    c = conn or connection()
    meta = metadata or {}
    c.execute(
        "INSERT INTO bench_runs(id,host,endpoint,model,family,param_size,quant,"
        "size_bytes,status,config,gpu,created_at,started_at,target_id,adapter_type,"
        "model_display_name,context_mode,timing_source,target_snapshot,hardware_snapshot,"
        "provenance,runtime_version,harness_version,benchmark_mode,repetitions) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) "
        "ON CONFLICT(id) DO NOTHING",
        (id, host, endpoint, model, family, param_size, quant, size_bytes,
         status, config, gpu, created_at, started_at,
         meta.get("target_id"), meta.get("adapter_type"), meta.get("model_display_name"),
         meta.get("context_mode"), meta.get("timing_source"), meta.get("target_snapshot"),
         meta.get("hardware_snapshot"), meta.get("provenance"), meta.get("runtime_version"),
         meta.get("harness_version"), meta.get("benchmark_mode"), meta.get("repetitions")))
    c.commit()


def update_run(fields_sql, args, conn=None):
    c = conn or connection()
    cur = c.execute(f"UPDATE bench_runs SET {fields_sql} WHERE id=?", args)
    c.commit()
    return cur.rowcount


def finish_run(id, status, summary, ended_at, energy_kwh, cost, avg_w, error,
               timing_source=None, provenance=None, peak_w=None,
               runtime_version=None, conn=None):
    c = conn or connection()
    cur = c.execute(
        "UPDATE bench_runs SET status=?,summary=?,ended_at=?,energy_kwh=?,cost=?,"
        "avg_w=?,error=?,timing_source=COALESCE(?,timing_source),"
        "provenance=COALESCE(?,provenance),peak_w=?,"
        "runtime_version=COALESCE(?,runtime_version) WHERE id=?",
        (status, summary, ended_at, energy_kwh, cost, avg_w, error,
         timing_source, provenance, peak_w, runtime_version, id))
    c.commit()
    return cur.rowcount


def set_status(id, status, error=None, ended_at=None, conn=None):
    c = conn or connection()
    cur = c.execute(
        "UPDATE bench_runs SET status=?,error=COALESCE(?,error),"
        "ended_at=COALESCE(?,ended_at) WHERE id=?",
        (status, error, ended_at, id))
    c.commit()
    return cur.rowcount


def exists_run(id, conn=None):
    c = conn or connection()
    return bool(c.execute("SELECT 1 FROM bench_runs WHERE id=?", (id,)).fetchone())


def insert_point(run_id, ctx, num_gpu, gen_tps, prompt_tps, load_ms, ttft_ms,
                 total_ms, eval_count, prompt_eval_count, vram_mb, ram_offload_mb,
                 total_size_mb, gpu_fraction, fit, gpus_json, ok, err,
                 char_per_s=None, timing_source=None, stats_json=None,
                 context_mode=None, conn=None):
    c = conn or connection()
    c.execute(
        "INSERT INTO bench_points(run_id,ctx,num_gpu,gen_tps,prompt_tps,load_ms,"
        "ttft_ms,total_ms,eval_count,prompt_eval_count,vram_mb,ram_offload_mb,"
        "total_size_mb,gpu_fraction,fit,gpus,ok,err,char_per_s,timing_source,stats,context_mode) "
        "VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, ctx, num_gpu, gen_tps, prompt_tps, load_ms, ttft_ms, total_ms,
         eval_count, prompt_eval_count, vram_mb, ram_offload_mb, total_size_mb,
         gpu_fraction, fit, gpus_json, 1 if ok else 0, err, char_per_s,
         timing_source, stats_json, context_mode))
    c.commit()


def insert_repetition(run_id, point_index, repetition, phase, measurement, conn=None):
    c = conn or connection()
    row = measurement or {}
    c.execute(
        "INSERT OR REPLACE INTO bench_repetitions("
        "run_id,point_index,repetition,phase,ctx,ok,error,gen_tps,prompt_tps,char_per_s,"
        "load_ms,ttft_ms,total_ms,generated_tokens,prompt_tokens,timing_source,raw_timing,"
        "started_at,ended_at) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
        (run_id, int(point_index or 0), int(repetition or 0), phase,
         row.get("ctx"), 1 if row.get("ok") else 0, row.get("err"),
         row.get("gen_tps"), row.get("prompt_tps"), row.get("char_per_s"),
         row.get("load_ms"), row.get("ttft_ms"), row.get("total_ms"),
         row.get("generated_tokens") if row.get("generated_tokens") is not None else row.get("eval_count"),
         row.get("prompt_tokens") if row.get("prompt_tokens") is not None else row.get("prompt_eval_count"),
         row.get("timing_source"), row.get("raw_timing"),
         row.get("started_at"), row.get("ended_at")))
    c.commit()


def list_runs(since, now, model=None, status=None, target_id=None, limit=500, conn=None):
    c = conn or connection()
    q = f"SELECT {RUN_COLUMNS} FROM bench_runs WHERE created_at>=? AND created_at<=? "
    args = [since, now]
    if model:
        q += "AND model=? "
        args.append(model)
    if status:
        q += "AND status=? "
        args.append(status)
    if target_id:
        q += "AND COALESCE(target_id,'ollama-legacy')=? "
        args.append(target_id)
    q += f"ORDER BY created_at DESC LIMIT {max(1, min(5000, int(limit)))}"
    return c.execute(q, args).fetchall()


def get_run(id, conn=None):
    c = conn or connection()
    return c.execute(f"SELECT {RUN_COLUMNS} FROM bench_runs WHERE id=?", (id,)).fetchone()


def get_points(run_id, conn=None):
    c = conn or connection()
    return c.execute(
        "SELECT ctx,num_gpu,gen_tps,prompt_tps,load_ms,ttft_ms,total_ms,eval_count,"
        "prompt_eval_count,vram_mb,ram_offload_mb,total_size_mb,gpu_fraction,fit,"
        "gpus,ok,err,char_per_s,timing_source,stats,context_mode "
        "FROM bench_points WHERE run_id=? ORDER BY rowid", (run_id,)).fetchall()


def get_repetitions(run_id, conn=None):
    c = conn or connection()
    return c.execute(
        "SELECT point_index,repetition,phase,ctx,ok,error,gen_tps,prompt_tps,char_per_s,"
        "load_ms,ttft_ms,total_ms,generated_tokens,prompt_tokens,timing_source,raw_timing,"
        "started_at,ended_at FROM bench_repetitions WHERE run_id=? "
        "ORDER BY point_index,CASE phase WHEN 'warmup' THEN 0 ELSE 1 END,repetition",
        (run_id,)).fetchall()


def delete_run_with_points(id, conn=None):
    """Transactionally remove repetition/point children and their run."""
    c = conn or connection()
    try:
        c.execute("BEGIN")
        c.execute("DELETE FROM bench_repetitions WHERE run_id=?", (id,))
        c.execute("DELETE FROM bench_points WHERE run_id=?", (id,))
        cur = c.execute("DELETE FROM bench_runs WHERE id=?", (id,))
        c.commit()
        return cur.rowcount
    except Exception:
        c.rollback()
        raise


def reconcile_interrupted(at, reason="monitor restarted while benchmark was active", conn=None):
    c = conn or connection()
    cur = c.execute(
        "UPDATE bench_runs SET status='interrupted',ended_at=COALESCE(ended_at,?),"
        "error=COALESCE(error,?) WHERE status IN ('queued','running')",
        (int(at), str(reason)[:300]))
    c.commit()
    return cur.rowcount


def quarantine_invalid_token_timing(reason=INVALID_TOKEN_TIMING_REASON, conn=None):
    """Fail closed for historical runs produced before the multi-token guard.

    Old llama.cpp adapters could turn a one-token / 0.001 ms native timing into
    an enormous but meaningless tok/s value.  Keep every point and repetition
    for audit, but remove such runs from the official ``done`` population.

    A run is quarantined only when it has measured token-throughput rows and
    *all* of those rows used fewer than two generated tokens.  This deliberately
    avoids a model-size or tok/s threshold, since genuinely fast small models
    must remain valid.
    """
    c = conn or connection()
    cur = c.execute(
        "UPDATE bench_runs SET status='invalid',error=COALESCE(error,?) "
        "WHERE status='done' "
        "AND EXISTS (SELECT 1 FROM bench_repetitions r "
        "            WHERE r.run_id=bench_runs.id AND r.phase='measured' "
        "              AND r.ok=1 AND r.gen_tps IS NOT NULL "
        "              AND COALESCE(r.generated_tokens,0)<2) "
        "AND NOT EXISTS (SELECT 1 FROM bench_repetitions r "
        "                WHERE r.run_id=bench_runs.id AND r.phase='measured' "
        "                  AND r.ok=1 AND r.gen_tps IS NOT NULL "
        "                  AND COALESCE(r.generated_tokens,0)>=2)",
        (str(reason)[:300],))
    c.commit()
    return cur.rowcount


def history_for_model(model, limit=20, target_id=None, conn=None):
    c = conn or connection()
    q = "SELECT id,created_at,summary FROM bench_runs WHERE model=? AND status='done' "
    args = [model]
    if target_id:
        q += "AND COALESCE(target_id,'ollama-legacy')=? "
        args.append(target_id)
    q += "ORDER BY created_at DESC LIMIT ?"
    args.append(int(limit))
    return c.execute(q, args).fetchall()
