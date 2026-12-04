#!/usr/bin/env bash
# Terminal-Bench 2.1 for the model in this folder, in two jobs; every setting is in model.env.
#   ./run.sh serve [--gpu 0] [--port 8000]                1. launch vLLM (in the foreground)
#   ./run.sh eval  [--port 8000] [--label r1]             2. launch the eval against it (Harbor, Terminus 2, Dune)
#   ./run.sh       [--gpu 0] [--port 8000] [--label r1]   both: 1 in the background, then 2, then stop vLLM
# One run = one GPU. Three runs side by side:
#   for k in 1 2 3; do setsid -f ./run.sh --gpu $((k - 1)) --port $((8000 + k)) --label r$k > r$k.log 2>&1; done
# DRY_RUN=1 ./run.sh eval ... only writes the Harbor job configs and has Harbor validate them.
# Once per host first: bash ../setup.sh
set -euo pipefail
dir="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "$dir/../env.sh"
set -a; source "$dir/model.env"; set +a   # exported: the eval reads them from Python too
[ "${STATUS:-}" = blocked ] && { echo "$(basename "$dir") is blocked: $BLOCKED_REASON"; exit 1; }

job=both; case "${1:-}" in serve | eval) job="$1"; shift ;; esac
GPU=0 PORT=8000 LABEL=r1
while [ $# -gt 0 ]; do
    case "$1" in --gpu) GPU="$2" ;; --port) PORT="$2" ;; --label) LABEL="$2" ;; *) echo "unknown option $1"; exit 2 ;; esac
    shift 2
done
name="tb21fixed__${SERVED_MODEL_NAME}__${LABEL}"   # Harbor jobs: $PTE_JOBS/${name}__main and ${name}__povray

serve() {   # 1. vLLM on 127.0.0.1:$PORT, with the checkpoint, tokenizer and model code pinned to MODEL_REVISION
    hf_env="$(dirname "$PTE_SECRETS")/hf.env"; [ -f "$hf_env" ] && source "$hf_env"   # HF_TOKEN for gated models
    # shellcheck disable=SC2086  # VLLM_ENV and VLLM_ARGS are word lists
    exec env $VLLM_ENV HIP_VISIBLE_DEVICES="$GPU" vllm serve "$MODEL_ID" \
        --revision "$MODEL_REVISION" --tokenizer-revision "$MODEL_REVISION" --code-revision "$MODEL_REVISION" \
        --served-model-name "$SERVED_MODEL_NAME" --host 127.0.0.1 --port "$PORT" \
        --tensor-parallel-size "$TP" --max-model-len "$MAX_MODEL_LEN" --gpu-memory-utilization "$GPU_MEM_UTIL" \
        ${CHAT_TEMPLATE:+--chat-template "$dir/$CHAT_TEMPLATE"} $VLLM_ARGS
}

evaluate() {   # 2. Terminal-Bench 2.1 (repaired dataset) against the server on $PORT
    local py="$dir/../.venv/bin/python" harbor="$dir/../.venv/bin/harbor"
    for v in TEMPERATURE TOP_P TOP_K MIN_P PRESENCE_PENALTY REPETITION_PENALTY MAX_TOKENS TRIALS_AT_ONCE; do
        [ -n "${!v:-}" ] || { echo "model.env: $v is empty (every sampling value is sent explicitly)"; exit 1; }
    done
    curl -sf "http://127.0.0.1:$PORT/v1/models" | grep -q "\"$SERVED_MODEL_NAME\"" \
        || { echo "nothing serves $SERVED_MODEL_NAME on port $PORT"; exit 1; }
    [ -e "$PTE_JOBS/${name}__main" ] && { echo "$PTE_JOBS/${name}__main exists; use another --label"; exit 1; }
    source "$PTE_SECRETS"                                    # DAYTONA_API_URL, DAYTONA_API_KEY (Dune sandboxes)
    export VLLM_API_KEY=unused PYTHONPATH="$dir${PYTHONPATH:+:$PYTHONPATH}"   # agent variants live in this folder

    # The repaired dataset at its pinned revision, downloaded once.
    local data="$PTE_SHARED/datasets/terminal-bench-2.1-fixed@${TB21_REVISION:0:12}"
    if [ ! -f "$data/.complete" ]; then
        "$dir/../.venv/bin/hf" download "$TB21_DATASET" --repo-type dataset --revision "$TB21_REVISION" --local-dir "$data" > /dev/null
        [ "$(ls "$data/tasks" | wc -l)" = 89 ] || { echo "dataset download incomplete: $data"; exit 1; }
        touch "$data/.complete"
    fi

    # Two Harbor jobs, as Artificial Analysis ran TB 2.1: 88 tasks with a 7200 s agent timeout, and build-pov-ray alone
    # with its own 12000 s. max_retries 0: Harbor's retry deletes the failed trial; infrastructure errors are rerun below.
    local kwargs extra agent
    kwargs="$("$py" -c 'import json, os; e = os.environ
kw = {"max_tokens": int(e["MAX_TOKENS"]), "top_p": float(e["TOP_P"]), "presence_penalty": float(e["PRESENCE_PENALTY"]),
      "extra_body": {"top_k": int(e["TOP_K"]), "min_p": float(e["MIN_P"]), "repetition_penalty": float(e["REPETITION_PENALTY"])}}
if e.get("CHAT_TEMPLATE_KWARGS"): kw["extra_body"]["chat_template_kwargs"] = json.loads(e["CHAT_TEMPLATE_KWARGS"])
if e.get("STOP_SEQUENCES"): kw["stop"] = json.loads(e["STOP_SEQUENCES"])
print(json.dumps(kw))' )"
    extra="$("$py" -c 'import json, os; kw = json.loads(os.environ.get("AGENT_KWARGS") or "{}")
print("\n".join(f"      {k}: {json.dumps(v)}" for k, v in kw.items()))')"
    agent="name: terminus-2"; [ -n "${AGENT_IMPORT_PATH:-}" ] && agent="import_path: $AGENT_IMPORT_PATH"
    mkdir -p "$PTE_JOBS/configs"
    for part in main povray; do
        if [ "$part" = main ]; then n="$TRIALS_AT_ONCE" timeout="    override_timeout_sec: 7200" tasks="exclude_task_names"
        else n=1 timeout="" tasks="task_names"; fi
        cat > "$PTE_JOBS/configs/${name}__$part.yaml" <<EOF
job_name: ${name}__$part
jobs_dir: $PTE_JOBS
n_concurrent_trials: $n
retry:
  max_retries: 0
environment:
  type: daytona
agents:
  - $agent
    model_name: hosted_vllm/$SERVED_MODEL_NAME
$timeout
    kwargs:
      api_base: http://127.0.0.1:$PORT/v1
      max_turns: 250
      model_info: {max_input_tokens: $((MAX_MODEL_LEN - MAX_TOKENS)), max_output_tokens: $MAX_TOKENS, input_cost_per_token: 0, output_cost_per_token: 0}
      temperature: $TEMPERATURE
      llm_call_kwargs: $kwargs
$extra
datasets:
  - path: $data/tasks
    $tasks: [build-pov-ray]
EOF
    done
    if [ "${DRY_RUN:-0}" = 1 ]; then
        for part in main povray; do "$harbor" run -c "$PTE_JOBS/configs/${name}__$part.yaml" --dry-run | tail -1; done
        return
    fi

    # Queueing check: a run counts only if the server rarely had requests waiting (the 2 h limit is wall-clock).
    local waiting="$PTE_JOBS/configs/${name}.waiting"
    (while sleep 30; do curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^vllm:num_requests_waiting/ {s += $2} END {print s + 0}'; done) > "$waiting" &
    local sampler=$!
    "$harbor" run -c "$PTE_JOBS/configs/${name}__main.yaml" --quiet & local main=$!
    "$harbor" run -c "$PTE_JOBS/configs/${name}__povray.yaml" --quiet & local povray=$!
    wait "$main" "$povray" || true

    # Rerun infrastructure errors (sandbox, download, connection). Resume deletes the failed trials, so they are
    # copied to <job>.failed/ first. Agent and verifier timeouts and parse failures are model outcomes and stay.
    local infra="DaytonaInternalServerError DaytonaProcessNotFoundError DaytonaTimeoutError DownloadVerifierDirError ServiceUnavailableError APIConnectionError"
    for part in main povray; do
        local j="$PTE_JOBS/${name}__$part"
        "$py" - "$j" "$j.failed" $infra <<'PY'
import json, pathlib, shutil, sys
job, keep, types = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2]), set(sys.argv[3:])
for r in job.glob("*/result.json"):
    if (json.loads(r.read_text()).get("exception_info") or {}).get("exception_type") in types:
        shutil.copytree(r.parent, keep / r.parent.name, dirs_exist_ok=True)
PY
        # shellcheck disable=SC2046
        "$harbor" job resume -p "$j" $(printf -- '-f %s ' $infra) > /dev/null || true
    done
    kill "$sampler" 2>/dev/null || true

    # Score: passed tasks out of all 89 (a trial without a valid reward counts as 0).
    "$py" - "$PTE_JOBS/${name}__main" "$PTE_JOBS/${name}__povray" "$waiting" <<'PY'
import json, pathlib, sys
results = [json.loads(r.read_text()) for j in sys.argv[1:3] for r in pathlib.Path(j).glob("*/result.json")]
passed = sum(1 for d in results if ((((d.get("verifier_result") or {}).get("rewards")) or {}).get("reward") or 0) >= 1)
samples = [float(x) for x in open(sys.argv[3]).read().split()] or [0.0]
share = 100 * sum(x > 0 for x in samples) / len(samples)
print(f"{len(results)} trials, {passed} passed: {100 * passed / 89:.1f}% of 89 tasks")
print(f"requests waiting in {share:.0f}% of 30-s samples: {'valid' if share <= 5 else 'NOT valid (over 5%; rerun with fewer TRIALS_AT_ONCE)'}")
PY
}

case "$job" in
    serve) serve ;;
    eval) evaluate ;;
    both)
        mkdir -p "$PTE_LOGS"; log="$PTE_LOGS/vllm_${name}.log"
        serve > "$log" 2>&1 & vllm=$!
        trap 'kill "$vllm" 2> /dev/null; wait "$vllm" 2> /dev/null' EXIT
        until curl -sf "http://127.0.0.1:$PORT/health" > /dev/null; do
            kill -0 "$vllm" 2> /dev/null || { echo "vLLM exited; the end of $log:"; tail -20 "$log"; exit 1; }
            sleep 10
        done
        evaluate ;;
esac
