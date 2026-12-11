#!/usr/bin/env bash
# Sequential CPU export + 250-sample LibriSpeech benchmark schedule.
#
# Runs Phases 0-5 from the agreed CPU experiment plan:
#   Phase 0: Baselines (PyTorch FP32, CTranslate2 FP32 & INT8)
#   Phase 1: Torch quantization with vs without torch.compile
#   Phase 2: Structured head pruning (P1: prune-custom FP32, P3: prune-custom + torch-dynamic-int8 + compile)
#   Phase 3: Encoder-window truncation after pruning (W1: window-20, W2: window-adaptive, W3: dynamic-int8 + compile + window-20)
#   Phase 4: OpenVINO (FP32, FP16, INT8, INT8/INT4, INT4, GELU fusion, prune-custom, window-20)
#   Phase 5: ONNX Runtime (FP32, dynamic-int8, static-int8, prune-custom, window-20)
#   Phase 6: NNI head pruning (P2a: prune-nni-l1, P2b: prune-nni-l2-activation) — run last
#
# Usage:
#   ./experiments/run_schedule.sh --threads 4
#   ./experiments/run_schedule.sh --dry-run
#   ./experiments/run_schedule.sh --phases 0,1,2,3
#   ./experiments/run_schedule.sh --only B0,T1,T2,P1,W1
#   ./experiments/run_schedule.sh --summary-only

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

# ---------------------------------------------------------------------------
# Configurable defaults (override via env vars or CLI flags)
# ---------------------------------------------------------------------------
MODEL="${MODEL:-large-v3}"
THREADS="${THREADS:-$(nproc 2>/dev/null || echo 4)}"
SUBSET="${SUBSET:-clean}"
TEST_SPLIT="${TEST_SPLIT:-test}"
TEST_MANIFEST="${TEST_MANIFEST:-}"
TEST_LIMIT="${TEST_LIMIT:-250}"
TEST_SEED="${TEST_SEED:-42}"
CALIB_SPLIT="${CALIB_SPLIT:-validation}"
CALIB_MANIFEST="${CALIB_MANIFEST:-}"
CALIB_LIMIT="${CALIB_LIMIT:-50}"
CALIB_SEED="${CALIB_SEED:-0}"
DOWNLOAD_ROOT="${DOWNLOAD_ROOT:-}"
MODES="${MODES:-offline}"
CHUNK_S="${CHUNK_S:-5.0}"
STRATEGY="${STRATEGY:-independent}"
WINDOW_OVERLAP="${WINDOW_OVERLAP:-2.0}"
ENCODER_KEEP="${ENCODER_KEEP:-0.4}"
DECODER_KEEP="${DECODER_KEEP:-0.9}"
PHASES="${PHASES:-0,1,2,3,4,5,6}"
ONLY="${ONLY:-}"
MODELS_DIR="${MODELS_DIR:-}"
RESULTS_DIR="${RESULTS_DIR:-}"
FORCE=0
DRY_RUN=0
CONTINUE_ON_ERROR=0
SUMMARY_ONLY=0
CLEANUP_ARTIFACTS=0

usage() {
    cat <<EOF
Usage: $(basename "$0") [OPTIONS]

Run the sequential CPU Whisper optimization export + benchmark schedule.

Options:
  --model NAME            Whisper checkpoint (default: ${MODEL})
  --threads N             CPU thread count (default: ${THREADS})
  --subset clean|other    LibriSpeech subset (default: ${SUBSET})
  --test-manifest PATH    Local JSONL manifest for test utterances (skips HF datasets)
  --test-limit N          Number of test utterances (default: ${TEST_LIMIT})
  --test-seed N           Shuffle seed for test utterances (default: ${TEST_SEED})
  --calib-manifest PATH   Local JSONL manifest for calibration utterances
  --calib-limit N         Number of validation calibration utterances (default: ${CALIB_LIMIT})
  --calib-seed N          Shuffle seed for calibration utterances (default: ${CALIB_SEED})
  --download-root DIR     Cache directory for Whisper / CTranslate2 weights
  --mode LIST             Space-separated benchmark modes: "offline" or "offline streaming" (default: ${MODES})
  --chunk-s SEC           Streaming chunk length in seconds (default: ${CHUNK_S})
  --window-overlap SEC    Overlapped chunking overlap in seconds (default: ${WINDOW_OVERLAP})
  --encoder-keep RATIO    Encoder head keep ratio for pruning (default: ${ENCODER_KEEP})
  --decoder-keep RATIO    Decoder head keep ratio for pruning (default: ${DECODER_KEEP})
  --phases LIST           Comma-separated phases to run: 0,1,2,3,4,5,6 (default: ${PHASES})
  --only LIST             Comma-separated experiment IDs (e.g. B0,T1,T2,OV5,OX6)
  --models-dir DIR        Directory for exported artifacts (default: models/schedule/<model>)
  --results-dir DIR       Directory for JSON reports and summary (default: results/schedule/<model>)
  --force                 Re-export and re-benchmark even if outputs already exist
  --cleanup-artifacts     Delete each run's exported model directory after its JSON report succeeds
  --continue-on-error     Log failed runs to failures.log and continue the schedule
  --dry-run               Print every command without executing it
  --summary-only          Generate summary.md / summary.csv from existing JSON reports
  -h, --help              Show this help message

Environment overrides for Python interpreters (defaults to active venv or sibling venvs):
  PYTHON, TORCH_PYTHON, NNI_PYTHON, OV_PYTHON, ONNX_PYTHON, CT2_PYTHON
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model) MODEL="$2"; shift 2 ;;
        --threads) THREADS="$2"; shift 2 ;;
        --subset) SUBSET="$2"; shift 2 ;;
        --test-manifest) TEST_MANIFEST="$2"; shift 2 ;;
        --test-limit) TEST_LIMIT="$2"; shift 2 ;;
        --test-seed) TEST_SEED="$2"; shift 2 ;;
        --calib-manifest) CALIB_MANIFEST="$2"; shift 2 ;;
        --calib-limit) CALIB_LIMIT="$2"; shift 2 ;;
        --calib-seed) CALIB_SEED="$2"; shift 2 ;;
        --download-root) DOWNLOAD_ROOT="$2"; shift 2 ;;
        --mode) MODES="$2"; shift 2 ;;
        --chunk-s) CHUNK_S="$2"; shift 2 ;;
        --window-overlap) WINDOW_OVERLAP="$2"; shift 2 ;;
        --encoder-keep) ENCODER_KEEP="$2"; shift 2 ;;
        --decoder-keep) DECODER_KEEP="$2"; shift 2 ;;
        --phases) PHASES="$2"; shift 2 ;;
        --only) ONLY="$2"; shift 2 ;;
        --models-dir) MODELS_DIR="$2"; shift 2 ;;
        --results-dir) RESULTS_DIR="$2"; shift 2 ;;
        --force) FORCE=1; shift ;;
        --cleanup-artifacts) CLEANUP_ARTIFACTS=1; shift ;;
        --continue-on-error) CONTINUE_ON_ERROR=1; shift ;;
        --dry-run) DRY_RUN=1; shift ;;
        --summary-only) SUMMARY_ONLY=1; shift ;;
        -h|--help) usage; exit 0 ;;
        *) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    esac
done

# Normalize common underscore spelling (e.g. large_v3 -> large-v3)
if [[ "$MODEL" == "large_v3" ]]; then
    MODEL="large-v3"
fi

MODELS_DIR="${MODELS_DIR:-$REPO_ROOT/models/schedule/$MODEL}"
RESULTS_DIR="${RESULTS_DIR:-$REPO_ROOT/results/schedule/$MODEL}"

# ---------------------------------------------------------------------------
# Python interpreter resolution
# ---------------------------------------------------------------------------
_default_python() {
    if [[ -n "${PYTHON:-}" ]]; then
        echo "$PYTHON"
    elif [[ -n "${VIRTUAL_ENV:-}" && -x "$VIRTUAL_ENV/bin/python" ]]; then
        echo "$VIRTUAL_ENV/bin/python"
    elif [[ -x "$REPO_ROOT/.venv/bin/python" ]]; then
        echo "$REPO_ROOT/.venv/bin/python"
    elif [[ -x "/home/pole/whisper-rt/.venv/bin/python" ]]; then
        echo "/home/pole/whisper-rt/.venv/bin/python"
    else
        command -v python3 || command -v python
    fi
}

_pick_python() {
    local override="$1"
    local candidate="$2"
    if [[ -n "$override" ]]; then
        echo "$override"
    elif [[ -x "$candidate" ]]; then
        echo "$candidate"
    else
        _default_python
    fi
}

DEFAULT_PY="$(_default_python)"
TORCH_PYTHON="$(_pick_python "${TORCH_PYTHON:-}" "/home/pole/whisper-rt/.venv/bin/python")"
NNI_PYTHON="$(_pick_python "${NNI_PYTHON:-}" "/home/pole/whisper-rt/.venv-nni/bin/python")"
OV_PYTHON="$(_pick_python "${OV_PYTHON:-}" "/home/pole/whisper-rt/.venv-openvino/bin/python")"
ONNX_PYTHON="$(_pick_python "${ONNX_PYTHON:-}" "/home/pole/whisper-rt/.venv-onnx/bin/python")"
if [[ -n "${PRUNED_ONNX_PYTHON:-}" ]]; then
    PRUNED_ONNX_PYTHON="$PRUNED_ONNX_PYTHON"
elif "$ONNX_PYTHON" -c "import openvino, optimum.intel" >/dev/null 2>&1; then
    PRUNED_ONNX_PYTHON="$ONNX_PYTHON"
else
    PRUNED_ONNX_PYTHON="$OV_PYTHON"
fi
CT2_PYTHON="${CT2_PYTHON:-$DEFAULT_PY}"

export PYTHONPATH="$REPO_ROOT/src${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="$THREADS"
export MKL_NUM_THREADS="$THREADS"
export OPENBLAS_NUM_THREADS="$THREADS"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
FAILURES=0
SKIPPED=0
RAN=0

log() {
    printf '[%s] %s\n' "$(date '+%Y-%m-%d %H:%M:%S')" "$*"
}

should_run() {
    local phase="$1"
    local id="$2"
    if [[ -n "$ONLY" ]]; then
        [[ ",$ONLY," == *",$id,"* ]]
        return
    fi
    [[ ",$PHASES," == *",$phase,"* ]]
}

print_cmd() {
    local out=""
    local arg
    for arg in "$@"; do
        out+=" $(printf '%q' "$arg")"
    done
    echo "${out# }"
}

exec_cmd() {
    if [[ "$DRY_RUN" -eq 1 ]]; then
        echo "  [dry-run] $(print_cmd "$@")"
        return 0
    fi
    "$@"
}

run_step() {
    local phase="$1"
    local id="$2"
    local desc="$3"
    local report="$4"
    shift 4

    if ! should_run "$phase" "$id"; then
        return 0
    fi

    if [[ "$FORCE" -eq 0 && -f "$report" ]]; then
        log "[Phase $phase | $id] SKIP (report already exists: $report)"
        SKIPPED=$((SKIPPED + 1))
        return 0
    fi

    log "[Phase $phase | $id] START: $desc"
    if "$@" && { [[ "$DRY_RUN" -eq 1 ]] || [[ -f "$report" ]]; }; then
        RAN=$((RAN + 1))
        log "[Phase $phase | $id] DONE -> $report"
    else
        local rc=$?
        [[ "$rc" -eq 0 ]] && rc=1
        FAILURES=$((FAILURES + 1))
        log "[Phase $phase | $id] FAILED (exit $rc)"
        if [[ "$DRY_RUN" -eq 0 ]]; then
            mkdir -p "$RESULTS_DIR"
            printf '%s\t%s\texit=%d\t%s\n' "$(date -Iseconds)" "$id" "$rc" "$desc" >> "$RESULTS_DIR/failures.log"
        fi
        if [[ "$CONTINUE_ON_ERROR" -eq 0 ]]; then
            exit "$rc"
        fi
    fi
}

# Common CLI argument builders
bench_common_args() {
    local -a mode_arr=()
    read -r -a mode_arr <<< "$MODES"
    local -a args=(
        --device cpu
        --threads "$THREADS"
        --limit "$TEST_LIMIT"
        --shuffle
        --seed "$TEST_SEED"
        --mode "${mode_arr[@]}"
        --strategy "$STRATEGY"
        --chunk-s "$CHUNK_S"
        --warmup
    )
    if [[ -n "$TEST_MANIFEST" ]]; then
        args+=(--manifest "$TEST_MANIFEST")
    else
        args+=(--subset "$SUBSET" --split "$TEST_SPLIT")
    fi
    if [[ -n "$DOWNLOAD_ROOT" ]]; then
        args+=(--download-root "$DOWNLOAD_ROOT")
    fi
    printf '%s\n' "${args[@]}"
}

export_calib_args() {
    local -a args=(
        --limit "$CALIB_LIMIT"
        --shuffle
        --seed "$CALIB_SEED"
    )
    if [[ -n "$CALIB_MANIFEST" ]]; then
        args+=(--calibration-data "$CALIB_MANIFEST")
    else
        args+=(--subset "$SUBSET" --split "$CALIB_SPLIT")
    fi
    printf '%s\n' "${args[@]}"
}

export_bench_args() {
    local report="$1"
    local -a mode_arr=()
    read -r -a mode_arr <<< "$MODES"
    local -a args=(
        --bench
        --bench-limit "$TEST_LIMIT"
        --bench-shuffle
        --bench-seed "$TEST_SEED"
        --bench-mode "${mode_arr[@]}"
        --bench-strategy "$STRATEGY"
        --bench-chunk-s "$CHUNK_S"
        --warmup
        --bench-output "$report"
    )
    if [[ -n "$TEST_MANIFEST" ]]; then
        args+=(--bench-manifest "$TEST_MANIFEST")
    else
        args+=(--subset "$SUBSET" --bench-split "$TEST_SPLIT")
    fi
    printf '%s\n' "${args[@]}"
}

# 1) Direct whisper-bench execution (fresh process)
do_bench() {
    local py="$1"
    local report="$2"
    shift 2
    local -a common=()
    mapfile -t common < <(bench_common_args)
    exec_cmd "$py" -m whisper_realtime.cli \
        "$@" \
        "${common[@]}" \
        --output "$report"
}

# 2) Separate export followed by fresh-process whisper-bench (keeps inference RSS clean)
do_export_then_bench() {
    local export_py="$1"
    local bench_py="$2"
    local steps="$3"
    local needs_calib="$4"
    local artifact_dir="$5"
    local engine="$6"
    local report="$7"
    shift 7
    # Remaining args are extra flags for whisper-bench (e.g. --quantization static-int8 --compile)
    local -a bench_extra=("$@")

    if [[ "$FORCE" -eq 1 || ! -d "$artifact_dir" || -z "$(ls -A "$artifact_dir" 2>/dev/null)" ]]; then
        local -a exp_cmd=(
            "$export_py" -m whisper_realtime.optimizations.cli
            --model "$MODEL"
            --steps "$steps"
            --device cpu
            --threads "$THREADS"
            --encoder-keep-ratio "$ENCODER_KEEP"
            --decoder-keep-ratio "$DECODER_KEEP"
            --window-overlap "$WINDOW_OVERLAP"
            --output "$artifact_dir"
            --force
        )
        if [[ -n "$DOWNLOAD_ROOT" ]]; then
            exp_cmd+=(--download-root "$DOWNLOAD_ROOT")
        fi
        if [[ "$needs_calib" -eq 1 ]]; then
            local -a calib=()
            mapfile -t calib < <(export_calib_args)
            exp_cmd+=("${calib[@]}")
        fi
        exec_cmd "${exp_cmd[@]}"
    else
        log "  reusing existing artifact: $artifact_dir"
    fi

    local -a common=()
    mapfile -t common < <(bench_common_args)
    exec_cmd "$bench_py" -m whisper_realtime.cli \
        --engine "$engine" \
        --model "$artifact_dir" \
        "${bench_extra[@]}" \
        "${common[@]}" \
        --output "$report"

    if [[ "$CLEANUP_ARTIFACTS" -eq 1 && "$DRY_RUN" -eq 0 && -f "$report" && -d "$artifact_dir" ]]; then
        log "  cleanup artifact: $artifact_dir"
        rm -rf "$artifact_dir"
    fi
}

# 3) Combined whisper-export --bench (used for in-memory pruning & overlapped window-20/adaptive)
do_export_and_bench() {
    local py="$1"
    local steps="$2"
    local needs_calib="$3"
    local artifact_dir="$4"   # empty string for in-memory Torch pipelines
    local report="$5"

    local -a cmd=(
        "$py" -m whisper_realtime.optimizations.cli
        --model "$MODEL"
        --steps "$steps"
        --device cpu
        --threads "$THREADS"
        --encoder-keep-ratio "$ENCODER_KEEP"
        --decoder-keep-ratio "$DECODER_KEEP"
        --window-overlap "$WINDOW_OVERLAP"
    )
    if [[ -n "$artifact_dir" ]]; then
        cmd+=(--output "$artifact_dir" --force)
    fi
    if [[ -n "$DOWNLOAD_ROOT" ]]; then
        cmd+=(--download-root "$DOWNLOAD_ROOT")
    fi
    if [[ "$needs_calib" -eq 1 ]]; then
        local -a calib=()
        mapfile -t calib < <(export_calib_args)
        cmd+=("${calib[@]}")
    fi
    local -a bargs=()
    mapfile -t bargs < <(export_bench_args "$report")
    cmd+=("${bargs[@]}")
    exec_cmd "${cmd[@]}"

    if [[ "$CLEANUP_ARTIFACTS" -eq 1 && "$DRY_RUN" -eq 0 && -n "$artifact_dir" && -f "$report" && -d "$artifact_dir" ]]; then
        log "  cleanup artifact: $artifact_dir"
        rm -rf "$artifact_dir"
    fi
}

generate_summary() {
    if [[ ! -d "$RESULTS_DIR" ]]; then
        log "No results directory found at $RESULTS_DIR"
        return 0
    fi
    "$DEFAULT_PY" - "$RESULTS_DIR" <<'PY'
import csv
import json
import sys
from pathlib import Path

results_dir = Path(sys.argv[1])
files = sorted(results_dir.glob("*.json"))
if not files:
    print(f"No JSON reports found in {results_dir}")
    raise SystemExit(0)

rows = []
for path in files:
    data = json.loads(path.read_text(encoding="utf-8"))
    exp_id = path.stem.split("_", 1)[0]
    off = data.get("offline") or {}
    st = data.get("streaming") or {}

    def pct(v):
        return f"{100.0 * v:.2f}%" if isinstance(v, (int, float)) else "-"

    def num(v, fmt="{:.3f}"):
        return fmt.format(v) if isinstance(v, (int, float)) else "-"

    def ms(v):
        return f"{1000.0 * v:.1f}" if isinstance(v, (int, float)) else "-"

    rows.append({
        "id": exp_id,
        "file": path.name,
        "engine": data.get("engine", "-"),
        "off_wer": pct((off.get("wer") or {}).get("micro")),
        "off_rtf": num(off.get("rtf_corpus")),
        "off_p50_ms": ms((off.get("latency_s") or {}).get("p50")),
        "off_p90_ms": ms((off.get("latency_s") or {}).get("p90")),
        "st_wer": pct((st.get("wer") or {}).get("micro")),
        "st_rtf": num(st.get("rtf_corpus")),
        "st_p90_ms": ms((st.get("chunk_latency_s") or {}).get("p90")),
        "st_miss": pct(st.get("deadline_miss_rate")),
        "rss_mib": num(data.get("peak_process_rss_mib"), "{:.1f}"),
        "energy_j": num(off.get("energy_j_total"), "{:.1f}"),
    })

headers = [
    ("id", "ID"),
    ("engine", "Engine"),
    ("off_wer", "Off WER"),
    ("off_rtf", "Off RTF"),
    ("off_p50_ms", "Off p50 (ms)"),
    ("off_p90_ms", "Off p90 (ms)"),
    ("st_wer", "Str WER"),
    ("st_rtf", "Str RTF"),
    ("st_p90_ms", "Str p90 (ms)"),
    ("st_miss", "Miss %"),
    ("rss_mib", "Peak RSS (MiB)"),
    ("energy_j", "Off Energy (J)"),
]

md_lines = [
    "| " + " | ".join(title for _, title in headers) + " |",
    "| " + " | ".join("---" for _ in headers) + " |",
]
for row in rows:
    md_lines.append("| " + " | ".join(str(row[key]) for key, _ in headers) + " |")
md = "\n".join(md_lines) + "\n"

(results_dir / "summary.md").write_text(md, encoding="utf-8")
with (results_dir / "summary.csv").open("w", newline="", encoding="utf-8") as handle:
    writer = csv.DictWriter(handle, fieldnames=[k for k, _ in headers] + ["file"])
    writer.writeheader()
    writer.writerows(rows)

print()
print(md)
print(f"Saved: {results_dir / 'summary.md'}")
print(f"Saved: {results_dir / 'summary.csv'}")
PY
}

# ---------------------------------------------------------------------------
# Entrypoint
# ---------------------------------------------------------------------------
if [[ "$SUMMARY_ONLY" -eq 1 ]]; then
    generate_summary
    exit 0
fi

log "========================================================================"
log "Whisper CPU Optimization Schedule"
log "  model=$MODEL  threads=$THREADS  subset=$SUBSET"
log "  test: split=$TEST_SPLIT limit=$TEST_LIMIT seed=$TEST_SEED"
log "  calib: split=$CALIB_SPLIT limit=$CALIB_LIMIT seed=$CALIB_SEED"
log "  pruning: encoder_keep=$ENCODER_KEEP decoder_keep=$DECODER_KEEP"
log "  window_overlap=${WINDOW_OVERLAP}s  modes=($MODES)  streaming=${STRATEGY} chunk=${CHUNK_S}s"
log "  phases=$PHASES  only=${ONLY:-<all>}  force=$FORCE  dry_run=$DRY_RUN"
log "  models_dir=$MODELS_DIR"
log "  results_dir=$RESULTS_DIR"
log "  interpreters:"
log "    torch=$TORCH_PYTHON"
log "    nni=$NNI_PYTHON"
log "    openvino=$OV_PYTHON"
log "    onnx=$ONNX_PYTHON"
log "    ctranslate2=$CT2_PYTHON"
log "========================================================================"

if [[ "$DRY_RUN" -eq 0 ]]; then
    mkdir -p "$MODELS_DIR" "$RESULTS_DIR"
fi

# ---------------------------------------------------------------------------
# Phase 0 — Baselines (CPU)
# ---------------------------------------------------------------------------
run_step 0 B0 "PyTorch FP32 baseline" \
    "$RESULTS_DIR/B0_whisper_fp32.json" \
    do_bench "$TORCH_PYTHON" "$RESULTS_DIR/B0_whisper_fp32.json" \
    --engine whisper --model "$MODEL" --no-compile

run_step 0 B1a "CTranslate2 FP32 baseline" \
    "$RESULTS_DIR/B1a_ctranslate2_fp32.json" \
    do_bench "$CT2_PYTHON" "$RESULTS_DIR/B1a_ctranslate2_fp32.json" \
    --engine ctranslate2 --model "$MODEL" --compute-type float32

run_step 0 B1b "CTranslate2 INT8 baseline" \
    "$RESULTS_DIR/B1b_ctranslate2_int8.json" \
    do_bench "$CT2_PYTHON" "$RESULTS_DIR/B1b_ctranslate2_int8.json" \
    --engine ctranslate2 --model "$MODEL" --compute-type int8

# ---------------------------------------------------------------------------
# Phase 1 — Torch Quantization (with vs without torch.compile)
# Note: After Phase 1, uncompiled torch-static-int8 is excluded.
# ---------------------------------------------------------------------------
TORCH_STATIC_DIR="$MODELS_DIR/torch-static-int8"

run_step 1 T1 "TorchAO static INT8 (no compile)" \
    "$RESULTS_DIR/T1_torch_static_int8.json" \
    do_export_then_bench "$TORCH_PYTHON" "$TORCH_PYTHON" \
    "torch-static-int8" 1 "$TORCH_STATIC_DIR" torch "$RESULTS_DIR/T1_torch_static_int8.json" \
    --quantization static-int8 --no-compile

run_step 1 T2 "TorchAO static INT8 + torch.compile" \
    "$RESULTS_DIR/T2_torch_static_int8_compile.json" \
    do_export_then_bench "$TORCH_PYTHON" "$TORCH_PYTHON" \
    "torch-static-int8" 1 "$TORCH_STATIC_DIR" torch "$RESULTS_DIR/T2_torch_static_int8_compile.json" \
    --quantization static-int8 --compile

run_step 1 T3 "PyTorch dynamic INT8 (no compile)" \
    "$RESULTS_DIR/T3_torch_dynamic_int8.json" \
    do_bench "$TORCH_PYTHON" "$RESULTS_DIR/T3_torch_dynamic_int8.json" \
    --engine whisper --model "$MODEL" --quantization dynamic-int8 --no-compile

run_step 1 T4 "PyTorch dynamic INT8 + torch.compile" \
    "$RESULTS_DIR/T4_torch_dynamic_int8_compile.json" \
    do_bench "$TORCH_PYTHON" "$RESULTS_DIR/T4_torch_dynamic_int8_compile.json" \
    --engine whisper --model "$MODEL" --quantization dynamic-int8 --compile

# ---------------------------------------------------------------------------
# Phase 2 — Structured Head Pruning (PyTorch, prune-custom)
# ---------------------------------------------------------------------------
run_step 2 P1 "Structured head pruning (prune-custom, FP32)" \
    "$RESULTS_DIR/P1_prune_custom_torch.json" \
    do_export_and_bench "$TORCH_PYTHON" \
    "prune-custom,torch" 1 "" "$RESULTS_DIR/P1_prune_custom_torch.json"

run_step 2 P3 "prune-custom + PyTorch dynamic INT8 + compile" \
    "$RESULTS_DIR/P3_prune_custom_torch_dynamic_int8_compile.json" \
    do_export_and_bench "$TORCH_PYTHON" \
    "prune-custom,torch-dynamic-int8,compile" 1 "" \
    "$RESULTS_DIR/P3_prune_custom_torch_dynamic_int8_compile.json"

# ---------------------------------------------------------------------------
# Phase 3 — Audio / Encoder-Window Truncation (ONLY after pruning)
# ---------------------------------------------------------------------------
run_step 3 W1 "prune-custom + Torch FP32 + window-20 (overlapped)" \
    "$RESULTS_DIR/W1_prune_custom_torch_window20.json" \
    do_export_and_bench "$TORCH_PYTHON" \
    "prune-custom,torch,window-20" 1 "" "$RESULTS_DIR/W1_prune_custom_torch_window20.json"

run_step 3 W2 "prune-custom + Torch FP32 + window-adaptive (overlapped)" \
    "$RESULTS_DIR/W2_prune_custom_torch_window_adaptive.json" \
    do_export_and_bench "$TORCH_PYTHON" \
    "prune-custom,torch,window-adaptive" 1 "" "$RESULTS_DIR/W2_prune_custom_torch_window_adaptive.json"

run_step 3 W3 "prune-custom + PyTorch dynamic INT8 + compile + window-20" \
    "$RESULTS_DIR/W3_prune_custom_torch_dynamic_int8_compile_window20.json" \
    do_export_and_bench "$TORCH_PYTHON" \
    "prune-custom,torch-dynamic-int8,compile,window-20" 1 "" \
    "$RESULTS_DIR/W3_prune_custom_torch_dynamic_int8_compile_window20.json"

# ---------------------------------------------------------------------------
# Phase 4 — OpenVINO (CPU)
# ---------------------------------------------------------------------------
run_step 4 OV1a "OpenVINO FP32" \
    "$RESULTS_DIR/OV1a_openvino_fp32.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "openvino-fp32" 0 "$MODELS_DIR/ov-fp32" openvino \
    "$RESULTS_DIR/OV1a_openvino_fp32.json" --weight-format fp32

run_step 4 OV1b "OpenVINO FP16" \
    "$RESULTS_DIR/OV1b_openvino_fp16.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "openvino-fp16" 0 "$MODELS_DIR/ov-fp16" openvino \
    "$RESULTS_DIR/OV1b_openvino_fp16.json" --weight-format fp16

run_step 4 OV2 "OpenVINO INT8 (encoder + decoder)" \
    "$RESULTS_DIR/OV2_openvino_int8.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "openvino,ov-int8" 0 "$MODELS_DIR/ov-int8" openvino \
    "$RESULTS_DIR/OV2_openvino_int8.json" --weight-format int8

run_step 4 OV3a "OpenVINO INT8 encoder + INT4 decoder" \
    "$RESULTS_DIR/OV3a_openvino_int8_int4.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "openvino,ov-int8-int4" 0 "$MODELS_DIR/ov-int8-int4" openvino \
    "$RESULTS_DIR/OV3a_openvino_int8_int4.json" --weight-format int8

run_step 4 OV3b "OpenVINO INT4 (encoder + decoder)" \
    "$RESULTS_DIR/OV3b_openvino_int4.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "openvino,ov-int4" 0 "$MODELS_DIR/ov-int4" openvino \
    "$RESULTS_DIR/OV3b_openvino_int4.json" --weight-format int4

run_step 4 OV4 "OpenVINO GELU fusion + INT8/INT4" \
    "$RESULTS_DIR/OV4_openvino_gelu_int8_int4.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "openvino,gelu-fuse,ov-int8-int4" 1 "$MODELS_DIR/ov-gelu-int8-int4" openvino \
    "$RESULTS_DIR/OV4_openvino_gelu_int8_int4.json" --weight-format int8

run_step 4 OV5 "prune-custom + OpenVINO INT8/INT4" \
    "$RESULTS_DIR/OV5_prune_custom_openvino_int8_int4.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "prune-custom,openvino,ov-int8-int4" 1 "$MODELS_DIR/ov-prune-custom-int8-int4" openvino \
    "$RESULTS_DIR/OV5_prune_custom_openvino_int8_int4.json" --weight-format int8

run_step 4 OV6 "prune-custom + OpenVINO GELU fusion + INT8/INT4" \
    "$RESULTS_DIR/OV6_prune_custom_openvino_gelu_int8_int4.json" \
    do_export_then_bench "$OV_PYTHON" "$OV_PYTHON" \
    "prune-custom,openvino,gelu-fuse,ov-int8-int4" 1 "$MODELS_DIR/ov-prune-custom-gelu-int8-int4" openvino \
    "$RESULTS_DIR/OV6_prune_custom_openvino_gelu_int8_int4.json" --weight-format int8

run_step 4 OV7 "prune-custom + OpenVINO INT8/INT4 + window-20" \
    "$RESULTS_DIR/OV7_prune_custom_openvino_int8_int4_window20.json" \
    do_export_and_bench "$OV_PYTHON" \
    "prune-custom,openvino,ov-int8-int4,window-20" 1 \
    "$MODELS_DIR/ov-prune-custom-int8-int4-window20" \
    "$RESULTS_DIR/OV7_prune_custom_openvino_int8_int4_window20.json"

run_step 4 OV8 "prune-custom + OpenVINO GELU fusion + INT8/INT4 + window-20" \
    "$RESULTS_DIR/OV8_prune_custom_openvino_gelu_int8_int4_window20.json" \
    do_export_and_bench "$OV_PYTHON" \
    "prune-custom,openvino,gelu-fuse,ov-int8-int4,window-20" 1 \
    "$MODELS_DIR/ov-prune-custom-gelu-int8-int4-window20" \
    "$RESULTS_DIR/OV8_prune_custom_openvino_gelu_int8_int4_window20.json"

# ---------------------------------------------------------------------------
# Phase 5 — ONNX Runtime (CPU)
# ---------------------------------------------------------------------------
run_step 5 OX1 "ONNX FP32" \
    "$RESULTS_DIR/OX1_onnx_fp32.json" \
    do_export_then_bench "$ONNX_PYTHON" "$ONNX_PYTHON" \
    "onnx" 0 "$MODELS_DIR/onnx-fp32" onnx \
    "$RESULTS_DIR/OX1_onnx_fp32.json" --dtype fp32

run_step 5 OX2 "ONNX dynamic INT8" \
    "$RESULTS_DIR/OX2_onnx_dynamic_int8.json" \
    do_export_then_bench "$ONNX_PYTHON" "$ONNX_PYTHON" \
    "onnx,onnx-dynamic-int8" 0 "$MODELS_DIR/onnx-dynamic-int8" onnx \
    "$RESULTS_DIR/OX2_onnx_dynamic_int8.json" --dtype fp32

run_step 5 OX3 "ONNX static QDQ INT8" \
    "$RESULTS_DIR/OX3_onnx_static_int8.json" \
    do_export_then_bench "$ONNX_PYTHON" "$ONNX_PYTHON" \
    "onnx,onnx-static-int8" 1 "$MODELS_DIR/onnx-static-int8" onnx \
    "$RESULTS_DIR/OX3_onnx_static_int8.json" --dtype fp32

run_step 5 OX4 "prune-custom + ONNX FP32" \
    "$RESULTS_DIR/OX4_prune_custom_onnx_fp32.json" \
    do_export_then_bench "$PRUNED_ONNX_PYTHON" "$PRUNED_ONNX_PYTHON" \
    "prune-custom,onnx" 1 "$MODELS_DIR/onnx-prune-custom-fp32" onnx \
    "$RESULTS_DIR/OX4_prune_custom_onnx_fp32.json" --dtype fp32

run_step 5 OX5 "prune-custom + ONNX dynamic INT8" \
    "$RESULTS_DIR/OX5_prune_custom_onnx_dynamic_int8.json" \
    do_export_then_bench "$PRUNED_ONNX_PYTHON" "$PRUNED_ONNX_PYTHON" \
    "prune-custom,onnx,onnx-dynamic-int8" 1 "$MODELS_DIR/onnx-prune-custom-dynamic-int8" onnx \
    "$RESULTS_DIR/OX5_prune_custom_onnx_dynamic_int8.json" --dtype fp32

run_step 5 OX6 "prune-custom + ONNX static QDQ INT8" \
    "$RESULTS_DIR/OX6_prune_custom_onnx_static_int8.json" \
    do_export_then_bench "$PRUNED_ONNX_PYTHON" "$PRUNED_ONNX_PYTHON" \
    "prune-custom,onnx,onnx-static-int8" 1 "$MODELS_DIR/onnx-prune-custom-static-int8" onnx \
    "$RESULTS_DIR/OX6_prune_custom_onnx_static_int8.json" --dtype fp32

run_step 5 OX7 "prune-custom + ONNX FP32 + window-20" \
    "$RESULTS_DIR/OX7_prune_custom_onnx_fp32_window20.json" \
    do_export_and_bench "$PRUNED_ONNX_PYTHON" \
    "prune-custom,onnx,window-20" 1 \
    "$MODELS_DIR/onnx-prune-custom-fp32-window20" \
    "$RESULTS_DIR/OX7_prune_custom_onnx_fp32_window20.json"

run_step 5 OX8 "prune-custom + ONNX dynamic INT8 + window-20" \
    "$RESULTS_DIR/OX8_prune_custom_onnx_dynamic_int8_window20.json" \
    do_export_and_bench "$PRUNED_ONNX_PYTHON" \
    "prune-custom,onnx,onnx-dynamic-int8,window-20" 1 \
    "$MODELS_DIR/onnx-prune-custom-dynamic-int8-window20" \
    "$RESULTS_DIR/OX8_prune_custom_onnx_dynamic_int8_window20.json"

run_step 5 OX9 "prune-custom + ONNX static QDQ INT8 + window-20" \
    "$RESULTS_DIR/OX9_prune_custom_onnx_static_int8_window20.json" \
    do_export_and_bench "$PRUNED_ONNX_PYTHON" \
    "prune-custom,onnx,onnx-static-int8,window-20" 1 \
    "$MODELS_DIR/onnx-prune-custom-static-int8-window20" \
    "$RESULTS_DIR/OX9_prune_custom_onnx_static_int8_window20.json"

# ---------------------------------------------------------------------------
# Phase 6 — NNI Head Pruning (run last)
# ---------------------------------------------------------------------------
run_step 6 P2a "Structured head pruning (prune-nni-l1, FP32)" \
    "$RESULTS_DIR/P2a_prune_nni_l1_torch.json" \
    do_export_and_bench "$NNI_PYTHON" \
    "prune-nni-l1,torch" 0 "" "$RESULTS_DIR/P2a_prune_nni_l1_torch.json"

run_step 6 P2b "Structured head pruning (prune-nni-l2-activation, FP32)" \
    "$RESULTS_DIR/P2b_prune_nni_l2_act_torch.json" \
    do_export_and_bench "$NNI_PYTHON" \
    "prune-nni-l2-activation,torch" 1 "" "$RESULTS_DIR/P2b_prune_nni_l2_act_torch.json"

# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------
log "========================================================================"
log "Finished: ran=$RAN  skipped=$SKIPPED  failures=$FAILURES"
log "========================================================================"

if [[ "$DRY_RUN" -eq 0 ]]; then
    generate_summary
fi

exit "$((FAILURES > 0 ? 1 : 0))"
