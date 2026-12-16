#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "$0")" && pwd)
usage() {
    cat <<'HELP'
Usage: bash run.sh MODE [ARG] [OPTIONS]
  reproduce           verify competition data, weights and byte-identical CSV
  predict [fit_dir]   predict on compatible Parquet files
  fit [resume_dir]    train and score the competition data (GPU)
  validate fit_dir    rebuild the historical controls (GPU)
  check [answer.csv]  validate recommendations against the configured inputs
  test                run small tests without data or weights
Options:
  --data-dir DIR      Parquet directory (DATA_DIR, default public_dataset)
  --requests FILE     request file inside that directory (predict/check only)
  --weights-dir DIR   model bundle (WEIGHTS_DIR, default neural/models)
  --work-dir DIR      parent for per-run directories (WORK_DIR, default runs)
  --output FILE       export an additional CSV at this path after validation
  --guard             use local systemd resource limits, disabled by default
Set PYTHON to an interpreter path to override .venv/bin/python or python3.
HELP
}
fail() { echo "$*" >&2; exit 2; }
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    fit|predict|reproduce|validate|check|test) mode=$1; shift ;;
    *) usage >&2; exit 2 ;;
esac
python=${PYTHON:-"$root/.venv/bin/python"}
if [[ -z ${PYTHON:-} && ! -x $python ]]; then python=python3; fi
python=$(command -v "$python") || fail "Python interpreter not found"
[[ $python = /* ]] || python="$PWD/$python"
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=3 PYTHONOPTIMIZE=0
data=${DATA_DIR:-"$root/public_dataset"}
weights=${WEIGHTS_DIR:-"$root/neural/models"}
work=${WORK_DIR:-"$root/runs"}
output='' arg='' requests=requests.parquet guard=0 custom_weights=0
while (($#)); do
    case $1 in
        --guard) guard=1 ;;
        --data-dir|--weights-dir|--work-dir|--output|--requests)
            [[ $# -ge 2 && -n $2 ]] || fail "Missing value for $1"
            case $1 in
                --data-dir) data=$2 ;;
                --weights-dir) weights=$2; custom_weights=1 ;;
                --work-dir) work=$2 ;;
                --output) output=$2 ;;
                --requests) requests=$2 ;;
            esac
            shift ;;
        -h|--help) usage; exit 0 ;;
        -*) fail "Unknown option: $1" ;;
        *) [[ -z $arg ]] || fail "Too many arguments"; arg=$1 ;;
    esac
    shift
done

launch() {
    if ((guard)); then neural/launch "$@"; else "$@"; fi
}
py() { launch "$python" -u "$@"; }
if [[ $mode = test ]]; then
    [[ -z $arg && -z $output ]] || fail "test requires no files"
    cd "$root"
    "$python" -m unittest discover -s neural -p "test_*.py"
    exit
fi

[[ $requests = *.parquet && $requests != */* ]] || fail "--requests expects a Parquet filename"
if [[ $mode != predict && $mode != check && $requests != requests.parquet ]]; then
    fail "Only predict and check accept an alternate request file"
fi
if [[ -n $output ]]; then
    [[ $mode != validate && $mode != check && $output = *.csv && ! -d $output ]] || fail "Invalid --output"
    output=$(realpath -m "$output")
fi
data=$(realpath -e "$data")
for name in catalog.parquet history.parquet "$requests"; do
    [[ -f "$data/$name" ]] || fail "Missing $data/$name"
done
if [[ $mode = predict || $mode = reproduce ]]; then
    if [[ -n $arg ]]; then
        [[ $mode = predict && $custom_weights = 0 ]] || fail "Use only one weights path"
        weights="$arg/nr"
    fi
    weights=$(realpath -e "$weights") || fail "Missing model directory"
    while read -r digest file; do
        file=${file#neural/models/}
        [[ -s "$weights/$file" ]] || fail "Missing $weights/$file"
        if [[ $mode = reproduce ]]; then
            (cd "$weights" && printf '%s  %s\n' "$digest" "$file" | sha256sum -c -)
        fi
    done < "$root/neural/models.sha256"
elif ((custom_weights)); then
    fail "--weights-dir is only valid for predict or reproduce"
fi
if [[ $mode = check && -z $arg ]]; then arg=answer.csv; fi
if [[ $mode = validate || $mode = check ]]; then
    [[ -n $arg ]] || fail "$mode requires a path"
    arg=$(realpath -e "$arg")
fi

# Each run sees immutable inputs under the filenames expected by the frozen code.
if [[ ( $mode = fit || $mode = validate ) && -n $arg ]]; then
    dest=$(realpath -e "$arg")
    [[ -f "$dest/nr/pipeline.json" && "$(realpath -e "$dest/neural")" = "$root/neural" ]] ||
        fail "Expected a fit directory from this checkout"
    for name in history catalog requests; do
        [[ "$dest/public_dataset/$name.parquet" -ef "$data/$name.parquet" ]] ||
            fail "Training inputs differ from the saved run"
    done
else
    mkdir -p "$work"
    dest=$(mktemp -d "$(realpath "$work")/$mode.XXXXXXXX")
    ln -s "$root"/{independent,neural} "$dest/"
    mkdir "$dest/public_dataset"
    ln -s "$data"/{history,catalog}.parquet "$dest/public_dataset/"
    ln -s "$data/$requests" "$dest/public_dataset/requests.parquet"
fi
echo "Run directory: $dest"
cd "$dest"
if [[ $mode = check ]]; then
    py independent/check.py "$arg"
    exit
fi
mkdir -p nr work neural_results
if [[ $mode != predict ]]; then launch sha256sum -c independent/data.sha256; fi
if [[ ! -s work/queries || ! -s work/catalog || ! -s work/events ]]; then
    py neural/prepare_raw.py
fi
for name in events catalog queries; do ln -sfn "../work/$name" "nr/$name"; done
if [[ $mode != predict ]]; then launch sha256sum -c neural/cache.sha256; fi
py neural/build.py

fit_trees() {
    py neural/rank.py "$1" >>neural_results/trees.log
    py neural/experts.py "$1" >>neural_results/trees.log
}
if [[ $mode = fit || $mode = validate ]]; then
    py neural/ledger.py verify
fi
if [[ $mode = validate ]]; then
    for end in 12 3; do
        [[ -f nr/t$end.pt ]] || { echo 'Incomplete training prefix.' >&2; exit 1; }
        fit_trees "$end"
        if [[ $end = 12 ]]; then days=(11 9); else days=(2 1); fi
        for day in "${days[@]}"; do py neural/validate.py "$end" "$day"; done
    done
    py neural/metrics.py
    exit
fi
if [[ $mode = fit ]]; then
    for day in {27..23}; do
        [[ -s nr/$day.train ]] || py neural/rolling.py sample "$day" >>neural_results/samples.log
        py neural/ledger.py "$day"
    done
    # A prefix ending on -b supplies the following block, never its own labels.
    boundaries=(23 19 16 12 7 3 1)
    for i in "${!boundaries[@]}"; do
        b=${boundaries[i]}
        py neural/rolling.py train "$b" >>neural_results/train.log
        if [[ $b = 1 ]]; then break; fi
        last=${boundaries[i+1]}
        for ((day=b-1; day>=last; --day)); do
            [[ -s nr/$day.teacher.json && -s nr/$day.teacher && -s nr/$day.train ]] ||
                py neural/rolling.py export "$b" "$day" >>neural_results/train.log
            py neural/ledger.py "$day"
        done
    done
    fit_trees 1
    weights=nr
fi

flags=()
if [[ $mode = reproduce ]]; then flags+=(--reproduce); fi
launch env CUDA_VISIBLE_DEVICES= "$python" -u neural/infer.py "$weights" "${flags[@]}"
cp nr/answer.csv answer.csv
sha256sum answer.csv
if [[ $mode = reproduce ]]; then sha256sum -c neural/answer.sha256; fi
if [[ -n $output && $output != "$dest/answer.csv" ]]; then
    mkdir -p "$(dirname "$output")"
    tmp=$(mktemp "$output.XXXXXXXX")
    trap 'rm -f -- "$tmp"' EXIT
    cp answer.csv "$tmp"
    mv -f -- "$tmp" "$output"
fi
echo "${output:-$dest/answer.csv}"
