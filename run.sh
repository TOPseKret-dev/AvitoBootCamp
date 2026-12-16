#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
root=$PWD
python=${PYTHON:-"$root/.venv/bin/python"}
usage() {
    echo 'Usage: bash run.sh {predict [fit_dir] | fit [resume_dir] | validate fit_dir | check answer.csv | test}'
}
case "${1:-}" in
    -h|--help) usage; exit 0 ;;
    fit|predict|validate|check|test) mode=$1 ;;
    *) usage >&2; exit 2 ;;
esac
[[ $# -le 2 && -x "$python" ]] || { echo 'Check arguments and Python interpreter (.venv or PYTHON).' >&2; exit 2; }
[[ "$python" = /* ]] || python="$root/$python"
launch() { neural/launch "$@"; }
py() { launch "$python" -u "$@"; }

if [[ $mode = test ]]; then
    py neural/test_contract.py
    exit
fi
if [[ $mode = check ]]; then
    py independent/check.py "${2:-answer.csv}"
    exit
fi

# Verify prerequisites before sorting the 28 days of events.
if [[ $mode = predict ]]; then
    if [[ -n ${2:-} ]]; then
        weights=$(realpath -e "$2/nr")
        [[ -s "$weights/t1.pt" && -s "$weights/22_1_compact_stack.json" ]]
    else
        weights="$root/neural/models"
        [[ -d "$weights" ]] || { echo 'Missing neural/models. Supply the fixed bundle or run fit.' >&2; exit 1; }
        sha256sum -c neural/models.sha256
    fi
elif [[ $mode = validate && -z ${2:-} ]]; then
    usage >&2
    exit 2
fi
if [[ $mode != predict && -n ${2:-} ]]; then
    dest=$(realpath -e "$2")
    [[ "$dest" = "$root"/runs/fit.* && -f "$dest/nr/pipeline.json" ]] ||
        { echo 'Expected a training directory under runs/.' >&2; exit 2; }
else
    mkdir -p runs
    dest=$(mktemp -d "$root/runs/$mode.XXXXXXXX")
    ln -s "$root"/{public_dataset,independent,neural} "$dest/"
fi
echo "Run directory: $dest"
cd "$dest"
mkdir -p nr work neural_results
launch sha256sum -c independent/data.sha256
if [[ ! -s work/queries || ! -s work/catalog || ! -s work/events ]]; then
    py neural/prepare_raw.py
fi
for name in events catalog queries; do ln -sfn "../work/$name" "nr/$name"; done
launch sha256sum -c neural/cache.sha256
py neural/build.py

fit_trees() {
    py neural/rank.py "$1" >>neural_results/trees.log
    py neural/experts.py "$1" >>neural_results/trees.log
}
if [[ $mode != predict ]]; then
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
launch env CUDA_VISIBLE_DEVICES= "$python" -u neural/infer.py "$weights"
cp nr/answer.csv answer.csv
sha256sum answer.csv
if [[ $mode = predict && -z ${2:-} ]]; then sha256sum -c neural/answer.sha256; fi
echo "$dest/answer.csv"
