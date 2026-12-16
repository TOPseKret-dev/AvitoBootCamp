"""Replay a control day on complete pools with models from a closed prefix."""
import csv
import sys

import numpy as np

from rank import Ranker, blend
from rolling import snapshot
from storage import LOG, W, all_rows, schema, stamp


def target_ranks(rows, scores):
    """The input order breaks score ties by signed item ID."""
    queries, items, labels = rows[:3].view('i4')
    for j in np.flatnonzero(labels):
        start, end = np.searchsorted(queries, [queries[j], queries[j] + 1])
        ranks = []
        for score in scores:
            higher = (score[start:end] > score[j]).sum()
            earlier_ties = (score[start:j] == score[j]).sum()
            ranks.append(1 + higher + earlier_ties)
        yield queries[j], items[j], *ranks


def evaluate(prefix, day):
    if not 0 < day < prefix:
        raise ValueError('Training labels must close before the validation window')
    with snapshot(day):
        from teacher import FOLDS, load, predict

        model = load(prefix)
        assert day in FOLDS[prefix] and model[-1]['schema'] == schema(day)
        experts = Ranker(f'27_{prefix}_original_baseline', schema(day))
        stack = None
        path = LOG / f'{day}_ranks.csv'
        tmp = path.with_suffix('.tmp')
        with tmp.open('w', newline='') as file:
            writer = csv.writer(file)
            writer.writerow(['qid', 'item', 'baseline', 'final', 'duo'])
            for block in all_rows(day):
                names, outputs = predict(model, block)
                if stack is None:
                    fields = schema(day) + ['nn_' + name for name in names]
                    stack = Ranker(f'22_{prefix}_compact_stack', fields)
                    for ranker in (experts, stack):
                        assert min(ranker.info['days']) == prefix
                base = experts.score(block[4:])
                rich = stack.score(np.concatenate([block[4:], outputs.T]))
                tab, intent = outputs[:, 0], outputs[:, 1]
                final = blend(base, rich, tab, intent)
                assert np.isfinite(final).all()
                writer.writerows(target_ranks(block, [base, final, (tab + intent) * .5]))
        tmp.replace(path)


if __name__ == '__main__':
    stamp()
    evaluate(*map(int, sys.argv[1:]))
