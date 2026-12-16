"""Evaluate complete relevance sets and resample buyers jointly across dates."""
import numpy as np
import pandas as pd

from storage import LOG, W

IDCG = np.r_[0, np.cumsum(1 / np.log2(np.arange(2, 12)))]
MODELS = ('baseline', 'final', 'duo')


def query_metrics(labels, ranks):
    keys = ['qid', 'item']
    # A missed item must remain in the denominator, even for a complete miss.
    data = labels[keys + ['user']].merge(ranks, on=keys, how='left', validate='1:1')
    if data['final'].count() != len(ranks):
        raise ValueError('A rank refers to a missing label')
    groups = data.groupby('qid')
    result = groups.agg(user=('user', 'first'), targets=('item', 'size'))
    ideal = IDCG[result.targets.clip(upper=10)]
    for model in MODELS:
        rank = data[model].fillna(np.inf)
        dcg = (1 / np.log2(1 + rank)).where(rank <= 10, 0)
        result[model] = dcg.groupby(data.qid).sum() / ideal
        result[model + '_r100'] = (rank <= 100).groupby(data.qid).mean()
    return result


def interval(queries):
    # Sample whole users. The number of requests per bootstrap draw varies.
    gains = queries['final'] - queries['baseline']
    by_user = gains.groupby(queries.user).agg(['sum', 'size']).to_numpy()
    n = len(by_user)
    rng = np.random.default_rng(20261216)
    draws = []
    for _ in range(80):
        counts = np.stack([np.bincount(rng.integers(n, size=n), minlength=n) for _ in range(50)])
        totals = counts @ by_user
        draws.extend(totals[:, 0] / totals[:, 1])
    return np.quantile(draws, [.025, .975])


def summary(frames, days):
    queries = pd.concat([frames[d] for d in days], ignore_index=True)
    low, high = interval(queries)
    return dict(days=','.join(f'-{d}' for d in days), queries=len(queries),
                users=queries.user.nunique(), **queries.drop(columns=['user', 'targets']).mean(),
                delta=(queries['final'] - queries['baseline']).mean(), low=low, high=high)


def main():
    days = (11, 9, 2, 1)
    frames = {d: query_metrics(pd.read_csv(W / f'{d}.labels'),
                               pd.read_csv(LOG / f'{d}_ranks.csv')) for d in days}
    groups = [(d,) for d in days] + [days[:2], days[2:], days]
    report = pd.DataFrame([summary(frames, group) for group in groups])
    report.to_csv(LOG / 'validation.csv', index=False)
    print(report.to_string(index=False))


if __name__ == '__main__':
    main()
