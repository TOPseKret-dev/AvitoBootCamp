"""OOF feature joins, negative sampling and the final CatBoost ranker."""
import json, os, sys, time
import numpy as np
from catboost import CatBoostClassifier, Pool
from storage import W,schema,chunks,stamp,sha

def report(**kw):
    print(json.dumps(kw),flush=True)

def meta(d):
    obj=json.loads((W/f'{d}.teacher.json').read_text())
    sig=obj['signature']
    assert d==sig['d'] and min(sig['days'])>d
    assert sig['script']==sha('neural/teacher.py')
    assert sig['model']==sha(W/f"t{min(sig['days'])}.pt")
    return obj

def columns(d):
    return schema(d)+['nn_'+n for n in meta(d)['names']]

def teacher(d):
    yield from chunks(W/f'{d}.teacher',len(meta(d)['names'])+2)

def keys(a):
    q,i=a[:2].view('i4')
    return (q.astype('i8')<<32)+i

def training(d,stack):
    # Chunk boundaries correspond to entire groups of 128 replay requests.
    predictions=teacher(d) if stack else None
    for train in chunks(W/f'{d}.train',len(schema(d))+6):
        if not stack:
            yield train,None
            continue
        pred=next(predictions)
        k=keys(train)
        if pred.shape[1]!=train.shape[1]:
            pred=pred[:,np.searchsorted(keys(pred),k)]
        assert np.array_equal(keys(pred),k)
        yield train,pred[2:]
    if stack:assert next(predictions,None) is None

def negatives(a,idx,rng,mode):
    # Original design: all positives, certainty for top 12, otherwise 1/14.
    if mode=='original':
        return slice(None),a[4]
    y=a[2].view('i4')
    hard=y>0
    for j in idx:
        hard|=(a[j]>0)&(a[j]<=6)
    # Retain the origin weight in the conditional acceptance probability.
    # Inclusion probabilities multiply: e.g. 1/14 * 14/28 = 1/28.
    take=hard|(rng.random(len(y))<a[4]/28)
    return take,np.where(hard[take],1.,28.)

def materialize(days):
    start=time.monotonic()
    base=schema(days[0])
    names=columns(days[0])
    idx=[6+base.index(n) for n in ('pos','pop_rank','city_rank','graph_rank')]
    # Preallocate virtual space, touching only sampled pages. F order at Pool boundary.
    capacity=310000*len(days)
    x=np.empty((len(names),capacity),dtype='f4')
    y=np.empty(capacity,dtype='f4')
    w=np.empty(capacity,dtype='f4')
    n=0
    for d in days:
        assert base==schema(d)
        assert columns(d)==names
        rng=np.random.default_rng(13000+d)
        for a,z in training(d,True):
            take,weights=negatives(a,idx,rng,'compact')
            dest=slice(n,n+len(weights))
            y[dest]=a[2].view('i4')[take]
            w[dest]=weights
            x[:len(base),dest]=a[6:6+len(names),take]
            x[len(base):,dest]=z[:,take]
            # Leave IO headroom while the feature matrix grows in memory.
            time.sleep(.025)
            n+=len(weights)
        for extension in ('teacher','train'):
            with (W/f'{d}.{extension}').open('rb') as file:
                os.posix_fadvise(file.fileno(),0,0,os.POSIX_FADV_DONTNEED)
    report(stage='load',days=days,n=n,pos=int(y[:n].sum()),cols=len(names),sec=time.monotonic()-start)
    # Pack rows in-place for a zero-copy, column-oriented CatBoost Pool.
    # Each destination ends before the next unread source.
    flat=x.ravel()
    for j in range(len(names)):
        if n<capacity:
            flat[j*n:(j+1)*n]=x[j,:n].copy()
    del flat
    x.resize((len(names),n),refcheck=False)
    return x,y[:n],w[:n],names


def fit(last):
    days = list(range(22, last - 1, -1))
    tag = f'22_{last}_compact_stack'
    dest = W / f'{tag}.json'
    cfg = dict(iterations=235, depth=6, learning_rate=.11, l2_leaf_reg=4, random_seed=816,
               allow_writing_files=False, thread_count=3, verbose=False, loss_function='Logloss',
               task_type='GPU', devices='0', gpu_ram_part=.45, border_count=64)
    if dest.exists():
        info = json.loads(dest.read_text())
        assert info['config'] == cfg and info['days'] == days and info['source'] == sha(W/'sources.json')
        return
    x, y, weights, names = materialize(days)
    start = time.monotonic()
    model = CatBoostClassifier(**cfg)
    pool = Pool(x.T, y, weight=weights, feature_names=names, thread_count=3)
    model.fit(pool)
    model.save_model(str(W / f'{tag}.2.cbm'))
    info = dict(days=days, config=cfg, columns=names, rows=len(y), variant='stack',
                mode='compact', tag=tag, source=sha(W/'sources.json'), seconds=time.monotonic()-start)
    dest.write_text(json.dumps(info, indent=2))
    report(model=tag, rows=len(y), columns=len(names), sec=info['seconds'])


def blend(experts, stack, tab, intent):
    """Combine raw logits in the same order for validation and prediction."""
    return .4 * experts + .35 * stack + .25 * ((tab + intent) * .5)


class Ranker:
    def __init__(self,tag,names,path=W):
        self.info=json.loads((path/f'{tag}.json').read_text())
        assert self.info['source']==sha(W/'sources.json')
        self.models={}
        for side in ([0,1] if self.info['variant']=='baseline' else [2]):
            model=CatBoostClassifier().load_model(str(path/f'{tag}.{side}.cbm'))
            assert model.feature_names_==self.info['columns']
            self.models[side]=model
        self.pos=names.index('pos')
        self.cols=[names.index(k) for k in self.info['columns']]
        assert self.cols==list(range(min(self.cols),max(self.cols)+1))

    def score(self,x):
        out=np.empty(x.shape[1],dtype='f8')
        for side,model in self.models.items():
            mask=slice(None) if side==2 else (x[self.pos]>0)==bool(side)
            if side!=2 and not mask.any(): continue
            view=x[self.cols[0]:self.cols[-1]+1][:,mask].T
            out[mask]=model.predict(view,prediction_type='RawFormulaVal',thread_count=3)
        return out


if __name__ == '__main__':
    stamp()
    fit(int(sys.argv[1]))
