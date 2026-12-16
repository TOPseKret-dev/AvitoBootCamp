"""Bounded test inference. Read one compressed block, rank and retain only top 10.

The CPU is the reference for fixed weights. Never use test labels or rebuild
teacher scaling. The original export code handles novel catalogue-only items.
"""
import json,os,subprocess,sys,time
from pathlib import Path
import numpy as np
from storage import W,stamp,schema,chunks,sha

def clock():
    return time.monotonic()

def log(**kw):
    print(json.dumps(kw),flush=True)

def top(q,item,score):
    order=np.lexsort((item,-score,q))
    groups=q[order]
    starts=np.r_[0,np.flatnonzero(groups[1:]!=groups[:-1])+1]
    return order[np.arange(len(q))-np.repeat(starts,np.diff(np.r_[starts,len(q)]))<10]

def predict(path, *, reproduce=False):
    start=clock()
    import torch
    from teacher import load,predict as nn_predict
    from rank import Ranker, blend
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    stamp()
    bundle=load(1,path/'t1.pt',device='cpu')
    cols=bundle[-1]['schema']
    meta=json.loads((path/'22_1_compact_stack.json').read_text())
    fields=meta['columns']
    if len(cols) != 266 or len(fields) != 292 or fields[:len(cols)] != cols:
        raise ValueError('Incompatible neural and CatBoost input schemas')
    stack=Ranker('22_1_compact_stack',fields,path)
    base=Ranker('27_1_original_baseline',cols,path)
    if base.info['columns'] != cols[:93] or stack.info['variant'] != 'stack' or base.info['variant'] != 'baseline':
        raise ValueError('Incompatible CatBoost models')
    assert stack.info['days']==list(range(22,0,-1)) and base.info['days']==list(range(27,0,-1))
    log(loading=clock()-start,torch=str(torch.__version__))
    def score(a):
        tic=clock()
        names,p=nn_predict(bundle,a)
        assert ['nn_'+n for n in names]==fields[len(cols):]
        t1=clock()
        b=base.score(a[4:])
        t2=clock()
        s=stack.score(np.concatenate([a[4:],p.T]))
        z=blend(b,s,p[:,0],p[:,1])
        t3=clock()
        assert np.isfinite(z).all()
        q,i=a[:2].view('i4')
        idx=top(q,i,z)
        return (q[idx],i[idx],z[idx]),np.array([t1-tic,t2-t1,t3-t2,clock()-t3])
    # The writer opens its inherited fd via /proc and renames the link on close.
    # A crashed writer produces EOF instead of leaving the reader blocked on a FIFO.
    for k in ['0.part','0.z']:
        f=W/k
        if f.is_symlink():f.unlink()
        if f.exists():raise FileExistsError(f)
    read,write=os.pipe()
    (W/'0.part').symlink_to(f'/proc/self/fd/{write}')
    process=subprocess.Popen(['build/features','0'],cwd=W,pass_fds=(write,))
    os.close(write)
    total=np.zeros(4)
    n=0
    parts=[]
    t=clock()
    try:
        for block in chunks(Path(f'/proc/self/fd/{read}'),4+len(cols)):
            assert schema(0)==cols
            n+=block.shape[1]
            result,duration=score(block)
            parts.append(result)
            total+=duration
        if process.wait()!=0:raise RuntimeError('test replay failed')
    finally:
        os.close(read)
        if process.poll() is None:
            process.terminate()
            process.wait()
        for k in ['0.part','0.z']:
            if (W/k).is_symlink():(W/k).unlink()
    # Even an empty retrieval has a schema and can be completed from the catalog.
    if schema(0) != cols:
        raise ValueError('C++ feature order differs from the neural checkpoint')
    if reproduce and n != 10_073_666:
        raise ValueError(f'Unexpected number of contest candidate pairs: {n}')
    log(replay_and_rank=clock()-t,rows=n,seconds_nn_base_stack_top=total.tolist())
    tic=clock()
    import pandas as pd
    sys.path.insert(0,str(Path('independent').resolve()))
    from export import export
    if parts:
        out = pd.DataFrame(dict(zip(['qid', 'item', 'score'], map(np.concatenate, zip(*parts)))))
    else:
        out = pd.DataFrame({'qid': np.empty(0, 'i4'), 'item': np.empty(0, 'i4'),
                            'score': np.empty(0, 'f8')})
    export(W/'answer.csv', out, contest=reproduce)
    log(export_including_validation=clock()-tic,elapsed=clock()-start,sha256=sha(W/'answer.csv'))

if __name__=='__main__':
    predict(Path(sys.argv[1]), reproduce='--reproduce' in sys.argv[2:])
