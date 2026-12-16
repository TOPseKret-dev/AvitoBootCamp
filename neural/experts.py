"""Train the two original experts separately, bounded by one side of the pool."""
import gc,json,sys,time,os
import numpy as np
from catboost import Pool,CatBoostClassifier
from storage import W,BASE,sha,schema,stamp
from rank import training,report

def experts(last,first=27):
    days=list(range(first,last-1,-1))
    fields=schema(last)[:BASE]
    tag=f'{first}_{last}_original_baseline'
    dest=W/f'{tag}.json'
    start=time.monotonic()
    cfg=dict(iterations=235,depth=6,learning_rate=.11,l2_leaf_reg=4,random_seed=816,
             allow_writing_files=False,thread_count=3,verbose=False,loss_function='Logloss')
    if dest.exists():
        info=json.loads(dest.read_text())
        assert info['config']==cfg and info['days']==days and info['source']==sha(W/'sources.json')
        return
    total=0
    for side in (1,0):
        maximum=550000*len(days)
        x=np.empty((BASE,maximum),dtype='f4')
        y=np.empty(maximum,dtype='f4')
        w=np.empty(maximum,dtype='f4')
        n=0
        for d in days:
            assert schema(d)[:BASE]==fields
            for a,_ in training(d,False):
                mask=(a[6+fields.index('pos')]>0)==bool(side)
                end=n+int(mask.sum())
                x[:,n:end]=a[6:6+BASE,mask]
                y[n:end]=a[2].view('i4')[mask]
                w[n:end]=a[4,mask]
                n=end
            with (W/f'{d}.train').open('rb') as f:
                os.posix_fadvise(f.fileno(),0,0,os.POSIX_FADV_DONTNEED)
        for j in range(BASE):
            x.ravel()[j*n:(j+1)*n]=x[j,:n].copy()
        x.resize((BASE,n),refcheck=False)
        t=time.monotonic()
        report(tag=tag,side=side,rows=n,pos=int(y[:n].sum()),elapsed=t-start)
        model=CatBoostClassifier(**cfg)
        pool=Pool(x.T,y[:n],weight=w[:n],feature_names=fields,thread_count=3)
        model.fit(pool)
        model.save_model(str(W/f'{tag}.{side}.cbm'))
        report(tag=tag,side=side,fit=time.monotonic()-t)
        total+=n
        del x,y,w,model,pool
        gc.collect()
    info=dict(days=days,config=cfg,columns=fields,rows=total,variant='baseline',
              mode='original',tag=tag,source=sha(W/'sources.json'),seconds=time.monotonic()-start)
    dest.write_text(json.dumps(info,indent=2))

if __name__=='__main__':
    stamp()
    experts(*map(int,sys.argv[1:]))
