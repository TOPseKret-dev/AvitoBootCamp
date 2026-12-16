"""Expanding-window teachers, one checkpoint per closed prefix.

An export for minus d can only use a model trained through minus b with b>d.
Each block contains whole lists. Score first, then subsample for the stack.
"""
import json, math, time
import numpy as np
import torch
from storage import W,schema,sha,sample
from nets import Duo,loss,outputs

SEED=120316
DEVICE='cuda' if torch.cuda.is_available() else 'cpu'
AMP=DEVICE=='cuda'
if AMP:torch.cuda.set_per_process_memory_fraction(.63)
EPOCHS=6
# Last training day (distance to zero) -> days on which the model is frozen.
FOLDS={23:[22,21,20,19],19:[18,17,16],16:[15,14,13,12],
       12:[11,10,9,8,7],7:[6,5,4,3],3:[2,1],1:[0]}

def manifest(b):
    return dict(through=b,days=list(range(27,b-1,-1)),seed=SEED,epochs=EPOCHS,
                script=sha('neural/teacher.py'),net=sha('neural/nets.py'),
                schema=schema(b),input=sha(W/'sources.json'))

def raw(x):
    # Signed log scale before half precision, including sentinel values.
    return torch.asinh(x.float()).half()

def features(x,mean,std):
    return ((x.float()-mean)/std).clamp_(-6,6),x[:,-48::12]>0

def encode(d):
    data=sample(d)
    q,_,label,aux=data[:4].view('i4')
    w,m=data[4:6]
    _,start,inv=np.unique(q,return_index=True,return_inverse=True)
    assert np.all(np.diff(q)>=0)
    idcg=np.r_[0,np.cumsum(1/np.log2(np.arange(2,12)))]
    primary=label/idcg[m.astype(int).clip(max=10)]
    y=[primary]
    for flag in (8,1,2):
        # Approximate the auxiliary event distribution in the full retrieval pool.
        z=((aux&flag)!=0)*w
        y.append(z/np.maximum(1,np.bincount(inv,z)[inv]))
    y.append(label*(m==1))
    targets=np.stack(y+[w,inv],axis=1).astype('f4')
    x=raw(torch.from_numpy(data[6:].T.copy()).to(DEVICE))
    ends=np.r_[start,len(x)]
    batches=[]
    for j in range(0,len(start),192):
        k=min(j+192,len(start))
        batches.append((int(ends[j]),int(ends[k]),j,k-j))
    return x,torch.from_numpy(targets).to(DEVICE),batches

def log(**kw):
    print(json.dumps(kw),flush=True)

def train(b):
    dest=W/f't{b}.pt'
    cfg=manifest(b)
    if dest.exists():
        assert torch.load(dest,map_location='cpu',weights_only=True)['cfg']==cfg
        return
    start=time.monotonic()
    torch.manual_seed(SEED)
    if AMP:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    models=Duo(len(cfg['schema'])).to(DEVICE)
    inputs=[]
    moments=[]
    order=[]
    for d in cfg['days']:
        assert schema(d)==cfg['schema']
        x,z,batches=encode(d)
        moments.append(torch.stack(torch.var_mean(x.float(),dim=0,correction=0)))
        if AMP and torch.cuda.memory_allocated()>2_550_000_000:
            x,z=x.cpu(),z.cpu()
        order.extend((len(inputs),*batch) for batch in batches)
        inputs.append((x,z))
    moments=torch.stack(moments)
    mean=moments[:,1].mean(0)
    std=(moments[:,0].mean(0)+moments[:,1].var(0,correction=0)).sqrt().clamp_min(.12)
    optimizer=torch.optim.AdamW(models.parameters(),lr=.002,weight_decay=.025,fused=AMP)
    log(b=b,n=sum(len(x) for x,z in inputs),batches=len(order),load=time.monotonic()-start)
    ckpt=W/f't{b}.resume'
    first=0
    if ckpt.exists():
        c=torch.load(ckpt,map_location=DEVICE,weights_only=True)
        assert c['cfg']==cfg
        models.load_state_dict(c['state'])
        optimizer.load_state_dict(c['optimizer'])
        first=c['epoch']+1
    for epoch in range(first,EPOCHS):
        torch.manual_seed(SEED+epoch)
        t=time.monotonic()
        total=mean.new_zeros(())
        for i,index in enumerate(np.random.default_rng(SEED+epoch).permutation(len(order))):
            h,left,right,offset,n=order[index]
            u,z=inputs[h]
            x,mask=features(u[left:right].to(DEVICE),mean,std)
            z=z[left:right].to(DEVICE)
            q=z[:,6].long()-offset
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(DEVICE,torch.bfloat16,enabled=AMP):
                a,v,_=models(x,mask)
            value=loss(a,v,q,n,z[:,:5],z[:,5])
            value.backward()
            torch.nn.utils.clip_grad_norm_(models.parameters(),2.)
            step=(epoch+i/len(order))/EPOCHS
            lr=.0018*min(1.,.2+step*30)*(.55+.45*math.cos(step*math.pi))
            optimizer.param_groups[0]['lr']=lr
            optimizer.step()
            total+=value.detach()
        assert torch.isfinite(total)
        log(b=b,epoch=epoch,loss=float(total)/len(order),sec=time.monotonic()-t,
            gpu_peak=torch.cuda.max_memory_allocated() if AMP else 0)
        result=dict(cfg=cfg,state=models.state_dict(),mean=mean,std=std)
        tmp=ckpt.with_suffix('.tmp')
        if epoch+1<EPOCHS:
            torch.save(dict(**result,optimizer=optimizer.state_dict(),epoch=epoch),tmp)
            tmp.replace(ckpt)
        else:
            torch.save(result,tmp)
            tmp.replace(dest)
            ckpt.unlink(missing_ok=True)
    log(b=b,done_sec=time.monotonic()-start)

def load(b,path=None,device=DEVICE):
    c=torch.load(path or W/f't{b}.pt',weights_only=True,map_location=device)
    cfg=c['cfg']
    assert cfg['through']==b and min(cfg['days'])==b
    assert cfg['net']==sha('neural/nets.py') and cfg['input']==sha(W/'sources.json')
    model=Duo(len(cfg['schema'])).to(device)
    model.load_state_dict(c['state'])
    return model.eval(),c['mean'],c['std'],cfg

@torch.no_grad()
def predict(bundle,a):
    model,mean,std,cfg=bundle
    x,mask=features(raw(torch.from_numpy(a[4:].T.copy()).to(mean.device)),mean,std)
    ids=a[0].view('i4')
    n=int(ids[-1]-ids[0])+1
    q=torch.from_numpy(ids-ids[0]).long().to(mean.device)
    pred=outputs(*model(x,mask),q,n)
    return pred[0],pred[1].cpu().numpy()
