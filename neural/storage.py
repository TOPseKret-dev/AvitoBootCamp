"""Chunked, lossless [column,row] matrices. No pandas index, no reshuffling of ties."""
import ctypes as c
import hashlib
import json
import os
from pathlib import Path
import struct
import sys
from time import time,sleep
import numpy as np

W=Path('nr')
LOG=Path('neural_results')
BASE=93
def schema(day):
    return (W/f'{day}.cols').read_text().split()

def sha(path):
    with open(path,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()

def contract():
    paths=['neural/'+n for n in ['features.cpp','augment.hpp','build.py','storage.py']]
    paths+=['independent/'+n for n in ['prepare.py','data.sha256','state.hpp','paths.hpp','replay.cpp']]
    return {n:sha(n) for n in paths}

def stamp():
    path=W/'sources.json'
    if path.exists():
        if json.loads(path.read_text())!=contract():
            raise ValueError('Different feature sources, use a new working directory')
    else:
        path.write_text(json.dumps(contract(),indent=2))

zstd=c.CDLL('libzstd.so.1')
for fn in ['ZSTD_compressBound','ZSTD_compress','ZSTD_decompress']:
    getattr(zstd,fn).restype=c.c_size_t

def chunks(path,width):
    with open(path,'rb') as f:
        while head:=f.read(16):
            n,size=struct.unpack('QQ',head)
            buf=f.read(size)
            assert len(buf)==size and 0<n<100000000
            a=np.empty((width,n),dtype=np.float32)
            out=zstd.ZSTD_decompress(c.c_void_p(a.ctypes.data),a.nbytes,buf,size)
            if out!=a.nbytes: raise ValueError(f'corrupt block {path}')
            yield a

def dump(f,a):
    a=np.ascontiguousarray(a,dtype=np.float32)
    buf=c.create_string_buffer(zstd.ZSTD_compressBound(a.nbytes))
    z=zstd.ZSTD_compress(buf,len(buf),c.c_void_p(a.ctypes.data),a.nbytes,1)
    assert 0<z<=len(buf)
    f.write(struct.pack('QQ',a.shape[1],z))
    f.write(memoryview(buf)[:z])

def all_rows(d):
    yield from chunks(W/f'{d}.z',4+len(schema(d)))

def sample(d):
    return np.concatenate(list(chunks(W/f'{d}.train',6+len(schema(d)))),axis=1)

def choose(a,cols,rng):
    hard=a[2].view('i4')>0
    for k in ['graph_rank','pos','pop_rank','city_rank']:
        x=a[4+cols.index(k)]
        hard|=(x>0)&(x<=12)
    take=hard|(rng.random(len(hard))<1/14)
    return take,np.where(hard[take],1,14)

def make(d):
    path=W/f'{d}.train'
    if path.exists():return
    cols=schema(d)
    rng=np.random.default_rng(816+d)
    labels=np.loadtxt(W/f'{d}.labels',skiprows=1,usecols=(0,),delimiter=',',dtype='i4')
    m=np.bincount(labels)
    stats=np.zeros(6,dtype='int64')
    start=time()
    with path.with_suffix('.tmp').open('wb') as f:
        for a in all_rows(d):
            take,ipw=choose(a,cols,rng)
            q,_,y,aux=a[:4].view('i4')
            assert np.array_equal((aux & 4)>0,y>0)
            # Keep integer keys bit-exact. Only rows 6: can enter a model.
            t=np.empty((6+len(cols),len(ipw)),dtype='f4')
            t[:4]=a[:4,take]
            t[4]=ipw
            t[5]=m[q[take]]
            t[6:]=a[4:,take]
            dump(f,t)
            stats+=[len(y),len(ipw),y.sum(),(ipw==1).sum(),(aux[take]&1).sum(),(aux[take]>>3).sum()]
    print(d,len(m)-1,len(labels),*stats,round(time()-start,2),flush=True)
    path.with_suffix('.tmp').replace(path)

if __name__=='__main__':
    stamp()
    for day in map(int,sys.argv[1:]):
        while not (W/f'{day}.z').exists():sleep(2)
        make(day)
