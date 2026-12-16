"""Bounded storage: one replay day at a time. Persist samples, never the full OOF matrix."""
import contextlib
import json
import os
import subprocess
import sys
import time
import numpy as np
from storage import W,LOG,all_rows,choose,dump,make,schema,sha,stamp

@contextlib.contextmanager
def snapshot(d):
    """Use an anonymous, automatically released file for one historical snapshot."""
    path=W/f'{d}.z'
    if path.exists() and not path.is_symlink():
        yield
        return
    if d==0:raise ValueError('Use the streaming production scorer for day zero')
    tmp=W/f'{d}.part'
    if tmp.exists() and not tmp.is_symlink():
        tmp.replace(W/f'{d}.interrupted')
    fd=os.memfd_create('day-'+str(d))
    try:
        for link in (path,tmp):
            if link.is_symlink():link.unlink()
        tmp.symlink_to(f'/proc/{os.getpid()}/fd/{fd}')
        with (LOG/'features.log').open('a') as log:
            subprocess.run(['build/features',str(d)],cwd=W,check=True,stderr=log)
        assert path.is_symlink() and path.stat().st_size>0
        yield
    finally:
        for link in (path,tmp):
            if link.is_symlink():link.unlink()
        os.close(fd)

def export(b,d):
    # Do not import CUDA before replay: keep the history and the accelerator
    # context in separate processes even on the largest prefix.
    with snapshot(d):
        with (LOG/'samples.log').open('a') as log,contextlib.redirect_stdout(log):
            make(d)
        from teacher import load,predict,FOLDS
        assert d in FOLDS[b] and d<b
        model=load(b)
        assert model[-1]['schema']==schema(d)
        rng=np.random.default_rng(816+d)
        start=time.monotonic()
        path=W/f'{d}.teacher'
        metadata=W/f'{d}.teacher.json'
        signature=dict(model=sha(W/f't{b}.pt'),days=model[-1]['days'],d=d,full=False,
                       script=sha('neural/teacher.py'))
        if metadata.exists():
            assert json.loads(metadata.read_text())['signature']==signature
            return
        n=0
        tmp = path.with_suffix('.pending')
        with tmp.open('wb') as file:
            for block in all_rows(d):
                # Context features, including list softmax, must precede row sampling.
                names, values = predict(model, block)
                assert np.isfinite(values).all()
                rows = np.concatenate([block[:2], values.T])
                take, _ = choose(block, schema(d), rng)
                dump(file, rows[:, take])
                n += take.sum()
        tmp.replace(path)
        metadata.write_text(json.dumps(dict(signature=signature, names=names, rows=int(n)), indent=2))
        print(json.dumps(dict(through=b, export=d, n=int(n), sec=time.monotonic()-start)), flush=True)


if __name__ == '__main__':
    stamp()
    command, day = sys.argv[1], int(sys.argv[2])
    if command == 'train':
        from teacher import train
        train(day)
    elif command == 'sample':
        with snapshot(day):
            make(day)
    elif command == 'export':
        export(day, int(sys.argv[3]))
    else:
        raise ValueError(command)
