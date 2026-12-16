"""Compile the exact baseline search with read-only instrumentation.

The original files remain intact. Stop rather than adapting a changed search implicitly.
"""
from pathlib import Path
from hashlib import sha256
import subprocess

root=Path(__file__).resolve().parent
base=root.parent/'independent'
out=Path('nr/build')
out.mkdir(parents=True,exist_ok=True)
def original(name,expected):
    b=(base/name).read_bytes()
    assert sha256(b).hexdigest()==expected,name
    return b.decode()

paths=original('paths.hpp','6d2fdecce04f76a675922e8527ef32ccca9cf3403430ae18ac98ee3a865009f0')
replay=original('replay.cpp','f8d6c35f162bb00e4867acdb3c5ba7c08633111e54ae4ae8e64f470bd5aeddd3')
original('state.hpp','c23fb35c3eafeb657ac41f0974b0454a8939b2d5e5878ef9138d3a5bef77d57c')
paths=paths.replace('#include "state.hpp"','#include "augment.hpp"')
# Keep the donor edge id in each match to recover first-interaction times.
paths=paths.replace('int seed,offset;', 'int seed,offset,edge;').replace('{k,y.last,z}', '{k,y.last,j,z}')
paths=paths.replace('auto &v=pool.try_emplace','auto &detail=trace.links[y.i]; auto &v=pool.try_emplace')
paths=paths.replace('v.close+=kernel;', '''v.close+=kernel;
                    detail.path(x,y,e[m.edge],a,m.seed,T,gap,kernel,b[n->user].n);''')
replay=replay.split('int main(')[0].replace('index.walk(r,seeds,pool);','''trace.seeds=seeds;
    double start=omp_get_wtime();
    index.walk(r,seeds,pool);
    trace.walk=omp_get_wtime()-start;''')
(out/'paths.hpp').write_text(paths)
(out/'frozen.hpp').write_text(replay)
subprocess.run(['g++','-std=c++20','-O3','-Wall','-Wextra','-fopenmp','-I'+str(out),
                '-I'+str(root),'-I'+str(base),str(root/'features.cpp'),'-l:libzstd.so.1',
                '-o',str(out/'features')],check=True)
