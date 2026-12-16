"""Small tests for filtering, nested sampling and metric boundaries."""
import json
import subprocess
import sys
import tempfile
from unittest.mock import patch
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from storage import chunks,dump,choose
from rank import negatives,keys
from infer import top
from metrics import IDCG, query_metrics
from validate import target_ranks
import ledger

class Contracts(unittest.TestCase):
    def test_ledger_rejects_modified_sample(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with patch.object(ledger, 'W', root), patch.object(ledger, 'PATH', root / 'pipeline.json'):
                ledger.main('verify')
                for path in ledger.day_files(27):
                    path.write_bytes(b'original')
                ledger.main('27')
                ledger.main('verify')
                (root / '27.train').write_bytes(b'modified')
                with self.assertRaisesRegex(RuntimeError, 'bad persisted input'):
                    ledger.main('verify')

    def test_teacher_boundary(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(ledger, 'W', Path(tmp)):
            meta = Path(tmp) / '22.teacher.json'
            model = Path(tmp) / 't23.pt'
            model.write_bytes(b'weights')
            signature = dict(d=22, days=list(range(27, 22, -1)), model=ledger.sha(model),
                             script=ledger.sha('neural/teacher.py'))
            meta.write_text(json.dumps(dict(signature=signature)))
            ledger.check_teacher(22)
            signature['days'].append(22)
            meta.write_text(json.dumps(dict(signature=signature)))
            with self.assertRaisesRegex(RuntimeError, 'OOF'):
                ledger.check_teacher(22)

    def test_top(self):
        q=np.r_[1,1,1,3,np.full(14,5)]
        items=np.r_[3,-5,1,-111,np.arange(14)]
        score=np.r_[0.,0.,.2,-1.,np.arange(14)]
        idx=top(q,items,score)
        self.assertEqual(items[idx].tolist(),[1,-5,3,-111]+list(range(13,3,-1)))

    def test_denominator(self):
        # The third label is not retrieved, and there is a hit outside the top 10.
        truth=[10,11,12]
        ranking=[-1,10]+list(range(1,10))+[11]
        dcg=sum((x in truth)/np.log2(i+2) for i,x in enumerate(ranking[:10]))
        self.assertAlmostEqual(dcg/IDCG[3],.2960819109658652)
        self.assertAlmostEqual(sum(x in truth for x in ranking[:100])/len(truth),2/3)

    def test_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'test'
            a=np.zeros((8,3),'f4')
            a[0].view('i4')[:]=[1,1,2]
            a[1].view('i4')[:]=[-2**31,2**31-1,-2**31]
            with path.open('wb') as f:dump(f,a)
            b=next(chunks(path,8))
            self.assertEqual(b.tobytes(),a.tobytes())
            self.assertTrue((np.diff(keys(b))>0).all())

    def test_sampling(self):
        class Fixed:
            def random(self,n):return np.array([.995,.3,.04,.001])
        fields=['pos','graph_rank','pop_rank','city_rank']
        x=np.zeros((8,4),dtype='f4')
        x[2].view('i4')[0]=1
        x[4]=[0,5,11,13]
        keep,w=choose(x,fields,Fixed())
        self.assertTrue(keep.all())
        self.assertEqual(w.tolist(),[1,1,1,14])
        z=np.vstack([x[:4],w,np.ones(4),x[4:]]).astype('f4')
        keep,w=negatives(z,range(6,10),Fixed(),'compact')
        self.assertEqual(keep.tolist(),[True,True,False,True])
        self.assertEqual(w.tolist(),[1,1,28])


    def test_ranks_and_missed_targets(self):
        rows = np.array([[1, 1, 1], [-3, 0, 7], [0, 1, 0]], dtype='i4')
        equal = np.ones(3)
        found = list(target_ranks(rows, [equal] * 3))
        self.assertEqual(found, [(1, 0, 2, 2, 2)])
        ranks = pd.DataFrame(found, columns=['qid', 'item', 'baseline', 'final', 'duo'])
        labels = pd.DataFrame(dict(qid=[1, 1, 2], item=[0, 13, 27], user=[11, 11, 12]))
        result = query_metrics(labels, ranks)
        self.assertAlmostEqual(result.loc[1, 'final'], 1 / np.log2(3) / IDCG[2])
        self.assertEqual(result.loc[1, 'final_r100'], .5)
        self.assertEqual(result.loc[2, 'final'], 0)
        self.assertEqual(result.loc[2, 'final_r100'], 0)


    def run_case(self,folder,target):
        t=26*86400
        reg=17
        events=[
            (t-22000,-1,-8,1,1,reg,1), (t-21999,-1,6,1,1,reg,1),
            (t-21998,-1,6,4,1,reg,1), (t-10,4,0,1,1,reg,2),
            (t-8,-1,-8,2,1,reg,1), (t-4,4,-3,1,1,reg,1),
            (t-2,4,2,1,1,18,2), (t-2,4,8,1,2,reg,1),
            (t-1,-1,-4,1,1,reg,1), (t-1,-1,-3,1,1,reg,1),
            (t,-1,-4,4,1,reg,1), (t,-1,6,4,1,reg,1),
            (t,-1,target,4,1,reg,1), (t+1,-1,target,4,1,reg,1),
            (t+2,-1,999,4,1,reg,1), (t+3,3,0,1,1,18,2),
            (t+86400,-1,-3,4,1,reg,1)]
        np.asarray(sorted(events),dtype='<i4').tofile(folder/'events')
        subprocess.run([folder / 'nr/build/features', '2'], cwd=folder, check=True)
        truth = pd.read_csv(folder / '2.labels')
        self.assertEqual(truth.item.tolist(), [target])
        self.assertEqual(truth.anchor.tolist(), [-4])
        width = 4 + len((folder / '2.cols').read_text().split())
        self.assertEqual(width, 270)
        matrix, = chunks(folder / '2.z', width)
        self.assertEqual(matrix[1].view('i4').tolist(), [-8, -3, 0])
        # Columns 2 and 3 are the target and the auxiliary label bitmask.
        return np.delete(matrix, [2, 3], axis=0).tobytes()

    def test_future_invariance(self):
        with tempfile.TemporaryDirectory() as path:
            folder = Path(path)
            build = Path(__file__).with_name('build.py').resolve()
            subprocess.run([sys.executable, build], cwd=folder, check=True)
            self.assertEqual(self.run_case(folder, 0), self.run_case(folder, -8))


if __name__ == '__main__':
    unittest.main()
