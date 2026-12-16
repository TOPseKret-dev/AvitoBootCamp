"""CSV contract checked independently against raw public inputs."""
from pathlib import Path
import csv
import hashlib
import sys
import duckdb
import pandas as pd

def validate(path):
    assert path.stat().st_size<=5_000_000
    lists={}
    with path.open(encoding='utf-8',newline='') as f:
        rows=csv.reader(f)
        assert next(rows)==['request_id','item_ids']
        for req,line in rows:
            values=list(map(int,line.split()))
            assert line==' '.join(map(str,values))
            assert len(set(values))==len(values)<=10 and req not in lists
            lists[req]=values
    db=duckdb.connect(config={'threads':5,'memory_limit':'4GB'})
    db.sql("create view cat as from 'public_dataset/catalog.parquet'")
    db.sql("""create table req as select request_id,user_id,anchor_item_id,microcat_id,region_id
              from 'public_dataset/requests.parquet' r join cat c on anchor_item_id=item_id""")
    assert db.sql("select count(*) from 'public_dataset/requests.parquet'").fetchone()[0]==len(lists)
    assert set(lists)=={r for r, in db.sql('select request_id from req').fetchall()}
    ids=pd.DataFrame([(r,i) for r,items in lists.items() for i in items],columns=['request_id','item_id'])
    db.sql("""create table blocked as select distinct user_id,item_id from 'public_dataset/history.parquet'
              semi join req using(user_id) where event_type='first_text_message' and event_time_offset_us<0""")
    assert db.sql("""select count(*) from ids join req using(request_id)
        left join cat using(item_id,microcat_id,region_id) left join blocked using(user_id,item_id)
        where cat.item_id is null or blocked.item_id is not null or item_id=anchor_item_id""").fetchone()[0]==0
    short=pd.DataFrame([(r,len(v)) for r,v in lists.items() if len(v)<10],columns=['request_id','n'])
    if len(short):
        assert db.sql("""select count(*) from short join req using(request_id) join cat using(microcat_id,region_id)
            anti join blocked using(user_id,item_id) anti join ids using(request_id,item_id)
            where item_id<>anchor_item_id""").fetchone()[0]==0
    print('requests',len(lists),'items',len(ids),'unique items',ids.item_id.nunique(),'short lengths',short.n.tolist())
    print(path,path.stat().st_size,hashlib.sha256(path.read_bytes()).hexdigest())
    db.close()

if __name__=='__main__':
    validate(Path(sys.argv[1]))
