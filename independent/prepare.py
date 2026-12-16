"""Lossless interchange for replay. Raw signed keys, times in seconds since -28d."""
from pathlib import Path
import os
import duckdb
import numpy as np

def prepare(data=Path('public_dataset'), out=Path('work')):
    out.mkdir(exist_ok=True)
    db=duckdb.connect(config={'threads':6,'memory_limit':'6GB','preserve_insertion_order':False})
    def dump(name,query):
        cur=db.execute(query)
        tmp=out/(name+'.tmp')
        with tmp.open('wb') as f:
            while len(batch:=cur.fetch_df_chunk(128)):
                assert all(batch.dtypes==np.int32),batch.dtypes
                batch.to_numpy().tofile(f)
        tmp.replace(out/name)
        print(name,os.stat(out/name).st_size,flush=True)
    db.sql(f"create view log as from '{data}/history.parquet'")
    assert not db.sql("""select count(*) from log where event_time_offset_us%1000000!=0
        or event_time_offset_us>=0 or event_time_offset_us < -2419200000000
        or event_type not in ('view','favorite','first_text_message')""").fetchone()[0]
    geo='microcat_id,coalesce(region_id,-2147483648)::int as region_id,location_id'
    dump('events',f"""select (2419200+event_time_offset_us//1000000)::int t,user_id,item_id,
        case event_type when 'view' then 1 when 'favorite' then 2 else 4 end kind,{geo}
        from log order by t,user_id,item_id,kind,microcat_id,region_id,location_id""")
    dump('catalog',f"select item_id,{geo} from '{data}/catalog.parquet' order by item_id")
    dump('queries',f"""select user_id,anchor_item_id,(2419200+anchor_view_offset_us//1000000)::int t
        from '{data}/requests.parquet' order by request_id""")

if __name__=='__main__':
    prepare()
