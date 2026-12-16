"""Build the exact independent/prepare.py interchange with bounded sort and paced writes.

Parquet row groups interleave all dates. Partition in one scan, keep 28 small
unsorted lists in RAM, release each after sorting and writing in time order.
The caller verifies byte identity against neural/cache.sha256.
"""
import json
import os
from pathlib import Path
from time import monotonic, sleep

import duckdb
import numpy as np


DATA = Path("public_dataset")
OUT = Path("work")
MIB = 1 << 20
DAY = 86400
GEO = "microcat_id,coalesce(region_id,-2147483648)::int as region_id,location_id"


def write(name, blocks):
    start = monotonic()
    tmp = OUT / f"{name}.tmp"
    with tmp.open("wb") as file:
        for block in blocks:
            assert block.dtype == np.int32 and block.flags.c_contiguous
            buf = memoryview(block).cast("B")
            for offset in range(0, len(buf), 4 * MIB):
                tick = monotonic()
                begin = file.tell()
                size = file.write(buf[offset:offset + 4 * MIB])
                file.flush()
                os.fdatasync(file.fileno())
                os.posix_fadvise(file.fileno(), begin, size, os.POSIX_FADV_DONTNEED)
                sleep(max(0., size / (32 * MIB) - (monotonic() - tick)))
    tmp.replace(OUT / name)
    print(json.dumps(dict(output=name, bytes=(OUT / name).stat().st_size,
                          seconds=monotonic() - start)), flush=True)


def events(db):
    start = monotonic()
    buckets = [[] for _ in range(28)]
    cur = db.execute(f"""
        select case when event_time_offset_us % 1000000 = 0
                         and event_time_offset_us >= -2419200000000 and event_time_offset_us < 0
                    then (2419200+event_time_offset_us//1000000)::int end as t,
               user_id,item_id,case event_type when 'view' then 1 when 'favorite' then 2
               when 'first_text_message' then 4 end as kind,{GEO}
        from '{DATA}/history.parquet'""")
    while len(batch := cur.fetch_df_chunk(128)):
        assert all(batch.dtypes == np.int32)
        x = batch.to_numpy()
        d = x[:, 0] // DAY
        order = d.argsort(kind='stable')
        splits = np.bincount(d, minlength=28).cumsum()
        for slot, indices in zip(buckets, np.split(order, splits[:-1]), strict=True):
            if indices.size:
                slot.append(x[indices])
    print(json.dumps(dict(read_and_partition=monotonic() - start)), flush=True)
    for slot in buckets:
        block = np.concatenate(slot)
        slot.clear()
        # lexsort uses the LAST key first. The seven signed columns are the tie break.
        yield block[np.lexsort(block.T[::-1])]


def main():
    OUT.mkdir(exist_ok=True)
    db = duckdb.connect(config={'threads': 2, 'memory_limit': '1GB'})
    write('events', events(db))
    for name, sql in [
        ('catalog', f"select item_id,{GEO} from '{DATA}/catalog.parquet' order by item_id"),
        ('queries', f"""select user_id,anchor_item_id,(2419200+anchor_view_offset_us//1000000)::int
                      from '{DATA}/requests.parquet' order by request_id"""),
    ]:
        frame = db.sql(sql).df()
        assert all(frame.dtypes == np.int32)
        write(name, [np.ascontiguousarray(frame.to_numpy())])
    db.close()


if __name__ == '__main__':
    main()
