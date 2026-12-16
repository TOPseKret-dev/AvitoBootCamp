"""Make a deterministic response. The validator re-reads the four key constraints."""
import duckdb
from check import validate


def export(path, top_scores, *, contest=False):
    db = duckdb.connect(config={"threads": 4, "memory_limit": "2GB"})
    req='public_dataset/requests.parquet'
    cat='public_dataset/catalog.parquet'
    db.sql(f"""create view q as
        select row_number() over(order by r.request_id) qid,r.request_id,r.user_id,r.anchor_item_id,
               c.microcat_id,c.region_id,c.location_id
        from '{req}' r join '{cat}' c on r.anchor_item_id=c.item_id""")
    db.register("top_scores", top_scores)
    query = "select qid,item,score as s from top_scores"
    db.sql(f"""create table top10 as select qid,item,s from ({query})
        qualify row_number() over(partition by qid order by s desc,item)<=10""")
    db.sql("""create table short as from q semi join
        (select qid from q left join top10 using(qid) group by qid having count(item)<10) using(qid)""")
    print('short before fallback',db.sql('select count(*) from short').fetchone())
    db.sql(f"""create table fill as
        select s.qid,item_id as item,-1e6+(s.location_id=c.location_id)::int as s_fallback
        from short s join '{cat}' c using(microcat_id,region_id)
        anti join (select distinct user_id,item_id from 'public_dataset/history.parquet'
            where event_time_offset_us<0 and event_type='first_text_message') using(user_id,item_id)
        anti join top10 t on t.qid=s.qid and t.item=c.item_id
        where c.item_id<>s.anchor_item_id
        qualify row_number() over(partition by s.qid order by s_fallback desc,c.item_id)<=10""")
    db.sql(f"""copy (with ranked as (
        select *,row_number() over(partition by qid order by s desc,item) as r
        from (from top10 union all from fill) qualify r<=10)
        select request_id,coalesce(string_agg(item::varchar,' ' order by r),'') item_ids
        from q left join ranked using(qid) group by request_id order by request_id)
        to '{path}' (format csv,header true)""")
    validate(path, contest=contest)
    print('distinct',db.sql('select count(distinct item) from top10').fetchone())
    db.close()
