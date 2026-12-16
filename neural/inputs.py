"""Validate the integer/time ABI of the frozen C++ index before building it."""
from pathlib import Path

DAY = 86400
WINDOW = 28 * DAY  # Origin of the index clock. A history need not cover every day.
MICROSECONDS = 1_000_000
IDS = ('microcat_id', 'region_id', 'location_id')
TABLES = {
    'catalog': ('item_id', *IDS),
    'requests': ('request_id', 'user_id', 'anchor_item_id', 'anchor_view_offset_us'),
    'history': ('user_id', 'item_id', 'event_type', 'event_time_offset_us', *IDS),
}
INT_TYPES = {'TINYINT', 'SMALLINT', 'INTEGER', 'BIGINT', 'UTINYINT', 'USMALLINT', 'UINTEGER'}
TEXT = {'event_type', 'request_id'}


def validate_inputs(db, directory: Path):
    """Create typed views. Reject truncated IDs, rounded times and invalid anchors."""
    for table, columns in TABLES.items():
        path = directory / f'{table}.parquet'
        if not path.is_file():
            raise FileNotFoundError(path)
        raw = db.read_parquet(str(path))
        types = dict(zip(raw.columns, map(str, raw.types)))
        projection = []
        invalid = []
        for col in columns:
            expected = {'VARCHAR'} if col in TEXT else INT_TYPES
            if types.get(col) not in expected:
                raise ValueError(f'{path.name}: {col} must be a string' if col in TEXT
                                 else f'{path.name}: {col} must be an integer')
            if col != 'region_id':
                invalid.append(f'{col} is null')
            if col.endswith('_us'):
                invalid.append(f'{col} >= 0 or {col} < {-WINDOW*MICROSECONDS} '
                               f'or {col} % {MICROSECONDS} != 0')
                projection.append(f'{col}::bigint as {col}')
            elif col in TEXT:
                projection.append(col)
            else:
                invalid.append(f'{col} not between -2147483648 and 2147483647')
                projection.append(f'{col}::integer as {col}')
        if 'region_id' in columns:
            invalid.append('region_id = -2147483648')  # reserved for missing region
        if table == 'history':
            invalid.append("event_type not in ('view', 'favorite', 'first_text_message')")
        if table == 'requests':
            invalid.append("length(trim(request_id)) = 0")
        count, bad = raw.aggregate('count(*), countif(' + ' or '.join(invalid) + ')').fetchone()
        if not count or bad:
            raise ValueError(f'{path.name}: empty table or {bad} invalid rows. Check NULLs, '
                             'signed int32 IDs, event types and whole seconds in [-28d, 0).')
        if table == 'requests' and count >= 2**31 - 128:
            raise ValueError('Too many requests for int32 query IDs')
        raw.project(', '.join(projection)).create_view(table)
        if table == 'history':
            # Index::find uses linear probing and must always have an empty slot.
            if count >= 2**27:
                raise ValueError('Too many rows for the fixed buyer-item index')
            for column, limit in [('user_id', 2**22), ('item_id', 2**24)]:
                if count >= limit and db.sql(f'select count(distinct {column}) from history').fetchone()[0] >= limit:
                    raise ValueError(f'Too many distinct {column} values for the index')
        else:
            key = columns[0]
            if db.sql(f'select count(distinct {key}) from {table}').fetchone()[0] != count:
                raise ValueError(f'{path.name}: duplicate {key}')

    if db.sql("""select count(*) from requests r left join catalog c on r.anchor_item_id=c.item_id
                 where c.region_id is null""").fetchone()[0]:
        raise ValueError('Each anchor must be active and have a known region')
    # State::test requires the latest view of this specific (buyer, item) pair.
    if db.sql("""with views as (
                   select h.user_id,h.item_id,max(event_time_offset_us) as last_view
                   from history h semi join requests r
                   on h.user_id=r.user_id and h.item_id=r.anchor_item_id
                   where event_type='view' group by 1,2)
                 select count(*) from requests r left join views v
                   on v.user_id=r.user_id and v.item_id=r.anchor_item_id
                 where v.last_view is distinct from r.anchor_view_offset_us""").fetchone()[0]:
        raise ValueError('anchor_view_offset_us must match the latest view of that item by the buyer')
