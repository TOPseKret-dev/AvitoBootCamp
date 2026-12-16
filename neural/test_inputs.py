"""Small compatible and malformed Parquet inputs for the inference boundary."""
from pathlib import Path
import tempfile
import unittest

import duckdb
from inputs import validate_inputs
from prepare_raw import events


def example_data(directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(config={'threads': 1}) as db:
        db.sql("""create table catalog as select * from (values
            (-10,1,3,7), (20,1,3,7), (21,1,3,7), (22,1,3,7), (23,1,3,8),
            (90,1,4,7), (91,2,3,7), (30,2,5,78)
        ) c(item_id,microcat_id,region_id,location_id)""")
        db.sql("""create table history as
            select user_id::bigint as user_id, item_id, event_type,
                   seconds::bigint*1000000 as event_time_offset_us,
                   microcat_id, region_id, location_id
            from (values
                (1,-10,'view',-9000), (1,20,'favorite',-400),
                (1,-10,'view',-100), (1,21,'view',-20),
                (1,21,'first_text_message',-10),
                (2,30,'view',-30000), (3,-10,'view',-864000),
                (3,23,'view',-500), (3,90,'view',-10), (3,91,'view',-1)
            ) e(user_id,item_id,event_type,seconds) join catalog using(item_id)""")
        db.sql("""create table requests as select * from (values
            ('r,1',1,-10,-100000000), ('empty',2,30,-30000000000)
        ) r(request_id,user_id,anchor_item_id,anchor_view_offset_us)""")
        for name in ('catalog', 'history', 'requests'):
            db.table(name).write_parquet(str(directory / f'{name}.parquet'))
        db.sql("from requests where user_id=2").write_parquet(str(directory / 'empty.parquet'))


class InputTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        example_data(self.folder)
        self.db = duckdb.connect(config={'threads': 1})
        self.addCleanup(self.db.close)

    def test_gaps_and_short_history(self):
        validate_inputs(self.db, self.folder)
        days = list(events(self.db))
        self.assertEqual([len(day) for day in days], [1, 9])
        self.assertEqual(days[-1][-1, 0], 28 * 86400 - 1)

    def reject(self, name, query, message):
        path = self.folder / f'{name}.parquet'
        self.db.read_parquet(str(path)).create('original')
        self.db.sql(query).write_parquet(str(path))
        with self.assertRaisesRegex(ValueError, message):
            validate_inputs(self.db, self.folder)

    def test_missing_column(self):
        self.reject('history', 'select * exclude (event_type) from original', 'event_type')

    def test_duplicate_request(self):
        self.reject('requests', 'from original union all from original', 'duplicate request_id')

    def test_id_overflow(self):
        self.reject('catalog', 'select * replace (2147483648 as item_id) from original', 'int32')

    def test_unknown_event(self):
        self.reject('history', "select * replace ('click' as event_type) from original", 'event types')

    def test_old_anchor(self):
        self.reject('requests', 'select * replace (-9000000000 as anchor_view_offset_us) from original',
                    'latest view')

    def test_missing_anchor(self):
        self.reject('catalog', 'from original where item_id != -10', 'active')

    def test_clock_boundaries(self):
        self.reject('history', """select * replace (case item_id when 30 then 0
                    when 23 then -2419201000000 else -1 end as event_time_offset_us)
                    from original""", 'whole seconds')


if __name__ == '__main__':
    unittest.main()
