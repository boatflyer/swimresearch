import sqlite3
import tempfile
import unittest
from pathlib import Path

from swimresearch.research_storage import compact_result_views, iter_rows, replace_table


class ResearchStorageTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.out = Path(self.temp.name)

    def test_master_table_failure_keeps_previous_data(self):
        path = self.out/'times.csv'
        replace_table(path, ['race_id'], [{'race_id':'retained'}])
        def interrupted():
            yield {'race_id':'new'}
            raise RuntimeError('interrupted')
        with self.assertRaises(RuntimeError):
            replace_table(path, ['race_id'], interrupted())
        self.assertEqual(list(iter_rows(path)), [{'race_id':'retained'}])

    def test_matching_subsets_become_views_and_follow_new_results(self):
        fields = ['race_id', 'swimmer_id', 'status', 'time_seconds']
        valid = dict(race_id='one', swimmer_id='il:one', status='valid', time_seconds='61.25')
        invalid = dict(race_id='two', swimmer_id='il-local:two', status='DQ', time_seconds='')
        replace_table(self.out/'results.csv', fields, [valid, invalid])
        replace_table(self.out/'times.csv', fields, [valid])
        replace_table(self.out/'times_longitudinal.csv', fields, [valid])
        compact_result_views(self.out)
        with sqlite3.connect(self.out/'dataset.sqlite3') as db:
            self.assertEqual(db.execute("SELECT type FROM sqlite_master WHERE name='times'").fetchone()[0], 'view')
        second = dict(valid, race_id='three')
        replace_table(self.out/'results.csv', fields, [valid, second, invalid])
        self.assertEqual(list(iter_rows(self.out/'times.csv')), [valid, second])

    def test_compaction_preserves_a_subset_with_different_selection(self):
        fields = ['race_id', 'swimmer_id', 'status', 'time_seconds']
        row = dict(race_id='one', swimmer_id='il:one', status='valid', time_seconds='61.25')
        replace_table(self.out/'results.csv', fields, [row])
        replace_table(self.out/'times.csv', fields, [])
        compact_result_views(self.out)
        self.assertEqual(list(iter_rows(self.out/'times.csv')), [])
