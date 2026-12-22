import hashlib
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import swimresearch.source_archive as archive


class SourceArchiveTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.folder = self.root/'data/illinois_five_year/result_files'
        self.folder.mkdir(parents=True)
        self.database = self.folder.parent/'source_files.sqlite3'
        self.raw = b'Original raw result\x00\xff\n' * 10
        self.sha = hashlib.sha256(self.raw).hexdigest()
        self.path = self.folder/(self.sha+'.hy3')
        self.path.write_bytes(self.raw)
        self.rows = [dict(sha256=self.sha, format='hy3', bytes=len(self.raw), source_url='https://example.test/result',
                          original_path='old/result.hy3', retained_path=str(self.path.relative_to(self.root)))]
        for name, value in [('ROOT', self.root), ('DATABASE', self.database),
                            ('RECORD', self.root/'audit/archive.json')]:
            manager = patch.object(archive, name, value)
            manager.start(); self.addCleanup(manager.stop)
        manager = patch.object(archive, 'originals', return_value=self.rows)
        manager.start(); self.addCleanup(manager.stop)

    def test_round_trip_and_delete_preserve_original_bytes(self):
        archive.import_files()
        archive.remove_loose()
        self.assertFalse(self.folder.exists())
        self.assertEqual(archive.read_original(self.sha), self.raw)
        archive.verify()

    def test_corrupt_archive_blocks_all_file_deletion(self):
        archive.import_files()
        with sqlite3.connect(self.database) as db:
            db.execute('UPDATE source_files SET payload=?', (b'corrupt gzip',))
        with self.assertRaises((ValueError, OSError, EOFError)):
            archive.remove_loose()
        self.assertEqual(self.path.read_bytes(), self.raw)

    def test_changed_loose_source_blocks_deletion(self):
        archive.import_files()
        self.path.write_bytes(b'changed')
        with self.assertRaises(ValueError):
            archive.remove_loose()
        self.assertTrue(self.path.exists())


if __name__ == '__main__':
    unittest.main()
