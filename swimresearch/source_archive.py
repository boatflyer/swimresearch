"""Lossless, hash-verified SQLite storage for original Illinois result files."""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from swimresearch.research_storage import ROOT
DATABASE = ROOT / 'data/illinois_five_year/source_files.sqlite3'
MAPPING = ROOT / 'docs/provenance/retired-collections/retained-originals.json.gz'
RECORD = ROOT / 'docs/maintenance/source_archive.json'


def checksum(payload):
    return hashlib.sha256(payload).hexdigest()


def originals():
    with gzip.open(MAPPING, 'rt') as stream:
        return json.load(stream)


def read_original(source_sha256, database=None):
    """Return original bytes, checking their length and content hash."""
    database = DATABASE if database is None else database
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro', uri=True) as db:
        row = db.execute('SELECT original_bytes,compression,payload FROM source_files WHERE sha256=?',
                         (source_sha256,)).fetchone()
    if row is None:
        raise KeyError(source_sha256)
    length, compression, payload = row
    if compression != 'gzip':
        raise ValueError(f'Unsupported archive compression: {compression}')
    raw = gzip.decompress(payload)
    if len(raw) != length or checksum(raw) != source_sha256:
        raise ValueError(f'Archived original checksum mismatch: {source_sha256}')
    return raw


def import_files(database=None, rows=None):
    rows = originals() if rows is None else rows
    database = DATABASE if database is None else Path(database)
    database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(database) as db:
        db.execute('PRAGMA journal_mode=DELETE')
        db.execute('PRAGMA synchronous=FULL')
        db.execute('''CREATE TABLE IF NOT EXISTS source_files (
            sha256 TEXT PRIMARY KEY, format TEXT NOT NULL,
            original_bytes INTEGER NOT NULL, compression TEXT NOT NULL CHECK(compression='gzip'),
            payload BLOB NOT NULL, source_url TEXT NOT NULL, original_path TEXT NOT NULL,
            retained_path TEXT NOT NULL, imported_utc TEXT NOT NULL)''')
        db.commit()
        db.execute('BEGIN IMMEDIATE')
        for index, row in enumerate(rows, 1):
            path = ROOT / row['retained_path']
            if path.parent != ROOT / 'data/illinois_five_year/result_files' or path.is_symlink():
                raise ValueError(f'Unexpected original path: {path}')
            raw = path.read_bytes()
            if checksum(raw) != row['sha256'] or len(raw) != row['bytes']:
                raise ValueError(f'Original changed before import: {path}')
            existing = db.execute('SELECT original_bytes,compression,payload FROM source_files WHERE sha256=?',
                                  (row['sha256'],)).fetchone()
            if existing:
                if existing[0] != len(raw) or existing[1] != 'gzip' or gzip.decompress(existing[2]) != raw:
                    raise ValueError(f'Existing archived original differs: {path}')
            else:
                db.execute('INSERT INTO source_files VALUES (?,?,?,?,?,?,?,?,?)',
                           (row['sha256'], row['format'], len(raw), 'gzip',
                            gzip.compress(raw, compresslevel=6, mtime=0), row['source_url'],
                            row['original_path'], row['retained_path'], datetime.now(timezone.utc).isoformat()))
            if index % 100 == 0:
                print(f'Archived {index}/{len(rows)} originals', flush=True)
    os.chmod(database, 0o600)
    return verify(database, rows=rows, compare_loose=True)


def verify(database=None, rows=None, compare_loose=False):
    database = DATABASE if database is None else database
    rows = originals() if rows is None else rows
    with sqlite3.connect(Path(database).resolve().as_uri()+'?mode=ro', uri=True) as db:
        if db.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('Source archive SQLite integrity check failed')
        ids = {r[0] for r in db.execute('SELECT sha256 FROM source_files')}
    if ids != {r['sha256'] for r in rows}:
        raise ValueError('Source archive membership differs from retention mapping')
    for row in rows:
        raw = read_original(row['sha256'], database)
        if len(raw) != row['bytes']:
            raise ValueError('Archive length differs from retention mapping')
        if compare_loose and raw != (ROOT / row['retained_path']).read_bytes():
            raise ValueError('Archived bytes differ from loose original')
    report = {'verified_utc': datetime.now(timezone.utc).isoformat(), 'database': str(database),
              'table': 'source_files', 'compression': 'gzip', 'files': len(rows),
              'original_bytes': sum(r['bytes'] for r in rows), 'database_bytes': Path(database).stat().st_size,
              'all_original_hashes_verified': True, 'loose_files_compared': compare_loose}
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(json.dumps(report, indent=2)+'\n')
    print(f"VERIFIED: {len(rows)} original files recover byte-for-byte from SQLite; "
          f"archive {report['database_bytes']:,} bytes.", flush=True)
    return report


def remove_loose():
    rows = originals()
    # Validate the entire archive and every original before any permanent unlink.
    report = verify(compare_loose=True)
    folder = ROOT / 'data/illinois_five_year/result_files'
    expected = {ROOT/r['retained_path'] for r in rows}
    if set(folder.iterdir()) != expected:
        raise ValueError('Unexpected file in loose originals directory; no deletion performed')
    for path in sorted(expected):
        path.unlink()
    folder.rmdir()
    report['loose_files_removed'] = len(rows)
    report['loose_bytes_removed'] = sum(r['bytes'] for r in rows)
    report['removed_utc'] = datetime.now(timezone.utc).isoformat()
    RECORD.write_text(json.dumps(report, indent=2)+'\n')
    RECORD.with_name('source_archive_removal.json').write_text(json.dumps(report, indent=2)+'\n')
    print(f'Deleted {len(rows)} loose originals after full SQLite verification.', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('import', 'verify', 'remove-loose', 'export'))
    parser.add_argument('--sha256', help='Source hash to export')
    parser.add_argument('--output', type=Path, help='Destination for recovered original bytes')
    args = parser.parse_args()
    if args.action == 'export':
        if not args.sha256 or not args.output:
            parser.error('export requires --sha256 and --output')
        # Exclusive creation avoids overwriting user files.
        raw = read_original(args.sha256)
        with args.output.open('xb') as stream:
            stream.write(raw)
    else:
        {'import': import_files, 'verify': verify, 'remove-loose': remove_loose}[args.action]()
