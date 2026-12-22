"""SQLite dataset storage, with CSV names retained as logical table handles.

Each data directory has a dataset.sqlite3. Report files outside data/ stay CSV.
Values use the CSV text contract so existing analysis code sees identical values.
"""
from __future__ import annotations

import csv
import hashlib
import json
import io
import sqlite3
from contextlib import closing, contextmanager
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def quote(name):
    return '"' + str(name).replace('"', '""') + '"'


def database_path(path):
    return Path(path).parent / 'dataset.sqlite3'


def connect(path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(path, timeout=60)
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA foreign_keys=ON')
    db.execute('PRAGMA busy_timeout=60000')
    db.execute('CREATE TABLE IF NOT EXISTS _tables (name TEXT PRIMARY KEY, fields TEXT NOT NULL, updated_at TEXT NOT NULL, rows INTEGER NOT NULL)')
    db.commit()
    return db


def stored(path):
    dbpath = database_path(path)
    if not dbpath.exists():
        return False
    with closing(sqlite3.connect(f'{dbpath.resolve().as_uri()}?mode=ro', uri=True)) as db:
        return db.execute('SELECT 1 FROM sqlite_master WHERE name=? AND type IN (\'table\',\'view\')', (Path(path).stem,)).fetchone() is not None


def exists(path):
    return stored(path) or Path(path).exists()


def encode(value):
    if value is None:
        return ''
    if isinstance(value, (dict, list)):
        return json.dumps(value, separators=(',', ':'), ensure_ascii=False)
    return str(value)


def replace_table(path, fields, rows):
    """Atomically replace a table; an interrupted write preserves the old table."""
    name = Path(path).stem
    fields = list(fields)
    if not fields or len(set(fields)) != len(fields):
        raise ValueError('Table fields must be nonempty and unique')
    with closing(connect(database_path(path))) as db, db:
        db.execute('BEGIN IMMEDIATE')
        kind = db.execute('SELECT type FROM sqlite_master WHERE name=?', (name,)).fetchone()
        if kind:
            db.execute(f'DROP {kind[0].upper()} {quote(name)}')
        db.execute(f'CREATE TABLE {quote(name)} ({", ".join(quote(f) + " TEXT NOT NULL" for f in fields)})')
        db.executemany(f'INSERT INTO {quote(name)} VALUES ({", ".join("?" for _ in fields)})',
                       (tuple(encode(row.get(f)) for f in fields) for row in rows))
        for field in ('race_id', 'swimmer_id', 'meet_id', 'source_sha256'):
            if field in fields:
                db.execute(f'CREATE INDEX {quote(name + "_" + field)} ON {quote(name)} ({quote(field)})')
        count = db.execute(f'SELECT count(*) FROM {quote(name)}').fetchone()[0]
        db.execute('INSERT OR REPLACE INTO _tables VALUES (?,?,?,?)',
                   (name, json.dumps(fields), datetime.now(UTC).isoformat(), count))


def iter_rows(path):
    """Stream a consistent SQLite read snapshot, falling back to legacy CSV."""
    path = Path(path)
    if stored(path):
        with closing(sqlite3.connect(f'{database_path(path).resolve().as_uri()}?mode=ro', uri=True)) as db:
            db.row_factory = sqlite3.Row
            cursor = db.execute(f'SELECT * FROM {quote(path.stem)}')
            for row in cursor:
                yield {key: encode(row[key]) for key in row.keys()}
    else:
        with path.open(newline='', encoding='utf-8-sig') as stream:
            yield from csv.DictReader(stream)


def fields(path):
    if stored(path):
        with closing(sqlite3.connect(f'{database_path(path).resolve().as_uri()}?mode=ro', uri=True)) as db:
            return [r[1] for r in db.execute(f'PRAGMA table_info({quote(Path(path).stem)})')]
    with Path(path).open(newline='', encoding='utf-8-sig') as stream:
        return csv.DictReader(stream).fieldnames


def digest(path):
    """Logical table checksum, independent of WAL state or physical layout."""
    h = hashlib.sha256()
    h.update(json.dumps(fields(path)).encode())
    for row in iter_rows(path):
        h.update(json.dumps(row, separators=(',', ':'), ensure_ascii=False).encode())
        h.update(b'\n')
    return h.hexdigest()


def export_csv(path, target):
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields(path))
        writer.writeheader()
        writer.writerows(iter_rows(path))


@contextmanager
def open_table(path):
    """CSV reader compatibility for analyses that consume a text iterator."""
    if not stored(path):
        with Path(path).open(newline='', encoding='utf-8-sig') as stream:
            yield stream
        return
    def lines():
        buffer = io.StringIO(newline='')
        names = fields(path)
        writer = csv.writer(buffer)
        writer.writerow(names)
        yield buffer.getvalue()
        for row in iter_rows(path):
            buffer.seek(0)
            buffer.truncate()
            writer.writerow([row[name] for name in names])
            yield buffer.getvalue()
    yield lines()


def compact_result_views(directory):
    """Store valid and longitudinal subsets as views when every value matches."""
    path = Path(directory) / 'results.csv'
    if not stored(path):
        return
    result_fields = fields(path)
    if not {'status', 'time_seconds', 'swimmer_id'} <= set(result_fields):
        return
    for name, condition in (
        ('times', "status='valid' AND CAST(time_seconds AS REAL)>0"),
        ('times_longitudinal', "status='valid' AND CAST(time_seconds AS REAL)>0 AND swimmer_id NOT LIKE 'il-local:%'"),
    ):
        target = Path(directory) / (name + '.csv')
        if not stored(target) or fields(target) != result_fields:
            continue
        expected = digest(target)
        with closing(connect(database_path(path))) as db, db:
            kind = db.execute('SELECT type FROM sqlite_master WHERE name=?', (name,)).fetchone()[0]
            if kind == 'view':
                continue
            db.execute('BEGIN IMMEDIATE')
            db.execute(f'DROP TABLE {quote(name)}')
            db.execute(f'CREATE VIEW {quote(name)} AS SELECT * FROM results WHERE {condition}')
            db.row_factory = sqlite3.Row
            h = hashlib.sha256()
            h.update(json.dumps(result_fields).encode())
            for row in db.execute(f'SELECT * FROM {quote(name)}'):
                h.update(json.dumps(dict(row), separators=(',', ':'), ensure_ascii=False).encode())
                h.update(b'\n')
            if h.hexdigest() != expected:
                db.rollback()  # Preserve datasets with different selection rules.
    with closing(connect(database_path(path))) as db:
        db.execute('VACUUM')
