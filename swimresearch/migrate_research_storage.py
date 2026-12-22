"""Migrate parsed dataset CSV tables to SQLite; source files/cache are retained."""
import argparse
import csv
import json
from pathlib import Path

from swimresearch.research_storage import ROOT, database_path, digest, replace_table, compact_result_views


def migrate(directory, remove_csv=False):
    records = []
    for path in sorted(directory.glob('*.csv')):
        # Hash original rows before SQLite becomes the preferred reader.
        import hashlib
        h = hashlib.sha256()
        with path.open(newline='', encoding='utf-8-sig') as stream:
            reader = csv.DictReader(stream)
            names = reader.fieldnames
            if not names:
                continue
            h.update(json.dumps(names).encode())
            count = 0
            for row in reader:
                h.update(json.dumps(row, separators=(',', ':'), ensure_ascii=False).encode())
                h.update(b'\n')
                count += 1
        with path.open(newline='', encoding='utf-8-sig') as stream:
            replace_table(path, names, csv.DictReader(stream))
        if digest(path) != h.hexdigest():
            raise RuntimeError(f'Migration row checksum mismatch: {path}')
        records.append({'table': path.stem, 'rows': count, 'sha256': h.hexdigest(), 'csv_bytes': path.stat().st_size})
        if remove_csv:
            path.unlink()
        print(f'{directory.name}.{path.stem}: {count:,} rows migrated and checked', flush=True)
    if records:
        compact_result_views(directory)
        (directory / 'storage_migration.json').write_text(json.dumps({'database': str(database_path(directory / 'times.csv')), 'tables': records}, indent=2)+'\n')
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, action='append')
    parser.add_argument('--remove-csv', action='store_true', help='Remove CSV only after every row and field matches the database')
    args = parser.parse_args()
    directories = args.data_dir or [ROOT / 'data', *sorted(p for p in (ROOT/'data').iterdir() if p.is_dir())]
    for directory in directories:
        migrate(directory, args.remove_csv)


if __name__ == '__main__':
    main()
