"""Freeze a reproducible merge of official results and completed Swimcloud exports.

Uses recorded race ages, exact identity/event/time matches, and an explicit
cross-source meet audit. Raw files are never changed. Only aggregates are public.
"""
import csv
from research_storage import iter_rows, fields as table_fields, stored, digest as table_digest, replace_table, open_table
import hashlib
import json
import re
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent
BASE = ROOT / 'data/illinois_five_year/times.csv'
NEW = ROOT / 'data/swimcloud_illinois/results'
OUT = ROOT / 'data/analysis_2026_10_01'
PUBLIC = ROOT / 'output/illinois_rerun_2026_10_01'


def fingerprint(row):
    return (row['swimmer_id'], row['gender'], row['course'], row['distance'],
            row['stroke'], round(float(row['time_seconds']), 2))


def checksum(path):
    if path.suffix == ".csv" and stored(path):
        return table_digest(path)
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def prepare(exports=None):
    OUT.mkdir(parents=True, exist_ok=True, mode=0o700)
    PUBLIC.mkdir(parents=True, exist_ok=True)
    audit = Counter()
    sources, added = [], []
    completed = NEW / 'completed_times.csv'
    paths = (list(exports) if exports is not None else
             [completed] if stored(completed) else sorted(NEW.glob('meet_*/*_illinois_times.csv')))
    for path in paths:
        manifest_path = path.parent / (path.name.replace('_illinois_times.csv', '.manifest.json'))
        if not stored(path) and not manifest_path.exists():
            audit['incomplete_files_excluded'] += 1
            continue
        before = checksum(path)
        count = 0
        with open_table(path) as stream:
            for row in csv.DictReader(stream):
                count += 1
                audit['new_export_rows'] += 1
                if not row['age'] or not row['course'] or not row['distance'] or not row['stroke'] or not row['meet_start_date']:
                    audit['new_missing_required_metadata'] += 1
                    continue
                if row['gender'] not in {'M', 'F'} or row['course'] not in {'Y', 'L'} or row['stroke'] not in {'free', 'back', 'breast', 'fly'} or row['distance'] not in {'100', '200'}:
                    audit['new_other_events_or_course_or_sex'] += 1
                    continue
                if not 8 <= int(row['age']) <= 19:
                    audit['new_outside_age_range'] += 1
                    continue
                if row['lsc'] != 'IL':
                    audit['new_outside_illinois_lsc'] += 1
                    continue
                if row['status'] != 'valid' or not row['swimmer_id']:
                    audit['new_invalid_or_missing_identity'] += 1
                    continue
                row['round'] = {'PRE': 'prelim', 'FIN': 'finals', 'TIM': 'finals'}.get(row['round'], row['round'])
                added.append(row)
                audit['new_eligible_before_deduplication'] += 1
        if checksum(path) != before:
            raise RuntimeError(f'Export changed while reading: {path}')
        sources.append({'path': str(path), 'sha256': before, 'rows': count})
    candidates = defaultdict(list)
    candidate_ids = {row['swimmer_id'] for row in added}
    base_digest = checksum(BASE)
    with open_table(BASE) as stream:
        fields = csv.DictReader(stream).fieldnames
    meets = {}
    with open_table(BASE) as stream:
        for row in csv.DictReader(stream):
            audit['baseline_rows'] += 1
            meets[row['meet_id']] = (row['meet_start_date'], row['meet_name'])
            if row['swimmer_id'] in candidate_ids:
                candidates[fingerprint(row)].append(row)
    matches = defaultdict(Counter)
    by_new_meet = defaultdict(list)
    for row in added:
        by_new_meet[row['meet_id']].append(row)
        for existing in candidates.get(fingerprint(row), []):
            days = abs((date.fromisoformat(row['meet_start_date'][:10]) - date.fromisoformat(existing['meet_start_date'][:10])).days)
            if days <= 7:
                matches[row['meet_id']][existing['meet_id']] += 1
    mapping, meet_audit = {}, []
    for mid, rows in by_new_meet.items():
        scores = matches[mid].most_common()
        chosen, count = scores[0] if scores else ('', 0)
        second = scores[1][1] if len(scores) > 1 else 0
        exact_name = chosen and re.sub(r'\W+', '', rows[0]['meet_name'].lower()) == re.sub(r'\W+', '', meets[chosen][1].lower())
        verified = count > second and (count >= 3 or (count >= 1 and exact_name))
        if verified:
            mapping[mid] = chosen
        meet_audit.append({'swimcloud_meet': mid, 'meet_name': rows[0]['meet_name'],
                           'eligible_rows': len(rows), 'candidate_base_meet': chosen,
                           'exact_race_matches': count, 'runner_up_matches': second,
                           'merged': bool(verified), 'base_meet_name': meets[chosen][1] if chosen else ''})
    new_by_key = {}
    for row in added:
        mid = mapping.get(row['meet_id'], row['meet_id'])
        row['meet_id'] = mid
        existing = [old for old in candidates.get(fingerprint(row), []) if old['meet_id'] == mid]
        if existing:
            audit['new_duplicate_races'] += 1
            # Fill absent verified splits only; do not overwrite a conflict or source disagreement.
            old = next((old for old in existing if old['round'] == row['round']), existing[0])
            if not old['split_times_seconds'] and old['split_conflict'].lower() != 'true' and row['split_times_seconds']:
                key = old['race_id']
                new_by_key[key] = row
                audit['baseline_races_with_added_splits'] += 1
        else:
            key = (mid, *fingerprint(row), row['round'])
            if key in new_by_key:
                audit['new_duplicate_rows_within_exports'] += 1
            else:
                new_by_key[key] = row
    target = OUT / 'times.csv'
    def merged_rows():
        for row in iter_rows(BASE):
            supplement = new_by_key.pop(row['race_id'], None)
            if supplement:
                row['split_times_seconds'] = supplement['split_times_seconds']
                row['split_distance_basis'] = supplement['split_distance_basis']
            yield row
        yield from new_by_key.values()
    replace_table(target, fields, merged_rows())
    audit['new_unique_eligible_races_added'] = len(new_by_key)
    audit['combined_rows'] = audit['baseline_rows'] + len(new_by_key)
    audit['completed_export_files'] = len(sources)
    audit['cross_source_meets_merged'] = len(mapping)
    if checksum(BASE) != base_digest:
        raise RuntimeError('Official baseline changed during merge')
    private = {'baseline': str(BASE), 'baseline_sha256': base_digest,
               'new_sources': sources, 'audit': dict(audit), 'output_sha256': checksum(target)}
    (OUT / 'manifest.json').write_text(json.dumps(private, indent=2) + '\n')
    (PUBLIC / 'collection_audit.json').write_text(json.dumps({'audit': dict(audit),
        'baseline_sha256': base_digest, 'combined_sha256': private['output_sha256'],
        'note': 'Snapshot of completed exports. Missing exact race age is never inferred from event age bands or current age. New eligible rows are Illinois-LSC, ages 8–19, 100/200 four-stroke SCY/LCM results. Exact race overlaps merge source meets before selection.'}, indent=2) + '\n')
    with (PUBLIC / 'meet_merge_audit.csv').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(meet_audit[0]) if meet_audit else ["swimcloud_meet", "meet_name", "eligible_rows", "candidate_base_meet", "exact_race_matches", "runner_up_matches", "merged", "base_meet_name"])
        writer.writeheader(); writer.writerows(meet_audit)
    print(json.dumps(dict(audit), indent=2))


if __name__ == '__main__':
    prepare()
