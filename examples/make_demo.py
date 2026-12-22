"""Generate fictional data to exercise the research pipeline; never real results."""

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from swimresearch.analysis.analyze_ranked_strokes import RANK_FIELDS, ROOT, STROKES, TIME_FIELDS, write_csv


def main():
    rng = random.Random(20260920)
    times = []
    rankings = []
    for gender, offset in (("M", 0), ("F", 1000)):
        candidates = {stroke: [] for stroke in STROKES.values()}
        for index in range(1, 301):
            swimmer_id = offset + index
            ability = rng.gauss(0, 1)
            for stroke, base in zip(STROKES.values(), (52, 58, 65, 56)):
                if rng.random() < 0.08:
                    continue
                seconds = round(base + (5 if gender == "F" else 0) + 2 * ability + rng.gauss(0, 1.5), 2)
                times.append({"swimmer_id": swimmer_id, "gender": gender, "stroke": stroke, "course": "L", "distance": 100, "season_id": "demo", "time_seconds": seconds, "time_text": f"{int(seconds // 60)}:{seconds % 60:05.2f}", "date": "2026-01-01", "source_url": "synthetic://demo"})
                candidates[stroke].append((seconds, swimmer_id))
        for stroke, swims in candidates.items():
            previous = None
            rank = 0
            for position, (seconds, swimmer_id) in enumerate(sorted(swims), 1):
                if seconds != previous:
                    rank = position
                previous = seconds
                if rank > 200:
                    break
                rankings.append({"swimmer_id": swimmer_id, "name": f"Fictional swimmer {swimmer_id}", "gender": gender, "stroke": stroke, "rank": rank, "course": "L", "distance": 100, "season_id": "all", "population": "SYNTHETIC DEMO — not real swimmers", "source_url": "synthetic://demo"})
    write_csv(ROOT / "data/demo/rankings.csv", RANK_FIELDS, rankings)
    write_csv(ROOT / "data/demo/times.csv", TIME_FIELDS, times)
    print("Wrote fictional example tables to data/demo/dataset.sqlite3.")


if __name__ == "__main__":
    main()
