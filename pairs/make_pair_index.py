"""Map the official HumorDB test rows to the authors' original/edited pairs."""
from pathlib import Path
import csv
import hashlib
import json
import math

import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
SOURCES = HERE / 'sources'
EXPECTED_SHA256 = 'a82e452a560a0fdd7983baeb6e06b07a0028df8388d65f78862fa2ce9e47d45e'


def write_rows(path, records):
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)


def main():
    parquet = SOURCES / 'test.parquet'
    with parquet.open('rb') as f:
        assert hashlib.file_digest(f, 'sha256').hexdigest() == EXPECTED_SHA256
    with (SOURCES / 'range_ratings_mean.txt').open() as f:
        ratings = {name: float(value) for name, value in csv.reader(f)}
    manifest = json.loads((SOURCES / 'test_data.json').read_text())
    labels = {Path(row['image']).name: int(Path(row['image']).parent.name == 'Funny')
              for row in manifest}
    rows = []
    columns = ['image.path', 'range_ratings_mean', 'binary_rating']
    for row in pq.ParquetFile(parquet).read(columns=columns).to_pylist():
        name = Path(row['image']['path']).name
        score = row['range_ratings_mean']
        binary = row['binary_rating']
        assert math.isclose(score, ratings[name], abs_tol=1e-9, rel_tol=0)
        assert binary == labels[name]
        rows.append(dict(index=len(rows), filename=name, human_rating=score, binary_rating=binary))
    by_name = {r['filename']: r for r in rows}
    assert len(rows) == len(by_name) == len(labels) == 706 and set(by_name) == set(labels)
    pairs = []
    with (SOURCES / 'mod2org.csv').open() as f:
        for edited, original in csv.reader(f):
            if edited not in by_name or original not in by_name:
                continue
            o, e = by_name[original], by_name[edited]
            pairs.append(dict(original_index=o['index'], edited_index=e['index'],
                              original_filename=original, edited_filename=edited,
                              original_human=o['human_rating'], edited_human=e['human_rating'],
                              original_binary=o['binary_rating'], edited_binary=e['binary_rating'],
                              opposite_binary=int(o['binary_rating'] != e['binary_rating']),
                              human_delta=o['human_rating']-e['human_rating']))
    unique_members = {row[key] for row in pairs for key in ['original_index', 'edited_index']}
    assert len(unique_members) == 2 * len(pairs) == 602
    assert sum(row['opposite_binary'] for row in pairs) == 300
    write_rows(HERE / 'test_rows.csv', rows)
    write_rows(HERE / 'test_pairs.csv', pairs)
    print(f'Verified {len(rows)} test rows, {len(pairs)} disjoint published pairs.')


if __name__ == '__main__':
    main()
