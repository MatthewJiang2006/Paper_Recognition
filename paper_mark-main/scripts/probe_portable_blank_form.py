"""Compare scans against an independently inspected blank copy of the same answer form."""

import argparse
from collections import Counter
from pathlib import Path

from PIL import Image

from grading_common import read_json
from portable_form import inspect_blank, raster
from run_portable_grading import dump


def evaluate_manifest(manifest, directory):
    result = {}
    for question, case in manifest.items():
        reference = raster(directory / case['reference'])
        cards = case['cards']
        result[question] = {}
        for sid, details in cards.items():
            try:
                assessment = inspect_blank(reference, raster(directory / details['image']))
            except (OSError, Image.DecompressionBombError):
                assessment = {'status': 'image_unavailable'}
            result[question][sid] = assessment | {'visual_annotation': details['visual_annotation']}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--out', type=Path, required=True)
    args = parser.parse_args()
    records = evaluate_manifest(read_json(args.manifest), args.manifest.resolve().parent)
    per_question = {q: Counter(f"{row['visual_annotation']}:{row['status']}" for row in rows.values())
                    for q, rows in records.items()}
    counts = Counter()
    for question_counts in per_question.values():
        counts.update(question_counts)
    dump(args.out / 'blank_form_results.json', records)
    dump(args.out / 'blank_form_summary.json', {'questions': per_question, 'combined': counts})
    print(dict(counts))


if __name__ == '__main__':
    main()
