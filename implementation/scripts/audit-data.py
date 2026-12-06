"""Audit each released benchmark without training or changing its files."""

import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from experiment.data import audit_examples, load_examples


def main():
    reports = {}
    for dataset in ("uf-p-2", "uf-p-4", "prism"):
        directory = ROOT / "data/upstream/data" / dataset
        train = load_examples(directory / "train.jsonl", dataset)
        test = load_examples(directory / "test.jsonl", dataset)
        reports[dataset] = audit_examples(train, test)
        print(f"{dataset}: {len(train)} train / {len(test)} test; blockers={reports[dataset]['blockers']}", flush=True)
        del train, test
    destination = ROOT / "data/release-audit.json"
    destination.write_text(json.dumps(reports, indent=2) + "\n")
    print(f"Saved {destination}")


if __name__ == "__main__":
    main()
