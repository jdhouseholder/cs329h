"""Recount the two matching UF example exports distributed with the PLUS data."""

import csv
import hashlib
from pathlib import Path
import pickletools
import struct
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "data/upstream/data/examples.zip"
EXPECTED_SHA256 = "db4032fce84dd99ead60cb985f356e209c78abfe334b9673e9cbd46987c158d2"


def accuracy_values(member):
    # These pinned files serialize one little-endian float32 per eval_acc entry.
    # Inspect the data literals without executing pickle instructions.
    values = []
    in_accuracy = False
    for opcode, argument, _ in pickletools.genops(member):
        if argument == "eval_acc":
            in_accuracy = True
        elif argument == "eval_rew":
            break
        elif in_accuracy and opcode.name == "SHORT_BINBYTES" and len(argument) == 4:
            values.append(struct.unpack("<f", argument)[0])
    if len(values) != 2000 or set(values) != {0.0, 1.0}:
        raise ValueError("Unexpected eval_acc encoding in the released UF example")
    return values


if __name__ == "__main__":
    if hashlib.sha256(ARCHIVE.read_bytes()).hexdigest() != EXPECTED_SHA256:
        raise ValueError("PLUS example archive differs from the recorded download")
    with (ROOT / "plots/paper-results/final-accuracy.csv").open() as handle:
        gepa = {row["dataset"]: row for row in csv.DictReader(handle)}
    with ZipFile(ARCHIVE) as archive:
        for dataset, prefix in (("uf-p-2", "ufp2"), ("uf-p-4", "ufp4")):
            name = f"iclr_results/{prefix}_summary=q3b_reward=q0.5b.pkl"
            values = accuracy_values(archive.read(name))
            accuracy = 100 * sum(values) / len(values)
            difference = float(gepa[dataset]["gepa_accuracy_percent"]) - accuracy
            print(f"{name}  {int(sum(values))}/{len(values)}  {accuracy:.2f}%  "
                  f"GEPA minus released example {difference:+.2f} pp")
