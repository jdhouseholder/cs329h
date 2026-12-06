"""Record downloaded file hashes and JSON schemas without modifying the data."""

import hashlib
import json
from pathlib import Path


def inventory(root: Path) -> list[dict]:
    entries = []
    for path in sorted(root.rglob("*")):
        if not path.is_file():
            continue
        with path.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        entry = {"path": path.relative_to(root).as_posix(), "bytes": path.stat().st_size, "sha256": digest}
        if path.suffix.lower() in {".json", ".jsonl"}:
            try:
                with path.open() as handle:
                    if path.suffix.lower() == ".jsonl":
                        rows = [json.loads(line) for line in handle if line.strip()]
                    else:
                        rows = json.load(handle)
                if isinstance(rows, list):
                    entry["rows"] = len(rows)
                    entry["first_row_fields"] = sorted(rows[0]) if rows and isinstance(rows[0], dict) else []
                elif isinstance(rows, dict):
                    entry["top_level_keys"] = sorted(rows)
            except (ValueError, UnicodeError) as error:
                entry["inspection_error"] = str(error)
        entries.append(entry)
    return entries


if __name__ == "__main__":
    data_dir = Path(__file__).resolve().parents[1] / "data"
    entries = inventory(data_dir / "upstream")
    if not entries:
        raise SystemExit("No files found in data/upstream; run scripts/download-data.sh first.")
    destination = data_dir / "manifest.json"
    destination.write_text(json.dumps(entries, indent=2) + "\n")
    for entry in entries:
        print(f"{entry['path']} ({entry['bytes']:,} bytes)")
        if "first_row_fields" in entry:
            print(f"  {entry['rows']:,} rows; fields: {', '.join(entry['first_row_fields'])}")
    print(f"Wrote {destination}")
