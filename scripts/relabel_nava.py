"""Rebuild NAVA labels from numeric filenames without re-extracting audio."""

import argparse
import json
from pathlib import Path

from mlp_ecoc.features import infer_label_from_path
from mlp_ecoc.utils import load_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    cache = load_json(args.source)
    if cache["metadata"]["dataset"] != "nava":
        raise ValueError("Expected a NAVA feature cache")
    changed = 0
    for record in cache["records"]:
        filename = record["path"].replace("\\", "/").split("/")[-1]
        meta = infer_label_from_path(filename)
        if "artist_id" not in meta:
            raise ValueError(f"Expected a numeric NAVA filename: {filename}")
        changed += int(record["label"]) != meta["label"]
        record.update(meta)
    with args.destination.open("x", encoding="utf-8") as out:
        json.dump(cache, out, ensure_ascii=False, indent=2)
    print(f"Changed {changed} of {len(cache['records'])} labels")


if __name__ == "__main__":
    main()
