"""Read a local dataset snapshot without importing any ML libraries."""
import csv
import gzip
import json
from pathlib import Path


class Dataset:
    def __init__(self, directory):
        self.root = Path(directory)
        with (self.root / "data/predictions/cells.csv").open(encoding="utf8", newline="") as f:
            self.cells = list(csv.DictReader(f))

    def select(self, **keys):
        return [c for c in self.cells if all(c[k] == str(v) for k, v in keys.items())]

    def load(self, **keys):
        cells = self.select(**keys)
        if len(cells) != 1:
            raise ValueError(f"Expected one cell, found {len(cells)} for {keys}")
        with gzip.open(self.root / cells[0]["file"], "rt", encoding="utf8") as f:
            return [json.loads(line) for line in f]
