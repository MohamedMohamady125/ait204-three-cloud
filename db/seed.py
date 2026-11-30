"""Seed one default dataset row into Supabase.

Usage:
    SUPABASE_URL=... SUPABASE_SERVICE_ROLE_KEY=... python db/seed.py

Idempotent: skips the insert if a dataset named 'default' already exists.
"""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from api import db  # noqa: E402

DEFAULT = {
    "name": "default",
    "slope": 2.5,
    "intercept": -1.0,
    "noise": 2.0,
    "n_points": 500,
    "seed": 42,
}


def main() -> None:
    existing = [d for d in db.list_datasets() if d["name"] == DEFAULT["name"]]
    if existing:
        print(f"dataset 'default' already seeded: {existing[0]['id']}")
        return
    row = db.insert_dataset(**DEFAULT)
    print(f"seeded dataset 'default': {row['id']}")


if __name__ == "__main__":
    main()
