import argparse
import os
from pathlib import Path

from pydantic import TypeAdapter

from .models import Job
from .provider import Provider
from .store import import_snapshot, initialize


def main():
    parser = argparse.ArgumentParser(description="Replace the active job index with a JSON snapshot")
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("--db", default=os.getenv("COMPASS_DB", "data/compass.sqlite3"))
    args = parser.parse_args()
    jobs = TypeAdapter(list[Job]).validate_json(args.snapshot.read_text())
    initialize(args.db)
    import_snapshot(args.db, jobs, Provider())
    print(f"Indexed {len(jobs)} active listings")


if __name__ == "__main__":
    main()
