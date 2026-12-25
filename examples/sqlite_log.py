"""Write passing plates to an SQLite database and show the last ones.

python examples/sqlite_log.py log plates.db 0            # camera 0, or a video file, or env:CAMERA_URL
python examples/sqlite_log.py show plates.db
"""
import argparse
import os
import sqlite3
from contextlib import closing
from datetime import datetime

from platefox import PlateRecognizer


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("action", choices=["log", "show"])
    parser.add_argument("database")
    parser.add_argument("source", nargs="?")
    parser.add_argument("--model", default="ua-balanced")
    args = parser.parse_args(argv)
    if args.action == "log" and args.source is None:
        parser.error("log needs a source")
    with closing(sqlite3.connect(args.database)) as db:
        db.execute("CREATE TABLE IF NOT EXISTS plates (seen TEXT, text TEXT, confidence REAL, source TEXT)")
        if args.action == "show":
            for row in db.execute("SELECT seen, text, confidence FROM plates ORDER BY rowid DESC LIMIT 20"):
                print(*row)
            return
        # Only the given name is stored, never the camera address with its password.
        source = os.environ[args.source[4:]] if args.source.startswith("env:") else args.source
        source = int(source) if source.isdecimal() else source
        with PlateRecognizer(model=args.model, device="cpu", intra_op_num_threads=2) as reader:
            for plate in reader.stream(source, fps=5, min_confirmations=2, deduplication_seconds=60):
                with db:
                    db.execute("INSERT INTO plates VALUES (?, ?, ?, ?)",
                               (datetime.now().isoformat(" ", "seconds"), plate.text, round(plate.confidence, 3),
                                args.source))


if __name__ == "__main__":
    main()
