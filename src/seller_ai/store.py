import json
import sqlite3
from contextlib import closing
from pathlib import Path

from .config import DATA


class Store:
    def __init__(self, home: Path):
        home.mkdir(parents=True, exist_ok=True)
        self.path = (home / "seller.sqlite3").resolve()
        seed = json.loads((DATA / "seed.json").read_text(encoding="utf-8"))
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute(
                "CREATE TABLE IF NOT EXISTS records(kind TEXT, id TEXT, body TEXT NOT NULL, PRIMARY KEY(kind,id))"
            )
            for kind, records in seed.items():
                if kind not in ("orders", "products"):
                    continue
                for item in records:
                    db.execute(
                        "INSERT OR IGNORE INTO records VALUES (?,?,?)",
                        (kind, item.get("id") or item["sku"], json.dumps(item)),
                    )

    def read(self, kind: str, key: str) -> dict:
        with closing(sqlite3.connect(self.path.as_uri() + "?mode=ro", uri=True)) as db:
            row = db.execute(
                "SELECT body FROM records WHERE kind=? AND id=?", (kind, key)
            ).fetchone()
        if row is None:
            raise LookupError("Record unavailable")
        return json.loads(row[0])
