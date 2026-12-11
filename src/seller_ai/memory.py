"""Tenant-scoped, bounded storage of verified procedural lessons."""

import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime, timedelta
from time import perf_counter
from uuid import uuid4

from pydantic import BaseModel

from .config import Settings
from .reflexion import LESSONS, POLICY_QUERIES
from .schemas import Action, Failure, Reflection


class Experience(BaseModel):
    experience_id: str
    task_category: str
    failure_type: Failure
    corrective_lesson: str
    validation_feedback: str
    recovery_action: Action
    queries: list[str]
    policy_version: str
    recovery_outcome: str
    created_at: str
    verified: bool


class ExperienceMemory:
    def __init__(self, settings: Settings, policy_version: str):
        self.settings = settings
        self.version = policy_version
        self.path = settings.home / "experience.sqlite3"
        settings.home.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS lessons (
                seller TEXT NOT NULL, fingerprint TEXT NOT NULL, category TEXT NOT NULL,
                failure TEXT NOT NULL, version TEXT NOT NULL, created TEXT NOT NULL,
                payload TEXT NOT NULL, PRIMARY KEY(seller,fingerprint))""")

    def recall(self, category: str, failure: Failure | None = None) -> list[Experience]:
        cutoff = (datetime.now(UTC) - timedelta(days=self.settings.memory_days)).isoformat()
        with closing(sqlite3.connect(self.path)) as db, db:
            rows = db.execute(
                """SELECT payload FROM lessons WHERE seller=? AND category=? AND version=?
              AND created>=? AND (? IS NULL OR failure=?) ORDER BY created DESC LIMIT ?""",
                (
                    self.settings.seller_id,
                    category,
                    self.version,
                    cutoff,
                    failure,
                    failure,
                    self.settings.max_memory_items,
                ),
            )
            entries = [Experience.model_validate_json(payload) for (payload,) in rows]
        return [
            e
            for e in entries
            if e.verified
            and e.task_category == category
            and e.policy_version == self.version
            and e.corrective_lesson == LESSONS[e.failure_type]
            and all(q in POLICY_QUERIES.values() for q in e.queries)
        ]

    def promote(self, category: str, diagnosis: Reflection, deadline: float) -> Experience:
        # Store only reviewed procedural vocabulary. No request, entity, raw model
        # text, candidate decision or buyer evidence enters persistent memory.
        queries = [q for q in diagnosis.suggested_queries if q in POLICY_QUERIES.values()]
        lesson = Experience(
            experience_id=str(uuid4()),
            task_category=category,
            failure_type=diagnosis.failure_type,
            corrective_lesson=LESSONS[diagnosis.failure_type],
            validation_feedback=f"Evaluator detected {diagnosis.failure_type.value}.",
            recovery_action=diagnosis.next_action,
            queries=queries,
            policy_version=self.version,
            recovery_outcome="Validated on the following attempt",
            created_at=datetime.now(UTC).isoformat(),
            verified=True,
        )
        signature = hashlib.sha256(
            json.dumps([category, lesson.failure_type, queries, self.version]).encode()
        ).hexdigest()
        seller = self.settings.seller_id
        with (
            closing(
                sqlite3.connect(self.path, timeout=max(0, min(1, deadline - perf_counter())))
            ) as db,
            db,
        ):
            db.execute("BEGIN IMMEDIATE")
            old = db.execute(
                "SELECT payload FROM lessons WHERE seller=? AND fingerprint=?", (seller, signature)
            ).fetchone()
            if old:
                lesson.experience_id = Experience.model_validate_json(old[0]).experience_id
            cutoff = (datetime.now(UTC) - timedelta(days=self.settings.memory_days)).isoformat()
            db.execute("DELETE FROM lessons WHERE seller=? AND created<?", (seller, cutoff))
            db.execute(
                "INSERT OR REPLACE INTO lessons VALUES (?,?,?,?,?,?,?)",
                (
                    seller,
                    signature,
                    category,
                    lesson.failure_type,
                    self.version,
                    lesson.created_at,
                    lesson.model_dump_json(),
                ),
            )
            db.execute(
                """DELETE FROM lessons WHERE seller=? AND fingerprint NOT IN
              (SELECT fingerprint FROM lessons WHERE seller=? ORDER BY created DESC LIMIT ?)""",
                (seller, seller, self.settings.max_memory_items),
            )
            if perf_counter() >= deadline:
                raise TimeoutError("Execution time budget exhausted before memory commit")
        return lesson

    def reset(self):
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(
                "DELETE FROM lessons WHERE seller=?", (self.settings.seller_id,)
            ).rowcount
