import sqlite3
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import UTC, datetime, timedelta

from seller_ai.config import Settings
from seller_ai.memory import ExperienceMemory
from seller_ai.recovery_demo import BUILD_QUESTION, RecoveryDemo
from seller_ai.schemas import Failure, Query


def test_seller_and_policy_isolation_and_reset(settings):
    engine = RecoveryDemo(settings)
    first = engine.query(Query(question=BUILD_QUESTION))
    assert first.recovery.saved_lessons
    tenant = RecoveryDemo(settings.model_copy(update={"seller_id": "other"}))
    assert tenant.memory.recall("dispute") == []
    tenant.query(Query(question=BUILD_QUESTION))
    assert not ExperienceMemory(settings, "different-version").recall("dispute")
    assert not engine.memory.recall("inventory")
    assert not engine.memory.recall("dispute", Failure.CITATION)
    assert engine.memory.reset() == 1 and engine.memory.recall("dispute") == []
    assert len(tenant.memory.recall("dispute")) == 1


def test_expiration_and_minimal_payload(settings):
    engine = RecoveryDemo(settings)
    engine.query(Query(question=BUILD_QUESTION))
    with closing(sqlite3.connect(engine.memory.path)) as db, db:
        (payload,) = db.execute("SELECT payload FROM lessons").fetchone()
        assert all(
            text not in payload
            for text in ["ORD-1001", "35 days", "Unit shuts down", "REJECT_REFUND"]
        )
        db.execute(
            "UPDATE lessons SET created=?", ((datetime.now(UTC) - timedelta(days=31)).isoformat(),)
        )
    assert engine.memory.recall("dispute") == []


def test_concurrent_verified_promotions_deduplicate(settings):
    engine = RecoveryDemo(settings)
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda _: engine.query(Query(question=BUILD_QUESTION)), range(2)))
    assert len(engine.memory.recall("dispute")) == 1


def test_memory_disabled_and_reflexion_disabled(settings):
    engine = RecoveryDemo(settings.model_copy(update={"enable_persistent_memory": False}))
    r = engine.query(Query(question=BUILD_QUESTION))
    assert len(r.recovery.attempts) == 2 and not r.recovery.saved_lessons
    assert not (settings.home / "experience.sqlite3").exists()
    r = engine.query(Query(question=BUILD_QUESTION, reflexion=False))
    assert len(r.recovery.attempts) == 1 and r.recovery.attempts[0].candidate == "REJECT_REFUND"


def test_unavailable_memory_preserves_request_local_recovery(settings):
    (settings.home / "experience.sqlite3").write_bytes(b"invalid sqlite file")
    result = RecoveryDemo(settings).query(Query(question=BUILD_QUESTION))
    assert result.assessment.decision == "REQUEST_EVIDENCE"
    assert result.recovery.memory_status == "unavailable" and not result.recovery.saved_lessons


def test_config_accepts_roadmap_env_names(monkeypatch):
    for k, v in {
        "ENABLE_REFLEXION": "false",
        "MAX_REFLEXION_ATTEMPTS": "1",
        "ENABLE_PERSISTENT_MEMORY": "false",
        "MAX_MEMORY_ITEMS": "4",
        "MAX_TOTAL_MODEL_CALLS": "2",
        "MAX_EXECUTION_TIME": "12",
        "MAX_AGENT_ITERATIONS": "3",
    }.items():
        monkeypatch.setenv(k, v)
    s = Settings(_env_file=None)
    assert not s.enable_reflexion and not s.enable_persistent_memory
    assert (
        s.max_reflexion_attempts,
        s.max_memory_items,
        s.max_total_model_calls,
        s.max_execution_time,
        s.iterations,
    ) == (1, 4, 2, 12, 3)
