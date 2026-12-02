# -*- coding: utf-8 -*-
"""Thread-local reused SQLite connections in SQLiteStore.

Every call used to open a fresh connection (+PRAGMA setup) and never closed it
(`with conn` is a transaction context, not a close) — connections piled up
until GC and every call paid the connect+PRAGMA cost. Now one connection is
reused per thread, transactions still commit via `with conn`, rebuild-time
relaxed PRAGMAs are restored afterwards, and the busy timeout is raised from
the sqlite3 default (5s) to 120s.
"""
import sqlite3
import threading

import pytest

from src.storage.sqlite_store import SQLiteStore


@pytest.fixture
def store(tmp_path):
    return SQLiteStore(db_path=tmp_path / "idx.db")


def test_connection_reused_per_thread(store):
    a = store._get_conn()
    b = store._get_conn()
    assert a is b


def test_connections_differ_across_threads(store):
    conns: list[sqlite3.Connection] = []

    def worker():
        conns.append(store._get_conn())

    threads = [threading.Thread(target=worker) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert len(conns) == 2
    assert conns[0] is not conns[1]
    assert conns[0] is not store._get_conn()


def test_busy_timeout_raised(store):
    conn = store._get_conn()
    busy_ms = conn.execute("PRAGMA busy_timeout").fetchone()[0]
    assert busy_ms == 120000, "connect timeout=120s must install a 120s busy timeout"


def test_rebuild_restores_pragmas(tmp_path):
    store = SQLiteStore(db_path=tmp_path / "idx.db")
    conn = store._get_conn()
    before = conn.execute("PRAGMA synchronous").fetchone()[0]

    store.rebuild([], [])

    after = conn.execute("PRAGMA synchronous").fetchone()[0]
    temp = conn.execute("PRAGMA temp_store").fetchone()[0]
    assert after == before, "synchronous must be restored after rebuild"
    assert temp == 0, "temp_store must be restored to DEFAULT after rebuild"


def test_rebuild_still_persists(tmp_path):
    """Regression: reused connections must still commit writes (with conn)."""
    from pathlib import Path

    store = SQLiteStore(db_path=tmp_path / "idx.db")
    bsl = tmp_path / "cf" / "CommonModules" / "М" / "Ext" / "Module.bsl"
    bsl.parent.mkdir(parents=True)
    bsl.write_text(
        "Функция ПолучитьКод(Код) Экспорт\n"
        "    Возврат Код;\n"
        "КонецФункции\n",
        encoding="utf-8",
    )
    stats = store.rebuild([bsl], [])
    assert stats.symbols >= 1, "write after rebuild must be committed, not rolled back"
