from __future__ import annotations

import json
import sqlite3
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

from processmap_agent.domain.errors import StorageError

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS tasks (
  id TEXT PRIMARY KEY,
  created_at INTEGER NOT NULL,
  process_text TEXT NOT NULL,
  roles_json TEXT NOT NULL,
  meta_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS runs (
  id TEXT PRIMARY KEY,
  task_id TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  version TEXT NOT NULL,
  status TEXT NOT NULL,
  FOREIGN KEY(task_id) REFERENCES tasks(id)
);

CREATE TABLE IF NOT EXISTS artifacts (
  id TEXT PRIMARY KEY,
  run_id TEXT NOT NULL,
  kind TEXT NOT NULL,
  content_json TEXT NOT NULL,
  created_at INTEGER NOT NULL,
  FOREIGN KEY(run_id) REFERENCES runs(id)
);

CREATE TABLE IF NOT EXISTS chat_sessions (
  chat_id TEXT PRIMARY KEY,
  task_id TEXT,
  state_json TEXT NOT NULL,
  updated_at INTEGER NOT NULL
);
"""


@dataclass(frozen=True)
class TaskRow:
    id: str
    created_at: int
    process_text: str
    roles: list[str]
    meta: dict[str, Any]


@dataclass(frozen=True)
class RunRow:
    id: str
    task_id: str
    created_at: int
    version: str
    status: str


@dataclass(frozen=True)
class ChatSessionRow:
    chat_id: str
    task_id: str | None
    state: dict[str, Any]
    updated_at: int


class SQLiteStorage:
    def __init__(self, path: str) -> None:
        self.path = path
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        con = sqlite3.connect(self.path)
        con.row_factory = sqlite3.Row
        return con

    def _init_db(self) -> None:
        try:
            with self._connect() as con:
                con.executescript(SCHEMA_SQL)
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e

    def create_task(
        self, process_text: str, roles: list[str], meta: dict[str, Any] | None = None
    ) -> TaskRow:
        tid = f"tsk_{uuid.uuid4().hex}"
        created_at = int(time.time())
        meta_json = json.dumps(meta or {}, ensure_ascii=False)
        roles_json = json.dumps(roles, ensure_ascii=False)
        try:
            with self._connect() as con:
                con.execute(
                    "INSERT INTO tasks(id, created_at, process_text, roles_json, meta_json) VALUES (?,?,?,?,?)",
                    (tid, created_at, process_text, roles_json, meta_json),
                )
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e
        return TaskRow(
            id=tid, created_at=created_at, process_text=process_text, roles=roles, meta=meta or {}
        )

    def create_run(self, task_id: str, version: str = "v1", status: str = "ok") -> RunRow:
        rid = f"run_{uuid.uuid4().hex}"
        created_at = int(time.time())
        try:
            with self._connect() as con:
                con.execute(
                    "INSERT INTO runs(id, task_id, created_at, version, status) VALUES (?,?,?,?,?)",
                    (rid, task_id, created_at, version, status),
                )
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e
        return RunRow(
            id=rid, task_id=task_id, created_at=created_at, version=version, status=status
        )

    def add_artifact(self, run_id: str, kind: str, content: dict[str, Any]) -> str:
        aid = f"art_{uuid.uuid4().hex}"
        created_at = int(time.time())
        try:
            with self._connect() as con:
                con.execute(
                    "INSERT INTO artifacts(id, run_id, kind, content_json, created_at) VALUES (?,?,?,?,?)",
                    (aid, run_id, kind, json.dumps(content, ensure_ascii=False), created_at),
                )
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e
        return aid

    def get_latest_run_artifact(self, run_id: str, kind: str) -> dict[str, Any] | None:
        try:
            with self._connect() as con:
                row = con.execute(
                    """
                    SELECT content_json
                    FROM artifacts
                    WHERE run_id=? AND kind=?
                    ORDER BY created_at DESC
                    LIMIT 1
                    """,
                    (run_id, kind),
                ).fetchone()
                if not row:
                    return None
                return cast(dict[str, Any], json.loads(row["content_json"]))
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e

    def get_latest_task_bundle(self, task_id: str) -> dict[str, Any] | None:
        try:
            with self._connect() as con:
                t = con.execute("SELECT * FROM tasks WHERE id=?", (task_id,)).fetchone()
                if not t:
                    return None
                r = con.execute(
                    "SELECT * FROM runs WHERE task_id=? ORDER BY created_at DESC LIMIT 1",
                    (task_id,),
                ).fetchone()
                run_id = r["id"] if r else None
                artifacts = []
                if run_id:
                    for a in con.execute(
                        "SELECT * FROM artifacts WHERE run_id=? ORDER BY created_at ASC", (run_id,)
                    ).fetchall():
                        artifacts.append(
                            {
                                "id": a["id"],
                                "kind": a["kind"],
                                "content": json.loads(a["content_json"]),
                                "created_at": a["created_at"],
                            }
                        )
                return {
                    "task": {
                        "id": t["id"],
                        "created_at": t["created_at"],
                        "process_text": t["process_text"],
                        "roles": json.loads(t["roles_json"]),
                        "meta": json.loads(t["meta_json"]),
                    },
                    "run": dict(r) if r else None,
                    "artifacts": artifacts,
                }
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e

    def upsert_chat_session(
        self, chat_id: str, state: dict[str, Any], task_id: str | None = None
    ) -> None:
        updated_at = int(time.time())
        try:
            with self._connect() as con:
                con.execute(
                    """
                    INSERT INTO chat_sessions(chat_id, task_id, state_json, updated_at)
                    VALUES (?,?,?,?)
                    ON CONFLICT(chat_id) DO UPDATE SET
                      task_id=excluded.task_id,
                      state_json=excluded.state_json,
                      updated_at=excluded.updated_at
                    """,
                    (chat_id, task_id, json.dumps(state, ensure_ascii=False), updated_at),
                )
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e

    def get_chat_session(self, chat_id: str) -> ChatSessionRow | None:
        try:
            with self._connect() as con:
                row = con.execute(
                    "SELECT * FROM chat_sessions WHERE chat_id=?", (chat_id,)
                ).fetchone()
                if not row:
                    return None
                return ChatSessionRow(
                    chat_id=str(row["chat_id"]),
                    task_id=(None if row["task_id"] is None else str(row["task_id"])),
                    state=json.loads(row["state_json"]),
                    updated_at=int(row["updated_at"]),
                )
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e

    def delete_chat_session(self, chat_id: str) -> None:
        try:
            with self._connect() as con:
                con.execute("DELETE FROM chat_sessions WHERE chat_id=?", (chat_id,))
        except sqlite3.Error as e:
            raise StorageError(str(e)) from e
