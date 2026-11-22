"""LangGraph SQLite WAL 持久化 Checkpointer 与单次确认幂等令牌存储。

设计要点：
1. 严格遵循 LangGraph BaseCheckpointSaver[str] 协议，持久化 checkpoints / blobs / writes 三张表，
   服务重启或重建图实例后仍可通过原 thread_id 完整恢复 interrupt() 挂起状态；
2. 启用 SQLite WAL 模式与 busy_timeout，配合线程锁与 BEGIN IMMEDIATE 事务支持并发安全读写；
3. 内置 ConfirmationTokenStore：为每个待确认线程签发单次确认幂等令牌，通过原子状态转换
   （pending -> processing -> consumed/cancelled）确保跨线程/跨进程高并发重复提交 0 重复写入。
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator, Sequence
from pathlib import Path
import random
import sqlite3
from threading import Lock
import time
from typing import Any
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langgraph.checkpoint.base import (
    BaseCheckpointSaver,
    ChannelVersions,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    SerializerProtocol,
    WRITES_IDX_MAP,
    get_checkpoint_id,
    get_checkpoint_metadata,
    writes_sort_key,
)


def _open_sqlite(db_path: Path) -> sqlite3.Connection:
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(
        str(db_path),
        check_same_thread=False,
        isolation_level=None,  # 手动控制事务以支持 BEGIN IMMEDIATE 原子锁
        timeout=10.0,
    )
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=5000")
    return conn


class SQLiteCheckpointSaver(BaseCheckpointSaver[str]):
    """基于标准库 SQLite WAL 的 LangGraph 持久化 Checkpointer。"""

    def __init__(
        self,
        db_path: str | Path,
        *,
        serde: SerializerProtocol | None = None,
    ) -> None:
        super().__init__(serde=serde)
        self.db_path = Path(db_path)
        self._lock = Lock()
        self._conn = _open_sqlite(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS lg_checkpoints (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    parent_checkpoint_id TEXT,
                    type TEXT NOT NULL,
                    checkpoint BLOB NOT NULL,
                    metadata_type TEXT NOT NULL,
                    metadata BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id)
                );

                CREATE TABLE IF NOT EXISTS lg_checkpoint_blobs (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    channel TEXT NOT NULL,
                    version TEXT NOT NULL,
                    type TEXT NOT NULL,
                    blob BLOB NOT NULL,
                    PRIMARY KEY (thread_id, checkpoint_ns, channel, version)
                );

                CREATE TABLE IF NOT EXISTS lg_checkpoint_writes (
                    thread_id TEXT NOT NULL,
                    checkpoint_ns TEXT NOT NULL DEFAULT '',
                    checkpoint_id TEXT NOT NULL,
                    task_id TEXT NOT NULL,
                    idx INTEGER NOT NULL,
                    channel TEXT NOT NULL,
                    type TEXT NOT NULL,
                    value BLOB NOT NULL,
                    task_path TEXT NOT NULL DEFAULT '',
                    PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id, task_id, idx)
                );
                """
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def get_next_version(self, current: str | None, channel: None) -> str:
        if current is None:
            current_v = 0
        elif isinstance(current, int):
            current_v = current
        else:
            current_v = int(str(current).split(".")[0])
        next_v = current_v + 1
        next_h = random.random()
        return f"{next_v:032}.{next_h:016}"

    def _load_blobs_locked(
        self,
        thread_id: str,
        checkpoint_ns: str,
        versions: ChannelVersions,
    ) -> dict[str, Any]:
        if not versions:
            return {}
        result: dict[str, Any] = {}
        cur = self._conn.cursor()
        for channel, version in versions.items():
            row = cur.execute(
                """
                SELECT type, blob FROM lg_checkpoint_blobs
                WHERE thread_id = ? AND checkpoint_ns = ? AND channel = ? AND version = ?
                """,
                (thread_id, checkpoint_ns, channel, str(version)),
            ).fetchone()
            if row is None or row[0] == "empty":
                continue
            result[channel] = self.serde.loads_typed((row[0], row[1]))
        return result

    def _load_writes_locked(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> list[tuple[str, str, Any]]:
        rows = self._conn.execute(
            """
            SELECT task_id, idx, channel, type, value, task_path
            FROM lg_checkpoint_writes
            WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
            """,
            (thread_id, checkpoint_ns, checkpoint_id),
        ).fetchall()
        rows.sort(key=lambda r: writes_sort_key(r[5], r[0], r[1]))
        return [
            (task_id, channel, self.serde.loads_typed((v_type, v_blob)))
            for task_id, _, channel, v_type, v_blob, _ in rows
        ]

    def get_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        thread_id: str = config["configurable"]["thread_id"]
        checkpoint_ns: str = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = get_checkpoint_id(config)

        with self._lock:
            if checkpoint_id:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM lg_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ? AND checkpoint_id = ?
                    """,
                    (thread_id, checkpoint_ns, checkpoint_id),
                ).fetchone()
            else:
                row = self._conn.execute(
                    """
                    SELECT checkpoint_id, parent_checkpoint_id, type, checkpoint, metadata_type, metadata
                    FROM lg_checkpoints
                    WHERE thread_id = ? AND checkpoint_ns = ?
                    ORDER BY checkpoint_id DESC
                    LIMIT 1
                    """,
                    (thread_id, checkpoint_ns),
                ).fetchone()

            if row is None:
                return None

            cp_id, parent_id, cp_type, cp_blob, meta_type, meta_blob = row
            checkpoint_: Checkpoint = self.serde.loads_typed((cp_type, cp_blob))
            channel_values = self._load_blobs_locked(
                thread_id, checkpoint_ns, checkpoint_["channel_versions"]
            )
            pending_writes = self._load_writes_locked(thread_id, checkpoint_ns, cp_id)
            metadata = self.serde.loads_typed((meta_type, meta_blob))

        resolved_config: RunnableConfig = (
            config
            if checkpoint_id
            else {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": cp_id,
                }
            }
        )
        parent_config = (
            {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": parent_id,
                }
            }
            if parent_id
            else None
        )
        return CheckpointTuple(
            config=resolved_config,
            checkpoint={**checkpoint_, "channel_values": channel_values},
            metadata=metadata,
            parent_config=parent_config,
            pending_writes=pending_writes,
        )

    def list(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> Iterator[CheckpointTuple]:
        clauses: list[str] = []
        params: list[Any] = []
        if config:
            clauses.append("thread_id = ?")
            params.append(config["configurable"]["thread_id"])
            if "checkpoint_ns" in config["configurable"]:
                clauses.append("checkpoint_ns = ?")
                params.append(config["configurable"]["checkpoint_ns"])
            if cp_id := get_checkpoint_id(config):
                clauses.append("checkpoint_id = ?")
                params.append(cp_id)
        if before and (before_id := get_checkpoint_id(before)):
            clauses.append("checkpoint_id < ?")
            params.append(before_id)

        where = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"""
            SELECT thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                   type, checkpoint, metadata_type, metadata
            FROM lg_checkpoints
            {where}
            ORDER BY checkpoint_id DESC
        """

        results: list[CheckpointTuple] = []
        with self._lock:
            rows = self._conn.execute(sql, params).fetchall()
            remaining = limit
            for (
                thread_id,
                checkpoint_ns,
                cp_id,
                parent_id,
                cp_type,
                cp_blob,
                meta_type,
                meta_blob,
            ) in rows:
                metadata = self.serde.loads_typed((meta_type, meta_blob))
                if filter and not all(
                    query_value == metadata.get(query_key)
                    for query_key, query_value in filter.items()
                ):
                    continue
                if remaining is not None and remaining <= 0:
                    break
                if remaining is not None:
                    remaining -= 1
                checkpoint_: Checkpoint = self.serde.loads_typed((cp_type, cp_blob))
                channel_values = self._load_blobs_locked(
                    thread_id, checkpoint_ns, checkpoint_["channel_versions"]
                )
                pending_writes = self._load_writes_locked(
                    thread_id, checkpoint_ns, cp_id
                )
                results.append(
                    CheckpointTuple(
                        config={
                            "configurable": {
                                "thread_id": thread_id,
                                "checkpoint_ns": checkpoint_ns,
                                "checkpoint_id": cp_id,
                            }
                        },
                        checkpoint={**checkpoint_, "channel_values": channel_values},
                        metadata=metadata,
                        parent_config=(
                            {
                                "configurable": {
                                    "thread_id": thread_id,
                                    "checkpoint_ns": checkpoint_ns,
                                    "checkpoint_id": parent_id,
                                }
                            }
                            if parent_id
                            else None
                        ),
                        pending_writes=pending_writes,
                    )
                )
        yield from results

    def put(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        c = checkpoint.copy()
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        parent_id = config["configurable"].get("checkpoint_id")
        values: dict[str, Any] = c.pop("channel_values", {})  # type: ignore[misc]

        cp_type, cp_blob = self.serde.dumps_typed(c)
        meta_type, meta_blob = self.serde.dumps_typed(
            get_checkpoint_metadata(config, metadata)
        )

        blob_rows: list[tuple[str, str, str, str, str, bytes]] = []
        for channel, version in new_versions.items():
            if channel in values:
                b_type, b_bytes = self.serde.dumps_typed(values[channel])
            else:
                b_type, b_bytes = "empty", b""
            blob_rows.append(
                (thread_id, checkpoint_ns, channel, str(version), b_type, b_bytes)
            )

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                if blob_rows:
                    self._conn.executemany(
                        """
                        INSERT OR REPLACE INTO lg_checkpoint_blobs
                        (thread_id, checkpoint_ns, channel, version, type, blob)
                        VALUES (?, ?, ?, ?, ?, ?)
                        """,
                        blob_rows,
                    )
                self._conn.execute(
                    """
                    INSERT OR REPLACE INTO lg_checkpoints
                    (thread_id, checkpoint_ns, checkpoint_id, parent_checkpoint_id,
                     type, checkpoint, metadata_type, metadata)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        thread_id,
                        checkpoint_ns,
                        checkpoint["id"],
                        parent_id,
                        cp_type,
                        cp_blob,
                        meta_type,
                        meta_blob,
                    ),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

        return {
            "configurable": {
                "thread_id": thread_id,
                "checkpoint_ns": checkpoint_ns,
                "checkpoint_id": checkpoint["id"],
            }
        }

    def put_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        thread_id = config["configurable"]["thread_id"]
        checkpoint_ns = config["configurable"].get("checkpoint_ns", "")
        checkpoint_id = config["configurable"]["checkpoint_id"]

        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                for idx, (channel, value) in enumerate(writes):
                    write_idx = WRITES_IDX_MAP.get(channel, idx)
                    v_type, v_blob = self.serde.dumps_typed(value)
                    # 与 InMemorySaver 保持一致：非负索引已存在时跳过，负索引（如 __interrupt__/__error__）允许覆写。
                    stmt = (
                        """
                        INSERT OR IGNORE INTO lg_checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """
                        if write_idx >= 0
                        else """
                        INSERT OR REPLACE INTO lg_checkpoint_writes
                        (thread_id, checkpoint_ns, checkpoint_id, task_id, idx, channel, type, value, task_path)
                        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                        """
                    )
                    self._conn.execute(
                        stmt,
                        (
                            thread_id,
                            checkpoint_ns,
                            checkpoint_id,
                            task_id,
                            write_idx,
                            channel,
                            v_type,
                            v_blob,
                            task_path,
                        ),
                    )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def delete_thread(self, thread_id: str) -> None:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "DELETE FROM lg_checkpoints WHERE thread_id = ?", (thread_id,)
                )
                self._conn.execute(
                    "DELETE FROM lg_checkpoint_blobs WHERE thread_id = ?", (thread_id,)
                )
                self._conn.execute(
                    "DELETE FROM lg_checkpoint_writes WHERE thread_id = ?", (thread_id,)
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    async def aget_tuple(self, config: RunnableConfig) -> CheckpointTuple | None:
        return self.get_tuple(config)

    async def alist(
        self,
        config: RunnableConfig | None,
        *,
        filter: dict[str, Any] | None = None,
        before: RunnableConfig | None = None,
        limit: int | None = None,
    ) -> AsyncIterator[CheckpointTuple]:
        for item in self.list(config, filter=filter, before=before, limit=limit):
            yield item

    async def aput(
        self,
        config: RunnableConfig,
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> RunnableConfig:
        return self.put(config, checkpoint, metadata, new_versions)

    async def aput_writes(
        self,
        config: RunnableConfig,
        writes: Sequence[tuple[str, Any]],
        task_id: str,
        task_path: str = "",
    ) -> None:
        self.put_writes(config, writes, task_id, task_path)

    async def adelete_thread(self, thread_id: str) -> None:
        self.delete_thread(thread_id)


class ConfirmationTokenStore:
    """单次确认幂等令牌存储：通过 SQLite BEGIN IMMEDIATE 原子状态机防并发重入。"""

    def __init__(self, db_path: str | Path, ttl_seconds: int = 86400) -> None:
        self.db_path = Path(db_path)
        self.ttl_seconds = max(60, int(ttl_seconds))
        self._lock = Lock()
        self._conn = _open_sqlite(self.db_path)
        self._init_schema()

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute(
                """
                CREATE TABLE IF NOT EXISTS lg_confirm_tokens (
                    thread_id TEXT PRIMARY KEY,
                    user_id INTEGER NOT NULL,
                    token TEXT NOT NULL UNIQUE,
                    status TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    expires_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                )
                """
            )

    def close(self) -> None:
        with self._lock:
            if self._conn is not None:
                self._conn.close()
                self._conn = None

    def issue_or_get(self, thread_id: str, user_id: int) -> str | None:
        """为处于待确认状态的线程签发或复用唯一单次令牌；已消费或处理中返回 None。"""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT user_id, token, status, expires_at FROM lg_confirm_tokens WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                if row is not None:
                    owner_id, token, status, expires_at = row
                    if owner_id != user_id or status != "pending":
                        self._conn.execute("COMMIT")
                        return None
                    if expires_at <= now:
                        # 过期后重新签发新令牌，但仍只对仍在 confirm_gate 的合法线程生效。
                        new_token = uuid4().hex
                        self._conn.execute(
                            """
                            UPDATE lg_confirm_tokens
                            SET token = ?, expires_at = ?, updated_at = ?
                            WHERE thread_id = ?
                            """,
                            (new_token, now + self.ttl_seconds, now, thread_id),
                        )
                        self._conn.execute("COMMIT")
                        return new_token
                    self._conn.execute("COMMIT")
                    return token

                new_token = uuid4().hex
                self._conn.execute(
                    """
                    INSERT INTO lg_confirm_tokens
                    (thread_id, user_id, token, status, created_at, expires_at, updated_at)
                    VALUES (?, ?, ?, 'pending', ?, ?, ?)
                    """,
                    (thread_id, user_id, new_token, now, now + self.ttl_seconds, now),
                )
                self._conn.execute("COMMIT")
                return new_token
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def acquire(
        self, thread_id: str, user_id: int, token: str | None = None
    ) -> tuple[bool, str]:
        """原子抢占确认执行权：pending -> processing。

        返回 (acquired, reason_code)：
        - (True, "ok")：唯一抢占成功，允许继续恢复图执行；
        - (False, "forbidden")：非本人线程；
        - (False, "invalid_token")：令牌不匹配或过期；
        - (False, "conflict")：已被并发抢占或已消费。
        """
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT user_id, token, status, expires_at FROM lg_confirm_tokens WHERE thread_id = ?",
                    (thread_id,),
                ).fetchone()
                if row is None:
                    # 兼容未先调用 get_pending_confirmation 直接确认的旧客户端：当场建行并原子置为 processing。
                    if token is not None:
                        self._conn.execute("ROLLBACK")
                        return False, "invalid_token"
                    self._conn.execute(
                        """
                        INSERT INTO lg_confirm_tokens
                        (thread_id, user_id, token, status, created_at, expires_at, updated_at)
                        VALUES (?, ?, ?, 'processing', ?, ?, ?)
                        """,
                        (thread_id, user_id, uuid4().hex, now, now + self.ttl_seconds, now),
                    )
                    self._conn.execute("COMMIT")
                    return True, "ok"

                owner_id, stored_token, status, expires_at = row
                if owner_id != user_id:
                    self._conn.execute("COMMIT")
                    return False, "forbidden"
                if status != "pending":
                    self._conn.execute("COMMIT")
                    return False, "conflict"
                if token is not None and token != stored_token:
                    self._conn.execute("COMMIT")
                    return False, "invalid_token"
                if expires_at <= now:
                    self._conn.execute("COMMIT")
                    return False, "invalid_token"

                cur = self._conn.execute(
                    """
                    UPDATE lg_confirm_tokens
                    SET status = 'processing', updated_at = ?
                    WHERE thread_id = ? AND user_id = ? AND status = 'pending'
                    """,
                    (now, thread_id, user_id),
                )
                self._conn.execute("COMMIT")
                return (cur.rowcount == 1, "ok" if cur.rowcount == 1 else "conflict")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def finalize(self, thread_id: str, status: str) -> None:
        """更新确认终态：consumed / cancelled / failed；或在可重试失败时恢复为 pending。"""
        now = time.time()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                self._conn.execute(
                    "UPDATE lg_confirm_tokens SET status = ?, updated_at = ? WHERE thread_id = ?",
                    (status, now, thread_id),
                )
                self._conn.execute("COMMIT")
            except Exception:
                self._conn.execute("ROLLBACK")
                raise
