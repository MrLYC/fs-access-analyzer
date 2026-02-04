#!/usr/bin/env python3
"""Filesystem access analyzer (single-file, stdlib only).

Goals:
- Scan a directory tree (no symlink following; symlink treated as empty file)
- Store an inventory into SQLite (adjacency list via parent_id)
- Maintain aggregated metrics on directories by aggregating children
- Recommend cleanup candidates (both access time and modify time must be stale)
- Generate a safe delete script (prefer trash command; otherwise rm) with guards
- Support sampling / incremental refresh for stale dirs (one-level) and stale files

Python: 3.11+
"""

from __future__ import annotations

import argparse
import fnmatch
import json
import os
import random
import sqlite3
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator


EPOCH_0 = 0.0


def now_ts() -> float:
    return time.time()


def norm_abs_path(p: str) -> str:
    return os.path.abspath(os.path.expanduser(p))


def is_under_root(path: str, root: str) -> bool:
    # Use realpath to mitigate symlink tricks.
    rp = os.path.realpath(path)
    rr = os.path.realpath(root)
    if rp == rr:
        return True
    rr = rr.rstrip(os.sep) + os.sep
    return rp.startswith(rr)


def load_excludes(exclude_globs: list[str], exclude_file: str | None) -> list[str]:
    globs = list(exclude_globs)
    if exclude_file:
        with open(exclude_file, "r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if not s or s.startswith("#"):
                    continue
                globs.append(s)
    return globs


def is_excluded(path: str, root: str, exclude_globs: list[str]) -> bool:
    if not exclude_globs:
        return False
    rel = os.path.relpath(path, root)
    rel = rel.replace("\\", "/")
    for g in exclude_globs:
        if fnmatch.fnmatch(rel, g) or fnmatch.fnmatch(os.path.basename(path), g):
            return True
    return False


def connect(db_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    with conn:
        conn.execute("PRAGMA foreign_keys = ON")
        conn.execute("PRAGMA journal_mode = WAL")
        conn.execute("PRAGMA synchronous = NORMAL")
        conn.execute("PRAGMA temp_store = MEMORY")
        conn.execute("PRAGMA mmap_size = 268435456")
    return conn


DDL = """
CREATE TABLE IF NOT EXISTS meta (
  k TEXT PRIMARY KEY,
  v TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS nodes (
  id INTEGER PRIMARY KEY,
  parent_id INTEGER REFERENCES nodes(id) ON DELETE CASCADE,
  path TEXT NOT NULL UNIQUE,
  name TEXT NOT NULL,
  type TEXT NOT NULL CHECK(type IN ('file','dir','symlink','other')),

  -- Total values: for files it's self; for directories it's sum over descendants
  size_apparent INTEGER NOT NULL,
  size_disk INTEGER NOT NULL,
  nodes_total INTEGER NOT NULL,

  -- Times: for files it's self; for directories it's aggregation over descendants
  min_atime REAL,
  max_atime REAL,
  min_mtime REAL,
  max_mtime REAL,
  min_ctime REAL,
  max_ctime REAL,

  -- Scan times: file has single scan time; dir aggregates children scan times
  min_scanned_at REAL,
  max_scanned_at REAL,

  direct_children INTEGER NOT NULL,

  -- Debug / observability
  scan_error TEXT
);

CREATE INDEX IF NOT EXISTS idx_nodes_parent ON nodes(parent_id);
CREATE INDEX IF NOT EXISTS idx_nodes_type ON nodes(type);
CREATE INDEX IF NOT EXISTS idx_nodes_path ON nodes(path);
CREATE INDEX IF NOT EXISTS idx_nodes_scanned ON nodes(type, max_scanned_at);
CREATE INDEX IF NOT EXISTS idx_nodes_size_disk ON nodes(size_disk);
"""


def init_db(conn: sqlite3.Connection, *, rebuild: bool) -> None:
    with conn:
        if rebuild:
            conn.execute("DROP TABLE IF EXISTS nodes")
            conn.execute("DROP TABLE IF EXISTS meta")
        conn.executescript(DDL)


@dataclass(slots=True)
class NodeStats:
    node_type: str
    size_apparent: int
    size_disk: int
    nodes_total: int
    min_atime: float | None
    max_atime: float | None
    min_mtime: float | None
    max_mtime: float | None
    min_ctime: float | None
    max_ctime: float | None
    min_scanned_at: float | None
    max_scanned_at: float | None
    direct_children: int


def _stat_times(st: os.stat_result) -> tuple[float, float, float]:
    return float(st.st_atime), float(st.st_mtime), float(st.st_ctime)


def _disk_size(st: os.stat_result) -> int:
    blocks = getattr(st, "st_blocks", None)
    if blocks is None:
        return int(st.st_size)
    return int(blocks) * 512


def upsert_node(
    conn: sqlite3.Connection,
    *,
    parent_id: int | None,
    path: str,
    name: str,
    node_type: str,
    size_apparent: int,
    size_disk: int,
    nodes_total: int,
    min_atime: float | None,
    max_atime: float | None,
    min_mtime: float | None,
    max_mtime: float | None,
    min_ctime: float | None,
    max_ctime: float | None,
    min_scanned_at: float | None,
    max_scanned_at: float | None,
    direct_children: int,
    scan_error: str | None,
) -> int:
    row = conn.execute(
        """
        INSERT INTO nodes(
          parent_id, path, name, type,
          size_apparent, size_disk, nodes_total,
          min_atime, max_atime, min_mtime, max_mtime, min_ctime, max_ctime,
          min_scanned_at, max_scanned_at,
          direct_children, scan_error
        ) VALUES (
          :parent_id, :path, :name, :type,
          :size_apparent, :size_disk, :nodes_total,
          :min_atime, :max_atime, :min_mtime, :max_mtime, :min_ctime, :max_ctime,
          :min_scanned_at, :max_scanned_at,
          :direct_children, :scan_error
        )
        ON CONFLICT(path) DO UPDATE SET
          parent_id=excluded.parent_id,
          name=excluded.name,
          type=excluded.type,
          size_apparent=excluded.size_apparent,
          size_disk=excluded.size_disk,
          nodes_total=excluded.nodes_total,
          min_atime=excluded.min_atime,
          max_atime=excluded.max_atime,
          min_mtime=excluded.min_mtime,
          max_mtime=excluded.max_mtime,
          min_ctime=excluded.min_ctime,
          max_ctime=excluded.max_ctime,
          min_scanned_at=excluded.min_scanned_at,
          max_scanned_at=excluded.max_scanned_at,
          direct_children=excluded.direct_children,
          scan_error=excluded.scan_error
        RETURNING id
        """,
        {
            "parent_id": parent_id,
            "path": path,
            "name": name,
            "type": node_type,
            "size_apparent": int(size_apparent),
            "size_disk": int(size_disk),
            "nodes_total": int(nodes_total),
            "min_atime": min_atime,
            "max_atime": max_atime,
            "min_mtime": min_mtime,
            "max_mtime": max_mtime,
            "min_ctime": min_ctime,
            "max_ctime": max_ctime,
            "min_scanned_at": min_scanned_at,
            "max_scanned_at": max_scanned_at,
            "direct_children": int(direct_children),
            "scan_error": scan_error,
        },
    ).fetchone()
    assert row is not None
    return int(row[0])


def recompute_dir_aggregate(conn: sqlite3.Connection, dir_id: int) -> NodeStats:
    # Aggregate from immediate children; child rows already contain total values.
    kids = list(
        conn.execute(
            """
            SELECT
              COUNT(*) AS n,
              COALESCE(SUM(size_apparent), 0) AS size_apparent,
              COALESCE(SUM(size_disk), 0) AS size_disk,
              COALESCE(SUM(nodes_total), 0) AS nodes_total,

              MIN(min_atime) AS min_atime,
              MAX(max_atime) AS max_atime,
              MIN(min_mtime) AS min_mtime,
              MAX(max_mtime) AS max_mtime,
              MIN(min_ctime) AS min_ctime,
              MAX(max_ctime) AS max_ctime,

              MIN(min_scanned_at) AS min_scanned_at,
              MAX(max_scanned_at) AS max_scanned_at
            FROM nodes
            WHERE parent_id = ?
            """,
            (dir_id,),
        )
    )[0]
    n = int(kids["n"])
    min_scanned_at = kids["min_scanned_at"]
    max_scanned_at = kids["max_scanned_at"]
    # If a directory has no children (or all children have NULL scan times),
    # treat it as scanned "now" to avoid repeatedly selecting it as stale.
    # For non-empty directories, scan times reflect children aggregation.
    if min_scanned_at is None or max_scanned_at is None:
        if n == 0:
            t = now_ts()
            min_scanned_at = t
            max_scanned_at = t
    return NodeStats(
        node_type="dir",
        size_apparent=int(kids["size_apparent"]),
        size_disk=int(kids["size_disk"]),
        nodes_total=1 + int(kids["nodes_total"]),
        min_atime=kids["min_atime"],
        max_atime=kids["max_atime"],
        min_mtime=kids["min_mtime"],
        max_mtime=kids["max_mtime"],
        min_ctime=kids["min_ctime"],
        max_ctime=kids["max_ctime"],
        min_scanned_at=min_scanned_at,
        max_scanned_at=max_scanned_at,
        direct_children=n,
    )


def update_dir_row(conn: sqlite3.Connection, dir_id: int, stats: NodeStats) -> None:
    conn.execute(
        """
        UPDATE nodes SET
          size_apparent=?, size_disk=?, nodes_total=?,
          min_atime=?, max_atime=?, min_mtime=?, max_mtime=?, min_ctime=?, max_ctime=?,
          min_scanned_at=?, max_scanned_at=?,
          direct_children=?,
          scan_error=NULL
        WHERE id=?
        """,
        (
            stats.size_apparent,
            stats.size_disk,
            stats.nodes_total,
            stats.min_atime,
            stats.max_atime,
            stats.min_mtime,
            stats.max_mtime,
            stats.min_ctime,
            stats.max_ctime,
            stats.min_scanned_at,
            stats.max_scanned_at,
            stats.direct_children,
            dir_id,
        ),
    )


def recompute_upwards(conn: sqlite3.Connection, start_dir_id: int) -> None:
    cur = start_dir_id
    while True:
        stats = recompute_dir_aggregate(conn, cur)
        update_dir_row(conn, cur, stats)
        row = conn.execute("SELECT parent_id FROM nodes WHERE id=?", (cur,)).fetchone()
        if row is None:
            return
        parent_id = row[0]
        if parent_id is None:
            return
        cur = int(parent_id)


def scan_rebuild(
    conn: sqlite3.Connection,
    *,
    root: str,
    exclude_globs: list[str],
    one_file_system: bool,
) -> int:
    root = norm_abs_path(root)
    t0 = now_ts()

    try:
        rst = os.lstat(root)
    except OSError as e:
        raise SystemExit(f"Cannot stat root: {root}: {e}")
    if not os.path.isdir(root):
        raise SystemExit(f"Root must be a directory: {root}")

    root_dev = rst.st_dev

    with conn:
        init_db(conn, rebuild=True)
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('root_path',?)", (root,))
        conn.execute("INSERT OR REPLACE INTO meta(k,v) VALUES('scanned_at',?)", (str(t0),))

        # Insert root directory first.
        root_id = upsert_node(
            conn,
            parent_id=None,
            path=root,
            name=os.path.basename(root.rstrip(os.sep)) or root,
            node_type="dir",
            size_apparent=0,
            size_disk=0,
            nodes_total=1,
            min_atime=None,
            max_atime=None,
            min_mtime=None,
            max_mtime=None,
            min_ctime=None,
            max_ctime=None,
            min_scanned_at=None,
            max_scanned_at=None,
            direct_children=0,
            scan_error=None,
        )

        stack: list[tuple[str, int]] = [(root, root_id)]
        dirs_postorder: list[int] = [root_id]
        scanned_nodes = 0

        while stack:
            dir_path, dir_id = stack.pop()
            if is_excluded(dir_path, root, exclude_globs) and dir_path != root:
                continue
            try:
                it = os.scandir(dir_path)
            except OSError as e:
                conn.execute(
                    "UPDATE nodes SET scan_error=? WHERE id=?",
                    (f"scandir failed: {e}", dir_id),
                )
                continue
            with it:
                for ent in it:
                    child_path = os.path.join(dir_path, ent.name)
                    if is_excluded(child_path, root, exclude_globs):
                        continue
                    try:
                        if ent.is_symlink():
                            st = ent.stat(follow_symlinks=False)
                            at, mt, ct = _stat_times(st)
                            scanned_at = now_ts()
                            child_id = upsert_node(
                                conn,
                                parent_id=dir_id,
                                path=child_path,
                                name=ent.name,
                                node_type="symlink",
                                size_apparent=0,
                                size_disk=0,
                                nodes_total=1,
                                min_atime=at,
                                max_atime=at,
                                min_mtime=mt,
                                max_mtime=mt,
                                min_ctime=ct,
                                max_ctime=ct,
                                min_scanned_at=scanned_at,
                                max_scanned_at=scanned_at,
                                direct_children=0,
                                scan_error=None,
                            )
                        elif ent.is_dir(follow_symlinks=False):
                            st = ent.stat(follow_symlinks=False)
                            if one_file_system and st.st_dev != root_dev:
                                continue
                            child_id = upsert_node(
                                conn,
                                parent_id=dir_id,
                                path=child_path,
                                name=ent.name,
                                node_type="dir",
                                size_apparent=0,
                                size_disk=0,
                                nodes_total=1,
                                min_atime=None,
                                max_atime=None,
                                min_mtime=None,
                                max_mtime=None,
                                min_ctime=None,
                                max_ctime=None,
                                min_scanned_at=None,
                                max_scanned_at=None,
                                direct_children=0,
                                scan_error=None,
                            )
                            stack.append((child_path, child_id))
                            dirs_postorder.append(child_id)
                        else:
                            st = ent.stat(follow_symlinks=False)
                            at, mt, ct = _stat_times(st)
                            scanned_at = now_ts()
                            child_id = upsert_node(
                                conn,
                                parent_id=dir_id,
                                path=child_path,
                                name=ent.name,
                                node_type="file" if ent.is_file(follow_symlinks=False) else "other",
                                size_apparent=int(st.st_size),
                                size_disk=_disk_size(st),
                                nodes_total=1,
                                min_atime=at,
                                max_atime=at,
                                min_mtime=mt,
                                max_mtime=mt,
                                min_ctime=ct,
                                max_ctime=ct,
                                min_scanned_at=scanned_at,
                                max_scanned_at=scanned_at,
                                direct_children=0,
                                scan_error=None,
                            )
                    except OSError as e:
                        # Best-effort: keep a placeholder node.
                        child_id = upsert_node(
                            conn,
                            parent_id=dir_id,
                            path=child_path,
                            name=ent.name,
                            node_type="other",
                            size_apparent=0,
                            size_disk=0,
                            nodes_total=1,
                            min_atime=None,
                            max_atime=None,
                            min_mtime=None,
                            max_mtime=None,
                            min_ctime=None,
                            max_ctime=None,
                            min_scanned_at=None,
                            max_scanned_at=None,
                            direct_children=0,
                            scan_error=f"stat failed: {e}",
                        )
                    scanned_nodes += 1

        # Postorder recompute aggregates for all directories.
        for did in reversed(dirs_postorder):
            stats = recompute_dir_aggregate(conn, did)
            update_dir_row(conn, did, stats)

    return scanned_nodes


def pick_stale(
    conn: sqlite3.Connection,
    *,
    node_type: str,
    cutoff_ts: float,
    ratio: float,
    limit: int | None,
) -> list[sqlite3.Row]:
    rows = list(
        conn.execute(
            """
            SELECT id, path, parent_id
            FROM nodes
            WHERE type = ?
              AND COALESCE(max_scanned_at, 0) < ?
            """,
            (node_type, cutoff_ts),
        )
    )
    if not rows:
        return []
    if limit is None:
        k = int(len(rows) * ratio)
        k = max(1, k) if ratio > 0 else 0
    else:
        k = min(limit, len(rows))
    if k <= 0:
        return []
    random.shuffle(rows)
    return rows[:k]


def refresh_dir_one_level(
    conn: sqlite3.Connection,
    *,
    dir_id: int,
    dir_path: str,
    root: str,
    exclude_globs: list[str],
    one_file_system: bool,
    root_dev: int,
) -> None:
    # Snapshot existing children by path.
    existing = {
        r["path"]: int(r["id"])
        for r in conn.execute(
            "SELECT id, path FROM nodes WHERE parent_id=?",
            (dir_id,),
        )
    }
    present: set[str] = set()

    try:
        it = os.scandir(dir_path)
    except OSError as e:
        conn.execute(
            "UPDATE nodes SET scan_error=? WHERE id=?",
            (f"scandir failed: {e}", dir_id),
        )
        return

    with it:
        for ent in it:
            child_path = os.path.join(dir_path, ent.name)
            if not is_under_root(child_path, root):
                continue
            if is_excluded(child_path, root, exclude_globs):
                continue
            present.add(child_path)
            try:
                if ent.is_symlink():
                    st = ent.stat(follow_symlinks=False)
                    at, mt, ct = _stat_times(st)
                    scanned_at = now_ts()
                    upsert_node(
                        conn,
                        parent_id=dir_id,
                        path=child_path,
                        name=ent.name,
                        node_type="symlink",
                        size_apparent=0,
                        size_disk=0,
                        nodes_total=1,
                        min_atime=at,
                        max_atime=at,
                        min_mtime=mt,
                        max_mtime=mt,
                        min_ctime=ct,
                        max_ctime=ct,
                        min_scanned_at=scanned_at,
                        max_scanned_at=scanned_at,
                        direct_children=0,
                        scan_error=None,
                    )
                elif ent.is_dir(follow_symlinks=False):
                    st = ent.stat(follow_symlinks=False)
                    if one_file_system and st.st_dev != root_dev:
                        continue
                    upsert_node(
                        conn,
                        parent_id=dir_id,
                        path=child_path,
                        name=ent.name,
                        node_type="dir",
                        size_apparent=0,
                        size_disk=0,
                        nodes_total=1,
                        min_atime=None,
                        max_atime=None,
                        min_mtime=None,
                        max_mtime=None,
                        min_ctime=None,
                        max_ctime=None,
                        min_scanned_at=None,
                        max_scanned_at=None,
                        direct_children=0,
                        scan_error=None,
                    )
                else:
                    st = ent.stat(follow_symlinks=False)
                    at, mt, ct = _stat_times(st)
                    scanned_at = now_ts()
                    upsert_node(
                        conn,
                        parent_id=dir_id,
                        path=child_path,
                        name=ent.name,
                        node_type="file" if ent.is_file(follow_symlinks=False) else "other",
                        size_apparent=int(st.st_size),
                        size_disk=_disk_size(st),
                        nodes_total=1,
                        min_atime=at,
                        max_atime=at,
                        min_mtime=mt,
                        max_mtime=mt,
                        min_ctime=ct,
                        max_ctime=ct,
                        min_scanned_at=scanned_at,
                        max_scanned_at=scanned_at,
                        direct_children=0,
                        scan_error=None,
                    )
            except OSError as e:
                upsert_node(
                    conn,
                    parent_id=dir_id,
                    path=child_path,
                    name=ent.name,
                    node_type="other",
                    size_apparent=0,
                    size_disk=0,
                    nodes_total=1,
                    min_atime=None,
                    max_atime=None,
                    min_mtime=None,
                    max_mtime=None,
                    min_ctime=None,
                    max_ctime=None,
                    min_scanned_at=None,
                    max_scanned_at=None,
                    direct_children=0,
                    scan_error=f"stat failed: {e}",
                )

    # Hard delete missing children.
    missing = [cid for p, cid in existing.items() if p not in present]
    for cid in missing:
        conn.execute("DELETE FROM nodes WHERE id=?", (cid,))

    # Recompute aggregates upwards.
    recompute_upwards(conn, dir_id)


def restat_file(
    conn: sqlite3.Connection,
    *,
    node_id: int,
    path: str,
    parent_id: int | None,
) -> None:
    try:
        st = os.lstat(path)
    except OSError:
        conn.execute("DELETE FROM nodes WHERE id=?", (node_id,))
        if parent_id is not None:
            recompute_upwards(conn, int(parent_id))
        return
    scanned_at = now_ts()
    at, mt, ct = _stat_times(st)
    node_type = "symlink" if os.path.islink(path) else ("file" if os.path.isfile(path) else "other")
    size_app = 0 if node_type == "symlink" else int(st.st_size)
    size_disk = 0 if node_type == "symlink" else _disk_size(st)

    conn.execute(
        """
        UPDATE nodes SET
          type=?,
          size_apparent=?, size_disk=?, nodes_total=1,
          min_atime=?, max_atime=?, min_mtime=?, max_mtime=?, min_ctime=?, max_ctime=?,
          min_scanned_at=?, max_scanned_at=?,
          direct_children=0,
          scan_error=NULL
        WHERE id=?
        """,
        (
            node_type,
            size_app,
            size_disk,
            at,
            at,
            mt,
            mt,
            ct,
            ct,
            scanned_at,
            scanned_at,
            node_id,
        ),
    )
    if parent_id is not None:
        recompute_upwards(conn, int(parent_id))


def refresh_sampling(
    conn: sqlite3.Connection,
    *,
    root: str,
    exclude_globs: list[str],
    one_file_system: bool,
    stale_days: int,
    dir_ratio: float,
    file_ratio: float,
    dir_limit: int | None,
    file_limit: int | None,
) -> dict[str, int]:
    root = norm_abs_path(root)
    try:
        rst = os.lstat(root)
    except OSError as e:
        raise SystemExit(f"Cannot stat root: {root}: {e}")
    root_dev = rst.st_dev

    cutoff = now_ts() - float(stale_days) * 86400.0
    updated_dirs = 0
    updated_files = 0

    with conn:
        stale_dirs = pick_stale(conn, node_type="dir", cutoff_ts=cutoff, ratio=dir_ratio, limit=dir_limit)
        for r in stale_dirs:
            refresh_dir_one_level(
                conn,
                dir_id=int(r["id"]),
                dir_path=str(r["path"]),
                root=root,
                exclude_globs=exclude_globs,
                one_file_system=one_file_system,
                root_dev=root_dev,
            )
            updated_dirs += 1

        stale_files = pick_stale(conn, node_type="file", cutoff_ts=cutoff, ratio=file_ratio, limit=file_limit)
        for r in stale_files:
            restat_file(
                conn,
                node_id=int(r["id"]),
                path=str(r["path"]),
                parent_id=r["parent_id"],
            )
            updated_files += 1

    return {"dirs": updated_dirs, "files": updated_files}


def analyze_candidates(
    conn: sqlite3.Connection,
    *,
    root: str,
    stale_days: int,
    min_size_disk: int,
    max_direct_children: int | None,
    limit: int,
) -> list[sqlite3.Row]:
    cutoff = now_ts() - float(stale_days) * 86400.0
    params: list[object] = [cutoff, cutoff, min_size_disk]
    where = [
        "type IN ('dir','file')",
        "max_atime IS NOT NULL",
        "max_mtime IS NOT NULL",
        "max_atime < ?",
        "max_mtime < ?",
        "size_disk >= ?",
    ]
    if max_direct_children is not None:
        where.append("direct_children <= ?")
        params.append(max_direct_children)

    # Root guard: do not recommend deleting root itself.
    where.append("path != ?")
    params.append(norm_abs_path(root))

    sql = f"""
    SELECT
      id, parent_id, path, type, size_apparent, size_disk, nodes_total, direct_children,
      min_atime, max_atime, min_mtime, max_mtime, min_scanned_at, max_scanned_at
    FROM nodes
    WHERE {' AND '.join(where)}
    ORDER BY size_disk DESC, direct_children ASC
    LIMIT {int(limit)}
    """
    return list(conn.execute(sql, params))


def write_reports(
    rows: list[sqlite3.Row], *, out_dir: str, stale_days: int, root: str
) -> tuple[str, str]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    jsonl_path = str(out / "report.jsonl")
    md_path = str(out / "report.md")
    cutoff = now_ts() - float(stale_days) * 86400.0

    with open(jsonl_path, "w", encoding="utf-8") as f:
        for r in rows:
            obj = {
                "path": str(r["path"]),
                "type": str(r["type"]),
                "size_disk": int(r["size_disk"]),
                "size_apparent": int(r["size_apparent"]),
                "direct_children": int(r["direct_children"]),
                "max_atime": r["max_atime"],
                "max_mtime": r["max_mtime"],
                "max_scanned_at": r["max_scanned_at"],
            }
            f.write(json.dumps(obj, ensure_ascii=False) + "\n")

    with open(md_path, "w", encoding="utf-8") as f:
        f.write(f"# Cleanup candidates\n\n")
        f.write(f"- root: `{norm_abs_path(root)}`\n")
        f.write(f"- stale_days: {stale_days} (cutoff_ts={cutoff})\n")
        f.write(f"- count: {len(rows)}\n\n")
        for i, r in enumerate(rows, 1):
            f.write(
                f"## {i}. `{r['path']}`\n"
                f"- type: {r['type']}\n"
                f"- size_disk: {int(r['size_disk'])}\n"
                f"- size_apparent: {int(r['size_apparent'])}\n"
                f"- direct_children: {int(r['direct_children'])}\n"
                f"- max_atime: {r['max_atime']}\n"
                f"- max_mtime: {r['max_mtime']}\n"
                f"- max_scanned_at: {r['max_scanned_at']}\n\n"
            )

    return jsonl_path, md_path


DELETE_SH_TEMPLATE = """#!/usr/bin/env bash
set -euo pipefail

ROOT={root_q}
STALE_DAYS={stale_days}
CUTOFF_SECS=$((STALE_DAYS*86400))

if [[ "${{EUID}}" -eq 0 && "${{ALLOW_ROOT:-}}" != "1" ]]; then
  echo "Refuse to run as root. Set ALLOW_ROOT=1 to override." >&2
  exit 2
fi

if [[ "${{FSAA_I_UNDERSTAND:-}}" != "1" ]]; then
  echo "Set FSAA_I_UNDERSTAND=1 to proceed (dry-run by default)." >&2
  exit 2
fi

DRY_RUN="${{EXECUTE:-0}}"

trash_cmd=""
if command -v trash-put >/dev/null 2>&1; then
  trash_cmd="trash-put"
elif command -v gio >/dev/null 2>&1; then
  trash_cmd="gio"
elif command -v trash >/dev/null 2>&1; then
  trash_cmd="trash"
fi

py_check_stale() {{
  # Args: path
  python3 - "$1" <<'PY'
import os, sys, time
path = sys.argv[1]
stale_days = int(os.environ.get('STALE_DAYS', '0'))
cutoff = time.time() - stale_days * 86400

def is_stale(p: str) -> bool:
    st = os.lstat(p)
    # Require BOTH atime and mtime to be stale
    return float(st.st_atime) < cutoff and float(st.st_mtime) < cutoff

def dir_all_stale(p: str) -> bool:
    # Walk directory: if any entry is not stale, reject.
    for root, dirs, files in os.walk(p, topdown=True, followlinks=False):
        for name in dirs:
            x = os.path.join(root, name)
            try:
                if not is_stale(x):
                    return False
            except OSError:
                return False
        for name in files:
            x = os.path.join(root, name)
            try:
                if not is_stale(x):
                    return False
            except OSError:
                return False
    return True

try:
    if os.path.isdir(path) and not os.path.islink(path):
        ok = dir_all_stale(path)
    else:
        ok = is_stale(path)
except OSError:
    ok = False

sys.exit(0 if ok else 10)
PY
}}

delete_path() {{
  local target="$1"

  # root guard
  local rt
  rt="$(python3 - "$target" <<'PY'
import os, sys
print(os.path.realpath(sys.argv[1]))
PY
)"
  local rr
  rr="$(python3 - "$ROOT" <<'PY'
import os, sys
print(os.path.realpath(sys.argv[1]))
PY
)"

  if [[ "$rt" == "$rr" ]]; then
    echo "SKIP (root): $target" >&2
    return 0
  fi
  case "$rt" in
    "$rr"/*) ;;
    *)
      echo "SKIP (outside root): $target" >&2
      return 0
      ;;
  esac

  export STALE_DAYS
  if ! py_check_stale "$target"; then
    echo "SKIP (not stale at execution time): $target" >&2
    return 0
  fi

  if [[ "$DRY_RUN" != "1" ]]; then
    echo "DRY-RUN: would delete: $target"
    return 0
  fi

  if [[ -n "$trash_cmd" ]]; then
    if [[ "$trash_cmd" == "gio" ]]; then
      gio trash -- "$target"
    else
      "$trash_cmd" "$target"
    fi
  else
    rm -rf -- "$target"
  fi
}}

"""


def write_delete_sh(
    rows: list[sqlite3.Row], *, out_dir: str, root: str, stale_days: int
) -> str:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    sh_path = out / "delete.sh"
    with open(sh_path, "w", encoding="utf-8") as f:
        f.write(
            DELETE_SH_TEMPLATE.format(
                root_q=repr(norm_abs_path(root)),
                stale_days=int(stale_days),
            )
        )
        f.write("# Targets (generated from report)\n")
        for r in rows:
            p = str(r["path"])
            f.write(f"delete_path {p!r}\n")
    os.chmod(sh_path, 0o755)
    return str(sh_path)


def cmd_scan(args: argparse.Namespace) -> None:
    db = norm_abs_path(args.db)
    root = norm_abs_path(args.root)
    excludes = load_excludes(args.exclude or [], args.exclude_file)
    conn = connect(db)
    n = scan_rebuild(conn, root=root, exclude_globs=excludes, one_file_system=args.one_file_system)
    print(f"Scanned nodes: {n}")


def cmd_refresh(args: argparse.Namespace) -> None:
    db = norm_abs_path(args.db)
    root = norm_abs_path(args.root)
    excludes = load_excludes(args.exclude or [], args.exclude_file)
    conn = connect(db)
    out = refresh_sampling(
        conn,
        root=root,
        exclude_globs=excludes,
        one_file_system=args.one_file_system,
        stale_days=args.stale_days,
        dir_ratio=args.dir_ratio,
        file_ratio=args.file_ratio,
        dir_limit=args.dir_limit,
        file_limit=args.file_limit,
    )
    print(f"Refreshed dirs={out['dirs']} files={out['files']}")


def cmd_analyze(args: argparse.Namespace) -> None:
    db = norm_abs_path(args.db)
    root = norm_abs_path(args.root)
    conn = connect(db)
    rows = analyze_candidates(
        conn,
        root=root,
        stale_days=args.stale_days,
        min_size_disk=args.min_size_disk,
        max_direct_children=args.max_direct_children,
        limit=args.limit,
    )
    jsonl_path, md_path = write_reports(rows, out_dir=args.out_dir, stale_days=args.stale_days, root=root)
    sh_path = write_delete_sh(rows, out_dir=args.out_dir, root=root, stale_days=args.stale_days)
    print(f"Wrote: {jsonl_path}")
    print(f"Wrote: {md_path}")
    print(f"Wrote: {sh_path}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="fsaa", description="Filesystem access analyzer (SQLite-backed)")
    sub = p.add_subparsers(dest="cmd", required=True)

    ps = sub.add_parser("scan", help="Full scan (rebuild DB)")
    ps.add_argument("root")
    ps.add_argument("--db", required=True)
    ps.add_argument("--one-file-system", action="store_true")
    ps.add_argument("--exclude", action="append", default=[])
    ps.add_argument("--exclude-file")
    ps.set_defaults(func=cmd_scan)

    pr = sub.add_parser("refresh", help="Sampling refresh for stale dirs/files")
    pr.add_argument("root")
    pr.add_argument("--db", required=True)
    pr.add_argument("--one-file-system", action="store_true")
    pr.add_argument("--exclude", action="append", default=[])
    pr.add_argument("--exclude-file")
    pr.add_argument("--stale-days", type=int, default=365)
    pr.add_argument("--dir-ratio", type=float, default=0.05)
    pr.add_argument("--file-ratio", type=float, default=0.01)
    pr.add_argument("--dir-limit", type=int)
    pr.add_argument("--file-limit", type=int)
    pr.set_defaults(func=cmd_refresh)

    pa = sub.add_parser("analyze", help="Analyze and generate report + delete.sh")
    pa.add_argument("root")
    pa.add_argument("--db", required=True)
    pa.add_argument("--stale-days", type=int, default=365)
    pa.add_argument("--min-size-disk", type=int, default=1 << 30)  # 1GiB
    pa.add_argument("--max-direct-children", type=int)
    pa.add_argument("--limit", type=int, default=200)
    pa.add_argument("--out-dir", default="./fsaa_out")
    pa.set_defaults(func=cmd_analyze)
    return p


def main(argv: list[str]) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
