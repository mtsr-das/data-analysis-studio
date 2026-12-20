"""
Data Analysis Studio v2.1 — SQLite Project & Dataset Persistence Layer
Stores projects, immutable raw CSV snapshots, selected Excel sheet provenance,
cleaning pipelines, analysis runs, and report logs with proper connection cleanup.
"""
from __future__ import annotations
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from typing import Any, Dict, Iterator, List, Optional, Tuple


class StudioDatabase:
    def __init__(self, db_path: str = "data_analysis_studio.db"):
        self.db_path = db_path
        self._init_schema()

    @contextmanager
    def _connect(self, immediate: bool = False) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=15.0, isolation_level=None if immediate else "")
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute("PRAGMA busy_timeout=15000;")
            if immediate:
                conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript("""
                CREATE TABLE IF NOT EXISTS projects (
                    id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    description TEXT DEFAULT '',
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    raw_filename TEXT,
                    selected_sheet TEXT,
                    raw_csv TEXT,
                    cleaning_steps_json TEXT DEFAULT '[]',
                    overrides_json TEXT DEFAULT '{}',
                    analyses_json TEXT DEFAULT '[]',
                    reports_json TEXT DEFAULT '[]',
                    owner TEXT,
                    overview_json TEXT,
                    overview_hash TEXT
                );
                CREATE TABLE IF NOT EXISTS changed_cells (
                    project_id TEXT NOT NULL,
                    step_number INTEGER NOT NULL,
                    op TEXT,
                    column_name TEXT,
                    row_number INTEGER,
                    row_key TEXT,
                    value_before TEXT,
                    value_after TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_changed_cells_project ON changed_cells(project_id, step_number);
            """)
            # Lightweight migration for existing v2.0 databases
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(projects)").fetchall()}
            if "selected_sheet" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN selected_sheet TEXT")
            if "overview_json" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN overview_json TEXT")
            if "overview_hash" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN overview_hash TEXT")
            if "owner" not in cols:
                conn.execute("ALTER TABLE projects ADD COLUMN owner TEXT")
            conn.execute("CREATE INDEX IF NOT EXISTS idx_projects_owner ON projects(owner)")

    def create_project(self, name: str, description: str = "", owner: Optional[str] = None) -> Dict[str, Any]:
        pid = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                "INSERT INTO projects (id, name, description, created_at, updated_at, owner) VALUES (?, ?, ?, ?, ?, ?)",
                (pid, name.strip(), description.strip(), now, now, owner),
            )
        return self.get_project(pid, owner=owner)

    def list_projects(self, owner: Optional[str] = None) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT id, name, description, created_at, updated_at, raw_filename, selected_sheet, "
                "cleaning_steps_json, analyses_json, reports_json FROM projects "
                "WHERE (owner = ? OR (owner IS NULL AND ? IS NULL)) ORDER BY updated_at DESC",
                (owner, owner),
            ).fetchall()
        out = []
        for r in rows:
            out.append({
                "id": r["id"], "name": r["name"], "description": r["description"],
                "created_at": r["created_at"], "updated_at": r["updated_at"],
                "raw_filename": r["raw_filename"], "selected_sheet": r["selected_sheet"],
                "cleaning_step_count": len(json.loads(r["cleaning_steps_json"] or "[]")),
                "analysis_count": len(json.loads(r["analyses_json"] or "[]")),
                "report_count": len(json.loads(r["reports_json"] or "[]")),
            })
        return out

    def get_project(self, pid: str, owner: Optional[str] = None) -> Optional[Dict[str, Any]]:
        with self._connect() as conn:
            r = conn.execute(
                "SELECT * FROM projects WHERE id = ? AND (owner = ? OR (owner IS NULL AND ? IS NULL))",
                (pid, owner, owner),
            ).fetchone()
        if not r:
            return None
        return {
            "id": r["id"], "name": r["name"], "description": r["description"],
            "created_at": r["created_at"], "updated_at": r["updated_at"],
            "raw_filename": r["raw_filename"], "selected_sheet": r["selected_sheet"],
            "raw_csv": r["raw_csv"],
            "cleaning_steps": json.loads(r["cleaning_steps_json"] or "[]"),
            "overrides": json.loads(r["overrides_json"] or "{}"),
            "analyses": json.loads(r["analyses_json"] or "[]"),
            "reports": json.loads(r["reports_json"] or "[]"),
        }

    def save_raw_dataset(self, pid: str, filename: str, raw_csv: str, selected_sheet: Optional[str] = None) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE projects SET raw_filename = ?, selected_sheet = ?, raw_csv = ?, cleaning_steps_json = '[]', updated_at = ? WHERE id = ?",
                (filename, selected_sheet, raw_csv, now, pid),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Project {pid} not found")

    def update_pipeline(self, pid: str, cleaning_steps: List[Dict[str, Any]]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE projects SET cleaning_steps_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(cleaning_steps), now, pid),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Project {pid} not found")

    def get_overview_cache(self, pid: str) -> Tuple[Optional[str], Optional[str]]:
        with self._connect() as conn:
            row = conn.execute("SELECT overview_hash, overview_json FROM projects WHERE id = ?", (pid,)).fetchone()
        if not row:
            return None, None
        return row["overview_hash"], row["overview_json"]

    def set_overview_cache(self, pid: str, pipeline_hash: str, payload_json: str) -> None:
        with self._connect(immediate=True) as conn:
            conn.execute("UPDATE projects SET overview_hash = ?, overview_json = ? WHERE id = ?",
                         (pipeline_hash, payload_json, pid))

    def clear_overview_cache(self, pid: str) -> None:
        with self._connect(immediate=True) as conn:
            conn.execute("UPDATE projects SET overview_hash = NULL, overview_json = NULL WHERE id = ?", (pid,))

    def add_changed_cells(self, pid: str, records: List[Dict[str, Any]]) -> None:
        if not records:
            return
        with self._connect(immediate=True) as conn:
            conn.executemany(
                "INSERT INTO changed_cells (project_id, step_number, op, column_name, row_number, row_key, value_before, value_after)"
                " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
                [(pid, int(r["step_number"]), r.get("op", ""), r.get("column", ""), int(r.get("row", 0)),
                  r.get("row_key", ""), r.get("before", ""), r.get("after", "")) for r in records],
            )

    def delete_changed_cells_from(self, pid: str, step_number: int) -> None:
        with self._connect(immediate=True) as conn:
            conn.execute("DELETE FROM changed_cells WHERE project_id = ? AND step_number >= ?", (pid, int(step_number)))

    def clear_changed_cells(self, pid: str) -> None:
        with self._connect(immediate=True) as conn:
            conn.execute("DELETE FROM changed_cells WHERE project_id = ?", (pid,))

    def get_changed_cells(self, pid: str) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            rows = conn.execute(
                "SELECT step_number, op, column_name, row_number, row_key, value_before, value_after"
                " FROM changed_cells WHERE project_id = ? ORDER BY step_number, row_number, column_name", (pid,)
            ).fetchall()
        return [dict(r) for r in rows]

    def append_analysis(self, pid: str, analysis_record: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT analyses_json FROM projects WHERE id = ?", (pid,)).fetchone()
            if not row:
                raise KeyError(f"Project {pid} not found")
            analyses = json.loads(row["analyses_json"] or "[]")
            analyses.append(analysis_record)
            conn.execute(
                "UPDATE projects SET analyses_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(analyses), now, pid),
            )

    def rename_project(self, pid: str, name: str, description: str = "") -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE projects SET name = ?, description = ?, updated_at = ? WHERE id = ?",
                (name.strip(), description.strip(), now, pid),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Project {pid} not found")

    def duplicate_project(self, pid: str, new_name: Optional[str] = None, owner: Optional[str] = None) -> Dict[str, Any]:
        orig = self.get_project(pid, owner=owner)
        if not orig:
            raise KeyError(f"Project {pid} not found")
        new_id = str(uuid.uuid4())
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute(
                """INSERT INTO projects (id, name, description, created_at, updated_at, raw_filename, selected_sheet, raw_csv, cleaning_steps_json, overrides_json, analyses_json, reports_json, owner)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (new_id, new_name or f"{orig['name']} (Copy)", orig["description"], now, now,
                 orig["raw_filename"], orig["selected_sheet"], orig["raw_csv"], json.dumps(orig["cleaning_steps"]),
                 json.dumps(orig["overrides"]), json.dumps(orig["analyses"]), "[]", owner),
            )
        return self.get_project(new_id, owner=owner)

    def update_overrides(self, pid: str, overrides: Dict[str, str]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            cur = conn.execute(
                "UPDATE projects SET overrides_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(overrides), now, pid),
            )
            if cur.rowcount == 0:
                raise KeyError(f"Project {pid} not found")

    def append_report(self, pid: str, report_record: Dict[str, Any]) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT reports_json FROM projects WHERE id = ?", (pid,)).fetchone()
            if not row:
                raise KeyError(f"Project {pid} not found")
            reports = json.loads(row["reports_json"] or "[]")
            reports.append(report_record)
            conn.execute(
                "UPDATE projects SET reports_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(reports), now, pid),
            )

    def delete_analysis(self, pid: str, index: int) -> None:
        now = datetime.now(timezone.utc).isoformat()
        with self._connect(immediate=True) as conn:
            row = conn.execute("SELECT analyses_json FROM projects WHERE id = ?", (pid,)).fetchone()
            if not row:
                raise KeyError(f"Project {pid} not found")
            analyses = json.loads(row["analyses_json"] or "[]")
            if index < 0 or index >= len(analyses):
                raise IndexError(f"Analysis index {index} out of range")
            analyses.pop(index)
            conn.execute(
                "UPDATE projects SET analyses_json = ?, updated_at = ? WHERE id = ?",
                (json.dumps(analyses), now, pid),
            )

    def delete_project(self, pid: str, owner: Optional[str] = None) -> bool:
        with self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM projects WHERE id = ? AND (owner = ? OR (owner IS NULL AND ? IS NULL))",
                (pid, owner, owner),
            )
            return cur.rowcount > 0
