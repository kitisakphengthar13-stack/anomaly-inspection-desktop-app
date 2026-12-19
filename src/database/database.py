from __future__ import annotations

import csv
from contextlib import closing
from datetime import datetime
from dataclasses import asdict
import json
import sqlite3
from pathlib import Path
from typing import TYPE_CHECKING

DATABASE_NAME = "inspection.sqlite3"
SCHEMA_VERSION = 3
KNOWN_LOG_FILENAMES = {"inspection_log.csv", "summary.csv"}
REQUIRED_LOG_COLUMNS = {"timestamp", "final_result"}
LOG_MODE_KEY = "__mode"
LOG_SOURCE_KEY = "__source_log_path"


def connect(path: str | Path, *, readonly: bool = False) -> sqlite3.Connection:
    connection = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True) if readonly else sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys=ON")
    connection.create_function("unicode_lower", 1, lambda value: value.lower() if value is not None else None, deterministic=True)
    return connection


def ensure_schema(connection: sqlite3.Connection) -> None:
    if connection.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION:
        return
    schema = Path(__file__).with_name("schema.sql").read_text(encoding="utf-8")
    connection.execute("PRAGMA journal_mode=WAL")
    with connection:
        connection.execute("BEGIN IMMEDIATE")
        version = connection.execute("PRAGMA user_version").fetchone()[0]
        if version > SCHEMA_VERSION:
            raise sqlite3.DatabaseError(f"Unsupported inspection database version {version}")
        if version == SCHEMA_VERSION:
            return
        if version == 1:
            connection.execute("DROP INDEX IF EXISTS legacy_results_filter_idx")
            connection.execute("ALTER TABLE legacy_results RENAME TO legacy_results_v1")
        if version in (1, 2):
            for index in ("results_timestamp_idx", "results_status_mode_idx", "results_mode_time_idx", "results_identity_idx"):
                connection.execute(f"DROP INDEX IF EXISTS {index}")
            connection.execute("ALTER TABLE results RENAME TO results_before_runs")
        # executescript commits an open transaction before running the script.
        statement = ""
        for line in schema.splitlines(keepends=True):
            statement += line
            if sqlite3.complete_statement(statement):
                connection.execute(statement)
                statement = ""
        if statement.strip():
            raise sqlite3.DatabaseError("Incomplete inspection schema")
        if version == 1:
            connection.execute("INSERT INTO legacy_results SELECT * FROM legacy_results_v1")
            connection.execute("DROP TABLE legacy_results_v1")
        if version in (1, 2):
            connection.execute("INSERT OR IGNORE INTO runs(run_id) SELECT DISTINCT run_id FROM results_before_runs WHERE run_id IS NOT NULL")
            connection.execute("INSERT INTO results SELECT * FROM results_before_runs")
            connection.execute("DROP TABLE results_before_runs")


def initialize(path: str | Path) -> None:
    with closing(connect(path)) as connection, connection:
        ensure_schema(connection)


if TYPE_CHECKING:
    from src.inspection import InspectionResult

def save_results(
    path: str | Path,
    results: list[InspectionResult],
    *,
    context: dict[str, str | None] | None = None,
) -> None:
    if not results:
        return
    rows = []
    for result in results:
        row = asdict(result)
        row["image_name"] = Path(result.image_path).name
        row["final_result"] = result.final_result.value
        row["presence_status"] = result.presence_status.value if result.presence_status else None
        row["fallback_anomaly_threshold"] = row.pop("anomaly_threshold")
        rows.append(row)
    columns = ", ".join(rows[0])
    values = ", ".join(":" + key for key in rows[0])
    with closing(connect(path)) as connection, connection:
        ensure_schema(connection)
        provenance = context or {}
        run_ids = dict.fromkeys(row["run_id"] for row in rows if row["run_id"] is not None)
        connection.executemany(
            """INSERT INTO runs(run_id, config_path, config_snapshot, reference_image_path,
                                zones_path, model_path, camera_source)
               VALUES (:run_id, :config_path, :config_snapshot, :reference_image_path,
                       :zones_path, :model_path, :camera_source)
               ON CONFLICT(run_id) DO NOTHING""",
            ({key: provenance.get(key) for key in
              ("config_path", "config_snapshot", "reference_image_path", "zones_path", "model_path", "camera_source")}
             | {"run_id": run_id} for run_id in run_ids),
        )
        connection.executemany(f"INSERT INTO results ({columns}) VALUES ({values})", rows)


def _result_filters(result: str, mode: str, search: str, errors_only: bool) -> tuple[list[str], list[str]]:
    clauses, parameters = [], []
    if result != "All":
        clauses.append("final_result = ?")
        parameters.append(result)
    if mode != "All Modes":
        clauses.append("inspection_mode = ?")
        parameters.append(mode.lower())
    query = search.strip().lower()
    if query:
        clauses.append("(instr(unicode_lower(image_name), ?) > 0 OR instr(unicode_lower(image_path), ?) > 0)")
        parameters.extend((query, query))
    if errors_only:
        clauses.append("length(trim(coalesce(error_message, ''))) > 0")
    return clauses, parameters


def read_results(path: str | Path, *, result="All", mode="All Modes", search="", errors_only=False) -> list[dict]:
    clauses, parameters = _result_filters(result, mode, search, errors_only)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    with closing(connect(path, readonly=True)) as connection:
        return [dict(row) for row in connection.execute(
            "SELECT * FROM results" + where + " ORDER BY timestamp DESC, id DESC", parameters
        )]


def sync_legacy(path: str | Path, source: Path, rows: list[dict[str, str]], mode: str, stat) -> None:
    """Keep a lossless snapshot of an existing CSV without changing the CSV itself."""
    initialize(path)
    source_path = str(source.resolve())
    values = [
        (source_path, index, row.get("timestamp"), row.get("run_id"), row.get("image_path"),
         row.get("image_name") or Path(row.get("image_path", "")).name, row.get("final_result"),
         (row.get("inspection_mode") or mode).lower(), row.get("error_message"),
         json.dumps(row, ensure_ascii=False))
        for index, row in enumerate(rows)
    ]
    with closing(connect(path)) as connection, connection:
        connection.execute(
            """INSERT INTO legacy_sources(path, mtime_ns, size) VALUES (?, ?, ?)
               ON CONFLICT(path) DO UPDATE SET mtime_ns=excluded.mtime_ns, size=excluded.size""",
            (source_path, stat.st_mtime_ns, stat.st_size),
        )
        connection.execute("DELETE FROM legacy_results WHERE source_path = ?", (source_path,))
        connection.executemany(
            """INSERT INTO legacy_results(source_path, source_row, timestamp, run_id, image_path,
                image_name, final_result, inspection_mode, error_message, row_data)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            values,
        )


def legacy_is_current(path: Path, source: Path, stat) -> bool:
    if not path.is_file():
        return False
    initialize(path)
    with closing(connect(path, readonly=True)) as connection:
        row = connection.execute("SELECT mtime_ns, size FROM legacy_sources WHERE path=?", (str(source.resolve()),)).fetchone()
    return row is not None and (row["mtime_ns"], row["size"]) == (stat.st_mtime_ns, stat.st_size)


def read_history(path: Path, *, result="All", mode="All Modes", search="", errors_only=False):
    """Read native and imported results in one SQLite snapshot."""
    clauses, parameters = _result_filters(result, mode, search, errors_only)
    where = " WHERE " + " AND ".join(clauses) if clauses else ""
    native_sql = """SELECT results.*, runs.config_path, runs.config_snapshot, runs.reference_image_path,
                           runs.zones_path, runs.model_path AS configured_model_path, runs.camera_source
                    FROM results LEFT JOIN runs ON runs.run_id = results.run_id"""
    legacy_clauses = [
        """NOT EXISTS (
            SELECT 1 FROM results r
            WHERE legacy_results.run_id IS NOT NULL AND legacy_results.run_id <> ''
              AND r.run_id = legacy_results.run_id
              AND r.image_path = legacy_results.image_path
              AND r.timestamp = legacy_results.timestamp
        )""",
        *clauses,
    ]
    with closing(connect(path, readonly=True)) as connection, connection:
        connection.execute("BEGIN")
        current = [dict(row) for row in connection.execute(
            native_sql + where + " ORDER BY timestamp DESC, id DESC", parameters
        )]
        legacy = connection.execute(
            "SELECT row_data, source_path, inspection_mode FROM legacy_results WHERE " + " AND ".join(legacy_clauses),
            parameters,
        ).fetchall()
    return current, [(json.loads(row["row_data"]), row["source_path"], row["inspection_mode"]) for row in legacy]


def load_inspection_log(path: str | Path) -> tuple[list[dict[str, str]], list[str]]:
    csv_path = Path(path)
    if not csv_path.exists():
        raise ValueError(f"CSV log file does not exist: {csv_path}")
    if not csv_path.is_file():
        raise ValueError(f"CSV log path is not a file: {csv_path}")

    try:
        with csv_path.open("r", newline="", encoding="utf-8-sig") as file:
            reader = csv.DictReader(file)
            if not reader.fieldnames:
                raise ValueError("CSV log has no header row.")
            fieldnames = [field.strip() for field in reader.fieldnames]
            _validate_log_columns(fieldnames)
            rows = [{key: (value or "") for key, value in row.items()} for row in reader]
    except csv.Error as exc:
        raise ValueError(f"Could not parse CSV log: {exc}") from exc
    except UnicodeDecodeError as exc:
        raise ValueError(f"Could not read CSV log as UTF-8: {exc}") from exc

    return rows, fieldnames


def _validate_log_columns(fieldnames: list[str]) -> None:
    fields = set(fieldnames)
    missing = sorted(REQUIRED_LOG_COLUMNS - fields)
    if missing:
        raise ValueError(f"CSV log is missing required column(s): {', '.join(missing)}")
    if "image_name" not in fields and "image_path" not in fields:
        raise ValueError("CSV log must include image_name or image_path.")


def find_log_files(output_dir: str | Path) -> list[Path]:
    root = Path(output_dir)
    if not root.exists():
        raise ValueError(f"Output folder does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Output path is not a folder: {root}")
    return sorted(path for path in root.rglob("*.csv") if path.name in KNOWN_LOG_FILENAMES)


def discover_job_history_logs(job_root: str | Path) -> list[tuple[Path, str]]:
    root = Path(job_root)
    if not root.exists():
        raise ValueError(f"Job history root does not exist: {root}")
    if not root.is_dir():
        raise ValueError(f"Job history root is not a folder: {root}")

    candidates = (
        (root / "camera" / "inspection_log.csv", "Camera"),
        (root / "image" / "inspection_log.csv", "Image"),
    )
    logs = [(path, mode) for path, mode in candidates if path.is_file()]
    folder_root = root / "folder"
    if folder_root.is_dir():
        logs.extend((path, "Folder") for path in sorted(folder_root.glob("run_*/summary.csv")) if path.is_file())
    return logs


def infer_log_mode(path: str | Path) -> str:
    log_path = Path(path)
    parent = log_path.parent.name.lower()
    if log_path.name == "inspection_log.csv" and parent == "camera":
        return "Camera"
    if log_path.name == "inspection_log.csv" and parent == "image":
        return "Image"
    if log_path.name == "summary.csv" and log_path.parent.name.startswith("run_") and log_path.parent.parent.name.lower() == "folder":
        return "Folder"
    return "Log"


def rows_with_log_metadata(rows: list[dict[str, str]], source_log_path: str | Path, mode: str) -> list[dict[str, str]]:
    source = str(Path(source_log_path))
    enriched: list[dict[str, str]] = []
    for row in rows:
        explicit_mode = mode_label(row.get("inspection_mode", ""))
        enriched.append({**row, LOG_MODE_KEY: explicit_mode or mode, LOG_SOURCE_KEY: source})
    return enriched


def mode_label(value: str) -> str:
    normalized = value.strip().lower()
    if normalized == "camera":
        return "Camera"
    if normalized == "image":
        return "Image"
    if normalized == "folder":
        return "Folder"
    return ""


def load_job_history_rows(job_root: str | Path, *, result="All", mode="All Modes", search="", errors_only=False) -> tuple[list[dict[str, str]], list[Path]]:
    root = Path(job_root)
    discovered = discover_job_history_logs(root)
    databases = set(root.rglob(DATABASE_NAME))
    source_paths = []
    for source, source_mode in discovered:
        database = source.parent / DATABASE_NAME
        stat = source.stat()
        if not legacy_is_current(database, source, stat):
            rows, _ = load_inspection_log(source)
            sync_legacy(database, source, rows, source_mode, stat)
        databases.add(database)
        source_paths.append(source)
    for database in databases:
        initialize(database)
    return query_job_history(sorted(databases), source_paths, result=result, mode=mode, search=search, errors_only=errors_only)


def query_job_history(databases: list[Path], source_paths: list[Path], *, result="All", mode="All Modes", search="", errors_only=False):
    combined = []
    sources = list(source_paths)
    for database in databases:
        records, legacy = read_history(database, result=result, mode=mode, search=search, errors_only=errors_only)
        rows = []
        for record in records:
            row = {key: "" if value is None else str(value) for key, value in record.items()}
            row["anomaly_ran"] = str(bool(record["anomaly_ran"])).lower()
            row["anomaly_pred_label"] = "" if record["anomaly_pred_label"] is None else str(bool(record["anomaly_pred_label"]))
            rows.append(row)
        combined.extend(rows_with_log_metadata(rows, database, "Log"))
        for row, source, source_mode in legacy:
            original = next((candidate for candidate in sources if candidate.resolve() == Path(source)), Path(source))
            combined.extend(rows_with_log_metadata([row], original, mode_label(source_mode) or "Log"))
        if database not in sources and (records or not any(source.parent == database.parent for source in sources)):
            sources.append(database)
    combined.sort(key=_timestamp_sort_key, reverse=True)
    return combined, sources


def _timestamp_sort_key(row: dict[str, str]) -> tuple[int, str]:
    value = row.get("timestamp", "").strip()
    if not value:
        return (0, "")
    try:
        datetime.fromisoformat(value)
    except ValueError:
        return (0, "")
    return (1, value)


def filter_log_rows(
    rows: list[dict[str, str]],
    result_filter: str = "All",
    search_text: str = "",
    errors_only: bool = False,
    mode_filter: str = "All Modes",
) -> list[dict[str, str]]:
    query = search_text.strip().lower()
    filtered: list[dict[str, str]] = []
    for row in rows:
        if mode_filter != "All Modes" and row.get(LOG_MODE_KEY, "Log") != mode_filter:
            continue
        if result_filter != "All" and row.get("final_result", "") != result_filter:
            continue
        if errors_only and not row.get("error_message", "").strip():
            continue
        if query:
            haystack = f"{row_image_name(row)} {row.get('image_path', '')}".lower()
            if query not in haystack:
                continue
        filtered.append(row)
    return filtered


def row_image_name(row: dict[str, str]) -> str:
    name = row.get("image_name", "").strip()
    if name:
        return name
    path = row.get("image_path", "").strip()
    return Path(path).name if path else ""
