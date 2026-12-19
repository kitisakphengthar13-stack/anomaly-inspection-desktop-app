from contextlib import closing
from pathlib import Path
import sqlite3

import pytest

from src.database.database import connect, initialize

from src.inspection import FinalResult, InspectionResult
from src.database.database import read_history, read_results, save_results

def test_database_preserves_numbers_and_filters(tmp_path):
    path = tmp_path / "inspection.sqlite3"
    save_results(path, [
        InspectionResult(image_path="part.png", final_result=FinalResult.OK, anomaly_score=0.123456789, inspection_mode="camera", timestamp="2026-12-07T12:00:00"),
        InspectionResult(image_path="other.png", final_result=FinalResult.NG, inspection_mode="image", error_message="test", timestamp="2026-12-07T12:01:00"),
    ])
    assert len(read_results(path)) == 2
    rows = read_results(path, result="OK", mode="Camera", search="PART")
    assert len(rows) == 1
    assert rows[0]["anomaly_score"] == 0.123456789
    assert read_results(path, errors_only=True)[0]["final_result"] == "NG"


def test_upgrade_keeps_existing_results_and_links_csv_rows(tmp_path):
    path = tmp_path / "inspection.sqlite3"
    save_results(path, [InspectionResult(image_path="part.png", final_result=FinalResult.OK)])
    with closing(connect(path)) as db, db:
        db.executescript("""
            ALTER TABLE legacy_results RENAME TO original;
            CREATE TABLE legacy_results AS SELECT * FROM original;
            DROP TABLE original;
            INSERT INTO legacy_sources VALUES ('history.csv', 1, 20);
            INSERT INTO legacy_results(source_path, source_row, row_data) VALUES ('history.csv', 0, '{}');
            PRAGMA user_version=1;
        """)
    initialize(path)
    initialize(path)
    assert read_results(path)[0]["image_name"] == "part.png"
    with closing(connect(path)) as db, db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 3
        assert db.execute("SELECT row_data FROM legacy_results").fetchone()[0] == "{}"
        with pytest.raises(sqlite3.IntegrityError):
            db.execute("INSERT INTO legacy_results(source_path, source_row, row_data) VALUES ('other', 0, '{}')")
        db.execute("DELETE FROM legacy_sources")
        assert db.execute("SELECT count(*) FROM legacy_results").fetchone()[0] == 0


def test_native_run_provenance_joins_multiple_results(tmp_path):
    path = tmp_path / "inspection.sqlite3"
    context = {
        "config_path": str(tmp_path / "job.yaml"),
        "config_snapshot": '{"project":{"name":"Example"}}',
        "reference_image_path": str(tmp_path / "empty.png"),
        "zones_path": str(tmp_path / "zones.json"),
        "model_path": str(tmp_path / "model.xml"),
        "camera_source": "GigE Vision 127.0.0.1",
    }
    save_results(path, [
        InspectionResult("first.png", FinalResult.OK, run_id="run-1"),
        InspectionResult("second.png", FinalResult.NO_PART, run_id="run-1"),
    ], context=context)

    rows, legacy = read_history(path)
    assert not legacy
    assert {row["image_name"] for row in rows} == {"first.png", "second.png"}
    for row in rows:
        assert {name: row[name] for name in context if name != "model_path"} == {
            name: value for name, value in context.items() if name != "model_path"
        }
        assert row["configured_model_path"] == context["model_path"]
    with closing(connect(path)) as db:
        assert db.execute("SELECT count(*) FROM runs").fetchone()[0] == 1
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []


def test_v2_history_upgrade_preserves_native_ids_and_nullable_context(tmp_path):
    path = tmp_path / "v2.sqlite3"
    schema_path = Path(__file__).resolve().parents[1] / "src/database/schema.sql"
    schema = schema_path.read_text(encoding="utf-8")
    schema = (schema[schema.index("CREATE TABLE IF NOT EXISTS results"):]
              .replace("run_id TEXT REFERENCES runs(run_id)", "run_id TEXT")
              .replace("PRAGMA user_version = 3", "PRAGMA user_version = 2"))
    with closing(connect(path)) as db, db:
        db.executescript(schema)
        db.executemany(
            "INSERT INTO results(id, run_id, image_name, image_path, final_result, anomaly_ran) VALUES (?, ?, ?, ?, ?, ?)",
            [(5, "old-batch", "a.png", "a.png", "OK", 1),
             (7, "old-batch", "b.png", "b.png", "NO_PART", 0),
             (10, None, "c.png", "c.png", "NG", 1)],
        )

    initialize(path)
    initialize(path)

    rows, _ = read_history(path)
    assert {row["id"] for row in rows} == {5, 7, 10}
    assert all(row["config_snapshot"] is None for row in rows)
    with closing(connect(path)) as db:
        assert [row[0] for row in db.execute("SELECT run_id FROM runs")] == ["old-batch"]
        assert db.execute("PRAGMA foreign_key_check").fetchall() == []
