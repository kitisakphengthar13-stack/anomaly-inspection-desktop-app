CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY NOT NULL,
    config_path TEXT,
    config_snapshot TEXT,
    reference_image_path TEXT,
    zones_path TEXT,
    model_path TEXT,
    camera_source TEXT
);

CREATE TABLE IF NOT EXISTS results (
    id INTEGER PRIMARY KEY,
    run_id TEXT REFERENCES runs(run_id),
    timestamp TEXT,
    inspection_job TEXT,
    inspection_job_slug TEXT,
    inspection_mode TEXT,
    image_name TEXT NOT NULL,
    image_path TEXT NOT NULL,
    final_result TEXT NOT NULL CHECK(final_result IN ('OK','NG','NO_PART','ERROR')),
    presence_status TEXT,
    foreground_ratio REAL,
    mean_diff REAL,
    largest_blob_area REAL,
    changed_pixel_count INTEGER,
    zone_pixel_count INTEGER,
    anomaly_ran INTEGER NOT NULL,
    anomaly_backend TEXT,
    anomaly_pred_label INTEGER,
    anomaly_score REAL,
    fallback_anomaly_threshold REAL,
    anomaly_model_path TEXT,
    annotated_image_path TEXT,
    heatmap_path TEXT,
    presence_mask_path TEXT,
    presence_time_ms REAL,
    anomaly_time_ms REAL,
    total_time_ms REAL,
    error_message TEXT
);
CREATE INDEX IF NOT EXISTS results_timestamp_idx ON results(timestamp);
CREATE INDEX IF NOT EXISTS results_status_mode_idx ON results(final_result, inspection_mode, timestamp);
CREATE INDEX IF NOT EXISTS results_mode_time_idx ON results(inspection_mode, timestamp);


CREATE TABLE IF NOT EXISTS legacy_sources (
    path TEXT PRIMARY KEY,
    mtime_ns INTEGER NOT NULL,
    size INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS legacy_results (
    source_path TEXT NOT NULL REFERENCES legacy_sources(path) ON DELETE CASCADE,
    source_row INTEGER NOT NULL CHECK(source_row >= 0),
    timestamp TEXT,
    run_id TEXT,
    image_path TEXT,
    image_name TEXT,
    final_result TEXT,
    inspection_mode TEXT,
    error_message TEXT,
    row_data TEXT NOT NULL,
    PRIMARY KEY(source_path, source_row)
);
CREATE INDEX IF NOT EXISTS legacy_results_filter_idx
    ON legacy_results(final_result, inspection_mode, timestamp);
CREATE INDEX IF NOT EXISTS results_identity_idx
    ON results(run_id, image_path, timestamp);

PRAGMA user_version = 3;
