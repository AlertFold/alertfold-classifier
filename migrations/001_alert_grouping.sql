-- Open and historical issues (each groups 1+ related alerts/logs)
CREATE TABLE IF NOT EXISTS issues (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    status          TEXT    NOT NULL DEFAULT 'open', -- 'open' | 'resolved'
    nature          TEXT    NOT NULL,                -- primary nature of the issue
    kind            TEXT    NOT NULL,
    centroid        BLOB    NOT NULL,                -- 128 x f32 LE (512 bytes), L2-normalized
    alert_count     INTEGER NOT NULL DEFAULT 1,      -- number of distinct alerts in centroid
    created_at      INTEGER NOT NULL,                -- unix timestamp (secs)
    last_seen_at    INTEGER NOT NULL                 -- unix timestamp (secs)
);

-- Individual deduplicated alerts linked to an issue
CREATE TABLE IF NOT EXISTS alerts (
    id              INTEGER PRIMARY KEY AUTOINCREMENT,
    issue_id        INTEGER NOT NULL REFERENCES issues(id) ON DELETE CASCADE,
    status          TEXT    NOT NULL DEFAULT 'firing', -- 'firing' | 'resolved'
    nature          TEXT    NOT NULL,
    kind            TEXT    NOT NULL,
    dedup_emb       BLOB    NOT NULL,                  -- 128 x f32 LE (512 bytes), L2-normalized
    raw_message     TEXT    NOT NULL,
    occurrences     INTEGER NOT NULL DEFAULT 1,
    first_seen_at   INTEGER NOT NULL,
    last_seen_at    INTEGER NOT NULL
);

-- Fast active-window scans (only recent open items are ever compared)
CREATE INDEX IF NOT EXISTS idx_alerts_active ON alerts(status, last_seen_at DESC);
CREATE INDEX IF NOT EXISTS idx_issues_open   ON issues(status, last_seen_at DESC);
