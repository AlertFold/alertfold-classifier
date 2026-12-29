//! Two-stage deduplication and time-decayed centroid issue grouping over SQLite.
//!
//! Ready to wire into `src/lib.rs` once `rusqlite` is added to `Cargo.toml`.

use rusqlite::{Connection, Result, params};

pub const EMB_DIM: usize = 128;
pub const EMB_BYTES: usize = EMB_DIM * 4;
const CENTROID_EMA_COUNT_CAP: i64 = 20;
const CENTROID_EMA_ALPHA: f32 = 0.05;

/// Output from a single ONNX Runtime (`ort`) forward pass (with 22->7 nature rollup).
pub struct AlertInference {
    pub raw_message: String,
    pub nature: String,
    pub kind: String,
    pub is_resolved: bool,
    pub dedup_emb: [f32; EMB_DIM], // L2-normalized
    pub issue_emb: [f32; EMB_DIM], // L2-normalized
}

/// Loaded from `manifest.json` + AlertFold runtime config.
pub struct CorrelatorConfig {
    pub dedup_threshold: f32,   // e.g. 0.88 (calibrated on val_dedup_pairs)
    pub issue_threshold: f32,   // e.g. 0.68 (calibrated on val_issue_pairs)
    pub dedup_window_secs: i64, // e.g. 3600 (1 hour)
    pub issue_window_secs: i64, // e.g. 900  (15 minutes)
    pub decay_per_min: f32,     // e.g. 0.005 (0.075 max penalty at 15 min)
}

#[derive(Debug)]
pub enum CorrelateDecision {
    /// Folded into an existing alert (repeat or Firing <-> Resolved match).
    Deduplicated {
        alert_id: i64,
        issue_id: i64,
        similarity: f32,
    },
    /// New distinct alert attached to an existing open issue.
    GroupedIntoIssue {
        alert_id: i64,
        issue_id: i64,
        score: f32,
    },
    /// No match; opened a brand-new issue.
    NewIssue { alert_id: i64, issue_id: i64 },
}

#[inline]
pub fn dot_product(a: &[f32; EMB_DIM], b: &[f32; EMB_DIM]) -> f32 {
    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()
}

/// Running mean update on the unit hypersphere; switches to a gentle EMA once
/// `prev_count >= CENTROID_EMA_COUNT_CAP` so long-running issues adapt without drifting.
pub fn update_centroid(centroid: &mut [f32; EMB_DIM], new_emb: &[f32; EMB_DIM], prev_count: i64) {
    let mut norm_sq = 0.0f32;
    if prev_count >= CENTROID_EMA_COUNT_CAP {
        let keep = 1.0 - CENTROID_EMA_ALPHA;
        for i in 0..EMB_DIM {
            let v = centroid[i] * keep + new_emb[i] * CENTROID_EMA_ALPHA;
            centroid[i] = v;
            norm_sq += v * v;
        }
    } else {
        let n = prev_count.max(1) as f32;
        let denom = n + 1.0;
        for i in 0..EMB_DIM {
            let v = (centroid[i] * n + new_emb[i]) / denom;
            centroid[i] = v;
            norm_sq += v * v;
        }
    }

    let inv_norm = 1.0 / norm_sq.sqrt().max(1e-9);
    for v in centroid.iter_mut() {
        *v *= inv_norm;
    }
}

pub fn emb_to_bytes(emb: &[f32; EMB_DIM]) -> [u8; EMB_BYTES] {
    let mut buf = [0u8; EMB_BYTES];
    for (i, &val) in emb.iter().enumerate() {
        buf[i * 4..(i + 1) * 4].copy_from_slice(&val.to_le_bytes());
    }
    buf
}

pub fn bytes_to_emb(bytes: &[u8]) -> Option<[f32; EMB_DIM]> {
    if bytes.len() != EMB_BYTES {
        return None;
    }
    let mut emb = [0.0f32; EMB_DIM];
    for (i, chunk) in bytes.chunks_exact(4).enumerate() {
        emb[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    Some(emb)
}

/// Two-stage ingestion: Stage 1 dedup (`dedup_emb`) -> Stage 2 centroid grouping (`issue_emb`).
pub fn ingest_alert(
    conn: &mut Connection,
    cfg: &CorrelatorConfig,
    inf: &AlertInference,
    now_secs: i64,
) -> Result<CorrelateDecision> {
    let tx = conn.transaction()?;

    // Stage 1: Exact / Firing <-> Resolved deduplication (`dedup_emb`).
    // When a resolved event arrives, match both firing and recently resolved alerts
    // so duplicate resolved notifications never open a new issue.
    let dedup_cutoff = now_secs - cfg.dedup_window_secs;
    let best_dedup: Option<(i64, i64, f32)> = {
        let sql = if inf.is_resolved {
            "SELECT id, issue_id, dedup_emb
             FROM alerts
             WHERE status IN ('firing', 'resolved') AND last_seen_at >= ?1
             ORDER BY last_seen_at DESC
             LIMIT 500"
        } else {
            "SELECT id, issue_id, dedup_emb
             FROM alerts
             WHERE status = 'firing' AND last_seen_at >= ?1
             ORDER BY last_seen_at DESC
             LIMIT 500"
        };
        let mut stmt = tx.prepare_cached(sql)?;
        let rows = stmt.query_map(params![dedup_cutoff], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, i64>(1)?,
                row.get::<_, Vec<u8>>(2)?,
            ))
        })?;

        let mut best: Option<(i64, i64, f32)> = None;
        for row in rows {
            let (alert_id, issue_id, blob) = row?;
            if let Some(existing_emb) = bytes_to_emb(&blob) {
                let sim = dot_product(&inf.dedup_emb, &existing_emb);
                if sim >= cfg.dedup_threshold && best.is_none_or(|b| sim > b.2) {
                    best = Some((alert_id, issue_id, sim));
                }
            }
        }
        best
    };

    if let Some((alert_id, issue_id, similarity)) = best_dedup {
        let new_status = if inf.is_resolved {
            "resolved"
        } else {
            "firing"
        };
        tx.execute(
            "UPDATE alerts
             SET occurrences = occurrences + 1, last_seen_at = ?1, status = ?2
             WHERE id = ?3",
            params![now_secs, new_status, alert_id],
        )?;
        tx.execute(
            "UPDATE issues SET last_seen_at = ?1 WHERE id = ?2",
            params![now_secs, issue_id],
        )?;

        // Auto-resolve parent issue when no firing alerts remain attached to it.
        if inf.is_resolved {
            let remaining: i64 = tx.query_row(
                "SELECT COUNT(*) FROM alerts WHERE issue_id = ?1 AND status = 'firing'",
                params![issue_id],
                |row| row.get(0),
            )?;
            if remaining == 0 {
                tx.execute(
                    "UPDATE issues SET status = 'resolved' WHERE id = ?1",
                    params![issue_id],
                )?;
            }
        }

        tx.commit()?;
        return Ok(CorrelateDecision::Deduplicated {
            alert_id,
            issue_id,
            similarity,
        });
    }

    // Stage 2: Time-decayed centroid issue grouping (`issue_emb`).
    let issue_cutoff = now_secs - cfg.issue_window_secs;
    let best_issue: Option<(i64, [f32; EMB_DIM], i64, f32)> = {
        let mut stmt = tx.prepare_cached(
            "SELECT id, centroid, alert_count, last_seen_at
             FROM issues
             WHERE status = 'open' AND last_seen_at >= ?1
             ORDER BY last_seen_at DESC
             LIMIT 250",
        )?;
        let rows = stmt.query_map(params![issue_cutoff], |row| {
            Ok((
                row.get::<_, i64>(0)?,
                row.get::<_, Vec<u8>>(1)?,
                row.get::<_, i64>(2)?,
                row.get::<_, i64>(3)?,
            ))
        })?;

        let mut best: Option<(i64, [f32; EMB_DIM], i64, f32)> = None;
        for row in rows {
            let (issue_id, blob, count, last_seen) = row?;
            if let Some(centroid) = bytes_to_emb(&blob) {
                let raw_sim = dot_product(&inf.issue_emb, &centroid);
                let age_mins = ((now_secs - last_seen).max(0) as f32) / 60.0;
                let decayed_score = raw_sim - (cfg.decay_per_min * age_mins);
                if decayed_score >= cfg.issue_threshold && best.is_none_or(|b| decayed_score > b.3)
                {
                    best = Some((issue_id, centroid, count, decayed_score));
                }
            }
        }
        best
    };

    let dedup_blob = emb_to_bytes(&inf.dedup_emb);
    let alert_status = if inf.is_resolved {
        "resolved"
    } else {
        "firing"
    };

    if let Some((issue_id, mut centroid, alert_count, score)) = best_issue {
        update_centroid(&mut centroid, &inf.issue_emb, alert_count);
        let centroid_blob = emb_to_bytes(&centroid);

        tx.execute(
            "UPDATE issues
             SET centroid = ?1, alert_count = alert_count + 1, last_seen_at = ?2
             WHERE id = ?3",
            params![centroid_blob.as_slice(), now_secs, issue_id],
        )?;
        tx.execute(
            "INSERT INTO alerts
             (issue_id, status, nature, kind, dedup_emb, raw_message, first_seen_at, last_seen_at)
             VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
            params![
                issue_id,
                alert_status,
                inf.nature,
                inf.kind,
                dedup_blob.as_slice(),
                inf.raw_message,
                now_secs
            ],
        )?;
        let alert_id = tx.last_insert_rowid();
        tx.commit()?;
        return Ok(CorrelateDecision::GroupedIntoIssue {
            alert_id,
            issue_id,
            score,
        });
    }

    // Stage 3: Open new issue.
    let issue_blob = emb_to_bytes(&inf.issue_emb);
    let issue_status = if inf.is_resolved { "resolved" } else { "open" };
    tx.execute(
        "INSERT INTO issues (status, nature, kind, centroid, alert_count, created_at, last_seen_at)
         VALUES (?1, ?2, ?3, ?4, 1, ?5, ?5)",
        params![
            issue_status,
            inf.nature,
            inf.kind,
            issue_blob.as_slice(),
            now_secs
        ],
    )?;
    let issue_id = tx.last_insert_rowid();

    tx.execute(
        "INSERT INTO alerts
         (issue_id, status, nature, kind, dedup_emb, raw_message, first_seen_at, last_seen_at)
         VALUES (?1, ?2, ?3, ?4, ?5, ?6, ?7, ?7)",
        params![
            issue_id,
            alert_status,
            inf.nature,
            inf.kind,
            dedup_blob.as_slice(),
            inf.raw_message,
            now_secs
        ],
    )?;
    let alert_id = tx.last_insert_rowid();
    tx.commit()?;

    Ok(CorrelateDecision::NewIssue { alert_id, issue_id })
}
