//! Two-stage deduplication and time-decayed centroid issue grouping over SQLite.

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
#[derive(Debug, Clone, PartialEq)]
pub struct CorrelatorConfig {
    pub dedup_threshold: f32,   // e.g. 0.6185 (calibrated on val_dedup_pairs)
    pub issue_threshold: f32,   // e.g. 0.3319 (calibrated on val_issue_pairs)
    pub dedup_window_secs: i64, // e.g. 3600 (1 hour)
    pub issue_window_secs: i64, // e.g. 900  (15 minutes)
    pub decay_per_min: f32,     // e.g. 0.005 (0.075 max penalty at 15 min)
}

impl CorrelatorConfig {
    pub fn from_manifest(
        manifest: &crate::Manifest,
        dedup_window_secs: i64,
        issue_window_secs: i64,
        decay_per_min: f32,
    ) -> Self {
        Self {
            dedup_threshold: manifest.dedup_threshold,
            issue_threshold: manifest.issue_threshold,
            dedup_window_secs,
            issue_window_secs,
            decay_per_min,
        }
    }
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
    for (i, &chunk) in bytes.as_chunks::<4>().0.iter().enumerate() {
        emb[i] = f32::from_le_bytes(chunk);
    }
    Some(emb)
}

/// The most similar recent alert with this status, over the threshold: id, issue and similarity.
fn closest_alert(
    conn: &Connection,
    cfg: &CorrelatorConfig,
    dedup_emb: &[f32; EMB_DIM],
    status: &str,
    cutoff: i64,
) -> Result<Option<(i64, i64, f32)>> {
    let mut stmt = conn.prepare_cached(
        "SELECT id, issue_id, dedup_emb
         FROM alerts
         WHERE status = ?1 AND last_seen_at >= ?2
         ORDER BY last_seen_at DESC
         LIMIT 500",
    )?;
    let rows = stmt.query_map(params![status, cutoff], |row| {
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
            let sim = dot_product(dedup_emb, &existing_emb);
            if sim >= cfg.dedup_threshold && best.is_none_or(|b| sim > b.2) {
                best = Some((alert_id, issue_id, sim));
            }
        }
    }
    Ok(best)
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
    // A firing alert goes first, also for a resolved event: a new resolution must close the alert
    // that is open, not repeat an older one that is closer. The resolved ones come after it, so
    // duplicate resolved notifications never open a new issue.
    let dedup_cutoff = now_secs - cfg.dedup_window_secs;
    let mut best_dedup = closest_alert(&tx, cfg, &inf.dedup_emb, "firing", dedup_cutoff)?;
    if best_dedup.is_none() && inf.is_resolved {
        best_dedup = closest_alert(&tx, cfg, &inf.dedup_emb, "resolved", dedup_cutoff)?;
    }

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

#[cfg(test)]
mod tests {
    use rusqlite::Connection;

    use super::{AlertInference, CorrelateDecision, CorrelatorConfig, EMB_DIM, ingest_alert};

    fn setup_db() -> Connection {
        let conn = match Connection::open_in_memory() {
            Ok(c) => c,
            Err(err) => panic!("open_in_memory failed: {err}"),
        };
        let schema = include_str!("../migrations/001_alert_grouping.sql");
        if let Err(err) = conn.execute_batch(schema) {
            panic!("schema failed: {err}");
        }
        conn
    }

    fn cfg() -> CorrelatorConfig {
        CorrelatorConfig {
            dedup_threshold: 0.88,
            issue_threshold: 0.68,
            dedup_window_secs: 3600,
            issue_window_secs: 900,
            decay_per_min: 0.005,
        }
    }

    fn unit_vec(dim_weights: &[(usize, f32)]) -> [f32; EMB_DIM] {
        let mut v = [0.0f32; EMB_DIM];
        let mut norm_sq = 0.0f32;
        for &(idx, w) in dim_weights {
            v[idx] = w;
            norm_sq += w * w;
        }
        let inv = 1.0 / norm_sq.sqrt().max(1e-9);
        for x in &mut v {
            *x *= inv;
        }
        v
    }

    fn make_inf(
        raw_message: &str,
        is_resolved: bool,
        dedup_emb: [f32; EMB_DIM],
        issue_emb: [f32; EMB_DIM],
    ) -> AlertInference {
        AlertInference {
            raw_message: raw_message.to_owned(),
            nature: "outage".to_owned(),
            kind: "down".to_owned(),
            is_resolved,
            dedup_emb,
            issue_emb,
        }
    }

    #[test]
    fn exact_repeat_deduplicates_into_same_alert_and_issue() {
        let mut conn = setup_db();
        let c = cfg();
        let e = unit_vec(&[(0, 1.0)]);

        let d1 = ingest_alert(&mut conn, &c, &make_inf("db down", false, e, e), 1000)
            .unwrap_or_else(|err| panic!("{err}"));
        let (a1, i1) = match d1 {
            CorrelateDecision::NewIssue { alert_id, issue_id } => (alert_id, issue_id),
            other => panic!("expected NewIssue, got {other:?}"),
        };

        let d2 = ingest_alert(&mut conn, &c, &make_inf("db down", false, e, e), 1060)
            .unwrap_or_else(|err| panic!("{err}"));
        match d2 {
            CorrelateDecision::Deduplicated {
                alert_id,
                issue_id,
                similarity,
            } => {
                assert_eq!(alert_id, a1);
                assert_eq!(issue_id, i1);
                assert!(similarity >= 0.999);
            }
            other => panic!("expected Deduplicated, got {other:?}"),
        }

        let occ: i64 = conn
            .query_row("SELECT occurrences FROM alerts WHERE id = ?1", [a1], |r| {
                r.get(0)
            })
            .unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(occ, 2);
    }

    #[test]
    fn firing_to_resolved_auto_resolves_and_duplicate_resolved_does_not_open_new_issue() {
        let mut conn = setup_db();
        let c = cfg();
        let dedup_fire = unit_vec(&[(0, 1.0)]);
        let dedup_res = unit_vec(&[(0, 0.95), (1, 0.312)]); // cos = 0.95 >= 0.88
        let issue = unit_vec(&[(2, 1.0)]);

        let (a1, i1) = match ingest_alert(
            &mut conn,
            &c,
            &make_inf("api down", false, dedup_fire, issue),
            1000,
        )
        .unwrap_or_else(|err| panic!("{err}"))
        {
            CorrelateDecision::NewIssue { alert_id, issue_id } => (alert_id, issue_id),
            other => panic!("expected NewIssue, got {other:?}"),
        };

        // First resolved folds into firing alert and auto-resolves parent issue.
        match ingest_alert(
            &mut conn,
            &c,
            &make_inf("api back", true, dedup_res, issue),
            1060,
        )
        .unwrap_or_else(|err| panic!("{err}"))
        {
            CorrelateDecision::Deduplicated {
                alert_id, issue_id, ..
            } => {
                assert_eq!(alert_id, a1);
                assert_eq!(issue_id, i1);
            }
            other => panic!("expected Deduplicated on resolve, got {other:?}"),
        }

        let issue_status: String = conn
            .query_row("SELECT status FROM issues WHERE id = ?1", [i1], |r| {
                r.get(0)
            })
            .unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(issue_status, "resolved");

        // Duplicate resolved must match existing resolved alert and NOT create a new issue.
        match ingest_alert(
            &mut conn,
            &c,
            &make_inf("api back", true, dedup_res, issue),
            1120,
        )
        .unwrap_or_else(|err| panic!("{err}"))
        {
            CorrelateDecision::Deduplicated {
                alert_id, issue_id, ..
            } => {
                assert_eq!(alert_id, a1);
                assert_eq!(issue_id, i1);
            }
            other => panic!("expected Deduplicated on duplicate resolve, got {other:?}"),
        }

        let issue_count: i64 = conn
            .query_row("SELECT COUNT(*) FROM issues", [], |r| r.get(0))
            .unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(issue_count, 1);
    }

    #[test]
    fn resolved_closes_the_firing_alert_before_a_closer_resolved_one() {
        let mut conn = setup_db();
        let c = cfg();
        let old = unit_vec(&[(0, 1.0)]);
        let refired = unit_vec(&[(0, 0.8), (1, 0.6)]); // cos with `old` = 0.8 < 0.88: another alert
        let resolution = unit_vec(&[(0, 0.95), (1, 0.312)]); // closer to `old`, over 0.88 with both
        let mut ingest = |resolved, dedup, now| {
            ingest_alert(
                &mut conn,
                &c,
                &make_inf("api", resolved, dedup, unit_vec(&[(now as usize % 7, 1.0)])),
                now,
            )
            .unwrap_or_else(|err| panic!("{err}"))
        };

        ingest(false, old, 1000);
        ingest(true, old, 1060);
        let CorrelateDecision::NewIssue {
            alert_id: open_alert,
            issue_id: open_issue,
        } = ingest(false, refired, 1123)
        else {
            panic!("expected NewIssue for the second alert");
        };

        match ingest(true, resolution, 1180) {
            CorrelateDecision::Deduplicated { alert_id, .. } => assert_eq!(alert_id, open_alert),
            other => panic!("expected Deduplicated, got {other:?}"),
        }
        let status: String = conn
            .query_row(
                "SELECT status FROM issues WHERE id = ?1",
                [open_issue],
                |r| r.get(0),
            )
            .unwrap_or_else(|err| panic!("{err}"));
        assert_eq!(status, "resolved");
    }

    #[test]
    fn time_decayed_centroid_groups_within_window_and_splits_past_window() {
        let mut conn = setup_db();
        let c = cfg();

        let d1 = unit_vec(&[(0, 1.0)]);
        let d2 = unit_vec(&[(1, 1.0)]);
        let d3 = unit_vec(&[(2, 1.0)]);
        let i1 = unit_vec(&[(10, 1.0)]);
        let i2 = unit_vec(&[(10, 0.72), (11, 0.694)]); // raw cos = 0.72; at 2 min -> 0.71 >= 0.68
        let i3 = unit_vec(&[(10, 0.72), (11, 0.694)]);

        let issue_1 = match ingest_alert(&mut conn, &c, &make_inf("redis oom", false, d1, i1), 1000)
            .unwrap_or_else(|err| panic!("{err}"))
        {
            CorrelateDecision::NewIssue { issue_id, .. } => issue_id,
            other => panic!("expected NewIssue, got {other:?}"),
        };

        // 2 minutes later: decayed score = 0.72 - 0.01 = 0.71 >= 0.68 -> groups into issue_1.
        match ingest_alert(&mut conn, &c, &make_inf("api 503", false, d2, i2), 1120)
            .unwrap_or_else(|err| panic!("{err}"))
        {
            CorrelateDecision::GroupedIntoIssue {
                issue_id, score, ..
            } => {
                assert_eq!(issue_id, issue_1);
                assert!(score >= c.issue_threshold);
            }
            other => panic!("expected GroupedIntoIssue, got {other:?}"),
        }

        // Past the 900s issue window: opens a brand-new issue.
        let issue_2 = match ingest_alert(
            &mut conn,
            &c,
            &make_inf("later api 503", false, d3, i3),
            2100,
        )
        .unwrap_or_else(|err| panic!("{err}"))
        {
            CorrelateDecision::NewIssue { issue_id, .. } => issue_id,
            other => panic!("expected NewIssue past window, got {other:?}"),
        };
        assert_ne!(issue_1, issue_2);
    }
}
