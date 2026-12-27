// SPDX-License-Identifier: Apache-2.0

//! Utility-aware bounded soft-decay (§6.2) for retrieval ranking.
//!
//! [`retrieval_strength`] computes a per-record multiplier in `[0.3, 1.5]` from:
//! - **Exempt (`T3` / `immutable: true`)**: returns `1.0`.
//! - **Cold start (`access_count == 0`)**: returns `1.0`.
//! - **Active T1/T2**:
//!   - `dt = max(0.0, days_since_last_access)` (clamped against future clock skew).
//!   - Half-life `H = 7.0` (T1: `L0Raw`/`L1Atom`) or `30.0` (T2: `L2Scenario`).
//!   - `r = 2.0_f64.powf(-dt / H)`
//!   - `u = (0.05 * (1.0 + useful_count as f64).ln()).min(0.25)`
//!   - `f = (0.05 * feedback_down as f64).min(0.25)`
//!   - `decay_mult = (0.3 + 1.2 * r * (1.0 + u) - f).clamp(0.3, 1.5)`
//!
//! Crucially, `u` multiplies `r`, so an ancient unused record (`r -> 0`, even with huge
//! `useful_count`) stays near `0.3` and never saturates to `1.5`.
//!
//! The caller multiplies the stored similarity score by this value **without mutating** the record.

use chrono::{DateTime, Utc};

use crate::{MemoryRecord, MemoryTier, v2_ext::V2Ext};

/// T1 decay half-life in days (7 days).
pub const T1_HALF_LIFE_DAYS: f64 = 7.0;
/// T2 decay half-life in days (30 days).
pub const T2_HALF_LIFE_DAYS: f64 = 30.0;
/// §6.2 minimum bounded soft-decay multiplier.
pub const DECAY_FLOOR: f64 = 0.3;
/// §6.2 maximum bounded soft-decay multiplier.
pub const DECAY_CEIL: f64 = 1.5;

/// Configuration for retrieval-time utility-aware soft-decay.
#[derive(Debug, Clone, PartialEq)]
pub struct DecayConfig {
    /// Enable utility-aware re-ranking. When `false`, `retrieval_strength` always returns 1.0.
    pub decay_enabled: bool,

    /// Decay half-life in days for T2 records (default: 30 days).
    pub half_life_days: f32,

    /// Minimum retrieval strength (floor). Default: 0.3.
    pub floor: f32,

    /// Maximum retrieval strength (ceiling). Default: 1.5.
    pub access_boost: f32,
}

impl Default for DecayConfig {
    fn default() -> Self {
        Self {
            decay_enabled: true,
            half_life_days: T2_HALF_LIFE_DAYS as f32,
            floor: DECAY_FLOOR as f32,
            access_boost: DECAY_CEIL as f32,
        }
    }
}

/// Returns `true` if a record is exempt from soft decay (`T3` / `L3Project` or `immutable: true`).
pub fn is_decay_exempt(record: &MemoryRecord) -> bool {
    if record.tier == MemoryTier::L3Project {
        return true;
    }
    if record
        .metadata
        .get(crate::v2_ext::TRUST_TIER_METADATA_KEY)
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("t3"))
    {
        return true;
    }
    if record
        .metadata
        .get("immutable")
        .is_some_and(|v| v.trim().eq_ignore_ascii_case("true"))
    {
        return true;
    }
    V2Ext::from_metadata(&record.metadata)
        .ok()
        .flatten()
        .and_then(|ext| ext.immutable)
        .unwrap_or(false)
}

/// Returns the §6.2 half-life in days for active T1/T2 records.
pub fn half_life_days_for(record: &MemoryRecord, config: &DecayConfig) -> f64 {
    let t2_half_life = if config.half_life_days.is_finite() {
        (config.half_life_days as f64).max(1.0)
    } else {
        T2_HALF_LIFE_DAYS
    };
    if let Some(tier) = record.metadata.get(crate::v2_ext::TRUST_TIER_METADATA_KEY) {
        let trimmed = tier.trim();
        if trimmed.eq_ignore_ascii_case("t1") {
            return T1_HALF_LIFE_DAYS;
        }
        if trimmed.eq_ignore_ascii_case("t2") {
            return t2_half_life;
        }
    }
    match record.tier {
        MemoryTier::L0Raw | MemoryTier::L1Atom => T1_HALF_LIFE_DAYS,
        MemoryTier::L2Scenario | MemoryTier::L3Project => t2_half_life,
    }
}

/// Extract `feedback_down` count from `metadata["artesian.v2.ext"]`.
pub fn feedback_down_count(record: &MemoryRecord) -> u32 {
    V2Ext::from_metadata(&record.metadata)
        .ok()
        .flatten()
        .and_then(|ext| ext.feedback_down)
        .unwrap_or(0)
}

/// Compute non-negative days elapsed since `last_access`, clamping future clock skew to `0.0`.
pub fn clamped_days_since(last_access: Option<DateTime<Utc>>, now: DateTime<Utc>) -> f64 {
    let Some(last) = last_access else {
        return 0.0;
    };
    now.signed_duration_since(last).num_milliseconds().max(0) as f64 / 86_400_000.0
}

/// Compute the §6.2 bounded soft-decay retrieval multiplier for a record.
///
/// - Exempt (`T3` / `immutable: true`): returns `1.0`.
/// - Cold start (`access_count == 0`): returns `1.0`.
/// - Active T1/T2:
///   `decay_mult = (0.3 + 1.2 * r * (1.0 + u) - f).clamp(0.3, 1.5)`
///   where `r = 2^(-dt / H)`, `u = min(0.25, 0.05 * ln(1 + useful_count))`,
///   and `f = min(0.25, 0.05 * feedback_down)`.
pub fn retrieval_strength(record: &MemoryRecord, config: &DecayConfig, now: DateTime<Utc>) -> f32 {
    if !config.decay_enabled {
        return 1.0;
    }

    if is_decay_exempt(record) {
        return 1.0;
    }

    if record.access_count == 0 {
        return 1.0;
    }

    let dt = clamped_days_since(record.last_access, now);
    let half_life = half_life_days_for(record, config);
    let r = 2.0_f64.powf(-dt / half_life);
    let u = (0.05 * (1.0 + record.useful_count as f64).ln()).min(0.25);
    let f = (0.05 * feedback_down_count(record) as f64).min(0.25);

    let raw_floor = if config.floor.is_finite() {
        config.floor as f64
    } else {
        DECAY_FLOOR
    };
    let raw_ceil = if config.access_boost.is_finite() {
        config.access_boost as f64
    } else {
        DECAY_CEIL
    };
    let floor = raw_floor.clamp(DECAY_FLOOR, 1.0);
    let ceil = raw_ceil.clamp(1.0, DECAY_CEIL);
    let raw = 0.3 + 1.2 * r * (1.0 + u) - f;
    let clamped = if raw.is_finite() {
        raw.clamp(floor, ceil)
    } else {
        1.0_f64.clamp(floor, ceil)
    };
    clamped as f32
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use chrono::{Duration, Utc};

    use super::*;
    use crate::{
        MemoryId, MemoryTier,
        v2_ext::{FeedbackKind, record_feedback},
    };

    fn make_record(access_count: u32, last_access_days_ago: Option<f32>) -> MemoryRecord {
        let mut r = MemoryRecord::new(
            MemoryId::new("test"),
            "node:test",
            "content",
            Vec::new(),
            BTreeMap::new(),
            MemoryTier::L1Atom,
        );
        r.access_count = access_count;
        r.last_access = last_access_days_ago
            .map(|days| Utc::now() - Duration::seconds((days * 86_400.0) as i64));
        r
    }

    #[test]
    fn exempt_t3_and_immutable_return_one() {
        let now = Utc::now();
        let config = DecayConfig::default();

        let mut l3 = make_record(20, Some(3650.0));
        l3.tier = MemoryTier::L3Project;
        assert!((retrieval_strength(&l3, &config, now) - 1.0).abs() < 1e-6);

        let mut t3_meta = make_record(20, Some(3650.0));
        t3_meta
            .metadata
            .insert(crate::v2_ext::TRUST_TIER_METADATA_KEY.into(), "T3".into());
        assert!((retrieval_strength(&t3_meta, &config, now) - 1.0).abs() < 1e-6);

        let mut immutable = make_record(20, Some(3650.0));
        let ext = V2Ext {
            immutable: Some(true),
            ..Default::default()
        };
        ext.apply_to_metadata(&mut immutable.metadata).unwrap();
        assert!((retrieval_strength(&immutable, &config, now) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn cold_start_returns_one() {
        let now = Utc::now();
        let config = DecayConfig::default();
        assert!((retrieval_strength(&make_record(0, None), &config, now) - 1.0).abs() < 1e-6);
        assert!(
            (retrieval_strength(&make_record(0, Some(365.0)), &config, now) - 1.0).abs() < 1e-6
        );
        let mut useful_cold = make_record(0, Some(365.0));
        useful_cold.useful_count = 50;
        assert!((retrieval_strength(&useful_cold, &config, now) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn decay_disabled_returns_one() {
        let record = make_record(5, Some(365.0));
        let config = DecayConfig {
            decay_enabled: false,
            ..DecayConfig::default()
        };
        let strength = retrieval_strength(&record, &config, Utc::now());
        assert!((strength - 1.0).abs() < 1e-6);
    }

    #[test]
    fn future_clock_skew_clamped_to_zero_dt() {
        let now = Utc::now();
        let mut future = make_record(5, None);
        future.last_access = Some(now + Duration::days(30));
        let strength = retrieval_strength(&future, &DecayConfig::default(), now);
        // dt = 0 -> r = 1, u = 0, f = 0 -> 0.3 + 1.2 = 1.5
        assert!((strength - 1.5).abs() < 1e-5, "got {strength}");
    }

    #[test]
    fn ancient_record_with_huge_useful_count_never_saturates_to_1_5() {
        let now = Utc::now();
        let mut ancient = make_record(5, Some(3650.0));
        ancient.useful_count = 10_000;
        let strength = retrieval_strength(&ancient, &DecayConfig::default(), now);
        assert!(
            (0.3..0.31).contains(&strength),
            "ancient unused record with u=10000 must stay near 0.3, got {strength}"
        );
    }

    #[test]
    fn t1_and_t2_half_lives_differ() {
        let now = Utc::now();
        let config = DecayConfig::default();
        let mut t1 = make_record(3, Some(7.0));
        t1.tier = MemoryTier::L1Atom;
        t1.last_access = Some(now - Duration::days(7));
        let mut t2 = make_record(3, Some(7.0));
        t2.tier = MemoryTier::L2Scenario;
        t2.last_access = Some(now - Duration::days(7));

        let s1 = retrieval_strength(&t1, &config, now);
        let s2 = retrieval_strength(&t2, &config, now);
        // At dt=7d: T1 r=0.5 -> 0.3 + 0.6 = 0.9; T2 r=2^(-7/30)≈0.85 -> 0.3 + 1.02 ≈ 1.32
        assert!((s1 - 0.9).abs() < 1e-3, "T1 at 7d should be ~0.9, got {s1}");
        assert!(s2 > s1, "T2 ({s2}) should decay slower than T1 ({s1})");
    }

    #[test]
    fn feedback_down_reduces_strength_within_bounds() {
        let now = Utc::now();
        let config = DecayConfig::default();
        let mut baseline = make_record(5, Some(0.0));
        baseline.last_access = Some(now);
        let mut downvoted = baseline.clone();
        for _ in 0..4 {
            record_feedback(&mut downvoted.metadata, FeedbackKind::Down, None).unwrap();
        }
        let s_base = retrieval_strength(&baseline, &config, now);
        let s_down = retrieval_strength(&downvoted, &config, now);
        assert!(
            s_down < s_base,
            "feedback_down should lower multiplier: base={s_base}, down={s_down}"
        );
        // 4 downvotes => f = 0.20 => 1.5 - 0.20 = 1.30
        assert!((s_down - 1.30).abs() < 1e-4, "expected ~1.30, got {s_down}");

        // Huge downvotes saturate f at 0.25 and stay within [0.3, 1.5].
        let mut heavy = make_record(5, Some(3650.0));
        for _ in 0..20 {
            record_feedback(&mut heavy.metadata, FeedbackKind::Down, None).unwrap();
        }
        let s_heavy = retrieval_strength(&heavy, &config, now);
        assert!(
            (s_heavy - 0.3).abs() < 1e-6,
            "floor must hold at 0.3, got {s_heavy}"
        );
    }

    #[test]
    fn stale_downranks_vs_fresh_same_base_score() {
        let now = Utc::now();
        let stale = make_record(2, Some(120.0));
        let fresh = make_record(5, Some(1.0));
        let config = DecayConfig::default();

        let s_stale = 0.9 * retrieval_strength(&stale, &config, now);
        let s_fresh = 0.9 * retrieval_strength(&fresh, &config, now);
        assert!(
            s_fresh > s_stale,
            "fresh record (score={s_fresh:.3}) should outrank stale (score={s_stale:.3})"
        );
    }
}
