// SPDX-License-Identifier: Apache-2.0

use std::collections::HashMap;

use crate::{RrfOptions, SearchHit, SearchSource};

pub fn reciprocal_rank_fusion(channels: &[Vec<SearchHit>], options: RrfOptions) -> Vec<SearchHit> {
    fuse_channels(channels, options, false)
}

#[optimize(speed)]
pub(crate) fn fuse_channels(
    channels: &[Vec<SearchHit>],
    options: RrfOptions,
    prefer_keyword: bool,
) -> Vec<SearchHit> {
    let rank_constant = if options.rank_constant.is_finite() {
        options.rank_constant.max(0.0)
    } else {
        60.0
    };
    let capacity = channels.iter().map(Vec::len).sum();
    let mut merged: HashMap<&str, (&SearchHit, f32, bool)> = HashMap::with_capacity(capacity);

    for (channel_index, channel) in channels.iter().enumerate() {
        // The caller passes text results first. Other signals may also use the Keyword label.
        let keyword_match = prefer_keyword && channel_index == 0;
        for (rank, hit) in channel.iter().enumerate() {
            let score = 1.0 / (rank_constant + rank as f32 + 1.0);
            merged
                .entry(hit.record.node_id.as_str())
                .and_modify(|(_, existing_score, has_keyword_match)| {
                    *existing_score += score;
                    *has_keyword_match |= keyword_match;
                })
                .or_insert((hit, score, keyword_match));
        }
    }

    let mut hits = merged.into_values().collect::<Vec<_>>();
    hits.sort_by(
        |(left, left_score, left_keyword), (right, right_score, right_keyword)| {
            right_score
                .total_cmp(left_score)
                .then_with(|| right_keyword.cmp(left_keyword))
                .then_with(|| left.record.node_id.cmp(&right.record.node_id))
        },
    );
    hits.truncate(options.limit);
    hits.into_iter()
        .map(|(hit, score, _)| {
            let mut hit = hit.clone();
            hit.score = score;
            hit.source = SearchSource::Hybrid;
            hit
        })
        .collect()
}
