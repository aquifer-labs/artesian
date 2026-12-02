// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use crate::{RrfOptions, SearchHit, SearchSource};

pub fn reciprocal_rank_fusion(channels: &[Vec<SearchHit>], options: RrfOptions) -> Vec<SearchHit> {
    fuse_channels(channels, options, false)
}

pub(crate) fn fuse_channels(
    channels: &[Vec<SearchHit>],
    options: RrfOptions,
    prefer_keyword: bool,
) -> Vec<SearchHit> {
    let mut merged: BTreeMap<String, (SearchHit, f32, bool)> = BTreeMap::new();

    for (channel_index, channel) in channels.iter().enumerate() {
        // The caller passes text results first. Other signals may also use the Keyword label.
        let keyword_match = prefer_keyword && channel_index == 0;
        for (rank, hit) in channel.iter().enumerate() {
            let score = 1.0 / (options.rank_constant + rank as f32 + 1.0);
            merged
                .entry(hit.record.node_id.clone())
                .and_modify(|(_, existing_score, has_keyword_match)| {
                    *existing_score += score;
                    *has_keyword_match |= keyword_match;
                })
                .or_insert_with(|| (hit.clone(), score, keyword_match));
        }
    }

    let mut hits = merged.into_values().collect::<Vec<_>>();
    hits.sort_by(
        |(left, left_score, left_keyword), (right, right_score, right_keyword)| {
            right_score
                .partial_cmp(left_score)
                .map(|order| order.then_with(|| right_keyword.cmp(left_keyword)))
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| left.record.node_id.cmp(&right.record.node_id))
        },
    );
    hits.truncate(options.limit);
    hits.into_iter()
        .map(|(mut hit, score, _)| {
            hit.score = score;
            hit.source = SearchSource::Hybrid;
            hit
        })
        .collect()
}
