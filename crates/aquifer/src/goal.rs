// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;

use crate::{MemoryRecord, SearchHit};

const ENGLISH_FILLER: &str = "an and are as at be by for from has have how in is it of on or that the this to was were what when which with you your";
const RUSSIAN_FILLER: &str =
    "без бы во для до его ее её за из или как на не но об от по под при так то что это эту";

pub(crate) struct GoalEvidence(HashSet<String>);

impl GoalEvidence {
    pub(crate) fn new(goal: &str) -> Self {
        let mut terms = HashSet::new();
        for word in words(goal).map(str::to_lowercase) {
            if word.chars().count() > 1
                && word.chars().any(char::is_alphanumeric)
                && !ENGLISH_FILLER.split_whitespace().any(|term| term == word)
                && !RUSSIAN_FILLER.split_whitespace().any(|term| term == word)
            {
                terms.insert(word);
            }
        }
        Self(terms)
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.max_score() == 0
    }

    pub(crate) fn max_score(&self) -> usize {
        self.0.len()
    }

    pub(crate) fn score(&self, content: &str) -> Option<usize> {
        let mut matched = HashSet::new();
        for word in words(content).map(str::to_lowercase) {
            if let Some(term) = self.0.get(word.as_str()) {
                matched.insert(term);
            }
            if matched.len() == self.0.len() {
                break;
            }
        }
        let hits = matched.len();
        (hits > 0
            && (hits >= self.0.len().min(2) || matched.iter().any(|word| is_identifier(word))))
        .then_some(hits)
    }

    pub(crate) fn rank(&self, record: MemoryRecord) -> Option<SearchHit> {
        let score = self.score(&record.content)?;
        Some(SearchHit::keyword(record, score as f32))
    }
}

fn words(text: &str) -> impl Iterator<Item = &str> {
    text.split(|character: char| !character.is_alphanumeric() && character != '_')
        .filter(|word| !word.is_empty())
}

fn is_identifier(word: &str) -> bool {
    word.contains('_')
        || (word.chars().any(char::is_alphabetic) && word.chars().any(|c| c.is_ascii_digit()))
}
