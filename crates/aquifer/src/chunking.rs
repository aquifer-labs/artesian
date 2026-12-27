// SPDX-License-Identifier: Apache-2.0

//! Deterministic, structure-aware recursive chunking.
//!
//! Long records are split into bounded, coherent chunks so retrieval returns a
//! small relevant slice (top-k chunks) instead of whole documents — the
//! standard RAG granularity (cf. recursive character splitting). Splitting is
//! deterministic and requires no LLM, preserving Artesian's zero-cost local
//! default. Boundaries are tried in order — markdown headings, blank lines,
//! line breaks, sentences, then words — so a chunk stays semantically coherent;
//! a small overlap carries context across chunk boundaries.

/// Chunking bounds. `max_chars` ≈ 4× the target token count (~400 tokens here).
#[derive(Debug, Clone, Copy)]
pub struct ChunkConfig {
    pub max_chars: usize,
    pub overlap_chars: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_chars: 1_600,
            overlap_chars: 200,
        }
    }
}

/// One produced chunk: its text, its 1-based index, and the nearest heading.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Chunk {
    pub content: String,
    pub index: usize,
    pub heading: Option<String>,
}

/// One produced chunk together with exact reconstruction metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ChunkPiece {
    pub chunk: Chunk,
    pub overlap_chars: usize,
    pub sep: &'static str,
}

pub(crate) const CHUNK_OVERLAP_KEY: &str = "chunk_overlap";
pub(crate) const CHUNK_SEP_KEY: &str = "chunk_sep";

const SEPARATORS: &[&str] = &["\n\n", "\n", ". ", " "];

/// Split `content` into bounded, coherent chunks. Content already within
/// `max_chars` returns a single chunk unchanged.
pub fn chunk_text(content: &str, cfg: &ChunkConfig) -> Vec<Chunk> {
    chunk_text_with_metadata(content, cfg)
        .into_iter()
        .map(|piece| piece.chunk)
        .collect()
}

/// Split `content` into bounded chunks along with the exact overlap character count
/// carried into each chunk from its predecessor (`0` for the first chunk or whenever
/// overlap was shrunk/dropped to keep chunks within `max_chars`).
#[allow(dead_code)]
pub(crate) fn chunk_text_with_overlaps(content: &str, cfg: &ChunkConfig) -> Vec<(Chunk, usize)> {
    chunk_text_with_metadata(content, cfg)
        .into_iter()
        .map(|piece| (piece.chunk, piece.overlap_chars))
        .collect()
}

/// Split `content` into bounded chunks along with both exact carried overlap count
/// and inter-chunk separator (`""` for mid-token hard splits, `" "` for whitespace/
/// separator splits, `"\n\n"` across markdown sections).
pub(crate) fn chunk_text_with_metadata(content: &str, cfg: &ChunkConfig) -> Vec<ChunkPiece> {
    let max_chars = cfg.max_chars.max(1);
    let overlap = cfg.overlap_chars.min(max_chars / 2);

    let mut chunks = Vec::new();
    for (section_idx, (heading, body)) in markdown_sections(content).into_iter().enumerate() {
        let pieces =
            recursive_split_with_sep(&body, max_chars, if section_idx == 0 { "" } else { "\n\n" });
        for (text, carried, sep) in merge_with_overlap(pieces, max_chars, overlap) {
            chunks.push(ChunkPiece {
                chunk: Chunk {
                    content: text,
                    index: chunks.len() + 1,
                    heading: heading.clone(),
                },
                overlap_chars: carried,
                sep,
            });
        }
    }
    if chunks.is_empty() {
        let bounded = if content.chars().count() > max_chars {
            content.chars().take(max_chars).collect()
        } else {
            content.to_string()
        };
        chunks.push(ChunkPiece {
            chunk: Chunk {
                content: bounded,
                index: 1,
                heading: None,
            },
            overlap_chars: 0,
            sep: "",
        });
    }
    chunks
}

/// Split into `(heading, body)` sections at markdown headings, keeping the
/// heading line inside its body so context is not lost.
fn markdown_sections(text: &str) -> Vec<(Option<String>, String)> {
    let mut sections: Vec<(Option<String>, String)> = Vec::new();
    let mut heading: Option<String> = None;
    let mut current: Vec<&str> = Vec::new();
    for line in text.lines() {
        if is_heading(line) {
            if !current.is_empty() {
                sections.push((heading.take(), current.join("\n")));
                current.clear();
            }
            heading = Some(line.trim_start_matches('#').trim().to_string());
        }
        current.push(line);
    }
    if !current.is_empty() {
        sections.push((heading, current.join("\n")));
    }
    sections
        .into_iter()
        .filter(|(_, body)| !body.trim().is_empty())
        .collect()
}

fn is_heading(line: &str) -> bool {
    let rest = line.trim_start_matches('#');
    rest.len() < line.len() && rest.starts_with(' ')
}

/// Recursively split `text` until every piece is within `max_chars`, trying each
/// separator in turn and falling back to a hard char window.
/// Returns `(piece, preceding_sep)` pairs so callers can reconstruct mid-token
/// hard splits (`""`) without inserting artificial spaces.
fn recursive_split_with_sep(
    text: &str,
    max_chars: usize,
    first_sep: &'static str,
) -> Vec<(String, &'static str)> {
    if char_len(text) <= max_chars {
        return vec![(text.to_string(), first_sep)];
    }
    for sep in SEPARATORS {
        if text.contains(sep) {
            let mut out = Vec::new();
            let mut next_sep = first_sep;
            for part in text.split(sep) {
                if char_len(part) <= max_chars {
                    if !part.trim().is_empty() {
                        out.push((part.to_string(), next_sep));
                        next_sep = " ";
                    }
                } else {
                    let sub = recursive_split_with_sep(part, max_chars, next_sep);
                    if !sub.is_empty() {
                        out.extend(sub);
                        next_sep = " ";
                    }
                }
            }
            return out;
        }
    }
    // No separator helps (e.g. one very long token): hard char windows with empty separator.
    let chars: Vec<char> = text.chars().collect();
    chars
        .chunks(max_chars)
        .enumerate()
        .map(|(i, window)| {
            let sep = if i == 0 { first_sep } else { "" };
            (window.iter().collect(), sep)
        })
        .collect()
}

#[cfg(feature = "vector")]
fn recursive_split(text: &str, max_chars: usize) -> Vec<String> {
    recursive_split_with_sep(text, max_chars, "")
        .into_iter()
        .map(|(piece, _)| piece)
        .collect()
}

/// Greedily pack pieces into chunks up to `max_chars`, seeding each new chunk
/// with the tail `overlap` characters of the previous one for continuity.
/// Returns `(chunk_text, carried_overlap_chars, preceding_sep)` so reconstruction
/// never strips genuine repeated content or inserts spaces into mid-token splits.
fn merge_with_overlap(
    pieces: Vec<(String, &'static str)>,
    max_chars: usize,
    overlap: usize,
) -> Vec<(String, usize, &'static str)> {
    let mut chunks: Vec<(String, usize, &'static str)> = Vec::new();
    let mut current = String::new();
    let mut current_overlap = 0usize;
    let mut current_sep: &'static str = "";
    for (piece, piece_sep) in pieces {
        let piece = piece.trim();
        if piece.is_empty() {
            continue;
        }
        let piece_len = char_len(piece);
        let joined = if current.is_empty() { 0 } else { 1 };
        if !current.is_empty() && char_len(&current) + joined + piece_len > max_chars {
            let finished = std::mem::take(&mut current);
            chunks.push((finished.clone(), current_overlap, current_sep));
            current_overlap = 0;
            current_sep = piece_sep;
            if overlap > 0 && !piece_sep.is_empty() {
                // Shrink or drop overlap so the next chunk never exceeds `max_chars`.
                let max_overlap = max_chars.saturating_sub(piece_len + 1);
                let effective_overlap = overlap.min(max_overlap);
                if effective_overlap > 0 {
                    let candidate = tail(&finished, effective_overlap);
                    if !candidate.trim().is_empty() {
                        current_overlap = char_len(&candidate);
                        current = candidate;
                    }
                }
            }
        } else if current.is_empty() {
            current_sep = piece_sep;
        }
        if !current.is_empty() {
            current.push(' ');
        }
        current.push_str(piece);
    }
    if !current.trim().is_empty() {
        chunks.push((current.trim().to_string(), current_overlap, current_sep));
    }
    chunks
}

/// Reconstruct text from an ordered slice of sibling chunk records using exact persisted
/// `chunk_overlap` and `chunk_sep` metadata when present, falling back cleanly for legacy chunks.
pub(crate) fn stitch_chunks(chunks: &[crate::MemoryRecord], default_overlap: usize) -> String {
    let mut out = String::new();
    for record in chunks {
        if out.is_empty() {
            out.push_str(&record.content);
            continue;
        }
        if record.content.is_empty() {
            continue;
        }
        match record
            .metadata
            .get(CHUNK_OVERLAP_KEY)
            .and_then(|v| v.parse::<usize>().ok())
        {
            Some(0) => {
                if let Some(sep) = record.metadata.get(CHUNK_SEP_KEY) {
                    if !sep.is_empty()
                        && !out.ends_with(char::is_whitespace)
                        && !record.content.starts_with(char::is_whitespace)
                    {
                        out.push_str(sep);
                    }
                } else {
                    append_disjoint_separator(&mut out, &record.content);
                }
                out.push_str(&record.content);
            }
            Some(k) => {
                let prefix_end = record
                    .content
                    .char_indices()
                    .nth(k)
                    .map_or(record.content.len(), |(idx, _)| idx);
                let prefix = &record.content[..prefix_end];
                if out.ends_with(prefix) {
                    out.push_str(&record.content[prefix_end..]);
                } else {
                    append_with_overlap(&mut out, &record.content, k);
                }
            }
            None => {
                append_with_overlap(&mut out, &record.content, default_overlap);
            }
        }
    }
    out
}

/// Pre-upgrade chunker kept strictly for read-only replay verification of revisions
/// written before overlap capping was enforced.
#[cfg(feature = "vector")]
pub(crate) fn chunk_text_legacy_overlap(content: &str, cfg: &ChunkConfig) -> Vec<Chunk> {
    let max_chars = cfg.max_chars.max(1);
    let overlap = cfg.overlap_chars.min(max_chars / 2);

    let mut chunks = Vec::new();
    for (heading, body) in markdown_sections(content) {
        let pieces = recursive_split(&body, max_chars);
        let mut current = String::new();
        for piece in pieces {
            let piece = piece.trim();
            if piece.is_empty() {
                continue;
            }
            let joined = if current.is_empty() { 0 } else { 1 };
            if !current.is_empty() && char_len(&current) + joined + char_len(piece) > max_chars {
                let finished = std::mem::take(&mut current);
                if overlap > 0 {
                    current = tail(&finished, overlap);
                }
                chunks.push(Chunk {
                    content: finished,
                    index: chunks.len() + 1,
                    heading: heading.clone(),
                });
            }
            if !current.is_empty() {
                current.push(' ');
            }
            current.push_str(piece);
        }
        if !current.trim().is_empty() {
            chunks.push(Chunk {
                content: current.trim().to_string(),
                index: chunks.len() + 1,
                heading: heading.clone(),
            });
        }
    }
    if chunks.is_empty() {
        chunks.push(Chunk {
            content: content.to_string(),
            index: 1,
            heading: None,
        });
    }
    chunks
}

fn char_len(s: &str) -> usize {
    s.chars().count()
}

fn tail(s: &str, n: usize) -> String {
    let chars: Vec<char> = s.chars().collect();
    let start = chars.len().saturating_sub(n);
    chars[start..].iter().collect()
}

/// Append `next` to `acc`, stripping the longest suffix of `acc` matching a
/// prefix of `next` (up to `max_overlap` characters) without heap allocations
/// for typical overlap sizes.
pub(crate) fn append_with_overlap(acc: &mut String, next: &str, max_overlap: usize) {
    if acc.is_empty() {
        acc.push_str(next);
        return;
    }
    if next.is_empty() {
        return;
    }
    let best_byte_len = if max_overlap == 0 {
        0
    } else {
        let mut head_chars = 0usize;
        let mut head_end = next.len();
        for (idx, _) in next.char_indices() {
            if head_chars == max_overlap {
                head_end = idx;
                break;
            }
            head_chars += 1;
        }
        let head = &next[..head_end];
        let tail_start = acc
            .char_indices()
            .rev()
            .nth(head_chars.saturating_sub(1))
            .map_or(0, |(idx, _)| idx);
        let tail = &acc[tail_start..];
        longest_overlap_bytes(head.as_bytes(), tail.as_bytes())
    };
    let rest = &next[best_byte_len..];
    if best_byte_len == 0 && !rest.is_empty() {
        append_disjoint_separator(acc, rest);
    }
    acc.push_str(rest);
}

/// Longest prefix of `head` that equals a suffix of `tail`.
///
/// Since callers pass valid UTF-8 byte slices and UTF-8 continuation bytes
/// (`0x80..=0xBF`) are disjoint from leading bytes, any matched prefix/suffix
/// is guaranteed to begin and end on valid UTF-8 character boundaries.
fn longest_overlap_bytes(head: &[u8], tail: &[u8]) -> usize {
    let n = head.len().min(tail.len());
    if n == 0 {
        return 0;
    }
    let head = &head[..n];
    let tail = &tail[tail.len() - n..];
    if n <= 1024 {
        let mut lps = [0u16; 1024];
        kmp_overlap_u16(head, tail, &mut lps[..n])
    } else {
        kmp_overlap_usize(head, tail)
    }
}

fn kmp_overlap_u16(head: &[u8], tail: &[u8], lps: &mut [u16]) -> usize {
    let mut len = 0usize;
    for i in 1..head.len() {
        while len > 0 && head[i] != head[len] {
            len = usize::from(lps[len - 1]);
        }
        if head[i] == head[len] {
            len += 1;
            lps[i] = len as u16;
        }
    }
    let mut matched = 0usize;
    for &byte in tail {
        while matched > 0 && head[matched] != byte {
            matched = usize::from(lps[matched - 1]);
        }
        if head[matched] == byte {
            matched += 1;
        }
    }
    matched
}

fn kmp_overlap_usize(head: &[u8], tail: &[u8]) -> usize {
    let mut lps = vec![0usize; head.len()];
    let mut len = 0usize;
    for i in 1..head.len() {
        while len > 0 && head[i] != head[len] {
            len = lps[len - 1];
        }
        if head[i] == head[len] {
            len += 1;
            lps[i] = len;
        }
    }
    let mut matched = 0usize;
    for &byte in tail {
        while matched > 0 && head[matched] != byte {
            matched = lps[matched - 1];
        }
        if head[matched] == byte {
            matched += 1;
        }
    }
    matched
}

fn append_disjoint_separator(acc: &mut String, rest: &str) {
    if acc.ends_with(char::is_whitespace) || rest.starts_with(char::is_whitespace) {
        return;
    }
    if rest.starts_with('#') {
        acc.push_str("\n\n");
        return;
    }
    let last_token = acc.split_whitespace().last().unwrap_or("");
    if last_token.contains("://") || last_token.contains('/') || last_token.contains('\\') {
        return;
    }
    let prev_joinable = acc.chars().last().is_some_and(|c| {
        c.is_alphanumeric() || matches!(c, '.' | '!' | '?' | ':' | ';' | ')' | ']')
    });
    let next_joinable = rest.chars().next().is_some_and(char::is_alphanumeric);
    if prev_joinable && next_joinable {
        acc.push(' ');
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn append_with_overlap_naive(acc: &mut String, next: &str, max_overlap: usize) {
        if acc.is_empty() {
            acc.push_str(next);
            return;
        }
        let next_chars: Vec<char> = next.chars().collect();
        let max_k = max_overlap.min(next_chars.len());
        let mut best = 0;
        for k in (1..=max_k).rev() {
            let prefix: String = next_chars[..k].iter().collect();
            if acc.ends_with(&prefix) {
                best = k;
                break;
            }
        }
        let rest: String = next_chars[best..].iter().collect();
        if best == 0 && !rest.is_empty() {
            append_disjoint_separator(acc, &rest);
        }
        acc.push_str(&rest);
    }

    #[test]
    fn append_with_overlap_matches_naive_across_utf8_and_edge_cases() {
        let cases = [
            ("", "hello", 8),
            ("hello", "", 8),
            ("the quick brown fox", "brown fox jumps over", 16),
            ("alpha", "beta", 8),
            ("alpha", "beta", 0),
            ("привет мир 🌍", "мир 🌍 снова!", 20),
            ("a".repeat(300).leak() as &str, "a".repeat(300).leak(), 200),
            ("abcabcab", "abcabcabd", 8),
            ("中文测试片段", "测试片段继续", 4),
            ("中文测试片段", "测试片段继续", 2),
            ("End of section.", "# Next", 8),
            ("https://example.com/long/pa", "th", 8),
            ("xyz", "z", 1),
            ("xyz", "xyz", 3),
            ("xy", "xyz", 10),
        ];
        for (init, next, max_overlap) in cases {
            let mut fast = init.to_string();
            let mut naive = init.to_string();
            append_with_overlap(&mut fast, next, max_overlap);
            append_with_overlap_naive(&mut naive, next, max_overlap);
            assert_eq!(
                fast, naive,
                "mismatch for ({init:?}, {next:?}, {max_overlap})"
            );
        }
    }

    #[test]
    fn short_content_is_one_chunk() {
        let chunks = chunk_text("a small note", &ChunkConfig::default());
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].content, "a small note");
    }

    #[test]
    fn large_content_is_bounded_and_covers_everything() {
        let cfg = ChunkConfig {
            max_chars: 400,
            overlap_chars: 40,
        };
        let needle = "the answer is 42.";
        let body = format!(
            "{} {needle} {}",
            "filler. ".repeat(300),
            "tail. ".repeat(300)
        );
        let chunks = chunk_text(&body, &cfg);
        assert!(chunks.len() > 1, "large content must split");
        for chunk in &chunks {
            assert!(
                chunk.content.chars().count() <= cfg.max_chars,
                "chunk exceeds max: {}",
                chunk.content.chars().count()
            );
        }
        assert!(
            chunks
                .iter()
                .any(|c| c.content.contains("the answer is 42")),
            "the relevant passage must survive in some chunk"
        );
    }

    #[test]
    fn a_single_huge_token_is_hard_windowed() {
        let cfg = ChunkConfig {
            max_chars: 100,
            overlap_chars: 0,
        };
        let blob = "x".repeat(1_000); // no separators at all
        let chunks = chunk_text(&blob, &cfg);
        assert!(chunks.len() >= 10);
        for chunk in &chunks {
            assert!(chunk.content.chars().count() <= cfg.max_chars);
        }
    }

    #[test]
    fn headings_are_attached() {
        let text = "# Caching\nTTL is 90 seconds.\n\n# Auth\nTokens expire in 15 minutes.";
        let chunks = chunk_text(text, &ChunkConfig::default());
        assert!(
            chunks
                .iter()
                .any(|c| c.heading.as_deref() == Some("Caching"))
        );
        assert!(chunks.iter().any(|c| c.heading.as_deref() == Some("Auth")));
    }

    #[test]
    fn capped_overlap_reconstructs_repeated_content_losslessly() {
        let cfg = ChunkConfig::default();
        let content = format!("{} {}", "a".repeat(1_600), "a".repeat(1_600));
        assert_eq!(content.chars().count(), 3_201);
        let chunks = chunk_text_with_overlaps(&content, &cfg);
        assert_eq!(chunks.len(), 2);
        let mut rebuilt = String::new();
        for (chunk, overlap) in &chunks {
            assert!(
                chunk.content.chars().count() <= cfg.max_chars,
                "chunk exceeded max_chars: {}",
                chunk.content.chars().count()
            );
            append_with_overlap(&mut rebuilt, &chunk.content, *overlap);
        }
        assert_eq!(rebuilt.chars().count(), 3_201);
        assert_eq!(rebuilt, content);
    }

    #[test]
    fn m6_stitch_chunks_preserves_repeated_space_and_continuous_token() {
        let cfg = ChunkConfig::default();

        let make_records = |content: &str| {
            chunk_text_with_metadata(content, &cfg)
                .into_iter()
                .map(|piece| {
                    let mut meta = std::collections::BTreeMap::new();
                    meta.insert(
                        CHUNK_OVERLAP_KEY.to_string(),
                        piece.overlap_chars.to_string(),
                    );
                    meta.insert(CHUNK_SEP_KEY.to_string(), piece.sep.to_string());
                    crate::MemoryRecord::new(
                        crate::MemoryId::new(format!("c-{}", piece.chunk.index)),
                        format!("node:m6#chunk-{}", piece.chunk.index),
                        piece.chunk.content,
                        vec![],
                        meta,
                        crate::MemoryTier::L1Atom,
                    )
                })
                .collect::<Vec<_>>()
        };

        let spaced = format!("{} {}", "a".repeat(1_600), "a".repeat(1_600));
        let spaced_recs = make_records(&spaced);
        assert_eq!(spaced_recs.len(), 2);
        assert_eq!(stitch_chunks(&spaced_recs, cfg.overlap_chars), spaced);

        let continuous = "a".repeat(3_200);
        let continuous_recs = make_records(&continuous);
        assert_eq!(continuous_recs.len(), 2);
        assert_eq!(
            stitch_chunks(&continuous_recs, cfg.overlap_chars),
            continuous
        );
    }
}
