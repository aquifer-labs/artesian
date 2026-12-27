// SPDX-License-Identifier: Apache-2.0

use futures_util::{FutureExt, future::BoxFuture};

use crate::{HeadgateResult, metrics::count_tokens};

/// Compresses committed content to fit the saturation budget — the "cognitive compressor".
///
/// Implementations may be deterministic (extractive, the always-available default) or
/// LLM-backed (an agent CLI such as Codex / Claude Code / Gemini / opencode, or a local
/// server such as Ollama / LM Studio / `mlx_lm.server`). The controller treats them all
/// uniformly: hand over content and a token target, get back content that fits.
pub trait Compressor: Send + Sync {
    /// Compress `content` to at most `target_tokens`. May return the input unchanged if it
    /// already fits.
    fn compress(
        &self,
        content: &str,
        target_tokens: usize,
    ) -> BoxFuture<'_, HeadgateResult<String>>;
}

/// No-op compressor — returns content unchanged. Used when compression is disabled.
#[derive(Debug, Clone, Default)]
pub struct NoopCompressor;

impl Compressor for NoopCompressor {
    fn compress(
        &self,
        content: &str,
        _target_tokens: usize,
    ) -> BoxFuture<'_, HeadgateResult<String>> {
        let content = content.to_string();
        async move { Ok(content) }.boxed()
    }
}

/// Deterministic extractive compressor: keeps leading sentences until the token budget is
/// reached. Zero-dependency, no LLM call — the always-available default so the control
/// plane works fully offline.
#[derive(Debug, Clone, Default)]
pub struct ExtractiveCompressor;

impl Compressor for ExtractiveCompressor {
    fn compress(
        &self,
        content: &str,
        target_tokens: usize,
    ) -> BoxFuture<'_, HeadgateResult<String>> {
        let content = content.to_string();
        async move {
            if count_tokens(&content) <= target_tokens {
                return Ok(content);
            }
            let mut kept = String::new();
            let mut kept_lengths: Vec<usize> = Vec::new();
            let mut running_tokens = 0usize;
            for sentence in split_sentences(&content) {
                let sent_tokens = count_tokens(sentence);
                let prev_len = kept.len();
                let sep_len = usize::from(!kept.is_empty());
                if running_tokens
                    .saturating_add(sent_tokens)
                    .saturating_add(sep_len)
                    <= target_tokens
                {
                    if !kept.is_empty() {
                        kept.push(' ');
                    }
                    kept.push_str(sentence);
                    kept_lengths.push(prev_len);
                    running_tokens = running_tokens
                        .saturating_add(sent_tokens)
                        .saturating_add(sep_len);
                    continue;
                }
                if !kept.is_empty() {
                    kept.push(' ');
                }
                kept.push_str(sentence);
                let exact = count_tokens(&kept);
                if exact > target_tokens {
                    kept.truncate(prev_len);
                    break;
                }
                kept_lengths.push(prev_len);
                running_tokens = exact;
            }
            // Final exact guard in case rare BPE merges across spaces exceeded the additive bound.
            while !kept.is_empty() && count_tokens(&kept) > target_tokens {
                if let Some(prev_len) = kept_lengths.pop() {
                    kept.truncate(prev_len);
                } else {
                    kept.clear();
                }
            }
            if kept.is_empty() {
                // A single oversized sentence: hard-truncate by characters as a last resort.
                Ok(truncate_to_tokens(&content, target_tokens))
            } else {
                Ok(kept)
            }
        }
        .boxed()
    }
}

/// LLM-backed compressor: asks a model to rewrite content to fit the token budget while
/// preserving meaning. Falls back to the deterministic [`ExtractiveCompressor`] if the model
/// is unreachable or returns something that still overflows, so compression never fails the
/// commit-loop.
#[cfg(feature = "llm")]
pub struct LlmCompressor {
    client: std::sync::Arc<dyn crate::LlmClient>,
    fallback: ExtractiveCompressor,
}

#[cfg(feature = "llm")]
impl LlmCompressor {
    pub fn new(client: std::sync::Arc<dyn crate::LlmClient>) -> Self {
        Self {
            client,
            fallback: ExtractiveCompressor,
        }
    }
}

#[cfg(feature = "llm")]
impl Compressor for LlmCompressor {
    fn compress(
        &self,
        content: &str,
        target_tokens: usize,
    ) -> BoxFuture<'_, HeadgateResult<String>> {
        let content = content.to_string();
        async move {
            if count_tokens(&content) <= target_tokens {
                return Ok(content);
            }
            let request = crate::LlmRequest::new(format!(
                "Compress the following note to at most {target_tokens} tokens while preserving \
every concrete fact, decision, identifier, and number. Reply with ONLY the compressed note, no \
preamble.\n\nNote:\n{content}"
            ))
            .with_temperature(0.0)
            .with_max_tokens(target_tokens.saturating_mul(2).max(32));

            match self.client.complete(request).await {
                Ok(text)
                    if count_tokens(text.trim()) <= target_tokens && !text.trim().is_empty() =>
                {
                    Ok(text.trim().to_string())
                }
                // Model unreachable or still over budget: fall back to extractive.
                _ => self.fallback.compress(&content, target_tokens).await,
            }
        }
        .boxed()
    }
}

fn split_sentences(text: &str) -> Vec<&str> {
    text.split_inclusive(['.', '!', '?', '\n'])
        .map(str::trim)
        .filter(|sentence| !sentence.is_empty())
        .collect()
}

fn floor_char_boundary(text: &str, mut index: usize) -> usize {
    index = index.min(text.len());
    while index > 0 && !text.is_char_boundary(index) {
        index -= 1;
    }
    index
}

fn truncate_to_tokens(text: &str, target_tokens: usize) -> String {
    if target_tokens == 0 || text.is_empty() {
        return String::new();
    }
    if count_tokens(text) <= target_tokens {
        return text.to_string();
    }
    let mut lo = 0usize;
    let mut hi = text.len();
    // Narrow upper bound gently when text is huge (tokens rarely average > 16 bytes).
    let rough_hi = floor_char_boundary(text, target_tokens.saturating_mul(16).min(text.len()));
    if rough_hi < hi && count_tokens(&text[..rough_hi]) > target_tokens {
        hi = rough_hi;
    }
    while lo < hi {
        let raw_mid = lo + (hi - lo).div_ceil(2);
        let mid = floor_char_boundary(text, raw_mid);
        if mid == lo {
            let next = text[lo..].chars().next().map_or(hi, |c| lo + c.len_utf8());
            if next <= hi && count_tokens(&text[..next]) <= target_tokens {
                lo = next;
            }
            break;
        }
        if count_tokens(&text[..mid]) <= target_tokens {
            lo = mid;
        } else {
            hi = mid - 1;
        }
    }
    let end = floor_char_boundary(text, lo);
    text[..end].to_string()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[tokio::test]
    async fn returns_unchanged_when_within_budget() {
        let compressor = ExtractiveCompressor;
        let content = "short note.";
        let out = compressor.compress(content, 100).await.expect("compress");
        assert_eq!(out, content);
    }

    #[tokio::test]
    async fn keeps_leading_sentences_within_budget() {
        let compressor = ExtractiveCompressor;
        let content = "First sentence here. Second sentence here. Third sentence here. \
                       Fourth sentence here. Fifth sentence here.";
        let target = 12;
        let out = compressor
            .compress(content, target)
            .await
            .expect("compress");
        assert!(
            count_tokens(&out) <= target,
            "compressed fits budget: {out:?}"
        );
        assert!(out.starts_with("First sentence"));
        assert!(count_tokens(&out) < count_tokens(content));
    }

    #[tokio::test]
    async fn truncates_single_oversized_sentence() {
        let compressor = ExtractiveCompressor;
        let content = "a very long run-on clause that keeps going and going and going \
                       without any sentence boundary to split on at all whatsoever";
        let target = 5;
        let out = compressor
            .compress(content, target)
            .await
            .expect("compress");
        assert!(count_tokens(&out) <= target);
        assert!(!out.is_empty());
    }

    #[tokio::test]
    async fn noop_compressor_passes_through() {
        let compressor = NoopCompressor;
        let out = compressor
            .compress("anything at all", 1)
            .await
            .expect("compress");
        assert_eq!(out, "anything at all");
    }
}
