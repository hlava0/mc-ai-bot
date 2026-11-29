//! Local text chunking & deterministic 64-dim L2-normalized n-gram embedding pipeline.
//!
//! Uses the exact same `fnv1a_64` word + character-trigram projection as `bot-engine/src/knowledge.rs`
//! so that chunks ingested in `bot-manager` live in the identical embedding space without any
//! external API calls.

use mc_bot_protocol::{KnowledgeChunkPayload, KnowledgeInjection, EMBEDDING_DIM};

const TARGET_CHUNK_CHARS: usize = 450;

/// Deterministic 64-dim FNV-1a hashed word + character trigram embedding (L2-normalized).
/// Mirrors `bot-engine/src/knowledge.rs::local_embed_text` bit-for-bit.
pub fn local_embed_text(text: &str) -> Vec<f32> {
    let mut vec = vec![0.0f32; EMBEDDING_DIM];
    let lower = text.to_lowercase();
    let tokens: Vec<&str> = lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '.')
        .filter(|t| t.len() >= 2)
        .collect();

    for token in &tokens {
        let h = fnv1a_64(token.as_bytes());
        let idx = (h as usize) % EMBEDDING_DIM;
        let sign = if (h >> 63) == 0 { 1.0 } else { -1.0 };
        vec[idx] += sign;

        let bytes = token.as_bytes();
        if bytes.len() >= 3 {
            for w in bytes.windows(3) {
                let bh = fnv1a_64(w);
                let bidx = (bh as usize) % EMBEDDING_DIM;
                let bsign = if (bh >> 63) == 0 { 0.5 } else { -0.5 };
                vec[bidx] += bsign;
            }
        }
    }

    let norm = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 1e-6 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut hash: u64 = 0xcbf29ce484222325;
    for &b in bytes {
        hash ^= b as u64;
        hash = hash.wrapping_mul(0x100000001b3);
    }
    hash
}

pub fn cosine_similarity(a: &[f32], b: &[f32]) -> f32 {
    let len = a.len().min(b.len());
    if len == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..len {
        dot += a[i] * b[i];
        na += a[i] * a[i];
        nb += b[i] * b[i];
    }
    let denom = (na.sqrt() * nb.sqrt()).max(1e-6);
    dot / denom
}

/// Splits a Markdown or plain-text strategy document by `#` / `##` / `###` headings and paragraphs
/// into ~450-character chunks with sentence overlap, embedding each chunk locally.
pub fn chunk_and_embed_document(
    doc_id: &str,
    title: &str,
    content: &str,
    tags: &[String],
) -> Vec<KnowledgeChunkPayload> {
    let sections = parse_markdown_sections(title, content);
    let mut chunks = Vec::new();
    let mut chunk_idx: usize = 0;

    for (heading, body) in sections {
        let trimmed_body = body.trim();
        if trimmed_body.is_empty() {
            continue;
        }

        let pieces = split_body_with_overlap(trimmed_body, TARGET_CHUNK_CHARS);
        for piece in pieces {
            let text = piece.trim();
            if text.is_empty() {
                continue;
            }
            let embed_input = format!("{heading} {text}");
            let embedding = local_embed_text(&embed_input);
            chunks.push(KnowledgeChunkPayload {
                chunk_id: format!("{doc_id}#{chunk_idx}"),
                heading: heading.clone(),
                text: text.to_string(),
                embedding,
                tags: tags.to_vec(),
                relevance_score: 1.0,
            });
            chunk_idx += 1;
        }
    }

    // Ensure non-empty title-only documents still produce at least one searchable chunk.
    if chunks.is_empty() && (!title.trim().is_empty() || !content.trim().is_empty()) {
        let fallback_text = if content.trim().is_empty() {
            title.trim()
        } else {
            content.trim()
        };
        let heading = title.trim().to_string();
        let embedding = local_embed_text(&format!("{heading} {fallback_text}"));
        chunks.push(KnowledgeChunkPayload {
            chunk_id: format!("{doc_id}#0"),
            heading,
            text: fallback_text.to_string(),
            embedding,
            tags: tags.to_vec(),
            relevance_score: 1.0,
        });
    }

    chunks
}

/// Constructs a protocol-ready `KnowledgeInjection` payload.
pub fn build_knowledge_injection(
    doc_id: impl Into<String>,
    title: impl Into<String>,
    chunks: Vec<KnowledgeChunkPayload>,
    replace_existing: bool,
) -> KnowledgeInjection {
    KnowledgeInjection {
        doc_id: doc_id.into(),
        title: title.into(),
        chunks,
        replace_existing,
    }
}

/// Generates a compact single-line preview snippet for UI listing.
pub fn make_preview(content: &str, max_chars: usize) -> String {
    let normalized = content
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .collect::<Vec<_>>()
        .join(" ");

    if normalized.chars().count() <= max_chars {
        return normalized;
    }

    let truncated: String = normalized.chars().take(max_chars.saturating_sub(1)).collect();
    format!("{}…", truncated.trim_end())
}

fn parse_markdown_sections(default_title: &str, content: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut current_heading = if default_title.trim().is_empty() {
        "General Strategy".to_string()
    } else {
        default_title.trim().to_string()
    };
    let mut current_lines: Vec<String> = Vec::new();

    for line in content.lines() {
        let trimmed = line.trim();
        if let Some(heading_text) = extract_heading(trimmed) {
            let body = current_lines.join("\n").trim().to_string();
            if !body.is_empty() {
                sections.push((current_heading.clone(), body));
            }
            current_heading = heading_text.to_string();
            current_lines.clear();
        } else {
            current_lines.push(line.to_string());
        }
    }

    let trailing = current_lines.join("\n").trim().to_string();
    if !trailing.is_empty() {
        sections.push((current_heading, trailing));
    }

    sections
}

fn extract_heading(line: &str) -> Option<&str> {
    let hashes = line.bytes().take_while(|&b| b == b'#').count();
    if (1..=3).contains(&hashes) {
        let rest = &line[hashes..];
        if rest.starts_with(' ') || rest.starts_with('\t') {
            let heading = rest.trim();
            if !heading.is_empty() {
                return Some(heading);
            }
        }
    }
    None
}

fn split_body_with_overlap(body: &str, target_chars: usize) -> Vec<String> {
    let paragraphs: Vec<String> = body
        .split("\n\n")
        .map(|p| {
            p.lines()
                .map(str::trim)
                .filter(|l| !l.is_empty())
                .collect::<Vec<_>>()
                .join(" ")
        })
        .filter(|p| !p.is_empty())
        .collect();

    // Flatten paragraphs into sentences so overlap works cleanly across paragraph boundaries.
    let mut sentences: Vec<String> = Vec::new();
    for para in paragraphs {
        let para_sentences = split_sentences(&para);
        for s in para_sentences {
            if s.len() > target_chars {
                sentences.extend(split_long_sentence(&s, target_chars));
            } else {
                sentences.push(s);
            }
        }
    }

    if sentences.is_empty() {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut current: Vec<String> = Vec::new();
    let mut current_len: usize = 0;

    for sentence in sentences {
        let sep = if current.is_empty() { 0 } else { 1 };
        if !current.is_empty() && current_len + sep + sentence.len() > target_chars {
            chunks.push(current.join(" "));
            // Preserve the last sentence as overlap context if it fits reasonably within the next chunk.
            let overlap = current.last().cloned().unwrap_or_default();
            current.clear();
            if !overlap.is_empty() && overlap.len() + 1 + sentence.len() <= target_chars + 120 {
                current_len = overlap.len();
                current.push(overlap);
            } else {
                current_len = 0;
            }
        }

        if !current.is_empty() {
            current_len += 1;
        }
        current_len += sentence.len();
        current.push(sentence);
    }

    if !current.is_empty() {
        let joined = current.join(" ");
        if chunks.last().map(|c| c.as_str()) != Some(joined.as_str()) {
            chunks.push(joined);
        }
    }

    chunks
}

fn split_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    let chars: Vec<char> = text.chars().collect();

    for i in 0..chars.len() {
        let c = chars[i];
        buf.push(c);
        let is_end = matches!(c, '.' | '!' | '?');
        let followed_by_space_or_end = i + 1 == chars.len() || chars[i + 1].is_whitespace();
        // Avoid splitting on version numbers like "1.8" or "1.9"
        let prev_is_digit = i > 0 && chars[i - 1].is_ascii_digit();
        let next_is_digit = i + 1 < chars.len() && chars[i + 1].is_ascii_digit();
        if is_end && followed_by_space_or_end && !(prev_is_digit && next_is_digit) {
            let trimmed = buf.trim().to_string();
            if !trimmed.is_empty() {
                out.push(trimmed);
            }
            buf.clear();
        }
    }

    let rem = buf.trim().to_string();
    if !rem.is_empty() {
        out.push(rem);
    }
    out
}

fn split_long_sentence(sentence: &str, max_chars: usize) -> Vec<String> {
    let mut out = Vec::new();
    let mut buf = String::new();
    for word in sentence.split_whitespace() {
        if !buf.is_empty() && buf.len() + 1 + word.len() > max_chars {
            out.push(buf.clone());
            buf.clear();
        }
        if !buf.is_empty() {
            buf.push(' ');
        }
        buf.push_str(word);
    }
    if !buf.is_empty() {
        out.push(buf);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn embedding_is_normalized_and_semantically_coherent() {
        let a = local_embed_text("1.9 shield disable counter with axe swap");
        let b = local_embed_text("use an axe to disable opponent shield in 1.9 pvp");
        let c = local_embed_text("fishing rod knockback sprint reset w-tap 1.8");

        assert_eq!(a.len(), EMBEDDING_DIM);
        let norm: f32 = a.iter().map(|v| v * v).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-4, "expected unit norm, got {norm}");

        let sim_ab = cosine_similarity(&a, &b);
        let sim_ac = cosine_similarity(&a, &c);
        assert!(
            sim_ab > sim_ac,
            "expected shield/axe docs to be closer ({sim_ab}) than unrelated ({sim_ac})"
        );
    }

    #[test]
    fn chunks_preserve_headings_and_overlap() {
        let md = r#"# Shield Counter Guide

## Axe Swap Timing
When the opponent raises a shield in 1.9+ combat, swap immediately to your axe slot.
Sprint into range and land a clean disabling hit to stun the shield for 5 seconds.
Immediately follow up by switching back to your sword for a full-charge sprint critical hit.
Maintain 2.6 to 2.9 blocks spacing so you stay inside legitimate reach without trading unnecessary damage.
If the opponent retreats to eat a golden apple, apply steady pressure without overextending into corner traps.

### Defensive Reset
If your own health drops below 12 HP, disengage behind cover and consume a golden apple before re-engaging.
"#;

        let chunks = chunk_and_embed_document(
            "doc-shield",
            "1.9 Shield Counter Guide",
            md,
            &["1.9+".into(), "shield".into()],
        );

        assert!(chunks.len() >= 2, "expected multiple chunks, got {}", chunks.len());
        assert_eq!(chunks[0].heading, "Axe Swap Timing");
        assert!(chunks.iter().any(|c| c.heading == "Defensive Reset"));
        for chunk in &chunks {
            assert_eq!(chunk.embedding.len(), EMBEDDING_DIM);
            assert!(chunk.chunk_id.starts_with("doc-shield#"));
        }
    }
}
