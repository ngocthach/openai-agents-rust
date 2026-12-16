//! Text splitting helpers for streamed speech. Mirrors `agents.voice.utils`.

use std::sync::Arc;

/// Splits a text buffer into `(text to speak, text to hold back)`.
pub type TextSplitter = Arc<dyn Fn(&str) -> (String, String) + Send + Sync>;

/// The minimum number of characters a chunk must have before it is spoken.
pub const DEFAULT_MIN_SENTENCE_LENGTH: usize = 20;

/// A splitter that flushes complete sentences once they reach `min_sentence_length` characters.
///
/// The last (possibly unfinished) sentence is held back together with the trailing whitespace
/// that separates it from the next streamed delta, so that `"He "` followed by `"arrived"` is
/// not spoken as `"Hearrived"`.
///
/// ```
/// use openai_agents_sdk::voice::get_sentence_based_splitter;
///
/// let split = get_sentence_based_splitter(20);
/// let (spoken, remaining) = split("This sentence is long enough to flush. He ");
/// assert_eq!(spoken, "This sentence is long enough to flush.");
/// assert_eq!(remaining, "He ");
/// ```
pub fn get_sentence_based_splitter(min_sentence_length: usize) -> TextSplitter {
    Arc::new(move |text_buffer: &str| {
        let text = text_buffer.trim();
        let mut combined = String::new();
        let mut start = 0;
        for boundary in sentence_boundaries(text) {
            // Wait for the next sentence: a closing mark may arrive in the next delta.
            if boundary.end == text.len() {
                break;
            }
            combined.push_str(&text[start..boundary.ending_end]);
            if boundary.end > boundary.ending_end {
                combined.push(' ');
            }
            start = boundary.end;
        }
        let combined = combined.trim_end();
        if combined.chars().count() >= min_sentence_length {
            // Keep the whitespace separating the held text from the next streamed delta.
            let trailing = &text_buffer[text_buffer.trim_end().len()..];
            return (
                combined.to_string(),
                format!("{}{trailing}", &text[start..]),
            );
        }
        (String::new(), text_buffer.to_string())
    })
}

/// Where one sentence ends: its final mark (and closing quotes) end at `ending_end`, and the
/// whitespace after it at `end`.
struct SentenceBoundary {
    ending_end: usize,
    end: usize,
}

/// The sentence boundaries of `text`, left to right.
///
/// An ASCII `.`, `!` or `?`, with one optional closing quote, ends a sentence only when
/// whitespace follows, so `3.5` and `p.m.x` do not split. A full-width `。`, `！` or `？`, with
/// any closing marks after it, ends one on its own: Chinese and Japanese put no space between
/// sentences. Port of Python's `_SENTENCE_BOUNDARY` pattern.
fn sentence_boundaries(text: &str) -> Vec<SentenceBoundary> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let offset = |i: usize| chars.get(i).map_or(text.len(), |(index, _)| *index);
    let is_space = |i: usize| chars.get(i).is_some_and(|(_, c)| c.is_whitespace());
    let mut boundaries = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let ending = match chars[i].1 {
            '.' | '!' | '?' => {
                let quoted = chars
                    .get(i + 1)
                    .is_some_and(|(_, c)| matches!(c, '"' | '\'' | '\u{201d}' | '\u{2019}'));
                if quoted && is_space(i + 2) {
                    Some(i + 2)
                } else if is_space(i + 1) {
                    Some(i + 1)
                } else {
                    None
                }
            }
            '\u{3002}' | '\u{ff01}' | '\u{ff1f}' => {
                let mut j = i + 1;
                while chars.get(j).is_some_and(|(_, c)| {
                    matches!(
                        c,
                        '\u{3002}'
                            | '\u{ff01}'
                            | '\u{ff1f}'
                            | '\u{300d}'
                            | '\u{300f}'
                            | '\u{201d}'
                            | '\u{2019}'
                            | '"'
                            | '\''
                    )
                }) {
                    j += 1;
                }
                Some(j)
            }
            _ => None,
        };
        let Some(ending) = ending else {
            i += 1;
            continue;
        };
        let mut end = ending;
        while is_space(end) {
            end += 1;
        }
        boundaries.push(SentenceBoundary {
            ending_end: offset(ending),
            end: offset(end),
        });
        i = end;
    }
    boundaries
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Feed text through the splitter the way `StreamedAudioResult::add_text` does.
    fn stream(text: &str, chunk_size: usize) -> Vec<String> {
        stream_with(text, chunk_size, DEFAULT_MIN_SENTENCE_LENGTH)
    }

    fn stream_with(text: &str, chunk_size: usize, min_sentence_length: usize) -> Vec<String> {
        let split = get_sentence_based_splitter(min_sentence_length);
        let mut buffer = String::new();
        let mut spoken = Vec::new();
        let chars: Vec<char> = text.chars().collect();
        for chunk in chars.chunks(chunk_size) {
            buffer.extend(chunk);
            let (chunk, rest) = split(&buffer);
            buffer = rest;
            if !chunk.is_empty() {
                spoken.push(chunk);
            }
        }
        if !buffer.trim().is_empty() {
            spoken.push(buffer.trim().to_string());
        }
        spoken
    }

    #[test]
    fn streamed_text_is_spoken_without_losing_or_gluing_words() {
        let texts = [
            "Dr. Smith went to Washington. He arrived at 3 p.m. sharp.",
            "Hello there friend. How are you doing today? I am fine. Goodbye now.",
            "One. Two. Three. Four. Five. Six. Seven. Eight. Nine. Ten.",
            "A short one. Then a much longer sentence that exceeds the minimum easily.",
        ];
        for text in texts {
            for chunk_size in [1, 2, 3, 5, 7, 11, 15] {
                let spoken = stream(text, chunk_size);
                let words: Vec<&str> = spoken.iter().flat_map(|s| s.split_whitespace()).collect();
                let expected: Vec<&str> = text.split_whitespace().collect();
                assert_eq!(words, expected, "text={text:?} chunk_size={chunk_size}");
            }
        }
    }

    #[test]
    fn keeps_the_separator_before_the_next_delta() {
        let split = get_sentence_based_splitter(20);
        let (spoken, remaining) = split("This sentence is long enough to flush. He ");
        assert_eq!(spoken, "This sentence is long enough to flush.");
        assert_eq!(remaining, "He ");
    }

    #[test]
    fn leaves_the_buffer_untouched_when_nothing_is_flushed() {
        let split = get_sentence_based_splitter(20);
        assert_eq!(
            split("Too short. "),
            (String::new(), "Too short. ".to_string())
        );
        assert_eq!(split("   "), (String::new(), "   ".to_string()));
        assert_eq!(split(""), (String::new(), String::new()));
    }

    #[test]
    fn splits_without_trailing_whitespace() {
        let split = get_sentence_based_splitter(20);
        assert_eq!(
            split("This sentence is long enough to flush. He"),
            (
                "This sentence is long enough to flush.".to_string(),
                "He".to_string()
            )
        );
    }

    fn pair(spoken: &str, held: &str) -> (String, String) {
        (spoken.to_string(), held.to_string())
    }

    /// Full-width sentence marks have no space after them, so they split on their own; without
    /// that a Chinese or Japanese reply was only spoken once all of it had streamed in.
    #[test]
    fn cjk_text_is_spoken_sentence_by_sentence() {
        let texts = [
            "好的，这是计划。首先我们收拾行李，然后开车去机场。最后我们登机休息！你觉得怎么样？",
            "はい、これが計画です。まず荷物をまとめて、次に車で空港へ行きます。最後に飛行機に乗ります。",
        ];
        for text in texts {
            for chunk_size in [1, 3, 7] {
                let spoken = stream_with(text, chunk_size, 10);
                assert!(spoken.len() > 1, "{text} {chunk_size}: {spoken:?}");
                assert_eq!(spoken.concat(), text, "{chunk_size}");
            }
        }
    }

    #[test]
    fn cjk_sentences_stay_unspaced() {
        let split = get_sentence_based_splitter(5);
        assert_eq!(
            split("这是第一句话。这是第二句话。还没"),
            pair("这是第一句话。这是第二句话。", "还没")
        );
    }

    #[test]
    fn cjk_split_waits_for_text_after_closing_punctuation() {
        let split = get_sentence_based_splitter(2);
        let (_, buffer) = split("「好。");
        assert_eq!(buffer, "「好。");
        assert_eq!(split(&format!("{buffer}」 ")), pair("", "「好。」 "));
        assert_eq!(
            split(&format!("{buffer}」下一句 ")),
            pair("「好。」", "下一句 ")
        );
        assert_eq!(split("真的吗！？下一句"), pair("真的吗！？", "下一句"));
    }

    #[test]
    fn only_present_sentence_separators_are_normalized() {
        let split = get_sentence_based_splitter(5);
        assert_eq!(
            split("  Hello.\n\t你好。明天！\u{3000} Next  "),
            pair("Hello. 你好。明天！", "Next  ")
        );
    }

    #[test]
    fn a_quoted_sentence_is_spoken_before_the_next_one() {
        for (open, close) in [
            ('"', '"'),
            ('\u{201c}', '\u{201d}'),
            ('\u{2018}', '\u{2019}'),
            ('\'', '\''),
        ] {
            let sentence = format!("She said, {open}This is a complete sentence.{close}");
            assert_eq!(
                get_sentence_based_splitter(DEFAULT_MIN_SENTENCE_LENGTH)(&format!(
                    "{sentence} Next "
                )),
                pair(&sentence, "Next "),
                "{open}{close}"
            );
        }
    }

    #[test]
    fn quoted_sentence_boundaries_can_span_streamed_deltas() {
        let question = "She asked, \u{201c}Is this a complete sentence?\u{201d}";
        let answer = "He shouted, 'This is a complete sentence!'";
        assert_eq!(
            stream(&format!("{question}\t{answer} Next"), 1),
            [question, answer, "Next"]
        );
    }
}
