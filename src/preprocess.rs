//! Deterministic text-only preprocessing matching `training/log_preprocessor.py`.
//!
//! All regexes avoid lookarounds so matching stays linear-time on untrusted input.

use std::borrow::Cow;
use std::collections::HashMap;
use std::sync::LazyLock;

use regex::{Captures, Regex};

struct Rules {
    ansi: Regex,
    ws: Regex,
    uri_password: Regex,
    bearer_jwt: Regex,
    api_secret: Regex,
    email: Regex,
    protect: [Regex; 9],
    url: Regex,
    uuid: Regex,
    iso_ts: Regex,
    nginx_ts: Regex,
    syslog_ts: Regex,
    ipv6_bracket_port: Regex,
    ipv6_bracket: Regex,
    ipv6_bare: Regex,
    ipv4_port: Regex,
    ipv4: Regex,
    port_kv: Regex,
    unix_path: Regex,
    hex_prefix: Regex,
    hex_bare: Regex,
    num: Regex,
    sentinel: Regex,
    only_rust_word: Regex,
    only_python_word: Regex,
}

fn compile(pattern: &str) -> Regex {
    #[allow(clippy::expect_used)]
    Regex::new(pattern).expect("static preprocess regex must compile")
}

static RULES: LazyLock<Rules> = LazyLock::new(|| Rules {
    ansi: compile(r"\x1b\[[0-9;]*[A-Za-z]"),
    ws: compile(r"\s+"),
    uri_password: compile(r"(://[^\s:/?#@\x22'<>]*:)[^\s/?#\x22'<>]+@"),
    bearer_jwt: compile(
        r"(?i)\bBearer\s+[A-Za-z0-9._\-+/=]+|\beyJ[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\.[A-Za-z0-9_-]+\b",
    ),
    api_secret: compile(
        r"(?i)\b(?:AKIA|ASIA)[0-9A-Z]{16}\b|\bsk-[A-Za-z0-9_\-]{20,}\b|\bghp_[A-Za-z0-9]{20,}\b|\bglpat-[A-Za-z0-9_\-]{20,}\b|\bxox[baprs]-[A-Za-z0-9\-]{10,}\b|((?:(?:password|passwd|passphrase|[_-]pwd|secret|api[_-]?key|(?:secret|private|access|encryption|signing)[_-]?(?:access[_-]?)?key|(?:access|auth|refresh|id|session|api|bot|secret|bearer)[_-]?token)[\x22']?\s*[=:]|\btoken=|\bAuthorization[\x22']?\s*[=:]\s*[\x22']?Basic\s)\s*)(?:\x22(?:[^\x22\\\r\n]|\\.)+\x22|'(?:[^'\\\r\n]|\\.)+'|[\x22']?[^\s\x22'&;,}]+)",
    ),
    email: compile(r"\b[A-Za-z0-9._%+\-]+@[A-Za-z0-9.\-]+\.[A-Za-z]{2,}\b"),
    protect: [
        compile(r"(?i)\bCVE-\d{4}-\d{4,7}\b"),
        compile(r"(?i)\bHTTP/\d\.\d\s+[1-5]\d{2}\b"),
        compile(r"(?i)\b(?:status|code|http_status)\s*[=:]\s*[1-5]\d{2}\b"),
        compile(r"(?i)\b(?:exit[_ ]code|rc|errno)\s*[=:]?\s*\d{1,3}\b"),
        compile(r"\bSIG[A-Z0-9]{2,8}\b"),
        compile(r"\(\d{1,3}:\s+[A-Za-z][^)]{2,40}\)"),
        // 100% / 0% checked with boundary helper in `protect_tokens`
        compile(r"(?:100|0)%"),
        // 0 before /<digit> or /<NUM>
        compile(r"^0/(?:\d|<NUM>)"),
        // standalone 0
        compile(r"0"),
    ],
    url: compile(
        r"(?i)\b(?:https?|tcp|udp|postgres(?:ql)?|redis|rediss|amqp|amqps|kafka|grpc|ws|wss)://[^\s\x22'<>]+",
    ),
    uuid: compile(
        r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b",
    ),
    iso_ts: compile(
        r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d{1,9})?(?:Z|[+-]\d{2}:?\d{2})?\b",
    ),
    nginx_ts: compile(r"\b\d{4}/\d{2}/\d{2}\s+\d{2}:\d{2}:\d{2}\b"),
    syslog_ts: compile(
        r"\b(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}\b|\b\d{2}/(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)/\d{4}:\d{2}:\d{2}:\d{2}(?:\s+[+-]\d{4})?\b",
    ),
    ipv6_bracket_port: compile(r"\[(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}\]:\d{1,5}"),
    ipv6_bracket: compile(r"\[(?:[0-9a-fA-F]{0,4}:){2,7}[0-9a-fA-F]{0,4}\]"),
    ipv6_bare: compile(
        r"^(?:(?:[0-9a-fA-F]{1,4}:){7}[0-9a-fA-F]{1,4}|(?:[0-9a-fA-F]{1,4}:){1,7}:|:(?::[0-9a-fA-F]{1,4}){1,7}|(?:[0-9a-fA-F]{1,4}:){1,6}:[0-9a-fA-F]{1,4}|(?:[0-9a-fA-F]{1,4}:){1,5}(?::[0-9a-fA-F]{1,4}){1,2}|(?:[0-9a-fA-F]{1,4}:){1,4}(?::[0-9a-fA-F]{1,4}){1,3}|(?:[0-9a-fA-F]{1,4}:){1,3}(?::[0-9a-fA-F]{1,4}){1,4}|(?:[0-9a-fA-F]{1,4}:){1,2}(?::[0-9a-fA-F]{1,4}){1,5}|[0-9a-fA-F]{1,4}:(?::[0-9a-fA-F]{1,4}){1,6})$",
    ),
    ipv4_port: compile(
        r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d):\d{1,5}\b",
    ),
    ipv4: compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b"),
    port_kv: compile(r"(?i)\b(port\s*[=:]?\s*)\d{1,5}\b"),
    unix_path: compile(r"^/(?:[\w.\-]+/)+[\w.\-]+"),
    hex_prefix: compile(r"\b0[xX][0-9a-fA-F]+\b"),
    hex_bare: compile(r"\b[0-9a-fA-F]{12,64}\b"),
    num: compile(r"^-?\d+(?:\.\d+)?"),
    sentinel: compile(r"\x00P(\d+)\x00"),
    only_rust_word: compile(r"[\w&&[^\p{L}\p{N}_]]"),
    only_python_word: compile(r"[\p{N}&&\W]"),
});

const NUM_UNITS: &[&str] = &[
    "ms", "us", "ns", "s", "%", "KB", "MB", "GB", "TB", "KiB", "MiB", "GiB", "TiB",
];

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_'
}

fn prev_char(s: &str, idx: usize) -> Option<char> {
    s[..idx].chars().next_back()
}

fn next_char(s: &str, idx: usize) -> Option<char> {
    s[idx..].chars().next()
}

/// Stand-ins that neither language takes for a word character (private use), that both do (letters),
/// and that both take for a space.
const NOT_WORD: std::ops::Range<u32> = 0xF_0000..0xF_FFFE;
const WORD: std::ops::Range<u32> = 0x2_0000..0x2_A6E0;
const SPACE: std::ops::Range<u32> = 0x2000..0x200B;

/// Runs `rules` on a text in which `\w`, `\b` and `\s` mean what they mean in Python.
///
/// Rust counts combining marks and joiners as word characters, Python counts numbers like `²`.
/// Only Python counts the separators U+001C to U+001F as spaces.
/// Each such character becomes a stand-in while the rules run.
fn with_python_words(text: &str, rules: impl FnOnce(&str) -> String) -> String {
    let r = &*RULES;
    let only_python_space = |c: char| matches!(c, '\u{1c}'..='\u{1f}');
    if !text.contains(only_python_space)
        && (text.is_ascii()
            || !(r.only_rust_word.is_match(text) || r.only_python_word.is_match(text)))
    {
        return rules(text);
    }
    let mut swapped: HashMap<char, char> = HashMap::new();
    let mut unused = (
        NOT_WORD.filter_map(char::from_u32),
        WORD.filter_map(char::from_u32),
        SPACE.filter_map(char::from_u32),
    );
    let mut replaced = String::with_capacity(text.len());
    let mut buffer = [0; 4];
    for c in text.chars() {
        let code = u32::from(c);
        let one: &str = c.encode_utf8(&mut buffer);
        let known = swapped.get(&c);
        let stand_in = if let Some(&to) = known {
            Some(to)
        } else if NOT_WORD.contains(&code) || (!c.is_ascii() && r.only_rust_word.is_match(one)) {
            unused.0.next()
        } else if WORD.contains(&code) || (!c.is_ascii() && r.only_python_word.is_match(one)) {
            unused.1.next()
        } else if SPACE.contains(&code) || only_python_space(c) {
            unused.2.next()
        } else {
            None
        };
        if let (None, Some(to)) = (known, stand_in) {
            swapped.insert(c, to);
        }
        replaced.push(stand_in.unwrap_or(c));
    }
    let originals: HashMap<char, char> = swapped.iter().map(|(&from, &to)| (to, from)).collect();
    rules(&replaced)
        .chars()
        .map(|c| originals.get(&c).copied().unwrap_or(c))
        .collect()
}

/// Scrub ANSI escapes, NUL bytes, credentials (incl. quoted and in URIs), tokens, and emails.
pub fn scrub_secrets(text: &str) -> String {
    with_python_words(text, scrub)
}

fn scrub(text: &str) -> String {
    let r = &*RULES;
    let cleaned = r.ansi.replace_all(text, "").replace('\0', "");
    let cleaned = r.uri_password.replace_all(&cleaned, "${1}***@");
    let cleaned = r.bearer_jwt.replace_all(&cleaned, "<TOKEN>");
    let cleaned = r.api_secret.replace_all(&cleaned, |caps: &Captures<'_>| {
        let Some(prefix) = caps.get(1) else {
            return "<SECRET>".to_owned();
        };
        // Keeps the key and the quotes around the value.
        let value = &caps[0][prefix.len()..];
        if value.trim_matches(['"', '\'']) == "<TOKEN>" {
            return caps[0].to_owned();
        }
        let quote = value.chars().next().filter(|c| matches!(c, '"' | '\''));
        let opening = quote.map(String::from).unwrap_or_default();
        let closing = if value.ends_with(&opening) {
            opening.as_str()
        } else {
            ""
        };
        format!("{}{opening}<SECRET>{closing}", prefix.as_str())
    });
    r.email.replace_all(&cleaned, "<EMAIL>").into_owned()
}

/// Collapse all whitespace runs into a single ASCII space and trim.
fn collapse_ws(text: &str) -> String {
    RULES.ws.replace_all(text, " ").trim().to_owned()
}

fn restore<'t>(text: &'t str, saved: &[String]) -> Cow<'t, str> {
    RULES.sentinel.replace_all(text, |caps: &Captures<'_>| {
        caps.get(1)
            .and_then(|m| m.as_str().parse::<usize>().ok())
            .and_then(|idx| saved.get(idx))
            .map_or("", String::as_str)
    })
}

fn stash(
    text: &str,
    re: &Regex,
    saved: &mut Vec<String>,
    keep: impl Fn(&str, usize, usize) -> bool,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for m in re.find_iter(text) {
        if m.start() < last || !keep(text, m.start(), m.end()) {
            continue;
        }
        out.push_str(&text[last..m.start()]);
        let idx = saved.len();
        // It can hold the marks of texts saved before it.
        saved.push(restore(m.as_str(), saved).into_owned());
        out.push_str(&format!("\0P{idx}\0"));
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

/// Replaces what `anchored` (a regex with `^`) finds where `starts` allows it to begin.
///
/// `find_iter` can't do this: after a match that a boundary check refuses, it goes on behind that
/// match, while Python tries again from its next character.
fn replace_at(
    text: &str,
    anchored: &Regex,
    starts: impl Fn(Option<char>, char) -> bool,
    keep: impl Fn(&str, usize) -> bool,
    mut replacement: impl FnMut(&mut String) -> Option<usize>,
) -> String {
    let mut out = String::with_capacity(text.len());
    let (mut last, mut at, mut before) = (0, 0, None);
    while let Some(c) = next_char(text, at) {
        if starts(before, c)
            && let Some(found) = anchored.find(&text[at..])
            && keep(text, at + found.end())
        {
            out.push_str(&text[last..at]);
            let used = replacement(&mut out).unwrap_or(found.end());
            at += used;
            last = at;
            before = prev_char(text, at);
        } else {
            at += c.len_utf8();
            before = Some(c);
        }
    }
    out.push_str(&text[last..]);
    out
}

/// Replaces each whole run of hexadecimal digits and colons that is an IPv6 address.
fn mask_bare_ipv6(text: &str) -> String {
    let in_address = |c: char| c.is_ascii_hexdigit() || c == ':';
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    let mut before: Option<char> = None;
    while let Some(start) = rest.find(in_address) {
        let (gap, tail) = rest.split_at(start);
        let end = tail.find(|c| !in_address(c)).unwrap_or(tail.len());
        let (run, after) = tail.split_at(end);
        out.push_str(gap);
        before = gap.chars().next_back().or(before);
        let bad_prev = matches!(before, Some(c) if is_word_char(c) || c == '<');
        let bad_next = matches!(after.chars().next(), Some(c) if is_word_char(c) || c == '>');
        if !bad_prev && !bad_next && RULES.ipv6_bare.is_match(run) {
            out.push_str("<IP>");
        } else {
            out.push_str(run);
        }
        before = run.chars().next_back();
        rest = after;
    }
    out.push_str(rest);
    out
}

fn mask_urls(text: &str) -> Cow<'_, str> {
    RULES.url.replace_all(text, |caps: &Captures<'_>| {
        let matched = caps.get(0).map_or("", |m| m.as_str());
        let trimmed = matched.trim_end_matches(['.', ',', ';', ':', ')', ']', '}', '<', '>']);
        let tail = &matched[trimmed.len()..];
        let scheme = matched.find("://").map_or(0, |at| at + 3);
        if trimmed.len() <= scheme {
            matched.to_owned()
        } else {
            format!("<URL>{tail}")
        }
    })
}

fn replace_with_filter(
    text: &str,
    re: &Regex,
    replacement: &str,
    keep: impl Fn(&str, usize, usize) -> bool,
) -> String {
    let mut out = String::with_capacity(text.len());
    let mut last = 0;
    for m in re.find_iter(text) {
        if m.start() < last || !keep(text, m.start(), m.end()) {
            continue;
        }
        out.push_str(&text[last..m.start()]);
        out.push_str(replacement);
        last = m.end();
    }
    out.push_str(&text[last..]);
    out
}

fn has_num_unit_suffix(after: &str) -> bool {
    NUM_UNITS.iter().any(|u| {
        after.strip_prefix(u).is_some_and(|rest| {
            !matches!(rest.chars().next(), Some(c) if is_word_char(c) || c == '>' || c == '\0')
        })
    })
}

/// Scrub secrets/PII, protect high-signal failure codes & `0`/`0%`/`100%`, and mask variables.
pub fn mask_message(text: &str) -> String {
    with_python_words(text, mask)
}

fn mask(text: &str) -> String {
    let r = &*RULES;
    let mut masked = collapse_ws(&scrub(text));
    let mut saved: Vec<String> = Vec::new();

    for pat in &r.protect[..6] {
        masked = stash(&masked, pat, &mut saved, |_, _, _| true);
    }
    // 100% / 0%
    masked = stash(
        &masked,
        &r.protect[6],
        &mut saved,
        |s, start, _| !matches!(prev_char(s, start), Some(c) if is_word_char(c) || c == '.'),
    );
    // 0 before /<digit> or /<NUM>
    masked = replace_at(
        &masked,
        &r.protect[7],
        |before, c| {
            c == '0' && !matches!(before, Some(b) if is_word_char(b) || matches!(b, '.' | '-'))
        },
        |_, _| true,
        |out| {
            out.push_str(&format!("\0P{}\0", saved.len()));
            saved.push("0".to_owned());
            // Leaves the "/..." for <NUM>.
            Some(1)
        },
    );
    // Standalone 0
    masked = stash(&masked, &r.protect[8], &mut saved, |s, start, end| {
        let bad_prev = matches!(prev_char(s, start), Some(c) if is_word_char(c) || matches!(c, '.' | '-' | ':' | '/'));
        let bad_next = matches!(next_char(s, end), Some(c) if is_word_char(c) || matches!(c, '.' | '-' | ':' | '/'));
        !bad_prev && !bad_next
    });

    masked = mask_urls(&masked).into_owned();
    masked = r.uuid.replace_all(&masked, "<UUID>").into_owned();
    masked = r.iso_ts.replace_all(&masked, "<TS>").into_owned();
    masked = r.nginx_ts.replace_all(&masked, "<TS>").into_owned();
    masked = r.syslog_ts.replace_all(&masked, "<TS>").into_owned();
    masked = r
        .ipv6_bracket_port
        .replace_all(&masked, "<IP>:<PORT>")
        .into_owned();
    masked = r.ipv6_bracket.replace_all(&masked, "<IP>").into_owned();
    masked = mask_bare_ipv6(&masked);
    masked = r.ipv4_port.replace_all(&masked, "<IP>:<PORT>").into_owned();
    masked = r.ipv4.replace_all(&masked, "<IP>").into_owned();
    masked = r.port_kv.replace_all(&masked, "${1}<PORT>").into_owned();
    masked = replace_at(
        &masked,
        &r.unix_path,
        |before, c| {
            c == '/'
                && !matches!(before, Some(b) if is_word_char(b) || matches!(b, '<' | '>' | ':'))
        },
        |_, _| true,
        |out| {
            out.push_str("<PATH>");
            None
        },
    );
    masked = r.hex_prefix.replace_all(&masked, "<HEX>").into_owned();
    masked = replace_with_filter(&masked, &r.hex_bare, "<HEX>", |s, start, end| {
        s[start..end]
            .bytes()
            .any(|b| matches!(b, b'a'..=b'f' | b'A'..=b'F'))
    });
    masked = replace_at(
        &masked,
        &r.num,
        |before, c| {
            (c == '-' || c.is_numeric())
                && !matches!(before, Some(b) if is_word_char(b) || b == '<' || b == '\0')
        },
        |s, end| {
            has_num_unit_suffix(&s[end..])
                || !matches!(next_char(s, end), Some(c) if is_word_char(c) || matches!(c, '.' | '>' | '\0'))
        },
        |out| {
            out.push_str("<NUM>");
            None
        },
    );

    collapse_ws(&restore(&masked, &saved))
}

/// Apply head+tail truncation to raw token IDs while preserving special token wrappers.
pub fn smart_head_tail(
    raw_ids: &[i64],
    max_length: usize,
    head_tokens: usize,
    tail_tokens: usize,
    prefix: &[i64],
    suffix: &[i64],
) -> Vec<i64> {
    let budget = max_length
        .saturating_sub(prefix.len() + suffix.len())
        .max(1);
    let mut out = Vec::with_capacity(max_length.min(prefix.len() + raw_ids.len() + suffix.len()));
    out.extend_from_slice(prefix);
    if raw_ids.len() <= budget {
        out.extend_from_slice(raw_ids);
    } else {
        let head = head_tokens.min(budget);
        let tail = tail_tokens.min(budget.saturating_sub(head));
        out.extend_from_slice(&raw_ids[..head]);
        if tail > 0 {
            out.extend_from_slice(&raw_ids[raw_ids.len() - tail..]);
        }
    }
    out.extend_from_slice(suffix);
    out
}

/// Cuts a tokenized text to `max_length` as the training code does.
///
/// `full` has the tokenizer's special tokens and `body` doesn't. The special tokens count towards
/// `max_length`, so the head and the tail are cut from the body only.
pub fn fit_token_ids(
    full: &[i64],
    body: &[i64],
    max_length: usize,
    head_tokens: usize,
    tail_tokens: usize,
) -> Vec<i64> {
    if full.len() <= max_length {
        return full.to_vec();
    }
    let start = (0..=full.len().saturating_sub(body.len()))
        .find(|&at| full[at..].starts_with(body))
        .unwrap_or(0);
    let end = (start + body.len()).min(full.len());
    smart_head_tail(
        body,
        max_length,
        head_tokens,
        tail_tokens,
        &full[..start],
        &full[end..],
    )
}

#[cfg(test)]
mod tests {
    use serde::Deserialize;

    use super::{fit_token_ids, mask_message, smart_head_tail};

    #[derive(Deserialize)]
    struct Case {
        name: String,
        input: String,
        expected: String,
    }

    #[test]
    fn matches_python_fixture_cases_and_is_idempotent() {
        let raw = include_str!("../fixtures/preprocess_cases.json");
        let cases: Vec<Case> = match serde_json::from_str(raw) {
            Ok(v) => v,
            Err(err) => panic!("invalid fixtures/preprocess_cases.json: {err}"),
        };
        assert!(cases.len() >= 14);
        for case in cases {
            let got = mask_message(&case.input);
            assert_eq!(got, case.expected, "case {}", case.name);
            assert_eq!(
                mask_message(&got),
                got,
                "idempotency failed for {}",
                case.name
            );
        }
    }

    #[test]
    fn head_tail_keeps_header_root_cause_and_special_tokens() {
        let raw: Vec<i64> = (10..40).collect();
        let got = smart_head_tail(&raw, 12, 6, 4, &[1], &[2]);
        assert_eq!(got, vec![1, 10, 11, 12, 13, 14, 15, 36, 37, 38, 39, 2]);
    }

    #[test]
    fn special_tokens_do_not_take_the_place_of_text() {
        let wrap = |body: &[i64]| [&[1], body, &[2]].concat();
        let long: Vec<i64> = (10..310).collect();
        let got = fit_token_ids(&wrap(&long), &long, 256, 180, 74);
        assert_eq!(got, wrap(&[&long[..180], &long[226..]].concat()));
        // Exactly as long as allowed: nothing is cut.
        let short: Vec<i64> = (10..264).collect();
        assert_eq!(
            fit_token_ids(&wrap(&short), &short, 256, 180, 74),
            wrap(&short)
        );
    }
}
