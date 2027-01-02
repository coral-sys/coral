//! Reads the premise ledger (`core/spec/premises`, one TOML file per premise). The build script and
//! the crate's tests both compile this file.
use std::path::Path;

/// The keys that a premise may have.
const KEYS: [&str; 10] = [
    "names",
    "kind",
    "status",
    "owner",
    "note",
    "not_a_premise",
    "crate",
    "gap",
    "trust_row",
    "rule",
];

/// An open premise: its name (the file's, without `.toml`), and the decode rule that it is about,
/// if it is about only one.
pub type LedgerPremise = (String, Option<String>);

/// Splits `s` into the quoted text that it begins with, as written and without its quotes, and the
/// rest. `None`: `s` does not begin with a quoted text, or begins with a multi-line one (`"""`).
fn quoted(s: &str) -> Option<(&str, &str)> {
    let s = s.strip_prefix('"')?;
    let mut escaped = false;
    let end = s.find(|c| {
        let ends = c == '"' && !escaped;
        escaped = c == '\\' && !escaped;
        ends
    })?;
    let rest = &s[end + 1..];
    (!rest.starts_with('"')).then_some((&s[..end], rest))
}

/// Whether `s` is one quoted text, or a list of them, and nothing more.
fn is_value(s: &str) -> bool {
    let Some(mut list) = s.strip_prefix('[') else {
        return quoted(s).is_some_and(|(_, rest)| rest.is_empty());
    };
    loop {
        list = match quoted(list) {
            Some((_, rest)) => rest,
            None => return list == "]",
        };
        match list.strip_prefix(", ") {
            Some(more) => list = more,
            None => return list == "]",
        }
    }
}

/// **The keys and values of a premise**, in file order. Only a small part of TOML is accepted: each
/// line is empty, a comment, or `<key> = <value>` without indentation. The key must be known and
/// given once, and the value is one quoted text or a list of them. So no text can be mistaken for a
/// key, and a misspelled key is refused.
fn fields(text: &str) -> Result<Vec<(&str, &str)>, String> {
    let mut out: Vec<(&str, &str)> = Vec::new();
    for l in text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let (key, value) = l
            .split_once(" = ")
            .ok_or(format!("`{l}` is not `<key> = <value>`"))?;
        if !KEYS.contains(&key) {
            return Err(format!("`{key}` is no key of a premise"));
        }
        if !is_value(value) {
            return Err(format!(
                "the value of {key} is neither a text on one line nor a list of them"
            ));
        }
        if out.iter().any(|(k, _)| *k == key) {
            return Err(format!("{key} is given twice"));
        }
        out.push((key, value));
    }
    Ok(out)
}

/// What a premise says of itself: `None` for a `Trusted` one; for an `Unresolved` one, the rule
/// that it is about, if any. Refused: a missing or other status; a rule that is not in `rules`; and
/// a rule on any premise other than an open gap of `reachable`, since only such a gap can be about
/// one rule while every other premise is about all of them.
fn read_premise(text: &str, rules: &[String]) -> Result<Option<Option<String>>, String> {
    let fields = fields(text)?;
    let of = |key: &str| fields.iter().find(|(k, _)| *k == key).map(|(_, v)| *v);
    let rule = match of("rule") {
        None => None,
        Some(v) => match rules.iter().find(|id| v == format!("\"{id}\"")) {
            Some(id) => Some(id.to_string()),
            None => return Err(format!("rule {v} is no decode rule of std/decode")),
        },
    };
    if rule.is_some() && (of("kind"), of("names")) != (Some("\"gap\""), Some("[\"reachable\"]")) {
        return Err("only a gap of `reachable` is about one rule".to_string());
    }
    match (of("status"), rule) {
        (Some("\"Unresolved\""), rule) => Ok(Some(rule)),
        (Some("\"Trusted\""), None) => Ok(None),
        (Some("\"Trusted\""), Some(_)) => Err("a premise that is not open says a rule".to_string()),
        (status, _) => Err(format!(
            "status {status:?}, not one of Unresolved and Trusted"
        )),
    }
}

/// The premises of `ledger` whose status is `Unresolved`, sorted, and the number of `Trusted` ones.
/// A premise that cannot be read (`fields`, `read_premise`) and a ledger without premises are
/// refused, so that no premise is dropped in silence.
pub fn read_ledger(ledger: &Path, rules: &[String]) -> Result<(Vec<LedgerPremise>, usize), String> {
    let at = |p: &Path, e: std::io::Error| format!("{}: {e}", p.display());
    let (mut open, mut trusted) = (Vec::new(), 0);
    for entry in std::fs::read_dir(ledger).map_err(|e| at(ledger, e))? {
        let path = entry.map_err(|e| at(ledger, e))?.path();
        let file = path
            .file_name()
            .unwrap_or_default()
            .to_string_lossy()
            .into_owned();
        let Some(name) = file.strip_suffix(".toml") else {
            continue;
        };
        let text = std::fs::read_to_string(&path).map_err(|e| at(&path, e))?;
        match read_premise(&text, rules).map_err(|why| format!("{}: {why}", path.display()))? {
            Some(rule) => open.push((name.to_string(), rule)),
            None => trusted += 1,
        }
    }
    if open.is_empty() && trusted == 0 {
        return Err(format!("{}: no premise", ledger.display()));
    }
    open.sort();
    Ok((open, trusted))
}

/// One outside operator or law plugin stamp declared by the builder in the file named by
/// `CORAL_VERUS_STAMPS`. This build checks the manifest format only; it does not run Verus or
/// verify the plugin's sources.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct PluginStampEntry {
    /// `"operator"` or `"law"`.
    pub kind: String,
    /// The plugin's registered id (`Named::id_exec`), which must not begin with `coral/`.
    pub id: String,
    /// The crate that defines the plugin.
    pub crate_name: String,
    /// Lowercase hex SHA-256 of the plugin sources, as declared by the builder (64 hex digits).
    pub source_sha256: String,
    /// The Verus version declared by the builder.
    pub verus_version: String,
}

/// The keys accepted inside a `[[stamp]]` block of a Verus stamp manifest.
const STAMP_KEYS: [&str; 5] = ["kind", "id", "crate", "source_sha256", "verus_version"];

/// Whether `s` is 64 lowercase ASCII hex digits (one SHA-256 digest).
fn is_hex_sha256(s: &str) -> bool {
    s.len() == 64
        && s.bytes()
            .all(|b| b.is_ascii_hexdigit() && !b.is_ascii_uppercase())
}

/// Parses one quoted string value without escapes, refusing empty strings and trailing text.
fn plain_quoted(s: &str) -> Option<&str> {
    let (inner, rest) = quoted(s)?;
    if !rest.is_empty() || inner.contains('\\') || inner.is_empty() {
        return None;
    }
    Some(inner)
}

/// Validates and finishes one `[[stamp]]` block.
fn finish_stamp(fields: &[(&str, &str)]) -> Result<PluginStampEntry, String> {
    let get = |key: &str| {
        fields
            .iter()
            .find(|(k, _)| *k == key)
            .map(|(_, v)| *v)
            .ok_or_else(|| format!("missing `{key}` in [[stamp]]"))
    };
    let kind = get("kind")?;
    if kind != "operator" && kind != "law" {
        return Err(format!("kind `{kind}` must be \"operator\" or \"law\""));
    }
    let id = get("id")?;
    if id.starts_with("coral/") {
        return Err(format!(
            "outside plugin id `{id}` must not begin with coral/"
        ));
    }
    let crate_name = get("crate")?;
    let source_sha256 = get("source_sha256")?;
    if !is_hex_sha256(source_sha256) {
        return Err(format!(
            "source_sha256 `{source_sha256}` must be 64 lowercase hex digits"
        ));
    }
    let verus_version = get("verus_version")?;
    Ok(PluginStampEntry {
        kind: kind.to_string(),
        id: id.to_string(),
        crate_name: crate_name.to_string(),
        source_sha256: source_sha256.to_string(),
        verus_version: verus_version.to_string(),
    })
}

/// Parses a `CORAL_VERUS_STAMPS` manifest strictly fail-closed: blank lines and `#` comments are
/// ignored, each entry starts with `[[stamp]]`, every required key (`kind`, `id`, `crate`,
/// `source_sha256`, `verus_version`) is given once, `id` never begins with `coral/`, and no
/// `(kind, id)` appears twice.
pub fn parse_plugin_stamps(text: &str) -> Result<Vec<PluginStampEntry>, String> {
    let mut entries = Vec::new();
    let mut current: Option<Vec<(&str, &str)>> = None;
    for (line_no, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if line == "[[stamp]]" {
            if let Some(fields) = current.take() {
                entries.push(finish_stamp(&fields)?);
            }
            current = Some(Vec::new());
            continue;
        }
        let Some(fields) = current.as_mut() else {
            return Err(format!(
                "line {}: expected `[[stamp]]` before `{line}`",
                line_no + 1
            ));
        };
        let (key, value) = line
            .split_once(" = ")
            .ok_or_else(|| format!("line {}: `{line}` is not `<key> = <value>`", line_no + 1))?;
        if !STAMP_KEYS.contains(&key) {
            return Err(format!(
                "line {}: `{key}` is not a key of a plugin stamp",
                line_no + 1
            ));
        }
        let value = plain_quoted(value).ok_or_else(|| {
            format!(
                "line {}: value of `{key}` must be a non-empty plain quoted string",
                line_no + 1
            )
        })?;
        if fields.iter().any(|(k, _)| *k == key) {
            return Err(format!("line {}: `{key}` is given twice", line_no + 1));
        }
        fields.push((key, value));
    }
    if let Some(fields) = current {
        entries.push(finish_stamp(&fields)?);
    }
    entries.sort();
    for adj in entries.windows(2) {
        if adj[0].kind == adj[1].kind && adj[0].id == adj[1].id {
            return Err(format!(
                "duplicate plugin stamp for {} `{}`",
                adj[0].kind, adj[0].id
            ));
        }
    }
    Ok(entries)
}

/// Reads and validates a `CORAL_VERUS_STAMPS` manifest file.
pub fn read_plugin_stamps(path: &Path) -> Result<Vec<PluginStampEntry>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse_plugin_stamps(&text).map_err(|why| format!("{}: {why}", path.display()))
}
