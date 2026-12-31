//! Which calls that may change a session say nothing of its gate, by the text of the source. Two
//! test targets compile this file: this crate's, and that of coral-runtime-root-session.

/// Uses the session up, so no gate is left to speak of.
const ENDS: &str = "close";

/// The code of `text` without its comment lines and without any layout, so that a line which the
/// formatter breaks in two reads as before: no white space, and no comma before a closing bracket.
pub fn flat(text: &str) -> String {
    let code = text.lines().filter(|l| !l.trim_start().starts_with("//"));
    let bare: String = code.flat_map(str::split_whitespace).collect();
    bare.replace(",)", ")")
}

/// The names of the calls in `text` that take the session by `&mut` or by value, and those among
/// them whose contract has no `line` in its code, however it is laid out. `contract` gives a call's
/// contract from its name and its text, which runs up to the next call.
pub fn silent(
    text: &str,
    line: &str,
    contract: impl Fn(&str, &str) -> String,
) -> (Vec<String>, Vec<String>) {
    let calls: Vec<(&str, &str)> = text
        .split("pub fn ")
        .skip(1)
        .filter_map(|f| {
            let (name, args) = f.split_once('(')?;
            let changes = ["&mut self", "self", "mut self"].iter().any(|s| {
                args.trim_start()
                    .strip_prefix(s)
                    .is_some_and(|r| r.starts_with([',', ')']))
            });
            changes.then_some((name, args))
        })
        .collect();
    let line = flat(line);
    let says = |n: &str, f: &str| flat(&contract(n, f)).contains(&line);
    let lacks = calls
        .iter()
        .filter(|(n, f)| *n != ENDS && !says(n, f))
        .map(|(n, _)| n.to_string())
        .collect();
    (calls.iter().map(|(n, _)| n.to_string()).collect(), lacks)
}
