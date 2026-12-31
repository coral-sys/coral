//! **Every call of a root's session that may change it says that its gate and its target stay, and
//! that all tokens which went out are claimed**, as each of coral-runtime-serving's does. Every
//! root has this one text. Verus checks each such line where it stands; this counts that it stands
//! at each call.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
#[path = "../../serving/tests/support/gate_lines.rs"]
mod gate_lines;

const SESSION: &str = include_str!("../src/lib.rs");

/// The lines that each contract has.
const LINES: [&str; 3] = [
    "old(self).whole() ==> final(self).gate() == old(self).gate()",
    "final(self).whole() ==> final(self).all_claimed()",
    "final(self).target() == old(self).target()",
];

/// The clauses of a contract that `gate_lines::flat` gave: what stands between the commas outside
/// any bracket.
fn clauses(flat: &str) -> Vec<String> {
    let mut all = vec![String::new()];
    let mut depth = 0_i32;
    for c in flat.chars() {
        depth += i32::from("([{".contains(c)) - i32::from(")]}".contains(c));
        if c == ',' && depth == 0 {
            all.push(String::new());
        } else if let Some(last) = all.last_mut() {
            last.push(c);
        }
    }
    all
}

/// What `running` promises of the session that it gives. The lines of [`LINES`] speak of one that
/// is whole, so without this they would say nothing of any.
const STARTS: [&str; 2] = ["s.whole()", "s.all_claimed()"];

/// Those of [`STARTS`] that `running` in `text` does not promise on the one condition that it gives
/// a session: each has to be a conjunct of a clause of its `ensures` that has that condition and no
/// other.
fn not_given(text: &str) -> Vec<&'static str> {
    let of = text
        .split_once("\n    pub fn running(")
        .expect("the call that starts a session")
        .1;
    let contract = of
        .split_once("\n    {\n")
        .map_or(of, |(c, _)| c)
        .split_once("ensures")
        .map_or("", |(_, c)| c);
    let clauses = clauses(&gate_lines::flat(contract));
    let given = clauses
        .iter()
        .filter_map(|c| c.strip_prefix("rmatchesOk(s)==>"));
    let sure = given.filter(|c| !c.contains("==>") && !c.contains("||"));
    let all: Vec<&str> = sure.flat_map(|c| c.split("&&")).collect();
    STARTS.into_iter().filter(|s| !all.contains(s)).collect()
}

#[test]
fn a_session_that_starts_is_whole_and_claimed() {
    assert_eq!(not_given(SESSION), Vec::<&str>::new());
    // Planted: each taken out, and both on a condition of their own.
    for lost in STARTS {
        let without = SESSION.replacen(&format!(" && {lost}"), "", 1);
        assert_ne!(without, SESSION, "it stands there: {lost}");
        assert_eq!(not_given(&without), [lost]);
    }
    let first = "r matches Ok(s) ==> self.whole() &&";
    let on = SESSION.replacen(
        first,
        "r matches Ok(s) ==> self.lucky() ==> self.whole() &&",
        1,
    );
    assert_ne!(on, SESSION);
    assert_eq!(not_given(&on), STARTS);
}

/// The running session's part of the root's source: its own calls, and those that it has as the
/// seam's `Executor`, which stand there without a `pub`.
fn running(text: &str) -> String {
    let from = text
        .find("pub struct LmRunningSession<P: RootPicks> {")
        .expect("the running session");
    let to = text.find("pub struct LmIntake {").expect("what follows it");
    let part = &text[from..to];
    assert!(
        part.contains("\nimpl<P: RootPicks> Executor for LmRunningSession<P> {\n"),
        "the seam's calls stand beside its own"
    );
    part.replace("\n    fn ", "\n    pub fn ")
}

/// `gate_lines::silent` of the calls in `text`, whose contracts stand at the calls themselves.
fn silent(text: &str, line: &str) -> (Vec<String>, Vec<String>) {
    gate_lines::silent(text, line, |_, f| {
        f.split_once("\n    {\n")
            .map_or(f, |(contract, _)| contract)
            .to_string()
    })
}

#[test]
fn every_call_says_each_line() {
    for line in LINES {
        let (calls, lacks) = silent(&running(SESSION), line);
        assert!(
            ["wait_and_maybe_submit", "deliver_completed_tokens", "close"]
                .iter()
                .all(|n| calls.iter().any(|c| c == n)),
            "the calls are found: {calls:?}"
        );
        assert_eq!(
            lacks,
            Vec::<String>::new(),
            "these calls do not say `{line}`"
        );
    }
}

#[test]
fn a_call_that_is_silent_is_named() {
    let text = running(SESSION);
    let at = text.find("pub fn give_up(").expect("the call");
    let of_seam = "impl<P: RootPicks> Executor for LmRunningSession<P> {\n";
    for line in LINES {
        let from = at + text[at..].find(line).expect("its line");
        let without = format!("{}true{}", &text[..from], &text[from + line.len()..]);
        assert_eq!(silent(&without, line).1, ["give_up"]);
        let more =
            format!("{text}\n    pub fn new_call(\n        &mut self, x: u32) -> u32 {{ x }}\n");
        assert_eq!(silent(&more, line).1, ["new_call"]);
        let more = SESSION.replacen(
            of_seam,
            &format!("{of_seam}\n    fn seam_call(&mut self) {{}}\n"),
            1,
        );
        assert_eq!(silent(&running(&more), line).1, ["seam_call"]);
    }
}
