//! **Every call that may change a running session says that its gate stays.** A caller asks, lets
//! the session work and reads: if one call between them were silent on the gate, the caller could
//! not say that its stream is of the session it holds, and no proof here would be red. Verus checks
//! each such line where it stands; this counts that it stands at each call, also at the next one
//! that somebody writes. The same of the line that says that every token which went out is claimed:
//! a server that never calls `claim_for_stream` has that line alone.
#[path = "support/gate_lines.rs"]
mod gate_lines;

use std::io;
use std::path::Path;

const SAYS: &str = include_str!("../src/says.rs");

/// The lines that each contract has: the gate stays, what went out through it is claimed, and the
/// target stays, and with it the pins that the root says of it.
const STAYS: &str = "self.gate() == old.gate()";
const CLAIMED: &str = "self.whole() ==> self.all_claimed()";
const TARGET: &str = "self.target() == old.target()";

/// The text of every `impl` of the running session, in whichever file of this crate it stands: a
/// call in a new file is asked too. So is one that only this crate may call by its name: a caller
/// outside reaches it by the trait `BatchExecutor`.
fn running() -> io::Result<String> {
    fn read(dir: &Path, all: &mut String) -> io::Result<()> {
        for f in std::fs::read_dir(dir)? {
            let at = f?.path();
            if at.is_dir() {
                read(&at, all)?;
            } else if at.extension().is_some_and(|x| x == "rs") {
                let text = std::fs::read_to_string(&at)?;
                let of_session = |b: &&str| {
                    b.split_once('{')
                        .is_some_and(|(head, _)| head.contains("> RunningSession<"))
                };
                for b in text.split("\nimpl").skip(1).filter(of_session) {
                    all.push_str(b.split_once("\n}\n").map_or(b, |(body, _)| body));
                    all.push('\n');
                }
            }
        }
        Ok(())
    }
    let mut all = String::new();
    read(&Path::new(env!("CARGO_MANIFEST_DIR")).join("src"), &mut all)?;
    Ok(all.replace("pub(crate) fn ", "pub fn "))
}

/// `gate_lines::silent` of the calls in `running`. The contract of each is what `says` has under
/// the name that the call ensures: its own, or one that several calls share.
fn silent(running: &str, says: &str, line: &str) -> (Vec<String>, Vec<String>) {
    gate_lines::silent(running, line, |_, f| {
        let f = gate_lines::flat(f);
        let named = f
            .split_once("(old(self)")
            .and_then(|(before, _)| before.rsplit_once("final(self)."));
        let head = named.map(|(_, name)| format!("pub open spec fn {name}("));
        let body = head
            .and_then(|h| says.split_once(&h))
            .and_then(|(_, b)| b.split_once("\n    }\n"));
        body.map_or(String::new(), |(b, _)| b.to_string())
    })
}

#[test]
fn every_call_says_each_line() -> io::Result<()> {
    let running = running()?;
    for line in [STAYS, CLAIMED, TARGET] {
        let (calls, lacks) = silent(&running, SAYS, line);
        // `propose` and the calls by request slots stand in files of their own.
        for name in [
            "propose",
            "wait_and_maybe_submit_batched_requests",
            "deliver_completed_tokens",
            "cache_full_pages",
            "close",
        ] {
            assert!(
                calls.iter().any(|n| n == name),
                "`{name}` is found: {calls:?}"
            );
        }
        assert_eq!(
            lacks,
            Vec::<String>::new(),
            "these calls do not say `{line}`"
        );
    }
    Ok(())
}

#[test]
fn a_call_that_is_silent_is_named() -> io::Result<()> {
    let running = running()?;
    for line in [STAYS, CLAIMED, TARGET] {
        let at = SAYS
            .find("fn give_up_says(")
            .expect("the contract of give_up");
        let at = at + SAYS[at..].find(line).expect("its line");
        let without = format!("{}true{}", &SAYS[..at], &SAYS[at + line.len()..]);
        assert_eq!(silent(&running, &without, line).1, ["give_up"]);
        let more = format!(
            "{}\n    pub fn new_call(\n        &mut self, x: u32) -> u32 {{ x }}\n",
            running
        );
        assert_eq!(silent(&more, SAYS, line).1, ["new_call"]);
    }
    Ok(())
}
