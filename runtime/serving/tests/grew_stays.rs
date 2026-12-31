//! **Every call that may change a checked execution says that the session grew**
//! (`ExecutionState::grew`). `overlap::theorem_over_stays` rests on that alone: a request that is
//! over stays over and its client gets nothing more, whatever is called. A call that were silent on
//! it would leave that sentence without a red proof. Verus checks each such line where it stands;
//! this counts that it stands at each call, also at the next one that somebody writes. It stands in
//! this crate, which calls them all, beside the test of the gate's lines.
#[path = "support/gate_lines.rs"]
mod gate_lines;

use std::io;
use std::path::Path;

/// What a contract says itself.
const GREW: &str = ".execution_state().grew(&self.execution_state())";

/// Every source file of the checked execution, one after another.
fn sources(dir: &Path, all: &mut Vec<String>) -> io::Result<()> {
    for f in std::fs::read_dir(dir)? {
        let at = f?.path();
        if at.is_dir() {
            sources(&at, all)?;
        } else if at.extension().is_some_and(|x| x == "rs") {
            all.push(std::fs::read_to_string(&at)?);
        }
    }
    Ok(())
}

fn read() -> io::Result<Vec<String>> {
    let mut all = vec![];
    sources(
        &Path::new(env!("CARGO_MANIFEST_DIR")).join("../session/src/execution_state"),
        &mut all,
    )?;
    Ok(all)
}

/// The text of every `impl` of the owner.
fn owner(files: &[String]) -> String {
    let of_owner = |b: &&str| {
        b.split_once('{')
            .is_some_and(|(head, _)| head.contains("> CheckedExecution<"))
    };
    let blocks = files
        .iter()
        .flat_map(|f| f.split("\nimpl").skip(1).filter(of_owner));
    blocks
        .map(|b| b.split_once("\n}\n").map_or(b, |(body, _)| body))
        .collect::<Vec<_>>()
        .join("\n")
}

/// Whether the sentence with this name, which a contract gives for the session before and after it,
/// says that the session grew.
fn tells(files: &[String], name: &str) -> bool {
    let head = format!("spec fn {name}");
    files.iter().any(|f| {
        f.match_indices(&head).any(|(i, _)| {
            let rest = &f[i + head.len()..];
            let end = ["\n    }\n", "\n}\n"]
                .iter()
                .filter_map(|e| rest.find(e))
                .min();
            let body = end.map_or("", |e| &rest[..e]);
            rest.starts_with(['(', '<'])
                && (body.contains("self.grew(old)")
                    || body.contains("b.grew(&a)")
                    || body.contains("last.grew(self)"))
        })
    })
}

/// `gate_lines::silent` of the owner's calls. A contract says it itself, or by one of these
/// sentences on both sessions.
fn silent(files: &[String]) -> (Vec<String>, Vec<String>) {
    gate_lines::silent(&owner(files), GREW, |_, f| {
        let contract = f
            .split_once("ensures")
            .and_then(|(_, b)| b.split_once("\n    {\n"))
            .map_or("", |(c, _)| c);
        let flat = contract.split_whitespace().collect::<Vec<_>>().join(" ");
        let shared = flat
            .split("execution_state().")
            .skip(1)
            .chain(flat.split(' '))
            .filter_map(|p| p.split_once('('));
        let by_name = shared
            .map(|(n, _)| n)
            .any(|n| !n.is_empty() && !n.contains('.') && tells(files, n));
        if by_name {
            GREW.to_string()
        } else {
            flat
        }
    })
}

#[test]
fn every_call_says_that_the_session_grew() -> io::Result<()> {
    let (calls, lacks) = silent(&read()?);
    // Of the owner's own file and of those by request slots.
    for name in [
        "admit_waiting",
        "deliver",
        "propose",
        "wait_and_maybe_submit",
        "deliver_completed_tokens",
        "submit_batch",
        "try_allocate_pages",
        "invalidate_cached_prefix",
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
        "these calls do not say `{GREW}`"
    );
    Ok(())
}

#[test]
fn a_call_that_is_silent_is_named() -> io::Result<()> {
    let files = read()?;
    // The call by request slots that says it itself.
    let at = "pub fn deliver_completed_tokens(";
    let without = files.iter().map(|f| match f.split_once(at) {
        Some((a, b)) => format!("{a}{at}{}", b.replacen(GREW, " true", 1)),
        None => f.clone(),
    });
    assert_eq!(
        silent(&without.collect::<Vec<_>>()).1,
        ["deliver_completed_tokens"]
    );
    // The sentence that eight of them share.
    let without = files.iter().map(|f| {
        f.replace(
            "b.holds() && b.grew(&a) && b.same_clients(&a)",
            "b.holds() && b.same_clients(&a)",
        )
    });
    let lacks = silent(&without.collect::<Vec<_>>()).1;
    assert!(
        lacks.iter().any(|n| n == "try_allocate_pages")
            && lacks.iter().any(|n| n == "cache_full_pages"),
        "{lacks:?}"
    );
    // A new one.
    let mut more = files;
    more.push(
        "\nimpl<W> CheckedExecution<W> {\n    pub fn new_call(self, x: u32) -> (o: Self)\n    {\n        self\n    }\n}\n"
            .to_string(),
    );
    assert_eq!(silent(&more).1, ["new_call"]);
    Ok(())
}
