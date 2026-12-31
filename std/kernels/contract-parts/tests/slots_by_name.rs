//! **A buffer that a contract hands to a shared list of slots has the list's own name for it.**
//! `..forward_slots::<..>(io.out, io.q, .., lengths, near, counter)` goes by place, and `lengths`
//! and `near` have one shape and one format: no builder sees them change places. So the last word
//! of each argument is the name of the parameter that it stands for: `io.lens` for `lens`. A
//! contract that has another name for a good reason says `let lens = io.other;`.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

/// The Rust files under `dir`.
fn files(dir: &Path) -> Vec<PathBuf> {
    let entries = std::fs::read_dir(dir).expect("a folder");
    let all = entries.map(|e| e.expect("an entry").path());
    all.flat_map(|p| if p.is_dir() { files(&p) } else { vec![p] })
        .filter(|p| p.extension().is_some_and(|e| e == "rs"))
        .collect()
}

/// `text` without its comments, and without the signs that are no bracket here: `<=`, `->` and
/// `==>`.
fn code(text: &str) -> String {
    let lines = text.lines().map(|l| l.split("//").next().unwrap_or(""));
    let code = lines.collect::<Vec<_>>().join("\n");
    code.replace("-> SlotSet", "gives SlotSet")
        .replace("==>", "")
        .replace("->", "")
        .replace("<=", "")
}

/// What stands between the bracket that `text` begins with and the one that closes it, and what is
/// behind that. None: `text` begins with no such bracket, or it is never closed.
fn within(text: &str) -> Option<(&str, &str)> {
    let mut open = 0;
    if !text.starts_with(['(', '<', '[', '{']) {
        return None;
    }
    for (i, c) in text.char_indices() {
        match c {
            '(' | '<' | '[' | '{' => open += 1,
            ')' | '>' | ']' | '}' => open -= 1,
            _ => {}
        }
        if open == 0 {
            return Some((&text[1..i], &text[i + 1..]));
        }
    }
    None
}

/// The parts of `text` between its commas, but for those inside of brackets.
fn listed(text: &str) -> Vec<&str> {
    let (mut all, mut from, mut open) = (vec![], 0, 0);
    for (i, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' | '<' => open += 1,
            ')' | ']' | '}' | '>' => open -= 1,
            ',' if open == 0 => {
                all.push(text[from..i].trim());
                from = i + 1;
            }
            _ => {}
        }
    }
    all.push(text[from..].trim());
    all.retain(|x| !x.is_empty());
    all
}

/// The word that `text` begins with.
fn word(text: &str) -> &str {
    let end = text.find(|c: char| !c.is_alphanumeric() && c != '_');
    &text[..end.unwrap_or(text.len())]
}

/// The lists of slots in `text`, each with the names of the buffers that it takes.
fn lists(text: &str) -> BTreeMap<String, Vec<String>> {
    let functions = text.split("pub fn ").skip(1);
    functions
        .filter_map(|f| {
            let name = word(f);
            let (_, rest) = within(&f[name.len()..])?;
            let (made, rest) = within(rest)?;
            let names = listed(made).into_iter().map(|m| word(m).to_string());
            let names: Vec<_> = names.collect();
            let is_list = rest.trim_start().starts_with("gives SlotSet");
            is_list.then(|| (name.to_string(), names))
        })
        .collect()
}

/// How many calls of `lists` there are in `text`, and those with an argument of another name.
fn calls(text: &str, lists: &BTreeMap<String, Vec<String>>) -> (usize, Vec<String>) {
    let (mut many, mut wrong) = (0, vec![]);
    for at in text.split("..").skip(1) {
        let name = word(at);
        let Some(names) = lists.get(name) else {
            continue;
        };
        let given = at[name.len()..].strip_prefix("::").and_then(within);
        let given = given.and_then(|(_, rest)| within(rest));
        let given = listed(given.expect("a call of a list has its arguments").0);
        let last = |a: &str| a.rsplit('.').next().unwrap_or(a).to_string();
        let said: Vec<_> = given.into_iter().map(last).collect();
        many += 1;
        if said != *names {
            wrong.push(format!("{name} takes {names:?}, and is given {said:?}"));
        }
    }
    (many, wrong)
}

#[test]
fn each_buffer_of_a_shared_list_is_given_by_its_name() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let kernels = here.parent().expect("the folder of the kernels' crates");
    let texts: Vec<String> = std::fs::read_dir(kernels)
        .expect("the kernels' crates")
        .map(|e| e.expect("a crate").path().join("src"))
        // The macro's own table has the form of a list, and no list.
        .filter(|src| src.is_dir() && !src.ends_with("contract-forms/src"))
        .flat_map(|src| files(&src))
        .map(|p| code(&std::fs::read_to_string(p).expect("a file")))
        .collect();
    let mut lists: BTreeMap<_, _> = texts.iter().flat_map(|t| lists(t)).collect();
    let there: usize = texts
        .iter()
        .map(|t| t.matches("gives SlotSet").count())
        .sum();
    assert_eq!(lists.len(), there, "a list that this test cannot read");
    lists.retain(|_, names| !names.is_empty());
    let (mut many, mut wrong) = (0, vec![]);
    for t in &texts {
        let (n, w) = calls(t, &lists);
        many += n;
        wrong.extend(w);
    }
    println!("{many} calls of {} lists that take buffers", lists.len());
    assert!(lists.len() > 3 && many > lists.len(), "{many} calls");
    assert_eq!(wrong, Vec::<String>::new());
    for name in lists.keys() {
        let called = |t: &String| t.contains(&format!("..{name}::"));
        assert!(texts.iter().any(called), "nobody calls {name}");
    }
    // Planted: two buffers of one shape change places in one call of a text that stands.
    let (now, swapped) = ("lengths, near,", "near, lengths,");
    let one = texts.iter().find(|t| t.contains("..forward_slots::<"));
    let one = one.expect("a contract with the list").split_whitespace();
    let one = one.collect::<Vec<_>>().join(" ");
    let (before, call) = one.split_once("..forward_slots::<").expect("its call");
    let planted = format!(
        "{before}..forward_slots::<{}",
        call.replacen(now, swapped, 1)
    );
    assert_ne!(planted, one, "nothing was planted");
    let (_, wrong) = calls(&planted, &lists);
    assert!(
        wrong.len() == 1 && wrong[0].starts_with("forward_slots"),
        "{wrong:?}"
    );
}
