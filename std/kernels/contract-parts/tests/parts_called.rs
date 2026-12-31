//! **Every part of the library is one that a card's contract has**, itself or through another part.
//! A part is trusted, so one that nobody calls is a statement that people read for nothing.
#![allow(
    clippy::expect_used,
    reason = "integration test target: helpers fail the test loudly"
)]
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

/// The Rust files under `dir`, but for those of tests.
fn files(dir: &Path) -> Vec<PathBuf> {
    let mut all = vec![];
    for entry in std::fs::read_dir(dir).expect("a folder") {
        let path = entry.expect("an entry").path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_dir() {
            all.extend(files(&path));
        } else if name.ends_with(".rs") && !name.ends_with("tests.rs") {
            all.push(path);
        }
    }
    all
}

/// The words of the code of `text`, without its comments.
fn words(text: &str) -> BTreeSet<String> {
    let code = text.lines().map(|l| l.split("//").next().unwrap_or(""));
    let all = code.flat_map(|l| l.split(|c: char| !c.is_alphanumeric() && c != '_'));
    all.filter(|w| !w.is_empty()).map(str::to_string).collect()
}

/// The parts of a file, each with the words of its text.
fn parts(text: &str) -> BTreeMap<String, BTreeSet<String>> {
    let is_part = |l: &&str| l.starts_with("#[part]");
    let mut all: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for item in text.split("\n}\n") {
        let Some(first) = item.lines().find(is_part) else {
            continue;
        };
        let own = item.split_once(first).expect("its attribute").1;
        let name = own.split("pub fn ").nth(1).expect("a part is a function");
        let end = name.find(['<', '(']).expect("its parameters");
        all.entry(name[..end].to_string())
            .or_default()
            .extend(words(own));
    }
    all
}

/// The parts of `all` that `called` names, and those that these name in turn, are not in the
/// answer.
fn uncalled(all: &BTreeMap<String, BTreeSet<String>>, called: &BTreeSet<String>) -> Vec<String> {
    let mut reached: BTreeSet<&String> = all.keys().filter(|n| called.contains(*n)).collect();
    let mut todo: Vec<&String> = reached.iter().copied().collect();
    while let Some(n) = todo.pop() {
        for more in all.keys().filter(|m| all[n].contains(*m)) {
            if reached.insert(more) {
                todo.push(more);
            }
        }
    }
    all.keys()
        .filter(|n| !reached.contains(n))
        .cloned()
        .collect()
}

#[test]
fn every_part_is_called_by_a_contract_of_a_card() {
    let here = Path::new(env!("CARGO_MANIFEST_DIR"));
    let read = |p: &PathBuf| std::fs::read_to_string(p).expect("a file");
    let mut all: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for path in files(&here.join("src")) {
        for (name, of) in parts(&read(&path)) {
            all.entry(name).or_default().extend(of);
        }
    }
    // The cards' crates that take parts of this library.
    let kernels = here.parent().expect("the folder of the kernels' crates");
    let mut called = BTreeSet::new();
    let mut crates = 0;
    for entry in std::fs::read_dir(kernels).expect("the crates") {
        let src = entry.expect("a crate").path().join("src");
        if src.starts_with(here) || !src.is_dir() {
            continue;
        }
        let texts: Vec<String> = files(&src).iter().map(read).collect();
        let takers = texts
            .iter()
            .filter(|t| t.contains("use coral_kernel_contract_parts::"));
        let before = called.len();
        called.extend(takers.flat_map(|t| words(t)));
        crates += usize::from(called.len() > before);
    }
    assert!(
        all.len() > 100 && crates > 5,
        "{} parts, {crates} crates",
        all.len()
    );
    assert_eq!(uncalled(&all, &called), Vec::<String>::new());
    // A function without the attribute is no part.
    let found = parts("#[part]\npub fn a<n>() {\n}\n#[part]\npub fn b() {\n}\npub fn c() {\n}\n");
    assert_eq!(found.keys().collect::<Vec<_>>(), ["a", "b"]);
    // Planted: a part more, which nobody calls, and one that it alone calls.
    let mut more = all;
    more.insert("alone".into(), ["its_own".to_string()].into());
    more.insert("its_own".into(), BTreeSet::new());
    assert_eq!(uncalled(&more, &called), ["alone", "its_own"]);
}
