//! **A program that holds nothing without the flag of `run.sh` cannot be run without it.** Without
//! it `cargo test --test fake_serve_h100` ends green with "0 passed": the whole program stands
//! behind `cfg(coral_fake_driver)`, which `run.sh` alone gives. Each such program needs the feature
//! `only-by-run-sh` in `Cargo.toml`, so cargo refuses to run it by its name, and a run of the whole
//! crate leaves it out. This holds the rows to the files.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

const FEATURE: &str = "required-features = [\"only-by-run-sh\"]";

/// Whether a build without the flag finds no test in this text of a program: all of it stands
/// behind the flag, or its own `main` is empty then.
fn empty_without_the_flag(text: &str) -> bool {
    let lines: Vec<&str> = text.lines().map(str::trim_end).collect();
    lines.contains(&"#![cfg(coral_fake_driver)]")
        || lines.windows(2).any(|w| {
            w[0] == "#[cfg(not(coral_fake_driver))]"
                && w[1].trim_start_matches("pub(crate) ") == "fn main() {}"
        })
}

/// The names of the `[[test]]` tables of a manifest that need the feature.
fn named(manifest: &str) -> BTreeSet<String> {
    manifest
        .split("\n[")
        .filter_map(|t| t.strip_prefix("[test]]\n"))
        .filter(|t| t.lines().any(|l| l == FEATURE))
        .filter_map(|t| {
            t.lines()
                .find_map(|l| l.strip_prefix("name = \"")?.strip_suffix('"'))
        })
        .map(str::to_owned)
        .collect()
}

/// The programs of `tests/`, `x.rs` or `x/main.rs`, that are empty without the flag.
fn empty_ones(tests: &Path) -> BTreeSet<String> {
    let mut out = BTreeSet::new();
    for entry in fs::read_dir(tests).expect("the crate's tests") {
        let path = entry.expect("a file of tests/").path();
        let root = if path.is_dir() {
            path.join("main.rs")
        } else {
            path.clone()
        };
        if root.extension().is_some_and(|x| x == "rs")
            && root.is_file()
            && empty_without_the_flag(&fs::read_to_string(&root).expect("a program's text"))
        {
            out.insert(
                path.file_stem()
                    .expect("a name")
                    .to_string_lossy()
                    .into_owned(),
            );
        }
    }
    out
}

#[test]
fn the_programs_of_the_pretend_cards_run_by_run_sh_alone() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let (rows, files) = (
        named(&fs::read_to_string(root.join("Cargo.toml")).expect("the manifest")),
        empty_ones(&root.join("tests")),
    );
    assert!(files.len() > 100, "{} programs found", files.len());
    let (lack, more): (Vec<_>, Vec<_>) = (
        files.difference(&rows).collect(),
        rows.difference(&files).collect(),
    );
    let paste: String = lack
        .iter()
        .map(|n| format!("[[test]]\nname = \"{n}\"\n{FEATURE}\n\n"))
        .collect();
    assert!(
        lack.is_empty() && more.is_empty(),
        "tests/fake-driver/Cargo.toml: without the flag of run.sh the programs {lack:?} are empty, and cargo would end green on them. Paste this, or its third line alone where the \
         program has its table already:\n\n{paste}These have that line and are not empty, or are gone; take it away: {more:?}"
    );
}

/// How often these texts ask for the feature, and how often to refuse it without the flag of
/// `run.sh`: it may compile nothing in or out, so that refusal is the only place.
fn asked<'a>(texts: impl Iterator<Item = &'a str>) -> (usize, usize) {
    let (feature, refusal) = (
        format!("feature={:?}", "only-by-run-sh"),
        format!(
            "#[cfg(all(feature={:?},not(coral_fake_driver)))]compile_error!(",
            "only-by-run-sh"
        ),
    );
    texts
        .map(|t| t.split_whitespace().collect::<String>())
        .fold((0, 0), |(all, refused), t| {
            (
                all + t.matches(&feature).count(),
                refused + t.matches(&refusal).count(),
            )
        })
}

/// The Rust files below a folder.
fn sources(dir: &Path, out: &mut Vec<String>) {
    for entry in fs::read_dir(dir).expect("a folder of the crate") {
        let path = entry.expect("a file of it").path();
        if path.is_dir() {
            sources(&path, out);
        } else if path.extension().is_some_and(|x| x == "rs") {
            out.push(fs::read_to_string(&path).expect("a source file"));
        }
    }
}

#[test]
fn the_feature_compiles_nothing_in_or_out() {
    let mut texts = Vec::new();
    for dir in ["src", "tests"] {
        sources(&Path::new(env!("CARGO_MANIFEST_DIR")).join(dir), &mut texts);
    }
    assert_eq!(
        asked(texts.iter().map(String::as_str)),
        (1, 1),
        "the crate asks for its feature once, where it refuses it without the flag of run.sh, and nowhere else"
    );
    let (refusal, name) = (
        format!(
            "#[cfg(all(feature = {:?}, not(coral_fake_driver)))]\ncompile_error!(\"x\");\n",
            "only-by-run-sh"
        ),
        format!("{:?}", "only-by-run-sh"),
    );
    for (planted, want) in [
        (refusal.clone(), (1, 1)),
        ("fn a() {}\n".to_owned(), (0, 0)),
        (
            format!("{refusal}#[cfg(feature = {name})]\nfn a() {{}}\n"),
            (2, 1),
        ),
        (
            format!("{refusal}fn a() -> bool {{ cfg!(feature={name}) }}\n"),
            (2, 1),
        ),
        (
            format!("#[cfg(feature = {name})]\ncompile_error!(\"x\");\n"),
            (1, 0),
        ),
    ] {
        assert_eq!(asked([planted.as_str()].into_iter()), want, "{planted}");
    }
}

#[test]
fn an_empty_program_is_told_from_one_that_runs_here() {
    for (text, empty) in [
        ("//! x\n#![cfg(coral_fake_driver)]\nfn a() {}\n", true),
        ("#[cfg(coral_fake_driver)]\nfn main() { run() }\n#[cfg(not(coral_fake_driver))]\nfn main() {}\n", true),
        ("#[cfg(not(coral_fake_driver))]\npub(crate) fn main() {}\n", true),
        ("//! runs under `#![cfg(coral_fake_driver)]` too\n#[test]\nfn a() {}\n", false),
        ("#[cfg(not(coral_fake_driver))]\nfn main() {\n    println!(\"it needs a card\");\n}\n", false),
    ] {
        assert_eq!(empty_without_the_flag(text), empty, "{text}");
    }
    let manifest = format!("[package]\nname = \"p\"\n\n[[test]]\nname = \"a\"\n{FEATURE}\n\n[[test]]\nname = \"b\"\nharness = false\n\n# a word\n[[test]]\nname = \"c\"\n{FEATURE}\nharness = false\n");
    assert_eq!(named(&manifest), ["a", "c"].map(str::to_owned).into());
}
