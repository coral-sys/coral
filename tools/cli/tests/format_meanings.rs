//! **Every number format that a contract can name has a meaning.** `FORMATS` and `SCALED` of
//! `plan/schema` name codecs; what a codec means is said by the format plugins of `std/formats`,
//! which that crate does not know. A contract can name a row whose codec no plugin has, and nobody
//! could say what its numbers are. Both lists are read as text, so this builds none of those
//! crates.
//!
//! **And each operator by which `qualify` judges a run means what the judge pinned**: the table of
//! `tools/coral-oracle` beside the operators of `std/ops`, asked in the same way.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use cargo_coral::meanings::{digest, meanings, sources_under, workspace_sources, PluginMeaning};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::LazyLock;

/// The one file with both lists.
const LISTS: &str = "plan/schema/src/binary.rs";

type Files = Vec<(String, String)>;

/// The workspace's sources, and what each operator and format there means: some seconds, once.
static TREE: LazyLock<(Files, Vec<PluginMeaning>)> = LazyLock::new(|| {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the workspace");
    let files = workspace_sources(root).expect("the sources");
    let (found, refused) = meanings(&files);
    assert!(refused.is_empty(), "{refused:?}");
    (files, found)
});

/// The judge's table of the operators that are of no family.
const TABLE: &str = "coral-oracle/src/judge/ops.rs";

/// The rows of the list `name` in `text`, without what each begins with: as many as the list's type
/// says, or it was not read.
fn rows<'t>(text: &'t str, name: &str, begins: &str) -> Vec<&'t str> {
    let (_, list) = text
        .split_once(&format!("const {name}: ["))
        .unwrap_or_else(|| panic!("{LISTS} has no {name}"));
    let (kind, list) = list.split_once(']').expect("the list's type");
    let count: usize = kind
        .rsplit(' ')
        .next()
        .and_then(|n| n.parse().ok())
        .expect("the list's length");
    let (list, _) = list.split_once("];").expect("the list's end");
    let all: Vec<&str> = list.split(begins).skip(1).collect();
    assert_eq!(all.len(), count, "{name}: a row that is not read");
    all
}

/// The codecs that the two lists name, one a row. A format without a codec is in no plan.
fn named(text: &str) -> Vec<&str> {
    let mut out = vec![];
    for r in rows(text, "FORMATS", "row(") {
        match r.split_once("Some(\"") {
            Some((_, id)) => out.push(id.split('"').next().expect("an id")),
            None => assert!(r.contains("None, None)"), "a row that is not read: {r}"),
        }
    }
    for r in rows(text, "SCALED", "BinaryScaled {") {
        let (_, id) = r
            .split_once("codec: \"")
            .unwrap_or_else(|| panic!("a row that is not read: {r}"));
        out.push(id.split('"').next().expect("an id"));
    }
    out
}

/// The type that has each id in `std/formats`.
fn types(files: &[(String, String)]) -> BTreeMap<&str, &str> {
    let mut out = BTreeMap::new();
    for (_, text) in files.iter().filter(|(f, _)| f.starts_with("std/formats/")) {
        for of in text.split("impl Named for ").skip(1) {
            let ty = of.split([' ', '{']).next().expect("a type");
            let (_, id) = of.split_once("fn id_exec()").expect("its id");
            out.insert(id.split('"').nth(1).expect("its text"), ty);
        }
    }
    out
}

/// The codecs of `ids` that no format plugin gives a meaning, or one that an earlier codec has.
fn without<'t>(ids: &[&'t str], of: &BTreeMap<&str, [u8; 32]>) -> Vec<&'t str> {
    let mut seen = BTreeSet::new();
    ids.iter()
        .copied()
        .filter(|id| !of.get(id).is_some_and(|d| seen.insert(*d)))
        .collect()
}

/// **Each codec that a contract can name has a meaning of its own.** Planted: one row more, whose
/// codec nobody has, and one whose codec is listed already; each is told by its id alone.
#[test]
fn every_format_of_a_contract_has_a_meaning_of_its_own() {
    let (files, found) = &*TREE;
    let meant = |ty: &str| {
        found
            .iter()
            .find(|m| m.ty == ty && m.file.starts_with("std/formats/"))
            .map(digest)
    };
    let of: BTreeMap<_, _> = types(files)
        .into_iter()
        .filter_map(|(id, ty)| Some((id, meant(ty)?)))
        .collect();

    let (_, text) = files
        .iter()
        .find(|(f, _)| f == LISTS)
        .expect("the file with the lists");
    let ids = named(text);
    println!(
        "{} codecs of {LISTS}, {} formats with a meaning",
        ids.len(),
        of.len()
    );
    assert!(!ids.is_empty() && !of.is_empty(), "nothing was compared");
    let lacking = without(&ids, &of);
    assert!(
        lacking.is_empty(),
        "{LISTS} names {lacking:?}: no format of std/formats gives it a meaning of its own"
    );

    let with = |id| without(&[ids.as_slice(), &[id]].concat(), &of);
    assert_eq!(with("coral/nobody"), ["coral/nobody"]);
    assert_eq!(with("coral/bf16"), ["coral/bf16"]);
}

/// The rows of a file's family of operators, `None` for a file without one: each is written out, or
/// made by `by_formula`. The formatter lays the only one of a list beside its bracket.
fn family(text: &str) -> Option<usize> {
    let listed = [
        "    FamilyOperator {\n",
        "&[FamilyOperator {\n",
        "    by_formula(\n",
    ]
    .map(|entry| text.matches(entry).count());
    text.contains("const OPERATORS: &[FamilyOperator] = ")
        .then_some(listed.iter().sum())
}

/// Every digest that the files `said` pin, an array of 32 bytes, with the id that stands last
/// before it and its file.
fn pinned(said: &Files) -> Vec<(&str, &str, Vec<u8>)> {
    let mut out = vec![];
    for (file, text) in said {
        for (at, _) in text.match_indices('[') {
            let list = text[at + 1..].split(']').next().expect("a first part");
            let bytes = list.split(',').map(str::trim).filter(|b| !b.is_empty());
            let bytes = bytes
                .map(|b| u8::from_str_radix(b.strip_prefix("0x")?, 16).ok())
                .collect::<Option<Vec<u8>>>();
            if let Some(bytes) = bytes.filter(|b| b.len() == 32) {
                let id = text[..at]
                    .rfind("coral/")
                    .map(|from| &text[from..at])
                    .expect("an id before a digest");
                let end = id
                    .find(|c: char| !c.is_ascii_alphanumeric() && c != '/' && c != '-')
                    .unwrap_or(id.len());
                out.push((&id[..end], file.as_str(), bytes));
            }
        }
    }
    out
}

/// The ids of `pins` whose digest is of no operator in `now`.
fn unmeant<'t>(pins: &[(&'t str, &str, Vec<u8>)], now: &[PluginMeaning]) -> Vec<&'t str> {
    let now: BTreeSet<Vec<u8>> = now
        .iter()
        .filter(|m| m.file.starts_with("std/ops/"))
        .map(|m| digest(m).to_vec())
        .collect();
    pins.iter()
        .filter(|p| !now.contains(&p.2))
        .map(|p| p.0)
        .collect()
}

/// **Each operator that `qualify` judges means what the judge pinned**, in its table and in the
/// files of its families, so a run is judged by the operator that is served. That each entry has
/// the pin of its own operator is asked by the judge's own test, behind the merge. Planted: another
/// text of an operator of the table, one of a family, and an operator that is gone; each is told by
/// its id alone.
#[test]
fn every_operator_of_the_judge_means_what_it_pinned() {
    let mut said = vec![];
    let judge = Path::new(concat!(env!("CARGO_MANIFEST_DIR"), "/../coral-oracle/src"));
    sources_under(judge, "coral-oracle/src", &mut said).expect("the judge's sources");
    said.retain(|(f, t)| f == TABLE || family(t).is_some());
    let pins = pinned(&said);
    let of = |f: &str| pins.iter().filter(|p| p.1 == f).count();
    println!("{} operators of the judge", pins.len());
    let text = &said
        .iter()
        .find(|(f, _)| f == TABLE)
        .expect("the judge's table")
        .1;
    assert!(
        of(TABLE) > 0 && of(TABLE) == text.matches("digest: Some(meanings::").count(),
        "{TABLE} is not read whole"
    );
    let families: Vec<_> = said
        .iter()
        .filter_map(|(f, t)| Some((f, family(t)?)))
        .collect();
    assert!(!families.is_empty(), "no family is read");
    for (f, operators) in families {
        assert!(
            operators > 0 && of(f) == operators,
            "{f} is not read whole: {operators} operators, {} digests",
            of(f)
        );
    }
    let list = "pub const OPERATORS: &[FamilyOperator] = ";
    for (rows, n) in [
        ("&[FamilyOperator {\n}];", 1),
        (
            "&[\n    FamilyOperator {\n    },\n    by_formula(\n    ),\n];",
            2,
        ),
        ("&[];", 0),
    ] {
        assert_eq!(family(&format!("{list}{rows}")), Some(n), "{rows}");
    }
    let off = unmeant(&pins, &TREE.1);
    assert!(off.is_empty(), "the judge pins {off:?} with another meaning: `cargo coral meanings` says what to pin in tools/coral-oracle/src");

    let mut other = TREE.1.clone();
    for ty in ["ExpertSum", "HyperIn"] {
        other
            .iter_mut()
            .find(|m| m.ty == ty)
            .expect("the operator")
            .entries[0]
            .1
            .push_str("word");
    }
    other.retain(|m| m.ty != "MeanRows");
    let found: BTreeSet<&str> = unmeant(&pins, &other).into_iter().collect();
    assert_eq!(
        found,
        BTreeSet::from(["coral/expert-sum", "coral/hyper-in", "coral/mean-rows"])
    );
}
