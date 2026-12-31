//! Meanings on small plugin sources: the entries cover `exact`, `class`, `decides`, the impl
//! functions they call through `Self::` and every helper they reach; a change in a helper `decides`
//! calls changes it (the control), a change elsewhere does not, a re-wrap does not; a helper
//! defined twice is refused; `meaning_exec`'s placeholder and a written literal are read.

use super::*;

const OP: &str = r#"
use crate::common::*;
pub struct Matmul;
// verus-lint: allow(no-new-open-spec)
pub open spec fn matmul_exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> {
    if single(ins, 2) { Some(product(ins)) } else { None }
}
impl OpSpec for Matmul {
    fn meaning_exec() -> [u8; 32] {
        crate::meaning::PENDING
    }
    open spec fn wf(w: Seq<nat>) -> bool { w.len() == 4 }
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> { matmul_exact(w, ins) }
    open spec fn class(w: Seq<nat>) -> OpClass { OpClass::Decision }
    open spec fn decides(w: Seq<nat>, ins: Seq<Seq<Tensor>>, out: Tensor) -> bool {
        Self::wf(w) && accepts(Bound::Summed, Self::exact(w, ins), out)
    }
}
"#;

const COMMON: &str = r#"
pub open spec fn single(ins: Seq<Seq<Tensor>>, n: nat) -> bool { ins.len() == n }
pub open spec fn product(ins: Seq<Seq<Tensor>>) -> Tensor { ins[0][0] }
pub enum Bound { Summed, Exact }
pub enum OpClass { Exact, Decision, Rounded }
pub open spec fn accepts(b: Bound, e: Option<Tensor>, out: Tensor) -> bool { tolerance(b) > 0 }
pub open spec fn tolerance(b: Bound) -> int { 3 }
pub open spec fn unrelated() -> int { 9 }
pub struct Tensor { pub v: Seq<int> }
"#;

fn files(op: &str, common: &str) -> Vec<(String, String)> {
    vec![
        ("std/ops/dense/src/linear.rs".into(), op.into()),
        ("std/ops/dense/src/common.rs".into(), common.into()),
    ]
}

/// The meanings of `fs`, which must have no refusal.
fn ok(fs: &[(String, String)]) -> Vec<PluginMeaning> {
    let (m, refused) = meanings(fs);
    assert!(refused.is_empty(), "{refused:?}");
    m
}

fn input(op: &str, common: &str) -> [u8; 32] {
    let m = ok(&files(op, common));
    assert_eq!(m.len(), 1);
    digest(&m[0])
}

#[test]
fn the_input_covers_the_roots_their_impl_calls_and_every_helper() {
    let m = ok(&files(OP, COMMON));
    assert_eq!(
        (m[0].spec, m[0].ty.as_str(), &m[0].declared),
        (SpecTrait::Op, "Matmul", &Declared::Pending)
    );
    let names: Vec<&str> = m[0].entries.iter().map(|(n, _)| n.as_str()).collect();
    assert_eq!(
        names,
        vec![
            "Matmul::class",
            "Matmul::decides",
            "Matmul::exact",
            "Matmul::wf",
            "Bound",
            "OpClass",
            "Tensor",
            "accepts",
            "matmul_exact",
            "product",
            "single",
            "tolerance"
        ],
        "the impl's functions first, then every reached item sorted"
    );
    assert!(
        m[0].entries
            .iter()
            .all(|(_, t)| !t.contains(char::is_whitespace)),
        "whitespace-free texts"
    );
}

#[test]
fn a_changed_helper_of_a_choice_or_another_class_changes_the_meaning() {
    let base = input(OP, COMMON);
    assert_ne!(
        input(OP, &COMMON.replace("{ 3 }", "{ 4 }")),
        base,
        "tolerance, two calls below decides"
    );
    assert_ne!(
        input(&OP.replace("Bound::Summed", "Bound::Exact"), COMMON),
        base,
        "its own text"
    );
    assert_ne!(
        input(&OP.replace("OpClass::Decision", "OpClass::Rounded"), COMMON),
        base,
        "the class"
    );
    assert_eq!(
        input(OP, &COMMON.replace("{ 9 }", "{ 10 }")),
        base,
        "an item no root reaches"
    );
    assert_eq!(
        input(
            &OP.replace("{ w.len() == 4 }", "{\n        w.len() == 4\n    }"),
            COMMON
        ),
        base,
        "a re-wrap"
    );
    assert_eq!(
        input(
            &OP.replace(
                "// verus-lint: allow(no-new-open-spec)",
                "// another comment"
            ),
            COMMON
        ),
        base
    );
}

/// One impl for a type that others fill in, and two that do.
const SHAPED: &str = r#"
pub trait Formula {
    fn meaning_exec() -> [u8; 32];
    spec fn at(w: Seq<nat>, i: int) -> int;
}
pub struct Op<M: Formula>(PhantomData<M>);
impl<M: Formula> Named for Op<M> { fn id_exec() -> u8 { 1 } }
impl<M: Formula> OpSpec for Op<M> {
    fn meaning_exec() -> [u8; 32] { M::meaning_exec() }
    open spec fn exact(w: Seq<nat>, ins: Seq<Seq<Tensor>>) -> Option<Tensor> { if single(ins, 2) { Some(M::at(w, 0)) } else { None } }
    open spec fn class(w: Seq<nat>) -> OpClass { OpClass::Rounded }
}
pub struct Twice;
impl Formula for Twice {
    fn meaning_exec() -> [u8; 32] { [0; 32] }
    open spec fn at(w: Seq<nat>, i: int) -> int { Self::by(i) }
    open spec fn by(i: int) -> int { 2 * i }
}
pub struct Unrelated;
impl Formula for Unrelated {
    fn meaning_exec() -> [u8; 32] { crate::meaning::PENDING }
    open spec fn at(w: Seq<nat>, i: int) -> int { unrelated() }
}
"#;

/// Each type that fills in a generic operator is a plugin with a digest of its own: it changes with
/// its own formula, with a helper of that, and with what the generic impl says, and not with
/// another's formula. A generic impl that does not hand on the type's `meaning_exec` declares none.
#[test]
fn each_formula_of_a_generic_operator_has_its_own_meaning() {
    let of = |op: &str, common: &str| {
        ok(&files(op, common))
            .iter()
            .map(|m| (m.ty.clone(), digest(m)))
            .collect::<Vec<_>>()
    };
    let all = ok(&files(SHAPED, COMMON));
    let names: Vec<_> = all.iter().map(|m| (m.ty.as_str(), m.spec)).collect();
    assert_eq!(
        names,
        [("Twice", SpecTrait::Op), ("Unrelated", SpecTrait::Op)]
    );
    assert_eq!(all[1].declared, Declared::Pending);
    let entries: Vec<&str> = all[0].entries.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        ["Twice::at", "Twice::by", "Twice::exact"]
            .iter()
            .all(|n| entries.contains(n)),
        "{entries:?}"
    );
    let right = of(SHAPED, COMMON);
    let moved = |op: &str, common: &str| -> Vec<bool> {
        of(op, common)
            .iter()
            .zip(&right)
            .map(|(a, b)| a != b)
            .collect()
    };
    assert_eq!(
        moved(&SHAPED.replace("2 * i", "3 * i"), COMMON),
        [true, false]
    );
    assert_eq!(
        moved(SHAPED, &COMMON.replace("{ 9 }", "{ 8 }")),
        [false, true]
    );
    assert_eq!(
        moved(&SHAPED.replace("single(ins, 2)", "single(ins, 1)"), COMMON),
        [true, true]
    );
    // Refused: one digest for all, which the generic impl would give itself.
    let kept = ok(&files(
        &SHAPED.replace("{ M::meaning_exec() }", "{ [7; 32] }"),
        COMMON,
    ));
    assert!(
        kept.iter()
            .all(|m| m.declared == Declared::Other(String::new()) && status(m) == "differs"),
        "{kept:?}"
    );
}

#[test]
fn a_helper_defined_twice_is_refused() {
    let mut fs = files(OP, COMMON);
    fs.push((
        "std/ops/dense/src/other.rs".into(),
        "pub open spec fn accepts(b: Bound) -> bool { true }".into(),
    ));
    match meanings(&fs).1.as_slice() {
        [MeaningError::Duplicate { name, files }] => {
            assert_eq!(name, "accepts");
            assert_eq!(files.len(), 2);
        }
        other => panic!("expected a duplicate, got {other:?}"),
    }
    // A definition of the same name in another crate does not stand in: the plugin's own crate's is
    // read.
    let mut fs = files(OP, COMMON);
    fs.push((
        "std/ops/other/src/lib.rs".into(),
        "pub open spec fn tolerance(b: Bound) -> int { 0 }".into(),
    ));
    assert_eq!(input(OP, COMMON), digest(&ok(&fs)[0]), "own crate first");
    // A second definition inside a private proof module is not read.
    let mut fs = files(OP, COMMON);
    fs.push((
        "std/ops/dense/src/linear_proof.rs".into(),
        "proof fn tolerance() {}".into(),
    ));
    assert!(meanings(&fs).1.is_empty());
}

#[test]
fn a_reached_name_no_file_defines_is_refused() {
    let common = COMMON.replace("pub struct Tensor { pub v: Seq<int> }", "");
    match meanings(&files(OP, &common)).1.as_slice() {
        [MeaningError::Missing { name, .. }] => assert_eq!(name, "Tensor"),
        other => panic!("expected a missing name, got {other:?}"),
    }
}

/// An operator's file called another operator by an alias, and the tool read a struct of that name
/// in a planner: a renamed field there moved the operator's digest.
#[test]
fn an_alias_in_a_plugins_file_is_refused() {
    let with = |line: &str| {
        let op = OP.replace(
            "use crate::common::*;",
            &format!("use crate::common::*;\n{line}"),
        );
        meanings(&files(&op, COMMON)).1
    };
    for line in [
        "use crate::common::Tensor as Other;",
        "use crate::common::{Bound, Tensor as Other};",
    ] {
        match with(line).as_slice() {
            [MeaningError::Alias { name, .. }] => assert_eq!(name, "Other", "{line}"),
            other => panic!("{line}: {other:?}"),
        }
    }
    assert!(
        with("use vstd::view::View as _;").is_empty(),
        "a trait without a name"
    );
    assert!(
        with("// use crate::common::Tensor as Other;").is_empty(),
        "a comment"
    );
}

#[test]
fn an_impl_without_a_class_is_refused_and_a_written_literal_is_read() {
    let no_class = OP.replace("open spec fn class(", "open spec fn class_other(");
    assert!(matches!(
        meanings(&files(&no_class, COMMON)).1.as_slice(),
        [MeaningError::MissingRoot { .. }]
    ));
    // An op that does not choose writes no `decides`, and its meaning is that of the two others.
    let plain = ok(&files(
        &OP.replace("open spec fn decides(", "open spec fn unread("),
        COMMON,
    ));
    let own: Vec<&str> = plain[0]
        .entries
        .iter()
        .map(|(n, _)| n.as_str())
        .filter(|n| n.contains("::"))
        .collect();
    assert_eq!(own, ["Matmul::class", "Matmul::exact"]);
    let lit = literal(&[0xab; 32]);
    let written = OP.replace("crate::meaning::PENDING", &lit);
    let m = ok(&files(&written, COMMON));
    assert_eq!(m[0].declared, Declared::Bytes([0xab; 32]));
}

#[test]
fn one_plugins_refusal_hides_no_other_meaning() {
    let mut fs = files(OP, COMMON);
    fs.push((
        "std/ops/dense/src/other_op.rs".into(),
        "pub struct Other;\nimpl OpSpec for Other {\n    open spec fn exact(w: Seq<nat>) -> Option<Tensor> { Nowhere::new() }\n\
         open spec fn class(w: Seq<nat>) -> OpClass { OpClass::Exact }\n}".into(),
    ));
    let (m, refused) = meanings(&fs);
    assert_eq!(m.len(), 1, "Matmul's meaning is still given");
    assert!(
        matches!(refused.as_slice(), [MeaningError::Missing { name, .. }] if name == "Nowhere")
    );
}

#[test]
fn a_name_imported_by_name_from_outside_the_workspace_is_not_followed() {
    let op = OP
        .replace(
            "use crate::common::*;",
            "use crate::common::*;\nuse vstd::arithmetic::power2::{pow2};",
        )
        .replace(
            "{ matmul_exact(w, ins) }",
            "{ if pow2(3) > 0 { matmul_exact(w, ins) } else { None } }",
        );
    assert_eq!(ok(&files(&op, COMMON)).len(), 1);
}

/// The workspace's root. By its ancestors, so that no path here says that this crate reads all of
/// the workspace: `reads` in Cargo.toml says what (`the_manifest_names_each_folder_that_is_read`).
fn root() -> &'static Path {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .ancestors()
        .nth(2)
        .expect("the workspace")
}

/// This checkout's sources, as the command reads them.
fn workspace() -> Vec<(String, String)> {
    workspace_sources(root()).expect("this checkout")
}

/// A change in a folder that is read has to start these tests, and `reads` is how it does
/// (tools/affected.py). It can name only folders that are there, so who makes a top folder adds it.
#[test]
fn the_manifest_names_each_folder_that_is_read() {
    let manifest = include_str!("../Cargo.toml");
    for folder in source_folders(root()).expect("this checkout") {
        assert!(
            manifest.contains(&format!("\"../../{folder}\"")),
            "add \"../../{folder}\" to `reads` in tools/cli/Cargo.toml"
        );
    }
}

/// Writes the crates of `READ_IN_TESTS` into the workspace `ws`, each with its manifest alone.
fn crates_in_tests(ws: &Path) {
    for at in READ_IN_TESTS {
        std::fs::create_dir_all(ws.join(at)).expect("made");
        let manifest = format!("[package]\nname = \"{}\"\n", at.replace('/', "-"));
        std::fs::write(ws.join(at).join("Cargo.toml"), manifest).expect("written");
    }
}

/// **An operator in one of the three crates of `tests` that are read has to have its meaning**:
/// without its digest the check names it, as one in `std`. The same file in another crate of
/// `tests` is not read, and the reader stops where a crate of the list is not there.
#[test]
fn an_operator_in_a_read_crate_of_tests_has_to_have_its_meaning() {
    let ws = std::env::temp_dir().join(format!("meanings-in-tests-{}", std::process::id()));
    crates_in_tests(&ws);
    let put = |at: &str| {
        let src = ws.join(at).join("src");
        std::fs::create_dir_all(&src).expect("made");
        std::fs::write(src.join("linear.rs"), OP).expect("written");
        std::fs::write(src.join("common.rs"), COMMON).expect("written");
        src
    };
    for at in READ_IN_TESTS {
        let src = put(at);
        let said = stale(&workspace_sources(&ws).expect("read"));
        assert_eq!(said.len(), 1, "{said:?}");
        let words = format!("{at}/src/linear.rs Matmul pending: meaning_exec should return [");
        assert!(said[0].starts_with(&words), "{said:?}");
        std::fs::remove_dir_all(src).expect("its source");
    }
    put("tests/another");
    let files = workspace_sources(&ws).expect("read");
    assert!(
        files.iter().all(|(path, _)| path.ends_with("Cargo.toml")),
        "{files:?}"
    );
    std::fs::remove_dir_all(ws.join("tests/simulated-backend")).expect("the crate");
    let gone = workspace_sources(&ws);
    std::fs::remove_dir_all(&ws).expect("this test's own folder");
    assert!(gone.is_err_and(|e| e.starts_with("tests/simulated-backend: no crate stands there")));
}

/// An operator's helper is found in whatever top folder its crate stands, one that no list knows
/// too, and a change of it changes the meaning. What stands under `cli`, `tests` and `tools`, in a
/// crate's tests or outside a `src` is not read.
#[test]
fn a_helper_in_a_new_top_folder_is_reached() {
    let ws = std::env::temp_dir().join(format!("meanings-folders-{}", std::process::id()));
    let write = |path: &str, text: &str| {
        let at = ws.join(path);
        std::fs::create_dir_all(at.parent().expect("a folder")).expect("made");
        std::fs::write(at, text).expect("written");
    };
    let read = |tolerance: &str| {
        write(
            "a-new-folder/helpers/src/common.rs",
            &COMMON.replace("{ 3 }", tolerance),
        );
        let files = workspace_sources(&ws).expect("read");
        let paths: Vec<String> = files.iter().map(|(p, _)| p.clone()).collect();
        (paths, digest(&ok(&files)[0]))
    };
    crates_in_tests(&ws);
    write("std/ops/dense/src/linear.rs", OP);
    for unread in [
        "cli/src/a.rs",
        "tests/x/src/a.rs",
        "tools/x/src/a.rs",
        "std/ops/dense/tests/a.rs",
        "std/ops/dense/a.rs",
        "target/src/a.rs",
        ".git/src/a.rs",
    ] {
        write(unread, COMMON); // a second definition of each helper: read, it would be refused
    }
    let (paths, first) = read("{ 3 }");
    let (_, second) = read("{ 4 }");
    let folders = source_folders(&ws);
    std::fs::remove_dir_all(&ws).expect("this test's own folder");
    let sources: Vec<&String> = paths.iter().filter(|path| path.ends_with(".rs")).collect();
    assert_eq!(
        sources,
        [
            "a-new-folder/helpers/src/common.rs",
            "std/ops/dense/src/linear.rs"
        ]
    );
    assert_ne!(first, second, "a change of the helper");
    let named: Vec<String> = ["a-new-folder", "std"]
        .into_iter()
        .chain(READ_IN_TESTS)
        .map(String::from)
        .collect();
    assert_eq!(folders, Ok(named));
}

/// The meanings of this checkout, once for the tests that change nothing: some seconds.
static HERE: std::sync::LazyLock<(Vec<PluginMeaning>, Vec<MeaningError>)> =
    std::sync::LazyLock::new(|| meanings(&workspace()));

/// `cargo coral meanings --check`'s findings on `fs`: each plugin whose `meaning_exec` does not
/// return its digest.
fn stale(fs: &[(String, String)]) -> Vec<String> {
    stale_of(&meanings(fs))
}

fn stale_of((m, refused): &(Vec<PluginMeaning>, Vec<MeaningError>)) -> Vec<String> {
    assert!(refused.is_empty(), "refused: {refused:?}");
    assert!(!m.is_empty(), "the workspace has plugins");
    let line = |p: &PluginMeaning| {
        format!(
            "{} {} {}: meaning_exec should return {}",
            p.file,
            p.ty,
            status(p),
            literal(&digest(p))
        )
    };
    m.iter().filter(|p| status(p) != "ok").map(line).collect()
}

/// The command on this checkout's own plugins: every op and codec of the workspace gets a meaning,
/// none is refused, and each `meaning_exec` returns its digest. So a plugin that names something
/// the tool cannot resolve, or a changed definition whose digest was not updated, is caught before
/// it merges.
#[test]
fn every_plugin_in_the_workspace_has_a_meaning() {
    let found = stale_of(&HERE);
    assert!(found.is_empty(), "{}", found.join("\n"));
}

/// Control: one changed byte of one plugin's literal names that plugin, and no other.
#[test]
fn a_changed_meaning_literal_in_the_workspace_is_named() {
    let mut fs = workspace();
    let (m, _) = meanings(&fs);
    let p = m
        .iter()
        .find(|p| p.ty == "GatedSilu")
        .expect("the GatedSilu operator");
    let Declared::Bytes(b) = &p.declared else {
        panic!("{:?}", p.declared)
    };
    let (file, first) = (p.file.clone(), format!("0x{:02x}", b[0]));
    let (_, text) = fs.iter_mut().find(|(f, _)| *f == file).expect("its file");
    let at = text.find("fn meaning_exec").expect("its meaning_exec");
    let k = at + text[at..].find(&first).expect("its first byte");
    text.replace_range(k..k + 4, &format!("0x{:02x}", b[0] ^ 1));
    let found = stale(&fs);
    assert!(
        matches!(&found[..], [one] if one.starts_with(&format!("{file} GatedSilu differs"))),
        "{found:?}"
    );
}

const CUTS: &str = r#"
pub struct Cuts { pub p: int }
impl Cuts {
    pub const BAND: int = 1;
    pub open spec fn keeps(self, l: int) -> bool { self.top_p_keeps(l) }
    pub open spec fn top_p_keeps(self, l: int) -> bool { l < self.p + 2 * Self::BAND }
}
pub open spec fn cuts(p: int) -> Cuts { Cuts { p } }
pub open spec fn positive(l: int) -> bool { l > 0 }
pub open spec fn every(s: Seq<int>, f: spec_fn(int) -> bool) -> bool { forall|i: int| 0 <= i < s.len() ==> f(s[i]) }
"#;

/// The meaning of an op whose `decides` reaches its cuts through methods and passes a helper as a
/// value.
fn sampled(cuts_src: &str) -> [u8; 32] {
    let op = OP.replace(
        "Self::wf(w) && accepts(Bound::Summed, Self::exact(w, ins), out)",
        "Self::wf(w) && cuts(3).keeps(1) && every(out.v, positive)",
    );
    let mut fs = files(&op, COMMON);
    fs.push(("std/ops/dense/src/cuts.rs".into(), cuts_src.into()));
    let m = ok(&fs);
    assert_eq!(m.len(), 1);
    digest(&m[0])
}

/// A changed top-p cut, reached only through `cuts(..).keeps(..)` and then `self.top_p_keeps(..)`,
/// must change the meaning; so must the associated constant it reads and a helper passed by name.
#[test]
fn a_changed_method_constant_or_function_value_changes_the_meaning() {
    let base = sampled(CUTS);
    assert_ne!(
        sampled(&CUTS.replace("2 * Self::BAND", "3 * Self::BAND")),
        base,
        "a method two calls below decides"
    );
    assert_ne!(
        sampled(&CUTS.replace("BAND: int = 1", "BAND: int = 2")),
        base,
        "an associated constant"
    );
    assert_ne!(
        sampled(&CUTS.replace("{ l > 0 }", "{ l >= 0 }")),
        base,
        "a function passed as a value"
    );
    assert_eq!(
        sampled(&CUTS.replace(
            "{ self.top_p_keeps(l) }",
            "{\n        self.top_p_keeps(l)\n    }"
        )),
        base
    );
}

/// A codec impl without `decode`: refused (`MissingRoot`) in ordinary code.
const TOY: &str =
    "pub struct Toy;\nimpl CodecSpec for Toy {\n    fn meaning_exec() -> [u8; 32] {\n        PENDING\n    }\n}\n";

/// A toy codec in a test module does not stop the command: test code (a file a `#[cfg(test)]`
/// module names, an inline `#[cfg(test)]` module, a crate's `tests/` directory) is skipped and
/// listed; the same toy in ordinary code is still refused.
#[test]
fn a_plugin_in_test_code_is_skipped_and_listed_and_in_ordinary_code_refused() {
    let gated = OP.replace(
        "pub struct Matmul;",
        "#[cfg(test)]\n#[path = \"toy_tests.rs\"]\nmod tests;\npub struct Matmul;",
    );
    let mut fs = files(&gated, COMMON);
    fs.push(("std/ops/dense/src/toy_tests.rs".into(), TOY.into()));
    fs.push(("std/ops/dense/tests/toy.rs".into(), TOY.into()));
    fs.push((
        "std/ops/dense/src/inline.rs".into(),
        format!("#[cfg(test)]\nmod tests {{\n{TOY}}}\n"),
    ));
    assert_eq!(ok(&fs).len(), 1, "only Matmul");
    let skipped: Vec<&str> = skipped_test_impls(&fs)
        .iter()
        .map(|(f, _)| f.rsplit('/').next().unwrap_or(""))
        .map(|f| {
            if f == "toy_tests.rs" {
                "named"
            } else if f == "toy.rs" {
                "tests dir"
            } else {
                "inline"
            }
        })
        .collect();
    assert_eq!(skipped.len(), 3, "{skipped:?}");
    let mut plain = files(OP, COMMON);
    plain.push(("std/ops/dense/src/toy.rs".into(), TOY.into()));
    let (_, refused) = meanings(&plain);
    assert!(
        matches!(refused.as_slice(), [MeaningError::MissingRoot { .. }]),
        "{refused:?}"
    );
    assert!(skipped_test_impls(&plain).is_empty());
}

/// The digest of a meaning by another program (Python: `hashlib.sha256` over `f(name) + f(text)`
/// for each entry, `f(b) = pack('<Q', len(b)) + b`), and lists whose texts would run into one
/// another without the lengths.
#[test]
fn a_meaning_has_the_digest_that_another_program_gives() {
    let of = |entries: &[(&str, &str)]| {
        digest_of(
            &entries
                .iter()
                .map(|(n, t)| (n.to_string(), t.to_string()))
                .collect::<Vec<_>>(),
        )
    };
    let hex = |d: [u8; 32]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
    let exact = (
        "Matmul::exact",
        "openspecfnexact(w:Seq<nat>)->Option<Tensor>{matmul_exact(w)}",
    );
    let with = |n: u8| {
        hex(of(&[
            exact,
            ("tolerance", &format!("openspecfntolerance()->int{{{n}}}")),
        ]))
    };
    assert_eq!(
        with(3),
        "d5f24333a18ee8506e5a12c4dbd7881c748a4b9e4a89cdfafdd19e23ef8f2f4f"
    );
    assert_eq!(
        with(4),
        "afc4ab5de4fcf6aa76f6a8c4ce18b4cda360c5d4ac92cd0ae394eb58ecf385ca",
        "a changed helper"
    );
    assert_ne!(of(&[("a", "bc")]), of(&[("ab", "c")]), "inside one entry");
    assert_ne!(
        of(&[("rel", "x+y"), ("tol", "3")]),
        of(&[("rel", "x+"), ("ytol", "3")]),
        "across two entries"
    );
    assert_ne!(of(&[("a", "")]), of(&[("", "a")]), "an empty name or text");
}
