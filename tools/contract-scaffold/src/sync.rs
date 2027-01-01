//! **The generated files of the kernel crates** ([`files`]): the tables of the binaries, the lists
//! of the library's builds, the launch digests and the lists of the contracts. [`write()`] brings
//! them up to date and [`stale`] names those that are not; the texts are a function of the
//! manifests and the contracts' sources alone.

use super::calls::{ListedCall, FUSED};
use super::elements::UNTYPED;
use super::{
    h100, mi210, written, BuildEntry, Param, Struct, Tables, ALL_GATHER, ALL_REDUCE, BROADCAST,
    REDUCE_SCATTER, SILENT,
};
use crate::launch_table;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};

/// The command that writes them, from `coral/`.
pub const COMMAND: &str = "cargo run -p coral-contract-scaffold -- sync";

/// Where the MI210's crate is, from `coral/std/`.
const MI210: &str = "kernels/mi210";

/// Where the crate of the mesh of TPU chips is, from `coral/std/`. Of its files the list of every
/// contract alone is made here: its programs are no builds of a manifest.
const TPU: &str = "kernels/tpu";
/// Where the H100's crate is, with its kernels and its list of builds.
const H100_CRATE: &str = "kernels/h100";
/// Where the tables of its builds and the lists of its library products are, a crate below those of
/// its contracts.
const H100_BUILDS: &str = "kernels/h100-builds";
/// Where the H100's startup is, a crate: a server reads the manifests that its lists name, and no
/// other of the kernel crate's folders.
const H100_OPEN: &str = "devices/h100";
/// Where the models are, beside `std`: a model whose server opens lists of its own has them in a
/// crate there.
const ENGINES: &str = "../engines";
/// The line of the H100's `builds.txt` that says that it names every build that a plan launches.
/// Startup's lists begin with it then, and with [`NOT_COMPLETE`] as long as it is not there.
const COMPLETE: &str = "# complete";
const NOT_COMPLETE: &str = "# not complete";

/// Whether `builds` has the line [`COMPLETE`]. The same word spelled another way is refused, not
/// passed over.
fn has_complete_line(builds: &str) -> Result<bool, String> {
    let near = |l: &&str| {
        l.trim_start().starts_with('#')
            && l.trim_matches([' ', '\t', '#', '.'])
                .eq_ignore_ascii_case("complete")
    };
    match builds.lines().filter(near).find(|l| *l != COMPLETE) {
        Some(l) => Err(format!("builds.txt: {l:?} is not the line {COMPLETE:?}")),
        None => Ok(builds.lines().any(|l| l == COMPLETE)),
    }
}

/// The Rust name of an entry.
pub(super) fn ident(entry: &str) -> String {
    entry
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() {
                c.to_ascii_uppercase()
            } else {
                '_'
            }
        })
        .collect()
}

/// `items`, several a line of at most `most` columns.
fn wrapped(items: impl Iterator<Item = String>, most: usize) -> String {
    let (mut out, mut width) = (String::new(), 0);
    for i in items {
        if width > 0 && width + 1 + i.len() <= most {
            out += " ";
            width += 1 + i.len();
        } else {
            out += if width == 0 { "    " } else { "\n    " };
            width = 4 + i.len();
        }
        out += &i;
    }
    out + if width > 0 { "\n" } else { "" }
}

/// `use path::{names};` in rustfmt's form: one line of 100 columns, or the names on lines of their
/// own.
fn use_of<T: std::fmt::Display>(path: &str, names: &[T]) -> String {
    let line = match names {
        [one] => format!("use {path}::{one};"),
        all => format!("use {path}::{{{}}};", joined(all, |n| n.to_string())),
    };
    if line.len() <= 100 {
        return line + "\n";
    }
    format!(
        "use {path}::{{\n{}}};\n",
        wrapped(names.iter().map(|n| format!("{n},")), 100)
    )
}

/// `items`, one a line: two branches that each add a build then change other lines of the list, and
/// git joins them. Where the lines are filled up, a new name moves every line behind it.
fn a_line_each(items: impl Iterator<Item = String>) -> String {
    items.map(|i| format!("    {i}\n")).collect()
}

/// A list's items with a comma between them.
fn joined<T>(all: &[T], one: impl Fn(&T) -> String) -> String {
    all.iter().map(one).collect::<Vec<_>>().join(", ")
}

/// A parameter as the table's helpers build it: `by(16, ..)` around one that the build takes for a
/// multiple of 16, `n(..)` around a pointer in a struct whose index has 32 bits.
fn param(p: &Param) -> String {
    let one = match p.field {
        None => format!(
            "{}({:?}, {})",
            if p.range32 { "r" } else { "p" },
            p.name,
            p.kind
        ),
        Some((of, at)) => {
            let field = format!("f({:?}, {}, {of}, {at}, {})", p.name, p.kind, p.bytes);
            if p.range32 {
                format!("n({field})")
            } else {
                field
            }
        }
    };
    if p.multiple_of == 1 {
        one
    } else {
        format!("by({}, {one})", p.multiple_of)
    }
}

/// The names among a build's constants by which a list picks it: its rows, or the range of them.
const PICKS: [&str; 3] = ["ROWS_LO", "ROWS_HI", "WV_N"];
/// The name of the constant that makes a block load positions it masks.
const MASKS: [&str; 1] = ["BLOCK_Q"];

/// Those of `names` that the build has, as the table lists them.
fn named(e: &BuildEntry, names: &[&str]) -> String {
    let has: Vec<&&str> = names
        .iter()
        .filter(|n| e.consts.iter().any(|c| c.0 == **n))
        .collect();
    joined(&has, |n| format!("{n:?}"))
}

/// The parameter list that every library call of one kind shares; a matmul whose workspace has a
/// multiple has its own.
fn shared(e: &BuildEntry) -> Option<&'static str> {
    match e.call {
        "MatmulLib"
            if e.params
                .iter()
                .any(|p| p.name == "workspace" && p.multiple_of != 1) =>
        {
            Some("MATMUL_WITH_SPACE")
        }
        "MatmulLib" => Some("MATMUL"),
        ALL_REDUCE => Some("ALL_REDUCE"),
        ALL_GATHER => Some("ALL_GATHER"),
        BROADCAST => Some("BROADCAST"),
        REDUCE_SCATTER => Some("REDUCE_SCATTER"),
        _ => None,
    }
}

/// The helpers of the tables, each with when a build needs it: `by` for a multiple, `f` for a
/// field, `m` for a tensor map, `n` for a field that is a pointer with 32-bit offsets, `p` for a
/// parameter, `r` for one that is such a pointer, `s` for a struct.
const HELPERS: [(&str, Needs); 7] = [
    ("by", |e| e.params.iter().any(|p| p.multiple_of != 1)),
    ("f", |e| e.params.iter().any(|p| p.field.is_some())),
    ("m", |e| {
        e.params.iter().any(|p| p.kind.starts_with("TensorMap"))
    }),
    ("n", |e| {
        e.params.iter().any(|p| p.field.is_some() && p.range32)
    }),
    ("p", |e| {
        e.params.iter().any(|p| p.field.is_none() && !p.range32)
    }),
    ("r", |e| {
        e.params.iter().any(|p| p.field.is_none() && p.range32)
    }),
    ("s", |e| !e.structs.is_empty()),
];

/// Whether a build needs a helper.
type Needs = fn(&BuildEntry) -> bool;

/// Which of [`HELPERS`] a table uses.
fn helpers(entries: &[BuildEntry]) -> Vec<&'static str> {
    HELPERS
        .iter()
        .filter(|(_, needs)| entries.iter().any(needs))
        .map(|h| h.0)
        .collect()
}

/// The top of a table's file and a constant an entry; the helpers are those of `binaries/mod.rs`,
/// called `from` there.
fn builds_text(doc: &str, from: &str, entries: &[BuildEntry]) -> Result<String, String> {
    if let Some(w) = entries
        .windows(2)
        .find(|w| ident(&w[0].entry) == ident(&w[1].entry))
    {
        return Err(format!(
            "{} and {} have one Rust name",
            w[0].entry, w[1].entry
        ));
    }
    if let Some(e) = entries.iter().find(|e| e.shown.iter().any(|s| s == SILENT)) {
        return Err(format!(
            "{}: {SILENT}, so its contract would be asked for none",
            e.entry
        ));
    }
    let used = helpers(entries);
    let mut calls: Vec<&BuildEntry> = entries.iter().filter(|e| shared(e).is_some()).collect();
    calls.sort_by_key(|e| (e.call, shared(e)));
    calls.dedup_by_key(|e| shared(e));
    let mut s = format!("//! {doc} Generated, never edited by hand.\n");
    s += &use_of(from, &used);
    let joint = entries.iter().any(|e| e.call.starts_with("Collective("));
    s += match (calls.is_empty(), joint) {
        (true, false) => "",
        (true, true) => "use coral_plan_schema::binary::{BinaryBarrier::*, BinaryCollective};\n",
        (false, false) => "use coral_plan_schema::binary::BinaryParam;\n",
        (false, true) => {
            "use coral_plan_schema::binary::{BinaryBarrier::*, BinaryCollective, BinaryParam};\n"
        }
    };
    let kinds = entries.iter().flat_map(|e| &e.params);
    let formats: BTreeSet<&str> = kinds
        .filter_map(|p| {
            p.kind
                .strip_prefix("PtrTo(")
                .and_then(|f| f.strip_suffix(')'))
        })
        .collect();
    if !formats.is_empty() {
        s += &use_of(
            "coral_plan_schema::binary::formats",
            &formats.into_iter().collect::<Vec<_>>(),
        );
    }
    let mut names = vec![
        "all_laid_out",
        "Binary",
        "BinaryCall::*",
        "BinaryParamKind::*",
    ];
    if used.contains(&"m") {
        names.push("BinaryTensorElem");
    }
    s += &(use_of("coral_plan_schema::binary", &names) + "\n");
    for e in calls {
        let name = shared(e).unwrap_or_default();
        s += &format!(
            "#[rustfmt::skip] const {name}: &[BinaryParam] = &[{}];\n\n",
            joined(&e.params, param)
        );
    }
    let numbers = |c: &[(String, u64)]| joined(c, |(n, v)| format!("({n:?}, {v})"));
    let of_struct =
        |t: &Struct| format!("s({}, {:?}, {}, &{:?})", t.param, t.name, t.bytes, t.gaps);
    for e in entries {
        s += &format!("/// `{}`.\n", e.entry);
        if !e.shown.is_empty() {
            s += &format!("// Not asked: {}.\n", e.shown.join(", "));
        }
        // An entry whose parameters stand in a list of their own is one line, and a table has
        // hundreds of them.
        let skip = if shared(e).is_some() {
            "#[rustfmt::skip] "
        } else {
            "#[rustfmt::skip]\n"
        };
        s += &format!("{skip}pub const {}: Binary = Binary {{", ident(&e.entry));
        s += &format!(
            " entry: {:?}, call: {}, block: {:?},",
            e.entry, e.call, e.block
        );
        s += &format!(
            " consts: &[{}], tune: &[{}],",
            numbers(&e.consts),
            numbers(&e.tune)
        );
        let texts = joined(&e.texts, |(n, word)| format!("({n:?}, {word:?})"));
        s += &format!(
            " texts: &[{texts}], picks: &[{}], masks: &[{}],",
            named(e, &PICKS),
            named(e, &MASKS)
        );
        s += &match shared(e) {
            Some(name) => format!(" params: {name}, structs: &[] }};\n"),
            // Few builds take a struct. The others have no line that says so: a table's file has
            // 2,000 lines at the most.
            None if e.structs.is_empty() => {
                format!(
                    "\n    params: &[{}], structs: &[] }};\n",
                    joined(&e.params, param)
                )
            }
            None => format!(
                "\n    params: &[{}],\n    structs: &[{}] }};\n",
                joined(&e.params, param),
                joined(&e.structs, of_struct)
            ),
        };
    }
    Ok(s)
}

/// A table's file: a constant an entry, all of them in `ALL`, and the check of their structs.
fn table(doc: &str, entries: &[BuildEntry]) -> Result<String, String> {
    let mut s = builds_text(doc, "super", entries)?;
    s += "\n/// Every binary of this file, sorted by entry.\n#[rustfmt::skip]\npub const ALL: &[&Binary] = &[\n";
    s += &a_line_each(entries.iter().map(|e| format!("&{},", ident(&e.entry))));
    s += "];\n\nconst _: () = all_laid_out(ALL);\n";
    if entries.iter().any(|e| [FUSED, "Code"].contains(&e.call)) {
        s += "\n/// The builds with a pointer of which no witness says what it is to: no contract is asked what its buffer holds there. One that\n\
              /// joins them is one check less.\n#[rustfmt::skip]\nconst _: () = coral_plan_schema::binary::untyped(ALL, &[\n";
        s += &a_line_each(
            entries
                .iter()
                .filter(|e| untyped(e))
                .map(|e| format!("{:?},", e.entry)),
        );
        s += "]);\n";
    }
    Ok(s)
}

/// **The lists of the calls that run code objects of ours**, one for the calls that differ in their
/// rows alone, and what one rank launches for each: `calls`, in the order of their `calls.txt`.
fn call_lists(calls: &[ListedCall]) -> String {
    let mut lists: Vec<(&str, Vec<&ListedCall>)> = vec![];
    for c in calls {
        match lists.last_mut().filter(|(name, _)| *name == c.list()) {
            Some((_, all)) => all.push(c),
            None => lists.push((c.list(), vec![c])),
        }
    }
    let mut s = String::new();
    for (name, all) in &lists {
        let most = all.last().map_or(0, |c| c.rows.1);
        s += &format!(
            "\n/// `{name}`, 1 to {most} rows.\n#[rustfmt::skip]\npub const {}: &[&Binary] = &[\n",
            ident(name)
        );
        s += &(a_line_each(all.iter().map(|c| format!("&{},", ident(&c.entry)))) + "];\n");
    }
    s += "\n/// What one rank launches for each call that runs code objects of ours, in their order.\n#[rustfmt::skip]\n";
    s += "pub const LAUNCHES: &[(&str, &[&str])] = &[\n";
    s += &calls
        .iter()
        .map(|c| format!("    ({:?}, &{:?}),\n", c.entry, c.launches))
        .collect::<String>();
    s + "];\n"
}

/// Whether `e` has a pointer that no file types.
fn untyped(e: &BuildEntry) -> bool {
    e.params.iter().any(|p| p.kind == UNTYPED)
}

/// Whether `e` is a product of DeepSeek-V4's.
fn is_deepseek_v4_build(e: &BuildEntry) -> bool {
    e.entry.starts_with("lt_v4_")
}

/// The products of DeepSeek-V4, and the others: each part has a file of its own, since a file has
/// 2,000 lines at the most.
fn split_off_deepseek_v4(entries: &[BuildEntry]) -> (Vec<BuildEntry>, Vec<BuildEntry>) {
    entries.iter().cloned().partition(is_deepseek_v4_build)
}

/// The tables' module: their helpers, those that are used.
fn tables_mod(t: &Tables) -> String {
    let used: Vec<&str> = [&t.code, &t.matmul, &t.coll]
        .iter()
        .flat_map(|e| helpers(e))
        .collect();
    let (own, others) = split_off_deepseek_v4(&t.matmul);
    let mods = [
        ("code", &t.code),
        ("coll", &t.coll),
        ("matmul", &others),
        ("matmul_v4", &own),
    ];
    helpers_text(
        &used,
        &mods
            .iter()
            .filter(|m| !m.1.is_empty())
            .map(|m| m.0)
            .collect::<Vec<_>>(),
    )
}

// The functions of [`HELPERS`], as `binaries/mod.rs` has them, in rustfmt's form.
const P: &str = "\
const fn p(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: false,
        multiple_of: 1,
    }
}
";
const BY: &str = "
const fn by(multiple_of: u64, p: BinaryParam) -> BinaryParam {
    BinaryParam { multiple_of, ..p }
}
";
const F: &str = "
const fn f(
    name: &'static str,
    kind: BinaryParamKind,
    param: u32,
    at: u32,
    bytes: u32,
) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: Some(BinaryField { param, at, bytes }),
        range32: false,
        multiple_of: 1,
    }
}
";
const N: &str = "
const fn n(p: BinaryParam) -> BinaryParam {
    BinaryParam { range32: true, ..p }
}
";
const R: &str = "
const fn r(name: &'static str, kind: BinaryParamKind) -> BinaryParam {
    BinaryParam {
        name,
        kind,
        field: None,
        range32: true,
        multiple_of: 1,
    }
}
";
const S: &str = "
const fn s(
    param: u32,
    name: &'static str,
    bytes: u32,
    gaps: &'static [(u32, u32)],
) -> BinaryStruct {
    BinaryStruct {
        param,
        name,
        bytes,
        gaps,
    }
}
";
const M: &str = "
const fn m(elem: BinaryTensorElem, sizes: &'static [usize]) -> BinaryTensorMap {
    BinaryTensorMap { elem, sizes }
}
";

/// The helpers `used`, and the modules `mods`.
fn helpers_text(used: &[&str], mods: &[&str]) -> String {
    let (m, s) = (used.contains(&"m"), used.contains(&"s"));
    let types = [
        ("BinaryField", s),
        ("BinaryParam", true),
        ("BinaryParamKind", true),
        ("BinaryStruct", s),
        ("BinaryTensorElem", m),
        ("BinaryTensorMap", m),
    ];
    let types: Vec<&str> = types.iter().filter(|t| t.1).map(|t| t.0).collect();
    let mut out = format!(
        "//! Generated from the manifests: each binary's parameters, structs, block and build constants. Never\n\
         //! edited by hand: `contract-scaffold sync` writes it.\n{}\n",
        use_of("coral_plan_schema::binary", &types)
    );
    out += &mods
        .iter()
        .map(|m| format!("pub mod {m};\n"))
        .collect::<String>();
    out += if mods.is_empty() { "" } else { "\n" };
    out += P;
    for (one, text) in [("by", BY), ("f", F), ("n", N), ("r", R), ("s", S), ("m", M)] {
        if used.contains(&one) {
            out += text;
        }
    }
    out
}

/// The build constant `name` of a library matmul.
fn constant(e: &BuildEntry, name: &str) -> u64 {
    e.consts.iter().find(|c| c.0 == name).map_or(0, |c| c.1)
}

/// vLLM's small-batch matmuls that serve on the MI210, one a row count. Which tile serves a row
/// count is a choice by the time of a whole step (`std/kernels/mi210/kernels/gfx90a/README.md` has
/// the times), so it stands here and in no manifest.
const SMALL_BATCH_MATMULS_BY_ROWS: [&str; 3] = [
    "wvsplitk_bf16_y2_u1_n1",
    "wvsplitk_bf16_y2_u1_n2",
    "wvsplitk_bf16_k2048_y4_u1_n4",
];

/// The builds named in [`SMALL_BATCH_MATMULS_BY_ROWS`], each for more rows than the one before it.
///
/// # Errors
/// A name that no manifest has, or two builds out of the order of their rows.
fn small(code: &[BuildEntry]) -> Result<Vec<&BuildEntry>, String> {
    let of = |n: &&str| {
        code.iter()
            .find(|e| e.entry == *n)
            .ok_or(format!("{n}: serves, and no manifest is of it"))
    };
    let all = SMALL_BATCH_MATMULS_BY_ROWS
        .iter()
        .map(of)
        .collect::<Result<Vec<_>, _>>()?;
    match all
        .windows(2)
        .find(|w| constant(w[0], "WV_N") >= constant(w[1], "WV_N"))
    {
        Some(w) => Err(format!(
            "{}: built for no more rows than {}",
            w[1].entry, w[0].entry
        )),
        None => Ok(all),
    }
}

/// What a library build computes, whatever its rows: every constant but its row range and its
/// workspace.
fn made(e: &BuildEntry) -> Vec<&(String, u64)> {
    e.consts
        .iter()
        .filter(|c| !["ROWS_LO", "ROWS_HI", "WORKSPACE_MAX"].contains(&c.0.as_str()))
        .collect()
}

/// The product that a library's build is of: its name before `_m<rows>_`.
fn product_of(e: &BuildEntry) -> Result<&str, String> {
    let hi = format!("_m{}_", constant(e, "ROWS_HI"));
    Ok(e.entry
        .split_once(&hi)
        .ok_or(format!("{}: its name does not hold `{hi}`", e.entry))?
        .0)
}

/// **The list of one product's builds**, which are put in the order of their rows, and the row
/// counts that it leaves out: what [`picks`] asks of each list.
fn product_list(product: &str, list: &mut [&BuildEntry]) -> Result<(String, Vec<String>), String> {
    list.sort_by_key(|e| constant(e, "ROWS_LO"));
    let (mut from, mut left_out) = (0, vec![]);
    for e in list.iter() {
        let (lo, hi) = (constant(e, "ROWS_LO"), constant(e, "ROWS_HI"));
        let class = from > 0 && lo > from && hi == lo + 1;
        if hi <= lo || lo != from && !class {
            return Err(format!(
                "{}: its rows do not start after row {from}, where the build before it ends",
                e.entry
            ));
        }
        left_out.extend(class.then(|| format!("{} to {lo}", from + 1)));
        from = hi;
        if made(e) != made(list[0]) {
            return Err(format!(
                "{}: another product than {}",
                e.entry, list[0].entry
            ));
        }
    }
    let without = match &left_out[..] {
        [] => String::new(),
        out => format!(", without {}", out.join(", ")),
    };
    let mut s = format!("\n/// `{product}`, 1 to {from} rows{without}.\n#[rustfmt::skip]\n");
    s += &format!("pub const {}: &[&Binary] = &[\n", ident(product));
    s += &(wrapped(list.iter().map(|e| format!("&{},", ident(&e.entry))), 120) + "];\n");
    Ok((s, left_out))
}

/// **The lists of the library's builds**, one a product: the entries that differ in `_m<rows>_`
/// alone, by rows. Each list takes every row count from 1 to its last build's once. Only before a
/// build for one row count alone, a class that a launch is filled up to, may counts be left out; a
/// launch of such a count has no build. The lists of one model that have such gaps have the same
/// ones, so a build beside a gap that is missing from one of them is refused. `small`, if any, is a
/// list of its own: code objects, each for one row count.
///
/// # Errors
/// An entry without its row count, a list that leaves a row count out or takes one twice, or one of
/// two products.
pub fn picks(entries: &[BuildEntry], small: &[&BuildEntry]) -> Result<String, String> {
    let mut lists: BTreeMap<&str, Vec<&BuildEntry>> = BTreeMap::new();
    for e in entries {
        lists.entry(product_of(e)?).or_default().push(e);
    }
    let mut s = String::from(
        "//! The library's builds of each product, by rows: a launch of `ROWS` rows takes the one with `ROWS_LO < ROWS <= ROWS_HI`.\n\
         //! Generated from the manifests, never edited by hand: `contract-scaffold sync` writes it.\n",
    );
    let mut names: Vec<String> = small.iter().map(|e| ident(&e.entry)).collect();
    names.sort();
    if !names.is_empty() {
        s += &use_of("crate::binaries::code", &names);
    }
    s += "use crate::binaries::matmul::*;\n";
    if entries.iter().any(is_deepseek_v4_build) {
        s += "use crate::binaries::matmul_v4::*;\n";
    }
    s += "use coral_plan_schema::binary::Binary;\n";
    let mut gaps: BTreeMap<String, (&str, Vec<String>)> = BTreeMap::new();
    for (product, list) in &mut lists {
        let (text, left_out) = product_list(product, list)?;
        if !left_out.is_empty() {
            // `lt_l31_qkv` is of the model `lt_l31`.
            let model = product.split('_').take(2).collect::<Vec<_>>().join("_");
            let (first, others) = gaps.entry(model).or_insert((product, left_out.clone()));
            if *others != left_out {
                return Err(format!(
                    "{product}: it leaves out {left_out:?}, and {first} {others:?}"
                ));
            }
        }
        s += &text;
    }
    if !small.is_empty() {
        s += "\n/// vLLM's small-batch matmul, one build a row count: a launch of `ROWS` rows takes the one with `WV_N = ROWS`.\n";
        s += "#[rustfmt::skip]\npub const WV_BY_ROWS: &[&Binary] = &[\n";
        s += &(wrapped(small.iter().map(|e| format!("&{},", ident(&e.entry))), 120) + "];\n");
    }
    s += "\n/// Every list of the library's, by its name.\n#[rustfmt::skip]\npub const LISTS: &[(&str, &[&Binary])] = &[\n";
    s += &wrapped(
        lists
            .keys()
            .map(|p| format!("({:?}, {}),", ident(p), ident(p))),
        120,
    );
    s += "];\n";
    Ok(s)
}

/// The end of the bracket that `text` starts with, one past it.
fn closed(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    for (i, c) in text.char_indices() {
        match c {
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth = depth.checked_sub(1)?,
            _ => {}
        }
        if depth == 0 {
            return Some(i + c.len_utf8());
        }
    }
    None
}

/// **The contracts that a source file writes**, by name, in its order: the `pub fn`s under
/// `#[kernel_contract(..)]`.
///
/// # Errors
/// The word `kernel_contract` anywhere but there, in a comment or in its own import: a contract no
/// list could name.
pub fn contracts_in(source: &str) -> Result<Vec<String>, String> {
    const WORD: &str = "kernel_contract";
    let code: Vec<&str> = source
        .lines()
        .map(|l| {
            if l.trim_start().starts_with("//") {
                ""
            } else {
                l
            }
        })
        .collect();
    let code = code.join("\n");
    let mut out = vec![];
    let mut rest = code.as_str();
    let ident_char = |c: char| c.is_alphanumeric() || c == '_';
    while let Some((at, _)) = rest.match_indices(WORD).find(|&(at, _)| {
        !rest[..at].ends_with(ident_char) && !rest[at + WORD.len()..].starts_with(ident_char)
    }) {
        let (before, after) = (&rest[..at], &rest[at + WORD.len()..]);
        let line = rest[before.rfind('\n').map_or(0, |n| n + 1)..]
            .lines()
            .next()
            .unwrap_or_default()
            .trim();
        let start = before.rfind("#[").filter(|n| {
            before[n + 2..]
                .chars()
                .all(|c| c.is_alphanumeric() || "_:".contains(c))
        });
        if let Some(start) = start {
            let mut item = &rest[start..];
            while item.starts_with("#[") {
                let end =
                    closed(&item[1..]).ok_or(format!("`{line}`: the attribute does not end"))?;
                item = item[1 + end..].trim_start();
            }
            let name = item
                .strip_prefix("pub fn ")
                .ok_or(format!("`{line}`: no `pub fn` follows the attribute"))?;
            out.push(
                name.chars()
                    .take_while(|c| c.is_alphanumeric() || *c == '_')
                    .collect(),
            );
            rest = item;
        } else if line.starts_with("use ") && line.ends_with(';') && !line.contains(" as ") {
            rest = after.split_once('\n').map_or("", |l| l.1);
        } else {
            return Err(format!(
                "`{line}`: `{WORD}` here is no contract that the list can name"
            ));
        }
    }
    Ok(out)
}

/// **The crates that hold the H100's contracts**, from `std`: each folder beside its crate,
/// `kernels/h100-NAME`, with a `src/contracts`. They build side by side, and none uses another.
fn h100_contract_crates(std: &Path) -> Result<Vec<String>, String> {
    let all = names(&std.join("kernels"))?
        .into_iter()
        .map(|n| format!("kernels/{n}"));
    let own = |of: &String| {
        of.strip_prefix(H100_CRATE)
            .is_some_and(|rest| rest.starts_with('-'))
    };
    Ok(all
        .filter(|of| own(of) && std.join(of).join("src/contracts").is_dir())
        .collect())
}

/// **The list of the H100's contracts in its own crate**: the modules of each group from all of
/// `crates`, so that a contract has one path wherever it stands, and every contract, by crate and
/// group.
///
/// # Errors
/// Two crates that have a module of one name in one group.
fn h100_list(std: &Path, crates: &[String]) -> Result<String, String> {
    let (mut groups, mut all) = (
        BTreeMap::<String, BTreeMap<String, String>>::new(),
        String::new(),
    );
    for of in crates {
        let name = of.rsplit('/').next().unwrap_or_default().replace('-', "_");
        let dir = std.join(of).join("src/contracts");
        for group in names(&dir)?.into_iter().filter(|n| n != "mod.rs") {
            let path = format!("coral_kernel_{name}::contracts::{group}");
            all += &format!("    {path}::ALL,\n");
            for file in names(&dir.join(&group))?
                .into_iter()
                .filter(|n| n != "mod.rs")
            {
                let module = file.trim_end_matches(".rs").to_string();
                let used = format!("    pub use {path}::{module};\n");
                if groups
                    .entry(group.clone())
                    .or_default()
                    .insert(module, used)
                    .is_some()
                {
                    return Err(format!(
                        "{of}: {group}/{file}: another crate of the H100's has it too"
                    ));
                }
            }
        }
    }
    let head = HEAD.replace("files beside it", "crates beside this one");
    let mut s = format!("//! {head}\nuse coral_plan_schema::binary::ContractBuilds;\n\n");
    for (group, modules) in groups {
        let uses: String = modules.into_values().collect();
        s += &format!("/// The contracts of `{group}`, each from the crate that has it.\n#[rustfmt::skip]\npub mod {group} {{\n{uses}}}\n\n");
    }
    s += "/// Every contract of this device, by crate and group.\n#[rustfmt::skip]\n";
    Ok(s + &format!("pub const ALL: &[&[ContractBuilds]] = &[\n{all}];\n"))
}

/// Where the list of every contract with its `declared` stands, from `std`: in the crate that holds
/// what each contract says against its digest there. No crate of a server has it.
const TEXTS: &str = "../tests/contract-answers/src/contracts.rs";

/// Where the calls stand by which that crate asks each contract of the list ([`crate::asks`]).
const ASKS: &str = "../tests/contract-answers/src/beside/asks.rs";

/// Where the contracts of the simulated device's kernels stand, from `std`, beside the files of the
/// kernels themselves. No card has them, and the same macros write them.
const CPU_CONTRACTS: &str = "../tests/cpu-kernels/src/aux_inputs";

/// How many rows the attribute `rows` has: its braces that stand in no other one.
fn row_count(rows: &str) -> usize {
    let (mut depth, mut count) = (0usize, 0);
    for c in rows.chars() {
        match c {
            '(' | '[' | '{' => {
                count += usize::from(c == '{' && depth == 1);
                depth += 1;
            }
            ')' | ']' | '}' => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    break;
                }
            }
            _ => {}
        }
    }
    count
}

/// The digest that `list` has for the contract `name` of `card`: the last word of its line. Empty
/// for a contract that it has not. This program cannot run a contract, so it keeps the digest that
/// `contract-judge pin` of that crate wrote; the crate's test refuses one that is missing or no
/// longer true.
fn pinned<'a>(list: &'a str, card: &str, name: &str) -> &'a str {
    let start = format!("    ({card:?}, {name:?}, ");
    let line = list.lines().find_map(|l| l.strip_prefix(&start));
    let digest = line.and_then(|l| l.strip_suffix("\"),")?.rsplit_once(", \""));
    digest.map_or("", |(_, digest)| digest)
}

/// The line of [`texts`] for the contract `w`, called `group/file.rs::name` or `file.rs::name` in
/// the module `own`, with the digest that the list `old` has.
fn text_row(old: &str, card: &str, own: &str, w: &written::Written) -> String {
    let path = w.name.replace(".rs::", "::").replace('/', "::");
    let name = path.rsplit("::").next().unwrap_or_default();
    let count = row_count(&w.rows);
    let digest = pinned(old, card, name);
    format!("    ({card:?}, {name:?}, {own}::{path}::declared, {count}, {digest:?}),\n")
}

/// **The list of every contract of each card, and of the simulated device, with the function that
/// gives its rows** ([`TEXTS`]): card, name, `declared`, how many rows its text has, and the digest
/// of all that it says. `h100s` are the crates of the H100's contracts.
fn texts(std: &Path, h100s: &[String]) -> Result<String, String> {
    let mut rows = String::new();
    // None in a tree that has no list yet: then no contract has a digest.
    let old = fs::read_to_string(std.join(TEXTS)).unwrap_or_default();
    let (mi210, tpu) = ([MI210.to_string()], [TPU.to_string()]);
    for (card, own, crates) in [
        ("H100", "coral_kernel_h100::contracts", h100s),
        ("MI210", "coral_kernel_mi210::contracts", &mi210[..]),
        ("TPU", "coral_kernel_tpu::contracts", &tpu[..]),
    ] {
        for of in crates {
            let dir = std.join(of).join("src/contracts");
            let all = if dir.is_dir() {
                written::contracts(&dir)?
            } else {
                vec![]
            };
            rows.extend(all.iter().map(|w| text_row(&old, card, own, w)));
        }
    }
    let cpu = std.join(CPU_CONTRACTS);
    for file in names(&cpu)?.iter().filter(|n| n.ends_with(".rs")) {
        let path = cpu.join(file);
        let source = fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?;
        let all = written::written_in(file, &source)?;
        rows.extend(
            all.iter()
                .map(|w| text_row(&old, "CPU", "coral_cpu_kernels::aux_inputs", w)),
        );
    }
    Ok(format!(
        "//! {}\nuse super::Text;\n\n/// Every contract of each card and of the simulated device, with the number of rows that its text has and the digest of all that it says, which `contract-judge pin` writes.\n#[rustfmt::skip]\npub const ALL: &[Text] = &[\n{rows}];\n",
        HEAD.replace("the files beside it", "the contracts' sources")
    ))
}

/// The names in `dir`, sorted; none where there is no such directory.
fn names(dir: &Path) -> Result<Vec<String>, String> {
    let named = |e: std::io::Error| format!("{}: {e}", dir.display());
    if !dir.is_dir() {
        return Ok(vec![]);
    }
    let all = fs::read_dir(dir).map_err(named)?;
    let mut out: Vec<String> = all
        .map(|e| Ok(e.map_err(named)?.file_name().to_string_lossy().into_owned()))
        .collect::<Result<_, String>>()?;
    out.sort();
    Ok(out)
}

/// The first line of each list of contracts.
const HEAD: &str =
    "Generated from the files beside it, never edited by hand: `contract-scaffold sync` writes it.";

/// **The lists of the contracts under `dir`** (`src/contracts`): a `mod.rs` for each group's
/// directory, and `dir`'s own, which lists the groups. A path here is relative to `dir`.
///
/// # Errors
/// A source file outside a group, one that [`contracts_in`] refuses, or one without a contract.
pub fn contracts(dir: &Path) -> Result<Vec<(String, String)>, String> {
    let (mut out, mut groups) = (vec![], vec![]);
    for group in names(dir)?.into_iter().filter(|n| n != "mod.rs") {
        if !dir.join(&group).is_dir() {
            return Err(format!(
                "{}: a contract's file stands in the directory of its group",
                dir.join(&group).display()
            ));
        }
        let (mut mods, mut rows) = (String::new(), String::new());
        for file in names(&dir.join(&group))?
            .into_iter()
            .filter(|n| n != "mod.rs")
        {
            let path = dir.join(&group).join(&file);
            let named = |e: String| format!("{}: {e}", path.display());
            let module = file
                .strip_suffix(".rs")
                .ok_or_else(|| named("no source file".into()))?;
            let found = contracts_in(&fs::read_to_string(&path).map_err(|e| named(e.to_string()))?)
                .map_err(named)?;
            if found.is_empty() {
                return Err(named("holds no contract".into()));
            }
            mods += &format!("pub mod {module};\n");
            for f in found {
                rows += &format!("    ({f:?}, {module}::{f}::LAUNCHES),\n");
            }
        }
        let list =
            format!("/// Every contract here.\n#[rustfmt::skip]\npub const ALL: &[ContractBuilds] = &[\n{rows}];\n");
        out.push((
            format!("{group}/mod.rs"),
            format!("//! {HEAD}\nuse coral_plan_schema::binary::ContractBuilds;\n\n{mods}\n{list}"),
        ));
        groups.push(group);
    }
    let mods: String = groups.iter().map(|g| format!("pub mod {g};\n")).collect();
    let mods = if mods.is_empty() { mods } else { mods + "\n" };
    let list = format!(
        "pub const ALL: &[&[ContractBuilds]] = &[{}];\n",
        joined(&groups, |g| format!("{g}::ALL"))
    );
    let list = format!("/// Every contract of this device, by group.\n#[rustfmt::skip]\n{list}");
    let text =
        format!("//! {HEAD}\nuse coral_plan_schema::binary::ContractBuilds;\n\n{mods}{list}");
    out.push(("mod.rs".into(), text));
    Ok(out)
}

/// The builds and lists that the rows of `source`'s contracts name: `binary: NAME`,
/// `binary: each LIST`. A constant's key is in capitals.
fn builds_in(source: &str) -> Vec<String> {
    let code: Vec<&str> = source
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect();
    let code = code.join("\n");
    let rows = code
        .split("#[kernel_contract")
        .skip(1)
        .map(|r| closed(r).map_or(r, |end| &r[..end]));
    let named = |field: &str| {
        let (key, value) = field.trim_start().split_once(": ")?;
        let is_build = key != "on"
            && key
                .chars()
                .all(|c| c.is_ascii_lowercase() || c.is_ascii_digit() || c == '_');
        let value = value
            .trim_start()
            .trim_start_matches("each ")
            .rsplit("::")
            .next()?;
        is_build.then(|| {
            value
                .chars()
                .take_while(|c| c.is_alphanumeric() || *c == '_')
                .collect()
        })
    };
    rows.flat_map(|r| r.split(['{', ',']).filter_map(named).collect::<Vec<_>>())
        .collect()
}

/// The ranks that the manifest of each collective says, by the collective's Rust name.
fn ranks_said(std: &Path) -> Result<BTreeMap<String, u32>, String> {
    let mut out = BTreeMap::new();
    for dir in [
        format!("{H100_CRATE}/kernels/nccl/manifests"),
        format!("{MI210}/kernels/rccl/manifests"),
    ] {
        for path in launch_table::manifests(&std.join(dir), false)? {
            let call = fs::read(&path)
                .map_err(|e| e.to_string())
                .and_then(|b| launch_table::manifest_call(&b));
            let (_, _, ranks) = call.map_err(|e| format!("{}: {e}", path.display()))?;
            out.insert(
                ident(&path.file_stem().unwrap_or_default().to_string_lossy()),
                ranks,
            );
        }
    }
    Ok(out)
}

/// **Each row of `source`'s contracts calls a collective over as many GPUs as `ranks` says of it.**
/// The row's number is that of the constant which the contract names behind `ranks = `. The type of
/// the elements stands in no row, so it is not asked here.
///
/// # Errors
/// The first collective that a row calls over another number, or that a contract without `ranks`
/// calls.
fn ranks_fit(source: &str, ranks: &BTreeMap<String, u32>) -> Result<(), String> {
    let code: Vec<&str> = source
        .lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect();
    for part in code.join("\n").split("#[kernel_contract").skip(1) {
        let (head, rows) = closed(part)
            .map_or(part, |end| &part[..end])
            .split_once('{')
            .unwrap_or_default();
        let by = head.split_once("ranks = ").map_or("", |(_, rest)| {
            rest.split(',').next().unwrap_or_default().trim()
        });
        for row in rows.split('{') {
            let fields = || {
                row.split([',', '}'])
                    .filter_map(|f| f.trim().split_once(": "))
            };
            let said = fields().find(|f| f.0 == by).map_or("no number of", |f| f.1);
            for (name, of) in fields().filter_map(|f| ranks.get_key_value(f.1.rsplit("::").next()?))
            {
                if said != of.to_string() {
                    return Err(format!(
                        "{name}: called over {said} GPUs, and its manifest says {of}"
                    ));
                }
            }
        }
    }
    Ok(())
}

/// The names of `builds`.
fn entries_of(builds: &[BuildEntry]) -> Vec<&str> {
    builds.iter().map(|e| e.entry.as_str()).collect()
}

/// The calls in the `calls.txt` of each folder of `kernels` that `named` has, in the order written.
fn listed_calls(kernels: &Path, named: &[&str]) -> Result<Vec<ListedCall>, String> {
    let mut out = vec![];
    for set in names(kernels)? {
        let path = kernels.join(set).join("calls.txt");
        if path.is_file() {
            let at = |e: String| format!("{}: {e}", path.display());
            let text = fs::read_to_string(&path).map_err(|e| at(e.to_string()))?;
            let calls = super::calls::listed(&text).map_err(at)?.calls.into_iter();
            out.extend(calls.filter(|c| named.contains(&c.entry.as_str())));
        }
    }
    Ok(out)
}

/// The files of the H100's crate and of the one with its builds: the tables of the builds that its
/// `builds.txt` names, the lists of its library products, and the launch digests; and the three
/// lists of its startup, of those builds that a plan may launch ([`is_unserved`],
/// [`opened_by_name`]), and of each server with lists of its own ([`lists_of_their_own`]). A table
/// that would be empty is not written. Every call of NCCL has a launch digest, also one that
/// `builds.txt` does not name. A plan gets no contract with a build that has none, and a call that
/// runs code objects of ours has none yet: its key covers two kernels, which the backend's does
/// not.
fn h100_crate_files(std: &Path) -> Result<Vec<(String, String)>, String> {
    let krate = std.join(H100_CRATE);
    let list = krate.join("builds.txt");
    let builds = fs::read_to_string(&list).map_err(|e| format!("{}: {e}", list.display()))?;
    let kernels = krate.join("kernels");
    let t = h100(&kernels, &builds)?;
    let mut digests = launch_table::code_objects(&kernels, &entries_of(&t.code))?;
    digests.extend(launch_table::picks(&kernels, &entries_of(&t.matmul))?);
    // Every call of NCCL, whether a contract names it yet or not: they are few, and a digest needs
    // no table.
    let calls = launch_table::collectives(&kernels.join("nccl/manifests"))?;
    digests.extend(calls.iter().cloned());
    digests.sort_by(|a, b| a.entry.cmp(&b.entry));
    let whole = has_complete_line(&builds)?;
    let mut out = vec![
        (format!("{H100_BUILDS}/src/binaries/mod.rs"), tables_mod(&t)),
        (
            format!("{H100_BUILDS}/src/binaries/code.rs"),
            table("Code objects.", &t.code)?,
        ),
        (
            format!("{H100_CRATE}/src/launch_digests.rs"),
            launch_table::render_of(&digests, H100_CRATE),
        ),
        (
            format!("{H100_CRATE}/src/collective_digests.rs"),
            launch_table::render_collectives(&calls, H100_CRATE),
        ),
    ];
    let dirs: Vec<PathBuf> = h100_contract_crates(std)?
        .iter()
        .map(|of| std.join(of).join("src/contracts"))
        .collect();
    let places = named_by_place(&dirs)?;
    let named = opened_by_name(
        &krate,
        [&t.code[..], &t.matmul].concat().as_slice(),
        &places,
    )?;
    let is_open = |e: &BuildEntry| !is_unserved(e, &places) || named.contains(&e.entry);
    let open = |of: &[BuildEntry]| with_twins(of, &is_open, &digests);
    let lists = |dir: &str,
                 code: &[BuildEntry],
                 matmul: &[BuildEntry]|
     -> Result<[(String, String); 3], String> {
        Ok([
            (
                format!("{dir}/kernels.txt"),
                served(&krate, code, "The code objects", whole)?,
            ),
            (
                format!("{dir}/picks.txt"),
                served(&krate, matmul, "The library products", whole)?,
            ),
            (
                format!("{dir}/structs.txt"),
                struct_tables(&krate, code, whole)?,
            ),
        ])
    };
    let dense = lists(H100_OPEN, &open(&t.code), &open(&t.matmul))?;
    // Without the crate its lists would be checked by nobody, and nobody would hear of it.
    if !std.join(H100_OPEN).join("Cargo.toml").is_file() {
        return Err(format!(
            "std/{H100_OPEN}: no crate stands there, and the lists of what an H100 server opens go there"
        ));
    }
    out.extend(dense);
    for (dir, own) in lists_of_their_own(
        &std.join(ENGINES),
        [&t.code[..], &t.matmul].concat().as_slice(),
    )? {
        let of = |all: &[BuildEntry]| with_twins(all, &|e| own.contains(&e.entry), &digests);
        out.extend(lists(
            &format!("{ENGINES}/{dir}"),
            &of(&t.code),
            &of(&t.matmul),
        )?);
    }
    if !t.coll.is_empty() {
        let calls = listed_calls(&kernels, &entries_of(&t.coll))?;
        let lists = if calls.is_empty() {
            String::new()
        } else {
            call_lists(&calls)
        };
        out.push((
            format!("{H100_BUILDS}/src/binaries/coll.rs"),
            table("Collectives.", &t.coll)? + &lists,
        ));
    }
    if !t.matmul.is_empty() {
        let (own, others) = split_off_deepseek_v4(&t.matmul);
        out.push((
            format!("{H100_BUILDS}/src/binaries/matmul.rs"),
            table("Library matmuls.", &others)?,
        ));
        if !own.is_empty() {
            let text = table("DeepSeek-V4's library matmuls.", &own)?;
            out.push((format!("{H100_BUILDS}/src/binaries/matmul_v4.rs"), text));
        }
        out.push((
            format!("{H100_BUILDS}/src/picks.rs"),
            picks(&t.matmul, &[])?,
        ));
    }
    Ok(out)
}

/// The builds and lists that the contracts under each of `dirs` name, by their Rust names: first in
/// rows with a place in a plan of a server, then in rows `on: UNSERVED`.
fn named_by_place(dirs: &[PathBuf]) -> Result<[BTreeSet<String>; 2], String> {
    let mut out = [BTreeSet::new(), BTreeSet::new()];
    let all = dirs
        .iter()
        .map(|dir| written::contracts(dir))
        .collect::<Result<Vec<_>, _>>()?;
    for contract in all.into_iter().flatten() {
        let mut rest = contract.rows.as_str();
        while let Some(at) = rest.find('{') {
            let end =
                closed(&rest[at..]).ok_or(format!("{}: a row that does not end", contract.name))?;
            let row = &rest[at..at + end];
            rest = &rest[at + end..];
            let place = row
                .split("on:")
                .nth(1)
                .ok_or(format!("{}: a row without its place", contract.name))?;
            let mut names = place
                .split(|c: char| !c.is_alphanumeric() && c != '_')
                .filter(|name| !name.is_empty());
            let served = names.any(|name| name != "UNSERVED");
            let of = &mut out[usize::from(!served)];
            of.extend(builds_in(&format!("#[kernel_contract({row})]")));
        }
    }
    Ok(out)
}

/// Whether no plan may launch `e`, so that a server does not open it: a row that nothing serves
/// names it and no other row does. A build of the library's has two names, its own and that of its
/// product's list, and a row may use either.
fn is_unserved(e: &BuildEntry, [served, unserved]: &[BTreeSet<String>; 2]) -> bool {
    let names = [Some(ident(&e.entry)), product_of(e).ok().map(ident)];
    let is_in = |of: &BTreeSet<String>| names.iter().flatten().any(|name| of.contains(name));
    is_in(unserved) && !is_in(served)
}

/// The builds of `all` that `keep` takes, and each other one whose launch has the digest of one of
/// these: the same code under another name, or for other rows. A server that is asked for the one
/// code is asked for each build that stands for it, and it holds the table of each against the
/// build's manifest, so it opens them all.
fn with_twins(
    all: &[BuildEntry],
    keep: &dyn Fn(&BuildEntry) -> bool,
    digests: &[launch_table::Row],
) -> Vec<BuildEntry> {
    let of = |e: &BuildEntry| {
        digests
            .iter()
            .find(|r| r.entry == e.entry)
            .map(|r| r.digest)
    };
    let kept: BTreeSet<[u8; 32]> = all.iter().filter(|e| keep(e)).filter_map(of).collect();
    all.iter()
        .filter(|e| keep(e) || of(e).is_some_and(|d| kept.contains(&d)))
        .cloned()
        .collect()
}

/// The builds that `opened.txt` of the H100's crate names: those that a plan of a catalog of its
/// own launches, whose rows say `on: UNSERVED`. The list is a text and not asked of the catalog,
/// since this program writes the tables without which the crate does not compile. Refused: an entry
/// that is none of `builds`, one that is there twice, and one that a row with a place serves, whose
/// line says nothing.
fn opened_by_name(
    krate: &Path,
    builds: &[BuildEntry],
    places: &[BTreeSet<String>; 2],
) -> Result<BTreeSet<String>, String> {
    let list = krate.join("opened.txt");
    if !list.is_file() {
        return Ok(BTreeSet::new());
    }
    let text = fs::read_to_string(&list).map_err(|e| format!("{}: {e}", list.display()))?;
    let mut out = BTreeSet::new();
    for entry in text
        .lines()
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
    {
        let why = match builds.iter().find(|b| b.entry == entry) {
            None => "builds.txt does not name it",
            Some(b) if !is_unserved(b, places) => {
                "a row with a place serves it, so a server opens it without this line"
            }
            Some(_) if !out.insert(entry.to_string()) => "it is there twice",
            Some(_) => continue,
        };
        return Err(format!("opened.txt: {entry}: {why}"));
    }
    Ok(out)
}

/// **The servers with lists of their own**: each crate `<model>/<card>` below `engines` that has an
/// `opened.txt`, with the builds that it names, an entry a line. Such a server opens those and no
/// other, whatever the rows of their contracts say. Refused: an entry that is none of `builds`, one
/// that is there twice, and a folder that is no crate, whose lists nobody would check.
fn lists_of_their_own(
    engines: &Path,
    builds: &[BuildEntry],
) -> Result<Vec<(String, BTreeSet<String>)>, String> {
    let mut out = vec![];
    let mut dirs = vec![];
    for model in names(engines)?
        .into_iter()
        .filter(|m| engines.join(m).is_dir())
    {
        dirs.extend(
            names(&engines.join(&model))?
                .into_iter()
                .map(|card| format!("{model}/{card}")),
        );
    }
    for dir in dirs {
        let list = engines.join(&dir).join("opened.txt");
        if !list.is_file() {
            continue;
        }
        if !engines.join(&dir).join("Cargo.toml").is_file() {
            return Err(format!("{dir}/opened.txt: no crate stands there"));
        }
        let text = fs::read_to_string(&list).map_err(|e| format!("{}: {e}", list.display()))?;
        let mut own = BTreeSet::new();
        for entry in text
            .lines()
            .filter(|l| !l.is_empty() && !l.starts_with('#'))
        {
            let why = if !builds.iter().any(|b| b.entry == entry) {
                "builds.txt does not name it"
            } else if !own.insert(entry.to_string()) {
                "it is there twice"
            } else {
                continue;
            };
            return Err(format!("{dir}/opened.txt: {entry}: {why}"));
        }
        out.push((dir, own));
    }
    Ok(out)
}

/// The list of `entries`, builds of the H100's crate: a line each of the entry, its manifest's path
/// below the crate and that file's SHA-256, sorted by the file's name. `what` says what they are.
fn served(krate: &Path, entries: &[BuildEntry], what: &str, whole: bool) -> Result<String, String> {
    list_of(krate, entries, (what, "manifest"), whole, |manifest| {
        Some(manifest.to_path_buf())
    })
}

/// The list of the tables of the structs that `entries` take, in the form of [`served`]. A build
/// with a struct and no table is none of `entries`: reading the builds ([`h100`]) refuses it by the
/// struct's name.
fn struct_tables(krate: &Path, entries: &[BuildEntry], whole: bool) -> Result<String, String> {
    let table = |manifest: &Path| launch_table::struct_table_path(manifest).filter(|t| t.is_file());
    list_of(
        krate,
        entries,
        ("The tables of the kernels' struct fields", "table"),
        whole,
        table,
    )
}

/// The list of a file for each of `entries`: the one that `file` gives for the entry's manifest,
/// where it gives one. `what` says what they are and what one is called.
fn list_of(
    krate: &Path,
    entries: &[BuildEntry],
    (what, one_is): (&str, &str),
    whole: bool,
    file: impl Fn(&Path) -> Option<PathBuf>,
) -> Result<String, String> {
    let found = launch_table::manifests(&krate.join("kernels"), true)?;
    let mut lines = vec![];
    for e in entries {
        let name = format!("{}.manifest", e.entry);
        // A copy under own/ is no build of its own.
        let mut of = found
            .iter()
            .filter(|p| p.ends_with(Path::new("manifests").join(&name)));
        let (Some(one), None) = (of.next(), of.next()) else {
            return Err(format!(
                "{}: not one manifest is of it, so no list can name its file",
                e.entry
            ));
        };
        let Some(one) = file(one) else { continue };
        let bytes = fs::read(&one).map_err(|e| format!("{}: {e}", one.display()))?;
        let path = one
            .strip_prefix(krate)
            .map_err(|e| format!("{}: {e}", one.display()))?;
        let hex: String = coral_tcb::digest::sha256(&bytes)
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect();
        lines.push((name, format!("{} {} {hex}\n", e.entry, path.display())));
    }
    lines.sort();
    let head = if whole { COMPLETE } else { NOT_COMPLETE };
    let lines: String = lines.into_iter().map(|l| l.1).collect();
    Ok(format!(
        "{head}\n# {what} that an H100 server opens, sorted by file: entry, {one_is} below std/{H100_CRATE}, SHA-256 of that file.\n\
         # Written from std/{H100_CRATE}/builds.txt by `contract-scaffold sync`, never by hand.\n{lines}"
    ))
}

/// **Every generated file**: its path from `std`, the directory `coral/std`, and its text, from the
/// manifests and contracts there.
///
/// # Errors
/// The first thing that a manifest, a field table, a list of builds or a contract's source says and
/// the files cannot hold.
pub fn files(std: &Path) -> Result<Vec<(String, String)>, String> {
    let kernels = std.join(MI210).join("kernels");
    let (t, dir) = (mi210(&kernels)?, format!("{MI210}/src"));
    let mut out = vec![
        (format!("{dir}/binaries/mod.rs"), tables_mod(&t)),
        (
            format!("{dir}/binaries/code.rs"),
            table("Code objects.", &t.code)?,
        ),
        (
            format!("{dir}/binaries/matmul.rs"),
            table("Library matmuls.", &t.matmul)?,
        ),
        (
            format!("{dir}/binaries/coll.rs"),
            table("Collectives.", &t.coll)?,
        ),
        (
            format!("{dir}/picks.rs"),
            picks(&t.matmul, &small(&t.code)?)?,
        ),
    ];
    out.push((
        format!("{MI210}/src/launch_digests.rs"),
        launch_table::render(&launch_table::table(&kernels)?),
    ));
    out.push((
        format!("{MI210}/src/collective_digests.rs"),
        launch_table::render_collectives(
            &launch_table::collectives(&kernels.join("rccl/manifests"))?,
            MI210,
        ),
    ));
    out.extend(h100_crate_files(std)?);
    let ranks = ranks_said(std)?;
    let h100s = h100_contract_crates(std)?;
    out.push((
        format!("{H100_CRATE}/src/contracts/mod.rs"),
        h100_list(std, &h100s)?,
    ));
    let list = texts(std, &h100s)?;
    out.push((ASKS.into(), crate::asks::written(std, &list)?));
    out.push((TEXTS.into(), list));
    for of in [MI210].into_iter().chain(h100s.iter().map(String::as_str)) {
        let dir = std.join(of).join("src/contracts");
        let lists = contracts(&dir)?;
        for group in names(&dir)? {
            for file in names(&dir.join(&group))? {
                let path = dir.join(&group).join(file);
                let fits = fs::read_to_string(&path)
                    .map_err(|e| e.to_string())
                    .and_then(|s| ranks_fit(&s, &ranks));
                fits.map_err(|e| format!("{}: {e}", path.display()))?;
            }
        }
        out.extend(
            lists
                .into_iter()
                .map(|(p, t)| (format!("{of}/src/contracts/{p}"), t)),
        );
    }
    for (_, text) in &mut out {
        *text = short_comments(text);
    }
    Ok(out)
}

/// `text` with its long comment lines broken between two words, each within 100 columns, the limit
/// that every written comment here has (`tools/rust_form.py`, which leaves a generated file alone).
fn short_comments(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for line in text.split_inclusive('\n') {
        let (mark, words) = match line.split_once(' ') {
            Some((mark @ ("//" | "///" | "//!"), words))
                if line.trim_end().chars().count() > 100 =>
            {
                (mark, words)
            }
            _ => {
                out.push_str(line);
                continue;
            }
        };
        let mut at = 0;
        for word in words.split_whitespace() {
            let long = word.chars().count();
            if at == 0 || at + 1 + long > 100 {
                out.push_str(if at == 0 { "" } else { "\n" });
                out.push_str(mark);
                at = mark.len();
            }
            out.push(' ');
            out.push_str(word);
            at += 1 + long;
        }
        out.push('\n');
    }
    out
}

/// The files of `all` that are not as they should be under `std`, a missing one too.
fn differing(std: &Path, all: Vec<(String, String)>) -> Vec<(String, String)> {
    all.into_iter()
        .filter(|(p, t)| fs::read(std.join(p)).ok().as_deref() != Some(t.as_bytes()))
        .collect()
}

/// **The generated files that are out of date** under `std`, by path.
///
/// # Errors
/// As [`files`].
pub fn stale(std: &Path) -> Result<Vec<String>, String> {
    let all = differing(std, files(std)?);
    Ok(all.into_iter().map(|(p, _)| p).collect())
}

/// **Brings the generated files under `std` up to date**, and gives those it wrote. Nothing is
/// written on an error.
///
/// # Errors
/// As [`files`], and a file that cannot be written.
pub fn write(std: &Path) -> Result<Vec<String>, String> {
    let mut out = vec![];
    for (path, text) in differing(std, files(std)?) {
        let to = std.join(&path);
        let named = |e: std::io::Error| format!("{}: {e}", to.display());
        fs::create_dir_all(to.parent().unwrap_or(std)).map_err(named)?;
        fs::write(&to, text).map_err(named)?;
        out.push(path);
    }
    Ok(out)
}

#[cfg(test)]
#[path = "sync_tests.rs"]
mod tests;
