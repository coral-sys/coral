//! The frame of the tests that hold a card's generated tables against its committed files;
//! `card_rows.rs` asks it for the MI210.
use coral_backend_gpu::files::builds::BuildFacts;
use coral_backend_gpu::files::rows::row_of;
use coral_backend_gpu_init::card::{CardCode, KernelCard};
use coral_backend_gpu_init::tables::{check_build, TableField};
use coral_plan_schema::binary::{
    Binary, BinaryBarrier, BinaryCall, BinaryCollective, BinaryParam, BinaryParamKind,
};
use std::collections::BTreeMap;
use std::path::Path;

/// A card, the folder of its kernels, and what its library takes each word of a launch for a
/// multiple of.
pub struct Card {
    pub card: KernelCard,
    pub kernels: &'static str,
    pub takes: [u64; 6],
}

/// A manifest's bytes and the table of its structs.
type File = (Vec<u8>, Option<Vec<u8>>);

/// Every manifest under `dir` in a folder `manifests`, by its build, with the table of its structs.
fn files(dir: &Path, out: &mut BTreeMap<String, File>) {
    for e in std::fs::read_dir(dir).expect("a folder") {
        let p = e.expect("an entry").path();
        if p.is_dir() {
            files(&p, out);
        } else if p.extension().is_some_and(|x| x == "manifest") && dir.ends_with("manifests") {
            let stem = p
                .file_stem()
                .expect("a name")
                .to_string_lossy()
                .into_owned();
            let table = std::fs::read(dir.join("../structs").join(format!("{stem}.fields"))).ok();
            out.insert(stem, (std::fs::read(&p).expect("a manifest"), table));
        }
    }
}

/// The digest that the card has for `build`.
fn digest(card: &KernelCard, build: &str) -> [u8; 32] {
    let of = card.codes.iter().find(|c| c.0 == build);
    of.expect("the card has the build's digest").1
}

/// A build that a contract names, whether it names it in a list, and what its files say.
type Named = (&'static Binary, bool, BuildFacts);

/// Every build that a row of a contract names, with what its files say. The digest is the card's
/// own: that it is the files' is asked where a server opens them.
fn builds(of: &Card) -> Vec<Named> {
    let mut all = BTreeMap::new();
    files(Path::new(of.kernels), &mut all);
    let mut out = vec![];
    for g in of.card.builds.iter().copied().flatten() {
        for b in g.all {
            if !matches!(b.call, BinaryCall::Collective(_)) {
                let (bytes, table) = all.get(b.entry).expect("a manifest");
                let said = row_of(bytes, table.as_deref(), &of.takes);
                let said = said.unwrap_or_else(|e| panic!("{}: {e:?}", b.entry));
                let digest = digest(&of.card, b.entry);
                out.push((*b, g.each, BuildFacts { said, digest }));
            }
        }
    }
    out
}

pub fn every_build_is_what_its_files_say(of: &Card) {
    let (codes, typed) = (of.card.codes, of.card.typed);
    let all = builds(of);
    let start = std::time::Instant::now();
    for (b, each, f) in &all {
        let got = check_build(b, *each, codes, typed, f);
        assert_eq!(got, Ok(()), "{}", b.entry);
    }
    println!(
        "{} builds named by the contracts held, {:?}",
        all.len(),
        start.elapsed()
    );
    assert!(all.len() > 500);
}

/// The names of the constants of `b`, in the order in which the judge counts them.
fn constants(b: &Binary) -> Vec<&'static str> {
    b.consts.iter().chain(b.tune).map(|c| c.0).collect()
}

/// Each typed constant is one that some build of a contract has and no file states: without it the
/// build is refused, and so it is with another value.
pub fn a_typed_constant_is_needed_and_another_is_refused(of: &Card) {
    let (codes, typed) = (of.card.codes, of.card.typed);
    let all = builds(of);
    let mut nowhere = vec![];
    for (n, (build, name, value)) in typed.iter().enumerate() {
        let mut without = typed.to_vec();
        without.remove(n);
        let mut smaller = typed.to_vec();
        smaller[n].2 = value - 1;
        let mut read = 0;
        for (b, each, f) in all.iter().filter(|(b, ..)| b.entry == *build) {
            let i = constants(b).iter().position(|k| k == name);
            let i = i.unwrap_or_else(|| panic!("{build} has no constant {name}"));
            for typed in [&without, &smaller] {
                let got = check_build(b, *each, codes, typed, f);
                assert_eq!(got, Err(TableField::Constant(i)), "{build} {name}");
            }
            read += 1;
        }
        if read == 0 {
            nowhere.push((*build, *name));
        }
    }
    assert_eq!(
        nowhere,
        [],
        "typed, and no contract of the card names the build"
    );
}

fn leak<T>(all: Vec<T>) -> &'static [T] {
    Box::leak(all.into_boxed_slice())
}

/// The same build with other parameters. A table holds its data for good, so a test leaks its own.
fn with_params(b: &Binary, of: impl Fn(&mut Vec<BinaryParam>)) -> Binary {
    let mut params = b.params.to_vec();
    of(&mut params);
    Binary {
        params: leak(params),
        ..*b
    }
}

/// A kind of another width.
fn wider(kind: BinaryParamKind) -> BinaryParamKind {
    match kind {
        BinaryParamKind::Bool => BinaryParamKind::Ptr,
        _ => BinaryParamKind::Bool,
    }
}

/// A kind of the same width that takes other counts; none for one byte and for a struct.
fn other_sign(kind: BinaryParamKind) -> Option<BinaryParamKind> {
    match kind {
        BinaryParamKind::I32 => Some(BinaryParamKind::U32),
        BinaryParamKind::U32 | BinaryParamKind::F32Bits => Some(BinaryParamKind::I32),
        BinaryParamKind::I64 | BinaryParamKind::U64 => Some(BinaryParamKind::Ptr),
        BinaryParamKind::Bool | BinaryParamKind::Opaque { .. } => None,
        _ => Some(BinaryParamKind::I64),
    }
}

/// `all` with the value of its constant `i` one more.
fn one_more(all: &[(&'static str, usize)], i: usize) -> &'static [(&'static str, usize)] {
    let mut all = all.to_vec();
    all[i].1 += 1;
    leak(all)
}

/// One fault a time, in every build where it can be: each is refused, and by its own field.
pub fn a_wrong_table_is_refused_by_its_field(of: &Card) {
    let (codes, typed) = (of.card.codes, of.card.typed);
    let all = builds(of);
    let mut planted = BTreeMap::new();
    for (b, each, f) in &all {
        let b = *b;
        let mut refused = |what: &'static str, wrong: &Binary, field: TableField| {
            let got = check_build(wrong, *each, codes, typed, f);
            assert_eq!(got, Err(field), "{} {what}", b.entry);
            *planted.entry(what).or_insert(0) += 1;
        };
        let [x, y, z] = b.block;
        let block = [x * 2, y, z];
        refused("block", &Binary { block, ..*b }, TableField::Block);
        let call = BinaryCall::Collective(BinaryCollective {
            code: 0,
            barrier: BinaryBarrier::Full,
        });
        refused("a collective", &Binary { call, ..*b }, TableField::Call);
        let call = match b.call {
            BinaryCall::Code => BinaryCall::MatmulLib,
            _ => BinaryCall::Code,
        };
        refused("call", &Binary { call, ..*b }, TableField::Call);
        let entry = "another";
        refused("name", &Binary { entry, ..*b }, TableField::Call);
        refused(
            "argument left out",
            &with_params(b, |s| s.truncate(s.len() - 1)),
            TableField::Slots,
        );
        refused(
            "width",
            &with_params(b, |s| s[0].kind = wider(s[0].kind)),
            TableField::Slot(0),
        );
        if let Some(kind) = other_sign(b.params[0].kind) {
            refused(
                "sign",
                &with_params(b, |s| s[0].kind = kind),
                TableField::Slot(0),
            );
        }
        refused(
            "reach",
            &with_params(b, |s| s[0].range32 ^= true),
            TableField::Slot(0),
        );
        refused(
            "multiple",
            &with_params(b, |s| s[0].multiple_of *= 2),
            TableField::Slot(0),
        );
        refused(
            "multiple of no power of two",
            &with_params(b, |s| s[0].multiple_of = 3),
            TableField::Slot(0),
        );
        // Two neighbours that differ in nothing but the name.
        for i in 1..b.params.len() {
            let (p, q) = (&b.params[i - 1], &b.params[i]);
            if (p.kind, p.range32, p.multiple_of) == (q.kind, q.range32, q.multiple_of) {
                let turned = with_params(b, |s| s.swap(i - 1, i));
                refused("two arguments exchanged", &turned, TableField::Slot(i - 1));
            }
        }
        if *each {
            // Of two names the one for the other, of one name none.
            let mut picks = b.picks.to_vec();
            picks.reverse();
            picks.truncate(if picks.len() == 1 { 0 } else { 2 });
            let picks = leak(picks);
            refused("rows", &Binary { picks, ..*b }, TableField::Rows);
            let picks = leak(vec![b.picks[0]; 3]);
            refused("three picks", &Binary { picks, ..*b }, TableField::Rows);
            let picks = &["OF_NOBODY"];
            refused(
                "a pick of nobody",
                &Binary { picks, ..*b },
                TableField::Rows,
            );
        }
        for i in 0..b.consts.len() {
            let consts = one_more(b.consts, i);
            refused(
                "constant",
                &Binary { consts, ..*b },
                TableField::Constant(i),
            );
        }
        for i in 0..b.tune.len() {
            let (tune, at) = (one_more(b.tune, i), b.consts.len() + i);
            refused("tuning", &Binary { tune, ..*b }, TableField::Constant(at));
        }
        for i in 0..b.texts.len() {
            let mut texts = b.texts.to_vec();
            texts[i].1 = "another";
            let texts = leak(texts);
            refused("word", &Binary { texts, ..*b }, TableField::Word(i));
            let mut texts = b.texts.to_vec();
            texts.remove(i);
            let texts = leak(texts);
            refused(
                "word left out",
                &Binary { texts, ..*b },
                TableField::LeftOut,
            );
        }
        let mut texts = b.texts.to_vec();
        texts.push(("OF_NOBODY", "1.0"));
        let (texts, at) = (leak(texts), b.texts.len());
        refused(
            "word of nobody",
            &Binary { texts, ..*b },
            TableField::Word(at),
        );
        // One that the file states: of one that a person typed the file says nothing.
        let stated = |name: &str| f.said.consts.iter().any(|c| c.name == name.as_bytes());
        for i in (0..b.consts.len()).filter(|i| f.said.kernel && stated(b.consts[*i].0)) {
            let mut consts = b.consts.to_vec();
            consts.remove(i);
            let consts = leak(consts);
            refused(
                "constant left out",
                &Binary { consts, ..*b },
                TableField::LeftOut,
            );
        }
        let mut consts = b.consts.to_vec();
        consts.push(("OF_NOBODY", 1));
        let (consts, at) = (leak(consts), b.consts.len());
        refused(
            "constant of nobody",
            &Binary { consts, ..*b },
            TableField::Constant(at),
        );
    }
    println!("{planted:?}");
    assert_eq!(planted.len(), 21, "{planted:?}");
}

/// The digests of two builds exchanged are refused for both; one digest that two builds rightly
/// share is taken.
pub fn exchanged_digests_are_refused(of: &Card) {
    let (card, typed) = (&of.card, of.card.typed);
    let all = builds(of);
    let (a, each, fa) = &all[0];
    let other = all
        .iter()
        .find(|(b, _, f)| b.entry != a.entry && f.digest != fa.digest);
    let (b, ..) = other.expect("another build");
    let mut codes: Vec<CardCode> = card.codes.to_vec();
    let at = |n: &str| card.codes.iter().position(|c| c.0 == n).expect("a code");
    let (i, j) = (at(a.entry), at(b.entry));
    (codes[i].1, codes[j].1) = (codes[j].1, codes[i].1);
    let got = |codes: &[CardCode]| check_build(a, *each, codes, typed, fa);
    assert_eq!(got(&codes), Err(TableField::Digest));
    codes[i].1 = codes[j].1;
    assert_eq!(got(&codes), Ok(()), "a digest that two builds share");
    codes.remove(i);
    assert_eq!(got(&codes), Err(TableField::Digest), "no digest");
}
