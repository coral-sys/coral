//! **Whether a card's tables say of a build what its files say** ([`check_build`]). A kernel's
//! declaration names the builds that it launches, each a row of a generated table ([`Binary`]), and
//! the card has the digest of each build's launch ([`CardCode`]). Whoever wrote these is not
//! believed: a start holds the rows that its plans use against the builds' pinned files, as
//! `row_of` reads them.
//!
//! Two things no file states, and each stands in a list of the card that is trusted: a number that
//! a person read in a kernel's source ([`TypedConst`]), and what a collective takes, whose build is
//! no file of ours.
use coral_backend_gpu::files::builds::BuildFacts;
use coral_backend_gpu::files::rows::{const_of, BuildSaid, SlotSaid};
#[cfg(verus_keep_ghost)]
use coral_backend_gpu::files::rows::{const_at, consts_view, lemma_views_at, words_view, SlotSaidView};
use coral_collections::same::same;
use crate::card::{CardCode, KernelCard, ListedBuild, TypedConst};
use coral_plan_ir::data::DeploymentData;
use coral_plan_devices::declared::check_launch_exempt;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::declared::launch_exempt;
use coral_plan_schema::binary::{Binary, BinaryCall, BinaryParam, BinaryParamKind, NamedBuilds};
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};
use vstd::string::StringExecFns;
#[cfg(verus_keep_ghost)]
use vstd::utf8::encode_utf8;

/// The enum with a field, apart so the lint exception below covers only Verus's generated accessor.
#[cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented `arrow_*` field accessors to an enum with fields; plain cargo, which has no accessors, still denies a missing variant or field doc"
    )
)]
mod fields {
    use vstd::prelude::*;

    verus! {

/// What a card's table has another way than the build's files.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableField {
    /// The threads of a block.
    Block,
    /// How many arguments a launch gives.
    Slots,
    /// The argument with this index, from 0: its name, bytes, sign, reach or multiple.
    Slot(usize),
    /// The constant with this index, from 0, among those of the table, the ones that only set the
    /// speed last.
    Constant(usize),
    /// The constant with this index, from 0, among those of the table that are no whole number: its
    /// word.
    Word(usize),
    /// A constant that the files state and the table has not.
    LeftOut,
    /// The rows that it is for.
    Rows,
    /// The build itself: it is another than the text names there.
    Name,
    /// Its name in its file, or whether it is a code object, a library call or a collective.
    Call,
    /// The digest of its launch.
    Digest,
    /// No contract of the card names it, and a launch has its digest.
    Contract,
}

} // verus!
}
pub use fields::TableField;

verus! {

/// The bytes of a parameter of this kind; 0 for a struct whose fields the table does not know,
/// which no launch gives.
spec fn width_of(kind: BinaryParamKind) -> u8 {
    match kind {
        BinaryParamKind::Bool => 1,
        BinaryParamKind::I32 | BinaryParamKind::U32 | BinaryParamKind::F32Bits => 4,
        BinaryParamKind::Opaque { .. } => 0,
        _ => 8,
    }
}

/// The most that a count given to a parameter of this kind may be, by its bytes and its sign; 0
/// where it takes none.
spec fn most_of(kind: BinaryParamKind) -> u64 {
    match kind {
        BinaryParamKind::I32 => 0x7FFF_FFFF,
        BinaryParamKind::U32 => 0xFFFF_FFFF,
        BinaryParamKind::I64 | BinaryParamKind::U64 => 0x7FFF_FFFF_FFFF_FFFF,
        _ => 0,
    }
}

/// The table's argument `p` is the one that the files say, `s`.
spec fn slot_agrees(p: BinaryParam, s: SlotSaidView) -> bool {
    &&& encode_utf8(p.name@) == s.name && width_of(p.kind) == s.width && most_of(p.kind) == s.most
    &&& p.range32 == s.range32 && p.multiple_of == s.multiple_of
}

/// `v` is what is typed of constant `name` of build `build`.
spec fn is_typed(typed: Seq<TypedConst>, build: Seq<char>, name: Seq<char>, v: usize) -> bool {
    exists|i: int|
        0 <= i < typed.len() && (#[trigger] typed[i]).0@ == build && typed[i].1@ == name
            && typed[i].2 == v
}

/// **The table's constant `c`, a name and a value,** has the value that the files state; where they
/// state none, the one that is typed.
spec fn const_agrees(
    typed: Seq<TypedConst>,
    build: Seq<char>,
    c: (&'static str, usize),
    said: Seq<(Seq<u8>, u64)>,
) -> bool {
    match const_at(said, encode_utf8(c.0@), 0) {
        Some(n) => c.1 as int == n as int,
        None => is_typed(typed, build, c.0@, c.1),
    }
}

/// So each of `all`.
spec fn consts_agree(
    typed: Seq<TypedConst>,
    build: Seq<char>,
    all: Seq<(&'static str, usize)>,
    said: Seq<(Seq<u8>, u64)>,
) -> bool {
    forall|i: int| 0 <= i < all.len() ==> const_agrees(typed, build, #[trigger] all[i], said)
}

/// **Each of the table's words `all`**, a name and a value, stands in the file as it is.
spec fn words_agree(all: Seq<(&'static str, &'static str)>, said: Seq<(Seq<u8>, Seq<u8>)>) -> bool {
    forall|i: int|
        0 <= i < all.len() ==> said.contains(
            (encode_utf8((#[trigger] all[i]).0@), encode_utf8(all[i].1@)),
        )
}

/// Some constant of `all` has the name `name`.
spec fn has_number(all: Seq<(&'static str, usize)>, name: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < all.len() && encode_utf8((#[trigger] all[i]).0@) == name
}

/// `name` is a word of `all` with the value `value`.
spec fn has_word(all: Seq<(&'static str, &'static str)>, name: Seq<u8>, value: Seq<u8>) -> bool {
    exists|i: int|
        0 <= i < all.len() && encode_utf8((#[trigger] all[i]).0@) == name && encode_utf8(all[i].1@)
            == value
}

/// **The table has each constant that the file states**, but those that the file says have no
/// value: a contract answers for each that its build's row has, so one that the row leaves out is
/// asked of nobody.
spec fn none_left_out(
    b: Binary,
    said: Seq<(Seq<u8>, u64)>,
    words: Seq<(Seq<u8>, Seq<u8>)>,
) -> bool {
    &&& forall|i: int|
        0 <= i < said.len() ==> has_number(b.consts@, (#[trigger] said[i]).0) || has_number(
            b.tune@,
            said[i].0,
        )
    &&& forall|i: int|
        0 <= i < words.len() ==> has_word(b.texts@, (#[trigger] words[i]).0, words[i].1)
}

/// The value of the first constant `name` of `all`, from place `i` on.
spec fn value_at(all: Seq<(&'static str, usize)>, name: Seq<char>, i: int) -> Option<usize>
    decreases all.len() - i,
{
    if i < 0 || i >= all.len() {
        None
    } else if all[i].0@ == name {
        Some(all[i].1)
    } else {
        value_at(all, name, i + 1)
    }
}

/// The value of constant `name` of build `b`, as a contract looks it up.
spec fn value_of(b: Binary, name: Seq<char>) -> Option<usize> {
    match value_at(b.consts@, name, 0) {
        Some(n) => Some(n),
        None => value_at(b.tune@, name, 0),
    }
}

/// The rows that a list picks build `b` for, by the constants that the table names: more than the
/// first, up to the second.
spec fn rows_of(b: Binary) -> Option<(int, int)> {
    let n = b.picks@.len();
    if n == 1 {
        match value_of(b, b.picks@[0]@) {
            Some(x) => Some((x - 1, x as int)),
            None => None,
        }
    } else if n == 2 {
        match (value_of(b, b.picks@[0]@), value_of(b, b.picks@[1]@)) {
            (Some(x), Some(y)) => Some((x as int, y as int)),
            _ => None,
        }
    } else {
        None
    }
}

/// A list picks build `b` for the rows `said`.
spec fn rows_agree(b: Binary, said: Option<(u64, u64)>) -> bool {
    match (rows_of(b), said) {
        (Some(x), Some(y)) => x.0 == y.0 && x.1 == y.1,
        _ => false,
    }
}

/// Every digest that the card has for build `build` is `digest`, and it has one.
spec fn digest_agrees(codes: Seq<CardCode>, build: Seq<char>, digest: Seq<u8>) -> bool {
    &&& exists|i: int| 0 <= i < codes.len() && (#[trigger] codes[i]).0@ == build
    &&& forall|i: int|
        0 <= i < codes.len() && (#[trigger] codes[i]).0@ == build ==> codes[i].1@ == digest
}

/// **The table's build `b` is the one of the files `f`**: its name, block, arguments, every
/// constant that it has, its call and its digest; and where the text names a list, `each`, the rows
/// that it is for. Of a code object the table has every constant that the files state; what a
/// library call is, its lines say, and a constant of it that says nothing is left out.
pub closed spec fn build_agrees(
    b: Binary,
    each: bool,
    codes: Seq<CardCode>,
    typed: Seq<TypedConst>,
    f: BuildFacts,
) -> bool {
    let said = consts_view(f.said.consts@);
    &&& encode_utf8(b.entry@) == f.said.entry@
    &&& forall|i: int| 0 <= i < 3 ==> #[trigger] b.block@[i] as int == f.said.block@[i] as int
    &&& b.params@.len() == f.said.slots@.len() && forall|i: int|
        0 <= i < b.params@.len() ==> slot_agrees(#[trigger] b.params@[i], f.said.slots@[i]@)
    &&& consts_agree(typed, b.entry@, b.consts@, said) && consts_agree(
        typed,
        b.entry@,
        b.tune@,
        said,
    )
    &&& words_agree(b.texts@, words_view(f.said.words@))
    &&& f.said.kernel ==> none_left_out(b, said, words_view(f.said.words@))
    &&& each ==> rows_agree(b, f.said.rows)
    &&& (b.call is Code) == f.said.kernel && !(b.call is Collective)
    &&& digest_agrees(codes, b.entry@, f.digest@)
}

/// Whether the bytes of `a` are `b`.
fn is_name(a: &str, b: &[u8]) -> (r: bool)
    ensures
        r == (encode_utf8(a@) == b@),
{
    same(a.as_bytes(), b)
}

/// Whether two texts are the same.
fn is_text(a: &str, b: &str) -> (r: bool)
    ensures
        r == (a@ == b@),
{
    let r = same(a.as_bytes(), b.as_bytes());
    proof {
        vstd::utf8::encode_utf8_decode_utf8(a@);
        vstd::utf8::encode_utf8_decode_utf8(b@);
    }
    r
}

/// `width_of`, computed.
fn width(kind: &BinaryParamKind) -> (r: u8)
    ensures
        r == width_of(*kind),
{
    match kind {
        BinaryParamKind::Bool => 1,
        BinaryParamKind::I32 | BinaryParamKind::U32 | BinaryParamKind::F32Bits => 4,
        BinaryParamKind::Opaque { .. } => 0,
        _ => 8,
    }
}

/// `most_of`, computed.
fn most(kind: &BinaryParamKind) -> (r: u64)
    ensures
        r == most_of(*kind),
{
    match kind {
        BinaryParamKind::I32 => 0x7FFF_FFFF,
        BinaryParamKind::U32 => 0xFFFF_FFFF,
        BinaryParamKind::I64 | BinaryParamKind::U64 => 0x7FFF_FFFF_FFFF_FFFF,
        _ => 0,
    }
}

fn check_slot(p: &BinaryParam, s: &SlotSaid) -> (r: bool)
    ensures
        r == slot_agrees(*p, s@),
{
    is_name(p.name, s.name.as_slice()) && width(&p.kind) == s.width && most(&p.kind) == s.most
        && p.range32 == s.range32 && p.multiple_of == s.multiple_of
}

/// `is_typed`, computed.
fn check_typed(typed: &[TypedConst], build: &str, name: &str, v: usize) -> (r: bool)
    ensures
        r ==> is_typed(typed@, build@, name@, v),
{
    let mut i: usize = 0;
    while i < typed.len()
        invariant
            i <= typed@.len(),
        decreases typed@.len() - i,
    {
        let t = &typed[i];
        if t.2 == v && is_text(t.0, build) && is_text(t.1, name) {
            assert(typed@[i as int].0@ == build@);
            return true;
        }
        i += 1;
    }
    false
}

/// `consts_agree`, computed.
///
/// # Errors
/// The place of the first that differs.
fn check_consts(
    all: &[(&'static str, usize)],
    typed: &[TypedConst],
    build: &str,
    said: &BuildSaid,
) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> consts_agree(typed@, build@, all@, consts_view(said.consts@)),
        r matches Err(i) ==> i < all@.len(),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int|
                0 <= j < i ==> const_agrees(
                    typed@,
                    build@,
                    #[trigger] all@[j],
                    consts_view(said.consts@),
                ),
        decreases all@.len() - i,
    {
        let c = all[i];
        let same = match const_of(said.consts.as_slice(), c.0.as_bytes()) {
            Some(n) => c.1 as u64 == n,
            None => check_typed(typed, build, c.0, c.1),
        };
        if !same {
            return Err(i);
        }
        assert(const_agrees(typed@, build@, all@[i as int], consts_view(said.consts@)));
        i += 1;
    }
    Ok(())
}

/// `words_agree`, computed.
///
/// # Errors
/// The place of the first that differs.
fn check_words(all: &[(&'static str, &'static str)], said: &BuildSaid) -> (r: Result<(), usize>)
    ensures
        r is Ok ==> words_agree(all@, words_view(said.words@)),
        r matches Err(i) ==> i < all@.len(),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int|
                0 <= j < i ==> words_view(said.words@).contains(
                    (encode_utf8((#[trigger] all@[j]).0@), encode_utf8(all@[j].1@)),
                ),
        decreases all@.len() - i,
    {
        let c = all[i];
        let mut found = false;
        let mut k: usize = 0;
        while k < said.words.len()
            invariant
                k <= said.words@.len() && c == all@[i as int],
                found ==> words_view(said.words@).contains((encode_utf8(c.0@), encode_utf8(c.1@))),
            decreases said.words@.len() - k,
        {
            let w = &said.words[k];
            if is_name(c.0, w.name.as_slice()) && is_name(c.1, w.value.as_slice()) {
                proof {
                    lemma_views_at(said.consts@, said.words@);
                    assert(words_view(said.words@)[k as int] == w@);
                }
                found = true;
                break;
            }
            k += 1;
        }
        if !found {
            return Err(i);
        }
        i += 1;
    }
    Ok(())
}

/// `has_number`, computed.
fn find_number(all: &[(&'static str, usize)], name: &[u8]) -> (r: bool)
    ensures
        r ==> has_number(all@, name@),
{
    let mut i: usize = 0;
    while i < all.len()
        decreases all@.len() - i,
    {
        if is_name(all[i].0, name) {
            assert(encode_utf8(all@[i as int].0@) == name@);
            return true;
        }
        i += 1;
    }
    false
}

/// `has_word`, computed.
fn find_word(all: &[(&'static str, &'static str)], name: &[u8], value: &[u8]) -> (r: bool)
    ensures
        r ==> has_word(all@, name@, value@),
{
    let mut i: usize = 0;
    while i < all.len()
        decreases all@.len() - i,
    {
        if is_name(all[i].0, name) && is_name(all[i].1, value) {
            assert(encode_utf8(all@[i as int].0@) == name@);
            return true;
        }
        i += 1;
    }
    false
}

/// `none_left_out`, computed.
fn check_none_left_out(b: &Binary, said: &BuildSaid) -> (r: bool)
    ensures
        r ==> none_left_out(*b, consts_view(said.consts@), words_view(said.words@)),
{
    proof {
        lemma_views_at(said.consts@, said.words@);
    }
    let ghost (cs, ws) = (consts_view(said.consts@), words_view(said.words@));
    let mut i: usize = 0;
    while i < said.consts.len()
        invariant
            i <= said.consts@.len() == cs.len(),
            forall|j: int| 0 <= j < cs.len() ==> #[trigger] cs[j] == said.consts@[j]@,
            forall|j: int|
                0 <= j < i ==> has_number(b.consts@, (#[trigger] cs[j]).0) || has_number(
                    b.tune@,
                    cs[j].0,
                ),
        decreases said.consts@.len() - i,
    {
        let name = said.consts[i].name.as_slice();
        assert(cs[i as int] == said.consts@[i as int]@);
        if !find_number(b.consts, name) && !find_number(b.tune, name) {
            return false;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < said.words.len()
        invariant
            i <= said.words@.len() == ws.len(),
            forall|j: int| 0 <= j < ws.len() ==> #[trigger] ws[j] == said.words@[j]@,
            forall|j: int| 0 <= j < i ==> has_word(b.texts@, (#[trigger] ws[j]).0, ws[j].1),
        decreases said.words@.len() - i,
    {
        let w = &said.words[i];
        assert(ws[i as int] == said.words@[i as int]@);
        if !find_word(b.texts, w.name.as_slice(), w.value.as_slice()) {
            return false;
        }
        i += 1;
    }
    true
}

/// `value_at` from the first place on, computed.
fn find_value(all: &[(&'static str, usize)], name: &str) -> (r: Option<usize>)
    ensures
        r == value_at(all@, name@, 0),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            value_at(all@, name@, 0) == value_at(all@, name@, i as int),
        decreases all@.len() - i,
    {
        if is_text(all[i].0, name) {
            return Some(all[i].1);
        }
        i += 1;
    }
    None
}

/// `value_of`, computed.
fn value(b: &Binary, name: &str) -> (r: Option<usize>)
    ensures
        r == value_of(*b, name@),
{
    match find_value(b.consts, name) {
        Some(n) => Some(n),
        None => find_value(b.tune, name),
    }
}

/// `rows_agree`, computed.
fn check_rows(b: &Binary, said: Option<(u64, u64)>) -> (r: bool)
    ensures
        r == rows_agree(*b, said),
{
    let Some((low, high)) = said else {
        return false;
    };
    match b.picks.len() {
        1 => match value(b, b.picks[0]) {
            Some(x) => x > 0 && (x - 1) as u64 == low && x as u64 == high,
            None => false,
        },
        2 => match (value(b, b.picks[0]), value(b, b.picks[1])) {
            (Some(x), Some(y)) => x as u64 == low && y as u64 == high,
            _ => false,
        },
        _ => false,
    }
}

fn check_digest(codes: &[CardCode], build: &str, digest: &[u8; 32]) -> (r: bool)
    ensures
        r ==> digest_agrees(codes@, build@, digest@),
{
    let mut found = false;
    let mut i: usize = 0;
    while i < codes.len()
        invariant
            i <= codes@.len(),
            found ==> exists|j: int| 0 <= j < i && (#[trigger] codes@[j]).0@ == build@,
            forall|j: int|
                0 <= j < i && (#[trigger] codes@[j]).0@ == build@ ==> codes@[j].1@ == digest@,
        decreases codes@.len() - i,
    {
        if is_text(codes[i].0, build) {
            if !same(codes[i].1.as_slice(), digest.as_slice()) {
                return false;
            }
            assert(codes@[i as int].0@ == build@);
            found = true;
        }
        i += 1;
    }
    found
}

/// **Whether the table's build `b` is the one of the files `f`** (`build_agrees`). `codes` are the
/// digests of the card, `typed` its typed constants, `each` whether the text names a list. The
/// caller looks for the files by the build's name, so a build of another name is refused as `Call`.
///
/// # Errors
/// The first field that differs.
pub fn check_build(
    b: &Binary,
    each: bool,
    codes: &[CardCode],
    typed: &[TypedConst],
    f: &BuildFacts,
) -> (r: Result<(), TableField>)
    ensures
        r is Ok ==> build_agrees(*b, each, codes@, typed@, *f),
{
    let kernel = matches!(b.call, BinaryCall::Code);
    if !is_name(b.entry, f.said.entry.as_slice()) || kernel != f.said.kernel
        || matches!(
        b.call,
        BinaryCall::Collective(_)
    ) {
        return Err(TableField::Call);
    }
    if b.block[0] as u64 != f.said.block[0] || b.block[1] as u64 != f.said.block[1]
        || b.block[2] as u64 != f.said.block[2] {
        return Err(TableField::Block);
    }
    if b.params.len() != f.said.slots.len() {
        return Err(TableField::Slots);
    }
    let mut i: usize = 0;
    while i < b.params.len()
        invariant
            i <= b.params@.len() == f.said.slots@.len(),
            forall|j: int| 0 <= j < i ==> slot_agrees(#[trigger] b.params@[j], f.said.slots@[j]@),
        decreases b.params@.len() - i,
    {
        if !check_slot(&b.params[i], &f.said.slots[i]) {
            return Err(TableField::Slot(i));
        }
        i += 1;
    }
    if let Err(i) = check_consts(b.consts, typed, b.entry, &f.said) {
        return Err(TableField::Constant(i));
    }
    if let Err(i) = check_consts(b.tune, typed, b.entry, &f.said) {
        return Err(TableField::Constant(b.consts.len().saturating_add(i)));
    }
    if let Err(i) = check_words(b.texts, &f.said) {
        return Err(TableField::Word(i));
    }
    if f.said.kernel && !check_none_left_out(b, &f.said) {
        return Err(TableField::LeftOut);
    }
    if each && !check_rows(b, f.said.rows) {
        return Err(TableField::Rows);
    }
    if !check_digest(codes, b.entry, &f.digest) {
        return Err(TableField::Digest);
    }
    Ok(())
}

// ---------------------------------------------------------------- A plan
/// A launch of a contract of `d` that runs a build of the card names the code `digest`. A copy
/// between GPUs and work on a host need no declaration (`launch_exempt`): each names a digest of
/// its own, and no build of the card.
spec fn is_launched(d: DeploymentData, digest: Seq<u8>) -> bool {
    exists|c: int, e: int, l: int|
        0 <= c < d.contracts@.len() && 0 <= e < d.contracts@[c].events@.len() && 0 <= l
            < d.contracts@[c].events@[e].launches@.len() && !launch_exempt(
            d.devices@,
            d.contracts@[c].events@[e].launches@[l],
        ) && (#[trigger] d.contracts@[c].events@[e].launches@[l]).digest@ == digest
}

/// The card has for build `build` a digest that a launch of `d` names. Each launch of a declared
/// contract names the digest of its build (`runs_its_code`), so every build that `d` runs is one of
/// these.
spec fn is_reached(codes: Seq<CardCode>, build: Seq<char>, d: DeploymentData) -> bool {
    exists|i: int|
        0 <= i < codes.len() && (#[trigger] codes[i]).0@ == build && is_launched(d, codes[i].1@)
}

// ---------------------------------------------------------------- The build that a text names
/// The byte `c` as a constant's name has it: a small letter as a capital.
spec fn capital(c: u8) -> u8 {
    if 97 <= c <= 122 {
        (c - 32) as u8
    } else {
        c
    }
}

/// `capital`, computed.
fn as_capital(c: u8) -> (r: u8)
    ensures
        r == capital(c),
{
    match c {
        97..=122 => c - 32,
        _ => c,
    }
}

/// `path` ends with the word `name`: it is it, or has a space before it.
spec fn ends_with_word(path: Seq<u8>, name: Seq<u8>) -> bool {
    let n = path.len() - name.len();
    n >= 0 && path.skip(n) == name && (n == 0 || path[n - 1] == 32)
}

/// The constant of build `entry`, by its name: the build's own in capitals.
spec fn constant_of(entry: Seq<u8>) -> Seq<u8> {
    entry.map_values(|c: u8| capital(c))
}

/// How many of the last bytes of a library product's name say its library: `_` and eight more.
spec fn library_tail() -> int {
    9
}

/// The build `entry` is named after the list `list`: `<list>_m<rows>_<library>`, with eight bytes
/// for the library.
spec fn is_of_list(list: Seq<u8>, entry: Seq<u8>) -> bool {
    let (c, from) = (constant_of(entry), list.len() + 2);
    let to = c.len() - library_tail();
    &&& from < to && c.take(from as int) == list.push(95).push(77) && c[to] == 95
    &&& forall|i: int| from <= i < to ==> 48 <= #[trigger] c[i] <= 57
}

/// `path` ends with the name of a list that the build `entry` is named after.
spec fn names_list_of(path: Seq<u8>, entry: Seq<u8>) -> bool {
    exists|list: Seq<u8>| #[trigger] is_of_list(list, entry) && ends_with_word(path, list)
}

/// `list` is such a name.
proof fn lemma_names_list(path: Seq<u8>, list: Seq<u8>, entry: Seq<u8>)
    requires
        ends_with_word(path, list) && is_of_list(list, entry),
    ensures
        names_list_of(path, entry),
{
}

/// **Build `b` is what the text of entry `g` names**: the path in the text ends with the build's
/// own name, or, for a list, with a name that the build is named after or that the trusted list
/// joins with it. A table that has under one build's name the row of another, right in every field,
/// is refused by this alone.
spec fn is_named(g: NamedBuilds, b: Binary, listed: Seq<ListedBuild>) -> bool {
    let (path, entry) = (encode_utf8(g.said@), encode_utf8(b.entry@));
    if !g.each {
        ends_with_word(path, constant_of(entry))
    } else {
        ||| names_list_of(path, entry)
        ||| exists|i: int|
            0 <= i < listed.len() && (#[trigger] listed[i]).1@ == b.entry@ && ends_with_word(
                path,
                encode_utf8(listed[i].0@),
            )
    }
}

fn check_word(path: &[u8], name: &[u8], capitals: bool) -> (r: bool)
    ensures
        r ==> ends_with_word(
            path@,
            if capitals {
                constant_of(name@)
            } else {
                name@
            },
        ),
{
    if name.len() > path.len() {
        return false;
    }
    let n = path.len() - name.len();
    if n > 0 && path[n - 1] != 32 {
        return false;
    }
    let ghost want = if capitals {
        constant_of(name@)
    } else {
        name@
    };
    let mut i: usize = 0;
    while i < name.len()
        invariant
            i <= name@.len() && n + name@.len() == path@.len() <= usize::MAX && want.len()
                == name@.len(),
            want == if capitals {
                constant_of(name@)
            } else {
                name@
            },
            forall|j: int| 0 <= j < i ==> path@[n + j] == #[trigger] want[j],
        decreases name@.len() - i,
    {
        let c = name[i];
        let c = if capitals {
            as_capital(c)
        } else {
            c
        };
        assert(c == want[i as int]);
        if path[n + i] != c {
            return false;
        }
        i += 1;
    }
    assert(path@.skip(n as int) =~= want);
    true
}

fn check_of_list(list: &[u8], entry: &[u8]) -> (r: bool)
    ensures
        r ==> is_of_list(list@, entry@),
{
    if entry.len() < 9 || entry.len() - 9 <= list.len() || entry.len() - 9 - list.len() <= 2 {
        return false;
    }
    let (from, to) = (list.len() + 2, entry.len() - 9);
    let ghost c = constant_of(entry@);
    if entry[from - 2] != 95 || (entry[from - 1] != 109 && entry[from - 1] != 77) || entry[to]
        != 95 {
        return false;
    }
    let mut i: usize = 0;
    while i < list.len()
        invariant
            i <= list@.len() < entry@.len() && c == constant_of(entry@),
            forall|j: int| 0 <= j < i ==> #[trigger] c[j] == list@[j],
        decreases list@.len() - i,
    {
        let x = entry[i];
        let x = as_capital(x);
        assert(x == c[i as int]);
        if x != list[i] {
            return false;
        }
        i += 1;
    }
    let mut i = from;
    while i < to
        invariant
            from <= i <= to < entry@.len() && c == constant_of(entry@),
            forall|j: int| from <= j < i ==> 48 <= #[trigger] c[j] <= 57,
        decreases to - i,
    {
        if entry[i] < 48 || entry[i] > 57 {
            return false;
        }
        assert(c[i as int] == entry@[i as int]);
        i += 1;
    }
    assert(c.take(from as int) =~= list@.push(95).push(77));
    true
}

/// Where the last word of `path` begins.
fn last_word(path: &[u8]) -> (n: usize)
    ensures
        n <= path@.len() && ends_with_word(path@, path@.skip(n as int)),
{
    let mut n = path.len();
    while n > 0 && path[n - 1] != 32
        invariant
            n <= path@.len(),
        decreases n,
    {
        n -= 1;
    }
    assert(path@.skip(path@.len() - path@.skip(n as int).len()) =~= path@.skip(n as int));
    n
}

/// `is_named`, computed.
fn check_named(g: &NamedBuilds, b: &Binary, listed: &[ListedBuild]) -> (r: bool)
    ensures
        r ==> is_named(*g, *b, listed@),
{
    let (path, entry) = (g.said.as_bytes(), b.entry.as_bytes());
    if !g.each {
        return check_word(path, entry, true);
    }
    let n = last_word(path);
    let list = slice_subrange(path, n, path.len());
    assert(list@ =~= path@.skip(n as int));
    if check_of_list(list, entry) {
        proof {
            lemma_names_list(path@, list@, entry@);
            assert(path@ == encode_utf8(g.said@) && entry@ == encode_utf8(b.entry@));
            assert(g.each);
        }
        return true;
    }
    let mut i: usize = 0;
    while i < listed.len()
        invariant
            i <= listed@.len() && path@ == encode_utf8(g.said@) && g.each,
        decreases listed@.len() - i,
    {
        if is_text(listed[i].1, b.entry) && check_word(path, listed[i].0.as_bytes(), false) {
            assert(listed@[i as int].1@ == b.entry@);
            return true;
        }
        i += 1;
    }
    false
}

/// Build `b` is a collective of the trusted list, with the digest that stands there.
spec fn is_unfiled_collective(b: Binary, codes: Seq<CardCode>, unfiled: Seq<CardCode>) -> bool {
    b.call is Collective && exists|i: int|
        0 <= i < unfiled.len() && (#[trigger] unfiled[i]).0@ == b.entry@ && digest_agrees(
            codes,
            b.entry@,
            unfiled[i].1@,
        )
}

/// **Build `b` of the card is judged**: it is the one that some of the files `fs` say, or a
/// collective of the trusted list.
spec fn is_judged(b: Binary, each: bool, card: KernelCard, fs: Seq<BuildFacts>) -> bool {
    ||| is_unfiled_collective(b, card.codes@, card.collectives@)
    ||| exists|f: int|
        0 <= f < fs.len() && build_agrees(b, each, card.codes@, card.typed@, #[trigger] fs[f])
}

/// Each build of `g`, those of one row of a contract, that `d` reaches is the one that the text
/// names there, and is judged.
spec fn entry_judged(
    g: NamedBuilds,
    card: KernelCard,
    fs: Seq<BuildFacts>,
    d: DeploymentData,
) -> bool {
    forall|m: int|
        0 <= m < g.all@.len() && is_reached(card.codes@, (#[trigger] g.all@[m]).entry@, d)
            ==> is_named(g, *g.all@[m], card.listed@) && is_judged(*g.all@[m], g.each, card, fs)
}

/// So of each row of a contract.
spec fn kernel_judged(
    k: Seq<NamedBuilds>,
    card: KernelCard,
    fs: Seq<BuildFacts>,
    d: DeploymentData,
) -> bool {
    forall|g: int| 0 <= g < k.len() ==> entry_judged(#[trigger] k[g], card, fs, d)
}

/// Some contract of the card names build `build`.
spec fn is_of_card(card: KernelCard, build: Seq<char>) -> bool {
    exists|k: int, g: int, m: int|
        0 <= k < card.builds@.len() && 0 <= g < card.builds@[k]@.len() && 0 <= m
            < card.builds@[k]@[g].all@.len() && (#[trigger] card.builds@[k]@[g].all@[m]).entry@
            == build
}

/// Build `build` is a collective of the trusted list: a start judges nothing of its row.
spec fn is_listed_collective(card: KernelCard, build: Seq<char>) -> bool {
    exists|i: int| 0 <= i < card.collectives@.len() && (#[trigger] card.collectives@[i]).0@ == build
}

/// The card has the digest `x` for a build that some contract of it names, and so is each other
/// build that has it, but for collectives: of two builds of one code a launch says not which it is,
/// so a contract that is left out is seen though another names the same code.
spec fn is_declared(card: KernelCard, x: Seq<u8>) -> bool {
    &&& exists|i: int|
        0 <= i < card.codes@.len() && (#[trigger] card.codes@[i]).1@ == x && is_of_card(
            card,
            card.codes@[i].0@,
        )
    &&& forall|i: int|
        0 <= i < card.codes@.len() && (#[trigger] card.codes@[i]).1@ == x ==> is_of_card(
            card,
            card.codes@[i].0@,
        ) || is_listed_collective(card, card.codes@[i].0@)
}

/// **Every build of the card that a launch of `d` names by its digest is judged**, and each launch
/// of `d` names one: the declarations that `d` uses read no number of a build that its files do not
/// state, but for the trusted lists. Nothing is said of a build that `d` does not reach.
pub closed spec fn plan_judged(card: KernelCard, fs: Seq<BuildFacts>, d: DeploymentData) -> bool {
    &&& forall|k: int|
        0 <= k < card.builds@.len() ==> kernel_judged(#[trigger] card.builds@[k]@, card, fs, d)
    &&& forall|x: Seq<u8>| #[trigger] is_launched(d, x) ==> is_declared(card, x)
}

/// A build that a plan reaches and that is not judged.
#[derive(Clone, Debug)]
pub struct TableRefused {
    /// The build.
    pub build: String,
    /// What its table has otherwise than its files. `None`: no file and no trusted list says
    /// anything of it.
    pub field: Option<TableField>,
}

/// A digest that a launch names.
struct LaunchCode {
    digest: Vec<u8>,
}

/// `all` has the digest of each of the first launches: those of the contracts before `c`, of its
/// events before `e` and of that event's launches before `l`.
spec fn has_first(all: Seq<LaunchCode>, d: DeploymentData, c: int, e: int, l: int) -> bool {
    forall|x: int, y: int, z: int|
        0 <= x < d.contracts@.len() && 0 <= y < d.contracts@[x].events@.len() && 0 <= z
            < d.contracts@[x].events@[y].launches@.len() && (x < c || x == c && (y < e || y == e
            && z < l)) && !launch_exempt(d.devices@, d.contracts@[x].events@[y].launches@[z])
            ==> has_digest(all, (#[trigger] d.contracts@[x].events@[y].launches@[z]).digest@)
}

/// `all` has the bytes `x`.
spec fn has_digest(all: Seq<LaunchCode>, x: Seq<u8>) -> bool {
    exists|i: int| 0 <= i < all.len() && (#[trigger] all[i]).digest@ == x
}

fn find_digest(all: &[LaunchCode], x: &[u8]) -> (r: bool)
    ensures
        r == has_digest(all@, x@),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] all@[j]).digest@ != x@,
        decreases all@.len() - i,
    {
        if same(all[i].digest.as_slice(), x) {
            return true;
        }
        i += 1;
    }
    false
}

/// A list that stayed as it was, or got the digest `x` behind it, has every digest that it had; and
/// `x`, if it had it or got it.
proof fn lemma_digests_kept(was: Seq<LaunchCode>, now: Seq<LaunchCode>, x: Seq<u8>)
    requires
        now == was && has_digest(was, x) || now.len() == was.len() + 1 && now.drop_last() == was
            && now.last().digest@ == x,
    ensures
        has_digest(now, x),
        forall|y: Seq<u8>| #[trigger] has_digest(was, y) ==> has_digest(now, y),
{
    if now != was {
        assert(now[was.len() as int].digest@ == x);
        assert forall|y: Seq<u8>| #[trigger] has_digest(was, y) implies has_digest(now, y) by {
            let i = choose|i: int| 0 <= i < was.len() && (#[trigger] was[i]).digest@ == y;
            assert(now[i] == now.drop_last()[i]);
        }
    }
}

/// The digests that the launches of `d` name which run a build of the card, each once.
fn digests_of(d: &DeploymentData) -> (r: Vec<LaunchCode>)
    ensures
        forall|x: Seq<u8>| is_launched(*d, x) ==> #[trigger] has_digest(r@, x),
{
    let mut out: Vec<LaunchCode> = Vec::new();
    let mut c: usize = 0;
    while c < d.contracts.len()
        invariant
            c <= d.contracts@.len(),
            has_first(out@, *d, c as int, 0, 0),
        decreases d.contracts@.len() - c,
    {
        let k = &d.contracts[c];
        let mut e: usize = 0;
        while e < k.events.len()
            invariant
                c < d.contracts@.len() && *k == d.contracts@[c as int],
                e <= k.events@.len(),
                has_first(out@, *d, c as int, e as int, 0),
            decreases k.events@.len() - e,
        {
            let v = &k.events[e];
            let mut l: usize = 0;
            while l < v.launches.len()
                invariant
                    c < d.contracts@.len() && *k == d.contracts@[c as int],
                    e < k.events@.len() && *v == k.events@[e as int],
                    l <= v.launches@.len(),
                    has_first(out@, *d, c as int, e as int, l as int),
                decreases v.launches@.len() - l,
            {
                let x = v.launches[l].digest.as_slice();
                if !check_launch_exempt(d.devices.as_slice(), &v.launches[l]) {
                    let ghost was = out@;
                    if !find_digest(out.as_slice(), x) {
                        out.push(LaunchCode { digest: slice_to_vec(x) });
                        assert(out@.drop_last() =~= was);
                    }
                    proof {
                        lemma_digests_kept(was, out@, x@);
                    }
                }
                l += 1;
            }
            e += 1;
        }
        c += 1;
    }
    out
}

/// For each code of the card whether a launch names it, by the digests `all` that the launches of
/// `d` name; one that a launch names is never left out.
fn reached_codes(codes: &[CardCode], all: &[LaunchCode], Ghost(d): Ghost<DeploymentData>) -> (r:
    Vec<bool>)
    requires
        forall|x: Seq<u8>| is_launched(d, x) ==> #[trigger] has_digest(all@, x),
    ensures
        r@.len() == codes@.len(),
        forall|i: int| 0 <= i < codes@.len() && is_launched(d, (#[trigger] codes@[i]).1@) ==> r@[i],
{
    let mut out: Vec<bool> = Vec::new();
    let mut i: usize = 0;
    while i < codes.len()
        invariant
            i <= codes@.len() && out@.len() == i,
            forall|x: Seq<u8>| is_launched(d, x) ==> #[trigger] has_digest(all@, x),
            forall|j: int| 0 <= j < i && is_launched(d, (#[trigger] codes@[j]).1@) ==> out@[j],
        decreases codes@.len() - i,
    {
        out.push(find_digest(all, codes[i].1.as_slice()));
        i += 1;
    }
    out
}

/// `is_of_card`, computed.
fn find_build(card: &KernelCard, build: &str) -> (r: bool)
    ensures
        r ==> is_of_card(*card, build@),
{
    let mut k: usize = 0;
    while k < card.builds.len()
        invariant
            k <= card.builds@.len(),
        decreases card.builds@.len() - k,
    {
        let rows = card.builds[k];
        let mut g: usize = 0;
        while g < rows.len()
            invariant
                k < card.builds@.len() && rows@ == card.builds@[k as int]@ && g <= rows@.len(),
            decreases rows@.len() - g,
        {
            let all = rows[g].all;
            let mut m: usize = 0;
            while m < all.len()
                invariant
                    k < card.builds@.len() && rows@ == card.builds@[k as int]@ && g < rows@.len(),
                    all@ == rows@[g as int].all@ && m <= all@.len(),
                decreases all@.len() - m,
            {
                if is_text(all[m].entry, build) {
                    assert(card.builds@[k as int]@[g as int].all@[m as int].entry@ == build@);
                    return true;
                }
                m += 1;
            }
            g += 1;
        }
        k += 1;
    }
    false
}

/// `is_listed_collective`, computed.
fn find_collective(card: &KernelCard, build: &str) -> (r: bool)
    ensures
        r ==> is_listed_collective(*card, build@),
{
    let mut i: usize = 0;
    while i < card.collectives.len()
        invariant
            i <= card.collectives@.len(),
        decreases card.collectives@.len() - i,
    {
        if is_text(card.collectives[i].0, build) {
            assert(card.collectives@[i as int].0@ == build@);
            return true;
        }
        i += 1;
    }
    false
}

/// Whether the digest `x` is declared (`is_declared`).
///
/// # Errors
/// The first build that has it and that no contract of the card names; "of no name" if no build has
/// it.
fn check_declared(card: &KernelCard, x: &[u8]) -> (r: Result<(), TableRefused>)
    ensures
        r is Ok ==> is_declared(*card, x@),
{
    let mut found = false;
    let mut build = "of no name".to_owned();
    let mut i: usize = 0;
    while i < card.codes.len()
        invariant
            i <= card.codes@.len(),
            found ==> exists|j: int|
                0 <= j < i && (#[trigger] card.codes@[j]).1@ == x@ && is_of_card(
                    *card,
                    card.codes@[j].0@,
                ),
            forall|j: int|
                0 <= j < i && (#[trigger] card.codes@[j]).1@ == x@ ==> is_of_card(
                    *card,
                    card.codes@[j].0@,
                ) || is_listed_collective(*card, card.codes@[j].0@),
        decreases card.codes@.len() - i,
    {
        if same(card.codes[i].1.as_slice(), x) {
            if find_build(card, card.codes[i].0) {
                assert(card.codes@[i as int].1@ == x@);
                found = true;
            } else {
                build = card.codes[i].0.to_owned();
                if !find_collective(card, card.codes[i].0) {
                    return Err(TableRefused { build, field: Some(TableField::Contract) });
                }
            }
        }
        i += 1;
    }
    if found {
        Ok(())
    } else {
        Err(TableRefused { build, field: Some(TableField::Contract) })
    }
}

/// Where each of `all` is declared and `all` has every digest that a launch of `d` names, each of
/// these is.
proof fn lemma_each_declared(card: KernelCard, all: Seq<LaunchCode>, d: DeploymentData)
    requires
        forall|x: Seq<u8>| is_launched(d, x) ==> #[trigger] has_digest(all, x),
        forall|j: int| 0 <= j < all.len() ==> is_declared(card, (#[trigger] all[j]).digest@),
    ensures
        forall|x: Seq<u8>| #[trigger] is_launched(d, x) ==> is_declared(card, x),
{
    assert forall|x: Seq<u8>| #[trigger] is_launched(d, x) implies is_declared(card, x) by {
        assert(has_digest(all, x));
        let j = choose|j: int| 0 <= j < all.len() && (#[trigger] all[j]).digest@ == x;
        assert(is_declared(card, all[j].digest@));
    }
}

/// Each digest that a launch of `d` names is declared; `all` are these digests.
fn check_launched(card: &KernelCard, all: &[LaunchCode], Ghost(d): Ghost<DeploymentData>) -> (r:
    Result<(), TableRefused>)
    requires
        forall|x: Seq<u8>| is_launched(d, x) ==> #[trigger] has_digest(all@, x),
    ensures
        r is Ok ==> forall|x: Seq<u8>| #[trigger] is_launched(d, x) ==> is_declared(*card, x),
{
    let mut i: usize = 0;
    while i < all.len()
        invariant
            i <= all@.len(),
            forall|j: int| 0 <= j < i ==> is_declared(*card, (#[trigger] all@[j]).digest@),
        decreases all@.len() - i,
    {
        check_declared(card, all[i].digest.as_slice())?;
        i += 1;
    }
    proof {
        lemma_each_declared(*card, all@, d);
    }
    Ok(())
}

/// Whether `d` may reach the build `build`: `false` only where it does not.
fn may_reach(
    codes: &[CardCode],
    reached: &[bool],
    build: &str,
    Ghost(d): Ghost<DeploymentData>,
) -> (r: bool)
    requires
        reached@.len() == codes@.len(),
        forall|i: int|
            0 <= i < codes@.len() && is_launched(d, (#[trigger] codes@[i]).1@) ==> reached@[i],
    ensures
        !r ==> !is_reached(codes@, build@, d),
{
    let mut i: usize = 0;
    while i < codes.len()
        invariant
            i <= codes@.len() == reached@.len(),
            forall|j: int| 0 <= j < i && (#[trigger] codes@[j]).0@ == build@ ==> !reached@[j],
        decreases codes@.len() - i,
    {
        if reached[i] && is_text(codes[i].0, build) {
            return true;
        }
        i += 1;
    }
    false
}

fn check_collective(b: &Binary, codes: &[CardCode], unfiled: &[CardCode]) -> (r: bool)
    ensures
        r ==> is_unfiled_collective(*b, codes@, unfiled@),
{
    if !matches!(b.call, BinaryCall::Collective(_)) {
        return false;
    }
    let mut i: usize = 0;
    while i < unfiled.len()
        invariant
            i <= unfiled@.len() && b.call is Collective,
        decreases unfiled@.len() - i,
    {
        if is_text(unfiled[i].0, b.entry) && check_digest(codes, b.entry, &unfiled[i].1) {
            assert(unfiled@[i as int].0@ == b.entry@);
            return true;
        }
        i += 1;
    }
    false
}

/// `is_judged`, computed. A build has one file, so the field that is named is that file's.
fn check_judged(b: &Binary, each: bool, card: &KernelCard, fs: &[BuildFacts]) -> (r: Result<
    (),
    TableRefused,
>)
    ensures
        r is Ok ==> is_judged(*b, each, *card, fs@),
{
    if check_collective(b, card.codes, card.collectives) {
        return Ok(());
    }
    let mut field: Option<TableField> = None;
    let mut f: usize = 0;
    while f < fs.len()
        invariant
            f <= fs@.len(),
        decreases fs@.len() - f,
    {
        if is_name(b.entry, fs[f].said.entry.as_slice()) {
            match check_build(b, each, card.codes, card.typed, &fs[f]) {
                Ok(()) => {
                    assert(build_agrees(*b, each, card.codes@, card.typed@, fs@[f as int]));
                    return Ok(());
                },
                Err(x) => field = Some(x),
            }
        }
        f += 1;
    }
    Err(TableRefused { build: b.entry.to_owned(), field })
}

/// `kernel_judged`, computed.
fn check_kernel(
    rows: &[NamedBuilds],
    card: &KernelCard,
    fs: &[BuildFacts],
    reached: &[bool],
    d: Ghost<DeploymentData>,
) -> (x: Result<(), TableRefused>)
    requires
        reached@.len() == card.codes@.len(),
        forall|i: int|
            0 <= i < card.codes@.len() && is_launched(d@, (#[trigger] card.codes@[i]).1@)
                ==> reached@[i],
    ensures
        x is Ok ==> kernel_judged(rows@, *card, fs@, d@),
{
    let mut g: usize = 0;
    while g < rows.len()
        invariant
            g <= rows@.len(),
            reached@.len() == card.codes@.len(),
            forall|i: int|
                0 <= i < card.codes@.len() && is_launched(d@, (#[trigger] card.codes@[i]).1@)
                    ==> reached@[i],
            forall|j: int| 0 <= j < g ==> entry_judged(#[trigger] rows@[j], *card, fs@, d@),
        decreases rows@.len() - g,
    {
        let all = rows[g].all;
        let mut m: usize = 0;
        while m < all.len()
            invariant
                g < rows@.len() && all@ == rows@[g as int].all@ && m <= all@.len(),
                reached@.len() == card.codes@.len(),
                forall|i: int|
                    0 <= i < card.codes@.len() && is_launched(d@, (#[trigger] card.codes@[i]).1@)
                        ==> reached@[i],
                forall|j: int|
                    0 <= j < m && is_reached(card.codes@, (#[trigger] all@[j]).entry@, d@)
                        ==> is_named(rows@[g as int], *all@[j], card.listed@) && is_judged(
                        *all@[j],
                        rows@[g as int].each,
                        *card,
                        fs@,
                    ),
            decreases all@.len() - m,
        {
            if may_reach(card.codes, reached, all[m].entry, d) {
                if !check_named(&rows[g], all[m], card.listed) {
                    let build = all[m].entry.to_owned();
                    return Err(TableRefused { build, field: Some(TableField::Name) });
                }
                check_judged(all[m], rows[g].each, card, fs)?;
            }
            m += 1;
        }
        g += 1;
    }
    Ok(())
}

/// **Whether every build that `d` reaches is judged** (`plan_judged`), by the files `fs` of the
/// builds that were opened.
///
/// # Errors
/// The first build that is not.
pub fn check_plan(card: &KernelCard, fs: &[BuildFacts], d: &DeploymentData) -> (r: Result<
    (),
    TableRefused,
>)
    ensures
        r is Ok ==> plan_judged(*card, fs@, *d),
{
    let all = digests_of(d);
    check_launched(card, all.as_slice(), Ghost(*d))?;
    let reached = reached_codes(card.codes, all.as_slice(), Ghost(*d));
    let mut k: usize = 0;
    while k < card.builds.len()
        invariant
            k <= card.builds@.len(),
            reached@.len() == card.codes@.len(),
            forall|x: Seq<u8>| #[trigger] is_launched(*d, x) ==> is_declared(*card, x),
            forall|i: int|
                0 <= i < card.codes@.len() && is_launched(*d, (#[trigger] card.codes@[i]).1@)
                    ==> reached@[i],
            forall|j: int|
                0 <= j < k ==> kernel_judged(#[trigger] card.builds@[j]@, *card, fs@, *d),
        decreases card.builds@.len() - k,
    {
        check_kernel(card.builds[k], card, fs, reached.as_slice(), Ghost(*d))?;
        k += 1;
    }
    Ok(())
}

/// The words of a refusal: the build, and what its table has otherwise than its files.
pub(crate) fn refused_words(x: TableRefused) -> String {
    let of = "the card's table of the build ".to_owned().concat(x.build.as_str());
    let (what, at) = match x.field {
        None => return of.concat(" is held by no manifest that was opened, and by no trusted list"),
        Some(TableField::Name) => ("names another build than the contract's text", None),
        Some(TableField::Call) => ("says another call or name", None),
        Some(TableField::Block) => ("says another block", None),
        Some(TableField::Slots) => ("says another number of arguments", None),
        Some(TableField::Rows) => ("says other rows", None),
        Some(TableField::Digest) => ("has another launch digest", None),
        Some(TableField::Contract) => {
            return of.concat(" is launched, and no contract of the card names it")
        },
        Some(TableField::Slot(i)) => ("differs in the argument ", Some(i)),
        Some(TableField::Constant(i)) => ("differs in the constant ", Some(i)),
        Some(TableField::Word(i)) => ("differs in the word ", Some(i)),
        Some(TableField::LeftOut) => {
            return of.concat(" leaves out a constant that its manifest states")
        },
    };
    let said = of.concat(" ").concat(what);
    let said = match at {
        Some(i) => said.concat(i.to_string().as_str()).concat(" (from 0)"),
        None => said,
    };
    said.concat(", and not what its manifest says")
}

} // verus!
