//! **A word that only the GPU has**, in this deployment: the two words of the block that say
//! whether a row takes its word on the GPU and from which entry, the port that reads it, and the
//! buffer that keeps the last record's output. Each term stands beside the plan data that denotes
//! it.
//!
//! | Where | What |
//! |---|---|
//! | word 10 of the block, `has` | 1 where the row takes its word on the GPU, else 0 |
//! | word 11, `src` | which kept output it takes: 0, the only one there is room for |
//! | buffer 4 | the sampled token, which stays there until the next record's sampler writes it |
//! | parameter 1, `prev` | how many outputs the last record left there: 0 or 1 |
use super::data::*;
#[cfg(verus_keep_ghost)]
use super::deploy::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{AtomicEvent, Port};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    no_pin, Affine, BufferId, Cell, DType, Linear, MemAssert, ParamId, TargetName, Var, View, Word,
    WordKind,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Terms
/// Word `at` of the block on the GPU, one word on for each row.
pub open spec fn feed_word(at: int) -> Word {
    Word { buffer: BufferId(3), index: term(at, 1, dim(0)), kind: WordKind::I32 }
}

/// `l + k * word`, of word `at` of the block.
pub open spec fn of_word(l: Linear, k: int, at: int) -> Affine {
    Affine { linear: l, words: seq![(k, feed_word(at))] }
}

/// The same as plan data.
pub fn word_term(l: LinearData, k: i64, at: i64) -> (r: AffineData)
    ensures
        r.den() == of_word(l.den(), k as int, at as int),
{
    let w = WordData {
        buffer: BufferIx(BLOCK),
        index: linear_one_term(at, 1, VarData::Dim(0)),
        kind: WordKindData::I32,
    };
    let r = AffineData { linear: l, words: vec![(k, w)] };
    proof {
        assert(r.den().words =~= seq![(k as int, feed_word(at as int))]);
    }
    r
}

/// The sampled token of the one row.
pub open spec fn token_word() -> Word {
    Word { buffer: BufferId(4), index: term(0, 1, dim(0)), kind: WordKind::I64 }
}

/// `c + k * token`.
pub open spec fn of_token(c: int, k: int) -> Affine {
    Affine { linear: num(c), words: seq![(k, token_word())] }
}

/// **What the sampler states of its token when it ends**: it is 0 or 1, one of the two that there
/// are. The session's startup asks it of a token that a later step takes on the GPU, so that the
/// token is there whatever the logits were.
pub open spec fn token_facts() -> Seq<MemAssert> {
    seq![row_says(Seq::empty(), of_token(0, 1)), row_says(Seq::empty(), of_token(1, -1))]
}

/// `of_token` as plan data.
fn token_term(c: i64, k: i64) -> (r: AffineData)
    ensures
        r.den() == of_token(c as int, k as int),
{
    let w = WordData {
        buffer: BufferIx(PICKED),
        index: linear_one_term(0, 1, VarData::Dim(0)),
        kind: WordKindData::I64,
    };
    let r = AffineData { linear: lin(c), words: vec![(k, w)] };
    proof {
        assert(r.den().words =~= seq![(k as int, token_word())]);
    }
    r
}

/// `token_facts` as plan data.
pub fn token_said() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == token_facts(),
{
    let (g0, g1): (Vec<AffineData>, Vec<AffineData>) = (vec![], vec![]);
    proof {
        assert(affines_den(g0@) =~= Seq::empty() && affines_den(g1@) =~= Seq::empty());
    }
    let r = vec![row_fact(g0, token_term(0, 1)), row_fact(g1, token_term(1, -1))];
    proof {
        assert(asserts_den(r@) =~= token_facts());
    }
    r
}

/// How many outputs the last record left.
pub open spec fn prev() -> Var {
    Var::Param(ParamId(1))
}

/// The guards of the lookup's kept port: `has >= 1`, `src >= 0` and `src < prev`, each written as a
/// term that is at least 0.
pub open spec fn feed_guards() -> Seq<Affine> {
    seq![of_word(num(-1), 1, 10), of_word(num(0), 1, 11), of_word(term(-1, 1, prev()), -1, 11)]
}

/// The first of them alone: `has >= 1`.
pub open spec fn fed_guard() -> Seq<Affine> {
    seq![of_word(num(-1), 1, 10)]
}

fn guard_fed() -> (r: AffineData)
    ensures
        r.den() == of_word(num(-1), 1, 10),
{
    word_term(lin(-1), 1, 10)
}

fn guard_below() -> (r: AffineData)
    ensures
        r.den() == of_word(term(-1, 1, prev()), -1, 11),
{
    word_term(linear_one_term(-1, 1, VarData::Param(ParamIx(1))), -1, 11)
}

fn fed_only() -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == fed_guard(),
{
    let r = vec![guard_fed()];
    proof {
        assert(affines_den(r@) =~= fed_guard());
    }
    r
}

fn guards() -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == feed_guards(),
{
    let r = vec![guard_fed(), word_term(lin(0), 1, 11), guard_below()];
    proof {
        assert(affines_den(r@) =~= feed_guards());
    }
    r
}

// ---------------------------------------------------------------- What is known of the two words
/// For the one row of the block: where every guard is at least 0, so is `conclusion`.
pub open spec fn row_says(guards: Seq<Affine>, conclusion: Affine) -> MemAssert {
    MemAssert::AllHold { rank: 1, bounds: seq![num(1)], guards, conclusion }
}

fn row_fact(guards: Vec<AffineData>, conclusion: AffineData) -> (r: AssertData)
    ensures
        r.den() == row_says(affines_den(guards@), conclusion.den()),
{
    let r = AssertData::AllHold { rank: 1, bounds: vec![lin(1)], guards, conclusion };
    proof {
        reveal(AssertData::den);
        assert(r.den()->AllHold_bounds =~= seq![num(1)]);
    }
    r
}

/// **What the upload states of the two words, and the lookup relies on**: `has` is 0 or 1; `src` is
/// a word; and where `has` is 1, `src` is an entry that there is room for, which is entry 0, and
/// one that the last record left.
pub open spec fn feed_facts() -> Seq<MemAssert> {
    seq![
        row_says(Seq::empty(), of_word(num(0), 1, 10)),
        row_says(Seq::empty(), of_word(num(1), -1, 10)),
        row_says(Seq::empty(), of_word(num(0x8000_0000), 1, 11)),
        row_says(fed_guard(), of_word(num(0), 1, 11)),
        row_says(fed_guard(), of_word(num(0), -1, 11)),
        row_says(fed_guard(), of_word(term(-1, 1, prev()), -1, 11)),
    ]
}

/// The same as plan data.
pub fn facts() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == feed_facts() && r@.len() == 6,
{
    let (g0, g1, g2): (Vec<AffineData>, Vec<AffineData>, Vec<AffineData>) = (
        vec![],
        vec![],
        vec![],
    );
    proof {
        assert(affines_den(g0@) =~= Seq::empty() && affines_den(g1@) =~= Seq::empty()
            && affines_den(g2@) =~= Seq::empty());
    }
    let r =
        vec![
        row_fact(g0, word_term(lin(0), 1, 10)),
        row_fact(g1, word_term(lin(1), -1, 10)),
        row_fact(g2, word_term(lin(0x8000_0000), 1, 11)),
        row_fact(fed_only(), word_term(lin(0), 1, 11)),
        row_fact(fed_only(), word_term(lin(0), -1, 11)),
        row_fact(fed_only(), guard_below()),
    ];
    proof {
        assert(asserts_den(r@) =~= feed_facts());
    }
    r
}

/// `c + k * prev` is at least 0.
pub open spec fn prev_bounded(c: int, k: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 0,
        bounds: Seq::empty(),
        guards: Seq::empty(),
        conclusion: plain(term(c, k, prev())),
    }
}

/// The same as plan data.
fn prev_bound(c: i64, k: i64) -> (r: AssertData)
    ensures
        r.den() == prev_bounded(c as int, k as int),
{
    let r = AssertData::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: aff(linear_one_term(c, k, VarData::Param(ParamIx(1)))),
    };
    proof {
        reveal(AssertData::den);
        assert(r.den()->AllHold_bounds =~= Seq::empty());
        assert(r.den()->AllHold_guards =~= Seq::empty());
    }
    r
}

/// What the lookup relies on beside its rows' bounds: the two words' facts, and that `prev` is 0
/// or 1.
pub open spec fn look_facts() -> Seq<MemAssert> {
    feed_facts() + seq![prev_bounded(0, 1), prev_bounded(1, -1)]
}

/// The same as plan data.
pub fn relied() -> (r: Vec<AssertData>)
    ensures
        asserts_den(r@) == look_facts() && r@.len() == 8,
{
    let mut r = facts();
    let ghost r0 = r@;
    r.push(prev_bound(0, 1));
    r.push(prev_bound(1, -1));
    proof {
        assert(asserts_den(r@) =~= asserts_den(r0) + seq![prev_bounded(0, 1), prev_bounded(1, -1)]);
    }
    r
}

/// Where the lookup's facts come from: its rows' bounds and the bounds of `prev` from the
/// arguments, the two words' from the upload, unit 1.
pub fn sources() -> (r: Vec<SrcData>) {
    let post = |index: u64| -> (r: SrcData) { SrcData::Post { unit: 1, event: 0, index } };
    vec![SrcData::Args, SrcData::Args, post(0), post(1), post(2), post(3), post(4), post(5), SrcData::Args, SrcData::Args]
}

// ---------------------------------------------------------------- The kept output
/// The cell of entry `src` of the kept outputs, `l` bytes on. An entry is one number, so a view's
/// place in it is 0.
pub open spec fn kept_cell(l: Linear) -> Cell {
    Cell { buffer: BufferId(4), offset: of_word(l, 8, 11), dtype: DType { width: 8 } }
}

fn cell_kept(l: LinearData) -> (r: CellData)
    ensures
        r.den() == kept_cell(l.den()),
{
    CellData { buffer: BufferIx(PICKED), offset: word_term(l, 8, 11), width: 8 }
}

/// **The lookup's port of the output of the step before**: `has` members, 0 or 1, and the entry
/// that `src` says.
pub open spec fn kept_port() -> Port {
    Port {
        view: View {
            rank: 3,
            bounds: seq![row_count(), num(1), num(1)],
            guards: feed_guards(),
            cells: seq![kept_cell(num(0))],
            write_units: Seq::empty(),
            codec: CodecId(1),
            lane: num(0),
        },
        members: of_word(num(0), 1, 10),
        zero: Seq::empty(),
        mirror: None,
        pin: no_pin(),
    }
}

/// The same as plan data.
pub fn port_kept() -> (r: PortData)
    ensures
        r.den() == kept_port(),
{
    let view = ViewData {
        rank: 3,
        bounds: vec![rows(), lin(1), lin(1)],
        guards: guards(),
        cells: vec![cell_kept(lin(0))],
        write_units: vec![],
        codec: I64,
        lane: lin(0),
    };
    let r = PortData {
        view,
        members: word_term(lin(0), 1, 10),
        zero: vec![],
        mirror: None,
        pin: None,
    };
    proof {
        reveal(ViewData::den);
        let v = kept_port().view;
        assert(r.den().view.bounds =~= v.bounds);
        assert(r.den().view.cells =~= v.cells);
        assert(r.den().view.write_units =~= v.write_units);
        assert(r.den().zero =~= Seq::empty());
    }
    r
}

/// What the lookup's call reads of it: the entry, where `has` is 1.
pub open spec fn kept_entry_view() -> View {
    View {
        rank: 1,
        bounds: seq![num(1)],
        guards: fed_guard(),
        cells: seq![kept_cell(num(0))],
        write_units: Seq::empty(),
        codec: CodecId(1),
        lane: num(0),
    }
}

/// The same as plan data.
pub fn build_kept_entry_view() -> (r: ViewData)
    ensures
        r.den() == kept_entry_view(),
{
    let r = ViewData {
        rank: 1,
        bounds: vec![lin(1)],
        guards: fed_only(),
        cells: vec![cell_kept(lin(0))],
        write_units: vec![],
        codec: I64,
        lane: lin(0),
    };
    proof {
        reveal(ViewData::den);
        let v = kept_entry_view();
        assert(r.den().bounds =~= v.bounds);
        assert(r.den().cells =~= v.cells);
        assert(r.den().write_units =~= v.write_units);
    }
    r
}

/// The sampled token under the key of a kept output: entry `index`.
pub open spec fn kept_name(index: Affine) -> TargetName {
    TargetName { group: plain(num(-4)), index, ..row_name(5) }
}

/// The name that the lookup's port reads: the entry that `src` says.
pub fn of_kept() -> (r: TargetData)
    ensures
        r.den() == kept_name(of_word(num(0), 1, 11)),
{
    TargetData { group: aff(lin(-4)), index: word_term(lin(0), 1, 11), ..of_row(5) }
}

/// **What a record finds in the kept buffer**: entry `i` below `prev` is output `i` of the last
/// record.
pub open spec fn kept_entry() -> MemAssert {
    states(picked_place(4), term(0, 1, prev()), kept_name(plain(term(0, 1, dim(0)))))
}

/// The same as plan data.
pub fn found() -> (r: AssertData)
    ensures
        r.den() == kept_entry(),
{
    let name = TargetData {
        group: aff(lin(-4)),
        index: aff(linear_one_term(0, 1, VarData::Dim(0))),
        ..of_row(5)
    };
    stores_assert(&picked_at(PICKED), linear_one_term(0, 1, VarData::Param(ParamIx(1))), name)
}

/// One multiplier list.
fn adds(pairs: Vec<(i64, u64)>) -> MultipliersData {
    MultipliersData { pairs }
}

/// Where a carried fact of the upload is read: at the port's row.
fn live_at(fact: u64) -> FactInstanceData {
    FactInstanceData {
        fact,
        map: ReindexData {
            sig: vec![linear_one_term(0, 1, VarData::Dim(0))],
            hints: vec![adds(vec![(1, 0)]), adds(vec![(1, 1), (1, 7)])],
        },
    }
}

/// **How the lookup's port reads entry fact 4** (`found`), a hint that the plan verifier checks:
/// the entry is the word `src`, which the port's guards keep inside the fact. Coordinates 3 and 4
/// are the port's two words, `src` counted from the least i32; facts 0 to 5 are its box, 6 to 9 the
/// words' ranges, 10 to 12 its guards. The two carried facts are the upload's: `has` and `src` are
/// written words.
pub fn kept_hint() -> ProofHint {
    let sig =
        vec![linear_one_term(-0x8000_0000, 1, VarData::Dim(4)), lin(0), linear_one_term(0, 1, VarData::Dim(2))];
    let hints =
        vec![adds(vec![(1, 11)]), adds(vec![(1, 12)]), adds(vec![]), adds(vec![]), adds(vec![(1, 4)]), adds(vec![(1, 5)])];
    let piece = PieceData {
        src: ValSrcData::Entry(4),
        reindex: ReindexData { sig, hints },
        facts:
            vec![SrcData::Post { unit: 1, event: 0, index: 0 }, SrcData::Post { unit: 1, event: 0, index: 2 }],
        live: vec![live_at(0), live_at(1)],
        alias: vec![],
    };
    ProofHint::Pieces { unit: Some(UnitIx(2)), port: 2, guards: vec![], pieces: vec![piece] }
}

// ---------------------------------------------------------------- What a copy says of itself
/// The event `e`, which also states `posts` when it ends.
pub open spec fn stating(e: AtomicEvent, posts: Seq<MemAssert>) -> AtomicEvent {
    AtomicEvent { int_post: posts, ..e }
}

/// The first `n` words of buffer `to` are those of buffer `from`. The session's startup finds the
/// feed's two words in the host's block by these facts of the two copies; the plan verifier asks
/// for none of them.
pub open spec fn copied_words(to: u64, from: u64, n: int) -> Seq<MemAssert> {
    seq![
        coral_plan_ir::facts::pair_den(BufferIx(to), BufferIx(from), n),
        coral_plan_ir::facts::pair_den(BufferIx(from), BufferIx(to), n),
    ]
}

/// The fill of a record's block: 12 words, which are the source's.
pub open spec fn block_fill() -> AtomicEvent {
    stating(fill(12), copied_words(1, 2, 12))
}

/// The upload of a record's block: what is known of the feed's two words, and that all 12 are the
/// slot's.
pub open spec fn block_upload() -> AtomicEvent {
    stating(upload(3, 12), feed_facts() + copied_words(3, 1, 12))
}

/// `e`, which also states `posts`.
pub fn states_also(e: EventData, posts: Vec<AssertData>) -> (r: EventData)
    ensures
        r.den() == stating(e.den(), asserts_den(posts@)),
{
    let r = EventData { int_post: posts, ..e };
    proof {
        reveal(EventData::den);
    }
    r
}

/// `copied_words` as plan data, after the facts `r`.
pub fn and_copied(r: Vec<AssertData>, to: u64, from: u64, n: i64) -> (s: Vec<AssertData>)
    ensures
        asserts_den(s@) == asserts_den(r@) + copied_words(to, from, n as int),
{
    let mut two = coral_plan_devices::copy::host::words_equal(BufferIx(to), BufferIx(from), n);
    let mut s = r;
    let ghost (a, b) = (s@, two@);
    s.append(&mut two);
    proof {
        assert(asserts_den(s@) =~= asserts_den(a) + asserts_den(b));
        assert(asserts_den(b) =~= copied_words(to, from, n as int));
    }
    s
}

} // verus!
