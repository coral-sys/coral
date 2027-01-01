//! **The words that a plan's names read are where the record check looks** (`names_words`), checked
//! once for each plan when the session opens. With it, `words_held` follows from the same facts
//! about a record's block that the cache slots use.
//!
//! A name reads words in two places. The index of a picked item is a word of the plan's pick table,
//! in an inbox that no event writes. The guards and the member count of a pinned port read the row
//! tables, in the inbox or in the device block that the plan's copies fill from it. The device
//! block has the words only after its upload, so the upload must come before the unit
//! (`tables_before`). A plan in which a device computes before its own upload is refused, since
//! `words_held` is false there.
//!
//! Two kinds of words are not checked here. A port that reads only the last steps counts from a
//! third word, the first position that the batch token reads; the plan's facts say what it is, and
//! the plan verifier turns them into the member count (`last_members`). A port that reads a whole
//! group counts by two words, from the first position that the batch token reads to the end of the
//! group (`group_form`); the plan's tables of groups are found by such ports (`open_aux_inputs`),
//! and the block says what they contain. The window by which such a read starts must be the graph's
//! (`group_windows`).
//!
//! A port with its request's positions from before the record counts by three words of the same two
//! tables, the same at every batch token of the request (`pins::steps_before`); behind a window it
//! has the first position that the batch token reads beside them, taken away. The record computes
//! the later positions itself.
//!
//! A port that reads a value kept once a block counts by one word for each batch token, and the
//! unit's own facts say what that word is, over two tables. These tables must be the session's
//! lengths and starts (`blocks_read`): a unit whose facts are about other tables is refused. That
//! its cell is the store's own, by an entry fact of the plan, is for the plan verifier to say
//! (`closed_blocks_stored`).
#[cfg(verus_keep_ghost)]
use super::pins::{
    blocks_over, ends_at_token, from_start, item_plus, pin_form, steps_before, steps_to_item,
    stored_form, to_end, word_at,
};
#[cfg(verus_keep_ghost)]
use super::step_write::block_written;
use super::group_windows::check_windows;
#[cfg(verus_keep_ghost)]
use super::group_windows::window_matches_graph;
use super::step_write::check_written;
use coral_runtime_table_checks::staged_facts::record_cells::{CellTables, WindowAt};
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_picks::PicksAt;
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::staged_facts::record_open::{
    param_hi, check_is_part, check_within_pairs,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::{
    cell_facts::same_tables_at,
    record_exits::{dim0_plus_c, picked_index},
    record_open::{
        chain_ok, lemma_place_copied, part_of, stands_before, within_pairs, UploadChain,
    },
};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::ViewData;
use coral_plan_ir::data::{
    AffineData, BindingData, ContractData, DeploymentData, FrameData, LinearData, PinData, VarData,
    WordData,
};
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::key_forms::{
    find_block_size, check_is_constant, from_token_word_x, check_old_position_key,
};
use coral_plan_units::before_record::find_member_block;
use coral_plan_units::own_pages::check_older_blocks;
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::port_cut;
use coral_plan_units::key_forms::check_before_own;
use coral_plan_units::key_ranges::{check_by_number, check_range_key};
use coral_plan_units::read_check::find_read;
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{
    before_own, block_end, by_blocks, from_token_word, is_const, old_key, batch_token_key,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_ranges::{by_number, range_key};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::{
    block_of, closed_block_port, closed_blocks_stored, lemma_closed_port, stored_port,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::store_cells::reads_store;
use coral_plan_dataflow::card_rows::unit::say_unit;
use coral_plan_dataflow::fact_spans::{build_card_spans, FactSpans};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::fact_spans::spans_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::closed_block_reads::lemma_contracts_named;
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::unit::{unit_as_step, unit_said};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::card_rows::{
    affine_counts_plainly, has_tokens, moved_affine, moved_linear, moved_word, pin_as_step,
    port_as_step, is_port_as_step, token_factor, CardTokens,
};
#[cfg(verus_keep_ghost)]
use super::plan_takes::lemma_unit;
use coral_plan_units::read_points::ReadForm;
use coral_plan_units::paged_read::TableAt;
use coral_plan_ir::terms::{affine_eq, linear_eq};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit, unit_in_range};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::admissible_data;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- What a plan must say
/// **The row tables `there` hold the block's row tables `t` when unit `u` starts**: they are those
/// of the inbox, or the same words of a device block that the plan's copies fill from it, by an
/// upload before the unit.
#[verifier::opaque]
pub open spec fn tables_before(
    d: DeploymentData,
    q: int,
    t: CellTables,
    there: CellTables,
    u: int,
) -> bool {
    there == t || exists|c: UploadChain| #[trigger] copied_before(d, q, t, there, u, c)
}

/// `there` is in the device block of chain `c`, uploaded before unit `u`.
#[verifier::opaque]
pub open spec fn copied_before(
    d: DeploymentData,
    q: int,
    t: CellTables,
    there: CellTables,
    u: int,
    c: UploadChain,
) -> bool {
    &&& chain_ok(d, q, c) && stands_before(c.by, u, 0) && same_tables_at(t, there, c.len as int)
    &&& t.starts.buf == c.inbox.0 && t.lens.buf == c.inbox.0 && t.slots.buf == c.inbox.0
    &&& there.starts.buf == c.dev.0 && there.lens.buf == c.dev.0 && there.slots.buf == c.dev.0
    &&& t.window matches Some(w) ==> w.first.buf == c.inbox.0
    &&& there.window matches Some(w) ==> w.first.buf == c.dev.0
}

/// The pin's range is one parameter of the frame, `request_count_param`, whose upper bound is at
/// most the number of rows of the tables.
// verus-lint: allow(no-new-open-spec): one term and one comparison
pub open spec fn range_form(
    d: DeploymentData,
    q: int,
    count: Linear,
    request_count_param: Option<u64>,
    t: CellTables,
) -> bool {
    request_count_param matches Some(r) && r < d.plans@[q].frame.params@.len()
        && d.plans@[q].frame.params@[r as int].1 <= t.requests && count == (Linear {
        constant: 0,
        terms: seq![(1int, Var::Param(ParamId(r as nat)))],
        stride_terms: Seq::empty(),
    })
}

/// The member count is one word of the batch token less another, the one from which its name `x`
/// counts: the read continues to the end of the batch token's group.
// verus-lint: allow(no-new-open-spec): the names proof reads which ports count so
pub open spec fn group_form(a: Affine, x: Affine) -> bool {
    &&& from_token_word(x) && a.linear == lin_c(0) && a.words.len() == 2
    &&& a.words[0].0 == 1 && a.words[0].1.kind is I32 && a.words[0].1.index.terms =~= seq![
        (1int, Var::Dim(DimId(0))),
    ] && a.words[0].1.index.stride_terms.len() == 0
    &&& a.words[1] == (-1int, x.words[0].1)
}

/// Port `p` of the unit is the paged read `r` of closed blocks, by the facts of its first event,
/// which are about the tables `t`. The requests and the tokens are counted by two parameters, so a
/// fact about each request is none about each token.
#[verifier::opaque]
pub open spec fn blocks_read(
    f: FrameData,
    k: ContractData,
    b: BindingData,
    p: int,
    t: CellTables,
    r: ReadForm,
) -> bool {
    &&& k.events@.len() > 0 && r.port(k.inputs@[p].den(), k.items.den()) && r.facts(
        k.events@[0].int_pre@,
        f.params@,
    )
    &&& blocks_over(r, b.inputs@[p].index.den(), t) && r.r.s != r.token_count_param
}

/// If the unit's items are batch tokens one by one, the first of them is token 0: the pins that
/// `pin_form` allows are those of item `t` at token `t`. A unit with the tokens of one GPU is of
/// this form only as it is said as the step's.
// verus-lint: allow(no-new-open-spec): one number of a key
pub open spec fn from_first_token(b: BindingData) -> bool {
    range_key(b.item_group.den(), b.item_index.den(), 0) ==> b.item_index.den().linear.constant == 0
}

/// Two optional pins have one guard list and one count.
// verus-lint: allow(no-new-open-spec): an equation of two fields, by what they denote
pub open spec fn same_pin(p: Option<PinData>, p2: Option<PinData>) -> bool {
    match (p, p2) {
        (None, None) => true,
        (Some(p), Some(p2)) => p.den() == p2.den(),
        _ => false,
    }
}

/// Port `p` of the unit `kb` is that of `ks` with `t - c` for the token `t`: its pin, its count and
/// the index of its name. For `c = 0` they are the same.
#[verifier::opaque]
pub open spec fn port_moved(
    kb: (ContractData, BindingData),
    ks: (ContractData, BindingData),
    p: int,
    c: int,
) -> bool {
    let ((q, t), (q2, t2)) = (
        (kb.0.inputs@[p], kb.1.inputs@[p]),
        (ks.0.inputs@[p], ks.1.inputs@[p]),
    );
    &&& c >= 0 && p < ks.0.inputs@.len() && p < ks.1.inputs@.len()
    &&& c == 0 && same_pin(q.pin, q2.pin) && same_pin(t.pin, t2.pin) && q2.members.den()
        == q.members.den() && t2.index.den() == t.index.den() || {
        &&& affine_counts_plainly(q.members.den()) && q2.members.den() == moved_affine(
            q.members.den(),
            c,
        )
        &&& affine_counts_plainly(t.index.den()) && t2.index.den() == moved_affine(t.index.den(), c)
        &&& exists|x: CardTokens| #[trigger]
            pin_as_step(q.pin, q2.pin, x) && pin_as_step(t.pin, t2.pin, x) && x.c == c
    }
}

/// Port `p` and its name have one pin.
// verus-lint: allow(no-new-open-spec): one equation between two fields
pub open spec fn own_pin(k: ContractData, b: BindingData, p: int) -> bool {
    b.inputs@[p].pin matches Some(pin) && k.inputs@[p].pin matches Some(own) && own.den()
        == pin.den()
}

/// A port with the positions from before the record alone (`stored_port`) ends its members by the
/// sum over the row tables `there`, less the word from which
/// its name counts, if it does.
// verus-lint: allow(no-new-open-spec): one equation between two terms
pub open spec fn cut_over(k: ContractData, b: BindingData, p: int, there: CellTables) -> bool {
    stored_port(k, p) ==> port_cut(k.inputs@[p].view.den()) == stored_form(
        b.inputs@[p].index.den(),
        there,
    )
}

/// Port `p` of a unit with contract `k` and binding `b` is pinned and reads the row tables of a
/// store. `there` holds the store's tables in the block and the tables that the port reads. How a
/// port with the positions from before the record counts them is not said here: `cut_over` says
/// which tables end them, and the key rule how the count goes with those
/// (`counted_rows::word_said`).
#[verifier::opaque]
pub open spec fn port_reads(
    d: DeploymentData,
    q: int,
    request_count_param: Option<u64>,
    k: ContractData,
    b: BindingData,
    p: int,
    there: (CellTables, CellTables),
) -> bool {
    &&& own_pin(k, b, p)
    &&& pin_form(b.inputs@[p].pin->Some_0.den(), there.1)
    &&& stored_port(k, p) || if by_blocks(b.inputs@[p].index.den()) {
        exists|f: ReadForm| #[trigger] blocks_read(d.plans@[q].frame, k, b, p, there.1, f)
    } else {
        ends_at_token(k.inputs@[p].members.den(), b.inputs@[p].index.den(), there.1) || group_form(
            k.inputs@[p].members.den(),
            b.inputs@[p].index.den(),
        )
    }
    &&& range_form(d, q, b.inputs@[p].pin->Some_0.count.den(), request_count_param, there.0)
}

/// A pinned port of unit `u` reads row tables that hold the block's when the unit starts, those of
/// one of the stores of pages. A port that has the step before a request's piece, with a key of
/// group -3, counts no positions and reads the tables of a store of states, which
/// `pieces_read_by_tables` checks. A port that reads an entry for each closed block must be pinned,
/// and its cell is that of an entry fact about a value in the store's pages.
///
/// **A unit that has the batch tokens of one GPU is asked as the step's** (`unit_said`): it names
/// its token `t` as `t + c`, and with `t - c` for `t` its pin and its count are those of a unit
/// with all batch tokens. At its item `i` they have the values that these have at batch token
/// `i + c`. Both count the token's own position, or both leave it out (`counts_own_alike`).
#[verifier::opaque]
pub open spec fn port_words(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    u: int,
    p: int,
) -> bool {
    let b = d.plans@[q].units@[u].binding;
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    by_blocks(b.inputs@[p].index.den()) || b.inputs@[p].pin is Some && !is_const(
        b.inputs@[p].group.den(),
        -3,
    ) ==> {
        &&& own_pin(k, b, p) && (by_blocks(b.inputs@[p].index.den()) ==> reads_store(
            d,
            q,
            k.inputs@[p].view.den(),
            block_of(b.inputs@[p].index.den()),
        ))
        &&& exists|ks: (ContractData, BindingData), e: int, there: CellTables|
            0 <= e < po.cells@.len() && #[trigger] unit_said(d, q, u, ks) && from_first_token(ks.1)
                && #[trigger] port_reads(
                d,
                q,
                po.requests_param,
                ks.0,
                ks.1,
                p,
                (po.cells@[e].at, there),
            ) && tables_before(d, q, po.cells@[e].at, there, u) && counts_own_alike(k, ks.0, p)
                && cut_over(k, b, p, there)
    }
}

/// Port `p` of the unit and that of the unit as it is asked both leave the token's own position
/// out, or neither does. A count says it by the number beside the token's (`before_own`), and a
/// first token above 0 is in that number: so a unit with the later tokens of a step cannot say it.
/// And both have the positions from before the record, or neither has.
// verus-lint: allow(no-new-open-spec): two equations between two ports
pub open spec fn counts_own_alike(k: ContractData, ks: ContractData, p: int) -> bool {
    &&& before_own(ks.inputs@[p].members.den()) == before_own(k.inputs@[p].members.den())
    &&& stored_port(ks, p) == stored_port(k, p)
}

/// Items that are batch tokens, group -2, are the batch tokens one by one, from the first or from
/// an index on, or those that the plan's pick table names, and that table is part of the block. The
/// names proof uses the same test to call a unit picked (`join::picked`), so every unit is one or
/// the other.
///
/// No item is an old position of a request (`old_key`). A plan whose records have a block runs
/// steps, and only a plan that copies names earlier positions in this way.
// verus-lint: allow(no-new-open-spec): one choice between two forms of a key
pub open spec fn item_words(po: InvocationPlaces, g: AffineData, x: AffineData) -> bool {
    &&& !old_key(g.den(), x.den())
    &&& is_const(g.den(), -2) ==> by_number(g.den(), x.den()) || (po.picks matches Some(t)
        && x.den() == picked_index(t) && part_of(po.parts@, t.at.buf))
}

/// The names of unit `u` read the block's words.
#[verifier::opaque]
pub open spec fn unit_words(d: DeploymentData, q: int, po: InvocationPlaces, u: int) -> bool {
    let b = d.plans@[q].units@[u].binding;
    let k = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    &&& item_words(po, b.item_group, b.item_index)
    &&& b.inputs@.len() == k.inputs@.len()
    &&& forall|p: int| 0 <= p < b.inputs@.len() ==> #[trigger] port_words(d, q, po, u, p)
    &&& forall|p: int| 0 <= p < b.inputs@.len() ==> #[trigger] block_written(d, q, po, u, p)
    &&& forall|p: int| 0 <= p < b.inputs@.len() ==> #[trigger] window_matches_graph(d, q, po, u, p)
}

/// **The names of every unit of plan `q` read the block's words.**
#[verifier::opaque]
pub open spec fn names_words(d: DeploymentData, q: int, po: InvocationPlaces) -> bool {
    forall|u: int| 0 <= u < d.plans@[q].units@.len() ==> #[trigger] unit_words(d, q, po, u)
}

// ---------------------------------------------------------------- Deciding it
/// What is wrong with the words that a unit's names read.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum WordsFault {
    /// Items of group -2 are neither the batch tokens nor those of the plan's pick table, or that
    /// table is not part of the block.
    Picks,
    /// Items are old positions of a request, in a plan whose records have a block.
    Olds,
    /// The binding does not list the contract's ports, or a pin is not the contract's.
    Ports,
    /// The plan pins a port and has no row tables.
    NoTables,
    /// The words of the pinned port are in a buffer that no copy of the plan fills from the block,
    /// or past the copied words.
    NoCopy,
    /// The upload of the words does not come before the unit.
    BeforeUpload,
    /// The pin's guards or range, or the member count, are not those of a batch token.
    Form,
    /// The port has the positions from before the record, and the sum in the guard that ends them
    /// is not over the row tables that its pin reads (`cut_over`).
    OldRows,
    /// The unit's items are batch tokens from another than the first on, and it does not say that
    /// they are those of one GPU: nothing ties its pins to them. Or they are, and its port reads
    /// the positions before the token's own, which its count cannot say.
    Tokens,
    /// The port reads an entry for each closed block, and the output that stores the record's own
    /// entries uses other slots than those of the store whose pages the port reads.
    Slots,
    /// The port has the closed blocks from before the record alone, and its guards do not end them
    /// there, over the record's requests and by blocks of the length that its name counts.
    Blocks,
    /// The port reads the batch token's whole group and starts by another window than that of a
    /// graph input that reads it, or the graph's nodes could not be listed.
    Window,
}

/// The refusal: the unit, and why.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct WordsRefused {
    /// The unit.
    pub unit: usize,
    /// Why.
    pub why: WordsFault,
}

/// `k + c * item`.
pub(super) fn build_item_plus(k: i64, c: i64) -> (r: LinearData)
    ensures
        r.den() == item_plus(k as int, c as int),
{
    let r = LinearData { constant: k, terms: vec![(c, VarData::Dim(0))], stride_terms: Vec::new() };
    proof {
        assert(r.den().terms =~= item_plus(k as int, c as int).terms);
        assert(r.den().stride_terms =~= Seq::empty());
    }
    r
}

/// The word of table `t` at `k` entries after the pinned request's.
pub(super) fn build_word_at(t: &TableAt, kind: WordKindData, k: i64) -> (r: Option<WordData>)
    ensures
        r matches Some(w) ==> w.den() == word_at(*t, kind, k as int),
{
    let index = LinearData {
        constant: t.at.checked_add(k)?,
        terms: vec![(1, VarData::Dim(3))],
        stride_terms: Vec::new(),
    };
    proof {
        assert(index.den().terms =~= seq![(1int, Var::Dim(DimId(3)))]);
        assert(index.den().stride_terms =~= Seq::empty());
    }
    Some(WordData { buffer: BufferIx(t.buf), index, kind })
}

/// The first guard is `from_start` and the second `to_end`, over the tables `t`.
pub(super) fn guards_are(g0: &AffineData, g1: &AffineData, t: &CellTables) -> (r: bool)
    ensures
        r ==> g0.den() == from_start(*t) && g1.den() == to_end(*t),
{
    let (Some(s0), Some(s1)) = (
        build_word_at(&t.starts, t.kind, 0),
        build_word_at(&t.starts, t.kind, 1),
    ) else {
        return false;
    };
    let a = AffineData { linear: build_item_plus(0, 1), words: vec![(-1, s0)] };
    let b = AffineData { linear: build_item_plus(-1, -1), words: vec![(1, s1)] };
    proof {
        assert(a.den().words =~= from_start(*t).words);
        assert(b.den().words =~= to_end(*t).words);
    }
    affine_eq(g0, &a) && affine_eq(g1, &b)
}

/// The word of the batch token from which the index `x` counts.
fn read_row_word(x: &AffineData) -> (r: WordData)
    requires
        from_token_word(x.den()),
    ensures
        r.den() == x.den().words[0].1,
{
    let ghost w = x.den().words[0].1;
    assert(x.den().words.len() == x.words@.len() && w == x.words@[0].1.den());
    let own = &x.words[0].1;
    let index = LinearData {
        constant: own.index.constant,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    proof {
        assert(index.den().terms =~= w.index.terms);
        assert(index.den().stride_terms =~= w.index.stride_terms);
    }
    WordData { buffer: own.buffer, index, kind: WordKindData::I32 }
}

/// Decides `group_form`.
fn counts_group(members: &AffineData, x: &AffineData) -> (r: bool)
    ensures
        r ==> group_form(members.den(), x.den()),
{
    if !from_token_word_x(x) || members.words.len() != 2 || members.words[0].0 != 1 {
        return false;
    }
    let first = read_row_word(x);
    let own = &members.words[0].1;
    let index = LinearData {
        constant: own.index.constant,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    let c = AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words:
            vec![(1, WordData { buffer: own.buffer, index, kind: WordKindData::I32 }), (-1, first)],
    };
    proof {
        let d = c.den();
        assert(index.den().terms =~= seq![(1int, Var::Dim(DimId(0)))] && index.den().stride_terms
            =~= Seq::empty());
        assert(d.linear.terms =~= Seq::empty() && d.linear.stride_terms =~= Seq::empty());
        assert(d.linear == lin_c(0));
        assert(d.words.len() == 2 && d.words[0] == (1int, c.words@[0].1.den()) && d.words[1] == (
            -1int,
            first.den(),
        ));
    }
    affine_eq(members, &c)
}

/// Decides `cut_over`.
fn check_cut_over(k: &ContractData, b: &BindingData, p: usize, t: &CellTables) -> (r: bool)
    requires
        p < k.inputs@.len() && p < b.inputs@.len(),
    ensures
        r ==> cut_over(*k, *b, p as int, *t),
{
    let (port, x) = (&k.inputs[p], &b.inputs[p].index);
    if find_member_block(&port.view, &port.members).is_none() {
        return true;
    }
    let (Some(l0), Some(e1), Some(s0)) = (
        build_word_at(&t.lens, t.kind, 0),
        build_word_at(&t.starts, t.kind, 1),
        build_word_at(&t.starts, t.kind, 0),
    ) else {
        return false;
    };
    proof {
        reveal(ViewData::den);
    }
    // The guard with the words that it should have.
    let end = &port.view.guards[2];
    let ghost g = end.den();
    assert(port.view.den().guards[2] == g);
    let n = end.linear.constant;
    let mut c = AffineData {
        linear: LinearData {
            constant: n,
            terms: vec![(n, VarData::Dim(1))],
            stride_terms: Vec::new(),
        },
        words: vec![(1, l0), (-1, e1), (1, s0)],
    };
    assert(c.den().words =~= steps_before(*t).words);
    if from_token_word_x(x) {
        let ghost whole = c;
        let first = read_row_word(x);
        c.words.push((-1, first));
        proof {
            assert(c.den().words =~= whole.den().words.push((-1int, first.den())));
        }
    }
    let ok = affine_eq(end, &c);
    proof {
        if ok {
            assert(g.words == stored_form(x.den(), *t).words);
            assert(stored_form(x.den(), *t).linear == lin_c(0));
        }
    }
    ok
}

/// The member count is that of a read that ends at the batch token (`ends_at_token`), for the
/// name's index `x` over the tables `t`, or `group_form`.
fn counts_steps(members: &AffineData, x: &AffineData, t: &CellTables) -> (r: bool)
    ensures
        r ==> ends_at_token(members.den(), x.den(), *t) || group_form(members.den(), x.den()),
{
    if counts_group(members, x) {
        return true;
    }
    let (Some(l0), Some(e1)) = (
        build_word_at(&t.lens, t.kind, 0),
        build_word_at(&t.starts, t.kind, 1),
    ) else {
        return false;
    };
    // Without a word to count from, the number beside the item says if the own position is read.
    let own: i64 = if !from_token_word_x(x) && members.linear.constant == 0 {
        0
    } else {
        1
    };
    let mut c = AffineData { linear: build_item_plus(own, 1), words: vec![(1, l0), (-1, e1)] };
    proof {
        assert(c.den().words =~= steps_to_item(*t, own as int).words);
    }
    if from_token_word_x(x) {
        let ghost whole = c;
        let first = read_row_word(x);
        c.words.push((-1, first));
        proof {
            assert(c.den().words =~= whole.den().words.push((-1int, first.den())));
        }
    }
    affine_eq(members, &c)
}

/// Decides `blocks_read`, for an index that names members by the ends of blocks of `block`
/// positions, and returns the form of the read.
fn blocks_are_read(
    f: &FrameData,
    k: &ContractData,
    b: &BindingData,
    p: usize,
    t: &CellTables,
    block: u64,
) -> (r: Option<Ghost<ReadForm>>)
    requires
        p < k.inputs@.len() && p < b.inputs@.len(),
        block >= 2 && block_end(b.inputs@[p as int].index.den(), block as int),
    ensures
        r matches Some(x) ==> blocks_read(*f, *k, *b, p as int, *t, x@),
{
    if k.events.is_empty() || !matches!(t.kind, WordKindData::I32) {
        return None;
    }
    let Ok(x) = find_read(&k.inputs[p], &k.items, &k.events[0].int_pre, &f.params, &mut 0) else {
        return None;
    };
    let same = match &x.ends {
        Some(w) => w.block as i128 == block as i128,
        None => false,
    };
    if x.s == x.token_count_param {
        return None;
    }
    if !same || x.lens.buf != t.lens.buf || x.lens.at != t.lens.at || x.b.buf != t.starts.buf
        || x.b.at != t.starts.at {
        return None;
    }
    proof {
        reveal(blocks_read);
        assert(blocks_read(*f, *k, *b, p as int, *t, x.form()));
    }
    Some(Ghost(x.form()))
}

/// Decides `range_form`.
fn range_is(
    d: &DeploymentData,
    q: usize,
    count: &LinearData,
    request_count_param: Option<u64>,
    t: &CellTables,
) -> (r: bool)
    requires
        q < d.plans@.len(),
    ensures
        r ==> range_form(*d, q as int, count.den(), request_count_param, *t),
{
    let Some(p) = request_count_param else {
        return false;
    };
    let Some(hi) = param_hi(d, q, p) else {
        return false;
    };
    let want = LinearData {
        constant: 0,
        terms: vec![(1, VarData::Param(ParamIx(p)))],
        stride_terms: Vec::new(),
    };
    proof {
        assert(want.den().terms =~= seq![(1int, Var::Param(ParamId(p as nat)))]);
        assert(want.den().stride_terms =~= Seq::empty());
    }
    hi <= t.requests && linear_eq(count, &want)
}

/// The index is the pick table's word at the item.
fn picks_are(x: &AffineData, t: &PicksAt) -> (r: bool)
    ensures
        r ==> x.den() == picked_index(*t),
{
    let index = LinearData {
        constant: t.at.at,
        terms: vec![(1, VarData::Dim(0))],
        stride_terms: Vec::new(),
    };
    let zero = LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() };
    proof {
        assert(index.den().terms =~= dim0_plus_c(t.at.at as int).terms);
        assert(index.den().stride_terms =~= Seq::empty());
        assert(zero.den().terms =~= Seq::empty() && zero.den().stride_terms =~= Seq::empty());
        assert(zero.den() == lin_c(0));
    }
    let want = AffineData {
        linear: zero,
        words: vec![(1, WordData { buffer: BufferIx(t.at.buf), index, kind: t.kind })],
    };
    proof {
        assert(want.den().words =~= picked_index(*t).words);
    }
    affine_eq(x, &want)
}

/// The row tables `t` of the block, as buffer `b` holds them when unit `at.1` of plan `at.0`
/// starts.
pub(super) fn tables_in(
    d: &DeploymentData,
    at: (usize, usize),
    t: &CellTables,
    b: BufferIx,
    cs: &mut CopyChains,
) -> (r: Result<CellTables, WordsFault>)
    requires
        input_bounds_ok(*d),
        at.0 < d.plans@.len(),
        old(cs).of(*d, at.0 as int),
    ensures
        final(cs).of(*d, at.0 as int),
        r matches Ok(there) ==> tables_before(*d, at.0 as int, *t, there, at.1 as int),
{
    let (q, u) = at;
    if b.0 == t.starts.buf {
        proof {
            reveal(tables_before);
        }
        return Ok(*t);
    }
    let c = match cs.chain(d, q, b, &mut 0) {
        Ok(c) => c,
        Err(_) => return Err(WordsFault::NoCopy),
    };
    if t.starts.buf != c.inbox.0 || t.lens.buf != c.inbox.0 || t.slots.buf != c.inbox.0 {
        return Err(WordsFault::NoCopy);
    }
    if c.by.0 >= u {
        return Err(WordsFault::BeforeUpload);
    }
    let window = match &t.window {
        Some(x) if x.first.buf != c.inbox.0 => return Err(WordsFault::NoCopy),
        Some(x) => Some(WindowAt { first: TableAt { buf: b.0, at: x.first.at }, most: x.most }),
        None => None,
    };
    let there = CellTables {
        starts: TableAt { buf: b.0, at: t.starts.at },
        lens: TableAt { buf: b.0, at: t.lens.at },
        slots: TableAt { buf: b.0, at: t.slots.at },
        window,
        ..*t
    };
    let inside = check_within_pairs(t.starts.at, t.requests as i64 + 1, t.kind, c.up)
        && check_within_pairs(t.lens.at, t.requests as i64, t.kind, c.up) && check_within_pairs(
        t.slots.at,
        t.tokens as i64,
        t.slot_kind,
        c.up,
    ) && match &t.window {
        Some(x) => check_within_pairs(x.first.at, t.requests as i64, t.kind, c.up),
        None => true,
    };
    if !inside {
        return Err(WordsFault::NoCopy);
    }
    proof {
        lemma_copied(*d, q as int, *t, there, u as int, c);
    }
    Ok(there)
}

/// `copied_before`, for tables at the same words of a chain's two blocks, within the words that it
/// copies.
proof fn lemma_copied(
    d: DeploymentData,
    q: int,
    t: CellTables,
    there: CellTables,
    u: int,
    c: UploadChain,
)
    requires
        chain_ok(d, q, c),
        c.by.0 < u,
        t.starts.buf == c.inbox.0 && t.lens.buf == c.inbox.0 && t.slots.buf == c.inbox.0,
        there == (CellTables {
            starts: TableAt { buf: c.dev.0, at: t.starts.at },
            lens: TableAt { buf: c.dev.0, at: t.lens.at },
            slots: TableAt { buf: c.dev.0, at: t.slots.at },
            window: match t.window {
                Some(x) => Some(
                    WindowAt { first: TableAt { buf: c.dev.0, at: x.first.at }, most: x.most },
                ),
                None => None,
            },
            ..t
        }),
        t.window matches Some(x) ==> x.first.buf == c.inbox.0,
        within_pairs(t.starts.at as int, t.requests + 1, t.kind, c.up as int),
        within_pairs(t.lens.at as int, t.requests as int, t.kind, c.up as int),
        within_pairs(t.slots.at as int, t.tokens as int, t.slot_kind, c.up as int),
        t.window matches Some(x) ==> within_pairs(
            x.first.at as int,
            t.requests as int,
            t.kind,
            c.up as int,
        ),
    ensures
        tables_before(d, q, t, there, u),
{
    assert(4 * c.up <= c.len) by {
        reveal(chain_ok);
    }
    lemma_place_copied(t.starts, there.starts, t.kind, t.requests + 1, c);
    lemma_place_copied(t.lens, there.lens, t.kind, t.requests as int, c);
    lemma_place_copied(t.slots, there.slots, t.slot_kind, t.tokens as int, c);
    if let (Some(x), Some(y)) = (t.window, there.window) {
        lemma_place_copied(x.first, y.first, t.kind, t.requests as int, c);
    }
    reveal(same_tables_at);
    reveal(copied_before);
    reveal(tables_before);
    assert(copied_before(d, q, t, there, u, c));
}

/// `port_reads`, from its parts: the pins, the member count in the port's own form (`f` is the form
/// of a read of blocks), and the pin's range.
proof fn lemma_port_reads(
    d: DeploymentData,
    q: int,
    request_count_param: Option<u64>,
    on: (ContractData, BindingData, int),
    pins: (PinData, PinData),
    there: (CellTables, CellTables),
    f: ReadForm,
)
    requires
        on.1.inputs@[on.2].pin == Some(pins.0) && on.0.inputs@[on.2].pin == Some(pins.1),
        pins.0.guards@.len() == 2 && pins.1.guards@.len() == 2,
        pins.1.guards@[0].den() == pins.0.guards@[0].den() && pins.1.guards@[1].den()
            == pins.0.guards@[1].den() && pins.1.count.den() == pins.0.count.den(),
        pins.0.guards@[0].den() == from_start(there.1) && pins.0.guards@[1].den() == to_end(
            there.1,
        ),
        !stored_port(on.0, on.2) && by_blocks(on.1.inputs@[on.2].index.den()) ==> blocks_read(
            d.plans@[q].frame,
            on.0,
            on.1,
            on.2,
            there.1,
            f,
        ),
        !stored_port(on.0, on.2) && !by_blocks(on.1.inputs@[on.2].index.den()) ==> ends_at_token(
            on.0.inputs@[on.2].members.den(),
            on.1.inputs@[on.2].index.den(),
            there.1,
        ) || group_form(on.0.inputs@[on.2].members.den(), on.1.inputs@[on.2].index.den()),
        range_form(d, q, pins.0.count.den(), request_count_param, there.0),
    ensures
        port_reads(d, q, request_count_param, on.0, on.1, on.2, there),
{
    assert(pins.1.den().guards =~= pins.0.den().guards);
    reveal(port_reads);
}

/// The form of the read, for a port that names its members by the ends of blocks.
pub proof fn lemma_blocks_form(
    d: DeploymentData,
    q: int,
    request_count_param: Option<u64>,
    on: (ContractData, BindingData, int),
    there: (CellTables, CellTables),
) -> (f: ReadForm)
    requires
        port_reads(d, q, request_count_param, on.0, on.1, on.2, there),
        !stored_port(on.0, on.2) && by_blocks(on.1.inputs@[on.2].index.den()),
    ensures
        blocks_read(d.plans@[q].frame, on.0, on.1, on.2, there.1, f),
{
    reveal(port_reads);
    choose|f: ReadForm| #[trigger] blocks_read(d.plans@[q].frame, on.0, on.1, on.2, there.1, f)
}

/// **How a port of a unit stands to the unit as it was asked**, where the items are batch tokens
/// one by one: it is the asked one's, moved by the unit's first token.
pub(super) proof fn lemma_port_moved(
    d: DeploymentData,
    q: int,
    u: int,
    ks: (ContractData, BindingData),
    p: int,
)
    requires
        unit_said(d, q, u, ks) && from_first_token(ks.1),
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
        ({
            let un = d.plans@[q].units@[u];
            &&& range_key(un.binding.item_group.den(), un.binding.item_index.den(), 0)
            &&& 0 <= p < un.binding.inputs@.len() && p
                < d.contracts@[un.contract.0 as int].inputs@.len()
        }),
    ensures
        ({
            let un = d.plans@[q].units@[u];
            port_moved(
                (d.contracts@[un.contract.0 as int], un.binding),
                ks,
                p,
                un.binding.item_index.den().linear.constant,
            )
        }),
{
    let un = d.plans@[q].units@[u];
    let kb = (d.contracts@[un.contract.0 as int], un.binding);
    reveal(unit_said);
    reveal(port_moved);
    if ks != kb {
        let x = choose|x: CardTokens| #[trigger] unit_as_step(d, q, u, ks, x);
        reveal(unit_as_step);
        assert(port_as_step(kb, ks, p, x));
        reveal(port_as_step);
        reveal(is_port_as_step);
        assert(un.binding.item_index.den().linear.constant == x.c) by {
            reveal(has_tokens);
            lemma_unit(d, q, u);
        }
        assert(pin_as_step(kb.0.inputs@[p].pin, ks.0.inputs@[p].pin, x) && pin_as_step(
            kb.1.inputs@[p].pin,
            ks.1.inputs@[p].pin,
            x,
        ));
    }
}

/// A term with `t - 0` for `t` is the term.
proof fn lemma_moved_by_none(a: Affine)
    ensures
        moved_affine(a, 0) == a,
{
    assert forall|l: Linear| #[trigger] moved_linear(l, 0) == l by {
        vstd::arithmetic::mul::lemma_mul_basics(token_factor(l.terms, l.terms.len()));
    }
    assert(moved_affine(a, 0).words =~= a.words) by {
        assert forall|k: int| 0 <= k < a.words.len() implies moved_word(a.words[k], 0)
            == a.words[k] by {
            assert(moved_linear(a.words[k].1.index, 0) == a.words[k].1.index);
        }
    }
}

/// A port moved by no token is the port.
proof fn lemma_port_same(d: DeploymentData, q: int, u: int, ks: (ContractData, BindingData), p: int)
    requires
        ({
            let un = d.plans@[q].units@[u];
            port_moved((d.contracts@[un.contract.0 as int], un.binding), ks, p, 0)
        }),
    ensures
        ({
            let un = d.plans@[q].units@[u];
            let (k, b) = (d.contracts@[un.contract.0 as int], un.binding);
            &&& same_pin(k.inputs@[p].pin, ks.0.inputs@[p].pin) && same_pin(
                b.inputs@[p].pin,
                ks.1.inputs@[p].pin,
            )
            &&& ks.0.inputs@[p].members.den() == k.inputs@[p].members.den()
            &&& ks.1.inputs@[p].index.den() == b.inputs@[p].index.den()
        }),
{
    let un = d.plans@[q].units@[u];
    let (k, b) = (d.contracts@[un.contract.0 as int], un.binding);
    reveal(port_moved);
    lemma_moved_by_none(k.inputs@[p].members.den());
    lemma_moved_by_none(b.inputs@[p].index.den());
    if exists|x: CardTokens| #[trigger]
        pin_as_step(k.inputs@[p].pin, ks.0.inputs@[p].pin, x) && pin_as_step(
            b.inputs@[p].pin,
            ks.1.inputs@[p].pin,
            x,
        ) && x.c == 0 {
        let x = choose|x: CardTokens| #[trigger]
            pin_as_step(k.inputs@[p].pin, ks.0.inputs@[p].pin, x) && pin_as_step(
                b.inputs@[p].pin,
                ks.1.inputs@[p].pin,
                x,
            ) && x.c == 0;
        lemma_pin_same(k.inputs@[p].pin, ks.0.inputs@[p].pin, x);
        lemma_pin_same(b.inputs@[p].pin, ks.1.inputs@[p].pin, x);
    }
}

/// Port `on.1` of unit `on.0`, as it stands, is pinned by the tables `r.1` that are there when the
/// unit starts, those of the store `r.0`, and counts its members by them or as a group, or ends
/// them by them (`cut_over`).
// verus-lint: allow(no-new-open-spec): what `port_reads` says of a port that no token moves
pub(super) open spec fn port_as_it_stands(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    on: (int, int),
    r: (int, CellTables),
) -> bool {
    let (un, p) = (d.plans@[q].units@[on.0], on.1);
    let (k, b) = (d.contracts@[un.contract.0 as int], un.binding);
    let (members, index) = (k.inputs@[p].members.den(), b.inputs@[p].index.den());
    let pin = b.inputs@[p].pin->Some_0.den();
    &&& 0 <= r.0 < po.cells@.len() && tables_before(d, q, po.cells@[r.0].at, r.1, on.0)
    &&& own_pin(k, b, p) && pin_form(pin, r.1)
    &&& stored_port(k, p) || by_blocks(index) || ends_at_token(members, index, r.1) || group_form(
        members,
        index,
    )
    &&& cut_over(k, b, p, r.1)
    &&& range_form(d, q, pin.count, po.requests_param, po.cells@[r.0].at)
}

/// **What a pinned port reads in a unit that has all batch tokens one by one**: the unit was asked
/// moved by no token, so the tables are those of the port as it stands.
pub(super) proof fn lemma_port_unmoved(
    d: DeploymentData,
    q: int,
    po: InvocationPlaces,
    u: int,
    p: int,
) -> (r: (int, CellTables))
    requires
        port_words(d, q, po, u, p),
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        d.plans@[q].units@[u].contract.0 < d.contracts@.len(),
        ({
            let un = d.plans@[q].units@[u];
            let (k, b) = (d.contracts@[un.contract.0 as int], un.binding);
            &&& range_key(b.item_group.den(), b.item_index.den(), 0)
            &&& b.item_index.den().linear.constant == 0
            &&& 0 <= p < b.inputs@.len() && p < k.inputs@.len()
            &&& b.inputs@[p].pin is Some && !is_const(b.inputs@[p].group.den(), -3)
        }),
    ensures
        port_as_it_stands(d, q, po, (u, p), r),
{
    reveal(port_words);
    let (ks, e, there) = choose|ks: (ContractData, BindingData), e: int, there: CellTables|
        0 <= e < po.cells@.len() && #[trigger] unit_said(d, q, u, ks) && from_first_token(ks.1)
            && #[trigger] port_reads(
            d,
            q,
            po.requests_param,
            ks.0,
            ks.1,
            p,
            (po.cells@[e].at, there),
        ) && tables_before(d, q, po.cells@[e].at, there, u) && counts_own_alike(
            d.contracts@[d.plans@[q].units@[u].contract.0 as int],
            ks.0,
            p,
        ) && cut_over(
            d.contracts@[d.plans@[q].units@[u].contract.0 as int],
            d.plans@[q].units@[u].binding,
            p,
            there,
        );
    reveal(port_reads);
    lemma_port_moved(d, q, u, ks, p);
    lemma_port_same(d, q, u, ks, p);
    (e, there)
}

/// A pin moved by no token is the pin.
proof fn lemma_pin_same(p: Option<PinData>, p2: Option<PinData>, x: CardTokens)
    requires
        pin_as_step(p, p2, x) && x.c == 0,
    ensures
        same_pin(p, p2),
{
    reveal(pin_as_step);
    if let (Some(p), Some(p2)) = (p, p2) {
        assert forall|k: int| 0 <= k < p.guards@.len() implies p2.guards@[k].den()
            == #[trigger] p.guards@[k].den() by {
            lemma_moved_by_none(p.guards@[k].den());
        }
        assert(p2.den().guards =~= p.den().guards);
    }
}

/// Checks `port_words` for port `p` of unit `at.1` of plan `at.0`. `said`: the unit as it is asked,
/// as it stands or as the step's.
fn check_port(
    d: &DeploymentData,
    at: (usize, usize),
    po: &InvocationPlaces,
    p: usize,
    said: (&ContractData, &BindingData),
    cs: &mut CopyChains,
) -> (r: Result<(), WordsFault>)
    requires
        input_bounds_ok(*d) && closed_blocks_stored(*d),
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].units@.len(),
        d.plans@[at.0 as int].units@[at.1 as int].contract.0 < d.contracts@.len(),
        p < d.plans@[at.0 as int].units@[at.1 as int].binding.inputs@.len(),
        p < d.contracts@[d.plans@[at.0 as int].units@[at.1 as int].contract.0 as int].inputs@.len(),
        unit_said(*d, at.0 as int, at.1 as int, (*said.0, *said.1)),
        from_first_token(*said.1),
        old(cs).of(*d, at.0 as int),
    ensures
        final(cs).of(*d, at.0 as int),
        r is Ok ==> port_words(*d, at.0 as int, *po, at.1 as int, p as int),
{
    let unit = &d.plans[at.0].units[at.1];
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(unit.contract.0 < n);
    let k = &d.contracts[unit.contract.0 as usize];
    proof {
        reveal(port_words);
    }
    let blocks = find_block_size(&unit.binding.inputs[p].index);
    let by_block = match blocks {
        Some(block) => block >= 2,
        None => false,
    };
    let Some(pin) = &unit.binding.inputs[p].pin else {
        return if by_block {
            Err(WordsFault::Form)
        } else {
            Ok(())
        };
    };
    if !by_block && check_is_constant(&unit.binding.inputs[p].group, -3) {
        return Ok(());
    }
    let Some(own) = &k.inputs[p].pin else {
        return Err(WordsFault::Ports);
    };
    if po.cells.is_empty() {
        return Err(WordsFault::NoTables);
    }
    if pin.guards.len() != 2 || own.guards.len() != 2 || pin.guards[0].words.is_empty() {
        return Err(WordsFault::Form);
    }
    let b = pin.guards[0].words[0].1.buffer;
    if !affine_eq(&own.guards[0], &pin.guards[0]) || !affine_eq(&own.guards[1], &pin.guards[1])
        || !linear_eq(&own.count, &pin.count) {
        // Report the refusal of the first store if there is one, as for a plan with one store.
        tables_in(d, at, &po.cells[0].at, b, cs)?;
        return Err(WordsFault::Ports);
    }
    proof {
        if by_block {
            assert(closed_block_port(*d, at.0 as int, at.1 as int, p as int));
            lemma_closed_port(*d, at.0 as int, at.1 as int, p as int);
        }
        assert(own.den().guards =~= pin.den().guards);
    }
    if p >= said.0.inputs.len() || check_before_own(&said.0.inputs[p].members) != check_before_own(
        &k.inputs[p].members,
    ) || find_member_block(&said.0.inputs[p].view, &said.0.inputs[p].members).is_some()
        != find_member_block(&k.inputs[p].view, &k.inputs[p].members).is_some() {
        return Err(WordsFault::Tokens);
    }
    find_tables(d, at, po, p, (said, (k, &unit.binding)), cs)
}

/// The store whose tables port `p` of the unit reads: `port_reads` of the unit asked as `of.0`, and
/// `cut_over` of the unit `of.1` as it stands, over tables that are there when the unit starts.
fn find_tables(
    d: &DeploymentData,
    at: (usize, usize),
    po: &InvocationPlaces,
    p: usize,
    of: ((&ContractData, &BindingData), (&ContractData, &BindingData)),
    cs: &mut CopyChains,
) -> (r: Result<(), WordsFault>)
    requires
        input_bounds_ok(*d),
        at.0 < d.plans@.len(),
        p < of.1.0.inputs@.len() && p < of.1.1.inputs@.len(),
        old(cs).of(*d, at.0 as int),
    ensures
        final(cs).of(*d, at.0 as int),
        r is Ok ==> exists|e: int, there: CellTables|
            0 <= e < po.cells@.len() && #[trigger] port_reads(
                *d,
                at.0 as int,
                po.requests_param,
                *of.0.0,
                *of.0.1,
                p as int,
                (po.cells@[e].at, there),
            ) && tables_before(*d, at.0 as int, po.cells@[e].at, there, at.1 as int) && cut_over(
                *of.1.0,
                *of.1.1,
                p as int,
                there,
            ),
{
    let (said, stands) = of;
    let (k, binding) = said;
    if p >= k.inputs.len() || p >= binding.inputs.len() {
        return Err(WordsFault::Ports);
    }
    let (Some(pin), Some(own)) = (&binding.inputs[p].pin, &k.inputs[p].pin) else {
        return Err(WordsFault::Ports);
    };
    if pin.guards.len() != 2 || own.guards.len() != 2 || pin.guards[0].words.is_empty() {
        return Err(WordsFault::Form);
    }
    if !affine_eq(&own.guards[0], &pin.guards[0]) || !affine_eq(&own.guards[1], &pin.guards[1])
        || !linear_eq(&own.count, &pin.count) {
        return Err(WordsFault::Ports);
    }
    let b = pin.guards[0].words[0].1.buffer;
    let blocks = find_block_size(&binding.inputs[p].index);
    let stored = find_member_block(&k.inputs[p].view, &k.inputs[p].members).is_some();
    let mut why = WordsFault::Form;
    let mut e: usize = 0;
    while e < po.cells.len()
        invariant
            input_bounds_ok(*d),
            at.0 < d.plans@.len(),
            cs.of(*d, at.0 as int),
            p < binding.inputs@.len() && p < k.inputs@.len() && said == (k, binding),
            of == (said, stands) && p < stands.0.inputs@.len() && p < stands.1.inputs@.len(),
            stored == stored_port(*k, p as int),
            binding.inputs@[p as int].pin == Some(*pin) && k.inputs@[p as int].pin == Some(*own),
            by_blocks(binding.inputs@[p as int].index.den()) == (blocks matches Some(block) && block
                >= 2),
            blocks matches Some(block) ==> block_end(
                binding.inputs@[p as int].index.den(),
                block as int,
            ),
            pin.guards@.len() == 2 && own.guards@.len() == 2,
            own.guards@[0].den() == pin.guards@[0].den() && own.guards@[1].den()
                == pin.guards@[1].den() && own.count.den() == pin.count.den(),
        decreases po.cells@.len() - e,
    {
        let t = &po.cells[e].at;
        match tables_in(d, at, t, b, cs) {
            Ok(there) => {
                let ghost mut form: ReadForm = arbitrary();
                let counted = stored || match blocks {
                    Some(block) if block >= 2 => match blocks_are_read(
                        &d.plans[at.0].frame,
                        k,
                        binding,
                        p,
                        &there,
                        block,
                    ) {
                        Some(f) => {
                            proof {
                                form = f@;
                            }
                            true
                        },
                        None => false,
                    },
                    _ => counts_steps(&k.inputs[p].members, &binding.inputs[p].index, &there),
                };
                if guards_are(&pin.guards[0], &pin.guards[1], &there) && counted && range_is(
                    d,
                    at.0,
                    &pin.count,
                    po.requests_param,
                    t,
                ) {
                    if !check_cut_over(stands.0, stands.1, p, &there) {
                        why = WordsFault::OldRows;
                        e += 1;
                        continue;
                    }
                    proof {
                        lemma_port_reads(
                            *d,
                            at.0 as int,
                            po.requests_param,
                            (*k, *binding, p as int),
                            (*pin, *own),
                            (po.cells@[e as int].at, there),
                            form,
                        );
                        assert(*said.0 == *k && *said.1 == *binding);
                        assert(port_reads(
                            *d,
                            at.0 as int,
                            po.requests_param,
                            *said.0,
                            *said.1,
                            p as int,
                            (po.cells@[e as int].at, there),
                        ));
                        assert(tables_before(
                            *d,
                            at.0 as int,
                            po.cells@[e as int].at,
                            there,
                            at.1 as int,
                        ));
                        assert(of.0 == said && of.1 == stands);
                        assert(cut_over(*of.1.0, *of.1.1, p as int, there));
                        assert(0 <= e < po.cells@.len() && port_reads(
                            *d,
                            at.0 as int,
                            po.requests_param,
                            *of.0.0,
                            *of.0.1,
                            p as int,
                            (po.cells@[e as int].at, there),
                        ));
                    }
                    return Ok(());
                }
            },
            Err(f) => {
                if e == 0 {
                    why = f;
                }
            },
        }
        e += 1;
    }
    Err(why)
}

/// Checks `block_written` for port `p` of unit `at.1` of plan `at.0`. It holds trivially for a port
/// that names each position.
fn check_block(
    d: &DeploymentData,
    at: (usize, usize),
    po: &InvocationPlaces,
    p: usize,
    cs: &mut CopyChains,
) -> (r: Result<(), WordsFault>)
    requires
        input_bounds_ok(*d) && closed_blocks_stored(*d),
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].units@.len(),
        d.plans@[at.0 as int].units@[at.1 as int].contract.0 < d.contracts@.len(),
        p < d.plans@[at.0 as int].units@[at.1 as int].binding.inputs@.len(),
        p < d.contracts@[d.plans@[at.0 as int].units@[at.1 as int].contract.0 as int].inputs@.len(),
        old(cs).of(*d, at.0 as int),
    ensures
        final(cs).of(*d, at.0 as int),
        r is Ok ==> block_written(*d, at.0 as int, *po, at.1 as int, p as int),
{
    let unit = &d.plans[at.0].units[at.1];
    let block = find_block_size(&unit.binding.inputs[p].index).unwrap_or(1);
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(unit.contract.0 < n);
    let port = &d.contracts[unit.contract.0 as usize].inputs[p];
    let older = find_member_block(&port.view, &port.members).is_some();
    if block >= 2 && !older {
        return check_written(d, at, po, p, cs);
    }
    if block >= 2 {
        let Some(s) = po.requests_param else { return Err(WordsFault::Blocks) };
        if !check_older_blocks(&port.view, block, s) {
            return Err(WordsFault::Blocks);
        }
    }
    proof {
        reveal(block_written);
    }
    Ok(())
}

/// Checks `unit_words` for unit `at.1` of plan `at.0`.
fn check_unit(
    d: &DeploymentData,
    at: (usize, usize),
    po: &InvocationPlaces,
    spans: &FactSpans,
    cs: &mut CopyChains,
) -> (r: Result<(), WordsFault>)
    requires
        spans_ok(*d, at.0 as int, *spans),
        input_bounds_ok(*d) && closed_blocks_stored(*d),
        at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].units@.len(),
        old(cs).of(*d, at.0 as int),
        forall|p: int|
            0 <= p < d.plans@[at.0 as int].units@[at.1 as int].binding.inputs@.len()
                ==> #[trigger] window_matches_graph(*d, at.0 as int, *po, at.1 as int, p),
    ensures
        final(cs).of(*d, at.0 as int),
        r is Ok ==> unit_words(*d, at.0 as int, *po, at.1 as int),
{
    proof {
        lemma_bounds_unit(*d, at.0 as int, at.1 as int);
    }
    let unit = &d.plans[at.0].units[at.1];
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(unit.contract.0 < n);
    let k = &d.contracts[unit.contract.0 as usize];
    let b = &unit.binding;
    if check_old_position_key(&b.item_group, &b.item_index) {
        return Err(WordsFault::Olds);
    }
    if check_is_constant(&b.item_group, -2) && !check_by_number(&b.item_group, &b.item_index) {
        let Some(t) = &po.picks else {
            return Err(WordsFault::Picks);
        };
        if !picks_are(&b.item_index, t) || !check_is_part(po.parts.as_slice(), t.at.buf) {
            return Err(WordsFault::Picks);
        }
    }
    if b.inputs.len() != k.inputs.len() {
        return Err(WordsFault::Ports);
    }
    proof {
        reveal(unit_said);
        lemma_contracts_named(*d, at.0 as int);
    }
    // A unit with the batch tokens of one GPU is asked as the step's.
    let as_step = say_unit(d, at.0, at.1, spans, &mut 0);
    let said = match &as_step {
        Some((k2, b2, _)) => (k2, b2),
        None => (k, b),
    };
    if check_range_key(&said.1.item_group, &said.1.item_index, 0)
        && said.1.item_index.linear.constant != 0 {
        return Err(WordsFault::Tokens);
    }
    let mut p: usize = 0;
    while p < b.inputs.len()
        invariant
            unit_said(*d, at.0 as int, at.1 as int, (*said.0, *said.1)) && from_first_token(
                *said.1,
            ),
            input_bounds_ok(*d) && closed_blocks_stored(*d),
            at.0 < d.plans@.len() && at.1 < d.plans@[at.0 as int].units@.len(),
            *unit == d.plans@[at.0 as int].units@[at.1 as int],
            unit.contract.0 < d.contracts@.len(),
            *b == unit.binding,
            b.inputs@.len() == d.contracts@[unit.contract.0 as int].inputs@.len(),
            p <= b.inputs@.len(),
            cs.of(*d, at.0 as int),
            forall|x: int|
                0 <= x < p ==> #[trigger] port_words(*d, at.0 as int, *po, at.1 as int, x),
            forall|x: int|
                0 <= x < p ==> #[trigger] block_written(*d, at.0 as int, *po, at.1 as int, x),
        decreases b.inputs@.len() - p,
    {
        check_port(d, at, po, p, said, cs)?;
        check_block(d, at, po, p, cs)?;
        p += 1;
    }
    proof {
        reveal(unit_words);
    }
    Ok(())
}

/// **Checks `names_words` for plan `q`**, whose tables are at `po`, once when the session opens. It
/// refuses the first unit whose names read other words, or read them before they are there. `cs`:
/// what the plan's copies say.
pub fn check_words(d: &DeploymentData, q: usize, po: &InvocationPlaces, cs: &mut CopyChains) -> (r:
    Result<(), WordsRefused>)
    requires
        input_bounds_ok(*d) && closed_blocks_stored(*d),
        q < d.plans@.len(),
        old(cs).of(*d, q as int),
        admissible_data(d.den().reference_graph, d.den().cert),
    ensures
        final(cs).of(*d, q as int),
        r is Ok ==> names_words(*d, q as int, *po),
{
    check_windows(d, q, po)?;
    proof {
        lemma_contracts_named(*d, q as int);
    }
    // What the units with one GPU's tokens ask, walked once for all of them.
    let spans = build_card_spans(d, q, &mut 0);
    let mut u: usize = 0;
    while u < d.plans[q].units.len()
        invariant
            spans_ok(*d, q as int, spans),
            input_bounds_ok(*d) && closed_blocks_stored(*d),
            q < d.plans@.len(),
            u <= d.plans@[q as int].units@.len(),
            cs.of(*d, q as int),
            forall|v: int, p: int|
                0 <= v < d.plans@[q as int].units@.len() && 0 <= p
                    < d.plans@[q as int].units@[v].binding.inputs@.len()
                    ==> #[trigger] window_matches_graph(*d, q as int, *po, v, p),
            forall|x: int| 0 <= x < u ==> #[trigger] unit_words(*d, q as int, *po, x),
        decreases d.plans@[q as int].units@.len() - u,
    {
        if let Err(why) = check_unit(d, (q, u), po, &spans, cs) {
            return Err(WordsRefused { unit: u, why });
        }
        u += 1;
    }
    proof {
        reveal(names_words);
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod blocks_tests;
