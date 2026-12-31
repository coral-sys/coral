//! **From which tables of a record's block a plan that only proposes looks up its tokens**
//! (`token_tables`). The session holds the words of these tables, and of no other, against the text
//! of each request. A token that the caller asks for by its name (one of the prompt, or one that
//! was delivered) may stand in these tables only, and at the last place of a page stands one fixed
//! number.
//!
//! **How they are found.** A plan that proposes states no value, so nothing in it says which of its
//! tables holds tokens; positions and lengths are whole numbers too. But the network looks its
//! tokens up in the model's own table of rows, and of that table a serving plan does say what it
//! is: the weight that some computed value takes beside the leaf by which the decode rule gives a
//! step its token (`looked_up`). It is known by its tiles: another weight in the same allocation is
//! none (`rows_apart`). So: in each event of the proposing plan that reads of that weight, whatever
//! it reads of the record's own upload is one table, and that table is on the list. An event that
//! reads two there is refused, since nobody could tell which of them the kernel looks up.
//!
//! An event that finds its tokens on the card, as a further pass does with the token that the one
//! before it proposed, reads of no upload and needs no table. The first event that looks a token up
//! is of the first pass, whose rows stay: where there is a table, it reads the first of the list
//! (`first_lookup`), and a plan whose first lookup is on the card and a later one in the block is
//! refused. That a plan which keeps rows has a table at all is asked where its block's writer is
//! opened (coral-runtime-table-checks, `record_writer/plain.rs`).
//!
//! **A network whose cached positions rest on no token of the record** needs no such table
//! (`kept_before_tokens`): every row that its first pass keeps is written before any token is
//! looked up, in a table or on the card. That is read off the order of the plan's events. Cached
//! positions are those in memory where older ones stay, as the rule for what the first pass fills
//! has them (`rows_stay`): a kernel that stores them may write a scratch beside, which other
//! kernels write too. It counts only where some proposing plan of the deployment is seen to look a
//! token up in the model's rows (`looks_somewhere`): a network with a table of rows of its own
//! would look its tokens up where nobody sees it.
//!
//! **A network whose cached positions rest on tokens** takes every one of them, up to the last row
//! that its first pass keeps, from the one table that the session holds against the text, or from
//! the same words of the block on another GPU (`first_pass_held`).
//!
//! What is not said: that a network's first pass has no table of rows of its own, in which it looks
//! tokens up unseen; its lookups are read off the model's table alone. What the model left for the
//! network at a place is made of the tokens up to that place; that is the model's own order, and
//! not asked here.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
mod find;
mod held;

#[cfg(verus_keep_ghost)]
use crate::first_fills::rows_stay;
use crate::first_fills::rows_may_stay;
use crate::first_positions::{
    alloc_of, buffer_of, copies_alone_x, ends_older_positions_x, event_x, written_by_proposals,
    writes_of,
};
#[cfg(verus_keep_ghost)]
use crate::first_positions::{
    all_noted, all_writes, at_den, copies_alone, ends_older_positions, event_at,
    lemma_write_on_list, proposal_writes, is_word_of_table,
};
#[cfg(verus_keep_ghost)]
use crate::proposals::proposes;
use crate::proposals::proposes_x;
#[cfg(verus_keep_ghost)]
use crate::kept_stated::{is_write, kind_at, written_buffer};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::steps::count;
use coral_plan_units::paged_read::TableAt;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

pub use held::first_pass_held_x;

use find::{list_one, list_unit, listed};
#[cfg(verus_keep_ghost)]
use find::{lemma_copy_there, lemma_weight_there};

verus! {

// ---------------------------------------------------------------- The statement
/// Argument `x` of the body node is the port that the unit's binding gives the node `n`: its
/// number.
// verus-lint: allow(no-new-open-spec): one argument of a body node, and one entry of a binding
pub open spec fn port_of(k: ContractData, u: UnitData, b: int, x: int) -> Option<int> {
    match k.body@[b].args@[x] {
        OperandData::Input(i) => if i < u.binding.inputs@.len() && i < k.inputs@.len() {
            Some(i as int)
        } else {
            None
        },
        _ => None,
    }
}

/// Body node `at.2` of unit `at.1` of plan `at.0` takes the leaf `input`, and beside it a weight.
#[verifier::opaque]
pub open spec fn takes_token(
    d: DeploymentData,
    input: NodeIx,
    at: (int, int, int),
    weight: int,
) -> bool {
    let (p, u) = (d.plans@[at.0], d.plans@[at.0].units@[at.1]);
    let k = d.contracts@[u.contract.0 as int];
    &&& 0 <= at.0 < d.plans@.len() && 0 <= at.1 < p.units@.len() && u.contract.0
        < d.contracts@.len() && 0 <= at.2 < k.body@.len()
    &&& exists|x: int|
        0 <= x < k.body@[at.2].args@.len() && (#[trigger] port_of(k, u, at.2, x) matches Some(i)
            && u.binding.inputs@[i].node.base == input && u.binding.inputs@[i].node.sub == 0)
    &&& exists|y: int|
        0 <= y < k.body@[at.2].args@.len() && #[trigger] port_of(k, u, at.2, y) == Some(weight)
            && kind_at(d, u.binding.inputs@[weight].node) == Some(OpKindData::Weight)
}

/// A buffer of rows that a token looks up: that of plan `plan` which is the `count` tiles of the
/// allocation `alloc` from tile `first` on. Several weights may lie in one allocation, each in
/// tiles of its own.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct RowsPlace {
    /// The plan that says so.
    pub plan: usize,
    /// The allocation.
    pub alloc: u64,
    /// Its first tile.
    pub first: u64,
    /// How many tiles it has.
    pub count: u64,
}

/// **`h` holds the rows that a step looks up by its token**: some computed value takes a weight
/// there beside the leaf `input`.
#[verifier::opaque]
pub open spec fn looked_up(d: DeploymentData, input: NodeIx, h: RowsPlace) -> bool {
    exists|at: (int, int, int), i: int, c: int| #[trigger] weight_cell(d, input, at, i, c, h)
}

/// Both plans have the allocation `al` in the same tiles, each as many bytes long as its number
/// says.
#[verifier::opaque]
pub open spec fn same_tiles(f: FrameData, g: FrameData, al: u64) -> bool {
    let (a, b) = (f.allocs@[al as int].tiles@, g.allocs@[al as int].tiles@);
    &&& al < f.allocs@.len() && al < g.allocs@.len() && a.len() == b.len()
    &&& forall|k: int| 0 <= k < a.len() ==> one_length(#[trigger] a[k], b[k])
}

/// The two lengths are one number, and none below 0.
// verus-lint: allow(no-new-open-spec): six comparisons
pub open spec fn one_length(a: LinearData, b: LinearData) -> bool {
    a.constant == b.constant && a.constant >= 0 && a.terms@.len() == 0 && b.terms@.len() == 0
        && a.stride_terms@.len() == 0 && b.stride_terms@.len() == 0
}

/// **No byte is in both**: `h`, and the buffer `b` of plan `q`. They lie in two allocations, or in
/// tiles of one that do not overlap, where both plans cut it into the same tiles.
// verus-lint: allow(no-new-open-spec): the tiles of two buffers compared
pub open spec fn rows_apart(d: DeploymentData, h: RowsPlace, q: int, b: BufferData) -> bool {
    h.alloc != b.alloc || ((h.first + h.count <= b.first || b.first + b.count <= h.first)
        && same_tiles(d.plans@[h.plan as int].frame, d.plans@[q].frame, h.alloc))
}

/// Buffer `b` of plan `q` may have bytes of the rows that a token looks up.
#[verifier::opaque]
pub open spec fn has_token_rows(d: DeploymentData, q: int, input: NodeIx, b: BufferData) -> bool {
    exists|h: RowsPlace| #[trigger] looked_up(d, input, h) && !rows_apart(d, h, q, b)
}

/// Cell `c` of port `i`, a weight that the node `at` takes beside the token, lies in the buffer
/// `h`.
// verus-lint: allow(no-new-open-spec): one cell of a port
pub open spec fn weight_cell(
    d: DeploymentData,
    input: NodeIx,
    at: (int, int, int),
    i: int,
    c: int,
    h: RowsPlace,
) -> bool {
    let (p, u) = (d.plans@[at.0], d.plans@[at.0].units@[at.1]);
    let cs = d.contracts@[u.contract.0 as int].inputs@[i].view.cells@;
    &&& takes_token(d, input, at, i) && 0 <= c < cs.len() && cs[c].buffer.0 < p.frame.buffers@.len()
        && is_place(h, at.0, p.frame.buffers@[cs[c].buffer.0 as int])
}

/// `h` is the buffer `b` of plan `p`.
// verus-lint: allow(no-new-open-spec): four comparisons
pub open spec fn is_place(h: RowsPlace, p: int, b: BufferData) -> bool {
    h.plan == p && h.alloc == b.alloc && h.first == b.first && h.count == b.count
}

/// A unit of plan `q` that is a copy fills the allocation `al`: a record's upload does.
#[verifier::opaque]
pub open spec fn copied_in(d: DeploymentData, q: int, al: u64) -> bool {
    exists|w: (int, int, int, int)| #[trigger]
        is_write(d, q, w) && written_buffer(d, q, w) < d.plans@[q].frame.buffers@.len()
            && d.plans@[q].frame.buffers@[written_buffer(d, q, w) as int].alloc == al
            && copies_alone(d, q, w.0)
}

/// The cell is of the i32 table `t`: word 0 of the table is where it starts.
// verus-lint: allow(no-new-open-spec): four comparisons
pub open spec fn cell_of_table(c: CellData, t: TableAt) -> bool {
    c.buffer.0 == t.buf && c.width == 4 && c.offset.words@.len() == 0 && c.offset.linear.constant
        == 4 * t.at
}

/// Event `at` of plan `q` reads of the rows that a step looks up by its token.
#[verifier::opaque]
pub open spec fn reads_token_rows(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    at: (int, int),
) -> bool {
    reads_rows(d, q, input, event_at(d, q, at).reads@)
}

/// Some of the reads `rs` of plan `q` has a cell in a buffer that may have such rows.
#[verifier::opaque]
pub open spec fn reads_rows(d: DeploymentData, q: int, input: NodeIx, rs: Seq<ViewData>) -> bool {
    let f = d.plans@[q].frame;
    exists|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && (#[trigger] rs[x].cells@[c]).buffer.0
            < f.buffers@.len() && has_token_rows(
            d,
            q,
            input,
            f.buffers@[rs[x].cells@[c].buffer.0 as int],
        )
}

/// Whatever the event `at` reads of the record's upload is the table `t`.
#[verifier::opaque]
pub open spec fn reads_one_table(d: DeploymentData, q: int, at: (int, int), t: TableAt) -> bool {
    let (f, rs) = (d.plans@[q].frame, event_at(d, q, at).reads@);
    forall|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && (#[trigger] rs[x].cells@[c]).buffer.0
            < f.buffers@.len() && copied_in(d, q, f.buffers@[rs[x].cells@[c].buffer.0 as int].alloc)
            ==> cell_of_table(rs[x].cells@[c], t)
}

/// The event `at` reads nothing of the record's upload.
#[verifier::opaque]
pub open spec fn reads_no_upload(d: DeploymentData, q: int, at: (int, int)) -> bool {
    let (f, rs) = (d.plans@[q].frame, event_at(d, q, at).reads@);
    forall|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && (#[trigger] rs[x].cells@[c]).buffer.0
            < f.buffers@.len() ==> !copied_in(
            d,
            q,
            f.buffers@[rs[x].cells@[c].buffer.0 as int].alloc,
        )
}

/// Event `at` is one of plan `q`.
// verus-lint: allow(no-new-open-spec): the range of `event_at`'s argument
pub open spec fn is_event(d: DeploymentData, q: int, at: (int, int)) -> bool {
    &&& 0 <= at.0 < d.plans@[q].units@.len() && d.plans@[q].units@[at.0].contract.0
        < d.contracts@.len()
    &&& 0 <= at.1 < d.contracts@[d.plans@[q].units@[at.0].contract.0 as int].events@.len()
}

/// **The tokens of plan `q` stand in the tables `ts` of its record's upload, and in no other**:
/// each event that looks a token up finds it in one table of the list, or on the card. `input` is
/// the leaf by which the decode rule gives a step its token.
#[verifier::opaque]
pub open spec fn token_tables(d: DeploymentData, q: int, input: NodeIx, ts: Seq<TableAt>) -> bool {
    forall|at: (int, int)| #[trigger]
        is_event(d, q, at) && reads_token_rows(d, q, input, at) ==> tokens_found(d, q, at, ts)
}

/// The event finds its tokens in one table of the list, or on the card.
#[verifier::opaque]
pub open spec fn tokens_found(d: DeploymentData, q: int, at: (int, int), ts: Seq<TableAt>) -> bool {
    reads_no_upload(d, q, at) || exists|n: int|
        0 <= n < ts.len() && reads_one_table(d, q, at, #[trigger] ts[n])
}

/// Event `a` runs in front of event `b`.
// verus-lint: allow(no-new-open-spec): the order of two pairs
pub open spec fn in_front(a: (int, int), b: (int, int)) -> bool {
    a.0 < b.0 || (a.0 == b.0 && a.1 < b.1)
}

/// **The first table is that of the first lookup**: no event in front of the one that reads it
/// looks a token up.
#[verifier::opaque]
pub open spec fn first_lookup(d: DeploymentData, q: int, input: NodeIx, ts: Seq<TableAt>) -> bool {
    ts.len() > 0 ==> exists|e: (int, int)| #[trigger] looks_first(d, q, input, e, ts[0])
}

/// Event `e` looks a token up in the table `t`, and none in front of it does anywhere.
#[verifier::opaque]
pub open spec fn looks_first(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    e: (int, int),
    t: TableAt,
) -> bool {
    &&& is_event(d, q, e) && reads_token_rows(d, q, input, e) && !reads_no_upload(d, q, e)
        && reads_one_table(d, q, e, t)
    &&& forall|a: (int, int)| #[trigger]
        is_event(d, q, a) && in_front(a, e) ==> !reads_token_rows(d, q, input, a)
}

/// The event of the written cell `w` asks a fact of a cache write that says by the lengths `t`
/// where older rows end.
#[verifier::opaque]
pub open spec fn writes_by(d: DeploymentData, q: int, w: (int, int, int, int), t: TableAt) -> bool {
    exists|i: int|
        0 <= i < event_at(d, q, (w.0, w.1)).int_pre@.len() && ends_older_positions(
            #[trigger] event_at(d, q, (w.0, w.1)).int_pre@[i],
            t,
        )
}

/// The event of the written cell `w` says so by the lengths of one of the tables `ts`: a pass has a
/// table on each GPU, one copy of the same words.
#[verifier::opaque]
pub open spec fn writes_by_one(
    d: DeploymentData,
    q: int,
    w: (int, int, int, int),
    ts: Seq<TableAt>,
) -> bool {
    exists|n: int| 0 <= n < ts.len() && writes_by(d, q, w, #[trigger] ts[n])
}

/// Some plan that only proposes looks a token up in the model's rows: so the network's lookups are
/// seen. A plan of the first pass alone may have none itself.
#[verifier::opaque]
pub open spec fn looks_somewhere(d: DeploymentData, input: NodeIx) -> bool {
    exists|p: int, a: (int, int)|
        0 <= p < d.plans@.len() && proposes(d, p) && #[trigger] is_event(d, p, a)
            && reads_token_rows(d, p, input, a)
}

/// **What the first pass keeps rests on no token of the record**: each write of the plan into an
/// allocation where rows stay (`rows_stay`) is one of a pass, and those of the pass whose lengths
/// are the tables `ts`, one on each GPU, all stand in front of every event that looks a token up.
#[verifier::opaque]
pub open spec fn kept_before_tokens(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    ts: Seq<TableAt>,
) -> bool {
    &&& looks_somewhere(d, input)
    &&& forall|w: (int, int, int, int), al: u64| #[trigger]
        proposal_writes(d, q, w, al) && rows_stay(d, al) ==> of_a_pass(d, q, w) && (writes_by_one(
            d,
            q,
            w,
            ts,
        ) ==> no_token_yet(d, q, input, (w.0, w.1)))
}

/// The write goes by some lengths.
#[verifier::opaque]
pub open spec fn of_a_pass(d: DeploymentData, q: int, w: (int, int, int, int)) -> bool {
    exists|t: TableAt| #[trigger] writes_by(d, q, w, t)
}

/// No event up to `at`, itself included, looks a token up.
#[verifier::opaque]
pub open spec fn no_token_yet(d: DeploymentData, q: int, input: NodeIx, at: (int, int)) -> bool {
    forall|a: (int, int)| #[trigger]
        is_event(d, q, a) && !in_front(at, a) ==> !reads_token_rows(d, q, input, a)
}

/// The cell is of one of the tables `hs`.
#[verifier::opaque]
pub open spec fn held_cell(c: CellData, hs: Seq<TableAt>) -> bool {
    exists|n: int| 0 <= n < hs.len() && cell_of_table(c, #[trigger] hs[n])
}

/// The cell holds numbers of 16 bits at the most. None of them stands for a token, if the model has
/// a token whose number needs more: a kernel that looks tokens up takes them all in one kind of
/// number. Whether it has one, the decode rule says.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn no_token(c: CellData) -> bool {
    c.width <= 2
}

/// Buffer `b` of plan `q` is one that a token looks up: the same tiles of the same allocation,
/// which both plans cut alike.
#[verifier::opaque]
pub open spec fn is_token_rows(d: DeploymentData, q: int, input: NodeIx, b: BufferData) -> bool {
    exists|h: RowsPlace| #[trigger]
        looked_up(d, input, h) && h.alloc == b.alloc && h.first == b.first && h.count == b.count
            && same_tiles(d.plans@[h.plan as int].frame, d.plans@[q].frame, h.alloc)
}

/// **Event `a` of plan `q` takes its tokens from the tables `hs`, and could take them from nowhere
/// else**: it reads of one of them, and whatever else it reads is of the rows that a token looks
/// up, or, where `wide` says that the model has a token whose number needs more than 16 bits,
/// numbers of 16 bits at the most: a kernel may look up and do more in one launch, with a row that
/// the model left and the weights of its norms.
#[verifier::opaque]
pub open spec fn takes_held(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    a: (int, int),
    hs: Seq<TableAt>,
    wide: bool,
) -> bool {
    let f = d.plans@[q].frame;
    let rs = event_at(d, q, a).reads@;
    &&& exists|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && held_cell(
            #[trigger] rs[x].cells@[c],
            hs,
        )
    &&& forall|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() ==> held_cell(
            #[trigger] rs[x].cells@[c],
            hs,
        ) || (wide && no_token(rs[x].cells@[c])) || (rs[x].cells@[c].buffer.0 < f.buffers@.len()
            && is_token_rows(d, q, input, f.buffers@[rs[x].cells@[c].buffer.0 as int]))
}

/// Every event up to `at`, itself included, that looks a token up takes it from the tables `hs`.
#[verifier::opaque]
pub open spec fn held_till(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    at: (int, int),
    hs: Seq<TableAt>,
    wide: bool,
) -> bool {
    forall|a: (int, int)| #[trigger]
        is_event(d, q, a) && !in_front(at, a) && reads_token_rows(d, q, input, a) ==> takes_held(
            d,
            q,
            input,
            a,
            hs,
            wide,
        )
}

/// **What the first pass keeps is made of tokens from the tables `hs` alone**, as far as it is made
/// of tokens: up to each write of the pass whose lengths are the tables `ts`, whatever looks a
/// token up takes it there. Whoever holds these tables against the text has held all of it; a
/// lookup on the card, or in a second table of the block, stands behind these rows.
#[verifier::opaque]
pub open spec fn first_pass_held(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    ts: Seq<TableAt>,
    hs: Seq<TableAt>,
    wide: bool,
) -> bool {
    forall|w: (int, int, int, int), al: u64| #[trigger]
        proposal_writes(d, q, w, al) && writes_by_one(d, q, w, ts) ==> held_till(
            d,
            q,
            input,
            (w.0, w.1),
            hs,
            wide,
        )
}

// ---------------------------------------------------------------- Deciding it
/// The event for which a plan is refused. For `token_tables_of`: it looks a token up and could take
/// it from two tables of the upload, or it is the first that finds its tokens in the block and one
/// in front of it found them on the card. For `first_pass_held_x`: it looks a token up elsewhere
/// than in the held tables, in front of a row that the first pass keeps. Event 0 of a unit stands
/// also for a unit whose contract does not exist, and event 0 of unit 0 for a deployment whose
/// weights or writes cannot be listed.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct TokensUnclear {
    /// The unit.
    pub unit: usize,
    /// The event in the unit.
    pub event: usize,
}

/// Buffer `b` of plan `p`, as a place.
spec fn place_of(p: usize, b: BufferData) -> RowsPlace {
    RowsPlace { plan: p, alloc: b.alloc, first: b.first, count: b.count }
}

/// The list has the place of each weight that a node of unit `u` of plan `p` in front of node `b`
/// takes beside the token.
#[verifier::opaque]
spec fn unit_listed(
    d: DeploymentData,
    input: NodeIx,
    p: int,
    u: int,
    b: int,
    l: Seq<RowsPlace>,
) -> bool {
    forall|n: int, i: int, c: int, h: RowsPlace|
        0 <= n < b && #[trigger] weight_cell(d, input, (p, u, n), i, c, h) ==> l.contains(h)
}

/// Every place that a step looks up by its token. `None`: a unit names a contract that there is
/// not.
fn find_token_lookups(d: &DeploymentData, input: NodeIx, steps: &mut u64) -> (r: Option<
    Vec<RowsPlace>,
>)
    ensures
        r matches Some(l) ==> forall|h: RowsPlace| #[trigger]
            looked_up(*d, input, h) == l@.contains(h),
{
    let mut l: Vec<RowsPlace> = Vec::new();
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            p <= d.plans@.len() && forall|x: RowsPlace| #[trigger]
                l@.contains(x) ==> looked_up(*d, input, x),
            forall|at: (int, int, int), i: int, c: int, h: RowsPlace|
                0 <= at.0 < p && #[trigger] weight_cell(*d, input, at, i, c, h) ==> l@.contains(h),
        decreases d.plans@.len() - p,
    {
        let us = &d.plans[p].units;
        count(steps, us.len() as u64);
        let mut u: usize = 0;
        while u < us.len()
            invariant
                p < d.plans@.len() && *us == d.plans@[p as int].units && u <= us@.len() && forall|
                    x: RowsPlace,
                | #[trigger]
                    l@.contains(x) ==> looked_up(*d, input, x),
                forall|at: (int, int, int), i: int, c: int, h: RowsPlace|
                    (0 <= at.0 < p || (at.0 == p && 0 <= at.1 < u)) && #[trigger] weight_cell(
                        *d,
                        input,
                        at,
                        i,
                        c,
                        h,
                    ) ==> l@.contains(h),
            decreases us@.len() - u,
        {
            if us[u].contract.0 >= d.contracts.len() as u64 {
                return None;
            }
            let ghost had = l@;
            list_unit(d, input, p, u, &mut l);
            proof {
                assert forall|at: (int, int, int), i: int, c: int, h: RowsPlace|
                    (0 <= at.0 < p || (at.0 == p && 0 <= at.1 < u + 1)) && #[trigger] weight_cell(
                        *d,
                        input,
                        at,
                        i,
                        c,
                        h,
                    ) implies l@.contains(h) by {
                    if at.0 == p && at.1 == u {
                        reveal(takes_token);
                        reveal(unit_listed);
                        assert(weight_cell(*d, input, (p as int, u as int, at.2), i, c, h));
                    } else {
                        assert(had.contains(h));
                    }
                }
            }
            u += 1;
        }
        proof {
            assert forall|at: (int, int, int), i: int, c: int, h: RowsPlace|
                0 <= at.0 < p + 1 && #[trigger] weight_cell(
                    *d,
                    input,
                    at,
                    i,
                    c,
                    h,
                ) implies l@.contains(h) by {
                reveal(takes_token);
            }
        }
        p += 1;
    }
    proof {
        assert forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) implies l@.contains(h) by {
            let (at, i, c) = lemma_weight_there(*d, input, h);
            assert(weight_cell(*d, input, at, i, c, h));
        }
    }
    Some(l)
}

/// Every allocation that a copy of plan `q` fills. `l`: the plan's writes.
fn find_copied_allocations(
    d: &DeploymentData,
    q: usize,
    l: &Vec<(usize, usize, usize, usize)>,
) -> (r: Vec<u64>)
    requires
        q < d.plans@.len() && all_writes(*d, q as int, l@),
    ensures
        forall|al: u64| #[trigger] copied_in(*d, q as int, al) == r@.contains(al),
{
    let p = &d.plans[q];
    let mut out: Vec<u64> = Vec::new();
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && n <= l@.len() && all_writes(
                *d,
                q as int,
                l@,
            ),
            forall|x: u64| #[trigger] out@.contains(x) ==> copied_in(*d, q as int, x),
            forall|i: int|
                0 <= i < n && copies_alone(*d, q as int, l@[i].0 as int) ==> out@.contains(
                    p.frame.buffers@[written_buffer(
                        *d,
                        q as int,
                        at_den(#[trigger] l@[i]),
                    ) as int].alloc,
                ),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
            *d,
            q as int,
            at_den(l@[n as int]),
        ) < p.frame.buffers@.len()) by {
            reveal(all_writes);
        }
        if copies_alone_x(d, q, w.0) {
            let al = alloc_of(&p.frame, buffer_of(d, q, w));
            assert(copied_in(*d, q as int, al)) by {
                reveal(copied_in);
                assert(is_write(*d, q as int, at_den(l@[n as int])));
            }
            list_one(&mut out, al);
        }
        n += 1;
    }
    proof {
        assert forall|al: u64| #[trigger] copied_in(*d, q as int, al) implies out@.contains(al) by {
            reveal(copied_in);
            reveal(all_writes);
            let w = lemma_copy_there(*d, q as int, al);
            let i = lemma_write_on_list(*d, q as int, l@, w);
            assert(copies_alone(*d, q as int, l@[i].0 as int));
        }
    }
    out
}

/// `same_tiles`, decided.
fn check_same_tiles(f: &FrameData, g: &FrameData, al: u64) -> (r: bool)
    ensures
        r == same_tiles(*f, *g, al),
{
    proof {
        reveal(same_tiles);
    }
    if al >= f.allocs.len() as u64 || al >= g.allocs.len() as u64 {
        return false;
    }
    let (a, b) = (&f.allocs[al as usize].tiles, &g.allocs[al as usize].tiles);
    if a.len() != b.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < a.len()
        invariant
            al < f.allocs@.len() && al < g.allocs@.len() && *a == f.allocs@[al as int].tiles && *b
                == g.allocs@[al as int].tiles,
            a@.len() == b@.len() && k <= a@.len() && forall|i: int|
                0 <= i < k ==> one_length(#[trigger] a@[i], b@[i]),
        decreases a@.len() - k,
    {
        let (x, y) = (&a[k], &b[k]);
        if x.constant != y.constant || x.constant < 0 || x.terms.len() != 0 || y.terms.len() != 0
            || x.stride_terms.len() != 0 || y.stride_terms.len() != 0 {
            assert(!one_length(a@[k as int], b@[k as int]));
            proof {
                reveal(same_tiles);
            }
            return false;
        }
        k += 1;
    }
    true
}

/// `has_token_rows`, decided. `rows`: every place that a token looks up.
fn check_has_token_rows(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    b: &BufferData,
    rows: &Vec<RowsPlace>,
) -> (r: bool)
    requires
        q < d.plans@.len() && forall|h: RowsPlace| #[trigger]
            looked_up(*d, input, h) == rows@.contains(h),
    ensures
        r == has_token_rows(*d, q as int, input, *b),
{
    let mut n: usize = 0;
    while n < rows.len()
        invariant
            q < d.plans@.len() && n <= rows@.len() && forall|h: RowsPlace| #[trigger]
                looked_up(*d, input, h) == rows@.contains(h),
            forall|i: int| 0 <= i < n ==> rows_apart(*d, #[trigger] rows@[i], q as int, *b),
        decreases rows@.len() - n,
    {
        let h = rows[n];
        proof {
            assert(rows@.contains(rows@[n as int]));
            assert(looked_up(*d, input, h));
        }
        if h.alloc == b.alloc {
            let beside = h.first as u128 + h.count as u128 <= b.first as u128 || b.first as u128
                + b.count as u128 <= h.first as u128;
            if h.plan >= d.plans.len() || !beside || !check_same_tiles(
                &d.plans[h.plan].frame,
                &d.plans[q].frame,
                h.alloc,
            ) {
                proof {
                    lemma_place_of_a_plan(*d, input, h);
                    assert(!rows_apart(*d, h, q as int, *b));
                    reveal(has_token_rows);
                }
                return true;
            }
        }
        n += 1;
    }
    proof {
        reveal(has_token_rows);
        assert forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) implies rows_apart(
            *d,
            h,
            q as int,
            *b,
        ) by {
            let i = rows@.index_of(h);
            assert(rows_apart(*d, rows@[i], q as int, *b));
        }
    }
    false
}

/// A place is of a plan that there is.
proof fn lemma_place_of_a_plan(d: DeploymentData, input: NodeIx, h: RowsPlace)
    requires
        looked_up(d, input, h),
    ensures
        h.plan < d.plans@.len(),
{
    reveal(looked_up);
    reveal(takes_token);
}

/// `reads_rows`, decided. `rows`: every place that a token looks up.
fn check_reads_rows(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    rs: &Vec<ViewData>,
    rows: &Vec<RowsPlace>,
) -> (r: bool)
    requires
        q < d.plans@.len() && forall|h: RowsPlace| #[trigger]
            looked_up(*d, input, h) == rows@.contains(h),
    ensures
        r == reads_rows(*d, q as int, input, rs@),
{
    let f = &d.plans[q].frame;
    let mut x: usize = 0;
    while x < rs.len()
        invariant
            q < d.plans@.len() && *f == d.plans@[q as int].frame && x <= rs@.len() && forall|
                h: RowsPlace,
            | #[trigger]
                looked_up(*d, input, h) == rows@.contains(h),
            forall|y: int, c: int|
                0 <= y < x && 0 <= c < rs@[y].cells@.len() && (#[trigger] rs@[y].cells@[c]).buffer.0
                    < f.buffers@.len() ==> !has_token_rows(
                    *d,
                    q as int,
                    input,
                    f.buffers@[rs@[y].cells@[c].buffer.0 as int],
                ),
        decreases rs@.len() - x,
    {
        let cs = &rs[x].cells;
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                q < d.plans@.len() && *f == d.plans@[q as int].frame && x < rs@.len() && *cs
                    == rs@[x as int].cells && c <= cs@.len() && forall|h: RowsPlace| #[trigger]
                    looked_up(*d, input, h) == rows@.contains(h),
                forall|e: int|
                    0 <= e < c && (#[trigger] cs@[e]).buffer.0 < f.buffers@.len()
                        ==> !has_token_rows(
                        *d,
                        q as int,
                        input,
                        f.buffers@[cs@[e].buffer.0 as int],
                    ),
            decreases cs@.len() - c,
        {
            let b = cs[c].buffer.0;
            if b < f.buffers.len() as u64 && check_has_token_rows(
                d,
                q,
                input,
                &f.buffers[b as usize],
                rows,
            ) {
                assert(rs@[x as int].cells@[c as int].buffer.0 == b);
                proof {
                    reveal(reads_rows);
                }
                return true;
            }
            c += 1;
        }
        x += 1;
    }
    proof {
        reveal(reads_rows);
    }
    false
}

/// Some read has a cell in one of the allocations.
#[verifier::opaque]
spec fn reads_in(f: FrameData, rs: Seq<ViewData>, copied: Seq<u64>) -> bool {
    exists|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && (#[trigger] rs[x].cells@[c]).buffer.0
            < f.buffers@.len() && copied.contains(f.buffers@[rs[x].cells@[c].buffer.0 as int].alloc)
}

/// Whatever the reads have in one of the allocations is of the table `t`, or there is nothing.
#[verifier::opaque]
spec fn reads_only(f: FrameData, rs: Seq<ViewData>, copied: Seq<u64>, t: Option<TableAt>) -> bool {
    forall|x: int, c: int|
        0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && (#[trigger] rs[x].cells@[c]).buffer.0
            < f.buffers@.len() && copied.contains(f.buffers@[rs[x].cells@[c].buffer.0 as int].alloc)
            ==> (t matches Some(t) && cell_of_table(rs[x].cells@[c], t))
}

/// The one table that the event reads of the allocations `copied`. `Err`: it reads two, or
/// something that is no table of i32 words; `Ok(None)`: nothing there.
fn one_table(f: &FrameData, rs: &Vec<ViewData>, copied: &Vec<u64>) -> (r: Result<
    Option<TableAt>,
    (),
>)
    ensures
        r matches Ok(Some(_)) ==> reads_in(*f, rs@, copied@),
        r matches Ok(t) ==> reads_only(*f, rs@, copied@, t),
{
    let mut t: Option<TableAt> = None;
    let mut x: usize = 0;
    while x < rs.len()
        invariant
            x <= rs@.len() && (t is Some ==> reads_in(*f, rs@, copied@)),
            forall|y: int, c: int|
                0 <= y < x && 0 <= c < rs@[y].cells@.len() && (#[trigger] rs@[y].cells@[c]).buffer.0
                    < f.buffers@.len() && copied@.contains(
                    f.buffers@[rs@[y].cells@[c].buffer.0 as int].alloc,
                ) ==> (t matches Some(t) && cell_of_table(rs@[y].cells@[c], t)),
        decreases rs@.len() - x,
    {
        let cs = &rs[x].cells;
        let mut c: usize = 0;
        while c < cs.len()
            invariant
                x < rs@.len() && *cs == rs@[x as int].cells && c <= cs@.len() && (t is Some
                    ==> reads_in(*f, rs@, copied@)),
                forall|y: int, c: int|
                    0 <= y < x && 0 <= c < rs@[y].cells@.len() && (
                    #[trigger] rs@[y].cells@[c]).buffer.0 < f.buffers@.len() && copied@.contains(
                        f.buffers@[rs@[y].cells@[c].buffer.0 as int].alloc,
                    ) ==> (t matches Some(t) && cell_of_table(rs@[y].cells@[c], t)),
                forall|e: int|
                    0 <= e < c && (#[trigger] cs@[e]).buffer.0 < f.buffers@.len()
                        && copied@.contains(f.buffers@[cs@[e].buffer.0 as int].alloc) ==> (
                    t matches Some(t) && cell_of_table(cs@[e], t)),
            decreases cs@.len() - c,
        {
            let a = &cs[c];
            if a.buffer.0 < f.buffers.len() as u64 && listed(
                copied,
                f.buffers[a.buffer.0 as usize].alloc,
            ) {
                let k = a.offset.linear.constant;
                if a.width != 4 || a.offset.words.len() != 0 || k < 0 || k % 4 != 0 {
                    return Err(());
                }
                let new = TableAt { buf: a.buffer.0, at: k / 4 };
                match t {
                    Some(o) => if o.buf != new.buf || o.at != new.at {
                        return Err(());
                    },
                    None => {
                        t = Some(new);
                    },
                }
                assert(cell_of_table(*a, new));
                assert(reads_in(*f, rs@, copied@)) by {
                    reveal(reads_in);
                    assert(rs@[x as int].cells@[c as int].buffer.0 < f.buffers@.len());
                }
            }
            c += 1;
        }
        x += 1;
    }
    proof {
        reveal(reads_only);
    }
    Ok(t)
}

/// A longer list has what a shorter one had.
proof fn lemma_more(d: DeploymentData, q: int, at: (int, int), a: Seq<TableAt>, b: Seq<TableAt>)
    requires
        tokens_found(d, q, at, a) && a.is_prefix_of(b),
    ensures
        tokens_found(d, q, at, b),
{
    reveal(tokens_found);
    if !reads_no_upload(d, q, at) {
        let n = choose|n: int| 0 <= n < a.len() && reads_one_table(d, q, at, #[trigger] a[n]);
        assert(b[n] == a[n]);
    }
}

/// What one event does.
enum Looks {
    /// It looks no token up.
    Nothing,
    /// It finds its tokens on the card.
    OnTheCard,
    /// It finds them in this table of the block.
    In(TableAt),
    /// It could take them from two tables.
    Unclear,
}

/// What the search through an event's reads (`one_table`) says of the event: `copied` are the
/// allocations that the upload fills, and `t` the one table that it reads of them.
proof fn lemma_looks(
    d: DeploymentData,
    q: int,
    at: (int, int),
    copied: Seq<u64>,
    t: Option<TableAt>,
)
    requires
        forall|al: u64| #[trigger] copied_in(d, q, al) == copied.contains(al),
        t is Some ==> reads_in(d.plans@[q].frame, event_at(d, q, at).reads@, copied),
        reads_only(d.plans@[q].frame, event_at(d, q, at).reads@, copied, t),
    ensures
        t is None ==> reads_no_upload(d, q, at),
        t matches Some(t) ==> !reads_no_upload(d, q, at) && reads_one_table(d, q, at, t),
{
    let (f, rs) = (d.plans@[q].frame, event_at(d, q, at).reads@);
    reveal(reads_in);
    reveal(reads_only);
    match t {
        None => {
            reveal(reads_no_upload);
        },
        Some(t) => {
            assert(reads_one_table(d, q, at, t)) by {
                reveal(reads_one_table);
            }
            let (x, c) = choose|x: int, c: int|
                0 <= x < rs.len() && 0 <= c < rs[x].cells@.len() && (
                #[trigger] rs[x].cells@[c]).buffer.0 < f.buffers@.len() && copied.contains(
                    f.buffers@[rs[x].cells@[c].buffer.0 as int].alloc,
                );
            assert(copied_in(d, q, f.buffers@[rs[x].cells@[c].buffer.0 as int].alloc));
            assert(!reads_no_upload(d, q, at)) by {
                reveal(reads_no_upload);
            }
        },
    }
}

/// What event `at` of plan `q` does. `rows`: the places that a token looks up; `copied`: the
/// allocations that the record's upload fills.
fn event_looks(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    at: (usize, usize),
    rows: &Vec<RowsPlace>,
    copied: &Vec<u64>,
) -> (r: Looks)
    requires
        q < d.plans@.len() && is_event(*d, q as int, (at.0 as int, at.1 as int)),
        forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
        forall|al: u64| #[trigger] copied_in(*d, q as int, al) == copied@.contains(al),
    ensures
        r is Nothing ==> !reads_token_rows(*d, q as int, input, (at.0 as int, at.1 as int)),
        r is OnTheCard ==> reads_no_upload(*d, q as int, (at.0 as int, at.1 as int)),
        r matches Looks::In(t) ==> reads_token_rows(*d, q as int, input, (at.0 as int, at.1 as int))
            && !reads_no_upload(*d, q as int, (at.0 as int, at.1 as int)) && reads_one_table(
            *d,
            q as int,
            (at.0 as int, at.1 as int),
            t,
        ),
{
    let f = &d.plans[q].frame;
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(d.plans@[q as int].units@[at.0 as int].contract.0 < n);
    let e = &d.contracts[d.plans[q].units[at.0].contract.0 as usize].events[at.1];
    assert(*e == event_at(*d, q as int, (at.0 as int, at.1 as int)));
    if !check_reads_rows(d, q, input, &e.reads, rows) {
        proof {
            reveal(reads_token_rows);
        }
        return Looks::Nothing;
    }
    let t = match one_table(f, &e.reads, copied) {
        Ok(t) => t,
        Err(()) => return Looks::Unclear,
    };
    proof {
        let rs = event_at(*d, q as int, (at.0 as int, at.1 as int)).reads@;
        assert(rs == e.reads@ && *f == d.plans@[q as int].frame);
        assert(reads_token_rows(*d, q as int, input, (at.0 as int, at.1 as int))) by {
            reveal(reads_token_rows);
        }
        lemma_looks(*d, q as int, (at.0 as int, at.1 as int), copied@, t);
    }
    match t {
        Some(t) => Looks::In(t),
        None => Looks::OnTheCard,
    }
}

/// The table, on the list.
fn put(ts: &mut Vec<TableAt>, t: TableAt)
    ensures
        old(ts)@.is_prefix_of(final(ts)@) && final(ts)@.contains(t) && (old(ts)@.len() == 0
            ==> final(ts)@[0] == t),
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len() && *ts == *old(ts),
        decreases ts@.len() - i,
    {
        if ts[i].buf == t.buf && ts[i].at == t.at {
            assert(ts@[i as int] == t);
            return;
        }
        i += 1;
    }
    ts.push(t);
    assert(ts@[ts@.len() - 1] == t);
}

/// **`token_tables` and `first_lookup`, decided**: the tables from which plan `q` looks up its
/// tokens, in the order of its units, so that of its first pass is first. Refused: the first event
/// that could take its tokens from two, and one that finds them in the block where one in front of
/// it found them on the card.
pub fn token_tables_of(d: &DeploymentData, q: usize, input: NodeIx, steps: &mut u64) -> (r: Result<
    Vec<TableAt>,
    TokensUnclear,
>)
    requires
        q < d.plans@.len(),
    ensures
        r matches Ok(ts) ==> token_tables(*d, q as int, input, ts@) && first_lookup(
            *d,
            q as int,
            input,
            ts@,
        ),
{
    let none = TokensUnclear { unit: 0, event: 0 };
    let Some(rows) = find_token_lookups(d, input, steps) else { return Err(none) };
    let Some(l) = writes_of(d, q, steps) else { return Err(none) };
    let copied = find_copied_allocations(d, q, &l);
    let us = &d.plans[q].units;
    let mut ts: Vec<TableAt> = Vec::new();
    // Some event looked a token up on the card, before any did in the block.
    let mut card = false;
    let ghost mut e0 = (0int, 0int);
    let mut u: usize = 0;
    proof {
        reveal(so_far);
    }
    while u < us.len()
        invariant
            q < d.plans@.len() && *us == d.plans@[q as int].units && u <= us@.len(),
            forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
            forall|al: u64| #[trigger] copied_in(*d, q as int, al) == copied@.contains(al),
            so_far(*d, q as int, input, (u as int, 0), ts@, card, e0),
        decreases us@.len() - u,
    {
        let k = us[u].contract.0;
        if k >= d.contracts.len() as u64 {
            return Err(TokensUnclear { unit: u, event: 0 });
        }
        let n = d.contracts[k as usize].events.len();
        let mut j: usize = 0;
        while j < n
            invariant
                q < d.plans@.len() && *us == d.plans@[q as int].units && u < us@.len() && k
                    == us@[u as int].contract.0 && k < d.contracts@.len() && n
                    == d.contracts@[k as int].events@.len() && j <= n,
                forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
                forall|al: u64| #[trigger] copied_in(*d, q as int, al) == copied@.contains(al),
                so_far(*d, q as int, input, (u as int, j as int), ts@, card, e0),
            decreases n - j,
        {
            let ghost (had, was, at, e1) = (ts@, card, (u as int, j as int), e0);
            assert(is_event(*d, q as int, at) && so_far(*d, q as int, input, at, had, was, e1));
            match event_looks(d, q, input, (u, j), &rows, &copied) {
                Looks::Nothing => {
                    proof {
                        assert(!reads_token_rows(*d, q as int, input, at));
                        lemma_event_seen(*d, q as int, input, at, (had, was), (had, was), (e1, e1));
                    }
                },
                Looks::OnTheCard => {
                    card = card || ts.len() == 0;
                    proof {
                        assert(reads_no_upload(*d, q as int, at));
                        lemma_event_seen(
                            *d,
                            q as int,
                            input,
                            at,
                            (had, was),
                            (had, card),
                            (e1, e1),
                        );
                    }
                },
                Looks::In(t) => {
                    if card {
                        return Err(TokensUnclear { unit: u, event: j });
                    }
                    put(&mut ts, t);
                    proof {
                        if had.len() == 0 {
                            e0 = at;
                        }
                        assert(ts@.contains(t) && reads_one_table(*d, q as int, at, t) && (had.len()
                            == 0 ==> ts@[0] == t && e0 == at));
                        lemma_event_seen(
                            *d,
                            q as int,
                            input,
                            at,
                            (had, was),
                            (ts@, card),
                            (e1, e0),
                        );
                    }
                },
                Looks::Unclear => return Err(TokensUnclear { unit: u, event: j }),
            }
            assert(so_far(*d, q as int, input, (u as int, j + 1), ts@, card, e0));
            j += 1;
        }
        proof {
            reveal(so_far);
        }
        u += 1;
    }
    proof {
        reveal(so_far);
        reveal(token_tables);
        reveal(first_lookup);
        assert forall|at: (int, int)| #[trigger]
            is_event(*d, q as int, at) && reads_token_rows(
                *d,
                q as int,
                input,
                at,
            ) implies tokens_found(*d, q as int, at, ts@) by {
            assert(in_front(at, (u as int, 0)));
        }
    }
    Ok(ts)
}

/// What is known of the events in front of `at`: each finds its tokens by the list `ts` or on the
/// card; the first table is that of the first lookup, `e0`; and while there is none, a lookup was
/// on the card (`card`).
#[verifier::opaque]
spec fn so_far(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    at: (int, int),
    ts: Seq<TableAt>,
    card: bool,
    e0: (int, int),
) -> bool {
    &&& forall|a: (int, int)| #[trigger]
        is_event(d, q, a) && in_front(a, at) && reads_token_rows(d, q, input, a) ==> tokens_found(
            d,
            q,
            a,
            ts,
        )
    &&& ts.len() > 0 ==> looks_first(d, q, input, e0, ts[0])
    &&& ts.len() == 0 && !card ==> forall|a: (int, int)| #[trigger]
        is_event(d, q, a) && in_front(a, at) ==> !reads_token_rows(d, q, input, a)
}

/// One event more; `e`: the first lookup in a table as it was known before, and as it is now.
proof fn lemma_event_seen(
    d: DeploymentData,
    q: int,
    input: NodeIx,
    at: (int, int),
    had: (Seq<TableAt>, bool),
    now: (Seq<TableAt>, bool),
    e: ((int, int), (int, int)),
)
    requires
        is_event(d, q, at) && had.0.is_prefix_of(now.0),
        so_far(d, q, input, at, had.0, had.1, e.0) && (had.0.len() > 0 ==> e.0 == e.1),
        ({
            ||| now == had && !reads_token_rows(d, q, input, at)
            ||| now.0 == had.0 && now.1 == (had.1 || had.0.len() == 0) && reads_no_upload(d, q, at)
            ||| !had.1 && !now.1 && now.0.len() > 0 && reads_token_rows(d, q, input, at)
                && !reads_no_upload(d, q, at) && (exists|t: TableAt| #[trigger]
                now.0.contains(t) && reads_one_table(d, q, at, t) && (had.0.len() == 0 ==> now.0[0]
                    == t && e.1 == at))
        }),
    ensures
        so_far(d, q, input, (at.0, at.1 + 1), now.0, now.1, e.1),
{
    reveal(so_far);
    assert forall|a: (int, int)| #[trigger]
        is_event(d, q, a) && in_front(a, (at.0, at.1 + 1)) && reads_token_rows(
            d,
            q,
            input,
            a,
        ) implies tokens_found(d, q, a, now.0) by {
        if a == at {
            reveal(tokens_found);
            if !reads_no_upload(d, q, at) {
                let t = choose|t: TableAt| #[trigger]
                    now.0.contains(t) && reads_one_table(d, q, at, t) && (had.0.len() == 0
                        ==> now.0[0] == t && e.1 == at);
                let n = choose|n: int| 0 <= n < now.0.len() && now.0[n] == t;
                assert(reads_one_table(d, q, at, now.0[n]));
            }
        } else {
            assert(in_front(a, at));
            lemma_more(d, q, a, had.0, now.0);
        }
    }
    if now.0.len() > 0 && had.0.len() == 0 {
        assert(looks_first(d, q, input, at, now.0[0])) by {
            reveal(looks_first);
        }
    }
    if had.0.len() > 0 {
        assert(now.0[0] == had.0[0]);
    }
    if now.0.len() == 0 && !now.1 {
        assert forall|a: (int, int)| #[trigger]
            is_event(d, q, a) && in_front(a, (at.0, at.1 + 1)) implies !reads_token_rows(
            d,
            q,
            input,
            a,
        ) by {
            assert(a == at || in_front(a, at));
        }
    }
}

// ---------------------------------------------------------------- Rows that are kept before a
// token is looked up
/// Some lengths that the event's facts of a cache write go by, or none.
pub(crate) fn some_lengths(e: &EventData) -> (r: Option<TableAt>)
    ensures
        r matches Some(t) ==> exists|i: int|
            0 <= i < e.int_pre@.len() && ends_older_positions(#[trigger] e.int_pre@[i], t),
        r is None ==> forall|i: int, t: TableAt|
            0 <= i < e.int_pre@.len() ==> !#[trigger] ends_older_positions(e.int_pre@[i], t),
{
    let mut i: usize = 0;
    while i < e.int_pre.len()
        invariant
            i <= e.int_pre@.len() && forall|k: int, t: TableAt|
                0 <= k < i ==> !#[trigger] ends_older_positions(e.int_pre@[k], t),
        decreases e.int_pre@.len() - i,
    {
        if let Some(t) = lengths_of(&e.int_pre[i]) {
            return Some(t);
        }
        i += 1;
    }
    None
}

/// The first table that a guard of the fact's second family names with the sign +, in i32 words.
fn lengths_of(a: &AssertData) -> (r: Option<TableAt>)
    ensures
        r matches Some(t) ==> ends_older_positions(*a, t),
        r is None ==> forall|t: TableAt| !ends_older_positions(*a, t),
{
    proof {
        reveal(ends_older_positions);
    }
    let right = match a {
        AssertData::Apart { right, .. } => right,
        _ => return None,
    };
    let mut g: usize = 0;
    while g < right.guards.len()
        invariant
            g <= right.guards@.len() && (a matches AssertData::Apart { right: x, .. } && x
                == *right),
            forall|h: int, x: int, t: TableAt|
                0 <= h < g && 0 <= x < right.guards@[h].words@.len()
                    ==> !#[trigger] is_word_of_table(right.guards@[h].words@[x], t),
        decreases right.guards@.len() - g,
    {
        let ws = &right.guards[g].words;
        let mut x: usize = 0;
        while x < ws.len()
            invariant
                g < right.guards@.len() && *ws == right.guards@[g as int].words && x <= ws@.len()
                    && (a matches AssertData::Apart { right: y, .. } && y == *right),
                forall|y: int, t: TableAt| 0 <= y < x ==> !#[trigger] is_word_of_table(ws@[y], t),
            decreases ws@.len() - x,
        {
            let w = &ws[x].1;
            if ws[x].0 == 1 && matches!(w.kind, WordKindData::I32) {
                let t = TableAt { buf: w.buffer.0, at: w.index.constant };
                assert(ends_older_positions(*a, t)) by {
                    reveal(ends_older_positions);
                    assert(is_word_of_table(right.guards@[g as int].words@[x as int], t));
                }
                return Some(t);
            }
            x += 1;
        }
        g += 1;
    }
    proof {
        reveal(ends_older_positions);
    }
    None
}

/// `writes_by`, decided.
pub(crate) fn check_writes_by(
    d: &DeploymentData,
    q: usize,
    w: (usize, usize, usize, usize),
    t: &TableAt,
) -> (r: bool)
    requires
        q < d.plans@.len() && is_write(*d, q as int, at_den(w)),
    ensures
        r == writes_by(*d, q as int, at_den(w), *t),
{
    let e = event_x(d, q, (w.0, w.1));
    let mut i: usize = 0;
    while i < e.int_pre.len()
        invariant
            *e == event_at(*d, q as int, (w.0 as int, w.1 as int)) && i <= e.int_pre@.len()
                && forall|k: int|
                0 <= k < i ==> !ends_older_positions(#[trigger] e.int_pre@[k], *t),
        decreases e.int_pre@.len() - i,
    {
        if ends_older_positions_x(&e.int_pre[i], t) {
            assert(writes_by(*d, q as int, at_den(w), *t)) by {
                reveal(writes_by);
                assert(ends_older_positions(e.int_pre@[i as int], *t));
            }
            return true;
        }
        i += 1;
    }
    proof {
        reveal(writes_by);
    }
    false
}

/// `writes_by_one`, decided.
pub(crate) fn check_writes_by_one(
    d: &DeploymentData,
    q: usize,
    w: (usize, usize, usize, usize),
    ts: &[TableAt],
) -> (r: bool)
    requires
        q < d.plans@.len() && is_write(*d, q as int, at_den(w)),
    ensures
        r == writes_by_one(*d, q as int, at_den(w), ts@),
{
    let mut n: usize = 0;
    while n < ts.len()
        invariant
            q < d.plans@.len() && is_write(*d, q as int, at_den(w)) && n <= ts@.len() && forall|
                k: int,
            |
                0 <= k < n ==> !writes_by(*d, q as int, at_den(w), #[trigger] ts@[k]),
        decreases ts@.len() - n,
    {
        if check_writes_by(d, q, w, &ts[n]) {
            assert(writes_by_one(*d, q as int, at_den(w), ts@)) by {
                reveal(writes_by_one);
                assert(writes_by(*d, q as int, at_den(w), ts@[n as int]));
            }
            return true;
        }
        n += 1;
    }
    proof {
        reveal(writes_by_one);
    }
    false
}

/// `no_token_yet`, decided. `rows`: the places that a token looks up.
fn check_no_token_yet(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    at: (usize, usize),
    rows: &Vec<RowsPlace>,
) -> (r: bool)
    requires
        q < d.plans@.len() && is_event(*d, q as int, (at.0 as int, at.1 as int)),
        forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
    ensures
        r ==> no_token_yet(*d, q as int, input, (at.0 as int, at.1 as int)),
{
    let us = &d.plans[q].units;
    let len = us.len();
    let mut u: usize = 0;
    while u <= at.0
        invariant
            at.0 < len,
            q < d.plans@.len() && *us == d.plans@[q as int].units && at.0 < us@.len() && u <= at.0
                + 1,
            forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
            forall|a: (int, int)| #[trigger]
                is_event(*d, q as int, a) && a.0 < u && !in_front((at.0 as int, at.1 as int), a)
                    ==> !reads_token_rows(*d, q as int, input, a),
        decreases at.0 + 1 - u,
    {
        let k = us[u].contract.0;
        if k >= d.contracts.len() as u64 {
            return false;
        }
        let es = &d.contracts[k as usize].events;
        let mut j: usize = 0;
        while j < es.len() && (u < at.0 || j <= at.1)
            invariant
                at.0 < len,
                q < d.plans@.len() && *us == d.plans@[q as int].units && at.0 < us@.len() && u
                    <= at.0 && k == us@[u as int].contract.0 && k < d.contracts@.len() && *es
                    == d.contracts@[k as int].events,
                j <= es@.len() && forall|h: RowsPlace| #[trigger]
                    looked_up(*d, input, h) == rows@.contains(h),
                forall|a: (int, int)| #[trigger]
                    is_event(*d, q as int, a) && (a.0 < u || (a.0 == u && a.1 < j)) && !in_front(
                        (at.0 as int, at.1 as int),
                        a,
                    ) ==> !reads_token_rows(*d, q as int, input, a),
            decreases es@.len() - j,
        {
            if check_reads_rows(d, q, input, &es[j].reads, rows) {
                return false;
            }
            assert(!reads_token_rows(*d, q as int, input, (u as int, j as int))) by {
                reveal(reads_token_rows);
                assert(es@[j as int] == event_at(*d, q as int, (u as int, j as int)));
            }
            j += 1;
        }
        u += 1;
    }
    proof {
        reveal(no_token_yet);
    }
    true
}

/// `is_token_rows`, decided. `rows`: every place that a token looks up.
fn check_is_token_rows(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    b: &BufferData,
    rows: &Vec<RowsPlace>,
) -> (r: bool)
    requires
        q < d.plans@.len() && forall|h: RowsPlace| #[trigger]
            looked_up(*d, input, h) == rows@.contains(h),
    ensures
        r ==> is_token_rows(*d, q as int, input, *b),
{
    let mut n: usize = 0;
    while n < rows.len()
        invariant
            q < d.plans@.len() && forall|h: RowsPlace| #[trigger]
                looked_up(*d, input, h) == rows@.contains(h),
        decreases rows@.len() - n,
    {
        let h = rows[n];
        if h.plan < d.plans.len() && h.alloc == b.alloc && h.first == b.first && h.count == b.count
            && check_same_tiles(&d.plans[h.plan].frame, &d.plans[q].frame, h.alloc) {
            assert(rows@.contains(rows@[n as int]));
            assert(looked_up(*d, input, h));
            proof {
                reveal(is_token_rows);
            }
            return true;
        }
        n += 1;
    }
    false
}

/// `looks_somewhere`, decided. `rows`: the places that a token looks up.
fn check_looks_somewhere(
    d: &DeploymentData,
    input: NodeIx,
    rows: &Vec<RowsPlace>,
    steps: &mut u64,
) -> (r: bool)
    requires
        forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
    ensures
        r ==> looks_somewhere(*d, input),
{
    let mut p: usize = 0;
    while p < d.plans.len()
        invariant
            forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
        decreases d.plans@.len() - p,
    {
        let us = &d.plans[p].units;
        let only = proposes_x(d, p, steps);
        let mut u: usize = 0;
        while only && u < us.len()
            invariant
                p < d.plans@.len() && only == proposes(*d, p as int) && *us
                    == d.plans@[p as int].units && forall|h: RowsPlace| #[trigger]
                    looked_up(*d, input, h) == rows@.contains(h),
            decreases us@.len() - u,
        {
            let k = us[u].contract.0;
            if k >= d.contracts.len() as u64 {
                return false;
            }
            let es = &d.contracts[k as usize].events;
            let mut j: usize = 0;
            while j < es.len()
                invariant
                    p < d.plans@.len() && proposes(*d, p as int) && *us == d.plans@[p as int].units
                        && u < us@.len() && k == us@[u as int].contract.0 && k < d.contracts@.len()
                        && *es == d.contracts@[k as int].events,
                    forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
                decreases es@.len() - j,
            {
                if check_reads_rows(d, p, input, &es[j].reads, rows) {
                    let ghost a = (u as int, j as int);
                    proof {
                        assert(is_event(*d, p as int, a) && es@[j as int] == event_at(
                            *d,
                            p as int,
                            a,
                        ));
                        assert(reads_token_rows(*d, p as int, input, a)) by {
                            reveal(reads_token_rows);
                        }
                        reveal(looks_somewhere);
                    }
                    return true;
                }
                j += 1;
            }
            u += 1;
        }
        p += 1;
    }
    false
}

/// **`kept_before_tokens`, decided** for the pass of plan `q` whose lengths are the tables `ts`.
pub fn kept_before_tokens_x(
    d: &DeploymentData,
    q: usize,
    input: NodeIx,
    ts: &[TableAt],
    steps: &mut u64,
) -> (r: bool)
    requires
        q < d.plans@.len() && proposes(*d, q as int),
    ensures
        r ==> kept_before_tokens(*d, q as int, input, ts@),
{
    let Some(rows) = find_token_lookups(d, input, steps) else { return false };
    if !check_looks_somewhere(d, input, &rows, steps) {
        return false;
    }
    let Some(l) = writes_of(d, q, steps) else { return false };
    let Some(ws) = written_by_proposals(d, steps) else { return false };
    let p = &d.plans[q];
    let mut n: usize = 0;
    while n < l.len()
        invariant
            q < d.plans@.len() && *p == d.plans@[q as int] && n <= l@.len() && all_writes(
                *d,
                q as int,
                l@,
            ) && all_noted(*d, ws@),
            forall|h: RowsPlace| #[trigger] looked_up(*d, input, h) == rows@.contains(h),
            forall|i: int|
                0 <= i < n && rows_stay(
                    *d,
                    p.frame.buffers@[written_buffer(
                        *d,
                        q as int,
                        at_den(#[trigger] l@[i]),
                    ) as int].alloc,
                ) ==> of_a_pass(*d, q as int, at_den(l@[i])) && (writes_by_one(
                    *d,
                    q as int,
                    at_den(l@[i]),
                    ts@,
                ) ==> no_token_yet(*d, q as int, input, (l@[i].0 as int, l@[i].1 as int))),
        decreases l@.len() - n,
    {
        let w = l[n];
        assert(is_write(*d, q as int, at_den(l@[n as int])) && written_buffer(
            *d,
            q as int,
            at_den(l@[n as int]),
        ) < p.frame.buffers@.len()) by {
            reveal(all_writes);
        }
        if rows_may_stay(d, alloc_of(&p.frame, buffer_of(d, q, w)), ws.as_slice()) {
            let Some(any) = some_lengths(event_x(d, q, (w.0, w.1))) else { return false };
            assert(of_a_pass(*d, q as int, at_den(l@[n as int]))) by {
                reveal(of_a_pass);
                assert(writes_by(*d, q as int, at_den(l@[n as int]), any)) by {
                    reveal(writes_by);
                }
            }
            assert(is_event(*d, q as int, (w.0 as int, w.1 as int)));
            if check_writes_by_one(d, q, w, ts) && !check_no_token_yet(
                d,
                q,
                input,
                (w.0, w.1),
                &rows,
            ) {
                return false;
            }
        }
        n += 1;
    }
    proof {
        reveal(kept_before_tokens);
        assert forall|w: (int, int, int, int), al: u64| #[trigger]
            proposal_writes(*d, q as int, w, al) && rows_stay(*d, al) implies of_a_pass(
            *d,
            q as int,
            w,
        ) && (writes_by_one(*d, q as int, w, ts@) ==> no_token_yet(
            *d,
            q as int,
            input,
            (w.0, w.1),
        )) by {
            reveal(all_writes);
            let i = lemma_write_on_list(*d, q as int, l@, w);
            assert(rows_stay(
                *d,
                p.frame.buffers@[written_buffer(*d, q as int, at_den(l@[i])) as int].alloc,
            ));
        }
    }
    true
}

} // verus!
