//! **Every row that a read of closed blocks takes is one that the plan keeps**
//! (`closed_blocks_stored`). A value kept once in `k` places is written by the token row whose
//! place ends the block, and a read takes one cached position for each closed block of its request:
//! some are older than the record, some the record writes itself. For each such port of each plan:
//!
//! - **The older rows**: its cell is that of an entry fact about a value kept in the store's pages
//!   (`store_cells`, `reads_store`).
//! - **The new rows**: the plan's own row for the port (`ProofHint::Pieces`, its second piece)
//!   names an output, and an earlier unit stores there what the port reads (`closed_blocks_from`).
//!   The output keeps the port's own value once in `k` places (`out_is_packed` of
//!   coral-plan-units), in the port's cells, of the same token rows. The unit computes the value
//!   itself, or copies it from a port of its own that is named as the very value; and that unit, or
//!   one before it, computes the value's node for each token row. No unit between the two stores
//!   there, whatever value it would store: the rule of a source and its reader (`check_between`),
//!   with no fact that the plan carries.
//!
//! **A port that has the rows from before the record alone** (`stored_port`) is asked for the older
//! rows only. It shows none that the record writes: an operand that goes on from it takes those
//! from the rows of its own launch, and the key rule asks that these are the rows that end the
//! blocks which the port does not show (`coral_plan_units::counted_rows::goes_on_from`). So a plan
//! whose one unit runs the whole step needs no unit in front that stores them. That the next record
//! finds them is no matter of this file: the plan's exit fact says it, whichever unit stored them.
//!
//! All of it is data against data. A row that names no such output is a refusal: nobody looks for
//! another one.
//!
//! What this does not say: that the port which a copying unit reads held what the computing unit
//! had left (the reaching definitions say so of the value: a port has its source in a unit that has
//! ended before). And whose slots the output stores by: a plan has a slot table for each of its
//! stores, and the session, which knows them, compares (`step_write.rs` of the engine).
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
use crate::card_rows::found::{all_tokens_data, check_has_tokens};
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
use crate::fact_spans::{build_card_spans, FactSpans};
#[cfg(verus_keep_ghost)]
use crate::card_rows::{all_tokens, has_tokens, CardTokens};
use crate::store_cells::{check_reads_store, find_kept_by_blocks};
#[cfg(verus_keep_ghost)]
use crate::store_cells::reads_store;
use crate::values_pieces::refuse_piece;
use coral_plan_units::before_record::find_member_block;
#[cfg(verus_keep_ghost)]
use coral_plan_units::before_record::counts_before;
use crate::values_disjoint::name_fits_x;
#[cfg(verus_keep_ghost)]
use crate::values_src::{contracts_named, lemma_unit_den, units_disjoint};
use crate::values_src::{check_between, CAUSE_NAME_OUTSIDE, CAUSE_READ_OUTSIDE};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::refusal::Refusal;
use coral_graph_ir::steps::count;
use coral_plan_ir::terms::{affine_eq, linear_eq};
use coral_plan_analysis::inside::check_view_fits;
use coral_plan_analysis::start_facts::later_facts;
use coral_collections::nested_lists::NestedLists;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::start_facts::{
    lemma_first_asks, lemma_first_events_there, of_first_events, there,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::key_forms::{by_blocks, is_var, batch_token_key};
use coral_plan_units::key_forms::{find_block_size, batch_token_key_x, check_is_variable};
#[cfg(verus_keep_ghost)]
use coral_plan_units::packed_position::{packed_place, packed_places};
#[cfg(verus_keep_ghost)]
use coral_plan_units::paged_read::dims_lin;
use coral_plan_units::unit_packed_out::check_unit_packed_out;
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_packed_out::out_is_packed;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::events_touch_own_devices;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Refused: a read of closed blocks whose cell no entry fact about a value in a store's pages has,
/// for blocks of its length.
pub const CAUSE_CLOSED_NO_STORE: &'static str =
    "a read of closed blocks reads a cell that no entry fact keeps so in a store's pages";

/// Refused: the plan's row for the read is missing, or its second piece is no output.
pub const CAUSE_CLOSED_UNNAMED: &'static str =
    "no hint names the output that stores the blocks which the record closes itself";

/// Refused (as all below, values: the unit and the output that the row names): no earlier unit has
/// that output.
pub const CAUSE_CLOSED_LATE: &'static str =
    "the output named for the blocks that the record closes is not one of an earlier unit";

/// Refused: the output keeps the value in other cells than the port reads, or once in another
/// number of places.
pub const CAUSE_CLOSED_CELLS: &'static str =
    "the output named for the blocks that the record closes stores in other rows than the port reads";

/// Refused: the output is named as another value than the port, or not by its token row.
pub const CAUSE_CLOSED_NAME: &'static str =
    "the output named for the blocks that the record closes is not named as the port's value";

/// Refused: the output's unit neither computes the value nor copies a port that is named as it.
pub const CAUSE_CLOSED_SOURCE: &'static str =
    "the output named for the blocks that the record closes stores another value than its name says";

/// Refused: the output's unit has other items than the reader's.
pub const CAUSE_CLOSED_ITEMS: &'static str =
    "the unit that stores the blocks which the record closes has other items than the reader";

/// Refused: neither the output's unit nor one before it computes the value for each token row.
pub const CAUSE_CLOSED_UNCOMPUTED: &'static str =
    "no unit up to the one that stores the blocks which the record closes computes their value";

// ---------------------------------------------------------------- What a plan must say
/// The numbers of the one cell of a port that reads pages: the first byte, a page, a row, an
/// element.
// verus-lint: allow(no-new-open-spec): four numbers of a term
pub open spec fn read_place(v: View) -> (int, int, int, int) {
    let o = v.cells[0].offset;
    (o.linear.constant, o.words[0].0, o.linear.terms[0].0, o.linear.terms[1].0)
}

/// View `w` stores, once in `k` places, rows that view `v` reads: one buffer, one width and the
/// same numbers for page, row and element, as many elements a row and rows a page.
#[verifier::opaque]
pub open spec fn stores_read_positions(w: View, v: View, k: int) -> bool {
    let n = read_place(v);
    &&& w.write_units.len() == 1 && v.cells.len() == 1 && v.cells[0].offset.words.len() == 1
    &&& w.write_units[0].buffer == v.cells[0].buffer && w.write_units[0].dtype == v.cells[0].dtype
    &&& v.cells[0].offset.linear == dims_lin(n.0, seq![(n.2, 5), (n.3, 2)])
        && w.write_units[0].offset.linear == packed_place(n)
    &&& packed_places(w) == k && w.bounds[5] == v.bounds[5] && w.bounds[2] == v.bounds[2]
}

/// How many places a member of a port stands for, by an index that names it by the last of them
/// (`by_blocks`).
// verus-lint: allow(no-new-open-spec): one number of a term
pub open spec fn block_of(x: Affine) -> int {
    x.linear.terms[0].0
}

/// A unit of a plan: its contract and its binding.
// verus-lint: allow(no-new-open-spec): two lookups
pub open spec fn unit_data(dx: DeploymentData, q: int, u: int) -> (ContractData, BindingData) {
    let x = dx.plans@[q].units@[u];
    (dx.contracts@[x.contract.0 as int], x.binding)
}

/// Output `o` of a unit is the value that a port names `t`: both have the row's element, the output
/// is named by its token row and the port by a request.
#[verifier::opaque]
pub open spec fn names_value(b: BindingData, o: int, t: TargetData) -> bool {
    &&& 0 <= o < b.outputs@.len() && b.outputs@[o].node.den() == t.node.den()
    &&& batch_token_key(b.outputs@[o].group.den(), b.outputs@[o].index.den()) && is_var(
        b.outputs@[o].element.den(),
        Var::Dim(DimId(2)),
    )
    &&& is_var(t.group.den(), Var::Dim(DimId(3))) && is_var(t.element.den(), Var::Dim(DimId(2)))
}

/// What output `o` stores is the value that a port names `t`: the unit computes that node, or
/// copies it from a port that names it, by the token row's own key and element.
#[verifier::opaque]
pub open spec fn sourced(k: ContractData, b: BindingData, o: int, t: TargetData) -> bool {
    match k.outputs@[o].source {
        OperandData::Body(n) => n < b.body_nodes@.len() && b.body_nodes@[n as int].den()
            == t.node.den(),
        OperandData::Input(p) => p < b.inputs@.len() && {
            let y = b.inputs@[p as int];
            y.node.den() == t.node.den() && batch_token_key(y.group.den(), y.index.den()) && is_var(
                y.element.den(),
                Var::Dim(DimId(2)),
            )
        },
        _ => false,
    }
}

/// Body node `n` of a unit is the graph node that a port names `t`, for each token row: the unit's
/// items are the token rows, as many as `items` says.
#[verifier::opaque]
pub open spec fn computes_node(
    k: ContractData,
    b: BindingData,
    n: int,
    t: TargetData,
    items: Affine,
) -> bool {
    &&& 0 <= n < k.body@.len() && n < b.body_nodes@.len() && b.body_nodes@[n].den() == t.node.den()
    &&& batch_token_key(b.item_group.den(), b.item_index.den()) && k.items.den() == items
}

/// Some unit of the plan, `upto` or one before it, computes what port `on.1` of unit `on.0` reads,
/// for each token row of unit `upto`: body node `c.1` of unit `c.0`.
// verus-lint: allow(no-new-open-spec): one bound and one opaque fact
pub open spec fn computed_at(
    d: DeploymentData,
    q: int,
    upto: int,
    on: (int, int),
    c: (int, int),
) -> bool {
    let (x, y) = (unit_data(d, q, c.0), unit_data(d, q, on.0));
    0 <= c.0 <= upto && computes_node(
        x.0,
        x.1,
        c.1,
        y.1.inputs@[on.1],
        unit_data(d, q, upto).0.items.den(),
    )
}

/// **The token rows of unit `u` are among `items`**: its item `t` is token `t` and there are as
/// many, or `items` are all tokens of the step and the unit has those of one GPU
/// (`card_rows::has_tokens`).
#[verifier::opaque]
pub open spec fn rows_among(d: DeploymentData, q: int, u: int, items: Affine) -> bool {
    let (k, b) = unit_data(d, q, u);
    items == k.items.den() && batch_token_key(b.item_group.den(), b.item_index.den()) || exists|
        x: CardTokens,
    | #[trigger]
        has_tokens(d.den(), q as nat, u, x) && items == all_tokens(x)
}

/// The facts `pre` hold where unit `u` starts.
// verus-lint: allow(no-new-open-spec): one opaque fact, said of plan data
pub open spec fn starts_with(d: DeploymentData, q: int, u: int, pre: Seq<AssertData>) -> bool {
    there(d.den(), q as nat, u, asserts_den(pre))
}

/// **Output `by.1` of unit `by.0` stores what port `on.1` of the later unit `on.0` reads of the
/// blocks that the record closes.** The unit computes the value itself, or copies what one before
/// it computed: a plan's page write is often a unit of its own.
#[verifier::opaque]
pub open spec fn closed_blocks_from(
    d: DeploymentData,
    q: int,
    by: (int, int),
    on: (int, int),
) -> bool {
    let us = d.plans@[q].units@;
    let ((k2, b2), (k, b)) = (unit_data(d, q, by.0), unit_data(d, q, on.0));
    let (w, v) = (k2.outputs@[by.1].view.den(), k.inputs@[on.1].view.den());
    &&& 0 <= by.0 < on.0 < us.len() && 0 <= on.1 < k.inputs@.len() && on.1 < b.inputs@.len()
    &&& k2.events@.len() > 0 && rows_among(d, q, on.0, k2.items.den())
    &&& by.1 < k2.outputs@.len() && names_value(b2, by.1, b.inputs@[on.1]) && sourced(
        k2,
        b2,
        by.1,
        b.inputs@[on.1],
    ) && exists|c: (int, int)| #[trigger] computed_at(d, q, by.0, on, c)
    &&& stores_read_positions(w, v, block_of(b.inputs@[on.1].index.den()))
    &&& 0 <= v.bounds[2].constant <= u64::MAX && exists|pre: Seq<AssertData>| #[trigger]
        starts_with(d, q, by.0, pre) && out_is_packed(
            d.plans@[q].frame,
            k2,
            b2,
            by.1,
            v.bounds[2].constant as u64,
            pre,
        )
    &&& units_disjoint(d, q, by.0 + 1, on.0, k2.outputs@[by.1].view, b2.outputs@[by.1])
}

/// Row `h` of a plan's hints is that of port `on.1` of unit `on.0`, and its second piece is output
/// `by.1` of unit `by.0`.
// verus-lint: allow(no-new-open-spec): the fields of a hint's row
pub open spec fn hint_names(h: ProofHint, on: (int, int), by: (int, int)) -> bool {
    match h {
        ProofHint::Pieces { unit: Some(u), port, pieces, .. } => u.0 == on.0 && port == on.1
            && pieces@.len() == 2 && match pieces@[1].src {
            ValSrcData::Out { unit, output } => unit.0 == by.0 && output == by.1,
            ValSrcData::Entry(_) => false,
        },
        _ => false,
    }
}

/// Some row of the plan's hints is that of port `on.1` of unit `on.0` and names output `by.1` of
/// unit `by.0` (`hint_names`).
#[verifier::opaque]
pub open spec fn closed_blocks_named(
    d: DeploymentData,
    q: int,
    by: (int, int),
    on: (int, int),
) -> bool {
    exists|h: int|
        0 <= h < d.plans@[q].hints@.len() && #[trigger] hint_names(d.plans@[q].hints@[h], on, by)
}

/// The plan's row for the port names an output, and it stores what the port reads.
#[verifier::opaque]
pub open spec fn closed_blocks_newly_stored(d: DeploymentData, q: int, on: (int, int)) -> bool {
    &&& exists|by: (int, int)| #[trigger] closed_blocks_named(d, q, by, on)
    &&& forall|by: (int, int)| #[trigger]
        closed_blocks_named(d, q, by, on) ==> closed_blocks_from(d, q, by, on)
}

/// Port `p` of unit `u` of plan `q` reads a row for each closed block.
// verus-lint: allow(no-new-open-spec): the bounds of an index and one form
pub open spec fn closed_block_port(d: DeploymentData, q: int, u: int, p: int) -> bool {
    &&& 0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len() && 0 <= p
        < d.plans@[q].units@[u].binding.inputs@.len()
    &&& by_blocks(d.plans@[q].units@[u].binding.inputs@[p].index.den())
}

/// Port `p` of the contract has the rows from before the record, and none that the record writes:
/// the guard that ends its members says so, and its count (`before_record::counts_before`).
// verus-lint: allow(no-new-open-spec): one form of a port, asked of its data
pub open spec fn stored_port(k: ContractData, p: int) -> bool {
    counts_before(k.inputs@[p].view.den(), k.inputs@[p].members.den())
}

/// The rows that a port reads are kept: the older ones by an entry fact, the new ones, if it has
/// any (`stored_port`), by an earlier unit.
#[verifier::opaque]
pub open spec fn port_blocks_stored(d: DeploymentData, q: int, u: int, p: int) -> bool {
    let (k, b) = unit_data(d, q, u);
    &&& p < k.inputs@.len() && reads_store(
        d,
        q,
        k.inputs@[p].view.den(),
        block_of(b.inputs@[p].index.den()),
    )
    &&& stored_port(k, p) || closed_blocks_newly_stored(d, q, (u, p))
}

/// **Every read of closed blocks in every plan takes rows that the plan keeps**
/// (`port_blocks_stored`).
#[verifier::opaque]
pub open spec fn closed_blocks_stored(d: DeploymentData) -> bool {
    forall|q: int, u: int, p: int| #[trigger]
        closed_block_port(d, q, u, p) ==> port_blocks_stored(d, q, u, p)
}

/// The older rows of a port: the cell of an entry fact.
pub proof fn lemma_closed_port(d: DeploymentData, q: int, u: int, p: int)
    requires
        closed_blocks_stored(d) && closed_block_port(d, q, u, p),
    ensures
        p < unit_data(d, q, u).0.inputs@.len(),
        reads_store(
            d,
            q,
            unit_data(d, q, u).0.inputs@[p].view.den(),
            block_of(unit_data(d, q, u).1.inputs@[p].index.den()),
        ),
        stored_port(unit_data(d, q, u).0, p) || closed_blocks_newly_stored(d, q, (u, p)),
{
    reveal(closed_blocks_stored);
    reveal(port_blocks_stored);
}

// ---------------------------------------------------------------- Deciding it
/// `c` and a sum of coefficient times coordinate.
fn sum_x(c: i64, terms: Vec<(i64, VarData)>) -> (r: LinearData)
    ensures
        r.den().constant == c && r.den().terms == terms@.map_values(
            |t: (i64, VarData)| (t.0 as int, t.1.den()),
        ) && r.den().stride_terms == Seq::<(DimId, ParamId)>::empty(),
{
    let r = LinearData { constant: c, terms, stride_terms: Vec::new() };
    assert(r.den().terms =~= terms@.map_values(|t: (i64, VarData)| (t.0 as int, t.1.den())));
    assert(r.den().stride_terms =~= Seq::empty());
    r
}

/// `stores_read_positions`, decided.
fn stores_read_positions_x(w: &ViewData, v: &ViewData, k: u64) -> (r: bool)
    ensures
        r ==> stores_read_positions(w.den(), v.den(), k as int) && 0 <= v.den().bounds[2].constant
            <= u64::MAX && v.bounds@.len() == 6 && v.den().bounds[2].constant
            == v.bounds@[2].constant,
        r ==> w.guards@.len() > 0 && w.guards@[0].words@.len() > 0,
        r ==> v.cells@.len() == 1 && v.cells@[0].offset.words@.len() == 1,
{
    if w.write_units.len() != 1 || v.cells.len() != 1 || w.bounds.len() != 6 || v.bounds.len() != 6
        || w.guards.len() != 6 {
        return false;
    }
    let (a, c) = (&w.write_units[0], &v.cells[0]);
    if c.offset.words.len() != 1 || c.offset.linear.terms.len() != 2 || a.buffer.0 != c.buffer.0
        || a.width != c.width || w.guards[0].words.is_empty() || w.guards[3].linear.terms.len()
        != 1 {
        return false;
    }
    if w.guards[3].linear.terms[0].0 as i128 != k as i128 || v.bounds[2].constant < 0 || !linear_eq(
        &w.bounds[5],
        &v.bounds[5],
    ) || !linear_eq(&w.bounds[2], &v.bounds[2]) {
        return false;
    }
    let (base, pb, rb, e) = (
        c.offset.linear.constant,
        c.offset.words[0].0,
        c.offset.linear.terms[0].0,
        c.offset.linear.terms[1].0,
    );
    let read = sum_x(base, vec![(rb, VarData::Dim(5)), (e, VarData::Dim(2))]);
    let write = sum_x(
        base,
        vec![(pb, VarData::Dim(4)), (rb, VarData::Dim(5)), (e, VarData::Dim(2))],
    );
    if !linear_eq(&c.offset.linear, &read) || !linear_eq(&a.offset.linear, &write) {
        return false;
    }
    proof {
        reveal(ViewData::den);
        reveal(stores_read_positions);
        let (wd, vd) = (w.den(), v.den());
        assert(wd.write_units[0] == a.den() && vd.cells[0] == c.den());
        assert(vd.cells[0].offset.words[0] == (pb as int, c.offset.words@[0].1.den()));
        assert(vd.cells[0].offset.linear.terms[0] == (rb as int, c.offset.linear.terms@[0].1.den())
            && vd.cells[0].offset.linear.terms[1] == (e as int, c.offset.linear.terms@[1].1.den()));
        assert(read_place(vd) == (base as int, pb as int, rb as int, e as int));
        assert(read.den().terms =~= dims_lin(
            base as int,
            seq![(rb as int, 5), (e as int, 2)],
        ).terms);
        assert(write.den().terms =~= packed_place(
            (base as int, pb as int, rb as int, e as int),
        ).terms);
        assert(wd.guards[3] == w.guards@[3].den() && wd.guards[3].linear.terms[0] == (
            w.guards@[3].linear.terms@[0].0 as int,
            w.guards@[3].linear.terms@[0].1.den(),
        ));
        assert(wd.bounds[5] == w.bounds@[5].den() && vd.bounds[5] == v.bounds@[5].den()
            && wd.bounds[2] == w.bounds@[2].den() && vd.bounds[2] == v.bounds@[2].den());
    }
    true
}

/// Whether two names are of one graph node.
fn same_node(a: &NodeIdData, b: &NodeIdData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.base.0 == b.base.0 && a.sub == b.sub
}

/// `names_value`, decided.
fn names_value_x(b: &BindingData, o: usize, t: &TargetData) -> (r: bool)
    requires
        o < b.outputs@.len(),
    ensures
        r ==> names_value(*b, o as int, *t),
{
    let y = &b.outputs[o];
    let named = same_node(&y.node, &t.node) && batch_token_key_x(&y.group, &y.index)
        && check_is_variable(&y.element, &VarData::Dim(2));
    if !named || !check_is_variable(&t.group, &VarData::Dim(3)) || !check_is_variable(
        &t.element,
        &VarData::Dim(2),
    ) {
        return false;
    }
    proof {
        reveal(names_value);
    }
    true
}

/// `sourced`, decided.
fn sourced_x(k: &ContractData, b: &BindingData, o: usize, t: &TargetData) -> (r: bool)
    requires
        o < k.outputs@.len(),
    ensures
        r ==> sourced(*k, *b, o as int, *t),
{
    let r = match &k.outputs[o].source {
        OperandData::Body(n) => *n < b.body_nodes.len() as u64 && same_node(
            &b.body_nodes[*n as usize],
            &t.node,
        ),
        OperandData::Input(p) => *p < b.inputs.len() as u64 && {
            let y = &b.inputs[*p as usize];
            same_node(&y.node, &t.node) && batch_token_key_x(&y.group, &y.index)
                && check_is_variable(&y.element, &VarData::Dim(2))
        },
        _ => false,
    };
    proof {
        reveal(sourced);
    }
    r
}

/// The body node of the unit that is the node which a port names `t`, for each of the token rows
/// `items`, if it has one.
fn computes_node_x(k: &ContractData, b: &BindingData, t: &TargetData, items: &AffineData) -> (r:
    Option<usize>)
    ensures
        r matches Some(n) ==> computes_node(*k, *b, n as int, *t, items.den()),
{
    if !batch_token_key_x(&b.item_group, &b.item_index) || !affine_eq(&k.items, items) {
        return None;
    }
    let mut n: usize = 0;
    while n < b.body_nodes.len() && n < k.body.len()
        invariant
            n <= b.body_nodes@.len(),
            batch_token_key(b.item_group.den(), b.item_index.den()) && k.items.den() == items.den(),
        decreases b.body_nodes@.len() - n,
    {
        if same_node(&b.body_nodes[n], &t.node) {
            proof {
                reveal(computes_node);
            }
            return Some(n);
        }
        n += 1;
    }
    None
}

/// Whether unit `upto` or one before it computes what port `on.1` of unit `on.0` reads.
fn is_computed(
    d: &DeploymentData,
    q: usize,
    upto: usize,
    on: (usize, usize),
    steps: &mut u64,
) -> (r: bool)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        upto < on.0 < d.plans@[q as int].units@.len(),
        d.plans@[q as int].units@[on.0 as int].contract.0 < d.contracts@.len(),
        on.1 < d.plans@[q as int].units@[on.0 as int].binding.inputs@.len(),
    ensures
        r ==> exists|c: (int, int)| #[trigger]
            computed_at(*d, q as int, upto as int, (on.0 as int, on.1 as int), c),
{
    let us = &d.plans[q].units;
    // The length, a machine word, bounds a contract's number, so the casts keep it.
    let nk = d.contracts.len();
    assert(us@[on.0 as int].contract.0 < nk);
    assert(us@[upto as int].contract.0 < nk) by {
        lemma_bounds_unit(*d, q as int, upto as int);
    }
    let items = &d.contracts[us[upto].contract.0 as usize].items;
    let t = &us[on.0].binding.inputs[on.1];
    count(steps, upto as u64);
    let mut u = upto + 1;
    while u > 0
        invariant
            input_bounds_ok(*d),
            q < d.plans@.len() && *us == d.plans@[q as int].units && nk == d.contracts@.len(),
            u <= upto + 1 && upto < on.0 < us@.len() && on.1
                < us@[on.0 as int].binding.inputs@.len(),
            *items == unit_data(*d, q as int, upto as int).0.items && *t == unit_data(
                *d,
                q as int,
                on.0 as int,
            ).1.inputs@[on.1 as int],
        decreases u,
    {
        u -= 1;
        proof {
            lemma_bounds_unit(*d, q as int, u as int);
        }
        assert(us@[u as int].contract.0 < nk);
        let (k, b) = (&d.contracts[us[u].contract.0 as usize], &us[u].binding);
        if let Some(n) = computes_node_x(k, b, t, items) {
            assert(unit_data(*d, q as int, u as int) == (*k, *b));
            assert(computed_at(
                *d,
                q as int,
                upto as int,
                (on.0 as int, on.1 as int),
                (u as int, n as int),
            ));
            return true;
        }
    }
    false
}

/// No unit after unit `by.0` and before unit `on.0` stores what output `by.1` of the first does:
/// the rule on the units between a source and its reader, asked of the bytes, whatever the units
/// store.
fn check_none_between(
    d: &DeploymentData,
    q: usize,
    by: (usize, usize),
    on: (usize, usize),
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
        by.0 < on.0 < d.plans@[q as int].units@.len(),
        by.1 < unit_data(*d, q as int, by.0 as int).0.outputs@.len() && by.1 < unit_data(
            *d,
            q as int,
            by.0 as int,
        ).1.outputs@.len(),
    ensures
        r is Ok ==> units_disjoint(
            *d,
            q as int,
            by.0 + 1,
            on.0 as int,
            unit_data(*d, q as int, by.0 as int).0.outputs@[by.1 as int].view,
            unit_data(*d, q as int, by.0 as int).1.outputs@[by.1 as int],
        ),
{
    proof {
        reveal(contracts_named);
        assert forall|u: int| 0 <= u < d.plans@[q as int].units@.len() implies (
        #[trigger] d.plans@[q as int].units@[u]).contract.0 < d.contracts@.len() by {
            lemma_bounds_unit(*d, q as int, u);
        }
    }
    let (f, u) = (&d.plans[q].frame, &d.plans[q].units[by.0]);
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let nk = d.contracts.len();
    assert(u.contract.0 < nk);
    let (w, t) = (&d.contracts[u.contract.0 as usize].outputs[by.1].view, &u.binding.outputs[by.1]);
    if !check_view_fits(f, w, steps) {
        return Err(refuse(q, by, on, CAUSE_READ_OUTSIDE));
    }
    if !name_fits_x(f, w, t, steps) {
        return Err(refuse(q, by, on, CAUSE_NAME_OUTSIDE));
    }
    check_between(d, q, (by.0 + 1, on.0), w, t, (Some(on.0), on.1), steps)
}

/// The refusal of output `by` as the one that stores what port `on` reads.
fn refuse(q: usize, by: (usize, usize), on: (usize, usize), cause: &'static str) -> (r: Refusal) {
    refuse_piece(q, (Some(on.0), on.1), cause, vec![by.0 as i64, by.1 as i64])
}

/// The tokens of one GPU are among the step's.
proof fn lemma_card_rows_among(d: DeploymentData, q: int, u: int, items: Affine, x: CardTokens)
    requires
        has_tokens(d.den(), q as nat, u, x) && items == all_tokens(x),
    ensures
        rows_among(d, q, u, items),
{
    reveal(rows_among);
}

/// Every unit of plan `q` names a contract of the data.
pub proof fn lemma_contracts_named(d: DeploymentData, q: int)
    requires
        input_bounds_ok(d),
        0 <= q < d.plans@.len(),
    ensures
        contracts_named(d, q),
{
    reveal(contracts_named);
    assert forall|v: int| 0 <= v < d.plans@[q].units@.len() implies (
    #[trigger] d.plans@[q].units@[v]).contract.0 < d.contracts@.len() by {
        lemma_bounds_unit(d, q, v);
    }
}

/// `rows_among`, decided.
fn check_rows_among(
    d: &DeploymentData,
    q: usize,
    u: usize,
    items: &AffineData,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: bool)
    requires
        spans_ok(*d, q as int, *spans),
        input_bounds_ok(*d),
        q < d.plans@.len(),
        u < d.plans@[q as int].units@.len(),
    ensures
        r ==> rows_among(*d, q as int, u as int, items.den()),
{
    proof {
        reveal(rows_among);
        lemma_bounds_unit(*d, q as int, u as int);
        lemma_contracts_named(*d, q as int);
    }
    let n = d.contracts.len();
    assert(d.plans@[q as int].units@[u as int].contract.0 < n);
    let k = &d.contracts[d.plans[q].units[u].contract.0 as usize];
    let b = &d.plans[q].units[u].binding;
    if affine_eq(items, &k.items) && batch_token_key_x(&b.item_group, &b.item_index) {
        return true;
    }
    match check_has_tokens(d, q, u, spans, steps) {
        Some(x) => {
            let same = affine_eq(items, &all_tokens_data(&x));
            proof {
                if same {
                    lemma_card_rows_among(*d, q as int, u as int, items.den(), x.den());
                }
            }
            same
        },
        None => false,
    }
}

/// Facts that the unit's events ask, each the first on its cards, hold where the unit starts.
proof fn lemma_asked_there(d: DeploymentData, q: int, u: int, pre: Seq<AssertData>)
    requires
        input_bounds_ok(d) && events_touch_own_devices(d.den()),
        0 <= q < d.plans@.len() && 0 <= u < d.plans@[q].units@.len(),
        of_first_events(unit_data(d, q, u).0.den(), asserts_den(pre)),
    ensures
        starts_with(d, q, u, pre),
{
    lemma_contracts_named(d, q);
    lemma_unit_den(d, q as nat, u);
    lemma_first_events_there(d.den(), q as nat, u, asserts_den(pre));
}

/// The facts of a unit's later events that hold where it starts: those of the unit asked last. A
/// unit stores what several ports read, and they ask one after the other.
struct LaterFacts {
    /// The unit.
    unit: usize,
    /// Its facts (`later_facts`).
    facts: Vec<AssertData>,
}

/// The facts are those of a unit of plan `q`.
spec fn later_ok(d: DeploymentData, q: int, x: Option<LaterFacts>) -> bool {
    x matches Some(y) ==> of_first_events(
        unit_data(d, q, y.unit as int).0.den(),
        asserts_den(y.facts@),
    )
}

/// `check_unit_packed_out` of output `by.1` of unit `by.0`, by the facts of its first event, and
/// where these do not carry it by those of its later events that hold where it starts: a unit on
/// several GPUs asks at each GPU's own event what it needs of that GPU's slots.
fn check_packed_where_it_starts(
    d: &DeploymentData,
    q: usize,
    by: (usize, usize),
    len: u64,
    later: &mut Option<LaterFacts>,
    steps: &mut u64,
) -> (r: Result<(), &'static str>)
    requires
        later_ok(*d, q as int, *old(later)),
        input_bounds_ok(*d) && events_touch_own_devices(d.den()),
        q < d.plans@.len() && by.0 < d.plans@[q as int].units@.len(),
        ({
            let (k, b) = unit_data(*d, q as int, by.0 as int);
            k.events@.len() > 0 && by.1 < k.outputs@.len() && by.1 < b.outputs@.len()
        }),
    ensures
        later_ok(*d, q as int, *final(later)),
        r is Ok ==> ({
            let (k, b) = unit_data(*d, q as int, by.0 as int);
            exists|pre: Seq<AssertData>| #[trigger]
                starts_with(*d, q as int, by.0 as int, pre) && out_is_packed(
                    d.plans@[q as int].frame,
                    k,
                    b,
                    by.1 as int,
                    len,
                    pre,
                )
        }),
{
    proof {
        lemma_bounds_unit(*d, q as int, by.0 as int);
    }
    let (f, u) = (&d.plans[q].frame, &d.plans[q].units[by.0]);
    // The length, a machine word, bounds a contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(u.contract.0 < n);
    let k = &d.contracts[u.contract.0 as usize];
    let first = &k.events[0].int_pre;
    let said = check_unit_packed_out(f, k, &u.binding, by.1, len, first, steps);
    if said.is_ok() {
        proof {
            lemma_first_asks(*k);
            lemma_asked_there(*d, q as int, by.0 as int, first@);
        }
        return said;
    }
    let known = match &*later {
        Some(x) => x.unit == by.0,
        None => false,
    };
    if !known {
        *later = Some(LaterFacts { unit: by.0, facts: later_facts(k, steps) });
    }
    let facts = match &*later {
        Some(x) => &x.facts,
        None => {
            return said;
        },
    };
    if facts.is_empty() {
        return said;
    }
    check_unit_packed_out(f, k, &u.binding, by.1, len, facts, steps)?;
    proof {
        lemma_asked_there(*d, q as int, by.0 as int, facts@);
    }
    Ok(())
}

/// `closed_blocks_from`, decided, of a port that names the ends of blocks of `block` places.
fn check_closed_blocks_from(
    d: &DeploymentData,
    q: usize,
    by: (usize, usize),
    (on, block): ((usize, usize), u64),
    spans: &FactSpans,
    later: &mut Option<LaterFacts>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        later_ok(*d, q as int, *old(later)),
        spans_ok(*d, q as int, *spans),
        input_bounds_ok(*d) && events_touch_own_devices(d.den()),
        q < d.plans@.len(),
        by.0 < on.0 < d.plans@[q as int].units@.len(),
        on.1 < unit_data(*d, q as int, on.0 as int).1.inputs@.len() && on.1 < unit_data(
            *d,
            q as int,
            on.0 as int,
        ).0.inputs@.len(),
        block_of(unit_data(*d, q as int, on.0 as int).1.inputs@[on.1 as int].index.den()) == block,
    ensures
        later_ok(*d, q as int, *final(later)),
        r is Ok ==> closed_blocks_from(
            *d,
            q as int,
            (by.0 as int, by.1 as int),
            (on.0 as int, on.1 as int),
        ),
{
    proof {
        lemma_bounds_unit(*d, q as int, by.0 as int);
        lemma_bounds_unit(*d, q as int, on.0 as int);
    }
    let (u2, u) = (&d.plans[q].units[by.0], &d.plans[q].units[on.0]);
    // The length, a machine word, bounds a contract's number, so the casts keep it.
    let n = d.contracts.len();
    assert(u2.contract.0 < n && u.contract.0 < n);
    let (k2, k) = (&d.contracts[u2.contract.0 as usize], &d.contracts[u.contract.0 as usize]);
    if by.1 >= k2.outputs.len() || by.1 >= u2.binding.outputs.len() || k2.events.is_empty() {
        return Err(refuse(q, by, on, CAUSE_CLOSED_LATE));
    }
    let (w, v, t) = (&k2.outputs[by.1].view, &k.inputs[on.1].view, &u.binding.inputs[on.1]);
    if !stores_read_positions_x(w, v, block) {
        return Err(refuse(q, by, on, CAUSE_CLOSED_CELLS));
    }
    if !names_value_x(&u2.binding, by.1, t) {
        return Err(refuse(q, by, on, CAUSE_CLOSED_NAME));
    }
    if !sourced_x(k2, &u2.binding, by.1, t) {
        return Err(refuse(q, by, on, CAUSE_CLOSED_SOURCE));
    }
    if !check_rows_among(d, q, on.0, &k2.items, spans, steps) {
        return Err(refuse(q, by, on, CAUSE_CLOSED_ITEMS));
    }
    if !is_computed(d, q, by.0, on, steps) {
        return Err(refuse(q, by, on, CAUSE_CLOSED_UNCOMPUTED));
    }
    if let Err(cause) = check_packed_where_it_starts(
        d,
        q,
        by,
        v.bounds[2].constant as u64,
        later,
        steps,
    ) {
        return Err(refuse(q, by, on, cause));
    }
    check_none_between(d, q, by, on, steps)?;
    proof {
        reveal(closed_blocks_from);
    }
    Ok(())
}

/// The output that a row of the hints names for port `on.1` of unit `on.0`.
fn named_by(h: &ProofHint, on: (usize, usize)) -> (r: Option<(u64, u64)>)
    ensures
        forall|by: (int, int)| #[trigger]
            hint_names(*h, (on.0 as int, on.1 as int), by) <==> (r matches Some(x) && by == (
                x.0 as int,
                x.1 as int,
            )),
{
    match h {
        ProofHint::Pieces { unit, port, pieces, .. } => {
            let Some(u) = unit else {
                return None;
            };
            if u.0 != on.0 as u64 || *port != on.1 as u64 || pieces.len() != 2 {
                return None;
            }
            match &pieces[1].src {
                ValSrcData::Out { unit, output } => Some((unit.0, *output)),
                ValSrcData::Entry(_) => None,
            }
        },
    }
}

/// Row `h` of a plan's hints is one of unit `u`.
// verus-lint: allow(no-new-open-spec): one field of a hint's row
pub open spec fn row_of(h: ProofHint, u: int) -> bool {
    match h {
        ProofHint::Pieces { unit: Some(x), .. } => x.0 == u,
        _ => false,
    }
}

/// `rows` has every row of unit `u` among the first `n` rows of the hints, and no number that is
/// not a row's.
#[verifier::opaque]
spec fn rows_listed(hints: Seq<ProofHint>, n: int, u: int, rows: Seq<usize>) -> bool {
    &&& forall|i: int| 0 <= i < rows.len() ==> (#[trigger] rows[i]) < n
    &&& forall|h: int|
        0 <= h < n && #[trigger] row_of(hints[h], u) ==> exists|i: int|
            0 <= i < rows.len() && #[trigger] rows[i] == h
}

/// The unit whose row this is; none for a row of the plan's end.
fn unit_of(h: &ProofHint) -> (r: Option<u64>)
    ensures
        forall|u: int| #[trigger] row_of(*h, u) <==> (r matches Some(x) && x == u),
{
    match h {
        ProofHint::Pieces { unit, .. } => {
            let Some(u) = unit else {
                return None;
            };
            Some(u.0)
        },
    }
}

/// The rows of a plan's hints, listed by their units: a port is asked against those of its own unit
/// alone.
fn list_rows(hints: &[ProofHint], units: usize, steps: &mut u64) -> (rows: NestedLists<usize>)
    ensures
        rows@.len() == units,
        forall|u: int|
            0 <= u < units ==> rows_listed(hints@, hints@.len() as int, u, #[trigger] rows@[u]),
{
    count(steps, hints.len() as u64);
    let mut rows: NestedLists<usize> = NestedLists::with_lists(units);
    proof {
        reveal(rows_listed);
    }
    let mut h: usize = 0;
    while h < hints.len()
        invariant
            h <= hints@.len(),
            rows@.len() == units,
            forall|u: int| 0 <= u < units ==> rows_listed(hints@, h as int, u, #[trigger] rows@[u]),
        decreases hints@.len() - h,
    {
        let ghost was = rows@;
        if let Some(u) = unit_of(&hints[h]) {
            if u < units as u64 {
                let pushed = rows.push(u as usize, h);
                assert(pushed is Ok);
            }
        }
        proof {
            assert forall|u: int| 0 <= u < units implies rows_listed(
                hints@,
                h + 1,
                u,
                #[trigger] rows@[u],
            ) by {
                assert(rows_listed(hints@, h as int, u, was[u]));
                lemma_one_row_more(hints@, h as int, u, was[u], rows@[u]);
            }
        }
        h += 1;
    }
    rows
}

/// The list of unit `u` behind row `n`: the same if the row is another's, and else longer by the
/// row.
proof fn lemma_one_row_more(
    hints: Seq<ProofHint>,
    n: int,
    u: int,
    was: Seq<usize>,
    rows: Seq<usize>,
)
    requires
        0 <= n < hints.len() && n <= usize::MAX,
        rows_listed(hints, n, u, was),
        if row_of(hints[n], u) {
            rows == was.push(n as usize)
        } else {
            rows == was
        },
    ensures
        rows_listed(hints, n + 1, u, rows),
{
    reveal(rows_listed);
    assert forall|h: int| 0 <= h < n + 1 && #[trigger] row_of(hints[h], u) implies exists|i: int|
        0 <= i < rows.len() && #[trigger] rows[i] == h by {
        if h == n {
            assert(rows[was.len() as int] == h);
        } else {
            let i = choose|i: int| 0 <= i < was.len() && #[trigger] was[i] == h;
            assert(rows[i] == h);
        }
    }
}

/// Every row of the port's unit was asked, and one of them names an output: so each row of the
/// plan's hints that is the port's was.
proof fn lemma_each_row_asked(d: DeploymentData, q: int, on: (int, int), rows: Seq<usize>)
    requires
        rows_listed(d.plans@[q].hints@, d.plans@[q].hints@.len() as int, on.0, rows),
        forall|x: int, by: (int, int)|
            0 <= x < rows.len() && #[trigger] hint_names(d.plans@[q].hints@[rows[x] as int], on, by)
                ==> closed_blocks_from(d, q, by, on),
        exists|by: (int, int)| #[trigger] closed_blocks_named(d, q, by, on),
    ensures
        closed_blocks_newly_stored(d, q, on),
{
    reveal(closed_blocks_newly_stored);
    let hints = d.plans@[q].hints@;
    assert forall|by: (int, int)| #[trigger]
        closed_blocks_named(d, q, by, on) implies closed_blocks_from(d, q, by, on) by {
        reveal(closed_blocks_named);
        reveal(rows_listed);
        let h = choose|h: int| 0 <= h < hints.len() && #[trigger] hint_names(hints[h], on, by);
        assert(row_of(hints[h], on.0));
        let x = choose|x: int| 0 <= x < rows.len() && #[trigger] rows[x] == h;
        assert(hint_names(hints[rows[x] as int], on, by));
    }
}

/// `closed_blocks_newly_stored`, decided, of a port that names the ends of blocks of `block`
/// places: each row of the hints that is the port's names an output that stores what it reads, and
/// there is one. `rows` are the rows of the port's unit.
fn check_closed_blocks_newly_stored(
    d: &DeploymentData,
    q: usize,
    on: (usize, usize),
    block: u64,
    (rows, spans): (&[usize], &FactSpans),
    later: &mut Option<LaterFacts>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        later_ok(*d, q as int, *old(later)),
        rows_listed(
            d.plans@[q as int].hints@,
            d.plans@[q as int].hints@.len() as int,
            on.0 as int,
            rows@,
        ),
        spans_ok(*d, q as int, *spans),
        input_bounds_ok(*d) && events_touch_own_devices(d.den()),
        q < d.plans@.len(),
        on.0 < d.plans@[q as int].units@.len(),
        on.1 < unit_data(*d, q as int, on.0 as int).1.inputs@.len() && on.1 < unit_data(
            *d,
            q as int,
            on.0 as int,
        ).0.inputs@.len(),
        block_of(unit_data(*d, q as int, on.0 as int).1.inputs@[on.1 as int].index.den()) == block,
    ensures
        later_ok(*d, q as int, *final(later)),
        r is Ok ==> closed_blocks_newly_stored(*d, q as int, (on.0 as int, on.1 as int)),
{
    let hints = &d.plans[q].hints;
    let ghost port = (on.0 as int, on.1 as int);
    count(steps, rows.len() as u64);
    let mut found = false;
    let mut i: usize = 0;
    while i < rows.len()
        invariant
            later_ok(*d, q as int, *later),
            rows_listed(hints@, hints@.len() as int, on.0 as int, rows@),
            spans_ok(*d, q as int, *spans),
            input_bounds_ok(*d) && events_touch_own_devices(d.den()),
            q < d.plans@.len() && *hints == d.plans@[q as int].hints && port == (
                on.0 as int,
                on.1 as int,
            ),
            on.0 < d.plans@[q as int].units@.len(),
            on.1 < unit_data(*d, q as int, on.0 as int).1.inputs@.len() && on.1 < unit_data(
                *d,
                q as int,
                on.0 as int,
            ).0.inputs@.len(),
            block_of(unit_data(*d, q as int, on.0 as int).1.inputs@[on.1 as int].index.den())
                == block,
            i <= rows@.len(),
            forall|x: int, by: (int, int)|
                0 <= x < i && #[trigger] hint_names(hints@[rows@[x] as int], port, by)
                    ==> closed_blocks_from(*d, q as int, by, port),
            found ==> exists|by: (int, int)| #[trigger] closed_blocks_named(*d, q as int, by, port),
        decreases rows@.len() - i,
    {
        let h = rows[i];
        assert(h < hints@.len()) by {
            reveal(rows_listed);
        }
        if let Some(x) = named_by(&hints[h], on) {
            let ghost by = (x.0 as int, x.1 as int);
            assert(hint_names(hints@[h as int], port, by));
            if x.0 >= on.0 as u64 || x.1
                >= d.plans[q].units[x.0 as usize].binding.outputs.len() as u64 {
                return Err(
                    refuse_piece(
                        q,
                        (Some(on.0), on.1),
                        CAUSE_CLOSED_LATE,
                        vec![x.0 as i64, x.1 as i64],
                    ),
                );
            }
            check_closed_blocks_from(
                d,
                q,
                (x.0 as usize, x.1 as usize),
                (on, block),
                spans,
                later,
                steps,
            )?;
            assert(closed_blocks_named(*d, q as int, by, port)) by {
                reveal(closed_blocks_named);
            }
            found = true;
        }
        i += 1;
    }
    if !found {
        return Err(refuse_piece(q, (Some(on.0), on.1), CAUSE_CLOSED_UNNAMED, vec![]));
    }
    proof {
        lemma_each_row_asked(*d, q as int, port, rows@);
    }
    Ok(())
}

/// The ports of unit `u` of plan `q`. `rows` are the unit's rows of the hints, and `kept` the entry
/// facts that such a port may read (`find_kept_by_blocks`).
fn check_unit_closed(
    d: &DeploymentData,
    q: usize,
    u: usize,
    (rows, kept, spans): (&[usize], &[usize], &FactSpans),
    later: &mut Option<LaterFacts>,
    steps: &mut u64,
) -> (r: Result<(), Refusal>)
    requires
        later_ok(*d, q as int, *old(later)),
        rows_listed(
            d.plans@[q as int].hints@,
            d.plans@[q as int].hints@.len() as int,
            u as int,
            rows@,
        ),
        spans_ok(*d, q as int, *spans),
        input_bounds_ok(*d) && events_touch_own_devices(d.den()),
        q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
    ensures
        later_ok(*d, q as int, *final(later)),
        r is Ok ==> forall|p: int| #[trigger]
            closed_block_port(*d, q as int, u as int, p) ==> port_blocks_stored(
                *d,
                q as int,
                u as int,
                p,
            ),
{
    proof {
        lemma_bounds_unit(*d, q as int, u as int);
    }
    let unit = &d.plans[q].units[u];
    // The length, a machine word, bounds the contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(unit.contract.0 < n);
    let k = &d.contracts[unit.contract.0 as usize];
    let ts = &unit.binding.inputs;
    count(steps, ts.len() as u64);
    let mut p: usize = 0;
    while p < ts.len()
        invariant
            later_ok(*d, q as int, *later),
            rows_listed(
                d.plans@[q as int].hints@,
                d.plans@[q as int].hints@.len() as int,
                u as int,
                rows@,
            ),
            spans_ok(*d, q as int, *spans),
            input_bounds_ok(*d) && events_touch_own_devices(d.den()),
            q < d.plans@.len() && u < d.plans@[q as int].units@.len(),
            unit_data(*d, q as int, u as int) == (*k, d.plans@[q as int].units@[u as int].binding)
                && *ts == d.plans@[q as int].units@[u as int].binding.inputs,
            p <= ts@.len(),
            forall|i: int|
                0 <= i < p && #[trigger] closed_block_port(*d, q as int, u as int, i)
                    ==> port_blocks_stored(*d, q as int, u as int, i),
        decreases ts@.len() - p,
    {
        let block = find_block_size(&ts[p].index).unwrap_or(1);
        if block >= 2 {
            assert(block_of(ts@[p as int].index.den()) == block);
            if p >= k.inputs.len() || !check_reads_store(d, q, kept, &k.inputs[p].view, block) {
                return Err(refuse_piece(q, (Some(u), p), CAUSE_CLOSED_NO_STORE, vec![]));
            }
            // A port with the rows from before the record alone shows none that the record writes.

            if find_member_block(&k.inputs[p].view, &k.inputs[p].members).is_none() {
                check_closed_blocks_newly_stored(d, q, (u, p), block, (rows, spans), later, steps)?;
            }
            assert(port_blocks_stored(*d, q as int, u as int, p as int)) by {
                reveal(port_blocks_stored);
            }
        }
        p += 1;
    }
    Ok(())
}

/// The ports of plan `q`, unit after unit.
fn check_plan_closed(d: &DeploymentData, q: usize, spans: &FactSpans, steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        spans_ok(*d, q as int, *spans),
        input_bounds_ok(*d) && events_touch_own_devices(d.den()),
        q < d.plans@.len(),
    ensures
        r is Ok ==> forall|u: int, p: int| #[trigger]
            closed_block_port(*d, q as int, u, p) ==> port_blocks_stored(*d, q as int, u, p),
{
    let kept = find_kept_by_blocks(d, q);
    let rows = list_rows(d.plans[q].hints.as_slice(), d.plans[q].units.len(), steps);
    let mut later: Option<LaterFacts> = None;
    let mut u: usize = 0;
    while u < d.plans[q].units.len()
        invariant
            later_ok(*d, q as int, later),
            rows@.len() == d.plans@[q as int].units@.len(),
            forall|u2: int|
                0 <= u2 < rows@.len() ==> rows_listed(
                    d.plans@[q as int].hints@,
                    d.plans@[q as int].hints@.len() as int,
                    u2,
                    #[trigger] rows@[u2],
                ),
            spans_ok(*d, q as int, *spans),
            input_bounds_ok(*d) && events_touch_own_devices(d.den()),
            q < d.plans@.len() && u <= d.plans@[q as int].units@.len(),
            forall|u2: int, p: int|
                0 <= u2 < u && #[trigger] closed_block_port(*d, q as int, u2, p)
                    ==> port_blocks_stored(*d, q as int, u2, p),
        decreases d.plans@[q as int].units@.len() - u,
    {
        let Some(own) = rows.list(u) else {
            // There is a list for each unit.
            return Err(refuse_piece(q, (Some(u), 0), CAUSE_CLOSED_UNNAMED, vec![]));
        };
        check_unit_closed(d, q, u, (own, kept.as_slice(), spans), &mut later, steps)?;
        u += 1;
    }
    Ok(())
}

/// **`closed_blocks_stored`, decided.** Refused: the first read of closed blocks, by its plan, unit
/// and port, and which part of the statement fails. `known` has the spans of the plans for which
/// the check of the units needed them; those of any other plan are built here.
pub fn check_closed_blocks(d: &DeploymentData, known: &[Option<FactSpans>], steps: &mut u64) -> (r:
    Result<(), Refusal>)
    requires
        input_bounds_ok(*d) && events_touch_own_devices(d.den()),
        forall|q2: int|
            0 <= q2 < known@.len() ==> (#[trigger] known@[q2] matches Some(s) ==> spans_ok(
                *d,
                q2,
                s,
            )),
    ensures
        r is Ok ==> closed_blocks_stored(*d),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            input_bounds_ok(*d) && events_touch_own_devices(d.den()),
            forall|q2: int|
                0 <= q2 < known@.len() ==> (#[trigger] known@[q2] matches Some(s) ==> spans_ok(
                    *d,
                    q2,
                    s,
                )),
            q <= d.plans@.len(),
            forall|q2: int, u2: int, p: int|
                0 <= q2 < q && #[trigger] closed_block_port(*d, q2, u2, p) ==> port_blocks_stored(
                    *d,
                    q2,
                    u2,
                    p,
                ),
        decreases d.plans@.len() - q,
    {
        let mut own: Option<&FactSpans> = None;
        if q < known.len() {
            if let Some(s) = &known[q] {
                assert(known@[q as int] == Some(*s));
                own = Some(s);
            }
        }
        match own {
            Some(s) => check_plan_closed(d, q, s, steps)?,
            None => {
                proof {
                    lemma_contracts_named(*d, q as int);
                }
                let s = build_card_spans(d, q, steps);
                check_plan_closed(d, q, &s, steps)?;
            },
        }
        q += 1;
    }
    proof {
        reveal(closed_blocks_stored);
    }
    Ok(())
}

// ---------------------------------------------------------------- What the plan names
/// The place of a row that names an output for port `p` of unit `u`.
proof fn lemma_hint_there(d: DeploymentData, q: int, u: int, p: int) -> (at: int)
    requires
        closed_blocks_stored(d) && closed_block_port(d, q, u, p) && !stored_port(
            unit_data(d, q, u).0,
            p,
        ),
    ensures
        closed_blocks_newly_stored(d, q, (u, p)),
        0 <= at < d.plans@[q].hints@.len() && exists|by: (int, int)| #[trigger]
            hint_names(d.plans@[q].hints@[at], (u, p), by),
{
    lemma_closed_port(d, q, u, p);
    reveal(closed_blocks_newly_stored);
    reveal(closed_blocks_named);
    let by = choose|by: (int, int)| #[trigger] closed_blocks_named(d, q, by, (u, p));
    let at = choose|h: int|
        0 <= h < d.plans@[q].hints@.len() && #[trigger] hint_names(
            d.plans@[q].hints@[h],
            (u, p),
            by,
        );
    assert(hint_names(d.plans@[q].hints@[at], (u, p), by));
    at
}

/// **The unit and the output that store the blocks which the record closes itself**, for port
/// `on.1` of unit `on.0`, which has rows that the record writes: read off the plan's row.
pub fn closed_blocks_by(d: &DeploymentData, q: usize, on: (usize, usize)) -> (r: (usize, usize))
    requires
        closed_blocks_stored(*d) && closed_block_port(*d, q as int, on.0 as int, on.1 as int)
            && !stored_port(unit_data(*d, q as int, on.0 as int).0, on.1 as int),
    ensures
        closed_blocks_from(*d, q as int, (r.0 as int, r.1 as int), (on.0 as int, on.1 as int)),
{
    let hints = &d.plans[q].hints;
    let ghost port = (on.0 as int, on.1 as int);
    let ghost at: int;
    proof {
        at = lemma_hint_there(*d, q as int, on.0 as int, on.1 as int);
    }
    let mut h: usize = 0;
    while h < hints.len()
        invariant
            q < d.plans@.len() && *hints == d.plans@[q as int].hints && port == (
                on.0 as int,
                on.1 as int,
            ),
            h <= at < hints@.len() && exists|by: (int, int)| #[trigger]
                hint_names(hints@[at], port, by),
            closed_blocks_newly_stored(*d, q as int, port),
        decreases hints@.len() - h,
    {
        if let Some(x) = named_by(&hints[h], on) {
            let ghost by = (x.0 as int, x.1 as int);
            proof {
                assert(hint_names(hints@[h as int], port, by));
                assert(closed_blocks_named(*d, q as int, by, port)) by {
                    reveal(closed_blocks_named);
                }
                assert(closed_blocks_from(*d, q as int, by, port)) by {
                    reveal(closed_blocks_newly_stored);
                }
                assert(by.0 < on.0 < d.plans@[q as int].units@.len() && by.1 < unit_data(
                    *d,
                    q as int,
                    by.0,
                ).1.outputs@.len()) by {
                    reveal(closed_blocks_from);
                    reveal(names_value);
                }
            }
            // The length of the unit's outputs, a machine word, bounds the output's number, so the
            // cast keeps it.
            let n = d.plans[q].units[x.0 as usize].binding.outputs.len();
            assert(x.1 < n);
            return (x.0 as usize, x.1 as usize);
        }
        h += 1;
    }
    // The fact says that some row names an output, row `at`: the loop returned there at the latest.
    vstd::pervasive::unreached()
}

} // verus!
