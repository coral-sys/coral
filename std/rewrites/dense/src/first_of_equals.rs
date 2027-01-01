//! **The first of equal numbers is that number** ([`FirstOfEquals`]): a product that gives one
//! number may be computed `n` times over, of the very same inputs, the `n` numbers put side by side
//! and the first taken. So a plan over several ranks may let each rank make the number, and say
//! which one counts for all.
//!
//! **That the numbers are equal is no premise.** The nodes that make them are the replaced node
//! itself, each with its operator and its inputs, so a use with another input in one of them is
//! refused. That each rank has a copy of such an input with the input's value is said elsewhere, by
//! the core's own rewrite of a node into copies (`Rewrite::Replicate`).
//!
//! A node that reads one input twice is refused, as for a row of rows ([`crate::row_of_rows`]): the
//! core finds an input of a law's node by the first equal input of the replaced one.
use crate::partition::small_ops::{check_op_family, check_op_is};
#[cfg(verus_keep_ghost)]
use crate::partition::small_ops::{lemma_row_means, op_is};
use crate::row_of_rows::{check_reads, check_top_inputs, same_input, RowRefusal};
#[cfg(verus_keep_ghost)]
use crate::row_of_rows::{
    lemma_found, lemma_not_from_outside, lemma_run_inputs, lemma_use_nodes, own_node, reads_run,
};
use coral_graph_ir::data::{LawUseData, NodeData, PartUseData, RegisteredSpec};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{operator_semantics_of, part_use_ok, rewrite_use_ok};
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::attr_words;
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row, row};
use coral_op_dense::copy::{Concat, Slice};
#[cfg(verus_keep_ghost)]
use coral_op_dense::copy::{columns_of, concat_exact, pieces_at, slice_exact, width_upto};
use coral_op_dense::linear::Matmul;
#[cfg(verus_keep_ghost)]
use coral_op_dense::places::{by_row, lemma_by_row_lens, single};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{OperatorSemantics, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{GraphNode, GraphNodeId, OpId};
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::{
    ext_pos, is_cur, law_entry_ok, law_internal_ok, law_node_exact, law_node_exact_inputs,
    law_shape_ok,
};
use core::marker::PhantomData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_basic_div, lemma_small_mod};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- the words
/// The words of a product that gives one number: one place, one output, any inner width and number
/// format.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn gives_one_number(w: Seq<nat>) -> bool {
    w.len() == 4 && w[0] == 1 && w[1] == 1
}

/// The words of the join of `n` numbers: one place, then `n` widths of 1.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn side_by_side(n: nat) -> Seq<nat> {
    Seq::new(n + 1, |k: int| 1nat)
}

/// The words of the slice that takes the first of `n` numbers.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn the_first_of(n: nat) -> Seq<nat> {
    seq![1nat, n, 0nat, 1nat]
}

/// One value, as `n` inputs of a join.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn times(t: Tensor, n: nat) -> Seq<Seq<Tensor>> {
    Seq::new(n, |j: int| seq![t])
}

// ---------------------------------------------------------------- the mathematics
/// `n` widths of 1 are `n` wide.
proof fn lemma_width(n: nat, k: nat)
    requires
        k <= n,
    ensures
        width_upto(side_by_side(n), k) == k,
    decreases k,
{
    if k > 0 {
        lemma_width(n, (k - 1) as nat);
    }
}

/// One place of `width` numbers begins as its function says.
proof fn lemma_first_entry(width: nat, f: spec_fn(nat) -> Tensor)
    requires
        width >= 1,
    ensures
        by_row(1, width, f).len() == width,
        by_row(1, width, f)[0] == f(0)[0],
{
    reveal(by_row);
    lemma_basic_div(0, width as int);
    lemma_small_mod(0, width);
}

/// **The mathematics.** One number `n` times over, side by side, and the first of these, is that
/// number.
pub proof fn lemma_first_of_equals(t: Tensor, n: nat)
    requires
        n >= 1,
        t.len() == 1,
    ensures
        concat_exact(side_by_side(n), times(t, n)) is Some,
        slice_exact(the_first_of(n), seq![seq![concat_exact(side_by_side(n), times(t, n))->Some_0]])
            == Some(t),
{
    let (w, ins) = (side_by_side(n), times(t, n));
    lemma_width(n, n);
    reveal(concat_exact);
    reveal(single);
    let line = |p: nat| pieces_at(w, ins, p).flatten();
    let all = by_row(1, n, line);
    assert(concat_exact(w, ins) == Some(all));
    let pieces = pieces_at(w, ins, 0);
    lemma_row(t, 1, 1, 0);
    assert(row(t, 1, 0) =~= t);
    assert(pieces[0] == t);
    assert(pieces.flatten() == pieces.first() + pieces.drop_first().flatten());
    lemma_first_entry(n, line);
    assert(all[0] == t[0]);
    // The slice in its own words.
    let (v, one) = (the_first_of(n), seq![seq![all]]);
    let taken = |r: nat| columns_of(row(one[0][0], v[1], r), v[2], v[3]);
    assert(v[0] == 1 && v[1] == n && v[2] == 0 && v[3] == 1);
    lemma_mul_basics(v[1] as int);
    assert(v[0] * v[1] == n);
    assert(one[0][0] == all);
    assert(slice_exact(v, one) == Some(by_row(v[0], v[3], taken)));
    lemma_row(all, 1, n, 0);
    lemma_first_entry(1, taken);
    assert(taken(0)[0] == t[0]);
    assert(by_row(1, 1, taken) =~= t);
}

// ---------------------------------------------------------------- the law's nodes
/// Node 0 of the law reads the row of the numbers, node `n + 1`, of this step.
// verus-lint: allow(no-new-open-spec): the words of the law's statement, which a reader has to see
pub open spec fn reads_row(node: GraphNode, first: GraphNode, base: nat, n: nat) -> bool {
    &&& first.inputs.len() == 1 && first.inputs[0].source == own_node(base, n + 1)
    &&& is_cur(first.inputs[0].window) && !node.inputs.contains(first.inputs[0])
}

/// **The nodes `r` take the first of `n` equal numbers for `node`**, a product with the words `w`:
/// nodes 1 to `n` are the replaced node itself, node `n + 1` has their numbers side by side, and
/// node 0 is the first of them.
#[verifier::opaque]
pub open spec fn is_first_of_equals(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    w: Seq<nat>,
    n: nat,
) -> bool {
    let (all, first) = (r[own_node(base, n + 1)], r[own_node(base, 0)]);
    &&& n >= 1 && gives_one_number(w)
    &&& op_is::<Matmul>(ops, node.op, w) && node.inputs.no_duplicates()
    &&& forall|m: GraphNodeId| #[trigger] r.contains_key(m) <==> m.base == base && m.sub <= n + 1
    &&& forall|j: int| 0 <= j < n ==> #[trigger] r[own_node(base, (j + 1) as nat)] == node
    &&& op_is::<Concat>(ops, all.op, side_by_side(n)) && all.inputs.len() == n
    &&& forall|j: int| 0 <= j < n ==> #[trigger] reads_run(node, all, base, j)
    &&& op_is::<Slice>(ops, first.op, the_first_of(n)) && reads_row(node, first, base, n)
}

/// Each of the `n` nodes has the replaced node's value.
proof fn lemma_number(
    p: OperatorSemantics,
    node: GraphNode,
    r: IMap<GraphNodeId, GraphNode>,
    cs: Seq<Seq<Tensor>>,
    m: GraphNodeId,
)
    requires
        r.contains_key(m) && r[m] == node,
        node.inputs.no_duplicates() && cs.len() == node.inputs.len(),
    ensures
        law_node_exact(p, node, r, cs, m) == (p.exact)(node.op, cs),
{
    let many = node.inputs.len() as int;
    assert(node.inputs.subrange(0, many) =~= node.inputs);
    lemma_run_inputs(p, node, r, cs, m, 0, many);
    assert(cs.subrange(0, many) =~= cs);
}

/// The first `i` inputs of the row of the numbers: the replaced node's value, `i` times over.
proof fn lemma_numbers(
    p: OperatorSemantics,
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    (w, n): (Seq<nat>, nat),
    cs: Seq<Seq<Tensor>>,
    i: nat,
)
    requires
        is_first_of_equals(ops, node, base, r, w, n),
        cs.len() == node.inputs.len(),
        i <= n,
    ensures
        law_node_exact_inputs(p, node, r, cs, own_node(base, n + 1), i as int) == match (p.exact)(
            node.op,
            cs,
        ) {
            Some(t) => Some(times(t, i)),
            None => if i == 0 {
                Some(Seq::empty())
            } else {
                None
            },
        },
    decreases i,
{
    let m = own_node(base, n + 1);
    if i > 0 {
        let j = i - 1;
        lemma_numbers(p, ops, node, base, r, (w, n), cs, j as nat);
        let own = own_node(base, (j + 1) as nat);
        assert(reads_run(node, r[m], base, j) && r.contains_key(own) && r[own] == node
            && node.inputs.no_duplicates()) by {
            reveal(is_first_of_equals);
        }
        lemma_number(p, node, r, cs, own);
        node.inputs.index_of_first_ensures(r[m].inputs[j]);
        if let Some(t) = (p.exact)(node.op, cs) {
            assert(times(t, j as nat).push(seq![t]) =~= times(t, i));
        }
    } else if let Some(t) = (p.exact)(node.op, cs) {
        assert(times(t, 0) =~= Seq::empty());
    }
}

/// **The law's nodes have the replaced node's value**, or neither has one.
proof fn lemma_law_value<O: At<Matmul, M> + At<Concat, C> + At<Slice, S>, M, C, S>(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    (w, n): (Seq<nat>, nat),
    cs: Seq<Seq<Tensor>>,
)
    requires
        ids_distinct::<O>(),
        is_first_of_equals(ops, node, base, r, w, n),
        cs.len() == node.inputs.len(),
    ensures
        law_node_exact(operator_semantics_of::<O>(ops), node, r, cs, own_node(base, 0)) == (
        operator_semantics_of::<O>(ops).exact)(node.op, cs),
{
    let p = operator_semantics_of::<O>(ops);
    let (top, line) = (own_node(base, 0), own_node(base, n + 1));
    assert(n >= 1 && gives_one_number(w) && op_is::<Matmul>(ops, node.op, w) && r.contains_key(top)
        && r.contains_key(line) && op_is::<Concat>(ops, r[line].op, side_by_side(n))
        && r[line].inputs.len() == n && op_is::<Slice>(ops, r[top].op, the_first_of(n))
        && reads_row(node, r[top], base, n)) by {
        reveal(is_first_of_equals);
    }
    lemma_numbers(p, ops, node, base, r, (w, n), cs, n);
    node.inputs.index_of_first_ensures(r[top].inputs[0]);
    assert(law_node_exact_inputs(p, node, r, cs, top, 0) == Some(Seq::<Seq<Tensor>>::empty()));
    let numbers = law_node_exact(p, node, r, cs, line);
    assert(law_node_exact_inputs(p, node, r, cs, top, 1) == match numbers {
        Some(all) => Some(Seq::<Seq<Tensor>>::empty().push(seq![all])),
        None => None,
    });
    if let Some(t) = (p.exact)(node.op, cs) {
        lemma_row_means::<O, Matmul, M>(ops, node.op, w, cs);
        lemma_by_row_lens();
        assert(t.len() == 1);
        lemma_first_of_equals(t, n);
        lemma_row_means::<O, Concat, C>(ops, r[line].op, side_by_side(n), times(t, n));
        let all = numbers->Some_0;
        assert(Seq::<Seq<Tensor>>::empty().push(seq![all]) =~= seq![seq![all]]);
        lemma_row_means::<O, Slice, S>(ops, r[top].op, the_first_of(n), seq![seq![all]]);
    }
}

/// The nodes have the shape that the core asks for.
proof fn lemma_law_shape(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
    w: Seq<nat>,
    n: nat,
)
    requires
        is_first_of_equals(ops, node, base, r, w, n),
    ensures
        law_shape_ok(own_node(base, 0), node, r),
{
    reveal(is_first_of_equals);
    assert forall|m: GraphNodeId, i: int|
        #![trigger r[m].inputs[i]]
        r.contains_key(m) && 0 <= i < r[m].inputs.len() implies {
        ||| ext_pos(node, r[m].inputs[i]) is Some
        ||| {
            &&& law_internal_ok(m, r[m].inputs[i].source)
            &&& r.contains_key(r[m].inputs[i].source)
            &&& is_cur(r[m].inputs[i].window)
        }
    } by {
        if m.sub == 0 {
            assert(m == own_node(base, 0));
        } else if m.sub == n + 1 {
            assert(m == own_node(base, n + 1));
            assert(reads_run(node, r[m], base, i));
        } else {
            let j = m.sub - 1;
            assert(m == own_node(base, (j + 1) as nat));
            lemma_found(node, i);
        }
    }
}

/// **What the core asks of the law**, for the words and the number that a check has found.
proof fn lemma_law<O: At<Matmul, M> + At<Concat, C> + At<Slice, S>, M, C, S>(
    ops: Seq<RegisteredSpec>,
    node: GraphNode,
    base: nat,
    r: IMap<GraphNodeId, GraphNode>,
)
    requires
        ids_distinct::<O>(),
        exists|w: Seq<nat>, n: nat| #[trigger] is_first_of_equals(ops, node, base, r, w, n),
    ensures
        law_entry_ok(operator_semantics_of::<O>(ops), own_node(base, 0), node, r),
{
    let (w, n) = choose|w: Seq<nat>, n: nat| #[trigger]
        is_first_of_equals(ops, node, base, r, w, n);
    let p = operator_semantics_of::<O>(ops);
    lemma_law_shape(ops, node, base, r, w, n);
    assert forall|cs: Seq<Seq<Tensor>>|
        cs.len() == node.inputs.len() implies #[trigger] law_node_exact(
        p,
        node,
        r,
        cs,
        own_node(base, 0),
    ) == (p.exact)(node.op, cs) by {
        lemma_law_value::<O, M, C, S>(ops, node, base, r, (w, n), cs);
    }
    assert forall|cs: Seq<Seq<Tensor>>|
        cs.len() == node.inputs.len() && #[trigger] (p.exact)(
            node.op,
            cs,
        ) is Some implies law_node_exact(p, node, r, cs, own_node(base, 0)) == (p.exact)(
        node.op,
        cs,
    ) by {
        lemma_law_value::<O, M, C, S>(ops, node, base, r, (w, n), cs);
    }
}

// ---------------------------------------------------------------- the check
/// Why nodes do not take the first of equal numbers for a node.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FirstRefusal {
    /// The law's own words are not empty. It takes none: its nodes say everything.
    LawWords,
    /// The replaced node is no product that gives one number.
    NotANumber,
    /// The replaced node reads one input twice. The law would be false of it.
    ReadTwice,
    /// The replaced node reads a node of this law.
    ReadsOwn,
    /// The law's nodes are not node 0, one or more numbers, and their row, in this order.
    NodeIds,
    /// A number is made by another operator or of other inputs than the replaced node: nothing says
    /// that it is equal to the others.
    NotEqual,
    /// The numbers are not joined by a width of 1 for each.
    RowWords,
    /// The row does not read the numbers of this step, in their order.
    RowInputs,
    /// Node 0 is not the first number of a row of so many.
    FirstWords,
    /// Node 0 does not read the row of this step.
    FirstInput,
    /// The use names another length for a number than 1, or for the row than their count.
    Size,
}

impl FirstRefusal {
    /// The phrase a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            FirstRefusal::LawWords => "first of equals: the law takes no words",
            FirstRefusal::NotANumber => "first of equals: the node is no product that gives one number",
            FirstRefusal::ReadTwice => "first of equals: the node reads one input twice",
            FirstRefusal::ReadsOwn => "first of equals: the node reads a node of the law",
            FirstRefusal::NodeIds => "first of equals: the law's nodes are not the first, the numbers and their row",
            FirstRefusal::NotEqual => "first of equals: a number is not made as the node is, of its inputs",
            FirstRefusal::RowWords => "first of equals: the numbers are not joined by a width of 1 each",
            FirstRefusal::RowInputs => "first of equals: the row does not read the numbers in order",
            FirstRefusal::FirstWords => "first of equals: the last node does not take the first of so many",
            FirstRefusal::FirstInput => "first of equals: the last node does not read the row",
            FirstRefusal::Size => "first of equals: a length is not that of a number or of their row",
        }
    }
}

/// Whether `own` is the node `node`: the same operator on the same inputs.
fn same_node(own: &NodeData, node: &NodeData) -> (r: bool)
    ensures
        r ==> own.den() == node.den(),
{
    if own.op != node.op || own.inputs.len() != node.inputs.len() {
        return false;
    }
    let mut i: usize = 0;
    while i < node.inputs.len()
        invariant
            i <= node.inputs@.len() == own.inputs@.len(),
            forall|k: int|
                0 <= k < i ==> (#[trigger] own.inputs@[k]).den() == node.inputs@[k].den(),
        decreases node.inputs@.len() - i,
    {
        if !same_input(&own.inputs[i], &node.inputs[i]) {
            return false;
        }
        i += 1;
    }
    assert(own.den().inputs =~= node.den().inputs);
    true
}

/// Checks that the use's nodes are node 0, `n` numbers that are made as `node` is, and one more.
fn check_numbers(u: &LawUseData, node: &NodeData, n: usize) -> (r: Result<(), FirstRefusal>)
    requires
        u.nodes@.len() == n + 2,
    ensures
        r is Ok ==> {
            &&& forall|k: int|
                0 <= k < n + 2 ==> (#[trigger] u.nodes@[k]).0.den() == own_node(
                    u.node as nat,
                    k as nat,
                )
            &&& forall|k: int| 1 <= k <= n ==> (#[trigger] u.nodes@[k]).1.den() == node.den()
        },
{
    let mut k: usize = 0;
    while k < u.nodes.len()
        invariant
            k <= u.nodes@.len() == n + 2,
            forall|i: int|
                0 <= i < k ==> (#[trigger] u.nodes@[i]).0.den() == own_node(
                    u.node as nat,
                    i as nat,
                ),
            forall|i: int| 1 <= i < k && i <= n ==> (#[trigger] u.nodes@[i]).1.den() == node.den(),
        decreases u.nodes@.len() - k,
    {
        if u.nodes[k].0.base.0 != u.node || u.nodes[k].0.sub != k as u64 {
            return Err(FirstRefusal::NodeIds);
        }
        if k >= 1 && k <= n && !same_node(&u.nodes[k].1, node) {
            return Err(FirstRefusal::NotEqual);
        }
        k += 1;
    }
    Ok(())
}

/// Whether operator `o` joins `n` numbers.
fn joins_numbers(ops: &[RegisteredSpec], o: u64, n: usize) -> (r: bool)
    requires
        n < usize::MAX,
    ensures
        r ==> op_is::<Concat>(ops@, OpId(o as nat), side_by_side(n as nat)),
{
    if !check_op_family::<Concat>(ops, o) {
        return false;
    }
    let have = ops[o as usize].attributes.as_slice();
    if have.len() != n + 1 {
        return false;
    }
    let mut i: usize = 0;
    while i < have.len()
        invariant
            i <= have@.len(),
            forall|k: int| 0 <= k < i ==> have@[k] == 1,
        decreases have@.len() - i,
    {
        if have[i] != 1 {
            return false;
        }
        i += 1;
    }
    assert(attr_words(have@) =~= side_by_side(n as nat));
    true
}

/// Checks that `first`, node 0, reads the row of `n` numbers and nothing else.
fn check_first_input(node: &NodeData, first: &NodeData, base: u64, n: usize) -> (r: bool)
    requires
        n < u64::MAX,
        forall|k: int|
            0 <= k < node.inputs@.len() ==> !((#[trigger] node.den().inputs[k]).source.base == base
                && node.den().inputs[k].source.sub > 0),
    ensures
        r ==> reads_row(node.den(), first.den(), base as nat, n as nat),
{
    if first.inputs.len() != 1 {
        return false;
    }
    let own = &first.inputs[0];
    let now = match own.hi {
        Some(hi) => hi == 1,
        None => false,
    };
    if own.source.base.0 != base || own.source.sub != n as u64 + 1 || own.lo != 0 || !now
        || !own.pick.is_each() {
        return false;
    }
    proof {
        assert(first.den().inputs[0] == own.den());
        lemma_not_from_outside(node.den().inputs, own.den(), base);
    }
    true
}

/// Whether each length that the use names is 1 for a number, and `n` for their row, whatever the
/// replaced node's length is. As for a row of rows no theorem needs this check, so nothing is
/// promised here: a test holds it.
fn sizes_right(u: &LawUseData, n: usize) -> bool {
    let mut i: usize = 0;
    while i < u.lens.len()
        decreases u.lens@.len() - i,
    {
        let (id, rule) = &u.lens[i];
        let size = if id.sub >= 1 && id.sub <= n as u64 {
            1
        } else if id.sub > n as u64 && id.sub - n as u64 == 1 {
            n as u64
        } else {
            return false;
        };
        if rule.konst != size || rule.coeff != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// **Checks that the law's nodes take the first of equal numbers for the node.**
fn check_first(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r:
    Result<(), FirstRefusal>)
    ensures
        r is Ok ==> exists|w: Seq<nat>, n: nat| #[trigger]
            is_first_of_equals(ops@, node.den(), u.node as nat, u.den().0, w, n),
{
    if !binds.is_empty() {
        return Err(FirstRefusal::LawWords);
    }
    if !check_op_family::<Matmul>(ops, node.op) {
        return Err(FirstRefusal::NotANumber);
    }
    let w = ops[node.op as usize].attributes.as_slice();
    if w.len() != 4 || w[0] != 1 || w[1] != 1 {
        return Err(FirstRefusal::NotANumber);
    }
    match check_reads(node, u.node) {
        Ok(()) => {},
        Err(RowRefusal::ReadsOwn) => return Err(FirstRefusal::ReadsOwn),
        Err(_) => return Err(FirstRefusal::ReadTwice),
    }
    if u.nodes.len() < 3 || u.nodes.len() as u64 == u64::MAX {
        return Err(FirstRefusal::NodeIds);
    }
    let n = u.nodes.len() - 2;
    check_numbers(u, node, n)?;
    let (first, all) = (&u.nodes[0].1, &u.nodes[n + 1].1);
    if !joins_numbers(ops, all.op, n) {
        return Err(FirstRefusal::RowWords);
    }
    if !check_top_inputs(node, all, u.node, n) {
        return Err(FirstRefusal::RowInputs);
    }
    let words = [1u64, n as u64, 0u64, 1u64];
    if !check_op_is::<Slice>(ops, first.op, &words) {
        return Err(FirstRefusal::FirstWords);
    }
    if !check_first_input(node, first, u.node, n) {
        return Err(FirstRefusal::FirstInput);
    }
    if !sizes_right(u, n) {
        return Err(FirstRefusal::Size);
    }
    proof {
        let (base, r, words_of) = (u.node as nat, u.den().0, attr_words(w@));
        lemma_use_nodes(*u);
        assert(attr_words(words@) =~= the_first_of(n as nat));
        assert forall|j: int| 0 <= j < n implies #[trigger] r[own_node(base, (j + 1) as nat)]
            == node.den() by {
            assert(r[own_node(base, (j + 1) as nat)] == u.nodes@[j + 1].1.den());
        }
        assert(r[own_node(base, (n + 1) as nat)] == u.nodes@[n + 1].1.den());
        assert(r[own_node(base, 0)] == u.nodes@[0].1.den());
        assert(is_first_of_equals(ops@, node.den(), base, r, words_of, n as nat)) by {
            reveal(is_first_of_equals);
        }
    }
    Ok(())
}

/// The law over an op list. `H` stands for the list and finds the three operators by their types
/// ([`Holds`]).
pub struct FirstOfEquals<H>(PhantomData<H>);

impl<H> Named for FirstOfEquals<H> {
    open spec fn id() -> Seq<char> {
        "coral/first-of-equals"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/first-of-equals"
    }
}

impl<O, H> LawSpec<O> for FirstOfEquals<H> where
    H: Holds<Matmul> + Holds<Concat> + Holds<Slice>,
    O: At<Matmul, PlaceIn<H, Matmul>> + At<Concat, PlaceIn<H, Concat>> + At<
        Slice,
        PlaceIn<H, Slice>,
    >,
 {
    fn check_part(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r: Result<
        (),
        &'static str,
    >) {
        Err("first of equals: this law splits nothing")
    }

    fn check_rewrite(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r:
        Result<(), &'static str>) {
        match check_first(ops, binds, u, node) {
            Ok(()) => {
                proof {
                    let (base, r) = (u.node as nat, u.den().0);
                    if ids_distinct::<O>() {
                        lemma_law::<O, PlaceIn<H, Matmul>, PlaceIn<H, Concat>, PlaceIn<H, Slice>>(
                            ops@,
                            node.den(),
                            base,
                            r,
                        );
                    }
                }
                Ok(())
            },
            Err(e) => Err(e.cause()),
        }
    }
}

} // verus!
