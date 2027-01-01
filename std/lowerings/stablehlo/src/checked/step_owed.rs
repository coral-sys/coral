//! **What the call of a recurrent layer is worth to the contract's four nodes**
//! ([`super::stepped`]): each is its operator of what the contract hands it, so it owes nothing. It
//! is said of the skeleton alone, as [`super::noted`] says it of the other notes.
//!
//! The kernel's words speak of a request whose every row is known, those behind the row too. That
//! these are known follows in two steps: the rows of one request hang together by the operand that
//! goes on from the row before (`lemma_rows_together`), and of a request the skeleton knows every
//! node before this one at every row. A node that lives inside the call is known only where the
//! words speak (`lemma_known_there`), so whoever has it as an operand has their premises with it.
#[cfg(verus_keep_ghost)]
use super::noted::{fewer_items, has_its_rows, is_found, lemma_found_one, lemma_has_shape};
#[cfg(verus_keep_ghost)]
use super::ports::port_is;
use crate::calls::PinnedCall;
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::{
    border::world,
    num::*,
    requests::{none_left_out, numbers_before_first, rows_with},
    unit::*,
    RunStart,
};
use crate::proofs::{
    compose::ProgramLaunch,
    recurrent_call::StepKernelSizes,
    recurrent_step::{StepArrays, StepResults},
};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    across::*, carried::*, cases::requests::two_rows_have_one_request, compose::*, lists::*,
    operators::*, recurrent_call::*, recurrent_nodes::*, recurrent_step::*, rows::*,
};
#[cfg(verus_keep_ghost)]
use coral_op_dense::recurrent::{
    conv::{ConvShift, ConvStep},
    delta::{GatedDelta, GatedDeltaRead},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{item_isolation::item_takes_from, kernel_contract::*};
use coral_spec::execution::memory::Affine;
use vstd::prelude::*;

verus! {

/// An operand that goes on from the row before: a port, a body node, and the sum that says whether
/// a row goes on.
pub type GoesOn = (nat, nat, Affine);

/// **The call that the four nodes live in**, and one node of the contract whose first operand goes
/// on from the row before, by which the rows of a request hang together.
pub ghost struct StepIn {
    /// The kernel.
    pub call: PinnedCall,
    /// Its sizes.
    pub z: StepKernelSizes,
    /// What it is given.
    pub a: StepArrays,
    /// What it gives.
    pub out: StepResults,
    /// The chip of the four nodes.
    pub chip: int,
    /// That node.
    pub by: int,
    /// And its first operand.
    pub on: GoesOn,
}

/// The tables of the call are as the contract asks, and its live rows are the launch's items.
#[verifier::opaque]
pub(crate) open spec fn tables_there(
    u: Lowered,
    (z, a, chip): (StepKernelSizes, StepArrays, int),
    r: ProgramLaunch,
) -> bool {
    exists|served: int| #[trigger]
        the_step(z, a, u.start(r), chip).tables_right(item_count(r.m0, r.args, u.k), served)
}

/// The first operand of node `b` goes on so.
pub(crate) open spec fn has_carry(u: Lowered, b: int, on: GoesOn) -> bool {
    &&& 0 <= b < u.k.body.len() && u.k.body[b].args.len() > 0
    &&& u.k.body[b].args[0] == (Operand::Carry { init: on.0, body: on.1, cont: on.2 })
}

/// **What is asked of the state that a node goes on from** (`super::carried`), beside the call:
/// which rows go on is what the call's tables say; at a request's first row the port shows the
/// state that the call starts from; and the tables are the contract's in each launch with an item.
#[verifier::opaque]
pub(crate) open spec fn carry_right(
    u: Lowered,
    (z, a, chip): (StepKernelSizes, StepArrays, int),
    part: InStep,
    on: GoesOn,
) -> bool {
    &&& on.0 < u.k.inputs.len() && u.goes_on_from(on.0, on.2, first_on(z, a, chip))
    &&& u.port_starts(on.0 as int, chip, Element::F32, had_before(z, a, part), first_on(z, a, chip))
    &&& forall|r: ProgramLaunch|
        u.happened(r) && 0 < item_count(r.m0, r.args, u.k) ==> #[trigger] tables_there(
            u,
            (z, a, chip),
            r,
        )
}

/// **What the check finds of the call, in one unit**: the text has it; the kernel does what is
/// believed of it; its tables are the contract's in each launch with an item; and which rows go on
/// is what these tables say.
#[verifier::opaque]
pub(crate) open spec fn step_there(u: Lowered, s: StepIn) -> bool {
    &&& steps_by(s.call, s.z, s.a, s.out) && 0 <= s.chip < u.p.chips
    &&& forall|r: ProgramLaunch|
        u.happened(r) ==> #[trigger] kernel_reads_the_memories(u.start(r), s.call)
    &&& forall|r: ProgramLaunch|
        u.happened(r) && 0 < item_count(r.m0, r.args, u.k) ==> #[trigger] tables_there(
            u,
            (s.z, s.a, s.chip),
            r,
        )
    &&& u.goes_on_from(s.on.0, s.on.2, first_on(s.z, s.a, s.chip))
    &&& has_carry(u, s.by, s.on)
}

/// One item of one run on the call's chip: the run, the item, its request by the call's tables, and
/// how many requests these serve.
pub ghost struct ItemThere {
    /// The run.
    pub r: ProgramLaunch,
    /// The item.
    pub i: int,
    /// Its request.
    pub q: int,
    /// The served requests.
    pub served: int,
}

/// It is one.
#[verifier::opaque]
pub(crate) open spec fn item_there(u: Lowered, s: StepIn, at: ItemThere) -> bool {
    let live = item_count(at.r.m0, at.r.args, u.k);
    &&& u.happened(at.r) && 0 <= at.i < live
    &&& row_there(
        (s.call, s.out),
        s.z,
        s.a,
        (u.start(at.r), s.chip),
        (live, at.served),
        (at.i, at.q),
    )
}

// ---------------------------------------------------------------- Each item is a request's row
/// A row below the first one of request `n` is a row of one before it.
proof fn lemma_some_request(x: RecurrentCall, (live, served): (int, int), t: int, n: int) -> (q:
    int)
    requires
        x.rows_by_request(live, served) && 0 <= n <= x.z.requests && 0 <= t < x.start(n),
    ensures
        x.is_row_of(t, q),
    decreases n,
{
    reveal(RecurrentCall::rows_by_request);
    if n == 0 {
        0
    } else if x.start(n - 1) <= t {
        assert(x.start(n - 1 + 1) == x.start(n));
        n - 1
    } else {
        lemma_some_request(x, (live, served), t, n - 1)
    }
}

/// **Each item is a row of a request by the call's tables.**
proof fn lemma_item_there(u: Lowered, s: StepIn, r: ProgramLaunch, i: int) -> (at: ItemThere)
    requires
        step_there(u, s) && u.happened(r) && 0 <= i < item_count(r.m0, r.args, u.k),
    ensures
        at.r == r && at.i == i && item_there(u, s, at),
{
    let live = item_count(r.m0, r.args, u.k);
    let x = the_step(s.z, s.a, u.start(r), s.chip);
    reveal(step_there);
    assert(tables_there(u, (s.z, s.a, s.chip), r));
    reveal(tables_there);
    let served = choose|served: int| #[trigger] x.tables_right(live, served);
    reveal(RecurrentCall::tables_right);
    assert(x.start(x.z.requests) == live && 0 <= x.z.requests) by {
        reveal(RecurrentCall::rows_by_request);
    }
    let q = lemma_some_request(x, (live, served), i, x.z.requests);
    let at = ItemThere { r, i, q, served };
    assert(u.start(r).exact && u.start(r).chips == u.p.chips) by {
        reveal(world);
    }
    reveal(item_there);
    at
}

// ---------------------------------------------------------------- The rows of one request
/// Another row of that item's request is an item too, and one there.
proof fn lemma_row_there(u: Lowered, s: StepIn, at: ItemThere, t: int)
    requires
        item_there(u, s, at),
        the_step(s.z, s.a, u.start(at.r), s.chip).is_row_of(t, at.q),
    ensures
        item_there(u, s, ItemThere { i: t, ..at }),
{
    reveal(item_there);
    let live = item_count(at.r.m0, at.r.args, u.k);
    let x = the_step(s.z, s.a, u.start(at.r), s.chip);
    assert(0 <= t < live) by {
        reveal(RecurrentCall::tables_right);
        lemma_starts_go_up(x, live, at.served, at.q + 1, x.z.requests);
        lemma_starts_go_up(x, live, at.served, 0, at.q);
        reveal(RecurrentCall::rows_by_request);
    }
}

/// A row belongs to its request's first one.
proof fn lemma_with_the_first(u: Lowered, s: StepIn, at: ItemThere)
    requires
        step_there(u, s) && item_there(u, s, at),
    ensures
        rows_with(u.k, u.unit(at.r), at.i, the_step(s.z, s.a, u.start(at.r), s.chip).start(at.q)),
    decreases at.i,
{
    let (r, i, w, ev) = (at.r, at.i, u.start(at.r), u.unit(at.r));
    let x = the_step(s.z, s.a, w, s.chip);
    let live = item_count(r.m0, r.args, u.k);
    let first = first_on(s.z, s.a, s.chip);
    assert(0 <= i < live && x.is_row_of(i, at.q) && first(w, i) == x.start(at.q) && u.happened(r))
        by {
        reveal(item_there);
        lemma_one_request(x, (live, at.served), i, at.q);
    }
    if x.start(at.q) < i {
        assert(u.goes_on_at((r, i), s.on.0, s.on.2, first)) by {
            reveal(step_there);
            reveal(Lowered::goes_on_from);
        }
        assert(takes_from(u.k, ev, i, i - 1)) by {
            reveal(step_there);
            reveal(takes_from);
            reveal(item_takes_from);
            assert(u.k.body[s.by].args[0] is Carry);
        }
        lemma_takes_from_its_request(u.k, ev, i, i - 1);
        lemma_row_there(u, s, at, i - 1);
        lemma_with_the_first(u, s, ItemThere { i: i - 1, ..at });
        two_rows_have_one_request(u.k, ev, i, i - 1, x.start(at.q));
    } else {
        reveal(rows_with);
    }
}

/// **All rows of a request belong together**, those behind the row too.
proof fn lemma_rows_together(u: Lowered, s: StepIn, at: ItemThere, t: int)
    requires
        step_there(u, s) && item_there(u, s, at),
        the_step(s.z, s.a, u.start(at.r), s.chip).is_row_of(t, at.q),
    ensures
        rows_with(u.k, u.unit(at.r), at.i, t),
{
    let ev = u.unit(at.r);
    let first = the_step(s.z, s.a, u.start(at.r), s.chip).start(at.q);
    lemma_row_there(u, s, at, t);
    lemma_with_the_first(u, s, at);
    lemma_with_the_first(u, s, ItemThere { i: t, ..at });
    two_rows_have_one_request(u.k, ev, t, first, t);
    two_rows_have_one_request(u.k, ev, at.i, first, t);
}

// ---------------------------------------------------------------- What is known of an operand
/// **An operand that is found is known at every row of the request**: a port to each item, a node
/// before this one by what the skeleton knows of the request.
proof fn lemma_known_at(
    u: Lowered,
    r: ProgramLaunch,
    (i, t): (int, int),
    (b, k): (int, int),
    x: OperandMeaning,
)
    requires
        0 <= b < u.k.body.len() && 0 <= u.nodes[b].chip < u.p.chips && is_found(u, b, k, x),
        u.happened(r) && u.request_known(r, i, b) && rows_with(u.k, u.unit(r), i, t),
    ensures
        tensors_at(x, u.start(r), u.nodes[b].chip, t) is Some,
{
    reveal(tensors_at);
    let c = u.nodes[b].chip;
    assert(u.item(r, t) && u.nodes_known(r, t, b)) by {
        reveal(Lowered::request_known);
    }
    match u.k.body[b].args[k] {
        Operand::Input(p) => {
            reveal(port_is);
        },
        Operand::Body(j) => {
            assert(u.node_known(r, t, j as int)) by {
                reveal(Lowered::nodes_known);
            }
            if u.nodes[j as int].chip != c {
                assert(u.request_known(r, t, j as int + 1)) by {
                    reveal(Lowered::request_known);
                    assert forall|y: int| #[trigger] rows_with(u.k, u.unit(r), t, y) implies u.item(
                        r,
                        y,
                    ) && u.nodes_known(r, y, j as int + 1) && numbers_before_first(
                        u.sem.codecs,
                        u.k,
                        u.unit(r),
                        y,
                    ) && u.copies_agree(r, y) && none_left_out(
                        u.exact(),
                        u.ops,
                        u.k,
                        u.unit(r),
                        y,
                        j as int + 1,
                    ) by {
                        two_rows_have_one_request(u.k, u.unit(r), i, t, y);
                        assert(u.nodes_known(r, y, b));
                        reveal(Lowered::nodes_known);
                        reveal(none_left_out);
                    }
                }
                assert(has_row_of(u, r, t, j as int, c)) by {
                    reveal(on_every_chip);
                }
                reveal(has_row_of);
            }
            reveal(tensor_of);
        },
        _ => {},
    }
}

/// A value of rows that is known at a row is so number by number.
proof fn lemma_row_known_at(m: crate::meaning::HloMeaning, w: RunStart, c: int, t: int)
    requires
        tensors_at(OperandMeaning::Rows(m), w, c, t) is Some,
    ensures
        is_row(m(w), c, t),
{
    reveal(tensors_at);
    reveal(tensor_of);
}

/// And an array that all rows share.
proof fn lemma_flat_known_at(m: crate::meaning::HloMeaning, w: RunStart, c: int, t: int)
    requires
        tensors_at(OperandMeaning::Flat(m), w, c, t) is Some,
    ensures
        is_flat(m(w), c),
{
    reveal(tensors_at);
    reveal(tensor_of);
}

/// **A value inside the call that is known at a row has the words' premises with it.**
proof fn lemma_known_there(u: Lowered, s: StepIn, at: ItemThere, part: InStep)
    requires
        item_there(u, s, at) && 0 < part.long(s.z) <= u64::MAX,
        is_row(in_step(s.z, s.a, part)(u.start(at.r)), s.chip, at.i),
    ensures
        part.whole(the_step(s.z, s.a, u.start(at.r), s.chip), u.start(at.r), at.q),
{
    let (w, v) = (u.start(at.r), in_step(s.z, s.a, part)(u.start(at.r)));
    let x = the_step(s.z, s.a, w, s.chip);
    reveal(item_there);
    lemma_one_request(x, (item_count(at.r.m0, at.r.args, u.k), at.served), at.i, at.q);
    assert(is_known(v.ty.element, cell(v, s.chip, at.i, 0))) by {
        reveal(is_row);
        reveal(in_step);
    }
    reveal(in_step);
}

/// The state that a request had is numbers, where it had one: its first row reads them.
proof fn lemma_had_known(u: Lowered, s: StepIn, at: ItemThere, part: InStep, (b, p): (int, nat))
    requires
        step_there(u, s) && item_there(u, s, at) && !(part is Mixed),
        u.request_known(at.r, at.i, b),
        u.port_starts(
            p as int,
            s.chip,
            Element::F32,
            had_before(s.z, s.a, part),
            first_on(s.z, s.a, s.chip),
        ),
        the_step(s.z, s.a, u.start(at.r), s.chip).has(at.q),
    ensures
        ({
            let (w, x) = (u.start(at.r), the_step(s.z, s.a, u.start(at.r), s.chip));
            &&& part is Kept ==> forall|n: int|
                0 <= n < x.kept_numbers() ==> (#[trigger] x.kept(w, at.q, n)) is Real
            &&& part is Memory ==> forall|n: int|
                0 <= n < x.memory_numbers() ==> (#[trigger] x.memory(w, at.q, n)) is Real
        }),
{
    let (r, w) = (at.r, u.start(at.r));
    let x = the_step(s.z, s.a, w, s.chip);
    let t = x.start(at.q);
    lemma_with_the_first(u, s, at);
    assert(u.item(r, t) && u.happened(r)) by {
        reveal(Lowered::request_known);
        reveal(item_there);
    }
    assert(x.is_row_of(t, at.q) && request_of(x, t) == at.q) by {
        reveal(item_there);
        lemma_one_request(x, (item_count(r.m0, r.args, u.k), at.served), t, at.q);
    }
    let l = had_before(s.z, s.a, part)(w, s.chip, t);
    assert(first_on(s.z, s.a, s.chip)(w, t) == t);
    assert(is_list(Element::F32, l)) by {
        reveal(Lowered::port_starts);
    }
    assert(l == seq![part.had(x, w, at.q)]);
    reveal(is_list);
    if part is Kept {
        assert forall|n: int| 0 <= n < x.kept_numbers() implies (#[trigger] x.kept(
            w,
            at.q,
            n,
        )) is Real by {
            assert(is_known(Element::F32, l[0].get(n)));
        }
    } else {
        assert forall|n: int| 0 <= n < x.memory_numbers() implies (#[trigger] x.memory(
            w,
            at.q,
            n,
        )) is Real by {
            assert(is_known(Element::F32, l[0].get(n)));
        }
    }
}

// ---------------------------------------------------------------- The four nodes
/// Node `b` is operator `A` with these words, on the call's chip, and its value is `m` with a row
/// an item.
pub(crate) open spec fn is_node<A: coral_graph_ir::plugin::op::OpSpec>(
    u: Lowered,
    s: StepIn,
    b: int,
    words: Seq<nat>,
    m: crate::meaning::HloMeaning,
    to: Ty,
) -> bool {
    &&& 0 <= b < u.k.body.len() && u.nodes[b] == (NodePlace { chip: s.chip, m })
    &&& has_its_rows(u, b, s.z.rows, to)
    &&& stands_for::<A>(u.sem.policy, u.k.body[b].op, words)
}

/// Operand 0 of node `b` is the state behind the row before.
proof fn lemma_state_operand(u: Lowered, s: StepIn, b: int, x: GoesOn, part: InStep)
    requires
        has_carry(u, b, x) && u.nodes[b].chip == s.chip,
        x.0 < u.k.inputs.len() && x.1 <= b,
        u.nodes[x.1 as int] == (NodePlace { chip: s.chip, m: in_step(s.z, s.a, part) }),
        u.goes_on_from(x.0, x.2, first_on(s.z, s.a, s.chip)),
        u.port_starts(
            x.0 as int,
            s.chip,
            Element::F32,
            had_before(s.z, s.a, part),
            first_on(s.z, s.a, s.chip),
        ),
    ensures
        u.operand_is(b, 0, state_before(s.z, s.a, part, s.chip)),
{
    lemma_in_step_typed(s.z, s.a, part);
    assert forall|w: RunStart|
        (#[trigger] (u.nodes[x.1 as int].m)(w)).ty.element == Element::F32 by {
        reveal(typed_as);
    }
    lemma_carry_operand(
        u,
        b,
        0,
        x,
        Element::F32,
        had_before(s.z, s.a, part),
        first_on(s.z, s.a, s.chip),
    );
}

/// The rows that the kept inputs are made of are known, all of the request.
proof fn lemma_inputs_whole(u: Lowered, s: StepIn, at: ItemThere, b: int, on: GoesOn)
    requires
        step_there(u, s) && item_there(u, s, at),
        0 <= b < u.k.body.len() && u.nodes[b].chip == s.chip,
        u.request_known(at.r, at.i, b),
        is_found(u, b, 1, OperandMeaning::Rows(s.a.rows)),
        carry_right(u, (s.z, s.a, s.chip), InStep::Kept, on),
    ensures
        inputs_whole(the_step(s.z, s.a, u.start(at.r), s.chip), u.start(at.r), at.q),
{
    let (r, w) = (at.r, u.start(at.r));
    let x = the_step(s.z, s.a, w, s.chip);
    if x.has(at.q) {
        reveal(carry_right);
        lemma_had_known(u, s, at, InStep::Kept, (b, on.0));
    }
    assert(steps_by(s.call, s.z, s.a, s.out) && 0 <= s.chip < u.p.chips && u.happened(r)) by {
        reveal(step_there);
        reveal(item_there);
    }
    assert forall|t: int, c: int| x.is_row_of(t, at.q) && 0 <= c < x.z.channels() implies (
    #[trigger] x.at2(0, t, c)) is Real by {
        lemma_rows_together(u, s, at, t);
        lemma_known_at(u, r, (at.i, t), (b, 1), OperandMeaning::Rows(s.a.rows));
        lemma_row_known_at(s.a.rows, w, s.chip, t);
        lemma_real_there((s.call, s.out), s.z, s.a, (w, s.chip), (0, t, c));
    }
    reveal(inputs_whole);
}

/// A number of a row that is known is a real number: of the rows (operand 0) or of a gate (1, 2).
proof fn lemma_real_there(
    of: (PinnedCall, StepResults),
    z: StepKernelSizes,
    a: StepArrays,
    (w, chip): (RunStart, int),
    (operand, t, c): (int, int, int),
)
    requires
        steps_by(of.0, z, a, of.1) && 0 <= operand < 3 && 0 <= c,
        operand == 0 ==> c < z.channels() && is_row((a.rows)(w), chip, t),
        operand == 1 ==> c < z.value_heads && is_row((a.write)(w), chip, t),
        operand == 2 ==> c < z.value_heads && is_row((a.forget)(w), chip, t),
    ensures
        the_step(z, a, w, chip).at2(operand, t, c) is Real,
{
    let x = the_step(z, a, w, chip);
    lemma_step_typed(of.0, z, a, of.1, w, chip);
    lemma_step_shapes(of.0, z);
    reveal(RecurrentCall::typed);
    assert(x.xs[0] == (a.rows)(w) && x.xs[1] == (a.write)(w) && x.xs[2] == (a.forget)(w));
    assert(x.xs[operand].ty == of.0.inputs@[operand].spec());
    assert(is_known(Element::Bf16, cell(x.xs[operand], chip, t, c))) by {
        reveal(is_row);
    }
}

/// **The kept inputs owe nothing.**
pub(crate) proof fn lemma_kept_owed(u: Lowered, s: StepIn, b: int, on: GoesOn)
    requires
        step_there(u, s) && b == on.1 && has_carry(u, b, on),
        is_node::<ConvShift>(
            u,
            s,
            b,
            s.z.shift_words(),
            in_step(s.z, s.a, InStep::Kept),
            in_step_type(s.z, InStep::Kept),
        ),
        InStep::Kept.long(s.z) <= u64::MAX && u.k.body[b].args.len() == 2,
        is_found(u, b, 1, OperandMeaning::Rows(s.a.rows)),
        carry_right(u, (s.z, s.a, s.chip), InStep::Kept, on),
    ensures
        u.node_owed(b),
{
    let words = s.z.shift_words();
    let xs = seq![state_before(s.z, s.a, InStep::Kept, s.chip), OperandMeaning::Rows(s.a.rows)];
    let of = (s.call, s.out);
    lemma_is_operator::<ConvShift>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, s.z.rows, in_step_type(s.z, InStep::Kept));
    reveal(carry_right);
    lemma_state_operand(u, s, b, on, InStep::Kept);
    lemma_found_one(u, b, 1, xs[1]);
    assert(lowers_in_runs::<ConvShift>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<ConvShift>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            let at = lemma_item_there(u, s, r, i);
            assert(u.request_known(r, i, b)) by {
                reveal(Lowered::sources_known);
            }
            lemma_inputs_whole(u, s, at, b, on);
            reveal(item_there);
            let live = item_count(r.m0, r.args, u.k);
            lemma_shift_there(of, s.z, s.a, (u.start(r), s.chip), (live, at.served), (i, at.q));
        }
    }
    lemma_node_in_runs::<ConvShift>(u, b, words, s.z.rows, xs);
}

/// **The mixed row owes nothing**, where the node of the kept inputs stands before it.
pub(crate) proof fn lemma_mixed_owed(u: Lowered, s: StepIn, b: int, on: GoesOn, words: Seq<nat>)
    requires
        step_there(u, s) && on.1 < b && has_carry(u, b, on),
        is_node::<ConvStep>(
            u,
            s,
            b,
            words,
            in_step(s.z, s.a, InStep::Mixed),
            in_step_type(s.z, InStep::Mixed),
        ),
        words.len() == 3 && words[0] == s.z.channels() && words[1] == s.z.taps,
        0 < InStep::Kept.long(s.z) <= u64::MAX && InStep::Mixed.long(s.z) <= u64::MAX,
        u.nodes[on.1 as int] == (NodePlace { chip: s.chip, m: in_step(s.z, s.a, InStep::Kept) }),
        u.k.body[b].args.len() == 3,
        is_found(u, b, 1, OperandMeaning::Rows(s.a.rows)),
        is_found(u, b, 2, OperandMeaning::Flat(s.a.weight)),
        carry_right(u, (s.z, s.a, s.chip), InStep::Kept, on),
    ensures
        u.node_owed(b),
{
    let xs = seq![
        state_before(s.z, s.a, InStep::Kept, s.chip),
        OperandMeaning::Rows(s.a.rows),
        OperandMeaning::Flat(s.a.weight),
    ];
    let of = (s.call, s.out);
    lemma_is_operator::<ConvStep>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, s.z.rows, in_step_type(s.z, InStep::Mixed));
    assert(steps_by(s.call, s.z, s.a, s.out)) by {
        reveal(step_there);
    }
    reveal(carry_right);
    lemma_state_operand(u, s, b, on, InStep::Kept);
    lemma_found_one(u, b, 1, xs[1]);
    lemma_found_one(u, b, 2, xs[2]);
    assert(lowers_in_runs::<ConvStep>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<ConvStep>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            let at = lemma_item_there(u, s, r, i);
            let w = u.start(r);
            assert(u.request_known(r, i, b)) by {
                reveal(Lowered::sources_known);
            }
            assert(u.node_known(r, i, on.1 as int)) by {
                reveal(Lowered::nodes_known);
            }
            lemma_known_there(u, s, at, InStep::Kept);
            reveal(rows_with);
            lemma_known_at(u, r, (i, i), (b, 2), xs[2]);
            lemma_flat_known_at(s.a.weight, w, s.chip, i);
            reveal(item_there);
            lemma_weight_numbers(s.call, s.z, s.a, s.out, (w, s.chip));
            reveal(weight_whole);
            let live = item_count(r.m0, r.args, u.k);
            lemma_mixed_there(of, s.z, s.a, (w, s.chip), (live, at.served), (i, at.q), words);
        }
    }
    lemma_node_in_runs::<ConvStep>(u, b, words, s.z.rows, xs);
}

/// **The memory owes nothing**, where the mixed row stands before it.
pub(crate) proof fn lemma_memory_owed(u: Lowered, s: StepIn, b: int, on: GoesOn, mixed: nat)
    requires
        step_there(u, s) && b == on.1 && mixed < b && has_carry(u, b, on),
        is_node::<GatedDelta>(
            u,
            s,
            b,
            s.z.delta_words(),
            in_step(s.z, s.a, InStep::Memory),
            in_step_type(s.z, InStep::Memory),
        ),
        InStep::Memory.long(s.z) <= u64::MAX && 0 < InStep::Mixed.long(s.z) <= u64::MAX,
        u.nodes[mixed as int] == (NodePlace { chip: s.chip, m: in_step(s.z, s.a, InStep::Mixed) }),
        u.k.body[b].args.len() == 6 && u.k.body[b].args[1] == Operand::Body(mixed),
        is_found(u, b, 2, OperandMeaning::Rows(s.a.write)),
        is_found(u, b, 3, OperandMeaning::Rows(s.a.forget)),
        is_found(u, b, 4, OperandMeaning::Flat(s.a.rate)),
        is_found(u, b, 5, OperandMeaning::Flat(s.a.bias)),
        carry_right(u, (s.z, s.a, s.chip), InStep::Memory, on),
    ensures
        u.node_owed(b),
{
    let words = s.z.delta_words();
    let xs = memory_operands(s.z, s.a, s.chip);
    let of = (s.call, s.out);
    lemma_is_operator::<GatedDelta>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, s.z.rows, in_step_type(s.z, InStep::Memory));
    reveal(carry_right);
    lemma_state_operand(u, s, b, on, InStep::Memory);
    assert(is_found(u, b, 1, xs[1]));
    assert forall|k: int| 1 <= k < 6 implies #[trigger] u.operand_is(b, k, xs[k]) by {
        assert(is_found(u, b, k, xs[k]));
        lemma_found_one(u, b, k, xs[k]);
    }
    assert(lowers_in_runs::<GatedDelta>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<GatedDelta>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            let at = lemma_item_there(u, s, r, i);
            assert(u.request_known(r, i, b)) by {
                reveal(Lowered::sources_known);
            }
            assert(u.node_known(r, i, mixed as int)) by {
                reveal(Lowered::nodes_known);
            }
            lemma_known_there(u, s, at, InStep::Mixed);
            lemma_step_whole(u, s, at, b, on);
            reveal(item_there);
            let live = item_count(r.m0, r.args, u.k);
            lemma_memory_there(of, s.z, s.a, (u.start(r), s.chip), (live, at.served), (i, at.q));
        }
    }
    lemma_node_in_runs::<GatedDelta>(u, b, words, s.z.rows, xs);
}

/// All that the kernel computes the request's rows from is known.
proof fn lemma_step_whole(u: Lowered, s: StepIn, at: ItemThere, b: int, on: GoesOn)
    requires
        step_there(u, s) && item_there(u, s, at),
        0 <= b < u.k.body.len() && u.nodes[b].chip == s.chip,
        u.request_known(at.r, at.i, b),
        InStep::Mixed.whole(the_step(s.z, s.a, u.start(at.r), s.chip), u.start(at.r), at.q),
        is_found(u, b, 2, OperandMeaning::Rows(s.a.write)),
        is_found(u, b, 3, OperandMeaning::Rows(s.a.forget)),
        is_found(u, b, 4, OperandMeaning::Flat(s.a.rate)),
        is_found(u, b, 5, OperandMeaning::Flat(s.a.bias)),
        carry_right(u, (s.z, s.a, s.chip), InStep::Memory, on),
    ensures
        the_step(s.z, s.a, u.start(at.r), s.chip).request_whole(u.start(at.r), at.q),
{
    let (r, w, i) = (at.r, u.start(at.r), at.i);
    let x = the_step(s.z, s.a, w, s.chip);
    let of = (s.call, s.out);
    if x.has(at.q) {
        reveal(carry_right);
        lemma_had_known(u, s, at, InStep::Memory, (b, on.0));
    }
    assert(steps_by(s.call, s.z, s.a, s.out) && 0 <= s.chip < u.p.chips && u.happened(r)
        && x.is_row_of(i, at.q)) by {
        reveal(step_there);
        reveal(item_there);
    }
    lemma_rows_together(u, s, at, i);
    lemma_known_at(u, r, (i, i), (b, 4), OperandMeaning::Flat(s.a.rate));
    lemma_known_at(u, r, (i, i), (b, 5), OperandMeaning::Flat(s.a.bias));
    lemma_flat_known_at(s.a.rate, w, s.chip, i);
    lemma_flat_known_at(s.a.bias, w, s.chip, i);
    assert(x.weights_known()) by {
        lemma_head_numbers(s.call, s.z, s.a, s.out, (w, s.chip));
        reveal(weight_whole);
        reveal(RecurrentCall::weights_known);
    }
    assert forall|operand: int, t: int, h: int|
        1 <= operand < 3 && x.is_row_of(t, at.q) && 0 <= h < x.z.value_heads implies (
    #[trigger] x.at2(operand, t, h)) is Real by {
        let m = if operand == 1 {
            s.a.write
        } else {
            s.a.forget
        };
        lemma_rows_together(u, s, at, t);
        lemma_known_at(u, r, (i, t), (b, operand + 1), OperandMeaning::Rows(m));
        lemma_row_known_at(m, w, s.chip, t);
        lemma_real_there(of, s.z, s.a, (w, s.chip), (operand, t, h));
    }
    reveal(inputs_whole);
    reveal(RecurrentCall::request_whole);
}

/// **What the rows read owes nothing**: the text has this value, and the kernel is believed.
pub(crate) proof fn lemma_read_owed(
    u: Lowered,
    s: StepIn,
    b: int,
    (memory, mixed): (nat, nat),
    words: Seq<nat>,
    to: Ty,
)
    requires
        step_there(u, s) && memory < b && mixed < b,
        is_node::<GatedDeltaRead>(u, s, b, words, s.out.read, to),
        words.len() == 7 && words.take(6) == s.z.delta_words(),
        0 < InStep::Memory.long(s.z) <= u64::MAX && 0 < InStep::Mixed.long(s.z) <= u64::MAX,
        u.nodes[memory as int] == (NodePlace {
            chip: s.chip,
            m: in_step(s.z, s.a, InStep::Memory),
        }),
        u.nodes[mixed as int] == (NodePlace { chip: s.chip, m: in_step(s.z, s.a, InStep::Mixed) }),
        u.k.body[b].args == seq![Operand::Body(memory), Operand::Body(mixed)],
    ensures
        u.node_owed(b),
{
    let xs = seq![
        OperandMeaning::Rows(in_step(s.z, s.a, InStep::Memory)),
        OperandMeaning::Rows(in_step(s.z, s.a, InStep::Mixed)),
    ];
    let of = (s.call, s.out);
    lemma_is_operator::<GatedDeltaRead>(u.sem, u.k.body[b].op, words);
    lemma_has_shape(u, b, s.z.rows, to);
    lemma_found_one(u, b, 0, xs[0]);
    lemma_found_one(u, b, 1, xs[1]);
    assert(lowers_in_runs::<GatedDeltaRead>(u, b, words, xs)) by {
        reveal(lowers_in_runs);
        assert forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && u.nodes_known(
                r,
                i,
                b,
            ) implies #[trigger] lowers_at::<GatedDeltaRead>(
            words,
            xs,
            u.nodes[b].m,
            u.start(r),
            u.nodes[b].chip,
            i,
        ) by {
            let at = lemma_item_there(u, s, r, i);
            assert(u.node_known(r, i, memory as int) && u.node_known(r, i, mixed as int)) by {
                reveal(Lowered::nodes_known);
            }
            lemma_known_there(u, s, at, InStep::Memory);
            lemma_known_there(u, s, at, InStep::Mixed);
            assert(kernel_reads_the_memories(u.start(r), s.call)) by {
                reveal(step_there);
            }
            reveal(item_there);
            let live = item_count(r.m0, r.args, u.k);
            let on = (u.start(r), s.chip);
            lemma_read_there(of, s.z, s.a, on, (live, at.served), (i, at.q), words);
        }
    }
    lemma_node_in_runs::<GatedDeltaRead>(u, b, words, s.z.rows, xs);
}

} // verus!
