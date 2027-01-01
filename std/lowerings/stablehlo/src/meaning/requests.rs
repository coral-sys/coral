//! **The numbers, row by row of a request** (`numbers_right`): what a program of a unit
//! owes where the rows of one request read each other, as an attention does behind its own step's
//! store.
//!
//! **Of a row that shares a step with a later row of its own prompt which has a value that is no
//! number, the theorem says nothing**, so the claim counts it as lost. (A pinned attention that
//! reads the later row's key or value may give none to the earlier ones, though they do not see
//! it.)
//!
//! What such a row gets is tested, and not proved. The attention kernels were run by themselves on
//! one v6e chip at the sizes of their steps, with one faulty number (none, or an infinity) in a
//! key, a value or a query of a later row. In every run each place of the earlier row held the
//! healthy run's bits or no number, never another finite one, and only within the later row's own
//! block of rows; no other request changed. Not tested: the kernel inside a whole step, and more
//! than one faulty number at a time.
//!
//! **Nor of a row that sees through a window, where a place that its request still lists before the
//! window holds no number**: the pinned kernel reads that place, gives it the weight 0 and
//! multiplies. Such a row came out with the contract's numbers or with none, interpreted at small
//! sizes. Without a window nothing more is left out (`lemma_nothing_asked_without_a_window`).
//!
//! What is left out is said **in the contract's words alone** (`rows_of_request_whole`): every row
//! of this request in this step has numbers for its inputs. What the program computed is no excuse
//! for what it computed next: a text whose keys come out as no numbers is wrong at the key, and is
//! refused there.
//!
//! It goes node by node over all rows of a request at once: if every node before is right for all
//! of them, this one is right for each. So two rows never excuse each other, and a text that is
//! wrong for both is refused (`proofs/cases/requests.rs`).
//!
//! **What a request is** is said by what items take from each other (`takes_from`), so by the
//! contract's own operands and by no table: the smallest set of items of this step that has the
//! item and, with each item, all that it takes from and all that take from it (`rows_with`). An
//! item that takes from none and gives to none is a request of its own.
//!
//! **A drawn token** has one row that is left out, and the only one (`may_be_asked`): a token
//! drawn at a temperature above 0 and below 2^-126, whose bits are from 1 to 8388607. Of every
//! other row that is drawn the statement asks that the value is one that the operator accepts. Of
//! a row with that temperature it asks so only if it is, so it says nothing. It excuses the draw
//! and what is computed after it, and nothing that was made before:
//! **each output is asked by its own source** (`output_asked`), so a key or a value of the store is
//! owed whatever the row draws in the end.
//!
//! **No other choice has that excuse**, as that of a row's experts: such a node owes that its value
//! is one that the operator accepts, and each node behind it that it is right for this same value.
//! Which operators draw a token is said by the plan's own table (`token_draws`), and **the
//! statement takes that table and no set of operators**: with too large a set it would be a weaker
//! promise.
//!
//! **A row that is rounded to an 8-bit or a 4-bit format has one row that is left out too**
//! (`rounding_asked`): one with a number of 2^128 or more on either side of 0. No bf16 and no f32
//! holds such a number, so no chip has it; over the exact reals it could be there. The operator
//! doubles a group's scale until the group fits, without end, and a program doubles as often as its
//! text says. Which operators round so is said by the plan's own table (`rounds_in_groups`), and
//! which of its operands is that row by the operator's id (`rounded_operand`).
//! **It is the exact number that excuses, never one that the run made**: a node is asked, or not,
//! only once every node before it is right (`request_right` in `item_right`), and right is the
//! exact value. So a program that makes too large a number by a fault is refused at that fault.
//! Such a row leaves out the rounding, also where the program has the exact value by chance, and
//! what stands behind it.
//!
//! **What stands behind a node that is left out is not asked either** (`none_left_out`): the nodes
//! numbered behind it, for the rows of its own request in this step. It leaves out nothing of what
//! stands before it, and nothing of another request.
//!
//! **The value of a node that chooses is the one that the run stored.** The values of the nodes
//! stand under an "exists", so whoever names them could name a token that the operator refuses,
//! where the run drew a good one, and be excused. Therefore an output that stores such a node's
//! value is asked as soon as the nodes before that node are right, allowed or not; and the value
//! has the length that the contract gives it, or a longer one could be refused for its length
//! alone. **Where no output stores a token that is drawn, nothing is said of that node and of all
//! that is computed after it.**
//!
//! The program takes such a temperature for 2^-126 itself, and the operator takes it as it is. The
//! token rule refuses a request with one; the check does not use that, and the guard stays.
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar, Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- What a request is
/// The set of items has, with each item of this step, all that it takes from and all that take from
/// it. An item past the last one of the step is none, whatever the contract's terms are there.
#[verifier::opaque]
pub open spec fn holds_together(k: KernelContract, ev: UnitEvent, s: ISet<int>) -> bool {
    forall|a: int, h: int|
        0 <= a < item_count(entry(ev), ev.args, k) && #[trigger] takes_from(k, ev, a, h) ==> (
        s.contains(a) <==> s.contains(h))
}

/// **The rows that a node of item `i` may rest on: those of its request in this step**, and of no
/// other: `j` is in each set that holds together and has `i`. The one line to change if a later row
/// is to excuse no earlier one.
#[verifier::opaque]
pub open spec fn rows_with(k: KernelContract, ev: UnitEvent, i: int, j: int) -> bool {
    forall|s: ISet<int>| #[trigger] holds_together(k, ev, s) && s.contains(i) ==> s.contains(j)
}

// ---------------------------------------------------------------- What a request has
/// Point `pt` is one of item `i` that stands **before the first member** of the view: its member is
/// counted below 0, and all else that the view asks of a point holds there. A view that begins at a
/// row's window has such points for the places that its guards still list; one whose member `j` is
/// position `j` of the request has none (`lemma_none_before_the_first`).
#[verifier::opaque]
pub open spec fn before_the_first(m: Mem, args: Args, v: View, i: int, pt: Point) -> bool {
    &&& pt.len() == v.rank && v.bounds.len() == v.rank && v.rank >= 3 && pt[0] == i && pt[1] < 0
    &&& forall|d: int|
        #![trigger eval_linear(args, pt, v.bounds[d])]
        0 <= d < v.rank && d != 1 ==> (eval_linear(args, pt, v.bounds[d]) matches Some(n) && 0
            <= pt[d] < n)
    &&& guards_hold(m, args, pt, v.guards)
}

/// An operand goes on from port `p` with rows of the step: the keys or the values of an attention.
#[verifier::opaque]
pub open spec fn goes_on_from(k: KernelContract, p: int) -> bool {
    exists|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() && (
        #[trigger] k.body[b].args[a] matches Operand::Extended { init, .. } && init == p)
}

/// **Before the first member of such a port item `i` has numbers too**, as far as the port's own
/// guards list any. It asks something of an attention through a window alone. (The pinned one gives
/// a listed place before a row's window the weight 0 and multiplies; 0 times a value that is no
/// number is no number.)
#[verifier::opaque]
pub open spec fn numbers_before_first(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
) -> bool {
    forall|p: int, pt: Point|
        #![trigger before_the_first(entry(ev), ev.args, k.inputs[p].view, i, pt)]
        0 <= p < k.inputs.len() && goes_on_from(k, p) && before_the_first(
            entry(ev),
            ev.args,
            k.inputs[p].view,
            i,
            pt,
        ) ==> (port_scalar(cx, entry(ev), ev.args, k.inputs[p], pt) matches Some(Scalar::Finite(_)))
}

/// One guard of the view is at most the member at every point whose other coordinates are 0 or
/// more: `j - PAGE * p - i` of a view whose member `j` is place `i` of page `p`.
#[verifier::opaque]
pub open spec fn counts_from_first(v: View) -> bool {
    exists|g: int| 0 <= g < v.guards.len() && #[trigger] at_most_the_member(v, g)
}

/// Guard `g` of the view is.
#[verifier::opaque]
pub open spec fn at_most_the_member(v: View, g: int) -> bool {
    forall|m: Mem, args: Args, pt: Point|
        #![trigger eval_affine(m, args, pt, v.guards[g])]
        pt.len() == v.rank && v.rank >= 3 && (forall|d: int|
            0 <= d < v.rank && d != 1 ==> 0 <= #[trigger] pt[d]) ==> (eval_affine(
            m,
            args,
            pt,
            v.guards[g],
        ) matches Some(n) ==> n <= pt[1])
}

/// Such a view has no point before its first member.
pub proof fn lemma_none_before_the_first(m: Mem, args: Args, v: View, i: int, pt: Point)
    requires
        counts_from_first(v),
    ensures
        !before_the_first(m, args, v, i, pt),
{
    reveal(before_the_first);
    reveal(counts_from_first);
    if before_the_first(m, args, v, i, pt) {
        let g = choose|g: int| 0 <= g < v.guards.len() && #[trigger] at_most_the_member(v, g);
        assert forall|d: int| 0 <= d < v.rank && d != 1 implies 0 <= #[trigger] pt[d] by {
            assert(eval_linear(args, pt, v.bounds[d]) is Some);
        }
        reveal(at_most_the_member);
        assert(eval_affine(m, args, pt, v.guards[g]) is Some);
    }
}

/// **For a contract without a window nothing is asked**: each port that an operand goes on from
/// counts its members from the first position.
pub proof fn lemma_nothing_asked_without_a_window(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        forall|p: int|
            0 <= p < k.inputs.len() && #[trigger] goes_on_from(k, p) ==> counts_from_first(
                k.inputs[p].view,
            ),
    ensures
        numbers_before_first(cx, k, ev, i),
{
    reveal(numbers_before_first);
    assert forall|p: int, pt: Point|
        #![trigger before_the_first(entry(ev), ev.args, k.inputs[p].view, i, pt)]
        0 <= p < k.inputs.len() && goes_on_from(k, p) implies !before_the_first(
        entry(ev),
        ev.args,
        k.inputs[p].view,
        i,
        pt,
    ) by {
        lemma_none_before_the_first(entry(ev), ev.args, k.inputs[p].view, i, pt);
    }
}

/// Nor for one whose operands go on from no port.
pub proof fn lemma_nothing_asked_where_none_goes_on(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
)
    requires
        forall|b: int, a: int|
            0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> !((
            #[trigger] k.body[b].args[a]) is Extended),
    ensures
        numbers_before_first(cx, k, ev, i),
{
    reveal(goes_on_from);
    lemma_nothing_asked_without_a_window(cx, k, ev, i);
}

/// **Every row of `i`'s request in this step has numbers for its inputs**, and what a unit says
/// twice is the same; and where an operand goes on from a window, for the places before it that are
/// still listed (`numbers_before_first`). Of a request where it is not so the statement says
/// nothing.
#[verifier::opaque]
pub open spec fn rows_of_request_whole(sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    forall|j: int| #[trigger]
        rows_with(k, ev, i, j) ==> item_inputs(sem.codecs, entry(ev), ev.args, k, j) is Some
            && mirrors_agree(sem.codecs, k, ev, j) && numbers_before_first(sem.codecs, k, ev, j)
}

/// None of the first `n` nodes of item `i` is one that is left out (`may_be_asked`).
#[verifier::opaque]
pub open spec fn none_left_out(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    n: int,
) -> bool {
    forall|b: int| 0 <= b < n ==> #[trigger] may_be_asked(sem, ops, k, ev, i, b)
}

/// The first `n` nodes are right for every row of `i`'s request, **and none of them was left out**.
/// A node that is left out can have its value right by chance, and then too nothing is said of what
/// stands behind it: so can a rounding. A drawn token is left out only where it is not right.
#[verifier::opaque]
pub open spec fn request_right(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    n: int,
) -> bool {
    forall|j: int| #[trigger]
        rows_with(k, ev, i, j) ==> nodes_right(sem, k, ev, j, n) && none_left_out(
            sem,
            ops,
            k,
            ev,
            j,
            n,
        )
}

/// Node `b` is right, and was not left out, for every row of the request before `i`. Each is an
/// earlier one, so this goes from row to row and in no circle. A recurrent step needs it, which
/// reads the row before at the same node.
#[verifier::opaque]
pub open spec fn earlier_right(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
) -> bool {
    forall|h: int| #[trigger]
        rows_with(k, ev, i, h) && h < i ==> node_right(sem, k, ev, h, b) && may_be_asked(
            sem,
            ops,
            k,
            ev,
            h,
            b,
        )
}

/// **The temperature of a node's settings is above 0 and below 2^-126**, the least number of an f32
/// that has all its digits: the node's second operand is one row, and the bits that begin it are
/// from 1 to 8388607.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn has_tiny_temperature(ins: Seq<Seq<Tensor>>) -> bool {
    &&& ins.len() == 3 && ins[1].len() == 1 && ins[1][0].len() == 7
    &&& 0real < ins[1][0][0] < 8388608real
}

/// **The guard of a node that chooses**: the operator has one value for the item, or the settings'
/// temperature is no such tiny one, or else the value that the run has for the node is one that the
/// operator accepts.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
#[verifier::opaque]
pub open spec fn choice_allowed(
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
) -> bool {
    let ins = body_ins(k, ev, item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0, i, b);
    ||| (sem.policy.exact)(k.body[b].op, ins) is Some
    ||| !has_tiny_temperature(ins)
    ||| (sem.policy.rel)(k.body[b].op, ins, ev.body_values[(i, b)])
}

/// **The operators that draw a token**, by the settings of its request: the rows of the plan's
/// operator table whose id is `coral/sample`, in the plan's own word. An error here can only go to
/// the safe side: an operator under another id that draws is asked like every other, so what it
/// drew has to be proved allowed, or its unit is refused.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn token_draws(ops: Seq<RegisteredSpecWire>) -> ISet<OpId> {
    ISet::new(|op: OpId| op.0 < ops.len() && ops[op.0 as int].id@ == "coral/sample"@)
}

/// The number is 2^128 or more, on either side of 0: larger than each bf16 and each f32.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn past_all_floats(x: real) -> bool {
    ||| x >= 340282366920938463463374607431768211456real
    ||| x <= -340282366920938463463374607431768211456real
}

/// The operand is one row, and such a number is in it.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn has_number_past_all_floats(x: Seq<Tensor>) -> bool {
    x.len() == 1 && exists|e: int| 0 <= e < x[0].len() && #[trigger] past_all_floats(x[0][e])
}

/// **Which operand an operator rounds in groups, each group with a power of two as its scale**, by
/// the operator's id; `None` for one that rounds none so. It is the first of each: the one row of
/// the three roundings, and the row that goes into V4's experts, which their operator rounds before
/// its products. The experts' weights, shares and choices are no such rows.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn rounded_operand(id: Seq<char>) -> Option<int> {
    if id == "coral/quant-mx"@ {
        Some(0)
    } else if id == "coral/mx-codes"@ {
        Some(0)
    } else if id == "coral/mx-scales"@ {
        Some(0)
    } else if id == "coral/rounded-experts-and-product"@ {
        Some(0)
    } else {
        None
    }
}

/// **The operators that round so**: the rows of the plan's operator table with such an id. An error
/// here can only go to the safe side, as at `token_draws`.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn rounds_in_groups(ops: Seq<RegisteredSpecWire>) -> ISet<OpId> {
    ISet::new(|op: OpId| op.0 < ops.len() && rounded_operand(ops[op.0 as int].id@) is Some)
}

/// **The guard of a node that rounds in groups**: the row that it rounds has no such number, and no
/// other operand is looked at. It is the row by the values of the nodes before, which are right
/// where this is asked (`item_right`).
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
#[verifier::opaque]
pub open spec fn rounding_asked(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
) -> bool {
    let ins = body_ins(k, ev, item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0, i, b);
    let a = rounded_operand(ops[k.body[b].op.0 as int].id@)->0;
    !(0 <= a < ins.len() && has_number_past_all_floats(ins[a]))
}

/// **What is left out of a node**: where its operator draws a token (`token_draws`), at such a tiny
/// temperature, and the run drew one that the operator does not accept; and where its operator
/// rounds in groups (`rounds_in_groups`) a row with a number that no float holds. Every other node
/// is asked, one that chooses too.
// verus-lint: allow(no-new-open-spec): the statement, which a reader has to see
pub open spec fn may_be_asked(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    b: int,
) -> bool {
    &&& token_draws(ops).contains(k.body[b].op) ==> choice_allowed(sem, k, ev, i, b)
    &&& rounds_in_groups(ops).contains(k.body[b].op) ==> rounding_asked(sem, ops, k, ev, i, b)
}

/// Node `b` chooses for item `i`: its operator accepts some value and has no one that is exact.
#[verifier::opaque]
pub open spec fn chooses(sem: Sem, k: KernelContract, ev: UnitEvent, i: int, b: int) -> bool {
    let ins = body_ins(k, ev, item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0, i, b);
    (sem.policy.exact)(k.body[b].op, ins) is None && node_defined(sem, k, ev, i, b)
}

/// Node `b` has a value for item `i`, of the length that the contract gives it.
#[verifier::opaque]
pub open spec fn has_its_length(k: KernelContract, ev: UnitEvent, i: int, b: int) -> bool {
    ev.body_values.contains_key((i, b)) && body_len(entry(ev), ev.args, k, i, b) == Some(
        ev.body_values[(i, b)].len() as int,
    )
}

/// How many nodes there are up to the one that an operand has its values from, with that one: none
/// for a port of the unit.
#[verifier::opaque]
pub open spec fn nodes_up_to(o: Operand) -> int {
    match o {
        Operand::Input(_) => 0,
        Operand::Body(body) | Operand::Carry { body, .. } | Operand::Extended { body, .. } => {
            body as int + 1
        },
    }
}

/// **Output `o` is asked of item `i`**: the nodes up to its source are right for all rows of the
/// request, or the source chooses and the nodes before it are. So what a run draws is the value
/// that the statement speaks of, whether the operator accepts it or not.
#[verifier::opaque]
pub open spec fn output_asked(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    o: int,
) -> bool {
    let source = k.outputs[o].source;
    ||| request_right(sem, ops, k, ev, i, nodes_up_to(source))
    ||| source matches Operand::Body(b) && b < k.body.len() && request_right(
        sem,
        ops,
        k,
        ev,
        i,
        b as int,
    ) && chooses(sem, k, ev, i, b as int)
}

// ---------------------------------------------------------------- The statement
/// **Item `i` is right, if its request was given numbers**: each node is, whose operator has a
/// value for the item and before which all are, for all rows of the request, but for a token that
/// is drawn at such a temperature and not accepted, and for a rounding of a number that no float
/// holds (`may_be_asked`); one that chooses has a value
/// of its length, whether the operator accepts it or not; and each output that is asked holds its
/// source.
#[verifier::opaque]
pub open spec fn item_right(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
) -> bool {
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, i)->0;
    &&& forall|b: int|
        0 <= b < k.body.len() && request_right(sem, ops, k, ev, i, b) && earlier_right(
            sem,
            ops,
            k,
            ev,
            i,
            b,
        ) && node_defined(sem, k, ev, i, b) && may_be_asked(sem, ops, k, ev, i, b)
            ==> #[trigger] node_right(sem, k, ev, i, b)
    &&& forall|b: int|
        0 <= b < k.body.len() && request_right(sem, ops, k, ev, i, b) && chooses(sem, k, ev, i, b)
            ==> #[trigger] has_its_length(k, ev, i, b)
    &&& forall|o: int|
        0 <= o < k.outputs.len() && output_asked(sem, ops, k, ev, i, o) ==> output_stored(
            sem.codecs,
            exit(ev),
            ev.args,
            #[trigger] k.outputs[o],
            i,
            operand_vals(k, ev, ins, i, k.outputs[o].source),
        )
}

/// Each item is right whose request was given numbers. Nothing of what the program made stands in
/// that condition.
#[verifier::opaque]
pub open spec fn items_right(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
) -> bool {
    forall|i: int|
        0 <= i < item_count(entry(ev), ev.args, k) && rows_of_request_whole(sem, k, ev, i)
            ==> #[trigger] item_right(sem, ops, k, ev, i)
}

/// **The numbers, request by request**: if they came out as the exact reals, there are values of
/// the body nodes for which each item is right whose request was given numbers.
#[verifier::opaque]
pub open spec fn numbers_right(
    p: Program,
    k: KernelContract,
    sem: Sem,
    rd: ByteReading,
    ops: Seq<RegisteredSpecWire>,
) -> bool {
    let exact = Sem { policy: exact_policy(sem.policy), codecs: sem.codecs };
    forall|args: Args, m0: Mem, m1: Mem|
        launched(p, k, args, m0) && #[trigger] ran(p, rd, launch_of(k), args, m0, m1, true)
            ==> exists|values: IMap<(int, int), Tensor>| #[trigger]
            items_right(exact, ops, k, unit_of(p, k, args, m0, m1, values))
}

} // verus!
