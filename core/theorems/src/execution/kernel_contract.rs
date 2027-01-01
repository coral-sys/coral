//! Proofs about what `coral_spec::execution::kernel_contract` defines, and what only they name.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "proofs: plain cargo erases what reads them")
)]
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use crate::execution::miss::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::known::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative, lemma_mul_unary_negation,
};
use vstd::prelude::*;

pub mod elem_point;
pub mod miss;
pub mod named;
pub mod piece;
mod carry_controls;
pub(crate) mod ends_group;
mod ends_controls;
mod extended_blocks;
mod extended_controls;
mod port_controls;
pub(crate) mod unit_step_proof;
pub use taken::TakenFrom;
#[cfg(verus_keep_ghost)]
pub use unit_step_proof::evals::{
    chain_safe, lemma_affine_agree, lemma_affine_pinned, lemma_agree_trans, lemma_chain_agree,
    outside_writes, same_pinned,
};
/// A term at a point, and at every point that begins with it.
pub mod prefixes {
    #[cfg(verus_keep_ghost)]
    pub use super::unit_step_proof::evals::{lemma_linear_prefix, prefix_of};
}
#[cfg(verus_keep_ghost)]
pub use unit_step_proof::facts::{binding_ok_opaque, lemma_bok_pin_in, lemma_target_member};

verus! {

/// Another copy of port `p`'s values.
pub open spec fn mirror_port(view: View, members: Affine, p: nat) -> Port {
    Port { view, members, zero: Seq::empty(), mirror: Some(p), pin: no_pin() }
}

/// `meets` is the frame half and no miss: nothing is lost by the split.
pub proof fn lemma_meets_split(k: KernelContract, sem: Sem, ev: UnitEvent)
    ensures
        meets(k, sem, ev) <==> meets_frame(k, sem.codecs, ev) && (all_int_pre(k, ev) ==> forall|
            i: int,
        |
            0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_missed(sem, k, ev, i)),
{
    reveal(meets_frame);
    let n = item_count(entry(ev), ev.args, k);
    if meets(k, sem, ev) && all_int_pre(k, ev) {
        assert forall|i: int| 0 <= i < n implies #[trigger] copies_exact(sem.codecs, k, ev, i) by {
            let named = item_ok(sem, k, ev, i);
        }
        assert forall|i: int| 0 <= i < n implies !#[trigger] item_missed(sem, k, ev, i) by {
            let named = item_ok(sem, k, ev, i);
        }
    }
    if meets_frame(k, sem.codecs, ev) && all_int_pre(k, ev) && (forall|i: int|
        0 <= i < n ==> !#[trigger] item_missed(sem, k, ev, i)) {
        assert forall|i: int| 0 <= i < n implies {
            &&& !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i)
                ==> #[trigger] item_ok(sem, k, ev, i)
            &&& copies_exact(sem.codecs, k, ev, i)
        } by {
            assert(!item_missed(sem, k, ev, i));
            assert(copies_exact(sem.codecs, k, ev, i));
        }
    }
}

/// **Finite garbage is refused**: a call whose item `i` has inputs that decode and stored results
/// that are finite, but not what the contract's body gives for those inputs, does not meet its
/// contract. An `item_faulted` that counted such an item would excuse it, and the claim would say
/// less: more values would be `Fault`.
pub proof fn lemma_finite_garbage_refused(k: KernelContract, sem: Sem, ev: UnitEvent, i: int)
    requires
        all_int_pre(k, ev),
        0 <= i < item_count(entry(ev), ev.args, k),
        item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some,
        !output_nonfinite(sem.codecs, k, ev, i),
        mirrors_agree(sem.codecs, k, ev, i),
        !item_ok(sem, k, ev, i),
    ensures
        !meets(k, sem, ev),
{
}

/// A contract without pins, bound to targets without pins, has nothing to bind.
pub proof fn lemma_no_pins(k: KernelContract, b: Binding, args: Args, m: Mem)
    requires
        forall|p: int|
            0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).pin.get() is None
                && b.inputs[p].pin.get() is None,
        forall|o: int|
            0 <= o < k.outputs.len() ==> (#[trigger] k.outputs[o]).pin.get() is None
                && b.outputs[o].pin.get() is None,
        forall|o: int|
            0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Input(p)
                ==> p < k.inputs.len()),
    ensures
        pins_ok(k, b, args, m),
{
    reveal(pins_ok);
    lemma_no_pin();
}

/// Under `ports_single`, the element that `elem_at` reads is what any of its points holds.
pub proof fn lemma_elem_single(
    cx: CodecEnv,
    k: KernelContract,
    args: Args,
    m: Mem,
    p: int,
    i: int,
    j: int,
    e: int,
    pt: Point,
)
    requires
        ports_single(k, args, m),
        0 <= p < k.inputs.len(),
        bounds_in_order(k.inputs[p].view),
        at_ije(m, args, k.inputs[p].view, i, j, e, pt),
    ensures
        elem_at(cx, m, args, k.inputs[p], i, j, e) == port_scalar(cx, m, args, k.inputs[p], pt),
{
    reveal(ports_single);
    elem_point::lemma_elem_point(m, args, k.inputs[p].view, i, j, e);
    let q = elem_point(m, args, k.inputs[p].view, i, j, e).unwrap();
    assert(point_ok(m, args, k.inputs[p].view, q) && point_ok(m, args, k.inputs[p].view, pt));
}

/// `ports_single`, for one port's view. Opaque: `lemma_view_single_plain`,
/// `lemma_view_single_block`.
#[verifier::opaque]
pub open spec fn view_single(v: View, args: Args, m: Mem) -> bool {
    forall|pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, v, pt1), point_ok(m, args, v, pt2)]
        point_ok(m, args, v, pt1) && point_ok(m, args, v, pt2) && same_element(pt1, pt2) ==> pt1
            == pt2
}

/// `ports_single` port by port, for a contract whose ports meet it for different reasons.
pub proof fn lemma_ports_single_each(k: KernelContract, args: Args, m: Mem)
    requires
        forall|p: int|
            0 <= p < k.inputs.len() ==> view_single((#[trigger] k.inputs[p]).view, args, m),
    ensures
        ports_single(k, args, m),
{
    reveal(ports_single);
    reveal(view_single);
}

/// A view of rank 3 has no other coordinate.
pub proof fn lemma_view_single_plain(v: View, args: Args, m: Mem)
    requires
        v.rank == 3,
    ensures
        view_single(v, args, m),
{
    reveal(view_single);
    assert forall|pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, v, pt1), point_ok(m, args, v, pt2)]
        point_ok(m, args, v, pt1) && point_ok(m, args, v, pt2) && same_element(pt1, pt2) implies pt1
        == pt2 by {
        assert(pt1 =~= pt2);
    }
}

/// **The guards of a rank-4 view fix its fourth coordinate**: at every point the element lies in
/// block `pt[3]` of `size` elements, `0 <= e - size * block < size`. No pin is needed. The
/// all-gather's rank-major buffer is read this way.
pub proof fn lemma_view_single_block(v: View, args: Args, m: Mem, size: int)
    requires
        v.rank == 4,
        forall|pt: Point| #[trigger] point_ok(m, args, v, pt) ==> 0 <= pt[2] - pt[3] * size < size,
    ensures
        view_single(v, args, m),
{
    reveal(view_single);
    assert forall|pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, v, pt1), point_ok(m, args, v, pt2)]
        point_ok(m, args, v, pt1) && point_ok(m, args, v, pt2) && same_element(pt1, pt2) implies pt1
        == pt2 by {
        lemma_two_digits(size, pt1[3], pt1[2] - pt1[3] * size, pt2[3], pt2[2] - pt2[3] * size);
        assert(pt1 =~= pt2);
    }
}

/// A port of rank 3 has no other coordinate, and a pin fixes the fourth for an item that has a
/// pinned value (without one, two values of the coordinate may both meet the guards).
pub proof fn lemma_ports_single(k: KernelContract, b: Binding, args: Args, m: Mem)
    requires
        forall|p: int|
            0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).view.rank == 3 || (
            k.inputs[p].view.rank == pin_dim() + 1 && k.inputs[p].pin.get() is Some && pins_ok(
                k,
                b,
                args,
                m,
            )),
        // every item with a point has a pinned value
        forall|p: int, pt: Point|
            #![trigger point_ok(m, args, k.inputs[p].view, pt)]
            0 <= p < k.inputs.len() && k.inputs[p].view.rank != 3 && point_ok(
                m,
                args,
                k.inputs[p].view,
                pt,
            ) ==> pinned_at(m, args, k.inputs[p].pin.get().unwrap(), pt[0]) is Some,
    ensures
        ports_single(k, args, m),
{
    reveal(ports_single);
    assert forall|p: int, pt1: Point, pt2: Point|
        #![trigger point_ok(m, args, k.inputs[p].view, pt1), point_ok(m, args, k.inputs[p].view, pt2)]
        0 <= p < k.inputs.len() && point_ok(m, args, k.inputs[p].view, pt1) && point_ok(
            m,
            args,
            k.inputs[p].view,
            pt2,
        ) && same_element(pt1, pt2) implies pt1 == pt2 by {
        let v = k.inputs[p].view;
        if v.rank != 3 {
            reveal(pins_ok);
            let c = k.inputs[p].pin.get().unwrap();
            assert(pin_bound(k, v, 0, c, args, m));
            unit_step_proof::facts::lemma_pin_at_point(m, args, v, 0, c, pt1);
            unit_step_proof::facts::lemma_pin_at_point(m, args, v, 0, c, pt2);
            let r = k.inputs[p].pin;
            assert(unit_step_proof::facts::pin_here(m, args, r, pt1)
                && unit_step_proof::facts::pin_here(m, args, r, pt2));
            assert(v.rank == 4 && pt1.len() == 4 && pt2.len() == 4);
            assert(pinned_at(m, args, c, pt1[0]) == Some(pt1[3]) && pinned_at(m, args, c, pt2[0])
                == Some(pt2[3]));
            assert(pt1[3] == pt2[3]);
        }
        assert(pt1 =~= pt2);
    }
}

// ---------------------------------------------------------------- extend: the deterministic new
// valuation
/// Every port stores its named values, and every member value of every item is in `env` (also when
/// a member has zero elements, so no point of the view names it, and when it is a padding step no
/// cell holds).
pub open spec fn inputs_hold(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    k: KernelContract,
    b: Binding,
    env: Env,
) -> bool {
    &&& forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) ==> match member_id(m, args, names, b.inputs[p], i, j) {
            Some(id) => env.contains_key(id),
            None => false,
        }
    &&& forall|p: int|
        0 <= p < k.inputs.len() ==> port_stored(
            cx,
            m,
            args,
            names,
            #[trigger] k.inputs[p],
            b.inputs[p],
            env,
        )
}

/// Port `p` of item `i` has a member whose value is a `Fault` in `env`.
pub open spec fn input_has_fault(
    m: Mem,
    args: Args,
    names: Names,
    k: KernelContract,
    b: Binding,
    env: Env,
    i: int,
    p: int,
) -> bool {
    exists|j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= j < member_count(m, args, k.inputs[p], i) && (match member_id(
            m,
            args,
            names,
            b.inputs[p],
            i,
            j,
        ) {
            Some(id) => env.contains_key(id) && env[id] is Fault,
            None => false,
        })
}

/// Member `j` of port `p` at item `i` is a value that is a `Fault` in `env`.
pub closed spec fn member_has_fault(r: UnitRun, i: int, p: int, j: int) -> bool {
    match member_id(entry(r.ev), r.ev.args, r.names, r.b.inputs[p], i, j) {
        Some(id) => r.env.contains_key(id) && r.env[id] is Fault,
        None => false,
    }
}

/// How many tensors operand `o` of item `i` stands for.
pub closed spec fn taken_count(k: KernelContract, args: Args, m: Mem, i: int, o: Operand) -> int {
    match o {
        Operand::Input(p) => member_count(m, args, k.inputs[p as int], i),
        Operand::Body(_) => 1,
        Operand::Carry { init, body: _, cont } => if carry_eval(
            m,
            args,
            k,
            init,
            cont,
            i,
        ) matches Some(c) && c >= 0 {
            1
        } else {
            member_count(m, args, k.inputs[init as int], i)
        },
        Operand::Extended { init, body: _, count, own } => {
            let had = member_count(m, args, k.inputs[init as int], i);
            match (
                carry_eval(m, args, k, init, count, i),
                carry_eval(m, args, k, init, own.last, i),
            ) {
                (Some(n), Some(_)) => if n > had {
                    n
                } else {
                    had
                },
                _ => had,
            }
        },
    }
}

/// Where operand `o` of item `i` takes its tensor `j`.
pub closed spec fn taken_at(
    k: KernelContract,
    args: Args,
    m: Mem,
    i: int,
    o: Operand,
    j: int,
) -> TakenFrom {
    match o {
        Operand::Input(p) => TakenFrom::Member(p, j),
        Operand::Body(c) => TakenFrom::Value(i, c),
        Operand::Carry { init, body, cont } => if carry_eval(
            m,
            args,
            k,
            init,
            cont,
            i,
        ) matches Some(c) && c >= 0 {
            TakenFrom::Value(i - 1, body)
        } else {
            TakenFrom::Member(init, j)
        },
        Operand::Extended { init, body, count, own } => if j < member_count(
            m,
            args,
            k.inputs[init as int],
            i,
        ) {
            TakenFrom::Member(init, j)
        } else {
            TakenFrom::Value(
                extended_item(
                    carry_eval(m, args, k, init, own.last, i)->Some_0,
                    own.every,
                    carry_eval(m, args, k, init, count, i)->Some_0,
                    j,
                ),
                body,
            )
        },
    }
}

/// The terms of `up_to_reader` read the item alone, and no word.
pub proof fn lemma_up_to_reader_form()
    ensures
        up_to_reader().every == 1,
        up_to_reader().last.words.len() == 0,
        affine_dims_below(up_to_reader().last, 1) && affine_pinned(up_to_reader().last, 1),
{
    reveal(up_to_reader);
    reveal(affine_pinned);
}

/// Its last item is the reader, whatever the memory holds.
pub proof fn lemma_up_to_reader(k: KernelContract, args: Args, m: Mem, init: nat, i: int)
    ensures
        up_to_reader().every == 1,
        carry_eval(m, args, k, init, up_to_reader().last, i)
            == match k.inputs[init as int].pin.get() {
            None => Some(i),
            Some(p) => match pinned_at(m, args, p, i) {
                Some(_) => Some(i),
                None => None,
            },
        },
{
    lemma_up_to_reader_form();
    reveal(up_to_reader);
    reveal(carry_eval);
    reveal(pin_eval);
    let a = up_to_reader().last;
    assert forall|pt: Point| pt.len() >= 1 && pt[0] == i implies #[trigger] eval_affine(
        m,
        args,
        pt,
        a,
    ) == Some(i) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        let ts = a.linear.terms;
        assert(ts.len() == 1 && ts[0] == (1int, Var::Dim(DimId(0))));
        assert(var_val(args, pt, ts[0].1) == Some(i));
        assert(sum_terms(args, pt, ts, 1) == Some(0 + 1 * i));
    }
    if let Some(p) = k.inputs[init as int].pin.get() {
        if let Some(x) = pinned_at(m, args, p, i) {
            assert(pin_point(i, 0, x)[0] == i);
        }
    }
}

/// Where the count of such an operand has a value at item `i`, its last item is `i`.
pub proof fn lemma_last_is_reader(
    k: KernelContract,
    args: Args,
    m: Mem,
    (init, count): (nat, Affine),
    i: int,
)
    requires
        carry_eval(m, args, k, init, count, i) is Some,
    ensures
        up_to_reader().every == 1,
        carry_eval(m, args, k, init, up_to_reader().last, i) == Some(i),
{
    lemma_up_to_reader(k, args, m, init, i);
    reveal(carry_eval);
}

/// The items of an extended operand lie from its first own member's to its last one's.
pub proof fn lemma_items_between(last: int, every: nat, n: int, had: int, j: int)
    requires
        had <= j < n,
    ensures
        extended_item(last, every, n, had) <= extended_item(last, every, n, j) <= last,
{
    let (x, y, k) = (n - 1 - j, n - 1 - had, every as int);
    lemma_mul_nonnegative(k, x);
    lemma_mul_inequality(x, y, k);
    lemma_mul_is_commutative(k, x);
    lemma_mul_is_commutative(k, y);
}

/// Items at distance 1 are one after the other.
pub proof fn lemma_one_apart(last: int, every: nat, n: int, j: int)
    requires
        every == 1,
    ensures
        extended_item(last, every, n, j) == last + 1 - n + j,
{
    // Once a number is the number, by both orders, on either side of 0.
    let (x, k) = (n - 1 - j, every as int);
    let up = if x >= 0 {
        x
    } else {
        -x
    };
    lemma_mul_inequality(1, k, up);
    lemma_mul_inequality(k, 1, up);
    lemma_mul_unary_negation(k, x);
}

/// An operand stands for the tensors that `taken_at` names, one by one: the contract's reading
/// (`operand_vals`) and this one agree. `ins` are the members that the ports decode to, as many as
/// they count.
pub proof fn lemma_operand_taken(
    k: KernelContract,
    ev: UnitEvent,
    ins: Seq<Seq<Tensor>>,
    i: int,
    o: Operand,
)
    requires
        ({
            let as_many = |p: nat|
                ins[p as int].len() == member_count(entry(ev), ev.args, k.inputs[p as int], i);
            match o {
                Operand::Input(p) => as_many(p),
                Operand::Body(_) => true,
                Operand::Carry { init, .. } => as_many(init),
                Operand::Extended { init, .. } => as_many(init),
            }
        }),
    ensures
        operand_vals(k, ev, ins, i, o) =~= Seq::new(
            taken_count(k, ev.args, entry(ev), i, o) as nat,
            |j: int|
                match taken_at(k, ev.args, entry(ev), i, o, j) {
                    TakenFrom::Value(h, c) => ev.body_values[(h, c as int)],
                    TakenFrom::Member(p, q) => ins[p as int][q],
                },
        ),
{
    reveal(extended_vals);
}

/// One unit as it ran, and the valuation it started from.
pub ghost struct UnitRun {
    /// What the values mean.
    pub sem: Sem,
    /// The unit's contract.
    pub k: KernelContract,
    /// How it is bound.
    pub b: Binding,
    /// What it did.
    pub ev: UnitEvent,
    /// The names of the steps.
    pub names: Names,
    /// The values known before it.
    pub env: Env,
}

/// Item `i` leaves no number to go on with. With `named`, a miss that can be read as one number
/// does leave one (`item_lost`); without, no miss does (`item_tainted`).
// verus-lint: allow(no-new-open-spec-theorems): the switch between the two forms, one case each
pub open spec fn item_out(named: bool, sem: Sem, k: KernelContract, ev: UnitEvent, i: int) -> bool {
    if named {
        item_lost(sem, k, ev, i)
    } else {
        item_tainted(sem, k, ev, i)
    }
}

/// **Body value `bi` of item `i` is a `Fault`**: the item leaves no number (`item_out`), or one of
/// the node's operands is a fault (`operand_out`). An operand's value is an earlier node of the
/// same item or a node of an item before, so this ends: the item goes down, or it stays and the
/// node does. `lemma_body_out_at` gives it for one node.
#[verifier::opaque]
pub closed spec fn body_out_at(named: bool, r: UnitRun, i: int, bi: int) -> bool
    decreases i, bi, 2int,
{
    item_out(named, r.sem, r.k, r.ev, i) || exists|a: int|
        0 <= a < r.k.body[bi].args.len() && operand_out(
            named,
            r,
            i,
            bi,
            #[trigger] r.k.body[bi].args[a],
        )
}

/// `body_out_at` where no miss is named: the item faulted or missed, or an operand is a fault.
// verus-lint: allow(no-new-open-spec-theorems): the form without names is one case of the switch
pub open spec fn body_faulted_at(r: UnitRun, i: int, bi: int) -> bool {
    body_out_at(false, r, i, bi)
}

/// `operand_out` where no miss is named.
// verus-lint: allow(no-new-open-spec-theorems): the form without names is one case of the switch
pub open spec fn operand_faulted(r: UnitRun, i: int, bi: int, o: Operand) -> bool {
    operand_out(false, r, i, bi, o)
}

/// Operand `o` of body node `bi` is a `Fault` at item `i`: one of the tensors that it stands for is
/// one.
#[verifier::opaque]
pub closed spec fn operand_out(named: bool, r: UnitRun, i: int, bi: int, o: Operand) -> bool
    decreases i, bi, 1int,
{
    exists|j: int|
        0 <= j < taken_count(r.k, r.ev.args, entry(r.ev), i, o) && taken_out(
            named,
            r,
            i,
            bi,
            #[trigger] taken_at(r.k, r.ev.args, entry(r.ev), i, o, j),
        )
}

/// What an operand of body node `bi` takes from `t` at item `i` is a `Fault`: the member of a port,
/// or the body value (`lemma_taken_out`). A value that is not earlier in the unit counts as a
/// fault; a checked binding has none.
#[verifier::opaque]
pub closed spec fn taken_out(named: bool, r: UnitRun, i: int, bi: int, t: TakenFrom) -> bool
    decreases i, bi, 0int,
{
    match t {
        TakenFrom::Member(p, q) => member_has_fault(r, i, p as int, q),
        TakenFrom::Value(h, c) => if 0 <= h < i || (h == i && c < bi) {
            body_out_at(named, r, h, c as int)
        } else {
            true
        },
    }
}

/// `body_out_at` for one node.
pub proof fn lemma_body_out_at(named: bool, r: UnitRun, i: int, bi: int)
    ensures
        body_out_at(named, r, i, bi) == (item_out(named, r.sem, r.k, r.ev, i) || exists|a: int|
            0 <= a < r.k.body[bi].args.len() && operand_out(
                named,
                r,
                i,
                bi,
                #[trigger] r.k.body[bi].args[a],
            )),
{
    reveal(body_out_at);
    reveal(operand_out);
}

/// `body_faulted_at` for one node.
pub proof fn lemma_body_faulted_at(r: UnitRun, i: int, bi: int)
    ensures
        body_faulted_at(r, i, bi) == (item_tainted(r.sem, r.k, r.ev, i) || exists|a: int|
            0 <= a < r.k.body[bi].args.len() && operand_faulted(
                r,
                i,
                bi,
                #[trigger] r.k.body[bi].args[a],
            )),
{
    lemma_body_out_at(false, r, i, bi);
}

/// `taken_out` for one source.
pub(crate) proof fn lemma_taken_out(named: bool, r: UnitRun, i: int, bi: int, t: TakenFrom)
    ensures
        taken_out(named, r, i, bi, t) == (match t {
            TakenFrom::Member(p, q) => member_has_fault(r, i, p as int, q),
            TakenFrom::Value(h, c) => (0 <= h < i || (h == i && c < bi)) ==> body_out_at(
                named,
                r,
                h,
                c as int,
            ),
        }),
{
    reveal(body_out_at);
    reveal(taken_out);
}

/// `operand_out` at one operand: one of its tensors is a fault.
pub(crate) proof fn lemma_operand_out_at(named: bool, r: UnitRun, i: int, bi: int, o: Operand)
    ensures
        operand_out(named, r, i, bi, o) == exists|j: int|
            0 <= j < taken_count(r.k, r.ev.args, entry(r.ev), i, o) && taken_out(
                named,
                r,
                i,
                bi,
                #[trigger] taken_at(r.k, r.ev.args, entry(r.ev), i, o, j),
            ),
{
    reveal(operand_out);
    reveal(taken_out);
}

/// What is out where misses are named is out where none is.
pub proof fn lemma_out_less(r: UnitRun, i: int, bi: int)
    ensures
        body_out_at(true, r, i, bi) ==> body_out_at(false, r, i, bi),
    decreases i, bi,
{
    if body_out_at(true, r, i, bi) {
        lemma_body_out_at(true, r, i, bi);
        lemma_body_out_at(false, r, i, bi);
        if item_lost(r.sem, r.k, r.ev, i) {
            reveal(item_lost);
            reveal(item_tainted);
        } else {
            let a = choose|a: int|
                0 <= a < r.k.body[bi].args.len() && operand_out(
                    true,
                    r,
                    i,
                    bi,
                    #[trigger] r.k.body[bi].args[a],
                );
            let o = r.k.body[bi].args[a];
            lemma_operand_out_at(true, r, i, bi, o);
            lemma_operand_out_at(false, r, i, bi, o);
            let j = choose|j: int|
                0 <= j < taken_count(r.k, r.ev.args, entry(r.ev), i, o) && taken_out(
                    true,
                    r,
                    i,
                    bi,
                    #[trigger] taken_at(r.k, r.ev.args, entry(r.ev), i, o, j),
                );
            lemma_taken_out(true, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j));
            lemma_taken_out(false, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j));
            if let TakenFrom::Value(h, c) = taken_at(r.k, r.ev.args, entry(r.ev), i, o, j) {
                if 0 <= h < i || (h == i && c < bi) {
                    lemma_out_less(r, h, c as int);
                }
            }
            assert(taken_out(false, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j)));
            assert(operand_out(false, r, i, bi, o));
        }
    }
}

/// An operand that reads a port is a `Fault` as the port has one.
pub proof fn lemma_input_faulted(r: UnitRun, i: int, bi: int, p: nat)
    ensures
        operand_faulted(r, i, bi, Operand::Input(p)) == input_has_fault(
            entry(r.ev),
            r.ev.args,
            r.names,
            r.k,
            r.b,
            r.env,
            i,
            p as int,
        ),
{
    let o = Operand::Input(p);
    let (m, args, t) = (entry(r.ev), r.ev.args, r.b.inputs[p as int]);
    let n = member_count(m, args, r.k.inputs[p as int], i);
    lemma_operand_out_at(false, r, i, bi, o);
    if operand_out(false, r, i, bi, o) {
        let j = choose|j: int|
            0 <= j < taken_count(r.k, args, m, i, o) && taken_out(
                false,
                r,
                i,
                bi,
                #[trigger] taken_at(r.k, r.ev.args, entry(r.ev), i, o, j),
            );
        lemma_taken_out(false, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j));
        assert(member_id(m, args, r.names, t, i, j) is Some);
    }
    if input_has_fault(m, args, r.names, r.k, r.b, r.env, i, p as int) {
        let j = choose|j: int|
            #![trigger member_id(m, args, r.names, t, i, j)]
            0 <= j < n && (match member_id(m, args, r.names, t, i, j) {
                Some(id) => r.env.contains_key(id) && r.env[id] is Fault,
                None => false,
            });
        lemma_taken_out(false, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j));
        assert(taken_out(false, r, i, bi, taken_at(r.k, r.ev.args, entry(r.ev), i, o, j)));
    }
}

/// **The items `from..=i` take nothing from an item before `from`**: what one of them reads of
/// another item's values is of these items.
#[verifier::opaque]
pub open spec fn run_closed(k: KernelContract, ev: UnitEvent, from: int, i: int) -> bool {
    forall|h: int, g: int|
        from <= h <= i && #[trigger] item_takes_from(k, ev.args, entry(ev), h, g) ==> from <= g
}

/// Items `from..=i` have nothing wrong of their own: each neither faulted nor missed, and has no
/// input that is a `Fault`.
#[verifier::opaque]
pub open spec fn items_sound(r: UnitRun, from: int, i: int) -> bool {
    &&& 0 <= from <= i
    &&& forall|h: int| from <= h <= i ==> !#[trigger] item_tainted(r.sem, r.k, r.ev, h)
    &&& forall|h: int, p: int|
        from <= h <= i && 0 <= p < r.k.inputs.len() ==> !#[trigger] input_has_fault(
            entry(r.ev),
            r.ev.args,
            r.names,
            r.k,
            r.b,
            r.env,
            h,
            p,
        )
}

/// Item `i` and the items it takes values from, back to `from`, which take from none before it,
/// have nothing wrong of their own. For a contract whose operands take from no other item
/// `from == i` serves every item.
#[verifier::opaque]
pub open spec fn run_sound(r: UnitRun, from: int, i: int) -> bool {
    run_closed(r.k, r.ev, from, i) && items_sound(r, from, i)
}

/// What a sound run says of one of its items.
pub proof fn lemma_run_item(r: UnitRun, from: int, i: int, h: int)
    requires
        run_sound(r, from, i),
    ensures
        0 <= from <= i,
        from <= h <= i ==> !item_tainted(r.sem, r.k, r.ev, h),
{
    reveal(run_sound);
    reveal(items_sound);
}

/// **No body value of a sound run is a `Fault`**, whatever the other items of the unit hold.
pub proof fn lemma_run_unfaulted(w: EvaluationContext, r: UnitRun, from: int, i: int, bi: int)
    requires
        r.sem == sem_of(w),
        binding_ok(w, r.k, r.b, r.ev.args, r.names, entry(r.ev)),
        run_sound(r, from, i),
        i < item_count(entry(r.ev), r.ev.args, r.k),
        0 <= bi < r.k.body.len(),
    ensures
        !body_faulted_at(r, i, bi),
{
    unit_step_proof::unit_step::lemma_run_unfaulted_proof(w, r, from, i, bi);
}

/// The unit's values are fresh in `env` (SSA: a unit adds only values it produces, never overwrites
/// one).
pub open spec fn fresh(
    env: Env,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
) -> bool {
    forall|id: ValueId| #[trigger] defines(k, b, ev, names, id) ==> !env.contains_key(id)
}

/// The first `bi` in `bi..nb` with `f(i, bi)`.
pub open spec fn find_bi(f: spec_fn(int, int) -> bool, i: int, nb: int, bi: int) -> Option<int>
    decreases nb - bi,
{
    if bi >= nb {
        None
    } else if f(i, bi) {
        Some(bi)
    } else {
        find_bi(f, i, nb, bi + 1)
    }
}

/// The first `(i, bi)` in `i..n` by `0..nb`, `i` first, with `f(i, bi)`.
pub open spec fn find_ib(f: spec_fn(int, int) -> bool, n: int, nb: int, i: int) -> Option<
    (int, int),
>
    decreases n - i,
{
    if i >= n {
        None
    } else {
        match find_bi(f, i, nb, 0) {
            Some(bi) => Some((i, bi)),
            None => find_ib(f, n, nb, i + 1),
        }
    }
}

/// The test the scan for `id` applies: item `i`, body index `bi` has value `id`.
pub open spec fn body_is(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
) -> spec_fn(int, int) -> bool {
    |i: int, bi: int| body_value_id(entry(ev), ev.args, names, b, i, bi) == Some(id)
}

/// The (item, body index) of the unit whose value is `id` (the first, by the scan; unique under
/// `binding_ok`). Opaque: `lemma_item_and_body_index_of` is its interface.
#[verifier::opaque]
pub open spec fn item_and_body_index_of(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
) -> (int, int) {
    match find_ib(
        body_is(k, b, ev, names, id),
        item_count(entry(ev), ev.args, k),
        k.body.len() as int,
        0,
    ) {
        Some(ib) => ib,
        None => (0, 0),
    }
}

proof fn lemma_find_bi(f: spec_fn(int, int) -> bool, i: int, nb: int, bi: int)
    requires
        0 <= bi,
    ensures
        find_bi(f, i, nb, bi) matches Some(x) ==> bi <= x < nb && f(i, x),
        (exists|y: int| bi <= y < nb && #[trigger] f(i, y)) ==> find_bi(f, i, nb, bi) is Some,
    decreases nb - bi,
{
    if bi < nb && !f(i, bi) {
        lemma_find_bi(f, i, nb, bi + 1);
        if exists|y: int| bi <= y < nb && #[trigger] f(i, y) {
            let y = choose|y: int| bi <= y < nb && #[trigger] f(i, y);
            assert(bi + 1 <= y);
        }
    }
}

proof fn lemma_find_ib(f: spec_fn(int, int) -> bool, n: int, nb: int, i: int)
    requires
        0 <= i,
    ensures
        find_ib(f, n, nb, i) matches Some(ib) ==> i <= ib.0 < n && 0 <= ib.1 < nb && f(ib.0, ib.1),
        (exists|ib: (int, int)| i <= ib.0 < n && 0 <= ib.1 < nb && #[trigger] f(ib.0, ib.1))
            ==> find_ib(f, n, nb, i) is Some,
    decreases n - i,
{
    if i < n {
        lemma_find_bi(f, i, nb, 0);
        if find_bi(f, i, nb, 0) is None {
            lemma_find_ib(f, n, nb, i + 1);
            if exists|ib: (int, int)| i <= ib.0 < n && 0 <= ib.1 < nb && #[trigger] f(ib.0, ib.1) {
                let ib = choose|ib: (int, int)|
                    i <= ib.0 < n && 0 <= ib.1 < nb && #[trigger] f(ib.0, ib.1);
                if ib.0 == i {
                    assert(exists|y: int| 0 <= y < nb && #[trigger] f(i, y));
                }
            }
        }
    }
}

/// A value the unit defines has an (item, body index) by the scan.
pub proof fn lemma_item_and_body_index_of(
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    id: ValueId,
)
    requires
        defines(k, b, ev, names, id),
    ensures
        0 <= item_and_body_index_of(k, b, ev, names, id).0 < item_count(entry(ev), ev.args, k),
        0 <= item_and_body_index_of(k, b, ev, names, id).1 < k.body.len(),
        body_value_id(
            entry(ev),
            ev.args,
            names,
            b,
            item_and_body_index_of(k, b, ev, names, id).0,
            item_and_body_index_of(k, b, ev, names, id).1,
        ) == Some(id),
{
    reveal(item_and_body_index_of);
    let ib = choose|ib: (int, int)|
        0 <= ib.0 < item_count(entry(ev), ev.args, k) && 0 <= ib.1 < k.body.len()
            && #[trigger] body_value_id(entry(ev), ev.args, names, b, ib.0, ib.1) == Some(id);
    let f = body_is(k, b, ev, names, id);
    assert(f(ib.0, ib.1));
    lemma_find_ib(f, item_count(entry(ev), ev.args, k), k.body.len() as int, 0);
}

/// The value of body node `bi` of an item that leaves numbers: the stored one at a named miss, else
/// the kernel's inner value.
// verus-lint: allow(no-new-open-spec-theorems): the switch between the two forms, one case each
pub open spec fn value_at(
    named: bool,
    sem: Sem,
    k: KernelContract,
    ev: UnitEvent,
    i: int,
    bi: int,
) -> Tensor {
    if named && item_readable_miss(sem, k, ev, i) {
        stored_value(sem.codecs, k, seen(ev), i, bi)
    } else {
        ev.body_values[(i, bi)]
    }
}

/// What the new valuation has for body value `ib.1` of item `ib.0`: `Fault` where it is out, else
/// its number.
// verus-lint: allow(no-new-open-spec-theorems): one value of the valuation, in two cases
pub open spec fn outcome_at(named: bool, r: UnitRun, ib: (int, int)) -> Outcome {
    if body_out_at(named, r, ib.0, ib.1) {
        Outcome::Fault
    } else {
        Outcome::Ok(value_at(named, r.sem, r.k, r.ev, ib.0, ib.1))
    }
}

/// The new valuation: `env0` plus one outcome per defined value (`outcome_at`): `Fault` if it is
/// out (`body_out_at`), else its number (`value_at`). A function of the event and `env0`, with no
/// existential.
// verus-lint: allow(no-new-open-spec-theorems): one map, whose two cases each proof reads
pub open spec fn extend_at(
    named: bool,
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
) -> Env {
    IMap::new(
        |id: ValueId| env0.contains_key(id) || defines(k, u.binding, ev, names, id),
        |id: ValueId|
            if defines(k, u.binding, ev, names, id) {
                outcome_at(
                    named,
                    UnitRun { sem: sem_of(w), k, b: u.binding, ev, names, env: env0 },
                    item_and_body_index_of(k, u.binding, ev, names, id),
                )
            } else {
                env0[id]
            },
    )
}

/// The new valuation where no miss is named.
pub open spec fn extend(
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    env0: Env,
) -> Env {
    extend_at(false, w, u, k, ev, names, env0)
}

/// `mk` has at least the unit's own marks: what its items leave out, and with `named` its readable
/// misses.
// verus-lint: allow(no-new-open-spec-theorems): the switch between the two forms, one case each
pub open spec fn has_marks(
    named: bool,
    sem: Sem,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    mk: Marks,
) -> bool {
    if named {
        unit_lost(sem, k, b, ev, names).subset_of(mk.faults) && unit_readable_misses(
            sem,
            k,
            b,
            ev,
            names,
        ).subset_of(mk.misses)
    } else {
        unit_taint(sem, k, b, ev, names).subset_of(mk.faults)
    }
}

/// `explains` is `explains_named` without a named miss.
pub proof fn lemma_explains_unnamed(w: EvaluationContext, faults: ISet<ValueId>, env: Env)
    ensures
        explains(w, faults, env) <==> explains_named(
            w,
            Marks { faults, misses: ISet::empty() },
            env,
        ),
{
    reveal(explains_named);
    reveal(has_a_number);
    let mk = Marks { faults, misses: ISet::<ValueId>::empty() };
    if explains(w, faults, env) {
        assert forall|id: ValueId| #[trigger] env.contains_key(id) implies node_ok_named(
            w,
            mk,
            env,
            id,
        ) by {
            assert(node_ok(w, faults, env, id));
        }
    }
    if explains_named(w, mk, env) {
        assert forall|id: ValueId| #[trigger] env.contains_key(id) implies node_ok(
            w,
            faults,
            env,
            id,
        ) by {
            assert(node_ok_named(w, mk, env, id));
        }
    }
}

/// **The unit step**: a checked binding plus a contract whose frame is met extends the valuation by
/// exactly the unit's values, keeps it explaining the optimized graph against the unit's marks, and
/// establishes the outputs. With `named`, a readable miss of the unit has its stored number and
/// `mk.misses` names it; without, the values of every item that faulted or missed are `Fault`.
pub proof fn lemma_unit_step_at(named: bool, w: EvaluationContext, x: RanUnit, mk: Marks, env0: Env)
    requires
        event_chain_ok(x.ev),
        binding_ok(w, x.k, x.u.binding, x.ev.args, x.names, entry(x.ev)),
        words_stable(x.k, x.u.binding, x.ev),
        meets_frame(x.k, w.codecs, x.ev),
        all_int_pre(x.k, x.ev),
        explains_named(w, mk, env0),
        inputs_hold(w.codecs, entry(x.ev), x.ev.args, x.names, x.k, x.u.binding, env0),
        fresh(env0, x.k, x.u.binding, x.ev, x.names),
        has_marks(named, sem_of(w), x.k, x.u.binding, x.ev, x.names, mk),
    ensures
        env0.submap_of(extend_at(named, w, x.u, x.k, x.ev, x.names, env0)),
        forall|id: ValueId| #[trigger]
            extend_at(named, w, x.u, x.k, x.ev, x.names, env0).contains_key(id)
                <==> env0.contains_key(id) || defines(x.k, x.u.binding, x.ev, x.names, id),
        explains_named(w, mk, extend_at(named, w, x.u, x.k, x.ev, x.names, env0)),
        outputs_hold(
            w.codecs,
            exit(x.ev),
            x.ev.args,
            x.names,
            x.k,
            x.u.binding,
            extend_at(named, w, x.u, x.k, x.ev, x.names, env0),
        ),
{
    unit_step_proof::unit_step::lemma_unit_step_proof(named, w, x, mk, env0);
}

/// The unit step where no miss is named: a checked binding plus a contract whose frame is met
/// extends the valuation by exactly the unit's values, keeps it explaining the optimized graph
/// against `faults`, which holds the unit's taint (the values of the items that faulted or missed),
/// and establishes the outputs.
pub proof fn lemma_unit_step(
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    faults: ISet<ValueId>,
    env0: Env,
)
    requires
        event_chain_ok(ev),
        binding_ok(w, k, u.binding, ev.args, names, entry(ev)),
        words_stable(k, u.binding, ev),
        meets_frame(k, w.codecs, ev),
        all_int_pre(k, ev),
        explains(w, faults, env0),
        inputs_hold(w.codecs, entry(ev), ev.args, names, k, u.binding, env0),
        fresh(env0, k, u.binding, ev, names),
        unit_taint(sem_of(w), k, u.binding, ev, names).subset_of(faults),
    ensures
        env0.submap_of(extend(w, u, k, ev, names, env0)),
        forall|id: ValueId| #[trigger]
            extend(w, u, k, ev, names, env0).contains_key(id) <==> env0.contains_key(id) || defines(
                k,
                u.binding,
                ev,
                names,
                id,
            ),
        explains(w, faults, extend(w, u, k, ev, names, env0)),
        outputs_hold(
            w.codecs,
            exit(ev),
            ev.args,
            names,
            k,
            u.binding,
            extend(w, u, k, ev, names, env0),
        ),
{
    let mk = Marks { faults, misses: ISet::empty() };
    lemma_explains_unnamed(w, faults, env0);
    lemma_unit_step_at(false, w, RanUnit { u, k, ev, names }, mk, env0);
    lemma_explains_unnamed(w, faults, extend(w, u, k, ev, names, env0));
}

/// **The unit step over values of which nobody says how they came about** (`known`): each new value
/// is locally valid against `faults`, and the outputs hold at exit. The values that were there
/// before stay what they were, and nothing is said of how good they are.
pub proof fn lemma_unit_step_known(
    w: EvaluationContext,
    u: Unit,
    k: KernelContract,
    ev: UnitEvent,
    names: Names,
    faults: ISet<ValueId>,
    env0: Env,
)
    requires
        event_chain_ok(ev),
        binding_ok(w, k, u.binding, ev.args, names, entry(ev)),
        words_stable(k, u.binding, ev),
        meets_frame(k, w.codecs, ev),
        all_int_pre(k, ev),
        known(w, env0),
        inputs_hold(w.codecs, entry(ev), ev.args, names, k, u.binding, env0),
        fresh(env0, k, u.binding, ev, names),
        unit_taint(sem_of(w), k, u.binding, ev, names).subset_of(faults),
    ensures
        env0.submap_of(extend(w, u, k, ev, names, env0)),
        forall|id: ValueId| #[trigger]
            extend(w, u, k, ev, names, env0).contains_key(id) <==> env0.contains_key(id) || defines(
                k,
                u.binding,
                ev,
                names,
                id,
            ),
        forall|id: ValueId| #[trigger]
            defines(k, u.binding, ev, names, id) ==> node_ok(
                w,
                faults,
                extend(w, u, k, ev, names, env0),
                id,
            ),
        outputs_hold(
            w.codecs,
            exit(ev),
            ev.args,
            names,
            k,
            u.binding,
            extend(w, u, k, ev, names, env0),
        ),
{
    let mk = Marks { faults, misses: ISet::empty() };
    unit_step_proof::unit_step::lemma_unit_step_known_proof(
        false,
        w,
        RanUnit { u, k, ev, names },
        mk,
        env0,
    );
}

/// Every padding-step member of every port of a unit is in `env` (a padding value is stored
/// nowhere; the run's valuation names it from the start).
pub open spec fn pad_members_present(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
) -> bool {
    forall|i: int, p: int, j: int|
        #![trigger member_id(m, args, names, b.inputs[p], i, j)]
        0 <= i < item_count(m, args, k) && 0 <= p < k.inputs.len() && 0 <= j < member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) ==> match member_id(m, args, names, b.inputs[p], i, j) {
            Some(id) => is_pad(w.operator_graph, w.step_graph, id.step) ==> env.contains_key(id),
            None => true,
        }
}

/// **Presence**: if the ports store their named values and the padding members are named, every
/// member value of every item is in `env`. A member has a positive length (`cover_ports`), so
/// element 0 is a point: an ordinary point stores the member's element (`stores_at` names it), and
/// a zero point is a padding member.
pub proof fn lemma_members_present(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
)
    requires
        binding_ok(w, k, b, args, names, m),
        forall|p: int|
            0 <= p < k.inputs.len() ==> port_stored(
                cx,
                m,
                args,
                names,
                #[trigger] k.inputs[p],
                b.inputs[p],
                env,
            ),
        pad_members_present(w, k, b, m, args, names, env),
    ensures
        inputs_hold(cx, m, args, names, k, b, env),
{
    unit_step_proof::present::lemma_members_present_proof(w, k, b, cx, m, args, names, env);
}

/// An item whose port members are all present and `Ok` decodes its inputs (`item_inputs` is
/// `Some`): coverage gives a point at every element and the ports' `Stores` fix each element's
/// value. So an item whose inputs do not decode has an input that is a `Fault`
/// (`named::lemma_fault_has_a_cause`).
pub proof fn lemma_item_inputs_some(
    w: EvaluationContext,
    k: KernelContract,
    b: Binding,
    ev: UnitEvent,
    names: Names,
    env: Env,
    i: int,
)
    requires
        binding_ok(w, k, b, ev.args, names, entry(ev)),
        inputs_hold(w.codecs, entry(ev), ev.args, names, k, b, env),
        0 <= i < item_count(entry(ev), ev.args, k),
        forall|p: int, j: int|
            #![trigger member_id(entry(ev), ev.args, names, b.inputs[p], i, j)]
            0 <= p < k.inputs.len() && 0 <= j < member_count(entry(ev), ev.args, k.inputs[p], i)
                ==> match member_id(entry(ev), ev.args, names, b.inputs[p], i, j) {
                Some(x) => env.contains_key(x) && env[x] is Ok,
                None => false,
            },
    ensures
        item_inputs(w.codecs, entry(ev), ev.args, k, i) is Some,
{
    unit_step_proof::unit_step::lemma_item_inputs_some_proof(w, k, b, ev, names, env, i);
}

/// A contract without mirror ports: its binding owes nothing for them.
pub proof fn lemma_no_mirrors(k: KernelContract, b: Binding)
    requires
        forall|p: int| 0 <= p < k.inputs.len() ==> (#[trigger] k.inputs[p]).mirror is None,
    ensures
        forall|ns: IMap<GraphNodeId, GraphNode>, kinds: IMap<OpId, OpKind>| #[trigger]
            mirrors_ok(ns, kinds, k, b),
{
    assert forall|ns: IMap<GraphNodeId, GraphNode>, kinds: IMap<OpId, OpKind>| #[trigger]
        mirrors_ok(ns, kinds, k, b) by {
        assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] mirror_ok(
            ns,
            kinds,
            k,
            b,
            p,
        ) by {
            assert(k.inputs[p].mirror is None);
        }
    }
}

/// Control: **a mirror of a value that may be a `Fault`** needs every body node to rest on the
/// copied port. One that names no leaf's value, in a contract with a node that does not, is
/// refused.
proof fn control_unread_mirror_refused(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
    p: int,
    bi: int,
)
    requires
        0 <= p < k.inputs.len() && 0 <= bi < k.body.len(),
        k.inputs[p].mirror matches Some(q) && !body_reads(k, bi, q),
        !names_leaf(ns, kinds, b.inputs[p]),
    ensures
        !mirrors_ok(ns, kinds, k, b),
{
    assert(!mirror_ok(ns, kinds, k, b, p));
}

/// Control: **a mirror of a choice** needs the same: a drawn token is a whole number as a client's
/// is, but a unit computes it, and it may be a `Fault`.
proof fn control_unread_choice_refused(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
    p: int,
    bi: int,
)
    requires
        0 <= p < k.inputs.len() && 0 <= bi < k.body.len(),
        k.inputs[p].mirror matches Some(q) && !body_reads(k, bi, q),
        kinds[ns[b.inputs[p].node].op] is Discrete,
    ensures
        !mirrors_ok(ns, kinds, k, b),
{
    assert(!mirror_ok(ns, kinds, k, b, p));
}

/// Control: **a mirror that names another weight** than the port it copies is refused, whatever the
/// nodes read.
proof fn control_other_weight_refused(
    ns: IMap<GraphNodeId, GraphNode>,
    kinds: IMap<OpId, OpKind>,
    k: KernelContract,
    b: Binding,
    p: int,
)
    requires
        0 <= p < k.inputs.len(),
        k.inputs[p].mirror matches Some(q) && b.inputs[q as int].node != b.inputs[p].node,
    ensures
        !mirrors_ok(ns, kinds, k, b),
{
    assert(!mirror_ok(ns, kinds, k, b, p));
}

} // verus!
/// The enum whose variants carry data, apart so that the lint exception below covers only the
/// accessors Verus generates for it.
mod taken {
    #![cfg_attr(
        verus_keep_ghost,
        allow(
            missing_docs,
            reason = "Verus adds undocumented accessors for the data of each variant"
        )
    )]
    use vstd::prelude::*;

    verus! {

/// Where one tensor of an operand comes from at one item: a member of a port, or a body value of
/// the same item or of one before it.
pub enum TakenFrom {
    /// Member `.1` of port `.0` at the item.
    Member(nat, int),
    /// The value of body node `.1` at item `.0`.
    Value(int, nat),
}

} // verus!
}
