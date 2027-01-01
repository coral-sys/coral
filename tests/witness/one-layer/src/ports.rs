//! **What is known of a contract's ports**, for every item of a unit that starts right: how long a
//! member is, that no item is without one, and what its numbers are (`see_ports`). And what is
//! known of an operand that goes on from a port with values of the same launch
//! (`find_not_going_on`): it has a member, and its values have the members' length.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use super::facts::*;
use super::formats::*;
use super::last::*;
use super::lengths::*;
use super::met::*;
use super::never_empty::*;
use super::operators::*;
use super::rows::*;
use super::starts::*;
use super::steps::*;
use super::tables::*;
use super::values::*;
use coral_graph_ir::data::RegisteredSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::op::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
use coral_plan_analysis::overlap::*;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_units::unit::UnitLens;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::elem_point::lemma_elem_point;
#[cfg(verus_keep_ghost)]
use coral_plan_units::counts::port_lens_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_port::port_covered;
use coral_plan_units::unit_sound::*;
use coral_plan_units::unit_starts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _;
use super::check::check_plain_read;
#[cfg(verus_keep_ghost)]
use super::check::starts_here;
use super::names::NotKnown;

verus! {

/// **What is said of the ports is so for every item of a unit that starts right.**
#[verifier::opaque]
pub open spec fn seen_right(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    seen: Seq<PortSeen>,
) -> bool {
    forall|h: Here, l: UnitLens, i: int| #[trigger]
        starts_here(k, ps, h, l) && 0 <= i < h.n() && (#[trigger] item_inputs(
            sem.codecs,
            h.m,
            h.args,
            k,
            i,
        )) is Some ==> as_seen(item_inputs(sem.codecs, h.m, h.args, k, i)->0, seen)
}

/// What is known of port `p` alone.
pub(super) open spec fn port_right(
    cx: CodecEnv,
    k: KernelContract,
    ps: Seq<Ivl>,
    p: int,
    x: PortSeen,
) -> bool {
    let q = k.inputs[p];
    &&& q.view.bounds.len() >= 3 && q.view.bounds[2] == lin_c(x.len as int)
    &&& x.one ==> q.members == const_affine(1)
    &&& !x.one && !x.few && !x.any ==> never_empty(k, ps, q)
    &&& x.any ==> !x.one && !x.few
    &&& x.few ==> q.view.bounds[1] == lin_c(1) && x.len >= 1 && !x.one
    &&& x.like < k.inputs.len() ==> k.inputs[x.like as int].members == q.members
        && k.inputs[x.like as int].pin == q.pin
    &&& x.whole || x.natural ==> q.zero.len() == 0 && plain_read(q.view) && exists|w: WordKind|
        {
            &&& #[trigger] reads_as(cx, q.view.codec, CellFormat::Word(w))
            &&& q.view.cells[0].dtype.width == word_width(w) && (x.natural ==> w is U32)
        }
}

/// The constant term `c`.
pub open spec fn const_affine(c: int) -> Affine {
    Affine { linear: lin_c(c), words: Seq::empty() }
}

/// **No operand that goes on is empty**, by its own count.
#[verifier::opaque]
pub closed spec fn others_full(k: KernelContract, ps: Seq<Ivl>) -> bool {
    forall|b: int, a: int|
        0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> (
        #[trigger] k.body[b].args[a] matches Operand::Extended { init, count, .. } ==> never_empty(
            k,
            ps,
            counted_by(k.inputs[init as int], count),
        ))
}

/// So where a unit starts each has one tensor at least.
pub(super) proof fn lemma_others_counted(k: KernelContract, ps: Seq<Ivl>, h: Here, l: UnitLens)
    requires
        starts_here(k, ps, h, l) && others_full(k, ps),
    ensures
        others_counted(k, h.args, h.m),
{
    reveal(others_full);
    reveal(others_defined);
    reveal(others_counted);
    reveal(carry_eval);
    assert forall|i: int, b: int, a: int|
        0 <= i < item_count(h.m, h.args, k) && 0 <= b < k.body.len() && 0 <= a
            < k.body[b].args.len() && goes_on(k.body[b].args[a]) implies (#[trigger] others_count(
        k,
        h.args,
        h.m,
        i,
        k.body[b].args[a],
    ) matches Some(n) && n >= 1) by {
        if let Operand::Extended { init, count, .. } = k.body[b].args[a] {
            let q = counted_by(k.inputs[init as int], count);
            assert(never_empty(k, ps, q));
            assert(others_count(k, h.args, h.m, i, k.body[b].args[a]) matches Some(n) && n >= 0);
            assert(members_defined(h.m, h.args, q, i));
            assert(member_count(h.m, h.args, q, i) >= 1);
        }
    }
}

/// A port's count that is a number is that number for each item.
proof fn lemma_count_one(h: Here, l: UnitLens, p: int, i: int)
    requires
        starts_with(h, l) && 0 <= i < h.n() && 0 <= p < h.k.inputs.len(),
        h.k.inputs[p].members == const_affine(1),
    ensures
        member_count(h.m, h.args, h.k.inputs[p], i) == 1,
{
    let q = h.k.inputs[p];
    lemma_defined(h, l, p, i);
    reveal_with_fuel(sum_words, 1);
    lemma_const_at(h.args, seq![i], 1);
    if let Some(c) = q.pin.get() {
        let x = pinned_at(h.m, h.args, c, i)->0;
        lemma_const_at(h.args, pin_point(i, 0, x), 1);
    }
}

/// Each item's count is defined where the unit starts right.
proof fn lemma_defined(h: Here, l: UnitLens, p: int, i: int)
    requires
        starts_with(h, l) && 0 <= i < h.n() && 0 <= p < h.k.inputs.len(),
    ensures
        members_defined(h.m, h.args, h.k.inputs[p], i),
{
    reveal(starts_with);
    assert(port_covered(h, p, l.ports[p])) by {
        reveal(leaves_covered);
        assert(l.ports[p] >= 1);
    }
    reveal(port_covered);
    reveal(port_lens_ok);
}

/// An element of a port that reads whole numbers is one.
proof fn lemma_word_seen(
    sem: Sem,
    ps: Seq<Ivl>,
    h: Here,
    i: int,
    p: int,
    x: PortSeen,
    at: (int, int),
)
    requires
        0 <= p < h.k.inputs.len() && item_inputs(sem.codecs, h.m, h.args, h.k, i) is Some,
        port_right(sem.codecs, h.k, ps, p, x) && (x.whole || x.natural),
        ({
            let t = item_inputs(sem.codecs, h.m, h.args, h.k, i)->0[p];
            0 <= at.0 < t.len() && 0 <= at.1 < t[at.0].len()
        }),
    ensures
        ({
            let v = item_inputs(sem.codecs, h.m, h.args, h.k, i)->0[p][at.0][at.1];
            v == v.floor() as real && (x.natural ==> v >= 0real)
        }),
{
    let (cx, q, j, e) = (sem.codecs, h.k.inputs[p], at.0, at.1);
    let w = choose|w: WordKind|
        {
            &&& #[trigger] reads_as(cx, q.view.codec, CellFormat::Word(w))
            &&& q.view.cells[0].dtype.width == word_width(w) && (x.natural ==> w is U32)
        };
    assert(port_tensors(cx, h.m, h.args, q, i) is Some);
    assert(member_tensor(cx, h.m, h.args, q, i, j) is Some);
    assert(elem_at(cx, h.m, h.args, q, i, j, e) matches Some(Scalar::Finite(_)));
    let r = elem_point(h.m, h.args, q.view, i, j, e)->0;
    assert(view_scalar(cx, h.m, h.args, q.view, r) matches Some(Scalar::Finite(_)));
    assert(cell_value(h.m, h.args, r, q.view.cells[0]) is Some);
    let b = cell_value(h.m, h.args, r, q.view.cells[0])->0;
    lemma_one_cell(cx, h.m, h.args, q.view, r, b);
    lemma_word_whole(cx, q.view.codec, w, b);
}

/// Such a port has a member there, and one alone where that is said.
proof fn lemma_some_member(
    sem: Sem,
    ps: Seq<Ivl>,
    h: Here,
    l: UnitLens,
    i: int,
    p: int,
    x: PortSeen,
)
    requires
        starts_here(h.k, ps, h, l) && 0 <= i < h.n() && 0 <= p < h.k.inputs.len(),
        port_right(sem.codecs, h.k, ps, p, x),
    ensures
        !x.few && !x.any ==> member_count(h.m, h.args, h.k.inputs[p], i) >= 1,
        x.one ==> member_count(h.m, h.args, h.k.inputs[p], i) == 1,
{
    lemma_defined(h, l, p, i);
    if x.one {
        lemma_count_one(h, l, p, i);
    } else if !x.few && !x.any {
        assert(member_count(h.m, h.args, h.k.inputs[p], i) >= 1);
    }
}

/// A member of a port has the port's length.
proof fn lemma_member_seen(sem: Sem, ps: Seq<Ivl>, h: Here, i: int, p: int, x: PortSeen, j: int)
    requires
        0 <= p < h.k.inputs.len() && item_inputs(sem.codecs, h.m, h.args, h.k, i) is Some,
        port_right(sem.codecs, h.k, ps, p, x),
        0 <= j < item_inputs(sem.codecs, h.m, h.args, h.k, i)->0[p].len(),
    ensures
        item_inputs(sem.codecs, h.m, h.args, h.k, i)->0[p][j].len() == x.len,
{
    let (cx, q) = (sem.codecs, h.k.inputs[p]);
    assert(port_tensors(cx, h.m, h.args, q, i) is Some);
    assert(member_tensor(cx, h.m, h.args, q, i, j) is Some);
    lemma_const_at(h.args, seq![i, j], x.len as int);
}

/// A port whose view has room for one member has no second one: nothing would be read there.
proof fn lemma_no_second(cx: CodecEnv, h: Here, i: int, p: int, x: PortSeen)
    requires
        0 <= p < h.k.inputs.len() && item_inputs(cx, h.m, h.args, h.k, i) is Some,
        h.k.inputs[p].view.bounds.len() >= 3 && h.k.inputs[p].view.bounds[1] == lin_c(1),
        h.k.inputs[p].view.bounds[2] == lin_c(x.len as int) && x.len >= 1,
    ensures
        item_inputs(cx, h.m, h.args, h.k, i)->0[p].len() <= 1,
{
    let q = h.k.inputs[p];
    if item_inputs(cx, h.m, h.args, h.k, i)->0[p].len() > 1 {
        assert(port_tensors(cx, h.m, h.args, q, i) is Some);
        assert(member_tensor(cx, h.m, h.args, q, i, 1) is Some);
        lemma_const_at(h.args, seq![i, 1int], x.len as int);
        assert(elem_at(cx, h.m, h.args, q, i, 1, 0) matches Some(Scalar::Finite(_)));
        lemma_elem_point(h.m, h.args, q.view, i, 1, 0);
        let r = elem_point(h.m, h.args, q.view, i, 1, 0)->0;
        assert(point_ok(h.m, h.args, q.view, r) && r[1] == 1);
        lemma_const_at(h.args, r.take(1), 1);
        lemma_const_at(h.args, r, 1);
        assert(false);
    }
}

/// What an item's tensors at one port are.
proof fn lemma_port_seen(sem: Sem, ps: Seq<Ivl>, h: Here, l: UnitLens, i: int, p: int, x: PortSeen)
    requires
        starts_with(h, l) && 0 <= i < h.n() && 0 <= p < h.k.inputs.len(),
        !x.few && !x.any ==> member_count(h.m, h.args, h.k.inputs[p], i) >= 1,
        x.one ==> member_count(h.m, h.args, h.k.inputs[p], i) == 1,
        item_inputs(sem.codecs, h.m, h.args, h.k, i) is Some,
        port_right(sem.codecs, h.k, ps, p, x),
    ensures
        ({
            let t = item_inputs(sem.codecs, h.m, h.args, h.k, i)->0[p];
            &&& members_right(x, t.len()) && t.len() == member_count(h.m, h.args, h.k.inputs[p], i)
            &&& forall|j: int| 0 <= j < t.len() ==> (#[trigger] t[j]).len() == x.len
            &&& x.whole ==> forall|j: int, e: int|
                0 <= j < t.len() && 0 <= e < t[j].len() ==> #[trigger] t[j][e]
                    == t[j][e].floor() as real
            &&& x.natural ==> forall|j: int, e: int|
                0 <= j < t.len() && 0 <= e < t[j].len() ==> #[trigger] t[j][e] >= 0real
        }),
{
    let (cx, q) = (sem.codecs, h.k.inputs[p]);
    let t = item_inputs(cx, h.m, h.args, h.k, i)->0[p];
    lemma_input_lens(cx, h, l, i);
    assert(port_tensors(cx, h.m, h.args, q, i) is Some);
    assert forall|j: int| 0 <= j < t.len() implies (#[trigger] t[j]).len() == x.len by {
        lemma_member_seen(sem, ps, h, i, p, x, j);
    }
    if x.few && t.len() > 1 {
        lemma_no_second(cx, h, i, p, x);
    }
    if x.whole || x.natural {
        assert forall|j: int, e: int|
            0 <= j < t.len() && 0 <= e < t[j].len() implies #[trigger] t[j][e]
            == t[j][e].floor() as real && (x.natural ==> t[j][e] >= 0real) by {
            lemma_word_seen(sem, ps, h, i, p, x, (j, e));
        }
    }
}

/// What is known of each port gives what an operator is asked with.
pub(super) proof fn lemma_ports_seen(sem: Sem, k: KernelContract, ps: Seq<Ivl>, seen: Seq<PortSeen>)
    requires
        seen.len() == k.inputs.len(),
        forall|p: int| 0 <= p < seen.len() ==> #[trigger] port_right(sem.codecs, k, ps, p, seen[p]),
    ensures
        seen_right(sem, k, ps, seen),
{
    assert forall|h: Here, l: UnitLens, i: int| #[trigger]
        starts_here(k, ps, h, l) && 0 <= i < h.n() && (#[trigger] item_inputs(
            sem.codecs,
            h.m,
            h.args,
            k,
            i,
        )) is Some implies as_seen(item_inputs(sem.codecs, h.m, h.args, k, i)->0, seen) by {
        let ins = item_inputs(sem.codecs, h.m, h.args, k, i)->0;
        assert forall|p: int| 0 <= p < seen.len() implies {
            let x = #[trigger] ins[p];
            &&& members_right(seen[p], x.len())
            &&& seen[p].like < seen.len() ==> x.len() == ins[seen[p].like as int].len()
            &&& forall|j: int| 0 <= j < x.len() ==> (#[trigger] x[j]).len() == seen[p].len
            &&& seen[p].whole ==> forall|j: int, e: int|
                0 <= j < x.len() && 0 <= e < x[j].len() ==> #[trigger] x[j][e]
                    == x[j][e].floor() as real
            &&& seen[p].natural ==> forall|j: int, e: int|
                0 <= j < x.len() && 0 <= e < x[j].len() ==> #[trigger] x[j][e] >= 0real
        } by {
            assert(port_right(sem.codecs, k, ps, p, seen[p]));
            lemma_some_member(sem, ps, h, l, i, p, seen[p]);
            lemma_port_seen(sem, ps, h, l, i, p, seen[p]);
            if seen[p].like < seen.len() {
                let r = seen[p].like as int;
                assert(port_right(sem.codecs, k, ps, r, seen[r]));
                lemma_some_member(sem, ps, h, l, i, r, seen[r]);
                lemma_port_seen(sem, ps, h, l, i, r, seen[r]);
            }
        }
    }
    reveal(seen_right);
}

/// `a` is the constant `c`.
pub fn check_const(a: &AffineData, c: u64) -> (r: bool)
    ensures
        r ==> a.den() == const_affine(c as int),
{
    let r = a.words.is_empty() && check_is_constant_linear(&a.linear, c as i128);
    assert(r ==> a.den().words =~= Seq::empty());
    r
}

/// The earlier port with the same count, or the port itself.
fn like_port(k: &ContractData, p: usize) -> (x: usize)
    requires
        p < k.inputs@.len(),
    ensures
        x <= p,
        k.den().inputs[x as int].members == k.den().inputs[p as int].members
            && k.den().inputs[x as int].pin == k.den().inputs[p as int].pin,
{
    proof {
        reveal(ContractData::den);
    }
    let q = &k.inputs[p];
    let mut x: usize = 0;
    while x < p
        invariant
            x <= p < k.inputs@.len() && *q == k.inputs@[p as int],
        decreases p - x,
    {
        let y = &k.inputs[x];
        let same_pin = match (&y.pin, &q.pin) {
            (None, None) => true,
            (Some(a), Some(b)) => affines_eq(&a.guards, &b.guards) && linear_eq(&a.count, &b.count),
            _ => false,
        };
        if same_pin && affine_eq(&y.members, &q.members) {
            proof {
                reveal(ContractData::den);
                assert(k.den().inputs[x as int] == y.den() && k.den().inputs[p as int] == q.den());
            }
            return x;
        }
        x += 1;
    }
    p
}

/// What is known of port `p`, where `seen` is what is known of those before it; `None` where its
/// form is not known. A port with the count of an earlier one is asked nothing of it again: a
/// program of many layers has the same count at two ports of each.
fn see_port<C: HoldsFloats<J>, J>(
    k: &ContractData,
    params: &Vec<Ivl>,
    codecs: &Vec<RegisteredSpec>,
    seen: &Vec<PortSeen>,
) -> (x: Option<PortSeen>)
    requires
        k.events@.len() >= 1 && seen@.len() < k.inputs@.len(),
        forall|p: int|
            0 <= p < seen@.len() ==> #[trigger] port_right(
                codecs_of::<C>(codecs@),
                k.den(),
                params@,
                p,
                seen@[p],
            ),
        ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        x matches Some(x) ==> port_right(
            codecs_of::<C>(codecs@),
            k.den(),
            params@,
            seen@.len() as int,
            x,
        ),
{
    let p = seen.len();
    let q = &k.inputs[p];
    let v = &q.view;
    if v.bounds.len() < 3 || v.bounds[2].constant < 0 || !check_is_constant_linear(
        &v.bounds[2],
        v.bounds[2].constant as i128,
    ) {
        return None;
    }
    let len = v.bounds[2].constant as u64;
    let one = check_const(&q.members, 1);
    let like = like_port(k, p);
    let empty = if one {
        false
    } else if like < p && !seen[like].one {
        let empty = seen[like].few || seen[like].any;
        proof {
            let kd = k.den();
            assert(port_right(
                codecs_of::<C>(codecs@),
                kd,
                params@,
                like as int,
                seen@[like as int],
            ));
            if !empty {
                lemma_never_empty_same(kd, params@, kd.inputs[like as int], kd.inputs[p as int]);
            }
        }
        empty
    } else {
        !check_never_empty(k, params, p, &q.members)
    };
    let few = empty && len >= 1 && check_is_constant_linear(&v.bounds[1], 1);
    let any = empty && !few;
    let (mut whole, mut natural) = (false, false);
    let ghost cx = codecs_of::<C>(codecs@);
    if q.zero.is_empty() && check_plain_read(v) {
        if let Some(FormatTag::Word(w)) = format_of::<C, J>(codecs, v.codec) {
            if v.cells[0].width == width_of(w) {
                whole = true;
                natural = matches!(w, WordKindData::U32);
                proof {
                    reveal(ContractData::den);
                    reveal(ViewData::den);
                    let r = k.den().inputs[p as int];
                    assert(r == q.den() && r.zero =~= Seq::empty());
                    assert(r.view.codec == CodecId(v.codec as nat));
                    assert(r.view.cells[0].dtype.width == word_width(w.den()));
                    assert(reads_as(cx, r.view.codec, CellFormat::Word(w.den())));
                }
            }
        }
    }
    let x = PortSeen { len, one, few, any, like, whole, natural };
    proof {
        reveal(ContractData::den);
        reveal(ViewData::den);
        assert(k.den().inputs[p as int] == q.den());
        let r = q.den();
        assert(r.view.bounds[2] == v.bounds@[2].den() && r.view.bounds.len() == v.bounds@.len());
        assert(r.view.bounds[1] == v.bounds@[1].den());
        assert(counted_by(r, r.members) == r);
        assert(k.den().inputs.len() == k.inputs@.len());
    }
    Some(x)
}

/// What is known of every port, in their order; else the first one whose form is not known.
pub(super) fn see_ports<C: HoldsFloats<J>, J>(
    k: &ContractData,
    params: &Vec<Ivl>,
    codecs: &Vec<RegisteredSpec>,
) -> (r: Result<Vec<PortSeen>, NotKnown>)
    requires
        k.events@.len() >= 1 && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r matches Ok(seen) ==> seen@.len() == k.inputs@.len() && forall|p: int|
            0 <= p < seen@.len() ==> #[trigger] port_right(
                codecs_of::<C>(codecs@),
                k.den(),
                params@,
                p,
                seen@[p],
            ),
{
    let mut seen: Vec<PortSeen> = Vec::new();
    while seen.len() < k.inputs.len()
        invariant
            seen@.len() <= k.inputs@.len() && k.events@.len() >= 1,
            ids_distinct::<C>() && C::len() <= usize::MAX,
            forall|p: int|
                0 <= p < seen@.len() ==> #[trigger] port_right(
                    codecs_of::<C>(codecs@),
                    k.den(),
                    params@,
                    p,
                    seen@[p],
                ),
        decreases k.inputs@.len() - seen@.len(),
    {
        let Some(x) = see_port::<C, J>(k, params, codecs, &seen) else {
            return Err(NotKnown::Port(seen.len()));
        };
        let ghost old = seen@;
        seen.push(x);
        proof {
            assert forall|p: int| 0 <= p < seen@.len() implies #[trigger] port_right(
                codecs_of::<C>(codecs@),
                k.den(),
                params@,
                p,
                seen@[p],
            ) by {
                if p < old.len() {
                    assert(port_right(codecs_of::<C>(codecs@), k.den(), params@, p, old[p]));
                }
            }
        }
    }
    Ok(seen)
}

/// How many bytes a word has.
pub fn width_of(w: WordKindData) -> (n: u64)
    ensures
        n == word_width(w.den()),
{
    match w {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

// ---------------------------------------------------------------- Operands that go on
/// The operands of the first `n` operators that go on do so from a port of theirs with values of
/// its members' length after them.
pub(super) open spec fn on_with_lens(
    k: KernelContract,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    n: int,
) -> bool {
    forall|b: int, a: int|
        0 <= b < n && 0 <= a < k.body[b].args.len() ==> (
        #[trigger] k.body[b].args[a] matches Operand::Extended { init, body, .. } ==> init
            < seen.len() && body < xs.len() && seen[init as int].len == xs[body as int].len)
}

/// Ports with as many members have one pin.
pub(super) open spec fn pins_alike(k: KernelContract, seen: Seq<PortSeen>) -> bool {
    forall|p: int|
        0 <= p < seen.len() && (#[trigger] seen[p]).like < seen.len()
            ==> k.inputs[seen[p].like as int].pin == k.inputs[p].pin
}

/// Whether one of the operands `shown`, of which it is known that they are never empty, goes on
/// from a port with the pin of port `p` and by the count `n`.
fn is_shown(
    Ghost(k): Ghost<KernelContract>,
    Ghost(ps): Ghost<Seq<Ivl>>,
    seen: &Vec<PortSeen>,
    shown: &Vec<(usize, &AffineData)>,
    p: usize,
    n: &AffineData,
) -> (r: bool)
    requires
        seen@.len() == k.inputs.len() && p < seen@.len() && pins_alike(k, seen@),
        forall|x: int|
            0 <= x < shown@.len() ==> (#[trigger] shown@[x]).0 < seen@.len() && never_empty(
                k,
                ps,
                counted_by(k.inputs[shown@[x].0 as int], shown@[x].1.den()),
            ),
    ensures
        r ==> never_empty(k, ps, counted_by(k.inputs[p as int], n.den())),
{
    if seen[p].like >= seen.len() {
        return false;
    }
    let mut x: usize = 0;
    while x < shown.len()
        invariant
            x <= shown@.len() && p < seen@.len() && seen@[p as int].like < seen@.len(),
            seen@.len() == k.inputs.len() && pins_alike(k, seen@),
            forall|x: int|
                0 <= x < shown@.len() ==> (#[trigger] shown@[x]).0 < seen@.len() && never_empty(
                    k,
                    ps,
                    counted_by(k.inputs[shown@[x].0 as int], shown@[x].1.den()),
                ),
        decreases shown@.len() - x,
    {
        let (q, m) = shown[x];
        assert(shown@[x as int].0 < seen@.len());
        if seen[q].like == seen[p].like && affine_eq(m, n) {
            proof {
                let r = seen@[p as int].like as int;
                assert(k.inputs[seen@[q as int].like as int].pin == k.inputs[q as int].pin);
                assert(k.inputs[r].pin == k.inputs[p as int].pin);
                lemma_never_empty_same(
                    k,
                    ps,
                    counted_by(k.inputs[q as int], m.den()),
                    counted_by(k.inputs[p as int], n.den()),
                );
            }
            return true;
        }
        x += 1;
    }
    false
}

/// With what is known of the pins that is all that is asked of them.
pub(super) proof fn lemma_others_fit(k: KernelContract, seen: Seq<PortSeen>, xs: Seq<OpSeen>)
    requires
        on_with_lens(k, seen, xs, k.body.len() as int) && pins_alike(k, seen),
    ensures
        others_fit(k, seen, xs),
{
    reveal(others_fit);
}

/// The first operator with an operand that goes on in a way that the crate does not know: with
/// values of another length, or perhaps with no tensor at all. `None`: there is none.
pub(super) fn find_not_going_on(
    k: &ContractData,
    params: &Vec<Ivl>,
    seen: &Vec<PortSeen>,
    xs: &Vec<OpSeen>,
) -> (r: Option<usize>)
    requires
        k.events@.len() >= 1 && seen@.len() == k.inputs@.len(),
        pins_alike(k.den(), seen@),
    ensures
        r is None ==> on_with_lens(k.den(), seen@, xs@, k.body@.len() as int) && others_full(
            k.den(),
            params@,
        ),
{
    let ghost kd = k.den();
    proof {
        reveal(ContractData::den);
    }
    // Each count is asked of once: the layers of a program have one.
    let mut shown: Vec<(usize, &AffineData)> = Vec::new();
    let mut b: usize = 0;
    while b < k.body.len()
        invariant
            b <= k.body@.len() && kd == k.den() && k.events@.len() >= 1,
            seen@.len() == k.inputs@.len() && kd.inputs.len() == k.inputs@.len(),
            pins_alike(kd, seen@),
            forall|x: int|
                0 <= x < shown@.len() ==> (#[trigger] shown@[x]).0 < seen@.len() && never_empty(
                    kd,
                    params@,
                    counted_by(kd.inputs[shown@[x].0 as int], shown@[x].1.den()),
                ),
            on_with_lens(kd, seen@, xs@, b as int),
            forall|y: int, x: int|
                0 <= y < b && 0 <= x < kd.body[y].args.len() ==> (
                #[trigger] kd.body[y].args[x] matches Operand::Extended { init, count, .. }
                    ==> never_empty(kd, params@, counted_by(kd.inputs[init as int], count))),
        decreases k.body@.len() - b,
    {
        let args = &k.body[b].args;
        proof {
            reveal(ContractData::den);
            assert(kd.body[b as int] == k.body@[b as int].den());
        }
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len() && kd == k.den() && k.events@.len() >= 1,
                seen@.len() == k.inputs@.len() && kd.inputs.len() == k.inputs@.len(),
                pins_alike(kd, seen@),
                forall|x: int|
                    0 <= x < shown@.len() ==> (#[trigger] shown@[x]).0 < seen@.len() && never_empty(
                        kd,
                        params@,
                        counted_by(kd.inputs[shown@[x].0 as int], shown@[x].1.den()),
                    ),
                kd.body[b as int].args.len() == args@.len(),
                forall|x: int|
                    0 <= x < args@.len() ==> #[trigger] kd.body[b as int].args[x] == args@[x].den(),
                forall|x: int|
                    0 <= x < a ==> (#[trigger] kd.body[b as int].args[x] matches Operand::Extended {
                        init,
                        body,
                        count,
                        ..
                    } ==> init < seen@.len() && body < xs@.len() && seen@[init as int].len
                        == xs@[body as int].len && never_empty(
                        kd,
                        params@,
                        counted_by(kd.inputs[init as int], count),
                    )),
            decreases args@.len() - a,
        {
            if let OperandData::Extended { init, body, count, .. } = &args[a] {
                if *init >= seen.len() as u64 || *body >= xs.len() as u64 {
                    return Some(b);
                }
                let p = *init as usize;
                if seen[p].len != xs[*body as usize].len {
                    return Some(b);
                }
                if !is_shown(Ghost(kd), Ghost(params@), seen, &shown, p, count) {
                    if !check_never_empty(k, params, p, count) {
                        return Some(b);
                    }
                    shown.push((p, count));
                }
            }
            a += 1;
        }
        b += 1;
    }
    proof {
        assert(kd.body.len() == k.body@.len());
        reveal(others_full);
    }
    None
}

} // verus!
