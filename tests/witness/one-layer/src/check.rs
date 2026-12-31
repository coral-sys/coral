//! **Whether a contract can be met from wherever its unit starts, asked of the plan's data**
//! (`check_contract`). A yes is a proof (`can_be_met`): at every argument in the plan's frame and
//! from every memory in which the facts of the contract hold there are right values, and so a
//! result that somebody can write down (`met::lemma_written_down`).
//!
//! A no says only that this crate does not know the contract's form.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#[cfg(verus_keep_ghost)]
use super::bytes::plain;
use super::facts::*;
use super::formats::*;
use super::last::*;
use super::lengths::*;
use super::met::*;
pub use super::names::NotKnown;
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
use coral_graph_ir::plugin::law::operator_semantics_of;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::codecs_of;
use coral_plan_analysis::copies::copy_affines;
use coral_plan_analysis::overlap::*;
use coral_plan_analysis::table_words::copy_linear;
use coral_plan_analysis::ranges::*;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::terms::*;
use coral_plan_units::unit::UnitLens;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::{
    kernel_contract::prefixes::{lemma_linear_prefix, prefix_of},
    memory::lemma_pinned_at,
};
#[cfg(verus_keep_ghost)]
use coral_plan_units::counts::port_lens_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_units::unit_port::port_covered;
use coral_plan_units::unit_sound::*;
use coral_plan_units::unit_starts::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::OpId;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// Unit `h` of contract `k` starts right, at arguments in the ranges `ps`, where the facts that it
/// asks hold and its outputs lie where its event may write. A server's start shows the last of
/// every contract that a plan uses (`outputs_in_writes`).
pub open spec fn starts_here(k: KernelContract, ps: Seq<Ivl>, h: Here, l: UnitLens) -> bool {
    &&& starts_with(h, l) && h.k == k && params_in(h.args, ps) && rows_placed(k, h.args)
    &&& ints_hold(k.events[0].int_pre, h.m, h.args) && (k.events.len() == 1 && all_rows(k) is None
        ==> outputs_written(k, h.args, h.m))
}

/// **From wherever its unit starts, the contract has right values, from which the integer facts
/// follow that it promises.** And of several events the last may write all outputs: then the ones
/// before it can do nothing.
#[verifier::opaque]
pub open spec fn can_be_met(sem: Sem, k: KernelContract, ps: Seq<Ivl>) -> bool {
    &&& formed(k) && (k.events.len() > 1 ==> last_writes(k, ps)) && rows_reach(k, ps)
    &&& forall|h: Here, l: UnitLens| #[trigger]
        starts_here(k, ps, h, l) ==> exists|vals: IMap<(int, int), Tensor>| #[trigger]
            values_good(sem, k, h.args, h.m, vals)
}

// ---------------------------------------------------------------- The form
/// Each element is read from one cell, whole.
pub fn check_plain_read(v: &ViewData) -> (r: bool)
    ensures
        r ==> plain_read(v.den()) && v.cells@.len() == 1,
{
    proof {
        reveal(ViewData::den);
    }
    v.cells.len() == 1 && check_is_constant_linear(&v.lane, 0)
}

/// `plain`.
fn check_plain(v: &ViewData) -> (r: bool)
    ensures
        r ==> plain(v.den()) && v.cells@.len() == 1,
{
    proof {
        reveal(ViewData::den);
    }
    check_plain_read(v) && cells_eq(&v.write_units, &v.cells)
}

/// `plain_operand`, of a port or a body value before `b`.
fn check_operand(k: &ContractData, o: &OperandData, b: usize) -> (r: bool)
    ensures
        r ==> plain_operand(k.den(), o.den(), b as int),
{
    proof {
        reveal(ContractData::den);
    }
    match o {
        OperandData::Input(p) => *p < k.inputs.len() as u64,
        OperandData::Body(c) => *c < b as u64,
        OperandData::Carry { .. } => false,
    }
}

/// `copied_from`.
pub fn check_copied(q: &PortData, v: &ViewData) -> (r: bool)
    requires
        v.cells@.len() == 1,
    ensures
        r ==> copied_from(q.den(), v.den()),
{
    proof {
        reveal(ViewData::den);
    }
    q.zero.is_empty() && check_plain_read(&q.view) && q.view.codec == v.codec
        && q.view.cells[0].width == v.cells[0].width
}

/// One output has the form.
spec fn output_formed(k: KernelContract, x: Output) -> bool {
    &&& plain(x.view) && plain_operand(k, x.source, k.body.len() as int)
    &&& x.source matches Operand::Input(p) ==> k.body.len() == 0 && copied_from(
        k.inputs[p as int],
        x.view,
    )
}

/// `output_formed`.
fn check_output(k: &ContractData, x: &OutputData) -> (r: bool)
    ensures
        r ==> output_formed(k.den(), x.den()),
{
    if !check_plain(&x.view) || !check_operand(k, &x.source, k.body.len()) {
        return false;
    }
    proof {
        reveal(ContractData::den);
    }
    match &x.source {
        OperandData::Input(p) => {
            let n = k.inputs.len();
            if !k.body.is_empty() || *p >= n as u64 {
                return false;
            }
            let i = *p as usize;
            assert(k.den().inputs[i as int] == k.inputs@[i as int].den());
            check_copied(&k.inputs[i], &x.view)
        },
        _ => true,
    }
}

/// The form, from its parts.
proof fn lemma_formed(k: KernelContract)
    requires
        k.events.len() >= 1 && rows_formed(k),
        forall|j: int| 0 <= j < k.events.len() - 1 ==> (#[trigger] k.events[j]).int_post.len() == 0,
        forall|o: int| 0 <= o < k.outputs.len() ==> output_formed(k, #[trigger] k.outputs[o]),
        forall|b: int, a: int|
            0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() ==> plain_operand(
                k,
                #[trigger] k.body[b].args[a],
                b,
            ),
    ensures
        formed(k),
{
    reveal(formed);
    assert forall|o: int| 0 <= o < k.outputs.len() implies {
        let x = #[trigger] k.outputs[o];
        &&& plain(x.view)
        &&& plain_operand(k, x.source, k.body.len() as int)
        &&& x.source matches Operand::Input(p) ==> k.body.len() == 0 && copied_from(
            k.inputs[p as int],
            x.view,
        )
    } by {
        assert(output_formed(k, k.outputs[o]));
    }
}

/// `formed`.
fn check_formed(k: &ContractData, params: &Vec<Ivl>) -> (r: bool)
    ensures
        r ==> formed(k.den()) && rows_reach(k.den(), params@) && k.events@.len() >= 1,
{
    if k.events.is_empty() || !check_all_rows(k, params) {
        return false;
    }
    let mut j: usize = 0;
    while j < k.events.len() - 1
        invariant
            j < k.events@.len(),
            forall|x: int| 0 <= x < j ==> (#[trigger] k.events@[x]).int_post@.len() == 0,
        decreases k.events@.len() - j,
    {
        if !k.events[j].int_post.is_empty() {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(ContractData::den);
    }
    let ghost kd = k.den();
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && kd == k.den(),
            kd.body.len() == k.body@.len() && kd.inputs.len() == k.inputs@.len(),
            kd.outputs.len() == k.outputs@.len(),
            forall|x: int| 0 <= x < o ==> output_formed(kd, #[trigger] kd.outputs[x]),
        decreases k.outputs@.len() - o,
    {
        if !check_output(k, &k.outputs[o]) {
            return false;
        }
        proof {
            reveal(ContractData::den);
            assert(kd.outputs[o as int] == k.outputs@[o as int].den());
        }
        o += 1;
    }
    let mut b: usize = 0;
    while b < k.body.len()
        invariant
            b <= k.body@.len() && kd == k.den(),
            forall|y: int, x: int|
                0 <= y < b && 0 <= x < k.body@[y].args@.len() ==> plain_operand(
                    kd,
                    (#[trigger] k.body@[y].args@[x]).den(),
                    y,
                ),
        decreases k.body@.len() - b,
    {
        let args = &k.body[b].args;
        let mut a: usize = 0;
        while a < args.len()
            invariant
                a <= args@.len() && kd == k.den(),
                forall|x: int|
                    0 <= x < a ==> plain_operand(kd, (#[trigger] args@[x]).den(), b as int),
            decreases args@.len() - a,
        {
            if !check_operand(k, &args[a], b) {
                return false;
            }
            a += 1;
        }
        b += 1;
    }
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        assert forall|x: int| 0 <= x < kd.events.len() - 1 implies (
        #[trigger] kd.events[x]).int_post.len() == 0 by {
            assert(kd.events[x] == k.events@[x].den());
        }
        assert forall|b: int, a: int|
            0 <= b < kd.body.len() && 0 <= a < kd.body[b].args.len() implies plain_operand(
            kd,
            #[trigger] kd.body[b].args[a],
            b,
        ) by {
            assert(kd.body[b] == k.body@[b].den());
            assert(kd.body[b].args[a] == k.body@[b].args@[a].den());
        }
        lemma_formed(kd);
    }
    true
}

// ---------------------------------------------------------------- The ports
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
spec fn port_right(cx: CodecEnv, k: KernelContract, ps: Seq<Ivl>, p: int, x: PortSeen) -> bool {
    let q = k.inputs[p];
    &&& q.view.bounds.len() >= 3 && q.view.bounds[2] == lin_c(x.len as int)
    &&& x.one ==> q.members == const_affine(1)
    &&& !x.one ==> never_empty(k, ps, p)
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

/// Where the facts of the contract hold, no item has 0 members at port `p`.
spec fn never_empty(k: KernelContract, ps: Seq<Ivl>, p: int) -> bool {
    forall|m: Mem, args: Args, i: int|
        params_in(args, ps) && ints_hold(k.events[0].int_pre, m, args) && 0 <= i < item_count(
            m,
            args,
            k,
        ) && #[trigger] members_defined(m, args, k.inputs[p], i) ==> member_count(
            m,
            args,
            k.inputs[p],
            i,
        ) >= 1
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
        member_count(h.m, h.args, h.k.inputs[p], i) >= 1,
        x.one ==> member_count(h.m, h.args, h.k.inputs[p], i) == 1,
{
    lemma_defined(h, l, p, i);
    if x.one {
        lemma_count_one(h, l, p, i);
    } else {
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

/// What an item's tensors at one port are.
proof fn lemma_port_seen(sem: Sem, ps: Seq<Ivl>, h: Here, l: UnitLens, i: int, p: int, x: PortSeen)
    requires
        starts_with(h, l) && 0 <= i < h.n() && 0 <= p < h.k.inputs.len(),
        member_count(h.m, h.args, h.k.inputs[p], i) >= 1,
        x.one ==> member_count(h.m, h.args, h.k.inputs[p], i) == 1,
        item_inputs(sem.codecs, h.m, h.args, h.k, i) is Some,
        port_right(sem.codecs, h.k, ps, p, x),
    ensures
        ({
            let t = item_inputs(sem.codecs, h.m, h.args, h.k, i)->0[p];
            &&& t.len() >= 1 && t.len() == member_count(h.m, h.args, h.k.inputs[p], i)
            &&& x.one ==> t.len() == 1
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
    if x.whole || x.natural {
        assert forall|j: int, e: int|
            0 <= j < t.len() && 0 <= e < t[j].len() implies #[trigger] t[j][e]
            == t[j][e].floor() as real && (x.natural ==> t[j][e] >= 0real) by {
            lemma_word_seen(sem, ps, h, i, p, x, (j, e));
        }
    }
}

/// What is known of each port gives what an operator is asked with.
proof fn lemma_ports_seen(sem: Sem, k: KernelContract, ps: Seq<Ivl>, seen: Seq<PortSeen>)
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
            &&& x.len() >= 1 && (seen[p].one ==> x.len() == 1)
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

/// The constant term.
fn const_data(c: i64) -> (a: AffineData)
    ensures
        a.den() == const_affine(c as int) && a.words@.len() == 0,
{
    let a = AffineData {
        linear: LinearData { constant: c, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    };
    assert(a.den().linear.terms =~= Seq::empty());
    assert(a.den().linear.stride_terms =~= Seq::empty());
    assert(a.den().words =~= Seq::empty());
    a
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

/// The points at which the count of an item is read: the item, and with a pin the coordinate that
/// it fixes.
fn count_points(k: &ContractData, q: &PortData) -> (b: (Vec<LinearData>, Vec<AffineData>))
    ensures
        q.pin is None ==> linears_den(b.0@) == seq![k.items.linear.den()] && affines_den(b.1@)
            == Seq::<Affine>::empty(),
        q.pin matches Some(c) ==> linears_den(b.0@) == seq![
            k.items.linear.den(),
            lin_c(1),
            lin_c(1),
            c.count.den(),
        ] && affines_den(b.1@) == affines_den(c.guards@),
{
    let mut bounds: Vec<LinearData> = Vec::new();
    bounds.push(copy_linear(&k.items.linear));
    let Some(c) = &q.pin else {
        let none: Vec<AffineData> = Vec::new();
        assert(linears_den(bounds@) =~= seq![k.items.linear.den()]);
        assert(affines_den(none@) =~= Seq::<Affine>::empty());
        return (bounds, none);
    };
    bounds.push(const_data(1).linear);
    bounds.push(const_data(1).linear);
    bounds.push(copy_linear(&c.count));
    let guards = copy_affines(&c.guards);
    assert(linears_den(bounds@) =~= seq![k.items.linear.den(), lin_c(1), lin_c(1), c.count.den()]);
    (bounds, guards)
}

/// The count of port `q`, as places: one at each point at which an item's count is read.
spec fn count_access(k: KernelContract, q: Port) -> Access {
    let (bounds, guards) = match q.pin.get() {
        None => (seq![k.items.linear], Seq::<Affine>::empty()),
        Some(c) => (seq![k.items.linear, lin_c(1), lin_c(1), c.count], c.guards),
    };
    Access { bounds, guards, at: q.members, factor: 1, by: 0, width: 1 }
}

/// The place 0, once.
spec fn zero_access() -> Access {
    Access {
        bounds: Seq::empty(),
        guards: Seq::empty(),
        at: const_affine(0),
        factor: 1,
        by: 0,
        width: 1,
    }
}

/// The point at which the count of item `i` is read is one of `count_access`, without a pin.
proof fn lemma_count_plain(m: Mem, args: Args, k: KernelContract, q: Port, i: int)
    requires
        k.items.words.len() == 0 && 0 <= i < item_count(m, args, k) && q.pin.get() is None,
    ensures
        counts(m, args, count_access(k, q), seq![i]),
{
    let (none, pt, a): (Point, Point, Access) = (Seq::empty(), seq![i], count_access(k, q));
    reveal_with_fuel(sum_words, 1);
    assert(prefix_of(none, pt));
    lemma_linear_prefix(args, none, pt, k.items.linear);
    assert(in_box(args, pt, a.bounds.len(), a.bounds));
}

/// The same with a pin: the point has the coordinate that the pin fixes.
proof fn lemma_count_pinned(m: Mem, args: Args, k: KernelContract, q: Port, i: int)
    requires
        k.items.words.len() == 0 && 0 <= i < item_count(m, args, k),
        q.pin.get() is Some && pinned_at(m, args, q.pin.get()->0, i) is Some,
    ensures
        counts(
            m,
            args,
            count_access(k, q),
            pin_point(i, 0, pinned_at(m, args, q.pin.get()->0, i)->0),
        ),
{
    let u = q.pin.get()->0;
    let x = pinned_at(m, args, u, i)->0;
    let (none, pt, a): (Point, Point, Access) = (
        Seq::empty(),
        pin_point(i, 0, x),
        count_access(k, q),
    );
    lemma_pinned_at(m, args, u, i, x);
    assert(pin_hit(m, args, u, i, x));
    assert(eval_linear(args, none, k.items.linear) matches Some(n) && 0 <= i < n) by {
        reveal_with_fuel(sum_words, 1);
    }
    assert(prefix_of(none, pt));
    lemma_linear_prefix(args, none, pt, k.items.linear);
    lemma_linear_prefix(args, none, pt, u.count);
    lemma_const_at(args, pt, 1);
    let bs = a.bounds;
    assert(bs.len() == 4 && bs[0] == k.items.linear && bs[1] == lin_c(1) && bs[2] == lin_c(1)
        && bs[3] == u.count);
    assert(in_box(args, pt, 4, bs)) by {
        assert forall|d: int|
            #![trigger eval_linear(args, pt, bs[d])]
            0 <= d < 4 implies match eval_linear(args, pt, bs[d]) {
            Some(b) => 0 <= pt[d] < b,
            None => false,
        } by {
            assert(d == 0 || d == 1 || d == 2 || d == 3);
        }
    }
}

/// Where `count_access` and the place 0 never meet, no count that is read at one of its points
/// is 0.
proof fn lemma_not_zero(
    k: KernelContract,
    ps: Seq<Ivl>,
    pre: Seq<AssertData>,
    q: Port,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        meet_only(ps, pre, count_access(k, q), zero_access(), Meeting::Never),
        params_in(args, ps) && ints_hold(asserts_den(pre), m, args),
        counts(m, args, count_access(k, q), pt),
    ensures
        eval_affine(m, args, pt, q.members) != Some(0int),
{
    let (a, z, none): (Access, Access, Point) = (count_access(k, q), zero_access(), Seq::empty());
    if eval_affine(m, args, pt, q.members) == Some(0int) {
        assert(counts(m, args, z, none));
        assert(first_byte(m, args, z, none) == Some(0int)) by {
            reveal_with_fuel(sum_words, 1);
            lemma_const_at(args, none, 0);
        }
        assert(share(m, args, a, pt, z, none));
        reveal(meet_only);
        assert(may_meet(m, args, Meeting::Never, pt, none));
    }
}

/// **A count that is nowhere 0 is at least 1.**
proof fn lemma_never_empty(k: KernelContract, ps: Seq<Ivl>, pre: Seq<AssertData>, p: int)
    requires
        k.items.words.len() == 0 && k.events[0].int_pre == asserts_den(pre),
        meet_only(ps, pre, count_access(k, k.inputs[p]), zero_access(), Meeting::Never),
    ensures
        never_empty(k, ps, p),
{
    let q = k.inputs[p];
    assert forall|m: Mem, args: Args, i: int|
        params_in(args, ps) && ints_hold(k.events[0].int_pre, m, args) && 0 <= i < item_count(
            m,
            args,
            k,
        ) && #[trigger] members_defined(m, args, q, i) implies member_count(m, args, q, i) >= 1 by {
        if let Some(u) = q.pin.get() {
            lemma_count_pinned(m, args, k, q, i);
            lemma_not_zero(k, ps, pre, q, m, args, pin_point(i, 0, pinned_at(m, args, u, i)->0));
        } else {
            lemma_count_plain(m, args, k, q, i);
            lemma_not_zero(k, ps, pre, q, m, args, seq![i]);
        }
    }
}

/// Whether no item has 0 members at port `p`: the plan checker's own question about sums of words.
fn check_never_empty(k: &ContractData, params: &Vec<Ivl>, p: usize) -> (r: bool)
    requires
        k.events@.len() >= 1 && p < k.inputs@.len(),
    ensures
        r ==> never_empty(k.den(), params@, p as int),
{
    if !k.items.words.is_empty() {
        return false;
    }
    let q = &k.inputs[p];
    let (bounds, guards) = count_points(k, q);
    let pre = refs_of(&k.events[0].int_pre);
    let zero = const_data(0);
    let (none, no_guard): (Vec<LinearData>, Vec<AffineData>) = (Vec::new(), Vec::new());
    let a = AccessRef {
        bounds: &bounds,
        guards: &guards,
        at: &q.members,
        factor: 1,
        by: 0,
        width: 1,
    };
    let z = AccessRef { bounds: &none, guards: &no_guard, at: &zero, factor: 1, by: 0, width: 1 };
    let mut steps: u64 = 0;
    let r = check_meet_only(params, &pre, a, z, MeetingRef::Never, &mut steps);
    proof {
        reveal(ContractData::den);
        reveal(EventData::den);
        let kd = k.den();
        assert(kd.inputs[p as int] == q.den() && kd.items == k.items.den());
        assert(kd.events[0].int_pre =~= asserts_den(k.events@[0].int_pre@));
        assert(kd.items.words =~= Seq::empty());
        lemma_no_pin();
        if q.pin is Some {
            lemma_pinned(q.pin->0.den());
        }
        assert(a.den().bounds =~= count_access(kd, q.den()).bounds);
        assert(a.den().guards =~= count_access(kd, q.den()).guards);
        assert(a.den() == count_access(kd, q.den()));
        assert(linears_den(none@) =~= Seq::empty() && affines_den(no_guard@) =~= Seq::empty());
        assert(z.den() == zero_access());
        if r {
            lemma_never_empty(kd, params@, k.events@[0].int_pre@, p as int);
        }
    }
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

/// What is known of port `p`; `None` where its form is not known.
fn see_port<C: HoldsFloats<J>, J>(
    k: &ContractData,
    params: &Vec<Ivl>,
    codecs: &Vec<RegisteredSpec>,
    p: usize,
) -> (x: Option<PortSeen>)
    requires
        k.events@.len() >= 1 && p < k.inputs@.len(),
        ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        x matches Some(x) ==> port_right(codecs_of::<C>(codecs@), k.den(), params@, p as int, x),
{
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
    if !one && !check_never_empty(k, params, p) {
        return None;
    }
    let like = like_port(k, p);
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
    let x = PortSeen { len, one, like, whole, natural };
    proof {
        reveal(ContractData::den);
        reveal(ViewData::den);
        assert(k.den().inputs[p as int] == q.den());
        let r = q.den();
        assert(r.view.bounds[2] == v.bounds@[2].den() && r.view.bounds.len() == v.bounds@.len());
        assert(k.den().inputs.len() == k.inputs@.len());
    }
    Some(x)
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

// ---------------------------------------------------------------- The contract
/// What the walk over a contract's ports, operators and outputs has shown.
#[verifier::opaque]
pub open spec fn walked(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
) -> bool {
    &&& (k.events.len() > 1 ==> last_writes(k, ps)) && rows_reach(k, ps)
    &&& formed(k) && seen_right(sem, k, ps, seen) && seen.len() == k.inputs.len() && xs.len()
        == k.body.len()
    &&& forall|b: int|
        0 <= b < xs.len() ==> #[trigger] step_gives(sem, k, seen, xs, b, xs[b]) && k.body[b].len
            == const_affine(xs[b].len as int)
    &&& forall|o: int|
        0 <= o < k.outputs.len() ==> ((#[trigger] k.outputs[o]).source matches Operand::Body(b)
            ==> says(sem.codecs, k, xs[b as int], k.outputs[o].view, fs[o]))
    &&& forall|j: int|
        0 <= j < k.events.last().int_post.len() ==> fact_known(
            sem.codecs,
            k,
            ps,
            xs,
            #[trigger] k.events.last().int_post[j],
        )
}

/// Then the contract can be met.
proof fn lemma_walked(
    sem: Sem,
    k: KernelContract,
    ps: Seq<Ivl>,
    seen: Seq<PortSeen>,
    xs: Seq<OpSeen>,
    fs: Seq<CellFormat>,
)
    requires
        walked(sem, k, ps, seen, xs, fs),
    ensures
        can_be_met(sem, k, ps),
{
    reveal(walked);
    assert forall|h: Here, l: UnitLens| #[trigger] starts_here(k, ps, h, l) implies exists|
        vals: IMap<(int, int), Tensor>,
    | #[trigger]
        values_good(sem, k, h.args, h.m, vals) by {
        assert forall|i: int, b: int|
            0 <= i < item_count(h.m, h.args, k) && 0 <= b < xs.len() implies #[trigger] body_len(
            h.m,
            h.args,
            k,
            i,
            b,
        ) == Some(xs[b].len as int) by {
            assert(step_gives(sem, k, seen, xs, b, xs[b]));
            reveal_with_fuel(sum_words, 1);
            lemma_const_at(h.args, seq![i], xs[b].len as int);
        }
        assert forall|i: int| 0 <= i < item_count(h.m, h.args, k) implies (#[trigger] item_inputs(
            sem.codecs,
            h.m,
            h.args,
            k,
            i,
        ) matches Some(ins) ==> as_seen(ins, seen)) by {
            reveal(seen_right);
            assert(starts_here(k, ps, h, l) && 0 <= i < h.n());
        }
        assert(has_values(sem, k, h.args, h.m, seen, xs, fs)) by {
            reveal(has_values);
        }
        let vals = lemma_values(sem, k, h.args, h.m, seen, xs, fs);
        assert(k.events.len() >= 1) by {
            reveal(formed);
        }
        lemma_facts(sem.codecs, k, ps, xs, h.args, h.m, vals);
        assert(values_good(sem, k, h.args, h.m, vals));
    }
    reveal(can_be_met);
}

/// The formats that the walk has found for the outputs.
pub struct Walked {
    /// What is known of each port.
    pub seen: Vec<PortSeen>,
    /// What is known of each operator's value.
    pub xs: Vec<OpSeen>,
    /// The format of each output.
    pub fs: Ghost<Seq<CellFormat>>,
}

/// **The walk over a contract that computes**, whose form is known: its ports, its operators, its
/// outputs and the facts that it promises.
pub fn walk_contract<O, C, J, I>(
    k: &ContractData,
    params: &Vec<Ivl>,
    rows: (&Vec<RegisteredSpec>, &Vec<RegisteredSpec>),
) -> (r: Result<Walked, NotKnown>) where C: HoldsFloats<J>, O: HoldsFamilies<I>
    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r matches Ok(w) ==> walked(
            meaning::<O, C>(rows.0@, rows.1@),
            k.den(),
            params@,
            w.seen@,
            w.xs@,
            w.fs@,
        ),
{
    if !check_formed(k, params) {
        return Err(NotKnown::Shape);
    }
    if k.events.len() > 1 && !check_last_writes(k, params) {
        return Err(NotKnown::Events);
    }
    let ghost sem = meaning::<O, C>(rows.0@, rows.1@);
    let last = &k.events[k.events.len() - 1];
    let mut seen: Vec<PortSeen> = Vec::new();
    let mut p: usize = 0;
    while p < k.inputs.len()
        invariant
            p <= k.inputs@.len() && seen@.len() == p && k.events@.len() >= 1,
            ids_distinct::<C>() && C::len() <= usize::MAX && sem == meaning::<O, C>(
                rows.0@,
                rows.1@,
            ),
            forall|x: int|
                0 <= x < p ==> #[trigger] port_right(sem.codecs, k.den(), params@, x, seen@[x]),
        decreases k.inputs@.len() - p,
    {
        let Some(x) = see_port::<C, J>(k, params, rows.1, p) else {
            return Err(NotKnown::Port(p));
        };
        seen.push(x);
        p += 1;
    }
    proof {
        assert(k.den().inputs.len() == k.inputs@.len()) by {
            reveal(ContractData::den);
        }
        lemma_ports_seen(sem, k.den(), params@, seen@);
    }
    let ghost kd = k.den();
    let mut xs: Vec<OpSeen> = Vec::new();
    while xs.len() < k.body.len()
        invariant
            xs@.len() <= k.body@.len() && kd == k.den() && ids_distinct::<O>(),
            sem.policy == operator_semantics_of::<O>(rows.0@),
            forall|b: int|
                0 <= b < xs@.len() ==> #[trigger] step_gives(sem, kd, seen@, xs@, b, xs@[b])
                    && kd.body[b].len == const_affine(xs@[b].len as int),
        decreases k.body@.len() - xs@.len(),
    {
        let Some(x) = O::check_step(k, rows.0, Ghost(sem), &seen, &xs) else {
            return Err(NotKnown::Operator(xs.len()));
        };
        proof {
            let old = xs@;
            assert forall|b: int| 0 <= b < old.len() + 1 implies #[trigger] step_gives(
                sem,
                kd,
                seen@,
                old.push(x),
                b,
                old.push(x)[b],
            ) && kd.body[b].len == const_affine(old.push(x)[b].len as int) by {
                if b < old.len() {
                    assert(step_gives(sem, kd, seen@, old, b, old[b]));
                }
                lemma_step_stays(sem, kd, seen@, old, x, b, old.push(x)[b]);
            }
        }
        xs.push(x);
    }
    let ghost mut fs: Seq<CellFormat> = Seq::empty();
    let mut o: usize = 0;
    while o < k.outputs.len()
        invariant
            o <= k.outputs@.len() && fs.len() == o && kd == k.den(),
            ids_distinct::<C>() && C::len() <= usize::MAX && sem.codecs == codecs_of::<C>(rows.1@),
            forall|x: int|
                0 <= x < o ==> ((#[trigger] kd.outputs[x]).source matches Operand::Body(b) ==> says(
                    sem.codecs,
                    kd,
                    xs@[b as int],
                    kd.outputs[x].view,
                    fs[x],
                )),
        decreases k.outputs@.len() - o,
    {
        let Some(_f) = check_says::<C, J>(k, rows.1, &xs, o) else {
            return Err(NotKnown::Output(o));
        };
        proof {
            fs = fs.push(_f@);
        }
        o += 1;
    }
    assert forall|o: int| 0 <= o < k.outputs@.len() implies ((
    #[trigger] kd.outputs[o]).source matches Operand::Body(b) ==> b < xs@.len() && (
    xs@[b as int].numbers is Words ==> reads_as(
        sem.codecs,
        kd.outputs[o].view.codec,
        CellFormat::Word(WordKind::I64),
    ))) by {
        if let Operand::Body(b) = kd.outputs[o].source {
            assert(says(sem.codecs, kd, xs@[b as int], kd.outputs[o].view, fs[o]));
        }
        assert(plain_operand(kd, kd.outputs[o].source, kd.body.len() as int)) by {
            reveal(formed);
            reveal(ContractData::den);
        }
        assert(kd.body.len() == k.body@.len()) by {
            reveal(ContractData::den);
        }
    }
    let mut j: usize = 0;
    while j < last.int_post.len()
        invariant
            j <= last.int_post@.len() && kd == k.den() && k.events@.len() > 0,
            forall|o: int|
                0 <= o < k.outputs@.len() ==> ((
                #[trigger] kd.outputs[o]).source matches Operand::Body(b) ==> b < xs@.len() && (
                xs@[b as int].numbers is Words ==> reads_as(
                    sem.codecs,
                    kd.outputs[o].view.codec,
                    CellFormat::Word(WordKind::I64),
                ))),
            forall|x: int|
                0 <= x < j ==> fact_known(
                    sem.codecs,
                    kd,
                    params@,
                    xs@,
                    (#[trigger] last.int_post@[x]).den(),
                ),
        decreases last.int_post@.len() - j,
    {
        if !check_fact(k, &xs, params, &last.int_post[j], Ghost(sem.codecs)) {
            return Err(NotKnown::Fact(j));
        }
        j += 1;
    }
    proof {
        assert(kd.outputs.len() == k.outputs@.len() && kd.body.len() == k.body@.len()
            && kd.events.len() == k.events@.len()) by {
            reveal(ContractData::den);
        }
        assert(kd.events.last() == last.den() && last.den().int_post =~= asserts_den(
            last.int_post@,
        )) by {
            reveal(ContractData::den);
            reveal(EventData::den);
        }
        assert forall|x: int| 0 <= x < kd.events.last().int_post.len() implies fact_known(
            sem.codecs,
            kd,
            params@,
            xs@,
            #[trigger] kd.events.last().int_post[x],
        ) by {
            assert(kd.events.last().int_post[x] == last.int_post@[x].den());
        }
        reveal(walked);
    }
    Ok(Walked { seen, xs, fs: Ghost(fs) })
}

/// **Whether the contract can be met from wherever its unit starts.** `O` and `C` are the
/// deployment's linked operators and formats, `ops` and `codecs` its rows, and `params` the ranges
/// of the plan's numbers.
pub fn check_contract<O, C, J, I>(
    k: &ContractData,
    params: &Vec<Ivl>,
    rows: (&Vec<RegisteredSpec>, &Vec<RegisteredSpec>),
) -> (r: Result<(), NotKnown>) where C: HoldsFloats<J>, O: HoldsFamilies<I>
    requires
        ids_distinct::<O>() && ids_distinct::<C>() && C::len() <= usize::MAX,
    ensures
        r is Ok ==> can_be_met(meaning::<O, C>(rows.0@, rows.1@), k.den(), params@),
{
    let ghost sem = meaning::<O, C>(rows.0@, rows.1@);
    if k.body.is_empty() {
        if !check_formed(k, params) {
            return Err(NotKnown::Shape);
        }
        if k.events.len() > 1 && !check_last_writes(k, params) {
            return Err(NotKnown::Events);
        }
        let last = &k.events[k.events.len() - 1];
        if !last.int_post.is_empty() {
            return Err(NotKnown::Fact(0));
        }
        proof {
            assert(k.den().events.last().int_post.len() == 0) by {
                reveal(ContractData::den);
                reveal(EventData::den);
            }
            assert(k.den().body.len() == 0 && k.den().events.len() == k.events@.len()) by {
                reveal(ContractData::den);
            }
            assert forall|h: Here, l: UnitLens| #[trigger]
                starts_here(k.den(), params@, h, l) implies exists|vals: IMap<(int, int), Tensor>|
             #[trigger]
                values_good(sem, k.den(), h.args, h.m, vals) by {
                lemma_no_values(sem, k.den(), h.args, h.m);
                assert(facts_follow(sem.codecs, k.den(), h.args, h.m, IMap::empty())) by {
                    reveal(facts_follow);
                }
                assert(values_good(sem, k.den(), h.args, h.m, IMap::empty()));
            }
            reveal(can_be_met);
        }
        return Ok(());
    }
    let _w = walk_contract::<O, C, J, I>(k, params, rows)?;
    proof {
        lemma_walked(sem, k.den(), params@, _w.seen@, _w.xs@, _w.fs@);
    }
    Ok(())
}

} // verus!
