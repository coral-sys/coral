//! **What each unit read and computed**: every input was there and is the number that the run says,
//! each result is what the unit's op gives on them, and no item faulted or missed.
use crate::{data::*, events::*, run::*, views::*};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::{OpId, ValueId};
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

/// The numbers of item `i` at a place, member by member.
pub open spec fn values_at(p: TensorPlace, i: int) -> Seq<Tensor> {
    Seq::new(
        members_at(p, i) as nat,
        |j: int|
            Seq::new(
                p.elems as nat,
                |e: int| number(p.buf, count_at(p.cell, i, j, e)) as int as real,
            ),
    )
}

/// One number of a written place.
pub proof fn lemma_scalar(i: nat, p: TensorPlace, pt: Point)
    requires
        inside(p) && there(p.buf, i) && pt.len() == 3 && has(p, pt[0], pt[1], pt[2]),
    ensures
        view_scalar(sem().codecs, mem(i), args(), view_of(p), pt) == Some(
            Scalar::Finite(number(p.buf, count_at(p.cell, pt[0], pt[1], pt[2])) as int as real),
        ),
{
    let (v, m) = (view_of(p), mem(i));
    let o = count_at(p.cell, pt[0], pt[1], pt[2]);
    lemma_cell(m, args(), p, pt);
    lemma_constant_linear_value(args(), pt, 0);
    lemma_byte(i, p.buf, o);
    let a = byte_at(args(), p.buf, o);
}

/// The element (item, j, e) of a written place's port is the number that stands there.
proof fn lemma_port_element(i: nat, p: TensorPlace, item: int, j: int, e: int)
    requires
        inside(p) && there(p.buf, i) && has(p, item, j, e),
    ensures
        elem_at(sem().codecs, mem(i), args(), port(view_of(p), flat(members_term(p))), item, j, e)
            == Some(Scalar::Finite(number(p.buf, count_at(p.cell, item, j, e)) as int as real)),
{
    let pt = seq![item, j, e];
    lemma_point(mem(i), args(), p, pt);
    lemma_scalar(i, p, pt);
    assert(elem_point(mem(i), args(), view_of(p), item, j, e) == Some(pt)) by {
        reveal(elem_point);
        reveal_with_fuel(first_point, 1);
    }
}

/// A member is the sequence of its elements, whatever view it is read by.
proof fn lemma_member_is(cx: CodecEnv, m: Mem, a: Args, x: Port, item: int, j: int, want: Tensor)
    requires
        member_len(a, x.view, item, j) == want.len(),
        forall|e: int|
            0 <= e < want.len() ==> #[trigger] elem_at(cx, m, a, x, item, j, e) == Some(
                Scalar::Finite(want[e]),
            ),
    ensures
        member_tensor(cx, m, a, x, item, j) == Some(want),
{
    assert(member_tensor(cx, m, a, x, item, j)->Some_0 =~= want);
}

/// A port is the sequence of its members.
proof fn lemma_port_is(cx: CodecEnv, m: Mem, a: Args, x: Port, item: int, want: Seq<Tensor>)
    requires
        member_count(m, a, x, item) == want.len(),
        forall|j: int|
            0 <= j < want.len() ==> #[trigger] member_tensor(cx, m, a, x, item, j) == Some(want[j]),
    ensures
        port_tensors(cx, m, a, x, item) == Some(want),
{
    assert(port_tensors(cx, m, a, x, item)->Some_0 =~= want);
}

/// The values of a member, one by one.
proof fn lemma_values_at(p: TensorPlace, item: int, j: int)
    requires
        0 <= j < members_at(p, item) && p.elems >= 0,
    ensures
        values_at(p, item)[j].len() == p.elems,
        forall|e: int|
            0 <= e < p.elems ==> #[trigger] values_at(p, item)[j][e] == number(
                p.buf,
                count_at(p.cell, item, j, e),
            ) as int as real,
{
}

/// Member `j` of a written place's port is its numbers.
proof fn lemma_port_member(i: nat, p: TensorPlace, item: int, j: int)
    requires
        inside(p) && there(p.buf, i) && 0 <= item < p.items && 0 <= j < members_at(p, item)
            && p.elems >= 0,
    ensures
        member_tensor(
            sem().codecs,
            mem(i),
            args(),
            port(view_of(p), flat(members_term(p))),
            item,
            j,
        ) == Some(values_at(p, item)[j]),
{
    let (cx, m, x, want) = (
        sem().codecs,
        mem(i),
        port(view_of(p), flat(members_term(p))),
        values_at(p, item)[j],
    );
    lemma_values_at(p, item, j);
    assert(member_len(args(), x.view, item, j) == p.elems) by {
        lemma_constant_linear_value(args(), seq![item, j], p.elems);
    }
    assert forall|e: int| 0 <= e < p.elems implies #[trigger] elem_at(cx, m, args(), x, item, j, e)
        == Some(Scalar::Finite(want[e])) by {
        lemma_port_element(i, p, item, j, e);
    }
    lemma_member_is(cx, m, args(), x, item, j, want);
}

/// **A port reads the numbers of its place.**
proof fn lemma_port(i: nat, p: TensorPlace, item: int)
    requires
        inside(p) && there(p.buf, i) && 0 <= item < p.items && members_at(p, item) >= 0 && p.elems
            >= 0,
    ensures
        port_tensors(sem().codecs, mem(i), args(), port(view_of(p), flat(members_term(p))), item)
            == Some(values_at(p, item)),
        member_count(mem(i), args(), port(view_of(p), flat(members_term(p))), item) == members_at(
            p,
            item,
        ),
{
    let (cx, m, x) = (sem().codecs, mem(i), port(view_of(p), flat(members_term(p))));
    assert(member_count(m, args(), x, item) == members_at(p, item)) by {
        lemma_no_pin();
        lemma_members(args(), p, seq![item]);
        lemma_flat(m, args(), seq![item], members_term(p));
    }
    assert forall|j: int| 0 <= j < members_at(p, item) implies #[trigger] member_tensor(
        cx,
        m,
        args(),
        x,
        item,
        j,
    ) == Some(values_at(p, item)[j]) by {
        lemma_port_member(i, p, item, j);
    }
    lemma_port_is(cx, m, args(), x, item, values_at(p, item));
}

/// What item `i` of unit `c` read.
pub open spec fn read_by(c: nat, i: int) -> Seq<Seq<Tensor>> {
    Seq::new(n_in(c), |p: int| values_at(input_at(c, p as nat), i))
}

/// An input was written before the unit that reads it, and has a member for each that it names.
proof fn lemma_there(c: nat, p: nat, i: int)
    requires
        c < n_calls() && p < n_in(c) && 0 <= i < n_items(c),
    ensures
        ({
            let x = input_at(c, p);
            inside(x) && there(x.buf, c) && 0 <= i < x.items && members_at(x, i) >= 0 && x.elems
                >= 0
        }),
{
    lemma_places(c, p);
}

/// **Every input of every item was there.**
proof fn lemma_inputs(c: nat, i: int)
    requires
        c < n_calls() && 0 <= i < n_items(c),
    ensures
        item_inputs(sem().codecs, mem(c), args(), contract(c), i) == Some(read_by(c, i)),
{
    let (cx, m, k) = (sem().codecs, mem(c), contract(c));
    assert forall|p: int| 0 <= p < k.inputs.len() implies #[trigger] port_tensors(
        cx,
        m,
        args(),
        k.inputs[p],
        i,
    ) == Some(read_by(c, i)[p]) by {
        lemma_there(c, p as nat, i);
        lemma_port(c, input_at(c, p as nat), i);
    }
}

/// How many items a unit has.
proof fn lemma_items(c: nat, m: Mem)
    ensures
        item_count(m, args(), contract(c)) == n_items(c),
{
    lemma_constant_linear_value(args(), Seq::empty(), n_items(c));
    lemma_flat(m, args(), Seq::empty(), constant_linear(n_items(c)));
}

/// The sums of one, two and three numbers.
proof fn lemma_sums(s: Seq<Tensor>)
    requires
        1 <= s.len() <= 3,
    ensures
        sum_firsts(s) == s[0][0] + (if s.len() > 1 {
            s[1][0]
        } else {
            0real
        }) + (if s.len() > 2 {
            s[2][0]
        } else {
            0real
        }),
{
    reveal_with_fuel(sum_firsts, 4);
}

/// **Each computed value is what its op gives** on what the item read: the picture's rows of the
/// picture and the weights, the hidden number of a place of the picture's row and of a word of the
/// weights, the sum of both places for each of them, and the token of all three sums.
proof fn lemma_result(c: nat, i: int)
    requires
        computes(c) && 0 <= i < n_items(c),
    ensures
        result(c + 2, read_by(c, i)) == Some(computed(c, i)),
{
    let ins = read_by(c, i);
    if c == 1 {
    } else if c == 2 {
    } else if c == 3 {
        lemma_sums(ins[0]);
    } else {
        lemma_sums(ins[0]);
    }
}

/// What a unit gives out for item `i`: what it computed, and a copy what it read.
pub open spec fn given_out(c: nat, i: int) -> Seq<Tensor> {
    if computes(c) {
        seq![computed(c, i)]
    } else {
        values_at(input_at(c, 0), i)
    }
}

/// **Each number that a unit gives out stands in its buffer afterwards**, and is finite.
proof fn lemma_stored(c: nat, i: int, pt: Point)
    requires
        c < 6 && 0 <= i < n_items(c),
        point_ok(mem(c + 1), args(), view_of(output_at(c)), pt) && pt[0] == i,
    ensures
        pt.len() == 3 && 0 <= pt[1] < given_out(c, i).len() && 0 <= pt[2] < given_out(
            c,
            i,
        )[pt[1]].len(),
        view_scalar(sem().codecs, mem(c + 1), args(), view_of(output_at(c)), pt) == Some(
            Scalar::Finite(given_out(c, i)[pt[1]][pt[2]]),
        ),
{
    let p = output_at(c);
    lemma_places(c, 0);
    lemma_point(mem(c + 1), args(), p, pt);
    lemma_scalar(c + 1, p, pt);
}

/// The unit that ran as operation `c`.
pub open spec fn unit_ran(c: nat) -> UnitEvent {
    unit_at(record_of(c), unit_of(c) as int)
}

/// It read the memory before the operation and left the one after it.
proof fn lemma_unit_ran(c: nat)
    requires
        c < n_calls(),
    ensures
        unit_ran(c).args == args() && unit_ran(c).events.len() == 1 && unit_ran(c).events[0]
            == event(c) && entry(unit_ran(c)) == mem(c) && exit(unit_ran(c)) == mem(c + 1),
        forall|i: int|
            computes(c) && 0 <= i < n_items(c) ==> #[trigger] unit_ran(c).body_values.contains_key(
                (i, 0int),
            ) && unit_ran(c).body_values[(i, 0int)] == computed(c, i),
{
}

/// What it stored of an item is what it computed.
proof fn lemma_item_stored(c: nat, i: int)
    requires
        computes(c) && 0 <= i < n_items(c),
    ensures
        output_stored(
            sem().codecs,
            mem(c + 1),
            args(),
            contract(c).outputs[0],
            i,
            seq![computed(c, i)],
        ),
{
    let (k, cx) = (contract(c), sem().codecs);
    lemma_result(c, i);
    assert forall|pt: Point| #[trigger]
        point_ok(mem(c + 1), args(), k.outputs[0].view, pt) && pt[0] == i implies 0 <= pt[1] < 1
        && 0 <= pt[2] < computed(c, i).len() && view_scalar(
        cx,
        mem(c + 1),
        args(),
        k.outputs[0].view,
        pt,
    ) == Some(Scalar::Finite(seq![computed(c, i)][pt[1]][pt[2]])) by {
        lemma_stored(c, i, pt);
    }
}

/// What an item that computes stored is right.
proof fn lemma_item_computed(c: nat, i: int)
    requires
        computes(c) && 0 <= i < n_items(c),
    ensures
        item_ok(sem(), contract(c), unit_ran(c), i) && copies_exact(
            sem().codecs,
            contract(c),
            unit_ran(c),
            i,
        ),
{
    let (k, cx, ev, ins) = (contract(c), sem().codecs, unit_ran(c), read_by(c, i));
    lemma_unit_ran(c);
    lemma_inputs(c, i);
    lemma_result(c, i);
    assert(ev.body_values.contains_key((i, 0int)));
    lemma_constant_linear_value(args(), seq![i], output_at(c).elems);
    lemma_flat(mem(c), args(), seq![i], constant_linear(output_at(c).elems));
    assert(k.body[0].op == OpId(c + 2) && k.body[0].len == flat(
        constant_linear(output_at(c).elems),
    ));
    assert(body_ins(k, ev, ins, i, 0) =~= ins);
    assert(copy_source(k, 0) == -1);
    lemma_item_stored(c, i);
}

/// What an item that copies stored is what it read.
proof fn lemma_item_copied(c: nat, i: int)
    requires
        c < 6 && !computes(c) && 0 <= i < n_items(c),
    ensures
        item_ok(sem(), contract(c), unit_ran(c), i) && copies_exact(
            sem().codecs,
            contract(c),
            unit_ran(c),
            i,
        ),
{
    let (k, cx, ev, t) = (contract(c), sem().codecs, unit_ran(c), given_out(c, i));
    lemma_unit_ran(c);
    lemma_inputs(c, i);
    lemma_there(c, 0, i);
    lemma_port(c, input_at(c, 0), i);
    assert forall|pt: Point| #[trigger]
        point_ok(mem(c + 1), args(), k.outputs[0].view, pt) && pt[0] == i implies pt.len() == 3 && 0
        <= pt[1] < t.len() && 0 <= pt[2] < t[pt[1]].len() && view_scalar(
        cx,
        mem(c + 1),
        args(),
        k.outputs[0].view,
        pt,
    ) == Some(Scalar::Finite(t[pt[1]][pt[2]])) by {
        lemma_stored(c, i, pt);
    }
    assert forall|j: int| 0 <= j < t.len() implies #[trigger] member_tensor(
        cx,
        mem(c),
        args(),
        k.inputs[0],
        i,
        j,
    ) == Some(t[j]) by {}
}

/// No item faulted: its inputs were there, and what it stored is finite.
proof fn lemma_no_fault(c: nat, i: int)
    requires
        c < n_calls() && 0 <= i < n_items(c),
    ensures
        !item_faulted(sem().codecs, contract(c), unit_ran(c), i),
{
    let (k, cx, ev) = (contract(c), sem().codecs, unit_ran(c));
    lemma_unit_ran(c);
    lemma_inputs(c, i);
    assert forall|o: int, pt: Point|
        0 <= o < k.outputs.len() && #[trigger] point_ok(mem(c + 1), args(), k.outputs[o].view, pt)
            && pt[0] == i implies view_scalar(cx, mem(c + 1), args(), k.outputs[o].view, pt) is Some
        && view_scalar(cx, mem(c + 1), args(), k.outputs[o].view, pt)->0 is Finite by {
        lemma_stored(c, i, pt);
    }
}

/// A call started from the memory before it.
proof fn lemma_event_start(c: nat)
    ensures
        event(c).m0 == mem(c),
{
}

/// Every call kept to its event.
proof fn lemma_event_fits(c: nat)
    requires
        c < n_calls(),
    ensures
        event_ok(call(c), args(), event(c)) && ints_hold(call(c).int_pre, mem(c), args()),
{
    lemma_event(c);
    lemma_no_facts(c, mem(c), args());
    lemma_no_facts(c, mem(c + 1), args());
}

/// **Every unit met its contract, and nothing faulted.**
pub proof fn lemma_met(c: nat)
    requires
        c < n_calls(),
    ensures
        meets(contract(c), sem(), unit_ran(c)) && all_int_pre(contract(c), unit_ran(c)),
        forall|i: int|
            0 <= i < n_items(c) ==> !#[trigger] item_faulted(
                sem().codecs,
                contract(c),
                unit_ran(c),
                i,
            ),
{
    let (k, ev) = (contract(c), unit_ran(c));
    lemma_unit_ran(c);
    lemma_event_fits(c);
    lemma_event_start(c);
    lemma_items(c, mem(c));
    assert forall|i: int| 0 <= i < n_items(c) implies !#[trigger] item_faulted(
        sem().codecs,
        k,
        ev,
        i,
    ) by {
        lemma_no_fault(c, i);
    }
    assert forall|i: int| 0 <= i < n_items(c) implies #[trigger] item_ok(sem(), k, ev, i)
        && copies_exact(sem().codecs, k, ev, i) by {
        if computes(c) {
            lemma_item_computed(c, i);
        } else {
            lemma_item_copied(c, i);
        }
    }
}

/// The units of the records are these.
pub proof fn lemma_units_met(k: int, u: int)
    requires
        0 <= k < run().invocations.len() && 0 <= u < run().invocations[k].units.len(),
    ensures
        run().invocations[k].plan == k && call_no(k as nat, u as nat) < n_calls()
            && run().invocations[k].units[u] == unit_ran(call_no(k as nat, u as nat)),
        contract_of(deployment(), run().invocations[k].plan, u) == contract(
            call_no(k as nat, u as nat),
        ),
        meets(
            contract_of(deployment(), run().invocations[k].plan, u),
            sem(),
            run().invocations[k].units[u],
        ) && all_int_pre(
            contract_of(deployment(), run().invocations[k].plan, u),
            run().invocations[k].units[u],
        ),
{
    lemma_unit(k as nat, u);
    let c = call_no(k as nat, u as nat);
    lemma_met(c);
}

/// A unit none of whose items faulted has no value that faulted.
proof fn lemma_clean_unit(cx: CodecEnv, k: KernelContract, b: Binding, ev: UnitEvent, names: Names)
    requires
        forall|i: int|
            0 <= i < item_count(entry(ev), ev.args, k) ==> !#[trigger] item_faulted(cx, k, ev, i),
    ensures
        forall|v: ValueId| !#[trigger] unit_faults(cx, k, b, ev, names).contains(v),
{
}

/// A run none of whose units has a value that faulted has none.
proof fn lemma_clean_run(cx: CodecEnv, d: Deployment, r: Run)
    requires
        forall|k: int, u: int, v: ValueId|
            0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len()
                ==> !#[trigger] unit_faults(
                cx,
                contract_of(d, r.invocations[k].plan, u),
                plan_unit(d, r.invocations[k].plan, u).binding,
                r.invocations[k].units[u],
                r.invocations[k].names,
            ).contains(v),
    ensures
        forall|v: ValueId| !#[trigger] run_faults(cx, d, r).contains(v),
{
}

/// No value of the run faulted.
proof fn lemma_run_clean()
    ensures
        forall|v: ValueId| !#[trigger] run_faults(sem().codecs, deployment(), run()).contains(v),
{
    let (cx, d, r) = (sem().codecs, deployment(), run());
    assert forall|k: int, u: int, v: ValueId|
        0 <= k < r.invocations.len() && 0 <= u
            < r.invocations[k].units.len() implies !#[trigger] unit_faults(
        cx,
        contract_of(d, r.invocations[k].plan, u),
        plan_unit(d, r.invocations[k].plan, u).binding,
        r.invocations[k].units[u],
        r.invocations[k].names,
    ).contains(v) by {
        lemma_units_met(k, u);
        let c = call_no(k as nat, u as nat);
        lemma_met(c);
        lemma_unit_ran(c);
        lemma_items(c, mem(c));
        lemma_clean_unit(
            cx,
            contract(c),
            plan_unit(d, r.invocations[k].plan, u).binding,
            unit_ran(c),
            r.invocations[k].names,
        );
    }
    lemma_clean_run(cx, d, r);
}

/// **No value of the run faulted or missed.**
pub proof fn lemma_untainted()
    ensures
        run_taint(sem(), deployment(), run()) == ISet::<ValueId>::empty(),
{
    let (d, r) = (deployment(), run());
    assert forall|k: int, u: int|
        0 <= k < r.invocations.len() && 0 <= u < r.invocations[k].units.len() implies meets(
        contract_of(d, r.invocations[k].plan, u),
        sem(),
        #[trigger] r.invocations[k].units[u],
    ) && all_int_pre(contract_of(d, r.invocations[k].plan, u), r.invocations[k].units[u]) by {
        lemma_units_met(k, u);
    }
    coral_theorems::execution::run::run_miss::lemma_all_met_no_miss(sem(), d, r);
    coral_theorems::execution::run::run_miss::lemma_run_taint_split(sem(), d, r);
    lemma_run_clean();
}

} // verus!
