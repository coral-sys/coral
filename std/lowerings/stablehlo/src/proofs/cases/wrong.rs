//! **Wrong programs that the statement refuses**, each by the run that shows its fault.
//! `lemma_refused` has what they share: a run over the exact reals that leaves another number than
//! the operator's.
#[cfg(verus_keep_ghost)]
use super::{
    left_out::{lemma_one_node, lemma_one_row},
    requests::an_item_alone_is_its_request,
    *,
};
#[cfg(verus_keep_ghost)]
use crate::ir::{BinaryOperation, Order};
#[cfg(verus_keep_ghost)]
use crate::meaning::{means, requests::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
#[cfg(verus_keep_ghost)]
use coral_plan_schema::data::RegisteredSpecWire;
use vstd::prelude::*;

verus! {

/// Arguments for one live row that lay buffer `b` at byte `16 b` of the device.
pub(crate) open spec fn here() -> Args {
    here_with(1)
}

/// The same for `live` rows.
pub(crate) open spec fn here_with(live: int) -> Args {
    Args {
        ints: IMap::empty().insert(ParamId(0), live),
        base: IMap::new(
            |b: BufferId| true,
            |b: BufferId| Addr { device: DeviceId(0), offset: 16 * b.0 as int },
        ),
    }
}

/// Memory with the bytes `x`, `y` and `z` at the three buffers, and 0 elsewhere.
pub(crate) open spec fn holding(x: u8, y: u8, z: u8) -> Mem {
    Mem {
        bytes: IMap::new(
            |a: Addr| true,
            |a: Addr|
                if a.device != DeviceId(0) {
                    0u8
                } else if a.offset == 0 {
                    x
                } else if a.offset == 16 {
                    y
                } else if a.offset == 32 {
                    z
                } else {
                    0u8
                },
        ),
    }
}

/// The byte at a buffer's base.
pub(crate) proof fn lemma_byte(x: u8, y: u8, z: u8, b: nat)
    requires
        b < 3,
    ensures
        read_bytes(holding(x, y, z), here().base[BufferId(b)], 1) == Some(
            seq![
                if b == 0 {
                    x
                } else if b == 1 {
                    y
                } else {
                    z
                },
            ],
        ),
{
    let a = here().base[BufferId(b)];
    assert(addr_plus(a, 0) == a);
    assert(read_bytes(holding(x, y, z), a, 1)->0 =~= seq![
        if b == 0 {
            x
        } else if b == 1 {
            y
        } else {
            z
        },
    ]);
}

/// The shape of one element has one element, at index `[0, 0]`.
pub(crate) proof fn lemma_one_element()
    ensures
        volume(one_float().shape) == 1,
        flat(one_float().shape, seq![0int, 0int]) == 0,
        forall|i: HloIndex| #[trigger] inside(one_float().shape, i) ==> i == seq![0int, 0int],
        inside(one_float().shape, seq![0int, 0int]),
{
    reveal(inside);
    let s = one_float().shape;
    reveal_with_fuel(volume, 3);
    reveal_with_fuel(flat, 3);
    assert(s.drop_last() =~= seq![1u64]);
    assert(s.drop_last().drop_last() =~= Seq::<u64>::empty());
    let i = seq![0int, 0int];
    assert(i.drop_last() =~= seq![0int]);
    assert forall|i: HloIndex| #[trigger] inside(s, i) implies i == seq![0int, 0int] by {
        assert(i =~= seq![0int, 0int]);
    }
}

/// Each array of a small program has its place, and none lies over another.
pub(crate) proof fn lemma_placed(p: Program, m: Mem)
    requires
        exists|n: nat, f: ChipPlace, s: ChipPlace, o: HloMeaning, l: ChipPlace|
            p == #[trigger] small_program(n, f, s, o, l),
        forall|a: Addr| #[trigger] m.bytes.contains_key(a),
    ensures
        launched(p, small_unit(), here(), m),
        forall|b: int|
            0 <= b < 3 ==> #[trigger] pointed(launch_of(small_unit()), here(), m, b) == Some(
                here().base[BufferId(b as nat)],
            ),
{
    lemma_placed_for(p, m, 1);
    lemma_points_here(m, 1);
}

/// Where the launch's pointers point, for any number of live rows.
proof fn lemma_points_here(m: Mem, live: int)
    ensures
        forall|b: int|
            0 <= b < 3 ==> #[trigger] pointed(launch_of(small_unit()), here_with(live), m, b)
                == Some(here_with(live).base[BufferId(b as nat)]),
{
    let (l, args) = (launch_of(small_unit()), here_with(live));
    lemma_small_unit();
    assert forall|b: int| 0 <= b < 3 implies #[trigger] pointed(l, args, m, b) == Some(
        args.base[BufferId(b as nat)],
    ) by {
        lemma_pointers(m, args, b);
        assert(buffer(b) == BufferId(b as nat));
    }
}

/// The same for any number of live rows; it is a launch of the statement's just for 0 and 1.
pub(crate) proof fn lemma_placed_for(p: Program, m: Mem, live: int)
    requires
        exists|n: nat, f: ChipPlace, s: ChipPlace, o: HloMeaning, l: ChipPlace|
            p == #[trigger] small_program(n, f, s, o, l),
        forall|a: Addr| #[trigger] m.bytes.contains_key(a),
    ensures
        placed(p, small_unit(), here_with(live), m) && filled(p, small_unit(), here_with(live), m),
        launched(p, small_unit(), here_with(live), m) <==> 0 <= live <= 1,
{
    let (l, args) = (launch_of(small_unit()), here_with(live));
    lemma_one_element();
    lemma_points_here(m, live);
    lemma_small_facts(m, args);
    assert(taken_at(p, l, args, m, 0) == pointed(l, args, m, 0));
    assert(taken_at(p, l, args, m, 1) == pointed(l, args, m, 1));
    assert(given_at(p, l, args, m, 0) == pointed(l, args, m, 2));
    assert(placed(p, small_unit(), args, m)) by {
        reveal(placed);
    }
    assert(filled(p, small_unit(), args, m)) by {
        reveal(filled);
    }
}

/// The program takes from memory just what the three bytes say.
pub(crate) proof fn lemma_taken(p: Program, x: u8, y: u8, exact: bool, v: int, c: int, t: int)
    requires
        exists|n: nat, f: ChipPlace, s: ChipPlace, o: HloMeaning, l: ChipPlace|
            p == #[trigger] small_program(n, f, s, o, l) && !(f is Parts) && !(s is Parts),
        0 <= t < 2,
        0 <= v < those_on(taken_arrays(p), 0).len(),
        0 <= c < p.chips && those_on(taken_arrays(p), c)[v] == t,
    ensures
        world(
            p,
            small_reading(),
            launch_of(small_unit()),
            here(),
            holding(x, y, 0),
            exact,
            as_they_are(),
        ).inputs[v](c, seq![0int, 0int]) == HloNum::Real(
            number_of(
                if t == 0 {
                    x
                } else {
                    y
                },
            ),
        ),
{
    reveal(world);
    let m = holding(x, y, 0);
    lemma_placed(p, m);
    lemma_one_element();
    lemma_byte(x, y, 0, t as nat);
    let a = here().base[BufferId(t as nat)];
    assert(taken_arrays(p)[t] == p.takes[t].array);
    assert(taken_at(p, launch_of(small_unit()), here(), m, t) == pointed(
        launch_of(small_unit()),
        here(),
        m,
        t,
    ));
    assert(addr_plus(a, 0int) == a);
}

/// The run that leaves byte `z`, if some chip's output is that number.
pub(crate) proof fn lemma_left(p: Program, x: u8, y: u8, z: u8, exact: bool, c: int)
    requires
        exists|n: nat, f: ChipPlace, s: ChipPlace, o: HloMeaning, l: ChipPlace|
            p == #[trigger] small_program(n, f, s, o, l) && !(l is Parts) && lies_on(
                Array { ty: one_float(), place: l },
                c,
            ),
        0 <= c < p.chips,
        ({
            let w = world(
                p,
                small_reading(),
                launch_of(small_unit()),
                here(),
                holding(x, y, 0),
                exact,
                as_they_are(),
            );
            let n = (p.outputs[0](w).at)(c, seq![0int, 0int]);
            n == HloNum::Real(number_of(z)) || n is Unknown
        }),
    ensures
        ran(
            p,
            small_reading(),
            launch_of(small_unit()),
            here(),
            holding(x, y, 0),
            holding(x, y, z),
            exact,
        ),
        ran_by(
            p,
            small_reading(),
            launch_of(small_unit()),
            here(),
            (holding(x, y, 0), holding(x, y, z)),
            exact,
            as_they_are(),
        ),
{
    let (l, m0, m1) = (launch_of(small_unit()), holding(x, y, 0), holding(x, y, z));
    let w = world(p, small_reading(), l, here(), m0, exact, as_they_are());
    let a = here().base[BufferId(2)];
    lemma_placed(p, m0);
    lemma_one_element();
    lemma_byte(x, y, z, 2);
    assert(given_at(p, l, here(), m0, 0) == pointed(l, here(), m0, 2));
    reveal(ran);
    reveal(ran_by);
    lemma_as_they_are();
    reveal(given_bytes);
    let left = given_bytes(p, l, here(), m0);
    assert(left =~= byte_range(a, 1)) by {
        assert(given_at(p, l, here(), m0, 0) is Some);
    }
    assert(same_outside(m0, m1, left)) by {
        assert forall|b: Addr| #[trigger] left.complement().contains(b) implies (
        m0.bytes.contains_key(b) <==> m1.bytes.contains_key(b)) && (m0.bytes.contains_key(b)
            ==> m0.bytes[b] == m1.bytes[b]) by {
            assert(!byte_range(a, 1).contains(b));
        }
    }
    assert forall|g: int, k: int|
        0 <= g < p.gives.len() && 0 <= k < volume(p.gives[g].array.ty.shape) implies {
        let bytes = #[trigger] element_bytes(
            m1,
            given_at(p, l, here(), m0, g)->0,
            p.gives[g].array.ty.element,
            k,
        );
        bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
            left_by(p, w, small_reading(), g, k, bytes->0, by)
    } by {
        assert(addr_plus(a, 0int) == a);
        let bytes = element_bytes(m1, a, Element::F8E4M3Fn, 0);
        assert(bytes == Some(seq![z]));
        let all = given_arrays(p);
        assert(all.drop_last() =~= Seq::<Array>::empty());
        reveal_with_fuel(those_on, 2);
        assert(those_on(all, c) =~= seq![0int]);
        assert(g == 0 && k == 0);
        assert(p.gives[0].array.ty == one_float() && !(p.gives[0].array.place is Parts));
        assert(all[0] == p.gives[0].array && lies_on(all[0], c));
        let i = seq![0int, 0int];
        assert(own_type(p.gives[0].array) == one_float());
        assert(whole_index(p.gives[0].array, p.chips as int, c, i) == i);
        let n = (p.outputs[0](w).at)(c, i);
        assert(float_of(small_reading(), Element::F8E4M3Fn, seq![z]) == HloNum::Real(number_of(z)));
        assert(holds_element(small_reading(), Element::F8E4M3Fn, n, seq![z]));
        reveal(left_by);
        assert(left_by(p, w, small_reading(), 0, 0, seq![z], (c, 0, i)));
        assert(p.gives[g].array.ty.element == Element::F8E4M3Fn);
        assert(given_at(p, l, here(), m0, g)->0 == a);
        let left_there = element_bytes(
            m1,
            given_at(p, l, here(), m0, g)->0,
            p.gives[g].array.ty.element,
            k,
        );
        assert(left_there == Some(seq![z]));
        let by = (c, 0int, i);
        assert(left_by(p, w, small_reading(), g, k, left_there->0, by));
        assert(exists|by: (int, int, HloIndex)| #[trigger]
            left_by(p, w, small_reading(), g, k, left_there->0, by));
    }
    assert(ran_by(p, small_reading(), l, here(), (m0, m1), exact, as_they_are()));
}

/// The exact policy of the small unit.
spec fn small_exact(f: spec_fn(real, real) -> real) -> Sem {
    Sem { policy: exact_policy(small_sem(f).policy), codecs: small_codecs() }
}

/// The unit as such a run makes it.
spec fn small_event(
    p: Program,
    x: u8,
    y: u8,
    z: u8,
    values: IMap<(int, int), Tensor>,
) -> UnitEvent {
    unit_of(p, small_unit(), here(), holding(x, y, 0), holding(x, y, z), values)
}

/// The unit's inputs in this memory.
pub(crate) proof fn lemma_numbers(x: u8, y: u8)
    ensures
        item_inputs(small_codecs(), holding(x, y, 0), here(), small_unit(), 0) == Some(
            two_numbers(number_of(x), number_of(y)),
        ),
{
    lemma_small_inputs(holding(x, y, 0), here());
    lemma_byte(x, y, 0, 0);
    lemma_byte(x, y, 0, 1);
}

/// The one item had numbers and is a request of its own, so the statement speaks of it.
proof fn lemma_item_counts(
    p: Program,
    ops: Seq<RegisteredSpecWire>,
    f: spec_fn(real, real) -> real,
    x: u8,
    y: u8,
    z: u8,
    values: IMap<(int, int), Tensor>,
)
    requires
        items_right(small_exact(f), ops, small_unit(), small_event(p, x, y, z, values)),
    ensures
        item_right(small_exact(f), ops, small_unit(), small_event(p, x, y, z, values), 0),
{
    let (k, sem, ev) = (small_unit(), small_exact(f), small_event(p, x, y, z, values));
    lemma_small_counts(holding(x, y, 0), here());
    lemma_alone(sem, ev);
    assert(rows_of_request_whole(sem, k, ev, 0)) by {
        lemma_numbers(x, y);
        reveal(rows_of_request_whole);
        assert forall|j: int| #[trigger] rows_with(k, ev, 0, j) implies item_inputs(
            sem.codecs,
            entry(ev),
            ev.args,
            k,
            j,
        ) is Some && mirrors_agree(sem.codecs, k, ev, j) && numbers_before_first(
            sem.codecs,
            k,
            ev,
            j,
        ) by {
            assert(j == 0);
        }
    }
    reveal(items_right);
}

/// Item 0 copies no other port and is the only row of its request.
pub(crate) proof fn lemma_alone(sem: Sem, ev: UnitEvent)
    ensures
        mirrors_agree(sem.codecs, small_unit(), ev, 0),
        numbers_before_first(sem.codecs, small_unit(), ev, 0),
        forall|j: int| #[trigger] rows_with(small_unit(), ev, 0, j) ==> j == 0,
{
    let k = small_unit();
    lemma_small_unit();
    assert forall|b: int, a: int| 0 <= b < k.body.len() && 0 <= a < k.body[b].args.len() implies !((
    #[trigger] k.body[b].args[a]) is Extended) by {
        assert(b == 0);
        assert(a == 0 || a == 1);
    }
    lemma_nothing_asked_where_none_goes_on(sem.codecs, k, ev, 0);
    assert(mirrors_agree(sem.codecs, k, ev, 0)) by {
        assert forall|q: int| 0 <= q < k.inputs.len() implies #[trigger] mirror_agrees(
            sem.codecs,
            k,
            ev,
            0,
            q,
        ) by {
            assert(k.inputs[q] == spot_port(q as nat));
        }
    }
    assert forall|a: int, h: int| !#[trigger] takes_from(k, ev, a, h) by {
        reveal(takes_from);
        reveal(item_takes_from);
    }
    assert forall|j: int| #[trigger] rows_with(k, ev, 0, j) implies j == 0 by {
        an_item_alone_is_its_request(k, ev, 0, j);
    }
}

/// What the unit accepts of its node: the operator's number alone.
proof fn lemma_accepts(
    p: Program,
    f: spec_fn(real, real) -> real,
    x: u8,
    y: u8,
    z: u8,
    values: IMap<(int, int), Tensor>,
)
    ensures
        ({
            let (k, ev) = (small_unit(), small_event(p, x, y, z, values));
            let ins = item_inputs(small_codecs(), entry(ev), ev.args, k, 0)->0;
            forall|t: Tensor| #[trigger]
                (small_exact(f).policy.rel)(k.body[0].op, body_ins(k, ev, ins, 0, 0), t) <==> t
                    == seq![f(number_of(x), number_of(y))]
        }),
        choice_allowed(small_exact(f), small_unit(), small_event(p, x, y, z, values), 0, 0),
        ({
            let (k, ev) = (small_unit(), small_event(p, x, y, z, values));
            let ins = item_inputs(small_codecs(), entry(ev), ev.args, k, 0)->0;
            body_ins(k, ev, ins, 0, 0) == two_numbers(number_of(x), number_of(y))
        }),
{
    let (k, ev) = (small_unit(), small_event(p, x, y, z, values));
    let (a, b) = (number_of(x), number_of(y));
    lemma_numbers(x, y);
    lemma_operands(ev, a, b);
    lemma_exact(f, k.body[0].op, a, b);
    reveal(choice_allowed);
}

/// What an item that is right, and a request of its own, says of its first node.
pub(crate) proof fn lemma_first_node(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
)
    requires
        k.body.len() > 0,
        item_right(sem, ops, k, ev, 0),
        forall|j: int| #[trigger] rows_with(k, ev, 0, j) ==> j == 0,
        node_defined(sem, k, ev, 0, 0) && may_be_asked(sem, ops, k, ev, 0, 0),
    ensures
        node_right(sem, k, ev, 0, 0),
{
    assert(request_right(sem, ops, k, ev, 0, 0)) by {
        reveal(request_right);
        reveal(nodes_right);
        reveal(none_left_out);
    }
    assert(earlier_right(sem, ops, k, ev, 0, 0)) by {
        reveal(earlier_right);
    }
    reveal(item_right);
}

/// One node that is right is all of the first one, for a request of one row.
pub(crate) proof fn lemma_first_alone(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    k: KernelContract,
    ev: UnitEvent,
)
    requires
        node_right(sem, k, ev, 0, 0) && may_be_asked(sem, ops, k, ev, 0, 0),
        forall|j: int| #[trigger] rows_with(k, ev, 0, j) ==> j == 0,
    ensures
        request_right(sem, ops, k, ev, 0, 1),
{
    lemma_one_node(sem, ops, k, ev, 0);
    lemma_one_row(sem, ops, k, ev, 0, 1);
}

/// The unit's node is asked, whatever its operator is in the plan's table: the number that it might
/// round is a byte's, from -128 to 127.
pub(crate) proof fn lemma_small_is_asked(
    sem: Sem,
    ops: Seq<RegisteredSpecWire>,
    ev: UnitEvent,
    x: u8,
    y: u8,
)
    requires
        body_ins(
            small_unit(),
            ev,
            item_inputs(sem.codecs, entry(ev), ev.args, small_unit(), 0)->0,
            0,
            0,
        ) == two_numbers(number_of(x), number_of(y)),
        choice_allowed(sem, small_unit(), ev, 0, 0),
    ensures
        may_be_asked(sem, ops, small_unit(), ev, 0, 0),
{
    let id = ops[small_unit().body[0].op.0 as int].id@;
    let (a, b) = (number_of(x), number_of(y));
    reveal(rounding_asked);
    reveal(two_numbers);
    assert(!has_number_past_all_floats(seq![seq![a]]));
    assert(rounded_operand(id) is Some ==> rounded_operand(id) == Some(0int));
    assert(two_numbers(a, b)[0] == seq![seq![a]]);
}

/// The operator has a value for the two numbers.
proof fn lemma_node_has_a_value(
    p: Program,
    f: spec_fn(real, real) -> real,
    x: u8,
    y: u8,
    z: u8,
    values: IMap<(int, int), Tensor>,
)
    ensures
        node_defined(small_exact(f), small_unit(), small_event(p, x, y, z, values), 0, 0),
{
    let (k, sem, ev) = (small_unit(), small_exact(f), small_event(p, x, y, z, values));
    lemma_accepts(p, f, x, y, z, values);
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, 0)->0;
    let t = seq![f(number_of(x), number_of(y))];
    assert((sem.policy.rel)(k.body[0].op, body_ins(k, ev, ins, 0, 0), t));
    reveal(node_defined);
}

/// The node of an item that is right has the operator's number.
proof fn lemma_right_node(
    p: Program,
    ops: Seq<RegisteredSpecWire>,
    f: spec_fn(real, real) -> real,
    x: u8,
    y: u8,
    z: u8,
    values: IMap<(int, int), Tensor>,
)
    requires
        item_right(small_exact(f), ops, small_unit(), small_event(p, x, y, z, values), 0),
    ensures
        request_right(small_exact(f), ops, small_unit(), small_event(p, x, y, z, values), 0, 1),
        values[(0int, 0int)] == seq![f(number_of(x), number_of(y))],
{
    let (k, sem, ev) = (small_unit(), small_exact(f), small_event(p, x, y, z, values));
    lemma_accepts(p, f, x, y, z, values);
    assert(k.body.len() == 1) by {
        lemma_small_unit();
    }
    lemma_node_has_a_value(p, f, x, y, z, values);
    lemma_alone(sem, ev);
    lemma_small_is_asked(sem, ops, ev, x, y);
    lemma_first_node(sem, ops, k, ev);
    lemma_first_alone(sem, ops, k, ev);
}

/// An item that is right left the operator's number.
proof fn lemma_right_number(
    p: Program,
    ops: Seq<RegisteredSpecWire>,
    f: spec_fn(real, real) -> real,
    x: u8,
    y: u8,
    z: u8,
    values: IMap<(int, int), Tensor>,
)
    requires
        item_right(small_exact(f), ops, small_unit(), small_event(p, x, y, z, values), 0),
    ensures
        number_of(z) == f(number_of(x), number_of(y)),
{
    let (k, sem, ev) = (small_unit(), small_exact(f), small_event(p, x, y, z, values));
    let m1 = holding(x, y, z);
    lemma_right_node(p, ops, f, x, y, z, values);
    lemma_byte(x, y, z, 2);
    assert(k.outputs[0] == left_at(2, Operand::Body(0)) && k.outputs.len() == 1 && k.body.len()
        == 1) by {
        lemma_small_unit();
    }
    let ins = item_inputs(sem.codecs, entry(ev), ev.args, k, 0)->0;
    let vals = operand_vals(k, ev, ins, 0, Operand::Body(0));
    assert(output_stored(sem.codecs, m1, here(), k.outputs[0], 0, vals)) by {
        assert(output_asked(sem, ops, k, ev, 0, 0)) by {
            reveal(nodes_up_to);
            reveal(output_asked);
        }
        reveal(item_right);
    }
    let q = f(number_of(x), number_of(y));
    assert(vals.len() == 1 && vals[0] == seq![q]);
    lemma_stored_number(sem.codecs, m1, here(), 2, Operand::Body(0), q, vals);
}

/// **A program that leaves another number than the operator's does not meet the unit.**
proof fn lemma_refused(
    p: Program,
    ops: Seq<RegisteredSpecWire>,
    f: spec_fn(real, real) -> real,
    x: u8,
    y: u8,
    z: u8,
)
    requires
        launched(p, small_unit(), here(), holding(x, y, 0)),
        ran(
            p,
            small_reading(),
            launch_of(small_unit()),
            here(),
            holding(x, y, 0),
            holding(x, y, z),
            true,
        ),
        ran(
            p,
            small_reading(),
            launch_of(small_unit()),
            here(),
            holding(x, y, 0),
            holding(x, y, z),
            false,
        ),
        number_of(z) != f(number_of(x), number_of(y)),
    ensures
        !meets_unit(p, small_unit(), small_sem(f), small_reading(), ops),
{
    let k = small_unit();
    let (m0, m1) = (holding(x, y, 0), holding(x, y, z));
    if meets_unit(p, k, small_sem(f), small_reading(), ops) {
        reveal(meets_unit);
        reveal(numbers_right);
        lemma_small_unit();
        let values = choose|values: IMap<(int, int), Tensor>| #[trigger]
            items_right(small_exact(f), ops, k, unit_of(p, k, here(), m0, m1, values));
        lemma_item_counts(p, ops, f, x, y, z, values);
        lemma_right_number(p, ops, f, x, y, z, values);
    }
}

/// Which arguments a chip has, when each chip has its own one or one chip has both.
pub(crate) proof fn lemma_who(p: Program)
    requires
        exists|n: nat, f: ChipPlace, s: ChipPlace, o: HloMeaning, l: ChipPlace|
            p == #[trigger] small_program(n, f, s, o, l),
    ensures
        p.takes[0].array.place == ChipPlace::On(0) && p.takes[1].array.place == ChipPlace::On(0)
            ==> those_on(taken_arrays(p), 0) == seq![0int, 1int],
        p.takes[0].array.place == ChipPlace::On(0) && p.takes[1].array.place == ChipPlace::On(1)
            ==> those_on(taken_arrays(p), 0) == seq![0int] && those_on(taken_arrays(p), 1) == seq![
            1int,
        ],
{
    let all = taken_arrays(p);
    reveal_with_fuel(those_on, 3);
    assert(all.drop_last().drop_last() =~= Seq::<Array>::empty());
    assert(all.drop_last().last() == all[0]);
    assert forall|c: int| true implies #[trigger] those_on(all, c) =~= (if lies_on(all[0], c) {
        seq![0int]
    } else {
        Seq::empty()
    }) + (if lies_on(all[1], c) {
        seq![1int]
    } else {
        Seq::<int>::empty()
    }) by {}
}

/// Input `v` of the program as a value.
pub(crate) open spec fn input(v: int) -> HloMeaning {
    |w: RunStart| made(w, one_float(), w.inputs[v])
}

// ---------------------------------------------------------------- The faults
/// **Two operands swapped**: the unit asks for `x - y`, the program computes `y - x`.
proof fn swapped_operands_are_refused(ops: Seq<RegisteredSpecWire>)
    ensures
        !meets_unit(
            small_program(
                1,
                ChipPlace::On(0),
                ChipPlace::On(0),
                means::binary(BinaryOperation::Subtract, input(1), input(0), one_float()),
                ChipPlace::On(0),
            ),
            small_unit(),
            small_sem(|x: real, y: real| x - y),
            small_reading(),
            ops,
        ),
{
    let p = small_program(
        1,
        ChipPlace::On(0),
        ChipPlace::On(0),
        means::binary(BinaryOperation::Subtract, input(1), input(0), one_float()),
        ChipPlace::On(0),
    );
    let (x, y, z) = (131u8, 129u8, 126u8);
    lemma_who(p);
    lemma_taken(p, x, y, true, 0, 0, 0);
    lemma_taken(p, x, y, true, 1, 0, 1);
    reveal(world);
    reveal(two);
    reveal(two_reals);
    lemma_left(p, x, y, z, true, 0);
    lemma_left(p, x, y, z, false, 0);
    lemma_placed(p, holding(x, y, 0));
    lemma_refused(p, ops, |x: real, y: real| x - y, x, y, z);
}

/// What a masked row keeps: `x` where its place comes before `y`, else 0.
spec fn masked(x: real, y: real) -> real {
    if x < y {
        x
    } else {
        0real
    }
}

/// **A mask off by one**: the program also keeps the place that is the bound itself.
proof fn a_mask_off_by_one_is_refused(ops: Seq<RegisteredSpecWire>)
    ensures
        ({
            let flag = Ty { element: Element::Bool, shape: one_float().shape };
            let zero = means::constant(crate::ir::Number::Int(0), one_float());
            let kept = means::compare(Order::Le, input(0), input(1), flag);
            !meets_unit(
                small_program(
                    1,
                    ChipPlace::On(0),
                    ChipPlace::On(0),
                    means::select(kept, input(0), zero, one_float()),
                    ChipPlace::On(0),
                ),
                small_unit(),
                small_sem(|x: real, y: real| masked(x, y)),
                small_reading(),
                ops,
            )
        }),
{
    let flag = Ty { element: Element::Bool, shape: one_float().shape };
    let zero = means::constant(crate::ir::Number::Int(0), one_float());
    let kept = means::compare(Order::Le, input(0), input(1), flag);
    let p = small_program(
        1,
        ChipPlace::On(0),
        ChipPlace::On(0),
        means::select(kept, input(0), zero, one_float()),
        ChipPlace::On(0),
    );
    let (x, y, z) = (131u8, 131u8, 131u8);
    lemma_who(p);
    lemma_taken(p, x, y, true, 0, 0, 0);
    lemma_taken(p, x, y, true, 1, 0, 1);
    reveal(world);
    reveal(select);
    reveal(compared);
    lemma_left(p, x, y, z, true, 0);
    lemma_left(p, x, y, z, false, 0);
    lemma_placed(p, holding(x, y, 0));
    lemma_refused(p, ops, |x: real, y: real| masked(x, y), x, y, z);
}

/// **A missing `all_reduce`**: each of two chips has one term, every chip has the result, and each
/// leaves its own term. The bytes may be those of any chip, so one chip's are enough to refuse it.
proof fn a_missing_sum_over_the_chips_is_refused(ops: Seq<RegisteredSpecWire>)
    ensures
        !meets_unit(
            small_program(2, ChipPlace::On(0), ChipPlace::On(1), input(0), ChipPlace::Everywhere),
            small_unit(),
            small_sem(|x: real, y: real| x + y),
            small_reading(),
            ops,
        ),
{
    let p = small_program(2, ChipPlace::On(0), ChipPlace::On(1), input(0), ChipPlace::Everywhere);
    let (x, y, z) = (131u8, 129u8, 131u8);
    lemma_who(p);
    lemma_taken(p, x, y, true, 0, 0, 0);
    reveal(world);
    lemma_left(p, x, y, z, true, 0);
    lemma_left(p, x, y, z, false, 0);
    lemma_placed(p, holding(x, y, 0));
    lemma_refused(p, ops, |x: real, y: real| x + y, x, y, z);
}

} // verus!
