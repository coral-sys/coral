//! **A place before the window that holds no number** (`the_line_leaves_out_one_request`): of two
//! requests with one row each, the first still lists a place before its window whose byte is no
//! number. The promise says nothing of the first one's row, though each number that its window
//! shows is one, and it speaks of the other one's as before.
#[cfg(verus_keep_ghost)]
use super::{requests::an_item_alone_is_its_request, wrong::*, *};
#[cfg(verus_keep_ghost)]
use crate::meaning::{requests::*, unit::*};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::item_isolation::item_takes_from;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{kernel_contract::*, memory::*};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, CodecId, OperatorSemantics, Scalar, Sem, Tensor};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::{lemma_last_is_reader, lemma_one_apart};
#[cfg(verus_keep_ghost)]
use crate::proofs::lists::goes_on_up_to_reader;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use vstd::prelude::*;

verus! {

/// `n`, with `a` for each item and `b` for each member.
spec fn by_member(n: int, a: int, b: int) -> Affine {
    Affine {
        linear: Linear {
            constant: n,
            terms: seq![(a, Var::Dim(DimId(0))), (b, Var::Dim(DimId(1)))],
            stride_terms: Seq::empty(),
        },
        words: Seq::empty(),
    }
}

/// Item `i` lists the places `2 * i` and `2 * i + 1`, and its window shows the second alone: member
/// `j` is place `2 * i + 1 + j`, which is listed from `1 + j == 0` on.
#[verifier::opaque]
spec fn windowed_view() -> View {
    let cell = Cell { buffer: BufferId(0), offset: by_member(1, 2, 1), dtype: DType { width: 1 } };
    View {
        rank: 3,
        bounds: seq![just(2), just(1), just(1)],
        guards: seq![by_member(1, 0, 1)],
        cells: seq![cell],
        write_units: seq![cell],
        codec: CodecId(0),
        lane: just(0),
    }
}

/// A node over the window, and one that goes on from it with the item's own row.
#[verifier::opaque]
spec fn windowed_unit() -> KernelContract {
    let goes_on = goes_on_up_to_reader((0, 0, just_term(2)));
    KernelContract {
        events: Seq::empty(),
        items: just_term(2),
        inputs: seq![port(windowed_view(), just_term(1))],
        body: seq![
            BodyNode { op: OpId(0), args: seq![Operand::Input(0)], len: just_term(1) },
            BodyNode { op: OpId(0), args: seq![goes_on], len: just_term(1) },
        ],
        outputs: Seq::empty(),
    }
}

/// Byte 0 is no number, and each other byte is one.
spec fn first_is_none() -> Mem {
    Mem {
        bytes: IMap::new(
            |a: Addr| true,
            |a: Addr|
                if a == here().base[BufferId(0)] {
                    255u8
                } else {
                    7u8
                },
        ),
    }
}

/// 255 is no number.
spec fn but_for_one() -> CodecEnv {
    CodecEnv {
        decode: |c: CodecId, lane: int, bs: Seq<Seq<u8>>|
            if bs[0][0] == 255u8 {
                Scalar::NonFinite
            } else {
                Scalar::Finite(bs[0][0] as real)
            },
        float: ISet::empty(),
    }
}

/// Such a term's value.
proof fn lemma_by_member(m: Mem, args: Args, pt: Point, (n, a, b): (int, int, int))
    requires
        pt.len() == 3,
    ensures
        eval_affine(m, args, pt, by_member(n, a, b)) == Some(n + a * pt[0] + b * pt[1]),
{
    let l = by_member(n, a, b).linear;
    assert(l.terms.len() == 2);
    reveal_with_fuel(sum_terms, 3);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// The element at a point of three coordinates, wherever its member stands.
proof fn lemma_there(m: Mem, pt: Point)
    requires
        pt.len() == 3 && m == first_is_none(),
    ensures
        port_scalar(but_for_one(), m, here(), windowed_unit().inputs[0], pt) == Some(
            if 1 + 2 * pt[0] + pt[1] == 0 {
                Scalar::NonFinite
            } else {
                Scalar::Finite(7real)
            },
        ),
        guards_hold(m, here(), pt, windowed_view().guards) <==> 0 <= 1 + pt[1],
{
    reveal(windowed_unit);
    reveal(windowed_view);
    let (v, args, base) = (windowed_view(), here(), here().base[BufferId(0)]);
    lemma_by_member(m, args, pt, (1, 2, 1));
    lemma_by_member(m, args, pt, (1, 0, 1));
    lemma_just(m, args, pt, 0);
    vstd::arithmetic::mul::lemma_mul_basics(pt[0]);
    vstd::arithmetic::mul::lemma_mul_basics(pt[1]);
    let at = addr_plus(base, 1 + 2 * pt[0] + pt[1]);
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(at));
    assert(addr_plus(at, 0) == at);
    assert(cell_value(m, args, pt, v.cells[0]) == Some(seq![m.bytes[at]])) by {
        assert(read_bytes(m, at, 1)->0 =~= seq![m.bytes[at]]);
    }
    assert(v.guards.len() == 1);
    assert(eval_affine(m, args, pt, v.guards[0]) == Some(1 + pt[1]));
}

/// The one port, its view and its nodes.
proof fn lemma_parts()
    ensures
        ({
            let (k, v) = (windowed_unit(), windowed_view());
            &&& k.inputs == seq![port(v, just_term(1))] && k.body.len() == 2
            &&& k.body[0].args == seq![Operand::Input(0)] && k.body[1].args == seq![
                goes_on_up_to_reader((0, 0, just_term(2))),
            ]
            &&& v.rank == 3 && v.bounds == seq![just(2), just(1), just(1)]
        }),
{
    reveal(windowed_unit);
    reveal(windowed_view);
}

/// Each item has one member of one number.
proof fn lemma_counted(m: Mem, args: Args, i: int)
    ensures
        member_count(m, args, windowed_unit().inputs[0], i) == 1,
        member_len(args, windowed_view(), i, 0) == 1,
{
    lemma_parts();
    lemma_no_pin();
    lemma_just(m, args, seq![i], 1);
    lemma_just(m, args, seq![i, 0int], 1);
}

/// Each item's one point is below the view's bounds.
proof fn lemma_in_the_box(m: Mem, args: Args, i: int)
    requires
        0 <= i < 2,
    ensures
        in_box(args, seq![i, 0int, 0int], 3, seq![just(2), just(1), just(1)]),
{
    let (pt, bounds) = (seq![i, 0int, 0int], seq![just(2), just(1), just(1)]);
    lemma_just(m, args, pt, 1);
    lemma_just(m, args, pt, 2);
    assert forall|d: int| 0 <= d < 3 implies match #[trigger] eval_linear(args, pt, bounds[d]) {
        Some(n) => 0 <= pt[d] < n,
        None => false,
    } by {
        assert(d == 0 || d == 1 || d == 2);
    }
}

/// And in the view.
proof fn lemma_in_the_view(m: Mem, i: int)
    requires
        m == first_is_none() && 0 <= i < 2,
    ensures
        point_ok(m, here(), windowed_view(), seq![i, 0int, 0int]),
{
    lemma_parts();
    lemma_in_the_box(m, here(), i);
    lemma_there(m, seq![i, 0int, 0int]);
}

/// It is a 7.
proof fn lemma_shown(m: Mem, i: int)
    requires
        m == first_is_none() && 0 <= i < 2,
    ensures
        elem_at(but_for_one(), m, here(), windowed_unit().inputs[0], i, 0, 0) == Some(
            Scalar::Finite(7real),
        ),
{
    let (args, v, pt) = (here(), windowed_view(), seq![i, 0int, 0int]);
    lemma_parts();
    lemma_there(m, pt);
    lemma_in_the_view(m, i);
    assert(elem_point(m, args, v, i, 0, 0) == Some(pt)) by {
        reveal(elem_point);
        reveal_with_fuel(first_point, 1);
    }
}

/// So the item's inputs are numbers.
proof fn lemma_shown_is_known(m: Mem, i: int)
    requires
        m == first_is_none() && 0 <= i < 2,
    ensures
        item_inputs(but_for_one(), m, here(), windowed_unit(), i) is Some,
{
    let (cx, args, k) = (but_for_one(), here(), windowed_unit());
    let p = k.inputs[0];
    lemma_parts();
    lemma_counted(m, args, i);
    lemma_shown(m, i);
    assert(member_tensor(cx, m, args, p, i, 0) is Some) by {
        assert forall|e: int| 0 <= e < 1 implies (#[trigger] elem_at(
            cx,
            m,
            args,
            p,
            i,
            0,
            e,
        )) matches Some(Scalar::Finite(_)) by {
            assert(e == 0);
        }
    }
    assert(port_tensors(cx, m, args, p, i) is Some) by {
        assert forall|j: int| 0 <= j < 1 implies (#[trigger] member_tensor(
            cx,
            m,
            args,
            p,
            i,
            j,
        )) is Some by {
            assert(j == 0);
        }
    }
    assert forall|q: int| 0 <= q < k.inputs.len() implies (#[trigger] port_tensors(
        cx,
        m,
        args,
        k.inputs[q],
        i,
    )) is Some by {
        assert(q == 0);
    }
}

/// No item takes from another.
proof fn lemma_takes_none(ev: UnitEvent, a: int, h: int)
    ensures
        !takes_from(windowed_unit(), ev, a, h),
{
    let k = windowed_unit();
    lemma_parts();
    lemma_no_pin();
    lemma_counted(entry(ev), ev.args, a);
    lemma_just(entry(ev), ev.args, seq![a], 2);
    assert(carry_eval(entry(ev), ev.args, k, 0, just_term(2), a) == Some(2int)) by {
        reveal(carry_eval);
    }
    lemma_last_is_reader(k, ev.args, entry(ev), (0, just_term(2)), a);
    lemma_one_apart(a, up_to_reader().every, 2, 1);
    if takes_from(k, ev, a, h) {
        reveal(takes_from);
        reveal(item_takes_from);
        let (b, n) = choose|b: int, n: int|
            0 <= b < k.body.len() && 0 <= n < k.body[b].args.len()
                && match #[trigger] k.body[b].args[n] {
                Operand::Carry { init, cont, .. } => (carry_eval(
                    entry(ev),
                    ev.args,
                    k,
                    init,
                    cont,
                    a,
                ) matches Some(v) && v >= 0) && h == a - 1,
                Operand::Extended { init, count, own, .. } => carry_eval(
                    entry(ev),
                    ev.args,
                    k,
                    init,
                    count,
                    a,
                ) matches Some(v) && carry_eval(
                    entry(ev),
                    ev.args,
                    k,
                    init,
                    own.last,
                    a,
                ) matches Some(last) && exists|j: int|
                    member_count(entry(ev), ev.args, k.inputs[init as int], a) <= j < v && h
                        == #[trigger] extended_item(last, own.every, v, j),
                Operand::Input(_) | Operand::Body(_) => false,
            };
        assert(n == 0 && (b == 0 || b == 1));
    }
}

/// Each item is a request of its own.
proof fn lemma_each_alone(ev: UnitEvent, i: int)
    ensures
        forall|j: int| #[trigger] rows_with(windowed_unit(), ev, i, j) <==> i == j,
{
    let k = windowed_unit();
    assert forall|a: int, h: int| !#[trigger] takes_from(k, ev, a, h) by {
        lemma_takes_none(ev, a, h);
    }
    assert forall|j: int| #[trigger] rows_with(k, ev, i, j) <==> i == j by {
        an_item_alone_is_its_request(k, ev, i, j);
    }
}

/// The operand of the second node goes on from the port.
proof fn lemma_goes_on()
    ensures
        goes_on_from(windowed_unit(), 0),
{
    let k = windowed_unit();
    lemma_parts();
    reveal(goes_on_from);
    assert(k.body[1].args[0] is Extended);
}

/// Item 0 lists a place without a number before its window.
proof fn lemma_first_is_asked(ev: UnitEvent)
    requires
        ev.args == here() && entry(ev) == first_is_none(),
    ensures
        !numbers_before_first(but_for_one(), windowed_unit(), ev, 0),
{
    let (k, m, args, v) = (windowed_unit(), entry(ev), ev.args, windowed_view());
    let pt = seq![0int, -1int, 0int];
    lemma_parts();
    lemma_goes_on();
    lemma_there(m, pt);
    lemma_just(m, args, pt, 1);
    lemma_just(m, args, pt, 2);
    assert(before_the_first(m, args, v, 0, pt)) by {
        reveal(before_the_first);
        assert forall|d: int|
            #![trigger eval_linear(args, pt, v.bounds[d])]
            0 <= d < v.rank && d != 1 implies (eval_linear(args, pt, v.bounds[d]) matches Some(n)
            && 0 <= pt[d] < n) by {
            assert(d == 0 || d == 2);
        }
    }
    reveal(numbers_before_first);
    assert(before_the_first(entry(ev), ev.args, k.inputs[0].view, 0, pt));
}

/// The place that item 1 lists before its window holds a number.
proof fn lemma_second_is_well(ev: UnitEvent)
    requires
        ev.args == here() && entry(ev) == first_is_none(),
    ensures
        numbers_before_first(but_for_one(), windowed_unit(), ev, 1),
{
    let k = windowed_unit();
    lemma_parts();
    reveal(numbers_before_first);
    assert forall|p: int, pt: Point|
        #![trigger before_the_first(entry(ev), ev.args, k.inputs[p].view, 1, pt)]
        0 <= p < k.inputs.len() && goes_on_from(k, p) && before_the_first(
            entry(ev),
            ev.args,
            k.inputs[p].view,
            1,
            pt,
        ) implies (port_scalar(but_for_one(), entry(ev), ev.args, k.inputs[p], pt) matches Some(
        Scalar::Finite(_),
    )) by {
        assert(p == 0);
        reveal(before_the_first);
        lemma_there(entry(ev), pt);
    }
}

/// **The promise leaves out the request whose window has such a place before it, and no other.**
/// The inputs of the row that it leaves out are numbers all the same: it is the new condition alone
/// that does.
proof fn the_line_leaves_out_one_request(sem: Sem, ev: UnitEvent)
    requires
        sem.codecs == but_for_one() && ev.args == here() && entry(ev) == first_is_none(),
    ensures
        item_inputs(sem.codecs, entry(ev), ev.args, windowed_unit(), 0) is Some,
        !rows_of_request_whole(sem, windowed_unit(), ev, 0),
        rows_of_request_whole(sem, windowed_unit(), ev, 1),
{
    let k = windowed_unit();
    lemma_shown_is_known(entry(ev), 0);
    lemma_shown_is_known(entry(ev), 1);
    lemma_each_alone(ev, 0);
    lemma_each_alone(ev, 1);
    lemma_first_is_asked(ev);
    lemma_second_is_well(ev);
    assert(mirrors_agree(sem.codecs, k, ev, 1)) by {
        lemma_parts();
    }
    reveal(rows_of_request_whole);
    assert(rows_with(k, ev, 0, 0));
}

} // verus!
