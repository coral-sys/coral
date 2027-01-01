//! **A port over a store of states shows the one that a row's request starts from** (`check_view`):
//! row `t` of request `r` has one member where `has[r]` is 1, the whole unit `from[r]` of the
//! store, and none where it is 0 (`shows_state`). And the sum by which a row goes on from the one
//! before is not negative just where the row is not its request's first (`goes_on`).
//!
//! The view's points are `[row, member, number, request]`, one member a row. Its conditions are
//! that the row is one of the request, that the request has a state, and that its unit is one of
//! the store, which the contract's facts say of every request. The pin asks the first alone.
use super::super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::super::attended::said::{lemma_guards_at, says_sum, word, Times};
use super::super::attended::said::{is_sum, same_guards, Sum};
#[cfg(verus_keep_ghost)]
use super::super::attended::step::{lemma_of, nothing, rows_stand};
use super::super::attended::step::{of, so_often, sum};
#[cfg(verus_keep_ghost)]
use super::super::attended::tables::{lemma_one_on, lemma_rise};
use super::super::bytes::named::Lies;
use super::super::paged::names_row_alone;
use super::super::pool::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::{Flat, coordinate, lemma_factors, lemma_param, lemma_simple, param_sum};
use super::super::ports::has_format;
#[cfg(verus_keep_ghost)]
use super::super::tables::reads_codecs;
use super::facts::StatesSeen;
#[cfg(verus_keep_ghost)]
use super::facts::{has_or_not, states_fit, units_named};
use crate::compose::dense::rows::is_always;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::lemma_view_parts;
use crate::compose::formats::bytes;
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::ByteReading, num::width, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::paged_view::{lemma_found_is, lemma_one_deeper};
use coral_plan_schema::data::{AffineWire, PinWire, PortWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_associative, lemma_mul_is_commutative, lemma_mul_is_distributive_add_other_way,
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

// ---------------------------------------------------------------- The store
/// A store of states as a contract reads it: units of so many numbers, one behind the other.
#[derive(Clone, Copy, Debug)]
pub(crate) struct StoreSeen {
    /// Where it lies.
    pub at: Lies,
    /// The format of its numbers.
    pub format: Element,
    /// Numbers of a unit.
    pub numbers: u64,
}

impl StoreSeen {
    /// Bytes of a unit.
    pub(crate) open spec fn unit(self) -> int {
        self.numbers * width(self.format)
    }
}

/// Row `i` lies between the first rows of request `r` and of the next one.
pub(crate) open spec fn in_rows(t: StatesSeen, m: Mem, args: Args, i: int, r: int) -> bool {
    t.first(m, args, r)->0 <= i < t.first(m, args, r + 1)->0
}

/// The launch's tables are as the contract says.
pub(crate) open spec fn stands(t: StatesSeen, m: Mem, args: Args) -> bool {
    &&& t.has_numbers(args) && states_fit(t, m, args) && 0 <= t.on(args) <= t.requests < i64::MAX
}

/// **What the port shows a row of request `r`**: one member or none, by `has[r]`, and number `e` of
/// it at its place in unit `from[r]`.
#[verifier::opaque]
pub(crate) open spec fn shows_state(p: Port, rd: ByteReading, t: StatesSeen, s: StoreSeen) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.cells.len() == 1 && v.cells[0].buffer == s.at.array().buffer
    &&& v.cells[0].dtype.width == width(s.format) && v.codec == (rd.codec)(s.format)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|args: Args, i: int, j: int| #[trigger] member_len(args, v, i, j) == s.numbers
    &&& forall|m: Mem, args: Args, i: int, r: int|
        #![trigger in_rows(t, m, args, i, r), member_count(m, args, p, i)]
        stands(t, m, args) && 0 <= i < t.live(args) && 0 <= r < t.on(args) && in_rows(
            t,
            m,
            args,
            i,
            r,
        ) ==> member_count(m, args, p, i) == t.state(m, args, r)->0
    &&& forall|m: Mem, args: Args, i: int, r: int, e: int|
        #![trigger in_rows(t, m, args, i, r), elem_point(m, args, v, i, 0, e)]
        stands(t, m, args) && 0 <= i < t.live(args) && 0 <= r < t.on(args) && in_rows(
            t,
            m,
            args,
            i,
            r,
        ) && t.state(m, args, r) == Some(1int) && 0 <= e < s.numbers ==> (elem_point(
            m,
            args,
            v,
            i,
            0,
            e,
        ) matches Some(pt) && eval_affine(m, args, pt, v.cells[0].offset) == Some(
            s.at.array().start + (t.source(m, args, r)->0 * s.numbers + e) * width(s.format),
        ))
}

/// **The sum by which a row goes on**, with port `p`'s pin: how many rows of its request stand
/// before it in this step, less one.
#[verifier::opaque]
pub(crate) open spec fn goes_on(k: KernelContract, p: nat, cont: Affine, t: StatesSeen) -> bool {
    forall|m: Mem, args: Args, i: int, r: int|
        #![trigger in_rows(t, m, args, i, r), carry_eval(m, args, k, p, cont, i)]
        stands(t, m, args) && 0 <= r < t.on(args) && in_rows(t, m, args, i, r) ==> carry_eval(
            m,
            args,
            k,
            p,
            cont,
            i,
        ) == Some(i - t.first(m, args, r)->0 - 1)
}

// ---------------------------------------------------------------- The sums at a point
/// Request `r + more`, as an index at a point `[row, member, number, r]`.
pub(crate) open spec fn by_request(more: int) -> Flat {
    Flat { constant: more as i64, d3: 1, ..nothing() }
}

/// `constant + own * row + times * table[r + more]`.
pub(crate) open spec fn request_sum(
    at: Lies,
    (constant, own, times, more): (int, int, int, int),
) -> Sum {
    Sum {
        flat: Flat { constant: constant as i64, d0: own as i64, ..nothing() },
        a: Some(Times { times: times as i64, at, index: by_request(more) }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// One as data.
pub(crate) fn of_request(at: Lies, (constant, own, times, more): (i64, i64, i64, i64)) -> (r: Sum)
    ensures
        r == request_sum(at, (constant as int, own as int, times as int, more as int)),
{
    sum(of(constant, own, 0, 0, 0), so_often(times, at, of(more, 0, 0, 0, 1)), None, None)
}

/// `x`, less than nothing by it, or nothing: a product by 1, -1 or 0, without one.
pub(crate) open spec fn once(sign: int, x: int) -> int {
    if sign == 1 {
        x
    } else if sign == -1 {
        -x
    } else {
        0
    }
}

/// Its value, where the word is there.
pub(crate) proof fn lemma_request_sum(
    at: Lies,
    (constant, own, times, more): (int, int, int, int),
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        pt.len() == 4 && (more == 0 || more == 1),
        i64::MIN <= constant <= i64::MAX && -1 <= own <= 1 && (times == 1 || times == -1),
        word(at.array(), m, args, pt[3] + more) is Some,
    ensures
        request_sum(at, (constant, own, times, more)).at(m, args, pt) == Some(
            constant + once(own, pt[0]) + once(times, word(at.array(), m, args, pt[3] + more)->0),
        ),
{
    let s = request_sum(at, (constant, own, times, more));
    lemma_of(s.flat, args, pt);
    lemma_of(by_request(more), args, pt);
    lemma_simple(own, pt[0]);
    lemma_simple(times, word(at.array(), m, args, pt[3] + more)->0);
    assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 3) == pt[3]);
}

/// The row is not before the request's first, and before the next one's.
pub(crate) open spec fn row_guards(t: StatesSeen) -> Seq<Sum> {
    seq![request_sum(t.starts, (0, 1, -1, 0)), request_sum(t.starts, (-1, -1, 1, 1))]
}

/// The request has a state, and its unit is one of the store.
pub(crate) open spec fn state_guards(t: StatesSeen) -> Seq<Sum> {
    seq![
        request_sum(t.has, (-1, 0, 1, 0)),
        request_sum(t.from, (0, 0, 1, 0)),
        request_sum(t.from, (t.units - 1, 0, -1, 0)),
    ]
}

/// The two sums that a row is held against, where the table has both words.
proof fn lemma_between(at: Lies, m: Mem, args: Args, pt: Point, (from, to): (int, int))
    requires
        pt.len() == 4 && word(at.array(), m, args, pt[3]) == Some(from),
        word(at.array(), m, args, pt[3] + 1) == Some(to),
    ensures
        request_sum(at, (0, 1, -1, 0)).at(m, args, pt) == Some(pt[0] - from),
        request_sum(at, (-1, -1, 1, 1)).at(m, args, pt) == Some(to - 1 - pt[0]),
{
    lemma_from(at, m, args, pt, from);
    lemma_request_sum(at, (-1, -1, 1, 1), m, args, pt);
}

/// The first of them.
proof fn lemma_from(at: Lies, m: Mem, args: Args, pt: Point, from: int)
    requires
        pt.len() == 4 && word(at.array(), m, args, pt[3]) == Some(from),
    ensures
        request_sum(at, (0, 1, -1, 0)).at(m, args, pt) == Some(pt[0] - from),
{
    assert(pt[3] + 0 == pt[3]);
    lemma_request_sum(at, (0, 1, -1, 0), m, args, pt);
}

/// A request that the tables have has its first row, and the next one's.
proof fn lemma_has_rows(t: StatesSeen, m: Mem, args: Args, r: int)
    requires
        stands(t, m, args) && 0 <= r < t.requests,
    ensures
        t.first(m, args, r) is Some && t.first(m, args, r + 1) is Some,
{
    assert(rows_stand(t.runs(), m, args)) by {
        reveal(states_fit);
    }
    lemma_one_on(t.runs(), m, args, r);
}

/// Whether the request has a state, and its unit.
proof fn lemma_state_known(t: StatesSeen, m: Mem, args: Args, r: int)
    requires
        stands(t, m, args) && 0 <= r < t.requests,
    ensures
        t.state(m, args, r) matches Some(h) && 0 <= h <= 1,
        t.source(m, args, r) matches Some(u) && 0 <= u < t.units,
{
    reveal(states_fit);
    assert(t.state(m, args, r) is Some && 0 <= t.state(m, args, r)->0 <= 1) by {
        reveal(has_or_not);
    }
    assert(t.source(m, args, r) is Some && 0 <= t.source(m, args, r)->0 < t.units) by {
        reveal(units_named);
        assert(word(t.from.array(), m, args, r) is Some);
    }
}

/// What they say of a request that the tables have.
pub(crate) proof fn lemma_row_guards(t: StatesSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests,
    ensures
        ({
            let gs = row_guards(t);
            &&& gs[0].at(m, args, pt) == Some(pt[0] - t.first(m, args, pt[3])->0)
            &&& gs[1].at(m, args, pt) == Some(t.first(m, args, pt[3] + 1)->0 - 1 - pt[0])
        }),
{
    hide(Sum::at);
    lemma_has_rows(t, m, args, pt[3]);
    let (from, to) = (t.first(m, args, pt[3])->0, t.first(m, args, pt[3] + 1)->0);
    lemma_between(t.starts, m, args, pt, (from, to));
}

/// And of its state.
proof fn lemma_state_guards(t: StatesSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests,
        0 < t.units < i64::MAX,
    ensures
        ({
            let gs = state_guards(t);
            &&& gs[0].at(m, args, pt) == Some(t.state(m, args, pt[3])->0 - 1)
            &&& gs[1].at(m, args, pt) matches Some(a) && 0 <= a
            &&& gs[2].at(m, args, pt) matches Some(b) && 0 <= b
            &&& t.state(m, args, pt[3]) matches Some(h) && 0 <= h <= 1
            &&& t.source(m, args, pt[3]) is Some
        }),
{
    hide(Sum::at);
    lemma_state_known(t, m, args, pt[3]);
    lemma_request_sum(t.has, (-1, 0, 1, 0), m, args, pt);
    lemma_request_sum(t.from, (0, 0, 1, 0), m, args, pt);
    lemma_request_sum(t.from, (t.units - 1, 0, -1, 0), m, args, pt);
}

// ---------------------------------------------------------------- The pin
/// **The port's pin**: over the live requests, the one that a row is of.
#[verifier::opaque]
pub(crate) open spec fn pins_row(pin: PinRef, t: StatesSeen) -> bool {
    pin.get() matches Some(c) && (forall|args: Args|
        t.has_numbers(args) ==> (#[trigger] eval_linear(args, Seq::empty(), c.count)) == Some(
            t.on(args),
        )) && (forall|m: Mem, args: Args, i: int, r: int|
        stands(t, m, args) && 0 <= r < t.requests ==> (#[trigger] pin_hit(m, args, c, i, r)
            <==> in_rows(t, m, args, i, r)))
}

/// Two requests that a row lies in are one.
pub(crate) proof fn lemma_one_run(t: StatesSeen, m: Mem, args: Args, i: int, a: int, b: int)
    requires
        stands(t, m, args),
        0 <= a < t.requests && 0 <= b < t.requests,
        in_rows(t, m, args, i, a) && in_rows(t, m, args, i, b),
    ensures
        a == b,
{
    assert(rows_stand(t.runs(), m, args)) by {
        reveal(states_fit);
    }
    if a < b {
        lemma_rise(t.runs(), m, args, a + 1, b);
    } else if b < a {
        lemma_rise(t.runs(), m, args, b + 1, a);
    }
}

/// The pin's hits below `n` are the row's request, once `n` is past it.
proof fn lemma_hits(pin: PinRef, t: StatesSeen, m: Mem, args: Args, i: int, r: int, n: nat)
    requires
        pins_row(pin, t) && stands(t, m, args),
        0 <= r < t.requests && in_rows(t, m, args, i, r) && n <= t.requests,
    ensures
        pin_hits(m, args, pin.get()->0, i, n) == (if r < n {
            seq![r]
        } else {
            Seq::empty()
        }),
    decreases n,
{
    if n > 0 {
        lemma_hits(pin, t, m, args, i, r, (n - 1) as nat);
        assert(pin_hit(m, args, pin.get()->0, i, n - 1) <==> in_rows(t, m, args, i, n - 1)) by {
            reveal(pins_row);
        }
        if in_rows(t, m, args, i, n - 1) {
            lemma_one_run(t, m, args, i, r, n - 1);
            assert(Seq::<int>::empty().push(r) =~= seq![r]);
        }
    }
}

/// The sum of a contract is this one at each point of a row and its request, and names no other
/// coordinate.
pub(crate) open spec fn is_pinned_sum(a: AffineWire, s: Sum) -> bool {
    affine_pinned(read_affine(a), 1) && says_sum(a, 4, s)
}

/// The pin names the row's own request.
proof fn lemma_pin_names(pin: PinRef, t: StatesSeen, m: Mem, args: Args, (i, r): (int, int))
    requires
        pins_row(pin, t) && stands(t, m, args),
        0 <= r < t.on(args) && in_rows(t, m, args, i, r),
    ensures
        pin.get() is Some && pinned_at(m, args, pin.get()->0, i) == Some(r),
{
    let n = t.on(args);
    assert(pin.get() is Some && pin_count(args, pin.get()->0) == n) by {
        reveal(pins_row);
    }
    lemma_hits(pin, t, m, args, i, r, n as nat);
    assert(pin_count(args, pin.get()->0) == n as nat);
    let hits = pin_hits(m, args, pin.get()->0, i, pin_count(args, pin.get()->0));
    assert(hits == seq![r] && hits.len() == 1 && hits[0] == r);
    assert(pinned_at(m, args, pin.get()->0, i) == Some(r)) by {
        reveal(pinned_at);
    }
}

/// A term of a row under a pin has its value at the row and the request that it is pinned to.
proof fn lemma_term_under(m: Mem, args: Args, pin: PinRef, (i, r): (int, int), a: Affine)
    requires
        pin.get() is Some && pinned_at(m, args, pin.get()->0, i) == Some(r) && affine_pinned(a, 1),
    ensures
        pin_eval(m, args, pin, seq![i], a) == eval_affine(m, args, pin_point(i, 0, r), a),
{
}

/// Under the pin it has the value of the row's own request.
proof fn lemma_pinned_value(
    pin: PinRef,
    (a, s): (AffineWire, Sum),
    t: StatesSeen,
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        pins_row(pin, t) && is_pinned_sum(a, s) && stands(t, m, args),
        0 <= r < t.on(args) && in_rows(t, m, args, i, r),
    ensures
        pin_eval(m, args, pin, seq![i], read_affine(a)) == s.at(m, args, pin_point(i, 0, r)),
{
    hide(Sum::at);
    lemma_pin_names(pin, t, m, args, (i, r));
    lemma_term_under(m, args, pin, (i, r), read_affine(a));
    lemma_said_at(a, s, m, args, pin_point(i, 0, r));
}

/// Two guards hold just where both their values are 0 or more.
proof fn lemma_both_hold(gs: Seq<Affine>, m: Mem, args: Args, pt: Point, (a, b): (int, int))
    requires
        gs.len() == 2,
        eval_affine(m, args, pt, gs[0]) == Some(a) && eval_affine(m, args, pt, gs[1]) == Some(b),
    ensures
        guards_hold(m, args, pt, gs) <==> 0 <= a && 0 <= b,
{
    if 0 <= a && 0 <= b {
        assert forall|k: int| 0 <= k < gs.len() implies match #[trigger] eval_affine(
            m,
            args,
            pt,
            gs[k],
        ) {
            Some(g) => g >= 0,
            None => false,
        } by {
            assert(k == 0 || k == 1);
        }
    }
}

/// What the pin's guards are at a point of a request that the tables have.
proof fn lemma_guard_values(pin: PinWire, t: StatesSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests,
        pin.guards@.len() == 2,
        forall|k: int| 0 <= k < 2 ==> says_sum(#[trigger] pin.guards@[k], 4, row_guards(t)[k]),
    ensures
        ({
            let gs = read_affines(pin.guards@);
            &&& gs.len() == 2
            &&& eval_affine(m, args, pt, gs[0]) == Some(pt[0] - t.first(m, args, pt[3])->0)
            &&& eval_affine(m, args, pt, gs[1]) == Some(t.first(m, args, pt[3] + 1)->0 - 1 - pt[0])
        }),
{
    let own = row_guards(t);
    lemma_guards_at(pin.guards@, 4, own, m, args, pt);
    lemma_row_guards(t, m, args, pt);
}

/// The pin hits request `r` just where the row lies in it, if its guards are the two sums.
proof fn lemma_hit(pin: PinWire, t: StatesSeen, m: Mem, args: Args, (i, r): (int, int))
    requires
        stands(t, m, args) && 0 <= r < t.requests && pin.guards@.len() == 2,
        forall|k: int| 0 <= k < 2 ==> says_sum(#[trigger] pin.guards@[k], 4, row_guards(t)[k]),
    ensures
        pin_hit(
            m,
            args,
            Pin { guards: read_affines(pin.guards@), count: read_linear(pin.count) },
            i,
            r,
        ) <==> in_rows(t, m, args, i, r),
{
    let (pt, guards) = (pin_point(i, 0, r), read_affines(pin.guards@));
    assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
    lemma_has_rows(t, m, args, r);
    lemma_guard_values(pin, t, m, args, pt);
    let (from, to) = (t.first(m, args, r)->0, t.first(m, args, r + 1)->0);
    lemma_both_hold(guards, m, args, pt, (i - from, to - 1 - i));
}

/// The port's pin is the row's request.
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn check_pin(pin: &PinWire, t: &StatesSeen) -> (r: Result<(), No>)
    ensures
        r is Ok ==> pins_row(read_pin(Some(*pin)), *t),
{
    match is_param(&pin.count) {
        Some(p) if p == t.served => {},
        _ => return Err("a pin over other requests than the live ones"),
    }
    let mut own = Vec::new();
    own.push(of_request(t.starts, (0, 1, -1, 0)));
    own.push(of_request(t.starts, (-1, -1, 1, 1)));
    if !same_guards(&pin.guards, 4, &own) {
        return Err("a pin that does not ask that the row is one of the request");
    }
    proof {
        assert(own@ =~= row_guards(*t));
        let p = Pin { guards: read_affines(pin.guards@), count: read_linear(pin.count) };
        lemma_pinned(p);
        assert(read_pin(Some(*pin)).get() == Some(p));
        assert forall|args: Args| t.has_numbers(args) implies (#[trigger] eval_linear(
            args,
            Seq::empty(),
            p.count,
        )) == Some(t.on(args)) by {
            lemma_param(t.served, args, Seq::empty());
        }
        assert forall|m: Mem, args: Args, i: int, r: int|
            stands(*t, m, args) && 0 <= r < t.requests implies (#[trigger] pin_hit(m, args, p, i, r)
            <==> in_rows(*t, m, args, i, r)) by {
            lemma_hit(*pin, *t, m, args, (i, r));
        }
        reveal(pins_row);
    }
    Ok(())
}

/// Whether a sum is the one asked for, and names the row and the pinned request alone.
fn is_pinned(a: &AffineWire, s: &Sum) -> (r: bool)
    ensures
        r ==> is_pinned_sum(*a, *s),
{
    if !is_sum(a, 4, s) || !names_row_alone(&a.linear) {
        return false;
    }
    let mut i = 0;
    while i < a.words.len()
        invariant
            i <= a.words.len(),
            forall|n: int|
                0 <= n < i ==> linear_pinned(read_linear((#[trigger] a.words@[n]).1.index), 1),
        decreases a.words.len() - i,
    {
        if !names_row_alone(&a.words[i].1.index) {
            return false;
        }
        i += 1;
    }
    proof {
        let ws = read_affine(*a).words;
        assert forall|n: int| 0 <= n < ws.len() implies linear_pinned(
            (#[trigger] ws[n]).1.index,
            1,
        ) by {
            assert(ws[n] == (a.words@[n].0 as int, read_word(a.words@[n].1)));
        }
    }
    true
}

// ---------------------------------------------------------------- The view
/// **The view's bounds, guards and place**, each by its value: at a point `[i, j, e, r]` the guards
/// say that row `i` is of request `r` and that `r` has a state; and the cell is number `e` of the
/// unit that it starts from.
#[verifier::opaque]
pub(crate) open spec fn state_view(p: Port, rd: ByteReading, t: StatesSeen, s: StoreSeen) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.rank == 4 && v.bounds.len() == 4
    &&& v.cells.len() == 1 && v.cells[0].buffer == s.at.array().buffer
    &&& v.cells[0].dtype.width == width(s.format) && v.codec == (rd.codec)(s.format)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|args: Args, pt: Point|
        t.has_numbers(args) ==> (#[trigger] eval_linear(args, pt, v.bounds[0])) == Some(
            t.live(args),
        )
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(1int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(s.numbers as int)
    &&& forall|args: Args, pt: Point|
        t.has_numbers(args) ==> (#[trigger] eval_linear(args, pt, v.bounds[3])) == Some(t.on(args))
    &&& forall|m: Mem, args: Args, pt: Point|
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests ==> (#[trigger] guards_hold(
            m,
            args,
            pt,
            v.guards,
        ) <==> in_rows(t, m, args, pt[0], pt[3]) && t.state(m, args, pt[3]) == Some(1int))
    &&& forall|m: Mem, args: Args, pt: Point|
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests ==> (#[trigger] eval_affine(
            m,
            args,
            pt,
            v.cells[0].offset,
        )) == Some(
            s.at.array().start + (t.source(m, args, pt[3])->0 * s.numbers + pt[2]) * width(
                s.format,
            ),
        )
}

/// The view's bounds at a point.
proof fn lemma_bounds(p: Port, rd: ByteReading, t: StatesSeen, s: StoreSeen, args: Args, pt: Point)
    requires
        state_view(p, rd, t, s) && t.has_numbers(args),
    ensures
        p.view.rank == 4 && p.view.bounds.len() == 4,
        eval_linear(args, pt, p.view.bounds[0]) == Some(t.live(args)),
        eval_linear(args, pt, p.view.bounds[1]) == Some(1int),
        eval_linear(args, pt, p.view.bounds[2]) == Some(s.numbers as int),
        eval_linear(args, pt, p.view.bounds[3]) == Some(t.on(args)),
{
    reveal(state_view);
}

/// The search for number `e` of a row's state finds its one point.
proof fn lemma_finds(
    p: Port,
    rd: ByteReading,
    (t, s): (StatesSeen, StoreSeen),
    m: Mem,
    args: Args,
    (i, r, e): (int, int, int),
)
    requires
        state_view(p, rd, t, s) && stands(t, m, args),
        0 <= i < t.live(args) && 0 <= r < t.on(args) && in_rows(t, m, args, i, r),
        t.state(m, args, r) == Some(1int) && 0 <= e < s.numbers,
    ensures
        elem_point(m, args, p.view, i, 0, e) == Some(seq![i, 0, e, r]),
{
    hide(eval_linear);
    let (v, head, pt) = (p.view, seq![i, 0, e], seq![i, 0, e, r]);
    lemma_bounds(p, rd, t, s, args, pt);
    lemma_bounds(p, rd, t, s, args, head);
    assert(guards_hold(m, args, pt, v.guards)) by {
        reveal(state_view);
    }
    assert(in_box(args, pt, v.rank, v.bounds)) by {
        assert forall|d: int| 0 <= d < v.rank implies (#[trigger] eval_linear(
            args,
            pt,
            v.bounds[d],
        ) matches Some(n) && 0 <= pt[d] < n) by {
            assert(d == 0 || d == 1 || d == 2 || d == 3);
        }
    }
    assert(head.push(r) =~= pt);
    assert(first_point(m, args, v, pt) == Some(pt));
    lemma_one_deeper(m, args, v, head, r);
    lemma_found_is(m, args, v, head);
    let found = first_point(m, args, v, head)->0;
    assert(found[0] == head[0] && found[1] == head[1] && found[2] == head[2]);
    assert(point_ok(m, args, v, found) && found.len() == 4);
    lemma_bounds(p, rd, t, s, args, found);
    assert(eval_linear(args, found, v.bounds[3]) matches Some(n) && 0 <= found[3] < n);
    assert(in_rows(t, m, args, i, found[3])) by {
        reveal(state_view);
    }
    lemma_one_run(t, m, args, i, r, found[3]);
    assert(found =~= pt);
    reveal(elem_point);
}

/// The members: as many as `has` says.
pub(crate) open spec fn members_sum(t: StatesSeen) -> Sum {
    request_sum(t.has, (0, 0, 1, 0))
}

/// Where a number of a row's state stands.
spec fn state_place(t: StatesSeen, s: StoreSeen, m: Mem, args: Args, r: int, e: int) -> int {
    s.at.array().start + (t.source(m, args, r)->0 * s.numbers + e) * width(s.format)
}

/// The value under the pin of a sum with one word of the row's request.
proof fn lemma_pinned_request(
    pin: PinRef,
    (a, at): (AffineWire, Lies),
    (constant, own, times): (int, int, int),
    t: StatesSeen,
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        pins_row(pin, t) && stands(t, m, args) && 0 <= r < t.on(args) && in_rows(t, m, args, i, r),
        is_pinned_sum(a, request_sum(at, (constant, own, times, 0))),
        i64::MIN <= constant <= i64::MAX && -1 <= own <= 1 && (times == 1 || times == -1),
        word(at.array(), m, args, r) is Some,
    ensures
        pin_eval(m, args, pin, seq![i], read_affine(a)) == Some(
            constant + once(own, i) + once(times, word(at.array(), m, args, r)->0),
        ),
{
    let pt = pin_point(i, 0, r);
    assert(pt.len() == 4 && pt[0] == i && pt[3] == r);
    lemma_pinned_value(pin, (a, request_sum(at, (constant, own, times, 0))), t, m, args, (i, r));
    lemma_request_sum(at, (constant, own, times, 0), m, args, pt);
}

/// The view's cell at a point.
proof fn lemma_cell_place(
    p: Port,
    rd: ByteReading,
    (t, s): (StatesSeen, StoreSeen),
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        state_view(p, rd, t, s) && stands(t, m, args),
        pt.len() == 4 && 0 <= pt[3] < t.requests,
    ensures
        eval_affine(m, args, pt, p.view.cells[0].offset) == Some(
            state_place(t, s, m, args, pt[3], pt[2]),
        ),
{
    reveal(state_view);
}

/// How many states a row is shown.
proof fn lemma_shown_count(
    p: Port,
    members: AffineWire,
    t: StatesSeen,
    m: Mem,
    args: Args,
    (i, r): (int, int),
)
    requires
        pins_row(p.pin, t) && is_pinned_sum(members, members_sum(t)) && stands(t, m, args),
        p.members == read_affine(members) && 0 < t.units < i64::MAX,
        0 <= r < t.on(args) && in_rows(t, m, args, i, r),
    ensures
        member_count(m, args, p, i) == t.state(m, args, r)->0,
{
    assert(t.state(m, args, r) is Some) by {
        reveal(states_fit);
        reveal(has_or_not);
    }
    lemma_pinned_request(p.pin, (members, t.has), (0, 0, 1), t, m, args, (i, r));
}

/// **The view shows the state that a row's request starts from.**
proof fn lemma_view_shows(port: PortWire, rd: ByteReading, t: StatesSeen, s: StoreSeen)
    requires
        state_view(read_port(port), rd, t, s) && 0 < t.units < i64::MAX,
        pins_row(read_port(port).pin, t) && is_pinned_sum(port.members, members_sum(t)),
        read_port(port).members == read_affine(port.members),
    ensures
        shows_state(read_port(port), rd, t, s),
{
    let p = read_port(port);
    let v = p.view;
    assert forall|m: Mem, args: Args, i: int, r: int|
        #![trigger in_rows(t, m, args, i, r), member_count(m, args, p, i)]
        stands(t, m, args) && 0 <= i < t.live(args) && 0 <= r < t.on(args) && in_rows(
            t,
            m,
            args,
            i,
            r,
        ) implies member_count(m, args, p, i) == t.state(m, args, r)->0 by {
        lemma_shown_count(p, port.members, t, m, args, (i, r));
    }
    assert forall|m: Mem, args: Args, i: int, r: int, e: int|
        #![trigger in_rows(t, m, args, i, r), elem_point(m, args, v, i, 0, e)]
        stands(t, m, args) && 0 <= i < t.live(args) && 0 <= r < t.on(args) && in_rows(
            t,
            m,
            args,
            i,
            r,
        ) && t.state(m, args, r) == Some(1int) && 0 <= e < s.numbers implies (elem_point(
        m,
        args,
        v,
        i,
        0,
        e,
    ) matches Some(pt) && eval_affine(m, args, pt, v.cells[0].offset) == Some(
        state_place(t, s, m, args, r, e),
    )) by {
        lemma_finds(p, rd, (t, s), m, args, (i, r, e));
        lemma_cell_place(p, rd, (t, s), m, args, seq![i, 0, e, r]);
    }
    lemma_view_plain(p, rd, t, s);
    reveal(shows_state);
}

/// What of the view no launch decides.
proof fn lemma_view_plain(p: Port, rd: ByteReading, t: StatesSeen, s: StoreSeen)
    requires
        state_view(p, rd, t, s),
    ensures
        p.zero.len() == 0 && p.view.cells.len() == 1,
        p.view.cells[0].buffer == s.at.array().buffer,
        p.view.cells[0].dtype.width == width(s.format) && p.view.codec == (rd.codec)(s.format),
        forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, p.view.lane)) == Some(0int),
        forall|args: Args, i: int, j: int| #[trigger] member_len(args, p.view, i, j) == s.numbers,
{
    reveal(state_view);
}

/// The place of a number of a unit, as a contract writes it: a factor for the unit, and one for the
/// number.
pub(crate) open spec fn place_sum(t: StatesSeen, s: StoreSeen) -> Sum {
    Sum {
        flat: Flat { constant: s.at.first, d2: width(s.format) as i64, ..nothing() },
        a: Some(Times { times: s.unit() as i64, at: t.from, index: by_request(0) }),
        b: None,
        c: None,
        d: None,
        e: None,
    }
}

/// Its value at a point.
proof fn lemma_place(t: StatesSeen, s: StoreSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests && 0 < t.units < i64::MAX,
        s.unit() <= i64::MAX && width(s.format) <= 8,
    ensures
        place_sum(t, s).at(m, args, pt) == Some(
            s.at.array().start + (t.source(m, args, pt[3])->0 * s.numbers + pt[2]) * width(
                s.format,
            ),
        ),
{
    let (sum, wide, u) = (place_sum(t, s), width(s.format) as int, t.source(m, args, pt[3])->0);
    lemma_state_known(t, m, args, pt[3]);
    lemma_of(sum.flat, args, pt);
    lemma_of(by_request(0), args, pt);
    assert(coordinate(pt, 2) == pt[2] && coordinate(pt, 3) == pt[3]);
    assert(0 <= s.unit()) by {
        vstd::arithmetic::mul::lemma_mul_nonnegative(s.numbers as int, wide);
    }
    lemma_in_bytes(u, s.numbers as int, wide, pt[2]);
}

/// Number `e` of unit `u`, in bytes.
proof fn lemma_in_bytes(u: int, numbers: int, wide: int, e: int)
    ensures
        (numbers * wide) * u + wide * e == (u * numbers + e) * wide,
{
    lemma_mul_is_distributive_add_other_way(wide, u * numbers, e);
    lemma_mul_is_associative(u, numbers, wide);
    lemma_mul_is_commutative(u, numbers * wide);
    lemma_mul_is_commutative(wide, e);
}

/// The view is that of the state which a row's request starts from (`state_view`).
#[allow(clippy::vec_init_then_push, reason = "Verus takes no list literal of a Vec here")]
fn check_view(asked: Asked<'_>, port: &PortWire, t: &StatesSeen, s: &StoreSeen) -> (r: Result<
    (),
    No,
>)
    requires
        0 < t.units < i64::MAX,
    ensures
        r is Ok ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> state_view(read_port(*port), rd, *t, *s),
{
    let v = &port.view;
    if !port.zero.is_empty() || v.rank != 4 || v.bounds.len() != 4 || v.cells.len() != 1 {
        return Err("a port over a store of states with a view of another form");
    }
    let c = &v.cells[0];
    if c.buffer.0 != s.at.buffer.0 {
        return Err("a port that reads another store of states");
    }
    let wide = bytes(s.format);
    if c.width != wide || !has_format(asked, v, s.format) || !is_always(&v.lane, 0) {
        return Err("a port over a store of states with numbers of another format");
    }
    let (Some(rows), Some(served)) = (is_param(&v.bounds[0]), is_param(&v.bounds[3])) else {
        return Err("a port over a store of states with other rows or requests");
    };
    if rows != t.rows || served != t.served {
        return Err("a port over a store of states with other rows or requests");
    }
    let Some(unit) = s.numbers.checked_mul(wide) else {
        return Err("a state of more bytes than a contract's numbers");
    };
    if unit > i64::MAX as u64 || s.numbers > i64::MAX as u64 {
        return Err("a state of more bytes than a contract's numbers");
    }
    if !is_always(&v.bounds[1], 1) || !is_always(&v.bounds[2], s.numbers as i64) {
        return Err("a port over a store of states that does not show one whole unit");
    }
    let place = sum(
        of(s.at.first, 0, 0, wide as i64, 0),
        so_often(unit as i64, t.from, of(0, 0, 0, 0, 1)),
        None,
        None,
    );
    if !is_sum(&c.offset, 4, &place) {
        return Err("a port whose numbers stand elsewhere in the store of states");
    }
    let mut own = Vec::new();
    own.push(of_request(t.starts, (0, 1, -1, 0)));
    own.push(of_request(t.starts, (-1, -1, 1, 1)));
    own.push(of_request(t.has, (-1, 0, 1, 0)));
    own.push(of_request(t.from, (0, 0, 1, 0)));
    own.push(of_request(t.from, (t.units as i64 - 1, 0, -1, 0)));
    if !same_guards(&v.guards, 4, &own) {
        return Err("a port that shows a state on other conditions than that its request has one");
    }
    proof {
        assert(own@ =~= row_guards(*t) + state_guards(*t));
        let w = read_view(*v);
        lemma_view_parts(*v);
        assert(w.guards == read_affines(v.guards@)) by {
            reveal(read_view);
        }
        assert(place == place_sum(*t, *s));
        assert forall|args: Args, pt: Point| t.has_numbers(args) implies (#[trigger] eval_linear(
            args,
            pt,
            w.bounds[0],
        )) == Some(t.live(args)) by {
            lemma_param(t.rows, args, pt);
        }
        assert forall|args: Args, pt: Point| t.has_numbers(args) implies (#[trigger] eval_linear(
            args,
            pt,
            w.bounds[3],
        )) == Some(t.on(args)) by {
            lemma_param(t.served, args, pt);
        }
        assert forall|m: Mem, args: Args, pt: Point|
            stands(*t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests implies (
        #[trigger] guards_hold(m, args, pt, w.guards) <==> in_rows(*t, m, args, pt[0], pt[3])
            && t.state(m, args, pt[3]) == Some(1int)) by {
            lemma_view_guards(v.guards@, own@, *t, m, args, pt);
        }
        assert forall|m: Mem, args: Args, pt: Point|
            stands(*t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests implies (
        #[trigger] eval_affine(m, args, pt, w.cells[0].offset)) == Some(
            s.at.array().start + (t.source(m, args, pt[3])->0 * s.numbers + pt[2]) * width(
                s.format,
            ),
        ) by {
            assert(w.cells[0] == read_cell(*c));
            assert(eval_affine(m, args, pt, read_affine(c.offset)) == place.at(m, args, pt)) by {
                reveal(says_sum);
            }
            lemma_place(*t, *s, m, args, pt);
        }
        assert forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) implies state_view(read_port(*port), rd, *t, *s) by {
            reveal(read_port);
            assert(read_port(*port).zero.len() == 0 && read_port(*port).view == w);
            reveal(state_view);
        }
    }
    Ok(())
}

/// A sum of the contract that says this one has its value.
proof fn lemma_said_at(a: AffineWire, s: Sum, m: Mem, args: Args, pt: Point)
    requires
        says_sum(a, 4, s) && pt.len() == 4,
    ensures
        eval_affine(m, args, pt, read_affine(a)) == s.at(m, args, pt),
{
    reveal(says_sum);
}

/// Each of the sums has a value at the point, and none is negative.
#[verifier::opaque]
spec fn sums_hold(own: Seq<Sum>, m: Mem, args: Args, pt: Point) -> bool {
    forall|k: int|
        0 <= k < own.len() ==> ((#[trigger] own[k]).at(m, args, pt) matches Some(n) && 0 <= n)
}

/// The contract's conditions hold where the sums do that they say.
proof fn lemma_sums_of_guards(gs: Seq<AffineWire>, own: Seq<Sum>, m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 4 && gs.len() == own.len(),
        forall|k: int| 0 <= k < own.len() ==> says_sum(#[trigger] gs[k], 4, own[k]),
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> sums_hold(own, m, args, pt),
{
    let all = read_affines(gs);
    reveal(sums_hold);
    assert forall|k: int| 0 <= k < own.len() implies eval_affine(m, args, pt, #[trigger] all[k])
        == own[k].at(m, args, pt) by {
        assert(all[k] == read_affine(gs[k]));
        lemma_said_at(gs[k], own[k], m, args, pt);
    }
    if sums_hold(own, m, args, pt) {
        assert forall|g: int| 0 <= g < all.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            all[g],
        ) matches Some(n) && n >= 0) by {
            assert(own[g].at(m, args, pt) is Some);
        }
    }
    if guards_hold(m, args, pt, all) {
        assert forall|k: int| 0 <= k < own.len() implies ((#[trigger] own[k]).at(
            m,
            args,
            pt,
        ) matches Some(n) && 0 <= n) by {
            assert(eval_affine(m, args, pt, all[k]) is Some);
        }
    }
}

/// Two lists of sums hold together where each does.
proof fn lemma_sums_of_two(a: Seq<Sum>, b: Seq<Sum>, m: Mem, args: Args, pt: Point)
    ensures
        sums_hold(a + b, m, args, pt) <==> sums_hold(a, m, args, pt) && sums_hold(b, m, args, pt),
{
    reveal(sums_hold);
    let all = a + b;
    if sums_hold(all, m, args, pt) {
        assert forall|k: int| 0 <= k < a.len() implies ((#[trigger] a[k]).at(
            m,
            args,
            pt,
        ) matches Some(n) && 0 <= n) by {
            assert(all[k] == a[k]);
        }
        assert forall|k: int| 0 <= k < b.len() implies ((#[trigger] b[k]).at(
            m,
            args,
            pt,
        ) matches Some(n) && 0 <= n) by {
            assert(all[a.len() + k] == b[k]);
        }
    }
}

/// The first two hold where the row is one of the request.
proof fn lemma_rows_hold(t: StatesSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests,
    ensures
        sums_hold(row_guards(t), m, args, pt) <==> in_rows(t, m, args, pt[0], pt[3]),
{
    lemma_row_guards(t, m, args, pt);
    let gs = row_guards(t);
    reveal(sums_hold);
    if gs[0].at(m, args, pt)->0 >= 0 && gs[1].at(m, args, pt)->0 >= 0 {
        assert forall|k: int| 0 <= k < gs.len() implies ((#[trigger] gs[k]).at(
            m,
            args,
            pt,
        ) matches Some(n) && 0 <= n) by {
            assert(k == 0 || k == 1);
        }
    }
    if sums_hold(gs, m, args, pt) {
        assert(gs[0].at(m, args, pt)->0 >= 0 && gs[1].at(m, args, pt)->0 >= 0);
    }
}

/// The other three hold where it has a state.
proof fn lemma_state_holds(t: StatesSeen, m: Mem, args: Args, pt: Point)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests && 0 < t.units < i64::MAX,
    ensures
        sums_hold(state_guards(t), m, args, pt) <==> t.state(m, args, pt[3]) == Some(1int),
{
    lemma_state_guards(t, m, args, pt);
    let gs = state_guards(t);
    reveal(sums_hold);
    if gs[0].at(m, args, pt)->0 >= 0 {
        assert forall|k: int| 0 <= k < gs.len() implies ((#[trigger] gs[k]).at(
            m,
            args,
            pt,
        ) matches Some(n) && 0 <= n) by {
            assert(k == 0 || k == 1 || k == 2);
        }
    }
    if sums_hold(gs, m, args, pt) {
        assert(gs[0].at(m, args, pt)->0 >= 0);
    }
}

/// The five conditions at a point.
proof fn lemma_view_guards(
    gs: Seq<AffineWire>,
    own: Seq<Sum>,
    t: StatesSeen,
    m: Mem,
    args: Args,
    pt: Point,
)
    requires
        stands(t, m, args) && pt.len() == 4 && 0 <= pt[3] < t.requests && 0 < t.units < i64::MAX,
        own == row_guards(t) + state_guards(t) && gs.len() == own.len(),
        forall|k: int| 0 <= k < own.len() ==> says_sum(#[trigger] gs[k], 4, own[k]),
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> in_rows(t, m, args, pt[0], pt[3])
            && t.state(m, args, pt[3]) == Some(1int),
{
    lemma_sums_of_guards(gs, own, m, args, pt);
    lemma_sums_of_two(row_guards(t), state_guards(t), m, args, pt);
    lemma_rows_hold(t, m, args, pt);
    lemma_state_holds(t, m, args, pt);
}

// ---------------------------------------------------------------- The port and the sum
/// **The port shows the state that a row's request starts from, and the operand goes on from the
/// row before just where that is of the same request.**
///
/// # Errors
/// The part of the port or of the sum that is of another form, by its name.
pub(crate) fn check_state_port(
    asked: Asked<'_>,
    port: &PortWire,
    cont: &AffineWire,
    t: &StatesSeen,
    s: &StoreSeen,
) -> (r: Result<(), No>)
    requires
        0 < t.units < i64::MAX,
    ensures
        r is Ok ==> forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) ==> shows_state(read_port(*port), rd, *t, *s),
        r is Ok ==> forall|k: KernelContract, p: nat|
            p < k.inputs.len() && #[trigger] k.inputs[p as int] == read_port(*port) ==> goes_on(
                k,
                p,
                read_affine(*cont),
                *t,
            ),
{
    let Some(pin) = &port.pin else {
        return Err("a port over a store of states without a pin");
    };
    check_view(asked, port, t, s)?;
    check_pin(pin, t)?;
    if !is_pinned(&port.members, &of_request(t.has, (0, 0, 1, 0))) {
        return Err("a port that shows another number of states than its request has");
    }
    let own = of_request(t.starts, (-1, 1, -1, 0));
    if !is_pinned(cont, &own) {
        return Err("an operand that goes on elsewhere than behind its request's first row");
    }
    proof {
        let p = read_port(*port);
        assert(p.pin == read_pin(Some(*pin)) && p.members == read_affine(port.members)) by {
            reveal(read_port);
        }
        assert forall|rd: ByteReading| #[trigger]
            reads_codecs(rd, asked.codecs@) implies shows_state(p, rd, *t, *s) by {
            lemma_view_shows(*port, rd, *t, *s);
        }
        assert forall|k: KernelContract, n: nat|
            n < k.inputs.len() && #[trigger] k.inputs[n as int] == p implies goes_on(
            k,
            n,
            read_affine(*cont),
            *t,
        ) by {
            lemma_goes_on(k, n, *cont, *t);
        }
    }
    Ok(())
}

/// The sum under the pin.
proof fn lemma_goes_on(k: KernelContract, p: nat, cont: AffineWire, t: StatesSeen)
    requires
        pins_row(k.inputs[p as int].pin, t),
        is_pinned_sum(cont, request_sum(t.starts, (-1, 1, -1, 0))),
    ensures
        goes_on(k, p, read_affine(cont), t),
{
    assert forall|m: Mem, args: Args, i: int, r: int|
        #![trigger in_rows(t, m, args, i, r), carry_eval(m, args, k, p, read_affine(cont), i)]
        stands(t, m, args) && 0 <= r < t.on(args) && in_rows(t, m, args, i, r) implies carry_eval(
        m,
        args,
        k,
        p,
        read_affine(cont),
        i,
    ) == Some(i - t.first(m, args, r)->0 - 1) by {
        assert(rows_stand(t.runs(), m, args)) by {
            reveal(states_fit);
        }
        lemma_one_on(t.runs(), m, args, r);
        assert(t.first(m, args, r) is Some);
        let pin = k.inputs[p as int].pin;
        lemma_pinned_request(pin, (cont, t.starts), (-1, 1, -1), t, m, args, (i, r));
        reveal(carry_eval);
    }
    reveal(goes_on);
}

} // verus!
