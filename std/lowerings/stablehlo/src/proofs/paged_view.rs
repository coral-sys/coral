//! **A view of a pool of pages shows the old rows** (`lemma_view_shows`): from what the terms of
//! the port say at each point (`pool_view`) to what the port shows an item (`shows_pool`,
//! [`crate::proofs::paged_port`]), and from the terms of the operand's count to what it counts
//! (`counts_own_rows`).
//!
//! A point of the view is `[row, position, number, request, entry, place]`: the entry of the
//! request's list that names the page, and the place in that page. The view's guards let one point
//! through for each number: the request is the row's own, which the tables' order makes one, and
//! entry and place are the position's quotient and rest by the page's length. So the search for a
//! number's point finds that one.
//!
//! `pool_view` and `count_term` are asked by name: they are checks of a contract's terms.
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::width};
#[cfg(verus_keep_ghost)]
use crate::proofs::paged_port::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::{Args, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What the terms say
/// The point of number `e` of member `j` for row `i` of request `r`, where that member is listed
/// position `k`.
// verus-lint: allow(no-new-open-spec): one point, which each view's proof names
pub open spec fn paged_point(
    x: PoolWithTables,
    i: int,
    r: int,
    (j, k): (int, int),
    e: int,
) -> Point {
    seq![i, j, e, r, k / x.page, k % x.page]
}

/// The one point of number `e` of member `j` that the port shows the row: the member is the `j`-th
/// position that the row sees.
// verus-lint: allow(no-new-open-spec): one point, which each view's proof names
pub open spec fn seen_point(
    x: PoolWithTables,
    m: Mem,
    args: Args,
    (i, r, j, e): (int, int, int, int),
) -> Point {
    paged_point(x, i, r, (j, x.from(m, args, i, r) + j), e)
}

/// Row `i` lies between the first rows of request `r` and of the next one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn between(x: PoolWithTables, m: Mem, args: Args, i: int, r: int) -> bool {
    x.first(m, args, r) <= i < x.first(m, args, r + 1)
}

/// Row `pt[0]` is of request `pt[3]`, member `pt[1]` is no later than its old positions, and the
/// entry and the place are that member's.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn at_old_row(x: PoolWithTables, m: Mem, args: Args, pt: Point) -> bool {
    let from = x.sees(m, args, pt[0], pt[3]);
    &&& between(x, m, args, pt[0], pt[3]) && from + pt[1] < x.had(m, args, pt[3])
    &&& from + pt[1] == x.page * pt[4] + pt[5]
}

/// **The view's bounds, guards and place**, each by its value: at a point `[i, j, e, r, p, k]` the
/// guards say that row `i` is of request `r`, that member `j` is one of its old positions, and that
/// it is place `k` of entry `p`; and the cell is number `e` of the half in that row of the pool.
/// The guards are said of any `j`, also of one below 0: a listed position before those that the row
/// sees.
#[verifier::opaque]
pub open spec fn pool_view(p: Port, rd: ByteReading, x: PoolWithTables) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.rank == 6 && v.bounds.len() == 6
    &&& v.cells.len() == 1 && v.cells[0].buffer == x.pool.buffer
    &&& v.cells[0].dtype.width == width(x.format) && v.codec == x.codec(rd) && x.reads_right(rd)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[0])) == eval_linear(args, Seq::empty(), x.rows)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(x.most_read())
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(x.dim as int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[3])) == eval_linear(args, Seq::empty(), x.served)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[4])) == Some(x.listed)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[5])) == Some(x.page)
    &&& forall|m: Mem, args: Args, pt: Point|
        x.sound(m, args) && pt.len() == 6 && x.names(args, pt[0], pt[3]) ==> (
        #[trigger] guards_hold(m, args, pt, v.guards) <==> at_old_row(x, m, args, pt))
    &&& forall|m: Mem, args: Args, i: int, r: int, at: (int, int), e: int|
        x.sound(m, args) && 0 <= r < x.requests && 0 <= at.1 < x.listed * x.page
            ==> #[trigger] eval_affine(m, args, paged_point(x, i, r, at, e), v.cells[0].offset)
            == Some(x.pool.start + x.number(m, args, r, at.1, e) * width(x.format))
}

/// **The port's pin**: over the live requests, the one that a row is of.
#[verifier::opaque]
pub open spec fn pins_request(pin: PinRef, x: PoolWithTables) -> bool {
    pin.get() matches Some(c) && (forall|args: Args|
        (#[trigger] eval_linear(args, Seq::empty(), c.count)) == eval_linear(
            args,
            Seq::empty(),
            x.served,
        )) && (forall|m: Mem, args: Args, i: int, r: int|
        x.sound(m, args) && x.names(args, i, r) ==> (#[trigger] pin_hit(m, args, c, i, r)
            <==> between(x, m, args, i, r)))
}

/// The value of a term for a row and its request.
pub type OfRow = spec_fn(Mem, Args, int, int) -> int;

/// The term reads a row and its request alone, and has the value `is` there.
#[verifier::opaque]
pub open spec fn count_term(a: Affine, x: PoolWithTables, is: OfRow) -> bool {
    affine_pinned(a, 1) && forall|m: Mem, args: Args, i: int, r: int|
        x.sound(m, args) && x.is_row(m, args, i, r) ==> #[trigger] eval_affine(
            m,
            args,
            pin_point(i, 0, r),
            a,
        ) == Some(is(m, args, i, r))
}

/// The members of the port: the request's old positions that the row sees.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn old_positions(x: PoolWithTables) -> OfRow {
    |m: Mem, args: Args, i: int, r: int| x.had(m, args, r) - x.from(m, args, i, r)
}

/// The operand's count: the old positions, and the request's rows up to this one.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn own_position_and_one(x: PoolWithTables) -> OfRow {
    |m: Mem, args: Args, i: int, r: int|
        x.had(m, args, r) - x.sees(m, args, i, r) + (i + 1 - x.first(m, args, r))
}

// ---------------------------------------------------------------- A row is of one request
/// The first rows do not fall from request to request.
proof fn lemma_in_order(x: PoolWithTables, m: Mem, args: Args, a: int, b: int)
    requires
        x.sound(m, args) && 0 <= a <= b <= x.requests,
    ensures
        x.first(m, args, a) <= x.first(m, args, b),
    decreases b - a,
{
    if a < b {
        lemma_in_order(x, m, args, a, b - 1);
        assert(x.first(m, args, b - 1) <= x.first(m, args, b - 1 + 1)) by {
            reveal(PoolWithTables::sound);
        }
    }
}

/// So two requests that a row lies in are one.
proof fn lemma_one_request(x: PoolWithTables, m: Mem, args: Args, i: int, a: int, b: int)
    requires
        x.sound(m, args),
        0 <= a < x.requests && 0 <= b < x.requests,
        between(x, m, args, i, a) && between(x, m, args, i, b),
    ensures
        a == b,
{
    if a < b {
        lemma_in_order(x, m, args, a + 1, b);
    } else if b < a {
        lemma_in_order(x, m, args, b + 1, a);
    }
}

/// The pin's hits below `n` are the row's request, once `n` is past it.
proof fn lemma_hits(pin: PinRef, x: PoolWithTables, m: Mem, args: Args, i: int, r: int, n: nat)
    requires
        pins_request(pin, x) && x.sound(m, args),
        x.is_row(m, args, i, r),
        eval_linear(args, Seq::empty(), x.served) matches Some(all) && n <= all,
    ensures
        pin_hits(m, args, pin.get()->0, i, n) == (if r < n {
            seq![r]
        } else {
            Seq::empty()
        }),
    decreases n,
{
    if n > 0 {
        lemma_hits(pin, x, m, args, i, r, (n - 1) as nat);
        assert(x.names(args, i, n - 1));
        assert(pin_hit(m, args, pin.get()->0, i, n - 1) <==> between(x, m, args, i, n - 1)) by {
            reveal(pins_request);
        }
        if between(x, m, args, i, n - 1) {
            lemma_one_request(x, m, args, i, r, n - 1);
            assert(Seq::<int>::empty().push(r) =~= seq![r]);
        }
    }
}

/// A term of a row under the pin has its value for the row's request.
proof fn lemma_pinned_term(
    pin: PinRef,
    a: Affine,
    x: PoolWithTables,
    is: OfRow,
    m: Mem,
    args: Args,
    at: (int, int),
)
    requires
        pins_request(pin, x) && count_term(a, x, is),
        x.sound(m, args) && x.is_row(m, args, at.0, at.1),
    ensures
        pin_eval(m, args, pin, seq![at.0], a) == Some(is(m, args, at.0, at.1)),
{
    let (i, r) = at;
    let n = eval_linear(args, Seq::empty(), x.served)->0;
    assert(pin_count(args, pin.get()->0) == n && pin.get() is Some) by {
        reveal(pins_request);
    }
    lemma_hits(pin, x, m, args, i, r, n as nat);
    let hits = pin_hits(m, args, pin.get()->0, i, pin_count(args, pin.get()->0));
    assert(pin_count(args, pin.get()->0) == n as nat);
    assert(hits == seq![r]);
    assert(hits.len() == 1 && hits[0] == r);
    assert(pinned_at(m, args, pin.get()->0, i) == Some(r)) by {
        reveal(pinned_at);
    }
    reveal(count_term);
}

// ---------------------------------------------------------------- The search for a point
/// What the search returns is a point of the view that begins with `head`.
pub(crate) proof fn lemma_found_is(m: Mem, args: Args, v: View, head: Point)
    ensures
        first_point(m, args, v, head) matches Some(pt) ==> point_ok(m, args, v, pt) && pt.len()
            >= head.len() && forall|d: int| 0 <= d < head.len() ==> pt[d] == #[trigger] head[d],
    decreases v.rank - head.len(), 1nat, 0nat,
{
    if head.len() < v.rank {
        if let Some(n) = eval_linear(args, head, v.bounds[head.len() as int]) {
            lemma_found_below(
                m,
                args,
                v,
                head,
                if n > 0 {
                    n as nat
                } else {
                    0
                },
            );
        }
    }
}

proof fn lemma_found_below(m: Mem, args: Args, v: View, head: Point, n: nat)
    ensures
        first_below(m, args, v, head, n) matches Some(pt) ==> point_ok(m, args, v, pt) && pt.len()
            >= head.len() && forall|d: int| 0 <= d < head.len() ==> pt[d] == #[trigger] head[d],
    decreases v.rank - head.len(), 0nat, n,
{
    if n > 0 && head.len() < v.rank {
        lemma_found_below(m, args, v, head, (n - 1) as nat);
        let next = head.push(n - 1);
        lemma_found_is(m, args, v, next);
        if let Some(pt) = first_point(m, args, v, next) {
            assert forall|d: int| 0 <= d < head.len() implies pt[d] == #[trigger] head[d] by {
                assert(next[d] == head[d]);
            }
        }
    }
}

/// It returns one below `n` if it returns one with `k` behind the head.
proof fn lemma_some_below(m: Mem, args: Args, v: View, head: Point, k: int, n: nat)
    requires
        0 <= k < n && head.len() < v.rank,
        first_point(m, args, v, head.push(k)) is Some,
    ensures
        first_below(m, args, v, head, n) is Some,
    decreases n,
{
    if k < n - 1 {
        lemma_some_below(m, args, v, head, k, (n - 1) as nat);
    }
}

/// One coordinate of the search.
pub(crate) proof fn lemma_one_deeper(m: Mem, args: Args, v: View, head: Point, k: int)
    requires
        head.len() < v.rank,
        eval_linear(args, head, v.bounds[head.len() as int]) matches Some(n) && 0 <= k < n,
        first_point(m, args, v, head.push(k)) is Some,
    ensures
        first_point(m, args, v, head) is Some,
{
    let n = eval_linear(args, head, v.bounds[head.len() as int])->0;
    lemma_some_below(m, args, v, head, k, n as nat);
}

/// The view's bounds at a point.
proof fn lemma_bounds(p: Port, rd: ByteReading, x: PoolWithTables, args: Args, pt: Point)
    requires
        pool_view(p, rd, x),
    ensures
        p.view.rank == 6 && p.view.bounds.len() == 6,
        eval_linear(args, pt, p.view.bounds[0]) == eval_linear(args, Seq::empty(), x.rows),
        eval_linear(args, pt, p.view.bounds[1]) == Some(x.most_read()),
        eval_linear(args, pt, p.view.bounds[2]) == Some(x.dim as int),
        eval_linear(args, pt, p.view.bounds[3]) == eval_linear(args, Seq::empty(), x.served),
        eval_linear(args, pt, p.view.bounds[4]) == Some(x.listed),
        eval_linear(args, pt, p.view.bounds[5]) == Some(x.page),
{
    reveal(pool_view);
}

/// The view's guards at a point.
proof fn lemma_guards(p: Port, rd: ByteReading, x: PoolWithTables, m: Mem, args: Args, pt: Point)
    requires
        pool_view(p, rd, x) && x.sound(m, args),
        pt.len() == 6 && x.names(args, pt[0], pt[3]),
    ensures
        guards_hold(m, args, pt, p.view.guards) <==> at_old_row(x, m, args, pt),
{
    reveal(pool_view);
}

/// The view's cell at the point of a number.
proof fn lemma_cell_place(
    p: Port,
    rd: ByteReading,
    x: PoolWithTables,
    m: Mem,
    args: Args,
    at: (int, int, int, int),
)
    requires
        pool_view(p, rd, x) && x.sound(m, args),
        0 <= at.1 < x.requests && 0 <= x.from(m, args, at.0, at.1) + at.2 < x.listed * x.page,
    ensures
        eval_affine(m, args, seen_point(x, m, args, at), p.view.cells[0].offset) == Some(
            x.pool.start + x.number(m, args, at.1, x.from(m, args, at.0, at.1) + at.2, at.3)
                * width(x.format),
        ),
{
    reveal(pool_view);
}

/// Member `at.2` is one of the row's old positions, and `at.3` one of its numbers.
spec fn is_seen(x: PoolWithTables, m: Mem, args: Args, at: (int, int, int, int)) -> bool {
    &&& 0 <= at.2 && x.from(m, args, at.0, at.1) + at.2 < x.had(m, args, at.1) <= x.listed * x.page
    &&& 0 <= at.3 < x.dim && (x.window matches Some(w) ==> 0 < w.size)
}

/// A row sees no more old positions than the bound of the view's members.
proof fn lemma_in_sight(x: PoolWithTables, m: Mem, args: Args, at: (int, int, int, int))
    requires
        x.is_row(m, args, at.0, at.1) && is_seen(x, m, args, at),
    ensures
        0 <= at.2 < x.most_read() && 0 <= x.from(m, args, at.0, at.1),
{
}

/// The point of a number is one of the view.
proof fn lemma_point_there(
    p: Port,
    rd: ByteReading,
    x: PoolWithTables,
    m: Mem,
    args: Args,
    at: (int, int, int, int),
)
    requires
        pool_view(p, rd, x) && 0 < x.page,
        x.sound(m, args) && x.is_row(m, args, at.0, at.1),
        is_seen(x, m, args, at),
    ensures
        point_ok(m, args, p.view, seen_point(x, m, args, at)),
        ({
            let k = x.from(m, args, at.0, at.1) + at.2;
            0 <= k / x.page < x.listed && 0 <= k % x.page < x.page
        }),
{
    hide(eval_linear);
    let (i, r, j, e) = at;
    let pt = seen_point(x, m, args, at);
    let k = x.from(m, args, i, r) + j;
    lemma_in_sight(x, m, args, at);
    lemma_page_listed(x, x.had(m, args, r), k);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod(k, x.page);
    lemma_bounds(p, rd, x, args, pt);
    lemma_guards(p, rd, x, m, args, pt);
}

/// The search from three coordinates on finds a point, where three more make one.
pub(crate) proof fn lemma_some_point(
    m: Mem,
    args: Args,
    v: View,
    head: Point,
    more: (int, int, int),
)
    requires
        v.rank == 6 && head.len() == 3,
        eval_linear(args, head, v.bounds[3]) matches Some(n) && 0 <= more.0 < n,
        eval_linear(args, head.push(more.0), v.bounds[4]) matches Some(n) && 0 <= more.1 < n,
        eval_linear(args, head.push(more.0).push(more.1), v.bounds[5]) matches Some(n) && 0
            <= more.2 < n,
        point_ok(m, args, v, head.push(more.0).push(more.1).push(more.2)),
    ensures
        first_point(m, args, v, head) is Some,
{
    let (h4, h5) = (head.push(more.0), head.push(more.0).push(more.1));
    assert(first_point(m, args, v, h5.push(more.2)) is Some);
    lemma_one_deeper(m, args, v, h5, more.2);
    lemma_one_deeper(m, args, v, h4, more.1);
    lemma_one_deeper(m, args, v, head, more.0);
}

/// The search for number `e` of member `j` finds some point.
proof fn lemma_finds_some(
    p: Port,
    rd: ByteReading,
    x: PoolWithTables,
    m: Mem,
    args: Args,
    at: (int, int, int, int),
)
    requires
        pool_view(p, rd, x) && 0 < x.page,
        x.sound(m, args) && x.is_row(m, args, at.0, at.1),
        is_seen(x, m, args, at),
    ensures
        first_point(m, args, p.view, seq![at.0, at.2, at.3]) is Some,
{
    hide(eval_linear);
    let (i, r, j, e) = at;
    let (v, pt, head) = (p.view, seen_point(x, m, args, at), seq![i, j, e]);
    let k = x.from(m, args, i, r) + j;
    let (h4, h5) = (head.push(r), head.push(r).push(k / x.page));
    lemma_point_there(p, rd, x, m, args, at);
    assert(h5.push(k % x.page) =~= pt);
    lemma_bounds(p, rd, x, args, head);
    lemma_bounds(p, rd, x, args, h4);
    lemma_bounds(p, rd, x, args, h5);
    lemma_some_point(m, args, v, head, (r, k / x.page, k % x.page));
}

/// **The search for number `e` of member `j` finds its one point.**
proof fn lemma_finds(
    p: Port,
    rd: ByteReading,
    x: PoolWithTables,
    m: Mem,
    args: Args,
    at: (int, int, int, int),
)
    requires
        pool_view(p, rd, x) && 0 < x.page,
        x.sound(m, args) && x.is_row(m, args, at.0, at.1),
        is_seen(x, m, args, at),
    ensures
        elem_point(m, args, p.view, at.0, at.2, at.3) == Some(seen_point(x, m, args, at)),
{
    hide(eval_linear);
    let (i, r, j, e) = at;
    let (v, head) = (p.view, seq![i, j, e]);
    lemma_finds_some(p, rd, x, m, args, at);
    lemma_found_is(m, args, v, head);
    let found = first_point(m, args, v, head)->0;
    assert(found[0] == head[0] && found[1] == head[1] && found[2] == head[2]);
    lemma_only_point(p, rd, x, m, args, at, found);
    reveal(elem_point);
}

/// A position's entry and place are its quotient and rest by the page's length.
pub(crate) proof fn lemma_entry_and_place(j: int, page: int, p: int, k: int)
    requires
        j == page * p + k && 0 <= k < page,
    ensures
        p == j / page && k == j % page,
{
    vstd::arithmetic::mul::lemma_mul_is_commutative(page, p);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(j, page, p, k);
}

/// A point of the view with that row, position and number is the one.
proof fn lemma_only_point(
    p: Port,
    rd: ByteReading,
    x: PoolWithTables,
    m: Mem,
    args: Args,
    at: (int, int, int, int),
    pt: Point,
)
    requires
        pool_view(p, rd, x) && 0 < x.page,
        x.sound(m, args) && x.is_row(m, args, at.0, at.1),
        point_ok(m, args, p.view, pt),
        pt[0] == at.0 && pt[1] == at.2 && pt[2] == at.3,
    ensures
        pt == seen_point(x, m, args, at),
{
    hide(eval_linear);
    let v = p.view;
    lemma_bounds(p, rd, x, args, pt);
    assert(pt.len() == 6);
    assert(eval_linear(args, pt, v.bounds[3]) matches Some(n) && 0 <= pt[3] < n);
    assert(eval_linear(args, pt, v.bounds[5]) matches Some(n) && 0 <= pt[5] < n);
    lemma_guards(p, rd, x, m, args, pt);
    lemma_one_request(x, m, args, at.0, at.1, pt[3]);
    lemma_entry_and_place(x.from(m, args, at.0, at.1) + at.2, x.page, pt[4], pt[5]);
    assert(pt =~= seen_point(x, m, args, at));
}

// ---------------------------------------------------------------- The port and the count
/// No request had more positions than its list has places for.
proof fn lemma_list_reaches(x: PoolWithTables, m: Mem, args: Args, r: int)
    requires
        x.sound(m, args) && 0 <= r < x.requests,
    ensures
        x.had(m, args, r) <= x.listed * x.page,
{
    reveal(PoolWithTables::sound);
    assert(x.first(m, args, r) <= x.first(m, args, r + 1));
    assert(word_of(x.lens, m, args, r) <= x.listed * x.page);
}

/// A row's member count and the places of its numbers.
proof fn lemma_row_shown(
    p: Port,
    rd: ByteReading,
    x: PoolWithTables,
    m: Mem,
    args: Args,
    i: int,
    r: int,
)
    requires
        pool_view(p, rd, x) && 0 < x.page && (x.window matches Some(w) ==> 0 < w.size),
        pins_request(p.pin, x) && count_term(p.members, x, old_positions(x)),
        x.is_row(m, args, i, r) && x.sound(m, args),
    ensures
        member_count(m, args, p, i) == x.had(m, args, r) - x.from(m, args, i, r),
        forall|j: int, e: int|
            0 <= j < x.had(m, args, r) - x.from(m, args, i, r) && 0 <= e < x.dim ==> (
            #[trigger] elem_point(m, args, p.view, i, j, e) matches Some(pt) && eval_affine(
                m,
                args,
                pt,
                p.view.cells[0].offset,
            ) == Some(
                x.pool.start + x.number(m, args, r, x.from(m, args, i, r) + j, e) * width(x.format),
            )),
{
    lemma_pinned_term(p.pin, p.members, x, old_positions(x), m, args, (i, r));
    lemma_list_reaches(x, m, args, r);
    assert forall|j: int, e: int|
        0 <= j < x.had(m, args, r) - x.from(m, args, i, r) && 0 <= e < x.dim implies (
    #[trigger] elem_point(m, args, p.view, i, j, e) matches Some(pt) && eval_affine(
        m,
        args,
        pt,
        p.view.cells[0].offset,
    ) == Some(
        x.pool.start + x.number(m, args, r, x.from(m, args, i, r) + j, e) * width(x.format),
    )) by {
        lemma_finds(p, rd, x, m, args, (i, r, j, e));
        lemma_cell_place(p, rd, x, m, args, (i, r, j, e));
    }
}

/// **The view shows the old rows.**
pub proof fn lemma_view_shows(p: Port, rd: ByteReading, x: PoolWithTables)
    requires
        pool_view(p, rd, x) && 0 < x.page && (x.window matches Some(w) ==> 0 < w.size),
        pins_request(p.pin, x) && count_term(p.members, x, old_positions(x)),
    ensures
        shows_pool(p, rd, x),
{
    let v = p.view;
    assert forall|m: Mem, args: Args, i: int, r: int| #[trigger]
        x.is_row(m, args, i, r) && x.sound(m, args) implies member_count(m, args, p, i) == x.had(
        m,
        args,
        r,
    ) - x.from(m, args, i, r) by {
        lemma_row_shown(p, rd, x, m, args, i, r);
    }
    assert forall|m: Mem, args: Args, i: int, r: int, j: int, e: int|
        #![trigger x.is_row(m, args, i, r), elem_point(m, args, v, i, j, e)]
        x.is_row(m, args, i, r) && x.sound(m, args) && 0 <= j < x.had(m, args, r) - x.from(
            m,
            args,
            i,
            r,
        ) && 0 <= e < x.dim implies (elem_point(m, args, v, i, j, e) matches Some(pt)
        && eval_affine(m, args, pt, v.cells[0].offset) == Some(
        x.pool.start + x.number(m, args, r, x.from(m, args, i, r) + j, e) * width(x.format),
    )) by {
        lemma_row_shown(p, rd, x, m, args, i, r);
    }
    reveal(pool_view);
    reveal(shows_pool);
}

/// **The operand counts its own rows** (`counts_own_rows`).
pub proof fn lemma_count_term(k: KernelContract, p: nat, count: Affine, x: PoolWithTables)
    requires
        pins_request(k.inputs[p as int].pin, x) && count_term(count, x, own_position_and_one(x)),
    ensures
        counts_own_rows(k, p, count, x),
{
    reveal(counts_own_rows);
    assert forall|m: Mem, args: Args, i: int, r: int| #[trigger]
        x.is_row(m, args, i, r) && x.sound(m, args) implies carry_eval(m, args, k, p, count, i)
        == Some(x.had(m, args, r) - x.sees(m, args, i, r) + (i + 1 - x.first(m, args, r))) by {
        lemma_pinned_term(
            k.inputs[p as int].pin,
            count,
            x,
            own_position_and_one(x),
            m,
            args,
            (i, r),
        );
        reveal(carry_eval);
    }
}

} // verus!
