//! **What a port shows of pages, whatever stands on them** (`lemma_shows_pages`): a row of a
//! request sees the listed positions of its request from one on up to another, and the page that a
//! position is on is named by the request's list. Which positions a row sees, and **at which number
//! of the array a position's numbers stand, are parameters** ([`PagesShown`]): the layout of an
//! array is said by whoever asks, in one place, `PagesShown::place`, and nothing here knows of it.
//!
//! So the numbers of one position may be told in two arrays, with two positions in a line of the
//! one and codes and scales side by side in the other: each run of them is a port of its own.
//!
//! A point of the view is `[row, member, number, request, entry, place]`. `pages_view`,
//! `pins_the_request` and `counts_members` are asked by name: they are checks of a contract's
//! terms. What the program has at the same numbers is for `lemma_pages_listed` to take.
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Element};
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, num::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{
    array_places::{number_in, ArrayIn},
    compose::*,
    lists::*,
    paged_view::{lemma_entry_and_place, lemma_found_is, lemma_one_deeper, lemma_some_point},
    ports::lemma_one_cell,
    rows::{is_list, list_of},
};
use crate::proofs::paged_view::OfRow;
#[cfg(verus_keep_ghost)]
use crate::proofs::{paged_port::RequestOf, rows::ListMeaning};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::{Args, BufferId, Linear, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::model::eval::CodecId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::lemma_mul_is_commutative,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is shown
/// Where a number stands: of a request, a listed position and a number of the run.
pub type PlaceOf = spec_fn(Mem, Args, (int, int, int)) -> int;

/// One run of numbers of each listed position that a row sees, as a contract reads it.
pub ghost struct PagesShown {
    /// The buffer of the array, and its first byte there.
    pub buffer: BufferId,
    /// The array's first byte in the buffer.
    pub start: int,
    /// Bytes of a number.
    pub width: nat,
    /// How the bytes are read.
    pub codec: CodecId,
    /// The live rows of a call, a term over its numbers.
    pub rows: Linear,
    /// The live requests of a call, a term over its numbers.
    pub served: Linear,
    /// Requests that the tables have.
    pub requests: int,
    /// The first row of each request; its rows end where the next one's begin.
    pub first: spec_fn(Mem, Args, int) -> int,
    /// The first listed position that a row of a request sees.
    pub from: OfRow,
    /// The one behind the last that it sees.
    pub until: OfRow,
    /// The most positions that a row sees.
    pub most: int,
    /// Pages that a list has.
    pub listed: int,
    /// Positions of a page.
    pub page: int,
    /// Numbers of the run.
    pub dim: nat,
    /// **The layout**: which number of the array is number `.2` of the run at listed position `.1`
    /// of request `.0`.
    pub place: PlaceOf,
    /// What a launch has to be for this: its tables whole and in order.
    pub sound: spec_fn(Mem, Args) -> bool,
}

impl PagesShown {
    /// Row `i` is a live one, and `r` a live request.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn is_live(self, args: Args, i: int, r: int) -> bool {
        &&& eval_linear(args, Seq::empty(), self.rows) matches Some(n) && 0 <= i < n
        &&& eval_linear(args, Seq::empty(), self.served) matches Some(n) && 0 <= r < n && n
            <= self.requests
    }

    /// Row `i` lies between the first rows of request `r` and of the next one.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn between(self, m: Mem, args: Args, i: int, r: int) -> bool {
        (self.first)(m, args, r) <= i < (self.first)(m, args, r + 1)
    }

    /// Row `i` is a live one, and of the live request `r`.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn is_row(self, m: Mem, args: Args, i: int, r: int) -> bool {
        self.is_live(args, i, r) && self.between(m, args, i, r)
    }

    /// How many positions a row sees.
    // verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
    pub open spec fn many(self, m: Mem, args: Args, i: int, r: int) -> int {
        let (from, until) = ((self.from)(m, args, i, r), (self.until)(m, args, i, r));
        if from <= until {
            until - from
        } else {
            0
        }
    }

    /// **In a launch that is sound** no request begins after the next one, so a row is of one
    /// request alone; and the positions that a row sees are listed ones, no more than the most.
    #[verifier::opaque]
    pub open spec fn lawful(self) -> bool {
        &&& 0 < self.page && 0 <= self.listed
        &&& forall|m: Mem, args: Args, r: int|
            (self.sound)(m, args) && 0 <= r < self.requests ==> #[trigger] (self.first)(m, args, r)
                <= (self.first)(m, args, r + 1)
        &&& forall|m: Mem, args: Args, i: int, r: int|
            (self.sound)(m, args) && #[trigger] self.is_row(m, args, i, r) ==> {
                &&& 0 <= (self.from)(m, args, i, r)
                &&& (self.until)(m, args, i, r) <= self.listed * self.page
                &&& self.many(m, args, i, r) <= self.most
            }
    }
}

/// The point of number `e` of member `j` for row `i` of request `r`, where that member is listed
/// position `k`.
// verus-lint: allow(no-new-open-spec): one point, which each view's proof names
pub open spec fn point_on(x: PagesShown, (i, r): (int, int), (j, k): (int, int), e: int) -> Point {
    seq![i, j, e, r, k / x.page, k % x.page]
}

/// Row `pt[0]` is of request `pt[3]`, member `pt[1]` is one that it sees, and the entry and the
/// place are that member's.
// verus-lint: allow(no-new-open-spec): the words of a statement, which a reader has to see
pub open spec fn at_seen(x: PagesShown, m: Mem, args: Args, pt: Point) -> bool {
    let k = (x.from)(m, args, pt[0], pt[3]) + pt[1];
    &&& x.between(m, args, pt[0], pt[3]) && k < (x.until)(m, args, pt[0], pt[3])
    &&& k == x.page * pt[4] + pt[5]
}

/// **The view's bounds, guards and place**, each by its value.
#[verifier::opaque]
pub open spec fn pages_view(p: Port, x: PagesShown) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.rank == 6 && v.bounds.len() == 6
    &&& v.cells.len() == 1 && v.cells[0].buffer == x.buffer
    &&& v.cells[0].dtype.width == x.width && v.codec == x.codec
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[0])) == eval_linear(args, Seq::empty(), x.rows)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(x.most)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(x.dim as int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[3])) == eval_linear(args, Seq::empty(), x.served)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[4])) == Some(x.listed)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[5])) == Some(x.page)
    &&& forall|m: Mem, args: Args, pt: Point|
        (x.sound)(m, args) && pt.len() == 6 && x.is_live(args, pt[0], pt[3]) ==> (
        #[trigger] guards_hold(m, args, pt, v.guards) <==> at_seen(x, m, args, pt))
    &&& forall|m: Mem, args: Args, row: (int, int), at: (int, int), e: int|
        (x.sound)(m, args) && x.is_live(args, row.0, row.1) && 0 <= at.1 < x.listed * x.page
            ==> #[trigger] eval_affine(m, args, point_on(x, row, at, e), v.cells[0].offset) == Some(
            x.start + (x.place)(m, args, (row.1, at.1, e)) * x.width,
        )
}

/// **The port's pin**: over the live requests, the one that a row is of.
#[verifier::opaque]
pub open spec fn pins_the_request(pin: PinRef, x: PagesShown) -> bool {
    pin.get() matches Some(c) && (forall|args: Args|
        (#[trigger] eval_linear(args, Seq::empty(), c.count)) == eval_linear(
            args,
            Seq::empty(),
            x.served,
        )) && (forall|m: Mem, args: Args, i: int, r: int|
        (x.sound)(m, args) && x.is_live(args, i, r) ==> (#[trigger] pin_hit(m, args, c, i, r)
            <==> x.between(m, args, i, r)))
}

/// **The port's members**: a term of a row and its request alone, which counts what the row sees.
#[verifier::opaque]
pub open spec fn counts_members(a: Affine, x: PagesShown) -> bool {
    affine_pinned(a, 1) && forall|m: Mem, args: Args, i: int, r: int|
        (x.sound)(m, args) && x.is_row(m, args, i, r) ==> #[trigger] eval_affine(
            m,
            args,
            pin_point(i, 0, r),
            a,
        ) == Some(x.many(m, args, i, r))
}

/// **Port `p` shows the pages**: to a row of a request one member for each position that it sees,
/// and number `e` of member `j` is one cell, at the place that the layout says.
#[verifier::opaque]
pub open spec fn shows_pages(p: Port, x: PagesShown) -> bool {
    let v = p.view;
    &&& p.zero.len() == 0 && v.cells.len() == 1 && v.cells[0].buffer == x.buffer
    &&& v.cells[0].dtype.width == x.width && v.codec == x.codec
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& forall|args: Args, i: int, j: int| #[trigger] member_len(args, v, i, j) == x.dim
    &&& forall|m: Mem, args: Args, i: int, r: int| #[trigger]
        x.is_row(m, args, i, r) && (x.sound)(m, args) ==> member_count(m, args, p, i) == x.many(
            m,
            args,
            i,
            r,
        )
    &&& forall|m: Mem, args: Args, i: int, r: int, j: int, e: int|
        #![trigger x.is_row(m, args, i, r), elem_point(m, args, v, i, j, e)]
        x.is_row(m, args, i, r) && (x.sound)(m, args) && 0 <= j < x.many(m, args, i, r) && 0 <= e
            < x.dim ==> (elem_point(m, args, v, i, j, e) matches Some(pt) && eval_affine(
            m,
            args,
            pt,
            v.cells[0].offset,
        ) == Some(x.start + (x.place)(m, args, (r, (x.from)(m, args, i, r) + j, e)) * x.width))
}

// ---------------------------------------------------------------- A row's one request
/// The first rows are in the order of the requests.
proof fn lemma_begins_in_order(x: PagesShown, m: Mem, args: Args, a: int, b: int)
    requires
        x.lawful() && (x.sound)(m, args) && 0 <= a <= b <= x.requests,
    ensures
        (x.first)(m, args, a) <= (x.first)(m, args, b),
    decreases b - a,
{
    if a < b {
        lemma_begins_in_order(x, m, args, a, b - 1);
        reveal(PagesShown::lawful);
    }
}

/// So a row is of one request.
proof fn lemma_of_one(x: PagesShown, m: Mem, args: Args, i: int, a: int, b: int)
    requires
        x.lawful() && (x.sound)(m, args) && 0 <= a < x.requests && 0 <= b < x.requests,
        x.between(m, args, i, a) && x.between(m, args, i, b),
    ensures
        a == b,
{
    if a < b {
        lemma_begins_in_order(x, m, args, a + 1, b);
    } else if b < a {
        lemma_begins_in_order(x, m, args, b + 1, a);
    }
}

/// Among the first `n` requests the pin finds the row's own, and nothing else.
proof fn lemma_pin_finds(pin: PinRef, x: PagesShown, (m, args): (Mem, Args), i: int, r: int, n: nat)
    requires
        x.lawful() && pins_the_request(pin, x) && (x.sound)(m, args) && x.is_row(m, args, i, r),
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
        lemma_pin_finds(pin, x, (m, args), i, r, (n - 1) as nat);
        assert(x.is_live(args, i, n - 1));
        assert(pin_hit(m, args, pin.get()->0, i, n - 1) <==> x.between(m, args, i, n - 1)) by {
            reveal(pins_the_request);
        }
        if x.between(m, args, i, n - 1) {
            lemma_of_one(x, m, args, i, r, n - 1);
            assert(Seq::<int>::empty().push(r) =~= seq![r]);
        }
    }
}

/// The pin of a row is its request.
pub(crate) proof fn lemma_pinned_request(
    pin: PinRef,
    x: PagesShown,
    (m, args): (Mem, Args),
    (i, r): (int, int),
)
    requires
        x.lawful() && pins_the_request(pin, x) && (x.sound)(m, args) && x.is_row(m, args, i, r),
    ensures
        pin.get() is Some && pinned_at(m, args, pin.get()->0, i) == Some(r),
{
    let n = eval_linear(args, Seq::empty(), x.served)->0;
    assert(pin_count(args, pin.get()->0) == n && pin.get() is Some) by {
        reveal(pins_the_request);
    }
    lemma_pin_finds(pin, x, (m, args), i, r, n as nat);
    let hits = pin_hits(m, args, pin.get()->0, i, pin_count(args, pin.get()->0));
    assert(pin_count(args, pin.get()->0) == n as nat);
    assert(hits == seq![r]);
    assert(hits.len() == 1 && hits[0] == r);
    reveal(pinned_at);
}

/// The port has as many members as the row sees positions.
proof fn lemma_members_are(p: Port, x: PagesShown, (m, args): (Mem, Args), (i, r): (int, int))
    requires
        x.lawful() && pins_the_request(p.pin, x) && counts_members(p.members, x),
        (x.sound)(m, args) && x.is_row(m, args, i, r),
    ensures
        member_count(m, args, p, i) == x.many(m, args, i, r),
{
    lemma_pinned_request(p.pin, x, (m, args), (i, r));
    reveal(counts_members);
}

// ---------------------------------------------------------------- The point of a number
/// The view's bounds at a point.
proof fn lemma_bounds_are(p: Port, x: PagesShown, args: Args, pt: Point)
    requires
        pages_view(p, x),
    ensures
        p.view.rank == 6 && p.view.bounds.len() == 6,
        eval_linear(args, pt, p.view.bounds[0]) == eval_linear(args, Seq::empty(), x.rows),
        eval_linear(args, pt, p.view.bounds[1]) == Some(x.most),
        eval_linear(args, pt, p.view.bounds[2]) == Some(x.dim as int),
        eval_linear(args, pt, p.view.bounds[3]) == eval_linear(args, Seq::empty(), x.served),
        eval_linear(args, pt, p.view.bounds[4]) == Some(x.listed),
        eval_linear(args, pt, p.view.bounds[5]) == Some(x.page),
{
    reveal(pages_view);
}

/// The view's guards at a point.
proof fn lemma_guards_are(p: Port, x: PagesShown, m: Mem, args: Args, pt: Point)
    requires
        pages_view(p, x) && (x.sound)(m, args) && pt.len() == 6 && x.is_live(args, pt[0], pt[3]),
    ensures
        guards_hold(m, args, pt, p.view.guards) <==> at_seen(x, m, args, pt),
{
    reveal(pages_view);
}

/// A listed position is on a page of the list.
pub(crate) proof fn lemma_on_listed(x: PagesShown, k: int)
    requires
        0 < x.page && 0 <= k < x.listed * x.page,
    ensures
        0 <= k / x.page < x.listed && 0 <= k % x.page < x.page && k == x.page * (k / x.page) + k
            % x.page,
{
    lemma_fundamental_div_mod(k, x.page);
    lemma_mod_bound(k, x.page);
    lemma_div_pos_is_pos(k, x.page);
    lemma_mul_is_commutative(x.listed, x.page);
    lemma_multiply_divide_lt(k, x.page, x.listed);
}

/// The point of a number is one of the view, and the search finds some.
proof fn lemma_finds_one(
    p: Port,
    x: PagesShown,
    (m, args): (Mem, Args),
    (i, r): (int, int),
    (j, e): (int, int),
)
    requires
        x.lawful() && pages_view(p, x) && (x.sound)(m, args) && x.is_row(m, args, i, r),
        0 <= j < x.many(m, args, i, r) && 0 <= e < x.dim,
    ensures
        first_point(m, args, p.view, seq![i, j, e]) is Some,
{
    hide(eval_linear);
    let k = (x.from)(m, args, i, r) + j;
    let (pt, head) = (point_on(x, (i, r), (j, k), e), seq![i, j, e]);
    assert(0 < x.page && 0 <= k < x.listed * x.page && j < x.most) by {
        reveal(PagesShown::lawful);
    }
    lemma_on_listed(x, k);
    lemma_bounds_are(p, x, args, pt);
    lemma_guards_are(p, x, m, args, pt);
    assert(at_seen(x, m, args, pt));
    assert(point_ok(m, args, p.view, pt));
    let (h4, h5) = (head.push(r), head.push(r).push(k / x.page));
    assert(h5.push(k % x.page) =~= pt);
    lemma_bounds_are(p, x, args, head);
    lemma_bounds_are(p, x, args, h4);
    lemma_bounds_are(p, x, args, h5);
    lemma_some_point(m, args, p.view, head, (r, k / x.page, k % x.page));
}

/// A point of the view with that row, member and number is the one.
proof fn lemma_no_other(
    p: Port,
    x: PagesShown,
    (m, args): (Mem, Args),
    (i, r): (int, int),
    pt: Point,
)
    requires
        x.lawful() && pages_view(p, x) && (x.sound)(m, args) && x.is_row(m, args, i, r),
        point_ok(m, args, p.view, pt) && pt[0] == i,
    ensures
        pt == point_on(x, (i, r), (pt[1], (x.from)(m, args, i, r) + pt[1]), pt[2]),
{
    hide(eval_linear);
    let v = p.view;
    lemma_bounds_are(p, x, args, pt);
    assert(pt.len() == 6);
    assert(eval_linear(args, pt, v.bounds[3]) matches Some(n) && 0 <= pt[3] < n);
    assert(eval_linear(args, pt, v.bounds[5]) matches Some(n) && 0 <= pt[5] < n);
    lemma_guards_are(p, x, m, args, pt);
    lemma_of_one(x, m, args, i, r, pt[3]);
    lemma_entry_and_place((x.from)(m, args, i, r) + pt[1], x.page, pt[4], pt[5]);
    assert(pt =~= point_on(x, (i, r), (pt[1], (x.from)(m, args, i, r) + pt[1]), pt[2]));
}

/// The search for number `e` of member `j` finds its one point, and the cell there stands where the
/// layout says.
proof fn lemma_number_shown(
    p: Port,
    x: PagesShown,
    (m, args): (Mem, Args),
    (i, r): (int, int),
    (j, e): (int, int),
)
    requires
        x.lawful() && pages_view(p, x) && (x.sound)(m, args) && x.is_row(m, args, i, r),
        0 <= j < x.many(m, args, i, r) && 0 <= e < x.dim,
    ensures
        elem_point(m, args, p.view, i, j, e) matches Some(pt) && eval_affine(
            m,
            args,
            pt,
            p.view.cells[0].offset,
        ) == Some(x.start + (x.place)(m, args, (r, (x.from)(m, args, i, r) + j, e)) * x.width),
{
    hide(eval_linear);
    let (v, head) = (p.view, seq![i, j, e]);
    let k = (x.from)(m, args, i, r) + j;
    lemma_finds_one(p, x, (m, args), (i, r), (j, e));
    lemma_found_is(m, args, v, head);
    let found = first_point(m, args, v, head)->0;
    assert(found[0] == head[0] && found[1] == head[1] && found[2] == head[2]);
    lemma_no_other(p, x, (m, args), (i, r), found);
    reveal(elem_point);
    assert(0 <= k < x.listed * x.page) by {
        reveal(PagesShown::lawful);
    }
    reveal(pages_view);
    assert(found == point_on(x, (i, r), (j, k), e));
}

/// **The view shows the pages.**
pub proof fn lemma_shows_pages(p: Port, x: PagesShown)
    requires
        x.lawful() && pages_view(p, x) && pins_the_request(p.pin, x) && counts_members(
            p.members,
            x,
        ),
    ensures
        shows_pages(p, x),
{
    let v = p.view;
    assert forall|m: Mem, args: Args, i: int, r: int| #[trigger]
        x.is_row(m, args, i, r) && (x.sound)(m, args) implies member_count(m, args, p, i) == x.many(
        m,
        args,
        i,
        r,
    ) by {
        lemma_members_are(p, x, (m, args), (i, r));
    }
    assert forall|m: Mem, args: Args, i: int, r: int, j: int, e: int|
        #![trigger x.is_row(m, args, i, r), elem_point(m, args, v, i, j, e)]
        x.is_row(m, args, i, r) && (x.sound)(m, args) && 0 <= j < x.many(m, args, i, r) && 0 <= e
            < x.dim implies (elem_point(m, args, v, i, j, e) matches Some(pt) && eval_affine(
        m,
        args,
        pt,
        v.cells[0].offset,
    ) == Some(x.start + (x.place)(m, args, (r, (x.from)(m, args, i, r) + j, e)) * x.width)) by {
        lemma_number_shown(p, x, (m, args), (i, r), (j, e));
    }
    reveal(pages_view);
    reveal(shows_pages);
}

// ---------------------------------------------------------------- What the program has
/// The array as its numbers are read.
// verus-lint: allow(no-new-open-spec): one array, which each step's proof names
pub open spec fn read_as(x: PagesShown, of: Element) -> ArrayIn {
    ArrayIn { buffer: x.buffer, start: x.start, element: of }
}

/// One number of a member, as the contract reads it.
pub(crate) proof fn lemma_number_read(
    rd: ByteReading,
    (m, args): (Mem, Args),
    p: Port,
    (x, of): (PagesShown, Element),
    (i, r): (int, int),
    (j, e): (int, int),
)
    requires
        shows_pages(p, x) && x.width == width(of),
        x.is_row(m, args, i, r) && (x.sound)(m, args) && args.base.contains_key(x.buffer),
        0 <= j < x.many(m, args, i, r) && 0 <= e < x.dim,
    ensures
        elem_at(rd.codecs, m, args, p, i, j, e) == match element_bytes(
            m,
            read_as(x, of).begins(args),
            of,
            (x.place)(m, args, (r, (x.from)(m, args, i, r) + j, e)),
        ) {
            Some(bs) => Some((rd.codecs.decode)(x.codec, 0, seq![bs])),
            None => None,
        },
{
    let v = p.view;
    reveal(shows_pages);
    let pt = elem_point(m, args, v, i, j, e)->0;
    assert(elem_point(m, args, v, i, j, e) == Some(pt));
    let place = (x.place)(m, args, (r, (x.from)(m, args, i, r) + j, e)) * width(of);
    assert(eval_affine(m, args, pt, v.cells[0].offset) == Some(x.start + place));
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(
        addr_plus(read_as(x, of).begins(args), place),
    ));
    assert(eval_linear(args, pt, v.lane) == Some(0int) && !zero_at(m, args, p, pt));
    lemma_one_cell(rd.codecs, m, args, v, pt);
}

/// **Each launch is sound, and an item is a row of the request that `of` names.**
#[verifier::opaque]
pub open spec fn rows_are(u: Lowered, x: PagesShown, of: RequestOf) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            &&& r.args.base.contains_key(x.buffer) && (x.sound)(r.m0, r.args)
            &&& x.is_row(r.m0, r.args, i, of(u.start(r), i))
        }
}

/// **The program's list `l` has the numbers of the array at the places of the layout**, for each
/// position that a row sees.
#[verifier::opaque]
pub open spec fn lists_the_places(
    u: Lowered,
    (x, of): (PagesShown, Element),
    who: RequestOf,
    (l, c): (ListMeaning, int),
) -> bool {
    forall|r: ProgramLaunch, i: int|
        u.happened(r) && #[trigger] u.item(r, i) ==> {
            let (w, q) = (u.start(r), who(u.start(r), i));
            &&& l(w, c, i).len() == x.many(r.m0, r.args, i, q)
            &&& forall|j: int|
                0 <= j < l(w, c, i).len() ==> (#[trigger] l(w, c, i)[j]).len() == x.dim
            &&& forall|j: int, e: int|
                0 <= j < l(w, c, i).len() && 0 <= e < x.dim ==> #[trigger] l(w, c, i)[j].get(e)
                    == number_in(
                    read_as(x, of),
                    u,
                    r,
                    (x.place)(r.m0, r.args, (q, (x.from)(r.m0, r.args, i, q) + j, e)),
                )
        }
}

/// One item's list.
proof fn lemma_item_listed(
    u: Lowered,
    p: nat,
    (x, of): (PagesShown, Element),
    who: RequestOf,
    (l, c): (ListMeaning, int),
    (r, i): (ProgramLaunch, int),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && shows_pages(u.k.inputs[p as int], x),
        x.width == width(of) && x.codec == (u.rd.codec)(of) && float_format(of),
        rows_are(u, x, who) && lists_the_places(u, (x, of), who, (l, c)),
        u.happened(r) && u.item(r, i),
    ensures
        is_list(of, l(u.start(r), c, i)),
        item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0[p as int] == list_of(
            l(u.start(r), c, i),
        ),
{
    let (w, m, args, port, cx) = (u.start(r), r.m0, r.args, u.k.inputs[p as int], u.sem.codecs);
    let (q, s) = (who(w, i), l(w, c, i));
    reveal(rows_are);
    reveal(lists_the_places);
    let shown = port_tensors(cx, m, args, port, i);
    assert(shown is Some);
    assert(member_count(m, args, port, i) == x.many(m, args, i, q) && forall|j: int| #[trigger]
        member_len(args, port.view, i, j) == x.dim) by {
        reveal(shows_pages);
    }
    assert(shown->0.len() == s.len());
    assert forall|j: int| 0 <= j < s.len() implies (#[trigger] shown->0[j]).len() == x.dim by {
        assert(member_tensor(cx, m, args, port, i, j) is Some);
    }
    assert forall|j: int, e: int| 0 <= j < s.len() && 0 <= e < x.dim implies #[trigger] s[j].get(e)
        == HloNum::Real(shown->0[j][e]) by {
        lemma_number_read(u.rd, (m, args), port, (x, of), (i, q), (j, e));
        assert(member_tensor(cx, m, args, port, i, j) is Some);
        assert(elem_at(cx, m, args, port, i, j, e) matches Some(Scalar::Finite(_)));
    }
    assert(is_list(of, s)) by {
        reveal(is_list);
    }
    assert forall|j: int| 0 <= j < s.len() implies list_of(s)[j] == shown->0[j] by {
        reveal(list_of);
        assert(s[j].len() == x.dim);
        assert forall|e: int| 0 <= e < x.dim implies list_of(s)[j][e] == shown->0[j][e] by {
            assert(s[j].get(e) == HloNum::Real(shown->0[j][e]));
        }
        assert(list_of(s)[j] =~= shown->0[j]);
    }
    assert(list_of(s) =~= shown->0) by {
        reveal(list_of);
    }
}

/// **The port's members are the program's list** (`port_lists`).
pub proof fn lemma_pages_listed(
    u: Lowered,
    p: nat,
    (x, of): (PagesShown, Element),
    who: RequestOf,
    (l, c): (ListMeaning, int),
)
    requires
        p < u.k.inputs.len() && u.rd.codecs == u.sem.codecs && shows_pages(u.k.inputs[p as int], x),
        x.width == width(of) && x.codec == (u.rd.codec)(of) && float_format(of),
        rows_are(u, x, who) && lists_the_places(u, (x, of), who, (l, c)),
    ensures
        u.port_lists(p as int, c, of, l),
{
    reveal(Lowered::port_lists);
    assert forall|r: ProgramLaunch, i: int| u.happened(r) && #[trigger] u.item(r, i) implies {
        let s = l(u.start(r), c, i);
        is_list(of, s) && item_inputs(u.sem.codecs, r.m0, r.args, u.k, i)->0[p as int] == list_of(s)
    } by {
        lemma_item_listed(u, p, (x, of), who, (l, c), (r, i));
    }
}

} // verus!
