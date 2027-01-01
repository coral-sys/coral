//! **A view that has one run of an entry's numbers at the place of the block that a row ends**
//! (`check_ending_view`), as a contract's outputs and writes name what an entry's store leaves.
//!
//! A point is `[row, 0, number, block, page, place]`: the block is counted from 1, and it is there
//! where the row's slot is the last position of that block, and page and place are the block's.
//! Both ways are said: each row that ends a block has its points (`lemma_ending_point`), so the
//! launch says that it writes there; and a point is of such a row and of its place
//! (`lemma_point_ends`), so an output that reads it reads what that row stored.
//!
//! The six conditions are asked in the order in which the contracts write them: that the row has a
//! slot, that the block is no later than the slot's, twice that it is the slot's own, and twice
//! that page and place are the block's.
use super::bytes::named::Lies;
#[cfg(verus_keep_ghost)]
use super::entries::says;
use super::entries::{is_one, OneWord};
#[cfg(verus_keep_ghost)]
use super::paged::terms::lemma_six;
use super::paged::terms::{six, Six};
use super::pool::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::pool::flat::{coordinate, lemma_param, lemma_simple, param_sum};
use crate::compose::dense::rows::is_always;
#[cfg(verus_keep_ghost)]
use crate::compose::dense::rows::lemma_view_parts;
use crate::compose::formats::bytes;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::element_bytes, num::width, wire::*};
#[cfg(verus_keep_ghost)]
use crate::proofs::{paged_port::word_of, row_store::closed_place};
use coral_plan_schema::data::{AffineWire, LinearWire, VarWire, ViewWire};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::{
        lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_mod_bound, lemma_multiply_divide_lt,
    },
    mul::{
        lemma_mul_basics, lemma_mul_is_associative, lemma_mul_is_commutative,
        lemma_mul_is_distributive_add, lemma_mul_is_distributive_add_other_way,
        lemma_mul_unary_negation,
    },
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `memory::View` hides

verus! {

/// The slots of a step's rows, and the pool that has a place for each block.
#[derive(Clone, Copy, Debug)]
pub(crate) struct EndsSeen {
    /// The slots, one a row.
    pub slots: Lies,
    /// Which number of the launch says how many rows are live.
    pub rows: u64,
    /// Which one says how many pages are.
    pub pages: u64,
    /// Blocks of a page.
    pub page: u64,
    /// Positions of a block.
    pub block: u64,
}

/// One run of each place's numbers.
#[derive(Clone, Copy, Debug)]
pub(crate) struct RunPlace {
    /// The array.
    pub array: Lies,
    /// Numbers from a place to the next.
    pub wide: u64,
    /// The first of the run.
    pub first: u64,
    /// How many it has.
    pub many: u64,
}

impl EndsSeen {
    /// Memory has the slot of row `r`.
    pub(crate) open spec fn known(self, m: Mem, args: Args, r: int) -> bool {
        let t = self.slots.array();
        args.base.contains_key(t.buffer) && element_bytes(m, t.begins(args), t.element, r) is Some
    }

    /// The slot.
    pub(crate) open spec fn slot(self, m: Mem, args: Args, r: int) -> int {
        word_of(self.slots.array(), m, args, r)
    }
}

impl RunPlace {
    /// The byte at which number `e` of the run stands at place `q`, counted in the buffer.
    pub(crate) open spec fn byte(self, q: int, e: int) -> int {
        self.array.first + (self.wide * q + self.first + e) * width(self.array.element)
    }
}

/// The point is of a row that ends block `pt[3]`, and of that block's page and place.
pub(crate) open spec fn ends_there(t: EndsSeen, s: int, pt: Point) -> bool {
    &&& s >= 0 && s + 1 == t.block * pt[3]
    &&& pt[3] == t.page * pt[4] + pt[5] + 1
}

/// **The view has the run at the place of each block that a row ends.**
#[verifier::opaque]
pub(crate) open spec fn is_ending_view(v: View, t: EndsSeen, x: RunPlace) -> bool {
    &&& v.rank == 6 && v.bounds.len() == 6 && v.cells.len() == 1
    &&& v.cells[0].buffer == x.array.array().buffer && v.cells[0].dtype.width == width(
        x.array.element,
    )
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.lane)) == Some(0int)
    &&& v.bounds[0] == param_sum(t.rows) && v.bounds[4] == param_sum(t.pages)
    &&& forall|args: Args, pt: Point| (#[trigger] eval_linear(args, pt, v.bounds[1])) == Some(1int)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[2])) == Some(x.many as int)
    &&& forall|args: Args, pt: Point|
        args.ints.contains_key(ParamId(t.pages as nat)) ==> (#[trigger] eval_linear(
            args,
            pt,
            v.bounds[3],
        )) == Some(t.page * args.ints[ParamId(t.pages as nat)] + 1)
    &&& forall|args: Args, pt: Point|
        (#[trigger] eval_linear(args, pt, v.bounds[5])) == Some(t.page as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 6 && pt[1] == 0 ==> #[trigger] eval_affine(m, args, pt, v.cells[0].offset)
            == Some(x.byte(t.page * pt[4] + pt[5], pt[2]))
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 6 && t.known(m, args, pt[0]) ==> (#[trigger] guards_hold(m, args, pt, v.guards)
            <==> ends_there(t, t.slot(m, args, pt[0]), pt))
}

// ---------------------------------------------------------------- The conditions
/// Nothing but what is named.
pub(crate) open spec fn no_factor() -> Six {
    Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 }
}

/// Condition `k` of the view, each as a sum that is not negative.
spec fn condition(t: EndsSeen, k: int) -> OneWord {
    let (less, block, page) = ((-1) as i64, t.block as i64, t.page as i64);
    let own = Six { d0: 1, ..no_factor() };
    let back = (-t.block) as i64;
    if k == 0 {
        // The row has a slot.
        OneWord { six: no_factor(), word: Some((1, t.slots, own)) }
    } else if k == 1 {
        // The block ends no later than it.
        OneWord { six: Six { constant: 1, d3: back, ..no_factor() }, word: Some((1, t.slots, own)) }
    } else if k == 2 {
        // No earlier block does,
        OneWord {
            six: Six { constant: block, d3: back, ..no_factor() },
            word: Some((1, t.slots, own)),
        }
    } else if k == 3 {
        // and it ends no earlier.
        OneWord {
            six: Six { constant: less, d3: block, ..no_factor() },
            word: Some((less, t.slots, own)),
        }
    } else if k == 4 {
        // It is at that place of that page, or before it,
        OneWord { six: Six { constant: 1, d3: less, d4: page, d5: 1, ..no_factor() }, word: None }
    } else {
        // and not before it.
        OneWord {
            six: Six { constant: less, d3: 1, d4: (-t.page) as i64, d5: less, ..no_factor() },
            word: None,
        }
    }
}

/// [`condition`], for running code.
fn condition_of(t: &EndsSeen, k: u64) -> (r: OneWord)
    requires
        t.page <= i64::MAX && t.block <= i64::MAX,
    ensures
        r == condition(*t, k as int),
{
    let none = Six { constant: 0, d0: 0, d1: 0, d2: 0, d3: 0, d4: 0, d5: 0 };
    let (page, block) = (t.page as i64, t.block as i64);
    let own = Six { d0: 1, ..none };
    match k {
        0 => OneWord { six: none, word: Some((1, t.slots, own)) },
        1 => OneWord {
            six: Six { constant: 1, d3: -block, ..none },
            word: Some((1, t.slots, own)),
        },
        2 => OneWord {
            six: Six { constant: block, d3: -block, ..none },
            word: Some((1, t.slots, own)),
        },
        3 => OneWord {
            six: Six { constant: -1, d3: block, ..none },
            word: Some((-1, t.slots, own)),
        },
        4 => OneWord { six: Six { constant: 1, d3: -1, d4: page, d5: 1, ..none }, word: None },
        _ => OneWord { six: Six { constant: -1, d3: 1, d4: -page, d5: -1, ..none }, word: None },
    }
}

/// By how much a point keeps a condition; below 0 it does not.
spec fn margin(t: EndsSeen, k: int, s: int, pt: Point) -> int {
    let (ends, place) = (t.block * pt[3], t.page * pt[4] + pt[5] + 1);
    if k == 0 {
        s
    } else if k == 1 {
        s + 1 - ends
    } else if k == 2 {
        s + t.block - ends
    } else if k == 3 {
        ends - s - 1
    } else if k == 4 {
        place - pt[3]
    } else {
        pt[3] - place
    }
}

/// Each condition's sum is its margin.
proof fn lemma_margin(t: EndsSeen, k: int, (m, args, pt): (Mem, Args, Point))
    requires
        0 <= k < 6 && t.page <= i64::MAX && t.block <= i64::MAX,
        pt.len() == 6 && t.known(m, args, pt[0]),
    ensures
        condition(t, k).known(m, args, pt),
        condition(t, k).at(m, args, pt) == margin(t, k, t.slot(m, args, pt[0]), pt),
{
    let c = condition(t, k);
    lemma_six(c.six, pt);
    assert(coordinate(pt, 0) == pt[0] && coordinate(pt, 3) == pt[3] && coordinate(pt, 4) == pt[4]
        && coordinate(pt, 5) == pt[5]);
    lemma_mul_unary_negation(t.block as int, pt[3]);
    lemma_mul_unary_negation(t.page as int, pt[4]);
    if let Some((n, at, f)) = c.word {
        lemma_six(f, pt);
        assert(f.at(pt) == pt[0]);
        lemma_simple(n as int, t.slot(m, args, pt[0]));
    }
}

/// The six conditions hold where the row ends the point's block and the place is the block's.
proof fn lemma_conditions(gs: Seq<AffineWire>, t: EndsSeen, (m, args, pt): (Mem, Args, Point))
    requires
        gs.len() == 6 && 0 < t.block <= i64::MAX && t.page <= i64::MAX,
        forall|k: int| 0 <= k < 6 ==> says(read_affine(#[trigger] gs[k]), condition(t, k), 6),
        pt.len() == 6 && t.known(m, args, pt[0]),
    ensures
        guards_hold(m, args, pt, read_affines(gs)) <==> ends_there(t, t.slot(m, args, pt[0]), pt),
{
    let (all, s) = (read_affines(gs), t.slot(m, args, pt[0]));
    assert forall|k: int| 0 <= k < 6 implies eval_affine(m, args, pt, #[trigger] all[k]) == Some(
        margin(t, k, s, pt),
    ) by {
        assert(all[k] == read_affine(gs[k]));
        lemma_margin(t, k, (m, args, pt));
        reveal(says);
    }
    if guards_hold(m, args, pt, all) {
        assert(eval_affine(m, args, pt, all[0]) is Some && eval_affine(m, args, pt, all[1]) is Some
            && eval_affine(m, args, pt, all[3]) is Some && eval_affine(m, args, pt, all[4]) is Some
            && eval_affine(m, args, pt, all[5]) is Some);
    }
    if ends_there(t, s, pt) {
        assert forall|k: int| 0 <= k < all.len() implies match #[trigger] eval_affine(
            m,
            args,
            pt,
            all[k],
        ) {
            Some(v) => v >= 0,
            None => false,
        } by {
            assert(eval_affine(m, args, pt, all[k]) == Some(margin(t, k, s, pt)));
        }
    }
}

/// Whether the guards are the six conditions, in their order.
#[allow(clippy::ptr_arg, reason = "the plain data holds Vecs, and their views are what the statements read")]
fn are_conditions(gs: &Vec<AffineWire>, t: &EndsSeen) -> (r: bool)
    requires
        t.page <= i64::MAX && t.block <= i64::MAX,
    ensures
        r ==> gs@.len() == 6 && forall|k: int|
            0 <= k < 6 ==> says(read_affine(#[trigger] gs@[k]), condition(*t, k), 6),
{
    if gs.len() != 6 {
        return false;
    }
    let mut k: usize = 0;
    while k < gs.len()
        invariant
            k <= gs@.len() && gs@.len() == 6 && t.page <= i64::MAX && t.block <= i64::MAX,
            forall|j: int| 0 <= j < k ==> says(read_affine(#[trigger] gs@[j]), condition(*t, j), 6),
        decreases gs@.len() - k,
    {
        if !is_one(&gs[k], 6, &condition_of(t, k as u64)) {
            return false;
        }
        k += 1;
    }
    true
}

// ---------------------------------------------------------------- Where a number stands
/// The byte of a number, term by term.
proof fn lemma_byte_terms(t: EndsSeen, x: RunPlace, (p, i, e): (int, int, int))
    ensures
        ({
            let w = width(x.array.element) as int;
            x.byte(t.page * p + i, e) == x.array.first + x.first * w + (t.page * (x.wide * w)) * p
                + (x.wide * w) * i + w * e
        }),
{
    let (w, wide, page) = (width(x.array.element) as int, x.wide as int, t.page as int);
    let (q, line) = (page * p + i, wide * w);
    lemma_mul_is_distributive_add_other_way(w, wide * q + x.first, e);
    lemma_mul_is_distributive_add_other_way(w, wide * q, x.first as int);
    lemma_mul_is_commutative(wide, q);
    lemma_mul_is_associative(q, wide, w);
    lemma_mul_is_commutative(q, line);
    lemma_mul_is_distributive_add(line, page * p, i);
    lemma_mul_is_associative(line, page, p);
    lemma_mul_is_commutative(line, page);
    lemma_mul_is_commutative(e, w);
}

/// The cell stands where the run's numbers do.
fn stands_there(a: &AffineWire, t: &EndsSeen, x: &RunPlace) -> (r: bool)
    requires
        t.page <= i64::MAX,
    ensures
        r ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() == 6 && pt[1] == 0 ==> #[trigger] eval_affine(m, args, pt, read_affine(*a))
                == Some(x.byte(t.page * pt[4] + pt[5], pt[2])),
{
    if x.wide > i64::MAX as u64 || x.first > i64::MAX as u64 {
        return false;
    }
    let w = bytes(x.array.element) as i64;
    let (Some(line), Some(own)) = (
        (x.wide as i64).checked_mul(w),
        (x.first as i64).checked_mul(w),
    ) else {
        return false;
    };
    let (Some(all), Some(first)) = (
        (t.page as i64).checked_mul(line),
        x.array.first.checked_add(own),
    ) else {
        return false;
    };
    // The member is 0 at every point, so its factor says nothing.
    let Some(f) = six(&a.linear, 6) else {
        return false;
    };
    let sum = OneWord {
        six: Six { constant: first, d0: 0, d1: f.d1, d2: w, d3: 0, d4: all, d5: line },
        word: None,
    };
    if !is_one(a, 6, &sum) {
        return false;
    }
    proof {
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == 6 && pt[1] == 0 implies #[trigger] eval_affine(m, args, pt, read_affine(*a))
            == Some(x.byte(t.page * pt[4] + pt[5], pt[2])) by {
            reveal(says);
            assert(sum.known(m, args, pt));
            lemma_six(sum.six, pt);
            lemma_simple(f.d1 as int, 0);
            assert(coordinate(pt, 1) == 0 && coordinate(pt, 2) == pt[2] && coordinate(pt, 4)
                == pt[4] && coordinate(pt, 5) == pt[5]);
            lemma_byte_terms(*t, *x, (pt[4], pt[5], pt[2]));
        }
    }
    true
}

// ---------------------------------------------------------------- The view
/// Whether a bound is `times` times number `p` of the launch, and 1.
fn is_one_more(l: &LinearWire, p: u64, times: u64) -> (r: bool)
    ensures
        r ==> forall|args: Args, pt: Point|
            args.ints.contains_key(ParamId(p as nat)) ==> (#[trigger] eval_linear(
                args,
                pt,
                read_linear(*l),
            )) == Some(times * args.ints[ParamId(p as nat)] + 1),
{
    if l.constant != 1 || !l.stride_terms.is_empty() || l.terms.len() != 1 || times
        > i64::MAX as u64 || l.terms[0].0 != times as i64 {
        return false;
    }
    let same = match &l.terms[0].1 {
        VarWire::Param(q) => q.0 == p,
        _ => false,
    };
    proof {
        if same {
            let own = read_linear(*l);
            assert(own.terms.len() == 1 && own.stride_terms.len() == 0);
            assert(own.terms[0] == (times as int, Var::Param(ParamId(p as nat))));
            reveal_with_fuel(sum_terms, 2);
            reveal_with_fuel(sum_strides, 1);
        }
    }
    same
}

/// **Whether the view has that run at the place of each block that a row ends.**
pub(crate) fn check_ending_view(v: &ViewWire, t: &EndsSeen, x: &RunPlace) -> (r: bool)
    ensures
        r ==> is_ending_view(read_view(*v), *t, *x),
{
    if v.rank != 6 || v.bounds.len() != 6 || v.cells.len() != 1 || t.page > i64::MAX as u64
        || t.block == 0 || t.block > i64::MAX as u64 || x.many > i64::MAX as u64 {
        return false;
    }
    let c = &v.cells[0];
    if c.buffer.0 != x.array.buffer.0 || c.width != bytes(x.array.element) || !is_always(
        &v.lane,
        0,
    ) {
        return false;
    }
    let (Some(rows), Some(pages)) = (is_param(&v.bounds[0]), is_param(&v.bounds[4])) else {
        return false;
    };
    if rows != t.rows || pages != t.pages || !is_always(&v.bounds[1], 1) || !is_always(
        &v.bounds[2],
        x.many as i64,
    ) || !is_one_more(&v.bounds[3], t.pages, t.page) || !is_always(&v.bounds[5], t.page as i64) {
        return false;
    }
    if !stands_there(&c.offset, t, x) || !are_conditions(&v.guards, t) {
        return false;
    }
    proof {
        let w = read_view(*v);
        lemma_view_parts(*v);
        assert(w.guards == read_affines(v.guards@)) by {
            reveal(read_view);
        }
        assert forall|m: Mem, args: Args, pt: Point|
            pt.len() == 6 && t.known(m, args, pt[0]) implies (#[trigger] guards_hold(
            m,
            args,
            pt,
            w.guards,
        ) <==> ends_there(*t, t.slot(m, args, pt[0]), pt)) by {
            lemma_conditions(v.guards@, *t, (m, args, pt));
        }
        reveal(is_ending_view);
    }
    true
}

// ---------------------------------------------------------------- What follows of it
/// The point of number `e` for a row whose block has place `q`.
pub(crate) open spec fn ending_point(t: EndsSeen, (r, q): (int, int), e: int) -> Point {
    seq![r, 0, e, q + 1, q / (t.page as int), q % (t.page as int)]
}

/// **A live row that ends a block has its points**, each where the run's number stands at the
/// block's place.
pub(crate) proof fn lemma_ending_point(
    (v, t, x): (View, EndsSeen, RunPlace),
    (m, args): (Mem, Args),
    (r, q, e): (int, int, int),
)
    requires
        is_ending_view(v, t, x) && 0 < t.block && 0 < t.page,
        args.ints.contains_key(ParamId(t.rows as nat)) && args.ints.contains_key(
            ParamId(t.pages as nat),
        ),
        0 <= r < args.ints[ParamId(t.rows as nat)] && t.known(m, args, r),
        closed_place(t.slot(m, args, r), t.block as int) == q,
        0 <= q < t.page * args.ints[ParamId(t.pages as nat)] && 0 <= e < x.many,
    ensures
        point_ok(m, args, v, ending_point(t, (r, q), e)),
        eval_affine(m, args, ending_point(t, (r, q), e), v.cells[0].offset) == Some(x.byte(q, e)),
{
    reveal(is_ending_view);
    let (pt, page, pages) = (
        ending_point(t, (r, q), e),
        t.page as int,
        args.ints[ParamId(t.pages as nat)],
    );
    lemma_fundamental_div_mod(q, page);
    lemma_mod_bound(q, page);
    lemma_div_pos_is_pos(q, page);
    lemma_multiply_divide_lt(q, page, pages);
    let (s, block) = (t.slot(m, args, r), t.block as int);
    lemma_fundamental_div_mod(s, block);
    lemma_mul_is_distributive_add(block, q, 1);
    lemma_mul_basics(block);
    assert(ends_there(t, s, pt));
    lemma_param(t.rows, args, pt);
    lemma_param(t.pages, args, pt);
    assert(guards_hold(m, args, pt, v.guards));
}

/// **A point of the view is of a row that ends a block, and stands at that block's place.**
pub(crate) proof fn lemma_point_ends(
    (v, t, x): (View, EndsSeen, RunPlace),
    (m, args): (Mem, Args),
    pt: Point,
)
    requires
        is_ending_view(v, t, x) && 0 < t.block && point_ok(m, args, v, pt),
        t.known(m, args, pt[0]),
    ensures
        ({
            let q = t.page * pt[4] + pt[5];
            &&& pt.len() == 6 && pt[1] == 0 && 0 <= pt[2] < x.many
            &&& 0 <= pt[4] && 0 <= pt[5] < t.page && 0 <= q
            &&& closed_place(t.slot(m, args, pt[0]), t.block as int) == q
            &&& eval_affine(m, args, pt, v.cells[0].offset) == Some(x.byte(q, pt[2]))
        }),
{
    reveal(is_ending_view);
    let (s, block, z) = (t.slot(m, args, pt[0]), t.block as int, pt[3]);
    assert(eval_linear(args, pt, v.bounds[1]) is Some && eval_linear(args, pt, v.bounds[2]) is Some
        && eval_linear(args, pt, v.bounds[3]) is Some && eval_linear(args, pt, v.bounds[4]) is Some
        && eval_linear(args, pt, v.bounds[5]) is Some);
    assert(ends_there(t, s, pt));
    vstd::arithmetic::mul::lemma_mul_nonnegative(t.page as int, pt[4]);
    // The slot is the last position of block `z`, counted from 1.
    lemma_mul_is_distributive_add(block, z, -1);
    lemma_mul_basics(block);
    lemma_mul_is_commutative(block, z - 1);
    assert(s == (z - 1) * block + (block - 1));
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(s, block, z - 1, block - 1);
}

} // verus!
