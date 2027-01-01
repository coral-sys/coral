//! **The points of a store that has one row for a block of positions, in numbers**
//! ([`Step::lemma_block_point`]), and when an item makes one ([`Step::lemma_block_live`]). The view
//! has a coordinate more than that of a row for each position: `z`, one more than the pool row,
//! which its guards tie to the slot, `k * z = slots[t] + 1`, and to the page and the row in it. The
//! output names it by a pin.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_read::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_step::*;
use super::goes_on_step::Step; // its impl stands in a plain build too
#[cfg(verus_keep_ghost)]
use super::goes_on_store::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::*;
#[cfg(verus_keep_ghost)]
use super::pieces::*;
#[cfg(verus_keep_ghost)]
use super::rows_of_pages::*;
#[cfg(verus_keep_ghost)]
use coral_math::pages::lemma_next_multiple;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// The two guards that tie `z` to the page and the row in it: `z - 1 = each * page + row`.
pub(super) open spec fn row_past(x: Rows) -> Seq<Affine> {
    seq![
        and_dim(and_dim(and_dim(number(1), x.each, 4), 1, 5), -1, 3),
        and_dim(and_dim(and_dim(number(-1), 1, 3), -x.each, 4), -1, 5),
    ]
}

pub(super) open spec fn block_bounds(x: Rows, pages: Var, wide: int) -> Seq<Linear> {
    seq![
        x.items,
        number(1).linear,
        number(wide).linear,
        past_rows(x, pages),
        and_var(number(0), 1, pages).linear,
        number(x.each).linear,
    ]
}

pub(super) open spec fn block_cell(x: Rows, u: Piece, width: int) -> Affine {
    and_dim(and_dim(and_dim(number(u.at), x.page_bytes, 4), u.row, 5), width, 2)
}

/// What the form is, term by term.
pub(super) proof fn lemma_block_terms(v: View, x: Rows, slots: Word, pages: Var)
    requires
        store_form(v, x, slots, pages) && x.blocks is Some,
    ensures
        v.rank == 6 && v.bounds == block_bounds(x, pages, v.bounds[2].constant),
        v.guards == stores_where(x, slots) + past_slot(slots, every(x)) + row_past(x),
        v.cells[0].offset == block_cell(x, piece_of(v), v.cells[0].dtype.width as int),
{
    reveal(store_form);
}

/// The live guard `g` lets item `t` store, as [`live_at`] asks it of each.
#[verifier::opaque]
spec fn lets(m: Mem, args: Args, out: Output, g: Affine, t: int) -> bool {
    not_negative(live_eval(m, args, out, g, t))
}

/// A live guard is read at the pinned point.
proof fn lemma_guard_by_pin(m: Mem, args: Args, out: Output, g: Affine, t: int, z: int)
    requires
        out.pin.get() matches Some(pin) && pinned_at(m, args, pin, t) == Some(z),
        affine_pinned(g, 1) && not_negative(val(m, args, pin_point(t, 0, z), g)),
    ensures
        lets(m, args, out, g, t),
{
    reveal(val);
    reveal(lets);
    assert(seq![t][0] == t && seq![t].len() == 1);
}

/// An item whose live guards all let it store is live.
proof fn lemma_live_by_all(m: Mem, args: Args, out: Output, t: int)
    requires
        forall|q: int| 0 <= q < out.live.len() ==> lets(m, args, out, #[trigger] out.live[q], t),
    ensures
        live_at(m, args, out, t),
{
    reveal(lets);
}

/// The guards that say when such a row is made read the item and the pinned coordinate alone.
proof fn lemma_live_pinned(x: Rows, slots: Word)
    requires
        x.blocks is Some,
    ensures
        ({
            let live = stores_where(x, slots);
            live.len() == 2 && affine_pinned(live[0], 1) && affine_pinned(live[1], 1)
        }),
{
    let k = x.blocks->Some_0.every;
    lemma_pinned_number(0);
    lemma_pinned_number(1);
    lemma_pinned_word(number(0), 1, slots, 0, 0);
    lemma_pinned_dim(number(1), -k, 3);
    lemma_pinned_word(and_dim(number(1), -k, 3), 1, slots, 0, 0);
}

impl Step {
    /// The guards of a store by blocks that name the slot: it has one, and `k * z` is one more.
    proof fn lemma_slot_guards(self, w: Point)
        requires
            self.sized() && self.there() && self.x.blocks is Some,
            w.len() > 3 && 0 <= w[0] < self.rows().items,
        ensures
            ({
                let (s, k) = (self.rows().at(w[0]), every(self.x));
                let (live, past) = (stores_where(self.x, self.slots), past_slot(self.slots, k));
                &&& live.len() == 2 && past.len() == 2
                &&& val(self.m, self.args, w, live[0]) == Some(s)
                &&& val(self.m, self.args, w, live[1]) == Some(s + 1 - k * w[3])
                &&& val(self.m, self.args, w, past[0]) == Some(s + k - k * w[3])
                &&& val(self.m, self.args, w, past[1]) == Some(k * w[3] - 1 - s)
            }),
    {
        let (m, args, t) = (self.m, self.args, self.slots);
        let (k, s) = (every(self.x), self.rows().at(w[0]));
        self.lemma_slot(w[0]);
        lemma_mul_unary_negation(k, w[3]);
        assert(w[0] + 0 == w[0]);
        lemma_val_number(m, args, w, 0);
        lemma_word_val(m, args, w, number(0), 1, (t, 0, 0), (0, s));
        lemma_val_number(m, args, w, 1);
        lemma_dim_val(m, args, w, number(1), -k, 3, 1);
        lemma_word_val(m, args, w, and_dim(number(1), -k, 3), 1, (t, 0, 0), (1 - k * w[3], s));
        lemma_val_number(m, args, w, k);
        lemma_dim_val(m, args, w, number(k), -k, 3, k);
        lemma_word_val(m, args, w, and_dim(number(k), -k, 3), 1, (t, 0, 0), (k - k * w[3], s));
        lemma_val_number(m, args, w, -1);
        lemma_dim_val(m, args, w, number(-1), k, 3, -1);
        lemma_word_val(m, args, w, and_dim(number(-1), k, 3), -1, (t, 0, 0), (-1 + k * w[3], s));
    }

    /// Those that name the page and the row.
    proof fn lemma_row_guards(self, w: Point)
        requires
            w.len() == 6,
        ensures
            ({
                let (c, past) = (row_past(self.x), self.x.each * w[4] + w[5] + 1 - w[3]);
                &&& c.len() == 2 && val(self.m, self.args, w, c[0]) == Some(past)
                &&& val(self.m, self.args, w, c[1]) == Some(-past)
            }),
    {
        let (m, args, e) = (self.m, self.args, self.x.each);
        lemma_mul_unary_negation(e, w[4]);
        let a = and_dim(number(1), e, 4);
        lemma_val_number(m, args, w, 1);
        lemma_dim_val(m, args, w, number(1), e, 4, 1);
        lemma_dim_val(m, args, w, a, 1, 5, 1 + e * w[4]);
        lemma_dim_val(m, args, w, and_dim(a, 1, 5), -1, 3, 1 + e * w[4] + w[5]);
        let b = and_dim(number(-1), 1, 3);
        lemma_val_number(m, args, w, -1);
        lemma_dim_val(m, args, w, number(-1), 1, 3, -1);
        lemma_dim_val(m, args, w, b, -e, 4, -1 + w[3]);
        lemma_dim_val(m, args, w, and_dim(b, -e, 4), -1, 5, -1 + w[3] - e * w[4]);
    }

    /// The guards of a store by blocks.
    proof fn lemma_block_guards(self, w: Point)
        requires
            self.sized() && self.there() && self.x.blocks is Some,
            w.len() == 6 && 0 <= w[0] < self.rows().items,
        ensures
            ({
                let (n, x) = (self.rows(), self.x);
                let gs = stores_where(x, self.slots) + past_slot(self.slots, every(x)) + row_past(
                    x,
                );
                guards_hold(self.m, self.args, w, gs) <==> {
                    &&& 0 <= n.at(w[0]) && every(x) * w[3] == n.at(w[0]) + 1
                    &&& w[3] == x.each * w[4] + w[5] + 1
                }
            }),
    {
        let (m, args, x) = (self.m, self.args, self.x);
        let (a, b, c) = (stores_where(x, self.slots), past_slot(self.slots, every(x)), row_past(x));
        self.lemma_sized();
        self.lemma_slot_guards(w);
        self.lemma_row_guards(w);
        lemma_guards_and(m, args, w, a + b, c);
        lemma_guards_and(m, args, w, a, b);
        lemma_two_guards(m, args, w, a);
        lemma_two_guards(m, args, w, b);
        lemma_two_guards(m, args, w, c);
    }

    /// The box of such a store.
    proof fn lemma_block_box(self, wide: int, w: Point)
        requires
            self.sized(),
        ensures
            in_box(self.args, w, 6, block_bounds(self.x, self.pages, wide)) <==> {
                &&& w.len() == 6 && 0 <= w[0] < self.rows().items && w[1] == 0 && 0 <= w[2] < wide
                &&& var_val(self.args, Seq::empty(), self.pages) matches Some(pages) && 0 <= w[3]
                    < 1 + self.x.each * pages && 0 <= w[4] < pages && 0 <= w[5] < self.x.each
            },
    {
        let (args, x, bs) = (self.args, self.x, block_bounds(self.x, self.pages, wide));
        self.lemma_sized();
        lemma_box_of_six(args, w, bs);
        assert(bs[0] == x.items);
        assert(bound(args, w, bs[1]) == Some(1int) && bound(args, w, bs[2]) == Some(wide) && bound(
            args,
            w,
            bs[5],
        ) == Some(x.each)) by {
            broadcast use lemma_bound_number;

        }
        assert(bound(args, w, bs[4]) == plus(Some(0int), 1, var_val(args, w, self.pages))) by {
            lemma_bound_var(args, w, 1, self.pages);
        }
        assert(bound(args, w, bs[3]) == plus(Some(1int), x.each, var_val(args, w, self.pages))) by {
            reveal(bound);
            lemma_var_linear(args, w, number(1), x.each, self.pages);
            lemma_number_linear(args, w, 1);
        }
    }

    /// **The points of a store by blocks, in numbers.**
    pub(super) proof fn lemma_block_point(self, v: View, w: Point)
        requires
            self.ready() && store_form(v, self.x, self.slots, self.pages) && self.x.blocks is Some,
        ensures
            point_ok(self.m, self.args, v, w) <==> puts_at(self, v.bounds[2].constant, w),
    {
        let (n, x, wide) = (self.rows(), self.x, v.bounds[2].constant);
        lemma_block_terms(v, x, self.slots, self.pages);
        self.lemma_sized();
        self.lemma_block_box(wide, w);
        if w.len() == 6 && 0 <= w[0] < n.items {
            self.lemma_block_guards(w);
            self.lemma_past_is_row(w[0], w[3], w[4], w[5]);
            if 0 <= w[4] < n.pages {
                lemma_next_multiple(x.each, w[4], n.pages);
                lemma_mul_nonnegative(x.each, w[4]);
            }
        }
    }

    /// `k * z` is one more than the slot just where the slot is the last position of the block in
    /// row `z - 1` of the pool.
    proof fn lemma_past_is_row(self, t: int, z: int, p: int, i: int)
        requires
            self.sized(),
        ensures
            z == self.x.each * p + i + 1 ==> (every(self.x) * z == self.rows().at(t) + 1
                <==> self.rows().at(t) == self.rows().row(p, self.rows().ends(i))),
    {
        let (k, each) = (every(self.x), self.x.each);
        self.lemma_sized();
        if z == each * p + i + 1 {
            lemma_mul_is_distributive_add(k, each * p + i, 1);
            lemma_mul_is_distributive_add(k, each * p, i);
            lemma_mul_is_associative(k, each, p);
        }
    }

    /// Where the cell of such a store lies at a point.
    pub(super) proof fn lemma_block_at(self, v: View, w: Point)
        requires
            store_form(v, self.x, self.slots, self.pages) && self.x.blocks is Some && w.len() == 6,
        ensures
            val(self.m, self.args, w, v.cells[0].offset) == Some(
                self.x.page_bytes * w[4] + piece_of(v).at + piece_of(v).row * w[5]
                    + v.cells[0].dtype.width * w[2],
            ),
    {
        lemma_block_terms(v, self.x, self.slots, self.pages);
        let (u, width) = (piece_of(v), v.cells[0].dtype.width as int);
        assert(val(self.m, self.args, w, block_cell(self.x, u, width)) == Some(
            u.at + self.x.page_bytes * w[4] + u.row * w[5] + width * w[2],
        )) by {
            broadcast use group_values;

        }
    }

    /// The pin of such an output says one more than the row, for an item whose slot ends a block.
    proof fn lemma_block_pin(self, t: int, p: int, i: int)
        requires
            self.ready() && self.x.blocks is Some && 0 <= t < self.rows().items,
            0 <= p < self.rows().pages && 0 <= i < self.x.each && 0 <= self.rows().at(t),
            self.rows().at(t) == self.rows().row(p, self.rows().ends(i)),
        ensures
            stores_by(self.x, self.slots, self.pages) matches Some(pin) && pinned_at(
                self.m,
                self.args,
                pin,
                t,
            ) == Some(self.x.each * p + i + 1),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        let (k, s, z) = (every(x), n.at(t), x.each * p + i + 1);
        let pin = stores_by(x, self.slots, self.pages)->Some_0;
        self.lemma_sized();
        n.lemma_known();
        self.lemma_past_is_row(t, z, p, i);
        assert(pin_count(args, pin) == 1 + x.each * n.pages) by {
            reveal(Step::sized);
            lemma_var_linear(args, Seq::empty(), number(1), x.each, self.pages);
            lemma_number_linear(args, Seq::empty(), 1);
            assert(var_val(args, Seq::empty(), self.pages) is Some);
            lemma_mul_nonnegative(x.each, n.pages);
        }
        lemma_next_multiple(x.each, p, n.pages);
        lemma_mul_nonnegative(x.each, p);
        assert forall|y: int| #[trigger]
            pin_hit(m, args, pin, t, y) == (s + 1 <= k * y <= s + k) by {
            let w = pin_point(t, 0, y);
            assert(w.len() == 4 && w[0] == t && w[3] == y);
            lemma_two_guards(m, args, w, pin.guards);
            self.lemma_slot_guards(w);
        }
        assert(pin_hit(m, args, pin, t, z));
        assert forall|y: int|
            0 <= y < pin_count(args, pin) && #[trigger] pin_hit(m, args, pin, t, y) implies y
            == z by {
            // A multiple of `k` between `s + 1` and `s + k` is the one that is `s + 1`.
            if z < y {
                lemma_next_multiple(k, z, y);
            } else if y < z {
                lemma_next_multiple(k, y, z);
            }
        }
        lemma_pinned_at(m, args, pin, t, z);
    }

    /// **Such an item does make the row.**
    pub(super) proof fn lemma_block_live(self, out: Output, t: int, p: int, i: int)
        requires
            self.ready() && self.x.blocks is Some && 0 <= t < self.rows().items,
            0 <= p < self.rows().pages && 0 <= i < self.x.each && 0 <= self.rows().at(t),
            self.rows().at(t) == self.rows().row(p, self.rows().ends(i)),
            out.pin.get() == stores_by(self.x, self.slots, self.pages),
            out.live == stores_where(self.x, self.slots),
        ensures
            live_at(self.m, self.args, out, t),
    {
        let z = self.x.each * p + i + 1;
        let w = pin_point(t, 0, z);
        self.lemma_block_pin(t, p, i);
        self.lemma_past_is_row(t, z, p, i);
        assert(w.len() == 4 && w[0] == t && w[3] == z);
        self.lemma_slot_guards(w);
        lemma_live_pinned(self.x, self.slots);
        lemma_guard_by_pin(self.m, self.args, out, out.live[0], t, z);
        lemma_guard_by_pin(self.m, self.args, out, out.live[1], t, z);
        assert forall|q: int| 0 <= q < out.live.len() implies lets(
            self.m,
            self.args,
            out,
            #[trigger] out.live[q],
            t,
        ) by {
            assert(q == 0 || q == 1);
        }
        lemma_live_by_all(self.m, self.args, out, t);
    }
}

} // verus!
