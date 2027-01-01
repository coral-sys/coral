//! **The facts of the store, in numbers** ([`Step::lemma_slots_are_own`] and the three before it):
//! a live slot is a row of the pool, no two are one, none holds a position from before the step,
//! and each is the place of its item's own position.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_step::*;
use super::goes_on_step::Step; // its impl stands in a plain build too
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::entry; // the core has another of this name
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::*;
#[cfg(verus_keep_ghost)]
use super::rows_of_pages::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_commutative, lemma_mul_is_distributive_sub, lemma_mul_strictly_positive,
    lemma_mul_unary_negation,
};
use vstd::prelude::*;

verus! {

impl Step {
    /// Item `t` is in the box of a fact about items.
    pub(super) proof fn lemma_item(self, t: int)
        requires
            self.sized(),
            0 <= t < self.rows().items,
        ensures
            in_box(self.args, seq![t], 1, seq![self.x.items]),
    {
        self.lemma_sized();
        let bs = seq![self.x.items];
        lemma_box(self.args, seq![t], bs);
        assert(bs[0] == self.x.items);
    }

    /// The value of `slots[t]` as a term.
    pub(super) proof fn lemma_slot_term(self, t: int)
        ensures
            val(self.m, self.args, seq![t], slot_at(self.slots)) == entry(
                self.m,
                self.args,
                self.slots,
                t,
            ),
    {
        broadcast use group_values;

        assert(seq![t][0] + 0 == t);
    }

    /// F1 at one item.
    pub(super) proof fn lemma_in_pool(self, t: int)
        requires
            self.sized(),
            said(self.m, self.args, slots_in_pool(self.x, self.slots, self.pages)),
            0 <= t < self.rows().items,
        ensures
            entry(self.m, self.args, self.slots, t) is Some,
            0 <= self.rows().at(t) ==> self.rows().at(t) < self.x.page * self.rows().pages,
    {
        reveal(Step::slot_of);
        let (m, args, x) = (self.m, self.args, self.x);
        let (pt, guards) = (seq![t], seq![slot_at(self.slots)]);
        let c = and_word(and_var(number(-1), x.page, self.pages), -1, entry_of(self.slots, 0, 0));
        self.lemma_item(t);
        lemma_told(m, args, seq![x.items], guards, c, pt);
        self.lemma_slot_term(t);
        assert(guards[0] == slot_at(self.slots));
        assert(val(m, args, pt, guards[0]) is Some);
        lemma_one_guard(m, args, pt, slot_at(self.slots));
        self.lemma_sized();
        broadcast use group_values;

        assert(val(m, args, pt, c) == plus(
            plus(Some(-1int), x.page, var_val(args, pt, self.pages)),
            -1,
            entry(m, args, self.slots, t),
        ));
    }

    /// F1.
    pub(super) proof fn lemma_slots_in_pool(self)
        requires
            self.sized() && self.tables_there(),
            said(self.m, self.args, slots_in_pool(self.x, self.slots, self.pages)),
        ensures
            self.rows().slots_in_pool() && self.there(),
    {
        let n = self.rows();
        assert forall|t: int| 0 <= t < n.items implies #[trigger] entry(
            self.m,
            self.args,
            self.slots,
            t,
        ) is Some by {
            self.lemma_in_pool(t);
        }
        reveal(Step::there);
        assert forall|t: int| 0 <= t < n.items && 0 <= #[trigger] n.at(t) implies n.at(t) < n.page
            * n.pages by {
            self.lemma_in_pool(t);
        }
    }

    /// F2.
    pub(super) proof fn lemma_slots_differ(self)
        requires
            self.sized() && self.there(),
            said(self.m, self.args, slots_distinct(self.x, self.slots)),
        ensures
            self.rows().slots_differ(),
    {
        let n = self.rows();
        let g = slot_at(self.slots);
        assert forall|t: int, u: int|
            0 <= t < n.items && 0 <= u < n.items && t != u && 0 <= #[trigger] n.at(t) && 0
                <= #[trigger] n.at(u) implies n.at(t) != n.at(u) by {
            self.lemma_item(t);
            self.lemma_item(u);
            self.lemma_slot(t);
            self.lemma_slot(u);
            self.lemma_slot_term(t);
            self.lemma_slot_term(u);
            lemma_one_guard(self.m, self.args, seq![t], g);
            lemma_one_guard(self.m, self.args, seq![u], g);
            lemma_told_distinct(self.m, self.args, self.x.items, g, g, t, u);
        }
    }

    /// The two terms of F3 at an old row.
    pub(super) proof fn lemma_free_terms(self, b: Point)
        requires
            self.tables_there() && self.most <= self.rows().held,
            b.len() == 3 && 0 <= b[0] < self.rows().requests <= self.most,
            0 <= b[1] < self.x.row,
        ensures
            val(self.m, self.args, b, old_guard(self.x)) == Some(
                self.rows().before(b[0]) - 1 - self.rows().position(b[0], b[1], b[2]),
            ),
            val(
                self.m,
                self.args,
                b,
                and_dim(
                    and_word(number(0), self.x.page, page_of(self.x.table, self.x.row, 0, 1)),
                    1,
                    2,
                ),
            ) == Some(self.rows().row(self.rows().page_of(b[0], b[1]), b[2])),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        let had = n.before(b[0]) - 1;
        lemma_val_number(m, args, b, -1);
        self.lemma_behind_terms(b, number(-1), 0, -1);
        lemma_mul_unary_negation(x.page, b[1]);
        lemma_mul_unary_negation(x.page, (n.gone)(b[0]));
        self.lemma_gone_term(b, and_before(number(-1), x, 0), -x.page, 0, had);
        let c = and_gone(and_before(number(-1), x, 0), x, -x.page, 0);
        let left = had - x.page * (n.gone)(b[0]);
        lemma_dim_val(m, args, b, c, -x.page, 1, left);
        lemma_dim_val(m, args, b, and_dim(c, -x.page, 1), -1, 2, left - x.page * b[1]);
        self.lemma_listed(b[0], b[1]);
        let y = n.page_of(b[0], b[1]);
        lemma_val_number(m, args, b, 0);
        lemma_page_val(m, args, b, number(0), x.page, (x.table, x.row, 0, 1), (0, y));
        let d = and_word(number(0), x.page, page_of(x.table, x.row, 0, 1));
        lemma_dim_val(m, args, b, d, 1, 2, x.page * y);
    }

    /// A request of the step, a page of its table and a place in it are in the box of F3.
    pub(super) proof fn lemma_old_box(self, b: Point)
        requires
            self.sized() && b.len() == 3 && 0 <= b[0] < self.rows().requests,
            0 <= b[1] < self.x.row && 0 <= b[2] < self.x.page,
        ensures
            in_box(
                self.args,
                b,
                3,
                seq![self.x.requests, number(self.x.row).linear, number(self.x.page).linear],
            ),
    {
        let bs = seq![self.x.requests, number(self.x.row).linear, number(self.x.page).linear];
        self.lemma_sized();
        lemma_bound_number(self.args, b, self.x.row);
        lemma_bound_number(self.args, b, self.x.page);
        lemma_box_of_three(self.args, b, bs);
    }

    /// An old row is a point of the right side of F3.
    pub(super) proof fn lemma_old_point(self, b: Point)
        requires
            self.sized() && self.there() && self.rows().requests <= self.most <= self.rows().held,
            b.len() == 3 && 0 <= b[0] < self.rows().requests,
            0 <= b[1] < self.x.row && 0 <= b[2] < self.x.page,
            self.rows().position(b[0], b[1], b[2]) < self.rows().before(b[0]),
        ensures
            in_box(
                self.args,
                b,
                3,
                seq![self.x.requests, number(self.x.row).linear, number(self.x.page).linear],
            ),
            guards_hold(self.m, self.args, b, seq![old_guard(self.x)]),
            val(
                self.m,
                self.args,
                b,
                and_dim(
                    and_word(number(0), self.x.page, page_of(self.x.table, self.x.row, 0, 1)),
                    1,
                    2,
                ),
            ) == Some(self.rows().row(self.rows().page_of(b[0], b[1]), b[2])),
    {
        self.lemma_old_box(b);
        assert(self.tables_there()) by {
            reveal(Step::there);
        }
        self.lemma_free_terms(b);
        lemma_one_guard(self.m, self.args, b, old_guard(self.x));
    }

    /// An item with a slot is a point of the left side of F3, and its value is the slot.
    proof fn lemma_slot_point(self, t: int)
        requires
            self.sized() && self.there() && 0 <= t < self.rows().items && 0 <= self.rows().at(t),
        ensures
            in_box(self.args, seq![t], 1, seq![self.x.items]),
            guards_hold(self.m, self.args, seq![t], seq![slot_at(self.slots)]),
            val(self.m, self.args, seq![t], slot_at(self.slots)) == Some(self.rows().at(t)),
    {
        self.lemma_item(t);
        self.lemma_slot(t);
        self.lemma_slot_term(t);
        lemma_one_guard(self.m, self.args, seq![t], slot_at(self.slots));
    }

    /// F3 at one item and one old row.
    pub(super) proof fn lemma_free_of(self, t: int, r: int, p: int, i: int)
        requires
            self.sized() && self.there() && self.rows().requests <= self.most <= self.rows().held,
            said(self.m, self.args, slots_free(self.x, self.slots)),
            0 <= t < self.rows().items && 0 <= self.rows().at(t),
            0 <= r < self.rows().requests && 0 <= p < self.x.row && 0 <= i < self.x.page,
            self.rows().position(r, p, i) < self.rows().before(r),
        ensures
            self.rows().at(t) != self.rows().row(self.rows().page_of(r, p), i),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        let g = slot_at(self.slots);
        let free = old_guard(x);
        let place = and_dim(and_word(number(0), x.page, page_of(x.table, x.row, 0, 1)), 1, 2);
        let l = Family { rank: 1, bounds: seq![x.items], guards: seq![g], value: g };
        let old = Family {
            rank: 3,
            bounds: seq![x.requests, number(x.row).linear, number(x.page).linear],
            guards: seq![free],
            value: place,
        };
        let (a, b) = (seq![t], seq![r, p, i]);
        self.lemma_slot_point(t);
        self.lemma_old_point(b);
        lemma_told_apart(m, args, l, old, a, b);
    }

    /// F3.
    pub(super) proof fn lemma_old_rows_free(self)
        requires
            self.sized() && self.there() && self.rows().requests <= self.most <= self.rows().held,
            said(self.m, self.args, slots_free(self.x, self.slots)),
        ensures
            self.rows().old_rows_free(),
    {
        let n = self.rows();
        assert forall|t: int, r: int, p: int, i: int|
            0 <= t < n.items && 0 <= #[trigger] n.at(t) && 0 <= r < n.requests && 0 <= p < n.listed
                && 0 <= i < n.page && n.position(r, p, i) < n.before(r) implies n.at(t)
            != #[trigger] n.row(n.page_of(r, p), i) by {
            self.lemma_free_of(t, r, p, i);
        }
    }

    /// The guard of F4 that the place is no less than that of the item's own position.
    proof fn lemma_own_low_val(self, pt: Point)
        requires
            self.tables_there() && pt.len() == 4,
            0 <= pt[1] < self.rows().requests <= self.most,
        ensures
            val(self.m, self.args, pt, own_low(self.x)) == Some(
                self.rows().position(pt[1], pt[2], pt[3]) - (self.rows().up_to(pt[1], pt[0]) - 1),
            ),
    {
        let (m, args, n, x, r) = (self.m, self.args, self.rows(), self.x, pt[1]);
        let (l, e, off) = ((n.len)(r), (n.first)(r + 1), x.page * (n.gone)(r));
        let y = n.row(pt[2], pt[3]) + off;
        self.lemma_words(r);
        assert(r + 0 == r);
        lemma_val_number(m, args, pt, 0);
        let a = and_dim(number(0), x.page, 2);
        lemma_dim_val(m, args, pt, number(0), x.page, 2, 0);
        lemma_dim_val(m, args, pt, a, 1, 3, x.page * pt[2]);
        self.lemma_gone_term(pt, and_dim(a, 1, 3), x.page, 1, y - off);
        let b = and_gone(and_dim(a, 1, 3), x, x.page, 1);
        let c = and_word(b, -1, entry_of(x.len, 1, 0));
        lemma_word_val(m, args, pt, b, -1, (x.len, 1, 0), (y, l));
        let d = and_word(c, 1, entry_of(x.first, 1, 1));
        lemma_word_val(m, args, pt, c, 1, (x.first, 1, 1), (y - l, e));
        lemma_dim_val(m, args, pt, d, -1, 0, y - l + e);
    }

    /// And the one that it is no more.
    proof fn lemma_own_high_val(self, pt: Point)
        requires
            self.tables_there() && pt.len() == 4,
            0 <= pt[1] < self.rows().requests <= self.most,
        ensures
            val(self.m, self.args, pt, own_high(self.x)) == Some(
                self.rows().up_to(pt[1], pt[0]) - 1 - self.rows().position(pt[1], pt[2], pt[3]),
            ),
    {
        let (m, args, n, x, r) = (self.m, self.args, self.rows(), self.x, pt[1]);
        let (l, e, off) = ((n.len)(r), (n.first)(r + 1), x.page * (n.gone)(r));
        lemma_mul_unary_negation(x.page, pt[2]);
        lemma_mul_unary_negation(x.page, (n.gone)(r));
        let g = and_dim(number(0), 1, 0);
        lemma_val_number(m, args, pt, 0);
        lemma_dim_val(m, args, pt, number(0), 1, 0, 0);
        self.lemma_behind_terms(pt, g, 1, pt[0]);
        self.lemma_gone_term(pt, and_behind(g, x, 1), -x.page, 1, pt[0] + l - e);
        let h = and_gone(and_behind(g, x, 1), x, -x.page, 1);
        let left = pt[0] + l - e - off;
        lemma_dim_val(m, args, pt, h, -x.page, 2, left);
        lemma_dim_val(m, args, pt, and_dim(h, -x.page, 2), -1, 3, left - x.page * pt[2]);
    }

    /// What F4 says in each direction.
    pub(super) proof fn lemma_own_ends(self, pt: Point)
        requires
            self.tables_there() && self.there() && self.most <= self.rows().held,
            pt.len() == 4 && 0 <= pt[0] < self.rows().items,
            0 <= pt[1] < self.most && 0 <= pt[2] < self.x.row,
        ensures
            ({
                let n = self.rows();
                let past = n.at(pt[0]) - n.row(n.page_of(pt[1], pt[2]), pt[3]);
                &&& val(self.m, self.args, pt, own_end(self.x, self.slots, 1)) == Some(past)
                &&& val(self.m, self.args, pt, own_end(self.x, self.slots, -1)) == Some(-past)
            }),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        let (u, y) = (n.at(pt[0]), n.page_of(pt[1], pt[2]));
        self.lemma_slot(pt[0]);
        self.lemma_listed(pt[1], pt[2]);
        lemma_mul_unary_negation(x.page, y);
        assert(pt[0] + 0 == pt[0]);
        lemma_val_number(m, args, pt, 0);
        let a = and_word(number(0), 1, entry_of(self.slots, 0, 0));
        lemma_word_val(m, args, pt, number(0), 1, (self.slots, 0, 0), (0, u));
        lemma_page_val(m, args, pt, a, -x.page, (x.table, x.row, 1, 2), (u, y));
        let b = and_word(a, -x.page, page_of(x.table, x.row, 1, 2));
        lemma_dim_val(m, args, pt, b, -1, 3, u - x.page * y);
        let c = and_word(number(0), x.page, page_of(x.table, x.row, 1, 2));
        lemma_page_val(m, args, pt, number(0), x.page, (x.table, x.row, 1, 2), (0, y));
        lemma_dim_val(m, args, pt, c, 1, 3, x.page * y);
        lemma_word_val(
            m,
            args,
            pt,
            and_dim(c, 1, 3),
            -1,
            (self.slots, 0, 0),
            (x.page * y + pt[3], u),
        );
    }

    /// The place of an item's own position is a point of F4.
    proof fn lemma_own_place(self, pt: Point)
        requires
            self.sized() && self.there() && self.rows().requests <= self.most,
            pt.len() == 4 && 0 <= pt[0] < self.rows().items,
            self.rows().of_request(pt[0], pt[1]),
            0 <= pt[2] < self.x.row && 0 <= pt[3] < self.x.page,
            self.rows().up_to(pt[1], pt[0]) - 1 == self.rows().position(pt[1], pt[2], pt[3]),
        ensures
            ({
                let x = self.x;
                let gs = seq![from_first(x, 0, 1), to_last(x, 0, 1), own_low(x), own_high(x)];
                &&& in_box(
                    self.args,
                    pt,
                    4,
                    seq![x.items, x.requests, number(x.row).linear, number(x.page).linear],
                )
                &&& guards_hold(self.m, self.args, pt, gs)
            }),
    {
        let (m, args, x) = (self.m, self.args, self.x);
        let gs = seq![from_first(x, 0, 1), to_last(x, 0, 1), own_low(x), own_high(x)];
        let bs = seq![x.items, x.requests, number(x.row).linear, number(x.page).linear];
        self.lemma_sized();
        assert(self.tables_there()) by {
            reveal(Step::there);
        }
        self.lemma_table_terms(pt, 0, 1);
        self.lemma_own_low_val(pt);
        self.lemma_own_high_val(pt);
        lemma_bound_number(args, pt, x.row);
        lemma_bound_number(args, pt, x.page);
        lemma_box_of_four(args, pt, bs);
        lemma_four_guards(m, args, pt, gs);
    }

    /// F4 for one direction, at one item, request and place.
    pub(super) proof fn lemma_own_way(self, sign: int, t: int, r: int, p: int, i: int)
        requires
            self.sized() && self.there() && self.rows().requests <= self.most <= self.rows().held,
            said(self.m, self.args, slots_own(self.x, self.slots, sign)),
            0 <= t < self.rows().items && self.rows().of_request(t, r),
            0 <= p < self.x.row && 0 <= i < self.x.page,
            self.rows().up_to(r, t) - 1 == self.rows().position(r, p, i),
        ensures
            ({
                let past = self.rows().at(t) - self.rows().row(self.rows().page_of(r, p), i);
                if sign > 0 {
                    past >= 0
                } else {
                    past <= 0
                }
            }),
    {
        let (m, args, x) = (self.m, self.args, self.x);
        let gs = seq![from_first(x, 0, 1), to_last(x, 0, 1), own_low(x), own_high(x)];
        let bs = seq![x.items, x.requests, number(x.row).linear, number(x.page).linear];
        let pt = seq![t, r, p, i];
        let one = if sign > 0 {
            1int
        } else {
            -1int
        };
        self.lemma_own_place(pt);
        assert(self.tables_there()) by {
            reveal(Step::there);
        }
        self.lemma_own_ends(pt);
        assert(slots_own(x, self.slots, sign) == all_hold(bs, gs, own_end(x, self.slots, one)));
        lemma_told(m, args, bs, gs, own_end(x, self.slots, one), pt);
    }

    /// F4.
    pub(super) proof fn lemma_slots_are_own(self)
        requires
            self.sized() && self.there() && self.rows().requests <= self.most <= self.rows().held,
            said(self.m, self.args, slots_own(self.x, self.slots, 1)),
            said(self.m, self.args, slots_own(self.x, self.slots, -1)),
        ensures
            self.rows().slots_are_own(),
    {
        let n = self.rows();
        assert forall|t: int, r: int, p: int, i: int|
            0 <= t < n.items && #[trigger] n.of_request(t, r) && 0 <= p < n.listed && 0 <= i
                < n.page && n.up_to(r, t) - 1 == #[trigger] n.position(r, p, i) implies n.at(t)
            == n.row(n.page_of(r, p), i) by {
            self.lemma_own_way(1, t, r, p, i);
            self.lemma_own_way(-1, t, r, p, i);
        }
    }
}

/// The guard of F3: the row holds a position of the request from before the step.
pub(super) open spec fn old_guard(x: Rows) -> Affine {
    and_dim(and_dim(and_gone(and_before(number(-1), x, 0), x, -x.page, 0), -x.page, 1), -1, 2)
}

/// The two guards of F4 that name the place: the position in row `i` of the page that entry `p`
/// names is no less than the item's own, and no more.
pub(super) open spec fn own_low(x: Rows) -> Affine {
    and_dim(
        and_word(
            and_word(
                and_gone(and_dim(and_dim(number(0), x.page, 2), 1, 3), x, x.page, 1),
                -1,
                entry_of(x.len, 1, 0),
            ),
            1,
            entry_of(x.first, 1, 1),
        ),
        -1,
        0,
    )
}

pub(super) open spec fn own_high(x: Rows) -> Affine {
    and_dim(
        and_dim(and_gone(and_behind(and_dim(number(0), 1, 0), x, 1), x, -x.page, 1), -x.page, 2),
        -1,
        3,
    )
}

/// What F4 says there.
pub(super) open spec fn own_end(x: Rows, slots: Word, sign: int) -> Affine {
    let (slot, page) = (entry_of(slots, 0, 0), page_of(x.table, x.row, 1, 2));
    if sign > 0 {
        and_dim(and_word(and_word(number(0), 1, slot), -x.page, page), -1, 3)
    } else {
        and_word(and_dim(and_word(number(0), x.page, page), 1, 3), -1, slot)
    }
}

} // verus!
