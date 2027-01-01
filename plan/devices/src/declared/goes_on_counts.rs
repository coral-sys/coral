//! **How many members a read has, and how many of them were there before the step**, by the facts
//! of the contract ([`Step::lemma_members_counted`]). Text says both by sums. A window that a step
//! may be longer than, and a row for a block of positions, have words of the host for it, and the
//! facts bound each word from both sides.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_read::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_step::*;
use super::goes_on_step::Step; // its impl stands in a plain build too
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::entry; // the core has another of this name
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::*;
#[cfg(verus_keep_ghost)]
use super::rows_of_pages::*;
use super::rows_of_pages::StepRows; // the same
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

impl StepRows {
    /// What two bounds a block apart say of a count of blocks: it is no less than none, and no more
    /// than `most`.
    proof fn lemma_blocks_between(self, n: int, all: int, most: int)
        requires
            0 < self.every && 0 <= all <= self.every * most,
            self.every * n <= all < self.every * n + self.every,
        ensures
            0 <= n <= most,
    {
        let k = self.every;
        if n < 0 {
            lemma_mul_inequality(n + 1, 0, k);
            lemma_mul_is_commutative(n + 1, k);
            lemma_mul_is_distributive_add(k, n, 1);
            assert(0 * k == 0);
        }
        if most < n {
            lemma_mul_strict_inequality(most, n, k);
            lemma_mul_is_commutative(most, k);
            lemma_mul_is_commutative(n, k);
        }
    }
}

impl Step {
    /// What the contract says of the word `w` of how many members were there.
    pub(super) open spec fn had_said(self, w: Word) -> bool {
        let (m, args, x) = (self.m, self.args, self.x);
        &&& said(m, args, no_fewer(x, w)) && said(m, args, no_more(x, w))
        &&& x.blocks is None ==> exists|most: int, rows: int|
            most <= rows && #[trigger] said(m, args, items_most(x, most)) && #[trigger] said(
                m,
                args,
                had_counted(w, rows),
            )
    }

    /// What it says of a read by blocks beside the others.
    pub(super) open spec fn blocks_said(self) -> bool {
        &&& said(self.m, self.args, closed_no_more(self.x))
        &&& said(self.m, self.args, closed_no_fewer(self.x))
        &&& self.x.had matches Some(w) && self.had_said(w)
    }

    /// F9: the step has no more items than `rows`.
    pub(super) proof fn lemma_items_most(self, rows: int)
        requires
            self.sized() && said(self.m, self.args, items_most(self.x, rows)),
        ensures
            self.rows().items <= rows,
    {
        reveal(Step::sized);
        let (m, args, x) = (self.m, self.args, self.x);
        let (none, pt): (Seq<Linear>, Point) = (Seq::empty(), Seq::empty());
        let items = x.items.terms[0].1;
        lemma_box(args, pt, none);
        lemma_plain(m, args, none, and_var(number(rows), -1, items), pt);
        lemma_val_number(m, args, pt, rows);
        lemma_val_var(m, args, pt, number(rows), -1, items);
        lemma_bound_var(args, pt, 1, items);
    }

    /// `a` and `sign` times the positions of request `pt[r]` before the step, from the first that
    /// item `pt[0]` sees on.
    proof fn lemma_old_term(self, pt: Point, a: Affine, v: int, sign: int, r: nat)
        requires
            self.tables_there() && self.rows().requests <= self.most,
            r < pt.len() && 0 <= pt[r as int] < self.rows().requests,
            self.x.slid is Some ==> 0 <= pt[0] < self.rows().items,
            val(self.m, self.args, pt, a) == Some(v) && (sign == 1 || sign == -1),
        ensures
            ({
                let low = if self.x.slid is Some {
                    (self.rows().low)(pt[0])
                } else {
                    0
                };
                let old = self.rows().before(pt[r as int]) - low;
                val(self.m, self.args, pt, old_from_low(a, self.x, sign, r)) == Some(
                    if sign == 1 {
                        v + old
                    } else {
                        v - old
                    },
                )
            }),
    {
        let (m, args, x, n, q) = (self.m, self.args, self.x, self.rows(), pt[r as int]);
        let (l, e, f) = ((n.len)(q), (n.first)(q + 1), (n.first)(q));
        self.lemma_words(q);
        assert(q + 0 == q);
        let signed = |y: int|
            if sign == 1 {
                sign * y == y && -sign * y == -y
            } else {
                sign * y == -y && -sign * y == y
            };
        assert forall|y: int| #[trigger] signed(y) by {
            coral_math::index::lemma_signed(y);
        }
        assert(signed(l) && signed(e) && signed(f));
        lemma_word_val(m, args, pt, a, sign, (x.len, r, 0), (v, l));
        let b = and_word(a, sign, entry_of(x.len, r, 0));
        lemma_word_val(m, args, pt, b, -sign, (x.first, r, 1), (v + sign * l, e));
        let c = and_word(b, -sign, entry_of(x.first, r, 1));
        let u = v + sign * l + -sign * e;
        lemma_word_val(m, args, pt, c, sign, (x.first, r, 0), (u, f));
        if x.slid is Some {
            let low = (n.low)(pt[0]);
            self.lemma_low_term(
                pt,
                and_word(c, sign, entry_of(x.first, r, 0)),
                -sign,
                u + sign * f,
            );
            assert(signed(low));
        }
    }

    /// F10 behind a window, at item `t` of request `r`: `had[t]` is `old - low[t]`, or 0 where that
    /// is less.
    pub(super) proof fn lemma_had_in_window(self, w: Word, t: int, r: int)
        requires
            self.sized() && self.had_said(w) && self.x.blocks is None && self.x.had == Some(w),
            self.tables_there() && self.rows().requests <= self.most,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            entry(self.m, self.args, w, t) is Some,
            ({
                let (had, old) = (
                    self.rows().old_members(r, t),
                    self.rows().before(r) - (self.rows().low)(t),
                );
                0 <= had && old <= had && (1 <= had ==> had <= old)
            }),
    {
        self.lemma_sized();
        reveal(Step::had_by);
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, seq![t, r]);
        let (most, rows) = choose|most: int, rows: int|
            most <= rows && #[trigger] said(m, args, items_most(x, most)) && #[trigger] said(
                m,
                args,
                had_counted(w, rows),
            );
        self.lemma_items_most(most);
        let (bs, at) = (seq![number(rows).linear], seq![t]);
        let c = and_word(number(0), 1, entry_of(w, 0, 0));
        lemma_box(args, at, bs);
        lemma_bound_number(args, at, rows);
        lemma_plain(m, args, bs, c, at);
        assert(at[0] + 0 == t && pt[0] + 0 == t && pt[0] == t && pt[1] == r);
        lemma_val_number(m, args, at, 0);
        lemma_val_entry(m, args, at, number(0), 1, w, 0, 0);
        assert(entry(m, args, w, t) is Some);
        let had = entry(m, args, w, t)->Some_0;
        assert(n.old_members(r, t) == had);
        let none: Seq<Affine> = Seq::empty();
        lemma_guards(m, args, pt, none);
        lemma_val_number(m, args, pt, 0);
        lemma_word_val(m, args, pt, number(0), 1, (w, 0, 0), (0, had));
        self.lemma_old_term(pt, c, had, -1, 1);
        self.lemma_for_item(t, r, none, old_from_low(c, x, -1, 1));
        let g = and_word(number(-1), 1, entry_of(w, 0, 0));
        lemma_val_number(m, args, pt, -1);
        lemma_word_val(m, args, pt, number(-1), 1, (w, 0, 0), (-1, had));
        lemma_one_guard(m, args, pt, g);
        let old = n.before(r) - (n.low)(t);
        self.lemma_old_term(pt, number(0), 0, 1, 1);
        let d = old_from_low(number(0), x, 1, 1);
        lemma_word_val(m, args, pt, d, -1, (w, 0, 0), (old, had));
        self.lemma_for_item(t, r, seq![g], and_word(d, -1, entry_of(w, 0, 0)));
    }

    /// F10 in blocks, at request `r`: `had[r]` blocks were closed before the step.
    pub(super) proof fn lemma_had_in_blocks(self, w: Word, r: int)
        requires
            self.sized() && self.had_said(w) && self.x.blocks is Some,
            self.tables_there() && self.rows().requests <= self.most,
            0 <= r < self.rows().requests,
        ensures
            entry(self.m, self.args, w, r) matches Some(had) && every(self.x) * had
                <= self.rows().before(r) < every(self.x) * had + every(self.x),
    {
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, seq![r]);
        let (k, bs) = (every(x), seq![x.requests]);
        self.lemma_sized();
        self.lemma_one_request(r);
        assert(pt[0] + 0 == r && pt[0] + 1 == r + 1 && pt[0] == r);
        self.lemma_words(r);
        let c = and_word(number(k - 1), k, entry_of(w, 0, 0));
        lemma_plain(m, args, bs, old_from_low(c, x, -1, 0), pt);
        assert(entry(m, args, w, r) is Some) by {
            broadcast use group_values;

        }
        let had = entry(m, args, w, r)->Some_0;
        lemma_val_number(m, args, pt, k - 1);
        lemma_word_val(m, args, pt, number(k - 1), k, (w, 0, 0), (k - 1, had));
        self.lemma_old_term(pt, c, k - 1 + k * had, -1, 0);
        lemma_val_number(m, args, pt, 0);
        self.lemma_old_term(pt, number(0), 0, 1, 0);
        let d = old_from_low(number(0), x, 1, 0);
        lemma_word_val(m, args, pt, d, -k, (w, 0, 0), (n.before(r), had));
        lemma_mul_unary_negation(k, had);
        lemma_plain(m, args, bs, and_word(d, -k, entry_of(w, 0, 0)), pt);
    }

    /// F11 at item `t` of request `r`: `closed[t]` blocks are closed at its position.
    pub(super) proof fn lemma_closed(self, t: int, r: int)
        requires
            self.sized() && self.blocks_said() && self.x.blocks is Some,
            self.tables_there() && self.rows().requests <= self.most,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            entry(self.m, self.args, self.x.blocks->Some_0.closed, t) matches Some(all) && every(
                self.x,
            ) * all <= self.rows().up_to(r, t) < every(self.x) * all + every(self.x),
    {
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, seq![t, r]);
        let (k, w) = (every(x), x.blocks->Some_0.closed);
        let (l, e, none) = ((n.len)(r), (n.first)(r + 1), Seq::<Affine>::empty());
        assert(pt[0] + 0 == t && pt[0] == t && pt[1] == r && pt[1] + 0 == r);
        self.lemma_words(r);
        lemma_guards(m, args, pt, none);
        let a = and_dim(number(1), 1, 0);
        lemma_val_number(m, args, pt, 1);
        lemma_dim_val(m, args, pt, number(1), 1, 0, 1);
        self.lemma_behind_terms(pt, a, 1, 1 + t);
        let c = and_word(and_behind(a, x, 1), -k, entry_of(w, 0, 0));
        self.lemma_for_item(t, r, none, c);
        lemma_val_entry(m, args, pt, and_behind(a, x, 1), -k, w, 0, 0);
        assert(entry(m, args, w, t) is Some);
        let all = entry(m, args, w, t)->Some_0;
        lemma_mul_unary_negation(k, all);
        let b = and_dim(number(k - 2), -1, 0);
        lemma_val_number(m, args, pt, k - 2);
        lemma_dim_val(m, args, pt, number(k - 2), -1, 0, k - 2);
        lemma_word_val(m, args, pt, b, -1, (x.len, 1, 0), (k - 2 - t, l));
        let d = and_word(b, -1, entry_of(x.len, 1, 0));
        lemma_word_val(m, args, pt, d, 1, (x.first, 1, 1), (k - 2 - t - l, e));
        let f = and_word(d, 1, entry_of(x.first, 1, 1));
        lemma_word_val(m, args, pt, f, k, (w, 0, 0), (k - 2 - t - l + e, all));
        self.lemma_for_item(t, r, none, and_word(f, k, entry_of(w, 0, 0)));
    }

    /// The words that count members have values.
    pub(super) proof fn lemma_counts_there(self)
        requires
            self.sized() && self.read_said() && self.tables_there(),
            self.rows().requests <= self.most,
        ensures
            self.counts_there(),
    {
        reveal(Step::counts_there);
        reveal(Step::read_said);
        let n = self.rows();
        self.lemma_sized();
        assert forall|t: int, r: int| #[trigger] n.of_request(t, r) && 0 <= t < n.items implies {
            &&& self.x.blocks matches Some(b) ==> entry(self.m, self.args, b.closed, t) is Some
            &&& self.x.had matches Some(w) ==> entry(
                self.m,
                self.args,
                w,
                self.had_at(r, t),
            ) is Some
        } by {
            if self.x.blocks is Some {
                self.lemma_closed(t, r);
                self.lemma_had_in_blocks(self.x.had->Some_0, r);
            } else if let Some(w) = self.x.had {
                assert(self.x.slid is Some);
                self.lemma_had_in_window(w, t, r);
            }
        }
    }

    /// F5, F10 and F11 at item `t` of request `r`, where a row stands for a block.
    proof fn lemma_counted_in_blocks(self, t: int, r: int)
        requires
            self.sized() && self.read_said() && self.tables_there() && self.x.blocks is Some,
            self.rows().requests <= self.most && self.rows().requests_in_order(),
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            self.rows().counted_at(r, t),
    {
        reveal(Step::low_of);
        reveal(Step::gone_of);
        reveal(Step::reads_of);
        reveal(Step::had_by);
        reveal(Step::read_said);
        let (n, x, k) = (self.rows(), self.x, every(self.x));
        self.lemma_sized();
        self.lemma_closed(t, r);
        self.lemma_had_in_blocks(x.had->Some_0, r);
        self.lemma_length(r);
        assert(x.page * 0 == 0);
        assert((n.first)(r) <= (n.first)(r + 1) && 0 <= n.before(r));
        lemma_mul_is_associative(k, x.each, x.row);
        n.lemma_blocks_between(n.members(r, t), n.up_to(r, t), x.each * x.row);
        n.lemma_blocks_between(n.old_members(r, t), n.before(r), x.each * x.row);
    }

    /// F8 to F10 at item `t` of request `r`, where it has a window.
    proof fn lemma_counted_in_window(self, s: Slid, t: int, r: int)
        requires
            self.sized() && self.read_said() && self.tables_there() && self.x.slid == Some(s),
            self.rows().requests <= self.most && self.rows().requests_in_order(),
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            self.rows().counted_at(r, t),
    {
        reveal(Step::reads_of);
        reveal(Step::had_by);
        reveal(Step::read_said);
        let (n, x) = (self.rows(), self.x);
        self.lemma_sized();
        self.lemma_window_begins(s, t, r);
        self.lemma_window_most(s, t, r);
        let (all, had) = (n.members(r, t), n.old_members(r, t));
        assert((n.first)(r) <= (n.first)(r + 1) && 0 <= n.before(r));
        if 1 <= (n.low)(t) {
            self.lemma_window_full(s, t, r);
        }
        if let Some(w) = x.had {
            self.lemma_had_in_window(w, t, r);
        } else {
            self.lemma_few_items(s);
            self.lemma_of_request(r);
        }
        self.lemma_low(s, t);
        assert(1 * all == all && 1 * had == had);
    }

    /// F5 at item `t` of request `r`, where each item sees the whole text.
    proof fn lemma_counted_in_text(self, t: int, r: int)
        requires
            self.sized() && self.read_said() && self.tables_there(),
            self.x.slid is None && self.x.blocks is None && self.x.had is None,
            self.rows().requests <= self.most && self.rows().requests_in_order(),
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            self.rows().counted_at(r, t),
    {
        reveal(Step::low_of);
        reveal(Step::gone_of);
        reveal(Step::reads_of);
        reveal(Step::had_by);
        let (n, x) = (self.rows(), self.x);
        self.lemma_sized();
        self.lemma_length(r);
        assert(x.page * 0 == 0);
        assert((n.first)(r) <= (n.first)(r + 1) && 0 <= n.before(r));
        let (all, had) = (n.members(r, t), n.old_members(r, t));
        assert(1 * all == all && 1 * had == had);
    }

    /// **Each read has the members that its item's position closes, and those from before the step
    /// are counted right**, in numbers.
    pub(super) proof fn lemma_members_counted(self)
        requires
            self.sized() && self.read_said() && self.tables_there(),
            self.rows().requests <= self.most && self.rows().requests_in_order(),
        ensures
            self.rows().members_counted(),
    {
        let n = self.rows();
        self.lemma_sized();
        assert forall|t: int, r: int| #[trigger]
            n.of_request(t, r) && 0 <= t < n.items implies n.counted_at(r, t) by {
            if let Some(s) = self.x.slid {
                self.lemma_counted_in_window(s, t, r);
            } else if self.x.blocks is Some {
                self.lemma_counted_in_blocks(t, r);
            } else {
                self.lemma_counted_in_text(t, r);
            }
        }
    }
}

} // verus!
