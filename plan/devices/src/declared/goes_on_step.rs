//! **A step over a pool of pages in the memory at the unit's entry** ([`Step`]): the forms of
//! `goes_on` in numbers. The facts of the store and of the read are those of `rows_of_pages`, and
//! the points of the read are the rows that these speak of; those of the store are in
//! `goes_on_store`.
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_counts::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_read::*;
use super::goes_on::Rows; // a ghost struct's, also in a plain build
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::entry; // the core has another of this name
#[cfg(verus_keep_ghost)]
use super::goes_on_terms::*;
#[cfg(verus_keep_ghost)]
use super::rows_of_pages::*;
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_factor_zero, lemma_table_entry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::{Args, Mem, Var, Word}; // the same
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::memory::lemma_pinned_at;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_is_commutative, lemma_mul_is_distributive_sub, lemma_mul_strictly_positive,
    lemma_mul_unary_negation,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The step in one memory
/// A step over a pool of pages in the memory at the unit's entry: what the forms name, and what the
/// facts of the read name beside it.
pub(super) ghost struct Step {
    pub(super) m: Mem,
    pub(super) args: Args,
    pub(super) x: Rows,
    pub(super) slots: Word,
    pub(super) pages: Var,
    pub(super) most: int,
    pub(super) held: Var,
}

impl Step {
    /// The numbers of the step; a word that has no value counts as 0, and `there` says that those
    /// that are used have one.
    pub(super) open spec fn rows(self) -> StepRows {
        StepRows {
            every: every(self.x),
            each: self.x.each,
            page: self.x.page,
            listed: self.x.row,
            items: or_zero(bound(self.args, Seq::empty(), self.x.items)),
            requests: or_zero(bound(self.args, Seq::empty(), self.x.requests)),
            known: self.most,
            held: or_zero(var_val(self.args, Seq::empty(), self.held)),
            pages: or_zero(var_val(self.args, Seq::empty(), self.pages)),
            first: |r: int| self.first_of(r),
            len: |r: int| self.len_of(r),
            table: |y: int| self.entry_of_table(y),
            slot: |t: int| self.slot_of(t),
            reach: most_read(self.x),
            low: |t: int| self.low_of(t),
            gone: |r: int| self.gone_of(r),
            reads: |r: int, t: int| self.reads_of(r, t),
            had: |r: int, t: int| self.had_by(r, t),
        }
    }

    // The words of the step's tables, as numbers. Each is shut: a proof that wants to know which
    // word it is says so.
    /// `T[r]`.
    #[verifier::opaque]
    pub(super) open spec fn first_of(self, r: int) -> int {
        or_zero(entry(self.m, self.args, self.x.first, r))
    }

    /// `len[r]`.
    #[verifier::opaque]
    pub(super) open spec fn len_of(self, r: int) -> int {
        or_zero(entry(self.m, self.args, self.x.len, r))
    }

    /// Entry `y` of the page table.
    #[verifier::opaque]
    pub(super) open spec fn entry_of_table(self, y: int) -> int {
        or_zero(entry(self.m, self.args, self.x.table, y))
    }

    /// `slots[t]`.
    #[verifier::opaque]
    pub(super) open spec fn slot_of(self, t: int) -> int {
        or_zero(entry(self.m, self.args, self.slots, t))
    }

    /// The first position that item `t` reads.
    #[verifier::opaque]
    pub(super) open spec fn low_of(self, t: int) -> int {
        match self.x.slid {
            Some(s) => or_zero(entry(self.m, self.args, s.low, t)),
            None => 0,
        }
    }

    /// How many pages request `r` has given back.
    #[verifier::opaque]
    pub(super) open spec fn gone_of(self, r: int) -> int {
        match self.x.slid {
            Some(s) => or_zero(entry(self.m, self.args, s.first, r)),
            None => 0,
        }
    }

    /// `len[r] - T[r + 1]`.
    pub(super) open spec fn behind_of(self, r: int) -> int {
        self.len_of(r) - self.first_of(r + 1)
    }

    /// How many members item `t` of request `r` reads: a word in blocks, else a sum.
    #[verifier::opaque]
    pub(super) open spec fn reads_of(self, r: int, t: int) -> int {
        match self.x.blocks {
            Some(b) => or_zero(entry(self.m, self.args, b.closed, t)),
            None => self.behind_of(r) + t + 1 - self.low_of(t),
        }
    }

    /// The entry of the host's table that says how many of them are from before the step.
    pub(super) open spec fn had_at(self, r: int, t: int) -> int {
        if self.x.blocks is Some {
            r
        } else {
            t
        }
    }

    /// How many of them are from before the step: a word of the host, or a sum.
    #[verifier::opaque]
    pub(super) open spec fn had_by(self, r: int, t: int) -> int {
        match self.x.had {
            Some(w) => or_zero(entry(self.m, self.args, w, self.had_at(r, t))),
            None => self.behind_of(r) + self.first_of(r) - self.low_of(t),
        }
    }

    /// The sizes are numbers of the plan, and they have values.
    #[verifier::opaque]
    pub(super) open spec fn sized(self) -> bool {
        &&& 0 < self.x.each && 0 < self.x.row
        &&& 0 < every(self.x) && self.x.page == every(self.x) * self.x.each
        &&& self.x.slid is None || self.x.blocks is None
        &&& self.x.had is Some ==> self.x.slid is Some || self.x.blocks is Some
        &&& is_count(self.x.items) && bound(self.args, Seq::empty(), self.x.items) is Some
        &&& is_count(self.x.requests) && bound(self.args, Seq::empty(), self.x.requests) is Some
        &&& self.pages is Param
    }

    pub(super) proof fn lemma_sized(self)
        requires
            self.sized(),
        ensures
            0 < self.x.page && 0 < self.x.each && 0 < self.x.row,
            0 < every(self.x) && self.x.page == every(self.x) * self.x.each,
            self.x.blocks is None ==> self.x.page == self.x.each,
            self.x.slid is None || self.x.blocks is None,
            self.x.had is Some ==> self.x.slid is Some || self.x.blocks is Some,
            forall|pt: Point| #[trigger]
                bound(self.args, pt, self.x.items) == Some(self.rows().items),
            forall|pt: Point| #[trigger]
                bound(self.args, pt, self.x.requests) == Some(self.rows().requests),
            forall|pt: Point| #[trigger]
                var_val(self.args, pt, self.pages) == var_val(self.args, Seq::empty(), self.pages),
    {
        reveal(Step::sized);
        let (args, x) = (self.args, self.x);
        lemma_mul_strictly_positive(every(x), x.each);
        assert(1 * x.each == x.each);
        let (i, r) = (x.items.terms[0].1, x.requests.terms[0].1);
        assert forall|pt: Point| #[trigger]
            bound(args, pt, x.items) == bound(args, Seq::empty(), x.items) by {
            lemma_bound_var(args, pt, 1, i);
            lemma_bound_var(args, Seq::empty(), 1, i);
        }
        assert forall|pt: Point| #[trigger]
            bound(args, pt, x.requests) == bound(args, Seq::empty(), x.requests) by {
            lemma_bound_var(args, pt, 1, r);
            lemma_bound_var(args, Seq::empty(), 1, r);
        }
    }

    /// What the step reads of its tables has a value.
    #[verifier::opaque]
    pub(super) open spec fn there(self) -> bool {
        &&& self.tables_there()
        &&& forall|t: int|
            0 <= t < self.rows().items ==> #[trigger] entry(
                self.m,
                self.args,
                self.slots,
                t,
            ) is Some
    }

    #[verifier::opaque]
    pub(super) open spec fn tables_there(self) -> bool {
        &&& forall|r: int|
            0 <= r <= self.most ==> #[trigger] entry(self.m, self.args, self.x.first, r) is Some
        &&& forall|r: int|
            0 <= r < self.rows().requests ==> #[trigger] entry(
                self.m,
                self.args,
                self.x.len,
                r,
            ) is Some
        &&& self.x.slid matches Some(s) ==> self.slid_there(s)
        &&& forall|y: int|
            0 <= y < self.rows().held * self.x.row ==> #[trigger] entry(
                self.m,
                self.args,
                self.x.table,
                y,
            ) is Some
    }

    pub(super) open spec fn slid_there(self, s: Slid) -> bool {
        &&& forall|t: int|
            0 <= t < self.rows().items ==> #[trigger] entry(self.m, self.args, s.low, t) is Some
        &&& forall|r: int|
            0 <= r < self.rows().requests ==> #[trigger] entry(
                self.m,
                self.args,
                s.first,
                r,
            ) is Some
    }

    /// The words that count members have values, for each item with its request.
    #[verifier::opaque]
    pub(super) open spec fn counts_there(self) -> bool {
        forall|t: int, r: int| #[trigger]
            self.rows().of_request(t, r) && 0 <= t < self.rows().items ==> {
                &&& self.x.blocks matches Some(b) ==> entry(self.m, self.args, b.closed, t) is Some
                &&& self.x.had matches Some(w) ==> entry(
                    self.m,
                    self.args,
                    w,
                    self.had_at(r, t),
                ) is Some
            }
    }

    /// `a + k * low[t]`, for a term `a` of value `v`.
    pub(super) proof fn lemma_low_term(self, pt: Point, a: Affine, k: int, v: int)
        requires
            self.tables_there(),
            0 < pt.len() && 0 <= pt[0] < self.rows().items,
            val(self.m, self.args, pt, a) == Some(v),
        ensures
            val(self.m, self.args, pt, and_low(a, self.x, k)) == Some(
                v + k * (self.rows().low)(pt[0]),
            ),
    {
        reveal(Step::low_of);
        reveal(Step::tables_there);
        let low = (self.rows().low)(pt[0]);
        if let Some(s) = self.x.slid {
            assert(entry(self.m, self.args, s.low, pt[0]) is Some);
            assert(pt[0] + 0 == pt[0]);
            lemma_word_val(self.m, self.args, pt, a, k, (s.low, 0, 0), (v, low));
        } else {
            assert(low == 0);
            lemma_factor_zero(low, k);
        }
    }

    /// `a + k * first[r]`, for a term `a` of value `v`.
    pub(super) proof fn lemma_gone_term(self, pt: Point, a: Affine, k: int, r: nat, v: int)
        requires
            self.tables_there(),
            r < pt.len() && 0 <= pt[r as int] < self.rows().requests,
            val(self.m, self.args, pt, a) == Some(v),
        ensures
            val(self.m, self.args, pt, and_gone(a, self.x, k, r)) == Some(
                v + k * (self.rows().gone)(pt[r as int]),
            ),
    {
        reveal(Step::gone_of);
        reveal(Step::tables_there);
        let gone = (self.rows().gone)(pt[r as int]);
        if let Some(s) = self.x.slid {
            assert(entry(self.m, self.args, s.first, pt[r as int]) is Some);
            assert(pt[r as int] + 0 == pt[r as int]);
            lemma_word_val(self.m, self.args, pt, a, k, (s.first, r, 0), (v, gone));
        } else {
            assert(gone == 0);
            lemma_factor_zero(gone, k);
        }
    }

    /// The words of request `r`.
    pub(super) proof fn lemma_words(self, r: int)
        requires
            self.tables_there(),
            0 <= r < self.rows().requests <= self.most,
        ensures
            entry(self.m, self.args, self.x.first, r) == Some((self.rows().first)(r)),
            entry(self.m, self.args, self.x.first, r + 1) == Some((self.rows().first)(r + 1)),
            entry(self.m, self.args, self.x.len, r) == Some((self.rows().len)(r)),
    {
        reveal(Step::first_of);
        reveal(Step::len_of);
        reveal(Step::tables_there);
        assert(entry(self.m, self.args, self.x.first, r) is Some);
        assert(entry(self.m, self.args, self.x.first, r + 1) is Some);
        assert(entry(self.m, self.args, self.x.len, r) is Some);
    }

    /// The word of entry `p` of the page table of request `r`.
    pub(super) proof fn lemma_listed(self, r: int, p: int)
        requires
            self.tables_there(),
            0 <= r < self.rows().held && 0 <= p < self.x.row,
        ensures
            entry(self.m, self.args, self.x.table, r * self.x.row + p) == Some(
                self.rows().page_of(r, p),
            ),
    {
        reveal(Step::entry_of_table);
        reveal(Step::tables_there);
        lemma_table_entry(self.x.row, r, p, self.rows().held);
        lemma_mul_is_commutative(self.x.row, r);
        lemma_mul_is_commutative(self.x.row, self.rows().held);
        assert(entry(self.m, self.args, self.x.table, r * self.x.row + p) is Some);
    }

    /// The slot of item `t`.
    pub(super) proof fn lemma_slot(self, t: int)
        requires
            self.there(),
            0 <= t < self.rows().items,
        ensures
            entry(self.m, self.args, self.slots, t) == Some(self.rows().at(t)),
    {
        reveal(Step::slot_of);
        reveal(Step::there);
        assert(entry(self.m, self.args, self.slots, t) is Some);
    }

    /// The terms about the tables, at item `pt[t]` and request `pt[r]`.
    pub(super) proof fn lemma_table_terms(self, pt: Point, t: nat, r: nat)
        requires
            self.tables_there(),
            t < pt.len() && r < pt.len(),
            0 <= pt[r as int] < self.rows().requests <= self.most,
        ensures
            val(self.m, self.args, pt, from_first(self.x, t, r)) == Some(
                pt[t as int] - (self.rows().first)(pt[r as int]),
            ),
            val(self.m, self.args, pt, to_last(self.x, t, r)) == Some(
                (self.rows().first)(pt[r as int] + 1) - 1 - pt[t as int],
            ),
    {
        let (m, args, x) = (self.m, self.args, self.x);
        let (f, e) = ((self.rows().first)(pt[r as int]), (self.rows().first)(pt[r as int] + 1));
        self.lemma_words(pt[r as int]);
        assert(pt[r as int] + 0 == pt[r as int]);
        lemma_val_number(m, args, pt, 0);
        lemma_dim_val(m, args, pt, number(0), 1, t, 0);
        lemma_word_val(
            m,
            args,
            pt,
            and_dim(number(0), 1, t),
            -1,
            (x.first, r, 0),
            (pt[t as int], f),
        );
        lemma_val_number(m, args, pt, -1);
        lemma_word_val(m, args, pt, number(-1), 1, (x.first, r, 1), (-1, e));
        lemma_dim_val(m, args, pt, and_word(number(-1), 1, entry_of(x.first, r, 1)), -1, t, e - 1);
    }

    /// `a + len[r] - T[r + 1]`, and `+ T[r]`, for a term `a` of value `v`.
    pub(super) proof fn lemma_behind_terms(self, pt: Point, a: Affine, r: nat, v: int)
        requires
            self.tables_there(),
            r < pt.len() && 0 <= pt[r as int] < self.rows().requests <= self.most,
            val(self.m, self.args, pt, a) == Some(v),
        ensures
            ({
                let (n, q) = (self.rows(), pt[r as int]);
                let had = v + (n.len)(q) - (n.first)(q + 1);
                &&& val(self.m, self.args, pt, and_behind(a, self.x, r)) == Some(had)
                &&& val(self.m, self.args, pt, and_before(a, self.x, r)) == Some(had + (n.first)(q))
            }),
    {
        let (m, args, x, n, q) = (self.m, self.args, self.x, self.rows(), pt[r as int]);
        self.lemma_words(q);
        assert(q + 0 == q);
        lemma_word_val(m, args, pt, a, 1, (x.len, r, 0), (v, (n.len)(q)));
        let b = and_word(a, 1, entry_of(x.len, r, 0));
        lemma_word_val(m, args, pt, b, -1, (x.first, r, 1), (v + (n.len)(q), (n.first)(q + 1)));
        lemma_word_val(
            m,
            args,
            pt,
            and_behind(a, x, r),
            1,
            (x.first, r, 0),
            (v + (n.len)(q) - (n.first)(q + 1), (n.first)(q)),
        );
    }

    // ------------------------------------------------------------ The facts of the read
    /// What the read asks for: F5 to F9.
    #[verifier::opaque]
    pub(super) open spec fn read_said(self) -> bool {
        let (m, args, x) = (self.m, self.args, self.x);
        let each = seq![number(self.most).linear];
        let none: Seq<Affine> = Seq::empty();
        &&& said(m, args, all_hold(lengths_of(x, self.most), none, length_left(x)))
        &&& said(m, args, all_hold(Seq::empty(), none, and_var(number(-self.most), 1, self.held)))
        &&& said(
            m,
            args,
            all_hold(
                seq![and_var(number(0), x.row, self.held).linear],
                none,
                and_word(number(0), 1, entry_of(x.table, 0, 0)),
            ),
        )
        &&& said(m, args, all_hold(each, none, and_word(number(0), 1, entry_of(x.first, 0, 0))))
        &&& said(
            m,
            args,
            all_hold(
                each,
                none,
                and_word(
                    and_word(number(0), 1, entry_of(x.first, 0, 1)),
                    -1,
                    entry_of(x.first, 0, 0),
                ),
            ),
        )
        &&& said(m, args, all_hold(seq![x.requests], none, and_before(number(0), x, 0)))
        &&& said(
            m,
            args,
            all_hold(Seq::empty(), none, and_var(number(self.most), -1, x.requests.terms[0].1)),
        )
        &&& x.slid matches Some(s) ==> self.slid_said(s)
        &&& x.blocks is Some ==> self.blocks_said()
    }

    /// What the read through a window asks for beside the others.
    pub(super) open spec fn slid_said(self, s: Slid) -> bool {
        let (m, args, x) = (self.m, self.args, self.x);
        &&& said(m, args, all_listed(x, s))
        &&& said(m, args, first_counted(x, s)) && said(m, args, low_counted(x, s))
        &&& said(m, args, low_listed(x, s))
        &&& said(m, args, in_window(x, s)) && said(m, args, window_full(x, s))
        &&& match x.had {
            Some(w) => 0 < s.window && self.had_said(w),
            None => exists|rows: int|
                rows <= s.window && #[trigger] said(m, args, items_most(x, rows)),
        }
    }

    /// F7, and that the table has room for the requests that are spoken of.
    pub(super) proof fn lemma_sizes(self)
        requires
            self.sized() && self.read_said(),
        ensures
            self.rows().requests <= self.most <= self.rows().held,
            forall|pt: Point|
                #![trigger var_val(self.args, pt, self.held)]
                pt.len() >= 1 ==> var_val(self.args, pt, self.held) == Some(self.rows().held),
    {
        reveal(Step::read_said);
        reveal(Step::sized);
        let (m, args, x) = (self.m, self.args, self.x);
        let (none, pt): (Seq<Linear>, Point) = (Seq::empty(), Seq::empty());
        let step = x.requests.terms[0].1;
        lemma_box(args, pt, none);
        lemma_plain(m, args, none, and_var(number(-self.most), 1, self.held), pt);
        lemma_plain(m, args, none, and_var(number(self.most), -1, step), pt);
        lemma_val_number(m, args, pt, -self.most);
        lemma_val_var(m, args, pt, number(-self.most), 1, self.held);
        lemma_val_number(m, args, pt, self.most);
        lemma_val_var(m, args, pt, number(self.most), -1, step);
        lemma_bound_var(args, pt, 1, step);
    }

    /// F9: the step has no more items than the window has positions, where no word says how many
    /// members were there.
    pub(super) proof fn lemma_few_items(self, s: Slid)
        requires
            self.sized() && self.slid_said(s) && self.x.had is None,
        ensures
            self.rows().items <= s.window,
    {
        let rows = choose|rows: int|
            rows <= s.window && #[trigger] said(self.m, self.args, items_most(self.x, rows));
        self.lemma_items_most(rows);
    }

    /// Request `r` is in the box of a fact about the step's requests.
    pub(super) proof fn lemma_one_request(self, r: int)
        requires
            self.sized() && 0 <= r < self.rows().requests,
        ensures
            in_box(self.args, seq![r], 1, seq![self.x.requests]),
    {
        self.lemma_sized();
        let bs = seq![self.x.requests];
        lemma_box(self.args, seq![r], bs);
        assert(bs[0] == self.x.requests);
    }

    /// F5: how long request `r` is.
    pub(super) proof fn lemma_length(self, r: int)
        requires
            self.sized() && self.read_said(),
            0 <= r < self.rows().requests <= self.most,
        ensures
            entry(self.m, self.args, self.x.len, r) is Some,
            self.x.slid matches Some(s) ==> entry(self.m, self.args, s.first, r) is Some,
            self.rows().listed_at(r, (self.rows().len)(r)) <= self.x.page * self.x.row,
    {
        reveal(Step::len_of);
        reveal(Step::gone_of);
        reveal(Step::read_said);
        let (m, args, x) = (self.m, self.args, self.x);
        let (bs, pt) = (lengths_of(x, self.most), seq![r]);
        assert(in_box(args, pt, bs.len(), bs)) by {
            if x.slid is Some {
                self.lemma_one_request(r);
            } else {
                lemma_bound_number(args, pt, self.most);
                lemma_box(args, pt, bs);
            }
        }
        lemma_plain(m, args, bs, length_left(x), pt);
        broadcast use group_values;

        assert(pt[0] + 0 == r);
        assert(self.x.page * 0 == 0);
    }

    /// F5 and F8 at one request of a step whose items have a window.
    pub(super) proof fn lemma_lists(self, s: Slid, r: int)
        requires
            self.sized() && self.slid_said(s) && self.x.slid == Some(s),
            0 <= r < self.rows().requests,
        ensures
            entry(self.m, self.args, s.listed, r) matches Some(l) && self.rows().listed_at(
                r,
                (self.rows().len)(r),
            ) <= l,
    {
        reveal(Step::len_of);
        reveal(Step::gone_of);
        let (m, args, x) = (self.m, self.args, self.x);
        let (bs, pt) = (seq![x.requests], seq![r]);
        self.lemma_one_request(r);
        let c = and_word(
            and_word(and_word(number(0), 1, entry_of(s.listed, 0, 0)), -1, entry_of(x.len, 0, 0)),
            x.page,
            entry_of(s.first, 0, 0),
        );
        lemma_plain(m, args, bs, c, pt);
        broadcast use group_values;

        assert(pt[0] + 0 == r);
    }

    /// F8 at one item.
    pub(super) proof fn lemma_low(self, s: Slid, t: int)
        requires
            self.sized() && self.slid_said(s) && 0 <= t < self.rows().items,
        ensures
            entry(self.m, self.args, s.low, t) is Some,
    {
        self.lemma_item(t);
        let pt = seq![t];
        let c = and_word(number(0), 1, entry_of(s.low, 0, 0));
        lemma_plain(self.m, self.args, seq![self.x.items], c, pt);
        broadcast use group_values;

        assert(pt[0] + 0 == t);
    }

    /// What a fact about items says of item `t` of request `r`, where `more` holds too.
    pub(super) proof fn lemma_for_item(self, t: int, r: int, more: Seq<Affine>, c: Affine)
        requires
            self.sized() && self.tables_there() && self.rows().requests <= self.most,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
            said(self.m, self.args, for_items(self.x, more, c)),
        ensures
            guards_hold(self.m, self.args, seq![t, r], more) ==> not_negative(
                val(self.m, self.args, seq![t, r], c),
            ),
    {
        let (m, args, x, pt) = (self.m, self.args, self.x, seq![t, r]);
        let (bs, own) = (seq![x.items, x.requests], seq![from_first(x, 0, 1), to_last(x, 0, 1)]);
        self.lemma_sized();
        lemma_box_of_two(args, pt, bs);
        self.lemma_table_terms(pt, 0, 1);
        lemma_two_guards(m, args, pt, own);
        lemma_guards_and(m, args, pt, own, more);
        lemma_told(m, args, bs, own + more, c, pt);
    }

    /// F8 at item `t` of request `r`: it begins on a page that is listed.
    pub(super) proof fn lemma_window_begins(self, s: Slid, t: int, r: int)
        requires
            self.sized() && self.slid_said(s) && self.x.slid == Some(s),
            self.tables_there() && self.rows().requests <= self.most,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            0 <= self.rows().listed_at(r, (self.rows().low)(t)),
    {
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, seq![t, r]);
        let none: Seq<Affine> = Seq::empty();
        lemma_guards(m, args, pt, none);
        assert(pt[0] == t && pt[1] == r);
        let a = and_word(number(0), 1, entry_of(s.low, 0, 0));
        lemma_val_number(m, args, pt, 0);
        self.lemma_low_term(pt, number(0), 1, 0);
        self.lemma_gone_term(pt, a, -x.page, 1, (n.low)(t));
        lemma_mul_unary_negation(x.page, (n.gone)(r));
        self.lemma_for_item(t, r, none, and_word(a, -x.page, entry_of(s.first, 1, 0)));
    }

    /// The term of F9: how many positions the window has more than item `t` reads.
    pub(super) proof fn lemma_window_left(self, s: Slid, t: int, r: int)
        requires
            self.tables_there() && self.x.slid == Some(s) && self.x.blocks is None,
            0 <= t < self.rows().items && 0 <= r < self.rows().requests <= self.most,
        ensures
            val(self.m, self.args, seq![t, r], window_left(self.x, s)) == Some(
                s.window - self.rows().members(r, t),
            ),
    {
        reveal(Step::reads_of);
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, seq![t, r]);
        let (l, e, w) = ((n.len)(r), (n.first)(r + 1), s.window - 1);
        self.lemma_words(r);
        assert(pt[0] == t && pt[1] == r && r + 0 == r);
        let b = and_dim(number(w), -1, 0);
        lemma_val_number(m, args, pt, w);
        lemma_dim_val(m, args, pt, number(w), -1, 0, w);
        let c = and_word(b, -1, entry_of(x.len, 1, 0));
        lemma_word_val(m, args, pt, b, -1, (x.len, 1, 0), (w - t, l));
        let d = and_word(c, 1, entry_of(x.first, 1, 1));
        lemma_word_val(m, args, pt, c, 1, (x.first, 1, 1), (w - t - l, e));
        self.lemma_low_term(pt, d, 1, w - t - l + e);
    }

    /// F9 at item `t` of request `r`: it reads no more positions than the window has.
    pub(super) proof fn lemma_window_most(self, s: Slid, t: int, r: int)
        requires
            self.sized() && self.slid_said(s) && self.x.slid == Some(s),
            self.tables_there() && self.rows().requests <= self.most,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            self.rows().members(r, t) <= s.window,
    {
        let none: Seq<Affine> = Seq::empty();
        lemma_guards(self.m, self.args, seq![t, r], none);
        self.lemma_sized();
        self.lemma_window_left(s, t, r);
        self.lemma_for_item(t, r, none, window_left(self.x, s));
    }

    /// F9 at item `t` of request `r`: it reads no fewer where it does not begin at the first
    /// position.
    pub(super) proof fn lemma_window_full(self, s: Slid, t: int, r: int)
        requires
            self.sized() && self.slid_said(s) && self.x.slid == Some(s),
            self.tables_there() && self.rows().requests <= self.most,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
            1 <= (self.rows().low)(t),
        ensures
            s.window <= self.rows().members(r, t),
    {
        reveal(Step::reads_of);
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, seq![t, r]);
        let (l, e, w) = ((n.len)(r), (n.first)(r + 1), 1 - s.window);
        self.lemma_sized();
        assert(pt[0] == t && pt[1] == r);
        let g = and_word(number(-1), 1, entry_of(s.low, 0, 0));
        lemma_val_number(m, args, pt, -1);
        self.lemma_low_term(pt, number(-1), 1, -1);
        lemma_one_guard(m, args, pt, g);
        let h = and_dim(number(w), 1, 0);
        lemma_val_number(m, args, pt, w);
        lemma_dim_val(m, args, pt, number(w), 1, 0, w);
        self.lemma_behind_terms(pt, h, 1, w + t);
        self.lemma_low_term(pt, and_behind(h, x, 1), -1, w + t + l - e);
        self.lemma_for_item(t, r, seq![g], and_low(and_behind(h, x, 1), x, -1));
    }

    /// F6 at one request, and that its first item has a word.
    pub(super) proof fn lemma_of_request(self, r: int)
        requires
            self.read_said(),
            0 <= r < self.most,
        ensures
            entry(self.m, self.args, self.x.first, r) is Some && 0 <= (self.rows().first)(r),
            entry(self.m, self.args, self.x.first, r + 1) is Some,
            (self.rows().first)(r) <= (self.rows().first)(r + 1),
    {
        reveal(Step::first_of);
        reveal(Step::read_said);
        broadcast use group_values;

        let (m, args, x) = (self.m, self.args, self.x);
        let (each, pt) = (seq![number(self.most).linear], seq![r]);
        lemma_box(args, pt, each);
        assert(in_box(args, pt, each.len(), each));
        let b = and_word(number(0), 1, entry_of(x.first, 0, 0));
        let c = and_word(
            and_word(number(0), 1, entry_of(x.first, 0, 1)),
            -1,
            entry_of(x.first, 0, 0),
        );
        lemma_plain(m, args, each, b, pt);
        lemma_plain(m, args, each, c, pt);
        assert(pt[0] + 0 == r && pt[0] + 1 == r + 1);
    }

    /// F6: a request of the step had no less than no positions.
    pub(super) proof fn lemma_had(self, r: int)
        requires
            self.sized() && self.read_said() && self.tables_there(),
            0 <= r < self.rows().requests && self.rows().requests <= self.most,
        ensures
            0 <= self.rows().before(r),
    {
        reveal(Step::read_said);
        broadcast use group_values;

        self.lemma_sized();
        self.lemma_words(r);
        let (bs, pt) = (seq![self.x.requests], seq![r]);
        lemma_box(self.args, pt, bs);
        assert(in_box(self.args, pt, bs.len(), bs));
        lemma_plain(self.m, self.args, bs, and_before(number(0), self.x, 0), pt);
        assert(pt[0] + 0 == r && pt[0] + 1 == r + 1);
    }

    /// F5 at one entry of the page table.
    pub(super) proof fn lemma_named(self, y: int)
        requires
            self.sized() && self.read_said(),
            0 <= y < self.rows().held * self.x.row,
        ensures
            entry(self.m, self.args, self.x.table, y) is Some && 0 <= (self.rows().table)(y),
    {
        reveal(Step::entry_of_table);
        self.lemma_sizes();
        reveal(Step::read_said);
        broadcast use group_values;

        let (bs, pt) = (seq![and_var(number(0), self.x.row, self.held).linear], seq![y]);
        lemma_mul_is_commutative(self.rows().held, self.x.row);
        assert(bound(self.args, pt, bs[0]) == Some(self.x.row * self.rows().held));
        lemma_box(self.args, pt, bs);
        assert(in_box(self.args, pt, bs.len(), bs));
        lemma_plain(
            self.m,
            self.args,
            bs,
            and_word(number(0), 1, entry_of(self.x.table, 0, 0)),
            pt,
        );
        assert(pt[0] + 0 == y);
    }

    /// The words of a window have values.
    pub(super) proof fn lemma_slid_there(self, s: Slid)
        requires
            self.sized() && self.read_said() && self.x.slid == Some(s),
            self.rows().requests <= self.most,
        ensures
            self.slid_there(s),
    {
        let n = self.rows();
        assert(self.slid_said(s)) by {
            reveal(Step::read_said);
        }
        assert forall|t: int| 0 <= t < n.items implies #[trigger] entry(
            self.m,
            self.args,
            s.low,
            t,
        ) is Some by {
            self.lemma_low(s, t);
        }
        assert forall|r: int| 0 <= r < n.requests implies #[trigger] entry(
            self.m,
            self.args,
            s.first,
            r,
        ) is Some by {
            self.lemma_length(r);
        }
    }

    /// F5: every position of a request, from the first page on that it lists, is one of those that
    /// it lists.
    #[verifier::opaque]
    pub(super) open spec fn lists_all(self) -> bool {
        self.x.slid matches Some(s) ==> forall|r: int|
            0 <= r < self.rows().requests ==> (#[trigger] entry(
                self.m,
                self.args,
                s.listed,
                r,
            ) matches Some(l) && self.rows().listed_at(r, (self.rows().len)(r)) <= l)
    }

    pub(super) proof fn lemma_lists_all(self)
        requires
            self.sized() && self.read_said(),
        ensures
            self.lists_all(),
    {
        reveal(Step::lists_all);
        if let Some(s) = self.x.slid {
            assert(self.slid_said(s)) by {
                reveal(Step::read_said);
            }
            assert forall|r: int| 0 <= r < self.rows().requests implies (#[trigger] entry(
                self.m,
                self.args,
                s.listed,
                r,
            ) matches Some(l) && self.rows().listed_at(r, (self.rows().len)(r)) <= l) by {
                self.lemma_lists(s, r);
            }
        }
    }

    /// F5 and F6: the words of the tables have values.
    proof fn lemma_all_there(self)
        requires
            self.sized() && self.read_said(),
            0 < self.rows().requests <= self.most <= self.rows().held,
        ensures
            self.tables_there(),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        reveal(Step::tables_there);
        assert forall|r: int| 0 <= r <= self.most implies #[trigger] entry(
            m,
            args,
            x.first,
            r,
        ) is Some by {
            self.lemma_of_request(
                if r < self.most {
                    r
                } else {
                    r - 1
                },
            );
        }
        assert forall|r: int| 0 <= r < n.requests implies #[trigger] entry(
            m,
            args,
            x.len,
            r,
        ) is Some by {
            self.lemma_length(r);
        }
        if let Some(s) = x.slid {
            self.lemma_slid_there(s);
        }
        assert forall|y: int| 0 <= y < n.held * x.row implies #[trigger] entry(
            m,
            args,
            x.table,
            y,
        ) is Some by {
            self.lemma_named(y);
        }
    }

    /// F5: the table names pages, and a request ends on them.
    proof fn lemma_reaches(self)
        requires
            self.sized() && self.read_said(),
            0 < self.rows().requests <= self.most <= self.rows().held,
        ensures
            self.rows().table_reaches(),
    {
        let n = self.rows();
        assert forall|y: int| 0 <= y < n.held * n.listed implies 0 <= #[trigger] (n.table)(y) by {
            self.lemma_named(y);
        }
        assert forall|r: int| 0 <= r < n.requests implies n.listed_at(r, #[trigger] (n.len)(r))
            <= n.page * n.listed by {
            self.lemma_length(r);
        }
    }

    /// F6: the requests stand in order, and none had less than nothing.
    proof fn lemma_in_order(self)
        requires
            self.sized() && self.read_said() && self.tables_there(),
            0 < self.rows().requests <= self.most,
        ensures
            self.rows().requests_in_order(),
    {
        let n = self.rows();
        self.lemma_of_request(0);
        assert forall|r: int| 0 <= r < n.requests implies #[trigger] (n.first)(r) <= (n.first)(
            r + 1,
        ) && 0 <= n.before(r) by {
            self.lemma_of_request(r);
            self.lemma_had(r);
        }
    }

    /// F5 and F6: the words of the tables have values, and these are as the facts say.
    pub(super) proof fn lemma_tables(self)
        requires
            self.sized() && self.read_said() && 0 < self.rows().requests,
        ensures
            self.tables_there() && self.rows().table_reaches() && self.rows().requests_in_order(),
    {
        self.lemma_sizes();
        self.lemma_all_there();
        self.lemma_reaches();
        self.lemma_in_order();
    }
}

} // verus!
