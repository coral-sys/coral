//! **The points of a read, in numbers** ([`Step::lemma_read_point`]): the item, the member, the
//! request, and the page and the row that the member has; where its bytes lie; and how many members
//! there are ([`Step::lemma_members`]).
#[cfg(verus_keep_ghost)]
use super::goes_on::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_counts::*;
#[cfg(verus_keep_ghost)]
use super::goes_on_slots::*;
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

// ---------------------------------------------------------------- The forms
/// What the numbers of a point of the read say: item, member, number, request, and the entry of the
/// table and the row of its page that the member has.
pub(super) open spec fn reads_at(n: StepRows, wide: int, pt: Point) -> bool {
    &&& pt.len() == 6 && 0 <= pt[0] < n.items && n.of_request(pt[0], pt[3])
    &&& 0 <= pt[1] < n.members(pt[3], pt[0]) && pt[1] < n.reach && 0 <= pt[2] < wide
    &&& 0 <= pt[4] < n.listed && 0 <= pt[5] < n.each
    &&& n.seen(pt[0], pt[1]) == n.position(pt[3], pt[4], n.ends(pt[5]))
}

/// `q` has the form of a read by positions, and these are its sizes and tables.
#[verifier::opaque]
pub(super) open spec fn read_form(q: Port, x: Rows) -> bool {
    reads_rows(q, x)
}

/// The guard that ends the members of the read, or of its rows from before the step.
#[verifier::opaque]
pub(super) open spec fn ends_guard(x: Rows, cut: bool) -> Affine {
    if cut {
        all_there_before(x)
    } else {
        up_to_own(x)
    }
}

/// The two guards of the read that say which place the member's position has: it is no less than
/// the place's, and no more.
#[verifier::opaque]
pub(super) open spec fn place_low(x: Rows) -> Affine {
    and_gone(
        and_low(and_dim(and_dim(and_dim(number(0), 1, 1), -x.each, 4), -1, 5), x, 1),
        x,
        -x.page,
        3,
    )
}

#[verifier::opaque]
pub(super) open spec fn place_high(x: Rows) -> Affine {
    and_gone(
        and_low(and_dim(and_dim(and_dim(number(0), -1, 1), x.each, 4), 1, 5), x, -1),
        x,
        x.page,
        3,
    )
}

/// The guards that each read has, or each of its rows from before the step.
pub(super) open spec fn read_guards(x: Rows, cut: bool) -> Seq<Affine> {
    seq![from_first(x, 0, 3), to_last(x, 0, 3), ends_guard(x, cut), place_low(x), place_high(x)]
}

pub(super) open spec fn read_bounds(x: Rows) -> Seq<Linear> {
    seq![
        x.items,
        number(most_read(x)).linear,
        x.wide,
        x.requests,
        number(x.row).linear,
        number(x.each).linear,
    ]
}

pub(super) open spec fn read_cell(x: Rows) -> Affine {
    and_word(
        and_dim(and_dim(number(x.at), x.row_bytes, 5), x.step, 2),
        x.page_bytes,
        page_of(x.table, x.row, 3, 4),
    )
}

/// What the form is, term by term.
pub(super) proof fn lemma_read_terms(q: Port, x: Rows)
    requires
        read_form(q, x),
    ensures
        q.view.rank == 6 && q.view.bounds == read_bounds(x) && q.view.guards == read_guards(
            x,
            false,
        ) + on_list(x),
        q.view.cells.len() == 1 && q.view.cells[0].offset == read_cell(x),
        q.pin.get() == Some(
            Pin { guards: seq![from_first(x, 0, 3), to_last(x, 0, 3)], count: x.requests },
        ),
        q.members == members_of(x),
{
    reveal(read_form);
    reveal(ends_guard);
    reveal(place_low);
    reveal(place_high);
    assert(q.view.guards =~= read_guards(x, false) + on_list(x));
}

/// The same of the port that is cut where the step begins.
pub(super) proof fn lemma_cut_terms(q: Port, x: Rows)
    requires
        read_form(q, x),
    ensures
        cut(q, x).view.rank == 6 && cut(q, x).view.bounds == read_bounds(x),
        cut(q, x).view.guards == read_guards(x, true) + on_list(x),
        cut(q, x).pin == q.pin && cut(q, x).members == had_of(x),
{
    lemma_read_terms(q, x);
    reveal(ends_guard);
    assert(cut(q, x).view.guards =~= read_guards(x, true) + on_list(x));
}

/// The item of the core's operand that ends at the reader is coordinate 0.
proof fn lemma_reader_term()
    ensures
        up_to_reader().last == and_dim(number(0), 1, 0),
{
    reveal(up_to_reader);
    assert(up_to_reader().last.linear.terms =~= and_dim(number(0), 1, 0).linear.terms);
    assert(up_to_reader().last.words =~= and_dim(number(0), 1, 0).words);
}

// ---------------------------------------------------------------- The points
/// The term of the last item in blocks, from its three words: the end `e` of the request's items,
/// its length `l` and how many blocks are closed.
proof fn lemma_last_term(
    m: Mem,
    args: Args,
    x: Rows,
    (t, r): (int, int),
    (e, l, all): (int, int, int),
)
    requires
        x.blocks is Some,
        entry(m, args, x.first, r + 1) == Some(e) && entry(m, args, x.len, r) == Some(l),
        entry(m, args, x.blocks->Some_0.closed, t) == Some(all),
    ensures
        val(m, args, pin_point(t, 0, r), own_of(x).last) == Some(e - 1 - l + every(x) * all),
{
    let (pt, w) = (pin_point(t, 0, r), x.blocks->Some_0.closed);
    assert(pt[0] == t && pt[3] == r && pt.len() == 4 && t + 0 == t && r + 0 == r);
    lemma_val_number(m, args, pt, -1);
    lemma_word_val(m, args, pt, number(-1), 1, (x.first, 3, 1), (-1, e));
    let c = and_word(number(-1), 1, entry_of(x.first, 3, 1));
    lemma_word_val(m, args, pt, c, -1, (x.len, 3, 0), (e - 1, l));
    let d = and_word(c, -1, entry_of(x.len, 3, 0));
    lemma_word_val(m, args, pt, d, every(x), (w, 0, 0), (e - 1 - l, all));
}

impl Step {
    /// The facts of the store, as the contract has them.
    #[verifier::opaque]
    pub(super) open spec fn store_said(self) -> bool {
        let (m, args, x) = (self.m, self.args, self.x);
        &&& said(m, args, slots_in_pool(x, self.slots, self.pages)) && said(
            m,
            args,
            slots_distinct(x, self.slots),
        )
        &&& said(m, args, slots_free(x, self.slots))
        &&& said(m, args, slots_own(x, self.slots, 1)) && said(
            m,
            args,
            slots_own(x, self.slots, -1),
        )
    }

    /// All facts, in numbers.
    pub(super) proof fn lemma_facts(self)
        requires
            self.sized() && self.read_said() && self.store_said() && 0 < self.rows().requests,
        ensures
            self.rows().facts() && self.there() && self.lists_all() && self.counts_there(),
    {
        reveal(Step::store_said);
        self.lemma_lists_all();
        self.lemma_sizes();
        self.lemma_tables();
        self.lemma_slots_in_pool();
        self.lemma_slots_differ();
        self.lemma_old_rows_free();
        self.lemma_slots_are_own();
        self.lemma_counts_there();
        self.lemma_members_counted();
        self.lemma_sized();
        reveal(StepRows::facts);
    }

    /// All that the proofs about points need of the step.
    pub(super) open spec fn ready(self) -> bool {
        &&& self.sized() && self.there() && self.counts_there()
        &&& self.rows().facts() && self.lists_all()
    }

    /// The value of the guard that ends the members of the read, or of its cut.
    pub(super) proof fn lemma_ends(self, cut: bool, pt: Point)
        requires
            self.tables_there() && self.counts_there() && self.rows().requests <= self.most,
            pt.len() == 6 && 0 <= pt[0] < self.rows().items,
            self.rows().of_request(pt[0], pt[3]),
        ensures
            val(self.m, self.args, pt, ends_guard(self.x, cut)) == Some(
                if cut {
                    self.rows().before(pt[3]) - 1 - self.rows().seen(pt[0], pt[1])
                } else {
                    self.rows().members(pt[3], pt[0]) - 1 - pt[1]
                },
            ),
    {
        reveal(ends_guard);
        if cut {
            self.lemma_old_end(pt);
        } else if self.x.blocks is Some {
            self.lemma_block_end(pt);
        } else {
            self.lemma_own_end(pt);
        }
    }

    /// Of the cut.
    proof fn lemma_old_end(self, pt: Point)
        requires
            self.tables_there() && self.rows().requests <= self.most,
            pt.len() == 6 && 0 <= pt[0] < self.rows().items && 0 <= pt[3] < self.rows().requests,
        ensures
            val(self.m, self.args, pt, all_there_before(self.x)) == Some(
                self.rows().before(pt[3]) - 1 - self.rows().seen(pt[0], pt[1]),
            ),
    {
        let (m, args, n, x, r) = (self.m, self.args, self.rows(), self.x, pt[3]);
        let k = every(x);
        lemma_val_number(m, args, pt, -k);
        lemma_dim_val(m, args, pt, number(-k), -k, 1, -k);
        lemma_mul_unary_negation(k, pt[1]);
        let c = and_dim(number(-k), -k, 1);
        self.lemma_behind_terms(pt, c, 3, -k - k * pt[1]);
        self.lemma_low_term(pt, and_before(c, x, 3), -1, n.before(r) - k - k * pt[1]);
    }

    /// Of a read by blocks.
    proof fn lemma_block_end(self, pt: Point)
        requires
            self.counts_there() && self.x.blocks is Some,
            pt.len() == 6 && 0 <= pt[0] < self.rows().items,
            self.rows().of_request(pt[0], pt[3]),
        ensures
            val(self.m, self.args, pt, up_to_own(self.x)) == Some(
                self.rows().members(pt[3], pt[0]) - 1 - pt[1],
            ),
    {
        reveal(Step::reads_of);
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        let (w, all, a) = (
            x.blocks->Some_0.closed,
            n.members(pt[3], pt[0]),
            and_dim(number(-1), -1, 1),
        );
        assert(entry(m, args, w, pt[0]) is Some) by {
            reveal(Step::counts_there);
        }
        lemma_val_number(m, args, pt, -1);
        lemma_dim_val(m, args, pt, number(-1), -1, 1, -1);
        assert(pt[0] + 0 == pt[0]);
        lemma_word_val(m, args, pt, a, 1, (w, 0, 0), (-1 - pt[1], all));
    }

    /// Of a read where each position has a row.
    proof fn lemma_own_end(self, pt: Point)
        requires
            self.tables_there() && self.rows().requests <= self.most && self.x.blocks is None,
            pt.len() == 6 && 0 <= pt[0] < self.rows().items && 0 <= pt[3] < self.rows().requests,
        ensures
            val(self.m, self.args, pt, up_to_own(self.x)) == Some(
                self.rows().members(pt[3], pt[0]) - 1 - pt[1],
            ),
    {
        reveal(Step::reads_of);
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        lemma_val_number(m, args, pt, 0);
        lemma_dim_val(m, args, pt, number(0), 1, 0, 0);
        let a = and_dim(number(0), 1, 0);
        lemma_dim_val(m, args, pt, a, -1, 1, pt[0]);
        let d = and_dim(a, -1, 1);
        self.lemma_behind_terms(pt, d, 3, pt[0] - pt[1]);
        self.lemma_low_term(pt, and_behind(d, x, 3), -1, n.up_to(pt[3], pt[0]) - 1 - pt[1]);
    }

    /// The values of the guards of the read, or of its cut, at item `t` and request `r`.
    pub(super) proof fn lemma_read_guards(self, cut: bool, pt: Point)
        requires
            self.ready(),
            pt.len() == 6 && 0 <= pt[0] < self.rows().items && 0 <= pt[1],
            0 <= pt[3] < self.rows().requests,
        ensures
            ({
                let (n, gs, r) = (self.rows(), read_guards(self.x, cut), pt[3]);
                let ends = if cut {
                    n.old_members(r, pt[0])
                } else {
                    n.members(r, pt[0])
                };
                guards_hold(self.m, self.args, pt, gs) <==> n.of_request(pt[0], r) && pt[1] < ends
                    && n.seen(pt[0], pt[1]) == n.position(r, pt[4], n.ends(pt[5]))
            }),
    {
        let n = self.rows();
        n.lemma_known();
        assert(self.tables_there()) by {
            reveal(Step::there);
        }
        self.lemma_table_terms(pt, 0, 3);
        lemma_five_guards(self.m, self.args, pt, read_guards(self.x, cut));
        if n.of_request(pt[0], pt[3]) {
            self.lemma_ends(cut, pt);
            self.lemma_split(pt);
            n.lemma_was_there(pt[0], pt[3], pt[1]);
            n.lemma_place_is(pt[0], pt[3], pt[1], pt[4], pt[5]);
        }
    }

    /// The two guards of the read that say which place the member has.
    pub(super) proof fn lemma_split(self, pt: Point)
        requires
            self.tables_there(),
            pt.len() == 6 && 0 <= pt[0] < self.rows().items && 0 <= pt[3] < self.rows().requests,
        ensures
            ({
                let n = self.rows();
                let past = (n.low)(pt[0]) + pt[1] - (n.page * (n.gone)(pt[3]) + n.each * pt[4]
                    + pt[5]);
                &&& val(self.m, self.args, pt, place_low(self.x)) == Some(past)
                &&& val(self.m, self.args, pt, place_high(self.x)) == Some(-past)
            }),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        reveal(place_low);
        reveal(place_high);
        let (low, gone) = ((n.low)(pt[0]), (n.gone)(pt[3]));
        let past = pt[1] - (x.each * pt[4] + pt[5]);
        lemma_place_val(m, args, pt, x.each, 1, 4, 5);
        lemma_mul_unary_negation(x.page, gone);
        let a = and_dim(and_dim(and_dim(number(0), 1, 1), -x.each, 4), -1, 5);
        self.lemma_low_term(pt, a, 1, past);
        self.lemma_gone_term(pt, and_low(a, x, 1), -x.page, 3, past + low);
        let b = and_dim(and_dim(and_dim(number(0), -1, 1), x.each, 4), 1, 5);
        self.lemma_low_term(pt, b, -1, -past);
        self.lemma_gone_term(pt, and_low(b, x, -1), x.page, 3, -past - low);
    }

    /// A position before the request's end is one of those that it lists.
    pub(super) proof fn lemma_on_list(self, pt: Point)
        requires
            self.ready(),
            pt.len() == 6 && 0 <= pt[3] < self.rows().requests,
            self.rows().position(pt[3], pt[4], self.rows().ends(pt[5])) < (self.rows().len)(pt[3]),
        ensures
            guards_hold(self.m, self.args, pt, on_list(self.x)),
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        if let Some(s) = x.slid {
            self.lemma_sized();
            assert(n.ends(pt[5]) == pt[5]) by {
                assert(1 * pt[5] == pt[5]);
            }
            reveal(Step::lists_all);
            let l = entry(m, args, s.listed, pt[3])->Some_0;
            assert(entry(m, args, s.listed, pt[3]) is Some);
            assert(pt[3] + 0 == pt[3]);
            lemma_mul_unary_negation(x.page, pt[4]);
            lemma_val_number(m, args, pt, -1);
            let a = and_dim(number(-1), -x.page, 4);
            lemma_dim_val(m, args, pt, number(-1), -x.page, 4, -1);
            lemma_dim_val(m, args, pt, a, -1, 5, -1 - x.page * pt[4]);
            let b = and_dim(a, -1, 5);
            lemma_word_val(m, args, pt, b, 1, (s.listed, 3, 0), (-1 - n.row(pt[4], pt[5]), l));
            lemma_one_guard(m, args, pt, and_word(b, 1, entry_of(s.listed, 3, 0)));
        } else {
            lemma_guards(m, args, pt, on_list(x));
        }
    }

    /// The guards of the read, or of its cut, with that of its list.
    pub(super) proof fn lemma_all_read_guards(self, cut: bool, pt: Point)
        requires
            self.ready(),
            pt.len() == 6 && 0 <= pt[0] < self.rows().items && 0 <= pt[1],
            0 <= pt[3] < self.rows().requests,
        ensures
            guards_hold(self.m, self.args, pt, read_guards(self.x, cut) + on_list(self.x))
                <==> guards_hold(self.m, self.args, pt, read_guards(self.x, cut)),
    {
        let (n, gs) = (self.rows(), read_guards(self.x, cut));
        lemma_guards_and(self.m, self.args, pt, gs, on_list(self.x));
        if guards_hold(self.m, self.args, pt, gs) {
            self.lemma_read_guards(cut, pt);
            n.lemma_counts(pt[0], pt[3]);
            n.lemma_was_there(pt[0], pt[3], pt[1]);
            self.lemma_on_list(pt);
        }
    }

    /// The box of the read.
    pub(super) proof fn lemma_read_box(self, wide: int, pt: Point)
        requires
            self.sized() && self.x.wide == number(wide).linear,
        ensures
            in_box(self.args, pt, 6, read_bounds(self.x)) <==> pt.len() == 6 && 0 <= pt[0]
                < self.rows().items && 0 <= pt[1] < self.rows().reach && 0 <= pt[2] < wide && 0
                <= pt[3] < self.rows().requests && 0 <= pt[4] < self.x.row && 0 <= pt[5]
                < self.x.each,
    {
        let bs = read_bounds(self.x);
        self.lemma_sized();
        lemma_box_of_six(self.args, pt, bs);
        broadcast use lemma_bound_number;

        assert(bs[0] == self.x.items && bs[3] == self.x.requests);
        assert(bound(self.args, pt, bs[1]) == Some(self.rows().reach));
        assert(bound(self.args, pt, bs[2]) == Some(wide));
        assert(bound(self.args, pt, bs[4]) == Some(self.x.row));
        assert(bound(self.args, pt, bs[5]) == Some(self.x.each));
    }

    /// **The points of the read and of its cut, in numbers.**
    pub(super) proof fn lemma_read_point(self, q: Port, wide: int, pt: Point)
        requires
            self.ready() && read_form(q, self.x) && self.x.wide == number(wide).linear,
        ensures
            point_ok(self.m, self.args, q.view, pt) <==> reads_at(self.rows(), wide, pt),
            point_ok(self.m, self.args, cut(q, self.x).view, pt) <==> reads_at(
                self.rows(),
                wide,
                pt,
            ) && pt[1] < self.rows().old_members(pt[3], pt[0]),
    {
        lemma_read_terms(q, self.x);
        lemma_cut_terms(q, self.x);
        self.lemma_point_of(wide, false, pt);
        self.lemma_point_of(wide, true, pt);
        let n = self.rows();
        if pt.len() == 6 && 0 <= pt[0] < n.items && n.of_request(pt[0], pt[3]) {
            n.lemma_counts(pt[0], pt[3]);
        }
    }

    /// The same of the box and the guards of the read, or of its cut.
    proof fn lemma_point_of(self, wide: int, cut: bool, pt: Point)
        requires
            self.ready() && self.x.wide == number(wide).linear,
        ensures
            ({
                let n = self.rows();
                in_box(self.args, pt, 6, read_bounds(self.x)) && guards_hold(
                    self.m,
                    self.args,
                    pt,
                    read_guards(self.x, cut) + on_list(self.x),
                ) <==> {
                    &&& pt.len() == 6 && 0 <= pt[0] < n.items && n.of_request(pt[0], pt[3])
                    &&& 0 <= pt[1] < n.reach && 0 <= pt[2] < wide && 0 <= pt[4] < n.listed && 0
                        <= pt[5] < n.each
                    &&& pt[1] < if cut {
                        n.old_members(pt[3], pt[0])
                    } else {
                        n.members(pt[3], pt[0])
                    }
                    &&& n.seen(pt[0], pt[1]) == n.position(pt[3], pt[4], n.ends(pt[5]))
                }
            }),
    {
        self.lemma_read_box(wide, pt);
        if in_box(self.args, pt, 6, read_bounds(self.x)) {
            self.lemma_read_guards(cut, pt);
            self.lemma_all_read_guards(cut, pt);
        }
    }

    /// Where the read's cell lies at a point.
    pub(super) proof fn lemma_read_cell(self, q: Port, pt: Point)
        requires
            self.ready() && read_form(q, self.x) && pt.len() == 6,
            0 <= pt[3] < self.rows().requests && 0 <= pt[4] < self.x.row,
        ensures
            val(self.m, self.args, pt, q.view.cells[0].offset) == Some(
                self.x.page_bytes * self.rows().page_of(pt[3], pt[4]) + self.x.row_bytes * pt[5]
                    + self.x.at + self.x.step * pt[2],
            ),
    {
        let (m, args, x) = (self.m, self.args, self.x);
        lemma_read_terms(q, x);
        self.rows().lemma_known();
        reveal(Step::there);
        self.lemma_listed(pt[3], pt[4]);
        lemma_val_number(m, args, pt, x.at);
        let a = and_dim(number(x.at), x.row_bytes, 5);
        lemma_dim_val(m, args, pt, number(x.at), x.row_bytes, 5, x.at);
        let v = x.at + x.row_bytes * pt[5];
        lemma_dim_val(m, args, pt, a, x.step, 2, v);
        lemma_page_val(
            m,
            args,
            pt,
            and_dim(a, x.step, 2),
            x.page_bytes,
            (x.table, x.row, 3, 4),
            (v + x.step * pt[2], self.rows().page_of(pt[3], pt[4])),
        );
    }

    pub(super) proof fn lemma_some_requests(self, pin: Pin, r: int)
        requires
            self.sized() && pin.count == self.x.requests && 0 <= r < pin_count(self.args, pin),
        ensures
            0 < self.rows().requests,
    {
        self.lemma_sized();
        reveal(bound);
        assert(bound(self.args, Seq::empty(), self.x.requests) == Some(self.rows().requests));
    }

    pub(super) proof fn lemma_pin_count(self, pin: Pin)
        requires
            self.sized() && pin.count == self.x.requests && 0 <= self.rows().requests,
        ensures
            pin_count(self.args, pin) == self.rows().requests,
    {
        self.lemma_sized();
        reveal(bound);
        assert(bound(self.args, Seq::empty(), self.x.requests) == Some(self.rows().requests));
    }

    /// The pin of the read is the request of its item, and no other request has the item.
    pub(super) proof fn lemma_request(self, q: Port, t: int, r: int)
        requires
            self.ready() && read_form(q, self.x),
            q.pin.get() matches Some(pin) && pinned_at(self.m, self.args, pin, t) == Some(r),
        ensures
            self.rows().of_request(t, r),
            forall|s: int| #[trigger] self.rows().of_request(t, s) ==> s == r,
    {
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        lemma_read_terms(q, x);
        let pin = q.pin.get()->Some_0;
        lemma_pinned_at(m, args, pin, t, r);
        self.lemma_sized();
        self.lemma_some_requests(pin, r);
        self.lemma_pin_count(pin);
        self.lemma_hits(pin, t);
        assert(n.of_request(t, r));
        assert forall|s: int| #[trigger] n.of_request(t, s) implies s == r by {
            assert(pin_hit(m, args, pin, t, s));
        }
    }

    /// The pin hits the requests that have the item.
    proof fn lemma_hits(self, pin: Pin, t: int)
        requires
            self.ready(),
            pin.guards == seq![from_first(self.x, 0, 3), to_last(self.x, 0, 3)],
        ensures
            forall|s: int|
                0 <= s < self.rows().requests ==> pin_hit(self.m, self.args, pin, t, s)
                    == #[trigger] self.rows().of_request(t, s),
    {
        assert forall|s: int| 0 <= s < self.rows().requests implies pin_hit(
            self.m,
            self.args,
            pin,
            t,
            s,
        ) == #[trigger] self.rows().of_request(t, s) by {
            self.lemma_hit(t, s);
        }
    }

    /// The pin's guards hold where the request has the item.
    pub(super) proof fn lemma_hit(self, t: int, s: int)
        requires
            self.ready() && 0 <= s < self.rows().requests,
        ensures
            guards_hold(
                self.m,
                self.args,
                pin_point(t, 0, s),
                seq![from_first(self.x, 0, 3), to_last(self.x, 0, 3)],
            ) <==> self.rows().of_request(t, s),
    {
        let (a, b, pt) = (from_first(self.x, 0, 3), to_last(self.x, 0, 3), pin_point(t, 0, s));
        self.rows().lemma_known();
        reveal(Step::there);
        assert(pt[0] == t && pt[3] == s && pt.len() == 4);
        self.lemma_table_terms(pt, 0, 3);
        lemma_two_guards(self.m, self.args, pt, seq![a, b]);
    }

    /// How many members were there, at the pin's point.
    proof fn lemma_had_at(self, t: int, r: int)
        requires
            self.ready() && 0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            val(self.m, self.args, pin_point(t, 0, r), had_of(self.x)) == Some(
                self.rows().old_members(r, t),
            ),
    {
        reveal(Step::had_by);
        self.rows().lemma_known();
        assert(self.tables_there()) by {
            reveal(Step::there);
        }
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, pin_point(t, 0, r));
        assert(pt[0] == t && pt[3] == r && pt.len() == 4 && t + 0 == t && r + 0 == r);
        lemma_val_number(m, args, pt, 0);
        if let Some(w) = x.had {
            assert(entry(m, args, w, self.had_at(r, t)) is Some) by {
                reveal(Step::counts_there);
            }
            let d = if x.blocks is Some {
                3nat
            } else {
                0
            };
            lemma_word_val(m, args, pt, number(0), 1, (w, d, 0), (0, n.old_members(r, t)));
        } else {
            self.lemma_behind_terms(pt, number(0), 3, 0);
            self.lemma_low_term(pt, and_before(number(0), x, 3), -1, n.before(r));
        }
    }

    /// How many there are, and the item of the last one, where each position has a row.
    proof fn lemma_last_row(self, t: int, r: int)
        requires
            self.ready() && self.x.blocks is None,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            val(self.m, self.args, pin_point(t, 0, r), members_of(self.x)) == Some(
                self.rows().members(r, t),
            ),
            val(self.m, self.args, pin_point(t, 0, r), own_of(self.x).last) == Some(
                self.rows().last(r, t),
            ),
    {
        reveal(Step::reads_of);
        self.rows().lemma_known();
        assert(self.tables_there()) by {
            reveal(Step::there);
        }
        let (m, args, n, x, pt) = (self.m, self.args, self.rows(), self.x, pin_point(t, 0, r));
        assert(pt[0] == t && pt[3] == r && pt.len() == 4);
        lemma_val_number(m, args, pt, 1);
        lemma_dim_val(m, args, pt, number(1), 1, 0, 1);
        let a = and_dim(number(1), 1, 0);
        self.lemma_behind_terms(pt, a, 3, 1 + t);
        self.lemma_low_term(pt, and_behind(a, x, 3), -1, n.up_to(r, t));
        n.lemma_last_is_own(t, r);
        lemma_val_number(m, args, pt, 0);
        lemma_dim_val(m, args, pt, number(0), 1, 0, 0);
        lemma_reader_term();
    }

    /// The two counts and the last item at the pin's point.
    pub(super) proof fn lemma_counts_at(self, t: int, r: int)
        requires
            self.ready() && 0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            val(self.m, self.args, pin_point(t, 0, r), members_of(self.x)) == Some(
                self.rows().members(r, t),
            ),
            val(self.m, self.args, pin_point(t, 0, r), had_of(self.x)) == Some(
                self.rows().old_members(r, t),
            ),
            val(self.m, self.args, pin_point(t, 0, r), own_of(self.x).last) == Some(
                self.rows().last(r, t),
            ),
    {
        self.lemma_had_at(t, r);
        if self.x.blocks is Some {
            self.lemma_block_count(t, r);
            self.lemma_last_block(t, r);
        } else {
            self.lemma_last_row(t, r);
        }
    }

    /// How many blocks are closed at the item, as a word.
    proof fn lemma_closed_word(self, t: int, r: int)
        requires
            self.ready() && self.x.blocks is Some,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            entry(self.m, self.args, self.x.blocks->Some_0.closed, t) == Some(
                self.rows().members(r, t),
            ),
    {
        reveal(Step::reads_of);
        reveal(Step::counts_there);
    }

    /// How many there are in blocks, at the pin's point.
    proof fn lemma_block_count(self, t: int, r: int)
        requires
            self.ready() && self.x.blocks is Some,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            val(self.m, self.args, pin_point(t, 0, r), members_of(self.x)) == Some(
                self.rows().members(r, t),
            ),
    {
        let (m, args, pt) = (self.m, self.args, pin_point(t, 0, r));
        let w = self.x.blocks->Some_0.closed;
        self.lemma_closed_word(t, r);
        assert(pt[0] == t && pt.len() == 4 && t + 0 == t);
        lemma_val_number(m, args, pt, 0);
        lemma_word_val(m, args, pt, number(0), 1, (w, 0, 0), (0, self.rows().members(r, t)));
    }

    /// And the item of the last one.
    proof fn lemma_last_block(self, t: int, r: int)
        requires
            self.ready() && self.x.blocks is Some,
            0 <= t < self.rows().items && self.rows().of_request(t, r),
        ensures
            val(self.m, self.args, pin_point(t, 0, r), own_of(self.x).last) == Some(
                self.rows().last(r, t),
            ),
    {
        reveal(Step::low_of);
        let (m, args, n, x) = (self.m, self.args, self.rows(), self.x);
        let (k, all) = (every(x), n.members(r, t));
        let (l, e) = ((n.len)(r), (n.first)(r + 1));
        n.lemma_known();
        self.lemma_sized();
        assert(self.tables_there()) by {
            reveal(Step::there);
        }
        self.lemma_closed_word(t, r);
        self.lemma_words(r);
        lemma_last_term(m, args, x, (t, r), (e, l, all));
        assert(n.last(r, t) == e - 1 - l + k * all) by {
            lemma_mul_is_distributive_sub(k, all, 1);
        }
    }

    /// How many members the read has, how many of them are from before the step, and which item
    /// has the last one.
    pub(super) proof fn lemma_members(self, q: Port, t: int, r: int)
        requires
            self.ready() && read_form(q, self.x) && 0 <= t < self.rows().items,
            q.pin.get() matches Some(pin) && pinned_at(self.m, self.args, pin, t) == Some(r),
        ensures
            pin_eval(self.m, self.args, q.pin, seq![t], q.members) == Some(
                self.rows().members(r, t),
            ),
            ({
                let c = cut(q, self.x);
                pin_eval(self.m, self.args, c.pin, seq![t], c.members) == Some(
                    self.rows().old_members(r, t),
                )
            }),
            pin_eval(self.m, self.args, q.pin, seq![t], own_of(self.x).last) == Some(
                self.rows().last(r, t),
            ),
    {
        self.lemma_request(q, t, r);
        self.lemma_counts_at(t, r);
        lemma_read_terms(q, self.x);
        lemma_cut_terms(q, self.x);
        lemma_pinned_counts(self.x);
        reveal(val);
    }
}

} // verus!
