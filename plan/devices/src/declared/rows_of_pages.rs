//! **The rows of a pool of pages, in whole numbers**: which row of the pool a position of a request
//! has, and what the facts of a step say of the rows that the step stores and of those that were
//! there before. No memory and no term of a contract stands here: `goes_on_true` says that the
//! terms have these values.
//!
//! An item may read from a later position on than its request's first (`low`), and a request may
//! have given its first pages back (`gone`). Where each item reads the whole text, both are 0.
//!
//! A row may stand for a block of `every` positions, and then a member is a block. Slots and pages
//! are counted in positions all the same: a block has the place of its last position.
#[cfg(verus_keep_ghost)]
use coral_math::pages::{lemma_next_multiple, lemma_one_place, lemma_page_of_pool};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_row_digits, lemma_table_entry};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::extended_item;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// The numbers of one step over a pool of pages, as its tables have them when the unit begins.
pub(super) ghost struct StepRows {
    /// The positions that a row stands for.
    pub(super) every: int,
    /// The rows of a page.
    pub(super) each: int,
    /// The positions of a page.
    pub(super) page: int,
    /// The pages that the table lists for a request.
    pub(super) listed: int,
    /// The items of the step.
    pub(super) items: int,
    /// The requests of the step.
    pub(super) requests: int,
    /// The requests that the facts about lengths speak of.
    pub(super) known: int,
    /// The requests that the table has room for.
    pub(super) held: int,
    /// The pages of the pool.
    pub(super) pages: int,
    /// The most members that a read shows of one item.
    pub(super) reach: int,
    /// The first item of each request, and behind the last request the number of items.
    pub(super) first: spec_fn(int) -> int,
    /// The length of each request after the step.
    pub(super) len: spec_fn(int) -> int,
    /// The words of the page table, a request's pages one after the other.
    pub(super) table: spec_fn(int) -> int,
    /// The row of the pool where each item stores; negative where it stores nothing.
    pub(super) slot: spec_fn(int) -> int,
    /// The first position that each item reads.
    pub(super) low: spec_fn(int) -> int,
    /// How many of its first pages each request has given back: entry `p` of its page table names
    /// the page behind these and `p` more.
    pub(super) gone: spec_fn(int) -> int,
    /// How many members item `t` of request `r` reads, at `(r, t)`.
    pub(super) reads: spec_fn(int, int) -> int,
    /// How many of them are from before the step.
    pub(super) had: spec_fn(int, int) -> int,
}

impl StepRows {
    /// Where item `t` stores.
    pub(super) open spec fn at(self, t: int) -> int {
        (self.slot)(t)
    }

    /// Row `i` of page `p`, counted over the pages.
    pub(super) open spec fn row(self, p: int, i: int) -> int {
        self.page * p + i
    }

    /// Page `p` of request `r`.
    pub(super) open spec fn page_of(self, r: int, p: int) -> int {
        (self.table)(r * self.listed + p)
    }

    /// The position of request `r` in row `i` of the page that entry `p` of its table names.
    pub(super) open spec fn position(self, r: int, p: int, i: int) -> int {
        self.page * (self.gone)(r) + self.row(p, i)
    }

    /// Position `y` of request `r`, counted from the first one on the pages that the table names.
    pub(super) open spec fn listed_at(self, r: int, y: int) -> int {
        y - self.page * (self.gone)(r)
    }

    /// Item `t` is one of request `r`.
    pub(super) open spec fn of_request(self, t: int, r: int) -> bool {
        0 <= r < self.requests && (self.first)(r) <= t < (self.first)(r + 1)
    }

    /// The positions that request `r` had before the step.
    pub(super) open spec fn before(self, r: int) -> int {
        (self.len)(r) - (self.first)(r + 1) + (self.first)(r)
    }

    /// The positions of request `r` up to that of its item `t`, that one with them.
    pub(super) open spec fn up_to(self, r: int, t: int) -> int {
        (self.len)(r) - (self.first)(r + 1) + t + 1
    }

    /// How many members item `t` of request `r` reads.
    pub(super) open spec fn members(self, r: int, t: int) -> int {
        (self.reads)(r, t)
    }

    /// How many of the members are from before the step.
    pub(super) open spec fn old_members(self, r: int, t: int) -> int {
        (self.had)(r, t)
    }

    /// The last position of row `i` of a page, counted in the page.
    pub(super) open spec fn ends(self, i: int) -> int {
        self.every * i + self.every - 1
    }

    /// The last position of member `j` of item `t`, or its only one.
    pub(super) open spec fn seen(self, t: int, j: int) -> int {
        (self.low)(t) + self.ends(j)
    }

    /// The item whose position is that of the last member.
    pub(super) open spec fn last(self, r: int, t: int) -> int {
        self.seen(t, self.members(r, t) - 1) - (self.len)(r) + (self.first)(r + 1)
    }

    /// Fact 1: a row where an item stores is one of the pool.
    pub(super) open spec fn slots_in_pool(self) -> bool {
        forall|t: int|
            0 <= t < self.items && 0 <= #[trigger] self.at(t) ==> self.at(t) < self.page
                * self.pages
    }

    /// Fact 2: no two items store at one row.
    pub(super) open spec fn slots_differ(self) -> bool {
        forall|t: int, u: int|
            0 <= t < self.items && 0 <= u < self.items && t != u && 0 <= #[trigger] self.at(t) && 0
                <= #[trigger] self.at(u) ==> self.at(t) != self.at(u)
    }

    /// Fact 3: no item stores at a row that a request had before the step.
    pub(super) open spec fn old_rows_free(self) -> bool {
        forall|t: int, r: int, p: int, i: int|
            0 <= t < self.items && 0 <= #[trigger] self.at(t) && 0 <= r < self.requests && 0 <= p
                < self.listed && 0 <= i < self.page && self.position(r, p, i) < self.before(r)
                ==> self.at(t) != #[trigger] self.row(self.page_of(r, p), i)
    }

    /// Fact 4: an item stores at the row that its own position has.
    pub(super) open spec fn slots_are_own(self) -> bool {
        forall|t: int, r: int, p: int, i: int|
            0 <= t < self.items && #[trigger] self.of_request(t, r) && 0 <= p < self.listed && 0
                <= i < self.page && self.up_to(r, t) - 1 == #[trigger] self.position(r, p, i)
                ==> self.at(t) == self.row(self.page_of(r, p), i)
    }

    /// Fact 5: the table names pages, and a request ends on them.
    pub(super) open spec fn table_reaches(self) -> bool {
        &&& self.known <= self.held
        &&& forall|x: int| 0 <= x < self.held * self.listed ==> 0 <= #[trigger] (self.table)(x)
        &&& forall|r: int|
            0 <= r < self.requests ==> self.listed_at(r, #[trigger] (self.len)(r)) <= self.page
                * self.listed
    }

    /// Fact 6: the items of a request stand together, the requests one after the other, and none
    /// had less than nothing before.
    pub(super) open spec fn requests_in_order(self) -> bool {
        &&& 0 <= (self.first)(0)
        &&& forall|r: int|
            0 <= r < self.requests ==> #[trigger] (self.first)(r) <= (self.first)(r + 1) && 0
                <= self.before(r)
    }

    /// Facts 8 to 11: an item reads from a position on that is on the listed pages, no more members
    /// than the read shows, all that its position closes and no other, and of these the ones from
    /// before the step are counted from both sides. A row for a block of positions is read from the
    /// first one on, and no page of them has left.
    pub(super) open spec fn members_counted(self) -> bool {
        forall|t: int, r: int| #[trigger]
            self.of_request(t, r) && 0 <= t < self.items ==> self.counted_at(r, t)
    }

    /// The same of item `t` of request `r`.
    pub(super) open spec fn counted_at(self, r: int, t: int) -> bool {
        let (low, all, had) = ((self.low)(t), self.members(r, t), self.old_members(r, t));
        &&& 0 <= self.listed_at(r, low) && low <= self.up_to(r, t) && all <= self.reach
        &&& self.every * all <= self.up_to(r, t) - low < self.every * all + self.every
        &&& 0 <= had && self.before(r) - low < self.every * had + self.every
        &&& 1 <= had ==> low + self.every * had <= self.before(r)
        &&& self.every == 1 || (low == 0 && (self.gone)(r) == 0)
    }

    /// All that the joined contract asks, and that the requests of the step are among the known
    /// ones (fact 7).
    #[verifier::opaque]
    pub(super) open spec fn facts(self) -> bool {
        &&& 0 < self.every && 0 < self.each && self.page == self.every * self.each
        &&& 0 <= self.listed && self.requests <= self.known
        &&& self.slots_in_pool() && self.slots_differ() && self.old_rows_free()
        &&& self.slots_are_own() && self.table_reaches() && self.requests_in_order()
        &&& self.members_counted()
    }

    /// The first item of a request is an item.
    proof fn lemma_first(self, r: int)
        requires
            self.requests_in_order(),
            0 <= r <= self.requests,
        ensures
            0 <= (self.first)(r),
        decreases r,
    {
        if r > 0 {
            self.lemma_first(r - 1);
            assert((self.first)(r - 1) <= (self.first)(r - 1 + 1));
        }
    }

    /// An entry of the table of a request of the step names a page.
    proof fn lemma_named_page(self, r: int, p: int)
        requires
            self.facts(),
            0 <= r < self.requests && 0 <= p < self.listed,
        ensures
            0 <= self.page_of(r, p),
    {
        reveal(StepRows::facts);
        lemma_table_entry(self.listed, r, p, self.held);
        lemma_mul_is_commutative(self.listed, r);
        lemma_mul_is_commutative(self.listed, self.held);
        assert(0 <= (self.table)(r * self.listed + p));
    }

    /// The requests of the step are among those that the table has room for.
    pub(super) proof fn lemma_known(self)
        requires
            self.facts(),
        ensures
            0 < self.page && self.requests <= self.known <= self.held,
            0 < self.every && 0 < self.each && self.page == self.every * self.each,
    {
        reveal(StepRows::facts);
        lemma_mul_strictly_positive(self.every, self.each);
    }

    /// The last position of row `i` of a page is one of the page.
    pub(super) proof fn lemma_ends(self, i: int)
        requires
            0 < self.every && self.page == self.every * self.each && 0 <= i < self.each,
        ensures
            0 <= self.ends(i) < self.page,
    {
        lemma_mul_nonnegative(self.every, i);
        lemma_next_multiple(self.every, i, self.each);
    }

    /// Each member that an item reads stands in a row of a page that an entry of its request's
    /// table names.
    pub(super) proof fn lemma_member(self, t: int, r: int, j: int) -> (at: (int, int))
        requires
            self.facts(),
            0 <= t < self.items && self.of_request(t, r),
            0 <= j < self.members(r, t),
        ensures
            0 <= at.0 < self.listed && 0 <= at.1 < self.each && j < self.reach,
            self.seen(t, j) == self.position(r, at.0, self.ends(at.1)),
    {
        reveal(StepRows::facts);
        let (k, y) = (self.every, self.listed_at(r, (self.low)(t)) + j);
        assert(self.listed_at(r, (self.len)(r)) <= self.page * self.listed);
        lemma_next_multiple(k, j, self.members(r, t));
        assert(self.listed_at(r, (self.low)(t)) + k * j + k <= self.page * self.listed);
        assert(k * y + k <= k * (self.each * self.listed)) by {
            lemma_mul_is_associative(k, self.each, self.listed);
            if k == 1 {
                lemma_mul_basics(y);
                lemma_mul_basics(j);
                assert(k * y == y && k * j == j);
            } else {
                assert(y == j) by {
                    assert(self.page * (self.gone)(r) == 0) by {
                        lemma_mul_basics(self.page);
                    }
                }
            }
        }
        assert(y < self.each * self.listed) by {
            if self.each * self.listed <= y {
                lemma_mul_inequality(self.each * self.listed, y, k);
                lemma_mul_is_commutative(self.each * self.listed, k);
                lemma_mul_is_commutative(y, k);
            }
        }
        lemma_row_digits(y, self.listed, self.each);
        let (p, i) = (y / self.each, y % self.each);
        assert(k * y == self.page * p + k * i) by {
            lemma_mul_is_distributive_add(k, self.each * p, i);
            lemma_mul_is_associative(k, self.each, p);
        }
        if k > 1 {
            assert(self.page * (self.gone)(r) == 0) by {
                lemma_mul_basics(self.page);
            }
        } else {
            lemma_mul_basics(y);
            lemma_mul_basics(j);
            assert(k * y == y && k * j == j);
        }
        (p, i)
    }

    /// Two rows of the pool with one last position are one.
    pub(super) proof fn lemma_one_row(self, p: int, i: int, q: int, j: int)
        requires
            self.facts() && 0 <= i < self.each && 0 <= j < self.each,
            self.row(p, self.ends(i)) == self.row(q, self.ends(j)),
        ensures
            p == q && i == j,
    {
        self.lemma_known();
        self.lemma_ends(i);
        self.lemma_ends(j);
        lemma_one_place(self.page, p, self.ends(i), q, self.ends(j));
        lemma_mul_equality_converse(self.every, i, j);
    }

    /// The guards of a read find a member's place by rows, and that is its place by positions.
    pub(super) proof fn lemma_place_is(self, t: int, r: int, j: int, p: int, i: int)
        requires
            self.facts(),
            0 <= t < self.items && self.of_request(t, r),
        ensures
            (self.low)(t) + j == self.page * (self.gone)(r) + self.each * p + i <==> self.seen(t, j)
                == self.position(r, p, self.ends(i)),
    {
        reveal(StepRows::facts);
        let (k, y) = (self.every, self.each * p + i);
        assert(k * y == self.page * p + k * i) by {
            lemma_mul_is_distributive_add(k, self.each * p, i);
            lemma_mul_is_associative(k, self.each, p);
        }
        if k == 1 {
            lemma_mul_basics(y);
            lemma_mul_basics(j);
            assert(k * y == y && k * j == j);
        } else {
            assert(self.page * (self.gone)(r) == 0) by {
                lemma_mul_basics(self.page);
            }
            if k * j == k * y {
                lemma_mul_equality_converse(k, j, y);
            }
        }
    }

    /// The members of the cut port are no more than those of the port.
    pub(super) proof fn lemma_counts(self, t: int, r: int)
        requires
            self.facts(),
            0 <= t < self.items && self.of_request(t, r),
        ensures
            0 <= self.old_members(r, t) <= self.members(r, t),
    {
        reveal(StepRows::facts);
        let (k, had, all) = (self.every, self.old_members(r, t), self.members(r, t));
        assert(0 <= had);
        if all < had {
            lemma_next_multiple(k, all, had);
        }
    }

    /// Whether a member is from before the step, its count and its position say alike.
    pub(super) proof fn lemma_was_there(self, t: int, r: int, j: int)
        requires
            self.facts(),
            0 <= t < self.items && self.of_request(t, r) && 0 <= j,
        ensures
            j < self.old_members(r, t) <==> self.seen(t, j) < self.before(r),
            j < self.members(r, t) <==> self.seen(t, j) < self.up_to(r, t),
    {
        reveal(StepRows::facts);
        let (k, had, all) = (self.every, self.old_members(r, t), self.members(r, t));
        if j < had {
            lemma_next_multiple(k, j, had);
        } else {
            lemma_mul_inequality(had, j, k);
            lemma_mul_is_commutative(had, k);
            lemma_mul_is_commutative(j, k);
        }
        if j < all {
            lemma_next_multiple(k, j, all);
        } else {
            lemma_mul_inequality(all, j, k);
            lemma_mul_is_commutative(all, k);
            lemma_mul_is_commutative(j, k);
        }
    }

    /// **Old rows stay**: no item stores at the row of a position that the request had before the
    /// step.
    pub(super) proof fn lemma_old_row_stays(self, r: int, p: int, i: int, t: int)
        requires
            self.facts(),
            0 <= r < self.requests && 0 <= p < self.listed && 0 <= i < self.page,
            self.position(r, p, i) < self.before(r),
            0 <= t < self.items && 0 <= self.at(t),
        ensures
            self.at(t) != self.row(self.page_of(r, p), i),
    {
        reveal(StepRows::facts);
    }

    /// **Own rows are the stored ones**: member `j` past the old ones, in row `i` of the page of
    /// entry `p`, has the place where the item stores that the core's `Extended` names, and that is
    /// an item of the same request and none after `t`.
    pub(super) proof fn lemma_own_row(self, t: int, r: int, j: int, p: int, i: int)
        requires
            self.facts(),
            0 <= t < self.items,
            self.of_request(t, r),
            self.old_members(r, t) <= j < self.members(r, t),
            0 <= p < self.listed && 0 <= i < self.each,
            self.seen(t, j) == self.position(r, p, self.ends(i)),
        ensures
            ({
                let u = extended_item(self.last(r, t), self.every as nat, self.members(r, t), j);
                let place = self.row(self.page_of(r, p), self.ends(i));
                &&& 0 <= u <= t && self.of_request(u, r)
                &&& self.at(u) == place && 0 <= place && 0 <= self.page_of(r, p) < self.pages
                &&& forall|v: int|
                    0 <= v < self.items && v != u && 0 <= #[trigger] self.at(v) ==> self.at(v)
                        != place
            }),
    {
        self.lemma_known();
        self.lemma_ends(i);
        self.lemma_counts(t, r);
        self.lemma_was_there(t, r, j);
        self.lemma_named_page(r, p);
        reveal(StepRows::facts);
        let (k, all) = (self.every, self.members(r, t));
        let u = extended_item(self.last(r, t), k as nat, all, j);
        assert(k * (all - 1) - k * (all - 1 - j) == k * j) by {
            lemma_mul_is_distributive_sub(k, all - 1, all - 1 - j);
        }
        assert(self.up_to(r, u) - 1 == self.seen(t, j));
        self.lemma_first(r);
        assert(self.of_request(u, r));
        assert(self.at(u) == self.row(self.page_of(r, p), self.ends(i)));
        lemma_mul_nonnegative(self.page, self.page_of(r, p));
        lemma_page_of_pool(self.page, self.pages, self.page_of(r, p), self.ends(i));
    }

    /// The last member's item is the item itself where each position has a row.
    pub(super) proof fn lemma_last_is_own(self, t: int, r: int)
        requires
            self.facts(),
            0 <= t < self.items && self.of_request(t, r) && self.every == 1,
        ensures
            self.last(r, t) == t,
    {
        reveal(StepRows::facts);
        assert(self.every * self.members(r, t) == self.members(r, t));
        assert(self.every * (self.members(r, t) - 1) == self.members(r, t) - 1);
    }
}

/// **The facts can be met**, so what follows from them is not said of nothing: a request with one
/// position in page 1 stores two more behind it, and each item reads the whole text.
proof fn lemma_facts_met() -> (s: StepRows)
    ensures
        s.facts() && s.of_request(1, 0) && s.old_members(0, 1) == 1 && s.members(0, 1) == 3,
{
    let s = StepRows {
        every: 1,
        each: 4,
        page: 4,
        listed: 1,
        items: 2,
        requests: 1,
        known: 1,
        held: 1,
        pages: 2,
        reach: 4,
        first: |r: int| 2 * r,
        len: |r: int| 3int,
        table: |x: int| 1int,
        slot: |t: int| 5 + t,
        low: |t: int| 0int,
        gone: |r: int| 0int,
        reads: |r: int, t: int| 2 + t,
        had: |r: int, t: int| 1int,
    };
    lemma_met(s);
    s
}

/// **So they can with a window**: of six positions, four from before the step, the first page has
/// left. The two items read the last three, the second of them one old one.
proof fn lemma_facts_met_by_windows() -> (s: StepRows)
    ensures
        s.facts() && s.of_request(1, 0) && s.old_members(0, 1) == 1 && s.members(0, 1) == 3,
        (s.gone)(0) == 1 && (s.low)(1) == 3,
{
    let s = StepRows {
        every: 1,
        each: 2,
        page: 2,
        listed: 2,
        items: 2,
        requests: 1,
        known: 1,
        held: 1,
        pages: 3,
        reach: 3,
        first: |r: int| 2 * r,
        len: |r: int| 6int,
        table: |x: int| 2 - x,
        slot: |t: int| 2 + t,
        low: |t: int| 2 + t,
        gone: |r: int| 1int,
        reads: |r: int, t: int| 3int,
        had: |r: int, t: int| 2 - t,
    };
    lemma_met(s);
    s
}

/// **And in a step longer than the window**: the second item reads itself alone, and none from
/// before the step though the request had one.
proof fn lemma_facts_met_past_a_window() -> (s: StepRows)
    ensures
        s.facts() && s.of_request(1, 0) && s.old_members(0, 1) == 0 && s.members(0, 1) == 1,
        s.before(0) == 1 && (s.low)(1) == 2,
{
    let s = StepRows {
        every: 1,
        each: 4,
        page: 4,
        listed: 1,
        items: 2,
        requests: 1,
        known: 1,
        held: 1,
        pages: 2,
        reach: 1,
        first: |r: int| 2 * r,
        len: |r: int| 3int,
        table: |x: int| 1int,
        slot: |t: int| 5 + t,
        low: |t: int| 1 + t,
        gone: |r: int| 0int,
        reads: |r: int, t: int| 1int,
        had: |r: int, t: int| 0int,
    };
    lemma_met(s);
    s
}

/// **And in blocks of two**: with three positions before the step and two in it, one block was
/// closed, the first item closes another, and both read these two.
proof fn lemma_facts_met_by_blocks() -> (s: StepRows)
    ensures
        s.facts() && s.of_request(1, 0) && s.old_members(0, 1) == 1 && s.members(0, 1) == 2,
        s.last(0, 1) == 0,
{
    let s = StepRows {
        every: 2,
        each: 2,
        page: 4,
        listed: 2,
        items: 2,
        requests: 1,
        known: 1,
        held: 1,
        pages: 3,
        reach: 4,
        first: |r: int| 2 * r,
        len: |r: int| 5int,
        table: |x: int| 2 - x,
        slot: |t: int|
            if t == 0 {
                11int
            } else {
                4int
            },
        low: |t: int| 0int,
        gone: |r: int| 0int,
        reads: |r: int, t: int| 2int,
        had: |r: int, t: int| 1int,
    };
    lemma_met(s);
    s
}

/// The facts of a step with one request, from what its one request's rows are.
proof fn lemma_met(s: StepRows)
    requires
        s.requests == 1 && s.known == 1 && s.held == 1 && s.items == 2,
        0 < s.every && 0 < s.each && s.page == s.every * s.each,
        0 <= s.listed && s.slots_in_pool() && s.slots_differ() && s.members_counted(),
        (s.first)(0) == 0 && (s.first)(1) == 2 && 0 <= s.before(0),
        s.listed_at(0, (s.len)(0)) <= s.page * s.listed,
        forall|x: int| 0 <= x < s.listed ==> 0 <= #[trigger] (s.table)(x),
        s.old_rows_free() && s.slots_are_own(),
    ensures
        s.facts(),
{
    reveal(StepRows::facts);
}

} // verus!
