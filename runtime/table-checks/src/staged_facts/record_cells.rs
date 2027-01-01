//! **Which cells a pass that only proposes tokens reads and writes, checked on the staged words.**
//! The pass's writer fills the tables. Three of them say where the cached positions of a request
//! lie: the query starts, the lengths and the slot mapping. This check reads them back from the
//! staged bytes and compares every word with what the engine knows of each batched request: its
//! length before the record, the tokens that it runs, and the pages that it has. Nothing that the
//! writer wrote is taken on trust. The block of a step that serves is written in place and right by
//! proof (`kept_block`), and is not read back.
//!
//! The page words themselves are not checked here: the block table is the engine's own
//! (`device_table`). In a row of that table, the words past the request's pages may be old. No read
//! follows them, because the lengths checked here end inside the pages.
//!
//! What the tables say (`cells_say`) is a statement about their words as numbers, with no memory:
//! a copy whose words (`cells_at`) are equal says the same, so a record whose devices all take
//! their tables from one block is checked once.
use super::eval::staged_word;
use super::StagedTable;
use crate::batch::Batch;
pub use coral_collections::lent::LentLists;
use coral_spec::model::value::WordKindData;
use coral_plan_ir::ids::BufferIx;
use coral_plan_units::paged_read::TableAt;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::resource::Loc;
use vstd::resource::map::GhostPersistentSubmap;
#[cfg(verus_keep_ghost)]
use {
    super::cell_facts::lemma_request_of_token,
    super::written::cells::lemma_starts_rise,
    super::eval::staged_in,
    super::page_words::{lemma_table_words, table_word, table_words},
    super::record_states::starts_say,
    crate::batch::BatchEntry,
    crate::frame_names::first_token_index,
    coral_plan_dataflow::kept_covers::RowGuard,
    coral_spec::execution::memory::{Args, Mem},
    vstd::arithmetic::{
        div_mod::{lemma_div_is_ordered, lemma_div_multiples_vanish, lemma_multiply_divide_lt},
        mul::{lemma_mul_inequality, lemma_mul_is_commutative, lemma_mul_nonnegative},
    },
};

verus! {

/// The lengths that the guard reads are the ones that were checked.
// verus-lint: allow(no-new-open-spec): three equations between a plan's fact and the opened places
pub open spec fn lens_judged(g: RowGuard, t: CellTables) -> bool {
    t.lens == TableAt { buf: g.buffer, at: g.at } && t.kind.den() == g.kind.den()
}

/// **What each list number stands for**, permanently: which page has which place in the list of
/// that number. A list that grows keeps its number and enters its new page, so an entry never
/// changes, and two vouchers of one issuer never say two things of a place
/// (`lemma_vouchers_agree`). A voucher is a value of the proof and may be copied. The request
/// slots' pages give out the numbers and the voucher (`request_cells::numbers`).
pub type ListVoucher = GhostPersistentSubmap<(u64, int), u32>;

/// **`list` is what the list of number `k` was at some time**: each of its pages is entered at its
/// place.
#[verifier::opaque]
pub open spec fn list_recorded(m: Map<(u64, int), u32>, k: u64, list: Seq<u32>) -> bool {
    forall|j: int| 0 <= j < list.len() ==> m.contains_pair((k, j), #[trigger] list[j])
}

/// **The shorter of the two lists is the front of the other one.**
#[verifier::opaque]
pub open spec fn one_front(a: Seq<u32>, b: Seq<u32>) -> bool {
    forall|j: int| 0 <= j < a.len() && j < b.len() ==> #[trigger] a[j] == b[j]
}

/// Two lists of one number have one front, whichever vouchers tell of them and whenever.
proof fn lemma_one_front(
    m: Map<(u64, int), u32>,
    n: Map<(u64, int), u32>,
    k: u64,
    a: Seq<u32>,
    b: Seq<u32>,
)
    requires
        m.agrees(n) && list_recorded(m, k, a) && list_recorded(n, k, b),
    ensures
        one_front(a, b),
{
    reveal(list_recorded);
    reveal(one_front);
    assert forall|j: int| 0 <= j < a.len() && j < b.len() implies #[trigger] a[j] == b[j] by {
        assert(m.contains_pair((k, j), a[j]) && n.contains_pair((k, j), b[j]));
        assert(m.dom().contains((k, j)) && n.dom().contains((k, j)));
    }
}

/// The list that stands in a row of a block table: its number, and how many pages it has. Number 0
/// means that the list has no number.
pub type ListAt = (u64, usize);

/// A row of a block table, and the list that stands in it from here on.
pub type MovedList = (usize, ListAt);

/// The pages that a record's batched requests list in one store, in the order of the positions that
/// they hold. A request that gave old pages back lists only the ones after them, and `first` says
/// how many are missing in front.
///
/// The lists are the requests' own, lent while the record is made. No list moves meanwhile and no
/// page of one is copied, so a step pays nothing for the length of its texts. Only a value of the
/// proof (`BatchPages<'static>` in a `Ghost`) and the lists' numbers outlive that.
pub struct BatchPages<'a> {
    /// The pages listed, one list for each batched request.
    pub units: LentLists<'a, u32>,
    /// For each batched request, the first page of its request that it lists. One past the end of
    /// this list lists all its pages.
    pub first: Vec<u32>,
    /// For each batched request, the number of its list of pages. No other list ever had that
    /// number, and the list has only grown since it got it. 0: the list has no number, and nor does
    /// a row past the end.
    pub marks: Vec<u64>,
    /// What the numbers stand for.
    pub voucher: Tracked<Option<ListVoucher>>,
    /// For each batched request, the place in its list from which on its pages are its own alone
    /// (`BatchPages::lone`). Nothing is said of a row past the end.
    pub own: Vec<usize>,
}

/// **The list that stands in each row of a block table**, for the proof alone.
pub ghost struct ListsInTable {
    /// The list of row `s`.
    pub of: spec_fn(int) -> Seq<u32>,
}

impl ListsInTable {
    /// The list in row `s`.
    // verus-lint: allow(no-new-open-spec): the entry of a row
    pub open spec fn get(self, s: int) -> Seq<u32> {
        (self.of)(s)
    }
}

/// **Same number, same front.** Row `s` of a table holds the list `lists.get(s)` under the number
/// `marks[s].0`. If batched request `s` of a step, `now`, lists its pages under the same number,
/// the two lists have one front. So a step can skip the pages that the row already had and look at
/// the new ones alone.
#[verifier::opaque]
pub open spec fn marks_agree(marks: Seq<ListAt>, lists: ListsInTable, now: BatchPages) -> bool {
    forall|s: int|
        0 <= s < marks.len() && s < now.units@.len() && (#[trigger] now.marked(s)) == Some(
            marks[s].0,
        ) ==> one_front(lists.get(s), now.units@[s])
}

/// **Each number that a table has for a row is that of the list which stands there**, by the
/// voucher `v` of the issuer `id`. A row whose list has no known number has 0.
#[verifier::opaque]
pub open spec fn lists_vouched(
    marks: Seq<ListAt>,
    lists: ListsInTable,
    v: Option<ListVoucher>,
    id: Loc,
) -> bool {
    forall|s: int|
        0 <= s < marks.len() && (#[trigger] marks[s]).0 != 0 ==> (v matches Some(v) && v.id() == id
            && list_recorded(v@, marks[s].0, lists.get(s)))
}

/// One issuer gave both vouchers.
// verus-lint: allow(no-new-open-spec): the case in which two vouchers are one
pub(super) open spec fn one_issuer(a: Option<ListVoucher>, b: Option<ListVoucher>) -> bool {
    match (a, b) {
        (Some(x), Some(y)) => x.id() == y.id(),
        _ => false,
    }
}

/// `r` has the entries of `a` and of `b` if one issuer gave both. Otherwise it is one of the two:
/// `b` if `new`, else `a`.
// verus-lint: allow(no-new-open-spec): what `vouchers_joined` gives
pub(super) open spec fn joined(
    a: Option<ListVoucher>,
    b: Option<ListVoucher>,
    new: bool,
    r: Option<ListVoucher>,
) -> bool {
    if one_issuer(a, b) {
        &&& r is Some && r->0.id() == a->0.id()
        &&& forall|x: (u64, int), u: u32|
            a->0@.contains_pair(x, u) || b->0@.contains_pair(x, u)
                ==> #[trigger] r->0@.contains_pair(x, u)
    } else {
        r == if new {
            b
        } else {
            a
        }
    }
}

/// Joins the entries of `a` and `b` in one voucher, if one issuer gave both. Of two issuers'
/// vouchers one is kept: `b` if `new`, else `a`.
pub(super) proof fn vouchers_joined(
    tracked a: Option<ListVoucher>,
    tracked b: Option<ListVoucher>,
    new: bool,
) -> (tracked r: Option<ListVoucher>)
    ensures
        joined(a, b, new, r),
{
    match (a, b) {
        (Some(x), Some(y)) => {
            let tracked mut x = x;
            if x.id() == y.id() {
                let ghost (was, more) = (x@, y@);
                x.combine(y);
                assert forall|k: (u64, int), u: u32|
                    was.contains_pair(k, u) || more.contains_pair(
                        k,
                        u,
                    ) implies #[trigger] x@.contains_pair(k, u) by {
                    if was.contains_pair(k, u) && more.contains_key(k) {
                        assert(was.dom().intersect(more.dom()).contains(k));
                        assert(was[k] == more[k]);
                    }
                }
                Some(x)
            } else if new {
                Some(y)
            } else {
                Some(x)
            }
        },
        (Some(x), None) => if new {
            None
        } else {
            Some(x)
        },
        (None, Some(y)) => if new {
            Some(y)
        } else {
            None
        },
        (None, None) => None,
    }
}

/// The same voucher: of the same issuer, for the same numbers.
// verus-lint: allow(no-new-open-spec): what a copy of a voucher keeps
pub open spec fn same_voucher(a: Option<ListVoucher>, b: Option<ListVoucher>) -> bool {
    &&& a is Some == b is Some
    &&& (a, b) matches (Some(x), Some(y)) ==> x.id() == y.id() && x@ == y@
}

/// A copy of the voucher `v`.
pub fn voucher_again(v: &Tracked<Option<ListVoucher>>) -> (r: Tracked<Option<ListVoucher>>)
    ensures
        same_voucher(r@, v@),
{
    let tracked more = match v.borrow() {
        Some(x) => Some(x.duplicate()),
        None => None,
    };
    Tracked(more)
}

/// What a voucher tells of a list, a voucher with at least its entries tells too.
pub(super) proof fn lemma_list_recorded_joined(
    a: Map<(u64, int), u32>,
    r: Map<(u64, int), u32>,
    k: u64,
    list: Seq<u32>,
)
    requires
        list_recorded(a, k, list) && forall|x: (u64, int), u: u32|
            a.contains_pair(x, u) ==> #[trigger] r.contains_pair(x, u),
    ensures
        list_recorded(r, k, list),
{
    reveal(list_recorded);
    assert forall|j: int| 0 <= j < list.len() implies r.contains_pair(
        (k, j),
        #[trigger] list[j],
    ) by {
        assert(a.contains_pair((k, j), list[j]));
    }
}

/// **Rows with the same number have the same front**, at any two times. Both numbers come from the
/// issuer, and in a list of its a place never gets another page.
pub proof fn lemma_vouchers_agree(
    marks: Seq<ListAt>,
    lists: ListsInTable,
    now: BatchPages,
    tracked a: &Option<ListVoucher>,
    tracked b: &Option<ListVoucher>,
    id: Loc,
)
    requires
        lists_vouched(marks, lists, *a, id) && now.vouched(id) && same_voucher(*b, now.voucher@),
    ensures
        marks_agree(marks, lists, now),
{
    reveal(lists_vouched);
    reveal(BatchPages::vouched);
    reveal(marks_agree);
    if let (Some(x), Some(y)) = (a, b) {
        if x.id() == y.id() {
            let tracked mut both = x.duplicate();
            both.intersection_agrees(y);
            assert forall|s: int|
                0 <= s < marks.len() && s < now.units@.len() && (#[trigger] now.marked(s)) == Some(
                    marks[s].0,
                ) implies one_front(lists.get(s), now.units@[s]) by {
                lemma_one_front(x@, y@, marks[s].0, lists.get(s), now.units@[s]);
            }
        }
    }
}

impl<'a> BatchPages<'a> {
    /// The number of batched request `s`'s list, if it has one.
    // verus-lint: allow(no-new-open-spec): a word of the list, None past its end
    pub open spec fn marked(self, s: int) -> Option<u64> {
        if 0 <= s < self.marks@.len() && self.marks@[s] != 0 {
            Some(self.marks@[s])
        } else {
            None
        }
    }

    /// The place from which on batched request `s`'s pages are its own alone. If nobody said it,
    /// that is after its last page.
    // verus-lint: allow(no-new-open-spec): a word of the list, the list's length past its end
    pub open spec fn own_start_of(self, s: int) -> int {
        if 0 <= s < self.own@.len() {
            self.own@[s] as int
        } else {
            self.units@[s].len() as int
        }
    }

    /// **Each page of a batched request from `own_start_of` on stands nowhere else in the lists**:
    /// not with another request, and not twice in its own list. So a token that is written there
    /// takes the place of no older one, whichever caller asks for it.
    #[verifier::opaque]
    pub open spec fn lone(self) -> bool {
        forall|s: int, j: int, x: int, k: int|
            #![trigger self.units@[s][j], self.units@[x][k]]
            0 <= s < self.units@.len() && self.own_start_of(s) <= j < self.units@[s].len() && 0 <= x
                < self.units@.len() && 0 <= k < self.units@[x].len() && (s != x || j != k)
                ==> self.units@[s][j] != self.units@[x][k]
    }

    /// `lone` holds if nobody said which pages are a request's own.
    pub proof fn lemma_no_own_pages_is_lone(self)
        requires
            self.own@.len() == 0,
        ensures
            self.lone(),
    {
        reveal(BatchPages::lone);
    }

    /// Page `j` of batched request `s` stands at no other place in the lists.
    spec fn once(self, s: int, j: int) -> bool {
        forall|x: int, k: int|
            0 <= x < self.units@.len() && 0 <= k < self.units@[x].len() && (s != x || j != k)
                ==> self.units@[s][j] != #[trigger] self.units@[x][k]
    }

    /// `once`, decided by a look at every page of the lists.
    fn check_page_listed_once(&self, s: usize, j: usize) -> (b: bool)
        requires
            s < self.units@.len() && j < self.units@[s as int].len(),
        ensures
            b ==> self.once(s as int, j as int),
    {
        let u = self.units.list(s)[j];
        let mut x: usize = 0;
        while x < self.units.lists()
            invariant
                x <= self.units@.len(),
                forall|y: int, k: int|
                    0 <= y < x && 0 <= k < self.units@[y].len() && (s != y || j != k) ==> u
                        != #[trigger] self.units@[y][k],
            decreases self.units@.len() - x,
        {
            let units = self.units.list(x);
            let mut k: usize = 0;
            while k < units.len()
                invariant
                    k <= units@.len() && x < self.units@.len() && units@ == self.units@[x as int],
                    forall|i: int|
                        0 <= i < k && (s != x || j != i) ==> u
                            != #[trigger] self.units@[x as int][i],
                decreases units@.len() - k,
            {
                if units[k] == u && (x != s || k != j) {
                    return false;
                }
                k += 1;
            }
            x += 1;
        }
        true
    }

    /// **`lone`, decided from the lists themselves**, for a caller that has no owner's proof of it.
    /// Every page that is said to be a request's own is compared with all others.
    pub(super) fn check_own_pages_unshared(&self) -> (b: bool)
        ensures
            b ==> self.lone(),
    {
        let mut s: usize = 0;
        while s < self.units.lists()
            invariant
                s <= self.units@.len(),
                forall|x: int, j: int|
                    0 <= x < s && self.own_start_of(x) <= j < self.units@[x].len()
                        ==> #[trigger] self.once(x, j),
            decreases self.units@.len() - s,
        {
            let len = self.units.list(s).len();
            let mut j = if s < self.own.len() {
                self.own[s]
            } else {
                len
            };
            while j < len
                invariant
                    s < self.units@.len() && len == self.units@[s as int].len()
                        && self.own_start_of(s as int) <= j,
                    forall|k: int|
                        self.own_start_of(s as int) <= k < j && k < len ==> #[trigger] self.once(
                            s as int,
                            k,
                        ),
                decreases len - j,
            {
                if !self.check_page_listed_once(s, j) {
                    return false;
                }
                j += 1;
            }
            s += 1;
        }
        proof {
            reveal(BatchPages::lone);
            assert forall|x: int, j: int, y: int, k: int|
                #![trigger self.units@[x][j], self.units@[y][k]]
                0 <= x < self.units@.len() && self.own_start_of(x) <= j < self.units@[x].len() && 0
                    <= y < self.units@.len() && 0 <= k < self.units@[y].len() && (x != y || j
                    != k) implies self.units@[x][j] != self.units@[y][k] by {
                assert(self.once(x, j));
            }
        }
        true
    }

    /// `own_start_of` for each batched request: the places from which on their pages are their own.
    // verus-lint: allow(no-new-open-spec): `own_start_of` for every row
    pub open spec fn owns(self) -> Seq<usize> {
        Seq::new(self.units@.len(), |s: int| self.own_start_of(s) as usize)
    }

    /// `owns`, computed.
    pub(super) fn collect_own_starts(&self) -> (r: Vec<usize>)
        ensures
            r@ == self.owns(),
    {
        let mut r: Vec<usize> = Vec::with_capacity(self.units.lists());
        let mut s: usize = 0;
        while s < self.units.lists()
            invariant
                s <= self.units@.len() && r@.len() == s && forall|k: int|
                    0 <= k < s ==> #[trigger] r@[k] == self.own_start_of(k) as usize,
            decreases self.units@.len() - s,
        {
            r.push(
                if s < self.own.len() {
                    self.own[s]
                } else {
                    self.units.list(s).len()
                },
            );
            s += 1;
        }
        assert(r@ =~= self.owns());
        r
    }

    /// **The issuer `id` vouches for the lists**: each number is that of the batched request's
    /// list, and the pages that are said to be a request's own are its own.
    #[verifier::opaque]
    pub open spec fn vouched(self, id: Loc) -> bool {
        self.lone() && forall|s: int|
            0 <= s < self.units@.len() && (#[trigger] self.marked(s)) is Some ==> (
            self.voucher@ matches Some(v) && v.id() == id && list_recorded(
                v@,
                self.marks@[s],
                self.units@[s],
            ))
    }

    /// Lists without numbers need no voucher.
    pub proof fn lemma_without_list_numbers(self, id: Loc)
        requires
            self.marks@.len() == 0 && self.own@.len() == 0,
        ensures
            self.vouched(id),
    {
        self.lemma_no_own_pages_is_lone();
        reveal(BatchPages::vouched);
    }

    /// The first page that batched request `s` lists.
    // verus-lint: allow(no-new-open-spec): a word of the list, 0 past its end
    pub open spec fn first_of(self, s: int) -> int {
        if 0 <= s < self.first@.len() {
            self.first@[s] as int
        } else {
            0
        }
    }

    /// `first_of` of each batched request.
    // verus-lint: allow(no-new-open-spec): one entry a row
    pub open spec fn firsts(self) -> Seq<u32> {
        Seq::new(self.units@.len(), |s: int| self.first_of(s) as u32)
    }

    /// `firsts`, computed.
    pub(super) fn collect_firsts(&self) -> (r: Vec<u32>)
        ensures
            r@ == self.firsts(),
    {
        let mut r: Vec<u32> = Vec::with_capacity(self.units.lists());
        let mut s: usize = 0;
        while s < self.units.lists()
            invariant
                s <= self.units@.len() && r@.len() == s && forall|k: int|
                    0 <= k < s ==> #[trigger] r@[k] == self.first_of(k) as u32,
            decreases self.units@.len() - s,
        {
            r.push(
                if s < self.first.len() {
                    self.first[s]
                } else {
                    0
                },
            );
            s += 1;
        }
        assert(r@ =~= self.firsts());
        r
    }

    /// The unit of page `q` of batched request `s`, for a page that it lists.
    // verus-lint: allow(no-new-open-spec): the entry of a page in its row
    pub open spec fn page_at(self, s: int, q: int) -> int {
        self.units@[s][q - self.first_of(s)] as int
    }

    /// Batched requests that list all their pages.
    pub fn whole(units: LentLists<'a, u32>) -> (r: Self)
        ensures
            r.units == units && r.marks@.len() == 0 && r.own@.len() == 0,
            forall|s: int| #[trigger] r.first_of(s) == 0,
    {
        BatchPages {
            units,
            first: Vec::new(),
            marks: Vec::new(),
            voucher: Tracked(None),
            own: Vec::new(),
        }
    }

    /// The first page that batched request `s` lists.
    pub(super) fn first_listed_page(&self, s: u32) -> (n: u32)
        ensures
            n == self.first_of(s as int),
    {
        if (s as usize) < self.first.len() {
            self.first[s as usize]
        } else {
            0
        }
    }
}

/// The extra table of a store that is read through a window, and the longest request that the plan
/// allows.
#[derive(Clone, Copy)]
pub struct WindowAt {
    /// The first page that each batched request lists, `rows` words of the kind of the lengths.
    pub first: TableAt,
    /// The most positions that a request may have, since the plan's facts about kept pages speak of
    /// no more (`record_open::boxes_hold`). Where every page stays, the block table's width gives
    /// this limit.
    pub most: u32,
}

/// The three tables of a plan on one device, and their sizes. They may share a buffer: each has its
/// first word, counted in words of its own kind.
#[derive(Clone, Copy)]
pub struct CellTables {
    /// The query starts, `rows + 1` words: the batch tokens of batched request `s` are `starts[s]
    /// .. starts[s + 1]`.
    pub starts: TableAt,
    /// The lengths after the record, `rows` words.
    pub lens: TableAt,
    /// The slot mapping, `tokens` words: the cached position that batch token `t` writes, or -1.
    pub slots: TableAt,
    /// The kind of the starts and the lengths.
    pub kind: WordKindData,
    /// The kind of the slot words.
    pub slot_kind: WordKindData,
    /// How many batched requests the plan has room for.
    pub requests: u32,
    /// How many batch tokens the plan has room for.
    pub tokens: u32,
    /// How many cells a page has.
    pub cells: u32,
    /// The extra table of a store whose old pages may leave. `None`: every batched request lists
    /// all its pages.
    pub window: Option<WindowAt>,
}

/// What was refused, and where.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CellCause {
    /// There are more batched requests or batch tokens than the plan has room for, or fewer lists
    /// of pages.
    TooMany,
    /// The new tokens of batched request `at` do not fit its pages.
    Pages,
    /// `starts[at]` is not the number of batch tokens before batched request `at`.
    Start,
    /// `lens[at]` is not the length of batched request `at` after the record.
    Length,
    /// The word for the first page is not the first page that batched request `at` lists. Or the
    /// plan has no such word and the request does not list all its pages.
    First,
    /// Batched request `at` is longer than the plan's facts about kept pages speak of.
    Long,
    /// Batch token `at` does not write its own cell; or, past the last one, its word is not -1.
    Slot,
}

/// How many batch tokens come before batched request `s`; past the last batched request, all of
/// them.
// verus-lint: allow(no-new-open-spec): `first_token_index`, for the rows of the plan that the batch leaves empty
pub open spec fn tokens_before(batch: Batch, s: int) -> int {
    first_token_index(
        batch.den(),
        if s < batch.requests@.len() {
            s
        } else {
            batch.requests@.len() as int
        },
    )
}

/// The cached position of new token `i` of batched request `s`: cell `(old + i) % C` of the unit of
/// page `(old + i) / C`.
// verus-lint: allow(no-new-open-spec): the row a step's cell has in the cache
pub open spec fn cached_position_of_step(
    u: BatchPages,
    s: int,
    r: BatchEntry,
    cells: int,
    i: int,
) -> int {
    u.page_at(s, (r.old + i) / cells) * cells + (r.old + i) % cells
}

/// The new tokens of batched request `s` lie in the pages that it lists, and the pages before those
/// hold only older ones. Where pages leave, the request is no longer than the plan's facts speak
/// of.
#[verifier::opaque]
pub open spec fn request_fits(u: BatchPages, s: int, r: BatchEntry, t: CellTables) -> bool {
    &&& t.cells * u.first_of(s) <= r.old && r.old + r.count <= t.cells * (u.first_of(s)
        + u.units@[s].len())
    &&& t.window matches Some(x) ==> r.old + r.count <= x.most
}

/// The word for the first page that batched request `s` lists, as the check reads it, is the
/// session's. Where the plan has no such word, the request lists all its pages.
#[verifier::opaque]
spec fn first_matches(m: Mem, args: Args, u: BatchPages, t: CellTables, s: int) -> bool {
    match t.window {
        Some(w) => table_word(m, args, w.first, t.kind, s) == Some(u.first_of(s)),
        None => u.first_of(s) == 0,
    }
}

/// The words of the three tables of one store, and of the first pages where old pages may leave,
/// as numbers. What they say (`cells_say`) speaks of these values alone, so a memory whose words
/// are equal says the same.
pub ghost struct CellWords {
    /// The starts, `requests + 1` words.
    pub starts: Seq<int>,
    /// The lengths, `requests` words.
    pub lens: Seq<int>,
    /// The slot mapping, `tokens` words.
    pub slots: Seq<int>,
    /// The first page of each batched request, `requests` words, where the tables have a window.
    pub first: Option<Seq<int>>,
}

/// **The words of the tables `t` in memory `m`**, if all of them are there.
#[verifier::opaque]
pub open spec fn cells_at(m: Mem, args: Args, t: CellTables) -> Option<CellWords> {
    let first = match t.window {
        Some(x) => table_words(m, args, x.first, t.kind, t.requests as nat),
        None => Some(Seq::empty()),
    };
    match (
        table_words(m, args, t.starts, t.kind, (t.requests + 1) as nat),
        table_words(m, args, t.lens, t.kind, t.requests as nat),
        table_words(m, args, t.slots, t.slot_kind, t.tokens as nat),
        first,
    ) {
        (Some(starts), Some(lens), Some(slots), Some(f)) => Some(
            CellWords {
                starts,
                lens,
                slots,
                first: if t.window is Some {
                    Some(f)
                } else {
                    None
                },
            },
        ),
        _ => None,
    }
}

/// Word by word, `cells_at` holds the tables' words in `m`.
pub proof fn lemma_cells_at(m: Mem, args: Args, t: CellTables)
    ensures
        cells_at(m, args, t) matches Some(w) ==> {
            &&& w.starts.len() == t.requests + 1 && w.lens.len() == t.requests && w.slots.len()
                == t.tokens && (w.first is Some <==> t.window is Some)
            &&& forall|s: int|
                0 <= s <= t.requests ==> #[trigger] table_word(m, args, t.starts, t.kind, s)
                    == Some(w.starts[s])
            &&& forall|s: int|
                0 <= s < t.requests ==> #[trigger] table_word(m, args, t.lens, t.kind, s) == Some(
                    w.lens[s],
                )
            &&& forall|k: int|
                0 <= k < t.tokens ==> #[trigger] table_word(m, args, t.slots, t.slot_kind, k)
                    == Some(w.slots[k])
            &&& t.window matches Some(x) ==> forall|s: int|
                0 <= s < t.requests ==> #[trigger] table_word(m, args, x.first, t.kind, s) == Some(
                    w.first->0[s],
                )
        },
{
    reveal(cells_at);
    reveal(table_words);
}

/// **What the words of the three tables say**, of tables with room for `room.0` batched requests
/// and `room.1` batch tokens, with `room.2` cells a page: the starts (`starts_say`), each length
/// after the record (0 past the last batched request), the first page that each batched request
/// lists, the cell of every batch token, and -1 for every token past the last one. The writer says
/// it of the words it writes (`cells_of`), the check of the words it read (`cells_say`).
#[verifier::opaque]
pub open spec fn words_say(
    w: CellWords,
    u: BatchPages,
    batch: Batch,
    room: (int, int, int),
) -> bool {
    &&& starts_say(w.starts, batch.den(), room.0)
    &&& lens_say(w.lens, batch, room.0)
    &&& w.first matches Some(f) ==> forall|s: int|
        0 <= s < room.0 ==> #[trigger] u.first_of(s) == f[s]
    &&& slot_words_say(w.slots, u, batch, room.2, room.1)
}

/// **What a table of lengths holds**, for `n` batched requests of room: word `s` is the length of
/// batched request `s` after the record, and 0 past the last one.
#[verifier::opaque]
pub open spec fn lens_say(lens: Seq<int>, batch: Batch, n: int) -> bool {
    forall|s: int|
        0 <= s < n ==> #[trigger] lens[s] == if s < batch.requests@.len() {
            batch.requests@[s].old + batch.requests@[s].count
        } else {
            0
        }
}

/// **What a table of older lengths holds**, for `n` batched requests of room: word `s` is the
/// length of batched request `s` before the record, and 0 past the last one.
#[verifier::opaque]
pub open spec fn lens_before_say(lens: Seq<int>, batch: Batch, n: int) -> bool {
    forall|s: int|
        0 <= s < n ==> #[trigger] lens[s] == if s < batch.requests@.len() {
            batch.requests@[s].old as int
        } else {
            0
        }
}

/// **What a table of cells holds**, for `n` batch tokens of room and pages of `cells` cells: the
/// cell of every new token of each batched request (`slots_say`), and -1 past the last token.
#[verifier::opaque]
pub open spec fn slot_words_say(
    slots: Seq<int>,
    u: BatchPages,
    batch: Batch,
    cells: int,
    n: int,
) -> bool {
    let r = batch.requests@.len() as int;
    &&& forall|s: int|
        0 <= s < r ==> slots_say(
            slots,
            u,
            batch,
            cells,
            s,
            (#[trigger] batch.requests@[s]).count as int,
        )
    &&& forall|k: int| tokens_before(batch, r) <= k < n ==> #[trigger] slots[k] == -1
}

/// The room of the tables `t`: batched requests, batch tokens, cells a page.
// verus-lint: allow(no-new-open-spec): three fields, which every reader of `cells_say` unfolds
pub open spec fn room_of(t: CellTables) -> (int, int, int) {
    (t.requests as int, t.tokens as int, t.cells as int)
}

/// **What the words of the three tables of `t` say, of a batch that fits them**: the batch fits
/// (`request_fits`; with no table of first pages, each batched request lists all its pages), and
/// the words say what `words_say` asks. Any memory with the same words (`cells_at`) has it.
#[verifier::opaque]
pub open spec fn cells_say(
    w: Option<CellWords>,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
) -> bool {
    let n = batch.requests@.len() as int;
    w matches Some(w) && {
        &&& n <= t.requests <= u.units@.len() && t.cells > 0 && tokens_before(batch, n) <= t.tokens
        &&& forall|s: int| 0 <= s < n ==> request_fits(u, s, #[trigger] batch.requests@[s], t)
        &&& w.first is None ==> forall|s: int| 0 <= s < t.requests ==> #[trigger] u.first_of(s) == 0
        &&& words_say(w, u, batch, room_of(t))
    }
}

/// The first `n` new tokens of batched request `s` write their own cells, by the slot words.
#[verifier::opaque]
pub open spec fn slots_say(
    slots: Seq<int>,
    u: BatchPages,
    batch: Batch,
    cells: int,
    s: int,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n ==> slots[tokens_before(batch, s) + i] == #[trigger] cached_position_of_step(
            u,
            s,
            batch.requests@[s],
            cells,
            i,
        )
}

/// **The slot word of new token `i` of batched request `s` in memory `m` is its cell**, where the
/// tables' words say what `cells_say` asks.
pub proof fn lemma_step_slot(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
    at: (int, int),
)
    requires
        cells_say(cells_at(m, args, t), u, batch, t),
        0 <= at.0 < batch.requests@.len(),
        0 <= at.1 < batch.requests@[at.0].count,
    ensures
        table_word(m, args, t.slots, t.slot_kind, tokens_before(batch, at.0) + at.1) == Some(
            cached_position_of_step(u, at.0, batch.requests@[at.0], t.cells as int, at.1),
        ),
{
    let (s, i) = at;
    reveal(cells_say);
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    reveal(slots_say);
    lemma_cells_at(m, args, t);
    lemma_steps_inside(batch, s, i);
    assert(slots_say(
        cells_at(m, args, t)->Some_0.slots,
        u,
        batch,
        t.cells as int,
        s,
        batch.requests@[s].count as int,
    ));
    assert(cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i)
        == cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i));
}

/// Step `i` of batched request `s` has a token index below the number of all batch tokens.
pub(super) proof fn lemma_steps_inside(batch: Batch, s: int, i: int)
    requires
        0 <= s < batch.requests@.len(),
        0 <= i < batch.requests@[s].count,
    ensures
        0 <= tokens_before(batch, s) + i < tokens_before(batch, batch.requests@.len() as int),
{
    lemma_next_tokens(batch, s);
    lemma_starts_rise(batch, 0, s);
    lemma_starts_rise(batch, s + 1, batch.requests@.len() as int);
}

/// The first `n` new tokens of batched request `s` write their own cells, as the check reads them.
#[verifier::opaque]
spec fn slots_match(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
    s: int,
    n: int,
) -> bool {
    forall|i: int|
        0 <= i < n ==> table_word(m, args, t.slots, t.slot_kind, tokens_before(batch, s) + i)
            == Some(#[trigger] cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i))
}

/// The words about batched request `s` are the session's.
#[verifier::opaque]
spec fn request_words_match(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
    s: int,
) -> bool {
    &&& table_word(m, args, t.starts, t.kind, s) == Some(tokens_before(batch, s))
    &&& table_word(m, args, t.lens, t.kind, s) == Some(
        if s < batch.requests@.len() {
            batch.requests@[s].old + batch.requests@[s].count
        } else {
            0
        },
    )
    &&& first_matches(m, args, u, t, s)
    &&& s < batch.requests@.len() ==> request_fits(u, s, batch.requests@[s], t) && slots_match(
        m,
        args,
        u,
        batch,
        t,
        s,
        batch.requests@[s].count as int,
    )
}

/// The words about the first `n` batched requests are the session's.
#[verifier::opaque]
spec fn batch_words_match(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
    n: int,
) -> bool {
    forall|s: int| 0 <= s < n ==> #[trigger] request_words_match(m, args, u, batch, t, s)
}

/// Batch tokens `lo .. hi` write no cell.
#[verifier::opaque]
spec fn idle(m: Mem, args: Args, t: CellTables, lo: int, hi: int) -> bool {
    forall|k: int| lo <= k < hi ==> #[trigger] no_cell(m, args, t, k)
}

/// Batch token `k` writes no cell.
#[verifier::opaque]
spec fn no_cell(m: Mem, args: Args, t: CellTables, k: int) -> bool {
    table_word(m, args, t.slots, t.slot_kind, k) == Some(-1int)
}

/// **Checks the staged tables against the session's batched requests**: `batch`, and `pages`, where
/// list `s` has the pages of batched request `s`, in order. `pages` are numbers only. That each is
/// a page of the pool, and that no two requests write one, is for the allocator to say. The answer
/// holds in every memory that has the staged bytes at their buffers, at whatever addresses, at the
/// record's start or when an upload ends. A refusal names the cause and the batched request or
/// batch token.
pub fn check_cells(batch: &Batch, pages: &BatchPages, t: &CellTables, tables: &[StagedTable]) -> (r:
    Result<(), (CellCause, u32)>)
    ensures
        r is Ok ==> forall|m: Mem, args: Args| #[trigger]
            staged_in(m, args, tables@) ==> cells_say(cells_at(m, args, *t), *pages, *batch, *t),
{
    if batch.requests.len() > t.requests as usize || t.requests as usize > pages.units.lists()
        || t.cells == 0 {
        return Err((CellCause::TooMany, 0));
    }
    let c = Check { batch, pages, t, tables };
    let mut before: u32 = 0;
    let mut s: u32 = 0;
    proof {
        reveal(batch_words_match);
        batch.lemma_batch();
    }
    while s < t.requests
        invariant
            s <= t.requests,
            c.wf(),
            before == tokens_before(*batch, s as int),
            before <= t.tokens,
            c.batch == batch && c.pages == pages && c.t == t && c.tables == tables,
            forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, tables@) ==> batch_words_match(
                    m,
                    args,
                    *pages,
                    *batch,
                    *t,
                    s as int,
                ),
        decreases t.requests - s,
    {
        before =
        match c.check_request_words(s, before) {
            Ok(n) => n,
            Err(e) => return Err((e, s)),
        };
        proof {
            reveal(batch_words_match);
        }
        s += 1;
    }
    if c.word(t.starts, t.kind, s) != Some(before as i64) {
        return Err((CellCause::Start, s));
    }
    c.idle_from(before)?;
    proof {
        lemma_no_more_tokens(*batch, s as int);
        assert forall|m: Mem, args: Args| #[trigger] staged_in(m, args, tables@) implies cells_say(
            cells_at(m, args, *t),
            *pages,
            *batch,
            *t,
        ) by {
            lemma_all_match(m, args, *pages, *batch, *t);
        }
    }
    Ok(())
}

/// One more token that writes no cell.
proof fn lemma_idle_next(m: Mem, args: Args, t: CellTables, lo: int, k: int)
    requires
        idle(m, args, t, lo, k),
        no_cell(m, args, t, k),
    ensures
        idle(m, args, t, lo, k + 1),
{
    reveal(idle);
}

/// What every part of the check reads.
struct Check<'a> {
    batch: &'a Batch,
    pages: &'a BatchPages<'a>,
    t: &'a CellTables,
    tables: &'a [StagedTable<'a>],
}

impl Check<'_> {
    spec fn wf(self) -> bool {
        &&& self.batch.requests@.len() <= self.t.requests <= self.pages.units@.len() && self.t.cells
            > 0
    }

    /// Word `i` of a table, from the staged bytes.
    fn word(&self, t: TableAt, kind: WordKindData, i: u32) -> (w: Option<i64>)
        requires
            self.wf(),
        ensures
            w matches Some(x) ==> forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, self.tables@) ==> table_word(m, args, t, kind, i as int) == Some(
                    x as int,
                ),
    {
        match t.at.checked_add(i as i64) {
            Some(at) => staged_word(BufferIx(t.buf), kind, at, self.tables),
            None => None,
        }
    }

    /// Checks the words about batched request `s`, and gives the number of batch tokens before the
    /// next one.
    fn check_request_words(&self, s: u32, before: u32) -> (r: Result<u32, CellCause>)
        requires
            self.wf(),
            s < self.t.requests,
            before == tokens_before(*self.batch, s as int),
            before <= self.t.tokens,
        ensures
            r matches Ok(n) ==> n == tokens_before(*self.batch, s + 1) && n <= self.t.tokens && (
            forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, self.tables@) ==> request_words_match(
                    m,
                    args,
                    *self.pages,
                    *self.batch,
                    *self.t,
                    s as int,
                )),
    {
        if self.word(self.t.starts, self.t.kind, s) != Some(before as i64) {
            return Err(CellCause::Start);
        }
        let (len, next) = if (s as usize) < self.batch.requests.len() {
            let r = &self.batch.requests[s as usize];
            self.slots(s, before)?;
            proof {
                lemma_next_tokens(*self.batch, s as int);
            }
            (r.old as i64 + r.count as i64, before + r.count as u32)
        } else {
            proof {
                lemma_no_more_tokens(*self.batch, s as int);
                lemma_no_more_tokens(*self.batch, s + 1);
            }
            (0, before)
        };
        if self.word(self.t.lens, self.t.kind, s) != Some(len) {
            return Err(CellCause::Length);
        }
        let first = self.pages.first_listed_page(s);
        let right = match self.t.window {
            Some(w) => self.word(w.first, self.t.kind, s) == Some(first as i64),
            None => first == 0,
        };
        if !right {
            return Err(CellCause::First);
        }
        proof {
            reveal(first_matches);
        }
        proof {
            reveal(request_words_match);
        }
        Ok(next)
    }

    /// Checks that batched request `s`, whose new tokens start at batch token `first`, fits its
    /// pages and the batch's tokens.
    fn fits(&self, s: u32, first: u32) -> (o: Result<(), CellCause>)
        requires
            self.wf(),
            s < self.batch.requests@.len(),
            first <= self.t.tokens,
        ensures
            o is Ok ==> {
                let r = self.batch.requests@[s as int];
                &&& request_fits(*self.pages, s as int, r, *self.t)
                &&& r.old + r.count <= i64::MAX
                &&& first + r.count <= self.t.tokens
            },
    {
        let r = &self.batch.requests[s as usize];
        let (c, held, left) = (
            self.t.cells as u64,
            self.pages.units.list(s as usize).len(),
            self.pages.first_listed_page(s),
        );
        if r.count > (self.t.tokens - first) as usize {
            return Err(CellCause::TooMany);
        }
        if held > u32::MAX as usize {
            return Err(CellCause::Pages);
        }
        // The sum of two 32-bit numbers has 33 bits, so its product with the cells is computed in
        // 128.

        let pages = left as u128 + held as u128;
        proof {
            lemma_mul_nonnegative(c as int, pages as int);
            lemma_mul_inequality(c as int, u32::MAX as int, pages as int);
            lemma_mul_nonnegative(c as int, left as int);
            lemma_mul_inequality(left as int, pages as int, c as int);
            lemma_mul_is_commutative(c as int, left as int);
            lemma_mul_is_commutative(c as int, pages as int);
        }
        let all = c as u128 * pages;
        if all > i64::MAX as u128 {
            return Err(CellCause::Pages);
        }
        let (room, gone) = (all as u64, c * left as u64);
        if (r.old as u64) < gone || r.old as u64 > room || r.count as u64 > room - r.old as u64 {
            return Err(CellCause::Pages);
        }
        if let Some(x) = self.t.window {
            if r.old as u64 + r.count as u64 > x.most as u64 {
                return Err(CellCause::Long);
            }
        }
        proof {
            reveal(request_fits);
        }
        Ok(())
    }

    /// Checks that batched request `s` fits its pages, and that its tokens, from batch token
    /// `first` on, write their own cells.
    fn slots(&self, s: u32, first: u32) -> (o: Result<(), CellCause>)
        requires
            self.wf(),
            s < self.batch.requests@.len(),
            first == tokens_before(*self.batch, s as int),
            first <= self.t.tokens,
        ensures
            o is Ok ==> {
                let r = self.batch.requests@[s as int];
                &&& request_fits(*self.pages, s as int, r, *self.t)
                &&& r.old + r.count <= i64::MAX
                &&& first + r.count <= self.t.tokens
                &&& forall|m: Mem, args: Args| #[trigger]
                    staged_in(m, args, self.tables@) ==> slots_match(
                        m,
                        args,
                        *self.pages,
                        *self.batch,
                        *self.t,
                        s as int,
                        r.count as int,
                    )
            },
    {
        // Whether it fits its pages is a query of its own (`fits`): its products and the loop's
        // facts in one query cost up to 0.72M rlimit.
        match self.fits(s, first) {
            Ok(()) => {},
            Err(e) => return Err(e),
        }
        let r = &self.batch.requests[s as usize];
        proof {
            reveal(slots_match);
        }
        let mut i: u32 = 0;
        while (i as usize) < r.count
            invariant
                i <= r.count,
                self.wf(),
                s < self.batch.requests@.len(),
                *r == self.batch.requests@[s as int],
                first == tokens_before(*self.batch, s as int),
                first + r.count <= self.t.tokens,
                r.old + r.count <= i64::MAX,
                request_fits(*self.pages, s as int, *r, *self.t),
                forall|m: Mem, args: Args| #[trigger]
                    staged_in(m, args, self.tables@) ==> slots_match(
                        m,
                        args,
                        *self.pages,
                        *self.batch,
                        *self.t,
                        s as int,
                        i as int,
                    ),
            decreases r.count - i,
        {
            let want = self.cell(s, i);
            if want > i64::MAX as u64 || self.word(self.t.slots, self.t.slot_kind, first + i)
                != Some(want as i64) {
                return Err(CellCause::Slot);
            }
            proof {
                reveal(slots_match);
            }
            i += 1;
        }
        Ok(())
    }

    /// The cached position of new token `i` of batched request `s`.
    fn cell(&self, s: u32, i: u32) -> (v: u64)
        requires
            self.wf(),
            s < self.batch.requests@.len(),
            i < self.batch.requests@[s as int].count,
            self.batch.requests@[s as int].old + self.batch.requests@[s as int].count <= i64::MAX,
            request_fits(*self.pages, s as int, self.batch.requests@[s as int], *self.t),
        ensures
            v == cached_position_of_step(
                *self.pages,
                s as int,
                self.batch.requests@[s as int],
                self.t.cells as int,
                i as int,
            ),
    {
        let c = self.t.cells as u64;
        let at = self.batch.requests[s as usize].old as u64 + i as u64;
        let (p, e) = (at / c, at % c);
        let units = self.pages.units.list(s as usize);
        let (held, first) = (units.len(), self.pages.first_listed_page(s));
        proof {
            reveal(request_fits);
            lemma_mul_is_commutative(c as int, first + held);
            lemma_multiply_divide_lt(at as int, c as int, first + held);
            lemma_div_multiples_vanish(first as int, c as int);
            lemma_div_is_ordered(c as int * first as int, at as int, c as int);
            lemma_mul_is_commutative(c as int, first as int);
            assert(first <= p < first + held);
        }
        let u = units[(p - first as u64) as usize];
        proof {
            lemma_mul_nonnegative(u as int, c as int);
            lemma_mul_inequality(u as int, u32::MAX as int, c as int);
        }
        u as u64 * c + e
    }

    /// Checks that every batch token from `first` on writes no cell.
    fn idle_from(&self, first: u32) -> (r: Result<(), (CellCause, u32)>)
        requires
            self.wf(),
            first <= self.t.tokens,
        ensures
            r is Ok ==> forall|m: Mem, args: Args| #[trigger]
                staged_in(m, args, self.tables@) ==> idle(
                    m,
                    args,
                    *self.t,
                    first as int,
                    self.t.tokens as int,
                ),
    {
        let mut k: u32 = first;
        assert forall|m: Mem, args: Args| idle(m, args, *self.t, first as int, first as int) by {
            reveal(idle);
        }
        while k < self.t.tokens
            invariant
                first <= k <= self.t.tokens,
                self.wf(),
                forall|m: Mem, args: Args| #[trigger]
                    staged_in(m, args, self.tables@) ==> idle(
                        m,
                        args,
                        *self.t,
                        first as int,
                        k as int,
                    ),
            decreases self.t.tokens - k,
        {
            if self.word(self.t.slots, self.t.slot_kind, k) != Some(-1) {
                return Err((CellCause::Slot, k));
            }
            proof {
                assert forall|m: Mem, args: Args| #[trigger]
                    staged_in(m, args, self.tables@) implies idle(
                    m,
                    args,
                    *self.t,
                    first as int,
                    k + 1,
                ) by {
                    reveal(no_cell);
                    lemma_idle_next(m, args, *self.t, first as int, k as int);
                }
            }
            k += 1;
        }
        Ok(())
    }
}

/// The starts that tables with room for `t.requests` batched requests hold for `batch`.
spec fn starts_for(batch: Batch, t: CellTables) -> Seq<int> {
    Seq::new((t.requests + 1) as nat, |s: int| tokens_before(batch, s))
}

/// The lengths after the record that tables with room for `t.requests` batched requests hold for
/// `batch`: 0 past the last batched request.
spec fn lens_for(batch: Batch, t: CellTables) -> Seq<int> {
    Seq::new(
        t.requests as nat,
        |s: int|
            if s < batch.requests@.len() {
                batch.requests@[s].old + batch.requests@[s].count
            } else {
                0
            },
    )
}

/// The first page of each list, for tables with room for `t.requests` batched requests.
spec fn firsts_for(u: BatchPages, t: CellTables) -> Seq<int> {
    Seq::new(t.requests as nat, |s: int| u.first_of(s))
}

/// The words that the tables hold for `batch` and `u`, with the slot words `slots`.
spec fn words_for(u: BatchPages, batch: Batch, t: CellTables, slots: Seq<int>) -> CellWords {
    CellWords {
        starts: starts_for(batch, t),
        lens: lens_for(batch, t),
        slots,
        first: if t.window is Some {
            Some(firsts_for(u, t))
        } else {
            None
        },
    }
}

/// The words of each batched request, the last start and the tokens that write no cell together
/// are all there, and say what `cells_say` asks.
proof fn lemma_all_match(m: Mem, args: Args, u: BatchPages, batch: Batch, t: CellTables)
    requires
        batch.requests@.len() <= t.requests <= u.units@.len(),
        t.cells > 0,
        tokens_before(batch, batch.requests@.len() as int) <= t.tokens,
        batch_words_match(m, args, u, batch, t, t.requests as int),
        table_word(m, args, t.starts, t.kind, t.requests as int) == Some(
            tokens_before(batch, t.requests as int),
        ),
        idle(m, args, t, tokens_before(batch, batch.requests@.len() as int), t.tokens as int),
    ensures
        cells_say(cells_at(m, args, t), u, batch, t),
{
    lemma_count_words(m, args, u, batch, t);
    lemma_first_words(m, args, u, batch, t);
    lemma_requests_fit(m, args, u, batch, t);
    lemma_slot_words(m, args, u, batch, t);
    let slots = table_words(m, args, t.slots, t.slot_kind, t.tokens as nat)->Some_0;
    lemma_batch_words_say(u, batch, t, slots);
    lemma_cells_are(m, args, u, batch, t, slots);
    reveal(cells_say);
}

/// The starts and the lengths are there, and are the batch's.
proof fn lemma_count_words(m: Mem, args: Args, u: BatchPages, batch: Batch, t: CellTables)
    requires
        batch_words_match(m, args, u, batch, t, t.requests as int),
        table_word(m, args, t.starts, t.kind, t.requests as int) == Some(
            tokens_before(batch, t.requests as int),
        ),
    ensures
        table_words(m, args, t.starts, t.kind, (t.requests + 1) as nat) == Some(
            starts_for(batch, t),
        ),
        table_words(m, args, t.lens, t.kind, t.requests as nat) == Some(lens_for(batch, t)),
{
    reveal(batch_words_match);
    reveal(request_words_match);
    let (starts, lens) = (starts_for(batch, t), lens_for(batch, t));
    assert forall|s: int| 0 <= s < starts.len() implies #[trigger] table_word(
        m,
        args,
        t.starts,
        t.kind,
        s,
    ) == Some(starts[s]) by {
        if s < t.requests {
            assert(request_words_match(m, args, u, batch, t, s));
        }
    }
    assert forall|s: int| 0 <= s < lens.len() implies #[trigger] table_word(
        m,
        args,
        t.lens,
        t.kind,
        s,
    ) == Some(lens[s]) by {
        assert(request_words_match(m, args, u, batch, t, s));
    }
    lemma_table_words(m, args, t.starts, t.kind, starts);
    lemma_table_words(m, args, t.lens, t.kind, lens);
}

/// Where the tables have first pages, those words are there and are the lists' first pages; where
/// not, each list begins at page 0.
proof fn lemma_first_words(m: Mem, args: Args, u: BatchPages, batch: Batch, t: CellTables)
    requires
        batch_words_match(m, args, u, batch, t, t.requests as int),
    ensures
        t.window matches Some(x) ==> table_words(m, args, x.first, t.kind, t.requests as nat)
            == Some(firsts_for(u, t)),
        t.window is None ==> forall|s: int| 0 <= s < t.requests ==> #[trigger] u.first_of(s) == 0,
{
    reveal(batch_words_match);
    reveal(request_words_match);
    reveal(first_matches);
    let firsts = firsts_for(u, t);
    if let Some(x) = t.window {
        assert forall|s: int| 0 <= s < firsts.len() implies #[trigger] table_word(
            m,
            args,
            x.first,
            t.kind,
            s,
        ) == Some(firsts[s]) by {
            assert(request_words_match(m, args, u, batch, t, s));
        }
        lemma_table_words(m, args, x.first, t.kind, firsts);
    } else {
        assert forall|s: int| 0 <= s < t.requests implies #[trigger] u.first_of(s) == 0 by {
            assert(request_words_match(m, args, u, batch, t, s));
        }
    }
}

/// Each batched request fits its pages.
proof fn lemma_requests_fit(m: Mem, args: Args, u: BatchPages, batch: Batch, t: CellTables)
    requires
        batch.requests@.len() <= t.requests,
        batch_words_match(m, args, u, batch, t, t.requests as int),
    ensures
        forall|s: int|
            0 <= s < batch.requests@.len() ==> request_fits(u, s, #[trigger] batch.requests@[s], t),
{
    reveal(batch_words_match);
    reveal(request_words_match);
    assert forall|s: int| 0 <= s < batch.requests@.len() implies #[trigger] request_fits(
        u,
        s,
        batch.requests@[s],
        t,
    ) by {
        assert(request_words_match(m, args, u, batch, t, s));
    }
}

/// The batch's starts, lengths and first pages, with slot words that say what `words_say` asks of
/// them, say what it asks. No memory is read.
proof fn lemma_batch_words_say(u: BatchPages, batch: Batch, t: CellTables, slots: Seq<int>)
    requires
        forall|s: int|
            0 <= s < batch.requests@.len() ==> slots_say(
                slots,
                u,
                batch,
                t.cells as int,
                s,
                (#[trigger] batch.requests@[s]).count as int,
            ),
        forall|k: int|
            tokens_before(batch, batch.requests@.len() as int) <= k < t.tokens
                ==> #[trigger] slots[k] == -1,
    ensures
        words_say(words_for(u, batch, t, slots), u, batch, room_of(t)),
{
    reveal(words_say);
    reveal(lens_say);
    reveal(slot_words_say);
    reveal(starts_say);
    batch.lemma_batch();
}

/// The tables' words in `m` are the batch's, where each table's words are.
proof fn lemma_cells_are(
    m: Mem,
    args: Args,
    u: BatchPages,
    batch: Batch,
    t: CellTables,
    slots: Seq<int>,
)
    requires
        table_words(m, args, t.starts, t.kind, (t.requests + 1) as nat) == Some(
            starts_for(batch, t),
        ),
        table_words(m, args, t.lens, t.kind, t.requests as nat) == Some(lens_for(batch, t)),
        table_words(m, args, t.slots, t.slot_kind, t.tokens as nat) == Some(slots),
        t.window matches Some(x) ==> table_words(m, args, x.first, t.kind, t.requests as nat)
            == Some(firsts_for(u, t)),
    ensures
        cells_at(m, args, t) == Some(words_for(u, batch, t, slots)),
{
    reveal(cells_at);
}

/// The slot words of the batched requests and the tokens that write no cell are all there, and
/// say what `cells_say` asks of them.
proof fn lemma_slot_words(m: Mem, args: Args, u: BatchPages, batch: Batch, t: CellTables)
    requires
        tokens_before(batch, batch.requests@.len() as int) <= t.tokens,
        batch.requests@.len() <= t.requests,
        batch_words_match(m, args, u, batch, t, t.requests as int),
        idle(m, args, t, tokens_before(batch, batch.requests@.len() as int), t.tokens as int),
    ensures
        table_words(m, args, t.slots, t.slot_kind, t.tokens as nat) matches Some(w) && (forall|
            s: int,
        |
            0 <= s < batch.requests@.len() ==> slots_say(
                w,
                u,
                batch,
                t.cells as int,
                s,
                (#[trigger] batch.requests@[s]).count as int,
            )) && forall|k: int|
            tokens_before(batch, batch.requests@.len() as int) <= k < t.tokens ==> #[trigger] w[k]
                == -1,
{
    reveal(idle);
    reveal(no_cell);
    reveal(batch_words_match);
    reveal(request_words_match);
    reveal(slots_match);
    let n = batch.requests@.len() as int;
    assert forall|k: int| 0 <= k < t.tokens implies #[trigger] table_word(
        m,
        args,
        t.slots,
        t.slot_kind,
        k,
    ) is Some by {
        if k < tokens_before(batch, n) {
            let s = lemma_request_of_token(batch, n, k);
            let i = k - tokens_before(batch, s);
            assert(request_words_match(m, args, u, batch, t, s));
            assert(table_word(m, args, t.slots, t.slot_kind, tokens_before(batch, s) + i) == Some(
                cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i),
            ));
        } else {
            assert(no_cell(m, args, t, k));
        }
    }
    reveal(table_words);
    let w = Seq::new(
        t.tokens as nat,
        |k: int| table_word(m, args, t.slots, t.slot_kind, k)->Some_0,
    );
    assert(table_words(m, args, t.slots, t.slot_kind, t.tokens as nat) == Some(w));
    reveal(slots_say);
    assert forall|s: int| 0 <= s < n implies slots_say(
        w,
        u,
        batch,
        t.cells as int,
        s,
        (#[trigger] batch.requests@[s]).count as int,
    ) by {
        assert(request_words_match(m, args, u, batch, t, s));
        assert forall|i: int| 0 <= i < batch.requests@[s].count implies w[tokens_before(batch, s)
            + i] == #[trigger] cached_position_of_step(
            u,
            s,
            batch.requests@[s],
            t.cells as int,
            i,
        ) by {
            lemma_steps_inside(batch, s, i);
            assert(table_word(m, args, t.slots, t.slot_kind, tokens_before(batch, s) + i) == Some(
                cached_position_of_step(u, s, batch.requests@[s], t.cells as int, i),
            ));
        }
    }
    assert forall|k: int| tokens_before(batch, n) <= k < t.tokens implies #[trigger] w[k] == -1 by {
        assert(no_cell(m, args, t, k));
        lemma_starts_rise(batch, 0, n);
    }
}

/// Batched request `s` adds its own new tokens.
pub(super) proof fn lemma_next_tokens(batch: Batch, s: int)
    requires
        0 <= s < batch.requests@.len(),
    ensures
        tokens_before(batch, 0) == 0,
        tokens_before(batch, s + 1) == tokens_before(batch, s) + batch.requests@[s].count,
{
    batch.lemma_batch();
    assert(batch.den()[s].count == batch.requests@[s].count);
}

/// Past the last batched request no token is added.
pub(super) proof fn lemma_no_more_tokens(batch: Batch, s: int)
    requires
        s >= batch.requests@.len(),
    ensures
        tokens_before(batch, 0) == 0,
        tokens_before(batch, s) == tokens_before(batch, batch.requests@.len() as int),
{
}

} // verus!
