//! **What the scores ask of the index, where the step has stored its own entries first**
//! (`lemma_index_behind`): in one launch DeepSeek-V4 makes the entries of the blocks that the step
//! closes, stores them, and searches the index that is then there. An entry has its codes in one
//! array and its one scale in another, and each array has a store of its own. So both halves of an
//! entry have to come from the same side of the step: both as the pool had them, if the block was
//! closed before, else both from the row that the step made for the row that closes the block.
//!
//! What the contract lists (`entry_given`) is said of those cells, where they stood before any
//! store: the pool's own, or the made row's. What the program reads is the two arrays as the
//! stores leave them, in the index's shape. A number is asked where the contract's is known: a code
//! that is no number (7F) asks nothing, and gives none.
//!
//! The contract's list goes on ([`super::lists_by`]): the port's members, and behind them the rows
//! that the step's nodes make, one block apart. `lemma_told_behind` says for it what the node of
//! the scores asks ([`super::search_told`]).
//!
//! **Two premises are the contract's facts** and are not shown here: that the stores are the step's
//! (`stores_the_step`), by what it says of the slots, and that the list of made rows names every
//! row that closes a block (`names_the_closing`, a part of the first).
#[cfg(verus_keep_ghost)]
use super::{
    array_places::lemma_place_of, attention::*, compose::*, entry_behind::*, first_entries::*,
    last_rows::*, lists::numbers_of_row, lists_by::*, norm::regrouped, row_store::*, rows::*,
    search_entries::*, search_list::*, search_told::*,
};
use super::{
    entry_behind::EntriesAfterStore,
    lists::FirstRow,
    rows::ListMeaning,
    search_entries::{IndexArrays, IndexSizes},
};
#[cfg(verus_keep_ghost)]
use crate::ir::{Element, Ty};
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{num::*, ops::*, RunStart};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The statement
/// An index whose two arrays the step stores into before the search reads them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct IndexBehind {
    /// The sizes, as the scores read the index.
    pub z: IndexSizes,
    /// The store of the codes, and of which step it is.
    pub codes: EntriesAfterStore,
    /// The store of the scales.
    pub scales: EntriesAfterStore,
    /// The two arrays as their stores leave them.
    pub left: (HloMeaning, HloMeaning),
    /// The index that the scores read.
    pub index: IndexArrays,
}

impl IndexBehind {
    /// The chip.
    pub(crate) open spec fn chip(self) -> int {
        self.codes.steps.call.chip
    }

    /// **Both stores are of one step:** the same tables and slots, and the same list of the rows
    /// that an entry is made for. So they part old entries from new ones at the same block.
    pub(crate) open spec fn is_one_step(self) -> bool {
        let (a, b) = (self.codes, self.scales);
        &&& a.steps == b.steps && a.page == b.page && a.k.block == b.k.block
        &&& a.made == b.made && a.which == b.which
    }

    /// The sizes are the tables' and the pools': an entry has all its codes and one scale, and a
    /// store brings each of them.
    pub(crate) open spec fn sized(self) -> bool {
        let (z, a, b, y) = (self.z, self.codes, self.scales, self.codes.steps.call.z);
        &&& a.page == z.each && a.k.wide == z.width && b.k.wide == 1
        &&& a.k.first == 0 && a.k.many == z.width && b.k.first == 0 && b.k.many == 1
        &&& y.pages == z.stored && y.listed == z.pages * z.parts
    }

    /// **The scores read what the stores left**: number `i` of line `l` of a page is the same
    /// number of the pool, and the lists of pages are the step's own table.
    #[verifier::opaque]
    pub(crate) open spec fn reads_what_is_left(self, w: RunStart) -> bool {
        let (z, x, c, lists) = (self.z, self.index, self.chip(), self.codes.steps.call.xs[2]);
        &&& forall|p: int, l: int, i: int|
            0 <= p < z.stored && 0 <= l < z.each && 0 <= i < z.width ==> #[trigger] number_at(
                (x.codes)(w),
                c,
                (p, l),
                i,
            ) == ((self.left.0)(w).at)(
                c,
                in_line(self.codes.k.t.shape, z.width as int, p * z.each + l, i),
            )
        &&& forall|p: int, l: int|
            0 <= p < z.stored && 0 <= l < z.each ==> #[trigger] told_at((x.scales)(w), c, (p, l))
                == ((self.left.1)(w).at)(c, in_line(self.scales.k.t.shape, 1, p * z.each + l, 0))
        &&& lists.ty.shape.len() == 2 && lists.ty.shape[0] == self.codes.steps.call.z.requests
            && lists.ty.shape[1] == self.codes.steps.call.z.listed
        &&& forall|r: int, p: int|
            0 <= r < z.texts && 0 <= p < z.pages * z.parts ==> #[trigger] told_at(
                (x.lists)(w),
                c,
                (r, p),
            ) == (lists.at)(c, seq![r, p])
    }

    /// Number `i` of entry `m` of the contract's list is the code `n` of memory or of a made row.
    pub(crate) open spec fn is_code(
        self,
        w: RunStart,
        of: ClosedEntries,
        (m, i): (int, int),
        n: HloNum,
    ) -> bool {
        is_known(of.of.0, of.codes[m].get(i)) ==> code_read(w, self.index.kept.0, n)
            == HloNum::Real(real_of(of.codes[m].get(i)))
    }

    /// The scale of entry `m` of the contract's list is `n`.
    pub(crate) open spec fn is_scale(
        self,
        w: RunStart,
        of: ClosedEntries,
        m: int,
        n: HloNum,
    ) -> bool {
        is_known(of.of.1, of.scales[m].get(0)) ==> scale_read(w, self.index.kept.1, n)
            == HloNum::Real(real_of(of.scales[m].get(0)))
    }

    /// The step's row that closes block `m` of request `r`, where the step closes it.
    pub(crate) open spec fn closing_row(self, r: int, m: int) -> int {
        let y = self.codes.steps;
        y.call.start(r) + (self.codes.closes_at(m) - y.had(r))
    }

    /// **Entry `m` of request `r` as the contract has it**: the numbers that both pools had before
    /// the step, if the block was closed then; else those of the made row, its codes and its scale.
    pub(crate) open spec fn entry_given(
        self,
        w: RunStart,
        r: int,
        of: ClosedEntries,
        m: int,
    ) -> bool {
        let (a, b, c, line) = (self.codes, self.scales, self.chip(), self.codes.line(r, m));
        if a.closes_at(m) < a.steps.had(r) {
            &&& forall|i: int|
                0 <= i < self.z.width ==> #[trigger] self.is_code(
                    w,
                    of,
                    (m, i),
                    ((a.a.pool)(w).at)(c, in_line(a.k.t.shape, a.k.wide, line, i)),
                )
            &&& self.is_scale(
                w,
                of,
                m,
                ((b.a.pool)(w).at)(c, in_line(b.k.t.shape, b.k.wide, line, 0)),
            )
        } else {
            forall|q: int| #[trigger]
                a.is_made_for(w, (q, self.closing_row(r, m))) ==> {
                    &&& forall|i: int|
                        0 <= i < self.z.width ==> #[trigger] self.is_code(
                            w,
                            of,
                            (m, i),
                            cell((a.a.new)(w), c, q, i),
                        )
                    &&& self.is_scale(w, of, m, cell((b.a.new)(w), c, q, 0))
                }
        }
    }

    /// The same of every entry that the contract lists for the row.
    #[verifier::opaque]
    pub(crate) open spec fn entries_given(self, w: RunStart, r: int, of: ClosedEntries) -> bool {
        &&& of.codes.len() == of.scales.len()
        &&& forall|m: int| 0 <= m < of.codes.len() ==> #[trigger] self.entry_given(w, r, of, m)
    }
}

// ---------------------------------------------------------------- Where an entry stands
/// A block that is closed at a row has its page in the request's list, and its line in the pool.
proof fn lemma_page_listed(x: IndexBehind, w: RunStart, (t, r): (int, int), m: int)
    requires
        x.sized() && x.codes.stores_the_step(w) && x.reads_what_is_left(w),
        x.codes.steps.call.is_row_of(t, r) && 0 <= r < x.z.texts,
        x.codes.is_closed((t, r), m),
    ensures
        ({
            let page = told_at((x.index.lists)(w), x.chip(), (r, m / x.z.each as int));
            let line = m % x.z.each as int;
            &&& page is Int && 0 <= page->Int_0 < x.z.stored && 0 <= line < x.z.each
            &&& x.codes.line(r, m) == page->Int_0 * x.z.each + line
        }),
{
    let (u, y, each) = (x.codes, x.codes.steps.call, x.z.each as int);
    let (block, listed) = (u.k.block, y.z.listed);
    assert(0 < each && 0 < block && y.z.page == each * block && y.tables_right(u.steps.live)) by {
        reveal(EntriesAfterStore::stores_the_step);
        reveal(RowPool::fits);
    }
    // The request is no longer than its list, so neither are its blocks.
    assert((m + 1) * block <= listed * y.z.page) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::lengths_right);
    }
    lemma_mul_is_associative(listed, each, block);
    if m >= listed * each {
        lemma_mul_inequality(listed * each + 1, m + 1, block);
        lemma_mul_is_distributive_add_other_way(block, listed * each, 1);
        lemma_mul_basics(block);
    }
    lemma_on_its_page(m, listed, each);
    let p = m / each;
    let at = seq![r, p];
    assert(inside(y.xs[2].ty.shape, at)) by {
        reveal(IndexBehind::reads_what_is_left);
        reveal(inside);
        assert forall|d: int| 0 <= d < 2 implies 0 <= #[trigger] at[d] < y.xs[2].ty.shape[d] by {
            assert(d == 0 || d == 1);
        }
    }
    assert((y.xs[2].at)(y.chip, at) is Int && 0 <= y.listed(r, p) < y.z.pages) by {
        reveal(PagedCall::tables_right);
        reveal(PagedCall::tables_known);
        reveal(PagedCall::pages_right);
    }
    assert(told_at((x.index.lists)(w), x.chip(), (r, p)) == (y.xs[2].at)(y.chip, at)) by {
        reveal(IndexBehind::reads_what_is_left);
    }
}

// ---------------------------------------------------------------- Both halves of one entry
/// **An entry that the search finds reads as the contract's**: its codes and its scale are both
/// from before the step, or both from the row that the step made.
proof fn lemma_entry_found(
    x: IndexBehind,
    w: RunStart,
    (t, r): (int, int),
    of: ClosedEntries,
    m: int,
)
    requires
        x.is_one_step() && x.sized() && x.reads_what_is_left(w),
        x.codes.stores_the_step(w) && x.scales.stores_the_step(w),
        stores_rows(x.codes.k, x.codes.made, x.codes.a, x.left.0),
        stores_rows(x.scales.k, x.scales.made, x.scales.a, x.left.1),
        x.codes.steps.call.is_row_of(t, r) && 0 <= r < x.codes.steps.served && r < x.z.texts,
        x.codes.is_closed((t, r), m) && x.entry_given(w, r, of, m),
    ensures
        entry_kept(x.z, x.index, (w, x.chip()), r, of, m),
{
    let (a, b, c, z) = (x.codes, x.scales, x.chip(), x.z);
    lemma_page_listed(x, w, (t, r), m);
    let page = told_at((x.index.lists)(w), c, (r, m / z.each as int))->Int_0;
    let line = m % z.each as int;
    assert(b.line(r, m) == a.line(r, m) && b.closes_at(m) == a.closes_at(m));
    let old = a.closes_at(m) < a.steps.had(r);
    let row = x.closing_row(r, m);
    // The scale.
    lemma_entry_behind(b, x.left.1, w, (t, r), (m, 0));
    let scale = ((x.left.1)(w).at)(c, in_line(b.k.t.shape, 1, a.line(r, m), 0));
    assert(told_at((x.index.scales)(w), c, (page, line)) == scale) by {
        reveal(IndexBehind::reads_what_is_left);
    }
    if !old {
        let q = choose|q: int| #[trigger] b.is_made_for(w, (q, row));
        assert(b.is_made_for(w, (q, row)) && a.is_made_for(w, (q, row)));
    }
    assert(x.is_scale(w, of, m, scale));
    // And each code.
    assert forall|i: int|
        0 <= i < z.width && is_known(of.of.0, of.codes[m].get(i)) implies code_read(
        w,
        x.index.kept.0,
        #[trigger] number_at((x.index.codes)(w), c, (page, line), i),
    ) == HloNum::Real(real_of(of.codes[m].get(i))) by {
        lemma_entry_behind(a, x.left.0, w, (t, r), (m, i));
        let code = ((x.left.0)(w).at)(c, in_line(a.k.t.shape, a.k.wide, a.line(r, m), i));
        assert(number_at((x.index.codes)(w), c, (page, line), i) == code) by {
            reveal(IndexBehind::reads_what_is_left);
        }
        if !old {
            let q = choose|q: int| #[trigger] a.is_made_for(w, (q, row));
            assert(a.is_made_for(w, (q, row)));
            assert(x.is_code(w, of, (m, i), cell((a.a.new)(w), c, q, i)));
        }
        assert(x.is_code(w, of, (m, i), code));
    }
}

/// **The index behind the step's own stores has the entries of the blocks that are closed at a
/// row**, as the contract lists them: what the scores ask of it ([`index_has`]).
pub(crate) proof fn lemma_index_behind(
    x: IndexBehind,
    w: RunStart,
    (t, r): (int, int),
    of: ClosedEntries,
)
    requires
        x.is_one_step() && x.sized() && x.reads_what_is_left(w),
        x.codes.stores_the_step(w) && x.scales.stores_the_step(w),
        stores_rows(x.codes.k, x.codes.made, x.codes.a, x.left.0),
        stores_rows(x.scales.k, x.scales.made, x.scales.a, x.left.1),
        x.codes.steps.call.is_row_of(t, r) && 0 <= r < x.codes.steps.served && r < x.z.texts,
        of.codes.len() * x.codes.k.block <= x.codes.steps.call.position(t, r) + 1,
        x.entries_given(w, r, of),
    ensures
        index_has(x.z, x.index, (w, x.chip()), r, of),
{
    reveal(IndexBehind::entries_given);
    assert(0 < x.codes.k.block) by {
        reveal(EntriesAfterStore::stores_the_step);
        reveal(RowPool::fits);
    }
    assert forall|m: int| 0 <= m < of.codes.len() implies #[trigger] entry_kept(
        x.z,
        x.index,
        (w, x.chip()),
        r,
        of,
        m,
    ) by {
        lemma_mul_inequality(m + 1, of.codes.len() as int, x.codes.k.block);
        assert(x.entry_given(w, r, of, m));
        lemma_entry_found(x, w, (t, r), of, m);
    }
    reveal(index_has);
}

// ---------------------------------------------------------------- The index's shape
/// **An array in the index's shape has the pool's numbers**: number `i` of line `l` of page `p` is
/// number `i` of the pool's line `p * each + l`. So the scores may read the pool laid out by page
/// and entry, whatever shape the store has: also that very shape, where the array is the pool.
pub(crate) proof fn lemma_codes_laid(
    (z, e): (IndexSizes, Element),
    (codes, left): (HloMeaning, HloMeaning),
    w: RunStart,
    (c, p, l, i): (int, int, int, int),
)
    requires
        w.exact && 0 <= p < z.stored && 0 <= l < z.each && 0 <= i < z.width,
        regrouped(
            codes,
            left,
            left(w).ty.shape,
            Ty { element: e, shape: seq![z.stored, z.each, z.width] },
        ),
    ensures
        number_at(codes(w), c, (p, l), i) == (left(w).at)(
            c,
            in_line(left(w).ty.shape, z.width as int, p * z.each + l, i),
        ),
{
    let (shape, at) = (seq![z.stored, z.each, z.width], seq![p, l, i]);
    lemma_flat_three(shape, at);
    assert(inside(shape, at)) by {
        reveal(inside);
    }
    lemma_place_of(shape, at);
}

/// The same of the one number that an entry has in the array of scales.
pub(crate) proof fn lemma_scales_laid(
    (z, e): (IndexSizes, Element),
    (scales, left): (HloMeaning, HloMeaning),
    w: RunStart,
    (c, p, l): (int, int, int),
)
    requires
        w.exact && 0 <= p < z.stored && 0 <= l < z.each,
        regrouped(scales, left, left(w).ty.shape, Ty { element: e, shape: seq![z.stored, z.each] }),
    ensures
        told_at(scales(w), c, (p, l)) == (left(w).at)(
            c,
            in_line(left(w).ty.shape, 1, p * z.each + l, 0),
        ),
{
    super::indices::lemma_two(z.stored, z.each, p, l);
    lemma_mul_basics(p * z.each + l);
}

// ---------------------------------------------------------------- A list that goes on with the
// step's own
/// The two lists of a contract that go on with the step's own entries.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs alone"))]
pub ghost struct ListsBehind {
    /// The codes and the scales from before the step, as the ports show them.
    pub old: (ListMeaning, ListMeaning),
    /// The nodes that make the codes and the scales, a row for each row of the step.
    pub nodes: (HloMeaning, HloMeaning),
    /// How many entries a row lists, and which row made the last.
    pub many: FirstRow,
    /// Which row made the last of them.
    pub last: FirstRow,
}

impl ListsBehind {
    /// The codes that the contract lists for each row.
    pub(crate) open spec fn codes(self, block: int) -> ListMeaning {
        gone_on_by(self.old.0, self.nodes.0, (self.many, self.last), block)
    }

    /// The scales.
    pub(crate) open spec fn scales(self, block: int) -> ListMeaning {
        gone_on_by(self.old.1, self.nodes.1, (self.many, self.last), block)
    }

    /// The entries from before the step alone.
    pub(crate) open spec fn before(self, (w, c, t): (RunStart, int, int)) -> ClosedEntries {
        ClosedEntries {
            codes: (self.old.0)(w, c, t),
            scales: (self.old.1)(w, c, t),
            of: (Element::F8E4M3Fn, Element::F32),
        }
    }

    /// The entries of all blocks that are closed at the row.
    pub(crate) open spec fn listed(
        self,
        block: int,
        (w, c, t): (RunStart, int, int),
    ) -> ClosedEntries {
        ClosedEntries {
            codes: (self.codes(block))(w, c, t),
            scales: (self.scales(block))(w, c, t),
            of: (Element::F8E4M3Fn, Element::F32),
        }
    }

    /// The entry that row `s` of the step makes, as a list of one.
    pub(crate) open spec fn made(self, (w, c, s): (RunStart, int, int)) -> ClosedEntries {
        ClosedEntries {
            codes: seq![numbers_of_row((self.nodes.0)(w), c, s)],
            scales: seq![numbers_of_row((self.nodes.1)(w), c, s)],
            of: (Element::F8E4M3Fn, Element::F32),
        }
    }
}

impl IndexBehind {
    /// **How the row's list is cut at the step**: the blocks that were closed before, by the port,
    /// then those that the step closes, each one block behind the other.
    pub(crate) open spec fn list_goes_on(
        self,
        g: ListsBehind,
        w: RunStart,
        (t, r): (int, int),
    ) -> bool {
        let (y, block, old) = (self.codes.steps, self.codes.k.block, g.before((w, self.chip(), t)));
        let (h, n) = (old.codes.len() as int, (g.many)(w, t));
        &&& y.call.is_row_of(t, r) && 0 <= r < y.served && r < self.z.texts
        &&& old.scales.len() == h && h <= n && n * block <= y.call.position(t, r) + 1
        &&& h * block <= y.had(r) && (h < n ==> y.had(r) < (h + 1) * block && (g.last)(w, t)
            == self.closing_row(r, n - 1))
    }

    /// The port's numbers are those that the two pools had before the step.
    pub(crate) open spec fn old_is_read(
        self,
        g: ListsBehind,
        w: RunStart,
        (t, r): (int, int),
    ) -> bool {
        let (a, b, c, old) = (self.codes, self.scales, self.chip(), g.before((w, self.chip(), t)));
        forall|m: int|
            0 <= m < old.codes.len() ==> {
                let line = #[trigger] a.line(r, m);
                &&& forall|i: int|
                    0 <= i < self.z.width ==> #[trigger] self.is_code(
                        w,
                        old,
                        (m, i),
                        ((a.a.pool)(w).at)(c, in_line(a.k.t.shape, a.k.wide, line, i)),
                    )
                &&& self.is_scale(
                    w,
                    old,
                    m,
                    ((b.a.pool)(w).at)(c, in_line(b.k.t.shape, b.k.wide, line, 0)),
                )
            }
    }

    /// **What a made row brings reads back as the nodes' numbers** of the row that it is made for.
    pub(crate) open spec fn new_reads_back(
        self,
        g: ListsBehind,
        w: RunStart,
        (q, s): (int, int),
    ) -> bool {
        let (a, b, c, own) = (self.codes, self.scales, self.chip(), g.made((w, self.chip(), s)));
        &&& forall|i: int|
            0 <= i < self.z.width ==> #[trigger] self.is_code(
                w,
                own,
                (0, i),
                cell((a.a.new)(w), c, q, i),
            )
        &&& self.is_scale(w, own, 0, cell((b.a.new)(w), c, q, 0))
    }

    /// All that is asked for one row of one run. Of a made row that closes no block of the list
    /// nothing is asked: the host may name one, and it is stored nowhere.
    #[verifier::opaque]
    pub(crate) open spec fn row_goes_on(
        self,
        g: ListsBehind,
        w: RunStart,
        (t, r): (int, int),
    ) -> bool {
        &&& self.is_one_step() && self.sized() && self.reads_what_is_left(w)
        &&& self.codes.stores_the_step(w) && self.scales.stores_the_step(w)
        &&& stores_rows(self.codes.k, self.codes.made, self.codes.a, self.left.0)
        &&& stores_rows(self.scales.k, self.scales.made, self.scales.a, self.left.1)
        &&& self.list_goes_on(g, w, (t, r)) && self.old_is_read(g, w, (t, r))
        &&& forall|q: int, m: int|
            (g.before((w, self.chip(), t))).codes.len() <= m < (g.many)(w, t)
                && #[trigger] self.codes.is_made_for(w, (q, self.closing_row(r, m)))
                ==> self.new_reads_back(g, w, (q, self.closing_row(r, m)))
    }
}

/// The row that made entry `m` of the list is the one that closes block `m`.
pub(crate) proof fn lemma_maker_closes(
    x: IndexBehind,
    g: ListsBehind,
    w: RunStart,
    (t, r): (int, int),
    m: int,
)
    requires
        x.list_goes_on(g, w, (t, r)) && 0 < x.codes.k.block,
        (g.before((w, x.chip(), t))).codes.len() <= m < (g.many)(w, t),
    ensures
        made_by((g.last)(w, t), x.codes.k.block, (g.many)(w, t), m) == x.closing_row(r, m),
        x.codes.steps.had(r) <= x.codes.closes_at(m),
        x.codes.steps.call.start(r) <= x.closing_row(r, m) <= t,
{
    let (block, n, h) = (
        x.codes.k.block,
        (g.many)(w, t),
        g.before((w, x.chip(), t)).codes.len() as int,
    );
    lemma_mul_is_distributive_sub(block, n, m + 1);
    lemma_mul_is_commutative(block, n);
    lemma_mul_is_commutative(block, m + 1);
    lemma_mul_inequality(h + 1, m + 1, block);
    lemma_mul_inequality(m + 1, n, block);
    assert(n - 1 - m == n - (m + 1) && n - 1 + 1 == n);
}

/// The contract's list gives each entry as the search finds it.
proof fn lemma_list_given(x: IndexBehind, g: ListsBehind, w: RunStart, (t, r): (int, int))
    requires
        x.row_goes_on(g, w, (t, r)),
    ensures
        x.entries_given(w, r, g.listed(x.codes.k.block, (w, x.chip(), t))),
        (g.listed(x.codes.k.block, (w, x.chip(), t))).codes.len() == (g.many)(w, t),
{
    reveal(IndexBehind::row_goes_on);
    let (block, c) = (x.codes.k.block, x.chip());
    let (old, of) = (g.before((w, c, t)), g.listed(block, (w, c, t)));
    let (h, n) = (old.codes.len() as int, (g.many)(w, t));
    assert(0 < block) by {
        reveal(EntriesAfterStore::stores_the_step);
        reveal(RowPool::fits);
    }
    assert(of.codes.len() == n && of.scales.len() == n);
    assert forall|m: int| 0 <= m < n implies #[trigger] x.entry_given(w, r, of, m) by {
        let line = x.codes.line(r, m);
        if m < h {
            lemma_mul_inequality(m + 1, h, block);
            assert(x.codes.closes_at(m) < x.codes.steps.had(r));
            assert(of.codes[m] == old.codes[m] && of.scales[m] == old.scales[m]);
            assert forall|i: int| 0 <= i < x.z.width implies #[trigger] x.is_code(
                w,
                of,
                (m, i),
                ((x.codes.a.pool)(w).at)(c, in_line(x.codes.k.t.shape, x.codes.k.wide, line, i)),
            ) by {
                assert(x.is_code(
                    w,
                    old,
                    (m, i),
                    ((x.codes.a.pool)(w).at)(
                        c,
                        in_line(x.codes.k.t.shape, x.codes.k.wide, line, i),
                    ),
                ));
            }
        } else {
            lemma_maker_closes(x, g, w, (t, r), m);
            let s = x.closing_row(r, m);
            let own = g.made((w, c, s));
            assert(h + (m - h) == m);
            assert(of.codes[m] == own.codes[0] && of.scales[m] == own.scales[0]);
            assert forall|q: int| #[trigger] x.codes.is_made_for(w, (q, s)) implies (forall|i: int|
                0 <= i < x.z.width ==> #[trigger] x.is_code(
                    w,
                    of,
                    (m, i),
                    cell((x.codes.a.new)(w), c, q, i),
                )) && x.is_scale(w, of, m, cell((x.scales.a.new)(w), c, q, 0)) by {
                assert(x.new_reads_back(g, w, (q, s)));
                assert forall|i: int| 0 <= i < x.z.width implies #[trigger] x.is_code(
                    w,
                    of,
                    (m, i),
                    cell((x.codes.a.new)(w), c, q, i),
                ) by {
                    assert(x.is_code(w, own, (0, i), cell((x.codes.a.new)(w), c, q, i)));
                }
            }
        }
    }
    reveal(IndexBehind::entries_given);
}

/// **Each row that a node of scores is asked for has its entries, where the step has stored its own
/// first**: the same that [`super::search_told::lemma_told_by_memory`] says of an index that lies
/// in memory. `at` gives the stores of a launch, on the chip.
pub(crate) proof fn lemma_told_behind(
    u: Lowered,
    b: int,
    (x, g, block): (IndexTold, ListsBehind, int),
    at: spec_fn(ProgramLaunch) -> IndexBehind,
    c: int,
)
    requires
        x.codes == g.codes(block) && x.scales == g.scales(block),
        forall|r: ProgramLaunch, i: int|
            u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
                r,
                i,
                b,
            ) ==> {
                let (w, y) = (u.start(r), at(r));
                &&& y.z == x.z && y.index == x.index && y.chip() == c && y.codes.k.block == block
                &&& y.row_goes_on(g, w, (i, (x.who)(w, i)))
                &&& index_at((x.closed)(w), c, i) == HloNum::Int((g.many)(w, i))
            },
    ensures
        index_told(u, b, x, c),
{
    assert forall|r: ProgramLaunch, i: int|
        u.happened(r) && u.item(r, i) && u.sources_known(r, i, b) && #[trigger] u.nodes_known(
            r,
            i,
            b,
        ) implies x.row_told((u.start(r), c, i)) by {
        let (w, y) = (u.start(r), at(r));
        let (q, of) = ((x.who)(w, i), g.listed(block, (w, c, i)));
        lemma_list_given(y, g, w, (i, q));
        reveal(IndexBehind::row_goes_on);
        lemma_index_behind(y, w, (i, q), of);
        assert(x.listed((w, c, i)) == of);
    }
    reveal(index_told);
}

} // verus!
