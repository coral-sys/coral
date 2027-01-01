//! **Pages that request slots share** (`PagedCacheStore`, four cells a page), a house of leases of
//! the session's one authority that keeps no value of its own: what a request slot holds is the
//! value of the leases it lists, and its length. A launch lends the leases of every batched request
//! slot once, and the record writes what the plan's exit fact says (`batch::unit_after`). A request
//! may add positions across a page boundary.
#[cfg(verus_keep_ghost)]
use crate::batch::{
    lemma_slot_apart, exit_speaks_of, exit_step, lemma_exit_step, lemma_fill, lemma_fill_at,
    lemma_unit_after, slots_apart, unit_after,
};
use crate::batch::Grow;
#[cfg(verus_keep_ghost)]
use crate::batch::in_batch;
#[cfg(verus_keep_ghost)]
use crate::plan::{
    key, lemma_paged_stores_has, list_pages, p_cell, paged_store_witness, p_len, p_new,
    paged_plan_store, paged_batch, paged_leaves, paged_reads, paged_store, paged_stores,
    paged_tables, paged_units, word,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::{in_store, is_number, listed_units};
use coral_collections::nested_lists::NestedLists;
use coral_runtime_plugin::plugin::step_state::{
    CellSteps, StepOwnership, StepStateBinding, StoreRecord,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_state::{
    entry_fact_lent, events_store, stays_for, exit_fact_written, lemma_listed_units_lent,
    lent_holds, tables_in, unit_left, unit_region, units_named_lent,
};
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::{LaunchRecord, SlotRegion, SlotLease};
use coral_slot_ownership::{LaunchTicket, LeaseKey, SlotLeases};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, ItemKey, Names};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The leases of `held` that are not `Free` were last written, and the `Writing` ones last lent,
/// before launch `launch`.
pub open spec fn leases_written_before(
    held: Map<LeaseKey, SlotLease<CellSteps>>,
    launch: nat,
) -> bool {
    forall|k: LeaseKey| #[trigger]
        held.contains_key(k) && !(k is Free) ==> held[k].written_at() < launch && (k is Writing
            ==> held[k].lent_at() < launch)
}

/// Page word `i` of a list: its page `i`, or 0 past its end.
fn page_word(l: &[u32], i: usize) -> (w: u32)
    ensures
        w == if i < l@.len() {
            l@[i as int]
        } else {
            0
        },
{
    if i < l.len() {
        l[i]
    } else {
        0
    }
}

/// Pages of four cells each. A request slot lists its pages and the lease of each, and holds
/// `lens[q]` positions: position `i` lies in cell `i % 4` of its page `i / 4`. Its free leases
/// (`Free`) are the free list.
pub struct PagedCacheStore {
    /// The pages of each request slot.
    pub lists: NestedLists<u32>,
    /// How many positions each request slot holds.
    pub lens: Vec<u32>,
    /// The lease of each listed page.
    pub keys: Ghost<Seq<Seq<LeaseKey>>>,
    /// The leases: those of listed pages, and the free list.
    pub leases: Tracked<SlotLeases<CellSteps>>,
}

impl PagedCacheStore {
    /// The number of page `j` of request slot `q`.
    pub open spec fn page_num(self, q: int, j: int) -> int {
        self.lists@[q][j] as int
    }

    /// Page `j` of request slot `q`, as a region.
    pub open spec fn page(self, q: int, j: int) -> SlotRegion {
        SlotRegion::device(paged_store(), self.page_num(q, j))
    }

    /// The lease of page `j` of request slot `q`.
    pub open spec fn lease(self, q: int, j: int) -> SlotLease<CellSteps> {
        self.leases@@[self.keys@[q][j]]
    }

    /// How many positions request slot `q` holds.
    pub open spec fn len_of(self, q: int) -> int {
        self.lens@[q] as int
    }

    /// Page `j` of request slot `q` is one of the store's, leased by a share or by its `Writing`
    /// lease, and its `Free` lease is not in the free list.
    pub open spec fn page_right(self, q: int, j: int) -> bool {
        let k = self.keys@[q][j];
        &&& self.leases@@.contains_key(k) && self.leases@@[k].region() == self.page(q, j)
        &&& !(k is Free) && (k is Writing ==> k == LeaseKey::Writing(self.page(q, j)))
        &&& !self.leases@@.contains_key(LeaseKey::Free(self.page(q, j)))
        &&& k is ReadShare ==> !self.leases@@.contains_key(LeaseKey::Writing(self.page(q, j)))
        &&& self.page_num(q, j) < paged_units()
    }

    /// Every list has a lease name and a length per request slot, at most three pages, and no name
    /// is listed twice.
    pub open spec fn shape(self) -> bool {
        &&& self.keys@.len() == self.lists@.len() && self.lens@.len() == self.lists@.len()
        &&& forall|q: int|
            0 <= q < self.lists@.len() ==> (#[trigger] self.keys@[q]).len() == self.lists@[q].len()
                && self.lists@[q].len() <= list_pages()
        &&& forall|q: int, i: int, r: int, j: int|
            0 <= q < self.lists@.len() && 0 <= i < self.lists@[q].len() && 0 <= r
                < self.lists@.len() && 0 <= j < self.lists@[r].len() && (q != r || i != j)
                ==> #[trigger] self.keys@[q][i] != #[trigger] self.keys@[r][j]
    }

    /// Position `i` of request slot `q` holds step `s`: its page's lease says so.
    pub open spec fn holds_at(self, q: int, i: int, s: StepId) -> bool {
        &&& 0 <= i && i / 4 < self.lists@[q].len()
        &&& self.lease(q, i / 4).value().contains_key(i % 4)
        &&& self.lease(q, i / 4).value()[i % 4] == s
    }

    /// Word `2 + j` of request slot `q`'s table: its page `j`, or 0 past its list.
    pub open spec fn word_of(self, q: int, j: int) -> int {
        if j < self.lists@[q].len() {
            self.lists@[q][j] as int
        } else {
            0
        }
    }

    /// Page `j` of `a`'s request slot gets one of the positions the launch adds.
    pub open spec fn touched(self, a: Grow, j: int) -> bool {
        let n = self.len_of(a.slot as int);
        n < 4 * j + 4 && 4 * j < n + a.new
    }

    /// The store can bind `a` as batched request `r` under `names`: the positions it adds fit its
    /// pages, each page that gets one is being written, and each position it holds holds the step
    /// that its key names.
    pub open spec fn binds(self, a: Grow, r: int, names: Names) -> bool {
        let (q, n, k) = (a.slot as int, self.len_of(a.slot as int), a.new as int);
        &&& q < self.lists@.len() && 0 < k && n + k <= 4 * self.lists@[q].len()
        &&& forall|j: int|
            0 <= j < self.lists@[q].len() && #[trigger] self.touched(a, j)
                ==> self.keys@[q][j] is Writing
        &&& forall|i: int| 0 <= i < n ==> #[trigger] self.holds_at(q, i, names[key(r, i)])
        &&& forall|i: int| 0 <= i < n + k ==> names.contains_key(#[trigger] key(r, i))
    }

    /// The leases of every batched request slot.
    pub open spec fn batch_keys(self, batch: Seq<Grow>) -> Set<LeaseKey>
        decreases batch.len(),
    {
        if batch.len() == 0 {
            Set::empty()
        } else {
            self.batch_keys(batch.drop_last()) + self.keys@[batch.last().slot as int].to_set()
        }
    }

    /// What the record writes for batched request `a`: each of its first `j` pages that gets a
    /// position, after the record.
    pub open spec fn pages_written(self, a: Grow, at: StoreRecord, j: int) -> Map<
        SlotRegion,
        CellSteps,
    >
        decreases j,
    {
        if j <= 0 {
            Map::empty()
        } else {
            let m = self.pages_written(a, at, j - 1);
            let q = a.slot as int;
            if j - 1 < self.lists@[q].len() && self.touched(a, j - 1) {
                m.insert(
                    self.page(q, j - 1),
                    unit_after(at, self.page_num(q, j - 1), self.lease(q, j - 1).value()),
                )
            } else {
                m
            }
        }
    }

    /// What the record writes for the batch.
    pub open spec fn batch_written(self, batch: Seq<Grow>, at: StoreRecord) -> Map<
        SlotRegion,
        CellSteps,
    >
        decreases batch.len(),
    {
        if batch.len() == 0 {
            Map::empty()
        } else {
            self.batch_written(batch.drop_last(), at).union_prefer_right(
                self.pages_written(batch.last(), at, list_pages()),
            )
        }
    }
}

impl PagedCacheStore {
    /// The index table of `a`: its length, the positions added, and its three page words.
    pub open spec fn words(self, a: Grow) -> Seq<int> {
        let q = a.slot as int;
        seq![
            self.lens@[q] as int,
            a.new as int,
            self.word_of(q, 0),
            self.word_of(q, 1),
            self.word_of(q, 2),
        ]
    }

    /// Each batched request's table lies in the record's memory, five words a request.
    pub open spec fn tables_at(self, batch: Seq<Grow>, at: StoreRecord) -> bool {
        forall|q: int|
            0 <= q < batch.len() ==> tables_in(
                at.tables,
                at.args,
                paged_tables(),
                0 + q * 5,
                self.words(#[trigger] batch[q]),
            )
    }

    /// The store is right, whatever the authority: its shape, and each listed page.
    pub open spec fn right(self) -> bool {
        &&& self.shape()
        &&& forall|q: int, j: int|
            0 <= q < self.lists@.len() && 0 <= j < self.lists@[q].len()
                ==> #[trigger] self.page_right(q, j)
    }
}

impl PagedCacheStore {
    /// The store keeps request slot `a.slot` and can write its words.
    pub open spec fn keeps_one(self, a: Grow) -> bool {
        a.slot < self.lists@.len() && a.slot < self.lens@.len() && a.new <= 12
    }

    /// The plan is the paged plan, the batch is its batch, no request slot twice, and each
    /// batched request can be bound.
    pub open spec fn binds_all(self, batch: Seq<Grow>, at: StoreRecord) -> bool {
        &&& at.store == paged_plan_store()
        &&& at.args.ints.contains_key(paged_batch()) && at.args.ints[paged_batch()] == batch.len()
        &&& slots_apart(batch)
        &&& forall|r: int| 0 <= r < batch.len() ==> #[trigger] self.binds(batch[r], r, at.names)
    }

    /// What a commit did: the lists stay, each batched request slot grew by its added positions
    /// and holds them, the others keep their lengths, and the shares and free leases stay.
    pub open spec fn grew(self, batch: Seq<Grow>, at: StoreRecord, now: Self) -> bool {
        &&& now.lists@ == self.lists@ && now.keys@ == self.keys@
        &&& now.leases@@.dom() == self.leases@@.dom() && now.lens@.len() == self.lens@.len()
        &&& forall|r: int|
            0 <= r < batch.len() ==> now.len_of(#[trigger] batch[r].slot as int) == self.len_of(
                batch[r].slot as int,
            ) + batch[r].new
        &&& forall|q: int|
            0 <= q < self.lens@.len() && !in_batch(batch, q) ==> #[trigger] now.lens@[q]
                == self.lens@[q]
        &&& forall|r: int, i: int|
            0 <= r < batch.len() && 0 <= i < self.len_of(batch[r].slot as int) + batch[r].new
                ==> #[trigger] now.holds_at(batch[r].slot as int, i, at.names[key(r, i)])
        &&& forall|k: LeaseKey| #[trigger]
            now.leases@@.contains_key(k) && !(k is Writing) ==> now.leases@@[k] == self.leases@@[k]
    }
}

impl PagedCacheStore {
    /// Each batched request slot grows by the positions it adds; nothing else changes.
    fn grow_lens(&mut self, batch: &[Grow])
        requires
            slots_apart(batch@),
            forall|r: int|
                0 <= r < batch@.len() ==> (#[trigger] batch@[r]).slot < old(self).lens@.len()
                    && old(self).len_of(batch@[r].slot as int) + batch@[r].new <= 12,
        ensures
            final(self).lists@ == old(self).lists@ && final(self).keys@ == old(self).keys@,
            final(self).leases == old(self).leases,
            final(self).lens@.len() == old(self).lens@.len(),
            forall|r: int|
                0 <= r < batch@.len() ==> final(self).len_of(#[trigger] batch@[r].slot as int)
                    == old(self).len_of(batch@[r].slot as int) + batch@[r].new,
            forall|q: int|
                0 <= q < old(self).lens@.len() && !in_batch(batch@, q)
                    ==> #[trigger] final(self).lens@[q] == old(self).lens@[q],
    {
        let ghost (was, b) = (*self, batch@);
        let mut x: usize = 0;
        while x < batch.len()
            invariant
                x <= b.len() && b == batch@ && slots_apart(b),
                forall|r: int|
                    0 <= r < b.len() ==> (#[trigger] b[r]).slot < was.lens@.len() && was.len_of(
                        b[r].slot as int,
                    ) + b[r].new <= 12,
                self.lists@ == was.lists@ && self.keys@ == was.keys@ && self.leases == was.leases,
                self.lens@.len() == was.lens@.len(),
                forall|r: int|
                    0 <= r < x ==> self.len_of(#[trigger] b[r].slot as int) == was.len_of(
                        b[r].slot as int,
                    ) + b[r].new,
                forall|r: int|
                    x <= r < b.len() ==> self.len_of(#[trigger] b[r].slot as int) == was.len_of(
                        b[r].slot as int,
                    ),
                forall|q: int|
                    0 <= q < was.lens@.len() && !in_batch(b, q) ==> #[trigger] self.lens@[q]
                        == was.lens@[q],
            decreases b.len() - x,
        {
            let a = batch[x];
            proof {
                assert(b[x as int] == a);
                assert(in_batch(b, a.slot as int));
            }
            let l = self.lens[a.slot];
            self.lens.set(a.slot, l + a.new as u32);
            proof {
                lemma_slot_apart(b, x as int);
            }
            x += 1;
        }
    }
}

impl StepStateBinding for PagedCacheStore {
    /// The batched requests: each a request slot, and the positions the launch adds.
    type Batch = Vec<Grow>;

    open spec fn store_place(&self) -> (bool, int) {
        (false, paged_store())
    }

    /// The leases are of the authority, the store is right, and each lease was last written and
    /// lent by a launch that was recorded.
    open spec fn inv(&self, owner: StepOwnership) -> bool {
        &&& self.leases@.owner() == owner.id() && self.right()
        &&& leases_written_before(self.leases@@, owner.launched() + 1)
    }

    open spec fn requests(batch: Vec<Grow>) -> nat {
        batch@.len()
    }

    open spec fn keeps(&self, batch: Vec<Grow>) -> bool {
        forall|q: int| 0 <= q < batch@.len() ==> self.keeps_one(#[trigger] batch@[q])
    }

    open spec fn can_bind(&self, batch: Vec<Grow>, at: StoreRecord) -> bool {
        self.binds_all(batch@, at)
    }

    open spec fn table_place(&self, plan: int) -> Seq<(BufferId, int, int)> {
        seq![(paged_tables(), 0, 5)]
    }

    open spec fn index_table(&self, batch: Vec<Grow>, q: int, t: int) -> Seq<int> {
        self.words(batch@[q])
    }

    open spec fn written_before(&self, launch: nat) -> bool {
        leases_written_before(self.leases@@, launch)
    }

    open spec fn commit_effect(&self, batch: Vec<Grow>, at: StoreRecord, now: Self) -> bool {
        self.grew(batch@, at, now)
    }

    fn request_count(batch: &Vec<Grow>) -> usize {
        batch.len()
    }

    fn table_count(&self, plan: u64) -> usize {
        1
    }

    fn place_of_table(&self, plan: u64, t: usize) -> (u64, u64, u64) {
        (1, 0, 5)
    }

    fn write_index_table(&self, batch: &Vec<Grow>, q: usize, t: usize, out: &mut Vec<u32>) {
        let ghost was = out@;
        let a = batch[q];
        assert(self.keeps_one(batch@[q as int]));
        let l = self.lists.list(a.slot).unwrap();
        let (w0, w1, w2) = (page_word(l, 0), page_word(l, 1), page_word(l, 2));
        out.push(self.lens[a.slot]);
        out.push(a.new as u32);
        out.push(w0);
        out.push(w1);
        out.push(w2);
        assert(out@.map_values(|w: u32| w as int) =~= was.map_values(|w: u32| w as int)
            + self.words(a));
    }

    proof fn lemma_written_before(self, owner: StepOwnership) {
        assert forall|n: nat| owner.launched() < n implies #[trigger] self.written_before(n) by {
            assert forall|k: LeaseKey| #[trigger]
                self.leases@@.contains_key(k) && !(k is Free) implies self.leases@@[k].written_at()
                < n && (k is Writing ==> self.leases@@[k].lent_at() < n) by {}
        }
    }

    proof fn lemma_inv_kept(self, was: StepOwnership, now: StepOwnership) {
        reveal(stays_for);
    }

    fn commit_step(
        &mut self,
        batch: &Vec<Grow>,
        launch: u64,
        at: Ghost<StoreRecord>,
        Tracked(ticket): Tracked<&LaunchTicket>,
        Tracked(owner): Tracked<&mut StepOwnership>,
    ) {
        let ghost was = *self;
        let ghost b = batch@;
        let ghost keys = was.batch_keys(b);
        let ghost written = was.batch_written(b, at@);
        let ghost mut lent = was.leases@@;
        let ghost mut mid = was;
        proof {
            assert forall|q: int| 0 <= q < b.len() implies tables_in(
                at@.tables,
                at@.args,
                paged_tables(),
                0 + q * 5,
                was.words(#[trigger] b[q]),
            ) by {
                assert(was.index_table(*batch, q, 0) == was.words(b[q]));
                assert(was.table_place(at@.plan)[0] == (paged_tables(), 0int, 5int));
            }
            assert(was.tables_at(b, at@));
            lemma_paged_lend_ok(was, b, at@, *owner);
            owner.lend(ticket, self.leases.borrow_mut(), keys, written);
            lent = self.leases@@;
            mid = *self;
            lemma_paged_words(was, b, at@);
            lemma_paged_entry(was, b, at@, owner.log().last());
            lemma_paged_exit(was, b, at@, owner.log().last());
            lemma_paged_named(at@, owner.log().last());
            assert(lent_as(was, *self, b, at@));
            lemma_paged_after(was, *self, b, at@);
            assert forall|k: LeaseKey| #[trigger]
                lent.contains_key(k) && !(k is Free) implies lent[k].written_at() < launch + 1 && (
            k is Writing ==> lent[k].lent_at() < launch + 1) by {
                if k is Writing && keys.contains(k) {
                    assert(k == LeaseKey::Writing(k->Writing_0));
                }
            }
        }
        proof {
            assert forall|r: int| 0 <= r < b.len() implies (#[trigger] b[r]).slot < mid.lens@.len()
                && mid.len_of(b[r].slot as int) + b[r].new <= 12 by {
                assert(was.binds(b[r], r, at@.names));
                assert(was.lists@[b[r].slot as int].len() <= 3);
            }
        }
        self.grow_lens(batch.as_slice());
        proof {
            assert(self.shape());
            assert forall|q: int, j: int|
                0 <= q < self.lists@.len() && 0 <= j
                    < self.lists@[q].len() implies #[trigger] self.page_right(q, j) by {
                assert(mid.page_right(q, j));
            }
            assert forall|r: int, i: int|
                0 <= r < b.len() && 0 <= i < was.len_of(b[r].slot as int)
                    + b[r].new implies #[trigger] self.holds_at(
                b[r].slot as int,
                i,
                at@.names[key(r, i)],
            ) by {
                assert(mid.holds_at(b[r].slot as int, i, at@.names[key(r, i)]));
            }
        }
    }
}

/// **Every page that the paged kernels may read is lent**: the pages of its lists, by the entry
/// and exit facts.
proof fn lemma_paged_named(at: StoreRecord, rec: LaunchRecord<CellSteps>)
    requires
        at.store == paged_plan_store(),
        entry_fact_lent(at, rec) && exit_fact_written(at, rec),
    ensures
        units_named_lent(at, rec),
{
    assert((at.store.kind.named)(at.plan) == listed_units(
        at.store.kind.cells.rows_per_page,
        at.store.kind.reads,
        (at.store.kind.stores)(at.plan),
    ));
    lemma_listed_units_lent(at, rec);
}

/// **What the plan reads off the tables is the store's own state**: each batched request's
/// length, its added positions, and the cell of each of its positions.
proof fn lemma_paged_words(s: PagedCacheStore, batch: Seq<Grow>, at: StoreRecord)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
    ensures
        forall|r: int|
            0 <= r < batch.len() ==> p_len(at.tables, at.args, r) == s.len_of(
                #[trigger] batch[r].slot as int,
            ) && p_new(at.tables, at.args, r) == batch[r].new,
        forall|r: int, i: int|
            0 <= r < batch.len() && 0 <= i < 4 * s.lists@[batch[r].slot as int].len()
                ==> #[trigger] p_cell(at.tables, at.args, r, i) == 4 * s.page_num(
                batch[r].slot as int,
                i / 4,
            ) + i % 4,
{
    reveal(tables_in);
    reveal(word);
    let (m, args) = (at.tables, at.args);
    assert forall|r: int, k: int| 0 <= r < batch.len() && 0 <= k < 5 implies word(
        m,
        args,
        paged_tables(),
        5 * r + k,
    ) == #[trigger] s.words(batch[r])[k] by {
        assert(tables_in(m, args, paged_tables(), 0 + r * 5, s.words(batch[r])));
        assert(4 * ((0 + r * 5) + k) == 4 * (5 * r + k));
    }
    assert forall|r: int| 0 <= r < batch.len() implies p_len(at.tables, at.args, r) == s.len_of(
        #[trigger] batch[r].slot as int,
    ) && p_new(at.tables, at.args, r) == batch[r].new by {
        assert(s.words(batch[r])[0] == s.len_of(batch[r].slot as int));
        assert(s.words(batch[r])[1] == batch[r].new);
    }
    assert forall|r: int, i: int|
        0 <= r < batch.len() && 0 <= i < 4
            * s.lists@[batch[r].slot as int].len() implies #[trigger] p_cell(
        at.tables,
        at.args,
        r,
        i,
    ) == 4 * s.page_num(batch[r].slot as int, i / 4) + i % 4 by {
        assert(s.binds(batch[r], r, at.names));
        let q = batch[r].slot as int;
        assert(s.keys@[q].len() == s.lists@[q].len() && s.lists@[q].len() <= 3);
        assert(s.words(batch[r])[2 + i / 4] == s.word_of(q, i / 4));
    }
}

/// What the plan reads off the table of batched request `r`, at position `i`.
proof fn lemma_paged_word_at(s: PagedCacheStore, batch: Seq<Grow>, at: StoreRecord, r: int, i: int)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
        0 <= r < batch.len() && 0 <= i < 4 * s.lists@[batch[r].slot as int].len(),
    ensures
        p_len(at.tables, at.args, r) == s.len_of(batch[r].slot as int),
        p_new(at.tables, at.args, r) == batch[r].new,
        p_cell(at.tables, at.args, r, i) == 4 * s.page_num(batch[r].slot as int, i / 4) + i % 4,
{
    reveal(tables_in);
    reveal(word);
    let (m, args) = (at.tables, at.args);
    let q = batch[r].slot as int;
    let w = s.words(batch[r]);
    assert(s.binds(batch[r], r, at.names));
    assert(s.keys@[q].len() == s.lists@[q].len() && s.lists@[q].len() <= 3);
    assert(tables_in(m, args, paged_tables(), 0 + r * 5, w));
    assert forall|k: int| 0 <= k < 5 implies word(m, args, paged_tables(), 5 * r + k)
        == #[trigger] w[k] by {
        assert(4 * ((0 + r * 5) + k) == 4 * (5 * r + k));
    }
    assert(w[0] == s.len_of(q) && w[1] == batch[r].new);
    assert(w[2 + i / 4] == s.word_of(q, i / 4));
    assert(word(m, args, paged_tables(), 5 * r + (2 + i / 4)) == w[2 + i / 4]);
    assert(5 * r + 2 + i / 4 == 5 * r + (2 + i / 4));
}

/// Before the lend: the leases lent are the store's, not `Free`, written and lent before the
/// launch, and every region written is a page whose `Writing` lease is lent.
proof fn lemma_paged_lend_ok(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    owner: StepOwnership,
)
    requires
        s.right() && s.leases@.owner() == owner.id() && s.binds_all(batch, at) && s.written_before(
            owner.launched(),
        ),
    ensures
        s.batch_keys(batch) <= s.leases@@.dom(),
        forall|k: LeaseKey| #[trigger]
            s.batch_keys(batch).contains(k) ==> !(k is Free) && s.leases@@[k].written_at()
                < owner.launched() && s.leases@@[k].region().on_device(),
        forall|g: SlotRegion| #[trigger]
            s.batch_written(batch, at).contains_key(g) ==> s.batch_keys(batch).contains(
                LeaseKey::Writing(g),
            ) && s.leases@@[LeaseKey::Writing(g)].lent_at() < owner.launched(),
{
    lemma_batch_keys(s, batch, at);
    lemma_batch_written(s, batch, at);
    assert forall|k: LeaseKey| #[trigger]
        s.batch_keys(batch).contains(k) implies s.leases@@.contains_key(k) && !(k is Free)
        && s.leases@@[k].written_at() < owner.launched() && s.leases@@[k].region().on_device() by {
        let (r, j) = lent_witness(s, batch, k);
        assert(s.binds(batch[r], r, at.names));
        assert(s.page_right(batch[r].slot as int, j));
        SlotRegion::lemma_on_device(paged_store(), s.page_num(batch[r].slot as int, j));
    }
    assert forall|g: SlotRegion| #[trigger]
        s.batch_written(batch, at).contains_key(g) implies s.batch_keys(batch).contains(
        LeaseKey::Writing(g),
    ) && s.leases@@[LeaseKey::Writing(g)].lent_at() < owner.launched() by {
        let (r, j) = written_witness(s, batch, at, g);
        let q = batch[r].slot as int;
        assert(s.binds(batch[r], r, at.names));
        assert(s.page_right(q, j));
        assert(s.keys@[q][j] == LeaseKey::Writing(g));
        assert(s.keys@[q].len() == s.lists@[q].len());
    }
}

/// The lease of page `j` of request `r < x` is among the leases the first `x` requests lend.
proof fn lemma_keys_has(s: PagedCacheStore, batch: Seq<Grow>, x: int, r: int, j: int)
    requires
        0 <= r < x <= batch.len() && 0 <= j < s.keys@[batch[r].slot as int].len(),
    ensures
        s.batch_keys(batch.take(x)).contains(s.keys@[batch[r].slot as int][j]),
    decreases x,
{
    let t = batch.take(x);
    assert(t.drop_last() =~= batch.take(x - 1));
    assert(t.last() == batch[x - 1]);
    if r < x - 1 {
        lemma_keys_has(s, batch, x - 1, r, j);
    } else {
        s.keys@[batch[r].slot as int].to_set_ensures();
    }
}

/// A lease the first `x` requests lend is the lease of a page of one of them.
proof fn keys_witness(s: PagedCacheStore, batch: Seq<Grow>, x: int, k: LeaseKey) -> (rj: (int, int))
    requires
        0 <= x <= batch.len() && s.batch_keys(batch.take(x)).contains(k),
    ensures
        0 <= rj.0 < x && 0 <= rj.1 < s.keys@[batch[rj.0].slot as int].len() && k
            == s.keys@[batch[rj.0].slot as int][rj.1],
    decreases x,
{
    let t = batch.take(x);
    assert(t.drop_last() =~= batch.take(x - 1));
    assert(t.last() == batch[x - 1]);
    let q = batch[x - 1].slot as int;
    s.keys@[q].to_set_ensures();
    if s.keys@[q].contains(k) {
        let j = choose|j: int| 0 <= j < s.keys@[q].len() && s.keys@[q][j] == k;
        (x - 1, j)
    } else {
        keys_witness(s, batch, x - 1, k)
    }
}

/// The leases of the batch, by request and page.
proof fn lemma_batch_keys(s: PagedCacheStore, batch: Seq<Grow>, at: StoreRecord)
    ensures
        forall|r: int, j: int|
            0 <= r < batch.len() && 0 <= j < s.keys@[batch[r].slot as int].len() ==> s.batch_keys(
                batch,
            ).contains(#[trigger] s.keys@[batch[r].slot as int][j]),
{
    assert(batch.take(batch.len() as int) =~= batch);
    assert forall|r: int, j: int|
        0 <= r < batch.len() && 0 <= j < s.keys@[batch[r].slot as int].len() implies s.batch_keys(
        batch,
    ).contains(#[trigger] s.keys@[batch[r].slot as int][j]) by {
        lemma_keys_has(s, batch, batch.len() as int, r, j);
    }
}

/// A lease the batch lends is the lease of a page of a batched request.
proof fn lent_witness(s: PagedCacheStore, batch: Seq<Grow>, k: LeaseKey) -> (rj: (int, int))
    requires
        s.batch_keys(batch).contains(k),
    ensures
        0 <= rj.0 < batch.len() && 0 <= rj.1 < s.keys@[batch[rj.0].slot as int].len() && k
            == s.keys@[batch[rj.0].slot as int][rj.1],
{
    assert(batch.take(batch.len() as int) =~= batch);
    keys_witness(s, batch, batch.len() as int, k)
}

/// Two pages that get a position of the launch are one only if they are one page of one request.
proof fn lemma_touched_apart(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    r: int,
    j: int,
    r2: int,
    j2: int,
)
    requires
        s.right() && s.binds_all(batch, at),
        0 <= r < batch.len() && 0 <= j < s.lists@[batch[r].slot as int].len() && s.touched(
            batch[r],
            j,
        ),
        0 <= r2 < batch.len() && 0 <= j2 < s.lists@[batch[r2].slot as int].len() && s.touched(
            batch[r2],
            j2,
        ),
        s.page(batch[r].slot as int, j) == s.page(batch[r2].slot as int, j2),
    ensures
        r == r2 && j == j2,
{
    let (q, q2) = (batch[r].slot as int, batch[r2].slot as int);
    assert(s.binds(batch[r], r, at.names));
    assert(s.binds(batch[r2], r2, at.names));
    assert(s.page_right(q, j));
    assert(s.page_right(q2, j2));
    assert(s.keys@[q][j] == s.keys@[q2][j2]);
    assert(s.keys@[q].len() == s.lists@[q].len());
    assert(s.keys@[q2].len() == s.lists@[q2].len());
    assert(q == q2 && j == j2);
    if r != r2 {
        assert(batch[r].slot != batch[r2].slot);
    }
}

/// A page of request `r` that gets a position is in what the request writes, after the record.
proof fn lemma_pages_has(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    r: int,
    c: int,
    j: int,
)
    requires
        s.right() && s.binds_all(batch, at) && 0 <= r < batch.len(),
        0 <= j < c <= list_pages() && j < s.lists@[batch[r].slot as int].len() && s.touched(
            batch[r],
            j,
        ),
    ensures
        s.pages_written(batch[r], at, c).contains_key(s.page(batch[r].slot as int, j)),
        s.pages_written(batch[r], at, c)[s.page(batch[r].slot as int, j)] == unit_after(
            at,
            s.page_num(batch[r].slot as int, j),
            s.lease(batch[r].slot as int, j).value(),
        ),
    decreases c,
{
    let q = batch[r].slot as int;
    if c - 1 != j {
        lemma_pages_has(s, batch, at, r, c - 1, j);
        if c - 1 < s.lists@[q].len() && s.touched(batch[r], c - 1) && s.page(q, c - 1) == s.page(
            q,
            j,
        ) {
            lemma_touched_apart(s, batch, at, r, c - 1, r, j);
        }
    }
}

/// A page in what request `r` writes is one of its pages that gets a position.
proof fn pages_witness(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    r: int,
    c: int,
    g: SlotRegion,
) -> (j: int)
    requires
        0 <= r < batch.len() && 0 <= c && s.pages_written(batch[r], at, c).contains_key(g),
    ensures
        0 <= j < c && j < s.lists@[batch[r].slot as int].len() && s.touched(batch[r], j) && g
            == s.page(batch[r].slot as int, j),
    decreases c,
{
    let q = batch[r].slot as int;
    if c - 1 < s.lists@[q].len() && s.touched(batch[r], c - 1) && g == s.page(q, c - 1) {
        c - 1
    } else {
        pages_witness(s, batch, at, r, c - 1, g)
    }
}

/// A page of request `r < x` that gets a position is in what the first `x` requests write.
proof fn lemma_batch_has(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    x: int,
    r: int,
    j: int,
)
    requires
        s.right() && s.binds_all(batch, at) && 0 <= r < x <= batch.len(),
        0 <= j < s.lists@[batch[r].slot as int].len() && s.touched(batch[r], j),
    ensures
        s.batch_written(batch.take(x), at).contains_key(s.page(batch[r].slot as int, j)),
        s.batch_written(batch.take(x), at)[s.page(batch[r].slot as int, j)] == unit_after(
            at,
            s.page_num(batch[r].slot as int, j),
            s.lease(batch[r].slot as int, j).value(),
        ),
    decreases x,
{
    let t = batch.take(x);
    assert(t.drop_last() =~= batch.take(x - 1));
    assert(t.last() == batch[x - 1]);
    let q = batch[r].slot as int;
    assert(s.binds(batch[r], r, at.names));
    assert(s.keys@[q].len() == s.lists@[q].len());
    let g = s.page(q, j);
    let last = s.pages_written(batch[x - 1], at, list_pages());
    if r == x - 1 {
        lemma_pages_has(s, batch, at, r, list_pages(), j);
    } else {
        lemma_batch_has(s, batch, at, x - 1, r, j);
        if last.contains_key(g) {
            let j2 = pages_witness(s, batch, at, x - 1, list_pages(), g);
            lemma_touched_apart(s, batch, at, r, j, x - 1, j2);
        }
    }
}

/// A region in what the first `x` requests write is a page of one of them that gets a position.
proof fn batch_witness(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    x: int,
    g: SlotRegion,
) -> (rj: (int, int))
    requires
        0 <= x <= batch.len() && s.batch_written(batch.take(x), at).contains_key(g),
    ensures
        0 <= rj.0 < x && 0 <= rj.1 < s.lists@[batch[rj.0].slot as int].len() && s.touched(
            batch[rj.0],
            rj.1,
        ) && g == s.page(batch[rj.0].slot as int, rj.1),
    decreases x,
{
    let t = batch.take(x);
    assert(t.drop_last() =~= batch.take(x - 1));
    assert(t.last() == batch[x - 1]);
    let last = s.pages_written(batch[x - 1], at, list_pages());
    if last.contains_key(g) {
        (x - 1, pages_witness(s, batch, at, x - 1, list_pages(), g))
    } else {
        batch_witness(s, batch, at, x - 1, g)
    }
}

/// A region the batch writes is a page of a batched request that gets a position.
proof fn written_witness(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    g: SlotRegion,
) -> (rj: (int, int))
    requires
        s.batch_written(batch, at).contains_key(g),
    ensures
        0 <= rj.0 < batch.len() && 0 <= rj.1 < s.lists@[batch[rj.0].slot as int].len() && s.touched(
            batch[rj.0],
            rj.1,
        ) && g == s.page(batch[rj.0].slot as int, rj.1),
{
    assert(batch.take(batch.len() as int) =~= batch);
    batch_witness(s, batch, at, batch.len() as int, g)
}

/// What the batch writes, by request and page.
proof fn lemma_batch_written(s: PagedCacheStore, batch: Seq<Grow>, at: StoreRecord)
    requires
        s.right() && s.binds_all(batch, at),
    ensures
        forall|r: int, j: int|
            0 <= r < batch.len() && 0 <= j < s.lists@[batch[r].slot as int].len() && s.touched(
                batch[r],
                j,
            ) ==> s.batch_written(batch, at).contains_key(
                #[trigger] s.page(batch[r].slot as int, j),
            ) && s.batch_written(batch, at)[s.page(batch[r].slot as int, j)] == unit_after(
                at,
                s.page_num(batch[r].slot as int, j),
                s.lease(batch[r].slot as int, j).value(),
            ),
{
    assert(batch.take(batch.len() as int) =~= batch);
    assert forall|r: int, j: int|
        0 <= r < batch.len() && 0 <= j < s.lists@[batch[r].slot as int].len() && s.touched(
            batch[r],
            j,
        ) implies s.batch_written(batch, at).contains_key(
        #[trigger] s.page(batch[r].slot as int, j),
    ) && s.batch_written(batch, at)[s.page(batch[r].slot as int, j)] == unit_after(
        at,
        s.page_num(batch[r].slot as int, j),
        s.lease(batch[r].slot as int, j).value(),
    ) by {
        lemma_batch_has(s, batch, at, batch.len() as int, r, j);
    }
}

/// A cell number of a position the launch adds belongs to that one position of that one request:
/// no other position of the batch, added or held, lies in that cell.
proof fn lemma_new_cell_apart(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    r: int,
    i: int,
    r2: int,
    i2: int,
)
    requires
        s.right() && s.binds_all(batch, at),
        s.tables_at(batch, at),
        0 <= r < batch.len() && s.len_of(batch[r].slot as int) <= i < s.len_of(batch[r].slot as int)
            + batch[r].new,
        0 <= r2 < batch.len() && 0 <= i2 < s.len_of(batch[r2].slot as int) + batch[r2].new,
        p_cell(at.tables, at.args, r, i) == p_cell(at.tables, at.args, r2, i2),
    ensures
        r == r2 && i == i2,
{
    lemma_paged_words(s, batch, at);
    let (q, q2) = (batch[r].slot as int, batch[r2].slot as int);
    let (j, j2) = (i / 4, i2 / 4);
    assert(s.binds(batch[r], r, at.names));
    assert(s.binds(batch[r2], r2, at.names));
    assert(s.touched(batch[r], j));
    assert(s.page_num(q, j) == s.page_num(q2, j2) && i % 4 == i2 % 4);
    assert(s.page_right(q, j));
    assert(s.page_right(q2, j2));
    assert(s.keys@[q].len() == s.lists@[q].len());
    assert(s.keys@[q2].len() == s.lists@[q2].len());
    assert(s.keys@[q][j] == LeaseKey::Writing(s.page(q, j)));
    if s.keys@[q2][j2] is Writing {
        assert(s.keys@[q2][j2] == s.keys@[q][j]);
        assert(q == q2 && j == j2);
        if r != r2 {
            assert(batch[r].slot != batch[r2].slot);
        }
    } else {
        assert(s.keys@[q2][j2] is ReadShare);
        assert(s.leases@@.contains_key(s.keys@[q][j]));
    }
}

/// **The record holds, as lent, what the paged plan's entry fact speaks of.**
proof fn lemma_paged_entry(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    rec: LaunchRecord<CellSteps>,
)
    requires
        s.right() && s.binds_all(batch, at),
        s.tables_at(batch, at),
        rec.lent == s.leases@@.restrict(s.batch_keys(batch)),
    ensures
        entry_fact_lent(at, rec),
{
    reveal(entry_fact_lent);
    reveal(lent_holds);
    reveal(in_store);
    lemma_paged_words(s, batch, at);
    lemma_batch_keys(s, batch, at);
    let (w, m, args) = (at.store, at.tables, at.args);
    let l = (w.kind.reads)(m, args);
    assert(l == paged_reads(m, args));
    assert forall|q: (int, ItemKey)| #[trigger] l.contains(q) implies is_number(w, q.0)
        && at.names.contains_key(q.1) && lent_holds(w, rec.lent, q.0, at.names[q.1]) by {
        let (r, i) = (q.1.group, q.1.index);
        let a = batch[r];
        let qs = a.slot as int;
        assert(q.1 == key(r, i));
        assert(s.binds(a, r, at.names));
        assert(s.holds_at(qs, i, at.names[key(r, i)]));
        assert(p_cell(m, args, r, i) == 4 * s.page_num(qs, i / 4) + i % 4);
        assert(s.page_right(qs, i / 4));
        let t = s.keys@[qs][i / 4];
        assert(s.keys@[qs].len() == s.lists@[qs].len());
        assert(s.batch_keys(batch).contains(t));
        assert(rec.lent.contains_key(t) && rec.lent[t] == s.lease(qs, i / 4));
        assert(w.kind.cells.rows_per_page == 4);
        assert(q.0 / 4 == s.page_num(qs, i / 4) && q.0 % 4 == i % 4);
        assert(rec.lent[t].region() == unit_region(w, q.0));
    }
}

/// Each pair the paged exit fact names is a position the launch adds, of a cell of the store, under
/// a key with a name, in a cell that the events store into.
proof fn lemma_exit_pairs(s: PagedCacheStore, batch: Seq<Grow>, at: StoreRecord)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
    ensures
        forall|q: (int, ItemKey)| #[trigger]
            paged_leaves(at.tables, at.args).contains(q) ==> is_number(at.store, q.0)
                && at.names.contains_key(q.1) && events_store(at, q.0),
{
    lemma_paged_words(s, batch, at);
    let (m, args) = (at.tables, at.args);
    assert((at.store.kind.stores)(at.plan)(m, args) == paged_stores(m, args));
    assert forall|q: (int, ItemKey)| #[trigger] paged_leaves(m, args).contains(q) implies is_number(
        at.store,
        q.0,
    ) && at.names.contains_key(q.1) && events_store(at, q.0) by {
        let (r, i) = (q.1.group, q.1.index);
        assert(q.1 == key(r, i));
        assert(s.binds(batch[r], r, at.names));
        let qs = batch[r].slot as int;
        assert(s.page_right(qs, i / 4));
        assert(s.keys@[qs].len() == s.lists@[qs].len());
        assert(p_cell(m, args, r, i) == 4 * s.page_num(qs, i / 4) + i % 4);
        lemma_paged_stores_has(m, args, r, i);
    }
}

/// Two pairs of the paged exit fact in one cell name one step.
proof fn lemma_exit_one_step(s: PagedCacheStore, batch: Seq<Grow>, at: StoreRecord)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
    ensures
        forall|q: (int, ItemKey), z: (int, ItemKey)|
            #![trigger paged_leaves(at.tables, at.args).contains(q), paged_leaves(at.tables, at.args).contains(z)]
            paged_leaves(at.tables, at.args).contains(q) && paged_leaves(
                at.tables,
                at.args,
            ).contains(z) && q.0 == z.0 ==> at.names[q.1] == at.names[z.1],
{
    let (m, args) = (at.tables, at.args);
    assert forall|q: (int, ItemKey), z: (int, ItemKey)|
        #![trigger paged_leaves(m, args).contains(q), paged_leaves(m, args).contains(z)]
        paged_leaves(m, args).contains(q) && paged_leaves(m, args).contains(z) && q.0
            == z.0 implies at.names[q.1] == at.names[z.1] by {
        lemma_paged_words(s, batch, at);
        let (r2, i2) = (z.1.group, z.1.index);
        assert(p_len(m, args, r2) == s.len_of(batch[r2].slot as int) && p_new(m, args, r2)
            == batch[r2].new);
        assert(p_len(m, args, q.1.group) == s.len_of(batch[q.1.group].slot as int) && p_new(
            m,
            args,
            q.1.group,
        ) == batch[q.1.group].new);
        lemma_new_cell_apart(s, batch, at, q.1.group, q.1.index, r2, i2);
        assert(q.1 == key(q.1.group, q.1.index) && z.1 == key(z.1.group, z.1.index));
    }
}

/// The record writes only units with a cell that the paged events store into.
proof fn lemma_exit_written(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    rec: LaunchRecord<CellSteps>,
)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
        rec.written == s.batch_written(batch, at),
    ensures
        forall|g: SlotRegion| #[trigger]
            rec.written.contains_key(g) ==> exists|v: int| #[trigger]
                events_store(at, v) && g == unit_region(at.store, v),
{
    assert forall|g: SlotRegion| #[trigger] rec.written.contains_key(g) implies exists|v: int|
     #[trigger]
        events_store(at, v) && g == unit_region(at.store, v) by {
        let (r, j) = written_witness(s, batch, at, g);
        let v = written_cell(s, batch, at, r, j);
    }
}

/// A page that batched request `r` adds a position to holds a cell that the paged events store
/// into.
proof fn written_cell(s: PagedCacheStore, batch: Seq<Grow>, at: StoreRecord, r: int, j: int) -> (v:
    int)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
        0 <= r < batch.len() && 0 <= j < s.lists@[batch[r].slot as int].len() && s.touched(
            batch[r],
            j,
        ),
    ensures
        events_store(at, v) && s.page(batch[r].slot as int, j) == unit_region(at.store, v),
{
    let (m, args) = (at.tables, at.args);
    assert((at.store.kind.stores)(at.plan)(m, args) == paged_stores(m, args));
    let qs = batch[r].slot as int;
    let n = s.len_of(qs);
    let i = if n > 4 * j {
        n
    } else {
        4 * j
    };
    assert(i / 4 == j);
    assert(s.binds(batch[r], r, at.names));
    lemma_paged_word_at(s, batch, at, r, i);
    let v = p_cell(m, args, r, i);
    let pn = s.page_num(qs, j);
    assert(v == pn * 4 + i % 4);
    lemma_paged_stores_has(m, args, r, i);
    assert(s.page_right(qs, j));
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(v, 4, pn, i % 4);
    assert(at.store == paged_plan_store() && 0 <= v < 4 * 4);
    assert(events_store(at, v));
    v
}

/// Each unit with a cell that the paged events store into is written, from its lent `Writing`
/// lease, as `unit_left` says.
proof fn lemma_exit_units(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    rec: LaunchRecord<CellSteps>,
)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
        rec.lent == s.leases@@.restrict(s.batch_keys(batch)),
        rec.written == s.batch_written(batch, at),
    ensures
        forall|v: int| #[trigger]
            events_store(at, v) ==> {
                let g = unit_region(at.store, v);
                &&& rec.written.contains_key(g)
                &&& rec.lent.contains_key(LeaseKey::Writing(g)) && rec.lent[LeaseKey::Writing(
                    g,
                )].region() == g
                &&& unit_left(
                    at,
                    v / at.store.kind.cells.rows_per_page,
                    rec.lent[LeaseKey::Writing(g)].value(),
                    rec.written[g],
                )
            },
{
    lemma_paged_words(s, batch, at);
    lemma_batch_keys(s, batch, at);
    lemma_batch_written(s, batch, at);
    let (m, args) = (at.tables, at.args);
    assert((at.store.kind.stores)(at.plan)(m, args) == paged_stores(m, args));
    assert forall|v: int| #[trigger] events_store(at, v) implies ({
        let g = unit_region(at.store, v);
        &&& rec.written.contains_key(g)
        &&& rec.lent.contains_key(LeaseKey::Writing(g)) && rec.lent[LeaseKey::Writing(g)].region()
            == g
        &&& unit_left(
            at,
            v / at.store.kind.cells.rows_per_page,
            rec.lent[LeaseKey::Writing(g)].value(),
            rec.written[g],
        )
    }) by {
        let (r, i) = paged_store_witness(m, args, v);
        let qs = batch[r].slot as int;
        let j = i / 4;
        assert(s.binds(batch[r], r, at.names));
        assert(s.touched(batch[r], j));
        assert(v == 4 * s.page_num(qs, j) + i % 4);
        let g = unit_region(at.store, v);
        assert(g == s.page(qs, j));
        assert(s.page_right(qs, j));
        assert(s.keys@[qs].len() == s.lists@[qs].len());
        assert(s.keys@[qs][j] == LeaseKey::Writing(g));
        assert(rec.lent[LeaseKey::Writing(g)] == s.lease(qs, j));
        lemma_unit_after(at, s.page_num(qs, j), s.lease(qs, j).value());
        assert(v / 4 == s.page_num(qs, j));
    }
}

/// **The record writes what the paged plan's events and exit fact say.**
proof fn lemma_paged_exit(
    s: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    rec: LaunchRecord<CellSteps>,
)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
        rec.lent == s.leases@@.restrict(s.batch_keys(batch)),
        rec.written == s.batch_written(batch, at),
    ensures
        exit_fact_written(at, rec),
{
    reveal(exit_fact_written);
    reveal(lent_holds);
    reveal(in_store);
    lemma_exit_pairs(s, batch, at);
    lemma_exit_one_step(s, batch, at);
    lemma_exit_written(s, batch, at, rec);
    lemma_exit_units(s, batch, at, rec);
    assert((at.store.kind.leaves)(at.plan)(at.tables, at.args) == paged_leaves(at.tables, at.args));
}

/// The facts about the leases after the lend, as `lend` gives them.
pub open spec fn lent_as(
    was: PagedCacheStore,
    now: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
) -> bool {
    let (keys, written) = (was.batch_keys(batch), was.batch_written(batch, at));
    &&& now.lists@ == was.lists@ && now.keys@ == was.keys@ && now.lens@ == was.lens@
    &&& now.leases@.owner() == was.leases@.owner() && now.leases@@.dom() == was.leases@@.dom()
    &&& forall|g: SlotRegion| #[trigger]
        keys.contains(LeaseKey::Writing(g)) ==> {
            let (a, b) = (was.leases@@[LeaseKey::Writing(g)], now.leases@@[LeaseKey::Writing(g)]);
            &&& b.region() == a.region()
            &&& written.contains_key(g) ==> b.value() == written[g]
            &&& !written.contains_key(g) ==> b.value() == a.value()
        }
    &&& forall|k: LeaseKey| #[trigger]
        now.leases@@.contains_key(k) && !(k is Writing && keys.contains(k)) ==> now.leases@@[k]
            == was.leases@@[k]
}

/// After the lend, every listed page is right.
proof fn lemma_after_pages(
    was: PagedCacheStore,
    now: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
)
    requires
        was.right() && was.binds_all(batch, at) && lent_as(was, now, batch, at),
    ensures
        forall|q: int, j: int|
            0 <= q < now.lists@.len() && 0 <= j < now.lists@[q].len() ==> #[trigger] now.page_right(
                q,
                j,
            ),
{
    let keys = was.batch_keys(batch);
    assert forall|q: int, j: int|
        0 <= q < now.lists@.len() && 0 <= j < now.lists@[q].len() implies #[trigger] now.page_right(
        q,
        j,
    ) by {
        assert(was.page_right(q, j));
        let k = was.keys@[q][j];
        if k is Writing && keys.contains(k) {
            assert(k == LeaseKey::Writing(k->Writing_0));
        }
    }
}

/// After the lend, position `i` of batched request `r` holds the step its key names.
proof fn lemma_after_holds_one(
    was: PagedCacheStore,
    now: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    r: int,
    i: int,
)
    requires
        was.right() && was.binds_all(batch, at) && was.tables_at(batch, at),
        lent_as(was, now, batch, at),
        0 <= r < batch.len() && 0 <= i < was.len_of(batch[r].slot as int) + batch[r].new,
    ensures
        now.holds_at(batch[r].slot as int, i, at.names[key(r, i)]),
{
    let (keys, written) = (was.batch_keys(batch), was.batch_written(batch, at));
    lemma_paged_words(was, batch, at);
    lemma_batch_keys(was, batch, at);
    lemma_batch_written(was, batch, at);
    let (w, m, args) = (at.store, at.tables, at.args);
    assert((w.kind.stores)(at.plan)(m, args) == paged_stores(m, args));
    assert((w.kind.leaves)(at.plan)(m, args) == paged_leaves(m, args));
    let qs = batch[r].slot as int;
    let (n, j) = (was.len_of(qs), i / 4);
    assert(was.binds(batch[r], r, at.names));
    assert(was.page_right(qs, j));
    assert(was.keys@[qs].len() == was.lists@[qs].len());
    let k = was.keys@[qs][j];
    assert(keys.contains(k));
    if was.touched(batch[r], j) {
        let g = was.page(qs, j);
        assert(k == LeaseKey::Writing(g));
        let held = was.lease(qs, j).value();
        let u = was.page_num(qs, j);
        assert(at.store.kind.cells.rows_per_page == 4);
        lemma_fill_at(at, u, held, 4, i % 4);
        assert(i / 4 == j && 4 * u + i % 4 == 4 * u + i % 4);
        let v = 4 * u + i % 4;
        assert(p_cell(m, args, r, i) == v);
        assert(now.lease(qs, j).value() == unit_after(at, u, held));
        if i < n {
            assert(was.holds_at(qs, i, at.names[key(r, i)]));
            if events_store(at, v) {
                let (r2, i2) = paged_store_witness(m, args, v);
                assert(p_len(m, args, r2) == was.len_of(batch[r2].slot as int) && p_new(m, args, r2)
                    == batch[r2].new);
                lemma_new_cell_apart(was, batch, at, r2, i2, r, i);
            }
        } else {
            lemma_paged_stores_has(m, args, r, i);
            assert(paged_leaves(m, args).contains((v, key(r, i))));
            assert(exit_speaks_of(at, v));
            assert forall|z: (int, ItemKey)| #[trigger]
                (w.kind.leaves)(at.plan)(m, args).contains(z) && z.0 == v implies at.names[z.1]
                == at.names[key(r, i)] by {
                assert(p_len(m, args, z.1.group) == was.len_of(batch[z.1.group].slot as int)
                    && p_new(m, args, z.1.group) == batch[z.1.group].new);
                lemma_new_cell_apart(was, batch, at, r, i, z.1.group, z.1.index);
                assert(z.1 == key(r, i));
            }
            lemma_exit_step(at, v, at.names[key(r, i)]);
        }
    } else {
        if k is Writing {
            let g = was.page(qs, j);
            if written.contains_key(g) {
                let (r2, j2) = written_witness(was, batch, at, g);
                let q2 = batch[r2].slot as int;
                assert(was.binds(batch[r2], r2, at.names));
                assert(was.page_right(q2, j2));
                assert(was.keys@[q2].len() == was.lists@[q2].len());
                assert(was.keys@[q2][j2] == k);
                if r2 != r {
                    assert(batch[r2].slot != batch[r].slot);
                }
            }
            assert(k == LeaseKey::Writing(g));
        }
        assert(i < n);
        assert(was.holds_at(qs, i, at.names[key(r, i)]));
    }
}

/// **After the lend**: the listed pages are right, each batched request slot holds its positions
/// and the added ones, and the shares and free leases are as they were.
proof fn lemma_paged_after(
    was: PagedCacheStore,
    now: PagedCacheStore,
    batch: Seq<Grow>,
    at: StoreRecord,
)
    requires
        was.right() && was.binds_all(batch, at) && was.tables_at(batch, at),
        lent_as(was, now, batch, at),
    ensures
        forall|q: int, j: int|
            0 <= q < now.lists@.len() && 0 <= j < now.lists@[q].len() ==> #[trigger] now.page_right(
                q,
                j,
            ),
        forall|r: int, i: int|
            0 <= r < batch.len() && 0 <= i < was.len_of(batch[r].slot as int) + batch[r].new
                ==> #[trigger] now.holds_at(batch[r].slot as int, i, at.names[key(r, i)]),
        forall|k: LeaseKey| #[trigger]
            now.leases@@.contains_key(k) && !(k is Writing) ==> now.leases@@[k] == was.leases@@[k],
{
    lemma_after_pages(was, now, batch, at);
    assert forall|r: int, i: int|
        0 <= r < batch.len() && 0 <= i < was.len_of(batch[r].slot as int)
            + batch[r].new implies #[trigger] now.holds_at(
        batch[r].slot as int,
        i,
        at.names[key(r, i)],
    ) by {
        lemma_after_holds_one(was, now, batch, at, r, i);
    }
}

} // verus!
