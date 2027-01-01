//! **One recurrent state per request slot** (`RecurrentStore`), changed in place by each launch:
//! the `Writing` lease of its unit, whose one cell holds the last step, and its length. A launch
//! lends the state of every batched request slot once, and the record writes what the plan's exit
//! fact says (`batch::unit_after`).
#[cfg(verus_keep_ghost)]
use crate::batch::{
    lemma_slot_apart, exit_speaks_of, exit_step, lemma_exit_step, lemma_fill, lemma_unit_after,
    slots_apart, unit_after,
};
use crate::batch::Grow;
#[cfg(verus_keep_ghost)]
use crate::paged::leases_written_before;
#[cfg(verus_keep_ghost)]
use crate::plan::{
    key, lemma_recurrent_stores_has, r_len, recurrent_store_witness, r_new, r_unit,
    recurrent_batch, recurrent_leaves, recurrent_named, recurrent_named_witness,
    recurrent_plan_store, recurrent_reads, recurrent_store, recurrent_stores, recurrent_tables,
    recurrent_units, word,
};
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::{in_store, is_number};
use coral_runtime_plugin::plugin::step_state::{
    CellSteps, StepOwnership, StepStateBinding, StoreRecord,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_state::{
    entry_fact_lent, events_store, stays_for, exit_fact_written, lent_holds, tables_in, unit_left,
    unit_region, units_named_lent,
};
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::ownership::{lemma_lends_region, lends_region};
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::{LaunchRecord, LeaseKey, SlotRegion, SlotLease};
use coral_slot_ownership::{LaunchTicket, SlotLeases};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{BufferId, ItemKey, Names};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// One recurrent state per request slot: the unit of each, and how many positions each holds.
pub struct RecurrentStore {
    /// The unit of each request slot's state.
    pub units: Vec<u32>,
    /// How many positions each request slot holds.
    pub lens: Vec<u32>,
    /// The leases.
    pub leases: Tracked<SlotLeases<CellSteps>>,
}

impl RecurrentStore {
    /// The region of request slot `q`'s state.
    pub open spec fn state(self, q: int) -> SlotRegion {
        SlotRegion::device(recurrent_store(), self.units@[q] as int)
    }

    /// The lease of request slot `q`'s state.
    pub open spec fn state_lease(self, q: int) -> SlotLease<CellSteps> {
        self.leases@@[LeaseKey::Writing(self.state(q))]
    }

    /// How many positions request slot `q` holds.
    pub open spec fn len_of(self, q: int) -> int {
        self.lens@[q] as int
    }

    /// The state of request slot `q` holds step `s` in its one cell.
    pub open spec fn state_holds(self, q: int, s: StepId) -> bool {
        self.state_lease(q).value().contains_key(0) && self.state_lease(q).value()[0] == s
    }

    /// Request slot `q` holds its state's `Writing` lease, of a unit of the store, and no other
    /// request slot has that unit.
    pub open spec fn state_right(self, q: int) -> bool {
        &&& self.leases@@.contains_key(LeaseKey::Writing(self.state(q)))
        &&& self.state_lease(q).region() == self.state(q)
        &&& self.units@[q] < recurrent_units()
        &&& forall|r: int|
            0 <= r < self.units@.len() && r != q ==> #[trigger] self.units@[r] != self.units@[q]
    }

    /// The store can bind `a` as batched request `r` under `names`: its state holds the step its
    /// last position's key names, and the keys of that position and of the last added one have
    /// names. A request may add nothing (it waits in the batch): its state is lent, not written.
    pub open spec fn binds(self, a: Grow, r: int, names: Names) -> bool {
        let (q, n, k) = (a.slot as int, self.len_of(a.slot as int), a.new as int);
        &&& q < self.units@.len() && n + k <= 12
        &&& n > 0 ==> names.contains_key(key(r, n - 1)) && self.state_holds(q, names[key(r, n - 1)])
        &&& k > 0 ==> names.contains_key(key(r, n + k - 1))
    }

    /// The states of every batched request slot.
    pub open spec fn batch_keys(self, batch: Seq<Grow>) -> Set<LeaseKey>
        decreases batch.len(),
    {
        if batch.len() == 0 {
            Set::empty()
        } else {
            self.batch_keys(batch.drop_last()).insert(
                LeaseKey::Writing(self.state(batch.last().slot as int)),
            )
        }
    }

    /// What the record writes: the state of each batched request that adds a position, after the
    /// record.
    pub open spec fn batch_written(self, batch: Seq<Grow>, at: StoreRecord) -> Map<
        SlotRegion,
        CellSteps,
    >
        decreases batch.len(),
    {
        if batch.len() == 0 {
            Map::empty()
        } else if batch.last().new == 0 {
            self.batch_written(batch.drop_last(), at)
        } else {
            let q = batch.last().slot as int;
            self.batch_written(batch.drop_last(), at).insert(
                self.state(q),
                unit_after(at, self.units@[q] as int, self.state_lease(q).value()),
            )
        }
    }
}

impl RecurrentStore {
    /// The index table of `a`: its length, the positions added, and its state's unit.
    pub open spec fn words(self, a: Grow) -> Seq<int> {
        let q = a.slot as int;
        seq![self.lens@[q] as int, a.new as int, self.units@[q] as int]
    }

    /// Each batched request's table lies in the record's memory, three words a request.
    pub open spec fn tables_at(self, batch: Seq<Grow>, at: StoreRecord) -> bool {
        forall|q: int|
            0 <= q < batch.len() ==> tables_in(
                at.tables,
                at.args,
                recurrent_tables(),
                0 + q * 3,
                self.words(#[trigger] batch[q]),
            )
    }

    /// The store is right, whatever the authority: a length per request slot, and each state.
    pub open spec fn right(self) -> bool {
        &&& self.lens@.len() == self.units@.len()
        &&& forall|q: int| 0 <= q < self.units@.len() ==> #[trigger] self.state_right(q)
    }
}

impl RecurrentStore {
    /// The store keeps request slot `a.slot` and can write its words.
    pub open spec fn keeps_one(self, a: Grow) -> bool {
        a.slot < self.units@.len() && a.slot < self.lens@.len() && a.new <= 12
    }

    /// The plan is the recurrent plan, the batch is its batch, no request slot twice, and each
    /// batched request can be bound.
    pub open spec fn binds_all(self, batch: Seq<Grow>, at: StoreRecord) -> bool {
        &&& at.store == recurrent_plan_store()
        &&& at.args.ints.contains_key(recurrent_batch()) && at.args.ints[recurrent_batch()]
            == batch.len()
        &&& slots_apart(batch)
        &&& forall|r: int| 0 <= r < batch.len() ==> #[trigger] self.binds(batch[r], r, at.names)
    }

    /// What a commit did: each batched request slot grew by its added positions, and the state of
    /// each that added one holds the last one.
    pub open spec fn grew(self, batch: Seq<Grow>, at: StoreRecord, now: Self) -> bool {
        &&& now.units@ == self.units@ && now.lens@.len() == self.lens@.len()
        &&& now.leases@@.dom() == self.leases@@.dom()
        &&& forall|r: int|
            0 <= r < batch.len() ==> now.len_of(#[trigger] batch[r].slot as int) == self.len_of(
                batch[r].slot as int,
            ) + batch[r].new && (batch[r].new > 0 ==> now.state_holds(
                batch[r].slot as int,
                at.names[key(r, self.len_of(batch[r].slot as int) + batch[r].new - 1)],
            ))
    }
}

impl StepStateBinding for RecurrentStore {
    /// The batched requests: each a request slot, and the positions the launch adds.
    type Batch = Vec<Grow>;

    open spec fn store_place(&self) -> (bool, int) {
        (false, recurrent_store())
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
        seq![(recurrent_tables(), 0, 3)]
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
        (2, 0, 3)
    }

    fn write_index_table(&self, batch: &Vec<Grow>, q: usize, t: usize, out: &mut Vec<u32>) {
        let ghost was = out@;
        let a = batch[q];
        assert(self.keeps_one(batch@[q as int]));
        out.push(self.lens[a.slot]);
        out.push(a.new as u32);
        out.push(self.units[a.slot]);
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
                recurrent_tables(),
                0 + q * 3,
                was.words(#[trigger] b[q]),
            ) by {
                assert(was.index_table(*batch, q, 0) == was.words(b[q]));
                assert(was.table_place(at@.plan)[0] == (recurrent_tables(), 0int, 3int));
            }
            assert(was.tables_at(b, at@));
            lemma_recurrent_batch(was, b, at@);
            assert forall|k: LeaseKey| #[trigger]
                keys.contains(k) implies was.leases@@.contains_key(k) && !(k is Free)
                && was.leases@@[k].written_at() < owner.launched()
                && was.leases@@[k].region().on_device() by {
                assert(b.take(b.len() as int) =~= b);
                let r = rec_key_witness(was, b, b.len() as int, k);
                assert(was.binds(b[r], r, at@.names));
                assert(was.state_right(b[r].slot as int));
                SlotRegion::lemma_on_device(recurrent_store(), was.units@[b[r].slot as int] as int);
            }
            assert forall|g: SlotRegion| #[trigger] written.contains_key(g) implies keys.contains(
                LeaseKey::Writing(g),
            ) && was.leases@@[LeaseKey::Writing(g)].lent_at() < owner.launched() by {
                assert(b.take(b.len() as int) =~= b);
                let r = rec_witness(was, b, at@, b.len() as int, g);
                assert(was.binds(b[r], r, at@.names));
                assert(was.state_right(b[r].slot as int));
            }
            owner.lend(ticket, self.leases.borrow_mut(), keys, written);
            lent = self.leases@@;
            mid = *self;
            lemma_recurrent_words(was, b, at@);
            lemma_recurrent_entry(was, b, at@, owner.log().last());
            lemma_recurrent_exit(was, b, at@, owner.log().last());
            lemma_recurrent_named(was, b, at@, owner.log().last());
            lemma_recurrent_after(was, *self, b, at@);
            assert forall|k: LeaseKey| #[trigger]
                lent.contains_key(k) && !(k is Free) implies lent[k].written_at() < launch + 1 && (
            k is Writing ==> lent[k].lent_at() < launch + 1) by {
                if k is Writing && keys.contains(k) {
                    assert(k == LeaseKey::Writing(k->Writing_0));
                }
            }
        }
        let mut x: usize = 0;
        while x < batch.len()
            invariant
                x <= b.len() && b == batch@ && was.binds_all(b, at@) && was.right(),
                self.leases == mid.leases && self.units@ == was.units@ && self.lens@.len()
                    == was.lens@.len(),
                forall|r: int|
                    0 <= r < x ==> self.len_of(#[trigger] b[r].slot as int) == was.len_of(
                        b[r].slot as int,
                    ) + b[r].new,
                forall|r: int|
                    x <= r < b.len() ==> self.len_of(#[trigger] b[r].slot as int) == was.len_of(
                        b[r].slot as int,
                    ),
            decreases b.len() - x,
        {
            let a = batch[x];
            proof {
                assert(was.binds(b[x as int], x as int, at@.names));
            }
            let l = self.lens[a.slot];
            self.lens.set(a.slot, l + a.new as u32);
            proof {
                lemma_slot_apart(b, x as int);
            }
            x += 1;
        }
        proof {
            assert forall|q: int| 0 <= q < self.units@.len() implies #[trigger] self.state_right(
                q,
            ) by {
                assert(mid.state_right(q));
            }
            assert forall|r: int| 0 <= r < b.len() && b[r].new > 0 implies self.state_holds(
                #[trigger] b[r].slot as int,
                at@.names[key(r, was.len_of(b[r].slot as int) + b[r].new - 1)],
            ) by {
                assert(mid.state_holds(
                    b[r].slot as int,
                    at@.names[key(r, was.len_of(b[r].slot as int) + b[r].new - 1)],
                ));
            }
        }
    }
}

/// The state of request `r < x` is lent by the first `x` requests and, if it adds a position,
/// written, after the record.
proof fn lemma_rec_has(s: RecurrentStore, batch: Seq<Grow>, at: StoreRecord, x: int, r: int)
    requires
        s.right() && s.binds_all(batch, at) && 0 <= r < x <= batch.len(),
    ensures
        s.batch_keys(batch.take(x)).contains(LeaseKey::Writing(s.state(batch[r].slot as int))),
        batch[r].new > 0 ==> s.batch_written(batch.take(x), at).contains_key(
            s.state(batch[r].slot as int),
        ),
        batch[r].new > 0 ==> s.batch_written(batch.take(x), at)[s.state(batch[r].slot as int)]
            == unit_after(
            at,
            s.units@[batch[r].slot as int] as int,
            s.state_lease(batch[r].slot as int).value(),
        ),
    decreases x,
{
    let t = batch.take(x);
    assert(t.drop_last() =~= batch.take(x - 1));
    assert(t.last() == batch[x - 1]);
    if r < x - 1 {
        lemma_rec_has(s, batch, at, x - 1, r);
        let (q, ql) = (batch[r].slot as int, batch[x - 1].slot as int);
        assert(s.binds(batch[r], r, at.names));
        assert(s.binds(batch[x - 1], x - 1, at.names));
        assert(batch[r].slot != batch[x - 1].slot);
        assert(s.state_right(ql));
        SlotRegion::lemma_apart(
            recurrent_store(),
            s.units@[q] as int,
            recurrent_store(),
            s.units@[ql] as int,
        );
    }
}

/// A region the first `x` requests write is the state of one of them.
proof fn rec_witness(
    s: RecurrentStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    x: int,
    g: SlotRegion,
) -> (r: int)
    requires
        0 <= x <= batch.len() && s.batch_written(batch.take(x), at).contains_key(g),
    ensures
        0 <= r < x && g == s.state(batch[r].slot as int) && batch[r].new > 0,
    decreases x,
{
    let t = batch.take(x);
    assert(t.drop_last() =~= batch.take(x - 1));
    assert(t.last() == batch[x - 1]);
    if batch[x - 1].new > 0 && g == s.state(batch[x - 1].slot as int) {
        x - 1
    } else {
        rec_witness(s, batch, at, x - 1, g)
    }
}

/// A lease the first `x` requests lend is the state of one of them.
proof fn rec_key_witness(s: RecurrentStore, batch: Seq<Grow>, x: int, k: LeaseKey) -> (r: int)
    requires
        0 <= x <= batch.len() && s.batch_keys(batch.take(x)).contains(k),
    ensures
        0 <= r < x && k == LeaseKey::Writing(s.state(batch[r].slot as int)),
    decreases x,
{
    let t = batch.take(x);
    assert(t.drop_last() =~= batch.take(x - 1));
    assert(t.last() == batch[x - 1]);
    if k == LeaseKey::Writing(s.state(batch[x - 1].slot as int)) {
        x - 1
    } else {
        rec_key_witness(s, batch, x - 1, k)
    }
}

/// The batch's states, as leases lent and, for each request that adds a position, as regions
/// written.
proof fn lemma_recurrent_batch(s: RecurrentStore, batch: Seq<Grow>, at: StoreRecord)
    requires
        s.right() && s.binds_all(batch, at),
    ensures
        forall|r: int|
            0 <= r < batch.len() ==> s.batch_keys(batch).contains(
                LeaseKey::Writing(#[trigger] s.state(batch[r].slot as int)),
            ) && (batch[r].new > 0 ==> s.batch_written(batch, at).contains_key(
                s.state(batch[r].slot as int),
            ) && s.batch_written(batch, at)[s.state(batch[r].slot as int)] == unit_after(
                at,
                s.units@[batch[r].slot as int] as int,
                s.state_lease(batch[r].slot as int).value(),
            )),
{
    assert(batch.take(batch.len() as int) =~= batch);
    assert forall|r: int| 0 <= r < batch.len() implies s.batch_keys(batch).contains(
        LeaseKey::Writing(#[trigger] s.state(batch[r].slot as int)),
    ) && (batch[r].new > 0 ==> s.batch_written(batch, at).contains_key(
        s.state(batch[r].slot as int),
    ) && s.batch_written(batch, at)[s.state(batch[r].slot as int)] == unit_after(
        at,
        s.units@[batch[r].slot as int] as int,
        s.state_lease(batch[r].slot as int).value(),
    )) by {
        lemma_rec_has(s, batch, at, batch.len() as int, r);
    }
}

/// **What the recurrent plan reads off the tables is the store's own state.**
proof fn lemma_recurrent_words(s: RecurrentStore, batch: Seq<Grow>, at: StoreRecord)
    requires
        s.binds_all(batch, at) && s.tables_at(batch, at),
    ensures
        forall|r: int|
            0 <= r < batch.len() ==> r_len(at.tables, at.args, r) == s.len_of(
                #[trigger] batch[r].slot as int,
            ) && r_new(at.tables, at.args, r) == batch[r].new && r_unit(at.tables, at.args, r)
                == s.units@[batch[r].slot as int] as int,
{
    reveal(tables_in);
    reveal(word);
    let (m, args) = (at.tables, at.args);
    assert forall|r: int, k: int| 0 <= r < batch.len() && 0 <= k < 3 implies word(
        m,
        args,
        recurrent_tables(),
        3 * r + k,
    ) == #[trigger] s.words(batch[r])[k] by {
        assert(tables_in(m, args, recurrent_tables(), 0 + r * 3, s.words(batch[r])));
        assert(4 * ((0 + r * 3) + k) == 4 * (3 * r + k));
    }
    assert forall|r: int| 0 <= r < batch.len() implies r_len(at.tables, at.args, r) == s.len_of(
        #[trigger] batch[r].slot as int,
    ) && r_new(at.tables, at.args, r) == batch[r].new && r_unit(at.tables, at.args, r)
        == s.units@[batch[r].slot as int] as int by {
        assert(s.words(batch[r])[0] == s.len_of(batch[r].slot as int));
        assert(s.words(batch[r])[1] == batch[r].new);
        assert(s.words(batch[r])[2] == s.units@[batch[r].slot as int] as int);
    }
}

/// Two batched requests whose tables name one unit are one request.
proof fn lemma_unit_apart(s: RecurrentStore, batch: Seq<Grow>, at: StoreRecord, r: int, r2: int)
    requires
        s.right() && s.binds_all(batch, at),
        0 <= r < batch.len() && 0 <= r2 < batch.len(),
        s.units@[batch[r].slot as int] == s.units@[batch[r2].slot as int],
    ensures
        r == r2,
{
    assert(s.binds(batch[r], r, at.names));
    assert(s.binds(batch[r2], r2, at.names));
    assert(s.state_right(batch[r].slot as int));
    if r != r2 {
        assert(batch[r].slot != batch[r2].slot);
    }
}

/// **The record holds, as lent, what the recurrent entry fact speaks of.**
proof fn lemma_recurrent_entry(
    s: RecurrentStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    rec: LaunchRecord<CellSteps>,
)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
        rec.lent == s.leases@@.restrict(s.batch_keys(batch)),
    ensures
        entry_fact_lent(at, rec),
{
    reveal(entry_fact_lent);
    reveal(lent_holds);
    reveal(in_store);
    lemma_recurrent_words(s, batch, at);
    lemma_recurrent_batch(s, batch, at);
    let (w, m, args) = (at.store, at.tables, at.args);
    assert((w.kind.reads)(m, args) == recurrent_reads(m, args));
    assert forall|q: (int, ItemKey)| #[trigger]
        recurrent_reads(m, args).contains(q) implies is_number(w, q.0) && at.names.contains_key(q.1)
        && lent_holds(w, rec.lent, q.0, at.names[q.1]) by {
        let r = q.1.group;
        let qs = batch[r].slot as int;
        assert(q.1 == key(r, s.len_of(qs) - 1));
        assert(s.binds(batch[r], r, at.names));
        assert(s.state_right(qs));
        let t = LeaseKey::Writing(s.state(qs));
        assert(r_len(m, args, r) == s.len_of(qs) && r_unit(m, args, r) == s.units@[qs] as int);
        assert(s.batch_keys(batch).contains(t));
        assert(q.0 / 1 == q.0 && q.0 % 1 == 0);
        assert(rec.lent.contains_key(t) && rec.lent[t] == s.state_lease(qs));
        assert(s.state_holds(qs, at.names[q.1]));
        assert(rec.lent[t].region() == unit_region(w, q.0));
        assert(lent_holds(w, rec.lent, q.0, at.names[q.1]));
    }
}

/// **The record writes what the recurrent plan's events and exit fact say.**
proof fn lemma_recurrent_exit(
    s: RecurrentStore,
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
    lemma_recurrent_words(s, batch, at);
    lemma_recurrent_batch(s, batch, at);
    let (w, m, args) = (at.store, at.tables, at.args);
    assert((w.kind.leaves)(at.plan)(m, args) == recurrent_leaves(m, args));
    assert((w.kind.stores)(at.plan)(m, args) == recurrent_stores(m, args));
    assert forall|q: (int, ItemKey)| #[trigger]
        recurrent_leaves(m, args).contains(q) implies is_number(w, q.0) && at.names.contains_key(
        q.1,
    ) && events_store(at, q.0) by {
        let r = q.1.group;
        let qs = batch[r].slot as int;
        assert(q.1 == key(r, s.len_of(qs) + batch[r].new - 1));
        assert(s.binds(batch[r], r, at.names));
        assert(s.state_right(qs));
        lemma_recurrent_stores_has(m, args, r);
    }
    assert forall|q: (int, ItemKey), z: (int, ItemKey)|
        #![trigger recurrent_leaves(m, args).contains(q), recurrent_leaves(m, args).contains(z)]
        recurrent_leaves(m, args).contains(q) && recurrent_leaves(m, args).contains(z) && q.0
            == z.0 implies at.names[q.1] == at.names[z.1] by {
        lemma_unit_apart(s, batch, at, q.1.group, z.1.group);
        assert(q.1 == z.1);
    }
    assert forall|g: SlotRegion| #[trigger] rec.written.contains_key(g) implies exists|v: int|
     #[trigger]
        events_store(at, v) && g == unit_region(w, v) by {
        assert(batch.take(batch.len() as int) =~= batch);
        let r = rec_witness(s, batch, at, batch.len() as int, g);
        let qs = batch[r].slot as int;
        assert(s.binds(batch[r], r, at.names));
        assert(s.state_right(qs));
        let v = r_unit(m, args, r);
        lemma_recurrent_stores_has(m, args, r);
        assert(v / 1 == v);
        assert(v == s.units@[qs] as int);
        assert(is_number(w, v));
        assert(events_store(at, v) && g == unit_region(w, v));
    }
    assert forall|v: int| #[trigger] events_store(at, v) implies ({
        let g = unit_region(w, v);
        &&& rec.written.contains_key(g)
        &&& rec.lent.contains_key(LeaseKey::Writing(g)) && rec.lent[LeaseKey::Writing(g)].region()
            == g
        &&& unit_left(
            at,
            v / w.kind.cells.rows_per_page,
            rec.lent[LeaseKey::Writing(g)].value(),
            rec.written[g],
        )
    }) by {
        let r = recurrent_store_witness(m, args, v);
        let qs = batch[r].slot as int;
        assert(s.binds(batch[r], r, at.names));
        assert(s.state_right(qs));
        let g = unit_region(w, v);
        assert(g == s.state(qs));
        assert(s.batch_keys(batch).contains(LeaseKey::Writing(g)));
        lemma_unit_after(at, s.units@[qs] as int, s.state_lease(qs).value());
    }
}

/// **Every unit that the recurrent tables name is lent**: the state of each batched request, also
/// of one that adds nothing.
proof fn lemma_recurrent_named(
    s: RecurrentStore,
    batch: Seq<Grow>,
    at: StoreRecord,
    rec: LaunchRecord<CellSteps>,
)
    requires
        s.right() && s.binds_all(batch, at) && s.tables_at(batch, at),
        rec.lent == s.leases@@.restrict(s.batch_keys(batch)),
    ensures
        units_named_lent(at, rec),
{
    lemma_recurrent_words(s, batch, at);
    lemma_recurrent_batch(s, batch, at);
    let (w, m, args) = (at.store, at.tables, at.args);
    assert((w.kind.named)(at.plan)(m, args) == recurrent_named(m, args));
    assert forall|u: int|
        0 <= u < w.units && #[trigger] (w.kind.named)(at.plan)(m, args).contains(
            u,
        ) implies lends_region(rec.lent, SlotRegion::device(w.store, u)) by {
        let r = recurrent_named_witness(m, args, u);
        let qs = batch[r].slot as int;
        assert(s.binds(batch[r], r, at.names));
        assert(s.state_right(qs));
        let t = LeaseKey::Writing(s.state(qs));
        assert(rec.lent.contains_key(t) && rec.lent[t].region() == SlotRegion::device(w.store, u));
        lemma_lends_region(rec.lent, t);
    }
    reveal(units_named_lent);
}

/// **After the commit**: the store is right, and each batched state holds the last step added.
proof fn lemma_recurrent_after(
    was: RecurrentStore,
    now: RecurrentStore,
    batch: Seq<Grow>,
    at: StoreRecord,
)
    requires
        was.right() && was.binds_all(batch, at),
        was.tables_at(batch, at),
        now.units@ == was.units@ && now.lens@ == was.lens@,
        now.leases@.owner() == was.leases@.owner() && now.leases@@.dom() == was.leases@@.dom(),
        ({
            let (keys, written) = (was.batch_keys(batch), was.batch_written(batch, at));
            &&& forall|g: SlotRegion| #[trigger]
                keys.contains(LeaseKey::Writing(g)) ==> {
                    let (a, b) = (
                        was.leases@@[LeaseKey::Writing(g)],
                        now.leases@@[LeaseKey::Writing(g)],
                    );
                    &&& b.region() == a.region()
                    &&& written.contains_key(g) ==> b.value() == written[g]
                    &&& !written.contains_key(g) ==> b.value() == a.value()
                }
            &&& forall|k: LeaseKey| #[trigger]
                now.leases@@.contains_key(k) && !(k is Writing && keys.contains(k))
                    ==> now.leases@@[k] == was.leases@@[k]
        }),
    ensures
        forall|q: int| 0 <= q < now.units@.len() ==> #[trigger] now.state_right(q),
        forall|r: int|
            0 <= r < batch.len() && batch[r].new > 0 ==> now.state_holds(
                #[trigger] batch[r].slot as int,
                at.names[key(r, was.len_of(batch[r].slot as int) + batch[r].new - 1)],
            ),
{
    lemma_recurrent_words(was, batch, at);
    lemma_recurrent_batch(was, batch, at);
    let keys = was.batch_keys(batch);
    assert forall|q: int| 0 <= q < now.units@.len() implies #[trigger] now.state_right(q) by {
        assert(was.state_right(q));
        let k = LeaseKey::Writing(was.state(q));
        if !keys.contains(k) {
            assert(now.leases@@[k] == was.leases@@[k]);
        }
    }
    let (w, m, args) = (at.store, at.tables, at.args);
    assert((w.kind.leaves)(at.plan)(m, args) == recurrent_leaves(m, args));
    assert((w.kind.stores)(at.plan)(m, args) == recurrent_stores(m, args));
    assert forall|r: int| 0 <= r < batch.len() && batch[r].new > 0 implies now.state_holds(
        #[trigger] batch[r].slot as int,
        at.names[key(r, was.len_of(batch[r].slot as int) + batch[r].new - 1)],
    ) by {
        let qs = batch[r].slot as int;
        assert(was.binds(batch[r], r, at.names));
        assert(was.state_right(qs));
        let u = was.units@[qs] as int;
        let held = was.state_lease(qs).value();
        lemma_fill(at, u, held, 1);
        assert(keys.contains(LeaseKey::Writing(was.state(qs))));
        assert(now.state_lease(qs).value() == unit_after(at, u, held));
        lemma_recurrent_stores_has(m, args, r);
        let kl = key(r, was.len_of(qs) + batch[r].new - 1);
        assert(recurrent_leaves(m, args).contains((u, kl)));
        assert forall|z: (int, ItemKey)| #[trigger]
            (w.kind.leaves)(at.plan)(m, args).contains(z) && z.0 == u implies at.names[z.1]
            == at.names[kl] by {
            assert(r_unit(m, args, z.1.group) == was.units@[batch[z.1.group].slot as int] as int);
            assert(r_len(m, args, z.1.group) == was.len_of(batch[z.1.group].slot as int) && r_new(
                m,
                args,
                z.1.group,
            ) == batch[z.1.group].new);
            lemma_unit_apart(was, batch, at, r, z.1.group);
            assert(z.1 == kl);
        }
        assert(1 * u + 0 == u);
        assert(exit_speaks_of(at, u));
        lemma_exit_step(at, u, at.names[kl]);
        assert(u / w.kind.cells.rows_per_page == u && u % 1 == 0);
    }
}

} // verus!
