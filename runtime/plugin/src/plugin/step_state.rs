//! **All that the engine knows of a store of state** that requests keep between launches (a paged
//! KV cache, a recurrent state): how a launch binds it (`StepStateBinding`), where its regions lie
//! (`store_owns`), and that its invariant survives what others do to the session's authority
//! (`stays_for`). Whoever composes several stores into one (the session's store) is generic over
//! this and nothing more of a single store.
//!
//! A store holds leases of the session's one authority (`coral_slot_ownership`), and the value of a
//! region, one unit of the store, lies in its lease: the step whose value each cell of the unit
//! holds (`CellSteps`). A launch asks each store for the words of the kernels' tables
//! (`index_table`) and then for one commit (`commit_step`) that lends the store's leases to the
//! launch, so that the authority appends **one record of the store for the launch**, filled from
//! the leases as they were. The engine uploads each batched request's tables where the store's kind
//! says (`table_place`), and the commit asks the record's memory to hold them there (`tables_in`):
//! so the engine shows what it uploaded, and the store reads the plan's lists off its own words.
//!
//! What the record owes is said by the plan's own facts about the store (`PlanStore`, with the
//! lists of its `KeptKind`), read off the memory that holds the launch's tables (`StoreRecord`):
//! - each pair that the plan's entry fact speaks of is held by a lease the record was lent
//!   (`entry_fact_lent`);
//! - the record writes exactly the units whose cells the plan's events store into, and leaves in
//!   each such cell the step that the plan's exit fact names there, or nothing; every pair the exit
//!   fact names in a cell that no event stores into is held as lent (`exit_fact_written`). The plan
//!   fixes what is written; the store does not choose it;
//! - every unit that the kind names for the plan, the units its kernels may read, is lent
//!   (`units_named_lent`), also that of a batched request whose row counts nothing.
//!
//! The order inside one record (a step that reads a cell and writes over it, two batched requests
//! of one kernel) is the plan check's, as for every record: each unit finds the values that its
//! contract takes in when it starts. That those lists, read off the tables, are the ones of the
//! record's own memories, is the session's to join.
//!
//! That every value a record read was left there, by the last record that wrote its region in an
//! earlier launch, is the authority's theorem (`SlotOwnership::lemma_read_from_last_writer`); the
//! store owes nothing for it. Every other call of a store (sharing a prefix, a verdict on proposed
//! tokens, eviction, a copy to the host) is a method of the store's own type, with its own frame,
//! called by whoever composes it, who knows that type; the session reaches them through the door
//! of its own store. No method here names a prefix, a window, a rollback or a host tier.
#[cfg(verus_keep_ghost)]
use coral_plan_dataflow::kept_cells::{in_store, is_number, listed_units};
use coral_plan_dataflow::kept_cells::PlanStore;
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::ownership::{lemma_lends_region, lends_region};
#[cfg(verus_keep_ghost)]
use coral_slot_ownership::{LaunchRecord, LeaseKey, SlotRegion, SlotLease};
use coral_slot_ownership::{LaunchTicket, SlotOwnership};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, le_u32, read_bytes, BufferId, ItemKey};
use coral_spec::execution::memory::{Args, Mem, Names};
use coral_spec::model::graph::StepId;
use vstd::prelude::*;

verus! {

/// The value of a unit of cells: the step whose value each cell holds.
pub type CellSteps = Map<int, StepId>;

/// The session's one authority, over units of cells.
pub type StepOwnership = SlotOwnership<CellSteps>;

/// **What the plan says of the one record that a launch makes of a store**: the store as the plans
/// see it, the plan that the launch runs, its arguments, the memory that holds its tables, and the
/// names of its keys (which step each pair's key means).
pub ghost struct StoreRecord {
    /// The store, its units and the lists of its kind.
    pub store: PlanStore,
    /// The plan.
    pub plan: int,
    /// The launch's arguments.
    pub args: Args,
    /// A memory that holds the launch's tables, off which the lists are read.
    pub tables: Mem,
    /// Which step each key means.
    pub names: Names,
}

/// The region of the unit that holds cell number `v` of the store.
// verus-lint: allow(no-new-open-spec): one division, which every store's commit computes with
pub open spec fn unit_region(w: PlanStore, v: int) -> SlotRegion {
    SlotRegion::device(w.store, v / w.kind.cells.rows_per_page)
}

/// A lease that the record was lent, of the unit of cell number `v`, held step `s` in that cell.
#[verifier::opaque]
pub open spec fn lent_holds(
    w: PlanStore,
    lent: Map<LeaseKey, SlotLease<CellSteps>>,
    v: int,
    s: StepId,
) -> bool {
    let c = v % w.kind.cells.rows_per_page;
    exists|t: LeaseKey| #[trigger]
        lent.contains_key(t) && lent[t].region() == unit_region(w, v)
            && lent[t].value().contains_key(c) && lent[t].value()[c] == s
}

/// The record's events store into cell number `v` of the store, by the plan's list.
// verus-lint: allow(no-new-open-spec): one bound and one list, which every store's commit reads
pub open spec fn events_store(r: StoreRecord, v: int) -> bool {
    is_number(r.store, v) && (r.store.kind.stores)(r.plan)(r.tables, r.args).contains(v)
}

/// **What unit `u` holds after the record**, from what it held as lent (`held`): a cell that the
/// events store into holds a step that the exit fact names there, and nothing where it names none
/// (`exit_fact_written` makes the step one); every other cell keeps what it held.
#[verifier::opaque]
pub open spec fn unit_left(r: StoreRecord, u: int, held: CellSteps, now: CellSteps) -> bool {
    let (pr, l) = (
        r.store.kind.cells.rows_per_page,
        (r.store.kind.leaves)(r.plan)(r.tables, r.args),
    );
    &&& forall|i: int|
        #![trigger now.contains_key(i)]
        #![trigger held.contains_key(i)]
        now.contains_key(i) == if 0 <= i < pr && events_store(r, pr * u + i) {
            exists|q: (int, ItemKey)| #[trigger] l.contains(q) && q.0 == pr * u + i
        } else {
            held.contains_key(i)
        }
    &&& forall|i: int| #[trigger]
        now.contains_key(i) ==> if 0 <= i < pr && events_store(r, pr * u + i) {
            exists|q: (int, ItemKey)| #[trigger]
                l.contains(q) && q.0 == pr * u + i && now[i] == r.names[q.1]
        } else {
            now[i] == held[i]
        }
}

/// **The record holds, as lent, what the plan's entry fact speaks of**: the record can start where
/// the tables are, each pair of the list is a cell of the store under a key with a name, and a
/// lease the record was lent holds that key's step in that cell.
#[verifier::opaque]
pub open spec fn entry_fact_lent(r: StoreRecord, rec: LaunchRecord<CellSteps>) -> bool {
    let (w, l) = (r.store, (r.store.kind.reads)(r.tables, r.args));
    &&& 0 < w.kind.cells.rows_per_page
    &&& (w.kind.starts)(r.tables, r.args) && in_store(w, r.names, l)
    &&& forall|q: (int, ItemKey)| #[trigger]
        l.contains(q) ==> lent_holds(w, rec.lent, q.0, r.names[q.1])
}

/// **The record writes what the plan's events and exit fact say**: the record can end where the
/// tables are, each pair of the exit fact is a cell of the store under a key with a name, and it
/// names one step in a cell that the events store into; a pair in a cell that no event stores into
/// is held as lent; and the record writes exactly the units with a cell that the events store
/// into, each from its `Writing` lease as lent, by `unit_left`.
#[verifier::opaque]
pub open spec fn exit_fact_written(r: StoreRecord, rec: LaunchRecord<CellSteps>) -> bool {
    let (w, l) = (r.store, (r.store.kind.leaves)(r.plan)(r.tables, r.args));
    &&& (w.kind.ends)(r.plan)(r.tables, r.args) && in_store(w, r.names, l)
    &&& forall|q: (int, ItemKey), z: (int, ItemKey)|
        #![trigger l.contains(q), l.contains(z)]
        l.contains(q) && l.contains(z) && q.0 == z.0 && events_store(r, q.0) ==> r.names[q.1]
            == r.names[z.1]
    &&& forall|q: (int, ItemKey)| #[trigger]
        l.contains(q) && !events_store(r, q.0) ==> lent_holds(w, rec.lent, q.0, r.names[q.1])
    &&& forall|g: SlotRegion| #[trigger]
        rec.written.contains_key(g) ==> exists|v: int| #[trigger]
            events_store(r, v) && g == unit_region(w, v)
    &&& forall|v: int| #[trigger]
        events_store(r, v) ==> {
            let g = unit_region(w, v);
            &&& rec.written.contains_key(g)
            &&& rec.lent.contains_key(LeaseKey::Writing(g)) && rec.lent[LeaseKey::Writing(
                g,
            )].region() == g
            &&& unit_left(
                r,
                v / w.kind.cells.rows_per_page,
                rec.lent[LeaseKey::Writing(g)].value(),
                rec.written[g],
            )
        }
}

/// **Every unit that the record's kernels may read is lent to it**: each unit of the store that
/// the kind names for the plan (`KeptKind::named`), read off the tables, whether a batched
/// request's row counts in the entry fact or not.
#[verifier::opaque]
pub open spec fn units_named_lent(r: StoreRecord, rec: LaunchRecord<CellSteps>) -> bool {
    forall|u: int|
        #![trigger (r.store.kind.named)(r.plan)(r.tables, r.args).contains(u)]
        0 <= u < r.store.units && (r.store.kind.named)(r.plan)(r.tables, r.args).contains(u)
            ==> lends_region(rec.lent, SlotRegion::device(r.store.store, u))
}

/// **A kind that names the units of its own lists has them lent by the entry and exit facts**
/// (`kept_cells::listed_units`, a page kind): a unit with a cell on the entry list holds a lease
/// that the record was lent, and one with a cell that the events store into has its `Writing`
/// lease lent.
pub proof fn lemma_listed_units_lent(r: StoreRecord, rec: LaunchRecord<CellSteps>)
    requires
        entry_fact_lent(r, rec) && exit_fact_written(r, rec),
        (r.store.kind.named)(r.plan) == listed_units(
            r.store.kind.cells.rows_per_page,
            r.store.kind.reads,
            (r.store.kind.stores)(r.plan),
        ),
    ensures
        units_named_lent(r, rec),
{
    let (w, pr) = (r.store, r.store.kind.cells.rows_per_page);
    let (reads, stores) = (
        (w.kind.reads)(r.tables, r.args),
        (w.kind.stores)(r.plan)(r.tables, r.args),
    );
    reveal(entry_fact_lent);
    reveal(exit_fact_written);
    reveal(lent_holds);
    reveal(listed_units);
    assert forall|u: int|
        0 <= u < w.units && #[trigger] (w.kind.named)(r.plan)(r.tables, r.args).contains(
            u,
        ) implies lends_region(rec.lent, SlotRegion::device(w.store, u)) by {
        if exists|q: (int, ItemKey)| #[trigger] reads.contains(q) && q.0 / pr == u {
            let q = choose|q: (int, ItemKey)| #[trigger] reads.contains(q) && q.0 / pr == u;
            assert(lent_holds(w, rec.lent, q.0, r.names[q.1]));
            let c = q.0 % pr;
            let t = choose|t: LeaseKey| #[trigger]
                rec.lent.contains_key(t) && rec.lent[t].region() == unit_region(w, q.0)
                    && rec.lent[t].value().contains_key(c) && rec.lent[t].value()[c]
                    == r.names[q.1];
            lemma_lends_region(rec.lent, t);
        } else {
            let v = choose|v: int| #[trigger] stores.contains(v) && v / pr == u;
            let rem = v % pr;
            vstd::arithmetic::div_mod::lemma_fundamental_div_mod(v, pr);
            vstd::arithmetic::div_mod::lemma_mod_bound(v, pr);
            vstd::arithmetic::mul::lemma_mul_nonnegative(pr, u);
            vstd::arithmetic::mul::lemma_mul_is_distributive_add(pr, u, 1);
            vstd::arithmetic::mul::lemma_mul_inequality(u + 1, w.units, pr);
            vstd::arithmetic::mul::lemma_mul_is_commutative(pr, u + 1);
            vstd::arithmetic::mul::lemma_mul_is_commutative(pr, w.units);
            assert(0 <= pr * u + rem < pr * w.units);
            assert(events_store(r, v));
            let g = unit_region(w, v);
            assert(rec.lent.contains_key(LeaseKey::Writing(g)) && rec.lent[LeaseKey::Writing(
                g,
            )].region() == g);
            lemma_lends_region(rec.lent, LeaseKey::Writing(g));
        }
    }
    reveal(units_named_lent);
}

/// **A batched request's index table lies in `m`**: the words of `row`, each four bytes
/// little-endian, from word `first` of buffer `buffer` on.
#[verifier::opaque]
pub open spec fn tables_in(
    m: Mem,
    args: Args,
    buffer: BufferId,
    first: int,
    row: Seq<int>,
) -> bool {
    &&& args.base.contains_key(buffer)
    &&& forall|k: int|
        0 <= k < row.len() ==> (#[trigger] read_bytes(
            m,
            addr_plus(args.base[buffer], 4 * (first + k)),
            4,
        ) matches Some(bs) && le_u32(bs) == row[k])
}

/// Region `g` is one that the store at `place` may hold: unit `u` of store `place.1` in device
/// memory, or place `u` of host kind `place.1` when `place.0` says host. Two stores at two places
/// hold no region in common (`SlotRegion::lemma_apart`).
#[verifier::opaque]
pub open spec fn store_owns(place: (bool, int), g: SlotRegion) -> bool {
    exists|u: int|
        g == if place.0 {
            SlotRegion::host(place.1, u)
        } else {
            SlotRegion::device(place.1, u)
        }
}

/// **What another store's call leaves of the authority for the store at `place`**: the same
/// authority, the clock and completion only move forward, the log only grows, and every region of
/// the store has the same shares and the same lease. Transfers are not named: a store's invariant
/// reads none (a pin holds its leases).
#[verifier::opaque]
pub open spec fn stays_for(place: (bool, int), was: StepOwnership, now: StepOwnership) -> bool {
    &&& now.id() == was.id()
    &&& was.launched() <= now.launched() && was.completed() <= now.completed()
    &&& was.log().len() <= now.log().len() && now.log().take(was.log().len() as int) == was.log()
    &&& forall|g: SlotRegion|
        #![trigger now.share_count(g)]
        #![trigger now.has_region(g)]
        store_owns(place, g) ==> now.share_count(g) == was.share_count(g) && now.has_region(g)
            == was.has_region(g)
}

/// **How a launch binds a store.** The store lends the index table's words and commits once a
/// launch for all its batched requests; the one record shows that the leases lent hold what the
/// plan reads, and writes what the plan leaves.
pub trait StepStateBinding: Sized {
    /// What a launch asks of the store, for all its batched requests at once: the store's own
    /// launch arguments (request slots; counted rows and states left mid-way; proposed rows), lent
    /// to the commit, not copied.
    type Batch;

    /// Where the store is, as the pool names it (host or device, and its number): every region it
    /// holds is one of `store_owns(store_place(), ..)`.
    spec fn store_place(&self) -> (bool, int);

    /// The store's invariant, over the session's authority as it is now: its leases are of
    /// `owner`, each of a region that `store_owns`, and what it keeps of them (share counts, what
    /// has completed) is `owner`'s.
    spec fn inv(&self, owner: StepOwnership) -> bool;

    /// How many batched requests `batch` has.
    spec fn requests(batch: Self::Batch) -> nat;

    /// The store keeps what `batch` names (the request slots it has), so it can write their words.
    spec fn keeps(&self, batch: Self::Batch) -> bool;

    /// The store's own state can bind `batch` in the launch whose record of it the plan describes
    /// as `at`; among what it asks, that no request is in the batch twice (the store call that
    /// built the batch says so). Where the tables lie is not its business: `commit_step` asks that
    /// of the memory (`tables_in` at each `table_place`), and the engine shows it from its upload.
    spec fn can_bind(&self, batch: Self::Batch, at: StoreRecord) -> bool;

    /// Where plan `plan` reads the store's tables, one entry a table (the block table; for a
    /// window, the counts of pages that have left it too): a buffer, the number of the word where
    /// the first batched request's words start, and the words from one request's to the next one's.
    /// The store's kind fixes it.
    spec fn table_place(&self, plan: int) -> Seq<(BufferId, int, int)>;

    /// The words of table `t` for batched request `q`, as the kernels read them.
    spec fn index_table(&self, batch: Self::Batch, q: int, t: int) -> Seq<int>;

    /// Every lease the store holds was last written, and last lent, by a launch before `launch`.
    spec fn written_before(&self, launch: nat) -> bool;

    /// What a commit did, in the store's own terms (each request's history grew, for one). The
    /// engine passes it on and reads nothing of it.
    spec fn commit_effect(&self, batch: Self::Batch, at: StoreRecord, now: Self) -> bool;

    /// How many batched requests `batch` has, for the engine's loop over their tables.
    fn request_count(batch: &Self::Batch) -> (n: usize)
        ensures
            n == Self::requests(*batch),
    ;

    /// How many tables plan `plan` reads of the store, for the engine's upload.
    fn table_count(&self, plan: u64) -> (n: usize)
        ensures
            n == self.table_place(plan as int).len(),
    ;

    /// Where plan `plan` reads table `t` of the store, for the engine's upload.
    fn place_of_table(&self, plan: u64, t: usize) -> (r: (u64, u64, u64))
        requires
            t < self.table_place(plan as int).len(),
        ensures
            (BufferId(r.0 as nat), r.1 as int, r.2 as int) == self.table_place(
                plan as int,
            )[t as int],
    ;

    /// Appends the words of table `t` for batched request `q` to `out`, with no other work.
    fn write_index_table(&self, batch: &Self::Batch, q: usize, t: usize, out: &mut Vec<u32>)
        requires
            self.keeps(*batch) && q < Self::requests(*batch),
        ensures
            final(out)@.map_values(|w: u32| w as int) == old(out)@.map_values(|w: u32| w as int)
                + self.index_table(*batch, q as int, t as int),
    ;

    /// Before the step clock moves to any later launch (launch numbers may skip), every lease the
    /// store holds was written by an earlier one. The store's invariant says it.
    proof fn lemma_written_before(self, owner: StepOwnership)
        requires
            owner.inv() && self.inv(owner),
        ensures
            forall|n: nat| owner.launched() < n ==> #[trigger] self.written_before(n),
    ;

    /// **The store's invariant survives what others do**: a launch recorded, a completion, another
    /// store's commit or call, a transfer, so long as the regions of this store are left alone
    /// (`stays_for`).
    proof fn lemma_inv_kept(self, was: StepOwnership, now: StepOwnership)
        requires
            self.inv(was) && stays_for(self.store_place(), was, now),
        ensures
            self.inv(now),
    ;

    /// **The store lends its leases to the launch being recorded**, once for all its batched
    /// requests: the authority appends the store's one record of the launch. It cannot refuse.
    /// `launch` is the engine's run-time number of the launch, the session's one clock. After the
    /// lend it may move its own leases on (a state left for a cache is frozen into its
    /// share); no other store's region changes its shares or its lease.
    fn commit_step(
        &mut self,
        batch: &Self::Batch,
        launch: u64,
        at: Ghost<StoreRecord>,
        Tracked(ticket): Tracked<&LaunchTicket>,
        Tracked(owner): Tracked<&mut StepOwnership>,
    )
        requires
            old(owner).inv() && old(self).inv(*old(owner)),
            ticket.owner() == old(owner).id() && ticket.launch() == old(owner).launched(),
            launch == ticket.launch(),
            old(owner).completed() < old(owner).launched(),
            old(self).written_before(old(owner).launched()),
            old(self).can_bind(*batch, at@),
            forall|q: int, t: int|
                0 <= q < Self::requests(*batch) && 0 <= t < old(self).table_place(at@.plan).len()
                    ==> {
                    let (buffer, first, stride) = old(self).table_place(at@.plan)[t];
                    tables_in(
                        at@.tables,
                        at@.args,
                        buffer,
                        first + q * stride,
                        #[trigger] old(self).index_table(*batch, q, t),
                    )
                },
        ensures
            final(owner).inv() && final(owner).id() == old(owner).id(),
            final(owner).evidence() == old(owner).evidence(),
            final(owner).transfers() == old(owner).transfers(),
            forall|g: SlotRegion|
                #![trigger final(owner).share_count(g)]
                #![trigger final(owner).has_region(g)]
                !store_owns(old(self).store_place(), g) ==> final(owner).share_count(g) == old(
                    owner,
                ).share_count(g) && final(owner).has_region(g) == old(owner).has_region(g),
            final(self).inv(*final(owner)),
            final(owner).log().len() == old(owner).log().len() + 1,
            final(owner).log().take(old(owner).log().len() as int) == old(owner).log(),
            ({
                let rec = final(owner).log()[old(owner).log().len() as int];
                &&& rec.launch == old(owner).launched()
                &&& entry_fact_lent(at@, rec)
                &&& exit_fact_written(at@, rec)
                &&& units_named_lent(at@, rec)
            }),
            old(self).commit_effect(*batch, at@, *final(self)),
            final(self).store_place() == old(self).store_place(),
    ;
}

} // verus!
