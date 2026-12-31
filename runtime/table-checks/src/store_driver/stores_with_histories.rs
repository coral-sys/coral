//! **The stores of a session, and their histories** (`StoresWithHistories`), which the session
//! holds in one field beside its path.
//!
//! It remembers the actions of each record (`recorded_actions`). Each history is that list in the
//! form of cells: entry `j` is what the actions of record `j` list. So a proof that the words
//! uploaded by record `j` are those of `recorded_actions[j]` connects the store with the run.
use super::*;
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use crate::{frame_names::BatchedRequest, staged_facts::owned_rows::store_owned};
use crate::staged_facts::record_states::SpecUnitWords;
use coral_collections::ragged::Ragged;

verus! {

/// What the record did in store `g`. `None`: the record touched no store.
// verus-lint: allow(no-new-open-spec): one case split
pub open spec fn cells_of_actions<S: StoreDrivers>(
    actions: Option<S::Actions>,
    g: int,
) -> InvocationCellAccess {
    match actions {
        Some(r) => S::lists(r)[g],
        None => untouched(),
    }
}

/// **What the stores told the kernels**, by record and by store.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct SaidWords {
    of: spec_fn(int, int) -> Option<SpecUnitWords>,
    records: nat,
}

impl SaidWords {
    /// What store `g` said of record `k`. `None`: nothing, or there is no such record or no such
    /// store.
    pub closed spec fn get(self, k: int, g: int) -> Option<SpecUnitWords> {
        (self.of)(k, g)
    }

    /// How many records are listed.
    pub closed spec fn len(self) -> nat {
        self.records
    }

    /// `w` is everything that the stores said of record `k`, store by store.
    // verus-lint: allow(no-new-open-spec): one record of the list, read by its accessor
    #[verifier::opaque]
    pub open spec fn are(self, k: int, w: Seq<SpecUnitWords>) -> bool {
        0 <= k < self.len() && forall|g: int| #[trigger]
            self.get(k, g) == if 0 <= g < w.len() {
                Some(w[g])
            } else {
                None
            }
    }

    /// `b` has the records of `a`, with the same words, and perhaps more after them.
    // verus-lint: allow(no-new-open-spec): what a longer list keeps, read by its accessor
    #[verifier::opaque]
    pub open spec fn grows(a: SaidWords, b: SaidWords) -> bool {
        a.len() <= b.len() && forall|k: int, g: int|
            #![trigger a.get(k, g)]
            #![trigger b.get(k, g)]
            0 <= k < a.len() ==> b.get(k, g) == a.get(k, g)
    }
}

/// The actions of `n` records that touch no store.
// verus-lint: allow(no-new-open-spec): one entry, repeated
pub open spec fn skipped<S: StoreDrivers>(n: nat) -> Seq<Option<S::Actions>> {
    Seq::new(n, |j: int| None::<S::Actions>)
}

/// The plan writes `n` units for each batched request in each store that it has.
#[verifier::opaque]
pub open spec fn all_keep(keeps: Seq<Option<u32>>, n: u32) -> bool {
    forall|g: int| 0 <= g < keeps.len() ==> ((#[trigger] keeps[g]) matches Some(k) ==> k == n)
}

/// The plan has no store, so its records touch nothing in any of them.
#[verifier::opaque]
pub open spec fn keeps_none(keeps: Seq<Option<u32>>) -> bool {
    forall|g: int| 0 <= g < keeps.len() ==> (#[trigger] keeps[g]) is None
}

/// **`b` are the stores `a` after a wait**: actions that they took before the wait may still go,
/// and those that were made at the request slots leave the same states.
#[verifier::opaque]
pub open spec fn stores_waited<S: StoreDrivers>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
) -> bool {
    &&& b.plans() == a.plans() && b.drivers().units() == a.drivers().units()
    &&& forall|r: S::Actions, x: CellContents, y: CellContents| #[trigger]
        a.made_from_request_slots(r, x, y) ==> b.made_from_request_slots(r, x, y)
    &&& forall|r: S::Actions| #[trigger] a.drivers().takes(r) ==> b.drivers().takes(r)
}

/// Actions that the stores took before a wait, they take after it.
pub proof fn lemma_taken_after_wait<S: StoreDrivers>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
    r: S::Actions,
)
    requires
        stores_waited(a, b) && a.drivers().takes(r),
    ensures
        b.drivers().takes(r),
{
    reveal(stores_waited);
}

/// `stores_waited` holds without a wait.
pub proof fn lemma_stores_same<S: StoreDrivers>(a: StoresWithHistories<S>)
    ensures
        stores_waited(a, a),
{
    reveal(stores_waited);
}

/// `stores_waited` holds over two waits, one after the other.
pub proof fn lemma_stores_twice<S: StoreDrivers>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
    c: StoresWithHistories<S>,
)
    requires
        stores_waited(a, b) && stores_waited(b, c),
    ensures
        stores_waited(a, c),
{
    reveal(stores_waited);
}

/// **The actions are those of `batch`** in every store that the plan has. There the store has one
/// word for each batched request on what it reads, and all words name units that the store has.
/// `keeps`: for each store, how many units the plan writes there for each batched request, or
/// `None` if it does not have the store. `units`: how many units each store has.
#[verifier::opaque]
pub open spec fn batch_named<S: RequestStores>(
    actions: S::Actions,
    batch: Seq<BatchedRequest>,
    keeps: Seq<Option<u32>>,
    units: Seq<nat>,
) -> bool {
    &&& S::names(actions, batch, keeps, 0) && S::words_of(actions).len() == units.len() && S::lists(
        actions,
    ).len() == units.len()
    &&& forall|g: int|
        0 <= g < units.len() ==> words_inside(#[trigger] S::words_of(actions)[g], units[g])
            && S::words_of(actions)[g].reads.len() == part_of(batch, keeps, g as nat).len()
}

/// The histories `h` are what the actions `said` of the records list, store by store.
#[verifier::opaque]
pub open spec fn tells<S: StoreDrivers>(
    h: Seq<CellHistory>,
    said: Seq<Option<S::Actions>>,
) -> bool {
    &&& forall|g: int| 0 <= g < h.len() ==> (#[trigger] h[g]).records.len() == said.len()
    &&& forall|j: int|
        0 <= j < said.len() ==> ((#[trigger] said[j]) matches Some(x) ==> S::lists(x).len()
            == h.len())
    &&& forall|g: int, j: int|
        0 <= g < h.len() && 0 <= j < said.len() ==> #[trigger] h[g].records[j]
            == cells_of_actions::<S>(said[j], g)
}

/// **`b` are the histories `a` with more records after them.** The records that were there stay as
/// they were.
#[verifier::opaque]
pub open spec fn records_longer(a: Seq<CellHistory>, b: Seq<CellHistory>) -> bool {
    a.len() == b.len() && forall|g: int|
        0 <= g < a.len() ==> (#[trigger] b[g]) == (CellHistory { records: b[g].records, ..a[g] })
            && a[g].records.is_prefix_of(b[g].records)
}

/// `records_longer` holds over two calls, one after the other, and over none.
pub proof fn lemma_records_longer(a: Seq<CellHistory>, b: Seq<CellHistory>, c: Seq<CellHistory>)
    ensures
        records_longer(a, a),
        records_longer(a, b) && records_longer(b, c) ==> records_longer(a, c),
{
    reveal(records_longer);
    if records_longer(a, b) && records_longer(b, c) {
        assert forall|g: int| 0 <= g < a.len() implies (#[trigger] c[g]) == (CellHistory {
            records: c[g].records,
            ..a[g]
        }) && a[g].records.is_prefix_of(c[g].records) by {
            assert(b[g] == (CellHistory { records: b[g].records, ..a[g] }));
        }
    }
}

/// `tells` still holds when one record is added on both sides.
proof fn lemma_tells_more<S: StoreDrivers>(
    h: Seq<CellHistory>,
    said: Seq<Option<S::Actions>>,
    actions: Option<S::Actions>,
    recs: Seq<InvocationCellAccess>,
)
    requires
        tells::<S>(h, said),
        forall|g: int| 0 <= g < h.len() ==> #[trigger] recs[g] == cells_of_actions::<S>(actions, g),
        actions matches Some(x) ==> S::lists(x).len() == h.len(),
    ensures
        tells::<S>(pushed(h, recs), said.push(actions)),
{
    reveal(tells);
    let (a, b) = (pushed(h, recs), said.push(actions));
    assert forall|g: int, j: int|
        0 <= g < a.len() && 0 <= j < b.len() implies #[trigger] a[g].records[j]
        == cells_of_actions::<S>(b[j], g) by {
        assert(a[g].records == h[g].records.push(recs[g]));
        if j < said.len() {
            assert(h[g].records[j] == cells_of_actions::<S>(said[j], g));
        }
    }
}

/// **Each batched request writes a unit of its own**, in each store where the plan `keeps` one for
/// it. `units`: how many units each store has.
#[verifier::opaque]
pub open spec fn own_units_apart<S: RequestStores>(
    actions: S::Actions,
    keeps: Seq<Option<u32>>,
    batch: Batch,
    units: Seq<nat>,
) -> bool {
    forall|g: int|
        0 <= g < units.len() && keeps_in(keeps, g as nat) == Some(1u32) ==> store_owned(
            #[trigger] S::words_of(actions)[g],
            batch,
            units[g] as int,
        )
}

/// Each store that the plan `keeps` has `n` units, and the plan writes one for each batched
/// request.
#[verifier::opaque]
pub open spec fn each_has_units(keeps: Seq<Option<u32>>, units: Seq<nat>, n: nat) -> bool {
    forall|g: int|
        0 <= g < keeps.len() && (#[trigger] keeps[g]) is Some ==> keeps[g] == Some(1u32) && g
            < units.len() && units[g] == n
}

/// Some plan keeps something in a store.
spec fn any_store_kept(plans: Ragged<Option<u32>>) -> bool {
    exists|p: int| 0 <= p < plans@.len() && !keeps_none(#[trigger] plans@[p])
}

/// Plan `p` keeps at least `steps` states for each batched request in store `g`.
// verus-lint: allow(no-new-open-spec): one entry of a list, compared
pub open spec fn keeps_steps(plans: Ragged<Option<u32>>, steps: u32, p: int, g: int) -> bool {
    0 <= p < plans@.len() && 0 <= g < plans@[p].len() && (plans@[p][g] matches Some(k) && steps
        <= k)
}

/// **Store `g` can serve a rule that judges `width` steps of a request at once**: if any plan has
/// the store, some plan keeps a state there after each of `width` steps. Only afterwards is it
/// known which of these steps counts, and the request goes on from that one.
pub closed spec fn wide_enough(plans: Ragged<Option<u32>>, width: u32, g: int) -> bool {
    (exists|q: int| keeps_steps(plans, 0, q, g)) ==> exists|p: int| keeps_steps(plans, width, p, g)
}

/// The stores of a session, and what every record did in each.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read its ghost fields"))]
pub struct StoresWithHistories<S: StoreDrivers> {
    drivers: S,
    /// By plan and store, how many units the plan writes there for each batched request. `None`:
    /// the plan does not have the store.
    keeps: Ragged<Option<u32>>,
    records: Ghost<Seq<CellHistory>>,
    recorded_actions: Ghost<Seq<Option<S::Actions>>>,
}

impl<S: StoreDrivers> StoresWithHistories<S> {
    /// The stores.
    pub closed spec fn drivers(&self) -> S {
        self.drivers
    }

    /// Which stores each plan has and how many units it writes there for each batched request, as
    /// verified startup found it. No call changes it.
    pub closed spec fn plans(&self) -> Ragged<Option<u32>> {
        self.keeps
    }

    /// The same for plan `plan` alone. A plan that verified startup did not list has no store.
    // verus-lint: allow(no-new-open-spec): one entry of a list
    pub open spec fn keeps(&self, plan: int) -> Seq<Option<u32>> {
        if 0 <= plan < self.plans()@.len() {
            self.plans()@[plan]
        } else {
            Seq::empty()
        }
    }

    /// The history of each store, in the order of the list.
    pub closed spec fn records(&self) -> Seq<CellHistory> {
        self.records@
    }

    /// The actions of each record, by its number.
    pub closed spec fn recorded_actions(&self) -> Seq<Option<S::Actions>> {
        self.recorded_actions@
    }

    /// Each store is at the end of its history, and the histories are what the actions of the
    /// records list.
    pub closed spec fn right(&self) -> bool {
        self.drivers.stand(self.records@) && tells::<S>(self.records@, self.recorded_actions@)
    }

    /// New stores, before the first record. `keeps`: by plan and store, how many units the plan
    /// writes there for each batched request, if it has the store.
    pub fn new(
        drivers: S,
        keeps: Ragged<Option<u32>>,
        Ghost(records): Ghost<Seq<CellHistory>>,
    ) -> (s: Self)
        requires
            drivers.stand(records),
            forall|g: int| 0 <= g < records.len() ==> (#[trigger] records[g]).records.len() == 0,
        ensures
            s.right() && s.recorded_actions().len() == 0,
            s.drivers() == drivers && s.records() == records && s.plans() == keeps,
    {
        proof {
            reveal(tells);
        }
        StoresWithHistories {
            drivers,
            keeps,
            records: Ghost(records),
            recorded_actions: Ghost(Seq::empty()),
        }
    }

    /// **The stores have at least the states `cells`, and the request slots tell them what the
    /// records do.** This is true of any `cells` if the library keeps no states.
    pub closed spec fn follows(&self, cells: CellContents) -> bool {
        self.drivers.follows(cells)
    }

    /// The actions start from the states `held` and leave `after`.
    pub closed spec fn made_from_request_slots(
        &self,
        actions: S::Actions,
        held: CellContents,
        after: CellContents,
    ) -> bool {
        self.drivers.made_from_request_slots(actions, held, after)
    }

    /// **The next record goes into every store**, which take its actions. `record`:
    /// the record's number, which is the number of records before it.
    pub fn submit(&mut self, actions: &S::Actions, record: u64)
        requires
            old(self).right() && old(self).drivers().takes(*actions),
            record < u64::MAX && record == old(self).recorded_actions().len(),
        ensures
            final(self).right() && final(self).recorded_actions() == old(
                self,
            ).recorded_actions().push(Some(*actions)),
            records_longer(old(self).records(), final(self).records()),
            final(self).drivers().units() == old(self).drivers().units() && final(self).plans()
                == old(self).plans(),
            forall|n: u64| #[trigger]
                final(self).drivers().frontiers_at_most(n) == old(self).drivers().frontiers_at_most(
                    n,
                ),
            forall|b: CellContents, c: CellContents| #[trigger]
                old(self).made_from_request_slots(*actions, b, c) ==> final(self).follows(c),
    {
        proof {
            self.drivers.lemma_lens(self.records@, *actions);
        }
        self.drivers.submit(actions, record, Ghost(self.records@));
        proof {
            lemma_tells_more::<S>(
                self.records@,
                self.recorded_actions@,
                Some(*actions),
                S::lists(*actions),
            );
            let was = self.records@;
            self.records@ = pushed(was, S::lists(*actions));
            self.recorded_actions@ = self.recorded_actions@.push(Some(*actions));
            assert(records_longer(was, self.records@)) by {
                reveal(records_longer);
                assert forall|g: int| 0 <= g < was.len() implies (#[trigger] self.records@[g]) == (
                CellHistory { records: self.records@[g].records, ..was[g] })
                    && was[g].records.is_prefix_of(self.records@[g].records) by {
                    assert(self.records@[g] == was[g].push(S::lists(*actions)[g]));
                }
            }
        }
    }

    /// Notes that the next `n` records touch no store. They are the load of the weights, or updates
    /// of a table.
    pub fn skip(&mut self, Ghost(n): Ghost<nat>)
        requires
            old(self).right(),
        ensures
            final(self).right() && final(self).drivers() == old(self).drivers()
                && final(self).plans() == old(self).plans(),
            final(self).recorded_actions() == old(self).recorded_actions() + skipped::<S>(n)
                && records_longer(old(self).records(), final(self).records()),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
            forall|r: S::Actions, b: CellContents, c: CellContents| #[trigger]
                old(self).made_from_request_slots(r, b, c) ==> final(self).made_from_request_slots(
                    r,
                    b,
                    c,
                ),
    {
        proof {
            self.lemma_skips(n);
            let (was, x) = (self.records@, self.after_skips(n));
            self.records@ = x.0;
            self.recorded_actions@ = x.1;
            assert(records_longer(was, x.0)) by {
                reveal(records_longer);
            }
        }
    }

    /// The histories and the list of actions after `n` records that touch no store.
    closed spec fn after_skips(&self, n: nat) -> (Seq<CellHistory>, Seq<Option<S::Actions>>) {
        (
            Seq::new(
                self.records@.len(),
                |g: int|
                    CellHistory {
                        records: self.records@[g].records + Seq::new(n, |j: int| untouched()),
                        ..self.records@[g]
                    },
            ),
            self.recorded_actions@ + skipped::<S>(n),
        )
    }

    proof fn lemma_skips(&self, n: nat)
        requires
            self.right(),
        ensures
            self.drivers.stand(self.after_skips(n).0) && tells::<S>(
                self.after_skips(n).0,
                self.after_skips(n).1,
            ),
        decreases n,
    {
        let (h, said) = self.after_skips(n);
        if n == 0 {
            assert forall|g: int| 0 <= g < h.len() implies #[trigger] h[g] == self.records@[g] by {
                assert(h[g].records =~= self.records@[g].records);
            }
            assert(h =~= self.records@ && said =~= self.recorded_actions@);
        } else {
            self.lemma_skips((n - 1) as nat);
            let (h1, said1) = self.after_skips((n - 1) as nat);
            let none = none_touched(h1.len());
            self.drivers.lemma_skipped(h1);
            lemma_tells_more::<S>(h1, said1, None, none);
            assert forall|g: int| 0 <= g < h.len() implies #[trigger] h[g] == pushed(
                h1,
                none,
            )[g] by {
                assert(h[g].records =~= h1[g].records.push(untouched()));
            }
            assert(h =~= pushed(h1, none));
            assert(said =~= said1.push(None));
        }
    }

    /// Every record below `n` has ended on every device.
    pub fn complete_records_below(&mut self, n: u64)
        requires
            old(self).right(),
            old(self).drivers().frontiers_at_most(n),
        ensures
            final(self).right() && final(self).recorded_actions() == old(self).recorded_actions()
                && final(self).records() == old(self).records(),
            final(self).drivers().units() == old(self).drivers().units() && final(self).plans()
                == old(self).plans(),
            forall|m: u64| n <= m ==> #[trigger] final(self).drivers().frontiers_at_most(m),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
            stores_waited(*old(self), *final(self)),
    {
        proof {
            reveal(stores_waited);
        }
        self.drivers.complete_records_below(n, Ghost(self.records@));
    }

    /// Each history has one entry for each record.
    pub proof fn lemma_records_len(&self)
        requires
            self.right(),
        ensures
            forall|g: int|
                0 <= g < self.records().len() ==> (#[trigger] self.records()[g]).records.len()
                    == self.recorded_actions().len(),
    {
        reveal(tells);
    }

    /// **Every record found what it read, in every store**, and entry `j` of each history is what
    /// the actions of record `j` list.
    pub proof fn lemma_found(&self)
        requires
            self.right(),
        ensures
            tells::<S>(self.records(), self.recorded_actions()),
            self.records().len() == S::overwrite_rules().len(),
            forall|g: int|
                0 <= g < self.records().len() ==> {
                    let h = #[trigger] self.records()[g];
                    all_found(h) && h.gone == ISet::<int>::empty() && h.overwrite_rule
                        == S::overwrite_rules()[g]
                },
    {
        self.drivers.lemma_found(self.records@);
    }
}

/// What the stores do for requests changes no history.
impl<S: RequestStores> StoresWithHistories<S> {
    /// What the stores told the kernels of each record, by store. There is nothing for a record
    /// that touched no store.
    pub closed spec fn words(&self) -> SaidWords {
        SaidWords {
            of: |k: int, g: int|
                {
                    let w = self.words_said(k);
                    if 0 <= k < self.recorded_actions().len() && 0 <= g < w.len() {
                        Some(w[g])
                    } else {
                        None
                    }
                },
            records: self.recorded_actions().len(),
        }
    }

    /// The words of record `k`, store by store.
    // verus-lint: allow(no-new-open-spec): one case split
    pub open spec fn words_said(&self, k: int) -> Seq<SpecUnitWords> {
        match self.recorded_actions()[k] {
            Some(x) => S::words_of(x),
            None => Seq::empty(),
        }
    }

    /// `words` has every record of the list, with what the stores said of it.
    pub proof fn lemma_words(&self, k: int)
        ensures
            self.words().len() == self.recorded_actions().len(),
            0 <= k < self.recorded_actions().len() ==> self.words().are(k, self.words_said(k)),
    {
        reveal(SaidWords::are);
    }

    /// When more records are added, what the stores said of an older one stays.
    pub proof fn lemma_words_grow(&self, later: &Self)
        requires
            self.recorded_actions().is_prefix_of(later.recorded_actions()),
        ensures
            SaidWords::grows(self.words(), later.words()),
    {
        reveal(SaidWords::grows);
        let (a, b) = (self.words(), later.words());
        assert forall|k: int, g: int| 0 <= k < a.len() implies #[trigger] b.get(k, g) == a.get(
            k,
            g,
        ) by {
            assert(self.recorded_actions()[k] == later.recorded_actions()[k]);
        }
    }

    /// `w` is what the stores said of record `j`, store by store.
    // verus-lint: allow(no-new-open-spec): one equation of a listed record
    pub open spec fn gave(&self, j: int, w: Seq<SpecUnitWords>) -> bool {
        0 <= j < self.recorded_actions().len() && (self.recorded_actions()[j] matches Some(x) && w
            == S::words_of(x))
    }

    /// The store that can hold the fewest requests, by its number in the library's list of its own
    /// kinds, and how many it can hold. `None`: no store sets a limit.
    pub fn places(&self) -> Option<(usize, u64)> {
        self.drivers.places(0)
    }

    /// Whether some plan keeps at least `steps` states for each batched request in store `g`.
    fn some_keeps(&self, steps: u32, g: usize) -> (b: bool)
        ensures
            b == exists|p: int| keeps_steps(self.plans(), steps, p, g as int),
    {
        let mut p: usize = 0;
        while p < self.keeps.rows()
            invariant
                p <= self.keeps@.len(),
                forall|q: int| 0 <= q < p ==> !keeps_steps(self.plans(), steps, q, g as int),
            decreases self.keeps@.len() - p,
        {
            let keeps = self.keeps.row(p);
            if g < keeps.len() {
                if let Some(k) = keeps[g] {
                    if steps <= k {
                        assert(keeps_steps(self.plans(), steps, p as int, g as int));
                        return true;
                    }
                }
            }
            p += 1;
        }
        false
    }

    /// **The first store that cannot serve a rule that judges `width` steps at once**
    /// (`wide_enough`), by its number in the library's list of its own kinds.
    ///
    /// Each store is looked at by itself, which is enough if a library has one such store. With two
    /// of them, a batched request needs one plan that keeps each of its steps in both
    /// (`keeps_each`), and verified startup would have to look for such a plan.
    pub fn first_narrow(&self, width: u32) -> (r: Option<usize>)
        ensures
            r matches Some(g) ==> !wide_enough(self.plans(), width, g as int),
            r is None ==> forall|g: int| #[trigger] wide_enough(self.plans(), width, g),
    {
        let mut p: usize = 0;
        while p < self.keeps.rows()
            invariant
                p <= self.keeps@.len(),
                forall|q: int, g: int|
                    0 <= q < p && #[trigger] keeps_steps(self.plans(), 0, q, g) ==> wide_enough(
                        self.plans(),
                        width,
                        g,
                    ),
            decreases self.keeps@.len() - p,
        {
            let keeps = self.keeps.row(p);
            let mut g: usize = 0;
            while g < keeps.len()
                invariant
                    p < self.keeps@.len() && keeps@ == self.plans()@[p as int] && g <= keeps@.len(),
                    forall|i: int|
                        0 <= i < g && #[trigger] keeps_steps(self.plans(), 0, p as int, i)
                            ==> wide_enough(self.plans(), width, i),
                decreases keeps@.len() - g,
            {
                if keeps[g].is_some() && !self.some_keeps(width, g) {
                    assert(keeps_steps(self.plans(), 0, p as int, g as int));
                    return Some(g);
                }
                g += 1;
            }
            p += 1;
        }
        None
    }

    /// How many units plan `plan` writes for each batched request, in the first store that it has.
    /// `None`: it has no store. Nothing is proved of the number, because it is checked again when
    /// actions are made with it (`actions_for_request_slots`).
    pub fn states_a_request(&self, plan: usize) -> (k: Option<u32>)
        ensures
            k is None == keeps_none(self.keeps(plan as int)),
    {
        proof {
            reveal(keeps_none);
        }
        if plan >= self.keeps.rows() {
            return None;
        }
        let keeps: &[Option<u32>] = self.keeps.row(plan);
        let mut g: usize = 0;
        while g < keeps.len()
            invariant
                g <= keeps@.len() && keeps@ == self.keeps(plan as int) && forall|i: int|
                    0 <= i < g ==> (#[trigger] keeps@[i]) is None,
            decreases keeps@.len() - g,
        {
            if keeps[g].is_some() {
                proof {
                    reveal(keeps_none);
                    assert(self.keeps(plan as int)[g as int] is Some);
                }
                return keeps[g];
            }
            g += 1;
        }
        None
    }

    /// Some plan keeps something in a store of the library.
    pub closed spec fn some_plan_has_a_store(self) -> bool {
        any_store_kept(self.plans())
    }

    /// `some_plan_has_a_store`, computed.
    pub fn has_a_store(&self) -> (b: bool)
        ensures
            b == self.some_plan_has_a_store(),
    {
        let mut p: usize = 0;
        while p < self.keeps.rows()
            invariant
                p <= self.keeps@.len(),
                forall|q: int| 0 <= q < p ==> keeps_none(#[trigger] self.plans()@[q]),
            decreases self.keeps@.len() - p,
        {
            if self.states_a_request(p).is_some() {
                assert(!keeps_none(self.plans()@[p as int]));
                return true;
            }
            p += 1;
        }
        false
    }

    /// In how many stores plan `plan` keeps states. The request slots have the units of only one
    /// store, so for a plan with more there are no words for the others
    /// (`actions_for_request_slots`). Nothing is proved of the number.
    pub fn state_stores(&self, plan: usize) -> (n: usize) {
        if plan >= self.keeps.rows() {
            return 0;
        }
        let keeps: &[Option<u32>] = self.keeps.row(plan);
        let (mut n, mut g): (usize, usize) = (0, 0);
        while g < keeps.len()
            invariant
                n <= g <= keeps@.len(),
            decreases keeps@.len() - g,
        {
            if keeps[g].is_some() {
                n += 1;
            }
            g += 1;
        }
        n
    }

    /// **A store that some plan has and plan `plan` does not**, by its number. A record of `plan`
    /// would leave nothing there, and a later record of its requests under the other plan would not
    /// find the step that it goes on from. Nothing is proved of the answer.
    pub fn store_lacking(&self, plan: usize) -> (store: Option<usize>) {
        let mut p: usize = 0;
        while p < self.keeps.rows()
            invariant
                p <= self.keeps@.len(),
            decreases self.keeps@.len() - p,
        {
            let other: &[Option<u32>] = self.keeps.row(p);
            let mut g: usize = 0;
            while g < other.len()
                invariant
                    g <= other@.len() && p < self.keeps@.len(),
                decreases other@.len() - g,
            {
                if other[g].is_some() {
                    let there = plan < self.keeps.rows() && {
                        let own: &[Option<u32>] = self.keeps.row(plan);
                        g < own.len() && own[g].is_some()
                    };
                    if !there {
                        return Some(g);
                    }
                }
                g += 1;
            }
            p += 1;
        }
        None
    }

    /// Some store that a plan has offers its units to the request slots.
    pub closed spec fn some_offers_units(&self) -> bool {
        self.drivers.some_offers_units()
    }

    /// `some_offers_units`, computed.
    pub fn does_some_offer_units(&self) -> (ok: bool)
        ensures
            ok == self.some_offers_units(),
    {
        self.drivers.offered_units().is_some()
    }

    /// Every store hands its units over to the request slots, or did.
    pub closed spec fn hands_units_over(&self) -> bool {
        self.drivers.supports_request_slots()
    }

    /// `hands_units_over`, computed. `false`: a store has its own.
    pub fn units_go_to_request_slots(&self) -> (b: bool)
        ensures
            b == self.hands_units_over(),
    {
        self.drivers.can_use_request_slots()
    }

    /// **Whether plan `plan` keeps a state after each of `steps` steps of a batched request**, in
    /// every store that it has.
    pub fn keeps_each(&self, plan: usize, steps: usize) -> (b: bool)
        ensures
            b == forall|g: int|
                0 <= g < self.keeps(plan as int).len() ==> ((#[trigger] self.keeps(
                    plan as int,
                )[g]) matches Some(k) ==> steps <= k),
    {
        let keeps: &[Option<u32>] = if plan < self.keeps.rows() {
            self.keeps.row(plan)
        } else {
            &[]
        };
        assert(keeps@ =~= self.keeps(plan as int));
        let mut g: usize = 0;
        while g < keeps.len()
            invariant
                g <= keeps@.len() && keeps@ == self.keeps(plan as int),
                forall|i: int|
                    0 <= i < g ==> ((#[trigger] keeps@[i]) matches Some(k) ==> steps <= k),
            decreases keeps@.len() - g,
        {
            if let Some(k) = keeps[g] {
                if steps > k as usize {
                    return false;
                }
            }
            g += 1;
        }
        true
    }

    /// **No record was sent**: the histories, the actions of the records and the plans are as in
    /// `was`, and so are the units of each store. Only the places of requests, or who has the
    /// units, may have changed.
    // verus-lint: allow(no-new-open-spec): the plain facts that four contracts repeat
    pub open spec fn only_places_changed(self, was: Self) -> bool {
        &&& self.right() && self.records() == was.records() && self.recorded_actions()
            == was.recorded_actions()
        &&& self.drivers().units() == was.drivers().units() && self.plans() == was.plans()
        &&& self.some_plan_has_a_store() == was.some_plan_has_a_store()
    }

    /// Every store has a place for one more request.
    pub closed spec fn room(&self) -> bool {
        self.drivers.room()
    }

    /// `room`, computed. **Asked before the request is let in**, since it gets its number only
    /// then.
    pub fn has_room(&self) -> (ok: bool)
        requires
            self.right(),
        ensures
            ok == self.room(),
    {
        self.drivers.has_room(Ghost(self.records@))
    }

    /// Lets a request into every store, under the number that it has got.
    pub fn enter(&mut self, request: u64)
        requires
            old(self).right() && old(self).room(),
        ensures
            final(self).only_places_changed(*old(self)),
            forall|n: u64| #[trigger]
                final(self).drivers().frontiers_at_most(n) == old(self).drivers().frontiers_at_most(
                    n,
                ),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
    {
        self.drivers.enter(request, Ghost(self.records@));
    }

    /// The request leaves every store.
    pub fn leave(&mut self, request: u64)
        requires
            old(self).right(),
        ensures
            final(self).only_places_changed(*old(self)),
            forall|n: u64| #[trigger]
                final(self).drivers().frontiers_at_most(n) == old(self).drivers().frontiers_at_most(
                    n,
                ),
            forall|c: CellContents| #[trigger] old(self).follows(c) ==> final(self).follows(c),
    {
        self.drivers.leave(request, Ghost(self.records@));
    }

    /// If the stores follow the states `a`, they also follow any part of them. This covers every
    /// change of the units except a launch.
    pub proof fn lemma_follows(&self, a: CellContents, b: CellContents)
        requires
            self.follows(a) && no_steps_added(a, b),
        ensures
            self.follows(b),
    {
        self.drivers.lemma_follows(a, b);
    }

    /// **Unit `unit` is one of store `g`'s, and what that store holds, by its history, is at least
    /// the states `cells`** (`RequestStore::has_unit`).
    pub fn has_unit(&self, g: usize, unit: u32, Ghost(cells): Ghost<CellContents>) -> (ok: bool)
        requires
            self.right() && self.follows(cells),
        ensures
            ok ==> {
                &&& g < self.records().len() && g < self.drivers().units().len() && unit
                    < self.drivers().units()[g as int]
                &&& exists|held: CellContents| #[trigger]
                    held_ok(self.records()[g as int], held) && no_steps_added(held, cells)
            },
    {
        let ok = self.drivers.has_unit(g, unit, Ghost(cells), Ghost(self.records@));
        proof {
            if ok {
                self.lemma_shown(g as int, cells);
            }
        }
        ok
    }

    /// Restates what a store says of the histories that it was given for the public name of the
    /// same histories, `records`.
    proof fn lemma_shown(&self, g: int, cells: CellContents)
        requires
            exists|held: CellContents| #[trigger]
                held_ok(self.records@[g], held) && no_steps_added(held, cells),
        ensures
            exists|held: CellContents| #[trigger]
                held_ok(self.records()[g], held) && no_steps_added(held, cells),
    {
        let held = choose|held: CellContents| #[trigger]
            held_ok(self.records@[g], held) && no_steps_added(held, cells);
        assert(held_ok(self.records()[g], held) && no_steps_added(held, cells));
    }

    /// A record can bring a state back into store `to`, and no plan has any other store
    /// (`RequestStores::accepts_restore_into`).
    pub closed spec fn accepts_restore_into(&self, to: usize) -> bool {
        self.drivers.accepts_restore_into(Some(to))
    }

    /// Whether `accepts_restore_into` holds and store `to` has at least `units` units. **This is
    /// asked before anything moves**, and changes nothing.
    pub fn can_restore(&self, to: usize, units: usize) -> (ok: bool)
        requires
            self.right(),
        ensures
            ok ==> self.accepts_restore_into(to) && to < self.drivers().units().len() && units
                <= self.drivers().units()[to as int],
    {
        self.drivers.can_restore(Some(to), units, Ghost(self.records@))
    }

    /// **The actions of a record that brings the state after step `step` back into unit `unit` of
    /// store `to`**, for `submit`. This cannot fail. `held`: what the units hold before the record,
    /// as the request slots have it. That unit is empty there.
    pub fn restore_actions(
        &self,
        to: usize,
        unit: u32,
        step: u64,
        Ghost(held): Ghost<CellContents>,
    ) -> (r: S::Actions)
        requires
            self.right() && self.accepts_restore_into(to) && self.follows(held) && held(
                unit_of(unit as int),
            ) is None && 0 < unit,
        ensures
            self.drivers().takes(r) && self.made_from_request_slots(
                r,
                held,
                held_back(held, unit as int, step),
            ),
            restores_one_state::<S>(
                r,
                self.drivers().units(),
                RestoredStateAt { store: to as int, unit: unit as int, step: step as nat },
            ),
    {
        let r = self.drivers.restore_actions(
            Some(to),
            unit,
            step,
            Ghost(held),
            Ghost(held_back(held, unit as int, step)),
        );
        proof {
            self.drivers.lemma_lens(self.records@, r);
            reveal(restores_one_state);
        }
        r
    }

    /// **How many units of the states the request slots can take over**: the number of units, the
    /// most states that a plan keeps for one batched request, and how many units a record may take
    /// beside the one of each request. `None`: the model keeps no states. This has to be asked
    /// before `use_request_slots`, while the store still says how many requests it can hold.
    pub fn request_slot_units(&self) -> (r: Option<(usize, usize, usize)>)
        requires
            self.right(),
        ensures
            r matches Some(x) ==> x.0 > 0,
    {
        let units = match self.drivers.offered_units() {
            Some(n) if n > 0 => n,
            _ => return None,
        };
        let held = match self.drivers.places(0) {
            Some(p) if p.1 < units as u64 => p.1 as usize,
            _ => units,
        };
        let mut most: u32 = 0;
        let mut p: usize = 0;
        while p < self.keeps.rows()
            invariant
                p <= self.keeps@.len(),
            decreases self.keeps@.len() - p,
        {
            if let Some(k) = self.states_a_request(p) {
                if most < k {
                    most = k;
                }
            }
            p += 1;
        }
        Some((units, most as usize, (units - 1).saturating_sub(held)))
    }

    /// **From here on the request slots have the units of every store**, and nothing is in them.
    /// This is allowed only before the first record that touches a store, because the request slots
    /// would not know what such a record left. `false`: one store always finds its units itself.
    /// Then all stores are as they were, and the request slots do not get the units.
    pub fn use_request_slots(&mut self) -> (ok: bool)
        requires
            old(self).right() && forall|j: int|
                0 <= j < old(self).recorded_actions().len() ==> #[trigger] old(
                    self,
                ).recorded_actions()[j] is None,
        ensures
            final(self).only_places_changed(*old(self)),
            forall|n: u64| #[trigger]
                final(self).drivers().frontiers_at_most(n) == old(self).drivers().frontiers_at_most(
                    n,
                ),
            ok == old(self).hands_units_over(),
            ok ==> final(self).follows(|c: StoreCell| None),
            !ok ==> *final(self) == *old(self),
    {
        if !self.drivers.can_use_request_slots() {
            return false;
        }
        self.drivers.use_request_slots(Ghost(self.records@));
        true
    }

    /// **The actions of a record at the request slots**, from what their units say, for a plan that
    /// writes `keeps` units for each batched request. The stores are only asked whether they have
    /// these units. `None`: plan `plan` does not have the store of states, writes another number of
    /// units, or has two such stores, or a word names no unit of the store.
    pub fn actions_for_request_slots(
        &self,
        said: RequestStateWords,
        plan: usize,
        keeps: u32,
        Ghost(a): Ghost<RequestStateTransition>,
    ) -> (r: Option<S::Actions>)
        requires
            self.right() && self.follows(a.held),
            words_match_transition(said.said(), a, keeps as int),
        ensures
            r matches Some(x) ==> {
                &&& self.drivers().takes(x) && self.made_from_request_slots(x, a.held, a.after)
                &&& batch_named::<S>(x, a.batch, self.keeps(plan as int), self.drivers().units())
                &&& all_keep(self.keeps(plan as int), keeps) && words_match_request_slots(
                    S::words_of(x),
                    self.keeps(plan as int),
                    0,
                    Some(said),
                )
            },
    {
        let list: &[Option<u32>] = if plan < self.keeps.rows() {
            self.keeps.row(plan)
        } else {
            &[]
        };
        assert(list@ =~= self.keeps(plan as int));
        let mut g: usize = 0;
        while g < list.len()
            invariant
                g <= list@.len() && forall|i: int|
                    0 <= i < g ==> ((#[trigger] list@[i]) matches Some(k) ==> k == keeps),
            decreases list@.len() - g,
        {
            if let Some(k) = list[g] {
                if k != keeps {
                    return None;
                }
            }
            g += 1;
        }
        proof {
            reveal(words_match_transitions);
            reveal(all_keep);
        }
        let r = self.drivers.actions_for_request_slots(
            Some(said),
            (list, 0),
            Ghost(a),
            Ghost(self.records@),
        );
        proof {
            if r is Some {
                self.drivers.lemma_lens(self.records@, r->0);
            }
            reveal(batch_named);
        }
        r
    }

    /// **The actions for a batch in every store that plan `plan` has**, and none in the others, or
    /// `None` if one store cannot serve the batch. They can be given to `submit`, also after a wait
    /// (`stores_waited`).
    pub fn actions(&self, batch: &Batch, whose: &[RequestAndLastStep], plan: usize) -> (r: Option<
        S::Actions,
    >)
        requires
            self.right() && batch.wf() && last_steps_match(batch.den(), whose@),
        ensures
            r matches Some(x) ==> self.drivers().takes(x) && batch_named::<S>(
                x,
                batch.den(),
                self.keeps(plan as int),
                self.drivers().units(),
            ),
            r matches Some(x) ==> own_units_apart::<S>(
                x,
                self.keeps(plan as int),
                *batch,
                self.drivers().units(),
            ),
    {
        let keeps: &[Option<u32>] = if plan < self.keeps.rows() {
            self.keeps.row(plan)
        } else {
            &[]
        };
        assert(keeps@ =~= self.keeps(plan as int));
        let r = self.drivers.actions(batch, whose, (keeps, 0), Ghost(self.records@));
        proof {
            if r is Some {
                self.drivers.lemma_lens(self.records@, r->0);
            }
            reveal(batch_named);
            reveal(own_units_apart);
        }
        r
    }

    /// **How many units the store of plan `plan` has, where the stores give them out**, and the
    /// plan writes one for each batched request. 0: it has no store, writes another number, or has
    /// two stores of different sizes, and nothing is promised of the units.
    pub fn managed_units(&self, plan: usize) -> (n: usize)
        ensures
            n > 0 ==> each_has_units(self.keeps(plan as int), self.drivers().units(), n as nat),
    {
        proof {
            reveal(each_has_units);
        }
        if plan >= self.keeps.rows() {
            return 0;
        }
        let keeps: &[Option<u32>] = self.keeps.row(plan);
        let (mut n, mut g): (usize, usize) = (0, 0);
        while g < keeps.len()
            invariant
                g <= keeps@.len() && keeps@ == self.keeps(plan as int),
                forall|i: int|
                    0 <= i < g && (#[trigger] keeps@[i]) is Some ==> n > 0 && keeps@[i] == Some(
                        1u32,
                    ) && i < self.drivers().units().len() && self.drivers().units()[i] == n,
            decreases keeps@.len() - g,
        {
            if let Some(k) = keeps[g] {
                let units = self.drivers.unit_total(g);
                if k != 1 || units == 0 || n > 0 && units != n {
                    return 0;
                }
                n = units;
            }
            g += 1;
        }
        proof {
            reveal(each_has_units);
        }
        n
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::StoresWithHistories;
    use coral_collections::ragged::Ragged;
    use vstd::prelude::Ghost;

    /// Stores with these numbers of units for each plan. The answers under test depend on these
    /// numbers alone.
    fn kept(plans: &[&[Option<u32>]]) -> StoresWithHistories<()> {
        StoresWithHistories::new((), Ragged::from_rows(plans), Ghost::assume_new())
    }

    /// A rule that judges four steps needs, for each store, one plan that keeps four states for
    /// each batched request. Another plan may keep one, and a store that no plan has is no
    /// obstacle.
    #[test]
    fn a_store_that_no_plan_keeps_wide_enough_is_named() {
        let (one, four) = (Some(1), Some(4));
        assert_eq!(kept(&[]).first_narrow(4), None);
        assert_eq!(
            kept(&[&[], &[None, None]]).first_narrow(4),
            None,
            "no plan has a store"
        );
        assert_eq!(
            kept(&[&[one], &[None]]).first_narrow(1),
            None,
            "a rule of one step"
        );
        assert_eq!(kept(&[&[one], &[one]]).first_narrow(2), Some(0));
        assert_eq!(kept(&[&[one], &[four]]).first_narrow(4), None);
        assert_eq!(
            kept(&[&[four], &[one]]).first_narrow(4),
            None,
            "in either order"
        );
        assert_eq!(
            kept(&[&[one], &[Some(3)]]).first_narrow(4),
            Some(0),
            "one state too few"
        );
        assert_eq!(
            kept(&[&[one, one], &[four, None]]).first_narrow(4),
            Some(1),
            "the second store alone"
        );
    }

    /// A batched request goes to a plan that keeps a state after each of its steps, in every store
    /// that the plan has.
    #[test]
    fn a_plan_keeps_each_step_of_a_row_or_not() {
        let stores = kept(&[&[Some(1)], &[Some(4)], &[Some(4), Some(2)], &[None]]);
        let most = |plan| {
            (0..=5)
                .take_while(|steps| stores.keeps_each(plan, *steps))
                .count()
                - 1
        };
        assert_eq!([0, 1, 2].map(most), [1, 4, 2]);
        assert!(
            stores.keeps_each(3, 99) && stores.keeps_each(9, 99),
            "a plan without a store loses nothing"
        );
    }

    /// The request slots have the units of one store. So a plan with states in two stores must be
    /// told from one with states in a single store, whichever store that is.
    #[test]
    fn a_plan_says_in_how_many_stores_it_keeps_states() {
        let stores = kept(&[
            &[],
            &[None, None],
            &[Some(1)],
            &[None, Some(4)],
            &[Some(1), None, Some(1)],
        ]);
        assert_eq!(
            [0, 1, 2, 3, 4, 9].map(|plan| stores.state_stores(plan)),
            [0, 0, 1, 1, 2, 0]
        );
    }

    /// Each plan that runs steps needs every store that any plan has: also where both have one
    /// store, and not the same.
    #[test]
    fn a_plan_that_lacks_a_store_of_another_is_told() {
        let lacks = |plans: &[&[Option<u32>]]| {
            let stores = kept(plans);
            (0..=plans.len())
                .map(|plan| stores.store_lacking(plan))
                .collect::<Vec<_>>()
        };
        let one = Some(1);
        assert_eq!(lacks(&[&[], &[None]]), [None; 3], "no store at all");
        assert_eq!(lacks(&[&[one], &[Some(4)]]), [None, None, Some(0)]);
        assert_eq!(lacks(&[&[one], &[None]]), [None, Some(0), Some(0)]);
        assert_eq!(
            lacks(&[&[one, None], &[None, one]]),
            [Some(1), Some(0), Some(0)],
            "one store each, and not the same"
        );
    }
}
