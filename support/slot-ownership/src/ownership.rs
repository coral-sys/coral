//! **Leases that carry the value**: one ghost authority (`SlotOwnership`) for every region of a
//! session's memory, the leases it hands out (`SlotLease`, held in a `SlotLeases`), and the log of
//! what each launch read and left (`LaunchRecord`).
//!
//! A region has one of three kinds of lease at a time:
//! - `Free(g)`, the only lease: nobody holds a value of `g`. Its `since` is the last launch that
//!   can have used `g`: the newest when `g` became free, in device memory; 0 for a host place,
//!   which no launch uses (`lend` lends device regions alone). `g` is given out again (`acquire`)
//!   once that launch completed. A copy that used a host place holds its lease until the copy
//!   ended.
//! - `Writing(g)`, the only lease: its value is what `g` holds in the order of the step queue. A
//!   launch may write it (`lend`), its holder may forget a part of it (`forget`), never invent one.
//! - `ReadShare(id)`, one of several: its value is read from the lease. When the last share comes
//!   back the region is `Free` (`release_share`).
//!
//! **A value changes hands at the launch, in the order of the queue**, not at the completion:
//! `lend` gives the launch's new value to the `Writing` lease at once, so the next launch reads it
//! while both are in flight. The session records each launch by its number (`record_launch`) and
//! gets the one `LaunchTicket` that lets the stores lend to it. Only work on another queue
//! (`AsyncTransferPin`) waits for the last writer to complete, and it ends only once the session
//! saw it end (`mark_transfer_complete`).
//!
//! **What happened is the log**: each `lend`, and each good end of a transfer, appends one record,
//! filled from the leases that were lent. The theorem has two parts: every record read, in each
//! region, a value that the last record before it that wrote there left (or a part of it), from an
//! earlier launch (`lemma_read_from_last_writer`); and no two records of one launch meet in a
//! region that one of them writes (`lemma_launch_apart`). And the log is in the queue's order,
//! region by region (`lemma_log_ordered`).
use crate::value::{SlotRegion, RegionValue};
use vstd::prelude::*;
use vstd::resource::map::{GhostMapAuth, GhostSubmap};
use vstd::resource::Loc;

pub use key::{LeaseKey, TransferState};

mod key {
    #![allow(
        missing_docs,
        reason = "Verus generates undocumented accessors for variants that carry data"
    )]
    use crate::value::SlotRegion;
    use vstd::prelude::*;

    verus! {

/// The name of a lease: its kind, and its region or (of a share) its number.
pub ghost enum LeaseKey {
    /// The only lease of a region that nobody holds a value of.
    Free(SlotRegion),
    /// The only lease of a region whose holder may have it written.
    Writing(SlotRegion),
    /// One of several leases of a region that nobody writes; the number tells them apart.
    ReadShare(nat),
}

/// **The state of a transfer on another queue**, by its number: it began and was not yet seen to
/// end, or it was seen to end, with whether it succeeded.
pub ghost enum TransferState {
    /// Began (`AsyncTransferPin::begin`), not yet seen to end.
    Open,
    /// Seen to end on its queue (`mark_transfer_complete`); `true` if it succeeded.
    Done(bool),
}

} // verus!
}

verus! {

/// What one lease says. Its fields are read through its spec functions alone.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub ghost struct SlotLease<V> {
    region: SlotRegion,
    value: V,
    stamp: nat,
    lent_at: nat,
}

impl<V> SlotLease<V> {
    /// The region the lease is of.
    pub closed spec fn region(self) -> SlotRegion {
        self.region
    }

    /// Of a `Writing` lease or a share: what the region holds, in the order of the step queue.
    pub closed spec fn value(self) -> V {
        self.value
    }

    /// Of a `Free` lease: the last launch that can have used the region (0 for a host place, which
    /// no launch uses); the region may be given out again once it completed.
    pub closed spec fn since(self) -> nat {
        self.stamp
    }

    /// Of a `Writing` lease or a share: the launch that last wrote the region (0: none since it was
    /// given out, or work on another queue that had ended).
    pub closed spec fn written_at(self) -> nat {
        self.stamp
    }

    /// Of a `Writing` lease: the last launch it was lent to. Of a `Free` lease: the newest launch
    /// when it was made or, of the region a transfer fills, when the last transfer to fill it
    /// began.
    pub closed spec fn lent_at(self) -> nat {
        self.lent_at
    }

    /// The same lease with `lent_at` set to `at`.
    pub(crate) closed spec fn with_lent_at(self, at: nat) -> SlotLease<V> {
        SlotLease { lent_at: at, ..self }
    }

    /// What `with_lent_at` keeps and changes.
    pub(crate) proof fn lemma_with_lent_at(self, at: nat)
        ensures
            self.with_lent_at(at).region() == self.region() && self.with_lent_at(at).value()
                == self.value() && self.with_lent_at(at).since() == self.since(),
            self.with_lent_at(at).lent_at() == at,
            self.with_lent_at(at).with_lent_at(self.lent_at()) == self,
    {
    }
}

/// **What one launch read and left**, appended when a store lends its leases to the launch. `lent`:
/// the leases, as they were. `written`: the new value of each region it wrote. A transfer on
/// another queue appends one too, with `launch` 0.
pub ghost struct LaunchRecord<V> {
    /// The launch it belongs to (several records may belong to one); 0 for a transfer.
    pub launch: nat,
    /// Of a transfer (`launch` 0): its number, by which the session marked it complete.
    pub transfer: nat,
    /// Of a transfer (`launch` 0): the newest launch number when it began
    /// (`AsyncTransferPin::begin`); 0 for a launch.
    pub begun: nat,
    /// The leases lent, as they were before the launch.
    pub lent: Map<LeaseKey, SlotLease<V>>,
    /// The value each written region holds after it.
    pub written: Map<SlotRegion, V>,
}

/// **Where a record stands in the step queue's order**: its launch, or of a transfer, the newest
/// launch when it began.
pub open spec fn place<V>(rec: LaunchRecord<V>) -> nat {
    if rec.launch > 0 {
        rec.launch
    } else {
        rec.begun
    }
}

/// The leases lent include one of region `g`.
pub closed spec fn lends_region<V>(lent: Map<LeaseKey, SlotLease<V>>, g: SlotRegion) -> bool {
    exists|t: LeaseKey| #[trigger] lent.contains_key(t) && lent[t].region() == g
}

/// A lease lent is one of its region: the way into `lends_region` from outside this module.
pub proof fn lemma_lends_region<V>(lent: Map<LeaseKey, SlotLease<V>>, t: LeaseKey)
    requires
        lent.contains_key(t),
    ensures
        lends_region(lent, lent[t].region()),
{
}

/// Some record of launch `launch` was lent a lease of region `g`.
pub closed spec fn lent_in<V>(log: Seq<LaunchRecord<V>>, launch: nat, g: SlotRegion) -> bool {
    exists|j: int|
        0 <= j < log.len() && log[j].launch == launch && #[trigger] lends_region(log[j].lent, g)
}

/// Some record of launch `launch` wrote region `g`.
pub closed spec fn written_in<V>(log: Seq<LaunchRecord<V>>, launch: nat, g: SlotRegion) -> bool {
    exists|j: int|
        0 <= j < log.len() && log[j].launch == launch && #[trigger] log[j].written.contains_key(g)
}

/// Record `j` is the last one before record `k` that wrote region `g`.
pub closed spec fn wrote_last<V>(log: Seq<LaunchRecord<V>>, k: int, g: SlotRegion, j: int) -> bool {
    &&& 0 <= j < k <= log.len()
    &&& log[j].written.contains_key(g)
    &&& forall|m: int| j < m < k ==> !(#[trigger] log[m].written.contains_key(g))
}

/// **Record `k` read value `v` in region `g`, and that value was left there**: by the last record
/// before it that wrote `g`, of which `v` keeps a part, and in an earlier launch (or record `k` is
/// a transfer, which starts only once that launch completed); or `v` is a part of nothing (`g` was
/// given out anew and not written since).
#[verifier::opaque]
pub open spec fn read_from_last_writer<V: RegionValue>(
    log: Seq<LaunchRecord<V>>,
    k: int,
    g: SlotRegion,
    v: V,
) -> bool {
    ||| v.within(V::empty())
    ||| exists|j: int| #[trigger]
        wrote_last(log, k, g, j) && v.within(log[j].written[g]) && (log[k].launch == 0
            || log[j].launch < log[k].launch)
}

/// **No two records of one launch meet in a region that one of them writes**: a region that a
/// record writes was lent to no other record of its launch, before or after it.
#[verifier::opaque]
pub open spec fn launch_apart<V>(log: Seq<LaunchRecord<V>>) -> bool {
    forall|j: int, k: int, g: SlotRegion|
        0 <= j < log.len() && 0 <= k < log.len() && j != k && log[j].launch == log[k].launch
            && log[k].launch > 0 && #[trigger] log[k].written.contains_key(g)
            ==> !#[trigger] lends_region(log[j].lent, g)
}

/// **The log is in the queue's order, region by region**: a record that writes region `g` stands
/// no earlier than every record before it that wrote `g` or was lent a lease of it.
#[verifier::opaque]
pub open spec fn log_ordered<V>(log: Seq<LaunchRecord<V>>) -> bool {
    forall|a: int, b: int, g: SlotRegion|
        #![trigger log[a].written.contains_key(g), log[b].written.contains_key(g)]
        #![trigger lends_region(log[a].lent, g), log[b].written.contains_key(g)]
        0 <= a < b < log.len() && (log[a].written.contains_key(g) || lends_region(log[a].lent, g))
            && log[b].written.contains_key(g) ==> place(log[a]) <= place(log[b])
}

/// The shares of region `g` among the leases `m`.
pub open spec fn shares_in<V>(m: Map<LeaseKey, SlotLease<V>>, g: SlotRegion) -> Set<LeaseKey> {
    m.dom().filter(|k: LeaseKey| k is ReadShare && m[k].region() == g)
}

/// Every lease that record `k` was lent read a value that was left there, and a launch writes only
/// regions it was lent, all in device memory: no launch uses a host place.
spec fn record_ok<V: RegionValue>(log: Seq<LaunchRecord<V>>, k: int) -> bool {
    &&& forall|t: LeaseKey| #[trigger]
        log[k].lent.contains_key(t) ==> read_from_last_writer(
            log,
            k,
            log[k].lent[t].region,
            log[k].lent[t].value,
        )
    &&& log[k].launch > 0 ==> forall|g: SlotRegion| #[trigger]
        log[k].written.contains_key(g) ==> lends_region(log[k].lent, g)
    &&& log[k].launch > 0 ==> forall|t: LeaseKey| #[trigger]
        log[k].lent.contains_key(t) ==> log[k].lent[t].region.on_device()
}

/// The one tie between a lease and the log: its value is a part of what the last writer of its
/// region left (or of nothing), and that writer's launch is no later than the lease's stamp.
spec fn lease_traced<V: RegionValue>(
    log: Seq<LaunchRecord<V>>,
    g: SlotRegion,
    v: V,
    stamp: nat,
) -> bool {
    ||| v.within(V::empty())
    ||| exists|j: int| #[trigger]
        wrote_last(log, log.len() as int, g, j) && v.within(log[j].written[g]) && log[j].launch
            <= stamp
}

/// A transfer's record was appended only after the session marked the transfer complete, and
/// successful.
spec fn transfer_marked<V>(
    log: Seq<LaunchRecord<V>>,
    transfers: Map<nat, TransferState>,
    k: int,
) -> bool {
    log[k].launch == 0 ==> transfers.contains_key(log[k].transfer) && transfers[log[k].transfer]
        == TransferState::Done(true)
}

/// The transfers of `transfers` that were seen to end, with their outcome: the part of the
/// transfers' state that only the device's completion evidence changes.
pub open spec fn transfers_ended(transfers: Map<nat, TransferState>) -> Map<nat, TransferState> {
    transfers.restrict(transfers.dom().filter(|id: nat| transfers[id] is Done))
}

/// Every record that lent a lease of region `g` or wrote it stands no later than `stamp`. Of a
/// `Free` lease: its `free_tie`.
#[verifier::opaque]
spec fn lent_before<V>(log: Seq<LaunchRecord<V>>, g: SlotRegion, stamp: nat) -> bool {
    forall|j: int|
        #![trigger lends_region(log[j].lent, g)]
        #![trigger log[j].written.contains_key(g)]
        0 <= j < log.len() && (lends_region(log[j].lent, g) || log[j].written.contains_key(g))
            ==> place(log[j]) <= stamp
}

/// **What a `Free` lease bounds its region's records by** (`lent_before`): in device memory, its
/// `since`, so the region is given out again only once they all completed; of a host place, which
/// no launch uses, the newest launch when the lease was made or the last transfer to fill it began
/// (`lent_at`), so a transfer that fills it stands after them all.
#[verifier::opaque]
spec fn free_tie<V>(l: SlotLease<V>) -> nat {
    if l.region.on_device() {
        l.stamp
    } else {
        l.lent_at
    }
}

/// The launch of a record that was lent a lease of a `Free` lease's region is no later than its
/// `since`: in device memory by its tie to the log, and no launch uses a host place.
proof fn lemma_lent_before_at<V: RegionValue>(log: Seq<LaunchRecord<V>>, l: SlotLease<V>, j: int)
    requires
        lent_before(log, l.region, free_tie(l)),
        0 <= j < log.len() && lends_region(log[j].lent, l.region) && record_ok(log, j),
    ensures
        log[j].launch <= l.stamp,
{
    reveal(lent_before);
    reveal(free_tie);
    if log[j].launch > 0 {
        let t = choose|t: LeaseKey| #[trigger]
            log[j].lent.contains_key(t) && log[j].lent[t].region() == l.region;
        assert(l.region.on_device());
    }
}

/// One record that lent or wrote `g` stands no later than the stamp.
proof fn lemma_lent_before_place<V>(log: Seq<LaunchRecord<V>>, g: SlotRegion, stamp: nat, j: int)
    requires
        lent_before(log, g, stamp),
        0 <= j < log.len() && (lends_region(log[j].lent, g) || log[j].written.contains_key(g)),
    ensures
        place(log[j]) <= stamp,
{
    reveal(lent_before);
}

/// When every record stands no later than `stamp`, so does every one that lent or wrote `g`.
proof fn lemma_lent_before_now<V>(log: Seq<LaunchRecord<V>>, g: SlotRegion, stamp: nat)
    requires
        forall|k: int| 0 <= k < log.len() ==> #[trigger] log[k].launch <= stamp,
        forall|k: int| 0 <= k < log.len() ==> #[trigger] log[k].begun <= stamp,
    ensures
        lent_before(log, g, stamp),
{
    reveal(lent_before);
    assert forall|j: int| 0 <= j < log.len() implies place(#[trigger] log[j]) <= stamp by {
        assert(log[j].launch <= stamp && log[j].begun <= stamp);
    }
}

/// A record that lends no lease of `g` and does not write it keeps it.
proof fn lemma_lent_before_push<V>(
    log: Seq<LaunchRecord<V>>,
    x: LaunchRecord<V>,
    g: SlotRegion,
    stamp: nat,
)
    requires
        lent_before(log, g, stamp) && !lends_region(x.lent, g) && !x.written.contains_key(g),
    ensures
        lent_before(log.push(x), g, stamp),
{
    reveal(lent_before);
    let l2 = log.push(x);
    assert forall|j: int|
        #![trigger lends_region(l2[j].lent, g)]
        #![trigger l2[j].written.contains_key(g)]
        0 <= j < l2.len() && (lends_region(l2[j].lent, g) || l2[j].written.contains_key(
            g,
        )) implies place(l2[j]) <= stamp by {
        if j < log.len() {
            assert(l2[j] == log[j]);
        }
    }
}

/// One more record keeps the log in order if it stands no earlier than every record before it
/// that wrote or was lent a region it writes.
proof fn lemma_ordered_push<V>(log: Seq<LaunchRecord<V>>, x: LaunchRecord<V>)
    requires
        log_ordered(log),
        forall|a: int, g: SlotRegion|
            #![trigger x.written.contains_key(g), log[a].written.contains_key(g)]
            #![trigger x.written.contains_key(g), lends_region(log[a].lent, g)]
            0 <= a < log.len() && x.written.contains_key(g) && (log[a].written.contains_key(g)
                || lends_region(log[a].lent, g)) ==> place(log[a]) <= place(x),
    ensures
        log_ordered(log.push(x)),
{
    reveal(log_ordered);
    let l2 = log.push(x);
    let n = log.len() as int;
    assert(l2[n] == x);
    assert forall|a: int, b: int, g: SlotRegion|
        #![trigger l2[a].written.contains_key(g), l2[b].written.contains_key(g)]
        #![trigger lends_region(l2[a].lent, g), l2[b].written.contains_key(g)]
        0 <= a < b < l2.len() && (l2[a].written.contains_key(g) || lends_region(l2[a].lent, g))
            && l2[b].written.contains_key(g) implies place(l2[a]) <= place(l2[b]) by {
        assert(l2[a] == log[a]);
        if b < n {
            assert(l2[b] == log[b]);
        }
    }
}

/// A record that does not write `g` keeps a lease of `g` traced.
proof fn lemma_traced_push<V: RegionValue>(
    log: Seq<LaunchRecord<V>>,
    x: LaunchRecord<V>,
    g: SlotRegion,
    v: V,
    stamp: nat,
)
    requires
        lease_traced(log, g, v, stamp) && !x.written.contains_key(g),
    ensures
        lease_traced(log.push(x), g, v, stamp),
{
    let l2 = log.push(x);
    let n = log.len() as int;
    if !v.within(V::empty()) {
        let j = choose|j: int| #[trigger]
            wrote_last(log, n, g, j) && v.within(log[j].written[g]) && log[j].launch <= stamp;
        assert(l2[j] == log[j]);
        assert forall|m: int| j < m < n + 1 implies !(#[trigger] l2[m].written.contains_key(g)) by {
            if m < n {
                assert(l2[m] == log[m]);
            }
        }
        assert(wrote_last(l2, n + 1, g, j));
    }
}

/// A record keeps its facts when the log grows.
proof fn lemma_record_kept<V: RegionValue>(log: Seq<LaunchRecord<V>>, x: LaunchRecord<V>, k: int)
    requires
        0 <= k < log.len() && record_ok(log, k),
    ensures
        record_ok(log.push(x), k),
{
    let l2 = log.push(x);
    assert(l2[k] == log[k]);
    assert forall|t: LeaseKey| #[trigger] l2[k].lent.contains_key(t) implies read_from_last_writer(
        l2,
        k,
        l2[k].lent[t].region,
        l2[k].lent[t].value,
    ) by {
        let (g, v) = (log[k].lent[t].region, log[k].lent[t].value);
        assert(read_from_last_writer(log, k, g, v));
        reveal(read_from_last_writer);
        if !v.within(V::empty()) {
            let j = choose|j: int| #[trigger]
                wrote_last(log, k, g, j) && v.within(log[j].written[g]) && (log[k].launch == 0
                    || log[j].launch < log[k].launch);
            assert(l2[j] == log[j]);
            assert forall|m: int| j < m < k implies !(#[trigger] l2[m].written.contains_key(g)) by {
                assert(l2[m] == log[m]);
            }
            assert(wrote_last(l2, k, g, j));
        }
    }
}

/// Which records of a launch lent or wrote a region, after one more record.
proof fn lemma_in_push<V>(log: Seq<LaunchRecord<V>>, x: LaunchRecord<V>, launch: nat, g: SlotRegion)
    ensures
        lent_in(log.push(x), launch, g) == (lent_in(log, launch, g) || (x.launch == launch
            && lends_region(x.lent, g))),
        written_in(log.push(x), launch, g) == (written_in(log, launch, g) || (x.launch == launch
            && x.written.contains_key(g))),
{
    let l2 = log.push(x);
    let n = log.len() as int;
    assert(l2[n] == x);
    if lent_in(log, launch, g) {
        let j = choose|j: int|
            0 <= j < log.len() && log[j].launch == launch && #[trigger] lends_region(
                log[j].lent,
                g,
            );
        assert(l2[j] == log[j]);
    }
    if lent_in(l2, launch, g) {
        let j = choose|j: int|
            0 <= j < l2.len() && l2[j].launch == launch && #[trigger] lends_region(l2[j].lent, g);
        if j < n {
            assert(l2[j] == log[j]);
        }
    }
    if written_in(log, launch, g) {
        let j = choose|j: int|
            0 <= j < log.len() && log[j].launch == launch && #[trigger] log[j].written.contains_key(
                g,
            );
        assert(l2[j] == log[j]);
    }
    if written_in(l2, launch, g) {
        let j = choose|j: int|
            0 <= j < l2.len() && l2[j].launch == launch && #[trigger] l2[j].written.contains_key(g);
        if j < n {
            assert(l2[j] == log[j]);
        }
    }
}

/// Two lease maps with the same shares, each of the same region, count the same shares of every
/// region.
proof fn lemma_shares_frame<V>(a: Map<LeaseKey, SlotLease<V>>, b: Map<LeaseKey, SlotLease<V>>)
    requires
        forall|k: LeaseKey|
            k is ReadShare ==> (#[trigger] a.contains_key(k) == b.contains_key(k)) && (
            a.contains_key(k) ==> a[k].region == b[k].region),
    ensures
        forall|g: SlotRegion| #[trigger] shares_in(a, g) == shares_in(b, g),
{
    assert forall|g: SlotRegion| #[trigger] shares_in(a, g) == shares_in(b, g) by {
        assert(shares_in(a, g) =~= shares_in(b, g));
    }
}

/// Leases that one holder has (a store, a transfer in flight), by name.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub tracked struct SlotLeases<V> {
    tokens: GhostSubmap<LeaseKey, SlotLease<V>>,
}

impl<V> SlotLeases<V> {
    /// The authority the leases come from.
    pub closed spec fn owner(self) -> Loc {
        self.tokens.id()
    }

    /// The leases, by name.
    pub closed spec fn view(self) -> Map<LeaseKey, SlotLease<V>> {
        self.tokens@
    }

    /// The leases named in `keys` go to a holder of their own.
    pub proof fn split(tracked &mut self, keys: Set<LeaseKey>) -> (tracked out: SlotLeases<V>)
        requires
            keys <= old(self)@.dom(),
        ensures
            final(self).owner() == old(self).owner() && out.owner() == old(self).owner(),
            final(self)@ == old(self)@.remove_keys(keys),
            out@ == old(self)@.restrict(keys),
    {
        let tracked t = self.tokens.split(keys);
        assert(self.tokens@ =~= old(self)@.remove_keys(keys));
        assert(t@ =~= old(self)@.restrict(keys));
        SlotLeases { tokens: t }
    }

    /// The leases of `other` join these. No name is held twice.
    pub proof fn combine(tracked &mut self, tracked other: SlotLeases<V>)
        requires
            other.owner() == old(self).owner(),
        ensures
            final(self).owner() == old(self).owner(),
            old(self)@.dom().disjoint(other@.dom()),
            final(self)@ == old(self)@.union_prefer_right(other@),
    {
        self.tokens.combine(other.tokens);
    }
}

/// **The right to lend leases to one launch**: `record_launch` gives it, and only the engine passes
/// it on, to each store's commit. It goes stale when a later launch is recorded. A store's other
/// calls never have one, so they cannot append a launch's record.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub tracked struct LaunchTicket {
    ghost owner: Loc,
    ghost launch: nat,
}

impl LaunchTicket {
    /// The authority that gave it.
    pub closed spec fn owner(self) -> Loc {
        self.owner
    }

    /// The launch it is for.
    pub closed spec fn launch(self) -> nat {
        self.launch
    }
}

/// **The one authority** over the regions of a session's memory, for all its stores and its
/// transfers, with one step clock and one log.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "only proofs read it"))]
pub tracked struct SlotOwnership<V> {
    auth: GhostMapAuth<LeaseKey, SlotLease<V>>,
    ghost next_id: nat,
    ghost log: Seq<LaunchRecord<V>>,
    ghost launched: nat,
    ghost completed: nat,
    ghost transfers: Map<nat, TransferState>,
}

impl<V: RegionValue> SlotOwnership<V> {
    /// The authority's name: a holder names it as its owner.
    pub closed spec fn id(self) -> Loc {
        self.auth.id()
    }

    /// How many shares of region `g` are out: the host's count of holders is compared with it.
    pub closed spec fn share_count(self, g: SlotRegion) -> nat {
        shares_in(self.auth@, g).len()
    }

    /// The region `g` has a lease.
    pub closed spec fn has_region(self, g: SlotRegion) -> bool {
        self.auth@.contains_key(LeaseKey::Free(g)) || self.auth@.contains_key(LeaseKey::Writing(g))
            || self.share_count(g) > 0
    }

    /// The records, in the order they were appended.
    pub closed spec fn log(self) -> Seq<LaunchRecord<V>> {
        self.log
    }

    /// The newest launch number the session gave (`record_launch`).
    pub closed spec fn launched(self) -> nat {
        self.launched
    }

    /// The device was seen to finish every launch up to this one.
    pub closed spec fn completed(self) -> nat {
        self.completed
    }

    /// The state of every transfer that began, by its number: `Open` from
    /// `AsyncTransferPin::begin`, `Done(ok)` from `mark_transfer_complete`.
    pub closed spec fn transfers(self) -> Map<nat, TransferState> {
        self.transfers
    }

    /// The step clock and all the device's completion evidence: a store's own call changes none of
    /// it.
    pub open spec fn evidence(self) -> (nat, nat, Map<nat, TransferState>) {
        (self.launched(), self.completed(), transfers_ended(self.transfers()))
    }

    /// **The `since` of a region that becomes free now**: the last launch that can have used it,
    /// the newest for a region in device memory, and none (0) for a host place, which no launch
    /// uses.
    pub open spec fn free_since(self, g: SlotRegion) -> nat {
        if g.on_device() {
            self.launched()
        } else {
            0
        }
    }

    spec fn lease_ok(self, k: LeaseKey) -> bool {
        let l = self.auth@[k];
        let g = l.region;
        let now = self.completed < self.launched;
        let lent_now = now && lent_in(self.log, self.launched, g);
        let written_now = now && written_in(self.log, self.launched, g);
        match k {
            LeaseKey::Free(h) => g == h && !self.auth@.contains_key(LeaseKey::Writing(h)) && l.stamp
                <= self.free_since(g) && l.lent_at <= self.launched && lent_before(
                self.log,
                g,
                free_tie(l),
            ),
            LeaseKey::Writing(h) => g == h && l.stamp <= self.launched && l.lent_at <= self.launched
                && lease_traced(self.log, g, l.value, l.stamp) && (lent_now ==> l.lent_at
                == self.launched) && (written_now ==> l.stamp == self.launched),
            LeaseKey::ReadShare(id) => id < self.next_id && !self.auth@.contains_key(
                LeaseKey::Free(g),
            ) && !self.auth@.contains_key(LeaseKey::Writing(g)) && l.stamp <= self.launched
                && lease_traced(self.log, g, l.value, l.stamp) && (written_now ==> l.stamp
                == self.launched),
        }
    }

    /// The authority's invariant.
    #[verifier::opaque]
    pub closed spec fn inv(self) -> bool {
        &&& self.completed <= self.launched
        &&& forall|k: LeaseKey| #[trigger] self.auth@.contains_key(k) ==> self.lease_ok(k)
        &&& forall|k: int| 0 <= k < self.log.len() ==> #[trigger] record_ok(self.log, k)
        &&& forall|k: int|
            0 <= k < self.log.len() ==> #[trigger] self.log[k].launch <= self.launched
        &&& forall|k: int| 0 <= k < self.log.len() ==> #[trigger] self.log[k].begun <= self.launched
        &&& launch_apart(self.log)
        &&& log_ordered(self.log)
        &&& forall|id: nat| #[trigger] self.transfers.contains_key(id) ==> id < self.next_id
        &&& forall|k: int|
            0 <= k < self.log.len() ==> #[trigger] transfer_marked(self.log, self.transfers, k)
    }

    /// An authority with no region, no launch and no record, and a holder with no lease.
    pub proof fn new() -> (tracked out: (SlotOwnership<V>, SlotLeases<V>))
        ensures
            out.0.inv() && out.1.owner() == out.0.id(),
            out.1@ == Map::<LeaseKey, SlotLease<V>>::empty(),
            out.0.launched() == 0 && out.0.completed() == 0,
            out.0.log() == Seq::<LaunchRecord<V>>::empty(),
            forall|g: SlotRegion| !#[trigger] out.0.has_region(g),
    {
        let tracked (auth, none) = GhostMapAuth::new(Map::<LeaseKey, SlotLease<V>>::empty());
        let tracked s = SlotOwnership {
            auth,
            next_id: 0,
            log: Seq::empty(),
            launched: 0,
            completed: 0,
            transfers: Map::empty(),
        };
        reveal(SlotOwnership::inv);
        reveal(launch_apart);
        reveal(log_ordered);
        assert forall|g: SlotRegion| !#[trigger] s.has_region(g) by {
            assert(shares_in(s.auth@, g) =~= Set::<LeaseKey>::empty());
        }
        (s, SlotLeases { tokens: none })
    }

    /// A holder with no lease yet.
    pub proof fn empty_leases(tracked &self) -> (tracked l: SlotLeases<V>)
        ensures
            l.owner() == self.id() && l@ == Map::<LeaseKey, SlotLease<V>>::empty(),
    {
        SlotLeases { tokens: self.auth.empty() }
    }

    /// The leases a holder has, as they are, are leases of the authority.
    proof fn lemma_lease_of_view(self, m: Map<LeaseKey, SlotLease<V>>, k: LeaseKey)
        requires
            self.inv() && m <= self.auth@ && m.contains_key(k),
        ensures
            self.auth@.contains_key(k) && self.auth@[k] == m[k] && self.lease_ok(k),
    {
        reveal(SlotOwnership::inv);
        assert(m.dom().contains(k));
        assert(self.auth@.contains_key(k) && self.auth@[k] == m[k]);
        assert(self.lease_ok(k));
    }

    /// A lease that a holder has is out, as the holder has it, and keeps the authority's rules.
    proof fn lemma_lease_of(tracked &self, tracked held: &SlotLeases<V>, k: LeaseKey)
        requires
            self.inv() && held.owner() == self.id() && held@.contains_key(k),
        ensures
            self.auth@.contains_key(k) && self.auth@[k] == held@[k] && self.lease_ok(k),
    {
        held.tokens.agree(&self.auth);
        self.lemma_lease_of_view(held@, k);
    }

    /// A share of `g` is among the shares counted for `g`.
    proof fn lemma_share_counted(self, id: nat)
        requires
            self.auth@.contains_key(LeaseKey::ReadShare(id)),
        ensures
            self.share_count(self.auth@[LeaseKey::ReadShare(id)].region) > 0,
    {
        let k = LeaseKey::ReadShare(id);
        let g = self.auth@[k].region;
        assert(shares_in(self.auth@, g).contains(k));
    }

    /// **What a holder may conclude from its own leases**, whatever the others do.
    pub proof fn lemma_held(tracked &self, tracked held: &SlotLeases<V>)
        requires
            self.inv() && held.owner() == self.id(),
        ensures
            self.completed() <= self.launched(),
            forall|k: LeaseKey| #[trigger]
                held@.contains_key(k) ==> {
                    let l = held@[k];
                    &&& self.has_region(l.region())
                    &&& match k {
                        LeaseKey::Free(g) => l.region() == g && self.share_count(g) == 0
                            && l.since() <= self.free_since(g),
                        LeaseKey::Writing(g) => l.region() == g && self.share_count(g) == 0
                            && l.written_at() <= self.launched() && l.lent_at() <= self.launched(),
                        LeaseKey::ReadShare(_) => self.share_count(l.region()) > 0 && l.written_at()
                            <= self.launched(),
                    }
                },
            // At most one kind of lease of a region: never `Free` beside `Writing`, nor a share
            // beside either.
            forall|g: SlotRegion| #[trigger]
                held@.contains_key(LeaseKey::Free(g)) ==> !held@.contains_key(LeaseKey::Writing(g)),
            forall|k: LeaseKey| #[trigger]
                held@.contains_key(k) && k is ReadShare ==> !held@.contains_key(
                    LeaseKey::Free(held@[k].region()),
                ) && !held@.contains_key(LeaseKey::Writing(held@[k].region())),
    {
        reveal(SlotOwnership::inv);
        held.tokens.agree(&self.auth);
        assert forall|k: LeaseKey| #[trigger] held@.contains_key(k) implies {
            let l = held@[k];
            &&& self.has_region(l.region())
            &&& match k {
                LeaseKey::Free(g) => l.region() == g && self.share_count(g) == 0 && l.since()
                    <= self.free_since(g),
                LeaseKey::Writing(g) => l.region() == g && self.share_count(g) == 0
                    && l.written_at() <= self.launched() && l.lent_at() <= self.launched(),
                LeaseKey::ReadShare(_) => self.share_count(l.region()) > 0 && l.written_at()
                    <= self.launched(),
            }
        } by {
            self.lemma_lease_of_view(held@, k);
            let g = held@[k].region;
            match k {
                LeaseKey::ReadShare(id) => {
                    self.lemma_share_counted(id);
                },
                _ => {
                    // No share beside the only lease of a region.
                    assert(shares_in(self.auth@, g) =~= Set::<LeaseKey>::empty()) by {
                        assert forall|j: LeaseKey| #[trigger]
                            shares_in(self.auth@, g).contains(j) implies false by {
                            assert(self.lease_ok(j));
                        }
                    }
                },
            }
        }
        assert forall|g: SlotRegion| #[trigger]
            held@.contains_key(LeaseKey::Free(g)) implies !held@.contains_key(
            LeaseKey::Writing(g),
        ) by {
            self.lemma_lease_of_view(held@, LeaseKey::Free(g));
            if held@.contains_key(LeaseKey::Writing(g)) {
                self.lemma_lease_of_view(held@, LeaseKey::Writing(g));
            }
        }
        assert forall|k: LeaseKey| #[trigger]
            held@.contains_key(k) && k is ReadShare implies !held@.contains_key(
            LeaseKey::Free(held@[k].region()),
        ) && !held@.contains_key(LeaseKey::Writing(held@[k].region())) by {
            self.lemma_lease_of_view(held@, k);
        }
    }

    /// Two different shares a holder has of one region are two of the region's shares.
    pub proof fn lemma_shares_counted(tracked &self, tracked held: &SlotLeases<V>)
        requires
            self.inv() && held.owner() == self.id(),
        ensures
            forall|a: LeaseKey, b: LeaseKey|
                #![trigger held@[a], held@[b]]
                held@.contains_key(a) && held@.contains_key(b) && a != b && a is ReadShare
                    && b is ReadShare && held@[a].region() == held@[b].region()
                    ==> self.share_count(held@[a].region()) >= 2,
    {
        held.tokens.agree(&self.auth);
        assert forall|a: LeaseKey, b: LeaseKey|
            #![trigger held@[a], held@[b]]
            held@.contains_key(a) && held@.contains_key(b) && a != b && a is ReadShare
                && b is ReadShare && held@[a].region()
                == held@[b].region() implies self.share_count(held@[a].region()) >= 2 by {
            let g = held@[a].region();
            assert(held@.dom().contains(a) && held@.dom().contains(b));
            assert(self.auth@.contains_key(a) && self.auth@[a] == held@[a]);
            assert(self.auth@.contains_key(b) && self.auth@[b] == held@[b]);
            let s = shares_in(self.auth@, g);
            assert(s.contains(a) && s.contains(b));
            assert(s.remove(a).contains(b));
            vstd::set::lemma_set_remove_len(s, a);
            vstd::set::lemma_set_contains_len(s.remove(a), b);
        }
    }

    /// **What two holders of one authority may conclude together**: they never hold one key, and
    /// a lease of region `g` in one beside a lease of `g` in the other are two shares of `g`.
    /// The first holder is borrowed mutably so that the two are not one holder.
    pub proof fn lemma_two_holders(
        tracked &self,
        tracked a: &mut SlotLeases<V>,
        tracked b: &SlotLeases<V>,
        g: SlotRegion,
    )
        requires
            self.inv() && old(a).owner() == self.id() && b.owner() == self.id(),
        ensures
            final(a).owner() == old(a).owner() && final(a)@ == old(a)@,
            forall|k: LeaseKey| #[trigger] old(a)@.contains_key(k) ==> !b@.contains_key(k),
            forall|k: LeaseKey, j: LeaseKey|
                #![trigger old(a)@[k], b@[j]]
                old(a)@.contains_key(k) && b@.contains_key(j) && old(a)@[k].region() == g
                    && b@[j].region() == g ==> k is ReadShare && j is ReadShare && self.share_count(
                    g,
                ) >= 2,
    {
        a.tokens.disjoint(&b.tokens);
        a.tokens.agree(&self.auth);
        b.tokens.agree(&self.auth);
        assert forall|k: LeaseKey| #[trigger] old(a)@.contains_key(k) implies !b@.contains_key(
            k,
        ) by {
            assert(a@.dom().contains(k));
        }
        assert forall|k: LeaseKey, j: LeaseKey|
            #![trigger old(a)@[k], b@[j]]
            old(a)@.contains_key(k) && b@.contains_key(j) && old(a)@[k].region() == g
                && b@[j].region() == g implies k is ReadShare && j is ReadShare && self.share_count(
            g,
        ) >= 2 by {
            assert(a@.dom().contains(k) && b@.dom().contains(j) && k != j);
            self.lemma_lease_of_view(a@, k);
            self.lemma_lease_of_view(b@, j);
            let s = shares_in(self.auth@, g);
            if k is ReadShare && j is ReadShare {
                assert(s.contains(k) && s.contains(j));
                assert(s.remove(k).contains(j));
                vstd::set::lemma_set_remove_len(s, k);
                vstd::set::lemma_set_contains_len(s.remove(k), j);
            }
        }
    }

    /// **The theorem**: every lease that record `k` was lent read a value that was left there, by
    /// the last record before it that wrote its region, in an earlier launch.
    pub proof fn lemma_read_from_last_writer(self, k: int, t: LeaseKey)
        requires
            self.inv() && 0 <= k < self.log().len() && self.log()[k].lent.contains_key(t),
        ensures
            read_from_last_writer(
                self.log(),
                k,
                self.log()[k].lent[t].region(),
                self.log()[k].lent[t].value(),
            ),
    {
        reveal(SlotOwnership::inv);
        assert(record_ok(self.log, k));
    }

    /// **And no two records of one launch meet in a region that one of them writes**, and a launch
    /// writes only regions it was lent.
    pub proof fn lemma_launch_apart(self)
        requires
            self.inv(),
        ensures
            launch_apart(self.log()),
            forall|k: int, g: SlotRegion|
                0 <= k < self.log().len() && self.log()[k].launch > 0
                    && #[trigger] self.log()[k].written.contains_key(g) ==> lends_region(
                    self.log()[k].lent,
                    g,
                ),
    {
        reveal(SlotOwnership::inv);
        assert forall|k: int, g: SlotRegion|
            0 <= k < self.log().len() && self.log()[k].launch > 0
                && #[trigger] self.log()[k].written.contains_key(g) implies lends_region(
            self.log()[k].lent,
            g,
        ) by {
            assert(record_ok(self.log, k));
        }
    }

    /// **The log is in the queue's order, region by region**: a record that writes region `g`
    /// stands (`place`) no earlier than every record before it that wrote `g` or was lent a lease
    /// of it. Of launches it is the clock: only the newest launch lends. Of a transfer it is the
    /// `Free` lease of its target: the region was free, since a launch no later than the newest
    /// when the transfer began, until the transfer ended.
    pub proof fn lemma_log_ordered(self)
        requires
            self.inv(),
        ensures
            forall|a: int, b: int, g: SlotRegion|
                #![trigger self.log()[a].written.contains_key(g),
                    self.log()[b].written.contains_key(g)]
                #![trigger lends_region(self.log()[a].lent, g),
                    self.log()[b].written.contains_key(g)]
                0 <= a < b < self.log().len() && (self.log()[a].written.contains_key(g)
                    || lends_region(self.log()[a].lent, g)) && self.log()[b].written.contains_key(g)
                    ==> place(self.log()[a]) <= place(self.log()[b]),
    {
        reveal(SlotOwnership::inv);
        reveal(log_ordered);
    }

    /// **A region is given out again only once every launch that was lent it completed**: the
    /// `Free` lease of `g` that a holder has is free (`since`) no earlier than the launch of any
    /// record that was lent a lease of `g` (of a host place, no launch was). So `acquire` and
    /// `AsyncTransferPin::begin`, which need `since <= completed()`, never take a region that a
    /// launch in flight was lent.
    pub proof fn lemma_lent_waits(tracked &self, tracked held: &SlotLeases<V>, g: SlotRegion)
        requires
            self.inv() && held.owner() == self.id(),
            held@.contains_key(LeaseKey::Free(g)),
        ensures
            forall|j: int|
                0 <= j < self.log().len() && #[trigger] lends_region(self.log()[j].lent, g)
                    ==> self.log()[j].launch <= held@[LeaseKey::Free(g)].since(),
            forall|n: nat| #[trigger]
                lent_in(self.log(), n, g) ==> n <= held@[LeaseKey::Free(g)].since(),
    {
        self.lemma_lease_of(held, LeaseKey::Free(g));
        reveal(SlotOwnership::inv);
        assert forall|j: int|
            0 <= j < self.log().len() && #[trigger] lends_region(
                self.log()[j].lent,
                g,
            ) implies self.log()[j].launch <= held@[LeaseKey::Free(g)].since() by {
            assert(record_ok(self.log, j));
            lemma_lent_before_at(self.log, held@[LeaseKey::Free(g)], j);
        }
    }

    /// Every record of the log keeps its facts after one more, and the clock bounds them all.
    proof fn lemma_log_push(self, rec: LaunchRecord<V>)
        requires
            self.inv(),
            rec.launch <= self.launched && rec.begun <= self.launched,
        ensures
            forall|k: int| 0 <= k < self.log.len() ==> #[trigger] record_ok(self.log.push(rec), k),
            forall|k: int|
                0 <= k < self.log.len() + 1 ==> #[trigger] self.log.push(rec)[k].launch
                    <= self.launched,
            forall|k: int|
                0 <= k < self.log.len() + 1 ==> #[trigger] self.log.push(rec)[k].begun
                    <= self.launched,
    {
        reveal(SlotOwnership::inv);
        let l2 = self.log.push(rec);
        assert forall|k: int| 0 <= k < self.log.len() implies #[trigger] record_ok(l2, k) by {
            lemma_record_kept(self.log, rec, k);
        }
        assert forall|k: int| 0 <= k < self.log.len() + 1 implies #[trigger] l2[k].launch
            <= self.launched by {
            if k < self.log.len() {
                assert(l2[k] == self.log[k]);
            }
        }
        assert forall|k: int| 0 <= k < self.log.len() + 1 implies #[trigger] l2[k].begun
            <= self.launched by {
            if k < self.log.len() {
                assert(l2[k] == self.log[k]);
            }
        }
    }

    /// **The region `g` joins the authority**, with its one lease `Free`: free after the current
    /// launch in device memory, at once for a host place (`free_since`).
    pub proof fn add_region(tracked &mut self, tracked held: &mut SlotLeases<V>, g: SlotRegion)
        requires
            old(self).inv() && old(held).owner() == old(self).id() && !old(self).has_region(g),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            final(held)@ == old(held)@.insert(LeaseKey::Free(g), final(held)@[LeaseKey::Free(g)]),
            final(held)@[LeaseKey::Free(g)].region() == g,
            final(held)@[LeaseKey::Free(g)].since() == old(self).free_since(g),
            final(self).has_region(g) && final(self).share_count(g) == 0,
            forall|h: SlotRegion|
                h != g ==> #[trigger] final(self).has_region(h) == old(self).has_region(h),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let k = LeaseKey::Free(g);
        let l = SlotLease {
            region: g,
            value: V::empty(),
            stamp: self.free_since(g),
            lent_at: self.launched,
        };
        let tracked p = self.auth.insert(k, l);
        held.tokens.combine_points_to(p);
        lemma_shares_frame(was.auth@, self.auth@);
        lemma_lent_before_now(was.log, g, was.launched);
        reveal(free_tie);
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            if j != k {
                assert(was.auth@.contains_key(j) && was.lease_ok(j));
                if let LeaseKey::ReadShare(i) = j {
                    if was.auth@[j].region == g {
                        was.lemma_share_counted(i);
                    }
                }
            }
        }
        assert(held@ =~= old(held)@.insert(k, l));
    }

    /// **A `Free` region whose launch completed** is given out to be written, holding nothing.
    pub proof fn acquire(tracked &mut self, tracked held: &mut SlotLeases<V>, g: SlotRegion)
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            old(held)@.contains_key(LeaseKey::Free(g)),
            old(held)@[LeaseKey::Free(g)].since() <= old(self).completed(),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
            final(held)@ == old(held)@.remove(LeaseKey::Free(g)).insert(
                LeaseKey::Writing(g),
                final(held)@[LeaseKey::Writing(g)],
            ),
            final(held)@[LeaseKey::Writing(g)].region() == g,
            final(held)@[LeaseKey::Writing(g)].value() == V::empty(),
            final(held)@[LeaseKey::Writing(g)].written_at() == 0,
            final(held)@[LeaseKey::Writing(g)].lent_at() == 0,
            // No launch in flight was lent it.
            !(final(self).completed() < final(self).launched() && lent_in(
                final(self).log(),
                final(self).launched(),
                g,
            )),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let f = LeaseKey::Free(g);
        let k = LeaseKey::Writing(g);
        self.lemma_lease_of(held, f);
        let tracked pf = held.tokens.split_points_to(f);
        self.auth.delete_points_to(pf);
        let l = SlotLease { region: g, value: V::empty(), stamp: 0, lent_at: 0 };
        let tracked p = self.auth.insert(k, l);
        held.tokens.combine_points_to(p);
        V::lemma_within_refl(V::empty());
        lemma_shares_frame(was.auth@, self.auth@);
        if was.completed < was.launched && lent_in(was.log, was.launched, g) {
            let i = choose|i: int|
                0 <= i < was.log.len() && was.log[i].launch == was.launched
                    && #[trigger] lends_region(was.log[i].lent, g);
            assert(record_ok(was.log, i));
            lemma_lent_before_at(was.log, was.auth@[f], i);
        }
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            if j != k {
                assert(was.auth@.contains_key(j) && j != f && was.lease_ok(j));
            } else {
                assert(!(was.completed < was.launched && written_in(was.log, was.launched, g))) by {
                    if was.completed < was.launched && written_in(was.log, was.launched, g) {
                        let i = choose|i: int|
                            0 <= i < was.log.len() && was.log[i].launch == was.launched
                                && #[trigger] was.log[i].written.contains_key(g);
                        assert(record_ok(was.log, i));
                        assert(lent_in(was.log, was.launched, g));
                    }
                }
            }
        }
        assert(held@ =~= old(held)@.remove(f).insert(k, l));
        assert forall|h: SlotRegion| #[trigger] self.has_region(h) == was.has_region(h) by {
            if h != g {
                assert(self.auth@.contains_key(LeaseKey::Free(h)) == was.auth@.contains_key(
                    LeaseKey::Free(h),
                ));
                assert(self.auth@.contains_key(LeaseKey::Writing(h)) == was.auth@.contains_key(
                    LeaseKey::Writing(h),
                ));
            }
        }
    }

    /// **A region that nobody shares goes back to `Free`** (a page that a request gave up before
    /// sharing it): free once the current launch completed, in device memory; at once for a host
    /// place (`free_since`).
    pub proof fn discard(tracked &mut self, tracked held: &mut SlotLeases<V>, g: SlotRegion)
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            old(held)@.contains_key(LeaseKey::Writing(g)),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
            final(held)@ == old(held)@.remove(LeaseKey::Writing(g)).insert(
                LeaseKey::Free(g),
                final(held)@[LeaseKey::Free(g)],
            ),
            final(held)@[LeaseKey::Free(g)].region() == g,
            final(held)@[LeaseKey::Free(g)].since() == old(self).free_since(g),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let f = LeaseKey::Free(g);
        let k = LeaseKey::Writing(g);
        self.lemma_lease_of(held, k);
        if self.auth@.contains_key(f) {
            assert(self.lease_ok(f));
        }
        let tracked pk = held.tokens.split_points_to(k);
        self.auth.delete_points_to(pk);
        let l = SlotLease {
            region: g,
            value: V::empty(),
            stamp: self.free_since(g),
            lent_at: self.launched,
        };
        let tracked p = self.auth.insert(f, l);
        held.tokens.combine_points_to(p);
        lemma_shares_frame(was.auth@, self.auth@);
        lemma_lent_before_now(was.log, g, was.launched);
        reveal(free_tie);
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            if j != f {
                assert(was.auth@.contains_key(j) && j != k && was.lease_ok(j));
            }
        }
        assert(held@ =~= old(held)@.remove(k).insert(f, l));
        assert forall|h: SlotRegion| #[trigger] self.has_region(h) == was.has_region(h) by {
            if h != g {
                assert(self.auth@.contains_key(LeaseKey::Free(h)) == was.auth@.contains_key(
                    LeaseKey::Free(h),
                ));
                assert(self.auth@.contains_key(LeaseKey::Writing(h)) == was.auth@.contains_key(
                    LeaseKey::Writing(h),
                ));
            }
        }
    }

    /// **The holder of a `Writing` lease forgets a part of its value** (a draft step that was
    /// rejected). It cannot invent one.
    pub proof fn forget(tracked &mut self, tracked held: &mut SlotLeases<V>, g: SlotRegion, v: V)
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            old(held)@.contains_key(LeaseKey::Writing(g)),
            v.within(old(held)@[LeaseKey::Writing(g)].value()),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
            final(held)@ == old(held)@.insert(
                LeaseKey::Writing(g),
                final(held)@[LeaseKey::Writing(g)],
            ),
            final(held)@[LeaseKey::Writing(g)].value() == v,
            final(held)@[LeaseKey::Writing(g)].region() == old(held)@[LeaseKey::Writing(
                g,
            )].region(),
            final(held)@[LeaseKey::Writing(g)].written_at() == old(held)@[LeaseKey::Writing(
                g,
            )].written_at(),
            final(held)@[LeaseKey::Writing(g)].lent_at() == old(held)@[LeaseKey::Writing(
                g,
            )].lent_at(),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let k = LeaseKey::Writing(g);
        self.lemma_lease_of(held, k);
        let old_l = self.auth@[k];
        if !old_l.value.within(V::empty()) {
            let j = choose|j: int| #[trigger]
                wrote_last(was.log, was.log.len() as int, g, j) && old_l.value.within(
                    was.log[j].written[g],
                ) && was.log[j].launch <= old_l.stamp;
            V::lemma_within_trans(v, old_l.value, was.log[j].written[g]);
        } else {
            V::lemma_within_trans(v, old_l.value, V::empty());
        }
        let l = SlotLease { value: v, ..old_l };
        held.tokens.update(&mut self.auth, map![k => l]);
        lemma_shares_frame(was.auth@, self.auth@);
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            assert(was.auth@.contains_key(j) && was.lease_ok(j));
        }
        assert(held@ =~= old(held)@.insert(k, l));
        assert forall|h: SlotRegion| #[trigger] self.has_region(h) == was.has_region(h) by {
            assert(self.auth@.dom() =~= was.auth@.dom());
        }
    }

    /// **The `Writing` lease becomes the first share**: from here on nobody writes the region. The
    /// share keeps the value and the last write.
    pub proof fn freeze(tracked &mut self, tracked held: &mut SlotLeases<V>, g: SlotRegion) -> (id:
        nat)
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            old(held)@.contains_key(LeaseKey::Writing(g)),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
            !old(held)@.contains_key(LeaseKey::ReadShare(id)),
            final(held)@ == old(held)@.remove(LeaseKey::Writing(g)).insert(
                LeaseKey::ReadShare(id),
                old(held)@[LeaseKey::Writing(g)],
            ),
            final(self).share_count(g) == 1,
            forall|h: SlotRegion|
                h != g ==> #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let k = LeaseKey::Writing(g);
        self.lemma_lease_of(held, k);
        let l = self.auth@[k];
        let id = self.next_id;
        let s = LeaseKey::ReadShare(id);
        if self.auth@.contains_key(s) {
            assert(self.lease_ok(s));
        }
        if self.auth@.contains_key(LeaseKey::Free(g)) {
            assert(self.lease_ok(LeaseKey::Free(g)));
        }
        let tracked pk = held.tokens.split_points_to(k);
        self.auth.delete_points_to(pk);
        self.next_id = id + 1;
        let tracked p = self.auth.insert(s, l);
        held.tokens.combine_points_to(p);
        assert(shares_in(self.auth@, g) =~= set![s]) by {
            assert forall|j: LeaseKey| #[trigger] shares_in(self.auth@, g).contains(j) implies j
                == s by {
                if j != s {
                    assert(was.auth@.contains_key(j) && was.lease_ok(j));
                }
            }
        }
        assert forall|h: SlotRegion| h != g implies #[trigger] shares_in(self.auth@, h)
            == shares_in(was.auth@, h) by {
            assert(shares_in(self.auth@, h) =~= shares_in(was.auth@, h));
        }
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            if j != s {
                assert(was.auth@.contains_key(j) && j != k && was.lease_ok(j));
            }
        }
        assert(held@ =~= old(held)@.remove(k).insert(s, l));
        assert forall|h: SlotRegion| #[trigger] self.has_region(h) == was.has_region(h) by {
            if h != g {
                assert(self.auth@.contains_key(LeaseKey::Free(h)) == was.auth@.contains_key(
                    LeaseKey::Free(h),
                ));
                assert(self.auth@.contains_key(LeaseKey::Writing(h)) == was.auth@.contains_key(
                    LeaseKey::Writing(h),
                ));
            }
        }
        id
    }

    /// **One more share of a region**, in the same holder (a request slot, the prefix cache, a copy
    /// in flight). It says what share `id` says.
    pub proof fn add_share(tracked &mut self, tracked held: &mut SlotLeases<V>, id: nat) -> (new_id:
        nat)
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            old(held)@.contains_key(LeaseKey::ReadShare(id)),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
            !old(held)@.contains_key(LeaseKey::ReadShare(new_id)),
            final(held)@ == old(held)@.insert(
                LeaseKey::ReadShare(new_id),
                old(held)@[LeaseKey::ReadShare(id)],
            ),
            final(self).share_count(old(held)@[LeaseKey::ReadShare(id)].region()) == old(
                self,
            ).share_count(old(held)@[LeaseKey::ReadShare(id)].region()) + 1,
            forall|h: SlotRegion|
                h != old(held)@[LeaseKey::ReadShare(id)].region()
                    ==> #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let k = LeaseKey::ReadShare(id);
        self.lemma_lease_of(held, k);
        let l = self.auth@[k];
        let g = l.region;
        let n = self.next_id;
        let s = LeaseKey::ReadShare(n);
        if self.auth@.contains_key(s) {
            assert(self.lease_ok(s));
        }
        self.next_id = n + 1;
        let tracked p = self.auth.insert(s, l);
        held.tokens.combine_points_to(p);
        assert(shares_in(self.auth@, g) =~= shares_in(was.auth@, g).insert(s));
        assert(!shares_in(was.auth@, g).contains(s));
        assert forall|h: SlotRegion| h != g implies #[trigger] shares_in(self.auth@, h)
            == shares_in(was.auth@, h) by {
            assert(shares_in(self.auth@, h) =~= shares_in(was.auth@, h));
        }
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            if j != s {
                assert(was.auth@.contains_key(j) && was.lease_ok(j));
            }
        }
        assert(held@ =~= old(held)@.insert(s, l));
        assert forall|h: SlotRegion| #[trigger] self.has_region(h) == was.has_region(h) by {
            assert(self.auth@.contains_key(LeaseKey::Free(h)) == was.auth@.contains_key(
                LeaseKey::Free(h),
            ));
            assert(self.auth@.contains_key(LeaseKey::Writing(h)) == was.auth@.contains_key(
                LeaseKey::Writing(h),
            ));
            if h == g {
                was.lemma_share_counted(id);
            }
        }
        n
    }

    /// **A share comes back.** If it was the last one, the region is `Free` once the current launch
    /// completed, in device memory, and at once for a host place (`free_since`); its `Free` lease
    /// goes to the same holder.
    pub proof fn release_share(tracked &mut self, tracked held: &mut SlotLeases<V>, id: nat)
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            old(held)@.contains_key(LeaseKey::ReadShare(id)),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
            ({
                let g = old(held)@[LeaseKey::ReadShare(id)].region();
                &&& final(self).share_count(g) + 1 == old(self).share_count(g)
                &&& old(self).share_count(g) > 1 ==> final(held)@ == old(held)@.remove(
                    LeaseKey::ReadShare(id),
                )
                &&& old(self).share_count(g) == 1 ==> final(held)@ == old(held)@.remove(
                    LeaseKey::ReadShare(id),
                ).insert(LeaseKey::Free(g), final(held)@[LeaseKey::Free(g)]) && !old(
                    held,
                )@.contains_key(LeaseKey::Free(g)) && final(held)@[LeaseKey::Free(g)].region() == g
                    && final(held)@[LeaseKey::Free(g)].since() == old(self).free_since(g)
                &&& forall|h: SlotRegion|
                    h != g ==> #[trigger] final(self).share_count(h) == old(self).share_count(h)
            }),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let k = LeaseKey::ReadShare(id);
        self.lemma_lease_of(held, k);
        let g = self.auth@[k].region;
        let f = LeaseKey::Free(g);
        let tracked pk = held.tokens.split_points_to(k);
        self.auth.delete_points_to(pk);
        let ghost before = shares_in(was.auth@, g);
        assert(before.contains(k));
        assert(shares_in(self.auth@, g) =~= before.remove(k));
        let last = before.len() == 1;
        if last {
            shares_in(self.auth@, g).lemma_len0_is_empty();
            lemma_lent_before_now(was.log, g, was.launched);
            reveal(free_tie);
            let l = SlotLease {
                region: g,
                value: V::empty(),
                stamp: self.free_since(g),
                lent_at: self.launched,
            };
            let ghost mid = self.auth@;
            let tracked p = self.auth.insert(f, l);
            held.tokens.combine_points_to(p);
            assert(shares_in(self.auth@, g) =~= shares_in(mid, g));
            assert(held@ =~= old(held)@.remove(k).insert(f, l));
        } else {
            assert(held@ =~= old(held)@.remove(k));
        }
        assert forall|h: SlotRegion| h != g implies #[trigger] shares_in(self.auth@, h)
            == shares_in(was.auth@, h) by {
            assert(shares_in(self.auth@, h) =~= shares_in(was.auth@, h));
        }
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            if !(last && j == f) {
                assert(was.auth@.contains_key(j) && j != k && was.lease_ok(j));
                if last {
                    if let LeaseKey::ReadShare(i) = j {
                        if was.auth@[j].region == g {
                            assert(shares_in(self.auth@, g).contains(j));
                        }
                    }
                }
            }
        }
        assert forall|h: SlotRegion| #[trigger] self.has_region(h) == was.has_region(h) by {
            if h != g {
                assert(self.auth@.contains_key(LeaseKey::Free(h)) == was.auth@.contains_key(
                    LeaseKey::Free(h),
                ));
                assert(self.auth@.contains_key(LeaseKey::Writing(h)) == was.auth@.contains_key(
                    LeaseKey::Writing(h),
                ));
            } else {
                was.lemma_share_counted(id);
            }
        }
    }

    /// **The session records launch `n`** (the invocation's place in its run, plus one), the one
    /// commit of a launch for every store: the step clock moves on to `n`, and the engine gets the
    /// ticket that lets the stores lend to it.
    pub proof fn record_launch(tracked &mut self, n: nat) -> (tracked ticket: LaunchTicket)
        requires
            old(self).inv() && old(self).launched() < n,
        ensures
            final(self).inv() && final(self).id() == old(self).id(),
            final(self).launched() == n,
            final(self).completed() == old(self).completed() && final(self).log() == old(
                self,
            ).log(),
            final(self).transfers() == old(self).transfers(),
            ticket.owner() == final(self).id() && ticket.launch() == n,
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
            forall|h: SlotRegion| !#[trigger] lent_in(final(self).log(), n, h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        self.launched = n;
        assert forall|h: SlotRegion| !#[trigger] lent_in(self.log, n, h) by {
            if lent_in(self.log, n, h) {
                let j = choose|j: int|
                    0 <= j < self.log.len() && self.log[j].launch == n && #[trigger] lends_region(
                        self.log[j].lent,
                        h,
                    );
                assert(was.log[j].launch <= was.launched);
            }
        }
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            assert(was.lease_ok(j));
            let g = self.auth@[j].region;
            assert(!lent_in(self.log, n, g));
            if written_in(self.log, n, g) {
                let i = choose|i: int|
                    0 <= i < self.log.len() && self.log[i].launch == n
                        && #[trigger] self.log[i].written.contains_key(g);
                assert(was.log[i].launch <= was.launched);
            }
        }
        assert forall|k: int| 0 <= k < self.log.len() implies #[trigger] self.log[k].launch
            <= self.launched by {
            assert(was.log[k].launch <= was.launched);
        }
        assert forall|k: int| 0 <= k < self.log.len() implies #[trigger] self.log[k].begun
            <= self.launched by {
            assert(was.log[k].begun <= was.launched);
        }
        LaunchTicket { owner: self.auth.id(), launch: n }
    }

    /// The device was seen to finish every launch up to `n` (taken at the session's edge, from the
    /// device's completion evidence).
    pub proof fn mark_complete(tracked &mut self, n: nat)
        requires
            old(self).inv() && old(self).completed() <= n <= old(self).launched(),
        ensures
            final(self).inv() && final(self).id() == old(self).id(),
            final(self).completed() == n,
            final(self).launched() == old(self).launched() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        self.completed = n;
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            assert(was.lease_ok(j));
        }
    }

    /// **Transfer `id`, which began and was not yet seen to end, was seen to end on its queue**,
    /// and `ok` says whether it succeeded. Taken at the session's edge, from the device's
    /// completion evidence, as `mark_complete`; a store's own call cannot make it.
    pub proof fn mark_transfer_complete(tracked &mut self, id: nat, ok: bool)
        requires
            old(self).inv(),
            old(self).transfers().contains_key(id),
            old(self).transfers()[id] == TransferState::Open,
        ensures
            final(self).inv() && final(self).id() == old(self).id(),
            final(self).launched() == old(self).launched() && final(self).completed() == old(
                self,
            ).completed() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers().insert(id, TransferState::Done(ok)),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        self.transfers = self.transfers.insert(id, TransferState::Done(ok));
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            assert(was.lease_ok(j));
        }
        assert forall|k: int| 0 <= k < self.log.len() implies #[trigger] transfer_marked(
            self.log,
            self.transfers,
            k,
        ) by {
            assert(transfer_marked(was.log, was.transfers, k));
        }
    }

    /// A transfer begins: it gets a number no share and no transfer has had, and is open.
    pub(crate) proof fn begin_transfer(tracked &mut self) -> (id: nat)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && final(self).id() == old(self).id(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).completed() <= final(self).launched(),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
            !old(self).transfers().contains_key(id),
            final(self).transfers() == old(self).transfers().insert(id, TransferState::Open),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let id = self.next_id;
        self.next_id = id + 1;
        self.transfers = self.transfers.insert(id, TransferState::Open);
        assert(transfers_ended(self.transfers) =~= transfers_ended(was.transfers));
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            assert(was.lease_ok(j));
        }
        assert forall|k: int| 0 <= k < self.log.len() implies #[trigger] transfer_marked(
            self.log,
            self.transfers,
            k,
        ) by {
            assert(transfer_marked(was.log, was.transfers, k));
        }
        id
    }

    /// **Leases are lent to the launch of `ticket`**: those of `held` named in `keys`. Each region
    /// in `written` (whose `Writing` lease is among them) holds its new value from here on, in the
    /// order of the step queue. One record is appended, filled from the leases as they were. No
    /// lease lent may have been written by this launch, and no region written may have been lent to
    /// it before. Every region lent is in device memory: no launch uses a host place.
    pub proof fn lend(
        tracked &mut self,
        tracked ticket: &LaunchTicket,
        tracked held: &mut SlotLeases<V>,
        keys: Set<LeaseKey>,
        written: Map<SlotRegion, V>,
    )
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            ticket.owner() == old(self).id() && ticket.launch() == old(self).launched(),
            old(self).completed() < old(self).launched(),
            keys <= old(held)@.dom(),
            forall|k: LeaseKey| #[trigger]
                keys.contains(k) ==> !(k is Free) && old(held)@[k].written_at() < ticket.launch(),
            forall|k: LeaseKey| #[trigger] keys.contains(k) ==> old(held)@[k].region().on_device(),
            forall|g: SlotRegion| #[trigger]
                written.contains_key(g) ==> keys.contains(LeaseKey::Writing(g)) && old(
                    held,
                )@[LeaseKey::Writing(g)].lent_at() < ticket.launch(),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence(),
            final(self).transfers() == old(self).transfers(),
            final(self).log() == old(self).log().push(
                LaunchRecord {
                    launch: ticket.launch(),
                    transfer: 0,
                    begun: 0,
                    lent: old(held)@.restrict(keys),
                    written,
                },
            ),
            final(held)@.dom() == old(held)@.dom(),
            forall|g: SlotRegion| #[trigger]
                keys.contains(LeaseKey::Writing(g)) ==> {
                    let (a, b) = (
                        old(held)@[LeaseKey::Writing(g)],
                        final(held)@[LeaseKey::Writing(g)],
                    );
                    &&& b.region() == a.region() && b.lent_at() == ticket.launch()
                    &&& written.contains_key(g) ==> b.value() == written[g] && b.written_at()
                        == ticket.launch()
                    &&& !written.contains_key(g) ==> b.value() == a.value() && b.written_at()
                        == a.written_at()
                },
            forall|k: LeaseKey| #[trigger]
                final(held)@.contains_key(k) && !(k is Writing && keys.contains(k))
                    ==> final(held)@[k] == old(held)@[k],
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
            forall|h: SlotRegion| #[trigger] final(self).has_region(h) == old(self).has_region(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        held.tokens.agree(&self.auth);
        let h0 = held@;
        assert(h0 <= self.auth@);
        let lent = h0.restrict(keys);
        let n = ticket.launch;
        let len = self.log.len();
        let rec = LaunchRecord { launch: n, transfer: 0, begun: 0, lent, written };
        // The leases lent are out, and none is `Free`.
        assert forall|t: LeaseKey| #[trigger] lent.contains_key(t) implies was.auth@.contains_key(t)
            && was.auth@[t] == lent[t] && was.lease_ok(t) && !(t is Free) by {
            was.lemma_lease_of_view(h0, t);
        }
        // Each region written: its `Writing` lease is lent, and it has no other lease.
        assert forall|g: SlotRegion| #[trigger]
            written.contains_key(g) implies was.auth@.contains_key(LeaseKey::Writing(g))
            && was.auth@[LeaseKey::Writing(g)].region == g && was.lease_ok(
            LeaseKey::Writing(g),
        ) by {
            was.lemma_lease_of_view(h0, LeaseKey::Writing(g));
        }
        // The new record's reads were left there, in earlier launches.
        was.lemma_log_push(rec);
        let l2 = was.log.push(rec);
        assert(l2[len as int] == rec);
        // Only the newest launch lends: no record stands later.
        assert forall|a: int, g: SlotRegion|
            #![trigger rec.written.contains_key(g), was.log[a].written.contains_key(g)]
            #![trigger rec.written.contains_key(g), lends_region(was.log[a].lent, g)]
            0 <= a < len && rec.written.contains_key(g) && (was.log[a].written.contains_key(g)
                || lends_region(was.log[a].lent, g)) implies place(was.log[a]) <= place(rec) by {
            assert(was.log[a].launch <= was.launched && was.log[a].begun <= was.launched);
        }
        lemma_ordered_push(was.log, rec);
        assert(record_ok(l2, len as int)) by {
            assert forall|t: LeaseKey| #[trigger]
                rec.lent.contains_key(t) implies read_from_last_writer(
                l2,
                len as int,
                rec.lent[t].region,
                rec.lent[t].value,
            ) by {
                let l = rec.lent[t];
                let g = l.region;
                reveal(read_from_last_writer);
                if !l.value.within(V::empty()) {
                    let j = choose|j: int| #[trigger]
                        wrote_last(was.log, len as int, g, j) && l.value.within(
                            was.log[j].written[g],
                        ) && was.log[j].launch <= l.stamp;
                    assert(l2[j] == was.log[j]);
                    assert forall|m: int| j < m < len implies !(
                    #[trigger] l2[m].written.contains_key(g)) by {
                        assert(l2[m] == was.log[m]);
                    }
                    assert(wrote_last(l2, len as int, g, j));
                }
            }
            assert forall|g: SlotRegion| #[trigger]
                rec.written.contains_key(g) implies lends_region(rec.lent, g) by {
                assert(rec.lent.contains_key(LeaseKey::Writing(g)));
            }
            assert forall|t: LeaseKey| #[trigger]
                rec.lent.contains_key(t) implies rec.lent[t].region.on_device() by {
                assert(keys.contains(t));
            }
        }
        // No record of this launch meets the new one in a region that one of them writes.
        assert(launch_apart(l2)) by {
            reveal(launch_apart);
            assert forall|j: int, k: int, g: SlotRegion|
                0 <= j < l2.len() && 0 <= k < l2.len() && j != k && l2[j].launch == l2[k].launch
                    && l2[k].launch > 0 && #[trigger] l2[k].written.contains_key(
                    g,
                ) implies !#[trigger] lends_region(l2[j].lent, g) by {
                if j < len && k < len {
                    assert(l2[j] == was.log[j] && l2[k] == was.log[k]);
                } else if k == len {
                    assert(l2[j] == was.log[j]);
                    if lends_region(was.log[j].lent, g) {
                        assert(lent_in(was.log, n, g));
                        assert(was.lease_ok(LeaseKey::Writing(g)));
                    }
                } else {
                    assert(l2[k] == was.log[k]);
                    if lends_region(rec.lent, g) {
                        let t = choose|t: LeaseKey| #[trigger]
                            rec.lent.contains_key(t) && rec.lent[t].region() == g;
                        assert(written_in(was.log, n, g));
                        assert(was.lease_ok(t));
                    }
                }
            }
        }
        // The leases take the launch.
        let wkeys = keys.filter(|k: LeaseKey| k is Writing);
        let m = Map::new(
            wkeys,
            |k: LeaseKey|
                SlotLease {
                    region: h0[k].region,
                    value: if written.contains_key(k->Writing_0) {
                        written[k->Writing_0]
                    } else {
                        h0[k].value
                    },
                    stamp: if written.contains_key(k->Writing_0) {
                        n
                    } else {
                        h0[k].stamp
                    },
                    lent_at: n,
                },
        );
        held.tokens.update(&mut self.auth, m);
        self.log = l2;
        lemma_shares_frame(was.auth@, self.auth@);
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            assert(was.auth@.contains_key(j) && was.lease_ok(j));
            let l = was.auth@[j];
            let g = l.region;
            lemma_in_push(was.log, rec, n, g);
            if wkeys.contains(j) {
                let nl = m[j];
                assert(self.auth@[j] == nl);
                if written.contains_key(g) {
                    V::lemma_within_refl(written[g]);
                    assert(wrote_last(l2, len as int + 1, g, len as int));
                } else {
                    assert(lent.contains_key(j));
                    lemma_traced_push(was.log, rec, g, l.value, l.stamp);
                }
            } else {
                assert(self.auth@[j] == l);
                assert(!written.contains_key(g)) by {
                    if written.contains_key(g) {
                        if let LeaseKey::Writing(h) = j {
                            assert(wkeys.contains(j));
                        }
                    }
                }
                assert(!(j is ReadShare) ==> !lends_region(rec.lent, g)) by {
                    if !(j is ReadShare) && lends_region(rec.lent, g) {
                        let t = choose|t: LeaseKey| #[trigger]
                            rec.lent.contains_key(t) && rec.lent[t].region() == g;
                        assert(was.lease_ok(t));
                        if let LeaseKey::Writing(h) = j {
                            assert(t != j);
                        }
                    }
                }
                if !(j is Free) {
                    lemma_traced_push(was.log, rec, g, l.value, l.stamp);
                } else {
                    lemma_lent_before_push(was.log, rec, g, free_tie(l));
                }
            }
        }
        assert forall|g: SlotRegion| #[trigger]
            keys.contains(LeaseKey::Writing(g)) implies held@[LeaseKey::Writing(g)]
            == m[LeaseKey::Writing(g)] by {
            assert(wkeys.contains(LeaseKey::Writing(g)));
        }
        assert forall|k2: int| 0 <= k2 < self.log.len() implies #[trigger] transfer_marked(
            self.log,
            self.transfers,
            k2,
        ) by {
            if k2 < len {
                assert(self.log[k2] == was.log[k2]);
                assert(transfer_marked(was.log, was.transfers, k2));
            }
        }
        assert(held@.dom() =~= old(held)@.dom());
        assert forall|h: SlotRegion| #[trigger] self.has_region(h) == was.has_region(h) by {
            assert(wkeys.subset_of(was.auth@.dom()));
            assert(self.auth@.contains_key(LeaseKey::Free(h)) == was.auth@.contains_key(
                LeaseKey::Free(h),
            ));
            assert(self.auth@.contains_key(LeaseKey::Writing(h)) == was.auth@.contains_key(
                LeaseKey::Writing(h),
            ));
        }
    }

    /// **A transfer on another queue ended well**: region `target`, whose `Free` lease is in
    /// `dst`, holds what lease `source` of `src` holds, and its `Writing` lease replaces the `Free`
    /// one. One record is appended (launch 0): it read the source and wrote the target, and stands
    /// where the `Free` lease's `lent_at` says the transfer began.
    pub(crate) proof fn copy_into(
        tracked &mut self,
        tracked src: &SlotLeases<V>,
        source: LeaseKey,
        tracked dst: &mut SlotLeases<V>,
        target: SlotRegion,
        id: nat,
    )
        requires
            old(self).inv() && src.owner() == old(self).id() && old(dst).owner() == old(self).id(),
            // It stands where it began, no earlier than the region was free.
            ({
                let free = old(dst)@[LeaseKey::Free(target)];
                free.since() <= free.lent_at()
            }),
            old(self).transfers().contains_key(id) && old(self).transfers()[id]
                == TransferState::Done(true),
            src@.contains_key(source) && !(source is Free),
            old(dst)@.contains_key(LeaseKey::Free(target)),
            old(dst)@[LeaseKey::Free(target)].since() <= old(self).completed(),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(dst).owner() == old(
                dst,
            ).owner(),
            final(self).evidence() == old(self).evidence(),
            final(self).transfers() == old(self).transfers(),
            final(self).log() == old(self).log().push(
                LaunchRecord {
                    launch: 0,
                    transfer: id,
                    begun: old(dst)@[LeaseKey::Free(target)].lent_at(),
                    lent: map![source => src@[source]],
                    written: map![target => src@[source].value()],
                },
            ),
            final(dst)@ == old(dst)@.remove(LeaseKey::Free(target)).insert(
                LeaseKey::Writing(target),
                final(dst)@[LeaseKey::Writing(target)],
            ),
            final(dst)@[LeaseKey::Writing(target)].region() == target,
            final(dst)@[LeaseKey::Writing(target)].value() == src@[source].value(),
            final(dst)@[LeaseKey::Writing(target)].written_at() == 0,
            final(dst)@[LeaseKey::Writing(target)].lent_at() == 0,
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        self.lemma_lease_of(src, source);
        let l = src@[source];
        let f = LeaseKey::Free(target);
        let k = LeaseKey::Writing(target);
        self.lemma_lease_of(dst, f);
        assert(l.region != target);
        let begun = dst@[f].lent_at;
        let len = self.log.len();
        let rec = LaunchRecord {
            launch: 0,
            transfer: id,
            begun,
            lent: map![source => l],
            written: map![target => l.value],
        };
        was.lemma_log_push(rec);
        let l2 = was.log.push(rec);
        assert(l2[len as int] == rec);
        // Every record that wrote or was lent the target stands no later than its `Free` lease's
        // stamp, and that is no later than when the transfer began.
        assert forall|a: int, g: SlotRegion|
            #![trigger rec.written.contains_key(g), was.log[a].written.contains_key(g)]
            #![trigger rec.written.contains_key(g), lends_region(was.log[a].lent, g)]
            0 <= a < len && rec.written.contains_key(g) && (was.log[a].written.contains_key(g)
                || lends_region(was.log[a].lent, g)) implies place(was.log[a]) <= place(rec) by {
            assert(g == target);
            reveal(free_tie);
            lemma_lent_before_place(was.log, target, free_tie(was.auth@[f]), a);
        }
        lemma_ordered_push(was.log, rec);
        assert(record_ok(l2, len as int)) by {
            assert forall|t: LeaseKey| #[trigger]
                rec.lent.contains_key(t) implies read_from_last_writer(
                l2,
                len as int,
                rec.lent[t].region,
                rec.lent[t].value,
            ) by {
                assert(t == source);
                reveal(read_from_last_writer);
                if !l.value.within(V::empty()) {
                    let j = choose|j: int| #[trigger]
                        wrote_last(was.log, len as int, l.region, j) && l.value.within(
                            was.log[j].written[l.region],
                        ) && was.log[j].launch <= l.stamp;
                    assert(l2[j] == was.log[j]);
                    assert forall|m: int| j < m < len implies !(
                    #[trigger] l2[m].written.contains_key(l.region)) by {
                        assert(l2[m] == was.log[m]);
                    }
                    assert(wrote_last(l2, len as int, l.region, j));
                }
            }
        }
        assert(launch_apart(l2)) by {
            reveal(launch_apart);
            assert forall|j: int, k2: int, g: SlotRegion|
                0 <= j < l2.len() && 0 <= k2 < l2.len() && j != k2 && l2[j].launch == l2[k2].launch
                    && l2[k2].launch > 0 && #[trigger] l2[k2].written.contains_key(
                    g,
                ) implies !#[trigger] lends_region(l2[j].lent, g) by {
                assert(j < len && k2 < len);
                assert(l2[j] == was.log[j] && l2[k2] == was.log[k2]);
            }
        }
        let tracked pf = dst.tokens.split_points_to(f);
        self.auth.delete_points_to(pf);
        let nl = SlotLease { region: target, value: l.value, stamp: 0, lent_at: 0 };
        let tracked p = self.auth.insert(k, nl);
        dst.tokens.combine_points_to(p);
        self.log = l2;
        V::lemma_within_refl(l.value);
        lemma_shares_frame(was.auth@, self.auth@);
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            if j != k {
                assert(was.auth@.contains_key(j) && j != f && was.lease_ok(j));
                let g = was.auth@[j].region;
                lemma_in_push(was.log, rec, was.launched, g);
                assert(g != target);
                if !(j is Free) {
                    lemma_traced_push(was.log, rec, g, was.auth@[j].value, was.auth@[j].stamp);
                } else {
                    // The lease read is not of a `Free` region.
                    assert(!lends_region(rec.lent, g)) by {
                        if lends_region(rec.lent, g) {
                            let t = choose|t: LeaseKey| #[trigger]
                                rec.lent.contains_key(t) && rec.lent[t].region() == g;
                            assert(t == source && l.region == g);
                        }
                    }
                    lemma_lent_before_push(was.log, rec, g, free_tie(was.auth@[j]));
                }
            } else {
                lemma_in_push(was.log, rec, was.launched, target);
                assert(wrote_last(l2, len as int + 1, target, len as int));
                // No launch in flight was lent the target: its `Free` lease waits for them all.
                if was.completed < was.launched && lent_in(was.log, was.launched, target) {
                    let i = choose|i: int|
                        0 <= i < was.log.len() && was.log[i].launch == was.launched
                            && #[trigger] lends_region(was.log[i].lent, target);
                    assert(record_ok(was.log, i));
                    lemma_lent_before_at(was.log, was.auth@[f], i);
                }
                if was.completed < was.launched && written_in(was.log, was.launched, target) {
                    let i = choose|i: int|
                        0 <= i < was.log.len() && was.log[i].launch == was.launched
                            && #[trigger] was.log[i].written.contains_key(target);
                    assert(record_ok(was.log, i));
                }
            }
        }
        assert forall|k2: int| 0 <= k2 < self.log.len() implies #[trigger] transfer_marked(
            self.log,
            self.transfers,
            k2,
        ) by {
            if k2 < len {
                assert(self.log[k2] == was.log[k2]);
                assert(transfer_marked(was.log, was.transfers, k2));
            }
        }
        assert(dst@ =~= old(dst)@.remove(f).insert(k, nl));
    }

    /// **The `Free` lease of `g` that a transfer takes says when the transfer began** (`lent_at`):
    /// the newest launch.
    pub(crate) proof fn stamp_free(
        tracked &mut self,
        tracked held: &mut SlotLeases<V>,
        g: SlotRegion,
        at: nat,
    )
        requires
            old(self).inv() && old(held).owner() == old(self).id(),
            old(held)@.contains_key(LeaseKey::Free(g)),
            at == old(self).launched(),
        ensures
            final(self).inv() && final(self).id() == old(self).id() && final(held).owner() == old(
                held,
            ).owner(),
            final(self).evidence() == old(self).evidence() && final(self).log() == old(self).log(),
            final(self).transfers() == old(self).transfers(),
            final(held)@ == old(held)@.insert(
                LeaseKey::Free(g),
                old(held)@[LeaseKey::Free(g)].with_lent_at(at),
            ),
            old(held)@[LeaseKey::Free(g)].lent_at() <= old(self).launched(),
            forall|h: SlotRegion| #[trigger] final(self).share_count(h) == old(self).share_count(h),
    {
        reveal(SlotOwnership::inv);
        let ghost was = *self;
        let k = LeaseKey::Free(g);
        self.lemma_lease_of(held, k);
        let l = self.auth@[k].with_lent_at(at);
        held.tokens.update(&mut self.auth, map![k => l]);
        lemma_shares_frame(was.auth@, self.auth@);
        lemma_lent_before_now(was.log, g, at);
        reveal(free_tie);
        assert forall|j: LeaseKey| #[trigger] self.auth@.contains_key(j) implies self.lease_ok(
            j,
        ) by {
            assert(was.auth@.contains_key(j) && was.lease_ok(j));
        }
        assert(held@ =~= old(held)@.insert(k, l));
    }
}

} // verus!
