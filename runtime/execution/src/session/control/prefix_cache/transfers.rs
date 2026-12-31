//! **Transfers between the device and the host cache** (`HostCache`): which copies are in flight,
//! what each of them restores, and what its end changes. The tree says which marks have a page
//! where (`TieredMarks`), the pools say who holds each place (`HostCachePools`,
//! `RequestSlotPages`), and this module reports the same copy to both.
//!
//! **Offload** (`EngineHandle::choose_offload`): pages of a token sequence that no request reads,
//! from its end backwards, and the state after the last of them, if one is kept there. A request
//! slot of its own, the mover, holds these pages until the end of the copy was observed, whatever
//! the prefix cache evicts meanwhile. The mover gets only the pages of the copy, so no copy costs a
//! walk over the pages before them.
//!
//! **Restore** (`EngineHandle::begin_restore`): the request gets all its places, in each store of
//! pages, or nothing is allocated. One copy each restores a page that it lacks in one store, and
//! the last one the state (`EngineHandle::choose_restore_copy`).
//!
//! **The end of a copy** (`EngineHandle::observe_transfer_end`): only then does a mark get its new
//! place, and only then may the request run. The restored pages join the prefix cache too, all of
//! them after the whole restore. A copy that was cancelled or that failed changes no mark and lets
//! no request run.
//!
//! Which token sequence is offloaded, and that a request is restored whole or not at all, are
//! policies of this module and of the serving loop. No proof depends on them.
//!
//! This file has the host's side and the lookups; offloads, restores and the ends of copies have a
//! file each. `restore::copy_was_restored` says what a restore brings, and the session submits it
//! as a record of its own.
use super::super::marks::PrefixMarks;
use super::super::EngineHandle;
use super::asks::SessionPrefixCache;
use super::calls::restore::Lacks;
use super::tiered_marks::{TieredMarks, HostCachePlaces, MarkId};
pub use super::transfer_requests::{PAGE, STATE};
use super::calls::restore::WINDOW;
#[cfg(verus_keep_ghost)]
use super::transfer_requests::same_copies;
use coral_collections::ragged::Ragged;
use coral_collections::nested_lists::NestedLists;
use coral_runtime_table_checks::request_cells::host_transfers::{
    CopyNumbers, KeptMove, TransferProgress, RestoreRequest,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::host_transfers::CopyHold;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::host_cache::mover;
use coral_memory_pools::host_cache::HostCachePools;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::pool::PageOwner;
use coral_runtime_session_tables::lineage::StepHandle;
use coral_graph_ir::plugin::op::OpList;
use coral_runtime_plugin::plugin::step_rule::StepRule;
use vstd::prelude::*;

mod restore;
mod ends;
mod offload;
pub mod took;
#[cfg(verus_keep_ghost)]
pub use restore::{copy_matches_next_restore, copy_was_restored, lemma_one_chain};
pub use restore::RestoreContents;
mod whose;
#[cfg(verus_keep_ghost)]
pub use whose::{lemma_list_held, offload_list_valid};
pub use whose::{OffloadList, OffloadItem, RequestTextPages};

verus! {

/// A request that has a request slot and waits for what it lacks.
struct RestoringSlot {
    request_slot: usize,
    /// Everything that it lacks, in the order in which it is restored: store by store, each store's
    /// pages from the front to the end of the token sequence, and the state last.
    lacks: Vec<Lacks>,
    /// For how many of these the copy was submitted.
    sent_count: usize,
}

/// A restore in flight: its number among the copies, the request slot that it is for, and the place
/// in the host cache that it reads.
struct GoesBack {
    copy: u64,
    request_slot: usize,
    /// The kind of the place, and its number.
    from: Option<(usize, u32)>,
}

/// **What filled a place in the host cache**: the record that copied there, by the path's number,
/// and the number of the last step of its page, or of the step after which its state was kept.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct FilledBy {
    /// The record.
    pub record: u64,
    /// Its plan.
    pub plan: usize,
    /// The step.
    pub step: u64,
    /// The index of the page among those of the record, from 0; 0 for a state.
    pub page_index: u32,
}

/// What the next restore would bring: a page or a state, and its place in the host cache.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct NextRestore {
    /// The kind of that place: the index of the page's store, or, for a state, the number of
    /// stores. A place's own number means nothing without it.
    pub kind: usize,
    /// Whether it is a state and not a page.
    pub recurrent_state: bool,
    /// The place in the host cache.
    pub host_place: u32,
    /// The number of the step at the end of the page, or of the one after which the state was kept.
    pub step: u64,
}

/// **The host's side of the prefix cache**: who holds its places, and the copies in flight, oldest
/// first.
pub struct HostCache {
    places: HostCachePools,
    /// How many stores of pages the request slots have. This is also the kind of a state.
    stores: usize,
    /// The mover: the request slot that holds what is offloaded. `idle`: it is claimed but holds
    /// nothing.
    mover: usize,
    transfer_slot_idle: bool,
    /// The requests with a request slot whose copies were not all submitted yet, in the order in
    /// which they are served.
    waits: Vec<RestoringSlot>,
    /// Those whose copies were all submitted, but have not all ended.
    rides: Vec<RestoringSlot>,
    /// The offload in flight, of which there is at most one, by its number: each mark with the
    /// places in the host cache that it will have.
    out: Option<(u64, Vec<(MarkId, HostCachePlaces)>)>,
    /// That offload may be several records, one after the other, and is over with the last one:
    /// once this many records are observed (`HostCache::set_offload_end`). Until its last one is
    /// submitted, this is a number that no record reaches.
    until: u64,
    /// The restores in flight, oldest first.
    going: Vec<GoesBack>,
    /// By kind and place in the host cache, whether a restore reads it. So no lookup walks over the
    /// copies in flight, of which there may be many.
    read: NestedLists<bool>,
    /// By kind and place in the host cache, what filled it last. A restore names that record.
    filled_by: NestedLists<Option<FilledBy>>,
    /// The number of the last copy that was submitted, in either direction. The next one has a
    /// higher number.
    newest: u64,
    /// Those that are complete, and whose pages are not in the prefix cache yet.
    whole: Vec<RestoringSlot>,
    /// As a copy out was asked for last, none could go: the host's memory has no place for it and
    /// none comes free, or the mover got no request slot, or the piece was refused. Whoever wants
    /// room does not wait for one then.
    full: bool,
    /// How many last states of conversations can stay on the card while every request slot is
    /// taken, how many pages it has, and how many of the states' places a record with draft tokens
    /// may want beyond those that are set aside for it.
    device_limits: (usize, usize, usize),
    /// The request slots that are to be told, and whether each may run.
    resolved_waits: Vec<(usize, bool)>,
}

/// Place `p` of kind `kind` belongs to the offload, which fills it.
spec fn is_filled(places: HostCachePools, kind: usize, p: u32) -> bool {
    places.has(kind as int, p as int) && places.kinds()[kind as int].owner(p as int) == (
    PageOwner::SoleWriter { holder: mover() })
}

/// **The places in the host cache of the marks from `i` on belong to the offload**, no two marks
/// share one, and at most one mark of a copy has a state. A model that keeps states has no
/// windowed store, so if a mark has a state, none has a windowed page: the two kinds have the same
/// number.
#[verifier::opaque]
spec fn are_filled(places: HostCachePools, marks: Seq<(MarkId, HostCachePlaces)>, i: int) -> bool {
    &&& forall|j: int|
        i <= j < marks.len() ==> is_filled(places, PAGE, (#[trigger] marks[j]).1.page)
    &&& forall|j: int, k: int|
        i <= j < k < marks.len() ==> (#[trigger] marks[j]).1.page != (#[trigger] marks[k]).1.page
    &&& forall|j: int|
        i <= j < marks.len() && (#[trigger] marks[j]).1.recurrent_state is Some ==> is_filled(
            places,
            STATE,
            marks[j].1.recurrent_state->0,
        )
    &&& forall|j: int, k: int|
        i <= j < k < marks.len() && (#[trigger] marks[j]).1.recurrent_state is Some ==> (
        #[trigger] marks[k]).1.recurrent_state is None
    &&& forall|j: int|
        i <= j < marks.len() && (#[trigger] marks[j]).1.window is Some ==> is_filled(
            places,
            WINDOW,
            marks[j].1.window->0,
        )
    &&& forall|j: int, k: int|
        i <= j < k < marks.len() && (#[trigger] marks[j]).1.window is Some && (
        #[trigger] marks[k]).1.window is Some ==> marks[j].1.window != marks[k].1.window
    &&& forall|j: int, k: int|
        i <= j < marks.len() && i <= k < marks.len() && (
        #[trigger] marks[j]).1.recurrent_state is Some ==> (#[trigger] marks[k]).1.window is None
}

/// No pool has seen a copy with a number above `newest`, so the next copy may have any number after
/// it.
#[verifier::opaque]
spec fn heard_by(places: HostCachePools, newest: u64) -> bool {
    forall|k: int|
        0 <= k < places.kinds().len() ==> (#[trigger] places.kinds()[k]).last_launched_invocation()
            <= newest
}

/// Each restore in flight has a higher number than the one before it, and none a higher one than
/// the last copy that was submitted.
#[verifier::opaque]
spec fn rising(l: Seq<GoesBack>, newest: u64) -> bool {
    &&& forall|i: int, j: int|
        0 <= i < j < l.len() ==> (#[trigger] l[i]).copy < (#[trigger] l[j]).copy
    &&& forall|i: int| 0 <= i < l.len() ==> 0 < (#[trigger] l[i]).copy <= newest
}

/// `rising` still holds after a later copy that is not in the list.
proof fn lemma_rising_on(l: Seq<GoesBack>, newest: u64, later: u64)
    requires
        rising(l, newest) && newest <= later,
    ensures
        rising(l, later),
{
    reveal(rising);
}

/// `rising` still holds without one of them.
proof fn lemma_rising_out(l: Seq<GoesBack>, newest: u64, i: int)
    requires
        rising(l, newest) && 0 <= i < l.len(),
    ensures
        rising(l.remove(i), newest),
{
    reveal(rising);
    let m = l.remove(i);
    assert forall|x: int, y: int| 0 <= x < y < m.len() implies (#[trigger] m[x]).copy < (
    #[trigger] m[y]).copy by {
        assert(m[x] == l[if x < i {
            x
        } else {
            x + 1
        }] && m[y] == l[if y < i {
            y
        } else {
            y + 1
        }]);
    }
    assert forall|x: int| 0 <= x < m.len() implies 0 < (#[trigger] m[x]).copy <= newest by {
        assert(m[x] == l[if x < i {
            x
        } else {
            x + 1
        }]);
    }
}

/// `rising` holds with one more at the end.
proof fn lemma_rising_more(l: Seq<GoesBack>, newest: u64, x: GoesBack, copy: u64)
    requires
        rising(l, newest) && newest < copy && x.copy == copy,
    ensures
        rising(l.push(x), copy),
{
    reveal(rising);
    let m = l.push(x);
    assert forall|i: int, j: int| 0 <= i < j < m.len() implies (#[trigger] m[i]).copy < (
    #[trigger] m[j]).copy by {
        assert(m[i] == l[i] && (j < l.len() ==> m[j] == l[j]));
    }
    assert forall|i: int| 0 <= i < m.len() implies 0 < (#[trigger] m[i]).copy <= copy by {
        assert(i < l.len() ==> m[i] == l[i]);
    }
}

/// A list for each kind, in which no place is being read.
fn none_read(kinds: &[u32]) -> (r: NestedLists<bool>) {
    let mut all: NestedLists<bool> = NestedLists::with_lists(kinds.len());
    let mut k: usize = 0;
    while k < kinds.len()
        invariant
            all@.len() == kinds@.len(),
        decreases kinds@.len() - k,
    {
        let n = kinds[k] as usize;
        let mut one: Vec<bool> = Vec::with_capacity(n);
        while one.len() < n
            decreases n - one@.len(),
        {
            one.push(false);
        }
        all.put_list(k, one);
        k += 1;
    }
    all
}

/// A list for each kind, in which no place was filled.
fn none_filled(kinds: &[u32]) -> (r: NestedLists<Option<FilledBy>>)
    ensures
        forall|k: int, p: int|
            0 <= k < r@.len() && 0 <= p < r@[k].len() ==> (#[trigger] r@[k][p]) is None,
{
    let mut all: NestedLists<Option<FilledBy>> = NestedLists::with_lists(kinds.len());
    let mut k: usize = 0;
    while k < kinds.len()
        invariant
            all@.len() == kinds@.len(),
            forall|k: int, p: int|
                0 <= k < all@.len() && 0 <= p < all@[k].len() ==> (#[trigger] all@[k][p]) is None,
        decreases kinds@.len() - k,
    {
        let n = kinds[k] as usize;
        let mut one: Vec<Option<FilledBy>> = Vec::with_capacity(n);
        while one.len() < n
            invariant
                forall|p: int| 0 <= p < one@.len() ==> (#[trigger] one@[p]) is None,
            decreases n - one@.len(),
        {
            one.push(None);
        }
        all.put_list(k, one);
        k += 1;
    }
    all
}

/// Removes and returns the entry of request slot `q`.
fn taken(l: &mut Vec<RestoringSlot>, q: usize) -> (c: Option<RestoringSlot>) {
    let mut i: usize = 0;
    while i < l.len()
        invariant
            i <= l@.len(),
        decreases l@.len() - i,
    {
        if l[i].request_slot == q {
            return Some(l.remove(i));
        }
        i += 1;
    }
    None
}

/// Removes the entries of request slot `q`.
fn without(l: &mut Vec<RestoringSlot>, q: usize) {
    let mut i: usize = 0;
    while i < l.len()
        decreases l@.len() - i,
    {
        if l[i].request_slot == q {
            let _nobody = l.remove(i);
        } else {
            i += 1;
        }
    }
}

/// `are_filled` still holds after another copy that reads places and fills none.
proof fn lemma_filled_same(
    now: HostCachePools,
    was: HostCachePools,
    marks: Seq<(MarkId, HostCachePlaces)>,
)
    requires
        are_filled(was, marks, 0) && now.kinds().len() == was.kinds().len(),
        forall|k: int|
            0 <= k < was.kinds().len() ==> (#[trigger] now.kinds()[k]).pages()
                == was.kinds()[k].pages(),
        forall|k: int, p: int|
            was.has(k, p) ==> #[trigger] now.kinds()[k].owner(p) == was.kinds()[k].owner(p),
    ensures
        are_filled(now, marks, 0),
{
    lemma_filled_over(now, was, marks, 0);
}

/// If the last copy that every pool saw is `copy`, `heard_by` holds for it.
proof fn lemma_heard_all(places: HostCachePools, copy: u64)
    requires
        forall|k: int|
            0 <= k < places.kinds().len() ==> (
            #[trigger] places.kinds()[k]).last_launched_invocation() == copy,
    ensures
        heard_by(places, copy),
{
    reveal(heard_by);
}

/// The places that an offload fills are still its own when the copies up to `copy` are over, since
/// none of them waits for a copy.
proof fn lemma_filled_over(
    now: HostCachePools,
    was: HostCachePools,
    marks: Seq<(MarkId, HostCachePlaces)>,
    copy: u64,
)
    requires
        are_filled(was, marks, 0) && now.kinds().len() == was.kinds().len(),
        forall|k: int|
            0 <= k < was.kinds().len() ==> (#[trigger] now.kinds()[k]).pages()
                == was.kinds()[k].pages(),
        forall|k: int, p: int|
            was.has(k, p) && !was.kinds()[k].owner(p).waits_until(copy as nat)
                ==> #[trigger] now.kinds()[k].owner(p) == was.kinds()[k].owner(p),
    ensures
        are_filled(now, marks, 0),
{
    reveal(are_filled);
    assert forall|j: int| 0 <= j < marks.len() implies is_filled(
        now,
        PAGE,
        (#[trigger] marks[j]).1.page,
    ) by {
        assert(is_filled(was, PAGE, marks[j].1.page));
        assert(now.kinds()[PAGE as int].owner(marks[j].1.page as int)
            == was.kinds()[PAGE as int].owner(marks[j].1.page as int));
    }
    assert forall|j: int|
        0 <= j < marks.len() && (#[trigger] marks[j]).1.recurrent_state is Some implies is_filled(
        now,
        STATE,
        marks[j].1.recurrent_state->0,
    ) by {
        let p = marks[j].1.recurrent_state->0;
        assert(is_filled(was, STATE, p));
        assert(now.kinds()[STATE as int].owner(p as int) == was.kinds()[STATE as int].owner(
            p as int,
        ));
    }
    assert forall|j: int|
        0 <= j < marks.len() && (#[trigger] marks[j]).1.window is Some implies is_filled(
        now,
        WINDOW,
        marks[j].1.window->0,
    ) by {
        let p = marks[j].1.window->0;
        assert(is_filled(was, WINDOW, p));
        assert(now.kinds()[WINDOW as int].owner(p as int) == was.kinds()[WINDOW as int].owner(
            p as int,
        ));
    }
}

/// The larger number that is at most `upto` and below `n`, the number of a copy. `n` is 0: there is
/// none.
fn before(upto: u64, n: u64) -> (r: u64)
    ensures
        r <= upto && (n > 0 ==> r < n),
{
    if n == 0 || upto < n {
        upto
    } else {
        n - 1
    }
}

impl HostCache {
    /// What holds between two calls: the pools are right, an offload in flight holds the places
    /// that it fills, and the mover is then in use.
    pub closed spec fn inv(&self) -> bool {
        &&& self.places.inv() && heard_by(self.places, self.newest) && rising(
            self.going@,
            self.newest,
        )
        &&& self.out matches Some(o) ==> !self.transfer_slot_idle && are_filled(
            self.places,
            o.1@,
            0,
        )
    }

    /// What last filled place `p` of kind `k` in the host cache. `None`: nothing did, or there is
    /// no such place.
    pub closed spec fn filled(&self, k: int, p: int) -> Option<FilledBy> {
        if 0 <= k < self.filled_by@.len() && 0 <= p < self.filled_by@[k].len() {
            self.filled_by@[k][p]
        } else {
            None
        }
    }

    /// Every place was filled by the same as in `was`, and the same offload is in flight.
    #[verifier::opaque]
    pub open spec fn same_fills(&self, was: &Self) -> bool {
        &&& self.pending_offload() == was.pending_offload()
        &&& forall|k: int, p: int| #[trigger] self.filled(k, p) == was.filled(k, p)
    }

    /// Every place was filled by the same as in `was`.
    #[verifier::opaque]
    pub open spec fn same_filled_places(&self, was: &Self) -> bool {
        forall|k: int, p: int| #[trigger] self.filled(k, p) == was.filled(k, p)
    }

    /// The offload in flight, and the number of observed records with which it is over: a number
    /// that no record has, until its last one is submitted (`HostCache::set_offload_end`). `None`:
    /// there is none.
    pub closed spec fn pending_offload(&self) -> Option<(u64, u64)> {
        match self.out {
            Some(o) => Some((o.0, self.until)),
            None => None,
        }
    }

    /// What `Self::filled` says, as a query.
    pub fn filled_by(&self, kind: usize, p: u32) -> (b: Option<FilledBy>)
        ensures
            b == self.filled(kind as int, p as int),
    {
        match self.filled_by.get(kind, p as usize) {
            Some(b) => *b,
            None => None,
        }
    }

    /// Everything except what filled the places is as in `was`.
    pub closed spec fn only_fills(&self, was: &Self) -> bool {
        *self == (HostCache { filled_by: self.filled_by, ..*was })
    }

    /// Records what filled place `p` of kind `kind` in the host cache. The caller that submitted
    /// the record reports it, one call per place, once the path has the record.
    pub fn fills(&mut self, kind: usize, p: u32, by: FilledBy)
        ensures
            final(self).only_fills(old(self)) && (old(self).inv() ==> final(self).inv())
                && final(self).pending_offload() == old(self).pending_offload(),
            forall|k: int, x: int|
                (k, x) != (kind as int, p as int) ==> #[trigger] final(self).filled(k, x) == old(
                    self,
                ).filled(k, x),
            final(self).filled(kind as int, p as int) == old(self).filled(kind as int, p as int)
                || final(self).filled(kind as int, p as int) == Some(by),
    {
        let _was = self.filled_by.replace(kind, p as usize, Some(by));
    }

    /// How many copies are in flight: offloads, of which there is at most one, and restores.
    pub fn copies_in_flight(&self) -> (n: (u32, u32)) {
        let back = self.going.len();
        let out = if self.out.is_some() {
            1
        } else {
            0
        };
        (
            out,
            if back >= u32::MAX as usize {
                u32::MAX
            } else {
                back as u32
            },
        )
    }

    /// A place that waits for the copies up to `until` waits for one that is in flight.
    spec fn is_awaited(&self, until: nat) -> bool {
        ||| self.out matches Some(o) && 0 < o.0 <= until
        ||| exists|i: int|
            0 <= i < self.going@.len() && 0 < (#[trigger] self.going@[i]).copy <= until
    }

    /// **A copy has ended and was removed from the lists: frees the places in the host cache that
    /// wait for no other.** Copies may end in any order, and a released place waits for all copies
    /// submitted before. So the pools are told up to which number ALL have ended: up to the lowest
    /// one that is still in flight.
    fn frees(&mut self)
        requires
            old(self).inv(),
        ensures
            final(self).inv() && *final(self) == (HostCache {
                places: final(self).places,
                ..*old(self)
            }),
            forall|k: int, p: int|
                #![trigger final(self).places.kinds()[k].owner(p)]
                old(self).places.has(k, p) && old(self).places.kinds()[k].owner(p) is Going && old(
                    self,
                ).is_awaited(old(self).places.kinds()[k].owner(p)->last_user_invocation as nat)
                    ==> final(self).places.kinds()[k].owner(p) == old(self).places.kinds()[k].owner(
                    p,
                ),
    {
        let ghost was = *self;
        let mut upto = self.newest;
        if let Some(o) = &self.out {
            upto = before(upto, o.0);
        }
        // The first of them has the lowest number.

        if !self.going.is_empty() {
            upto = before(upto, self.going[0].copy);
        }
        self.places.finish_copies(upto);
        proof {
            reveal(rising);
            reveal(heard_by);
            assert forall|k: int| 0 <= k < self.places.kinds().len() implies (
            #[trigger] self.places.kinds()[k]).last_launched_invocation() <= self.newest by {
                assert(was.places.kinds()[k].last_launched_invocation() <= self.newest);
            }
            if self.out is Some {
                lemma_filled_over(self.places, was.places, (self.out->0).1@, upto);
            }
        }
    }

    /// Whether a restore in flight reads place `p` of kind `kind` in the host cache. No second one
    /// can read it before that one ends, since the path has lent the place's memory to it.
    fn is_place_being_read(&self, kind: usize, p: u32) -> (b: bool)
        ensures
            b == self.place_being_read(kind as int, p as int),
    {
        match self.read.get(kind, p as usize) {
            Some(b) => *b,
            None => false,
        }
    }

    /// **What the next restore would bring**: a page or a state, and its place in the host cache.
    /// `None`: no request waits, or another restore still reads that place.
    pub fn next_back(&self) -> (b: Option<NextRestore>)
        ensures
            b == self.first_waiting_restore(),
    {
        if self.waits.is_empty() {
            return None;
        }
        let c = &self.waits[0];
        if c.sent_count >= c.lacks.len() {
            return None;
        }
        let n = &c.lacks[c.sent_count];
        if self.is_place_being_read(n.kind, n.host_place) {
            return None;
        }
        Some(
            NextRestore {
                kind: n.kind,
                recurrent_state: n.kind == self.stores,
                host_place: n.host_place,
                step: n.mark_id.step,
            },
        )
    }

    /// The specification of `next_back`.
    pub closed spec fn first_waiting_restore(&self) -> Option<NextRestore> {
        let c = self.waits@[0];
        let n = c.lacks@[c.sent_count as int];
        if self.waits@.len() == 0 || c.sent_count >= c.lacks@.len() || self.place_being_read(
            n.kind as int,
            n.host_place as int,
        ) {
            None
        } else {
            Some(
                NextRestore {
                    kind: n.kind,
                    recurrent_state: n.kind == self.stores,
                    host_place: n.host_place,
                    step: n.mark_id.step,
                },
            )
        }
    }

    /// A restore reads that place.
    spec fn place_being_read(&self, k: int, p: int) -> bool {
        0 <= k < self.read@.len() && 0 <= p < self.read@[k].len() && self.read@[k][p]
    }

    /// The oldest copy in flight, in either direction, and with how many observed records it is
    /// over. A restore is one record, so its number says this too.
    pub fn oldest(&self) -> (c: Option<(u64, u64)>) {
        let back = if !self.going.is_empty() {
            Some((self.going[0].copy, self.going[0].copy))
        } else {
            None
        };
        match (&self.out, back) {
            (Some(o), Some(b)) => Some(
                if o.0 < b.0 {
                    (o.0, self.until)
                } else {
                    b
                },
            ),
            (Some(o), None) => Some((o.0, self.until)),
            (None, b) => b,
        }
    }

    /// **The offload is over once this many records are observed**, all of its own included. The
    /// caller that submitted them reports this after the last one. Until then the offload has no
    /// end.
    pub fn set_offload_end(&mut self, records: u64)
        ensures
            old(self).inv() ==> final(self).inv(),
            final(self).same_filled_places(old(self)),
            final(self).pending_offload() == match old(self).pending_offload() {
                Some(o) => Some((o.0, records)),
                None => None,
            },
    {
        proof {
            reveal(HostCache::same_filled_places);
        }
        self.until = records;
    }

    /// Records that a copy begins to read the place `from`, or that its end was observed.
    fn set_place_read(&mut self, from: Option<(usize, u32)>, on: bool)
        ensures
            *final(self) == (HostCache { read: final(self).read, ..*old(self) }),
    {
        if let Some((kind, p)) = from {
            let _was = self.read.replace(kind, p as usize, on);
        }
    }

    /// Forgets request slot `q`: nobody asks for it any more.
    pub fn forgets(&mut self, q: usize)
        ensures
            old(self).inv() ==> final(self).inv(),
            final(self).same_fills(old(self)),
    {
        proof {
            reveal(HostCache::same_fills);
        }
        without(&mut self.waits, q);
        without(&mut self.rides, q);
        without(&mut self.whole, q);
        let mut i: usize = 0;
        while i < self.resolved_waits.len()
            invariant
                *self == (HostCache {
                    waits: self.waits,
                    rides: self.rides,
                    whole: self.whole,
                    resolved_waits: self.resolved_waits,
                    ..*old(self)
                }),
            decreases self.resolved_waits@.len() - i,
        {
            if self.resolved_waits[i].0 == q {
                let _nobody = self.resolved_waits.remove(i);
            } else {
                i += 1;
            }
        }
    }

    /// Reports to request slot `q` that it has everything, or never will.
    pub fn tells(&mut self, q: usize, whole: bool)
        ensures
            old(self).inv() ==> final(self).inv(),
            final(self).same_fills(old(self)),
    {
        proof {
            reveal(HostCache::same_fills);
        }
        self.resolved_waits.push((q, whole));
    }

    /// The request slots that got everything that they lacked, or never will (`false`), since the
    /// last call.
    pub fn take_resolved_waits(&mut self) -> (l: Vec<(usize, bool)>)
        ensures
            old(self).inv() ==> final(self).inv(),
            final(self).same_fills(old(self)),
    {
        proof {
            reveal(HostCache::same_fills);
        }
        let mut l: Vec<(usize, bool)> = Vec::new();
        core::mem::swap(&mut l, &mut self.resolved_waits);
        l
    }

    /// The places in the host cache of mark `i` belong to the prefix cache from now on if `stays`,
    /// and otherwise to nobody.
    fn settles(
        &mut self,
        Ghost(marks): Ghost<Seq<(MarkId, HostCachePlaces)>>,
        i: usize,
        at: HostCachePlaces,
        stays: bool,
    )
        requires
            old(self).places.inv() && heard_by(old(self).places, old(self).newest) && i
                < marks.len() && marks[i as int].1 == at && are_filled(
                old(self).places,
                marks,
                i as int,
            ),
        ensures
            *final(self) == (HostCache { places: final(self).places, ..*old(self) })
                && final(self).places.inv() && heard_by(final(self).places, final(self).newest),
            are_filled(final(self).places, marks, i + 1),
    {
        let ghost was = self.places;
        proof {
            reveal(are_filled);
            assert(is_filled(was, PAGE, marks[i as int].1.page));
        }
        self.settles_one(PAGE, at.page, stays);
        let ghost mid = self.places;
        // The state after the step, or the windowed page: a mark has at most one of them, and both
        // are of the second kind.
        let second = match at.recurrent_state {
            Some(p) => Some(p),
            None => at.window,
        };
        if let Some(p) = second {
            proof {
                assert(is_filled(was, WINDOW, p));
                lemma_filled_still(mid, was, PAGE, at.page, WINDOW, p);
            }
            self.settles_one(WINDOW, p, stays);
        }
        proof {
            let now = self.places;
            // Every other place of the offload is still its own.
            assert forall|k: usize, x: u32|
                (k == PAGE && x != at.page || k == WINDOW && second != Some(x))
                    && #[trigger] is_filled(was, k, x) implies is_filled(now, k, x) by {
                lemma_filled_still(mid, was, PAGE, at.page, k, x);
                if let Some(p) = second {
                    lemma_filled_still(now, mid, WINDOW, p, k, x);
                }
            }
            assert forall|j: int| i + 1 <= j < marks.len() implies is_filled(
                now,
                PAGE,
                (#[trigger] marks[j]).1.page,
            ) by {
                assert(marks[i as int].1.page != marks[j].1.page && is_filled(
                    was,
                    PAGE,
                    marks[j].1.page,
                ));
            }
            assert forall|j: int|
                i + 1 <= j < marks.len() && (
                #[trigger] marks[j]).1.recurrent_state is Some implies is_filled(
                now,
                STATE,
                marks[j].1.recurrent_state->0,
            ) by {
                assert(marks[i as int].1.recurrent_state is None && marks[i as int].1.window is None
                    && is_filled(was, STATE, marks[j].1.recurrent_state->0));
            }
            assert forall|j: int|
                i + 1 <= j < marks.len() && (
                #[trigger] marks[j]).1.window is Some implies is_filled(
                now,
                WINDOW,
                marks[j].1.window->0,
            ) by {
                assert(marks[i as int].1.recurrent_state is None && marks[i as int].1.window
                    != marks[j].1.window && is_filled(was, WINDOW, marks[j].1.window->0));
            }
        }
    }

    /// The same for one place.
    fn settles_one(&mut self, kind: usize, p: u32, stays: bool)
        requires
            old(self).places.inv() && heard_by(old(self).places, old(self).newest) && is_filled(
                old(self).places,
                kind,
                p,
            ),
        ensures
            *final(self) == (HostCache { places: final(self).places, ..*old(self) })
                && final(self).places.inv() && heard_by(final(self).places, final(self).newest),
            final(self).places.unchanged_except(old(self).places, kind as int, p as int),
    {
        let ghost was = self.places;
        if stays {
            let _kept = self.places.keep_filled_place(kind, p);
        } else {
            self.places.cancel_fill(kind, p);
        }
        proof {
            reveal(heard_by);
            self.places.lemma_but(was, kind as int, p as int);
        }
    }
}

/// Another place of the offload is still its own.
proof fn lemma_filled_still(
    now: HostCachePools,
    was: HostCachePools,
    kind: usize,
    p: u32,
    k: usize,
    x: u32,
)
    requires
        now.unchanged_except(was, kind as int, p as int) && kind < was.kinds().len() && is_filled(
            was,
            k,
            x,
        ) && (k != kind || x != p),
    ensures
        is_filled(now, k, x),
{
    now.lemma_but(was, kind as int, p as int);
    assert(now.kinds()[k as int].pages() == was.kinds()[k as int].pages());
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **Creates the host's side**, with the given number of places in the host cache for each
    /// kind. `None`: there is no request slot or no store of pages; or `kinds` does not match the
    /// stores and states; or the model keeps states and has several stores, since a cache over a
    /// windowed store keeps none; or the last request slot is taken. That slot becomes the mover:
    /// the session was opened with one more for this.
    pub fn open_host_cache(&mut self, kinds: &[u32]) -> (f: Option<HostCache>)
        requires
            old(self).inv(),
        ensures
            final(self).only_pages(*old(self)),
            f matches Some(f) ==> f.inv() && f.pending_offload() is None && forall|k: int, p: int|
                (#[trigger] f.filled(k, p)) is None,
    {
        proof {
            self.lemma_only_itself();
            self.lemma_pages();
        }
        let recurrent_states = self.pages.stores_now().keeps_states();
        let request_slots = self.pages.request_slot_count();
        let stores = self.pages.stores_here();
        if request_slots == 0 || stores == 0 || stores > 1 && recurrent_states || kinds.len() != (
        if recurrent_states {
            2
        } else {
            stores
        }) || self.pages.is_assigned(request_slots - 1) {
            return None;
        }
        let mover = request_slots - 1;
        // The mover is claimed from the start, so that it has its own unit when states fill all the
        // others.
        let idle = self.claim_request_slot(mover);
        proof {
            self.lemma_pages();
            self.pages.lemma_parts();
        }
        // The other request slots are not claimed yet, and one of their units is set apart already.
        let s = self.pages.stores_now();
        // Each of the others may leave a state after each of its steps.
        let (steps, aside) = (s.most_steps(), s.free_units().saturating_sub(s.state_places(true)));
        #[allow(clippy::manual_saturating_arithmetic, reason = "Verus knows no saturating_mul")]
        let left = mover.checked_mul(steps).unwrap_or(usize::MAX);
        let wanted = if steps > 1 {
            left.saturating_sub(aside)
        } else {
            0
        };
        let card = (
            s.state_places(false).saturating_add(2).saturating_sub(request_slots),
            self.pages.spare(PAGE),
            wanted,
        );
        let places = HostCachePools::new(kinds);
        proof {
            reveal(heard_by);
            reveal(rising);
        }
        let read = none_read(kinds);
        let by = none_filled(kinds);
        Some(
            HostCache {
                places,
                stores,
                mover,
                transfer_slot_idle: idle,
                waits: Vec::new(),
                rides: Vec::new(),
                out: None,
                until: 0,
                going: Vec::new(),
                read,
                filled_by: by,
                newest: 0,
                whole: Vec::new(),
                full: false,
                device_limits: card,
                resolved_waits: Vec::new(),
            },
        )
    }

    /// **How many bytes of `text` a request could resume after if the pages in the host cache were
    /// restored**, within its first `upto`, and how many of these are on the GPU on that way. 0:
    /// nothing that it needs for this is in the host cache.
    pub fn lookup_restorable_prefix<C: PrefixMarks>(
        &self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        text: &[u8],
        upto: usize,
        now: u64,
    ) -> (n: (usize, usize))
        requires
            self.inv() && old(a).inv(self.name()) && upto <= text@.len(),
        ensures
            final(a).inv(self.name()),
    {
        self.ask_restorable_prefix(a, text, upto, now)
    }

    /// The same for the windowed pages: how many it lacks, and how many of that store are free.
    /// `None`: there is no such store.
    pub fn missing_window_pages<C: PrefixMarks>(
        &self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        text: &[u8],
        upto: usize,
        now: u64,
    ) -> (n: Option<(usize, usize)>)
        requires
            self.inv() && old(a).inv(self.name()) && upto <= text@.len(),
        ensures
            final(a).inv(self.name()),
    {
        self.window_page_requirements(a, text, upto, now)
    }
}

} // verus!
#[cfg(test)]
#[path = "transfers_tests.rs"]
mod tests;
