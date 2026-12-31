//! **Restore**: a request gets a place for every page and state that it lacks, in each store of
//! pages (`EngineHandle::begin_restore`), and one copy each restores a page of one store, or the
//! state (`EngineHandle::choose_restore_copy`).
//!
//! The copies of one store follow the order of the token sequence; those of two stores may be
//! interleaved in any order. So a page may be restored whose steps the request slot already has
//! through another store. Then the steps are unchanged, and only that store is filled further
//! (`copy_was_restored`).
use super::*;
#[cfg(verus_keep_ghost)]
use super::super::super::{apart_rows::chain_true, full::steps_stay, taken::cells_of};
#[cfg(verus_keep_ghost)]
use super::super::calls::restore::extends_request_by_page;
#[cfg(verus_keep_ghost)]
use super::took::{had_in, lemma_comes_in, restore_fills_only_item};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::{states_seen::units_of, RequestSlotPages};
use coral_runtime_table_checks::request_cells::states_seen::StatesStoreHalf;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::{
    cell_log::takes,
    lineage::{input_edge, lemma_chain_low, lemma_chain_take, lemma_chain_unique, StepSchema},
    origins::padded,
};
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepGraph;

verus! {

/// **What one copy restored**, as the call that submitted it knows it.
pub ghost struct RestoreContents {
    /// The request slot.
    pub request_slot: int,
    /// The store that the page is for. `None`: only the state is restored.
    pub page_store: Option<int>,
    /// The steps that the request slot has after it, in any store.
    pub text: Seq<StepId>,
    /// How many of them the store of the page has: up to the end of the page. For a state, all.
    pub steps: int,
    /// The number of the last of these.
    pub last: nat,
    /// The places in the host cache that it reads for pages, a list for each store.
    pub pages: Ragged<u32>,
    /// The place in the host cache of the state, if that is restored.
    pub recurrent_state: Option<u32>,
    /// Who held the places in the host cache.
    pub host_pools: HostCachePools,
    /// Whether the request slot still lacks something after it.
    pub more: bool,
    /// The copies, from place to place.
    pub moves: Seq<KeptMove>,
}

/// **Record `record` restored `c`, and nothing else changed.** The log of the pools has one more
/// entry, for the steps that were restored. Each move is from a place that the prefix cache had
/// there into the request slot's own. The steps are a chain of the run, and no state was restored
/// except the one that is named. The store of the page has the steps up to the end of the page, and
/// every other store what it had. Once nothing is missing, each store has all of them.
#[verifier::opaque]
pub open spec fn copy_was_restored<O: OpList, R: StepRule<O>>(
    old: EngineHandle<O, R>,
    now: EngineHandle<O, R>,
    c: RestoreContents,
    record: u64,
) -> bool {
    let (x, y) = (old.pages(), now.pages());
    &&& y.restore_logged(x, c.request_slot, c.pages, c.text, c.steps, record)
        && x.restore_moves_match(
        c.host_pools,
        c.request_slot,
        RestoreRequest {
            steps: c.steps as usize,
            last: c.last as u64,
            pages: &c.pages,
            recurrent_state: c.recurrent_state,
            more: c.more,
        },
        c.moves,
    ) && old.goes_on_to(
        c.request_slot,
        c.text,
        c.steps,
        c.last,
    )
    // Each page that the record writes is held for it, under the copy with its own number, until
    // that copy's end is observed (`RequestSlotPages::copy_holds`).
    &&& y.record_pages_held(record, record - 1) && x.copy_holds().subset_of(
        y.copy_holds(),
    )
    // So is the unit that receives the state, listed under store -1.
    &&& c.recurrent_state is Some ==> c.moves.len() > 0 && y.copy_holds().contains(
        CopyHold { copy: record, store: -1, page: c.moves.last().device_place, alone: true },
    )
    // It does not mark any record as over (`EngineHandle::finished_record_count`).
    &&& y.stores().last_invocations().1 == x.stores().last_invocations().1
    &&& restore_fills_only_item(x, c) && filled_on(x, y, c)
    &&& y.chain(c.request_slot) == c.text && forall|p: int|
        0 <= p < x.stores().request_slot_holders().len() && p != c.request_slot
            ==> #[trigger] y.chain(p) == x.chain(p)
    &&& if c.recurrent_state is Some {
        y.one_state_came(x, c.request_slot, c.last)
    } else {
        y.adds_no_state(x)
    }
}

/// **Each store separately**: the store of the page is filled up to the end of that page, and no
/// other one further than before. The request slot lacks nothing only once every store has all its
/// steps.
#[verifier::opaque]
pub open spec fn filled_on(x: RequestSlotPages, y: RequestSlotPages, c: RestoreContents) -> bool {
    &&& forall|e: int|
        0 <= e < x.stores().count() && 0 < x.sizes()[e] ==> #[trigger] y.filled(e, c.request_slot)
            == if c.page_store == Some(e) {
            c.steps
        } else {
            x.filled(e, c.request_slot)
        }
    &&& y.bare(c.request_slot) == c.more && (!c.more ==> all_there(y, c.request_slot))
}

/// **Every store of request slot `q` has all the steps that the slot has.** This holds only once
/// the last piece of a restore was submitted, and the request does not run before that
/// (`EngineHandle::observe_request_slot_transfer_end`).
#[verifier::opaque]
pub open spec fn all_there(x: RequestSlotPages, q: int) -> bool {
    !x.bare(q) && forall|e: int|
        0 <= e < x.stores().count() && 0 < x.sizes()[e] ==> #[trigger] x.filled(e, q) == x.chain(
            q,
        ).len()
}

/// A request slot that lacks nothing has all its steps in every store, by the invariant of the
/// pools.
pub(super) proof fn lemma_all_there(x: RequestSlotPages, q: int)
    requires
        x.inv() && 0 <= q < x.stores().request_slot_holders().len()
            && x.stores().request_slot_holders()[q] is Some && !x.bare(q),
    ensures
        all_there(x, q),
{
    reveal(all_there);
    assert forall|e: int|
        0 <= e < x.stores().count() && 0 < x.sizes()[e] implies #[trigger] x.filled(e, q)
        == x.chain(q).len() by {
        x.lemma_request_slot_cells(e, q);
    }
}

/// What was restored is what `HostCache::next_back` named: the state, or one page of one store,
/// from that place of that store, up to that step.
// verus-lint: allow(no-new-open-spec): two cases of one place in the host cache
pub open spec fn copy_matches_next_restore(n: Option<NextRestore>, c: RestoreContents) -> bool {
    n matches Some(n) && c.last == n.step && if n.recurrent_state {
        n.kind == c.pages@.len() && c.page_store is None && c.recurrent_state == Some(n.host_place)
    } else {
        n.kind < c.pages@.len() && c.page_store == Some(n.kind as int) && c.recurrent_state is None
            && c.pages@[n.kind as int] == seq![n.host_place]
    }
}

/// **A step has one chain**: if two chains of the run contain it, they contain it at the same
/// place, with the same steps before it. So a page that one record offloaded and a page that
/// another restores hold the same steps, one by one, if their last steps are the same.
pub proof fn lemma_one_chain(
    d: StepGraph,
    g: StepSchema,
    a: Seq<StepId>,
    x: int,
    b: Seq<StepId>,
    y: int,
)
    requires
        chain_true(d, g, a) && chain_true(d, g, b) && 0 <= x < a.len() && 0 <= y < b.len() && a[x]
            == b[y],
    ensures
        x == y && a.take(x + 1) == b.take(y + 1),
        forall|i: int| 0 <= i <= x ==> #[trigger] a[i] == b[i],
{
    let e = input_edge(g)->0;
    lemma_chain_take(d, a.last(), e, a, x);
    lemma_chain_take(d, b.last(), e, b, y);
    lemma_chain_unique(d, a[x], e, a.take(x + 1), b.take(y + 1));
    assert(a.take(x + 1).len() == b.take(y + 1).len());
    assert forall|i: int| 0 <= i <= x implies #[trigger] a[i] == b[i] by {
        assert(a.take(x + 1)[i] == b.take(y + 1)[i]);
    }
}

impl HostCache {
    /// **Records that copy `copy` was submitted** for the request that is served first: it reads
    /// the place `from` in the host cache. `more`: the request lacks more. `was`: who held the
    /// places in the host cache before the copy, and still does.
    fn note_restore_started(
        &mut self,
        copy: u64,
        from: Option<(usize, u32)>,
        more: bool,
        Ghost(was): Ghost<HostCachePools>,
    )
        requires
            old(self).places.inv() && rising(old(self).going@, old(self).newest) && old(self).newest
                < copy && old(self).waits@.len() > 0,
            forall|k: int|
                0 <= k < old(self).places.kinds().len() ==> (#[trigger] old(
                    self,
                ).places.kinds()[k]).last_launched_invocation() == copy,
            old(self).out matches Some(o) ==> !old(self).transfer_slot_idle && are_filled(
                was,
                o.1@,
                0,
            ),
            old(self).places.kinds().len() == was.kinds().len(),
            forall|k: int|
                0 <= k < was.kinds().len() ==> (#[trigger] old(self).places.kinds()[k]).pages()
                    == was.kinds()[k].pages(),
            forall|k: int, p: int|
                was.has(k, p) ==> #[trigger] old(self).places.kinds()[k].owner(p)
                    == was.kinds()[k].owner(p),
        ensures
            final(self).inv() && final(self).same_fills(old(self)),
    {
        let mut c = self.waits.remove(0);
        let request_slot = c.request_slot;
        if more {
            c.sent_count = c.sent_count.saturating_add(1);
            self.waits.insert(0, c);
        } else {
            self.rides.push(c);
        }
        self.set_place_read(from, true);
        let ghost going = self.going@;
        self.going.push(GoesBack { copy, request_slot, from });
        proof {
            reveal(HostCache::same_fills);
            lemma_rising_more(going, self.newest, self.going@.last(), copy);
            lemma_heard_all(self.places, copy);
            if self.out is Some {
                lemma_filled_same(self.places, was, (self.out->0).1@);
            }
        }
        self.newest = copy;
    }
}

/// Bytes of a token in a request's tokens.
const TOKEN_BYTES: usize = 4;

/// The places in the host cache that one copy reads for pages: a list for each of the `stores`, and
/// only that of store `kind` has one, `host_place`. For a state `kind` is `stores`, so all are
/// empty.
fn row_of(stores: usize, kind: usize, host_place: u32) -> (pages: Ragged<u32>)
    ensures
        pages@.len() == stores && forall|g: int|
            0 <= g < stores ==> #[trigger] pages@[g] == if g == kind {
                seq![host_place]
            } else {
                Seq::<u32>::empty()
            },
{
    let one = [host_place];
    let none: Vec<u32> = Vec::new();
    let mut pages: Ragged<u32> = Ragged::new();
    let mut e: usize = 0;
    while e < stores
        invariant
            e <= stores && pages@.len() == e && one@ =~= seq![host_place] && none@ =~= Seq::<
                u32,
            >::empty(),
            forall|g: int|
                0 <= g < e ==> #[trigger] pages@[g] == if g == kind {
                    seq![host_place]
                } else {
                    Seq::<u32>::empty()
                },
        decreases stores - e,
    {
        if e == kind {
            pages.push_row(&one);
        } else {
            pages.push_row(none.as_slice());
        }
        e += 1;
    }
    pages
}

impl<O: OpList, R: StepRule<O>> EngineHandle<O, R> {
    /// **Begins the restore of a request in the empty request slot `q`**: after the pages of `text`
    /// that are on the GPU, with a place for each that is in the host cache, as far as there is a
    /// state that the request can resume from. Returns the step that it will resume from, and how
    /// many tokens come before the point where it resumes. `None`: nothing of it is in the host
    /// cache, or a page or a unit is not free. Then nothing was allocated.
    pub fn begin_restore<C: PrefixMarks>(
        &mut self,
        a: &mut SessionPrefixCache<TieredMarks<C>>,
        f: &mut HostCache,
        q: usize,
        text: &[u8],
        upto: usize,
    ) -> (r: Option<(StepHandle, usize)>)
        requires
            old(self).inv() && old(a).inv(old(self).name()) && old(f).inv() && upto <= text@.len(),
        ensures
            final(self).only_pages(*old(self)) && final(a).inv(final(self).name()) && final(f).inv()
                && final(f).same_fills(old(f)),
    {
        proof {
            self.lemma_only_itself();
            reveal(HostCache::same_fills);
        }
        if q == f.mover {
            return None;
        }
        let r = self.claim_request_slot_for_restore(a, q, text, upto)?;
        f.waits.push(RestoringSlot { request_slot: q, lacks: r.lacks, sent_count: 0 });
        Some((r.step, r.bytes / TOKEN_BYTES))
    }

    /// **Submits record `record`, which is also copy `copy`, to restore the next page of the
    /// request that has waited longest**, or, after the last page, its state. There is one copy for
    /// each, so that no step waits long behind one. `None`: no request waits; or another copy still
    /// reads the place, for example for a request that left or that begins with the same tokens,
    /// and this one must wait for its end; or what was to be restored is gone. In the last case the
    /// request is told so (`HostCache::take_resolved_waits`), and its request slot is released, at
    /// once or after the last copy in flight for it.
    ///
    /// Its places in the host cache stay as they are while a request waits, since `choose_offload`
    /// does not reuse any then. If an offload ever ran beside a waiting request, a request whose
    /// page is gone would have to run its tokens again, and must not be ended.
    ///
    /// The restored steps are those of the page's own mark (`EngineHandle::cache_next`,
    /// `EngineHandle::cache_had`), and `there`, the session's half, records the state. The number
    /// beside the moves is how many steps the store of the page then has.
    pub fn choose_restore_copy<C: PrefixMarks>(
        &mut self,
        a: &SessionPrefixCache<TieredMarks<C>>,
        f: &mut HostCache,
        copy: u64,
        record: u64,
        there: &mut StatesStoreHalf,
    ) -> (m: Option<(Vec<KeptMove>, usize, Ghost<RestoreContents>)>)
        requires
            old(self).inv() && a.inv(old(self).name()) && old(f).inv() && record > old(
                self,
            ).pages().stores().last_invocations().0 && copy == record,
            old(there).name() == old(self).states_name(),
        ensures
            final(self).inv() && final(self).same_except_records(*old(self)) && final(self).steps()
                == old(self).steps() && a.inv(final(self).name()) && final(f).inv()
                && final(f).same_fills(old(f)),
            final(there).name() == old(there).name() && final(there).name()
                == final(self).states_name(),
            m is None ==> final(self).only_pages(*old(self)) && *final(there) == *old(there),
            m matches Some((moves, steps, came)) ==> copy_was_restored(
                *old(self),
                *final(self),
                came@,
                record,
            ) && moves@ == came@.moves && steps == came@.steps <= i64::MAX
                && copy_matches_next_restore(old(f).first_waiting_restore(), came@) && (
            came@.recurrent_state is Some ==> steps == old(self).pages().chain(
                came@.request_slot,
            ).len()) && final(there).seen() == units_of(final(self).pages()),
    {
        proof {
            self.lemma_only_itself();
            self.lemma_pages();
            reveal(HostCache::same_fills);
        }
        if copy <= f.newest || f.waits.is_empty() {
            return None;
        }
        // There is nothing to restore, or another copy still reads that place.

        let asked = f.next_back()?;
        let c = &f.waits[0];
        let (q, more) = (c.request_slot, c.lacks.len() - c.sent_count > 1);
        let Some((steps, Ghost(text))) = self.filled_after_restore(
            a,
            q,
            c.lacks.as_slice(),
            c.sent_count,
        ) else {
            self.give_up_restore(f, q);
            return None;
        };
        // A record stores a position as an `i64`.
        if steps > i64::MAX as usize || asked.recurrent_state != (asked.kind
            == self.pages.stores_here()) {
            self.give_up_restore(f, q);
            return None;
        }
        match self.start_restore(
            f,
            CopyNumbers { record, copy },
            (q, steps, Ghost(text)),
            (asked, more),
            there,
        ) {
            Some((moves, came)) => Some((moves, steps, came)),
            None => {
                self.give_up_restore(f, q);
                None
            },
        }
    }

    /// Submits the copy for the request that waits first: it restores what `what.0` names into
    /// request slot `at.0`, and the store then has the first `at.1` steps of `at.2`. `what.1`: more
    /// follows. `None`: the pools refuse it, and nothing changed.
    fn start_restore(
        &mut self,
        f: &mut HostCache,
        n: CopyNumbers,
        at: (usize, usize, Ghost<Seq<StepId>>),
        what: (NextRestore, bool),
        there: &mut StatesStoreHalf,
    ) -> (r: Option<(Vec<KeptMove>, Ghost<RestoreContents>)>)
        requires
            old(self).inv() && old(f).inv() && n.record > old(
                self,
            ).pages().stores().last_invocations().0 && n.copy == n.record && n.copy > old(f).newest
                && old(f).waits@.len() > 0,
            old(there).name() == old(self).states_name() && at.0 < old(
                self,
            ).pages().stores().request_slot_holders().len() && old(self).goes_on_to(
                at.0 as int,
                at.2@,
                at.1 as int,
                what.0.step as nat,
            ),
            what.0.recurrent_state == (what.0.kind == old(self).pages().stores().count()) && old(
                self,
            ).next_page_ends_at(at.0 as int, what.0.kind as int, at.1 as int),
        ensures
            r is None ==> *final(self) == *old(self) && *final(f) == *old(f) && *final(there)
                == *old(there),
            r matches Some((moves, came)) ==> {
                &&& final(self).inv() && final(self).same_except_records(*old(self))
                    && final(self).steps() == old(self).steps() && final(self).states_name() == old(
                    self,
                ).states_name()
                &&& final(f).inv() && final(f).same_fills(old(f)) && final(there).name() == old(
                    there,
                ).name() && final(there).seen() == units_of(final(self).pages())
                &&& copy_was_restored(*old(self), *final(self), came@, n.record) && moves@
                    == came@.moves
                &&& came@.request_slot == at.0 && came@.steps == at.1 && copy_matches_next_restore(
                    Some(what.0),
                    came@,
                ) && came@.more == what.1
                &&& came@.recurrent_state is Some ==> at.1 == old(self).pages().chain(
                    at.0 as int,
                ).len()
            },
    {
        let (asked, more) = what;
        let ghost host_pools = f.places;
        proof {
            reveal(HostCache::same_fills);
            reveal(heard_by);
        }
        let (moves, came) = self.apply_restore(&mut f.places, n, at, what, there)?;
        f.note_restore_started(
            n.copy,
            Some((asked.kind, asked.host_place)),
            more,
            Ghost(host_pools),
        );
        Some((moves, came))
    }

    /// **The pools take the copy**, and the handle says what was restored (`copy_was_restored`).
    /// The places in the host cache keep their holders, and their pools have recorded this copy.
    fn apply_restore(
        &mut self,
        places: &mut HostCachePools,
        n: CopyNumbers,
        at: (usize, usize, Ghost<Seq<StepId>>),
        what: (NextRestore, bool),
        there: &mut StatesStoreHalf,
    ) -> (r: Option<(Vec<KeptMove>, Ghost<RestoreContents>)>)
        requires
            old(self).inv() && old(places).inv() && n.record > old(
                self,
            ).pages().stores().last_invocations().0 && n.copy == n.record,
            forall|k: int|
                0 <= k < old(places).kinds().len() ==> n.copy > (#[trigger] old(
                    places,
                ).kinds()[k]).last_launched_invocation(),
            old(there).name() == old(self).states_name() && at.0 < old(
                self,
            ).pages().stores().request_slot_holders().len() && old(self).goes_on_to(
                at.0 as int,
                at.2@,
                at.1 as int,
                what.0.step as nat,
            ),
            what.0.recurrent_state == (what.0.kind == old(self).pages().stores().count()) && old(
                self,
            ).next_page_ends_at(at.0 as int, what.0.kind as int, at.1 as int),
        ensures
            r is None ==> *final(self) == *old(self) && *final(places) == *old(places)
                && *final(there) == *old(there),
            r matches Some((moves, came)) ==> {
                &&& final(self).inv() && final(self).same_except_records(*old(self))
                    && final(self).steps() == old(self).steps() && final(self).states_name() == old(
                    self,
                ).states_name()
                &&& final(there).name() == old(there).name() && final(there).seen() == units_of(
                    final(self).pages(),
                )
                &&& copy_was_restored(*old(self), *final(self), came@, n.record) && moves@
                    == came@.moves
                &&& came@.request_slot == at.0 && came@.steps == at.1 && copy_matches_next_restore(
                    Some(what.0),
                    came@,
                ) && came@.more == what.1
                &&& came@.recurrent_state is Some ==> at.1 == old(self).pages().chain(
                    at.0 as int,
                ).len()
                &&& final(places).inv() && final(places).kinds().len() == old(places).kinds().len()
                &&& forall|k: int|
                    0 <= k < old(places).kinds().len() ==> (
                    #[trigger] final(places).kinds()[k]).last_launched_invocation() == n.copy
                        && final(places).kinds()[k].pages() == old(places).kinds()[k].pages()
                &&& forall|k: int, p: int|
                    old(places).has(k, p) ==> #[trigger] final(places).kinds()[k].owner(p) == old(
                        places,
                    ).kinds()[k].owner(p)
            },
    {
        let (q, steps, Ghost(text)) = at;
        let (asked, more) = what;
        let recurrent_state = if asked.recurrent_state {
            Some(asked.host_place)
        } else {
            None
        };
        proof {
            self.lemma_pages();
        }
        if !self.pages.is_assigned(q) {
            return None;
        }
        let pages = row_of(self.pages.stores_here(), asked.kind, asked.host_place);
        let b = RestoreRequest { steps, last: asked.step, pages: &pages, recurrent_state, more };
        let mut moves: Vec<KeptMove> = Vec::new();
        proof {
            reveal(EngineHandle::goes_on_to);
        }
        let ghost host_pools = *places;
        if self.pages.launch_restore(n, q, &b, places, &mut moves, Ghost(text)).is_err() {
            return None;
        }
        let ghost came = RestoreContents {
            request_slot: q as int,
            page_store: if asked.recurrent_state {
                None
            } else {
                Some(asked.kind as int)
            },
            text,
            steps: steps as int,
            last: asked.step as nat,
            recurrent_state,
            host_pools,
            pages,
            more,
            moves: moves@,
        };
        self.recurrent_states.publish_units(there, Ghost(units_of(self.pages)));
        proof {
            old(self).lemma_alone(came, asked);
            old(self).lemma_restored(*self, came, n.record);
        }
        Some((moves, Ghost(came)))
    }

    /// Only one of these lists has a page, and it is the one that was asked for.
    proof fn lemma_alone(&self, c: RestoreContents, n: NextRestore)
        requires
            self.inv() && 0 <= c.request_slot < self.pages.stores().request_slot_holders().len()
                && n.recurrent_state == (n.kind == self.pages.stores().count())
                && self.next_page_ends_at(c.request_slot, n.kind as int, c.steps) && c.steps
                <= usize::MAX,
            c.page_store == if n.recurrent_state {
                None::<int>
            } else {
                Some(n.kind as int)
            } && c.recurrent_state == if n.recurrent_state {
                Some(n.host_place)
            } else {
                None
            },
            c.pages@.len() == self.pages.stores().count() && forall|g: int|
                0 <= g < c.pages@.len() ==> #[trigger] c.pages@[g] == if g == n.kind {
                    seq![n.host_place]
                } else {
                    Seq::<u32>::empty()
                },
        ensures
            restore_fills_only_item(self.pages, c),
            c.page_store is Some ==> 0 <= c.page_store->0 < c.pages@.len()
                && c.pages@[c.page_store->0] == seq![n.host_place],
            c.recurrent_state is Some ==> c.steps == self.pages.chain(c.request_slot).len(),
    {
        reveal(restore_fills_only_item);
        reveal(EngineHandle::next_page_ends_at);
        self.lemma_pages();
        self.pages.lemma_parts();
    }

    /// **How far one store of request slot `q` is filled once `lacks[at]` is restored**: for a
    /// page, one page more in its store; for a state, up to the slot's last step. Returns how many
    /// steps that store then has, and the request slot's steps, of which these are the first.
    /// `None`: they are not available any more.
    fn filled_after_restore<C: PrefixMarks>(
        &self,
        a: &SessionPrefixCache<TieredMarks<C>>,
        q: usize,
        lacks: &[Lacks],
        at: usize,
    ) -> (r: Option<(usize, Ghost<Seq<StepId>>)>)
        requires
            self.inv() && a.inv(self.name()) && at < lacks@.len(),
        ensures
            r matches Some((steps, text)) ==> q < self.pages().stores().request_slot_holders().len()
                && self.goes_on_to(
                q as int,
                text@,
                steps as int,
                lacks@[at as int].mark_id.step as nat,
            ) && self.next_page_ends_at(q as int, lacks@[at as int].kind as int, steps as int),
    {
        proof {
            self.lemma_pages();
            self.pages.lemma_parts();
            reveal(EngineHandle::goes_on_to);
            reveal(EngineHandle::next_page_ends_at);
        }
        if q >= self.pages.request_slot_count() {
            return None;
        }
        let (kind, of) = (lacks[at].kind, lacks[at].mark_id);
        let (stores, had) = (self.pages.stores_here(), self.pages.steps_of(q));
        let ghost own = self.pages.chain(q as int);
        // The load step belongs to no request.
        if of.step == 0 || kind > stores {
            return None;
        }
        if kind == stores {
            if had == 0 || self.pages.last_of(q)? != of.step {
                return None;
            }
            proof {
                self.lemma_had_text(q as int, had as int, of.step);
            }
            return Some((had, Ghost(own)));
        }
        // The pages of all stores have the same number of steps.

        let (size, _near, _back) = self.pages.reusable_prefix_shape()?;
        let steps = self.pages.filled_of(kind, q).checked_add(size)?;
        proof {
            assert(1 <= kind ==> self.pages.store_window_within(kind as int, _back as int));
        }
        if steps <= had {
            // Another store already has these steps.
            if !self.ask_had(a, q, lacks, at, (had - steps) / size, steps) {
                return None;
            }
            proof {
                self.lemma_had_text(q as int, steps as int, of.step);
            }
            return Some((steps, Ghost(own)));
        }
        // The next page after the request slot's last step.

        if had.checked_add(size)? != steps {
            return None;
        }
        let Ghost(text) = self.ask_next(a, q, of)?;
        proof {
            reveal(extends_request_by_page);
            self.lemma_now();
        }
        Some((steps, Ghost(text)))
    }

    /// The request slot's own steps satisfy `goes_on_to`, up to a step whose number is known.
    proof fn lemma_had_text(&self, q: int, steps: int, last: u64)
        requires
            self.inv() && 0 <= q < self.pages.stores().request_slot_holders().len() && 0 < steps
                <= self.pages.chain(q).len() && self.pages.chain(q)[steps - 1] == StepId(
                last as nat,
            ) && 0 < last,
            self.pages.chain(q).last().0 <= u64::MAX,
        ensures
            self.goes_on_to(q, self.pages.chain(q), steps, last as nat),
    {
        reveal(EngineHandle::goes_on_to);
        self.lemma_request_slot_chain(q);
        self.lemma_request_slot_steps_fit_u64(q);
    }

    /// **What the first waiting request needs next cannot be restored**: its place in the host
    /// cache holds something else, or no plan can restore it. The request is told so, and the
    /// requests after it do not wait for it.
    pub fn drop_lost_restore(&mut self, f: &mut HostCache)
        requires
            old(self).inv() && old(f).inv(),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv() && final(f).same_fills(old(f)),
    {
        proof {
            self.lemma_only_itself();
            reveal(HostCache::same_fills);
        }
        if f.next_back().is_some() && !f.waits.is_empty() {
            let q = f.waits[0].request_slot;
            self.give_up_restore(f, q);
        }
    }

    /// Gives up the restore for request slot `q`.
    fn give_up_restore(&mut self, f: &mut HostCache, q: usize)
        requires
            old(self).inv() && old(f).inv(),
        ensures
            final(self).only_pages(*old(self)) && final(f).inv() && final(f).same_fills(old(f)),
    {
        proof {
            broadcast use crate::session::control::pass_positions::group_names;

            reveal(HostCache::same_fills);
        }
        if !self.cancel_restore(f, q) {
            let _left = self.release_request_slot(q);
            f.tells(q, false);
        }
    }

    /// **Request slot `q` will have the steps `text`, and one store the first `steps` of them**, up
    /// to step `last`: a chain of the run that begins with the steps that the slot has. No step is
    /// listed that nothing restores: either `steps` is all of them, or the slot already has all of
    /// them through another store.
    #[verifier::opaque]
    pub open spec fn goes_on_to(&self, q: int, text: Seq<StepId>, steps: int, last: nat) -> bool {
        &&& 0 < steps <= text.len() && (steps == text.len() || text == self.pages().chain(q)) && 0
            < last && text[steps - 1] == StepId(last) && chain_true(
            self.steps().step_graph(),
            self.steps().schema(),
            text,
        )
        &&& self.pages().chain(q).is_prefix_of(text) && forall|j: int|
            0 <= j < text.len() ==> (#[trigger] text[j]).0 <= u64::MAX
    }

    /// **One page further**: `steps` is what store `kind` of request slot `q` has with one page
    /// more; or, for a state, whose kind is the number of stores, what the slot has.
    #[verifier::opaque]
    pub closed spec fn next_page_ends_at(&self, q: int, kind: int, steps: int) -> bool {
        let x = self.pages();
        0 <= kind <= x.stores().count() && if kind == x.stores().count() {
            steps == x.chain(q).len()
        } else {
            0 < x.sizes()[kind] && steps == had_in(x, q, kind) + x.sizes()[kind]
        }
    }

    /// The numbers of a request slot's steps fit in 64 bits.
    proof fn lemma_request_slot_steps_fit_u64(&self, q: int)
        requires
            self.inv() && 0 <= q < self.pages.stores().request_slot_holders().len()
                && self.pages.chain(q).len() > 0 && self.pages.chain(q).last().0 <= u64::MAX,
        ensures
            forall|j: int|
                0 <= j < self.pages.chain(q).len() ==> (#[trigger] self.pages.chain(q)[j]).0
                    <= u64::MAX,
    {
        let (own, d, g) = (self.pages.chain(q), self.steps.step_graph(), self.steps.schema());
        self.lemma_request_slot_chain(q);
        assert forall|j: int| 0 <= j < own.len() implies (#[trigger] own[j]).0 <= u64::MAX by {
            lemma_chain_low(d, own.last(), input_edge(g)->0, own, j);
        }
    }

    /// **The handle is right after a restore**: the request slot's chain is one of the run, the
    /// others are unchanged, and so is what the prefix cache depends on.
    proof fn lemma_restored(&self, now: Self, c: RestoreContents, record: u64)
        requires
            self.inv() && now == (EngineHandle {
                pages: now.pages,
                recurrent_states: now.recurrent_states,
                ..*self
            }),
            now.recurrent_states.since(units_of(now.pages)) && now.recurrent_states.name()
                == self.recurrent_states.name(),
            restore_fills_only_item(self.pages, c) && now.pages.inv() && self.goes_on_to(
                c.request_slot,
                c.text,
                c.steps,
                c.last,
            ) && 0 <= c.request_slot < self.pages.stores().request_slot_holders().len(),
            ({
                let (x, y) = (self.pages, now.pages);
                &&& y.restore_logged(x, c.request_slot, c.pages, c.text, c.steps, record)
                    && x.restore_moves_match(
                    c.host_pools,
                    c.request_slot,
                    RestoreRequest {
                        steps: c.steps as usize,
                        last: c.last as u64,
                        pages: &c.pages,
                        recurrent_state: c.recurrent_state,
                        more: c.more,
                    },
                    c.moves,
                ) && y.keeps_cache(x) && y.same_sizes(x) && y.stores().marks() == x.stores().marks()
                &&& y.record_pages_held(record, record - 1)
                &&& c.recurrent_state is Some ==> c.moves.len() > 0 && y.copy_holds().contains(
                    CopyHold {
                        copy: record,
                        store: -1,
                        page: c.moves.last().device_place,
                        alone: true,
                    },
                )
                &&& y.stores().last_invocations() == (
                    record as nat,
                    x.stores().last_invocations().1,
                ) && y.stores().request_slot_holders() == x.stores().request_slot_holders()
                    && y.stores().request_slot_holders()[c.request_slot] is Some && y.bare(
                    c.request_slot,
                ) == c.more
                &&& y.chain(c.request_slot) == c.text.take(x.steps_then(c.request_slot, c.steps))
                &&& forall|e: int|
                    0 <= e < x.stores().count() && 0 < x.sizes()[e] ==> #[trigger] y.filled(
                        e,
                        c.request_slot,
                    ) == if RequestSlotPages::store_gets_page(c.pages, e) {
                        c.steps
                    } else {
                        x.filled(e, c.request_slot)
                    }
                &&& forall|p: int|
                    0 <= p < x.stores().request_slot_holders().len() && p != c.request_slot
                        ==> #[trigger] y.chain(p) == x.chain(p)
                &&& forall|p: int|
                    0 <= p < x.stores().request_slot_holders().len() ==> #[trigger] y.judged_to(p)
                        == x.judged_to(p)
                &&& if c.recurrent_state is Some {
                    y.one_state_came(x, c.request_slot, c.last)
                } else {
                    y.adds_no_state(x)
                }
            }),
        ensures
            now.inv() && now.same_except_records(*self) && now.steps() == self.steps()
                && now.states_name() == self.states_name() && copy_was_restored(
                *self,
                now,
                c,
                record,
            ),
    {
        broadcast use crate::session::control::pass_positions::group_names;

        let (x, y, d, g) = (self.pages, now.pages, self.steps.step_graph(), self.steps.schema());
        reveal(EngineHandle::goes_on_to);
        assert(c.text.take(x.steps_then(c.request_slot, c.steps)) =~= c.text);
        assert(filled_on(x, y, c)) by {
            lemma_comes_in(x, c);
            reveal(filled_on);
            if !c.more {
                lemma_all_there(y, c.request_slot);
            }
        }
        let t = takes(
            seq![x.request_of_copy(c.request_slot, c.pages, c.text, c.steps)],
            x.sizes(),
        ).copied();
        reveal(RequestSlotPages::restore_logged);
        assert(y.log().taken == padded(x.log().taken, record - 1, t.cells).push(t)
            && y.log().taken.len() == record);
        self.lemma_pages_came(now);
        assert(now.pages_stand());
        self.lemma_cells_same(t);
        assert forall|n: int| 0 <= n < y.log().taken.len() implies (
        #[trigger] y.log().taken[n]).cells == cells_of(self.stores@) by {
            if n < x.log().taken.len() {
                assert(y.log().taken[n] == x.log().taken[n]);
            }
        }
        assert(steps_stay(x, y)) by {
            reveal(steps_stay);
            assert forall|p: int|
                0 <= p < x.stores().request_slot_holders().len() implies #[trigger] x.judged_to(p)
                <= y.judged_to(p) <= y.chain(p).len() && x.chain(p).is_prefix_of(y.chain(p)) by {
                y.lemma_judged(p);
                if p != c.request_slot {
                    assert(x.chain(p) =~= y.chain(p).subrange(0, x.chain(p).len() as int));
                }
            }
        }
        self.seen.lemma_pages_kept(self.steps, x, y);
        self.full.lemma_stays(x, y);
        assert(now.inv());
        assert(now.same_except_records(*self));
        assert(copy_was_restored(*self, now, c, record)) by {
            reveal(copy_was_restored);
        }
    }
}

} // verus!
