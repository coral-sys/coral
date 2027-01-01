//! **What goes out to the host's memory** (`RequestSlotPages::launch_offload`). A request slot is
//! kept for the copy and takes the piece that the copy reads, and each value gets a free place in
//! the host cache.
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::origins::StoreCell;
#[cfg(verus_keep_ghost)]
use coral_memory_pools::{
    host_cache::mover,
    request_slots::{
        lemma_same_slots_facts, lemma_same_slots_itself, same_slots, units_stand,
        ways::{lemma_but_itself, lemma_but_twice, lemma_cached_twice},
    },
    units::RecurrentStatePool,
};

verus! {

/// The place in the host cache that `m` names was free, and a copy fills it now.
// verus-lint: allow(no-new-open-spec): one place before and behind the call
pub open spec fn newly_filled(
    was: HostCachePools,
    host_pools: HostCachePools,
    m: KeptMove,
) -> bool {
    &&& was.has(m.kind as int, m.host_place as int) && was.kinds()[m.kind as int].owner(
        m.host_place as int,
    ) is Free
    &&& host_pools.kinds()[m.kind as int].owner(m.host_place as int) == (PageOwner::SoleWriter {
        holder: mover(),
    })
}

/// One of the moves takes device place `device_place` of kind `kind`.
pub closed spec fn has_move(moves: Seq<KeptMove>, kind: int, device_place: u32) -> bool {
    exists|j: int|
        0 <= j < moves.len() && (#[trigger] moves[j]).kind == kind && moves[j].device_place
            == device_place
}

/// The index of that move.
pub proof fn lemma_that_move(moves: Seq<KeptMove>, kind: int, device_place: u32) -> (j: int)
    requires
        has_move(moves, kind, device_place),
    ensures
        0 <= j < moves.len() && moves[j].kind == kind && moves[j].device_place == device_place,
{
    choose|j: int|
        0 <= j < moves.len() && (#[trigger] moves[j]).kind == kind && moves[j].device_place
            == device_place
}

/// How many places of kind `k` are free. 0 if there is no such kind.
spec fn room(host_pools: HostCachePools, k: int) -> nat {
    if 0 <= k < host_pools.kinds().len() {
        host_pools.kinds()[k].free_page_count()
    } else {
        0
    }
}

/// Of the places in the host cache only those that the moves fill have changed.
#[verifier::opaque]
spec fn places_filled(
    was: HostCachePools,
    host_pools: HostCachePools,
    moves: Seq<KeptMove>,
) -> bool {
    &&& host_pools.inv() && host_pools.kinds().len() == was.kinds().len()
    &&& forall|k: int|
        0 <= k < was.kinds().len() ==> (#[trigger] host_pools.kinds()[k]).last_launched_invocation()
            == was.kinds()[k].last_launched_invocation() && host_pools.kinds()[k].pages()
            == was.kinds()[k].pages()
    &&& forall|k: int, p: int|
        was.has(k, p) ==> #[trigger] host_pools.kinds()[k].owner(p) == was.kinds()[k].owner(p)
            || was.kinds()[k].owner(p) is Free
    &&& forall|j: int| 0 <= j < moves.len() ==> newly_filled(was, host_pools, #[trigger] moves[j])
    &&& forall|i: int, j: int|
        0 <= i < j < moves.len() ==> (#[trigger] moves[i]).kind != (#[trigger] moves[j]).kind
            || moves[i].host_place != moves[j].host_place
}

/// Move `m` is for a page of the piece, or for its state.
spec fn named(pages: Ragged<u32>, unit: Option<u32>, m: KeptMove) -> bool {
    if m.kind < pages@.len() {
        pages@[m.kind as int].contains(m.device_place)
    } else {
        m.kind == pages@.len() && unit == Some(m.device_place)
    }
}

/// Each move is for a page of the piece or its state, and each of these has a move.
#[verifier::opaque]
spec fn all_named(pages: Ragged<u32>, unit: Option<u32>, moves: Seq<KeptMove>) -> bool {
    &&& forall|j: int| 0 <= j < moves.len() ==> named(pages, unit, #[trigger] moves[j])
    &&& forall|e: int, i: int|
        0 <= e < pages@.len() && 0 <= i < pages@[e].len() ==> has_move(
            moves,
            e,
            #[trigger] pages@[e][i],
        )
    &&& unit matches Some(p) ==> has_move(moves, pages@.len() as int, p)
}

/// One more place is filled.
proof fn lemma_one_filled(
    was: HostCachePools,
    mid: HostCachePools,
    now: HostCachePools,
    moves: Seq<KeptMove>,
    m: KeptMove,
)
    requires
        places_filled(was, mid, moves) && now.inv() && now.kinds().len() == mid.kinds().len()
            && mid.has(m.kind as int, m.host_place as int),
        mid.kinds()[m.kind as int].owner(m.host_place as int) is Free
            && now.kinds()[m.kind as int].owner(m.host_place as int) == (PageOwner::SoleWriter {
            holder: mover(),
        }),
        forall|j: int, x: int|
            mid.has(j, x) && !(j == m.kind && x == m.host_place)
                ==> #[trigger] now.kinds()[j].owner(x) == mid.kinds()[j].owner(x),
        forall|j: int|
            0 <= j < mid.kinds().len() ==> (#[trigger] now.kinds()[j]).last_launched_invocation()
                == mid.kinds()[j].last_launched_invocation() && now.kinds()[j].pages()
                == mid.kinds()[j].pages(),
    ensures
        places_filled(was, now, moves.push(m)),
{
    reveal(places_filled);
    let all = moves.push(m);
    assert(was.has(m.kind as int, m.host_place as int));
    assert(was.kinds()[m.kind as int].owner(m.host_place as int) is Free) by {
        assert(mid.kinds()[m.kind as int].owner(m.host_place as int) is Free);
    }
    assert forall|k: int| 0 <= k < was.kinds().len() implies (
    #[trigger] now.kinds()[k]).last_launched_invocation()
        == was.kinds()[k].last_launched_invocation() && now.kinds()[k].pages()
        == was.kinds()[k].pages() by {
        assert(mid.kinds()[k].last_launched_invocation()
            == was.kinds()[k].last_launched_invocation());
    }
    assert forall|k: int, p: int| was.has(k, p) implies #[trigger] now.kinds()[k].owner(p)
        == was.kinds()[k].owner(p) || was.kinds()[k].owner(p) is Free by {
        assert(mid.kinds()[k].pages() == was.kinds()[k].pages());
        assert(mid.has(k, p));
        assert(mid.kinds()[k].owner(p) == was.kinds()[k].owner(p) || was.kinds()[k].owner(
            p,
        ) is Free);
    }
    // An older move's place is the copy's already, so it is not this one, which was free.
    assert forall|j: int| 0 <= j < moves.len() implies newly_filled(was, now, #[trigger] moves[j])
        && (moves[j].kind != m.kind || moves[j].host_place != m.host_place) by {
        let o = moves[j];
        assert(newly_filled(was, mid, o));
        assert(mid.kinds()[o.kind as int].pages() == was.kinds()[o.kind as int].pages());
        assert(mid.has(o.kind as int, o.host_place as int));
    }
    assert forall|j: int| 0 <= j < all.len() implies newly_filled(was, now, #[trigger] all[j]) by {
        if j < moves.len() {
            assert(all[j] == moves[j]);
        }
    }
    assert forall|i: int, j: int| 0 <= i < j < all.len() implies (#[trigger] all[i]).kind != (
    #[trigger] all[j]).kind || all[i].host_place != all[j].host_place by {
        assert(all[i] == moves[i]);
        if j < moves.len() {
            assert(all[j] == moves[j]);
        }
    }
}

/// A move that was in the list is still there.
proof fn lemma_has_move(moves: Seq<KeptMove>, m: KeptMove, kind: int, device_place: u32)
    requires
        has_move(moves, kind, device_place) || m.kind == kind && m.device_place == device_place,
    ensures
        has_move(moves.push(m), kind, device_place),
{
    let all = moves.push(m);
    if has_move(moves, kind, device_place) {
        let j = choose|j: int|
            0 <= j < moves.len() && (#[trigger] moves[j]).kind == kind && moves[j].device_place
                == device_place;
        assert(all[j] == moves[j]);
    } else {
        assert(all[moves.len() as int] == m);
    }
}

/// Whether the piece has a page.
#[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
fn some_page(pages: &Ragged<u32>) -> bool {
    let mut e: usize = 0;
    while e < pages.rows()
        decreases pages@.len() - e,
    {
        if pages.row(e).len() > 0 {
            return true;
        }
        e += 1;
    }
    false
}

/// The first kind of which the host cache has fewer free places than the piece needs, if there is
/// one.
fn lacks_room(pages: &Ragged<u32>, recurrent_state: bool, host_pools: &HostCachePools) -> (k:
    Option<usize>)
    ensures
        k is None ==> (forall|e: int|
            0 <= e < pages@.len() ==> (#[trigger] pages@[e]).len() <= room(*host_pools, e)) && (
        recurrent_state ==> room(*host_pools, pages@.len() as int) > 0),
{
    let mut e: usize = 0;
    while e < pages.rows()
        invariant
            e <= pages@.len() && forall|x: int|
                0 <= x < e ==> (#[trigger] pages@[x]).len() <= room(*host_pools, x),
        decreases pages@.len() - e,
    {
        if host_pools.free_count(e) < pages.row(e).len() {
            return Some(e);
        }
        e += 1;
    }
    if recurrent_state && host_pools.free_count(e) == 0 {
        return Some(e);
    }
    None
}

/// **Gives each page of the piece, and the state in unit `unit`, a free place in the host cache**,
/// and lists a move for each.
fn fill_places(
    pages: &Ragged<u32>,
    unit: Option<u32>,
    host_pools: &mut HostCachePools,
    moves: &mut Vec<KeptMove>,
)
    requires
        old(host_pools).inv() && old(moves)@.len() == 0,
        forall|e: int|
            0 <= e < pages@.len() ==> (#[trigger] pages@[e]).len() <= room(*old(host_pools), e),
        unit is Some ==> room(*old(host_pools), pages@.len() as int) > 0,
    ensures
        places_filled(*old(host_pools), *final(host_pools), final(moves)@) && all_named(
            *pages,
            unit,
            final(moves)@,
        ),
{
    let ghost was = *host_pools;
    proof {
        reveal(places_filled);
    }
    let n = pages.rows();
    let mut e: usize = 0;
    while e < n
        invariant
            e <= n == pages@.len() && places_filled(was, *host_pools, moves@),
            forall|x: int| 0 <= x < n ==> (#[trigger] pages@[x]).len() <= room(was, x),
            forall|x: int| e <= x <= n ==> #[trigger] room(*host_pools, x) == room(was, x),
            forall|j: int| 0 <= j < moves@.len() ==> named(*pages, unit, #[trigger] moves@[j]),
            forall|x: int, y: int|
                0 <= x < e && 0 <= y < pages@[x].len() ==> has_move(
                    moves@,
                    x,
                    #[trigger] pages@[x][y],
                ),
        decreases n - e,
    {
        let m = pages.row(e).len();
        let mut i: usize = 0;
        while i < m
            invariant
                e < n == pages@.len() && i <= m == pages@[e as int].len() && m <= room(
                    was,
                    e as int,
                ) && places_filled(was, *host_pools, moves@),
                forall|x: int| e < x <= n ==> #[trigger] room(*host_pools, x) == room(was, x),
                room(*host_pools, e as int) == room(was, e as int) - i,
                forall|j: int| 0 <= j < moves@.len() ==> named(*pages, unit, #[trigger] moves@[j]),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < pages@[x].len() ==> has_move(
                        moves@,
                        x,
                        #[trigger] pages@[x][y],
                    ),
                forall|y: int|
                    0 <= y < i ==> has_move(moves@, e as int, #[trigger] pages@[e as int][y]),
            decreases m - i,
        {
            let device_place = pages.row(e)[i];
            fill_one(
                Ghost(was),
                KeptMove { kind: e, device_place, host_place: 0 },
                host_pools,
                moves,
                Ghost(*pages),
                Ghost(unit),
            );
            i += 1;
        }
        e += 1;
    }
    if let Some(device_place) = unit {
        fill_one(
            Ghost(was),
            KeptMove { kind: n, device_place, host_place: 0 },
            host_pools,
            moves,
            Ghost(*pages),
            Ghost(unit),
        );
    }
    proof {
        reveal(all_named);
    }
}

/// Finds one place for `m`, whose place in the host cache is not named yet.
fn fill_one(
    Ghost(was): Ghost<HostCachePools>,
    m: KeptMove,
    host_pools: &mut HostCachePools,
    moves: &mut Vec<KeptMove>,
    Ghost(pages): Ghost<Ragged<u32>>,
    Ghost(unit): Ghost<Option<u32>>,
)
    requires
        places_filled(was, *old(host_pools), old(moves)@) && room(*old(host_pools), m.kind as int)
            > 0 && named(pages, unit, m),
        forall|j: int| 0 <= j < old(moves)@.len() ==> named(pages, unit, #[trigger] old(moves)@[j]),
    ensures
        places_filled(was, *final(host_pools), final(moves)@),
        forall|k: int| #[trigger]
            room(*final(host_pools), k) == if k == m.kind {
                room(*old(host_pools), k) - 1
            } else {
                room(*old(host_pools), k) as int
            },
        forall|j: int|
            0 <= j < final(moves)@.len() ==> named(pages, unit, #[trigger] final(moves)@[j]),
        has_move(final(moves)@, m.kind as int, m.device_place) && forall|
            kind: int,
            device_place: u32,
        |
            has_move(old(moves)@, kind, device_place) ==> #[trigger] has_move(
                final(moves)@,
                kind,
                device_place,
            ),
{
    let ghost (mid, had) = (*host_pools, moves@);
    proof {
        reveal(places_filled);
    }
    let Some(to) = host_pools.take(m.kind) else {
        assert(false);
        return;
    };
    let one = KeptMove { host_place: to, ..m };
    moves.push(one);
    proof {
        lemma_one_filled(was, mid, *host_pools, had, one);
        lemma_has_move(had, one, m.kind as int, m.device_place);
        assert forall|kind: int, device_place: u32|
            has_move(had, kind, device_place) implies #[trigger] has_move(
            moves@,
            kind,
            device_place,
        ) by {
            lemma_has_move(had, one, kind, device_place);
        }
        assert forall|j: int| 0 <= j < moves@.len() implies named(
            pages,
            unit,
            #[trigger] moves@[j],
        ) by {
            if j < had.len() {
                assert(moves@[j] == had[j]);
            }
        }
    }
}

impl RequestSlotPages {
    /// **Copy `copy` goes out to the host's memory** and takes along what it reads: of each store
    /// the pages `pages`, each once, and the state after step `recurrent_state`, all of them held
    /// by the prefix cache. The piece may lie anywhere in a text: no page before it is looked at.
    /// `moves` names each value with the free place that it goes to.
    ///
    /// Request slot `q` holds them until `RequestSlotPages::transfer_ended`, even if the prefix
    /// cache lets them go. It was given out for this copy and has nothing else, and it is empty
    /// again after that end. Either everything is taken or nothing.
    ///
    /// # Errors
    /// `OffloadRefused`. Nothing changed then, and `moves` is empty.
    pub fn launch_offload(
        &mut self,
        copy: u64,
        q: usize,
        pages: &Ragged<u32>,
        recurrent_state: Option<u64>,
        host_pools: &mut HostCachePools,
        moves: &mut Vec<KeptMove>,
    ) -> (r: Result<(), OffloadRefused>)
        requires
            old(self).inv() && old(host_pools).inv(),
            forall|e: int| 0 <= e < pages@.len() ==> (#[trigger] pages@[e]).no_duplicates(),
            // The copies have numbers of their own, each higher than the one before it.
            forall|k: int|
                0 <= k < old(host_pools).kinds().len() ==> copy > (#[trigger] old(
                    host_pools,
                ).kinds()[k]).last_launched_invocation(),
        ensures
            final(self).inv() && final(host_pools).inv() && final(self).log() == old(self).log(),
            r is Err ==> *final(self) == *old(self) && *final(host_pools) == *old(host_pools)
                && final(moves)@.len() == 0,
            r is Ok ==> final(self).copy_in_flight(q as int) && final(self).moved(q as int)
                && final(self).stores().last_invocations() == old(self).stores().last_invocations()
                && final(self).keeps_cache(*old(self)) && final(self).adds_no_state(*old(self)),
            r is Ok ==> final(self).same_sizes(*old(self)) && final(self).stores().marks() == old(
                self,
            ).stores().marks(),
            r is Ok ==> final(self).copies(q as int) == seq![copy]
                && !final(self).failed_or_cancelled(q as int),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).failed_or_cancelled(x) == old(
                    self,
                ).failed_or_cancelled(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).copies(x) == old(self).copies(x),
            // The next copy's number has to be above this one.
            r is Ok ==> final(host_pools).kinds().len() == old(host_pools).kinds().len() && forall|
                k: int,
            |
                0 <= k < old(host_pools).kinds().len() ==> (
                #[trigger] final(host_pools).kinds()[k]).last_launched_invocation() == copy
                    && final(host_pools).kinds()[k].pages() == old(host_pools).kinds()[k].pages(),
            // And the unit of the state that it takes.
            r is Ok && recurrent_state is Some ==> (final(self).units() matches Some(u)
                && u.next_unit_words(q as int).read_unit <= u32::MAX
                && final(self).copy_holds().contains(
                CopyHold {
                    copy,
                    store: -1,
                    page: u.next_unit_words(q as int).read_unit as u32,
                    alone: false,
                },
            )),
            // **Nobody writes what the copy reads**: each record that wrote one of these pages is
            // over.
            r is Ok ==> forall|e: int, i: int|
                0 <= e < pages@.len() && 0 <= i < pages@[e].len() ==> final(self).settled(
                    e,
                    #[trigger] pages@[e][i] as int,
                ),
            // The request slot holds each page of the piece until the copy's end is told (`ways`).
            r is Ok ==> forall|e: int, i: int|
                0 <= e < pages@.len() && 0 <= i < pages@[e].len()
                    ==> final(self).copy_holds().contains(
                    CopyHold { copy, store: e, page: #[trigger] pages@[e][i], alone: false },
                ),
            r is Ok ==> pages@.len() == old(self).stores().count() && final(self).goes_out(
                *old(host_pools),
                *final(host_pools),
                q as int,
                *pages,
                recurrent_state,
                final(moves)@,
            ),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len()
                    ==> #[trigger] final(self).chain(x) == old(self).chain(x)
                    && final(self).judged_to(x) == old(self).judged_to(x),
            forall|x: int|
                0 <= x < old(self).stores().request_slot_holders().len() && x != q
                    ==> #[trigger] final(self).moved(x) == old(self).moved(x),
    {
        moves.clear();
        proof {
            assert(moves@ =~= Seq::<KeptMove>::empty());
        }
        // No copy goes for request slots that follow rounds.
        if self.by_round || !self.has_nothing(q) {
            return Err(OffloadRefused::NotHere);
        }
        if pages.rows() != self.cells.len() || recurrent_state.is_none() && !some_page(pages) {
            return Err(OffloadRefused::Nothing);
        }
        if let Err((store, place)) = self.stores.has_piece(pages) {
            return Err(OffloadRefused::NotKept { store, place });
        }
        if let Some(kind) = lacks_room(pages, recurrent_state.is_some(), host_pools) {
            return Err(OffloadRefused::Full { kind });
        }
        let ghost was = *self;
        proof {
            was.lemma_units_ready();
        }
        proof {
            was.lemma_piece_settled(*pages);
        }
        // This is the last step that can refuse, and it changes nothing if it does.
        if let Some(step) = recurrent_state {
            if !self.units.keeps_states() || !self.units.units_fit() || !self.units.is_state_rested(
                step,
            ) || !self.units.begin_state(q, step) {
                return Err(OffloadRefused::NoState);
            }
        }
        let ghost mid = self.stores;
        proof {
            if recurrent_state is None {
                lemma_same_slots_itself(was.units());
            }
            was.lemma_state_as_it_was(q as int);
            if recurrent_state is Some {
                reveal(RecurrentStatePool::unchanged_except);
                (self.units()->0).lemma_words(q as int);
            }
            mid.lemma_piece_stays(was.stores, *pages);
            was.lemma_nothing(mid, q as int);
        }
        self.stores.takes_piece(q, pages);
        proof {
            assert(self.stores.count() == was.stores.count()
                && self.stores.request_slot_holders().len()
                == was.stores.request_slot_holders().len() && q
                < self.stores.request_slot_holders().len()) by {
                reveal(Stores::slots_unchanged_except);
            }
        }
        proof {
            reveal(RecurrentStatePool::unchanged_except);
        }
        let unit = if recurrent_state.is_some() {
            self.units.read_unit(q)
        } else {
            None
        };
        fill_places(pages, unit, host_pools, moves);
        let ghost filled = *host_pools;
        proof {
            reveal(places_filled);
        }
        host_pools.launch_copy(copy);
        let r = self.ran[q];
        self.ran.set(q, RequestProgress { moved: true, bare: true, out: true, ..r });
        let mut t = SlotTransfers { copies: vec![], failed_or_cancelled: false };
        t.copies.push(copy);
        self.transfers.set(q, t);
        proof {
            reveal(Stores::slots_unchanged_except);
        }
        self.numbers.moved_all(q, Ghost(was.stores), Ghost(self.stores));
        proof {
            was.lemma_out_went(*self, mid, q as int);
            assert(self.copies(q as int) =~= seq![copy]);
            assert(self.goes_out(
                *old(host_pools),
                *host_pools,
                q as int,
                *pages,
                recurrent_state,
                moves@,
            )) by {
                if recurrent_state is Some {
                    self.stores.lemma_records();
                    crate::request_cells::state_units::lemma_units_match_facts(
                        self.stores,
                        self.units(),
                    );
                    (self.units()->0).lemma_reads(q as int);
                    (self.units()->0).lemma_words(q as int);
                    assert(self.settled_unit(
                        (self.units()->0).next_unit_words(q as int).read_unit as int,
                    )) by {
                        reveal(RequestSlotPages::settled_unit);
                    }
                }
                self.lemma_goes_out(
                    *old(host_pools),
                    filled,
                    *host_pools,
                    q as int,
                    *pages,
                    recurrent_state,
                    moves@,
                );
            }
            assert forall|e: int, i: int|
                0 <= e < pages@.len() && 0 <= i
                    < pages@[e].len() implies self.copy_holds().contains(
                CopyHold { copy, store: e, page: #[trigger] pages@[e][i], alone: false },
            ) by {
                assert(self.stores.holds_exactly_closed_pages(e, q as int, pages@[e]));
                assert(self.copies(q as int)[0] == copy);
                self.lemma_hold_has(copy, e, q as int, i);
            }
            if recurrent_state is Some {
                self.stores.lemma_records();
                crate::request_cells::state_units::lemma_units_match_facts(
                    self.stores,
                    self.units(),
                );
                (self.units()->0).lemma_reads(q as int);
                (self.units()->0).lemma_words(q as int);
                assert(self.copies(q as int)[0] == copy);
                self.lemma_hold_unit(
                    copy,
                    q as int,
                    (self.units()->0).next_unit_words(q as int).read_unit as u32,
                    false,
                );
            }
            assert forall|e: int, i: int|
                0 <= e < pages@.len() && 0 <= i < pages@[e].len() implies self.settled(
                e,
                #[trigger] pages@[e][i] as int,
            ) by {
                assert(was.settled(e, pages@[e][i] as int));
                self.lemma_settled_stays(was, e, pages@[e][i] as int);
            }
        }
        Ok(())
    }

    /// **Every record that wrote page `p` of store `e` is over**, as far as the log goes, so a copy
    /// that goes now reads the page after its last writer. It depends only on the log and on which
    /// records are over, so it stays true while the records of one transfer go.
    #[verifier::opaque]
    pub open spec fn settled(self, e: int, p: int) -> bool {
        forall|n: int, at: StoreCell|
            0 <= n < self.log().taken.len() && at.store == e && at.unit == p
                && #[trigger] self.log().taken[n].writes(at) ==> n
                < self.stores().last_invocations().1
    }

    /// It stays true as long as no record goes out and none that was over runs again.
    pub proof fn lemma_settled_stays(self, was: RequestSlotPages, e: int, p: int)
        requires
            was.settled(e, p) && self.log() == was.log() && was.stores().last_invocations().1
                <= self.stores().last_invocations().1,
        ensures
            self.settled(e, p),
    {
        reveal(RequestSlotPages::settled);
        assert forall|n: int, at: StoreCell|
            0 <= n < self.log().taken.len() && at.store == e && at.unit == p
                && #[trigger] self.log().taken[n].writes(at) implies n
            < self.stores().last_invocations().1 by {
            assert(was.log().taken[n].writes(at));
        }
    }

    /// The pools promise it of each page of a piece that they release.
    proof fn lemma_piece_settled(self, pages: Ragged<u32>)
        requires
            self.inv() && self.stores.piece_settled(pages) && pages@.len() == self.stores.count(),
        ensures
            forall|e: int, i: int|
                0 <= e < pages@.len() && 0 <= i < pages@[e].len() ==> self.settled(
                    e,
                    #[trigger] pages@[e][i] as int,
                ),
    {
        reveal(Stores::piece_settled);
        assert forall|e: int, i: int|
            0 <= e < pages@.len() && 0 <= i < pages@[e].len() implies self.settled(
            e,
            #[trigger] pages@[e][i] as int,
        ) by {
            let p = pages@[e][i] as int;
            reveal(RequestSlotPages::settled);
            assert forall|n: int, at: StoreCell|
                0 <= n < self.log().taken.len() && at.store == e && at.unit == p
                    && #[trigger] self.log().taken[n].writes(at) implies n
                < self.stores().last_invocations().1 by {
                self.lemma_writer_over(n, at);
            }
        }
    }

    /// **The last record that used unit `x` is over**, by the unit's own number. This is `settled`
    /// for a state. The session knows from the histories of its own stores which records left a
    /// state there, and joins the two facts (`states_stamped::lemma_named_stamped`).
    #[verifier::opaque]
    pub open spec fn settled_unit(self, x: int) -> bool {
        self.units() matches Some(u) && 0 < x < u.units() && u.at(x).used
            <= self.stores().last_invocations().1
    }

    /// Control: a unit whose last record is in flight is not settled.
    proof fn control_unit_not_settled(self, x: int)
        requires
            self.units() matches Some(u) && self.stores().last_invocations().1 < u.at(x).used,
        ensures
            !self.settled_unit(x),
    {
        reveal(RequestSlotPages::settled_unit);
    }

    /// Control: a page that a record in flight writes is not settled.
    proof fn control_not_settled(self, n: int, at: StoreCell)
        requires
            self.stores().last_invocations().1 <= n < self.log().taken.len()
                && self.log().taken[n].writes(at),
        ensures
            !self.settled(at.store, at.unit),
    {
        reveal(RequestSlotPages::settled);
    }

    /// Control: a request slot whose steps wait for a verdict and have states takes nothing out,
    /// whether each step has a state or only one step of a piece does.
    proof fn control_who_waits_takes_nothing_out(self, q: int)
        requires
            0 < self.state_units().unjudged(q),
        ensures
            !self.request_slot_holds_nothing(q),
    {
    }

    /// Whether request slot `q` has a holder but no step, no page, no state and no copy in flight.
    /// Such a request slot can take what goes out.
    #[allow(clippy::len_zero, reason = "Verus has no specification for a slice's is_empty")]
    fn has_nothing(&self, q: usize) -> (b: bool)
        requires
            self.inv(),
        ensures
            b ==> self.request_slot_holds_nothing(q as int),
    {
        if q >= self.ran.len() {
            return false;
        }
        let r = self.ran[q];
        proof {
            assert(self.ran_right(r, q as int));
            self.lemma_units_ready();
        }
        if !r.here || r.steps > 0 || r.waits > 0 || r.moved {
            return false;
        }
        if self.units.keeps_states() && self.units.read_next_unit_words(q).has_prior_state {
            return false;
        }
        let mut e: usize = 0;
        while e < self.cells.len()
            invariant
                self.inv() && self.bare_but_pages(q as int) && e <= self.cells@.len()
                    == self.stores.count(),
                forall|x: int|
                    0 <= x < e ==> (#[trigger] self.stores.store(x)).list(q as int).len() == 0,
            decreases self.cells@.len() - e,
        {
            if self.stores.pages_of(e, q).len() > 0 {
                return false;
            }
            e += 1;
        }
        true
    }

    /// Request slot `q` has a holder, and no step and no state.
    spec fn bare_but_pages(self, q: int) -> bool {
        &&& 0 <= q < self.stores.request_slot_holders().len()
            && self.stores.request_slot_holders()[q] is Some && self.state_units().unjudged(q) == 0
            && self.chains@[q].len() == 0 && !self.ran@[q].moved
        &&& self.units() matches Some(u) ==> u.prior_step(q) is None
    }

    /// Request slot `q` has a holder and nothing else.
    spec fn request_slot_holds_nothing(self, q: int) -> bool {
        &&& self.bare_but_pages(q)
        &&& forall|e: int|
            0 <= e < self.stores.count() ==> (#[trigger] self.stores.store(e)).list(q).len() == 0
    }

    /// The request slot begins after no page in every store, as taking a piece requires. `mid`: the
    /// stores once it has its state.
    proof fn lemma_nothing(self, mid: Stores, q: int)
        requires
            self.inv() && self.request_slot_holds_nothing(q) && mid.inv() && mid.unchanged_except(
                self.stores,
                -1,
            ) && mid.request_slot_holders() == self.stores.request_slot_holders(),
            forall|e: int|
                0 <= e < self.stores.count() ==> #[trigger] mid.store(e) == self.stores.store(e),
        ensures
            mid.count() == self.stores.count() && (mid.count() > 0
                ==> mid.request_slot_holders()[q]->0.first_open_pages.len() == mid.count()),
            forall|e: int|
                0 <= e < mid.count() ==> #[trigger] mid.holds_exactly_closed_pages(
                    e,
                    q,
                    Seq::empty(),
                ),
    {
        reveal(Stores::slots_unchanged_except);
        if mid.count() > 0 {
            assert(self.cells_right(0, q));
        }
        assert forall|e: int|
            0 <= e < mid.count() implies #[trigger] mid.holds_exactly_closed_pages(
            e,
            q,
            Seq::empty(),
        ) by {
            mid.lemma_request_slot(e, q);
            assert(mid.store(e) == self.stores.store(e));
            assert(mid.store(e).list(q) =~= Seq::<u32>::empty());
        }
    }

    /// If no state goes along, nothing of the stores has moved yet.
    pub(super) proof fn lemma_state_as_it_was(self, q: int)
        requires
            self.inv(),
        ensures
            self.stores.unchanged_except(self.stores, -1) && units_stand(
                self.units(),
                self.units(),
                q,
            ) && same_states(self.units(), self.units()),
    {
        lemma_but_itself(self.stores);
        self.stores.lemma_records();
        self.lemma_units_ready();
        if let Some(u) = self.units() {
            u.lemma_itself(q);
        }
    }

    /// **All is right after the call**: the request slot has the piece's pages and no step, and
    /// says nothing of what is in them. `mid`: the stores once it had its state.
    proof fn lemma_out_went(self, now: RequestSlotPages, mid: Stores, q: int)
        requires
            self.inv() && !self.by_round && self.request_slot_holds_nothing(q),
            now == (RequestSlotPages {
                stores: now.stores,
                units: now.units,
                ran: now.ran,
                transfers: now.transfers,
                numbers: now.numbers,
                ..self
            }),
            now.ran@ == self.ran@.update(
                q,
                RequestProgress { moved: true, bare: true, out: true, ..self.ran@[q] },
            ) && now.transfers@.len() == self.transfers@.len(),
            now.transfers@ == self.transfers@.update(q, now.transfers@[q])
                && !now.transfers@[q].failed_or_cancelled,
            now.numbers.right(now.stores) && now.numbers.issuer() == self.numbers.issuer(),
            mid.inv() && mid.unchanged_except(self.stores, -1) && mid.request_slot_holders()
                == self.stores.request_slot_holders() && mid.marks() == self.stores.marks()
                && now.state_units().unjudged(q) == 0,
            forall|e: int|
                0 <= e < self.stores.count() ==> #[trigger] mid.store(e) == self.stores.store(e),
            units_stand(self.units(), now.units(), q) && same_states(self.units(), now.units())
                && same_slots(self.units(), now.units()),
            now.stores.inv() && now.stores.unchanged_except(mid, q) && now.stores.marks()
                == mid.marks() && stays_cached(mid, now.stores),
            now.stores.request_slot_holders()[q] matches Some(s) && (mid.count() > 0
                ==> s.first_open_pages.len() == mid.count()),
            forall|e: int|
                0 <= e < mid.count() ==> (#[trigger] now.stores.store(e)).first(q) == mid.store(
                    e,
                ).first(q),
        ensures
            now.inv() && now.keeps_cache(self) && now.adds_no_state(self) && now.same_sizes(self)
                && now.stores.last_invocations() == self.stores.last_invocations(),
    {
        reveal(Stores::slots_unchanged_except);
        assert forall|x: int| 0 <= x < now.transfers@.len() implies now.transfers_right(
            #[trigger] now.transfers@[x],
            x,
        ) by {
            assert(self.transfers_right(self.transfers@[x], x));
        }
        assert(mid.unchanged_except(self.stores, q));
        lemma_but_twice(self.stores, mid, now.stores, q, q);
        now.lemma_same_sizes(self, q, q);
        now.lemma_unjudged_kept(self, q);
        now.lemma_units_after_lend(self, q);
        lemma_same_slots_facts(self.units(), now.units());
        now.lemma_ties_stay(self, q);
        self.lemma_no_rounds(now);
        now.lemma_ties_all(q);
        now.lemma_stamps_stay(self);
        now.lemma_only_copies_after_move(self, q);
        lemma_same_cached(self.stores, mid);
        lemma_cached_twice(self.stores, mid, now.stores);
        lemma_claims_stay(self.units(), now.units());
        now.lemma_keeps_by_log(self);
        assert(self.good@[q] <= self.chains@[q].len());
        assert forall|x: int| 0 <= x < now.ran@.len() implies now.ran_right(
            #[trigger] now.ran@[x],
            x,
        ) by {
            assert(self.ran_right(self.ran@[x], x));
        }
        assert forall|x: int| 0 <= x < now.stores.request_slot_holders().len() implies covers(
            #[trigger] now.state_units().unjudged(x) as int,
            now.chains@[x].len() - now.good@[x],
        ) by {
            assert(covers(
                self.state_units().unjudged(x) as int,
                self.chains@[x].len() - self.good@[x],
            ));
        }
        assert forall|e: int, x: int|
            0 <= e < now.stores.count() && 0 <= x
                < now.stores.request_slot_holders().len() implies #[trigger] now.cells_right(
            e,
            x,
        ) by {
            assert(self.cells_right(e, x));
            if x == q && 0 < self.sizes@[e] {
                assert(!self.out(q) && now.out(q));
                let (first, open, size) = (
                    self.first(e, q) as int,
                    self.stores.request_slot_holders()[q]->0.first_open_pages[e],
                    self.sizes@[e] as int,
                );
                assert(first == 0) by {
                    if first + open >= 1 {
                        lemma_mul_inequality(1, first + open, size);
                    }
                }
                assert(now.first(e, q) == mid.store(e).first(q));
            }
        }
    }

    /// The request slot has what the piece names, so each move of `fill_places` is for something
    /// that the request slot holds.
    proof fn lemma_goes_out(
        self,
        was: HostCachePools,
        filled: HostCachePools,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        recurrent_state: Option<u64>,
        moves: Seq<KeptMove>,
    )
        requires
            pages@.len() == self.stores.count() && forall|e: int|
                0 <= e < pages@.len() ==> #[trigger] self.stores.holds_exactly_closed_pages(
                    e,
                    q,
                    pages@[e],
                ),
            recurrent_state is Some ==> self.units() is Some && (self.units()->0).next_unit_words(
                q,
            ).read_unit <= u32::MAX,
            recurrent_state is Some ==> (self.units()->0).next_unit_words(q).read_unit < (
            self.units()->0).units() && (self.units()->0).state_in(
                (self.units()->0).next_unit_words(q).read_unit as int,
            ) == Some(recurrent_state->0 as nat),
            recurrent_state is Some ==> self.settled_unit(
                (self.units()->0).next_unit_words(q).read_unit as int,
            ),
            places_filled(was, filled, moves) && all_named(
                pages,
                self.state_read(q, recurrent_state),
                moves,
            ),
            host_pools.kinds().len() == filled.kinds().len() && forall|k: int, p: int|
                filled.has(k, p) ==> #[trigger] host_pools.kinds()[k].owner(p)
                    == filled.kinds()[k].owner(p),
        ensures
            self.goes_out(was, host_pools, q, pages, recurrent_state, moves),
    {
        reveal(RequestSlotPages::goes_out);
        reveal(places_filled);
        reveal(all_named);
        assert forall|j: int| 0 <= j < moves.len() implies self.is_out(
            was,
            host_pools,
            q,
            recurrent_state,
            #[trigger] moves[j],
        ) by {
            let m = moves[j];
            assert(newly_filled(was, filled, m) && named(
                pages,
                self.state_read(q, recurrent_state),
                m,
            ));
            assert(filled.has(m.kind as int, m.host_place as int));
            if m.kind < pages@.len() {
                assert(self.stores.holds_exactly_closed_pages(
                    m.kind as int,
                    q,
                    pages@[m.kind as int],
                ));
            }
        }
    }

    /// The unit that the copy reads, if a state goes along.
    spec fn state_read(self, q: int, recurrent_state: Option<u64>) -> Option<u32> {
        if recurrent_state is Some {
            Some((self.units()->0).next_unit_words(q).read_unit as u32)
        } else {
            None
        }
    }

    /// Move `m` of a copy out takes something that request slot `q` holds to a place in the host
    /// cache that was free and is now the copy's. If it is a state, it is the one after step
    /// `recurrent_state`.
    // verus-lint: allow(no-new-open-spec): one move of a copy out
    pub open spec fn is_out(
        self,
        was: HostCachePools,
        host_pools: HostCachePools,
        q: int,
        recurrent_state: Option<u64>,
        m: KeptMove,
    ) -> bool {
        &&& newly_filled(was, host_pools, m)
        &&& if m.kind < self.stores().count() {
            self.stores().store(m.kind as int).list(q).contains(m.device_place)
        } else {
            &&& m.kind == self.stores().count() && recurrent_state is Some && self.units() is Some
                && m.device_place == (self.units()->0).next_unit_words(
                q,
            ).read_unit
            // The unit holds the state after exactly that step, and no record in flight uses it.
            &&& self.settled_unit(m.device_place as int)
            &&& m.device_place < (self.units()->0).units() && (self.units()->0).state_in(
                m.device_place as int,
            ) == Some(recurrent_state->0 as nat)
        }
    }

    /// **What a copy out promises of its moves**: each takes a page or the state that the request
    /// slot holds to a place in the host cache that was free, no two go to one place, and every
    /// page of the piece goes, and the state too if one is named.
    #[verifier::opaque]
    pub open spec fn goes_out(
        self,
        was: HostCachePools,
        host_pools: HostCachePools,
        q: int,
        pages: Ragged<u32>,
        recurrent_state: Option<u64>,
        moves: Seq<KeptMove>,
    ) -> bool {
        &&& forall|j: int|
            0 <= j < moves.len() ==> self.is_out(
                was,
                host_pools,
                q,
                recurrent_state,
                #[trigger] moves[j],
            )
        &&& forall|i: int, j: int|
            0 <= i < j < moves.len() ==> (#[trigger] moves[i]).kind != (#[trigger] moves[j]).kind
                || moves[i].host_place != moves[j].host_place
        &&& forall|e: int, i: int|
            0 <= e < pages@.len() && 0 <= i < pages@[e].len() ==> has_move(
                moves,
                e,
                #[trigger] pages@[e][i],
            )
        &&& recurrent_state is Some ==> self.units() is Some && exists|p: u32|
            p == (self.units()->0).next_unit_words(q).read_unit && #[trigger] has_move(
                moves,
                pages@.len() as int,
                p,
            )
    }
}

} // verus!
