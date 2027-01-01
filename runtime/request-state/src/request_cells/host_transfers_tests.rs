//! A request goes to the host's memory and comes back to other places, beside a model of the memory
//! that says of each place which step's value lies in it. A copy moves nothing before its end is
//! told, though the steps' records are over long before. That is the latest that any queue allows,
//! so a place that is given away too early shows.
use super::{
    CopyNumbers, KeptMove, RestoreRefused, OffloadRefused, RequestSlotPages, TransferProgress,
    RestoreRequest,
};
use coral_collections::ragged::Ragged;
use coral_memory_pools::{cached::EvictedPage, host_cache::HostCachePools, request_slots::PageToOffer};
use std::collections::{BTreeMap, BTreeSet};
use vstd::prelude::Ghost;

/// Two steps to a page, one store of pages, and states.
const PAGE: usize = 2;
const STATE: usize = 1;
/// The request slot that is kept for copies out, and the one of the chat that goes and comes back.
const MOVER: usize = 3;
const REQUEST: usize = 2;

type Places = BTreeMap<(usize, u32), Vec<u64>>;

fn by_store(pages: &[Vec<u32>]) -> Ragged<u32> {
    Ragged::from_rows(&pages.iter().map(Vec::as_slice).collect::<Vec<_>>())
}

struct World {
    request_slots: RequestSlotPages,
    host_cache_pools: HostCachePools,
    device_values: Places,
    host_values: Places,
    record: u64,
    copy: u64,
    /// The restores in flight.
    going: BTreeSet<u64>,
}

impl World {
    fn new(pages: u32, units: usize) -> World {
        let request_slots =
            RequestSlotPages::new(&[pages], 4, 4, Some((units, 0, 0)), vec![PAGE], vec![None]);
        let host_cache_pools = HostCachePools::new(&[4, 2]);
        World {
            request_slots,
            host_cache_pools,
            device_values: Places::new(),
            host_values: Places::new(),
            record: 0,
            copy: 0,
            going: BTreeSet::new(),
        }
    }

    fn fill_request_slot(&mut self, q: usize, pages: usize) {
        assert!(self.request_slots.try_assign_request_slot(q));
        (0..pages).for_each(|_| assert!(self.request_slots.grow(0, q)));
    }

    /// Request slot `q` runs the steps `new` after those that it has, in a record that ends at
    /// once. Its batched request reads what lies there, which has to be `text`.
    fn runs(&mut self, q: usize, text: &[u64], new: &[u64]) {
        self.record += 1;
        let (list, last) = (
            self.request_slots.pages_of(0, q).to_vec(),
            new[new.len() - 1],
        );
        let had: Vec<u64> = list
            .iter()
            .filter_map(|p| self.device_values.get(&(0, *p)))
            .flatten()
            .copied()
            .collect();
        assert!(
            had.starts_with(text),
            "the pages hold {had:?}, and the chat took in {text:?}"
        );
        let mut words = vec![];
        assert!(self
            .request_slots
            .check_can_launch(q, text.last().copied(), None, new.len()));
        self.request_slots.launch(
            self.record,
            &[(q, last)],
            &[new.len()],
            &mut words,
            Ghost::assume_new(),
        );
        assert_eq!(words[0].has_prior_state, !text.is_empty());
        if let Some(last) = text.last() {
            assert_eq!(
                self.device_values[&(STATE, words[0].read_unit as u32)],
                [*last],
                "the state after the chat's last word"
            );
        }
        let all: Vec<u64> = text.iter().chain(new).copied().collect();
        for (p, piece) in list.iter().zip(all.chunks(PAGE)) {
            self.device_values.insert((0, *p), piece.to_vec());
        }
        self.device_values
            .insert((STATE, words[0].write_unit as u32), vec![last]);
        self.request_slots.complete_records_through(self.record);
        assert!(self.request_slots.judge_to(q, all.len()));
    }

    /// Steps 1 to 4 run at request slot 0, and the prefix cache has their two pages and the state
    /// after them. Nobody reads them.
    fn chat_rests(&mut self) -> Vec<u32> {
        self.fill_request_slot(0, 2);
        self.runs(0, &[], &[1, 2, 3, 4]);
        assert!(self.request_slots.keep_state(0).is_some());
        let list = self.request_slots.pages_of(0, 0).to_vec();
        let s = self.request_slots.lend();
        for page in 0..2 {
            s.queue_page_for_cache(PageToOffer {
                request_slot: 0,
                page_index: page,
            });
            assert!(s.offer(1));
        }
        self.request_slots.lend_units().claim_state(4);
        assert!(self.request_slots.leave(0));
        list
    }

    /// The cache lets these pages and the state after step `last` go on the GPU.
    fn cache_forgets(&mut self, list: &[u32], last: u64) {
        let gone: Vec<EvictedPage> = list
            .iter()
            .map(|p| EvictedPage {
                page: *p,
                state_step: None,
            })
            .collect();
        self.request_slots.lend().release_evicted_from_store(
            0,
            &gone,
            Ghost::assume_new(),
            Ghost::assume_new(),
        );
        self.request_slots.lend_units().withdraw_offered_state(last);
    }

    /// The idle chat goes out, and the cache lets go what it has on the GPU while the copy runs.
    /// `good`: whether the copy does its work. Returns what was copied, or was to be.
    fn chat_goes_out(&mut self, good: bool) -> Vec<KeptMove> {
        let list = self.chat_rests();
        assert!(self.request_slots.try_assign_request_slot(MOVER));
        self.copy += 1;
        let mut moves = vec![];
        let pages = [list.clone()];
        self.request_slots
            .launch_offload(
                self.copy,
                MOVER,
                &by_store(&pages),
                Some(4),
                &mut self.host_cache_pools,
                &mut moves,
            )
            .expect("it goes");
        assert_eq!(
            moves.iter().map(|m| m.kind).collect::<Vec<_>>(),
            [0, 0, STATE]
        );
        let unit = moves[2].device_place as usize;
        self.cache_forgets(&list, 4);
        // Another request wants room while the steps' records go on. It gets none of these places,
        // and the slot of the copies out cannot be left.
        assert!(!self.request_slots.leave(MOVER));
        self.fill_request_slot(1, self.request_slots.spare(0));
        self.runs(1, &[], &[31]);
        self.runs(1, &[31], &[32]);
        assert!(
            !self
                .request_slots
                .pages_of(0, 1)
                .iter()
                .any(|p| list.contains(p)),
            "the copy still reads these pages"
        );
        assert_ne!(
            self.request_slots.read_next_unit_words(1).write_unit,
            unit,
            "and this state"
        );
        assert!(self.request_slots.leave(1));
        for m in moves.iter().filter(|_| good) {
            self.host_values.insert(
                (m.kind, m.host_place),
                self.device_values[&(m.kind, m.device_place)].clone(),
            );
        }
        let room = (
            self.request_slots.spare(0),
            self.request_slots.lend_units().free_units(),
        );
        assert_eq!(
            self.request_slots.transfer_ended(self.copy, MOVER, good),
            TransferProgress::Vacated
        );
        assert_eq!(
            (
                self.request_slots.spare(0),
                self.request_slots.lend_units().free_units()
            ),
            (room.0 + 2, room.1 + 2),
            "the mover's own unit too"
        );
        for m in &moves {
            if good {
                assert!(self
                    .host_cache_pools
                    .keep_filled_place(m.kind, m.host_place));
            } else {
                self.host_cache_pools.cancel_fill(m.kind, m.host_place);
            }
        }
        self.observe_transfer_end(self.copy);
        moves
    }

    /// Submits a restore for the chat's request slot.
    fn asks(
        &mut self,
        q: usize,
        steps: usize,
        pages: &[Vec<u32>],
        recurrent_state: Option<u32>,
        more: bool,
    ) -> Result<Vec<KeptMove>, RestoreRefused> {
        let before = (
            self.request_slots.spare(0),
            self.request_slots.lend_units().free_units(),
        );
        // What is in the list before is discarded, whatever the answer.
        let mut moves = vec![KeptMove {
            kind: 9,
            device_place: 9,
            host_place: 9,
        }];
        let pages = &by_store(pages);
        let b = RestoreRequest {
            steps,
            last: steps as u64,
            pages,
            recurrent_state,
            more,
        };
        self.copy += 1;
        let r = self.request_slots.launch_restore(
            CopyNumbers {
                record: self.record + 1,
                copy: self.copy,
            },
            q,
            &b,
            &mut self.host_cache_pools,
            &mut moves,
            Ghost::assume_new(),
        );
        self.record += u64::from(r.is_ok());
        if r.is_ok() {
            self.going.insert(self.copy);
        }
        assert_eq!(
            (
                self.request_slots.spare(0),
                self.request_slots.lend_units().free_units()
            ),
            before
        );
        assert!(r.is_ok() || moves.is_empty());
        r.map(|()| moves)
    }

    /// The end of copy `copy` was seen. The host cache is told the number up to which ALL copies
    /// are over, since they may end in any order.
    fn observe_transfer_end(&mut self, copy: u64) {
        self.going.remove(&copy);
        let upto = self.going.first().map_or(self.copy, |c| c - 1);
        self.host_cache_pools.finish_copies(upto);
    }

    /// The copy of `moves` did its work, and its end is told.
    fn comes(&mut self, copy: u64, moves: &[KeptMove]) -> TransferProgress {
        for m in moves {
            self.device_values.insert(
                (m.kind, m.device_place),
                self.host_values[&(m.kind, m.host_place)].clone(),
            );
        }
        self.observe_transfer_end(copy);
        self.request_slots.transfer_ended(copy, REQUEST, true)
    }
}

fn host_places_of(moves: &[KeptMove], kind: usize) -> Vec<u32> {
    moves
        .iter()
        .filter(|m| m.kind == kind)
        .map(|m| m.host_place)
        .collect()
}

/// **Goes out, gives the old places to others, comes back to new ones, and the next token is
/// computed from what came back.** No batched request goes before the end of the copy was seen.
#[test]
fn a_chat_comes_back_to_other_places_and_runs_on() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    // Others take the old places and write there.
    w.fill_request_slot(0, 3);
    w.runs(0, &[], &[11, 12, 13, 14]);
    w.fill_request_slot(REQUEST, 3);
    let moves = w
        .asks(
            REQUEST,
            4,
            &[host_places_of(&out, 0)],
            Some(host_places_of(&out, STATE)[0]),
            false,
        )
        .expect("it goes");
    assert_eq!(moves.len(), 3);
    assert_eq!(
        moves
            .iter()
            .filter(|m| m.kind == 0)
            .map(|m| m.device_place)
            .collect::<Vec<_>>(),
        w.request_slots.pages_of(0, REQUEST)[..2]
    );
    assert!(
        !w.request_slots.check_can_launch(REQUEST, Some(4), None, 1)
            && w.request_slots.keep_state(REQUEST).is_none(),
        "it is not here yet"
    );
    // The cache lets the places in the host cache go while the copy runs: no copy out gets them.
    out.iter()
        .for_each(|m| assert!(w.host_cache_pools.release_place(m.kind, m.host_place)));
    assert_eq!(
        (
            w.host_cache_pools.free_count(0),
            w.host_cache_pools.free_count(STATE)
        ),
        (2, 1)
    );
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    assert_eq!(
        w.request_slots.transfer_ended(copy, REQUEST, true),
        TransferProgress::Unknown,
        "an end is told once"
    );
    assert_eq!(
        (
            w.host_cache_pools.free_count(0),
            w.host_cache_pools.free_count(STATE)
        ),
        (4, 2)
    );
    w.runs(REQUEST, &[1, 2, 3, 4], &[21, 22]);
    assert!(
        w.request_slots.keep_state(REQUEST).is_some(),
        "its state may stay for others as any"
    );
    w.runs(0, &[11, 12, 13, 14], &[15]);
}

/// The pages come in two pieces and the state with the second. Their ends are told in the opposite
/// order: the request slot runs after the last of them.
#[test]
fn a_chat_comes_back_in_pieces() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let (host_places, recurrent_state) = (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
    assert_eq!(
        w.asks(
            REQUEST,
            2,
            &[vec![host_places[0]]],
            Some(recurrent_state),
            true
        ),
        Err(RestoreRefused::State),
        "it comes with the last piece"
    );
    let first = w
        .asks(REQUEST, 2, &[vec![host_places[0]]], None, true)
        .expect("it goes");
    let a = w.copy;
    let last = w
        .asks(
            REQUEST,
            4,
            &[vec![host_places[1]]],
            Some(recurrent_state),
            false,
        )
        .expect("so does the last");
    let b = w.copy;
    assert_eq!((first.len(), last.len()), (1, 2));
    assert_eq!(
        w.asks(REQUEST, 4, &[vec![]], Some(recurrent_state), false),
        Err(RestoreRefused::NotHere),
        "the last piece went"
    );
    assert_eq!(w.comes(b, &last), TransferProgress::InProgress);
    assert!(!w.request_slots.check_can_launch(REQUEST, Some(4), None, 1));
    assert_eq!(w.comes(a, &first), TransferProgress::Runnable);
    w.runs(REQUEST, &[1, 2, 3, 4], &[5]);
}

/// **An early copy fails and the last one ends well**: the request slot waits for the last one, and
/// then the whole transfer has failed. It runs nothing, and nothing more goes for it.
#[test]
fn a_copy_that_failed_early_is_not_made_good_by_the_last_one() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let (host_places, recurrent_state) = (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
    w.asks(REQUEST, 2, &[vec![host_places[0]]], None, true)
        .expect("it goes");
    let a = w.copy;
    let last = w
        .asks(
            REQUEST,
            4,
            &[vec![host_places[1]]],
            Some(recurrent_state),
            false,
        )
        .expect("so does the last");
    let b = w.copy;
    w.observe_transfer_end(a);
    assert_eq!(
        w.request_slots.transfer_ended(a, REQUEST, false),
        TransferProgress::InProgress,
        "the last one writes still"
    );
    assert!(
        !w.request_slots.leave(REQUEST)
            && !w.request_slots.check_can_launch(REQUEST, Some(4), None, 1)
    );
    assert_eq!(w.comes(b, &last), TransferProgress::Vacated);
    // Its places are given to others once the copies' records are over too.
    assert_eq!(w.request_slots.spare(0), 3);
    w.request_slots.complete_records_through(w.record);
    assert_eq!(w.request_slots.spare(0), 6);
    // The request slot's next transfer knows nothing of it.
    w.fill_request_slot(REQUEST, 3);
    let moves = w
        .asks(REQUEST, 4, &[host_places], Some(recurrent_state), false)
        .expect("once more");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    w.runs(REQUEST, &[1, 2, 3, 4], &[5]);
}

/// **Page by page, front to end, and the state last in a copy of its own**, each under a record of
/// its own. Whatever order their ends are told in, the request slot runs only after all of them.
#[test]
fn a_chat_comes_back_page_by_page_and_its_state_last() {
    for order in [[0, 1, 2], [2, 0, 1], [1, 2, 0]] {
        let mut w = World::new(6, 9);
        let out = w.chat_goes_out(true);
        w.fill_request_slot(REQUEST, 3);
        let (host_places, recurrent_state) =
            (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
        let mut sent = vec![];
        for (steps, page) in [(2, host_places[0]), (4, host_places[1])] {
            let moves = w
                .asks(REQUEST, steps, &[vec![page]], None, true)
                .expect("a page goes");
            assert_eq!(
                moves
                    .iter()
                    .map(|m| (m.kind, m.host_place))
                    .collect::<Vec<_>>(),
                [(0, page)]
            );
            sent.push((w.copy, moves));
        }
        let moves = w
            .asks(REQUEST, 4, &[vec![]], Some(recurrent_state), false)
            .expect("the state goes by itself");
        assert_eq!(
            moves
                .iter()
                .map(|m| (m.kind, m.host_place))
                .collect::<Vec<_>>(),
            [(STATE, recurrent_state)]
        );
        sent.push((w.copy, moves));
        for (n, i) in order.into_iter().enumerate() {
            assert!(!w.request_slots.check_can_launch(REQUEST, Some(4), None, 1));
            let (copy, moves) = &sent[i];
            let said = w.comes(*copy, moves);
            assert_eq!(
                said,
                if n == 2 {
                    TransferProgress::Runnable
                } else {
                    TransferProgress::InProgress
                },
                "{order:?}, end {n}"
            );
        }
        w.runs(REQUEST, &[1, 2, 3, 4], &[5]);
    }
}

/// **The first piece ends before the last one is submitted**: nothing is in flight then, and still
/// the request slot may not run, since a piece that it needs never went.
#[test]
fn a_request_slot_waits_for_the_piece_that_was_not_handed_in() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let (host_places, recurrent_state) = (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
    let first = w
        .asks(REQUEST, 2, &[vec![host_places[0]]], None, true)
        .expect("it goes");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &first), TransferProgress::InProgress);
    assert!(
        !w.request_slots.check_can_launch(REQUEST, Some(2), None, 1)
            && w.request_slots.keep_state(REQUEST).is_none()
    );
    let last = w
        .asks(
            REQUEST,
            4,
            &[vec![host_places[1]]],
            Some(recurrent_state),
            false,
        )
        .expect("now the last");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &last), TransferProgress::Runnable);
    w.runs(REQUEST, &[1, 2, 3, 4], &[5]);
}

/// A request that is given up while its copy runs keeps all its places until the end of that copy,
/// though the steps' records are over, and gives them back then. It may be restored again.
#[test]
fn a_chat_that_goes_on_the_way_back_gives_nothing_on_before_the_copy_ended() {
    let mut w = World::new(3, 6);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 2);
    let (pages, recurrent_state) = (
        vec![host_places_of(&out, 0)],
        host_places_of(&out, STATE)[0],
    );
    let moves = w
        .asks(REQUEST, 4, &pages, Some(recurrent_state), false)
        .expect("it goes");
    let (copy, units) = (w.copy, w.request_slots.lend_units().free_units());
    assert!(
        !w.request_slots.leave(REQUEST)
            && w.request_slots.gives_up(REQUEST)
            && !w.request_slots.gives_up(1)
    );
    w.fill_request_slot(1, 1);
    w.runs(1, &[], &[31]);
    assert!(!w.request_slots.grow(0, 1), "the copy still writes there");
    assert_eq!(w.comes(copy, &moves), TransferProgress::Vacated);
    assert_eq!(
        (
            w.request_slots.spare(0),
            w.request_slots.lend_units().free_units()
        ),
        (2, units)
    );
    assert!(out
        .iter()
        .all(|m| w.host_cache_pools.cache_holds(m.kind, m.host_place)));
    w.fill_request_slot(REQUEST, 2);
    let moves = w
        .asks(REQUEST, 4, &pages, Some(recurrent_state), false)
        .expect("once more");
    let late = w.request_slots.transfer_ended(copy, REQUEST, true);
    assert_eq!(
        late,
        TransferProgress::Unknown,
        "the old copy's end says nothing of the new one"
    );
    // This one fails.
    let copy = w.copy;
    w.observe_transfer_end(copy);
    assert_eq!(
        (
            moves.len(),
            w.request_slots.transfer_ended(copy, REQUEST, false)
        ),
        (3, TransferProgress::Vacated)
    );
    assert!(!w.request_slots.check_can_launch(REQUEST, Some(4), None, 1));
}

/// A copy out that failed leaves nothing in the host's memory, and its places are free on both
/// sides.
#[test]
fn a_copy_out_that_failed_leaves_nothing() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(false);
    assert!(!out
        .iter()
        .any(|m| w.host_cache_pools.cache_holds(m.kind, m.host_place)));
    assert_eq!(
        (
            w.host_cache_pools.free_count(0),
            w.host_cache_pools.free_count(STATE)
        ),
        (4, 2)
    );
}

/// **A piece from the end of a text goes out by itself**: its last page and the state, and no page
/// before. What cannot go is refused by name, and nothing moved.
#[test]
fn a_piece_goes_out_whole_or_not_at_all() {
    let mut w = World::new(6, 9);
    let list = w.chat_rests();
    let asks = |w: &mut World, q: usize, pages: &[Vec<u32>], recurrent_state: Option<u64>| {
        let room = |w: &mut World| {
            (
                w.host_cache_pools.free_count(0),
                w.host_cache_pools.free_count(STATE),
                w.request_slots.lend_units().free_units(),
            )
        };
        let (before, mut moves) = (
            room(w),
            vec![KeptMove {
                kind: 9,
                device_place: 9,
                host_place: 9,
            }],
        );
        w.copy += 1;
        let r = w.request_slots.launch_offload(
            w.copy,
            q,
            &by_store(pages),
            recurrent_state,
            &mut w.host_cache_pools,
            &mut moves,
        );
        assert!(r.is_ok() || moves.is_empty() && before == room(w));
        r.map(|()| moves)
    };
    let last = [vec![list[1]]];
    assert_eq!(
        asks(&mut w, MOVER, &last, Some(4)),
        Err(OffloadRefused::NotHere)
    );
    assert!(w.request_slots.try_assign_request_slot(MOVER));
    assert_eq!(
        asks(&mut w, MOVER, &[vec![]], None),
        Err(OffloadRefused::Nothing)
    );
    assert_eq!(
        asks(&mut w, MOVER, &[], Some(4)),
        Err(OffloadRefused::Nothing)
    );
    let nobodys = (0..6).find(|p| !list.contains(p)).expect("four are");
    for place in [nobodys, 77] {
        assert_eq!(
            asks(&mut w, MOVER, &[vec![list[1], place]], Some(4)),
            Err(OffloadRefused::NotKept { store: 0, place })
        );
    }
    assert_eq!(
        asks(&mut w, MOVER, &last, Some(3)),
        Err(OffloadRefused::NoState)
    );
    let taken: Vec<_> = (0..4)
        .map(|_| w.host_cache_pools.take(0).expect("it is free"))
        .collect();
    assert_eq!(
        asks(&mut w, MOVER, &last, Some(4)),
        Err(OffloadRefused::Full { kind: 0 })
    );
    taken
        .iter()
        .for_each(|p| w.host_cache_pools.cancel_fill(0, *p));
    assert!(
        w.request_slots.pages_of(0, MOVER).is_empty()
            && !w.request_slots.read_next_unit_words(MOVER).has_prior_state
    );
    let moves = asks(&mut w, MOVER, &last, Some(4)).expect("it goes");
    let copy = w.copy;
    assert_eq!((moves.len(), moves[0].device_place), (2, list[1]));
    assert_eq!(
        asks(&mut w, MOVER, &last, None),
        Err(OffloadRefused::NotHere),
        "one copy a request slot"
    );
    // Only the cache holds the page before it: that page goes at once, and the piece waits for its
    // copy.
    w.cache_forgets(&list, 4);
    assert_eq!(w.request_slots.spare(0), 5);
    assert_eq!(
        (
            w.request_slots.transfer_ended(copy, MOVER, true),
            w.request_slots.spare(0)
        ),
        (TransferProgress::Vacated, 6)
    );
}

/// **A chat comes back twice**, and the second time it finds the end of its second question: what
/// came back the first time is the cache's again, so the page after it goes in as well.
#[test]
fn a_chat_comes_back_twice() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let moves = w
        .asks(
            REQUEST,
            4,
            &[host_places_of(&out, 0)],
            Some(host_places_of(&out, STATE)[0]),
            false,
        )
        .expect("it goes");
    assert!(
        !w.request_slots.page_stays(REQUEST, 0),
        "it is not here yet"
    );
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    assert!(!w.request_slots.page_stays(REQUEST, 2), "nothing ran there");
    assert!(
        (0..2).all(|k| w.request_slots.page_stays(REQUEST, k))
            && !w.request_slots.page_stays(REQUEST, 1),
        "once"
    );
    // The second question fills a third page. It goes in, since the one before it is the cache's.
    w.runs(REQUEST, &[1, 2, 3, 4], &[5, 6]);
    assert!(w.request_slots.keep_state(REQUEST).is_some());
    let list = w.request_slots.pages_of(0, REQUEST).to_vec();
    let s = w.request_slots.lend();
    s.queue_page_for_cache(PageToOffer {
        request_slot: REQUEST,
        page_index: 2,
    });
    assert!(s.offer(1));
    w.request_slots.lend_units().claim_state(6);
    assert!(w.request_slots.leave(REQUEST));
    // What is new goes out, and the GPU has nothing of the request.
    assert!(w.request_slots.try_assign_request_slot(MOVER));
    let mut more = vec![];
    w.copy += 1;
    let copy = w.copy;
    w.request_slots
        .launch_offload(
            copy,
            MOVER,
            &by_store(&[vec![list[2]]]),
            Some(6),
            &mut w.host_cache_pools,
            &mut more,
        )
        .expect("it goes");
    w.cache_forgets(&list, 6);
    for m in &more {
        w.host_values.insert(
            (m.kind, m.host_place),
            w.device_values[&(m.kind, m.device_place)].clone(),
        );
    }
    assert_eq!(
        w.request_slots.transfer_ended(copy, MOVER, true),
        TransferProgress::Vacated
    );
    more.iter()
        .for_each(|m| assert!(w.host_cache_pools.keep_filled_place(m.kind, m.host_place)));
    w.observe_transfer_end(copy);
    assert_eq!(w.request_slots.spare(0), 6);
    // Back to the end of the second question.
    w.fill_request_slot(REQUEST, 4);
    let host_places = [[host_places_of(&out, 0), host_places_of(&more, 0)].concat()];
    let moves = w
        .asks(
            REQUEST,
            6,
            &host_places,
            Some(host_places_of(&more, STATE)[0]),
            false,
        )
        .expect("it goes");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    w.runs(REQUEST, &[1, 2, 3, 4, 5, 6], &[7]);
}

/// **The GPU still has the front of a chat and the state after it, and only the rest comes back.**
/// The request slot stands on that state, which stays for others. What comes goes into the request
/// slot's own unit and not over it, so another request can begin at the front afterwards and finds
/// its state.
#[test]
fn what_comes_back_leaves_the_state_that_others_begin_from() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let moves = w
        .asks(
            REQUEST,
            4,
            &[host_places_of(&out, 0)],
            Some(host_places_of(&out, STATE)[0]),
            false,
        )
        .expect("it goes");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    assert!(
        (0..2).all(|k| w.request_slots.page_stays(REQUEST, k))
            && w.request_slots.keep_state(REQUEST).is_some()
    );
    w.request_slots.lend_units().claim_state(4);
    w.runs(REQUEST, &[1, 2, 3, 4], &[5, 6]);
    assert!(w.request_slots.keep_state(REQUEST).is_some());
    let list = w.request_slots.pages_of(0, REQUEST).to_vec();
    let s = w.request_slots.lend();
    s.queue_page_for_cache(PageToOffer {
        request_slot: REQUEST,
        page_index: 2,
    });
    assert!(s.offer(1));
    w.request_slots.lend_units().claim_state(6);
    assert!(w.request_slots.leave(REQUEST));
    // The last page and its state go out, and the GPU forgets only these.
    assert!(w.request_slots.try_assign_request_slot(MOVER));
    w.copy += 1;
    let (copy, mut more) = (w.copy, vec![]);
    let last = by_store(&[vec![list[2]]]);
    w.request_slots
        .launch_offload(
            copy,
            MOVER,
            &last,
            Some(6),
            &mut w.host_cache_pools,
            &mut more,
        )
        .expect("it goes");
    w.cache_forgets(&list[2..], 6);
    for m in &more {
        w.host_values.insert(
            (m.kind, m.host_place),
            w.device_values[&(m.kind, m.device_place)].clone(),
        );
    }
    assert_eq!(
        w.request_slots.transfer_ended(copy, MOVER, true),
        TransferProgress::Vacated
    );
    more.iter()
        .for_each(|m| assert!(w.host_cache_pools.keep_filled_place(m.kind, m.host_place)));
    w.observe_transfer_end(copy);
    // The chat begins after the front.
    assert!(w.request_slots.try_assign_request_slot(REQUEST));
    assert!(
        w.request_slots
            .lend()
            .begin_in(0, REQUEST, &list[..2], Ghost::assume_new())
            && w.request_slots.lend_units().begin_state(REQUEST, 4)
    );
    w.request_slots.begins(
        REQUEST,
        4,
        4,
        false,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    // A page for what is missing, and one for the token after it.
    assert!(w.request_slots.grow(0, REQUEST) && w.request_slots.grow(0, REQUEST));
    let words = w.request_slots.read_next_unit_words(REQUEST);
    assert_ne!(
        words.read_unit, words.write_unit,
        "it stands on a state that stays"
    );
    let moves = w
        .asks(
            REQUEST,
            6,
            &[host_places_of(&more, 0)],
            Some(host_places_of(&more, STATE)[0]),
            false,
        )
        .expect("it goes");
    let copy = w.copy;
    assert_eq!(
        (moves.len(), moves[1].device_place as usize),
        (2, words.write_unit)
    );
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    w.runs(REQUEST, &[1, 2, 3, 4, 5, 6], &[7]);
    // Another request begins at the front.
    assert!(
        w.request_slots.try_assign_request_slot(1)
            && w.request_slots.lend_units().begin_state(1, 4)
    );
    assert_eq!(
        w.device_values[&(
            STATE,
            w.request_slots.read_next_unit_words(1).read_unit as u32
        )],
        [4],
        "the state of the front lies there still"
    );
}

/// **No step is judged while a copy of the transfer is in flight, or after one failed**: a page
/// that is judged may go to the prefix cache, where another request reads it.
#[test]
fn no_step_is_judged_before_all_of_the_transfer_came() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let (host_places, recurrent_state) = (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
    let first = w
        .asks(REQUEST, 2, &[vec![host_places[0]]], None, true)
        .expect("it goes");
    let a = w.copy;
    assert!(
        !w.request_slots.judge_to(REQUEST, 2) && !w.request_slots.judge_to(REQUEST, 0),
        "the first piece writes still"
    );
    assert_eq!(w.comes(a, &first), TransferProgress::InProgress);
    assert!(
        !w.request_slots.judge_to(REQUEST, 2) && w.request_slots.judged_step_count(REQUEST) == 0,
        "one is to come"
    );
    let second = w
        .asks(REQUEST, 4, &[vec![host_places[1]]], None, true)
        .expect("it goes");
    let b = w.copy;
    let last = w
        .asks(REQUEST, 4, &[vec![]], Some(recurrent_state), false)
        .expect("it goes");
    let c = w.copy;
    w.observe_transfer_end(b);
    assert_eq!(
        (
            second.len(),
            w.request_slots.transfer_ended(b, REQUEST, false)
        ),
        (1, TransferProgress::InProgress)
    );
    assert!(
        !w.request_slots.judge_to(REQUEST, 4) && w.request_slots.judged_step_count(REQUEST) == 0,
        "a piece failed"
    );
    assert_eq!(w.comes(c, &last), TransferProgress::Vacated);
}

/// **Copies end in any order**: the cache lets go a page in the host cache that the first copy
/// reads, and the second copy ends first. Nobody gets the page before the first one ended too.
#[test]
fn a_host_cache_place_waits_for_the_copy_that_ends_last() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let (host_places, recurrent_state) = (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
    let first = w
        .asks(REQUEST, 2, &[vec![host_places[0]]], None, true)
        .expect("it goes");
    let a = w.copy;
    assert!(w.host_cache_pools.release_place(0, host_places[0]));
    let last = w
        .asks(
            REQUEST,
            4,
            &[vec![host_places[1]]],
            Some(recurrent_state),
            false,
        )
        .expect("it goes");
    let b = w.copy;
    assert_eq!(w.comes(b, &last), TransferProgress::InProgress);
    assert_eq!(
        w.host_cache_pools.free_count(0),
        2,
        "the first copy reads it still"
    );
    assert_eq!(w.comes(a, &first), TransferProgress::Runnable);
    assert_eq!(w.host_cache_pools.free_count(0), 3);
}

/// **No unit is free when a chat is to come back**: it gets no request slot, nobody loses anything
/// for it, and its places in the host cache stay its own. Once a request leaves, the chat comes
/// back whole.
#[test]
fn a_chat_that_finds_no_unit_stays_in_the_hosts_memory() {
    let mut w = World::new(6, 4);
    let out = w.chat_goes_out(true);
    // Others get request slots until no unit is left.
    w.fill_request_slot(0, 1);
    w.fill_request_slot(1, 1);
    w.runs(1, &[], &[31]);
    assert!(w.request_slots.try_assign_request_slot(MOVER));
    assert_eq!(w.request_slots.lend_units().free_units(), 0);
    let (room, unit) = (
        w.request_slots.spare(0),
        w.request_slots.read_next_unit_words(1).write_unit,
    );
    assert!(
        !w.request_slots.try_assign_request_slot(REQUEST),
        "there is no unit for it"
    );
    assert_eq!(
        (
            w.request_slots.spare(0),
            w.request_slots.lend_units().free_units()
        ),
        (room, 0)
    );
    assert_eq!(
        w.request_slots.read_next_unit_words(1).write_unit,
        unit,
        "whoever holds a request slot keeps his own"
    );
    assert!(out
        .iter()
        .all(|m| w.host_cache_pools.cache_holds(m.kind, m.host_place)));
    w.runs(1, &[31], &[32]);
    assert!(w.request_slots.leave(MOVER));
    w.fill_request_slot(REQUEST, 3);
    let moves = w
        .asks(
            REQUEST,
            4,
            &[host_places_of(&out, 0)],
            Some(host_places_of(&out, STATE)[0]),
            false,
        )
        .expect("it goes");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    w.runs(REQUEST, &[1, 2, 3, 4], &[5]);
}

/// **Two requests that begin alike are restored at the same time from the same places in the host
/// cache, and one is given up on the way.** Each has places of its own on the GPU, the end of one
/// says nothing of the other, and nobody gets what the given-up one held before its own copy ended.
#[test]
fn of_two_that_come_back_together_the_one_that_goes_disturbs_nobody() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    let (pages, recurrent_state) = (
        vec![host_places_of(&out, 0)],
        Some(host_places_of(&out, STATE)[0]),
    );
    w.fill_request_slot(REQUEST, 2);
    w.fill_request_slot(0, 3);
    let gone = w
        .asks(REQUEST, 4, &pages, recurrent_state, false)
        .expect("it goes");
    let a = w.copy;
    let other = w
        .asks(0, 4, &pages, recurrent_state, false)
        .expect("and the other one beside it");
    let b = w.copy;
    assert!(
        gone.iter().all(|m| other
            .iter()
            .all(|n| (m.kind, m.device_place) != (n.kind, n.device_place))),
        "no place is both's"
    );
    assert!(
        !w.request_slots.leave(REQUEST) && w.request_slots.gives_up(REQUEST),
        "its copy writes still"
    );
    // The later copy ends first.
    for m in &other {
        w.device_values.insert(
            (m.kind, m.device_place),
            w.host_values[&(m.kind, m.host_place)].clone(),
        );
    }
    w.observe_transfer_end(b);
    let room = (
        w.request_slots.spare(0),
        w.request_slots.lend_units().free_units(),
    );
    assert_eq!(
        w.request_slots.transfer_ended(b, 0, true),
        TransferProgress::Runnable
    );
    assert_eq!(
        (
            w.request_slots.spare(0),
            w.request_slots.lend_units().free_units()
        ),
        room,
        "nothing of the first one is free yet"
    );
    assert!(!w.request_slots.check_can_launch(REQUEST, Some(4), None, 1));
    w.runs(0, &[1, 2, 3, 4], &[5]);
    assert_eq!(w.comes(a, &gone), TransferProgress::Vacated);
    assert_eq!(
        (
            w.request_slots.spare(0),
            w.request_slots.lend_units().free_units()
        ),
        (room.0 + 2, room.1 + 1)
    );
    assert!(
        out.iter()
            .all(|m| w.host_cache_pools.cache_holds(m.kind, m.host_place)),
        "both read them, and they stay"
    );
    w.runs(0, &[1, 2, 3, 4, 5], &[6]);
}

/// **The chat's pages are on the GPU and only its state is not**: it begins after them `bare`, runs
/// nothing, and the state comes by itself.
#[test]
fn a_chat_whose_pages_stayed_waits_for_its_state_alone() {
    let mut w = World::new(6, 9);
    let list = w.chat_rests();
    assert!(w.request_slots.try_assign_request_slot(MOVER));
    w.copy += 1;
    let (copy, mut moves) = (w.copy, vec![]);
    let none = by_store(&[vec![]]);
    w.request_slots
        .launch_offload(
            copy,
            MOVER,
            &none,
            Some(4),
            &mut w.host_cache_pools,
            &mut moves,
        )
        .expect("the state goes");
    let recurrent_state = moves[0].host_place;
    w.host_values.insert(
        (STATE, recurrent_state),
        w.device_values[&(STATE, moves[0].device_place)].clone(),
    );
    assert_eq!(
        w.request_slots.transfer_ended(copy, MOVER, true),
        TransferProgress::Vacated
    );
    assert!(moves.len() == 1 && w.host_cache_pools.keep_filled_place(STATE, recurrent_state));
    w.observe_transfer_end(copy);
    w.request_slots.lend_units().withdraw_offered_state(4);
    assert!(
        w.request_slots.try_assign_request_slot(REQUEST)
            && w.request_slots
                .lend()
                .begin_in(0, REQUEST, &list, Ghost::assume_new())
    );
    w.request_slots.begins(
        REQUEST,
        4,
        4,
        true,
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    assert!(w.request_slots.grow(0, REQUEST));
    assert!(
        !w.request_slots.check_can_launch(REQUEST, Some(4), None, 1)
            && w.request_slots.keep_state(REQUEST).is_none()
            && !w.request_slots.judge_to(REQUEST, 4)
    );
    let moves = w
        .asks(REQUEST, 4, &[vec![]], Some(recurrent_state), false)
        .expect("it goes");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    w.runs(REQUEST, &[1, 2, 3, 4], &[5]);
}

/// **The state comes by itself after steps that do not fill their last page**, as after those that
/// do.
#[test]
fn a_state_is_restored_alone_after_a_page_that_is_not_full() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    w.fill_request_slot(REQUEST, 3);
    let (host_places, recurrent_state) = (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
    let pages = w
        .asks(REQUEST, 3, std::slice::from_ref(&host_places), None, true)
        .expect("the pages go");
    let a = w.copy;
    assert_eq!(
        w.asks(REQUEST, 4, &[vec![]], Some(recurrent_state), false),
        Err(RestoreRefused::Pages { store: 0 }),
        "no page grows"
    );
    w.host_values.insert((STATE, recurrent_state), vec![3]);
    let last = w
        .asks(REQUEST, 3, &[vec![]], Some(recurrent_state), false)
        .expect("the state goes");
    let b = w.copy;
    assert_eq!(
        (w.comes(a, &pages), w.comes(b, &last)),
        (TransferProgress::InProgress, TransferProgress::Runnable)
    );
    w.runs(REQUEST, &[1, 2, 3], &[9]);
}

/// A model that keeps no states: only its pages go and come, and no state may be named.
#[test]
fn a_chat_without_states_goes_and_comes_by_its_pages() {
    let mut s = RequestSlotPages::new(&[6], 4, 4, None, vec![PAGE], vec![None]);
    let mut host_pools = HostCachePools::new(&[4]);
    assert!(s.try_assign_request_slot(0) && s.grow(0, 0) && s.grow(0, 0));
    s.launch(1, &[(0, 4)], &[4], &mut vec![], Ghost::assume_new());
    s.complete_records_through(1);
    assert!(s.judge_to(0, 4));
    let list = s.pages_of(0, 0).to_vec();
    for page in 0..2 {
        s.lend().queue_page_for_cache(PageToOffer {
            request_slot: 0,
            page_index: page,
        });
        assert!(s.lend().offer(1));
    }
    assert!(s.leave(0) && s.try_assign_request_slot(MOVER));
    let (pages, mut moves) = (by_store(std::slice::from_ref(&list)), vec![]);
    assert_eq!(
        s.launch_offload(1, MOVER, &pages, Some(4), &mut host_pools, &mut moves),
        Err(OffloadRefused::Full { kind: 1 })
    );
    assert_eq!(
        (
            s.launch_offload(1, MOVER, &pages, None, &mut host_pools, &mut moves),
            moves.len()
        ),
        (Ok(()), 2)
    );
    assert_eq!(s.transfer_ended(1, MOVER, true), TransferProgress::Vacated);
    assert!(moves
        .iter()
        .all(|m| host_pools.keep_filled_place(m.kind, m.host_place)));
    host_pools.finish_copies(1);
    let gone: Vec<EvictedPage> = list
        .iter()
        .map(|p| EvictedPage {
            page: *p,
            state_step: None,
        })
        .collect();
    s.lend()
        .release_evicted_from_store(0, &gone, Ghost::assume_new(), Ghost::assume_new());
    assert!(s.try_assign_request_slot(REQUEST) && (0..3).all(|_| s.grow(0, REQUEST)));
    let pages = by_store(&[host_places_of(&moves, 0)]);
    for (recurrent_state, says) in [(Some(0), Err(RestoreRefused::State)), (None, Ok(()))] {
        let b = RestoreRequest {
            steps: 4,
            last: 4,
            pages: &pages,
            recurrent_state,
            more: false,
        };
        let numbers = CopyNumbers { record: 2, copy: 2 };
        assert_eq!(
            s.launch_restore(
                numbers,
                REQUEST,
                &b,
                &mut host_pools,
                &mut moves,
                Ghost::assume_new()
            ),
            says
        );
    }
    assert!(!s.check_can_launch(REQUEST, Some(4), None, 1));
    assert_eq!(
        (
            s.transfer_ended(7, REQUEST, true),
            s.transfer_ended(2, 9, true)
        ),
        (TransferProgress::Unknown, TransferProgress::Unknown),
        "no such copy, no such request slot"
    );
    assert_eq!(
        s.transfer_ended(2, REQUEST, true),
        TransferProgress::Runnable
    );
    assert!(s.check_can_launch(REQUEST, Some(4), None, 1) && s.judged_step_count(REQUEST) == 4);
}

/// **With two stores of pages a page stays in both or in none**: if the cache already has it in one
/// of them, nothing moves in the other.
#[test]
fn a_page_stays_in_all_stores_or_in_none() {
    let mut s = RequestSlotPages::new(&[6, 6], 4, 4, None, vec![PAGE, PAGE], vec![None, None]);
    assert!(s.try_assign_request_slot(0) && (0..2).all(|e| s.grow(e, 0) && s.grow(e, 0)));
    s.launch(1, &[(0, 4)], &[4], &mut vec![], Ghost::assume_new());
    s.complete_records_through(1);
    assert!(s.judge_to(0, 4) && s.page_stays(0, 0));
    let first = [s.pages_of(0, 0)[0], s.pages_of(1, 0)[0]];
    let kept = |s: &RequestSlotPages| {
        (
            s.stores_now().cache_holds(0, first[0]),
            s.stores_now().cache_holds(1, first[1]),
        )
    };
    assert_eq!(kept(&s), (true, true));
    let gone = [EvictedPage {
        page: first[0],
        state_step: None,
    }];
    s.lend()
        .release_evicted_from_store(0, &gone, Ghost::assume_new(), Ghost::assume_new());
    assert_eq!(
        (kept(&s), s.page_stays(0, 0), kept(&s)),
        ((false, true), false, (false, true))
    );
    assert!(
        s.page_stays(0, 1),
        "the next one is the request slot's alone in both"
    );
}

/// **Each false request is refused by name, and nothing moved.**
#[test]
fn what_is_not_just_the_missing_pieces_is_refused() {
    let mut w = World::new(6, 9);
    let out = w.chat_goes_out(true);
    let (host_places, recurrent_state) = (host_places_of(&out, 0), host_places_of(&out, STATE)[0]);
    // A place in the host cache where nothing lies.
    let empty = (0..4)
        .find(|p| !host_places.contains(p))
        .expect("two are free");
    let all = [host_places.clone()];
    assert_eq!(
        w.asks(REQUEST, 4, &all, Some(recurrent_state), false),
        Err(RestoreRefused::NotHere)
    );
    assert_eq!(
        w.asks(7, 4, &all, Some(recurrent_state), false),
        Err(RestoreRefused::NotHere)
    );
    w.fill_request_slot(REQUEST, 1);
    assert_eq!(
        w.asks(REQUEST, 4, &all, Some(recurrent_state), false),
        Err(RestoreRefused::NoPlace { store: 0 })
    );
    assert!(w.request_slots.grow(0, REQUEST));
    let pages = Err(RestoreRefused::Pages { store: 0 });
    for list in [
        vec![vec![host_places[0]]],
        vec![vec![host_places[0], host_places[1], host_places[0]]],
        vec![vec![]],
        vec![],
    ] {
        assert_eq!(
            w.asks(REQUEST, 4, &list, Some(recurrent_state), false),
            pages,
            "{list:?}"
        );
    }
    assert_eq!(
        w.asks(REQUEST, 4, &all, None, false),
        Err(RestoreRefused::State)
    );
    let lie = [vec![host_places[0], empty]];
    assert_eq!(
        w.asks(REQUEST, 4, &lie, Some(recurrent_state), false),
        Err(RestoreRefused::NotKept {
            kind: 0,
            place: empty
        })
    );
    let place = 1 - recurrent_state;
    assert_eq!(
        w.asks(REQUEST, 4, &all, Some(place), false),
        Err(RestoreRefused::NotKept { kind: STATE, place })
    );
    let moves = w
        .asks(REQUEST, 4, &all, Some(recurrent_state), false)
        .expect("the honest one goes");
    let copy = w.copy;
    assert_eq!(w.comes(copy, &moves), TransferProgress::Runnable);
    assert_eq!(
        w.asks(REQUEST, 4, &[vec![]], Some(recurrent_state), false),
        Err(RestoreRefused::Nothing),
        "it is all here"
    );
}

/// **What is still on its way out does not come back**: a restore that is asked for before the end
/// of the copy out was seen is refused with the place in the host cache, and after that end it
/// goes. On a single queue its bytes would be right even so; the rule is about what the host has
/// seen.
#[test]
fn what_is_still_going_out_does_not_come_back() {
    let mut w = World::new(6, 9);
    let list = w.chat_rests();
    assert!(w.request_slots.try_assign_request_slot(MOVER));
    let mut moves = vec![];
    w.copy += 1;
    let out = w.copy;
    let went = w.request_slots.launch_offload(
        out,
        MOVER,
        &by_store(&[list]),
        Some(4),
        &mut w.host_cache_pools,
        &mut moves,
    );
    assert_eq!(went, Ok(()));
    w.fill_request_slot(REQUEST, 2);
    let (pages, recurrent_state) = (
        [host_places_of(&moves, 0)],
        host_places_of(&moves, STATE)[0],
    );
    let early = w.asks(REQUEST, 4, &pages, Some(recurrent_state), false);
    assert_eq!(
        early,
        Err(RestoreRefused::NotKept {
            kind: 0,
            place: pages[0][0]
        })
    );
    assert_eq!(
        w.request_slots.transfer_ended(out, MOVER, true),
        TransferProgress::Vacated
    );
    moves
        .iter()
        .for_each(|m| assert!(w.host_cache_pools.keep_filled_place(m.kind, m.host_place)));
    w.observe_transfer_end(out);
    assert!(
        w.asks(REQUEST, 4, &pages, Some(recurrent_state), false)
            .is_ok(),
        "the end was seen"
    );
}

/// **The request slot that carries copies out keeps a unit beside proposed tokens.** A copy ends
/// while the steps of a record that wait for their verdict hold two units, as many as are set
/// apart. A new request finds no unit then. The carrier takes the one that it just gave back, and
/// its next copy goes.
#[test]
fn a_request_slot_with_copies_going_out_is_given_again_beside_proposed_tokens() {
    // One unit is nobody's, and two are set apart for the steps of a record.
    let request_slots = RequestSlotPages::new(&[6], 4, 4, Some((7, 2, 2)), vec![PAGE], vec![None]);
    let mut w = World {
        request_slots,
        ..World::new(6, 9)
    };
    let list = w.chat_rests();
    assert!(w.request_slots.try_assign_request_slot(MOVER));
    w.fill_request_slot(1, 2);
    w.runs(1, &[], &[31]);
    let goes = |w: &mut World| {
        w.copy += 1;
        let (copy, mut moves) = (w.copy, vec![]);
        let pages = by_store(std::slice::from_ref(&list));
        w.request_slots
            .launch_offload(
                copy,
                MOVER,
                &pages,
                Some(4),
                &mut w.host_cache_pools,
                &mut moves,
            )
            .map(|()| (copy, moves))
    };
    let (copy, moves) = goes(&mut w).expect("the first copy goes");
    let steps = Ragged::from_rows(&[&[32, 33]]);
    w.request_slots.launch_provisional_steps(
        w.record + 1,
        &[1],
        &[2],
        &steps,
        &mut vec![],
        Ghost::assume_new(),
    );
    assert_eq!(
        w.request_slots.transfer_ended(copy, MOVER, true),
        TransferProgress::Vacated
    );
    moves
        .iter()
        .for_each(|m| w.host_cache_pools.cancel_fill(m.kind, m.host_place));
    w.observe_transfer_end(copy);
    assert_eq!(
        w.request_slots.lend_units().free_units(),
        2,
        "its own one, and one that the steps left"
    );
    assert!(
        !w.request_slots.try_assign_request_slot(MOVER),
        "both are set apart for whoever is new"
    );
    assert!(w.request_slots.try_assign_request_slot_with(MOVER, true));
    assert!(goes(&mut w).is_ok(), "the next copy goes");
}

/// A chat of a model with two stores, where steps read only the last positions of the second. The
/// text of `all` pages lies in the host cache, whole for the first store and from page `from` on
/// for the second. On the GPU the prefix cache still has the first `near.0` pages of the first
/// store and `near.1` pages of the second from `from` on. The chat's request slot begins after
/// these, with a place for each page that it lacks.
struct Windowed {
    request_slots: RequestSlotPages,
    host_places: HostCachePools,
    /// The place in the host cache of each page, by store.
    places: [Vec<u32>; 2],
    /// The pages that the cache kept, by store.
    kept: [Vec<u32>; 2],
    all: usize,
    from: usize,
    copy: u64,
}

impl Windowed {
    fn new(all: usize, from: usize, device_values: (usize, usize)) -> Windowed {
        let (n, window) = (all as u32, (all - from) as u32);
        let mut s = RequestSlotPages::new(
            &[2 * n, 2 * n],
            4,
            2 * all,
            None,
            vec![PAGE, PAGE],
            vec![None, Some(3)],
        );
        let mut host_places = HostCachePools::new(&[n, window]);
        let last = (all * PAGE) as u64;
        assert!(s.try_assign_request_slot(0) && (0..2).all(|e| (0..all).all(|_| s.grow(e, 0))));
        s.launch(
            1,
            &[(0, last)],
            &[all * PAGE],
            &mut vec![],
            Ghost::assume_new(),
        );
        s.complete_records_through(1);
        assert!(s.judge_to(0, all * PAGE));
        let lists = [s.pages_of(0, 0).to_vec(), s.pages_of(1, 0).to_vec()];
        for page in 0..all {
            s.lend().queue_page_for_cache(PageToOffer {
                request_slot: 0,
                page_index: page,
            });
            assert!(s.lend().offer(1));
        }
        assert!(s.leave(0) && s.try_assign_request_slot(MOVER));
        let mut out = vec![];
        let pages = by_store(&[lists[0].clone(), lists[1][from..].to_vec()]);
        assert_eq!(
            s.launch_offload(1, MOVER, &pages, None, &mut host_places, &mut out),
            Ok(())
        );
        assert_eq!(s.transfer_ended(1, MOVER, true), TransferProgress::Vacated);
        assert!(out
            .iter()
            .all(|m| host_places.keep_filled_place(m.kind, m.host_place)));
        host_places.finish_copies(1);
        let kept = [
            lists[0][..device_values.0].to_vec(),
            lists[1][from..from + device_values.1].to_vec(),
        ];
        for e in 0..2 {
            let gone: Vec<EvictedPage> = lists[e]
                .iter()
                .filter(|p| !kept[e].contains(p))
                .map(|p| EvictedPage {
                    page: *p,
                    state_step: None,
                })
                .collect();
            s.lend()
                .release_evicted_from_store(e, &gone, Ghost::assume_new(), Ghost::assume_new());
        }
        let places = [host_places_of(&out, 0), host_places_of(&out, 1)];
        let mut w = Windowed {
            request_slots: s,
            host_places,
            places,
            kept,
            all,
            from,
            copy: 1,
        };
        assert!(w.request_slots.try_assign_request_slot(REQUEST));
        w.begins(REQUEST);
        assert!(
            (device_values.0..all).all(|_| w.request_slots.grow(0, REQUEST))
                && (from + device_values.1..all).all(|_| w.request_slots.grow(1, REQUEST))
        );
        w
    }

    /// Request slot `q` begins in each store with what the cache has there.
    fn begins(&mut self, q: usize) {
        let steps = self.all * PAGE;
        for (e, from) in [(0, 0), (1, self.from)] {
            assert!(self.request_slots.begins_in(
                e,
                q,
                from,
                &self.kept[e],
                (steps, steps as u64),
                Ghost::assume_new()
            ));
        }
    }

    /// Page `page` of the text comes into store `e` from place `place` in the host cache. Returns
    /// its copy, and its place on the GPU.
    fn asks(
        &mut self,
        e: usize,
        page: usize,
        more: bool,
        place: u32,
    ) -> Result<(u64, u32), RestoreRefused> {
        self.copy += 1;
        let copy = self.copy;
        let pages = by_store(
            &(0..2)
                .map(|x| if x == e { vec![place] } else { vec![] })
                .collect::<Vec<_>>(),
        );
        let steps = (page + 1) * PAGE;
        let b = RestoreRequest {
            steps,
            last: steps as u64,
            pages: &pages,
            recurrent_state: None,
            more,
        };
        let mut moves = vec![];
        self.request_slots
            .launch_restore(
                CopyNumbers { record: copy, copy },
                REQUEST,
                &b,
                &mut self.host_places,
                &mut moves,
                Ghost::assume_new(),
            )
            .map(|()| {
                assert_eq!(
                    (moves.len(), moves[0].kind, moves[0].host_place),
                    (1, e, place)
                );
                (copy, moves[0].device_place)
            })
    }

    /// The place in the host cache of page `page` of store `e`.
    fn place(&self, e: usize, page: usize) -> u32 {
        self.places[e][if e == 0 { page } else { page - self.from }]
    }

    /// The page of the chat's list in store `e` that page `page` of the text belongs to.
    fn own(&self, e: usize, page: usize) -> u32 {
        self.request_slots.pages_of(e, REQUEST)
            [page - self.request_slots.first_of(e, REQUEST) as usize]
    }
}

/// **A chat of a model that reads its second store two pages back is restored in pieces of one
/// store each**: all pages of the first store, then the last one of the second, of which the cache
/// still has the page before. It runs only after the last of them, and each page is the prefix
/// cache's again in its own store. Refused, with nothing moved: a page before the window, one after
/// the chat's last, one for the place of a page that the cache holds and another request slot
/// reads, and a transfer that ends while a page is missing.
#[test]
fn a_chat_with_a_window_comes_back_a_store_at_a_time() {
    let mut w = Windowed::new(4, 2, (0, 1));
    // Another request goes on from the same page.
    assert!(w.request_slots.try_assign_request_slot(1));
    w.begins(1);
    let shared = w.kept[1][0];
    assert_eq!(
        (
            w.own(1, 2),
            w.request_slots.first_of(1, REQUEST),
            w.request_slots.pages_of(1, 1)
        ),
        (shared, 2, &[shared][..])
    );
    let mut went = vec![];
    for page in 0..4 {
        let (copy, device_values) = w.asks(0, page, true, w.place(0, page)).expect("it goes");
        assert_eq!(device_values, w.own(0, page));
        went.push(copy);
    }
    let place = w.place(1, 3);
    // Fewer steps are named than the store has, so the request slot already ran past them.
    let lacks = RestoreRefused::Pages { store: 1 };
    for (page, why, says) in [
        (1, RestoreRefused::NotHere, "before the window"),
        (2, lacks, "the cache's own page"),
        (4, lacks, "behind the last page"),
    ] {
        assert_eq!(w.asks(1, page, false, place), Err(why), "{says}");
    }
    for copy in &went {
        assert_eq!(
            w.request_slots.transfer_ended(*copy, REQUEST, true),
            TransferProgress::InProgress,
            "the window's page is not there"
        );
    }
    assert!(!w.request_slots.check_can_launch(REQUEST, Some(8), None, 1));
    let (copy, device_values) = w.asks(1, 3, false, place).expect("the last one");
    assert!(device_values == w.own(1, 3) && device_values != shared);
    assert_eq!(
        w.request_slots.transfer_ended(copy, REQUEST, true),
        TransferProgress::Runnable
    );
    assert!(w.request_slots.judged_step_count(REQUEST) == 8);
    let s = &mut w.request_slots;
    assert!(
        !s.page_stays(REQUEST, 3 + 1) && !s.page_stays(REQUEST, 2),
        "in one of the stores it cannot"
    );
    let stays: Vec<_> = (0..5)
        .map(|k| {
            (
                s.page_stays_in(0, REQUEST, k),
                s.page_stays_in(1, REQUEST, k),
            )
        })
        .collect();
    assert_eq!(
        stays,
        [
            (true, false),
            (true, false),
            (true, false),
            (true, true),
            (false, false)
        ]
    );
    assert!(
        s.grow(0, REQUEST) && s.grow(1, REQUEST) && s.check_can_launch(REQUEST, Some(8), None, 1)
    );
}

/// **The numbers of a long chat** of 300 pages: the first store has 200 here and gets 100; the
/// second has only the last 64 in the host cache and gets them all, in between. Refused at any
/// time: a page of the second store for the place of page 235, and a transfer that ends one page
/// early in either store.
#[test]
fn each_store_gets_its_own_pages_of_a_long_text() {
    let mut w = Windowed::new(300, 236, (200, 0));
    let mut went = vec![];
    for page in 200..300 {
        // After the first page of the window fewer steps are named than are there.
        let why = if page > 236 {
            RestoreRefused::NotHere
        } else {
            RestoreRefused::Pages { store: 1 }
        };
        assert_eq!(
            w.asks(1, 235, true, w.places[1][0]),
            Err(why),
            "before the window"
        );
        let (copy, device_values) = w
            .asks(0, page, true, w.place(0, page))
            .expect("a page of the first");
        assert!(device_values == w.own(0, page) && !w.kept[0].contains(&device_values));
        went.push(copy);
        if page >= 236 {
            let last = page == 299;
            if last {
                assert_eq!(
                    w.asks(1, 298, false, w.place(1, 298)).map(|_| ()),
                    Err(RestoreRefused::Pages { store: 1 })
                );
            }
            let (copy, device_values) = w
                .asks(1, page, !last, w.place(1, page))
                .expect("a page of the second");
            assert_eq!(device_values, w.own(1, page));
            went.push(copy);
        }
    }
    let end = went.pop().expect("164 copies");
    assert_eq!(went.len(), 163);
    assert!(
        went.iter()
            .rev()
            .all(|c| w.request_slots.transfer_ended(*c, REQUEST, true)
                == TransferProgress::InProgress)
    );
    assert_eq!(
        w.request_slots.transfer_ended(end, REQUEST, true),
        TransferProgress::Runnable
    );
    assert!(
        (200..300).all(|k| w.request_slots.page_stays_in(0, REQUEST, k))
            && !w.request_slots.page_stays_in(0, REQUEST, 199)
    );
    assert!(
        (236..300).all(|k| w.request_slots.page_stays_in(1, REQUEST, k))
            && !w.request_slots.page_stays_in(1, REQUEST, 235)
    );
}

/// A missing page keeps the chat waiting, whichever store it belongs to.
#[test]
fn no_trip_ends_while_a_store_lacks_a_page() {
    for (first, second) in [(0, 1), (1, 0)] {
        let mut w = Windowed::new(4, 2, (3, 1));
        let r = w.asks(first, 3, false, w.place(first, 3));
        assert_eq!(
            r,
            Err(RestoreRefused::Pages { store: second }),
            "store {second} lacks its last page"
        );
        assert!(w.asks(first, 3, true, w.place(first, 3)).is_ok());
        assert!(w.asks(second, 3, false, w.place(second, 3)).is_ok());
    }
}

/// **A page that came back stays in the one store that is asked**, or, if all are asked, in all of
/// them or none.
#[test]
fn a_page_that_came_stays_in_the_store_that_is_asked() {
    let mut w = Windowed::new(4, 2, (3, 1));
    let (a, _) = w
        .asks(0, 3, true, w.place(0, 3))
        .expect("a page of the first");
    let (b, _) = w
        .asks(1, 3, false, w.place(1, 3))
        .expect("a page of the second");
    assert_eq!(
        (
            w.request_slots.transfer_ended(a, REQUEST, true),
            w.request_slots.transfer_ended(b, REQUEST, true)
        ),
        (TransferProgress::InProgress, TransferProgress::Runnable)
    );
    let page = [w.own(0, 3), w.own(1, 3)];
    let kept = |w: &Windowed| [0, 1].map(|e| w.request_slots.stores_now().cache_holds(e, page[e]));
    assert!(!w.request_slots.page_stays(REQUEST, 2) && kept(&w) == [false, false]);
    assert!(w.request_slots.page_stays_in(1, REQUEST, 3) && kept(&w) == [false, true]);
    assert!(
        !w.request_slots.page_stays(REQUEST, 3) && kept(&w) == [false, true],
        "the second store has it, so all say no"
    );
    assert!(w.request_slots.page_stays_in(0, REQUEST, 3) && kept(&w) == [true, true]);
}
