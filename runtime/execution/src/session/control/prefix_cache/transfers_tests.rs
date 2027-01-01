//! Tests of the places in the host cache when copies end in another order than they were submitted,
//! and of offloads and restores.
use super::super::calls::restore::Lacks;
use super::super::either::MarksKept;
use super::super::tiered_marks::{HostCachePlaces, TieredMarks, MarkId};
use super::super::transfer_requests::tests::{run, step_of, List};
use super::super::PrefixCacheCoordinator;
use crate::session::control::{ClaimedStep, Lineage, StepsToLink, LinkInputs};
use crate::session::control::marks::states::LookBack;
use crate::session::control::marks::{CachedPageId, PagePut, PrefixMarks};
use super::{none_filled, none_read, RestoringSlot, HostCache, FilledBy, GoesBack, NextRestore, PAGE};
use crate::session::control::find::tests::{opened, opened_with_window};
use crate::session::control::SessionNumber;
use coral_runtime_request_state::request_cells::host_transfers::{
    CopyNumbers, TransferProgress, RestoreRequest,
};
use coral_memory_pools::host_cache::HostCachePools;
use coral_collections::ragged::Ragged;
use coral_memory_pools::request_slots::{PageToOffer, StateUnits, Stores};
use coral_spec::serving::request::ReqId;
use vstd::prelude::Ghost;

/// A host cache with `n` places, each held by the prefix cache.
fn full(n: u32) -> HostCache {
    let mut places = HostCachePools::new(&[n]);
    for _ in 0..n {
        let p = places.take(PAGE).expect("a place");
        assert!(places.keep_filled_place(PAGE, p));
    }
    HostCache {
        places,
        stores: 1,
        mover: 0,
        transfer_slot_idle: true,
        waits: vec![],
        rides: vec![],
        out: None,
        until: 0,
        going: vec![],
        read: none_read(&[n]),
        filled_by: none_filled(&[n]),
        newest: 0,
        whole: vec![],
        full: false,
        device_limits: (0, n as usize, 0),
        resolved_waits: vec![],
    }
}

/// Copy `copy`, a restore, is submitted.
fn submit_restore(f: &mut HostCache, copy: u64) {
    f.places.launch_copy(copy);
    f.newest = copy;
    f.going.push(GoesBack {
        copy,
        request_slot: copy as usize,
        from: None,
    });
}

/// **A place that copy 6 reads is free only after the end of copy 6, even if copy 7 ended before.**
/// The cache released it while 6 was the last copy in flight.
#[test]
fn copies_that_end_in_another_order_free_no_place_too_early() {
    let mut f = full(3);
    submit_restore(&mut f, 6);
    assert!(f.places.release_place(PAGE, 0));
    submit_restore(&mut f, 7);
    assert!(f.places.release_place(PAGE, 1));
    // Copy 7 ends first.
    let _seven = f.going.remove(1);
    f.frees();
    assert_eq!(f.places.free_count(PAGE), 0, "copy 6 reads there still");
    let _six = f.going.remove(0);
    f.frees();
    assert_eq!(
        f.places.free_count(PAGE),
        2,
        "with both over both places are free"
    );
    // The older one is an offload, and it is in flight when a later restore ends.
    f.places.launch_copy(8);
    (f.newest, f.out) = (8, Some((8, vec![])));
    assert!(f.places.release_place(PAGE, 2));
    submit_restore(&mut f, 9);
    let _nine = f.going.remove(0);
    f.frees();
    assert_eq!(
        f.places.free_count(PAGE),
        2,
        "the copy out may use it still"
    );
    f.out = None;
    f.frees();
    assert_eq!(f.places.free_count(PAGE), 3);
}

/// The end that is asked for first is that of the copy in flight with the lowest number, an offload
/// or a restore.
#[test]
fn the_oldest_copy_is_out_or_back() {
    let mut f = full(8);
    assert_eq!(f.oldest(), None);
    submit_restore(&mut f, 6);
    submit_restore(&mut f, 9);
    assert_eq!(f.oldest(), Some((6, 6)));
    f.out = Some((8, vec![]));
    f.set_offload_end(8);
    assert_eq!(f.oldest(), Some((6, 6)));
    f.going.remove(0);
    assert_eq!(
        f.oldest(),
        Some((8, 8)),
        "the one out, for the one back went behind it"
    );
}

/// A request in slot `request_slot` that lacks the page at place `page` of the host cache.
fn lacks(request_slot: usize, page: u32) -> RestoringSlot {
    RestoringSlot {
        request_slot,
        lacks: vec![Lacks {
            kind: PAGE,
            mark_id: MarkId {
                mark: page,
                step: 9,
            },
            host_place: page,
        }],
        sent_count: 0,
    }
}

/// **What is restored next is a place of its own store**: with two stores the same number is a
/// place in each, and a copy that reads one does not block the other. The kind after the last
/// store's is a state.
#[test]
fn one_number_is_a_place_in_each_store() {
    let mut f = full(3);
    (f.stores, f.read) = (2, none_read(&[3, 3]));
    let page = |kind, step| Lacks {
        kind,
        mark_id: MarkId {
            mark: step as u32,
            step,
        },
        host_place: 1,
    };
    f.waits.push(RestoringSlot {
        request_slot: 4,
        lacks: vec![page(0, 9), page(1, 5), page(2, 9)],
        sent_count: 0,
    });
    let next = |kind, step| {
        Some(NextRestore {
            kind,
            recurrent_state: kind == 2,
            host_place: 1,
            step,
        })
    };
    assert_eq!(f.next_back(), next(0, 9));
    f.set_place_read(Some((0, 1)), true);
    assert_eq!(
        f.next_back(),
        None,
        "a copy reads that place of the first store"
    );
    f.waits[0].sent_count = 1;
    assert_eq!(
        f.next_back(),
        next(1, 5),
        "the same number in the second store is free to read"
    );
    f.waits[0].sent_count = 2;
    assert_eq!(f.next_back(), next(2, 9));
    f.waits[0].sent_count = 3;
    assert_eq!(f.next_back(), None);
}

/// **One place in the host cache is read by one copy at a time.** If two requests lack the same
/// page, because the first one was released or both token sequences begin alike, they get it one
/// after the other. The path lends the place's memory to the copy that reads it, so a second copy
/// from there would be refused and end the session.
#[test]
fn a_place_that_a_copy_reads_waits_for_its_end() {
    let mut f = full(3);
    assert_eq!(f.next_back(), None, "nobody waits");
    f.waits.push(lacks(4, 1));
    let page = Some(NextRestore {
        kind: PAGE,
        recurrent_state: false,
        host_place: 1,
        step: 9,
    });
    assert_eq!(f.next_back(), page);
    // Its copy is submitted, and another request lacks the same page.
    f.set_place_read(Some((PAGE, 1)), true);
    f.waits[0] = lacks(5, 1);
    assert_eq!(f.next_back(), None, "the first copy reads there still");
    f.waits.insert(0, lacks(6, 2));
    assert_eq!(
        f.next_back(),
        Some(NextRestore {
            kind: PAGE,
            recurrent_state: false,
            host_place: 2,
            step: 9
        }),
        "another place is free to read"
    );
    f.waits.remove(0);
    f.set_place_read(Some((PAGE, 1)), false);
    assert_eq!(f.next_back(), page);
}

/// **No request waits for a place that was filled with something else**: the first one's page was
/// of step 9, and a later record filled the place with step 12. The request that waits is told that
/// its page is not restored, and the next one is first.
#[test]
fn who_waits_for_a_place_that_was_filled_anew_is_told_so() {
    let mut f = full(3);
    f.fills(
        PAGE,
        1,
        FilledBy {
            record: 3,
            plan: 0,
            step: 9,
            page_index: 0,
        },
    );
    f.waits.push(lacks(4, 1));
    f.waits.push(lacks(5, 2));
    let step = |f: &HostCache| {
        f.next_back()
            .map(|n| (f.filled_by(PAGE, n.host_place).map(|b| b.step), n.step))
    };
    assert_eq!(step(&f), Some((Some(9), 9)));
    f.fills(
        PAGE,
        1,
        FilledBy {
            record: 7,
            plan: 0,
            step: 12,
            page_index: 0,
        },
    );
    assert_eq!(
        step(&f),
        Some((Some(12), 9)),
        "the call that brings it back asks this and does not send"
    );
    f.forgets(4);
    f.tells(4, false);
    assert_eq!(f.take_resolved_waits(), vec![(4, false)]);
    assert_eq!(
        f.next_back(),
        Some(NextRestore {
            kind: PAGE,
            recurrent_state: false,
            host_place: 2,
            step: 9
        })
    );
}

/// **An offload whose request slot gets no unit is not submitted and says so**, so a caller that
/// wants room does not wait for it. It takes no other unit, and can be submitted once one is free.
#[test]
fn without_a_unit_for_its_request_slot_no_copy_goes_and_nobody_waits_for_one() {
    let number = SessionNumber::next().expect("a number");
    let mut h = opened(number, (4, 1), (2, 4, Some((2, 0, 0))));
    let table = TieredMarks::new(List::default(), 16, 4, 4, 0).expect("so few marks");
    let mut a = h
        .open_prefix_cache(
            table,
            4,
            2,
            0,
            LookBack {
                max_pages_back: 4,
                max_pages_per_call: 4,
                prompt_ends_offloaded: false,
            },
        )
        .expect("a cache");
    // Of two units one is reserved, and a request has the other.
    assert!(h.claim_request_slot(0));
    let mut f = h.open_host_cache(&[4, 2]).expect("the host's side");
    assert!(h.choose_offload(&mut a, &mut f, 4, usize::MAX, 1).is_none());
    assert!(!f.transfer_slot_idle && f.full, "nobody waits for it");
    assert!(h.release_request_slot(0));
    assert!(
        h.choose_offload(&mut a, &mut f, 4, usize::MAX, 1).is_none(),
        "no text is there"
    );
    assert!(
        f.transfer_slot_idle && !f.full,
        "its request slot has the unit, and the next text can go"
    );
}

/// **An offload of three records is over with the last one**: after the first and the second
/// nothing is reported, and what it holds is not reused.
#[test]
fn a_copy_of_three_records_is_over_with_its_last() {
    let mut h = opened(
        SessionNumber::next().expect("a number"),
        (4, 1),
        (2, 4, Some((3, 0, 0))),
    );
    let table = TieredMarks::new(List::default(), 16, 4, 4, 0).expect("so few marks");
    let mut a = h
        .open_prefix_cache(
            table,
            4,
            2,
            0,
            LookBack {
                max_pages_back: 4,
                max_pages_per_call: 4,
                prompt_ends_offloaded: false,
            },
        )
        .expect("a cache");
    let mut f = h.open_host_cache(&[4, 2]).expect("the host's side");
    // It consists of records 0 to 2: its number is one more than the first one's.
    (f.newest, f.out) = (1, Some((1, vec![])));
    f.set_offload_end(1);
    f.set_offload_end(3);
    assert_eq!(f.oldest(), Some((1, 3)));
    for seen in [1, 2] {
        h.observe_transfer_end(&mut a, &mut f, 1, seen, true);
        assert!(
            f.out.is_some(),
            "it is over with {seen} of its three records"
        );
    }
    h.observe_transfer_end(&mut a, &mut f, 1, 3, true);
    assert!(f.out.is_none(), "all three are taken in");
}

/// **How many last states can stay while every request slot is taken** is known at startup: of nine
/// units one is reserved, one is the mover's and one the other request slot's.
#[test]
fn the_places_for_states_are_counted_with_every_request_slot_taken() {
    let mut h = opened(
        SessionNumber::next().expect("a number"),
        (4, 1),
        (2, 4, Some((9, 0, 0))),
    );
    let f = h.open_host_cache(&[4, 2]).expect("the host's side");
    assert_eq!(f.device_limits, (6, 4, 0));
    assert!(h.claim_request_slot(0));
    assert_eq!(
        h.pages.units_now().state_places(false),
        6,
        "as many when it has a request slot"
    );
    // Of twenty with one set aside for a record: the other request slot leaves up to four states,
    // so three places may be wanted beyond that one.
    let mut h = opened(
        SessionNumber::next().expect("a number"),
        (4, 1),
        (2, 4, Some((20, 4, 1))),
    );
    assert_eq!(
        h.open_host_cache(&[4, 2])
            .expect("the host's side")
            .device_limits,
        (16, 4, 3)
    );
}

/// The step of request `of`, whose token sequence is the one token `w`, and its number.
fn one_step(line: &mut Lineage, of: u64, w: u32) -> (ClaimedStep, u64) {
    let text = w.to_le_bytes().to_vec();
    let root = line.register(
        ReqId(of),
        text,
        Ghost::assume_new(),
        Ghost::assume_new(),
        Ghost::assume_new(),
    );
    let root = root.ok().expect("a request");
    let on = [&root];
    let parents = [(0_u64, &on[..])];
    let l = StepsToLink {
        parents: &parents,
        take: LinkInputs::Input {
            root: &root,
            lo: 0,
            hi: 1,
        },
        marks: &[],
    };
    assert!(line.check_link(&l).is_ok());
    let t = line.link(&l).pop().expect("a step");
    let n = line.step_number(&t).expect("its number") as u64;
    (line.claim(t).ok().expect("nobody holds it"), n)
}

/// One page is wanted on a GPU that has one, which an idle token sequence without a copy has. `f`:
/// the host cache. Returns whether the token sequence is still there.
fn stays_with(f: &HostCache) -> bool {
    let (mut line, mut s) = (run(), Stores::new(&[1], 1, 8));
    s.assign_request_slot(0);
    assert!(s.grow(0, 0));
    s.judged(0, Ghost::assume_new());
    s.queue_page_for_cache(PageToOffer {
        request_slot: 0,
        page_index: 0,
    });
    assert!(s.offer(1));
    s.release_whole_request_slot(0);
    let table = TieredMarks::new(List::default(), 16, 1, 1, 0).expect("so few marks");
    let mut prefix_cache =
        PrefixCacheCoordinator::new(table, 1, 1, false, Ghost::assume_new(), Ghost::assume_new());
    let ((step, number), tail) = (step_of(&mut line, 7), 7_u32.to_le_bytes());
    let new = PagePut {
        tail: &tail,
        number,
        pages: &[0],
        recurrent_state: false,
        diverges: false,
        now: number,
    };
    assert!(prefix_cache
        .cache
        .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
        .is_ok());
    assert_eq!(
        (prefix_cache.cache.counts(), s.lacks(PAGE, 1, 1)),
        ((1, 1), 1)
    );
    prefix_cache.makes_room(
        &mut s,
        &mut StateUnits::new(1, None),
        1,
        (None, 0),
        f.offload_status(),
        Ghost::assume_new(),
    );
    let there = prefix_cache.cache.counts() == (1, 1);
    assert_eq!(s.lacks(PAGE, 1, 1), usize::from(there));
    there
}

/// **A recently used token sequence is not evicted because of an old refusal.** It has no copy yet,
/// and an offload was refused before a request began to wait for its restore. Until that restore is
/// submitted no offload is requested. Once no request waits, the refusal answers the newest
/// question and the token sequence is evicted: otherwise a caller that wants the room would wait
/// forever.
#[test]
fn a_text_without_a_copy_stays_while_somebody_waits_for_his() {
    let mut f = full(2);
    f.full = true;
    assert!(!stays_with(&f), "no copy goes, and nobody waits");
    f.waits.push(lacks(4, 1));
    assert!(stays_with(&f), "one waits, so no copy was asked for since");
    f.waits.clear();
    f.full = false;
    assert!(stays_with(&f), "its copy can go");
    (f.newest, f.out, f.full) = (8, Some((8, vec![])), true);
    assert!(stays_with(&f), "one is on its way");
}

/// **An offload that nobody needed was not refused**: with room on the GPU none is requested, and
/// an earlier refusal does not count any more.
#[test]
fn where_there_is_room_an_old_refusal_is_over() {
    let mut h = opened(
        SessionNumber::next().expect("a number"),
        (4, 1),
        (2, 4, Some((3, 0, 0))),
    );
    let table = TieredMarks::new(List::default(), 16, 4, 4, 0).expect("so few marks");
    let mut a = h
        .open_prefix_cache(
            table,
            4,
            2,
            0,
            LookBack {
                max_pages_back: 4,
                max_pages_per_call: 4,
                prompt_ends_offloaded: false,
            },
        )
        .expect("a cache");
    let mut f = h.open_host_cache(&[4, 2]).expect("the host's side");
    f.full = true;
    assert!(h.choose_offload(&mut a, &mut f, 4, 1, 1).is_none());
    assert!(!f.full);
}

/// **The prefix cache gets the page that a transfer restored, at its own mark, even if a page with
/// the same token is on the GPU beside it. If the mark was removed while the copy was in flight,
/// the page stays the request's alone**, and the request runs on either way. The proofs say that
/// nothing goes wrong here, but not that a page is inserted: without that a server would only be
/// slow.
#[test]
fn what_a_restore_brought_is_the_caches_unless_its_mark_went() {
    const TOKEN: u32 = 7;
    for went in [false, true] {
        let mut h = opened(
            SessionNumber::next().expect("a number"),
            (4, 1),
            (2, 4, None),
        );
        let table = TieredMarks::new(List::default(), 16, 4, 1, 0).expect("so few marks");
        let mut a = h.cache_new(table, 4, false).expect("a cache");
        let MarksKept::Whole(prefix_cache) = &mut a.prefix_cache else {
            panic!("the model has one store")
        };
        let tail = TOKEN.to_le_bytes();
        let put = |number, pages| PagePut {
            tail: &tail,
            number,
            pages,
            recurrent_state: false,
            diverges: false,
            now: number,
        };
        // A token sequence of one page is only in the host's memory, which has no other place.
        let mut places = HostCachePools::new(&[1]);
        let (step, last) = one_step(&mut h.steps, 1, TOKEN);
        assert!(prefix_cache
            .cache
            .put(
                Ghost::assume_new(),
                &(),
                Ghost::assume_new(),
                step,
                &put(last, &[3])
            )
            .is_ok());
        let of = prefix_cache
            .cache
            .choose_mark_to_offload(|_| true)
            .expect("the text rests")
            .mark_id;
        prefix_cache.cache.start_offload(of, false);
        let host_place = places.take(PAGE).expect("a place in the host cache");
        assert!(
            places.keep_filled_place(PAGE, host_place)
                && prefix_cache.cache.record_offloaded(
                    of,
                    HostCachePlaces {
                        page: host_place,
                        recurrent_state: None,
                        window: None
                    }
                )
        );
        assert!(
            prefix_cache.cache.evict_offloaded_page(|_| true),
            "its page leaves the card"
        );
        // Another request ran the same token itself, and its page is on the GPU.
        let (step, number) = one_step(&mut h.steps, 2, TOKEN);
        assert!(prefix_cache
            .cache
            .put(
                Ghost::assume_new(),
                &(),
                Ghost::assume_new(),
                step,
                &put(number, &[2])
            )
            .is_ok());
        // A request restores the first one's page, and the copy ends well.
        assert!(h.claim_request_slot(0) && h.try_allocate_page(PAGE, 0));
        let mut row = Ragged::new();
        row.push_row(&[host_place]);
        let back = RestoreRequest {
            steps: 1,
            last,
            pages: &row,
            recurrent_state: None,
            more: false,
        };
        let numbers = CopyNumbers { record: 1, copy: 1 };
        let goes = h.pages.launch_restore(
            numbers,
            0,
            &back,
            &mut places,
            &mut vec![],
            Ghost::assume_new(),
        );
        assert!(goes.is_ok(), "{goes:?}");
        assert_eq!(
            h.observe_request_slot_transfer_end(1, 0, true),
            TransferProgress::Runnable
        );
        places.finish_copies(1);
        if went {
            // Another token sequence needs the only place in the host's memory.
            let mut none = Stores::new(&[4], 1, 4);
            assert!(prefix_cache.make_host_room(
                &mut places,
                &mut none,
                &mut StateUnits::new(1, None),
                PAGE,
                1,
                Ghost::assume_new()
            ));
        }
        assert_eq!(
            prefix_cache.cache.is_next_after(of, None),
            !went,
            "the transfer's mark is there, or it went"
        );
        h.cache_home(
            &mut a,
            0,
            0,
            &[Lacks {
                kind: PAGE,
                mark_id: of,
                host_place,
            }],
        );
        let page = h.pages.pages_of(0, 0)[0];
        assert_eq!(
            h.pages.stores_now().in_cache(page),
            !went,
            "the mark went: {went}"
        );
        let MarksKept::Whole(prefix_cache) = &a.prefix_cache else {
            panic!("the model has one store")
        };
        assert!(
            !went || !prefix_cache.cache.may_come(of, CachedPageId(page)),
            "and nobody can come to it any more"
        );
        // The request continues and ends, and the page stays for others exactly if its mark did.
        assert!(h.try_allocate_page(PAGE, 0), "the request runs on");
        assert!(h.release_request_slot(0));
        assert_eq!(
            h.pages.stores_now().in_cache(page),
            !went,
            "behind the request, the mark went: {went}"
        );
    }
}

/// **A token sequence stays in the host's memory while its request is queued.** The memory is full,
/// and that token sequence was evicted from the GPU first. Its request was looked up and has no
/// request slot yet. Then an offload needs a place, and the next token sequence is evicted.
/// Otherwise the request would get its slot with nothing to restore, and run all its tokens again.
/// That holds for every request that was looked up, wherever it is in the queue. The offload does
/// not wait for that token sequence's places either, although a restore for another request is in
/// flight, since its own restore has not started.
#[test]
fn a_text_whose_chat_stands_in_line_is_not_given_away() {
    for looked in [false, true] {
        let mut h = opened(
            SessionNumber::next().expect("a number"),
            (4, 1),
            (2, 4, None),
        );
        let table = TieredMarks::new(List::default(), 16, 4, 2, 0).expect("so few marks");
        let mut a = h
            .open_prefix_cache(
                table,
                4,
                2,
                0,
                LookBack {
                    max_pages_back: 4,
                    max_pages_per_call: 4,
                    prompt_ends_offloaded: false,
                },
            )
            .expect("a cache");
        let mut places = HostCachePools::new(&[2]);
        let mut marks = vec![];
        for w in [7_u32, 8] {
            let MarksKept::Whole(prefix_cache) = &mut a.cache_of().prefix_cache else {
                panic!("the model has one store")
            };
            let (step, number) = one_step(&mut h.steps, u64::from(w), w);
            let tail = w.to_le_bytes();
            let new = PagePut {
                tail: &tail,
                number,
                pages: &[0],
                recurrent_state: false,
                diverges: false,
                now: number,
            };
            assert!(prefix_cache
                .cache
                .put(Ghost::assume_new(), &(), Ghost::assume_new(), step, &new)
                .is_ok());
            let of = prefix_cache
                .cache
                .choose_mark_to_offload(|_| true)
                .expect("the text rests")
                .mark_id;
            prefix_cache.cache.start_offload(of, false);
            let page = places.take(PAGE).expect("a place in the host cache");
            assert!(
                places.keep_filled_place(PAGE, page)
                    && prefix_cache.cache.record_offloaded(
                        of,
                        HostCachePlaces {
                            page,
                            recurrent_state: None,
                            window: None
                        }
                    )
            );
            assert!(
                prefix_cache.cache.evict_offloaded_page(|_| true),
                "its page leaves the card"
            );
            marks.push(of);
        }
        if looked {
            let text = [7_u32, 9].map(u32::to_le_bytes).concat();
            assert_eq!(
                h.ask_restorable_prefix(&mut a, &text, 4, 1),
                (4, 0),
                "it would come back"
            );
        }
        let MarksKept::Whole(prefix_cache) = &mut a.cache_of().prefix_cache else {
            panic!("the model has one store")
        };
        let mut none = Stores::new(&[4], 1, 4);
        places.launch_copy(9);
        let _behind_that_copy = prefix_cache.make_host_room(
            &mut places,
            &mut none,
            &mut StateUnits::new(1, None),
            PAGE,
            1,
            Ghost::assume_new(),
        );
        assert_eq!(
            [0, 1].map(|i: usize| prefix_cache.cache.is_next_after(marks[i], None)),
            [looked, !looked],
            "looked up: {looked}"
        );
    }
}

/// **The startup option about the pages before the ends of prompts reaches the order of the
/// windowed pages.**
#[test]
fn what_is_said_of_prompts_ends_reaches_the_window() {
    for prompt_ends_offloaded in [false, true] {
        let mut h = opened_with_window(
            SessionNumber::next().expect("a number"),
            (4, 1),
            Some(2),
            (2, 4, None),
        );
        let table = TieredMarks::new(List::default(), 16, 4, 2, 0).expect("so few marks");
        let bounds = LookBack {
            max_pages_back: 4,
            max_pages_per_call: 4,
            prompt_ends_offloaded,
        };
        let mut a = h
            .open_prefix_cache(table, 4, 2, 0, bounds)
            .expect("a cache");
        let MarksKept::Windowed(w) = &a.cache_of().prefix_cache else {
            panic!("the second store has a window")
        };
        assert_eq!(w.order().prompt_ends_offloaded, prompt_ends_offloaded);
    }
}
