//! The experts that each of four cards chose itself, held against each other at the end of a step.
use crate::binaries::code::*;
use crate::binaries::coll::*;
use coral_kernel_contract_forms::kernel_contract;
use coral_kernel_contract_parts::joint::{eight_lists_compared, one_list_compared};

/// Whether four cards chose the same experts in eight layers of a step: each card's eight lists are
/// brought together, one gather brings every card's to all, and one launch counts the numbers of
/// the other cards that are not the first card's. DeepSeek-V4-Flash has 40 layers whose router
/// chooses, so five such units; of a plan whose layers eight do not divide the rest go one by one
/// ([`one_list_alike`]), for no launch may be given one buffer as two.
///
/// Each card's list is a right choice by its own kernel's contract, yet two right choices may
/// differ where two scores lie close, and then the cards' parts of a sum are of two choices. So the
/// lists are not believed to be the same, they are compared. **Who tells a word reads every count
/// first.**
///
/// Rows that no request has are left out, since what they choose reaches no word. A launch of the
/// first kernel gives `LANES` threads to a list.
#[kernel_contract(
    ranks = WORLD,
    { join: V4_LISTS_JOIN_I32, gather: NCCL_ALL_GATHER_W4_VH6_I32, count: V4_LISTS_UNLIKE_I32, WORLD: 4, LISTS: 8, EXPERTS: 256, TOP_K: 6, LANES: 32, on: UNSERVED },
)]
pub fn lists_alike<
    const WORLD: usize,
    const LISTS: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const LANES: usize,
    rows: Live<ROWS>,
    requests: Live<REQS>,
    JOIN_BLOCK: Of<join, block>,
>(
    io: eight_lists_compared::Buffers<WORLD, LISTS, EXPERTS, TOP_K, rows, requests>,
) {
    checks![LISTS * LANES == JOIN_BLOCK];
    let joined = each![q < WORLD: launch_on(
        q,
        [div_ceil(ROWS * TOP_K, LANES)],
        join {
            list0: &io.l0.on(q),
            list1: &io.l1.on(q),
            list2: &io.l2.on(q),
            list3: &io.l3.on(q),
            list4: &io.l4.on(q),
            list5: &io.l5.on(q),
            list6: &io.l6.on(q),
            list7: &io.l7.on(q),
            joined: &mut io.joined.on(q),
            numbers: ROWS * TOP_K,
        },
    )];
    let sent = call(
        gather,
        each![q < WORLD: {
            send: &io.joined.on(q),
            recv: &mut io.gathered.on(q),
            count: LISTS * ROWS * TOP_K,
        }],
    )
    .after(joined.clone());
    let counted = each![q < WORLD: launch_on(
        q,
        [1],
        count {
            lists: &io.gathered.on(q),
            starts: &io.starts.on(q),
            unlike: &mut io.unlike.on(q),
            requests: REQS,
            cards: WORLD,
            layers: LISTS,
            rows: ROWS,
            top_k: TOP_K,
        },
    )
    .after(sent)];
    eight_lists_compared(joined, counted, io);
    in_ranges![];
}

/// The same of one layer: the first kernel is given one list and copies that alone. A gather may
/// ask nothing of what it sends, so it is this launch, one on each card, that asks for the card's
/// list.
#[kernel_contract(
    ranks = WORLD,
    { join: V4_LISTS_JOIN_I32, gather: NCCL_ALL_GATHER_W4_VH6_I32, count: V4_LISTS_UNLIKE_I32, WORLD: 4, EXPERTS: 256, TOP_K: 6, LANES: 32, PLACES: 8, on: UNSERVED },
)]
pub fn one_list_alike<
    const WORLD: usize,
    const EXPERTS: usize,
    const TOP_K: usize,
    const LANES: usize,
    const PLACES: usize,
    rows: Live<ROWS>,
    requests: Live<REQS>,
    JOIN_BLOCK: Of<join, block>,
>(
    io: one_list_compared::Buffers<WORLD, EXPERTS, TOP_K, rows, requests>,
) {
    checks![PLACES * LANES == JOIN_BLOCK];
    let joined = each![q < WORLD: launch_on(
        q,
        [div_ceil(ROWS * TOP_K, LANES)],
        join {
            list0: &io.list.on(q),
            list1: NULL,
            list2: NULL,
            list3: NULL,
            list4: NULL,
            list5: NULL,
            list6: NULL,
            list7: NULL,
            joined: &mut io.joined.on(q),
            numbers: ROWS * TOP_K,
        },
    )];
    let sent = call(
        gather,
        each![q < WORLD: {
            send: &io.joined.on(q),
            recv: &mut io.gathered.on(q),
            count: ROWS * TOP_K,
        }],
    )
    .after(joined.clone());
    let counted = each![q < WORLD: launch_on(
        q,
        [1],
        count {
            lists: &io.gathered.on(q),
            starts: &io.starts.on(q),
            unlike: &mut io.unlike.on(q),
            requests: REQS,
            cards: WORLD,
            layers: 1,
            rows: ROWS,
            top_k: TOP_K,
        },
    )
    .after(sent)];
    one_list_compared(joined, counted, io);
    in_ranges![];
}
