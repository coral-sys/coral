//! **What a server's calls have to answer to this model.** The scheduler names request slots and
//! never a step, so the slots have to know that a round follows two steps: the round before it, and
//! the last step of its own prompt. Every answer is held against the separate program's. A test
//! run, not verified.
//!
//! What is refused, and when: a session that the slots cannot serve as it starts, before any
//! request; a round too many and a prompt that went before as they are sent.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::open::{OpenRefusedWire, StoreConfigWire, TableConfigWire};
use coral_server_worker::wire::{
    EndWire, InvocationIdWire, BatchRefusedWire, BatchedRequestResultWire, ServerEndReason,
    CallRefusalWire, RequestSlot,
};
use coral_server_worker::FollowingSubmission;
use external_block_run::by_slots::{
    ask, close, heard, open, try_open, try_open_on, LetIn, OneCpu, Session, Slots,
};
use external_block_run::model::{table_that_spoils, Words, SPOILED};
use external_block_run::{cases, rounds, Case};

/// More rows than any prompt here has.
const CELLS: u32 = 64;

/// A session of narrow words where as many as `depth` records may be on their way.
fn of_depth(depth: u64) -> Session {
    try_open(Words::Narrow, |c| c.max_submissions_in_flight = depth)
        .unwrap_or_else(|why| panic!("no session: {why:?}"))
}

/// The request for the block behind the prompt of `case` is let in and has a slot, and nothing of
/// it ran.
fn enter(session: &mut Session, slots: &mut Slots, case: &Case) -> (LetIn, RequestSlot) {
    let asked = ask(session, &case.prompt, Words::Narrow);
    let slot = slots.admit(session, &asked).expect("a slot is free");
    (asked, slot)
}

/// What the one row of a record says that gave no token: its slot, how its request ended, and
/// whether that was over before. A round that is told is good.
fn row(back: &[BatchedRequestResultWire]) -> (RequestSlot, Option<EndWire>, bool) {
    let [r] = back else {
        panic!("one row a record: {back:?}")
    };
    assert_eq!(r.token_id, None, "neither a prompt nor a block is a token");
    assert!(r.good || r.over, "what was read is good: {r:?}");
    (r.request_slot, r.ended, r.over)
}

/// The prompt goes in, and is back.
fn prompt(session: &mut Session, slots: &mut Slots, slot: RequestSlot, case: &Case) {
    slots
        .prompt(session, slot, case.prompt.len())
        .unwrap_or_else(|e| panic!("the prompt of slot {slot:?}: {e:?}"));
    assert_eq!(
        row(&slots.back(session)),
        (slot, None, false),
        "the prompt gives nothing, and the request goes on"
    );
}

/// Round `n` of `slot` goes.
fn goes(session: &mut Session, slots: &mut Slots, slot: RequestSlot, n: usize) -> InvocationIdWire {
    slots
        .round(session, slot)
        .unwrap_or_else(|e| panic!("round {n} of slot {slot:?} does not go: {e:?}"))
}

/// The record of round `n` of `slot` is back and told: the last round ends its request, and no
/// other.
fn comes(session: &mut Session, slots: &mut Slots, slot: RequestSlot, n: usize) {
    let ended = (n + 1 == rounds()).then_some(EndWire::Done);
    assert_eq!(
        row(&slots.back(session)),
        (slot, ended, false),
        "round {n} of slot {slot:?}"
    );
}

/// The rounds of `slot` from `first` on, one after the other, and the client's answer is the
/// separate program's.
fn to_the_end(
    session: &mut Session,
    slots: &mut Slots,
    (asked, slot): &mut (LetIn, RequestSlot),
    first: usize,
    case: &Case,
) {
    for n in first..rounds() {
        goes(session, slots, *slot, n);
        comes(session, slots, *slot, n);
    }
    let want = (case.blocks[rounds() - 1].clone(), Some(EndWire::Done));
    assert_eq!(
        heard(session, asked),
        want,
        "the block behind {:?}",
        case.prompt
    );
}

/// **Two requests live at once, whose rounds take turns, and one block each.** Their prompts differ
/// in the last word alone, and the first round leaves both the same block. So the second round of
/// each is right only if it reads its OWN prompt, beside the round before it.
#[test]
fn two_live_requests_take_turns_through_the_public_session() {
    let all = cases();
    let pair = [&all[2], &all[3]];
    assert_eq!(
        pair[0].blocks[0], pair[1].blocks[0],
        "the first round cannot tell them apart"
    );
    assert_ne!(pair[0].blocks[1], pair[1].blocks[1], "the second one does");
    let mut session = open(Words::Narrow);
    let mut slots = Slots::new(&session, 2, 1, CELLS);
    let mut both = pair.map(|case| enter(&mut session, &mut slots, case));
    assert_ne!(both[0].1, both[1].1, "a slot each");
    for ((_, slot), case) in both.iter().zip(pair) {
        prompt(&mut session, &mut slots, *slot, case);
    }
    for n in 0..rounds() {
        assert!(
            both.iter().all(|(asked, _)| session.is_live(asked.name)),
            "both live before round {n}"
        );
        for (_, slot) in &both {
            goes(&mut session, &mut slots, *slot, n);
            comes(&mut session, &mut slots, *slot, n);
        }
    }
    for ((asked, _), case) in both.iter_mut().zip(pair) {
        let want = (case.blocks[rounds() - 1].clone(), Some(EndWire::Done));
        assert_eq!(heard(&mut session, asked), want, "{:?}", case.prompt);
    }
    close(session);
}

/// Every prompt of the separate program, one request after the other in one slot.
#[test]
fn each_prompt_gets_the_references_block_through_one_slot() {
    let mut session = open(Words::Narrow);
    let mut slots = Slots::new(&session, 1, 1, CELLS);
    for case in cases() {
        let mut one = enter(&mut session, &mut slots, &case);
        prompt(&mut session, &mut slots, one.1, &case);
        to_the_end(&mut session, &mut slots, &mut one, 0, &case);
    }
    close(session);
}

/// **As many records go as the rule has rounds, and none more.** While a round is on its way the
/// next one is not to be had yet, and behind the last one there is nobody to ask for. Neither
/// reaches the engine: the numbers of the records have no gap.
#[test]
fn a_round_too_many_never_reaches_the_engine() {
    let case = &cases()[1];
    let mut session = of_depth(2);
    let mut slots = Slots::new(&session, 1, 2, CELLS);
    let mut one = enter(&mut session, &mut slots, case);
    prompt(&mut session, &mut slots, one.1, case);
    let mut records = vec![];
    for n in 0..rounds() {
        records.push(goes(&mut session, &mut slots, one.1, n));
        assert_eq!(
            slots.round(&mut session, one.1),
            Err(BatchRefusedWire::RequestCannotStep(0)),
            "round {n} is on its way"
        );
        comes(&mut session, &mut slots, one.1, n);
    }
    assert_eq!(
        slots.round(&mut session, one.1),
        Err(BatchRefusedWire::InvalidStepCounts),
        "nobody is left to run"
    );
    let next = enter(&mut session, &mut slots, case);
    let after = slots
        .prompt(&mut session, next.1, case.prompt.len())
        .unwrap_or_else(|e| panic!("the next: {e:?}"));
    records.push(after);
    assert!(
        records.windows(2).all(|w| w[1].0 == w[0].0 + 1),
        "{records:?}"
    );
    assert_eq!(row(&slots.back(&mut session)), (next.1, None, false));
    assert_eq!(
        heard(&mut session, &mut one.0),
        (case.blocks[rounds() - 1].clone(), Some(EndWire::Done))
    );
    close(session);
}

/// **The first round needs no word of its prompt**, so it goes while that is on its way, and also
/// right behind the prompt's reading. A later round has to wait until the one before it was told.
#[test]
fn by_slots_a_first_round_goes_while_its_prompt_is_on_its_way() {
    let case = &cases()[1];
    let mut session = of_depth(2);
    let mut slots = Slots::new(&session, 1, 2, CELLS);
    let mut one = enter(&mut session, &mut slots, case);
    slots
        .prompt(&mut session, one.1, case.prompt.len())
        .unwrap_or_else(|e| panic!("the prompt: {e:?}"));
    goes(&mut session, &mut slots, one.1, 0);
    assert_eq!(
        row(&slots.back(&mut session)),
        (one.1, None, false),
        "the prompt is back, with a round behind it"
    );
    comes(&mut session, &mut slots, one.1, 0);
    to_the_end(&mut session, &mut slots, &mut one, 1, case);
    close(session);
}

#[test]
fn a_round_goes_right_behind_a_prompts_reading_and_not_behind_a_rounds() {
    let case = &cases()[1];
    let mut session = open(Words::Narrow);
    let mut slots = Slots::new(&session, 1, 1, CELLS);
    let mut one = enter(&mut session, &mut slots, case);
    slots
        .prompt(&mut session, one.1, case.prompt.len())
        .unwrap_or_else(|e| panic!("the prompt: {e:?}"));
    let went = slots.read_and_round(&mut session, one.1);
    assert!(
        matches!(went, FollowingSubmission::Attempted(Ok(_), _)),
        "round 0 of slot {:?} does not go: {went:?}",
        one.1
    );
    assert_eq!(row(&slots.told(&mut session)), (one.1, None, false));
    let went = slots.read_and_round(&mut session, one.1);
    assert!(
        matches!(
            went,
            FollowingSubmission::Attempted(Err(BatchRefusedWire::RequestCannotStep(0)), _)
        ),
        "round 0 is not told yet: {went:?}"
    );
    assert_eq!(row(&slots.told(&mut session)), (one.1, None, false));
    to_the_end(&mut session, &mut slots, &mut one, 1, case);
    close(session);
}

/// **A prompt's last step is given out to nobody**, also where the prompt is as long as the
/// scheduler says a page is: every round follows that step, and who gets it may let it go.
#[test]
fn a_prompt_as_long_as_a_page_would_be_keeps_its_last_step() {
    let case = &cases()[2];
    let mut session = open(Words::Narrow);
    let mut slots = Slots::new(&session, 1, 1, case.prompt.len() as u32);
    let mut one = enter(&mut session, &mut slots, case);
    prompt(&mut session, &mut slots, one.1, case);
    assert!(
        slots.ends.is_empty(),
        "the end of a page of {} rows is given out: {:?}",
        case.prompt.len(),
        slots.ends
    );
    to_the_end(&mut session, &mut slots, &mut one, 0, case);
    assert!(
        slots.ends.is_empty(),
        "a round is given out as the end of a page: {:?}",
        slots.ends
    );
    close(session);
}

/// Where a client leaves.
#[derive(Clone, Copy, Debug)]
enum Leaves {
    WithItsPromptOnItsWay,
    BetweenTwoRounds,
    WithARoundOnItsWay,
}

/// **A client leaves in the middle, and its slot goes to the next one, who gets its own block.**
/// The request in the other slot stands between two rounds meanwhile, and goes on right.
#[test]
fn by_slots_a_slot_is_used_again_after_a_client_left() {
    let all = cases();
    let (long, short, other) = (&all[4], &all[0], &all[1]);
    for how in [
        Leaves::WithItsPromptOnItsWay,
        Leaves::BetweenTwoRounds,
        Leaves::WithARoundOnItsWay,
    ] {
        let mut session = open(Words::Narrow);
        let mut slots = Slots::new(&session, 2, 1, CELLS);
        let mut waits = enter(&mut session, &mut slots, other);
        prompt(&mut session, &mut slots, waits.1, other);
        goes(&mut session, &mut slots, waits.1, 0);
        comes(&mut session, &mut slots, waits.1, 0);
        let mut left = enter(&mut session, &mut slots, long);
        match how {
            Leaves::WithItsPromptOnItsWay => {
                slots
                    .prompt(&mut session, left.1, long.prompt.len())
                    .unwrap_or_else(|e| panic!("the prompt: {e:?}"));
            }
            Leaves::BetweenTwoRounds | Leaves::WithARoundOnItsWay => {
                prompt(&mut session, &mut slots, left.1, long);
                goes(&mut session, &mut slots, left.1, 0);
                comes(&mut session, &mut slots, left.1, 0);
            }
        }
        if matches!(how, Leaves::WithARoundOnItsWay) {
            goes(&mut session, &mut slots, left.1, 1);
        }
        let _wake = session.end_request(left.0.name, ServerEndReason::Cancelled);
        if matches!(how, Leaves::BetweenTwoRounds) {
            assert!(slots.take_out(&mut session, left.1), "{how:?}");
        } else {
            assert_eq!(
                row(&slots.back(&mut session)),
                (left.1, None, true),
                "{how:?}: nobody is there"
            );
        }
        assert_eq!(
            heard(&mut session, &mut left.0),
            (vec![], Some(EndWire::Cancelled)),
            "{how:?}: no block was whole"
        );
        let mut comes_next = enter(&mut session, &mut slots, short);
        assert_eq!(comes_next.1, left.1, "{how:?}: the slot is free again");
        prompt(&mut session, &mut slots, comes_next.1, short);
        to_the_end(&mut session, &mut slots, &mut comes_next, 0, short);
        to_the_end(&mut session, &mut slots, &mut waits, 1, other);
        close(session);
    }
}

/// **A request comes again only as long as its prompt did not go in.** The session takes a prompt's
/// last word once, and the prompt goes whole. So a request that is taken out later cannot begin
/// anew: behind its prompt the prompt is refused by name as it is sent, and behind a round, where
/// it would begin again from masks after a block that it has, it gets no slot.
#[test]
fn a_request_comes_again_only_before_its_prompt_went() {
    let case = &cases()[1];
    let words = case.prompt.len();
    let mut session = open(Words::Narrow);
    let mut slots = Slots::new(&session, 1, 1, CELLS);
    let mut one = enter(&mut session, &mut slots, case);
    assert!(slots.take_out(&mut session, one.1));
    one.1 = slots
        .admit(&mut session, &one.0)
        .expect("nothing of it went, so it comes again");
    prompt(&mut session, &mut slots, one.1, case);
    goes(&mut session, &mut slots, one.1, 0);
    comes(&mut session, &mut slots, one.1, 0);
    assert!(slots.take_out(&mut session, one.1));
    assert_eq!(slots.admit(&mut session, &one.0), None, "it has a round");

    let mut two = enter(&mut session, &mut slots, case);
    prompt(&mut session, &mut slots, two.1, case);
    assert!(slots.take_out(&mut session, two.1));
    two.1 = slots
        .admit(&mut session, &two.0)
        .expect("it was given nothing");
    let again = slots.prompt(&mut session, two.1, words);
    assert_eq!(
        again,
        Err(BatchRefusedWire::Refused(
            CallRefusalWire::InputAlreadyComplete
        )),
        "its prompt went before"
    );
    assert!(session.broken().is_none(), "a refusal breaks nothing");
    assert!(slots.take_out(&mut session, two.1));

    let mut three = enter(&mut session, &mut slots, case);
    prompt(&mut session, &mut slots, three.1, case);
    to_the_end(&mut session, &mut slots, &mut three, 0, case);
    close(session);
}

/// A session whose kernels lose the numbers of token [`SPOILED`]: a step that reads it has no
/// finite logits.
fn that_spoils() -> Session {
    try_open_on(OneCpu(table_that_spoils), Words::Narrow, |_| ())
        .unwrap_or_else(|why| panic!("no session: {why:?}"))
}

/// The record of round `n` of the request `asked` in `slot` is back, and the request ends by it as
/// a fault: its client has no block, and no round goes on from it.
fn fails(
    session: &mut Session,
    slots: &mut Slots,
    (asked, slot): &mut (LetIn, RequestSlot),
    n: usize,
) {
    let back = slots.back(session);
    let [r] = back.as_slice() else {
        panic!("one row a record: {back:?}")
    };
    assert_eq!(
        (r.request_slot, r.ended, r.over),
        (*slot, Some(EndWire::Fault), false),
        "round {n}: {r:?}"
    );
    assert_eq!(
        heard(session, asked),
        (vec![], Some(EndWire::Fault)),
        "round {n} gave no block"
    );
    assert!(!session.is_live(asked.name));
    assert_eq!(
        slots.round(session, *slot),
        Err(BatchRefusedWire::InvalidStepCounts),
        "nobody is left to run in slot {slot:?}"
    );
}

/// Whether some place holds the token that is lost.
fn spoiled(words: &[i64]) -> bool {
    words.contains(&SPOILED)
}

/// **A last round that was not computed is no answer.** The second round puts the lost token into
/// the block, so the last one reads it, has no finite logits and leaves no token in any place. A
/// block is whole then by its shape, and no mask is left in it. Its client gets no block and is
/// told of a fault; the request beside it, which never meets that token, gets its answer, and the
/// slot goes to the next one.
#[test]
fn a_last_round_without_finite_logits_ends_as_a_fault_and_never_as_an_answer() {
    let all = cases();
    let (lost, whole) = (&all[2], &all[1]);
    assert!(
        !spoiled(&lost.prompt) && !spoiled(&lost.blocks[0]) && spoiled(&lost.blocks[1]),
        "the last round reads it"
    );
    assert!(!spoiled(&whole.prompt) && !whole.blocks.iter().any(|b| spoiled(b)));
    let mut session = that_spoils();
    let mut slots = Slots::new(&session, 2, 1, CELLS);
    let [mut one, mut other] = [lost, whole].map(|case| {
        let asked = enter(&mut session, &mut slots, case);
        prompt(&mut session, &mut slots, asked.1, case);
        asked
    });
    let last = rounds() - 1;
    for n in 0..last {
        for slot in [one.1, other.1] {
            goes(&mut session, &mut slots, slot, n);
            comes(&mut session, &mut slots, slot, n);
        }
    }
    goes(&mut session, &mut slots, one.1, last);
    fails(&mut session, &mut slots, &mut one, last);
    to_the_end(&mut session, &mut slots, &mut other, last, whole);
    let mut next = enter(&mut session, &mut slots, whole);
    prompt(&mut session, &mut slots, next.1, whole);
    to_the_end(&mut session, &mut slots, &mut next, 0, whole);
    assert!(
        session.broken().is_none(),
        "one request's fault breaks nothing"
    );
    close(session);
}

/// **No round goes on from one that was not computed.** The prompt has the lost token, so the first
/// round has no finite logits.
#[test]
fn a_first_round_without_finite_logits_ends_its_request() {
    let all = cases();
    let (lost, whole) = (&all[4], &all[1]);
    assert!(spoiled(&lost.prompt), "the first round reads it");
    let mut session = that_spoils();
    let mut slots = Slots::new(&session, 2, 1, CELLS);
    let mut one = enter(&mut session, &mut slots, lost);
    let mut other = enter(&mut session, &mut slots, whole);
    prompt(&mut session, &mut slots, one.1, lost);
    prompt(&mut session, &mut slots, other.1, whole);
    goes(&mut session, &mut slots, one.1, 0);
    fails(&mut session, &mut slots, &mut one, 0);
    to_the_end(&mut session, &mut slots, &mut other, 0, whole);
    close(session);
}

/// The start refuses the session, by these words and numbers.
fn refused(words: Words, stores: usize) -> (String, Vec<i64>) {
    // A store that the start takes by itself: its pages have room for the longest request.
    let table = Some(TableConfigWire {
        requests: 1,
        max_units_per_request: 16,
        update_plans: vec![],
    });
    let store = StoreConfigWire {
        units: 16,
        reserved_pages: 0,
        parts: 1,
        cells_per_unit: 4,
        table,
        steps_read: None,
        pass_rows: false,
    };
    match try_open(words, |c| c.stores = vec![store; stores]) {
        Err(why) => match *why {
            OpenRefusedWire::Startup { why, numbers } => (why, numbers),
            other => panic!("refused by another check: {other:?}"),
        },
        Ok(session) => {
            close(session);
            panic!("the session started, with {words:?} words and {stores} stores");
        }
    }
}

/// **Before any request comes**: words of a prompt that the slots cannot hold are refused by name,
/// and never cut short.
#[test]
fn a_start_with_words_of_64_bits_is_refused_by_name() {
    let why = "request slots take a prompt whose words have 4 bytes: the bytes of a word here";
    assert_eq!(refused(Words::Wide, 0), (why.to_string(), vec![8]));
}

/// The plans here keep no pages, so no plan writes the table of a store of pages. That check
/// answers, as for every other model.
#[test]
fn a_start_with_a_store_of_pages_that_no_plan_has_is_refused_by_name() {
    let why = "the plans said to write the block table bring it to no GPU";
    assert_eq!(refused(Words::Narrow, 1), (why.to_string(), vec![]));
}

/// With two such stores the start asks first which store each cache has.
#[test]
fn a_start_with_two_stores_that_no_plan_has_is_refused_by_name() {
    let why = "the config does not say the store of each cache, and its stores are";
    assert_eq!(refused(Words::Narrow, 2), (why.to_string(), vec![2]));
}
