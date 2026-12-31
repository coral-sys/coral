//! **An answer of several blocks, through the public session.** A block is filled over the model's
//! rounds once all before it are full, and reads them. Every answer is held after every round
//! against the separate program's, which makes one block after the other and has no place yet of a
//! later one. The weights are made up and the device is simulated: a test run, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_simulated_driver::device::KernelTable;
use coral_server_worker::wire::{
    BatchRefusedWire, EndWire, InvocationIdWire, RequestSlot, ServerEndReason,
};
use coral_test_plans::block::{BLOCK, MASK};
use external_block_run::answers::{answers, lengths, model, planted, schedule, Answered};
use external_block_run::by_slots::{ask, close, heard, try_open_model, LetIn, OneCpu, Session, Slots};
use external_block_run::model::{table, table_that_spoils, Words, SPOILED};

/// More rows than any prompt here has.
const CELLS: u32 = 64;

/// A session for answers of `places` places. `early`: a client hears of every round.
fn open(kernels: fn() -> KernelTable, places: u64, early: bool) -> Session {
    try_open_model(OneCpu(kernels), model(places, early), |_| ())
        .unwrap_or_else(|why| panic!("no session: {why:?}"))
}

/// A request under way.
struct One<'a> {
    case: &'a Answered,
    asked: LetIn,
    slot: RequestSlot,
    /// The rounds that were told.
    rounds: usize,
    /// The records that ran for it.
    records: Vec<InvocationIdWire>,
}

impl<'a> One<'a> {
    /// The request for the answer to the prompt of `case` is let in, and its prompt is in.
    fn enter(session: &mut Session, slots: &mut Slots, case: &'a Answered) -> Self {
        let asked = ask(session, &case.prompt, Words::Narrow);
        let slot = slots.admit(session, &asked).expect("a slot is free");
        let sent = slots
            .prompt(session, slot, case.prompt.len())
            .unwrap_or_else(|e| panic!("the prompt: {e:?}"));
        let back = slots.back(session);
        assert!(back[0].good && back[0].ended.is_none(), "{back:?}");
        One {
            case,
            asked,
            slot,
            rounds: 0,
            records: vec![sent],
        }
    }

    /// The next round goes and is told. What the client got by it, and how its stream ended.
    fn round(&mut self, session: &mut Session, slots: &mut Slots) -> (Vec<i64>, Option<EndWire>) {
        let sent = slots
            .round(session, self.slot)
            .unwrap_or_else(|e| panic!("round {}: {e:?}", self.rounds));
        self.records.push(sent);
        let back = slots.back(session);
        assert_eq!(back.len(), 1, "one row a record");
        assert_eq!(back[0].request_slot, self.slot);
        self.rounds += 1;
        heard(session, &mut self.asked)
    }

    /// The next round, by which a client that hears of every round gets the reference's answer
    /// after it.
    fn right_round(&mut self, session: &mut Session, slots: &mut Slots) {
        let n = self.rounds;
        let last = n + 1 == self.case.after.len();
        let want = (self.case.after[n].clone(), last.then_some(EndWire::Done));
        let got = self.round(session, slots);
        assert_eq!(got, want, "round {n} behind {:?}", self.case.prompt);
    }

    fn to_the_end(&mut self, session: &mut Session, slots: &mut Slots) {
        while self.rounds < self.case.after.len() {
            self.right_round(session, slots);
        }
    }
}

/// **Every prompt of the reference with every length of answer, round by round**: one place before
/// the end of a block, at it and one behind it, two and three whole blocks, and a last one that is
/// not full. The prompts have one word up to all that the model takes.
#[test]
fn every_round_of_every_block_is_the_references() {
    assert_eq!(lengths(), [4, 5, 6, 10, 12, 15]);
    for places in lengths() {
        let mut session = open(table, places, true);
        let mut slots = Slots::new(&session, 1, 1, CELLS);
        for case in answers(places) {
            let mut one = One::enter(&mut session, &mut slots, &case);
            one.to_the_end(&mut session, &mut slots);
        }
        close(session);
    }
}

/// **How many records an answer takes**: one for the prompt and one for each round, so 8 for 12
/// words where a model that makes one word a step has 12 steps behind its prompt. One more round is
/// not to be had.
#[test]
fn an_answer_takes_as_many_records_as_its_blocks_have_rounds() {
    for (places, records) in [(4, 4), (5, 4), (6, 5), (10, 7), (12, 8), (15, 10)] {
        assert_eq!(schedule(places).len() + 1, records, "{places} places");
        let all = answers(places);
        let mut session = open(table, places, true);
        let mut slots = Slots::new(&session, 1, 1, CELLS);
        let mut one = One::enter(&mut session, &mut slots, &all[1]);
        one.to_the_end(&mut session, &mut slots);
        assert_eq!(one.records.len(), records, "{places} places");
        assert!(
            one.records.windows(2).all(|w| w[1].0 == w[0].0 + 1),
            "{:?}",
            one.records
        );
        assert_eq!(
            slots.round(&mut session, one.slot),
            Err(BatchRefusedWire::InvalidStepCounts),
            "nobody is left to run"
        );
        close(session);
    }
}

/// **The second block reads the first.** The reference has the answers that a model would give
/// whose blocks see masks in the place of those before them, and they are others.
#[test]
fn a_later_block_hangs_on_the_ones_before_it() {
    for places in [10, 12, 15] {
        let all = answers(places);
        let others = all
            .iter()
            .filter(|c| c.after.last() != Some(&c.blind))
            .count();
        assert!(others >= 4, "{places} places: {others} of {}", all.len());
        assert!(
            all.iter().all(|c| c.blind[..BLOCK] == c.after[2][..BLOCK]),
            "the first block is the same"
        );
    }
}

/// A client that hears of every round has the whole first block while the second one is made; one
/// that does not gets nothing before the end, and then the whole answer.
#[test]
fn a_client_has_the_first_block_while_the_second_is_made() {
    let all = answers(12);
    let case = &all[2];
    for early in [true, false] {
        let mut session = open(table, 12, early);
        let mut slots = Slots::new(&session, 1, 1, CELLS);
        let mut one = One::enter(&mut session, &mut slots, case);
        let mut got = vec![];
        for _ in 0..3 {
            got = one.round(&mut session, &mut slots).0;
        }
        assert!(session.is_live(one.asked.name));
        if early {
            assert_eq!(
                got[..BLOCK],
                case.after[6][..BLOCK],
                "the first block is whole"
            );
            assert!(
                got[BLOCK..].iter().all(|x| *x == MASK),
                "and nothing of the next"
            );
        } else {
            assert!(got.is_empty(), "nothing before the end: {got:?}");
        }
        let mut last = (vec![], None);
        while one.rounds < case.after.len() {
            last = one.round(&mut session, &mut slots);
        }
        assert_eq!(last, (case.after[6].clone(), Some(EndWire::Done)));
        close(session);
    }
}

/// **Three requests at once, their rounds in turns, each in another block.** Two prompts differ in
/// the last word alone and have the same answer after their first round. One ends while the others
/// go on, and its slot goes to a new request.
#[test]
fn requests_in_different_blocks_stay_apart() {
    let all = answers(12);
    assert_eq!(
        all[2].after[0], all[3].after[0],
        "the first round cannot tell them apart"
    );
    assert_ne!(all[2].after.last(), all[3].after.last());
    let mut session = open(table, 12, true);
    let mut slots = Slots::new(&session, 3, 1, CELLS);
    let mut first = One::enter(&mut session, &mut slots, &all[2]);
    // The first one is in its second block as the second comes, and in its last as the third does.
    for _ in 0..4 {
        first.right_round(&mut session, &mut slots);
    }
    let mut second = One::enter(&mut session, &mut slots, &all[3]);
    for _ in 0..2 {
        first.right_round(&mut session, &mut slots);
        second.right_round(&mut session, &mut slots);
    }
    let mut third = One::enter(&mut session, &mut slots, &all[4]);
    first.right_round(&mut session, &mut slots);
    assert!(!session.is_live(first.asked.name), "it is over");
    second.right_round(&mut session, &mut slots);
    third.right_round(&mut session, &mut slots);
    let mut fourth = One::enter(&mut session, &mut slots, &all[0]);
    assert_eq!(fourth.slot, first.slot, "the slot is used again");
    while fourth.rounds < all[0].after.len() {
        for one in [&mut second, &mut third, &mut fourth] {
            if one.rounds < one.case.after.len() {
                one.right_round(&mut session, &mut slots);
            }
        }
    }
    close(session);
}

/// **A client leaves in the middle of its second block**, between two rounds or with one on its
/// way. Its slot goes to the next request, which begins from masks, and the request beside it goes
/// on.
#[test]
fn a_slot_is_used_again_after_a_client_left_in_its_second_block() {
    let all = answers(12);
    for on_its_way in [false, true] {
        let mut session = open(table, 12, true);
        let mut slots = Slots::new(&session, 2, 1, CELLS);
        let mut beside = One::enter(&mut session, &mut slots, &all[1]);
        let mut left = One::enter(&mut session, &mut slots, &all[4]);
        for _ in 0..4 {
            beside.right_round(&mut session, &mut slots);
            left.right_round(&mut session, &mut slots);
        }
        if on_its_way {
            slots
                .round(&mut session, left.slot)
                .unwrap_or_else(|e| panic!("the round: {e:?}"));
        }
        let _wake = session.end_request(left.asked.name, ServerEndReason::Cancelled);
        if on_its_way {
            assert!(slots.back(&mut session)[0].over, "nobody is there");
        } else {
            assert!(slots.take_out(&mut session, left.slot));
        }
        assert_eq!(
            heard(&mut session, &mut left.asked),
            (vec![], Some(EndWire::Cancelled))
        );
        let mut next = One::enter(&mut session, &mut slots, &all[3]);
        assert_eq!(next.slot, left.slot, "the slot is free again");
        next.to_the_end(&mut session, &mut slots);
        beside.to_the_end(&mut session, &mut slots);
        close(session);
    }
}

/// **A round of the second block without finite logits ends its request as a fault.** The numbers
/// of one token are lost, and the second block takes that token. The round after it has no finite
/// logits, and the kernel that holds places back hands that on. The client has the answers before
/// it and gets none by it.
#[test]
fn a_round_without_finite_logits_in_the_second_block_ends_its_request() {
    let all = answers(15);
    let lost = |x: &Vec<i64>| x.contains(&SPOILED);
    let (case, n) = all
        .iter()
        .filter(|c| !lost(&c.prompt))
        .filter_map(|c| Some((c, c.after.iter().position(lost)?)))
        .find(|(_, n)| (3..6).contains(n))
        .expect("a prompt whose second block takes the token first");
    let mut session = open(table_that_spoils, 15, true);
    let mut slots = Slots::new(&session, 1, 1, CELLS);
    let mut one = One::enter(&mut session, &mut slots, case);
    for _ in 0..=n {
        one.right_round(&mut session, &mut slots);
    }
    let got = one.round(&mut session, &mut slots);
    assert_eq!(got, (vec![], Some(EndWire::Fault)));
    assert!(!session.is_live(one.asked.name));
    close(session);
}

/// The first round by which a client of the kernels `kernels` gets another answer than the
/// reference's, for each prompt of `places` places; `None` where every round is right.
fn first_wrong(kernels: fn() -> KernelTable, places: u64) -> Vec<Option<usize>> {
    let mut session = open(kernels, places, true);
    let mut slots = Slots::new(&session, 1, 1, CELLS);
    let mut wrong = vec![];
    for case in answers(places) {
        let mut one = One::enter(&mut session, &mut slots, &case);
        let mut first = None;
        while one.rounds < case.after.len() {
            let n = one.rounds;
            if one.round(&mut session, &mut slots).0 != case.after[n] {
                first = first.or(Some(n));
            }
            if !session.is_live(one.asked.name) {
                break;
            }
        }
        wrong.push(first);
    }
    close(session);
    wrong
}

/// **What the comparison has to see.** Each planted kernel is wrong in one thing, and the
/// reference's rounds show it for some prompt; the right kernels are right for all.
#[test]
fn each_wrong_kernel_shows_in_the_rounds() {
    assert!(first_wrong(table, 12).iter().all(Option::is_none));
    // A round of the first block sees the masks of the others, or fills their places.
    for kernels in [planted::all_seen, planted::none_held, planted::begins_late] {
        let wrong = first_wrong(kernels, 12);
        assert!(wrong.iter().any(|n| n.is_some_and(|n| n < 3)), "{wrong:?}");
    }
    // The first block is right, and the second one does not read it.
    let wrong = first_wrong(planted::full_unseen, 12);
    assert!(wrong.iter().any(Option::is_some), "{wrong:?}");
    assert!(wrong.iter().flatten().all(|n| *n >= 3), "{wrong:?}");
    // With one block there is nothing to hold back and nothing to hide.
    for kernels in [planted::all_seen, planted::none_held] {
        assert!(first_wrong(kernels, 5).iter().all(Option::is_none));
    }
}
