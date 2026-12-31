//! **Several requests of the block model in one record**, by the calls that a server has. Every
//! answer is held after every round against the program that serves one request alone
//! (`reference/tiny_block.py`). The weights are made up and the device is simulated: a test run,
//! not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_server_worker::wire::{EndWire, RequestSlot, ServerEndReason, StoreIdWire};
use external_block_run::answers::{kept_answers as answers, lengths, Answered};
use external_block_run::by_slots::{ask, close, heard, LetIn, Session, Slots};
use external_block_run::model::Words;
use coral_simulated_driver::device::KernelTable;
use external_block_run::several::{planned, planted, table, try_open, PAGE_ROWS, TOGETHER};

/// The one store of pages.
const STORE: StoreIdWire = StoreIdWire(0);

/// A server that puts what it has into one record.
struct Server {
    session: Session,
    slots: Slots,
    /// The plan of prompts and the plan of rounds.
    plans: [u32; 2],
    /// The records that it sent.
    records: usize,
}

/// A request under way.
struct One<'a> {
    case: &'a Answered,
    asked: LetIn,
    slot: RequestSlot,
    /// The rounds that were told.
    rounds: usize,
}

impl One<'_> {
    fn over(&self) -> bool {
        self.rounds == self.case.after.len()
    }
}

/// The pages of a request: its prompt, and one row that a round takes behind it.
fn pages(case: &Answered) -> u32 {
    (case.prompt.len() as u64 + 1).div_ceil(PAGE_ROWS) as u32
}

impl Server {
    /// For answers of `places` places, `slots` requests and `pages` pages.
    fn open(places: u64, slots: u16, pages: u64) -> Server {
        Server::open_on(table, places, slots, pages)
    }

    /// The same with the kernels `kernels`.
    fn open_on(kernels: fn() -> KernelTable, places: u64, slots: u16, pages: u64) -> Server {
        let of = planned(places, true, pages).unwrap_or_else(|e| panic!("the plans: {e}"));
        let plans = [of.prompts, of.rounds];
        let session = try_open(of, kernels).unwrap_or_else(|e| panic!("no session: {e:?}"));
        let slots = Slots::new(&session, slots, 1, PAGE_ROWS as u32);
        Server {
            session,
            slots,
            plans,
            records: 0,
        }
    }

    /// The request for the answer of `case` is let in, or there is no room for it.
    fn try_admit<'a>(&mut self, case: &'a Answered) -> Option<One<'a>> {
        let asked = ask(&mut self.session, &case.prompt, Words::Narrow);
        let slot = self
            .slots
            .admit_with_pages(&mut self.session, &asked, (STORE, pages(case)))?;
        Some(One {
            case,
            asked,
            slot,
            rounds: 0,
        })
    }

    /// One record with `steps`, by the plan `plan`, sent and told: a good row for each request that
    /// ran.
    fn record(&mut self, plan: usize, steps: &[(RequestSlot, u32)]) {
        assert!(self.sent(plan, steps), "a row that the rule does not take");
    }

    /// The same, and whether every row was good.
    fn sent(&mut self, plan: usize, steps: &[(RequestSlot, u32)]) -> bool {
        self.slots
            .record(&mut self.session, self.plans[plan], steps)
            .unwrap_or_else(|e| panic!("a record of plan {plan} with {steps:?}: {e:?}"));
        self.records += 1;
        let back = self.slots.back(&mut self.session);
        let mut ran: Vec<_> = back.iter().map(|r| r.request_slot).collect();
        let mut sent: Vec<_> = steps.iter().map(|(s, _)| *s).collect();
        ran.sort();
        sent.sort();
        assert_eq!(ran, sent, "a row for each request");
        back.iter().all(|r| r.good)
    }

    /// `cases` are let in, and all their prompts go in by one record.
    fn enter<'a>(&mut self, cases: &[&'a Answered]) -> Vec<One<'a>> {
        let all: Vec<One<'a>> = cases
            .iter()
            .map(|c| self.try_admit(c).expect("there is room"))
            .collect();
        let steps: Vec<_> = all
            .iter()
            .map(|o| (o.slot, o.case.prompt.len() as u32))
            .collect();
        self.record(0, &steps);
        all
    }

    /// The next round of each of `these`, in one record, by which each client gets the reference's
    /// answer after that round.
    fn round(&mut self, these: &mut [&mut One<'_>]) {
        let steps: Vec<_> = these.iter().map(|o| (o.slot, 1)).collect();
        self.record(1, &steps);
        for one in these {
            let n = one.rounds;
            one.rounds += 1;
            let want = (
                one.case.after[n].clone(),
                one.over().then_some(EndWire::Done),
            );
            let got = heard(&mut self.session, &mut one.asked);
            assert_eq!(got, want, "round {n} behind {:?}", one.case.prompt);
        }
    }

    /// Rounds of all of `these` that go on, together, until none does.
    fn to_the_end(&mut self, these: &mut [One<'_>]) {
        while these.iter().any(|o| !o.over()) {
            let mut going: Vec<_> = these.iter_mut().filter(|o| !o.over()).collect();
            self.round(&mut going);
        }
    }
}

/// **Two and three requests in one record, for every length of an answer**: their prompts have
/// other lengths, and after every round each has the answer of the program that serves it alone. A
/// record for the prompts and one for each round is all that they take together, where one request
/// a record takes that for each.
#[test]
fn requests_share_their_records_and_each_gets_its_own_answer() {
    for places in lengths() {
        let all = answers(places);
        for these in [&[0, 4][..], &[1, 4, 0], &[2, 3], &[3, 2, 1]] {
            let mut server = Server::open(places, TOGETHER as u16, 24);
            let cases: Vec<&Answered> = these.iter().map(|i| &all[*i]).collect();
            let mut ones = server.enter(&cases);
            server.to_the_end(&mut ones);
            let rounds = all[0].after.len();
            assert_eq!(server.records, 1 + rounds, "{places} places");
            let alone = these.len() * (1 + rounds);
            println!(
                "{places} places, {} requests: {} records, one by one {alone}",
                these.len(),
                server.records
            );
            close(server.session);
        }
    }
}

/// **Each in another block of its answer**: the second request comes as the first one is a round
/// ahead, the third in the first one's second block. One ends while the others go on, and its slot
/// goes to a new request.
#[test]
fn requests_in_different_blocks_share_a_record() {
    let all = answers(12);
    let mut server = Server::open(12, 3, 24);
    let mut first = server.enter(&[&all[2]]).remove(0);
    server.round(&mut [&mut first]);
    let mut second = server.enter(&[&all[3]]).remove(0);
    for _ in 0..3 {
        server.round(&mut [&mut first, &mut second]);
    }
    let mut third = server.enter(&[&all[4]]).remove(0);
    while !first.over() {
        server.round(&mut [&mut third, &mut first, &mut second]);
    }
    assert!(!server.session.is_live(first.asked.name) && !second.over() && !third.over());
    let fourth = server.enter(&[&all[0]]).remove(0);
    assert_eq!(fourth.slot, first.slot, "the slot is used again");
    server.to_the_end(&mut [second, third, fourth]);
    close(server.session);
}

/// **A client leaves in the middle of a block**, and the one that takes its slot, its pages and the
/// place of its answer begins from masks, while the request beside it goes on.
#[test]
fn a_slot_is_used_again_after_a_client_left_in_a_block() {
    let all = answers(12);
    // Pages for these three and no more, so the next one has those of the one that left. No page 0
    // is set aside.
    let these = [&all[1], &all[2], &all[4]];
    let room = these.iter().map(|c| u64::from(pages(c))).sum();
    let mut server = Server::open(12, 3, room);
    let mut ones = server.enter(&these);
    for _ in 0..4 {
        let mut going: Vec<_> = ones.iter_mut().collect();
        server.round(&mut going);
    }
    let mut left = ones.remove(2);
    let _wake = server
        .session
        .end_request(left.asked.name, ServerEndReason::Cancelled);
    assert!(server.slots.take_out(&mut server.session, left.slot));
    let got = heard(&mut server.session, &mut left.asked);
    assert_eq!(got, (vec![], Some(EndWire::Cancelled)));
    ones.extend(server.enter(&[&all[3]]));
    assert_eq!(ones[2].slot, left.slot, "the slot is free again");
    server.to_the_end(&mut ones);
    close(server.session);
}

/// **A full pool, and a prompt that ends with its page.** A round takes one row behind the prompt,
/// so a prompt of four words has a second page. With pages for two such requests the next one waits
/// until one of them is over.
#[test]
fn a_prompt_that_fills_its_page_has_a_page_for_the_round() {
    let all = answers(5);
    let full = |c: &&Answered| c.prompt.len() as u64 % PAGE_ROWS == PAGE_ROWS - 1;
    let case = all
        .iter()
        .find(full)
        .expect("a prompt that leaves one row of its page");
    let mut longer = case.clone();
    longer.prompt.push(1);
    assert_eq!((pages(case), pages(&longer)), (1, 2));
    let mut server = Server::open(5, 3, 2);
    let mut first = server.enter(&[case, case]);
    assert!(server.try_admit(case).is_none(), "no page is free");
    server.to_the_end(&mut first);
    close(server.session);
}

/// The first round after which one of two requests that share their records has another answer than
/// the reference's; `None`: every round is right.
fn first_wrong(kernels: fn() -> KernelTable, cases: [&Answered; 2]) -> Option<usize> {
    let mut server = Server::open_on(kernels, 12, 2, 24);
    let mut ones = server.enter(&cases);
    let mut wrong = None;
    for n in 0..cases[0].after.len() {
        let steps: Vec<_> = ones.iter().map(|o| (o.slot, 1)).collect();
        if !server.sent(1, &steps) {
            println!("round {n}: the rule does not take this answer, the request ends as a fault");
            wrong = wrong.or(Some(n));
            break;
        }
        for one in &mut ones {
            if heard(&mut server.session, &mut one.asked).0 != one.case.after[n] {
                wrong = wrong.or(Some(n));
            }
        }
    }
    close(server.session);
    wrong
}

/// **What the comparison has to see**: a round that goes on from a stale round, from another
/// request's or from the root, that reads another request's prompt, or its own row behind the
/// prompt, or that writes over the pages through another argument. Each is a kernel that does so,
/// and the answers of the reference show it at the first round that can. The right kernels are
/// right throughout.
#[test]
fn each_wrong_step_shows_in_the_answers() {
    let all = answers(12);
    let cases = [&all[1], &all[4]];
    assert_eq!(first_wrong(table, cases), None);
    // The first round reads no round before it, so only a wrong prompt shows there. The third is
    // the first with a round before it to go back to.
    for (kernels, seen) in [
        (planted::anothers_prompt as fn() -> KernelTable, 0),
        (planted::the_own_step, 0),
        (planted::anothers_round, 1),
        (planted::the_root, 1),
        (planted::writes_the_pages, 1),
        (planted::a_stale_round, 2),
    ] {
        assert_eq!(first_wrong(kernels, cases), Some(seen));
    }
}

/// **A record holds rows of one stage alone, that of its plan**: a round sent to the plan of
/// prompts and a prompt sent to the plan of rounds are refused as they are sent, alone and beside a
/// row that is right. Nothing of them runs: the right record goes after each, and the answers are
/// the reference's.
#[test]
fn a_row_of_another_stage_than_its_plans_is_refused_as_it_is_sent() {
    let all = answers(5);
    let mut server = Server::open(5, 2, 24);
    let [mut one, mut other] = [&all[1], &all[4]].map(|c| server.try_admit(c).expect("room"));
    let words = |o: &One<'_>| (o.slot, o.case.prompt.len() as u32);
    let refused = |server: &mut Server, plan: usize, steps: &[(RequestSlot, u32)]| {
        let plan = server.plans[plan];
        let said = server.slots.record(&mut server.session, plan, steps);
        println!("SEEN plan {plan} with {steps:?}: {said:?}");
        assert!(said.is_err(), "plan {plan} with {steps:?} went as {said:?}");
    };
    // A prompt of one word, too, which has as many rows as a round.
    refused(&mut server, 1, &[(one.slot, 1)]);
    refused(&mut server, 1, &[words(&one)]);
    server.record(0, &[words(&one)]);
    refused(&mut server, 0, &[(one.slot, 1)]);
    // The one has its prompt in, and the other has not: no plan serves both.
    refused(&mut server, 0, &[(one.slot, 1), words(&other)]);
    refused(&mut server, 1, &[(one.slot, 1), (other.slot, 1)]);
    server.round(&mut [&mut one]);
    server.record(0, &[words(&other)]);
    refused(&mut server, 0, &[(one.slot, 1), (other.slot, 1)]);
    server.to_the_end(&mut [one, other]);
    close(server.session);
}
