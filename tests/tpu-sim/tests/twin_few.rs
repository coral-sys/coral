//! **Steps with prompts for few requests**, in the small twin of the server for eight v6e chips. A
//! step with prompts of at most 32 requests has programs of its own, whose page lists are for 32
//! requests, and which write the first 32 of the 256 picks that chip 0 keeps. One request more
//! goes by the programs for 256.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::{start_for, Running};
use coral_tpu_sim::llama::twin::{FEW, KEPT};
use coral_tpu_sim::small::{SmallModel, TwinFewSaidMany, TwinManyToFew, TwinWhole};
use coral_tpu_sim::telling::StepSeen;
use coral_tpu_sim::texts::Emitted;
use std::sync::Mutex;

#[path = "both/together.rs"]
mod together;
use together::{all_right, sures};

/// A server is ended by a signal, which ends every one of the process: so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// The emitted programs under a name of their own, so that a server's log is its own.
macro_rules! emitted_as {
    ($($name:ident, $looks:literal;)*) => {$(
        struct $name;
        impl Programs for $name {
            fn of(p: &Emitted) -> (ProgramWire, String) {
                EmittedPrograms::of(p)
            }
            fn looks_at_picks() -> bool {
                $looks
            }
        }
    )*};
}
emitted_as! {
    Honest, false;
    WithPicks, true;
    Misled, false;
    Refused, false;
}

fn started<M: SmallModel, P: Programs>(name: &'static str) -> Running {
    start_for::<M, P>(name).unwrap_or_else(|e| panic!("{e:#?}"))
}

/// More requests than the programs for few have page lists.
const MANY: usize = 40;

/// Ends `server`, and gives what its counts say of refused batches: `0`, or each reason with how
/// many.
fn refused_batches(server: Running) -> String {
    let (code, said) = server.ended();
    assert_eq!(code, 0, "{said:#?}");
    let of = said.iter().find_map(|l| l.split_once(" records_refused"));
    let of = of.expect("its counts").1.split(' ').next();
    of.unwrap_or_default().trim_start_matches('=').to_string()
}

/// Whether the step has prompts in it: its programs have more rows than page lists.
fn with_prompts(s: &StepSeen) -> bool {
    s.lists.is_some_and(|lists| s.size > lists)
}

/// Requests whose answers end at different times, and many prompts that are read meanwhile: first
/// 36 write, then the 16 that came last, beside the same prompts. So a step for few requests
/// follows one for many, and its rows take their tokens from the picks of that. The 16 come while
/// the 20 run, so they have the last places of a step for many.
fn fewer_and_fewer<P: Programs>(server: &Running, first: u64) {
    let short = sures(first, &[4, 5, 6], 20, 9);
    let long = sures(first + 100_000, &[4, 5, 6], 16, 16);
    let late = sures(first + 200_000, &[200], 40, 1);
    let writes = || server.beside::<P>(&short, short.len(), &long);
    let n = short.len() + long.len();
    let (replies, others) = server.beside_by::<P, _>(writes, n, &late);
    all_right(&short, &replies[0]);
    all_right(&long, &replies[1]);
    all_right(&late, &others);
}

/// **A step with prompts goes by the programs for 32 requests as long as it has no more**, and by
/// those for 256 with more, and all have their words. A row of a step for few takes its token from
/// a pick behind the 32nd, which a step for many has left.
#[test]
fn a_step_of_few_requests_has_lists_for_few() {
    let _turn = TURN.lock();
    let server = started::<TwinWhole, Honest>("twin-few");
    // That the 33rd makes the difference the scheduler's own test holds, for every number.
    for (at, n) in (0..).zip([FEW / 2, MANY]) {
        let from = said::<Honest>().steps().len();
        let all = sures(4_000_000 + 1_000_000 * at, &[34], n, 2);
        all_right(&all, &server.together::<Honest>(&all));
        let steps = said::<Honest>().steps().split_off(from);
        let read = steps.iter().filter(|s| with_prompts(s));
        let read: Vec<_> = read.map(|s| (s.requests.len(), s.size, s.lists)).collect();
        println!("{n} prompts at once: requests, rows and lists of the steps {read:?}");
        let most = read.iter().max().expect("a step with prompts");
        assert_eq!(most.0 > FEW, n > FEW, "{most:?}");
        assert_eq!(most.2, Some(if n > FEW { 256 } else { FEW }));
    }
    fewer_and_fewer::<Honest>(&server, 6_000_000);
    assert_eq!(said::<Honest>().all(), Vec::<String>::new());
    let steps = said::<Honest>().steps();
    let mut of = [0, 0];
    for s in steps.iter().filter(|s| with_prompts(s)) {
        let few = s.requests.len() <= FEW;
        assert_eq!(s.lists, Some(if few { FEW } else { 256 }), "{s:?}");
        of[usize::from(!few)] += 1;
    }
    let far = steps
        .iter()
        .filter(|s| with_prompts(s) && s.lists == Some(FEW));
    let far = far.filter(|s| s.fed_from >= Some(FEW)).count();
    println!(
        "{} steps with prompts for few requests, {} for many; {far} of the first take a token from \
         a pick behind the {FEW}nd",
        of[0], of[1]
    );
    assert!(of[0] > 0 && of[1] > 0 && far > 0);
    assert_eq!(refused_batches(server), "0", "nothing is planted here");
}

/// **The picks that a step has no row for come back unchanged**: a program for 32 requests writes
/// the first 32 of the 256 that chip 0 keeps. Here they are read behind each step.
#[test]
fn a_step_for_few_leaves_the_other_picks() {
    let _turn = TURN.lock();
    let server = started::<TwinWhole, WithPicks>("twin-few-picks");
    let many = sures(7_000_000, &[4, 5, 6], 120, 2);
    all_right(&many, &server.together::<WithPicks>(&many));
    fewer_and_fewer::<WithPicks>(&server, 8_000_000);
    let steps = said::<WithPicks>().steps();
    let (mut held, mut few, mut wrote) = (0, 0, 0);
    for w in steps.windows(2) {
        let own = w[1].lists.expect("page lists");
        assert_eq!([w[0].picks.len(), w[1].picks.len()], [KEPT; 2]);
        assert_eq!(w[0].picks[own..], w[1].picks[own..], "behind {:?}", w[1]);
        held += KEPT - own;
        wrote += usize::from(w[0].picks[..own] != w[1].picks[..own]);
        // One that is only zeros would tell nothing.
        let left = w[1].picks[own..].iter().any(|word| *word != 0);
        few += usize::from(with_prompts(&w[1]) && own == FEW && left);
    }
    println!(
        "{held} picks behind {} steps are those of the step before; {few} steps with prompts for \
         few requests left some that are not 0; {wrote} steps wrote others in their own places",
        steps.len()
    );
    assert!(held > 0 && few > 0 && wrote > 0);
}

/// **Planted: a plan for 32 requests is said to take 255**, and the start refuses it with the
/// number of the plan.
#[test]
fn a_plan_for_few_that_is_said_to_take_many_does_not_start() {
    let _turn = TURN.lock();
    let Err(why) = start_for::<TwinFewSaidMany, Refused>("twin-few-said") else {
        panic!("it started")
    };
    let why = why.join("\n");
    println!("{why}");
    assert!(
        why.contains("is said to take 255 requests, and it has room for 32"),
        "{why}"
    );
}

/// **Planted: the scheduler is told the same behind that check, and gives more than 32 requests to
/// a plan for 32.** The session refuses that batch before anything runs, and says so in the
/// server's counts. The server then deals the same requests out in smaller ones, and each has its
/// words.
#[test]
fn more_requests_than_a_plan_has_lists_are_refused() {
    let _turn = TURN.lock();
    let server = started::<TwinManyToFew, Misled>("twin-many-to-few");
    // As many as the plan has room for have their words by it.
    let few = sures(9_000_000, &[34], FEW / 2, 2);
    all_right(&few, &server.together::<Misled>(&few));
    let many = sures(9_200_000, &[34], MANY, 2);
    let replies = server.together::<Misled>(&many);
    let of = many.iter().zip(&replies);
    let (mut right, mut none, mut others) = (0, 0, 0);
    for (one, reply) in of {
        match reply.words() {
            None => none += 1,
            Some(words) if words == one.words => right += 1,
            Some(_) => others += 1,
        }
    }
    let went = said::<Misled>().steps();
    let of = |s: &StepSeen| (s.requests.len(), s.size, s.lists);
    println!(
        "requests, rows and lists of the steps {:?}",
        went.iter().map(of).collect::<Vec<_>>()
    );
    let over = went
        .iter()
        .filter(|s| s.lists.is_some_and(|n| s.requests.len() > n));
    let over = over.count();
    println!("{right} have their words, {none} have none, {others} have others; {over} steps ran with more requests than lists");
    let refused = refused_batches(server);
    println!("{refused} batches were refused");
    assert_eq!((right, none, others), (MANY, 0, 0));
    assert_eq!(over, 0, "a step was too wide");
    assert_ne!(refused, "0", "no plan for 32 was given more");
    assert!(refused.starts_with("[BadBinding]="), "{refused}");
}
