//! **A request that draws is refused by a plan that takes the largest logit alone**, in the server
//! for eight v6e chips. The test ends its server to read what it counted, and with it every server
//! of the process, so it stands in a file of its own.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::program::ProgramWire;
use coral_tpu_sim::chips::{said, EmittedPrograms, Programs};
use coral_tpu_sim::client::start_for;
use coral_tpu_sim::small::TwinGreedyFirst;
use coral_tpu_sim::sure::Sure;
use coral_tpu_sim::texts::Emitted;

/// The words of each answer.
const WORDS: usize = 6;

/// The emitted programs once more, with a log of their own.
struct OfTheOther;

impl Programs for OfTheOther {
    fn of(p: &Emitted) -> (ProgramWire, String) {
        EmittedPrograms::of(p)
    }
}

/// **Planted: a request that draws is given to a greedy plan, and gets no word**: the session
/// refuses the step, since its values are not what that plan asks, before any chip is asked. The
/// same prompt with temperature 0 has its words, so the refusal is of the drawing alone. Requests
/// that do not draw have their words before it, beside it and behind it.
#[test]
fn a_request_that_draws_is_refused_by_a_greedy_plan() {
    let greedy = Sure::found::<TwinGreedyFirst>(2_700_000, &[5, 9, 12, 20], 30, WORDS);
    let one = Sure::found::<TwinGreedyFirst>(2_800_000, &[7], 1, WORDS).remove(0);
    let server = start_for::<TwinGreedyFirst, OfTheOther>("twin-greedy-first")
        .unwrap_or_else(|e| panic!("{e:#?}"));
    server.right(&greedy[..10]);
    let reply = std::thread::scope(|s| {
        let load = s.spawn(|| server.right(&greedy[10..20]));
        let reply = server.ask_by(&one.prompt, WORDS, r#""temperature":1.0,"seed":100"#);
        load.join().expect("the others have their words");
        reply
    });
    println!("REFUSED {}", reply.0);
    assert_eq!(reply.words(), None, "a greedy plan gave it words");
    server.right(&[one]);
    server.right(&greedy[20..]);
    assert_eq!(said::<OfTheOther>().all(), Vec::<String>::new());
    let (code, lines) = server.ended();
    let counts = lines.iter().find(|line| line.contains("records_refused["));
    let counts = counts.expect("the server's own counts");
    println!("exit {code}: {counts}");
    let refused = "records_refused[BadBinding]=";
    assert!(
        counts.contains(refused) && counts.matches("records_refused[").count() == 1,
        "refused for another reason"
    );
}
