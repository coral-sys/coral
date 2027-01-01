//! The scheduler over requests with auxiliary inputs. Some tokens of a prompt stand for a value,
//! such as that of a picture. A batch of its own computes the value into a
//! unit of a store, and the batch that runs those tokens reads it there. The tests show that every
//! request ends with its own tokens, that no batch cuts a value or reads one that is in no unit,
//! and that a request without a value waits for no other request. The session is the scripted one
//! ([`crate::fake::values`]), which refuses such a batch by name.
use super::{pays, BatchScheduler, AuxInputPlans};
use crate::fake::values::Units;
use crate::request_notes::RequestNotes;
use crate::{GreedyTwins, Scheduler};
use std::sync::atomic::Ordering;
use crate::fake::{Asked, Fake};
use crate::batch_scheduler_tests::{ask, knobs, nth, plans, whole, Run};
use crate::RecordLog;
use coral_server_scheduling_policy::{InputsTogether, Knobs, SchedulingPolicy};
use coral_runtime_executor::Executor;
use coral_runtime_requests::{
    AuxiliaryInputKind, EndWire, PlanLimits, ServerEndReason, CallRefusalWire,
};
use std::sync::{Arc, Mutex};

/// The prompt tokens that stand for one value.
const TOKENS_PER_VALUE: u32 = 6;

/// Plan 4 computes a value, and plans 5 and 6 are for batches that read one. The numbers before
/// them are the scheduler's plans of tokens ([`plans`]).
fn of_values(units: u32) -> AuxInputPlans {
    let of = |steps| {
        Some(PlanLimits {
            max_requests: 4,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    AuxInputPlans {
        plan: 4,
        kind: AuxiliaryInputKind(0),
        units,
        tokens_per_value: TOKENS_PER_VALUE,
        reader_plan_sizes: vec![None, None, None, None, None, of(12), of(32)],
    }
}

/// A prompt of `tokens` tokens that asks for `outputs` output tokens. `values`: the first token of
/// each of its values, and the value's number.
fn bring(tokens: u32, outputs: u32, values: &'static [(u32, u32)]) -> Asked {
    Asked {
        values,
        ..ask(tokens, outputs)
    }
}

fn run(units: u32, asked: &[Asked]) -> Run {
    let mut run = Run::with(
        plans(),
        Knobs {
            chunk: 16,
            ..knobs(60)
        },
        asked,
    );
    run.s.lock().values = Some(Units::new(units as usize, TOKENS_PER_VALUE, 4, &[5, 6]));
    run.t = run
        .t
        .with_values(of_values(units))
        .expect("a batch takes a value");
    run
}

/// Runs to the end and checks that each request has all its tokens and that no batch was refused.
/// Returns how many values were computed.
fn ends_well(mut run: Run, asked: &[Asked]) -> u32 {
    run.finish();
    for (i, a) in asked.iter().enumerate() {
        assert_eq!(
            run.s.read(nth(i as u64)),
            whole(a.outputs),
            "request {i} of {asked:?}"
        );
    }
    assert_eq!(
        (run.unserved(), run.refusals()),
        (0, 0),
        "{:?}",
        run.s.lock().whys
    );
    let made = run.s.lock().values.as_ref().expect("units").made;
    assert_eq!(run.t.went().aux_input_batches, u64::from(made));
    // A batch that reads no value goes by a plan for values only if that has fewer steps than its
    // plan of tokens. Here only plan 5 can have fewer, with 12 steps: plan 6 has 32, as many as the
    // widest plan of tokens.
    let lone = run.s.lock().values.as_ref().expect("units").lone.clone();
    assert!(
        lone.iter().all(|(plan, steps)| *plan == 5 && *steps <= 12),
        "{lone:?}"
    );
    made
}

#[test]
fn a_request_with_a_value_ends_and_the_value_is_computed_once() {
    let one = [bring(11, 4, &[(3, 7)])];
    assert_eq!(ends_well(run(2, &one), &one), 1);
    // The same value again, at another place, in another request, and twice in one prompt.
    let more = [
        bring(11, 4, &[(3, 7)]),
        bring(9, 3, &[(1, 7)]),
        bring(20, 3, &[(2, 7), (9, 7)]),
    ];
    assert_eq!(ends_well(run(2, &more), &more), 1);
}

/// **Every batch has its end in the record log, one that computes a value too**, before the batch
/// that was sent behind it, and of a model without a sliding window nothing is said of pages. With
/// one batch in flight at most each end stands right behind its batch.
#[test]
fn every_batch_has_its_end_in_the_record_log() {
    let asked = [bring(11, 4, &[(3, 7)]), ask(9, 6), bring(20, 3, &[(2, 8)])];
    let lines = Arc::new(Mutex::new(vec![]));
    let to = Arc::clone(&lines);
    let line = Box::new(move |l: &str| to.lock().expect("no panic").push(l.to_string()));
    let run = run(2, &asked);
    let logged = Run {
        t: run.t.with_record_log(RecordLog::new(|_| [0; 32], line)),
        ..run
    };
    assert_eq!(ends_well(logged, &asked), 2);
    let lines = lines.lock().expect("no panic");
    let of = |kinds: &[&str]| -> Vec<Vec<&str>> {
        let words = lines.iter().map(|l| l.split(' ').collect::<Vec<_>>());
        words.filter(|w| kinds.contains(&w[0])).collect()
    };
    assert_eq!(of(&["WIN"]).len(), 0, "{lines:?}");
    let all = of(&["REC", "BACK"]);
    for two in all.chunks(2) {
        let [sent, ended] = two else {
            panic!("a batch without an end: {lines:?}");
        };
        assert_eq!(
            (sent[0], ended[0], sent[1]),
            ("REC", "BACK", ended[1]),
            "{lines:?}"
        );
    }
    let values = all.iter().filter(|w| w[0] == "REC" && w.len() == 3);
    assert_eq!(values.count(), 2, "{lines:?}");
}

/// **Draft tokens from a request's own text go beside auxiliary inputs**: each request gets its own
/// tokens and no batch is refused, though no plan that takes draft tokens may read a value. So a
/// batch that reads a value has no draft tokens, whichever requests are in it, and the other
/// batches have some.
#[test]
fn draft_tokens_from_the_text_go_in_no_batch_that_reads_a_value() {
    use crate::TextDraftsPerStep::{ByWorth, Fixed};
    const PRIOR: coral_server_scheduling_policy::AcceptancePrior =
        coral_server_scheduling_policy::AcceptancePrior {
            drafter: &[],
            rates: [[0.7; 5]; 9],
            submitted: 50.0,
        };
    let takes = |p: Option<PlanLimits>| {
        p.map(|p| PlanLimits {
            max_proposed_tokens: 3,
            ..p
        })
    };
    let asked = [
        ask(9, 50),
        bring(11, 30, &[(3, 7)]),
        ask(33, 28),
        bring(20, 24, &[(2, 7), (9, 8)]),
        bring(24, 20, &[(1, 1), (8, 2), (16, 3)]),
        ask(5, 30),
    ];
    for how in [Fixed(3, 1), ByWorth(3, &PRIOR)] {
        let plans = plans().into_iter().map(takes).collect();
        let mut run = Run::with(
            plans,
            Knobs {
                chunk: 16,
                steps_per_batch: 4,
                ..knobs(60)
            },
            &asked,
        );
        {
            let mut w = run.s.lock();
            w.values = Some(Units::new(2, TOKENS_PER_VALUE, 4, &[5, 6]));
            (w.limit, w.past, w.drafts, w.max_draft_tokens) =
                (Some(64), 3, true, vec![0, 3, 3, 3, 0, 0, 0]);
        }
        let now = std::cell::Cell::new(0);
        let clock = move || {
            now.set(now.get() + 1);
            std::time::Duration::from_millis(now.get())
        };
        let t = run
            .t
            .with_values(of_values(2))
            .expect("a batch takes a value");
        run.t = t
            .drafting_from_text(how, false, clock)
            .expect("a rule that verifies draft tokens");
        let s = run.s.clone();
        assert!(
            ends_well(run, &asked) >= 5,
            "{how:?}: each value is computed"
        );
        let (judged, stood) = s.lock().draft_counts;
        assert!(
            stood > 30 && judged >= stood,
            "{how:?}: {stood} of {judged}"
        );
    }
}

/// No piece of a prompt ends inside a value, wherever the value begins: at the prompt's first
/// token, or just where a piece would end.
#[test]
fn no_piece_cuts_a_value() {
    for first in 0..24 {
        let at: &'static [(u32, u32)] = vec![(first, 1), (first + TOKENS_PER_VALUE + 1, 2)].leak();
        let asked = [bring(first + 2 * TOKENS_PER_VALUE + 3, 2, at), ask(5, 6)];
        assert_eq!(
            ends_well(run(2, &asked), &asked),
            2,
            "a value at token {first}"
        );
    }
}

/// For each of the next batches: whether it computed a value, and how many tokens of the prompt
/// with values are in. With several such prompts it is the one that is furthest in.
fn goes(run: &mut Run) -> Vec<(bool, u32)> {
    goes_for(run, 12)
}

/// The same for so many iterations of the scheduler.
fn goes_for(run: &mut Run, iterations: u32) -> Vec<(bool, u32)> {
    let mut went = vec![];
    for _ in 0..iterations {
        let (batches, values) = (run.batches(), run.t.went().aux_input_batches);
        run.schedule();
        if run.batches() > batches {
            let at = run
                .t
                .ones
                .iter()
                .flatten()
                .filter(|o| !o.groups.is_empty())
                .map(|o| o.pos)
                .max()
                .unwrap_or(0);
            went.push((run.t.went().aux_input_batches > values, at));
        }
    }
    went
}

/// **The tokens of a computed value go in before the next value is computed, if the two pieces need
/// fewer steps together than one piece for both.** Of a request with two values, the tokens in
/// front of the second value go in between the two batches that compute the values, and the rest
/// goes in after the second. That takes plans of 12 and 12 steps, where all of it at once takes one
/// of 32. A request that has one value twice waits once.
#[test]
fn a_value_that_lies_goes_in_before_the_next_is_computed() {
    let two = [bring(17, 3, &[(1, 1), (9, 2)])];
    let mut alone = run(2, &two);
    let went = goes(&mut alone);
    assert_eq!(
        went[..4],
        [(true, 0), (false, 9), (true, 9), (false, 17)],
        "{went:?}"
    );
    assert_eq!(ends_well(alone, &two), 2);
    // Both values are the same one, and the whole prompt is one piece.
    let same = [bring(16, 3, &[(1, 1), (9, 1)])];
    let mut alone = run(2, &same);
    let went = goes(&mut alone);
    assert_eq!(went[..2], [(true, 0), (false, 16)], "{went:?}");
    assert_eq!(ends_well(alone, &same), 1);
}

/// A run whose plans for values have 12, 20 or 32 steps, with prompt pieces of up to `chunk`
/// tokens.
fn with_20(chunk: u32, asked: &[Asked]) -> Run {
    let mut run = Run::with(plans(), Knobs { chunk, ..knobs(60) }, asked);
    run.s.lock().values = Some(Units::new(3, TOKENS_PER_VALUE, 4, &[5, 6, 7]));
    let mut of = of_values(3);
    of.reader_plan_sizes.push(Some(PlanLimits {
        max_requests: 4,
        max_steps: 20,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    }));
    run.t = run.t.with_values(of).expect("a batch takes a value");
    run
}

/// **If one step holds both values and is smaller than two steps, the piece waits for both**, and
/// they are computed one right after the other: one plan of 20 steps instead of two of 12. The one
/// token in front of them gets no step of its own in between, whether or not another request
/// decodes.
#[test]
fn a_piece_waits_for_both_values_where_one_step_is_the_smaller() {
    let two = bring(16, 3, &[(1, 1), (9, 2)]);
    for asked in [vec![two], vec![ask(4, 40), two]] {
        let mut run = with_20(16, &asked);
        let went = goes(&mut run);
        let first = went.iter().position(|w| w.0).expect("a value is computed");
        assert_eq!(
            went[first..first + 3],
            [(true, 0), (true, 0), (false, 16)],
            "{went:?}"
        );
        assert_eq!(ends_well(run, &asked), 2);
    }
}

/// **All values that a piece waits for are computed in a row, also while another request decodes**:
/// those of a request with three values, whose prompt goes in whole behind them.
#[test]
fn the_values_of_one_piece_are_computed_in_a_row() {
    let three = bring(23, 3, &[(1, 1), (8, 2), (15, 3)]);
    let asked = [ask(4, 40), three];
    let mut run = with_20(32, &asked);
    let went = goes(&mut run);
    let first = went.iter().position(|w| w.0).expect("a value is computed");
    assert_eq!(
        went[first..first + 4],
        [(true, 0), (true, 0), (true, 0), (false, 23)],
        "{went:?}"
    );
    assert_eq!(ends_well(run, &asked), 3);
    let alone = [three];
    let mut run = with_20(32, &alone);
    let went = goes(&mut run);
    assert_eq!(
        went[..4],
        [(true, 0), (true, 0), (true, 0), (false, 23)],
        "{went:?}"
    );
    assert_eq!(ends_well(run, &alone), 3);
}

/// By arrival, and once many requests wait for their values, those of several go into one batch,
/// which has at most 16 tokens beside a request that decodes.
struct Together(InputsTogether);

impl SchedulingPolicy for Together {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn most_beside_answers(&self, _: usize) -> Option<u32> {
        Some(16)
    }
    fn inputs_together(&self) -> Option<InputsTogether> {
        Some(self.0)
    }
}

/// Seven tokens with this value among them.
fn with_value(n: usize) -> Asked {
    const VALUES: [[(u32, u32); 1]; 8] = [
        [(1, 0)],
        [(1, 1)],
        [(1, 2)],
        [(1, 3)],
        [(1, 4)],
        [(1, 5)],
        [(1, 6)],
        [(1, 7)],
    ];
    bring(7, 3, &VALUES[n])
}

/// These requests before a scheduler with eight request slots, by [`Together`] if `together`.
fn eight_slots(together: Option<InputsTogether>, asked: &[Asked]) -> Run {
    let wide = |p: Option<PlanLimits>| {
        p.map(|p| PlanLimits {
            max_requests: 8,
            ..p
        })
    };
    let all: Vec<_> = plans().into_iter().map(wide).collect();
    let k = Knobs {
        chunk: 16,
        ..knobs(60)
    };
    let mut run = Run::with(all.clone(), k, asked);
    run.s.lock().values = Some(Units::new(6, TOKENS_PER_VALUE, 4, &[5, 6]));
    let mut of = of_values(6);
    of.reader_plan_sizes = of.reader_plan_sizes.into_iter().map(wide).collect();
    let slots = BatchScheduler::new(all, k, 8).expect("the plans take input");
    run.t = slots.with_values(of).expect("a batch takes a value");
    if let Some(together) = together {
        run.t = run.t.with_policy(Box::new(Together(together)));
    }
    run
}

/// How many batches in a row computed a value, for each such row of what [`goes`] saw.
fn in_rows(went: &[(bool, u32)]) -> Vec<usize> {
    went.split(|(value, _)| !value)
        .map(<[_]>::len)
        .filter(|n| *n > 0)
        .collect()
}

/// **Once many requests wait, the values of several are computed in a row, until none of them is
/// left**: five requests with a value each beside one that decodes. Where five that wait begin it
/// they go by twos, though three and then one are left behind the first two. Where six begin it,
/// more than wait, and without the rule, each value has a batch of tokens behind it. Three in a row
/// are more than one batch holds beside the one that decodes: the rest goes with the next, none is
/// refused.
#[test]
fn a_burst_of_requests_has_its_values_computed_several_at_a_time() {
    let mut asked = vec![ask(4, 60)];
    asked.extend((1..=5).map(with_value));
    let begun = |waiting, in_a_row| Some(InputsTogether { waiting, in_a_row });
    let cases: [(_, &[usize]); 4] = [
        (begun(5, 2), &[2, 2, 1]),
        (begun(5, 3), &[3, 2]),
        (begun(6, 2), &[1; 5]),
        (None, &[1; 5]),
    ];
    for (together, rows) in cases {
        let mut run = eight_slots(together, &asked);
        let went = goes_for(&mut run, 40);
        assert_eq!(in_rows(&went), rows, "{together:?}: {went:?}");
        assert_eq!(ends_well(run, &asked), 5);
    }
}

/// **A burst is over once nobody waits, also where its last requests end by another way**: behind
/// the first two of five the clients of the other three leave, before the batch that reads the two
/// or behind it. The next batch takes tokens, and two requests that come later are no burst: each
/// value has its batch of tokens.
#[test]
fn a_burst_whose_clients_leave_is_over() {
    let mut asked = vec![ask(4, 60)];
    asked.extend((1..=5).map(with_value));
    let together = InputsTogether {
        waiting: 5,
        in_a_row: 2,
    };
    for behind_the_reader in [false, true] {
        let mut run = eight_slots(Some(together), &asked);
        let mut went: Vec<(bool, u32)> = vec![];
        while run.t.went().aux_input_batches < 2
            || behind_the_reader && went.last().is_some_and(|w| w.0)
        {
            went.extend(goes_for(&mut run, 1));
        }
        assert_eq!(in_rows(&went), [2], "{went:?}");
        (3..=5).for_each(|i| run.s.leave(nth(i)));
        went.extend(goes_for(&mut run, 6));
        assert_eq!(in_rows(&went), [2], "{went:?}");
        assert!(!went.last().expect("batches").0, "{went:?}");
        for n in [6, 7] {
            drop(run.s.put(with_value(n)));
        }
        went.extend(goes_for(&mut run, 20));
        assert_eq!(in_rows(&went), [2, 1, 1], "{went:?}");
        run.finish();
        assert_eq!((run.unserved(), run.refusals()), (0, 0));
    }
}

/// **Who comes later is none of a burst**: behind the first two of five come two more, though the
/// other three still wait and there would be room in a row for one of them. The last of the five
/// has its batch for itself, and so has each of the two, who are too few to begin a burst.
#[test]
fn a_later_request_does_not_join_a_burst() {
    let mut asked = vec![ask(4, 60)];
    asked.extend((1..=5).map(with_value));
    let together = InputsTogether {
        waiting: 5,
        in_a_row: 2,
    };
    let mut run = eight_slots(Some(together), &asked);
    let mut went: Vec<(bool, u32)> = vec![];
    while run.t.went().aux_input_batches < 2 {
        went.extend(goes_for(&mut run, 1));
    }
    let later = [6, 7].map(with_value);
    for a in later {
        drop(run.s.put(a));
    }
    asked.extend(later);
    went.extend(goes_for(&mut run, 40));
    assert_eq!(in_rows(&went), [2, 2, 1, 1, 1], "{went:?}");
    assert_eq!(ends_well(run, &asked), 7);
}

/// By arrival, and with somebody decoding a batch holds at most 16 tokens.
struct AtMost16;

impl SchedulingPolicy for AtMost16 {
    fn describe(&self) -> Vec<String> {
        vec![]
    }
    fn most_beside_answers(&self, _: usize) -> Option<u32> {
        Some(16)
    }
}

/// **A decoding request waits for the values of one piece at the most**, however many its neighbour
/// has. The three units hold three of eight values; where the policy lets a batch beside answers
/// hold 16 tokens, it takes in two.
#[test]
fn beside_many_values_a_decoding_request_waits_for_one_piece() {
    let eight: &'static [(u32, u32)] = (0..8).map(|i| (1 + 7 * i, i)).collect::<Vec<_>>().leak();
    for (few, in_a_row) in [(false, 3), (true, 2)] {
        let asked = [ask(4, 60), bring(58, 3, eight)];
        let mut run = with_20(32, &asked);
        if few {
            run.t = run.t.with_policy(Box::new(AtMost16));
        }
        let (mut run_length, mut most) = (0, 0);
        for _ in 0..200 {
            let before = (run.batches(), run.t.went().aux_input_batches);
            // The first piece may be chosen before anybody decodes.
            let decodes = run.t.ones[0].as_ref().is_some_and(|o| o.pos >= o.prompt);
            run.schedule();
            assert!(run.batches() - before.0 <= 1, "one batch an iteration");
            if run.batches() > before.0 {
                run_length = if decodes && run.t.went().aux_input_batches > before.1 {
                    run_length + 1
                } else {
                    0
                };
            }
            most = most.max(run_length);
            if run.t.went().aux_input_batches == 8 {
                break;
            }
        }
        assert_eq!(
            (most, run.t.went().aux_input_batches),
            (in_a_row, 8),
            "{few}"
        );
        assert_eq!(ends_well(run, &asked), 8);
    }
}

/// **Decoding requests are left out of a batch only where it pays** ([`pays`]), with the plan sizes
/// of a server with pictures: none if the batch fits, and none if those left out lose more than all
/// decoding requests gain.
#[test]
fn some_are_left_out_only_where_it_pays() {
    let of = |tokens, decoding| pays(tokens, 512, 320, decoding);
    assert_eq!(
        [of(320, 31), of(321, 31), of(338, 31), of(339, 31)],
        [None, Some(1), Some(18), None]
    );
    assert_eq!([of(321, 2), of(321, 1), of(321, 0)], [Some(1), None, None]);
    // With 31 decoding requests, the 64 steps that the plan of 512 saves are worth leaving out
    // three of them, but not four.
    assert_eq!(
        [515, 516].map(|tokens| pays(tokens, 576, 512, 31)),
        [Some(3), None]
    );
    assert_eq!(pays(100, 320, 320, 31), None, "no smaller step");
}

/// **As many decoding requests are left out as it takes for the batch with a value to go by the
/// plan of 12 steps and not the one of 32**, and they get their tokens with the next batch. With
/// the last 9 tokens of a prompt beside the three all fit, with 10 one is left out, and with 11
/// two.
#[test]
fn a_few_who_write_are_left_out_for_a_smaller_step() {
    for (tokens, left) in [(9, 0), (10, 1), (11, 2)] {
        let asked = [
            ask(4, 40),
            ask(4, 40),
            ask(4, 40),
            bring(16 + tokens, 3, &[(18, 1)]),
        ];
        let mut run = run(2, &asked);
        let places = |run: &Run| {
            run.t
                .ones
                .iter()
                .map(|o| o.as_ref().map_or(0, |o| o.pos))
                .collect::<Vec<_>>()
        };
        let (mut seen, mut last) = (vec![], places(&run));
        // The first batch takes in the 16 tokens in front of the value and the prompts of the
        // other three, which decode from then on.
        for _ in 0..12 {
            let before = (run.batches(), run.t.went().aux_input_batches);
            run.schedule();
            let now = places(&run);
            if run.batches() > before.0 && run.t.went().aux_input_batches == before.1 {
                let writes =
                    (0..now.len()).filter(|i| last.get(*i).is_some_and(|n| *n >= 4) && *i < 3);
                let still = writes.filter(|i| now[*i] == last[*i]).collect::<Vec<_>>();
                seen.push((
                    now.get(3).copied().unwrap_or(0) >= 16 + tokens
                        && last.get(3).copied().unwrap_or(0) < 16 + tokens,
                    still,
                ));
            }
            last = now;
        }
        let at = seen
            .iter()
            .position(|(goes_in, _)| *goes_in)
            .expect("the prompt goes in");
        assert_eq!(seen[at].1.len(), left, "{tokens} tokens: {seen:?}");
        assert!(seen[at + 1].1.is_empty(), "nobody waits twice: {seen:?}");
        assert_eq!(ends_well(run, &asked), 1);
    }
}

/// **A batch that reads no value takes in no token of one, though it has room for it.** Here the
/// plan for values has fewer steps than the widest plan of tokens. Behind a long prompt the value's
/// tokens do not fit into it, but would fit into the plan of tokens, which cannot read a unit. The
/// request goes on with the tokens in front of the value, and the value waits.
#[test]
fn a_value_waits_for_a_batch_that_may_read_it() {
    let small = PlanLimits {
        max_requests: 4,
        max_steps: 12,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    };
    for tokens in [12, 16, 24, 40] {
        let asked = [ask(tokens, 3), bring(11, 4, &[(3, 7)])];
        let mut run = Run::with(
            plans(),
            Knobs {
                chunk: 16,
                ..knobs(60)
            },
            &asked,
        );
        run.s.lock().values = Some(Units::new(2, TOKENS_PER_VALUE, 4, &[5]));
        let reader_plan_sizes = vec![None, None, None, None, None, Some(small)];
        run.t = run
            .t
            .with_values(AuxInputPlans {
                reader_plan_sizes,
                ..of_values(2)
            })
            .expect("a batch takes a value");
        assert_eq!(ends_well(run, &asked), 1, "behind {tokens} tokens");
    }
}

/// **A batch that reads no value goes by the plan with the fewest steps that holds it, a plan for
/// values included.** For prompts the plans of tokens have 4 or 32 steps here, and those for values
/// 12 or 32. A prompt of 5 to 12 tokens goes by the 12, a longer one by the 32 of the plans of
/// tokens, and a decode step by a plan of tokens of its own size. A server without values has the
/// plans of tokens alone.
#[test]
fn a_prompt_without_a_value_takes_the_step_with_fewer_empty_steps() {
    for (tokens, by) in [(5, Some(5)), (12, Some(12)), (13, None), (16, None)] {
        let asked = [ask(tokens, 6)];
        let mut run = run(2, &asked);
        run.finish();
        assert_eq!(run.s.read(nth(0)), whole(6), "{tokens} tokens");
        let lone = run.s.lock().values.as_ref().expect("units").lone.clone();
        assert_eq!(
            lone,
            by.map(|n| (5, n)).into_iter().collect::<Vec<_>>(),
            "{tokens} tokens"
        );
    }
    // Two prompts in one batch count together, and each runs what the plans of tokens gave it.
    let two = [ask(5, 2), ask(6, 2)];
    let mut run = run(2, &two);
    run.finish();
    assert_eq!(
        (run.s.read(nth(0)), run.s.read(nth(1)), run.refusals()),
        (whole(2), whole(2), 0)
    );
    assert_eq!(run.s.lock().values.as_ref().expect("units").lone, [(5, 11)]);
}

/// **A plan that cannot hold the batch is not taken for its few steps**: one for fewer requests,
/// one that takes no silent step, one that takes no prompt, and one with a step too few. The two
/// prompts then go by the plan of tokens.
#[test]
fn a_smaller_plan_that_does_not_hold_the_batch_is_not_taken() {
    let least = PlanLimits {
        max_requests: 4,
        max_steps: 12,
        takes_silent_steps: true,
        max_proposed_tokens: 0,
        takes_prompts: true,
        takes_answers: true,
    };
    let two = [ask(5, 2), ask(6, 2)];
    let gone = |small: PlanLimits| {
        let mut run = run(2, &two);
        let mut of = of_values(2);
        of.reader_plan_sizes[5] = Some(small);
        run.t = run.t.with_values(of).expect("the other one takes a value");
        run.finish();
        assert_eq!(
            (run.s.read(nth(0)), run.s.read(nth(1)), run.refusals()),
            (whole(2), whole(2), 0),
            "{small:?}"
        );
        let lone = run.s.lock().values.as_ref().expect("units").lone.clone();
        lone
    };
    assert_eq!(gone(least), [(5, 11)]);
    for small in [
        PlanLimits {
            max_requests: 1,
            ..least
        },
        PlanLimits {
            takes_silent_steps: false,
            ..least
        },
        PlanLimits {
            takes_prompts: false,
            takes_answers: true,
            ..least
        },
        PlanLimits {
            max_steps: 10,
            ..least
        },
    ] {
        assert_eq!(gone(small), [], "{small:?}");
    }
}

/// **More values than units**: one request with three, and two with two each, over two units and
/// over one.
#[test]
fn more_values_than_units_all_get_theirs() {
    let three = [bring(24, 3, &[(1, 1), (8, 2), (16, 3)])];
    let two = [
        bring(17, 3, &[(1, 1), (8, 2)]),
        bring(17, 3, &[(1, 3), (8, 4)]),
    ];
    assert_eq!(ends_well(run(2, &three), &three), 3);
    assert_eq!(ends_well(run(2, &two), &two), 4);
    ends_well(run(1, &three), &three);
    ends_well(run(1, &two), &two);
}

/// **A value that was computed is read before its unit is given on**, over one unit: the oldest
/// request's value lies so far on in its prompt that no batch reaches it at first, and its text
/// fills a batch, so a younger one's value is computed and does not go in. When the oldest one
/// reaches its own, that value is still unread. Each is computed once, wherever the oldest one's
/// lies and however many are behind it.
#[test]
fn an_older_request_takes_no_unread_value_from_its_place() {
    let mut twice = vec![];
    for far in 8..40 {
        for others in 1..4 {
            let late: &'static [(u32, u32)] = vec![(far, 90)].leak();
            let mut asked = vec![bring(far + TOKENS_PER_VALUE + 2, 4, late)];
            asked.extend((0..others).map(with_value));
            let mut run = run(1, &asked);
            let mut of = of_values(1);
            // No batch that reads a value has more steps than one piece.
            let widest = of.reader_plan_sizes[6].as_mut().expect("a plan");
            widest.max_steps = 16;
            let k = Knobs {
                chunk: 16,
                ..knobs(60)
            };
            let slots = BatchScheduler::new(plans(), k, 4).expect("the plans take input");
            run.t = slots.with_values(of).expect("a batch takes a value");
            run.finish();
            for (i, a) in asked.iter().enumerate() {
                assert_eq!(run.s.read(nth(i as u64)), whole(a.outputs), "request {i}");
            }
            assert_eq!((run.unserved(), run.refusals()), (0, 0));
            let made = run.s.lock().values.as_ref().expect("units").made;
            if made != 1 + others as u32 {
                twice.push((far, others, made));
            }
        }
    }
    assert!(
        twice.is_empty(),
        "of 96, {} compute a value twice (the oldest one's place, others, computed): {twice:?}",
        twice.len()
    );
}

/// **A request without auxiliary inputs is held back by no other**: beside three requests with a
/// value each, over one unit, its tokens come in as many batches as it needs, not counting those
/// that compute a value.
#[test]
fn who_has_no_aux_input_is_held_back_by_nobody() {
    let mut asked = vec![ask(4, 12)];
    asked.extend((0..3).map(|i| bring(11, 2, vec![(3, i)].leak())));
    let mut run = run(1, &asked);
    let mut tokens = 0;
    for _ in 0..200 {
        run.schedule();
        tokens = run.s.lock().delivered(nth(0));
        if tokens == 12 {
            break;
        }
    }
    assert_eq!(tokens, 12);
    // Each batch of tokens gives it one token, except for two at the most.
    let of_tokens = run.batches() - run.t.went().aux_input_batches;
    assert!(
        of_tokens <= 14,
        "{of_tokens} batches of tokens for its twelve"
    );
    ends_well(run, &asked);
}

/// **A decoding request waits for one value at a time**: three requests with two values each come
/// together, with a unit for each value, and between any two batches that compute a value goes one
/// with a token of the request that has none.
#[test]
fn who_answers_waits_for_one_value_at_a_time() {
    let mut asked = vec![ask(4, 40)];
    asked.extend((0..3).map(|i| bring(18, 2, vec![(1, 2 * i), (9, 2 * i + 1)].leak())));
    let mut run = run(6, &asked);
    let (mut run_length, mut most) = (0, 0);
    for _ in 0..400 {
        let before = (run.batches(), run.t.went().aux_input_batches);
        run.schedule();
        let values = run.t.went().aux_input_batches - before.1;
        assert!(run.batches() - before.0 <= 1, "one batch an iteration");
        if run.batches() > before.0 {
            run_length = if values > 0 { run_length + 1 } else { 0 };
        }
        most = most.max(run_length);
        if run.s.lock().delivered(nth(0)) == 40 {
            break;
        }
    }
    assert_eq!((most, run.t.went().aux_input_batches), (1, 6));
    ends_well(run, &asked);
}

/// Random requests in a pool that is short of pages, where in some rounds one client leaves: all
/// others come to their end, and no page or token is left.
#[test]
fn in_a_short_pool_with_leavers_nobody_waits_for_a_value_for_ever() {
    let mut x = 0x2545_F491_4F6C_DD1D_u64;
    let mut any = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let mut left = 0;
    for round in 0..2_000 {
        let asked: Vec<Asked> = (0..2 + any(8))
            .map(|_| {
                let (mut at, mut values) = (0, vec![]);
                for _ in 0..any(3) {
                    let first = at + any(6) as u32;
                    values.push((first, any(6) as u32));
                    at = first + TOKENS_PER_VALUE + 1;
                }
                bring(at + 1 + any(9) as u32, 1 + any(12) as u32, values.leak())
            })
            .collect();
        let units = 1 + any(3) as usize;
        let k = Knobs {
            chunk: 16,
            ..knobs([14, 17, 24][any(3) as usize])
        };
        let mut run = Run::with(plans(), k, &asked);
        run.s.lock().values = Some(Units::new(units, TOKENS_PER_VALUE, 4, &[5, 6]));
        run.t = run
            .t
            .with_values(of_values(units as u32))
            .expect("a batch takes a value");
        let goes = (any(3) == 0).then(|| (any(asked.len() as u64), any(12)));
        for iteration in 0.. {
            assert!(
                iteration < 3_000,
                "round {round}: it comes to no end: {asked:?}, {units} units, {goes:?}"
            );
            match goes {
                Some((who, at)) if at == iteration => {
                    _ = run
                        .schedule_with(|s| s.leave(nth(who)))
                        .expect("the session goes on");
                }
                _ => run.schedule(),
            }
            if run.s.idle() && run.s.lock().is_drained() {
                break;
            }
        }
        for (i, a) in asked.iter().enumerate() {
            let (tokens, end) = run.s.read(nth(i as u64));
            if end == Some(EndWire::Cancelled) {
                left += 1;
                assert_eq!(goes.map(|g| g.0), Some(i as u64), "round {round}");
            } else {
                assert_eq!(
                    (tokens, end),
                    whole(a.outputs),
                    "round {round}, request {i} of {asked:?}"
                );
            }
        }
    }
    assert!(left > 100, "{left} left");
}

/// Random requests over one to three units all come to their end.
#[test]
fn any_requests_with_values_come_to_their_end() {
    let mut x = 0x9E37_79B9_7F4A_7C15_u64;
    let mut any = |n: u64| {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        x % n
    };
    let mut read = 0;
    for round in 0..2_000 {
        let asked: Vec<Asked> = (0..1 + any(9))
            .map(|_| {
                let (mut at, mut values) = (0, vec![]);
                for _ in 0..any(5) {
                    // The prompt with its values and the answer stay within the 64 places of a
                    // request.
                    let first = at + any(6) as u32;
                    values.push((first, any(6) as u32));
                    at = first + TOKENS_PER_VALUE + 1;
                }
                read += values.len();
                bring(at + 1 + any(9) as u32, 1 + any(6) as u32, values.leak())
            })
            .collect();
        let _made = ends_well(run(1 + any(3) as u32, &asked), &asked);
        assert!(round < 2_000);
    }
    assert!(read > 5_000, "{read} values");
}

/// A value that the session refuses to compute ends the request that has it, and no other.
#[test]
fn a_value_that_is_refused_ends_its_own_request() {
    let asked = [bring(11, 4, &[(3, 7)]), bring(11, 4, &[(3, 8)]), ask(5, 3)];
    let mut run = run(2, &asked);
    run.s.lock().values.as_mut().expect("units").bad = Some(7);
    run.finish();
    assert_eq!(run.s.read(nth(0)), (vec![], Some(EndWire::Unserved)));
    assert_eq!(
        (run.s.read(nth(1)), run.s.read(nth(2)), run.unserved()),
        (whole(4), whole(3), 1)
    );
}

/// A value that was gone from its unit when the batch went is computed again, and no request is
/// ended.
#[test]
fn a_value_that_left_is_asked_for_again() {
    let asked = [bring(11, 4, &[(3, 7)]), ask(5, 3)];
    let mut run = run(2, &asked);
    run.s.lock().values.as_mut().expect("units").gone = 1;
    run.finish();
    assert_eq!(
        (run.s.read(nth(0)), run.s.read(nth(1)), run.unserved()),
        (whole(4), whole(3), 0)
    );
    assert_eq!(run.s.lock().whys, [CallRefusalWire::NotStored]);
    assert_eq!(run.s.lock().values.as_ref().expect("units").made, 2);
}

/// Plans 7 and 8 are the greedy twins of plans 5 and 6, and the requests `greedy`, by their places,
/// are noted as greedy.
fn run_with_twins(asked: &[Asked], greedy: &[u64]) -> Run {
    let mut run = run(2, asked);
    run.s.lock().values = Some(Units::new(2, TOKENS_PER_VALUE, 4, &[5, 6, 7, 8]));
    let requests = RequestNotes::default();
    for i in greedy {
        requests.asks(100 + i);
        requests.admitted(100 + i, nth(*i));
    }
    let plans = vec![(5, 7), (6, 8)];
    run.t = run
        .t
        .with_greedy_twins(GreedyTwins { plans, requests })
        .expect("the plans that read a value have twins");
    run
}

/// How many batches went by a twin.
fn by_twins(run: &Run) -> u64 {
    let counts = Scheduler::<Fake>::counts(&run.t).expect("it counts");
    counts.by_greedy_plans.load(Ordering::Relaxed)
}

/// **A batch that reads a value goes by the greedy twin of its plan** if every request that it
/// gives a token to is greedy, and by the plan itself if one of them draws.
#[test]
fn a_batch_that_reads_a_value_takes_the_greedy_twin() {
    let asked = [bring(11, 4, &[(3, 7)]), bring(9, 3, &[(1, 8)])];
    for (greedy, twins) in [(&[0, 1][..], true), (&[], false)] {
        let mut run = run_with_twins(&asked, greedy);
        run.finish();
        assert_eq!(
            (run.s.read(nth(0)), run.s.read(nth(1))),
            (whole(4), whole(3))
        );
        assert_eq!((run.unserved(), run.refusals()), (0, 0));
        assert_eq!(by_twins(&run) > 0, twins, "greedy: {greedy:?}");
    }
}

/// A value that left its unit is missing to the twin as to the plan: the batch goes by the twin
/// again as soon as the value is there, so the refusal costs no request its note.
#[test]
fn a_value_that_left_costs_no_request_its_greedy_note() {
    let asked = [bring(11, 4, &[(3, 7)])];
    let batches = |gone| {
        let mut run = run_with_twins(&asked, &[0]);
        run.s.lock().values.as_mut().expect("units").gone = gone;
        run.finish();
        assert_eq!((run.s.read(nth(0)), run.unserved()), (whole(4), 0));
        assert_eq!(run.refusals(), gone);
        by_twins(&run)
    };
    assert!(batches(0) > 0);
    assert_eq!(batches(1), batches(0));
}

/// **A client that leaves while its value is computed affects no other request.** The value stays
/// in its unit, and the next request with the same one has it at once. If the client leaves before
/// the batch of its value went, none is computed.
#[test]
fn who_leaves_while_its_value_is_computed_takes_nobody_along() {
    let asked = [bring(11, 4, &[(3, 7)]), ask(5, 3)];
    let made = |run: &Run| run.s.lock().values.as_ref().expect("units").made;
    let mut late = run(2, &asked);
    late.schedule();
    assert!(
        late.s
            .lock()
            .values
            .as_ref()
            .expect("units")
            .way
            .contains(&true),
        "its value is on its way"
    );
    late.s.leave(nth(0));
    late.finish();
    assert_eq!(
        (late.s.read(nth(0)), late.s.read(nth(1))),
        ((vec![], Some(EndWire::Cancelled)), whole(3))
    );
    drop(late.s.put(asked[0]));
    late.finish();
    let again = late.s.lock().last_name();
    assert_eq!(
        (
            late.s.read(again),
            made(&late),
            late.unserved(),
            late.refusals()
        ),
        (whole(4), 1, 0, 0)
    );
    let mut early = run(2, &asked);
    let _next = early
        .schedule_with(|s| s.leave(nth(0)))
        .expect("the session goes on");
    early.finish();
    assert_eq!((early.s.read(nth(1)), made(&early)), (whole(3), 0));
}

/// **A fault in a batch that computes a value stops the session, as every fault does**: no batch
/// goes after it, so none reads what it left, and every request ends with a fault.
#[test]
fn a_fault_as_a_value_is_computed_stops_the_session() {
    let mut run = run(2, &[bring(11, 4, &[(3, 7)]), ask(5, 3)]);
    run.s.lock().values.as_mut().expect("units").faults = true;
    let why = (0..20)
        .find_map(|_| run.schedule_with(|_| ()).err())
        .expect("a fault");
    assert!(why.starts_with("a wait for a value"), "{why}");
    assert_eq!(run.batches(), 1);
    let _woken = run.s.shutdown(ServerEndReason::Stopped);
    assert_eq!(
        [run.s.read(nth(0)), run.s.read(nth(1))],
        [0, 1].map(|_| (vec![], Some(EndWire::Fault)))
    );
}

/// **The auxiliary input of an ended request is released, though its value is in a unit and none
/// has to be computed**: after many requests with the same value, the session keeps the input of
/// the last one alone. The same holds after two at once, one of whose clients leaves, and after a
/// request that no slot can take.
#[test]
fn aux_inputs_of_ended_requests_are_released_while_their_value_lies() {
    let one = bring(11, 4, &[(3, 7)]);
    let kept = |run: &Run| run.s.lock().values.as_ref().expect("units").kept.clone();
    let mut run = run(2, &[one]);
    run.finish();
    let last_alone = |run: &mut Run, when: &str| {
        drop(run.s.put(one));
        run.finish();
        let last = run.s.lock().last_name();
        assert_eq!(run.s.read(last), whole(4), "{when}");
        assert_eq!(kept(run), [last], "{when}");
    };
    for i in 0..20 {
        last_alone(&mut run, &format!("question {i}"));
    }
    drop((run.s.put(one), run.s.put(one)));
    run.schedule();
    let last = run.s.lock().last_name();
    assert_eq!(kept(&run), [last - 2, last], "both are live");
    run.s.leave(last);
    run.finish();
    last_alone(&mut run, "behind one whose client left");
    assert_eq!((run.unserved(), run.refusals()), (0, 0));
    drop(run.s.put(bring(11, 400, &[(3, 7)])));
    run.finish();
    assert_eq!(
        run.unserved(),
        1,
        "it needs more places than a request gets"
    );
    last_alone(&mut run, "behind one that no request slot can take");
    assert_eq!(run.s.lock().values.as_ref().expect("units").made, 1);
}

/// Two requests with the same auxiliary input come at the same time, over one unit: the value is
/// computed once, for both.
#[test]
fn one_value_of_two_requests_at_once_is_computed_once() {
    let asked = [bring(11, 4, &[(3, 7)]), bring(11, 4, &[(3, 7)])];
    assert_eq!(ends_well(run(1, &asked), &asked), 1);
}

/// Batches that compute or read a value are not timed: their plans do not count as plans of tokens.
/// On a server without values every plan does.
#[test]
fn batches_of_values_are_not_timed() {
    let v = super::Values {
        of: Some(of_values(2)),
        ..super::Values::default()
    };
    assert_eq!(
        [0, 1, 3, 4, 5, 6, 7].map(|p| v.of_tokens(p)),
        [true, true, true, false, false, false, true]
    );
    assert!(super::Values::default().of_tokens(4));
}

/// The scripted session refuses each wrong batch by its own name, so the tests above would see it:
/// a value read in a plan of tokens, a value cut at either end, and one that is in no unit.
#[test]
fn the_session_refuses_each_wrong_batch_by_its_name() {
    let mut u = Units::new(2, TOKENS_PER_VALUE, 4, &[5, 6]);
    u.held[1] = Some((7, 1));
    let at: &[(u32, u32)] = &[(3, 7), (12, 8)];
    let says = |plan, from, to| u.refuses(plan, &[(at, from, to), (&[], 0, 1)]);
    assert_eq!(says(5, 0, 9), None);
    // A batch that reads no value may go by either kind of plan.
    assert_eq!(says(5, 0, 3), None);
    assert_eq!(says(3, 0, 9), Some(CallRefusalWire::BadBinding));
    assert_eq!(
        (says(5, 0, 8), says(5, 4, 12)),
        (
            Some(CallRefusalWire::OutOfRange),
            Some(CallRefusalWire::OutOfRange)
        )
    );
    assert_eq!(says(5, 9, 19), Some(CallRefusalWire::NotStored));
    assert_eq!(says(3, 0, 3), None);
}

/// Plans of which none takes all tokens of a value, or a store without a unit, are refused at the
/// start.
#[test]
fn a_start_that_could_serve_no_value_is_refused() {
    let new = |v: AuxInputPlans| {
        Run::with(plans(), knobs(60), &[])
            .t
            .with_values(v)
            .map(|_| ())
    };
    // Each refusal names the number that is wrong: the plan's units, a piece's tokens, or the steps
    // of the widest plan.
    let refused = |v: AuxInputPlans, by: &str| new(v).is_err_and(|e| e.contains(by));
    assert!(new(of_values(1)).is_ok());
    assert!(refused(of_values(0), "there are 0 units"));
    assert!(
        refused(
            AuxInputPlans {
                tokens_per_value: 9,
                ..of_values(1)
            },
            "a value of 9 tokens"
        ),
        "a piece has 8 tokens"
    );
    assert!(refused(
        AuxInputPlans {
            reader_plan_sizes: vec![],
            ..of_values(1)
        },
        "and so many requests 0 steps"
    ));
    // Beside three running requests its six tokens need nine steps, and a plan of four requests.
    let with = |requests, steps| {
        let p = PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        };
        new(AuxInputPlans {
            reader_plan_sizes: vec![Some(p)],
            ..of_values(1)
        })
        .is_ok()
    };
    assert_eq!([with(4, 9), with(4, 8), with(3, 32)], [true, false, false]);
}
