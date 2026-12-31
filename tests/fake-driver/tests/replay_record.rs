//! **A replayed step does what the launched one does** (compiled only with
//! `--cfg coral_fake_driver`): the engine's path (`support/two_gpus/path.rs`) on one and on two
//! fake GPUs, which decides at its open whether a plan's steps replay.
//!
//! The small Llama has each step's plan three times (`small_in_three_forms`): **whole**, whose
//! launches are all packed at the open; **eager**, the same plan that asks for no graph; and **in
//! pieces**, in which one launch of the last GPU reads the record's live rows and so is in no
//! graph. In a step with as many rows as its plan has, the three have the same launches with the
//! same numbers. One path sends the same steps in each, so the memory, the kernels and the streams
//! are the same, and what each stream got is compared call for call with the eager steps.
//!
//! - A step of every plan alone, and many of different plans on the way at once, in an order from a
//!   fixed seed: a whole plan is one replay a GPU, and one in pieces has one more on the last GPU.
//!   Every stream gets the calls of the eager step.
//! - On two GPUs an eager plan and one in pieces have collectives that are not in one graph with
//!   the rest, so their path takes one step at a time (`mixed_steps.rs` has the refusal). There
//!   many replays on the way are compared with the same replays alone, on the plans as they are
//!   built.
//! - The launch between two pieces goes out between their replays, and with the rows of its own
//!   record.
//! - A plan in which the host fills a slot between two launches has a piece on each side of that
//!   call.
//! - An eager step goes out in the order of the plan's own list. The close destroys each graph
//!   once.
//! - A plan whose launch reads the live rows and does not say so is refused before a session opens.
//!
//! A capture that the vendor refuses is in `path.rs`. No kernel runs.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

use coral_fake_driver::all_without_loader_variables;
use coral_ffi_fakes::graph::live_graphs;
use coral_ffi_fakes::recorder::{is_host_allocation, take_calls, Call};
use coral_planner_lm::plan::PlanRole;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::sync::{LazyLock, Mutex, PoisonError};
use two_gpus::path::{Does, Driven};
use two_gpus::pick::{self, check_tokens};
use two_gpus::run::Part;
use two_gpus::{
    small_in_three_forms, small_on, small_with_a_late_fill, small_with_unlisted_twins, Small,
    CLASSES,
};

#[path = "support/two_gpus/mod.rs"]
mod two_gpus;

static ONE: LazyLock<Small> =
    LazyLock::new(|| small_in_three_forms(1).unwrap_or_else(|e| panic!("one GPU: {e}")));
static TWO: LazyLock<Small> =
    LazyLock::new(|| small_in_three_forms(2).unwrap_or_else(|e| panic!("two GPUs: {e}")));
/// Two GPUs' plans without the twins, which stand after all others: a step's whole plan has the
/// same number in both.
static TWO_BUILT: LazyLock<Small> =
    LazyLock::new(|| small_on(2).unwrap_or_else(|e| panic!("two GPUs: {e}")));

/// The fake's records and the sampler are the process's, so the tests take turns.
static TURN: Mutex<()> = Mutex::new(());

/// Runs `body`, the body of the test `name`, on one GPU and on two, alone and without the loader's
/// variables.
fn on_both(name: &str, body: impl Fn(&'static Small)) {
    if all_without_loader_variables(name).unwrap_or_else(|e| panic!("{e}")) {
        let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
        // Making one takes seconds, so both are made at once.
        std::thread::scope(|s| {
            s.spawn(|| LazyLock::force(&TWO));
            LazyLock::force(&ONE);
        });
        body(&ONE);
        body(&TWO);
    }
}

/// How many steps may be on the way in a path of the three forms: `most` on one GPU, one on two,
/// where a step has collectives.
fn in_each_form(small: &Small, most: usize) -> usize {
    if small.gpus().len() == 1 {
        most
    } else {
        1
    }
}

fn open(small: &'static Small, depth: usize) -> Driven<'static> {
    Driven::open(small, depth).unwrap_or_else(|e| panic!("{} GPUs: {e}", small.gpus().len()))
}

/// What a step runs.
#[derive(Clone, Copy, Debug)]
enum Rows {
    /// A token of each of this many requests.
    Decode(u32),
    /// This many tokens of one request.
    Prompt(u32),
}

/// A step, and the three plans it can run in.
#[derive(Clone, Copy, Debug)]
struct Step {
    rows: Rows,
    /// The rows of its plans.
    most: u32,
    /// The plan whose launches are all in a graph, the one that has no graph, and the one with a
    /// launch that is in none.
    plans: [usize; 3],
}

/// Which of its three plans a step runs in.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum In {
    Whole,
    Eager,
    Pieces,
}

impl Step {
    fn plan(&self, which: In) -> usize {
        self.plans[which as usize]
    }

    /// The same step with `rows` rows, in the same plans.
    fn with(self, rows: u32) -> Self {
        let rows = match self.rows {
            Rows::Decode(_) => Rows::Decode(rows),
            Rows::Prompt(_) => Rows::Prompt(rows),
        };
        Step { rows, ..self }
    }

    /// How many rows fewer it has than its plans.
    fn less(&self) -> i64 {
        let (Rows::Decode(n) | Rows::Prompt(n)) = self.rows;
        i64::from(self.most) - i64::from(n)
    }
}

/// The steps' plans, each with the requests and the rows of its class.
fn serving(small: &Small) -> Vec<(usize, u64, u64)> {
    let class = |r: &PlanRole| {
        if let PlanRole::Serving(c) = r {
            Some((c.requests, c.tokens))
        } else {
            None
        }
    };
    let plans = small.plans().plans.iter().enumerate();
    plans
        .filter_map(|(p, out)| class(&out.role).map(|(r, s)| (p, r, s)))
        .collect()
}

/// The step that has these plans.
fn step_of(of: [(usize, u64, u64); 3]) -> Step {
    assert!(
        of.iter().all(|p| (p.1, p.2) == (of[0].1, of[0].2)),
        "the plans {of:?} are not one step's"
    );
    let n = |n: u64| u32::try_from(n).expect("a few");
    let (_, rows, steps) = of[0];
    let rows = if rows == steps {
        Rows::Decode(n(rows))
    } else {
        Rows::Prompt(n(steps))
    };
    Step {
        rows,
        most: n(steps),
        plans: of.map(|p| p.0),
    }
}

/// A step for each class.
fn each_class(small: &Small) -> Vec<Step> {
    let all = serving(small);
    let one = all.len() / 3;
    assert!(one > 0 && all.len() == 3 * one);
    (0..one)
        .map(|i| step_of([all[i], all[i + one], all[i + 2 * one]]))
        .collect()
}

/// A step for each class whose plan can have a late fill (`small_with_a_late_fill`): the classes'
/// own plans are first, each class once.
fn each_with_a_late_fill(small: &Small) -> Vec<Step> {
    let all = serving(small);
    let classes: BTreeSet<(u64, u64)> = all.iter().map(|p| (p.1, p.2)).collect();
    let (own, late) = all.split_at(classes.len());
    let (eager, pieces) = late.split_at(late.len() / 2);
    assert!(!eager.is_empty() && eager.len() == pieces.len());
    let whole = |p: &(usize, u64, u64)| {
        *own.iter()
            .find(|o| (o.1, o.2) == (p.1, p.2))
            .expect("the class's own plan")
    };
    eager
        .iter()
        .zip(pieces)
        .map(|(e, p)| step_of([whole(e), *e, *p]))
        .collect()
}

/// Submits a step. A request has other pages in a step of another size, so most steps have an
/// update of the block table before them.
fn submit(x: &mut Driven<'_>, step: &Step, which: In) {
    let (many, prompt): (Vec<u32>, Vec<u32>) = ((1..=16).collect(), (0..256).collect());
    let pages: Vec<[u32; 1]>;
    let parts: Vec<Part<'_>> = match step.rows {
        Rows::Decode(k) => {
            pages = (0..k).map(|r| [1 + r + k]).collect();
            pages
                .iter()
                .map(|p| Part {
                    pages: p,
                    start: 3,
                    tokens: &[7],
                })
                .collect()
        }
        Rows::Prompt(k) => {
            let tokens = &prompt[..usize::try_from(k).expect("a few")];
            vec![Part {
                pages: &many,
                start: 0,
                tokens,
            }]
        }
    };
    x.step_in(step.plan(which), &parts)
        .unwrap_or_else(|e| panic!("{step:?} in {which:?}: {e:?}"));
}

/// What a stream got.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Got {
    /// Work: the vendor's call, without the address of a staging slot or an outbox, which each step
    /// on the way has of its own.
    Work(Box<Call>),
    /// The event of a ticket.
    Ticket,
    /// A wait for ticket `.1` of stream `.0`.
    Wait(u64, usize),
}

/// What the streams got, in order, each replay as the launches that the driver made of it, and how
/// many replays there were.
fn got(calls: Vec<Call>) -> (Vec<(u64, Got)>, usize) {
    let (mut out, mut replays, mut upload) = (vec![], 0, None);
    // Each event's last ticket, and each stream's tickets so far.
    let (mut events, mut tickets): (BTreeMap<u64, (u64, usize)>, BTreeMap<u64, usize>) =
        Default::default();
    for c in calls {
        match c {
            Call::GraphLaunch(..) => replays += 1,
            Call::Launch { stream, .. } => out.push((stream, Got::Work(c.into()))),
            Call::Matmul(m) => out.push((m.stream, Got::Work(c.into()))),
            Call::Coll(x) => out.push((x.stream, Got::Work(c.into()))),
            // The bytes, then the copy that brought them.
            Call::Upload { .. } => upload = Some(c),
            Call::Copy {
                dst,
                src,
                len,
                kind,
                stream,
            } => {
                let staged = upload.take();
                let src = if staged.is_some() { 0 } else { src };
                let dst = if is_host_allocation(dst) { 0 } else { dst };
                out.extend(staged.map(|u| (stream, Got::Work(u.into()))));
                out.push((
                    stream,
                    Got::Work(
                        Call::Copy {
                            dst,
                            src,
                            len,
                            kind,
                            stream,
                        }
                        .into(),
                    ),
                ));
            }
            Call::EventRecord(event, stream) => {
                let n = tickets.entry(stream).or_default();
                events.insert(event, (stream, *n));
                *n += 1;
                out.push((stream, Got::Ticket));
            }
            Call::StreamWait(stream, event) => {
                let (of, n) = events
                    .get(&event)
                    .copied()
                    .expect("a wait for an event that was recorded");
                out.push((stream, Got::Wait(of, n)));
            }
            _ => {}
        }
    }
    (out, replays)
}

/// The steps of a run.
struct Pass {
    /// What the streams got, in the order of the calls.
    got: Vec<(u64, Got)>,
    replays: usize,
    /// The words of each step.
    tokens: Vec<Vec<i64>>,
    /// The most plans that had steps on the way at once.
    together: usize,
}

/// Sends `steps`, each in the plan that `which` says of its place, at most `most` on the way at
/// once, and reads them all. The sampler's steps start at 0.
fn pass(x: &mut Driven<'_>, steps: &[Step], which: impl Fn(usize) -> In, most: usize) -> Pass {
    fn read(x: &mut Driven<'_>) -> Vec<i64> {
        x.tokens()
            .unwrap_or_else(|e| panic!("{e:?}"))
            .expect("a step is on its way")
    }
    pick::install();
    let _before = take_calls();
    let (mut tokens, mut together, mut in_flight) = (vec![], 0, VecDeque::new());
    for (i, step) in steps.iter().enumerate() {
        if in_flight.len() == most {
            tokens.push(read(x));
            in_flight.pop_front();
        }
        submit(x, step, which(i));
        in_flight.push_back(step.plan(which(i)));
        together = together.max(in_flight.iter().collect::<BTreeSet<_>>().len());
    }
    in_flight.iter().for_each(|_| tokens.push(read(x)));
    let (got, replays) = got(take_calls());
    Pass {
        got,
        replays,
        tokens,
        together,
    }
}

/// What each stream got, in order.
fn by_stream(p: &Pass) -> BTreeMap<u64, Vec<&Got>> {
    let mut out: BTreeMap<u64, Vec<&Got>> = BTreeMap::new();
    p.got
        .iter()
        .for_each(|(s, g)| out.entry(*s).or_default().push(g));
    out
}

/// **`a` and `b` gave every stream the same calls in the same order, and the host the same words.**
fn same(what: &str, a: &Pass, b: &Pass) {
    let (sa, sb) = (by_stream(a), by_stream(b));
    assert_eq!(
        sa.keys().collect::<Vec<_>>(),
        sb.keys().collect::<Vec<_>>(),
        "{what}: the streams"
    );
    for (s, (x, y)) in sa.iter().map(|(s, x)| (s, (x, &sb[s]))) {
        let differs = (0..x.len().max(y.len())).find(|i| x.get(*i) != y.get(*i));
        if let Some(i) = differs {
            panic!(
                "{what}: call {i} of stream {s:#x}\n launched {:?}\n replayed {:?}",
                x.get(i),
                y.get(i)
            );
        }
    }
    for (step, w) in (0..).zip(&a.tokens) {
        assert_eq!(
            check_tokens(step, w),
            Ok(()),
            "{what}: rank 0's tokens of step {step}, row by row"
        );
    }
    assert_eq!(a.tokens, b.tokens, "{what}: the tokens");
}

/// `steps` launched from their eager plans, and then each in the plan that `which` says: the same
/// calls and words. A whole plan is one replay a GPU, and one in pieces has one more.
fn both_ways(
    (x, gpus): (&mut Driven<'_>, usize),
    what: &str,
    steps: &[Step],
    which: impl Fn(usize) -> In,
    most: usize,
) -> Pass {
    // Once before, so that both find the block table as these steps leave it, and send the same
    // updates.
    let _table = pass(x, steps, |_| In::Eager, most);
    let launched = pass(x, steps, |_| In::Eager, most);
    let sent = pass(x, steps, &which, most);
    assert_eq!(
        (launched.replays, sent.replays),
        (0, replays_of(steps.len(), gpus, &which)),
        "{what}: the replays"
    );
    same(what, &launched, &sent);
    sent
}

/// The replays of `steps` steps on `gpus` GPUs, each in the plan that `which` says.
fn replays_of(steps: usize, gpus: usize, which: impl Fn(usize) -> In) -> usize {
    let one = |i| match which(i) {
        In::Whole => gpus,
        In::Eager => 0,
        In::Pieces => gpus + 1,
    };
    (0..steps).map(one).sum()
}

/// `steps` three times over, in an order that `seed` alone decides.
fn shuffled(steps: &[Step], seed: u64) -> Vec<Step> {
    let mut out = steps.repeat(3);
    let mut x = seed;
    for i in (1..out.len()).rev() {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        out.swap(i, usize::try_from(x % (i as u64 + 1)).expect("an index"));
    }
    out
}

/// A step of every class alone, then many of different classes on the way at once: each replay is
/// of its own plan's graphs.
#[test]
fn records_replayed_do_what_they_do_launched() {
    on_both("records_replayed_do_what_they_do_launched", |small| {
        let (gpus, most) = (small.gpus().len(), in_each_form(small, 8));
        let mut x = open(small, most);
        let (steps, mixed) = (each_class(small), shuffled(&each_class(small), 0x1224));
        both_ways((&mut x, gpus), "one at a time", &steps, |_| In::Whole, 1);
        both_ways(
            (&mut x, gpus),
            "in pieces, one at a time",
            &steps,
            |_| In::Pieces,
            1,
        );
        both_ways(
            (&mut x, gpus),
            "in pieces, as many on the way as may be",
            &mixed,
            |_| In::Pieces,
            most,
        );
        let sent = both_ways(
            (&mut x, gpus),
            "as many on the way as may be",
            &mixed,
            |_| In::Whole,
            most,
        );
        x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        let sent = if most == 8 {
            sent
        } else {
            together_as_alone(&TWO_BUILT, &mixed)
        };
        assert!(sent.together >= 5, "{} plans at once", sent.together);
    });
}

/// `steps` replayed on `small` one at a time, and then eight on the way: the same calls and words,
/// one replay a GPU each.
fn together_as_alone(small: &'static Small, steps: &[Step]) -> Pass {
    let mut x = open(small, 8);
    // Once before, for the block table, as `both_ways` does.
    let _table = pass(&mut x, steps, |_| In::Whole, 1);
    let alone = pass(&mut x, steps, |_| In::Whole, 1);
    let sent = pass(&mut x, steps, |_| In::Whole, 8);
    let all = steps.len() * small.gpus().len();
    assert_eq!(
        (alone.replays, sent.replays),
        (all, all),
        "eight on the way: the replays"
    );
    same("eight on the way", &alone, &sent);
    x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
    sent
}

/// The launches among `calls`, each by the GPU of `gpus` that its stream is on: the streams'
/// numbers rise with the GPUs'.
fn launches(calls: Vec<Call>, gpus: &[u64]) -> Vec<(u64, Does)> {
    let does = |(s, g): (u64, Got)| match g {
        Got::Work(c) => match *c {
            Call::Launch { .. } | Call::Matmul(_) => Some((s, Does::Kernel)),
            Call::Coll(_) => Some((s, Does::Collective)),
            _ => None,
        },
        _ => None,
    };
    let all: Vec<(u64, Does)> = got(calls).0.into_iter().filter_map(does).collect();
    let streams: BTreeSet<u64> = all.iter().map(|x| x.0).collect();
    assert_eq!(streams.len(), gpus.len(), "a stream a GPU");
    let gpu: BTreeMap<u64, u64> = streams.into_iter().zip(gpus.iter().copied()).collect();
    all.into_iter().map(|(s, does)| (gpu[&s], does)).collect()
}

/// The graphs that `calls` ended, by GPU, in order.
fn destroyed(calls: &[Call]) -> Vec<(i32, u64)> {
    let of = |c: &Call| {
        if let Call::GraphDestroy { device, exec } = c {
            Some((*device, *exec))
        } else {
            None
        }
    };
    calls.iter().filter_map(of).collect()
}

/// Each graph once.
fn once(ended: &[(i32, u64)]) -> BTreeSet<u64> {
    let graphs: BTreeSet<u64> = ended.iter().map(|x| x.1).collect();
    assert_eq!(
        graphs.len(),
        ended.len(),
        "a graph was destroyed twice: {ended:x?}"
    );
    graphs
}

/// How many launches were before each replay of `calls`.
fn starts(calls: &[Call]) -> Vec<usize> {
    let (mut before, mut out) = (0, vec![]);
    for c in calls {
        match c {
            Call::GraphLaunch(..) => out.push(before),
            Call::Launch { .. } | Call::Matmul(_) | Call::Coll(_) => before += 1,
            _ => {}
        }
    }
    out
}

/// How many launches of a grouped list are before each stretch that a graph can have: launches of
/// one GPU, with nothing else between them.
fn stretches(list: &[Option<(u64, bool)>]) -> Vec<usize> {
    let (mut before, mut open, mut out) = (0, None, vec![]);
    for entry in list {
        let on = entry.and_then(|(gpu, loose)| (!loose).then_some(gpu));
        if on.is_some() && on != open {
            out.push(before);
        }
        open = on;
        before += usize::from(entry.is_some());
    }
    out
}

#[test]
fn a_plan_in_pieces_replays_each_and_launches_what_is_between_them() {
    on_both(
        "a_plan_in_pieces_replays_each_and_launches_what_is_between_them",
        |small| {
            let gpus = small.gpus();
            let others = live_graphs();
            let most = in_each_form(small, 4);
            let mut x = open(small, most);
            let steps = each_class(small);
            // A graph a GPU of a whole plan. Of one in pieces, the last GPU has two: before the
            // launch that is in none, and after it.
            let graphs: BTreeSet<u64> = live_graphs().difference(&others).copied().collect();
            assert_eq!(
                graphs.len(),
                steps.len() * (gpus.len() + gpus.len() + 1),
                "the graphs captured at the open"
            );

            for step in &steps {
                // An eager step, also between the GPUs in the order of the plan's own list.
                let _before = take_calls();
                submit(&mut x, step, In::Eager);
                let calls = take_calls();
                assert_eq!(
                    starts(&calls),
                    [0; 0],
                    "{step:?}: a replay of an eager plan"
                );
                let mut list = x.newest().expect("a step is on its way");
                list.retain(|e| e.1 != Does::Copy);
                assert!(
                    launches(calls, gpus) == list,
                    "{step:?}: the launches went out in another order than the plan's"
                );
                let _tokens = x.tokens().unwrap_or_else(|e| panic!("{step:?}: {e:?}"));

                // One in pieces: each GPU's launches together, and a replay at the start of each
                // stretch, so also right after the launch between.
                let _before = take_calls();
                submit(&mut x, step, In::Pieces);
                let calls = take_calls();
                let grouped = x.newest_grouped().expect("a step is on its way");
                let list: Vec<(u64, bool)> = grouped.iter().flatten().copied().collect();
                let loose: Vec<usize> = (0..list.len()).filter(|i| list[*i].1).collect();
                assert!(
                    loose.len() == 1 && list[loose[0]].0 == gpus[gpus.len() - 1],
                    "{step:?}: launches in no graph: {loose:?}"
                );
                assert_eq!(starts(&calls), stretches(&grouped), "{step:?}: the replays");
                assert_eq!(
                    starts(&calls).len(),
                    gpus.len() + 1,
                    "{step:?}: the replays"
                );
                assert!(
                    starts(&calls).contains(&(loose[0] + 1)),
                    "{step:?}: no replay right behind the launch between"
                );
                let on: Vec<u64> = launches(calls, gpus).iter().map(|l| l.0).collect();
                assert_eq!(
                    on,
                    list.iter().map(|l| l.0).collect::<Vec<_>>(),
                    "{step:?}: the GPUs' launches are not together"
                );
                let _tokens = x.tokens().unwrap_or_else(|e| panic!("{step:?}: {e:?}"));
            }

            // Among steps of the other plans.
            let by_turns = |i: usize| [In::Whole, In::Pieces, In::Eager][i % 3];
            both_ways(
                (&mut x, gpus.len()),
                "the three forms by turns",
                &shuffled(&steps, 0x1225),
                by_turns,
                most,
            );

            let alive: BTreeSet<u64> = live_graphs().difference(&others).copied().collect();
            assert_eq!(alive, graphs, "every graph lives until the close");
            let _before = take_calls();
            x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
            let ended = destroyed(&take_calls());
            assert_eq!(once(&ended), graphs, "the close ends every graph");
            // The teardown ends its list from the last graph to the first. One that is not on the
            // list is ended by its device when that is dropped, after the others.
            for dev in 0..=1 {
                let of: Vec<u64> = ended.iter().filter(|x| x.0 == dev).map(|x| x.1).collect();
                assert!(
                    of.is_sorted_by(|a, b| a > b),
                    "a graph of GPU {dev} was not on the close's list: {of:x?}"
                );
            }
            assert_eq!(live_graphs(), others);
        },
    );
}

/// **A step in which the host is called between two launches replays in pieces**: the launches
/// before the call, and those after it. The host fills a slot there and a GPU uploads it. Every
/// stream gets the calls of the same plan launched call by call, and the host the same words.
#[test]
fn a_call_of_the_host_between_two_launches_leaves_a_piece_on_each_side() {
    const NAME: &str = "a_call_of_the_host_between_two_launches_leaves_a_piece_on_each_side";
    if !all_without_loader_variables(NAME).unwrap_or_else(|e| panic!("{e}")) {
        return;
    }
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    for gpus in [1, 2] {
        let made = small_with_a_late_fill(gpus).unwrap_or_else(|e| panic!("{gpus} GPUs: {e}"));
        // The startups borrow it, and it is made once.
        let small: &'static Small = Box::leak(Box::new(made));
        let most = in_each_form(small, 4);
        let mut x = open(small, most);
        let steps = each_with_a_late_fill(small);
        let mut pieces = 0;
        for step in &steps {
            let _before = take_calls();
            submit(&mut x, step, In::Pieces);
            let found = starts(&take_calls());
            let list = x.newest_grouped().expect("a step is on its way");
            assert!(
                list.iter().flatten().all(|l| !l.1),
                "{step:?}: a launch reads a parameter"
            );
            assert!(
                small
                    .gpus()
                    .iter()
                    .any(|g| x.newest_calls_the_host_between(*g)),
                "{step:?}: no call of the host between"
            );
            assert_eq!(found, stretches(&list), "{step:?}: the replays");
            assert!(found.len() > gpus, "{step:?}: {found:?} is one piece a GPU");
            pieces += found.len();
            let _tokens = x.tokens().unwrap_or_else(|e| panic!("{step:?}: {e:?}"));
        }
        // The same steps, eager and then in pieces.
        let _table = pass(&mut x, &steps, |_| In::Eager, most);
        let eager = pass(&mut x, &steps, |_| In::Eager, most);
        let sent = pass(&mut x, &steps, |_| In::Pieces, most);
        assert_eq!(
            (eager.replays, sent.replays),
            (0, pieces),
            "{gpus} GPUs: the replays"
        );
        same("a call of the host between", &eager, &sent);
        println!(
            "{gpus} GPUs: {pieces} pieces in {} steps of {} classes",
            steps.len(),
            CLASSES.len()
        );
        x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
    }
}

/// By how much one number of the kernel launch `b` is less than that of `a`, all else equal.
fn less(a: &Got, b: &Got) -> Option<i64> {
    let (Got::Work(a), Got::Work(b)) = (a, b) else {
        return None;
    };
    let (Call::Launch { args: of, .. }, Call::Launch { args: now, .. }) = (&**a, &**b) else {
        return None;
    };
    let mut differ = (0..of.len().max(now.len())).filter(|i| of.get(*i) != now.get(*i));
    let (i, None) = (differ.next()?, differ.next()) else {
        return None;
    };
    let number =
        |w: &[u8]| (w.len() <= 8).then(|| w.iter().rev().fold(0i64, |n, b| n << 8 | i64::from(*b)));
    let mut same = (**b).clone();
    let Call::Launch { args, .. } = &mut same else {
        return None;
    };
    args[i].clone_from(of.get(i)?);
    if same != **a || of[i].len() != now.get(i)?.len() {
        return None;
    }
    Some(number(&of[i])? - number(&now[i])?)
}

/// **The launch between two pieces gets its own record's rows**, whatever the records before it
/// had, and nothing else differs from an eager step.
#[test]
fn the_launch_between_two_pieces_has_the_rows_of_its_own_record() {
    on_both(
        "the_launch_between_two_pieces_has_the_rows_of_its_own_record",
        |small| {
            let most = in_each_form(small, 4);
            let mut x = open(small, most);
            // Each plan with all its rows, one fewer, one alone and all again. The eager step's
            // launch has the plan's rows as a fixed number.
            let of = |s: Step| [s.most, s.most - 1, 1, s.most].map(|n| s.with(n));
            let classes: Vec<Step> = each_class(small)
                .into_iter()
                .filter(|s| s.most > 1)
                .collect();
            assert!(classes.len() >= 6, "{classes:?}");
            let steps: Vec<Step> = classes.iter().copied().flat_map(of).collect();
            let asked: Vec<i64> = steps.iter().map(Step::less).filter(|n| *n > 0).collect();
            // One fewer and one alone, of each class.
            assert_eq!(asked.len(), 2 * classes.len(), "{asked:?}");
            let _table = pass(&mut x, &steps, |_| In::Eager, most);
            let eager = pass(&mut x, &steps, |_| In::Eager, most);
            let pieces = pass(&mut x, &steps, |_| In::Pieces, most);
            assert_eq!(
                (eager.replays, pieces.replays),
                (
                    0,
                    replays_of(steps.len(), small.gpus().len(), |_| In::Pieces)
                )
            );
            assert_eq!(eager.tokens, pieces.tokens, "the tokens");
            let (a, b) = (by_stream(&eager), by_stream(&pieces));
            assert_eq!(
                a.keys().collect::<Vec<_>>(),
                b.keys().collect::<Vec<_>>(),
                "the streams"
            );
            let mut found = vec![];
            for (s, (a, b)) in a.iter().map(|(s, a)| (s, (a, &b[s]))) {
                assert_eq!(a.len(), b.len(), "the calls of stream {s:#x}");
                for (a, b) in a.iter().zip(b).filter(|(a, b)| a != b) {
                    found.push(less(a, b).unwrap_or_else(|| {
                        panic!("more than a number differs:\n eager {a:?}\n in pieces {b:?}")
                    }));
                }
            }
            assert_eq!(
                found, asked,
                "how much less the launch's number was, record by record"
            );
            x.close().unwrap_or_else(|f| panic!("the close: {f:?}"));
        },
    );
}

/// **A captured plan says which parameters its launches may read**: one whose launch reads the live
/// rows and does not say so is refused.
#[test]
fn a_plan_that_does_not_say_that_a_launch_reads_the_rows_is_refused() {
    let small = small_with_unlisted_twins(1).unwrap_or_else(|e| panic!("one GPU: {e}"));
    let why = small.verified().err().expect("the plans were verified");
    assert!(
        why.contains("Capture") && why.contains("reads a parameter it does not list as fixed"),
        "{why}"
    );
}
