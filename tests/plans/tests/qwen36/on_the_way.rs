//! **A second question goes on from the state that the first one left inside a step**: the server's
//! own scheduler over the session of the small Qwen3.6, on the CPU backend, with a class of steps
//! that takes several rows of a request. A prompt goes in by pieces. The step with its last piece
//! runs past the last whole page and leaves the state there too, on the way, in a unit of its own.
//! The next question begins with the same tokens, finds that state and says the tokens of the
//! published code. A third request says its own tokens in the same steps.
//!
//! Planted in the tables that the two kernels get, one at a time: the state is taken a page too
//! early, the units of the state on the way and of the last one are exchanged, and the state on the
//! way goes to a unit that another request holds. Each is heard. The contracts' facts refuse the
//! last two where a request goes on in its own unit, as here (`state_contracts.rs` of the CPU's
//! kernels). That the row is the one the session names is no fact of a kernel: the engine's check
//! of a record's words refuses another.
//!
//! **A test run, not verified**: the declarations of its kernels are made up.
use crate::cpu_swapped::{kernel, table_with};
use crate::cpu_server::{open, Running};
use crate::many::{request, LET_IN};
use crate::seen::Event;
use crate::cpu_session::{self, prefix::Sharer, with_session, Live};
use crate::server::{How, Server, Shares};
use crate::session::{cases, tiny, with_tiny, Case};
use coral_simulated_driver::device::{DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_plan_input_tables::column::Column;
use coral_test_plans::libraries::{LmKept, LmLibrary, LmRule};
use coral_test_plans::made_up::Kernels;
use coral_plan_ir::data::{AssertData, DeploymentData, EventData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::plugin::{Library, Plugins};
use coral_plan_ir::refusal::Refusal;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_dataflow::guarded_words::GuardedLaw;
use coral_plan_dataflow::table_writer::{ChosenPlan, KernelHint, TableWriter, BatchOfUnits};
use coral_plan_dataflow::block_table::{BlockTable, OwnSteps, TablePlan};
use coral_plan_dataflow::stores::StoreList;
use coral_plan_dataflow::with_writers::{WithWriters, WritesTables};
use coral_runtime_table_checks::served_list::OwnKinds;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::token_step::{PromptForm, TokenModel};
use coral_server_worker::{Executor, Clients, Scheduler};
use coral_test_plans::qwen36::{
    build_plans_with, classes, kernels, model, plans_of, weights, TinyPart, PAGE_ROWS,
};
use coral_runtime_requests::{EndWire, ReqIdWire, ServerEndReason, StreamItemWire};
use std::cell::{Cell, RefCell};
use std::sync::atomic::Ordering;
use vstd::prelude::Ghost;

/// The class whose steps take several rows of a request. Beside another request's token the longest
/// prompt goes in by pieces of 20 tokens, so its last one goes past the last whole page.
const RUNS: BatchBucketWire = BatchBucketWire {
    requests: 4,
    tokens: 24,
};

/// **The writer of a library whose kernels read the engine's own tables of the units and want none
/// of their own**, as the CPU's two do. A plan whose rows leave a state on the way does not open
/// without a writer; this one has no column and no law, and says yes to each unit, since there is
/// no table that it could hold a launch against.
struct NoneOfTheirOwn;

impl TableWriter for NoneOfTheirOwn {
    type Slots = ();

    fn slots(_: &[(&'static str, usize)]) -> Option<()> {
        None
    }

    fn find(_: &ChosenPlan<'_>, _: &[KernelHint<()>]) -> Result<Option<Self>, &'static str> {
        Ok(Some(NoneOfTheirOwn))
    }

    fn is_bound(
        &self,
        _: &ChosenPlan<'_>,
        _: &[EventData],
        _: &[KernelHint<()>],
        _: BufferIx,
    ) -> Result<(), &'static str> {
        Ok(())
    }

    fn list_columns(&self) -> Vec<Column> {
        vec![]
    }

    fn open(&self, _: &mut [u8], _: Ghost<ChosenPlan<'_>>) {}

    fn write<R: BatchOfUnits>(&self, _: &mut [u8], _: &R, _: usize, _: Ghost<ChosenPlan<'_>>) {}

    fn laws(&self, _: &ChosenPlan<'_>) -> Vec<GuardedLaw> {
        vec![]
    }
}

/// The served library with that writer.
type Leaves = Plugins<
    <LmLibrary as Library>::Ops,
    <LmLibrary as Library>::Laws,
    <LmLibrary as Library>::Codecs,
    <LmLibrary as Library>::Decodes,
    WithWriters<LmKept, NoneOfTheirOwn>,
    Kernels,
>;
type Small = Server<Running<Leaves, LmRule>>;
type Session<'a> = Live<'a, Leaves, LmRule>;

fn admit(live: &mut Session<'_>, (prompt, want): &Case) -> cpu_session::Client {
    live.admit(prompt, want.len() as u32)
}

/// What a server of the whole model `m` is opened from, with the class whose steps take several
/// rows of a request: its plans, its weights, and how it takes requests.
fn parts(m: &TokenModel) -> (Plans, impl Fn(&str) -> Vec<f32>, How) {
    let plans = plans_of(
        m,
        &kernels(&[classes(4), vec![RUNS]].concat()),
        LET_IN,
        Some(LET_IN + 6),
    )
    .expect("plans");
    let stored = weights(TinyPart::Whole).expect("weights");
    let numbers = move |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let how = How {
        slots: LET_IN,
        width: 1,
        piece: None,
        prompt: m.prompt,
        drafts: false,
        shares: Shares::States,
        values: None,
    };
    (plans, numbers, how)
}

fn server(m: &TokenModel) -> Small {
    let (plans, numbers, how) = parts(m);
    open::<Leaves, LmRule, _, _>(&plans, &m.reference.data, &numbers, table, &how)
}

/// **A library without a writer does not open these plans**, as no served library has one: nobody
/// would hold a launch to the units that the step's tables name.
#[test]
#[should_panic(
    expected = "the rows of a plan leave states on the way, and none of its launches is of a kernel whose tables a plugin of the library writes"
)]
fn a_library_without_a_writer_opens_no_plan_that_leaves_a_state() {
    let m = model(TinyPart::Whole).expect("a model");
    let (plans, numbers, how) = parts(&m);
    let _server =
        open::<LmLibrary<Kernels>, LmRule, _, _>(&plans, &m.reference.data, &numbers, table, &how);
}

/// A plugin's table of the block in every plan, with no column.
struct TableOfNothing;

impl BlockTable for TableOfNothing {
    fn find(_: &TablePlan<'_>) -> Result<Option<Self>, &'static str> {
        Ok(Some(TableOfNothing))
    }

    fn list_columns(&self) -> Vec<Column> {
        vec![]
    }

    fn give_token_word(&self, _: usize, _: OwnSteps, _: usize) -> i64 {
        0
    }

    fn give_empty_word(&self, _: usize) -> i64 {
        0
    }
}

/// The served kinds with both a writer of a kernel's own tables and a plugin's table of the block.
/// `WithWriters` and `WithTables` name one of the two each, so only a list of one's own has both.
struct WriterAndTable;

impl StoreList for WriterAndTable {
    fn knows_x(a: &AssertData, steps: &mut u64) -> bool {
        LmKept::knows_x(a, steps)
    }

    fn alone_x(a: &AssertData, steps: &mut u64) -> bool {
        LmKept::alone_x(a, steps)
    }

    fn left_x(a: &AssertData, steps: &mut u64) -> bool {
        LmKept::left_x(a, steps)
    }

    fn left_once_x(a: &AssertData, steps: &mut u64) -> bool {
        LmKept::left_once_x(a, steps)
    }

    fn check_all(d: &DeploymentData, n: &KeyParts, steps: &mut u64) -> Result<(), Refusal> {
        LmKept::check_all(d, n, steps)
    }
}

impl WritesTables for WriterAndTable {
    type Writer = NoneOfTheirOwn;

    type Table = TableOfNothing;
}

impl OwnKinds for WriterAndTable {
    type Kinds = <LmKept as OwnKinds>::Kinds;
}

/// The served library with both.
type Both = Plugins<
    <LmLibrary as Library>::Ops,
    <LmLibrary as Library>::Laws,
    <LmLibrary as Library>::Codecs,
    <LmLibrary as Library>::Decodes,
    WriterAndTable,
    Kernels,
>;

/// **A plan with both a writer of a kernel's own tables and a plugin's table of the block does not
/// open**: with the writer alone the same plans do (`server`).
#[test]
#[should_panic(
    expected = "a plan has both a writer of a kernel's own tables and a plugin's table of the block"
)]
fn a_plan_with_a_writer_and_a_plugins_table_does_not_open() {
    let m = model(TinyPart::Whole).expect("a model");
    let (plans, numbers, how) = parts(&m);
    let _server = open::<Both, LmRule, _, _>(&plans, &m.reference.data, &numbers, table, &how);
}

/// What is wrong in the tables of a kernel, for each request that leaves a state on the way.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Planted {
    /// The state on the way is the one a page before.
    APageEarly,
    /// It goes where the last state is to go, and the last one goes to its unit.
    Exchanged,
    /// It goes to the unit of another request's last state.
    AnothersUnit,
}

/// A state on the way, as a kernel's tables say it: its request's rows, the row that it stands in
/// front of, and how many requests the step has.
type Way = ([i32; 2], i32, usize);

thread_local! {
    static PLANTED: Cell<Option<Planted>> = const { Cell::new(None) };
    static WAYS: RefCell<Vec<Way>> = const { RefCell::new(vec![]) };
    static CHANGED: Cell<usize> = const { Cell::new(0) };
}

fn words(mem: &DeviceMem, at: u64, n: usize) -> Result<Vec<i32>, OutOfRange> {
    Ok(mem
        .read(at, 4 * n)?
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().expect("4 bytes")))
        .collect())
}

/// A launch as a kernel gets it: its grid, its block and its arguments.
type Launch<'a> = ([u32; 3], [u32; 3], &'a [KernelArg]);

/// Runs the kernel `name`, whose tables `to`, `starts` and `cut` are for `n` requests, on what is
/// planted.
fn run(
    name: &str,
    [to, starts, cut]: [u64; 3],
    n: usize,
    (grid, block, args): Launch<'_>,
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (units, first, cuts) = (
        words(mem, to, 2 * n)?,
        words(mem, starts, n + 1)?,
        words(mem, cut, n + 1)?,
    );
    let live = units[n..].iter().filter(|u| **u != 0).count();
    let (mut wrong_units, mut wrong_cuts) = (units.clone(), cuts.clone());
    for r in (0..live).filter(|r| units[*r] != 0) {
        WAYS.with_borrow_mut(|w| w.push(([first[r], first[r + 1]], cuts[r + 1], live)));
        match PLANTED.get() {
            Some(Planted::APageEarly) => wrong_cuts[r + 1] -= PAGE_ROWS as i32,
            Some(Planted::Exchanged) => wrong_units.swap(r, n + r),
            Some(Planted::AnothersUnit) if live > 1 => wrong_units[r] = units[n + (r + 1) % live],
            _ => continue,
        }
        CHANGED.set(CHANGED.get() + 1);
    }
    let bytes = |w: &[i32]| w.iter().flat_map(|x| x.to_le_bytes()).collect::<Vec<u8>>();
    mem.write(to, &bytes(&wrong_units))?;
    mem.write(cut, &bytes(&wrong_cuts))?;
    kernel(name).1(grid, block, args, mem)?;
    mem.write(to, &bytes(&units))?;
    mem.write(cut, &bytes(&cuts))
}

fn gated_delta(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let at = [7, 10, 11].map(|i: usize| args[i].word);
    run(
        "gated_delta_runs",
        at,
        args[18].word as usize,
        (grid, block, args),
        mem,
    )
}

fn short_conv(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let at = [4, 7, 8].map(|i: usize| args[i].word);
    run(
        "short_conv_runs",
        at,
        args[11].word as usize,
        (grid, block, args),
        mem,
    )
}

fn table() -> KernelTable {
    table_with(
        &[
            ("gated_delta_runs", gated_delta),
            ("short_conv_runs", short_conv),
        ],
        &[],
    )
}

/// A question: its tokens, how many it asks for, and the turn of the loop in which it comes.
type Asked<'a> = (&'a [u32], usize, usize);

/// What each of `asked` hears.
fn heard(s: &mut Small, asked: &[Asked<'_>]) -> Vec<(Vec<u32>, Option<EndWire>)> {
    let (wakers, queue) = (Clients::default(), s.session.intake().expect("a queue"));
    let mut heard = vec![(vec![], None); asked.len()];
    let (mut waiting, mut streams, mut served) = (vec![], vec![], Vec::<ReqIdWire>::new());
    for turn in 0..400 {
        for (c, (prompt, most, _)) in asked.iter().enumerate().filter(|(_, a)| a.2 == turn) {
            waiting.push((c, queue.ask(request(prompt, *most, None))));
        }
        let new = s.session.admit_waiting().roots();
        served.extend(
            new.iter()
                .map(|root| s.session.request_of(*root).expect("the root's request")),
        );
        waiting.retain_mut(|(c, answer)| match answer.take() {
            Some(stream) => {
                streams.push((
                    *c,
                    stream.unwrap_or_else(|why| panic!("question {c}: {why:?}")),
                ));
                false
            }
            None => true,
        });
        let (on, gone): (Vec<_>, Vec<_>) = served.drain(..).partition(|q| s.session.is_live(*q));
        for q in &gone {
            let _nobody_sleeps = s.session.end_request(*q, ServerEndReason::Cancelled);
        }
        served = on;
        let _next = s
            .scheduler
            .schedule(&mut s.session, &wakers, new, &gone)
            .expect("the session goes on");
        for (c, stream) in &mut streams {
            while let Some(x) = stream.try_next() {
                match x {
                    StreamItemWire::Chunk(x) => {
                        let tokens = coral_runtime_requests::tensor::words(&x.data).expect("words");
                        heard[*c]
                            .0
                            .extend(tokens.map(|w| u32::try_from(w).expect("a word")));
                    }
                    StreamItemWire::End(e) => heard[*c].1 = Some(e),
                }
            }
        }
        if served.is_empty() && heard.iter().all(|h| h.1.is_some()) {
            break;
        }
    }
    heard
}

/// What a run of the three requests gave.
struct Talk {
    /// Whether the first question, the one beside it and the second question heard the published
    /// tokens to a good end.
    right: [bool; 3],
    /// The rows that the second question did not run, for it found a state after them.
    found: u64,
    /// The states on the way, launch after launch.
    ways: Vec<Way>,
    /// The launches' rows whose tables were changed.
    changed: usize,
}

/// The longest prompt comes while another request says its tokens, and then the same prompt with
/// some of the tokens that it was told.
fn talk(planted: Option<Planted>) -> Talk {
    let m = TokenModel {
        prompt: PromptForm::Pieces,
        ..model(TinyPart::Whole).expect("a model")
    };
    let mut s = server(&m);
    let asked: Vec<_> = s.session.facts_asked().into_iter().collect();
    assert!(
        asked.is_empty(),
        "facts that no law of the engine gives, by plan: {asked:?}"
    );
    let mut of = cases();
    let ((long, tokens), (short, others)) = (of.pop().expect("the longest"), of.remove(0));
    let (told, end) = (tokens.len() / 2, |w: &[u32]| {
        (w.to_vec(), Some(EndWire::Done))
    });
    PLANTED.set(planted);
    WAYS.take();
    CHANGED.take();
    let first = heard(
        &mut s,
        &[(&short, others.len(), 0), (&long, tokens.len(), 2)],
    );
    PLANTED.set(None);
    let (ways, changed) = (WAYS.take(), CHANGED.take());
    let matched = |s: &Small| {
        Scheduler::counts(&s.scheduler)
            .expect("it counts")
            .cached_prompt_tokens
            .load(Ordering::Relaxed)
    };
    let before = matched(&s);
    let next = [&long[..], &tokens[..told]].concat();
    let second = heard(&mut s, &[(&next, tokens.len() - told, 0)]);
    for event in &s.session.events {
        assert!(
            !matches!(event, Event::Refused { .. }),
            "a record is refused: {event:?}"
        );
    }
    let right = [
        first[1] == end(&tokens),
        first[0] == end(&others),
        second[0] == end(&tokens[told..]),
    ];
    Talk {
        right,
        found: matched(&s) - before,
        ways,
        changed,
    }
}

/// **The second question goes on from the state inside the step, and every request says the
/// published tokens.** The state stands after the last whole page of the first prompt, with rows of
/// the prompt before it and after it in the one step.
#[test]
fn a_second_question_goes_on_from_a_state_inside_a_step() {
    let talk = talk(None);
    println!("found {}, on the way {:?}", talk.found, talk.ways);
    assert_eq!(talk.right, [true; 3]);
    let prompt = cases().pop().expect("the longest").0.len() as u64;
    assert_eq!(talk.found, (prompt - 1) / PAGE_ROWS * PAGE_ROWS);
    assert!(!talk.ways.is_empty() && talk.changed == 0);
    for ([first, end], cut, requests) in &talk.ways {
        assert!(
            first < cut && cut < end,
            "{cut} is not inside {first}..{end}"
        );
        assert_eq!(*requests, 2, "the other request is in the step");
    }
}

/// The second question finds a state after the same rows, and it is a wrong one: it says other
/// tokens.
fn is_heard(planted: Planted) {
    let talk = talk(Some(planted));
    println!(
        "{planted:?}: {:?}, found {}, {} changed",
        talk.right, talk.found, talk.changed
    );
    assert!(
        talk.changed > 0 && talk.found > 0,
        "{planted:?}: nothing was planted, or no state was found"
    );
    assert!(
        !talk.right[2],
        "{planted:?}: the second question says the published words all the same"
    );
}

/// Planted: the state on the way is the one a page before.
#[test]
fn a_state_taken_a_page_early_is_heard() {
    is_heard(Planted::APageEarly);
}

/// Planted: the state on the way and the last one stand in each other's unit.
#[test]
fn two_exchanged_units_of_a_request_are_heard() {
    is_heard(Planted::Exchanged);
}

/// Planted: the state on the way goes to the unit of the other request's last state.
#[test]
fn a_state_in_another_requests_unit_is_heard() {
    is_heard(Planted::AnothersUnit);
    assert!(
        !talk(Some(Planted::AnothersUnit)).right[1],
        "the other request says its own words over a state that is not its"
    );
}

// ---------------------------------------------------------------- Who leaves one, and when that is
// settled
/// The rows of a prompt's first piece here: whole pages.
const PIECE: u32 = 20;
/// The least units that the block table's rows allow, one of them nobody's. So many kept states
/// leave one unit free beside two requests, and that one is the empty request slots'.
const UNITS: u64 = 33;
const KEPT: u32 = UNITS as u32 - 1 - 2 - 1;

/// The tiny model in the engine's own session, with [`UNITS`] units and the class whose steps take
/// several rows of a request. The server's loop says of each request whether it leaves the state
/// inside a record; the engine does it if a unit is free. The loop is plain code and no proof ties
/// the two: these tests do.
fn with_runs(run: impl FnOnce(Session<'_>)) {
    let m = model(TinyPart::Whole).expect("a model");
    let plans =
        build_plans_with(&m, &[classes(4), vec![RUNS]].concat(), Some(UNITS)).expect("plans");
    with_tiny(|small| {
        with_session::<Leaves, LmRule, _, _>(cpu_session::Small { plans, ..small }, run)
    });
}

fn ok<T>(what: &str, r: Result<T, String>) -> T {
    r.unwrap_or_else(|e| panic!("{what}: {e}"))
}

/// The longest prompt, and its last whole page that another token follows.
fn long() -> (Case, u32) {
    let case = cases()
        .into_iter()
        .max_by_key(|(prompt, _)| prompt.len())
        .expect("a prompt");
    let end = (case.0.len() as u32 - 1) / PAGE_ROWS as u32 * PAGE_ROWS as u32;
    assert!(PIECE.is_multiple_of(PAGE_ROWS as u32) && PIECE < end && end < case.0.len() as u32);
    assert!(
        case.0.len() as u32 <= 2 * PIECE + 4,
        "its last piece goes in by one record"
    );
    (case, end)
}

fn admit_sharer(live: &mut Session<'_>, case: &Case) -> Sharer {
    let client = admit(live, case);
    ok("a look", live.after_the_cache(client))
}

/// What the next request with the prompt of `case` finds, once the pages of `s` went in.
fn found_after(live: &mut Session<'_>, mut s: Sharer, case: &Case) -> u32 {
    ok("its first word's step", live.step(&mut s, 1));
    let _pages = live.offer();
    ok("it leaves", live.cancel(&mut s.client));
    let next = admit_sharer(live, case);
    next.found
}

/// **The engine leaves a state for whom the loop named, and for nobody else**: a request whose
/// passes left something out, or that asks for one token, is not named, and the next one with its
/// tokens finds nothing. Whoever sits down after a named one is named anew.
#[test]
fn a_request_that_was_not_named_leaves_no_state() {
    let (case, end) = long();
    for (says, finds) in [(vec![true], end), (vec![], 0), (vec![true, false], 0)] {
        with_runs(|live| {
            let mut live = live.with_a_cache();
            let mut s = admit_sharer(&mut live, &case);
            says.iter().for_each(|may| live.leaves(&s, *may));
            ok("the first piece", live.step(&mut s, PIECE));
            ok("the last piece", live.step(&mut s, 2 * PIECE));
            assert_eq!(found_after(&mut live, s, &case), finds, "{says:?}");
            assert_eq!(live.unplaced(), 0);
        });
    }
}

/// A page of its own for the `i`th of those who left, and little more.
fn other(i: u32) -> Case {
    // Its first token says which one it is: the tiny model's vocabulary has 32 tokens.
    (
        [i, 0].into_iter().chain([3; PAGE_ROWS as usize]).collect(),
        vec![0; 3],
    )
}

/// Fills the store with the states of [`KEPT`] others. Then the first of them comes again and
/// stands on its state, and the long one has a request slot and has its first piece in.
fn full(live: &mut Session<'_>, case: &Case) -> [Sharer; 2] {
    for i in 0..KEPT {
        let mut s = admit_sharer(live, &other(i));
        for _ in 1..PAGE_ROWS {
            ok("a page", live.step(&mut s, 1));
        }
        ok("the end of the page", live.step_and_hold(&mut s, 1));
        ok("a word", live.step(&mut s, 1));
        assert!(live.offer() > 0);
        ok("it leaves", live.cancel(&mut s.client));
    }
    let first = admit_sharer(live, &other(0));
    assert_eq!(
        u64::from(first.found),
        PAGE_ROWS,
        "the first state is there"
    );
    let mut s = admit_sharer(live, case);
    live.leaves(&s, true);
    ok("the first piece", live.step(&mut s, PIECE));
    [first, s]
}

/// **Whether a unit is free is settled after the wait**: on a full store the record that runs reads
/// a kept state for the last time, and only that unit can hold the state of the record after it.
/// That one was looked up before the wait, when none was free. If nobody gives one back the state
/// finds none, and that is counted, once.
#[test]
fn a_unit_that_comes_back_in_the_wait_holds_the_state() {
    let (case, end) = long();
    with_runs(|live| {
        let mut live = live.with_a_cache();
        let [mut first, mut s] = full(&mut live, &case);
        ok(
            "the last piece",
            live.after_who_reads(&mut first, &mut s, 2 * PIECE),
        );
        assert_eq!(live.unplaced(), 0, "it found no unit");
        assert_eq!(found_after(&mut live, s, &case), end);
    });
    with_runs(|live| {
        let mut live = live.with_a_cache();
        let [_first, mut s] = full(&mut live, &case);
        ok("the last piece", live.step(&mut s, 2 * PIECE));
        assert_eq!(live.unplaced(), 1);
        assert_eq!(found_after(&mut live, s, &case), 0);
    });
}

/// **The session says that no prompt has to stop at the end of a page** where every plan that takes
/// a prompt past one leaves the state, as with the class [`RUNS`], and not where no plan leaves
/// one, as with the default classes.
#[test]
fn every_plan_that_goes_past_a_page_leaves_the_state() {
    with_runs(|live| assert!(live.with_a_cache().session().keeps_mid_prompt_state()));
    tiny(|live| assert!(!live.with_a_cache().session().keeps_mid_prompt_state()));
}
