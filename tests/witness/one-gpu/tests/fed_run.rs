//! **The real session on the fed deployment, two records on their way**: record 2 takes the token
//! of record 1 on the GPU, and is sent while the host has read nothing of record 1. That token is
//! the request's stop token, so record 2's output is late: the session reads it and nobody gets it.
//! The memory is where `places` says.
//!
//! A second run has no stop token, and its client gets record 2's token too.
//!
//! The device is the CPU backend's, which has run a record by the time it is sent. So the stop
//! never comes while record 2 still runs; the fake GPU's tests have that case
//! (`tests/fake-driver`). A test: it proves nothing.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::SessionNumber;
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_session::execution_state::names::{
    CompletedInvocations, InvocationId, NamedBatchedRequest, InputSource, StepName,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_execution::session::homes::{AllocationRangeKind, AllocationRange};
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_execution::session::startup::{VerifiedStartup, VerifiedStartupError, Sources};
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_kernel_host::fill::FillKernel;
use coral_runtime_table_checks::staged_facts::record_open::PlanPlacesFault;
use coral_plan_ir::data::{AssertData, DeploymentData, ProofHint, OperandData};
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::Refusal;
use coral_plan_dataflow::kept_stated::CAUSE_NOT_STATED;
use coral_plan_dataflow::reindex_words_x::CAUSE_WORDS_UNMATCHED;
use coral_plan_dataflow::values_src::CAUSE_READ_OUTSIDE;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::{End, Request, StreamItem};
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_witness_one_gpu::data::LOAD_PLAN;
use coral_witness_one_gpu::fed::data::{deployment, model};
use coral_witness_one_gpu::fed::opens::one_opens;
use coral_witness_one_gpu::fed::places::{NAMES, ON_GPU, OUTBOXES, STAGED, WORDS};
use coral_witness_one_gpu::fed::linked::{OneLinked as Linked, OneRule as Rule};
use coral_witness_one_gpu::made_kernels::{origins, Example};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::last_picks::LastPicks;
use coral_runtime_execution::session::control::CallRefusal;
use vstd::prelude::Ghost;

#[path = "support/table.rs"]
mod table;
use table::*;

/// The lookup: the row of the table of the block's token, or of the kept token where the block says
/// that the row takes its word on the GPU.
fn look(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (table, block, to, kept) = (args[0].word, args[1].word, args[2].word, args[3].word);
    let (has, src) = (
        word(&mem.read(block + 40, 4)?),
        word(&mem.read(block + 44, 4)?),
    );
    let from = if has == 0 {
        block + 8
    } else {
        kept + 8 * u64::from(src)
    };
    let t = u64::from(word(&mem.read(from, 4)?));
    let row = mem.read(table + 8 * t, 8)?.to_vec();
    mem.write(to, &row)
}

/// The sampler: the place of the row's larger number.
fn pick(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (logits, to) = (args[0].word, args[2].word);
    let (a, b) = (word(&mem.read(logits, 4)?), word(&mem.read(logits + 4, 4)?));
    let picked: i64 = if b > a { 1 } else { 0 };
    mem.write(to, &picked.to_le_bytes())
}

/// The device's kernels: the lookup, and `sampler` in the sampler's place.
fn kernels(d: &DeploymentData, sampler: CpuKernel) -> KernelTable {
    let [a, b] = digests(d);
    KernelTable::new(vec![(a, look as CpuKernel), (b, sampler)]).expect("two kernels")
}

/// The first byte of each slot.
fn firsts(v: Vec<coral_runtime_plugin::plugin::backend::DevRange>) -> Vec<u64> {
    v.iter().map(|x| x.base_addr()).collect()
}

type Execution<'a> =
    CheckedExecution<'a, RadixCache, Linked, Rule, TableFile, CpuBackend, FillKernel, u64>;

/// The proved function that runs the plan verifier, the check of the kernels and verified startup
/// says that they accept the deployment, and refuses it for want of an origin of either kernel.
#[test]
fn the_fed_deployment_opens() {
    let own = origins(Example::Fed);
    let (file, pin) = checkpoint();
    let (files, pins) = ([file], [pin]);
    assert!(one_opens::<TableFile, CpuBackend>(&own, &files, &pins));
    for kernel in 0..own.len() {
        let mut less = origins(Example::Fed);
        let had = less[kernel].take().is_some();
        assert_eq!(
            one_opens::<TableFile, CpuBackend>(&less, &files, &pins),
            !had,
            "without the origin of contract {kernel}"
        );
    }
}

/// One change of the model's graph and the deployment.
type Change = fn(&mut ModelData, &mut DeploymentData);

/// Who refuses, in its own words: the rule and its cause, or the library's refusal.
fn said(r: &Refusal) -> String {
    match r {
        Refusal::Failed { rule, cause, .. } => format!("{rule:?}: {cause}"),
        other => format!("{other:?}"),
    }
}

/// Both graphs take the feed's word from `lo` steps back: the model and the plan must agree, or
/// their comparison refuses first.
fn word_from(m: &mut ModelData, d: &mut DeploymentData, lo: u64) {
    for g in [&mut m.graph, &mut d.reference_graph] {
        let word = &mut g.nodes[6].inputs[1];
        (word.lo, word.hi) = (lo, Some(lo + 1));
    }
}

/// Each condition of a word that only the GPU has, taken out of the deployment: the plan verifier
/// refuses it, by the check that is about it.
#[test]
fn a_changed_feed_is_refused() {
    let changes: [(&str, &str, Change); 7] = [
        (
            "a record that does not say what it leaves in the kept buffer",
            CAUSE_NOT_STATED,
            |_, d| {
                d.plans[1].exit.pop();
                d.plans[1].exit_srcs.pop();
            },
        ),
        // The port loses its guard `src < prev`, and its hint the line that names it: nothing of
        // the port's own keeps `src` inside what the last record left. So the port picks no entry,
        // and its hint's piece does not show that it reads one either.
        (
            "a kept output read past the ones there are",
            CAUSE_WORDS_UNMATCHED,
            |_, d| {
                d.contracts[4].inputs[2].view.guards.pop();
                let ProofHint::Pieces { pieces, .. } = &mut d.plans[1].hints[1];
                pieces[0].reindex.hints[1].pairs.clear();
            },
        ),
        (
            "a word taken from the step itself",
            "node depends on itself within one step",
            |m, d| word_from(m, d, 0),
        ),
        (
            "a word taken from two steps back",
            "a step reads an output that is not the one of the step before",
            |m, d| word_from(m, d, 2),
        ),
        // Refused at the lookup's read, which would run past the buffer. (`check_kept_picks` asks
        // the same of the entry fact, and comes later; `plan/dataflow/tests/kept_picks.rs` has its
        // refusal.) The lookup's own bound of `prev` goes up too, or it is refused for that.
        (
            "two kept outputs where there is room for one",
            CAUSE_READ_OUTSIDE,
            |_, d| {
                d.plans[1].frame.params[1].1 = 2;
                let AssertData::AllHold { conclusion, .. } =
                    &mut d.contracts[4].events[0].int_pre[9]
                else {
                    panic!("the bound of `prev`")
                };
                conclusion.linear.constant = 2;
            },
        ),
        (
            "a lookup that computes on the leaf's own word",
            "a body node is not a computed node of the derived graph",
            |_, d| {
                d.contracts[4].body[1].args[0] = OperandData::Input(0);
            },
        ),
        (
            "an upload that does not say what the last two words are",
            "the fact's post source int_post is not this fact",
            |_, d| {
                d.contracts[3].events[0].int_post.drain(..6);
            },
        ),
    ];
    assert_eq!(
        verify_plan::<Linked>(&model(), &deployment()).err(),
        None,
        "as it is"
    );
    let mut wrong = vec![];
    for (what, by, change) in changes {
        let (mut m, mut d) = (model(), deployment());
        change(&mut m, &mut d);
        let refused = verify_plan::<Linked>(&m, &d).err().map(|r| said(&r));
        eprintln!("{what}: {refused:?}");
        if !refused.as_ref().is_some_and(|r| r.contains(by)) {
            wrong.push(format!("{what}: {refused:?}, not by {by}"));
        }
    }
    assert_eq!(wrong, Vec::<String>::new());
}

/// Why verified startup refuses `d`, which the plan verifier accepts.
fn start_refused(d: &DeploymentData) -> Option<VerifiedStartupError> {
    let m = model();
    let verified = verify_deployment::<Linked>(&m, d, &origins(Example::Fed))
        .expect("the plan verifier accepts it");
    let (file, pin) = checkpoint();
    let from = Sources {
        load_plan: LOAD_PLAN,
        files: &[file],
        pins: &[pin],
        row_shape: &[],
        arguments: &[],
    };
    type Opened<'a> = VerifiedStartup<'a, Linked, Rule, TableFile, CpuBackend, FillKernel>;
    Opened::open::<_, ()>(verified, FillKernel, &from).err()
}

/// The plan verifier accepts a copy that does not say that its words are the source's. Verified
/// startup does not: it finds the feed's words by that.
#[test]
fn a_startup_that_does_not_find_the_feeds_words_is_refused() {
    let mut d = deployment();
    d.contracts[3].events[0].int_post.truncate(6);
    let why = start_refused(&d);
    assert!(
        matches!(
            why,
            Some(VerifiedStartupError::Plans(OpenRefusal::Places {
                plan: 1,
                why: PlanPlacesFault::FeedPlace
            }))
        ),
        "{why:?}"
    );
}

/// Record 1's token ends the request: record 2's output is late, and the client gets the first
/// token and the end.
#[test]
fn a_record_goes_out_on_a_token_that_only_the_gpu_has() {
    assert_eq!(
        heard(Some(1)),
        [WORDS.0, -1],
        "the stop token, the end and nothing after it"
    );
}

/// The request goes on: the client gets record 2's token too, the one that the lookup finds in the
/// row of record 1's token.
#[test]
fn a_token_that_the_gpu_fed_gives_the_next_one() {
    assert_eq!(
        heard(None),
        [WORDS.0, WORDS.1, -1],
        "both words, then the end"
    );
}

/// The session over the fed deployment `d` of the model `m`, with one request slot and
/// room for so many live requests.
fn opened<'a>(
    d: &'a DeploymentData,
    m: &'a ModelData,
    live: usize,
) -> (Execution<'a>, SubmissionSender<u64>) {
    let verified = verify_deployment::<Linked>(m, d, &origins(Example::Fed))
        .expect("the plan verifier accepts it");
    let (file, pin) = checkpoint();
    let (files, pins) = (vec![file], [pin]);
    let from = Sources {
        load_plan: LOAD_PLAN,
        files: &files,
        pins: &pins,
        row_shape: &[],
        arguments: &[],
    };
    let ranges = CpuRanges {
        host_first: 32 * 256,
        host_size: 1 << 16,
        dev_first: 16 * 256,
        dev_size: 1 << 16,
    };
    let table = kernels(d, pick);
    let openers = vec![AtDevice {
        device_id: 1,
        home: 0,
        opener: CpuOpener {
            number: 0,
            table,
            ranges,
        },
    }];
    let devices =
        OpenedDevices::open(&verified, openers).unwrap_or_else(|e| panic!("the device: {e:?}"));
    let startup = VerifiedStartup::open::<_, ()>(verified, FillKernel, &from)
        .unwrap_or_else(|e| panic!("verified startup: {e:?}"));
    let (homes, of) = place_allocation_ranges(d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::U32),
        max_request_tokens: 8,
        live,
        queue: 4,
        sizes: PathSizes {
            homes,
            allocation_homes: of,
            limit: 1 << 20,
            tables: vec![],
            stores: (vec![], vec![]),
            depth: 2,
            side_by_side_tokens: 0,
            host_cache: None,
        },
        salt: 0,
        request_slots: 1,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: Vec::new(),
    };
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the policy's sizes")
    };
    // The seal comes from the devices' own right.
    let mut parts = devices.into_parts();
    let seal = seal_of(&startup, &files, &mut parts);
    let devices = parts.whole(Ghost::assume_new());
    let (o, front, _asked): (Execution<'a>, SubmissionSender<u64>, _) =
        match Execution::open(startup, files, devices, cache, options, seal) {
            Ok(x) => x,
            Err(e) => panic!("the session: {}", refused(&e.0)),
        };
    let v = o.look();
    eprintln!(
        "names {:?}, rows {:?}, plans {:?}, homes {:?}",
        v.names, v.devices_and_hosts, v.plan_homes, v.homes
    );
    (o, front)
}

/// What the client of one request hears, its tokens and -1 for the end, with `stop` as its stop
/// token if it has one. Record 2 is sent on record 1's token while the host has read nothing of
/// record 1.
fn heard(stop: Option<u32>) -> Vec<i64> {
    let (d, m) = (deployment(), model());
    let (o, front) = opened(&d, &m, 1);
    let edges = o.shape().expect("a new session has stopped").edges.to_vec();
    assert_eq!(edges, [0, 2]);
    let mut params = vec![u32s("max_new", &[2]), u32s("sampling", &[0, 0, 0, 0])];
    params.extend(stop.map(|w| u32s("stop", &[w])));
    let mut answer = front.ask(
        Request {
            inputs: vec![u32s("prompt", &[0])],
            params,
            rule: RuleIx(0),
        },
        0,
    );
    let (o, let_in) = o.admit_waiting();
    let mut stream = answer
        .take()
        .expect("an answer")
        .unwrap_or_else(|_| panic!("the request was refused"));
    let root: StepName = let_in.requests[0].root;
    let name = o.request_of(root).expect("the root's request");
    let (o, claimed) = o.update_request_slot(0, RequestSlotUpdate::Claim);
    assert!(claimed, "its request slot is free");
    let row = |last: StepName, take| NamedBatchedRequest {
        batch_index: 0,
        parents: edges.iter().map(|e| (*e, last)).collect(),
        take,
        proposed_tokens: vec![],
        marks: vec![],
    };
    let (o, one) = o.submit_plan(
        1,
        &[row(root, InputSource::Input { root, lo: 0, hi: 1 })],
        &[0],
    );
    let one = one.unwrap_or_else(|e| panic!("record 1: {e:?}"));
    assert_eq!(
        o.look_free_outboxes(0).map(firsts),
        Some(vec![OUTBOXES.1, OUTBOXES.2]),
        "record 1 has the first outbox"
    );
    let first = one.steps[0].steps[0];
    let (o, two) = o.submit_plan(
        1,
        &[row(first, InputSource::FromStep { parent: first })],
        &[0],
    );
    let two = two.unwrap_or_else(|e| panic!("record 2: {e:?}"));
    assert_eq!(
        (one.invocation, two.invocation),
        (InvocationId(1), InvocationId(2))
    );
    let v = o.look();
    assert_eq!((v.collected, v.next), (1, 3), "both are on their way");
    // Two records of one plan are on their way, and it has its one block: a record gives it back as
    // it is sent.
    assert!(
        v.blocks_home.0 == v.blocks_home.1 && v.blocks_home.1 > 0,
        "a record on its way kept its plan's block: {:?}",
        v.blocks_home
    );
    assert_eq!(
        o.look_free_outboxes(0).map(firsts),
        Some(vec![OUTBOXES.2]),
        "record 2 has the second"
    );
    let (o, seen) = o.wait_for(InvocationId(1));
    seen.unwrap_or_else(|e| panic!("the wait for record 1: {e:?}"));
    // This device has run a record by the time it is sent, so both are over; the wait takes in the
    // one that it names and none after it.
    assert_eq!(o.look().collected, 2, "record 1 alone was read back");
    let (o, out) = o.readback(one.steps[0].reads[0]);
    let out = out.unwrap_or_else(|e| panic!("the output of record 1: {e:?}"));
    assert_eq!(
        o.look_output(out).map(|x| (x.0, x.1.bytes)),
        Some((1, WORDS.0.to_le_bytes().to_vec()))
    );
    let (o, handed) = o.deliver(name, &[out]);
    assert_eq!(
        handed.expect("the delivery").ended.is_some(),
        stop.is_some(),
        "it ends with its stop token alone"
    );
    let (o, seen) = o.poll();
    assert_eq!(
        seen.ok(),
        Some(CompletedInvocations(3)),
        "the look that drops the late output takes record 2 in"
    );
    let v = o.look();
    assert!(!v.no_graph, "the lookup and the sampler were captured");
    let at = |plan: usize, b: usize| v.homes[v.plan_homes.row(plan)[b]].first;
    assert_eq!((at(1, 0), at(1, 4), at(1, 3), at(1, 6)), ON_GPU);
    let of_length = |row: u64, size: u64, slots: bool| -> Vec<u64> {
        let is = |h: &&AllocationRange| {
            h.device == row
                && h.size == size
                && (!slots || matches!(h.kind, AllocationRangeKind::Slot))
        };
        v.homes.iter().filter(is).map(|h| h.first).collect()
    };
    assert_eq!(of_length(0, 16, true), [STAGED.0]);
    assert_eq!(of_length(0, 48, true), [STAGED.1, STAGED.2]);
    assert_eq!(of_length(2, 8, false), [OUTBOXES.0, OUTBOXES.1, OUTBOXES.2]);
    // The names go up by 256 for each source: the last one is record 2's inbox, and the next would
    // stand after it.
    assert!(
        v.names.0 <= NAMES.0
            && NAMES.0 - v.names.0 < 256
            && v.names.1 > NAMES.2
            && v.names.1 <= NAMES.2 + 256,
        "{:?}",
        v.names
    );
    assert!(v.quiet && v.collected == 3);
    let (o, late) = o.readback(two.steps[0].reads[0]);
    assert_eq!(
        late.is_err(),
        stop.is_some(),
        "a late output has no name any more"
    );
    let o = match late {
        Err(_) => o,
        Ok(out) => {
            assert_eq!(
                o.look_output(out).map(|x| (x.0, x.1.bytes)),
                Some((2, WORDS.1.to_le_bytes().to_vec()))
            );
            let (o, handed) = o.deliver(name, &[out]);
            assert!(
                handed.expect("the second delivery").ended.is_some(),
                "two words were asked for"
            );
            o
        }
    };
    let mut got = vec![];
    while let Some(x) = stream.try_read_token().map(|w| w.open().1) {
        got.push(match x {
            StreamItem::Chunk(c) => c
                .data
                .as_ref()
                .bytes
                .iter()
                .rev()
                .fold(0i64, |n, b| n << 8 | i64::from(*b)),
            StreamItem::End(e) => {
                assert!(matches!(e, End::Done));
                -1
            }
        });
    }
    assert!(o.close().0.is_ok(), "the close");
    got
}

/// **The kept picks have the names of the last record's steps, and no older one**, though the older
/// tokens are still in memory behind them. Requests 0 and 1 have steps 5 and 6 in one record; the
/// next has step 8 of request 1 alone, and request 0 sat out.
#[test]
fn a_request_that_sat_out_a_record_takes_no_pick() {
    let mut kept = LastPicks::none();
    kept.wrote(vec![5, 6]);
    // Twin: both go on from the record right before, in any order, beside a row of the host's.
    assert_eq!(kept.check_kept(&[Some(6), None, Some(5)]), Ok(()));
    kept.wrote(vec![8]);
    let no = Err(CallRefusal::NotCompleted);
    assert_eq!(kept.check_kept(&[Some(5)]), no, "it sat out");
    assert_eq!(
        kept.check_kept(&[Some(8), Some(6)]),
        no,
        "the step before the last"
    );
    assert_eq!(kept.check_kept(&[None, Some(8)]), Ok(()));
    // A record that gives nobody a token leaves no name.
    kept.wrote(vec![]);
    assert_eq!(kept.check_kept(&[Some(8)]), no);
    assert_eq!(kept.check_kept(&[None]), Ok(()));
}

/// **A request takes a token on the GPU from its own step in the record right before, and from no
/// other.** Request 0 has its step in record 1 and leaves; request 1 has the slot and its step in
/// record 2, whose pick is the one that is kept. Each lie is refused before anything changes, and
/// the honest launch behind them goes out.
#[test]
fn a_token_of_another_request_or_of_an_older_step_is_refused() {
    let (d, m) = (deployment(), model());
    let (mut o, front) = opened(&d, &m, 2);
    let edges = o.shape().expect("a new session has stopped").edges.to_vec();
    assert_eq!(
        edges,
        [0, 2],
        "the request's own chain, and the feed's edge"
    );
    // What a batched request goes on from on each edge, and whose output it takes.
    let row = |chain: StepName, feed: StepName, take| NamedBatchedRequest {
        batch_index: 0,
        parents: vec![(edges[0], chain), (edges[1], feed)],
        take,
        proposed_tokens: vec![],
        marks: vec![],
    };
    let mut steps = vec![];
    let mut answers = vec![];
    for client in 0..2 {
        answers.push(front.ask(
            Request {
                inputs: vec![u32s("prompt", &[0])],
                params: vec![u32s("max_new", &[3]), u32s("sampling", &[0, 0, 0, 0])],
                rule: RuleIx(0),
            },
            client,
        ));
        let (next, let_in) = o.admit_waiting();
        let root = let_in.requests[0].root;
        if client > 0 {
            let (next, _) = next.update_request_slot(0, RequestSlotUpdate::Leave);
            o = next;
        } else {
            o = next;
        }
        let (next, claimed) = o.update_request_slot(0, RequestSlotUpdate::Claim);
        assert!(claimed, "request {client} has the slot");
        let first = InputSource::Input { root, lo: 0, hi: 1 };
        let (next, sent) = next.submit_plan(1, &[row(root, root, first)], &[0]);
        let sent = sent.unwrap_or_else(|e| panic!("the first step of request {client}: {e:?}"));
        steps.push(sent.steps[0].steps[0]);
        o = next;
    }
    let (gone, own) = (steps[0], steps[1]);
    // Two records may be on their way: the first is taken in, so there is room for one more.
    let (next, seen) = o.wait_for(InvocationId(1));
    seen.unwrap_or_else(|e| panic!("the wait for record 1: {e:?}"));
    o = next;
    let before = o.look().next;
    let fed = |parent| InputSource::FromStep { parent };
    let lies = [
        (
            "another request's token, the edges say its own",
            row(own, own, fed(gone)),
        ),
        (
            "another request's token, and the feed's edge says so",
            row(own, gone, fed(gone)),
        ),
        (
            "another request's step on both edges",
            row(gone, gone, fed(gone)),
        ),
        (
            "the kept token, taken by the other request",
            row(gone, own, fed(own)),
        ),
        (
            "the kept token, and the feed's edge names another step",
            row(own, gone, fed(own)),
        ),
    ];
    // The third is refused as the slot is no more request 0's, the others as the token is not the
    // one of the request's own step.
    let whys = [
        CallRefusal::BadBinding,
        CallRefusal::BadBinding,
        CallRefusal::NotStored,
        CallRefusal::BadBinding,
        CallRefusal::BadBinding,
    ];
    for ((what, lie), why) in lies.into_iter().zip(whys) {
        let (next, sent) = o.submit_plan(1, &[lie], &[0]);
        let said = format!("{:?}", sent.err());
        assert_eq!(said, format!("Some(Refused({why:?}))"), "{what}");
        o = next;
    }
    assert_eq!(o.look().next, before, "nothing was sent");
    // Twin: the request goes on from its own step, the one of the record right before.
    let (o, sent) = o.submit_plan(1, &[row(own, own, fed(own))], &[0]);
    let sent = sent.map(|s| s.invocation);
    assert!(matches!(sent, Ok(InvocationId(3))), "{sent:?}");
    drop((o, answers));
}
