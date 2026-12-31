//! **The real session on the example's deployment**: `CheckedExecution` over the CPU backend,
//! opened, asked for two tokens after the prompt `[1]`, and driven by its public calls: the load, a
//! record that takes in the prompt, a record that takes in the token that came back. A test: it
//! proves nothing.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::{CallErr, SessionNumber, CallRefusal};
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_session::execution_state::names::{
    CompletedInvocations, InvocationId, NamedBatchedRequest, InputSource, StepName,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::data::DeploymentData;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_plan_verifier::verify::verify_deployment;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::{End, Request, StreamItem};
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_witness_one_gpu::data::{deployment, model, LOAD_PLAN};
use coral_witness_one_gpu::linked::{OneLinked as Linked, OneRule as Rule};
use coral_witness_one_gpu::made_kernels::{origins, Example};
use coral_witness_one_gpu::reached::{one_reaches, Given};
use vstd::prelude::Ghost;

#[path = "support/table.rs"]
mod table;
use table::*;

/// The lookup: the token's row of the table.
fn look(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (table, block, to) = (args[0].word, args[1].word, args[2].word);
    let t = u64::from(word(&mem.read(block + 8, 4)?));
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

/// The slots by the number of their first byte.
fn firsts(v: Vec<coral_runtime_plugin::plugin::backend::DevRange>) -> Vec<u64> {
    v.iter().map(|x| x.base_addr() / 256).collect()
}

type Execution<'a> =
    CheckedExecution<'a, RadixCache, Linked, Rule, TableFile, CpuBackend, FillKernel, u64>;

/// The session on the example's deployment, opened; a client's queue has `queue` places.
fn opened(queue: usize, run: impl FnOnce(Execution<'_>, SubmissionSender<u64>)) {
    let (d, m) = (deployment(), model());
    let verified = verify_deployment::<Linked>(&m, &d, &origins(Example::Token))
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
    let table = kernels(&d, pick);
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
    let (homes, of) = place_allocation_ranges(&d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::U32),
        max_request_tokens: 8,
        live: 1,
        queue,
        sizes: PathSizes {
            homes,
            allocation_homes: of,
            limit: 1 << 20,
            tables: vec![],
            stores: (vec![], vec![]),
            depth: 1,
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
    let (o, front, _asked): (Execution<'_>, SubmissionSender<u64>, _) =
        match Execution::open(startup, files, devices, cache, options, seal) {
            Ok(x) => x,
            Err(e) => panic!("the session: {}", refused(&e.0)),
        };
    run(o, front);
}

#[test]
fn the_session_serves_two_tokens() {
    opened(4, two_tokens);
}

/// Two tokens after the prompt `[1]`.
fn two_tokens(o: Execution<'_>, front: SubmissionSender<u64>) {
    let edge = {
        let g = o.shape().expect("a new session has stopped");
        g.edges[usize::try_from(g.chain).expect("small")]
    };
    let mut answer = front.ask(
        Request {
            inputs: vec![u32s("prompt", &[1])],
            // No seed: a request that names one has another word in its settings.
            params: vec![u32s("max_new", &[2]), u32s("sampling", &[0, 0, 0, 0])],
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
    let (mut o, claimed) = o.update_request_slot(0, RequestSlotUpdate::Claim);
    assert!(claimed, "its request slot is free");
    eprintln!("request number {}", name.number);
    let (mut last, mut take) = (root, InputSource::Input { root, lo: 0, hi: 1 });
    for s in 1..3u64 {
        let request = NamedBatchedRequest {
            batch_index: 0,
            parents: vec![(edge, last)],
            take,
            proposed_tokens: vec![],
            marks: vec![],
        };
        let (o1, sent) = o.submit_plan(1, &[request], &[0]);
        let sent = sent.unwrap_or_else(|e| panic!("record {s}: {e:?}"));
        assert_eq!(sent.invocation, InvocationId(s));
        eprintln!(
            "free outboxes while record {s} runs: {:?}",
            o1.look_free_outboxes(0).map(firsts)
        );
        let (o2, seen) = o1.wait_for(InvocationId(s));
        seen.unwrap_or_else(|e| panic!("the wait for record {s}: {e:?}"));
        let (o3, out) = o2.readback(sent.steps[0].reads[0]);
        let out = out.unwrap_or_else(|e| panic!("the output of record {s}: {e:?}"));
        eprintln!(
            "record {s}: waits: {:?}",
            o3.look_output(out).map(|x| (x.0, x.1.shape, x.1.bytes))
        );
        let (o4, handed) = o3.deliver(name, &[out]);
        let handed = handed.unwrap_or_else(|e| panic!("the delivery of record {s}: {e:?}"));
        eprintln!(
            "record {s}: free outboxes after: {:?}",
            o4.look_free_outboxes(0).map(firsts)
        );
        eprintln!(
            "record {s}: output number {}, over {}",
            out.number,
            handed.ended.is_some()
        );
        assert_eq!(handed.ended.is_some(), s == 2);
        last = sent.steps[0].steps[0];
        take = InputSource::Fed {
            readout: out,
            lo: 0,
            hi: 1,
        };
        o = o4;
    }
    let v = o.look();
    assert_eq!(
        v.frame_copies, 0,
        "each record was written in the frame of its plan's last one"
    );
    assert!(
        v.blocks_made.0 > 0 && v.blocks_made.1 == 0,
        "every record was written, none refused: {:?}",
        v.blocks_made
    );
    eprintln!(
        "quiet {} collected {} next {} names {:?} rows {:?} no graph {}",
        v.quiet, v.collected, v.next, v.names, v.devices_and_hosts, v.no_graph
    );
    for (i, h) in v.homes.iter().enumerate() {
        eprintln!(
            "home {i}: {h:?} = slot {} + {}",
            h.first / 256,
            h.first % 256
        );
    }
    for p in 0..v.plan_homes.rows() {
        eprintln!("plan {p}: {:?}", v.plan_homes.row(p));
    }
    let (mut words, mut over) = (vec![], false);
    while let Some(x) = stream.try_read_token().map(|w| w.open().1) {
        match x {
            StreamItem::Chunk(c) => words.push(
                c.data
                    .as_ref()
                    .bytes
                    .iter()
                    .rev()
                    .fold(0i64, |n, b| n << 8 | i64::from(*b)),
            ),
            StreamItem::End(e) => over = matches!(e, End::Done),
        }
    }
    assert_eq!((words, over), (vec![0, 1], true));
    let (o, quiet) = o.poll();
    assert_eq!(
        quiet.ok(),
        Some(CompletedInvocations(3)),
        "a look at nothing: records 1 and 2 are over"
    );
    assert!(o.is_complete(InvocationId(2)) && !o.is_complete(InvocationId(3)));
    let (o, over) = o.try_wait_for(InvocationId(2));
    assert_eq!(over.ok(), Some(true), "a look finds a record that is over");
    let (o, never) = o.try_wait_for(InvocationId(3));
    assert_eq!(
        never.err(),
        Some(CallErr::Refused(CallRefusal::NotLive)),
        "a look for a record that was never sent"
    );
    let (o, over) = o.wait_for(InvocationId(2));
    assert_eq!(over.ok(), Some(()), "a record that is over costs no wait");
    let (o, never) = o.wait_for(InvocationId(3));
    assert_eq!(
        never.err(),
        Some(CallErr::Refused(CallRefusal::NotLive)),
        "a record that was never sent"
    );
    assert!(o.close().0.is_ok(), "the close");
}

/// A client that reads nothing has its queue full after two words. The next record is refused then,
/// after its block was written, as often as it is asked; and once a word was read it goes, over the
/// same block.
#[test]
fn a_record_refused_for_a_full_queue_gives_its_block_back() {
    opened(2, |o, front| {
        let edge = {
            let g = o.shape().expect("a new session has stopped");
            g.edges[usize::try_from(g.chain).expect("small")]
        };
        let mut answer = front.ask(
            Request {
                inputs: vec![u32s("prompt", &[1])],
                params: vec![u32s("max_new", &[4]), u32s("sampling", &[0, 0, 0, 0])],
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
        let (mut o, claimed) = o.update_request_slot(0, RequestSlotUpdate::Claim);
        assert!(claimed, "its request slot is free");
        let mut words = vec![];
        let mut next = || match stream.try_read_token().map(|w| w.open().1) {
            Some(StreamItem::Chunk(c)) => {
                words.push(
                    c.data
                        .as_ref()
                        .bytes
                        .iter()
                        .rev()
                        .fold(0i64, |n, b| n << 8 | i64::from(*b)),
                );
                true
            }
            Some(StreamItem::End(e)) => {
                assert!(matches!(e, End::Done), "the answer broke off");
                false
            }
            None => false,
        };
        let (mut last, mut take) = (root, InputSource::Input { root, lo: 0, hi: 1 });
        for s in 1..5u64 {
            let row = || NamedBatchedRequest {
                batch_index: 0,
                parents: vec![(edge, last)],
                take,
                proposed_tokens: vec![],
                marks: vec![],
            };
            if s == 3 {
                for _ in 0..2 {
                    let (o1, said) = o.submit_plan(1, &[row()], &[0]);
                    assert!(
                        matches!(said, Err(CallErr::Refused(CallRefusal::Full))),
                        "record {s} has no place for its word: {:?}",
                        said.as_ref().map(|x| x.invocation)
                    );
                    let (home, all) = o1.look().blocks_home;
                    assert!(
                        home == all && all > 0,
                        "a refused record kept its plan's block: {home} of {all}"
                    );
                    o = o1;
                }
                // A read takes all that waits, so both places are free.
                assert!(next(), "a word waits");
            }
            let (o1, sent) = o.submit_plan(1, &[row()], &[0]);
            let sent = sent.unwrap_or_else(|e| panic!("record {s}: {e:?}"));
            assert_eq!(
                sent.invocation,
                InvocationId(s),
                "a refused record has no number"
            );
            let (home, all) = o1.look().blocks_home;
            assert_eq!(
                home, all,
                "the block is back once every host fill has read it"
            );
            let (o2, seen) = o1.wait_for(InvocationId(s));
            seen.unwrap_or_else(|e| panic!("the wait for record {s}: {e:?}"));
            let (o3, out) = o2.readback(sent.steps[0].reads[0]);
            let out = out.unwrap_or_else(|e| panic!("the output of record {s}: {e:?}"));
            let (o4, handed) = o3.deliver(name, &[out]);
            handed.unwrap_or_else(|e| panic!("the delivery of record {s}: {e:?}"));
            last = sent.steps[0].steps[0];
            take = InputSource::Fed {
                readout: out,
                lo: 0,
                hi: 1,
            };
            o = o4;
        }
        while next() {}
        assert_eq!(words, vec![0, 1, 0, 1]);
        assert!(o.close().0.is_ok(), "the close");
    });
}

/// What `one_reaches` answers with this kernel and this prompt, over the CPU backend.
fn reaches(sampler: CpuKernel, prompt: u32) -> bool {
    let d = deployment();
    let (file, pin) = checkpoint();
    let (files, pins) = (vec![file], [pin]);
    let ranges = CpuRanges {
        host_first: 32 * 256,
        host_size: 1 << 16,
        dev_first: 16 * 256,
        dev_size: 1 << 16,
    };
    let table = kernels(&d, sampler);
    let openers = vec![AtDevice {
        device_id: 1,
        home: 0,
        opener: CpuOpener {
            number: 0,
            table,
            ranges,
        },
    }];
    let (homes, of) = place_allocation_ranges(&d).unwrap_or_else(|e| panic!("the homes: {e:?}"));
    let options = SessionOptions {
        remembered_aux_inputs: 16,
        session: SessionNumber::next().expect("a session number"),
        codec: TensorCodec::Int(WordKindData::U32),
        max_request_tokens: 8,
        live: 1,
        queue: 4,
        sizes: PathSizes {
            homes,
            allocation_homes: of,
            limit: 1 << 20,
            tables: vec![],
            stores: (vec![], vec![]),
            depth: 1,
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
    let ask = Request {
        inputs: vec![u32s("prompt", &[prompt])],
        params: vec![u32s("max_new", &[2]), u32s("sampling", &[0, 0, 0, 0])],
        rule: RuleIx(0),
    };
    one_reaches::<RadixCache, TableFile, CpuBackend, CpuOpener>(
        Given {
            origins: &origins(Example::Token),
            files: (files, &pins),
        },
        openers,
        cache,
        options,
        ask,
    )
}

/// The other number of the table's row: record 1 gives the word 1.
fn pick_other(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    pick(grid, block, args, mem)?;
    let was = i64::from_le_bytes(
        mem.read(args[2].word, 8)?
            .as_slice()
            .try_into()
            .expect("8 bytes"),
    );
    mem.write(args[2].word, &(1 - was).to_le_bytes())
}

#[test]
fn a_real_session_reaches_the_examples_state() {
    assert!(reaches(pick, 1));
}

#[test]
fn a_session_with_other_tokens_is_not_the_examples() {
    assert!(!reaches(pick_other, 1), "the kernel gives other words");
    assert!(!reaches(pick, 0), "the client sent another word");
}
