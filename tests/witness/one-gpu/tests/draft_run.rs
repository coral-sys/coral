//! **The real session with a draft token**: `CheckedExecution` over the CPU backend on the
//! deployment of `draft`, whose step rule judges draft tokens. Client A asks for three tokens after
//! the prompt `[1]`, client B for one or two after `[0]`, so that each record has two steps, as
//! many as the deployment has room for. Record 2 takes A's token 0 and a draft token of the token
//! behind it, which is 1. If the draft token is 0, the session rejects it, and record 3 goes on
//! from the kept step, at the position of the rejected one. If it is 1, A gets two tokens at once.
//! The tokens of both clients are the same as without a draft token. A test: it proves nothing.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test: a broken setup must stop it"
)]
use coral_simulated_backend::backend::{CpuBackend, CpuOpener, CpuRanges};
use coral_runtime_execution::session::control::intake::SubmissionSender;
use coral_runtime_execution::session::control::SessionNumber;
use coral_runtime_execution::session::startup::{VerifiedStartup, Sources};
use coral_runtime_execution::session::startup_rows::seal_of;
use coral_runtime_execution::session::path::open::PathSizes;
use coral_runtime_execution::session::path::place::place_allocation_ranges;
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_runtime_session::execution_state::calls::SessionOptions;
use coral_runtime_session::execution_state::names::{
    InvocationId, NamedBatchedRequest, InputSource, ReqName, StepName,
};
use coral_runtime_session::execution_state::checked_execution::CheckedExecution;
use coral_runtime_session::execution_state::several::MultiGpuLimits;
use coral_runtime_session::execution_state::request_slots::RequestSlotUpdate;
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::refusal::{Refusal, Rule as Check};
use coral_plan_verifier::verify::{verify_deployment, verify_plan};
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_plugin::plugin::open::{AtDevice, OpenedDevices};
use coral_runtime_plugin::plugin::{End, Request, StreamItem};
use coral_runtime_execution::session::control::Stream;
use coral_spec::model::value::{RuleIx, TensorCodec, WordKindData};
use coral_witness_one_gpu::draft::data::{deployment, model, LOAD_PLAN};
use coral_witness_one_gpu::draft::linked::{OneLinked as Linked, OneRule as Rule};
use coral_witness_one_gpu::made_kernels::{origins, Example};
use coral_witness_one_gpu::draft::opens::one_opens;
use coral_witness_one_gpu::draft::reached as refused_run;
use coral_witness_one_gpu::draft::size::{ROWS, TOKEN_AT};
use vstd::prelude::Ghost;

#[path = "support/table.rs"]
mod table;
use table::*;

/// The lookup, for both rows: each token's row of the table.
fn look(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (table, block, to) = (args[0].word, args[1].word, args[2].word);
    eprintln!(
        "block {:?}",
        mem.read(block, 80)?.chunks(4).map(word).collect::<Vec<_>>()
    );
    for i in 0..ROWS as u64 {
        let t = u64::from(word(&mem.read(block + TOKEN_AT as u64 + 4 * i, 4)?));
        let row = mem.read(table + 8 * t, 8)?.to_vec();
        mem.write(to + 8 * i, &row)?;
    }
    Ok(())
}

/// The sampler, for both rows: the place of the row's larger number.
fn pick(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (logits, to) = (args[0].word, args[2].word);
    for i in 0..ROWS as u64 {
        let (a, b) = (
            word(&mem.read(logits + 8 * i, 4)?),
            word(&mem.read(logits + 8 * i + 4, 4)?),
        );
        mem.write(to + 8 * i, &i64::from(b > a).to_le_bytes())?;
    }
    Ok(())
}

type Execution<'a> =
    CheckedExecution<'a, RadixCache, Linked, Rule, TableFile, CpuBackend, FillKernel, u64>;

/// A client of the test: what it asked, and where its request stands.
struct Client {
    /// Its request.
    name: ReqName,
    /// The step that its next one goes on from.
    last: StepName,
    /// What its next step takes in.
    take: InputSource,
    /// Its answer.
    stream: Stream<u64>,
    over: bool,
}

/// The words of each chunk that a client got, and whether its answer ended.
type Heard = (Vec<Vec<u32>>, bool);

fn asks(prompt: u32, words: u32) -> Request {
    Request {
        inputs: vec![u32s("prompt", &[prompt])],
        params: vec![u32s("max_new", &[words]), u32s("sampling", &[0, 0, 0, 0])],
        rule: RuleIx(0),
    }
}

/// What two clients hear, and how many records it took. A asks for three tokens after the prompt
/// `[1]`, B for `words` after `[0]`. Record 1 takes both prompts in. Record 2 takes the token of A
/// alone, with the draft token `draft`. Any record behind it takes the last token of each that goes
/// on.
fn told(words: u32, draft: u32) -> (Heard, Heard, u64) {
    let (d, m) = (deployment(), model());
    let verified = verify_deployment::<Linked>(&m, &d, &origins(Example::Draft))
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
    let [a, b] = digests(&d);
    let table = KernelTable::new(vec![(a, look as CpuKernel), (b, pick)]).expect("two kernels");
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
        live: 2,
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
        request_slots: 2,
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
    let edge = {
        let g = o.shape().expect("a new session has stopped");
        g.edges[usize::try_from(g.chain).expect("small")]
    };
    let answers = [front.ask(asks(1, 3), 0), front.ask(asks(0, words), 0)];
    let (mut o, let_in) = o.admit_waiting();
    assert_eq!(let_in.requests.len(), 2, "both are let in at once");
    let mut clients: Vec<Client> = answers
        .into_iter()
        .zip(&let_in.requests)
        .map(|(mut answer, r)| {
            let stream = answer
                .take()
                .expect("an answer")
                .unwrap_or_else(|_| panic!("the request was refused"));
            let name = o.request_of(r.root).expect("the root's request");
            Client {
                name,
                last: r.root,
                take: InputSource::Input {
                    root: r.root,
                    lo: 0,
                    hi: 1,
                },
                stream,
                over: false,
            }
        })
        .collect();
    eprintln!(
        "the requests' numbers {:?}",
        clients.iter().map(|c| c.name.number).collect::<Vec<_>>()
    );
    for request_slot in 0..2 {
        let (o1, claimed) = o.update_request_slot(request_slot, RequestSlotUpdate::Claim);
        assert!(claimed, "request slot {request_slot} is free");
        o = o1;
    }
    let mut records = 0;
    while clients.iter().any(|c| !c.over) {
        let going: Vec<usize> = (0..2)
            .filter(|i| !clients[*i].over && (records != 1 || *i == 0))
            .collect();
        let row = |(at, i): (usize, &usize)| {
            let proposed_tokens = if records == 1 { vec![draft] } else { vec![] };
            NamedBatchedRequest {
                batch_index: at as u32,
                parents: vec![(edge, clients[*i].last)],
                take: clients[*i].take,
                marks: (0..proposed_tokens.len() as u32).collect(),
                proposed_tokens,
            }
        };
        let requests: Vec<NamedBatchedRequest> = going.iter().enumerate().map(row).collect();
        let request_slots: Vec<u16> = going.iter().map(|i| *i as u16).collect();
        let (o1, sent) = o.submit_plan(1, &requests, &request_slots);
        let sent = sent.unwrap_or_else(|e| panic!("record {}: {e:?}", records + 1));
        records = sent.invocation.0;
        eprintln!(
            "record {records}: steps a row {:?}, free outboxes {:?}",
            sent.steps.iter().map(|s| s.steps.len()).collect::<Vec<_>>(),
            o1.look_free_outboxes(0).map(firsts)
        );
        let (o2, seen) = o1.wait_for(InvocationId(records));
        seen.unwrap_or_else(|e| panic!("the wait for record {records}: {e:?}"));
        o = o2;
        for (i, added) in going.iter().zip(&sent.steps) {
            let mut outs = vec![];
            for read in &added.reads {
                let (o3, out) = o.readback(*read);
                let out = out.unwrap_or_else(|e| panic!("an output of record {records}: {e:?}"));
                eprintln!(
                    "  client {i}: output {} waits, {:?}",
                    out.number,
                    o3.look_output(out).map(|x| (x.0, x.1.shape, x.1.bytes))
                );
                outs.push(out);
                o = o3;
            }
            let (o4, handed) = o.deliver(clients[*i].name, &outs);
            let handed =
                handed.unwrap_or_else(|e| panic!("the delivery of record {records}: {e:?}"));
            eprintln!(
                "  client {i} goes on from {:?}, over {}, free outboxes {:?}",
                handed.next,
                handed.ended.is_some(),
                o4.look_free_outboxes(0).map(firsts)
            );
            let kept = handed.next.last().map_or(outs.len() - 1, |n| *n as usize);
            let c = &mut clients[*i];
            (c.last, c.take, c.over) = (
                added.steps[kept],
                InputSource::Fed {
                    readout: outs[kept],
                    lo: 0,
                    hi: 1,
                },
                handed.ended.is_some(),
            );
            // Behind a rejected draft token the request slot stands at the last step that was kept.
            let (o5, stands) = o4.update_request_slot(*i, RequestSlotUpdate::Stays(kept + 1));
            assert!(
                stands,
                "client {i}: {} of {} steps stay",
                kept + 1,
                added.steps.len()
            );
            o = o5;
        }
    }
    let v = o.look();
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
    let mut heard = clients.into_iter().map(|mut c| {
        let (mut chunks, mut over) = (vec![], false);
        while let Some(x) = c.stream.try_read_token().map(|w| w.open().1) {
            match x {
                StreamItem::Chunk(x) => {
                    eprintln!(
                        "a chunk: shape {:?}, bytes {:?}",
                        x.data.as_ref().shape,
                        x.data.as_ref().bytes
                    );
                    chunks.push(x.data.as_ref().bytes.chunks(4).map(word).collect());
                }
                StreamItem::End(e) => over = matches!(e, End::Done),
            }
        }
        (chunks, over)
    });
    let (a, b) = (heard.next().expect("A"), heard.next().expect("B"));
    assert!(o.close().0.is_ok(), "the close");
    (a, b, records)
}

/// The slots by the number of their first byte.
fn firsts(v: Vec<coral_runtime_plugin::plugin::backend::DevRange>) -> Vec<u64> {
    v.iter().map(|x| x.base_addr() / 256).collect()
}

/// These words, one a chunk, and the end.
fn one_by_one(words: &[u32]) -> Heard {
    (words.iter().map(|w| vec![*w]).collect(), true)
}

/// **The rejected draft token is in nobody's answer**: the draft token of record 2 is 0 where the
/// token is 1, and record 3 goes on from the kept step. A gets 0, 1, 0 and B its own tokens 1, 0.
#[test]
fn a_rejected_draft_token_changes_no_token() {
    assert_eq!(told(2, 0), (one_by_one(&[0, 1, 0]), one_by_one(&[1, 0]), 3));
}

/// A matching draft token counts: A gets the same tokens in one record less, the last two in one
/// chunk.
#[test]
fn a_matching_draft_token_gives_a_token() {
    assert_eq!(
        told(1, 1),
        ((vec![vec![0], vec![1, 0]], true), one_by_one(&[1]), 2)
    );
}

/// The proved function that runs the plan verifier, the check of the kernels and verified startup
/// says that they accept the deployment, and refuses it for want of an origin of either kernel.
#[test]
fn the_deployment_with_a_draft_token_opens() {
    let own = origins(Example::Draft);
    let (file, pin) = checkpoint();
    let (files, pins) = ([file], [pin]);
    assert!(one_opens::<TableFile, CpuBackend>(&own, &files, &pins));
    for kernel in 0..own.len() {
        let mut less = origins(Example::Draft);
        let had = less[kernel].take().is_some();
        assert_eq!(
            one_opens::<TableFile, CpuBackend>(&less, &files, &pins),
            !had,
            "without the origin of contract {kernel}"
        );
    }
}

/// One change of the deployment.
type Change = fn(&mut DeploymentData);

/// Each change that leaves no room for the second step is refused by the plan verifier, by the rule
/// that it breaks.
#[test]
fn a_deployment_without_room_for_the_draft_token_is_refused() {
    let changes: [(&str, Check, Change); 4] = [
        ("a third step", Check::Devices, |d| {
            d.plans[1].frame.params[0].1 = 3
        }),
        ("an outbox of one token", Check::Devices, |d| {
            d.plans[1].frame.allocs[5].tiles[0].constant = 8
        }),
        (
            "a second token where the settings begin",
            Check::ReachingDefs,
            |d| {
                for port in &mut d.contracts[4].inputs[..1] {
                    port.view.cells[0].offset.linear.constant += 4;
                }
            },
        ),
        ("a copy that brings one token back", Check::Devices, |d| {
            let e = &mut d.contracts[6].events[0];
            e.writes[0].bounds[0].constant = 1;
        }),
    ];
    let mut wrong = vec![];
    for (what, rule, change) in changes {
        let mut d = deployment();
        change(&mut d);
        let refused = verify_plan::<Linked>(&model(), &d).err();
        if !matches!(&refused, Some(Refusal::Failed { rule: r, .. }) if *r == rule) {
            wrong.push(format!("{what}: {refused:?}"));
        }
    }
    assert!(wrong.is_empty(), "{wrong:#?}");
}

/// What the checked function of the run with a rejected draft token answers with this sampler and
/// these prompts of A and B, over the CPU backend: whether a real session reached the run's state.
fn reaches(sampler: CpuKernel, prompts: (u32, u32)) -> bool {
    let d = deployment();
    let (file, pin) = checkpoint();
    let (files, pins) = (vec![file], [pin]);
    let ranges = CpuRanges {
        host_first: 32 * 256,
        host_size: 1 << 16,
        dev_first: 16 * 256,
        dev_size: 1 << 16,
    };
    let [a, b] = digests(&d);
    let table = KernelTable::new(vec![(a, look as CpuKernel), (b, sampler)]).expect("two kernels");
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
        live: 2,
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
        request_slots: 2,
        multi_gpu_limits: MultiGpuLimits {
            depth: 1,
            feed: false,
        },
        retained_steps_by_store: Vec::new(),
    };
    let Ok(cache) = RadixConfig::try_new(16, 4) else {
        panic!("the policy's sizes")
    };
    refused_run::one_reaches::<RadixCache, TableFile, CpuBackend, CpuOpener>(
        refused_run::Given {
            origins: &origins(Example::Draft),
            files: (files, &pins),
        },
        openers,
        cache,
        options,
        (asks(prompts.0, 3), asks(prompts.1, 2)),
    )
}

/// The other number of each row: another token, so the draft token matches where the run's does
/// not.
fn pick_other(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    pick(grid, block, args, mem)?;
    for i in 0..ROWS as u64 {
        let was = i64::from(word(&mem.read(args[2].word + 8 * i, 4)?));
        mem.write(args[2].word + 8 * i, &(1 - was).to_le_bytes())?;
    }
    Ok(())
}

/// **A real session of two clients reaches the state of the run with a rejected draft token**: the
/// checked function says so of the one that it drove itself.
#[test]
fn a_real_session_reaches_the_run_with_a_rejected_draft_token() {
    assert!(reaches(pick, (1, 0)));
}

/// It says no of a session whose kernel gives other words, and of one whose clients sent each
/// other's prompt.
#[test]
fn a_session_with_other_tokens_is_not_the_run() {
    assert!(!reaches(pick_other, (1, 0)), "the kernel gives other words");
    assert!(!reaches(pick, (0, 1)), "the clients sent other words");
}
