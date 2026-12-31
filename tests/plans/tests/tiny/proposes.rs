//! `verify_plan` on a plan whose calls only propose (`coral_plan_dataflow::proposals`), beside the
//! paged plans of the two-layer model. The one here is made by hand from a serving plan: the same
//! calls on the same buffers, with every value taken out. A builder's are in `drafter`. Its tokens
//! come back to the host as a serving plan's do, by a copy and the host's read, though no fact
//! names them; what opens of that read is asked here too.
use coral_simulated_backend::backend::CpuBackend;
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::homes::slots::check_staged;
use coral_runtime_execution::session::opened_plans::pages::{check_page_facts, reads_pool};
use coral_runtime_execution::session::opened_plans::{check_orders, check_readbacks, OpenRefusal};
use coral_runtime_table_checks::staged_facts::copy_chains::CopyChains;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::batch::{Batch, BatchEntry, OutputSteps};
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::opened::open_plan;
use coral_runtime_table_checks::staged_facts::record_cells::CellCause;
use coral_runtime_table_checks::staged_facts::record_check::plain::{
    build_plain, PlainFault, ProposingInvocation,
};
use coral_runtime_table_checks::staged_facts::record_check::plain_pages::{
    PassPositions, PassInputs, PassFault,
};
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::record_uploads::{
    open_uploads, BlockUpload, BlockUploads, FactFrom, UploadFault,
};
use coral_runtime_table_checks::staged_facts::record_writer::plain::{
    check_facts_placed, open_plain_writer, PlainRun, ProposingPlanWriter,
};
use coral_runtime_table_checks::staged_facts::record_writer::{
    open_block_writer, CellsWritePlan, WriteFault, WriterFault,
};
use coral_runtime_table_checks::staged_facts::table_words::TableShape;
use coral_runtime_table_checks::staged_facts::{FactCause, FactScratch};
use coral_runtime_runner::host_units::{host_units, HostRefusal, HostWork, PlanRead, HostReadContent};
use coral_runtime_runner::runner::plan_events::events_of;
use coral_runtime_runner::runner::plan_events::work::plan_work;
use coral_format_tensor::numeric::{Bf16, F32, I32, I64, U32};
use coral_kernel_host::fill::FillKernel;
use coral_plan_ir::data::{
    kind_width, AffineData, AllocData, ArgData, AssertData, BufferData, DeploymentData,
    DeviceKindData, LaunchData, LinearData, PlanData, SrcData, VarData, WordData,
};
use coral_plan_ir::ids::{BufferIx, ContractIx, ParamIx, UnitIx};
use coral_graph_ir::list;
use coral_plan_ir::plugin::library::formats;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::copy::host::pair_of;
use coral_plan_devices::host_reads::OTHER_WORK;
use coral_plan_dataflow::values_src::CAUSE_NO_SOURCE;
use coral_plan_dataflow::proposals::{proposes_x, CAUSE_PROPOSAL_WRITES};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::output_fact::output_fact;
use coral_plan_verifier::verify::verify_plan;
use coral_test_plans::tiny::model;
use coral_test_plans::tiny::paged::{build_paged, Linked, Operators, CLASSES, PAGES};
use coral_spec::model::value::WordKindData;
use std::collections::BTreeSet;
use vstd::prelude::Ghost;

type Codecs = list![Bf16, F32, I32, I64, U32];

/// The first plan's unit that keeps the first layer's keys and values (as in `accepted`).
pub(super) const STORE: usize = 14;

fn refusal(d: &DeploymentData) -> Option<Refusal> {
    verify_plan::<Linked>(&model_of(model().expect("model").data), d).err()
}

/// The paged plans, and after them the first `units` units of plan 0 without a value: their
/// contracts say only which bytes the calls read and write, and the plan's facts are the integer
/// ones. `back`: with plan 0's copy of its words to the host and the host's read of them.
pub(super) fn with_proposing(units: usize, back: bool) -> DeploymentData {
    let mut d = build_paged().expect("plans").deployment;
    let mut p = d.plans[0].clone();
    let (copy, read) = tokens_back(&d, 0);
    p.units.truncate(units);
    if back {
        p.units
            .extend([copy, read].map(|u| d.plans[0].units[u].clone()));
        p.units[units].waits.clear();
        p.units[units + 1].waits = vec![UnitIx(units as u64)];
    }
    p.hints.clear();
    let mut kept = vec![];
    let mut place = vec![];
    for f in std::mem::take(&mut p.entry) {
        place.push(kept.len() as u64);
        if !matches!(f, AssertData::Stores { .. }) {
            kept.push(f);
        }
    }
    p.entry = kept;
    let moved = |s: &mut SrcData| {
        if let SrcData::Entry(x) = s {
            *x = place[*x as usize];
        }
    };
    let ends: Vec<_> = std::mem::take(&mut p.exit)
        .into_iter()
        .zip(std::mem::take(&mut p.exit_srcs))
        .collect();
    for (f, mut s) in ends
        .into_iter()
        .filter(|(f, _)| !matches!(f, AssertData::Stores { .. }))
    {
        moved(&mut s);
        assert!(
            !matches!(s, SrcData::Post { unit, .. } if unit >= units as u64),
            "a fact of a unit left out"
        );
        p.exit.push(f);
        p.exit_srcs.push(s);
    }
    for u in &mut p.units {
        let mut k = d.contracts[u.contract.0 as usize].clone();
        k.items.linear.constant = 1;
        k.items.linear.terms.clear();
        k.inputs.clear();
        k.body.clear();
        k.outputs.clear();
        u.contract = ContractIx(d.contracts.len() as u64);
        d.contracts.push(k);
        let b = &mut u.binding;
        b.body_nodes.clear();
        b.inputs.clear();
        b.outputs.clear();
        for key in [&mut b.item_group, &mut b.item_index] {
            key.linear.constant = 0;
            key.linear.terms.clear();
            key.words.clear();
        }
        u.int_srcs
            .iter_mut()
            .flat_map(|e| &mut e.srcs)
            .for_each(moved);
    }
    only_asked(&mut p, &mut d);
    d.plans.push(p);
    d
}

fn is_host(d: &DeploymentData, row: u64) -> bool {
    matches!(d.devices[row as usize].kind, DeviceKindData::Host)
}

/// The unit of plan `q` that copies its tokens to the host, and the unit after it that reads them
/// there.
fn tokens_back(d: &DeploymentData, q: usize) -> (usize, usize) {
    let reads = plan_work(d, q).expect("the plan's work").0;
    let [(read, HostReadContent::Fact(_))] = reads[..] else {
        panic!("one read of a fact: {reads:?}")
    };
    let launch = |u: usize| -> &LaunchData {
        &d.contracts[d.plans[q].units[u].contract.0 as usize].events[0].launches[0]
    };
    let to = Some(launch(read).device);
    (
        (0..read)
            .rfind(|u| launch(*u).peer == to)
            .expect("a copy to the reader's row"),
        read,
    )
}

/// The host's reads of plan `q`, each with what it reads, as verified startup lists them; or the
/// first refusal.
fn opened_reads(d: &DeploymentData, q: usize) -> Result<Vec<PlanRead>, HostRefusal> {
    let mut reads = vec![];
    for h in (0..d.devices.len() as u64).filter(|h| is_host(d, *h)) {
        let hu = host_units::<Operators, Codecs, CpuBackend, (), _>(&FillKernel, d, q, h)?;
        let read = |u| {
            if let Some(HostWork::Read(x)) = hu.work(u) {
                Some((u, x))
            } else {
                None
            }
        };
        reads.extend((0..d.plans[q].units.len()).filter_map(read));
    }
    Ok(reads)
}

/// Its tokens go to the host, and nothing says what they mean.
#[test]
fn the_tokens_of_a_proposal_come_back_as_bytes() {
    let d = with_proposing(STORE, true);
    let q = d.plans.len() - 1;
    assert!(proposes_x(&d, q, &mut 0));
    assert_eq!(refusal(&d), None);
    // Verified startup runs the read like any other, under no fact's number, and the copy takes an
    // outbox of its own.
    let reads = opened_reads(&d, q).expect("the host units");
    assert_eq!(reads, [(STORE + 1, HostReadContent::Bytes)]);
    let events = events_of(&d, q, &reads).expect("the events");
    assert_eq!(check_orders(&d, q, &reads), Ok(()));
    assert_eq!(check_readbacks(&d, q, &reads, &events, false), Ok(()));
    assert!(check_staged(&d.plans[q], &events.events).is_ok());
    // No place of an output, for any node of the graph: that is what a told token is taken from.
    assert!((0..d.reference_graph.lens.len() as u64)
        .all(|node| output_fact(&d, q, node, &mut 0).is_none()));
    assert!((0..d.reference_graph.lens.len() as u64)
        .any(|node| output_fact(&d, 0, node, &mut 0).is_some()));
}

/// The same copy and read in the serving plan, whose fact of the words is gone: refused.
#[test]
fn a_serving_plan_reads_no_tokens_that_it_does_not_state() {
    let mut d = with_proposing(STORE, true);
    let (_, read) = tokens_back(&d, 0);
    let host = |d: &DeploymentData, f: &AssertData| {
        let AssertData::Stores { view, .. } = f else {
            return false;
        };
        let frame = &d.plans[0].frame;
        view.cells.iter().any(|c| {
            is_host(
                d,
                frame.allocs[frame.buffers[c.buffer.0 as usize].alloc as usize].device,
            )
        })
    };
    let x = d.plans[0]
        .exit
        .iter()
        .position(|f| host(&d, f))
        .expect("the fact of the words");
    d.plans[0].exit.remove(x);
    d.plans[0].exit_srcs.remove(x);
    assert_eq!(
        opened_reads(&d, 0),
        Err(HostRefusal::NoHostKernel { unit: read })
    );
    let refused = refusal(&d);
    let site = Some(UnitIx(read as u64));
    assert!(
        matches!(&refused, Some(Refusal::Failed { rule: Rule::Devices, cause: OTHER_WORK, site: s, .. }) if s.plan == Some(0) && s.unit == site),
        "{refused:?}"
    );
}

/// A proposing plan that also states its tokens, as the serving plan does: it is no such plan any
/// more, and nothing it runs gives that fact.
#[test]
fn a_proposal_that_states_its_tokens_is_refused() {
    let mut d = with_proposing(STORE, true);
    let q = d.plans.len() - 1;
    let HostReadContent::Fact(x) = plan_work(&d, 0).expect("the plan's work").0[0].1 else {
        panic!("a fact")
    };
    let (fact, mut from) = (d.plans[0].exit[x].clone(), d.plans[0].exit_srcs[x].clone());
    if let SrcData::Post { unit, .. } = &mut from {
        *unit = STORE as u64;
    }
    d.plans[q].exit.push(fact);
    d.plans[q].exit_srcs.push(from);
    assert!(!proposes_x(&d, q, &mut 0));
    let refused = refusal(&d);
    // Its copy claims no output, so no unit leaves what the fact states.
    assert!(
        matches!(&refused, Some(Refusal::Failed { rule: Rule::ReachingDefs, cause: CAUSE_NO_SOURCE, site, .. }) if site.plan == Some(q as u64)),
        "{refused:?}"
    );
}

/// A value stated anywhere at the plan's end, on a GPU too, takes the read of its tokens away at
/// verified startup: bytes that no fact names and an output are never of one plan.
#[test]
fn a_plan_that_states_any_value_reads_no_bytes() {
    let mut d = with_proposing(STORE, true);
    let q = d.plans.len() - 1;
    assert_eq!(
        opened_reads(&d, q),
        Ok(vec![(STORE + 1, HostReadContent::Bytes)])
    );
    let HostReadContent::Fact(words) = plan_work(&d, 0).expect("the plan's work").0[0].1 else {
        panic!("a fact")
    };
    let value = |(x, f): (usize, &AssertData)| x != words && matches!(f, AssertData::Stores { .. });
    let fact = d.plans[0]
        .exit
        .iter()
        .enumerate()
        .find(|f| value(*f))
        .expect("a value on a GPU")
        .1
        .clone();
    d.plans[q].exit.push(fact);
    d.plans[q].exit_srcs.push(SrcData::Args);
    assert_eq!(
        opened_reads(&d, q),
        Err(HostRefusal::NoHostKernel { unit: STORE + 1 })
    );
}

/// Each copy of `p` from the host states the word equality, and of the other facts those alone that
/// some call of `p` or its end takes. The copy of the serving plan states those of the calls left
/// out too, such as the cache write's.
fn only_asked(p: &mut PlanData, d: &mut DeploymentData) {
    for u in 0..p.units.len() {
        let e = &mut d.contracts[p.units[u].contract.0 as usize].events[0];
        if e.launches[0].peer.is_none() {
            continue;
        }
        let of_unit = |s: &SrcData| match s {
            SrcData::Post {
                unit,
                event: 0,
                index,
            } if *unit == u as u64 => Some(*index),
            _ => None,
        };
        let taken = p
            .units
            .iter()
            .flat_map(|x| &x.int_srcs)
            .flat_map(|x| &x.srcs)
            .chain(&p.exit_srcs);
        let taken: BTreeSet<u64> = taken.filter_map(of_unit).collect();
        let mut place = vec![];
        let mut kept = vec![];
        for (i, f) in std::mem::take(&mut e.int_post).into_iter().enumerate() {
            place.push(kept.len() as u64);
            if taken.contains(&(i as u64)) || pair_of(&f).is_some() {
                kept.push(f);
            }
        }
        e.int_post = kept;
        for s in p
            .units
            .iter_mut()
            .flat_map(|x| &mut x.int_srcs)
            .flat_map(|x| &mut x.srcs)
            .chain(&mut p.exit_srcs)
        {
            if let Some(i) = of_unit(s) {
                *s = SrcData::Post {
                    unit: u as u64,
                    event: 0,
                    index: place[i as usize],
                };
            }
        }
    }
}

/// It reads the weights and writes buffers that no plan finds at its start.
#[test]
fn verify_plan_accepts_calls_that_only_propose() {
    let d = with_proposing(STORE, false);
    let kinds: Vec<bool> = (0..d.plans.len())
        .map(|q| proposes_x(&d, q, &mut 0))
        .collect();
    assert_eq!(kinds.iter().rposition(|k| *k), Some(d.plans.len() - 1));
    assert_eq!(
        kinds.iter().filter(|k| **k).count(),
        1,
        "no plan of the builder's is of this kind"
    );
    assert_eq!(refusal(&d), None);
}

/// With one unit more it stores into the pages that the serving plans read.
#[test]
fn verify_plan_refuses_a_proposal_that_writes_the_pages() {
    let refused = refusal(&with_proposing(STORE + 1, false));
    assert!(
        matches!(
            &refused,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                cause: CAUSE_PROPOSAL_WRITES,
                ..
            })
        ),
        "{refused:?}"
    );
}

/// The plan with the unit that keeps keys and values, which it keeps in buffers of its own, as
/// large as the pages of the serving plans.
fn with_own_pages() -> DeploymentData {
    let mut d = with_proposing(STORE + 1, false);
    let q = d.plans.len() - 1;
    let most = d
        .plans
        .iter()
        .map(|p| p.frame.allocs.len())
        .max()
        .expect("plans");
    let k = &mut d.contracts[d.plans[q].units[STORE].contract.0 as usize].events[0];
    let theirs: BTreeSet<u64> = k
        .writes
        .iter()
        .flat_map(|v| &v.cells)
        .map(|c| c.buffer.0)
        .collect();
    assert!(!theirs.is_empty(), "the unit writes");
    let f = &mut d.plans[q].frame;
    for b in theirs {
        let AllocData { device, tiles } = f.allocs[f.buffers[b as usize].alloc as usize].clone();
        // No plan has an allocation of this number.
        f.allocs.resize(
            f.allocs.len().max(most),
            AllocData {
                device,
                tiles: tiles.clone(),
            },
        );
        let own = BufferIx(f.buffers.len() as u64);
        f.buffers.push(BufferData {
            alloc: f.allocs.len() as u64,
            ..f.buffers[b as usize].clone()
        });
        f.allocs.push(AllocData { device, tiles });
        let views = k.reads.iter_mut().chain(&mut k.writes);
        let cells = views
            .flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units))
            .map(|c| &mut c.buffer);
        let args = k
            .launches
            .iter_mut()
            .flat_map(|l| &mut l.args)
            .filter_map(|a| match a {
                ArgData::Ptr { buffer, .. } => Some(buffer),
                ArgData::Scalar { .. } | ArgData::Null => None,
            });
        cells
            .chain(args)
            .filter(|x| x.0 == b)
            .for_each(|x| *x = own);
    }
    d
}

/// In pages of its own it may keep its rows: nothing that a serving plan finds lies there.
#[test]
fn verify_plan_accepts_a_proposal_that_keeps_rows_of_its_own() {
    let d = with_own_pages();
    assert!(proposes_x(&d, d.plans.len() - 1, &mut 0));
    assert_eq!(refusal(&d), None);
}

/// The tiny model's block table, as the engine opens it.
fn tiny_table() -> TableShape {
    TableShape {
        buffers: vec![BufferIx(0)],
        rows: CLASSES[0].requests as usize,
        width: 16,
    }
}

/// Plan `q`, opened up to its writer: where its block goes, its uploads, and the writer of plain
/// words, or why it has none.
type Opened = (
    InvocationPlaces,
    Vec<BlockUpload>,
    Result<ProposingPlanWriter, WriterFault>,
);

fn opened(d: &DeploymentData, q: usize) -> Opened {
    opened_with(d, q, &tiny_table())
}

fn opened_with(d: &DeploymentData, q: usize, table: &TableShape) -> Opened {
    let places = open_places(d, q, &mut 0).expect("places");
    let uploads =
        open_uploads(d, q, &places, &mut CopyChains::of_plan(d, q), &mut 0).expect("uploads");
    let w = open_plain_writer(
        d,
        q,
        &places,
        &uploads,
        token_links_exec(&d.policy.decode[0].attributes).input_node,
        false,
        &mut 0,
    );
    let w = w.and_then(|w| check_facts_placed(&uploads, table).map(|()| w));
    (places, uploads, w)
}

/// Judges the block of these words, a run each, for a record of plan `q` with these parameters: its
/// bytes, or why it is not staged.
fn judged(
    d: &DeploymentData,
    q: usize,
    params: &[i64],
    words: &[(BufferIx, WordKindData, &[i64])],
    pass: Option<PassInputs<'_>>,
) -> Result<Vec<u8>, PlainFault> {
    let (_, uploads, w) = opened(d, q);
    let writer = w.expect("the writer");
    let runs: Vec<PlainRun<'_>> = words
        .iter()
        .map(|(buffer, kind, words)| PlainRun {
            buffer: *buffer,
            kind: *kind,
            words,
        })
        .collect();
    let rows = ProposingInvocation {
        writer: &writer,
        uploads: BlockUploads {
            contracts: &d.contracts,
            list: &uploads,
        },
        ranges: &d.plans[q].frame.params,
        params,
        runs: &runs,
        pass,
    };
    let r = build_plain(
        &rows,
        Ghost::assume_new(),
        Vec::new(),
        &mut FactScratch::new(),
    );
    r.map(|b| b.bytes().to_vec()).map_err(|(e, _)| e)
}

/// No plan of the builder's that has a block takes plain words.
#[test]
fn a_serving_plan_has_no_writer_of_plain_words() {
    let d = build_paged().expect("plans").deployment;
    let serving: Vec<usize> = (0..d.plans.len())
        .filter(|q| !d.plans[*q].exit.is_empty())
        .collect();
    let refused = |q: &usize| {
        let places = open_places(&d, *q, &mut 0).ok()?;
        let uploads =
            open_uploads(&d, *q, &places, &mut CopyChains::of_plan(&d, *q), &mut 0).ok()?;
        (!uploads.is_empty()).then(|| {
            open_plain_writer(
                &d,
                *q,
                &places,
                &uploads,
                token_links_exec(&d.policy.decode[0].attributes).input_node,
                false,
                &mut 0,
            )
            .err()
        })
    };
    let said: Vec<Option<WriterFault>> = serving.iter().filter_map(refused).collect();
    assert_eq!(said, vec![Some(WriterFault::Serves); CLASSES.len()]);
}

/// The writer of a serving plan's block does not take a plan that only proposes: its words are no
/// table that it knows.
#[test]
fn the_writer_of_steps_refuses_a_plan_that_only_proposes() {
    let d = with_proposing(STORE, false);
    let q = d.plans.len() - 1;
    let places = open_places(&d, q, &mut 0).expect("places");
    let fs = formats::<(), Codecs>(&d).expect("formats");
    let facts = open_plan(
        &d.plans[q].entry,
        &d.reference_graph,
        &fs,
        Ghost::assume_new(),
    )
    .expect("entry facts");
    let w = open_block_writer(&d, q, &places, &facts);
    assert!(matches!(w.err(), Some(WriterFault::Unwritten { .. })));
}

/// With the unit that keeps keys and values, the copy states where the rows of a request lie, which
/// the page table on the GPU decides. The engine knows its own table, so it takes no other one, and
/// none that the plan reads by another width.
#[test]
fn a_proposal_that_keeps_rows_is_opened_with_the_engines_table_alone() {
    let d = with_own_pages();
    let q = d.plans.len() - 1;
    assert!(opened(&d, q).2.is_ok());
    let other = |t: TableShape| {
        let (_, uploads, w) = opened_with(&d, q, &t);
        let Some(WriterFault::PageTable { unit, fact }) = w.err() else {
            panic!("a writer, or another cause")
        };
        let u = uploads.iter().find(|u| u.unit == unit).expect("the upload");
        assert!(matches!(u.from[fact], FactFrom::Table(_)));
    };
    other(TableShape {
        buffers: vec![],
        ..tiny_table()
    });
    other(TableShape {
        buffers: vec![BufferIx(1)],
        ..tiny_table()
    });
    other(TableShape {
        width: 17,
        ..tiny_table()
    });
}

/// It keeps rows by the page numbers of the serving plans, in buffers of its own, so verified
/// startup takes it; as a plan that writes a table it would not.
#[test]
fn a_proposal_may_keep_rows_of_its_own_and_an_update_may_not() {
    let d = with_own_pages();
    let q = d.plans.len() - 1;
    let places = open_places(&d, q, &mut 0).expect("places");
    assert!(!places.cells.is_empty() && reads_pool(&d));
    assert_eq!(
        check_page_facts(&d, q, &places, InvocationKind::Proposes, true),
        Ok(())
    );
    assert_eq!(
        check_page_facts(&d, q, &places, InvocationKind::Update, true),
        Err(OpenRefusal::StoresRows { plan: q })
    );
}

// ---------------------------------------------------------------- Words, taken and refused
/// The first copy of the plan to the GPU, and the first kernel after the copies.
const COPY: usize = 1;
/// See [`COPY`].
const KERNEL: usize = 4;
/// Token rows of a whole record.
const STEPS: usize = CLASSES[0].tokens as usize;
/// The most that every parameter can be: pages, token rows, batched requests, outputs, slots.
const FULL: [i64; 5] = [
    PAGES as i64,
    STEPS as i64,
    CLASSES[0].requests as i64,
    CLASSES[0].requests as i64,
    32,
];
/// The words in the model's vocabulary.
const TOKENS: i64 = 32;

/// A table of the rows' block: its first byte in the block and the kind of its words.
type Table = (usize, WordKindData);

/// The proposing plan whose first kernel asks two things of its tables, as kernels of a GPU do:
/// each token is a word of the vocabulary, and the slots that are not negative are distinct. The
/// copy states both. With it the two tables, where the first serving plan has them.
fn asking() -> (DeploymentData, Table, Table) {
    let mut d = with_proposing(STORE, false);
    let places = open_places(&d, 0, &mut 0).expect("places");
    let fs = formats::<(), Codecs>(&d).expect("formats");
    let facts = open_plan(
        &d.plans[0].entry,
        &d.reference_graph,
        &fs,
        Ghost::assume_new(),
    )
    .expect("entry facts");
    let w = open_block_writer(&d, 0, &places, &facts).expect("the writer of steps");
    let leaf = w
        .leaves_plan
        .iter()
        .find(|l| l.node.base.0 == 0)
        .expect("the tokens");
    let (tokens, slots) = (
        (leaf.span_start, leaf.kind),
        (w.cells_plans[0].slots_at, w.cells_plans[0].slot_kind),
    );

    let q = d.plans.len() - 1;
    let (copy, kernel) = (&d.plans[q].units[COPY], &d.plans[q].units[KERNEL]);
    let (copy, kernel) = (copy.contract.0 as usize, kernel.contract.0 as usize);
    let (gpu, _, _) =
        pair_of(&d.contracts[copy].events[0].int_post[0]).expect("the copy's own fact");
    let plain = |constant: i64| LinearData {
        constant,
        terms: vec![],
        stride_terms: vec![],
    };
    // Word `t` of a table, times `c`, and `constant`.
    let word = |constant: i64, c: i64, (at, kind): Table| {
        let first = at as u64 / kind_width(&kind);
        let index = LinearData {
            terms: vec![(1, VarData::Dim(0))],
            ..plain(first as i64)
        };
        AffineData {
            linear: plain(constant),
            words: vec![(
                c,
                WordData {
                    buffer: gpu,
                    index,
                    kind,
                },
            )],
        }
    };
    let bounds = || {
        vec![LinearData {
            terms: vec![(1, VarData::Param(ParamIx(1)))],
            ..plain(0)
        }]
    };
    let holds = |conclusion| AssertData::AllHold {
        rank: 1,
        bounds: bounds(),
        guards: vec![],
        conclusion,
    };
    let asked = [
        holds(word(0, 1, tokens)),
        holds(word(TOKENS - 1, -1, tokens)),
        AssertData::Distinct {
            rank: 1,
            bounds: bounds(),
            guards: vec![word(0, 1, slots)],
            value: word(0, 1, slots),
        },
    ];
    for f in asked {
        let said = &mut d.contracts[copy].events[0].int_post;
        let index = said.len() as u64;
        said.push(f.clone());
        d.contracts[kernel].events[0].int_pre.push(f);
        d.plans[q].units[KERNEL].int_srcs[0]
            .srcs
            .push(SrcData::Post {
                unit: COPY as u64,
                event: 0,
                index,
            });
    }
    (d, tokens, slots)
}

/// The block of a record of the asking plan with these tokens and slots, and 0 for every other
/// word.
fn block(tokens: &[i64], slots: &[i64]) -> Result<Vec<u8>, PlainFault> {
    let (d, t, s) = asking();
    let q = d.plans.len() - 1;
    let places = open_places(&d, q, &mut 0).expect("places");
    let zeros = vec![0i64; places.parts.last().expect("a part").end];
    let mut tables = [(t, tokens), (s, slots)];
    tables.sort_by_key(|((at, _), _)| *at);
    let mut runs: Vec<(BufferIx, WordKindData, &[i64])> = vec![];
    for (i, p) in places.parts.iter().enumerate() {
        let mut at = p.start;
        for ((from, kind), words) in tables.iter().filter(|_| i == 0) {
            runs.push((p.buffer, WordKindData::U8, &zeros[at..*from]));
            runs.push((p.buffer, *kind, *words));
            at = from + words.len() * kind_width(kind) as usize;
        }
        runs.push((p.buffer, WordKindData::U8, &zeros[at..p.end]));
    }
    judged(&d, q, &FULL, &runs, None)
}

/// Right words: tokens of the vocabulary, a slot of its own for each row but the last, which writes
/// none.
fn right() -> (Vec<i64>, Vec<i64>) {
    let mut slots: Vec<i64> = (0..STEPS as i64).rev().collect();
    slots[STEPS - 1] = -1;
    ((0..STEPS as i64).map(|t| t % TOKENS).collect(), slots)
}

fn refused(fact: usize, cause: FactCause) -> Result<Vec<u8>, PlainFault> {
    Err(PlainFault::Upload(UploadFault {
        unit: COPY,
        fact,
        cause,
    }))
}

#[test]
fn verify_plan_accepts_a_proposal_that_asks_of_its_words() {
    let d = asking().0;
    assert!(proposes_x(&d, d.plans.len() - 1, &mut 0));
    assert_eq!(refusal(&d), None);
}

/// The block holds the caller's words where the tables lie.
#[test]
fn right_words_are_taken() {
    let (_, (at, kind), _) = asking();
    let (mut tokens, slots) = right();
    let bytes = block(&tokens, &slots).expect("right words");
    let third = at + 3 * kind_width(&kind) as usize;
    assert_eq!(bytes[third..third + 4], 3i32.to_le_bytes());
    // Nobody says which token is the right one to go on from: another token of the vocabulary is
    // taken too.
    tokens[3] = 4;
    assert_eq!(
        block(&tokens, &slots).expect("another word")[third..third + 4],
        4i32.to_le_bytes()
    );
}

#[test]
fn a_word_out_of_its_range_is_refused() {
    let (tokens, slots) = right();
    let with = |w: i64| {
        let mut tokens = tokens.clone();
        tokens[STEPS - 1] = w;
        block(&tokens, &slots)
    };
    assert_eq!(with(-1), refused(2, FactCause::False));
    assert_eq!(with(TOKENS), refused(3, FactCause::False));
}

#[test]
fn two_rows_with_one_slot_are_refused() {
    let (tokens, mut slots) = right();
    slots[7] = slots[2];
    assert_eq!(block(&tokens, &slots), refused(4, FactCause::Repeated));
}

/// A block goes out whole, each word in its own buffer's part, under parameters that the plan has.
#[test]
fn words_that_do_not_fill_the_block_are_refused() {
    let d = with_proposing(STORE, false);
    let q = d.plans.len() - 1;
    let parts = open_places(&d, q, &mut 0).expect("places").parts;
    let zeros = vec![0i64; parts[1].end];
    let run = |i: usize, n: usize| (parts[i].buffer, WordKindData::U8, &zeros[..n]);
    let (first, second) = (parts[0].end, parts[1].end - parts[1].start);
    assert!(judged(&d, q, &FULL, &[run(0, first), run(1, second)], None).is_ok());
    let fault = |params: &[i64], runs: &[_]| judged(&d, q, params, runs, None).err();
    let write = |e: WriteFault| Some(PlainFault::Write(e));
    assert_eq!(
        fault(&FULL, &[run(0, first), run(1, second - 1)]),
        write(WriteFault::Missing {
            at: parts[1].end - 1
        })
    );
    assert_eq!(
        fault(&FULL, &[run(0, first + 1)]),
        write(WriteFault::Run { run: 0, at: 0 })
    );
    assert_eq!(
        fault(&FULL, &[run(0, 1), run(1, second)]),
        write(WriteFault::Run { run: 1, at: 1 })
    );
    let mut more = FULL;
    more[1] += 1;
    assert_eq!(
        fault(&more, &[run(0, first), run(1, second)]),
        Some(PlainFault::Range(1))
    );
}

// ---------------------------------------------------------------- A pass that keeps its own rows
/// Writes the starts, the lengths and the slots of `batch`, whose rows all have page 0 alone.
fn write_cells(block: &mut [u8], w: &CellsWritePlan, batch: &Batch) {
    let mut put = |at: usize, kind: &WordKindData, words: &[i64]| {
        let width = kind_width(kind) as usize;
        words
            .iter()
            .zip(block[at..].chunks_exact_mut(width))
            .for_each(|(x, to)| to.copy_from_slice(&x.to_le_bytes()[..width]));
    };
    let of = |n: usize| i64::try_from(n).expect("a word");
    let (mut starts, mut lens, mut slots) = (vec![0], vec![], vec![]);
    for r in &batch.requests {
        slots.extend((r.old..r.old + r.count).map(of));
        starts.push(of(slots.len()));
        lens.push(of(r.old + r.count));
    }
    starts.resize(w.requests as usize + 1, of(slots.len()));
    lens.resize(w.requests as usize, 0);
    slots.resize(w.tokens as usize, -1);
    put(w.starts_at, &w.kind, &starts);
    put(w.lens_at, &w.kind, &lens);
    put(w.slots_at, &w.slot_kind, &slots);
}

/// Judges the block that a true writer makes for `there`, for a pass whose caller says `rows`, on
/// the engine's table after a step whose every row has page 0.
fn passed(there: &[(u32, u32)], rows: Option<&[(u32, u32)]>) -> Result<Vec<u8>, PlainFault> {
    let d = with_own_pages();
    let q = d.plans.len() - 1;
    let places = open_places(&d, 0, &mut 0).expect("places");
    let fs = formats::<(), Codecs>(&d).expect("formats");
    let facts = open_plan(
        &d.plans[0].entry,
        &d.reference_graph,
        &fs,
        Ghost::assume_new(),
    )
    .expect("entry facts");
    let w = open_block_writer(&d, 0, &places, &facts).expect("the writer of steps");
    let entry = |&(old, count): &(u32, u32)| BatchEntry {
        first: 0,
        count: count as usize,
        old: old as usize,
        gives: OutputSteps::none(),
        way: None,
        chain: Ghost::assume_new(),
    };
    let batch = Batch {
        requests: there.iter().map(entry).collect(),
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    let mut block = vec![0; places.parts.last().expect("a part").end];
    write_cells(&mut block, &w.cells_plans[0], &batch);

    let words: Vec<i64> = block.iter().map(|b| i64::from(*b)).collect();
    let runs: Vec<_> = places
        .parts
        .iter()
        .map(|p| (p.buffer, WordKindData::U8, &words[p.start..p.end]))
        .collect();
    let mut params = FULL;
    params[2] = there.len() as i64;
    params[3] = there.len() as i64;
    let t = tiny_table();
    // Every row has page 0, and a row may write there if it is the only one.
    let lists: Vec<&[u32]> = there.iter().map(|_| &[0][..]).collect();
    let own = vec![usize::from(there.len() > 1); there.len()];
    let table =
        BlockTable::after_step(PAGES as u32, t.rows, t.width, &lists, own).expect("the table");
    let requests: Option<Vec<PassPositions>> = rows.map(|r| {
        r.iter()
            .map(|&(old, count)| PassPositions { old, count })
            .collect()
    });
    let passes: Vec<&[PassPositions]> = requests.iter().map(Vec::as_slice).collect();
    judged(
        &d,
        q,
        &params,
        &runs,
        requests.is_some().then_some(PassInputs {
            passes: &passes,
            table: &table,
            first: &[],
        }),
    )
}

fn refused_rows(why: PassFault) -> Result<Vec<u8>, PlainFault> {
    Err(PlainFault::Pass { pass: 0, why })
}

#[test]
fn a_pass_that_goes_on_after_its_rows_is_taken() {
    let rows = [(1, 2)];
    assert!(passed(&rows, Some(&rows)).is_ok());
    assert_eq!(passed(&rows, None), refused_rows(PassFault::None));
    assert_eq!(
        passed(&rows, Some(&[(0, 2)])),
        refused_rows(PassFault::Cells(CellCause::Slot, 0))
    );
}

/// Two requests share page 0, so neither may write there.
#[test]
fn a_pass_over_the_rows_of_another_request_is_refused() {
    let rows = [(1, 2), (0, 1)];
    assert_eq!(
        passed(&rows, Some(&rows)),
        refused_rows(PassFault::Older { batch_index: 0 })
    );
}
