//! **Several requests in one record.** The model of [`answers`](crate::answers) with the same
//! weights, for a server that keeps what it knows of a prompt:
//!
//! - **A step of the prompt** takes its word, and makes the word's row: the one of the table, and
//!   what it sees of the prompt's words up to its own by one causal attention. The word, the
//!   attention's key and value, and the row are kept in pages.
//! - **A round** reads the words and the rows of its request's whole prompt from there, and the
//!   answer that the round before left from a state of its request. The rest is as it was.
//!
//! So both plans are plans of rows, one for each prompt word and one for each round, whatever
//! request it is of, and Coral's plan builder for language models makes them (`coral-planner-lm`).
use crate::answers::{reference, with_answers};
use crate::by_slots::{try_open_model, Model, OneCpu, Session};
use crate::model::{table_with, Words, CONTEXT};
use coral_simulated_driver::device::{CpuKernel, KernelTable};
use coral_model_diffusion::graph::{ops, EDGE_PROMPT, EDGE_ROUND, STAGE_ROUND};
use coral_plan_schema::data::{
    AffineWire, AssertWire, DeploymentWire, DeviceKindWire, LinearWire, OpKindWire,
    RegisteredSpecWire, SrcWire, StageWire, VarWire,
};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
use coral_plan_schema::place::{place, Placed};
use coral_plan_schema::kernel::{
    BatchBucketListWire, BatchBucketWire, BufferRoleWire, BuiltWire, CodeImageWire, KernelBuild,
    KernelCatalogWire, KernelEntryWire, NeedWire, OpPatternWire, WordRuleWire,
};
use coral_plan_schema::load::{with_load_step, LOAD_EDGE};
use coral_plan_schema::open::{OpenRefusedWire, StoreConfigWire, TableConfigWire};
use coral_plan_schema::planned::{CopyPages, PagedStore, Placement};
use coral_plan_schema::token_step::{PromptForm, RegionWire, StoreWire, TokenModel};
use coral_planner_lm::plan::halves::Split;
use coral_planner_lm::plan::one_card::{target, StepsKept};
use coral_planner_lm::plan::{
    build_with_extra_plans, Beside, BuildError, ExtraPlan, PlanRole, Plans, WalkStep,
};
use coral_planner_lm::walk::Item;
use coral_runtime_serving::sha256;
use coral_test_plans::block::{target as one_cpu, HEADS};
use coral_test_plans::tiny::copy::HOST_SLICE_DIGEST;

mod contracts;
mod kernels;
pub mod planted;

/// What a round reads of its request: every word of the prompt, on the edge on which they follow
/// one another. The round itself brings none.
const EARLIER: Reach = Reach::Along {
    edge: EDGE_PROMPT,
    own: false,
};
/// The word that names f32 as an operator's result format.
const F32: u64 = 1;
const KEPT_ROWS: &str = "external.block/kept-rows";
/// Coral's kernel that copies each row of one value into its place in the pages, exactly.
const CORALS_KEEP: &str = "coral.cpu/keep-keys-f32";
/// The one that does it for a key and a value.
const CORALS_KEEP_TWO: &str = "coral.cpu/keep-rows-f32";

/// The rows of a page.
pub const PAGE_ROWS: u64 = 4;
/// The requests that a record of either kind may have.
pub const TOGETHER: u64 = 3;
/// The request slots of the block table, whose size Coral's kernels for the simulated CPU fix.
pub const TABLE_ROWS: u64 = 32;

/// The records of rounds: one row a request.
const ROUNDS: BatchBucketWire = BatchBucketWire {
    requests: TOGETHER,
    tokens: TOGETHER,
};
/// The records of prompts: a row for each word.
const PROMPTS: BatchBucketWire = BatchBucketWire {
    requests: TOGETHER,
    tokens: TOGETHER * CONTEXT as u64,
};

/// The nodes that a plan or a test names.
#[derive(Clone, Copy, Debug)]
pub struct Nodes {
    /// The word of a prompt's step.
    pub prompt: NodeIxWire,
    /// Its row.
    pub row: NodeIxWire,
    /// The ids of a round's places.
    pub ids: NodeIxWire,
    /// The rows of these places.
    pub rows: NodeIxWire,
    /// The answer after the round.
    pub answer: NodeIxWire,
}

/// The model with an answer of `places` places, and its nodes. `early`: the client hears of every
/// round.
///
/// It is made of [`answers::reference`](crate::answers): the same nodes in the same order, and
/// behind the look-up of the places' rows those of a prompt's step and the rows with the kept ones.
/// The attention of a prompt's step has the first layer's matrices, so the checkpoint is the same
/// too.
///
/// # Panics
/// Where the graph refuses it.
pub fn model(places: u64, early: bool) -> (TokenModel, Nodes) {
    let mut m = reference(places, early);
    let old = &m.data.graph;
    let [prompt, ids, answer] = [6, 7, 8].map(|i| m.data.decode[0].attributes[i]);
    let row_of = |op: u64| &m.data.ops[op as usize];
    let refused = |e: String| -> NodeIxWire { panic!("the graph: {e}") };
    let mut g = ModelGraph::default();
    // The new number of each old node.
    let mut to: Vec<NodeIxWire> = vec![];
    let mut added = None;
    let (mut of_prompt, mut of_weights) = (vec![], vec![]);
    for (at, n) in old.nodes.iter().enumerate() {
        let row = row_of(n.op);
        let kind = match old.kinds[n.op as usize] {
            OpKindWire::ClientInput => Kind::ClientInput,
            OpKindWire::Weight => Kind::Weight,
            OpKindWire::Continuous => Kind::Continuous,
            OpKindWire::Discrete => Kind::Discrete,
        };
        // The round before stands behind this node in the graph, and its edge is drawn below.
        let earlier = n
            .inputs
            .iter()
            .filter(|i| i.edge != EDGE_ROUND || i.lo == 0);
        let inputs: Vec<_> = earlier
            .map(|i| {
                let reach = match i.edge {
                    EDGE_PROMPT => EARLIER,
                    EDGE_ROUND | LOAD_EDGE => Reach::Now,
                    other => panic!("edge {other}"),
                };
                (to[i.source.base.0 as usize], reach)
            })
            .collect();
        let op = g.op_index(&row.id, &row.attributes, kind);
        let new = op.and_then(|op| g.node(op, &inputs, old.lens[at]));
        to.push(new.unwrap_or_else(refused));
        // The look-up of the places' tokens, and not that of their positions: it reads the ids.
        if row.id == ops::LOOKUP && n.inputs[0].source.base.0 == ids {
            let (looked, table) = (to[at], inputs[1].0);
            let [all, vocab, width] = row.attributes[..] else {
                panic!("the words of a look-up")
            };
            let now = |n| (n, Reach::Now);
            let mut add = |id: &str, words: &[u64], inputs: &[(NodeIxWire, Reach)]| {
                let op = g.op_index(id, words, Kind::Continuous);
                op.and_then(|op| g.node(op, inputs, width))
                    .unwrap_or_else(refused)
            };
            let bare = [now(to[prompt as usize]), now(table)];
            let bare = add(ops::LOOKUP, &[1, vocab, width], &bare);
            // The first layer's tensors stand behind the two tables: a norm's, then the matrices of
            // query, key and value.
            let [q, k, v] = [2, 3, 4].map(|behind| {
                let matrix = NodeIxWire(table.0 + 1 + behind);
                let words = [1, width, width, F32];
                (add(ops::MATMUL, &words, &[now(bare), now(matrix)]), matrix)
            });
            let heads = HEADS as u64;
            let causal = [1, heads, heads, width / heads, 1, 0, 0, F32];
            // Every word up to its own, along the prompt.
            let upto = Reach::Along {
                edge: EDGE_PROMPT,
                own: true,
            };
            let sees = [now(q.0), (k.0, upto), (v.0, upto)];
            let seen = add(ops::ATTENTION, &causal, &sees);
            let one = add(ops::ADD, &[width, 2, F32], &[now(bare), now(seen)]);
            of_prompt = vec![bare, q.0, k.0, v.0, seen, one];
            of_weights = vec![table, q.1, k.1, v.1];
            let words = [CONTEXT as u64, all - CONTEXT as u64, width];
            let joined = g.op_index(KEPT_ROWS, &words, Kind::Continuous);
            let from = [now(looked), (one, EARLIER)];
            let joined = joined.and_then(|op| g.node(op, &from, old.lens[at]));
            to[at] = joined.unwrap_or_else(refused);
            added = Some((one, to[at]));
        }
    }
    let new = |n: u64| to[n as usize];
    let (row, rows) = added.expect("the look-up of the tokens");
    let [_, _, key, value, seen, _] = of_prompt[..] else {
        panic!("the nodes of a prompt's step")
    };
    let nodes = Nodes {
        prompt: new(prompt),
        row,
        ids: new(ids),
        rows,
        answer: new(answer),
    };
    // The answer stands behind its reader in the graph, for it is another step's.
    g.nodes[nodes.ids.0 as usize]
        .inputs
        .push((nodes.answer, Reach::Before));
    let own = |n: &u64| *n == nodes.prompt.0 || of_prompt.iter().any(|p| p.0 == *n);
    let of_round = (0..g.nodes.len() as u64).filter(|n| !own(n));
    let graph = coral_plan_schema::data::GraphWire {
        nodes: g.node_data(),
        kinds: g.kinds(),
        lens: g.lens(),
        stages: vec![
            StageWire {
                nodes: [&[nodes.prompt][..], &of_weights, &of_prompt]
                    .concat()
                    .iter()
                    .map(|n| n.0)
                    .collect(),
                outputs: vec![],
            },
            StageWire {
                nodes: of_round.collect(),
                outputs: vec![nodes.answer.0],
            },
        ],
        ..old.clone()
    };
    let (graph, _) = with_load_step(graph).unwrap_or_else(|e| panic!("the load step: {e:?}"));
    for w in &mut m.data.weights {
        w.node = to[w.node.0 as usize];
    }
    let named = |id: &str| RegisteredSpecWire {
        id: id.into(),
        attributes: vec![],
    };
    for leaf in &mut m.data.leaves {
        if leaf.node.0 == prompt {
            leaf.codec = named("coral/i32");
        }
        leaf.node = to[leaf.node.0 as usize];
    }
    let rule = &mut m.data.decode[0].attributes;
    for n in &mut rule[6..9] {
        *n = to[*n as usize].0;
    }
    let had = |c: &RegisteredSpecWire| m.codecs.contains(c);
    let more: Vec<_> = ["coral/i32", "coral/u32"]
        .map(named)
        .into_iter()
        .filter(|c| !had(c))
        .collect();
    m.codecs.extend(more);
    m.data.graph = graph;
    m.data.ops = g.registered_specs();
    let mut region_of = vec![None; g.nodes.len()];
    for (n, region) in [
        (nodes.prompt, 0),
        (nodes.ids, 0),
        (key, 1),
        (value, 1),
        (seen, 1),
        (nodes.row, 2),
        (nodes.rows, 2),
        (nodes.answer, 3),
    ] {
        region_of[n.0 as usize] = Some(region);
    }
    let region = |store, cell_bytes| RegionWire {
        store,
        cell_bytes,
        has_stated_values: true,
    };
    let width = g.nodes[row.0 as usize].len;
    let model = TokenModel {
        stores: vec![
            // The prompts: in each cell a word, its key and value, and its row.
            StoreWire {
                cells: None,
                steps_read: None,
                in_place: false,
            },
            // The answers so far.
            StoreWire {
                cells: Some(1),
                steps_read: Some(1),
                in_place: true,
            },
        ],
        regions: vec![
            region(0, 4),
            region(0, 8 * width),
            region(0, 4 * width),
            region(1, 8 * places),
        ],
        region_of,
        // The prompt, and the round itself.
        max_context_tokens: CONTEXT as u64 + 1,
        prompt: PromptForm::Pieces,
        reference: m,
        graph: g,
    };
    (model, nodes)
}

// ---------------------------------------------------------------- The kernels
fn image(own: &[u8]) -> Vec<u8> {
    [include_bytes!("several/kernels.rs"), own].concat()
}

/// The code of each kernel, and what runs. They stand in one file, so each has its name behind it.
fn own() -> [(&'static str, CpuKernel); 3] {
    [
        ("ids", kernels::ids),
        ("kept rows", kernels::kept_rows),
        ("keep answer", kernels::keep_answer),
    ]
}

/// The kernels as the device runs them, with `instead` in the place of the one that it names.
pub fn table_with_instead(instead: Option<(&str, CpuKernel)>) -> KernelTable {
    let all = own().map(|(name, run)| {
        let run = instead
            .filter(|(of, _)| *of == name)
            .map_or(run, |(_, r)| r);
        (sha256(&image(name.as_bytes())), run)
    });
    table_with(all.into())
}

/// The kernels as the device runs them.
pub fn table() -> KernelTable {
    table_with_instead(None)
}

fn make_ids(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    says_its_place(need, contracts::ids(need, &image(b"ids"))?)
}

/// **A round's row has a place among its request's positions, and the kernel says where**, though
/// it writes nothing there: the row's place in the pages is the one that its request's table names,
/// no other row of the record has it, and no older row lies in it. By this fact the session finds
/// the tables of a record. The kernel itself does not use it, and it should not have to say it:
/// that is owed until the session finds the tables of a plan that only reads pages by what the plan
/// finds at its start. The words are those of Coral's kernel that keeps a row.
fn says_its_place(need: &NeedWire<'_>, mut built: BuiltWire) -> Result<BuiltWire, &'static str> {
    // Of a row with one number, as a word is: the facts speak of the row and not of its numbers.
    let mut of_one = need.clone();
    of_one.ops.first_mut().ok_or("nothing is needed")?.len = 1;
    let keep = corals_keep(&of_one)?;
    let slots = BufferIxWire(built.buffers.len() as u64);
    let mine = |b: &BufferRoleWire| {
        let same = built.buffers.iter().find(|x| x.role == b.role);
        Placed::whole(same.map_or(slots, |x| x.buffer))
    };
    let places: Vec<_> = keep.buffers.iter().map(mine).collect();
    let role = keep.buffers.iter().find(|b| b.role == "slots");
    let role = role.ok_or("the kernel names no places of rows")?.clone();
    let (keep, _) = place(keep, &places).map_err(|_| "the facts do not fit these buffers")?;
    let from = keep.events.first().ok_or("the kernel has no event")?;
    let event = built.contract.events.first_mut();
    let event = event.ok_or("the contract has no event")?;
    event.int_pre.extend(from.int_pre.iter().cloned());
    // The first read is of the row that would be kept, and the second of the places.
    event.reads.extend(from.reads.iter().skip(1).cloned());
    built.buffers.push(BufferRoleWire {
        buffer: slots,
        ..role
    });
    Ok(built)
}

fn make_kept_rows(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    contracts::kept_rows(need, &image(b"kept rows"))
}

fn make_keep_answer(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    contracts::keep_answer(need, &image(b"keep answer"))
}

/// Coral's keeping of a row of 32-bit floats, for one whole number of 32 bits: both are 4 bytes
/// that are copied.
fn make_keep_word(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut built = corals_keep(need)?;
    let codec = |id: &str| need.codec(id, &[]).ok_or("the plan lacks a number format");
    let (floats, words) = (codec("coral/f32")?, codec("coral/i32")?);
    let c = &mut built.contract;
    let ports = c.inputs.iter_mut().map(|p| &mut p.view);
    let of_events = c
        .events
        .iter_mut()
        .flat_map(|e| e.reads.iter_mut().chain(&mut e.writes));
    let left = c.outputs.iter_mut().map(|o| &mut o.view);
    for v in ports
        .chain(of_events)
        .chain(left)
        .filter(|v| v.codec == floats)
    {
        v.codec = words;
    }
    Ok(built)
}

fn corals_keep(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let apart = coral_cpu_kernels::apart_catalog();
    let corals = apart.entries.iter().find(|e| e.id == CORALS_KEEP);
    corals.ok_or("Coral has no such kernel")?.build.of(need)
}

/// The kernels for records of `size`: Coral's and those of an answer of `places` places, and this
/// model's own.
fn catalog(places: u64, size: BatchBucketWire) -> KernelCatalogWire {
    let mut all = with_answers(places);
    let apart = coral_cpu_kernels::apart_catalog();
    let keep = apart
        .entries
        .iter()
        .find(|e| e.id == CORALS_KEEP)
        .expect("Coral's keeping of rows");
    all.images.extend(
        apart
            .images
            .iter()
            .filter(|i| !all.images.contains(i))
            .cloned()
            .collect::<Vec<_>>(),
    );
    let of = |id: &str, op: &str, words: usize, mode, build| KernelEntryWire {
        id: id.into(),
        build: KernelBuild::Whole(build),
        covers: coral_plan_schema::kernel::CoversWire {
            ops: vec![OpPatternWire {
                mode,
                op: op.into(),
                words: vec![WordRuleWire::Any; words],
                ..keep.covers.ops[0].clone()
            }],
            ..keep.covers.clone()
        },
    };
    let unmask = 4 + crate::answers::schedule(places).len();
    all.entries.retain(|e| e.covers.ops[0].op != ops::BLOCK_IDS);
    all.entries.extend([
        of(
            "external.block/ids-of-pages",
            ops::BLOCK_IDS,
            4,
            OpModeWire::Compute,
            make_ids,
        ),
        of(
            "external.block/kept-rows",
            KEPT_ROWS,
            3,
            OpModeWire::Compute,
            make_kept_rows,
        ),
        of(
            "external.block/keep-answer",
            ops::UNMASK,
            unmask,
            OpModeWire::Store(1),
            make_keep_answer,
        ),
        of(
            "external.block/keep-word",
            ops::INPUT,
            1,
            OpModeWire::Store(1),
            make_keep_word,
        ),
        of(
            "external.block/keep-row",
            ops::ADD,
            3,
            OpModeWire::Store(1),
            corals_keep,
        ),
    ]);
    // A key here is a product, as a value is, and is not turned.
    let two = all.entries.iter_mut().find(|e| e.id == CORALS_KEEP_TWO);
    let two = &mut two.expect("Coral's keeping of two rows").covers.ops;
    two[0] = two[1].clone();
    for (name, _) in own() {
        let bytes = image(name.as_bytes());
        all.images.push(CodeImageWire {
            digest: sha256(&bytes),
            bytes,
        });
    }
    for e in &mut all.entries {
        e.covers.buckets = vec![size];
    }
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: vec![size],
    }];
    all
}

// ---------------------------------------------------------------- The plans
/// The steps of a prompt and those of a round, each in the order of the graph.
fn steps(m: &TokenModel, nodes: &Nodes, all: Vec<WalkStep>) -> [Vec<WalkStep>; 2] {
    let round = &m.reference.data.graph.stages[STAGE_ROUND as usize].nodes;
    let of_round = |s: &WalkStep| match s.item {
        // What later steps read of a prompt's step is kept by that step.
        Item::Store(_) => false,
        item => round.contains(&item.node().0),
    };
    let (mut rounds, prompts): (Vec<_>, Vec<_>) = all.into_iter().partition(of_round);
    // The answer goes to the client, and stays for the next round.
    let made = rounds
        .iter()
        .find(|s| s.item == Item::Compute(nodes.answer));
    let kept = WalkStep {
        item: Item::Store(nodes.answer),
        ..made.expect("the answer").clone()
    };
    rounds.push(kept);
    [prompts, rounds]
}

/// **The plans** of the model with an answer of `places` places, and `pages` pages.
///
/// # Errors
/// What the plan builder refuses.
pub fn plans(m: &TokenModel, nodes: &Nodes, places: u64, pages: u64) -> Result<Plans, BuildError> {
    let t = one_cpu();
    let at = Placement {
        device_kind: t.device_kind,
        backend: t.backend,
        devices: vec![1],
        rows_per_page: PAGE_ROWS,
        pages: vec![pages],
        slots: TABLE_ROWS,
        recurrent_states: None,
        copy_digest: t.copy_digest,
        host_copy_digest: t.host_copy_digest,
        host_read_digest: t.host_read_digest,
        host_slice_digest: HOST_SLICE_DIGEST.to_vec(),
    };
    let (of_rounds, of_prompts) = (catalog(places, ROUNDS), catalog(places, PROMPTS));
    let layer = |n: NodeIxWire| m.region_of[n.0 as usize];
    let split = Split::none();
    let mut layout = split
        .layout(m, &m.graph, &layer)
        .map_err(BuildError::NoSplit)?;
    let all = std::mem::take(&mut layout.steps);
    let [prompts, rounds] = steps(m, nodes, all);
    layout.steps = rounds;
    let on = target(m, &of_rounds, &at, StepsKept::ONE_STEP, None, &[])?;
    let prompts = ExtraPlan {
        steps: &prompts,
        kernels: &of_prompts,
        rows: PROMPTS,
        does: Beside::Serves,
    };
    build_with_extra_plans(layout, &of_rounds, &on, &[prompts])
}

/// Adds to the contract of each kernel of `d` that a device runs the range of each parameter of its
/// launch, over all plans that run it. The plan builder leaves that to the kernels, and a made-up
/// declaration asks for it.
fn say_ranges(d: &mut DeploymentWire) {
    let mut ranges: Vec<Option<Vec<(i64, i64)>>> = vec![None; d.contracts.len()];
    for plan in &d.plans {
        let mine = &plan.frame.params;
        for u in &plan.units {
            let all = ranges[u.contract.0 as usize].get_or_insert_with(|| mine.clone());
            all.truncate(mine.len());
            for (a, b) in all.iter_mut().zip(mine) {
                *a = (a.0.min(b.0), a.1.max(b.1));
            }
        }
    }
    let at_least_0 = |constant: i64, times: i64, p: usize| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![],
        conclusion: AffineWire {
            linear: LinearWire {
                constant,
                terms: vec![(times, VarWire::Param(ParamIxWire(p as u64)))],
                stride_terms: vec![],
            },
            words: vec![],
        },
    };
    let devices: Vec<bool> = d
        .devices
        .iter()
        .map(|x| x.kind != DeviceKindWire::Host)
        .collect();
    for (c, of) in ranges.into_iter().enumerate() {
        let Some(of) = of else { continue };
        let event = &mut d.contracts[c].events[0];
        let kernel = |l: &coral_plan_schema::data::LaunchWire| {
            l.peer.is_none() && devices[l.device as usize]
        };
        if !event.launches.iter().any(kernel) {
            continue;
        }
        let said: Vec<_> = of
            .iter()
            .enumerate()
            .flat_map(|(p, (lo, hi))| [at_least_0(*hi, -1, p), at_least_0(-lo, 1, p)])
            .collect();
        let added = said.len();
        event.int_pre.extend(said);
        let units = d.plans.iter_mut().flat_map(|p| &mut p.units);
        for u in units.filter(|u| u.contract.0 == c as u64) {
            u.int_srcs[0].srcs.extend((0..added).map(|_| SrcWire::Args));
        }
    }
}

/// What a start takes of the plans, and the numbers of the two that serve.
pub struct Planned {
    /// The model with its plans.
    pub model: Model,
    /// The stores of pages, for the session's config.
    pub stores: Vec<StoreConfigWire>,
    /// The store of each cache of the plans.
    pub store_by_cache: Vec<u64>,
    /// The plan of prompts.
    pub prompts: u32,
    /// The plan of rounds.
    pub rounds: u32,
}

/// The model with an answer of `places` places and its plans, for a pool of `pages` pages.
///
/// # Errors
/// What the plan builder refuses.
pub fn planned(places: u64, early: bool, pages: u64) -> Result<Planned, String> {
    let (m, nodes) = model(places, early);
    let plans = plans(&m, &nodes, places, pages).map_err(|e| format!("the plan builder: {e:?}"))?;
    let of = |rows: BatchBucketWire| {
        let at = plans
            .plans
            .iter()
            .position(|p| p.role == PlanRole::Serving(rows));
        at.and_then(|at| u32::try_from(at).ok())
            .ok_or("no such plan")
    };
    let (prompts, rounds) = (of(PROMPTS)?, of(ROUNDS)?);
    let store = |s: &PagedStore| {
        let writes =
            |r: &PlanRole| matches!(r, PlanRole::Update { table, .. } if *table == s.table);
        let table = TableConfigWire {
            requests: TABLE_ROWS,
            max_units_per_request: s.table_bytes / (4 * TABLE_ROWS),
            update_plans: (0..)
                .zip(&plans.plans)
                .filter(|(_, p)| writes(&p.role))
                .map(|(q, _)| q)
                .collect(),
        };
        StoreConfigWire {
            units: s.units,
            reserved_pages: s.reserved_pages,
            parts: 1,
            cells_per_unit: s.cells,
            table: Some(table),
            steps_read: s.back,
            pass_rows: s.pass_rows,
        }
    };
    let stores = plans.stores.iter().map(store).collect();
    let mut made = plans.planned(&CopyPages::default())?;
    say_ranges(&mut made.deployment);
    Ok(Planned {
        model: Model {
            words: Words::Narrow,
            data: m.reference.data,
            plan: made.deployment,
            load_plan: made.uses.load_plan,
            numbers: crate::answers::numbers(places),
        },
        stores,
        store_by_cache: made.uses.store_of,
        prompts,
        rounds,
    })
}

/// Opens it through the start that a server uses, on the simulated CPU with `kernels`.
///
/// # Errors
/// Why no session started.
pub fn try_open(
    of: Planned,
    kernels: fn() -> KernelTable,
) -> Result<Session, Box<OpenRefusedWire>> {
    let (stores, caches) = (of.stores, of.store_by_cache);
    // A server lets in no request that is longer than a store, and it counts the rounds too.
    let rows = stores.iter().map(|s| s.units * s.cells_per_unit).min();
    try_open_model(OneCpu(kernels), of.model, |s| {
        s.max_request_tokens = rows.map_or(s.max_request_tokens, |n| n.min(s.max_request_tokens));
        (s.stores, s.store_by_cache) = (stores, caches);
        s.request_slots = TABLE_ROWS;
    })
}
