//! Stand-ins for the contracts of DeepSeek-V4 over eight chips that are one device: those of the
//! CPU's kernels in the number formats of the model (`coral_test_plans::v4_slice`), with what a
//! contract for all chips has beside them. They speak of the form of a plan and of no kernel.
use coral_cpu_kernels::build::stored::{ChipRows, Stored};
use coral_cpu_kernels::entries_of_eight;
use coral_decode_rules::token::sample_one::SampleOne;
use coral_deepseek4_h100_session::H100DeepSeek4;
use coral_deepseek4_tpu::MAX_REQUEST_TOKENS;
use coral_model_deepseek4::graph::own;
use coral_plan_ir::plugin::kernels::NoKernels;
use coral_plan_ir::plugin::Plugins;
use coral_plan_schema::contract_form::{as_one_launch, with_digest};
use coral_plan_schema::data::{
    AffineWire, ArgWire, AxisWire, LaunchWire, LinearWire, NodeIdWire, OutputWire, ViewWire,
};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, UnitIxWire};
use coral_plan_schema::kernel::{
    BatchBucketListWire, BatchBucketWire, BufferRoleWire, BuiltWire, KernelBuild,
    KernelCatalogWire, KernelEntryWire, NeedWire, PartNeedWire, PartPatternWire, StepsWire,
    WordRuleWire,
};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::{ops, TokenModel};
use coral_planner_lm::merge::{merge, Merged, Merging};
use coral_planner_lm::plan::Plans;
use coral_rewrite_deepseek4::lists::{V4MeshHeld, V4MeshLaws, V4MeshOperators};
use coral_runtime_serving::{Cons, RootPicks};
use coral_test_plans::libraries::V4Codecs;
use coral_test_plans::v4_slice::{as_stored, stand_ins};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, PoisonError};

const CHIPS: u64 = 8;

/// What eight chips that share one program have for the model: the H100's formats, rule and stores,
/// and the operators and laws of the search that gives one choice.
pub type V4MeshLibrary = Plugins<
    V4MeshOperators,
    V4MeshLaws,
    V4Codecs,
    Cons<SampleOne<V4MeshOperators, V4MeshHeld>, ()>,
    <H100DeepSeek4 as RootPicks>::Stores,
    NoKernels,
>;

/// The catalogs that were made, for [`by_its_name`], which is given a need and nothing else.
static MADE: Mutex<Vec<&'static KernelCatalogWire>> = Mutex::new(vec![]);

/// The stand-ins for a value whole or in parts, made for all chips or by one of the eight, and the
/// joins of eight parts, for steps of the sizes `steps`. Each names a chip's own copy of a value as
/// a contract does.
pub fn catalog(at: &Placement, steps: &[BatchBucketWire]) -> KernelCatalogWire {
    let mut all = plain(at, steps);
    let mut made = MADE.lock().unwrap_or_else(PoisonError::into_inner);
    if !made.iter().any(|c| c.batch_buckets == all.batch_buckets) {
        made.push(Box::leak(Box::new(plain(at, steps))));
    }
    for e in &mut all.entries {
        e.build = KernelBuild::Whole(by_its_name);
    }
    all
}

fn plain(at: &Placement, steps: &[BatchBucketWire]) -> KernelCatalogWire {
    let mut all = stand_ins(at);
    all.batch_buckets = vec![BatchBucketListWire {
        devices: CHIPS,
        buckets: steps.to_vec(),
    }];
    all.entries
        .extend(entries_of_eight().into_iter().map(|mut e| {
            for p in &mut e.covers.ops {
                // The format word of a sum, and of an attention: that of 16-bit floats too.
                let at = match p.op.as_str() {
                    ops::ADD => 2,
                    own::ATTEND_TAKEN_BLOCKS => 7,
                    _ => continue,
                };
                p.words[at] = WordRuleWire::OneOf(vec![0, 1]);
            }
            e
        }));
    // A step of more rows than requests joins the scores of the rows that give a token alone.
    let joins = |e: &KernelEntryWire| e.covers.ops.iter().all(|p| p.op == own::CONCAT);
    let picked = entries_of_eight().into_iter().filter(joins).map(|mut e| {
        e.id += ", of the rows that give a token";
        let ops = &mut e.covers.ops;
        ops.iter_mut().for_each(|p| p.steps = StepsWire::Emitting);
        e
    });
    all.entries.extend(picked);
    let cut = |axis| PartPatternWire::Split { axis, count: CHIPS };
    for e in &mut all.entries {
        e.covers.target.clone_from(&at.device_kind);
        e.covers.buckets = steps.to_vec();
        e.covers.parts = vec![
            PartPatternWire::Whole,
            PartPatternWire::Copy { count: CHIPS },
            cut(AxisWire::Output),
            cut(AxisWire::Reduction),
            cut(AxisWire::Expert),
        ];
    }
    all
}

/// The stand-in for a need, with the name that a chip's own copy of a value has in its contract:
/// the copy 1, which the builder numbers on. A part and a value of all chips have the need's names.
fn by_its_name(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let made = MADE.lock().unwrap_or_else(PoisonError::into_inner).clone();
    let chosen = made.iter().find_map(|c| c.select(need).ok());
    let mut built = chosen.ok_or("no stand-in")?.built;
    if matches!(need.part, PartNeedWire::Copy { .. }) {
        let b = &mut built.binding;
        let made: BTreeSet<_> = b.body_nodes.iter().map(|n| n.base).collect();
        // What only stores a value keeps the name of the copy that it is.
        let stored = b.outputs.iter_mut().map(|t| &mut t.node);
        let own = stored.filter(|n| made.contains(&n.base));
        own.chain(&mut b.body_nodes).for_each(|n| n.sub = 1);
    }
    // A join reads part `k` from the buffer of chip `k`. Its inputs are its first buffers.
    let parts = matches!(need.part, PartNeedWire::Whole)
        && need.ops[0].inputs.len() as u64 == CHIPS
        && built.contract.inputs.len() as u64 == CHIPS;
    if parts {
        for (rank, role) in (0..CHIPS).zip(&mut built.buffers) {
            role.rank = Some(rank);
        }
    }
    let id = need.op_spec(&need.ops[0]).map(|op| op.id.as_str());
    // The picks go to all chips too: each has its own for the step that comes next. So do the parts
    // of an entry, joined: each chip's norm reads the whole. A row that one chip puts together of
    // two values of its own stays there.
    let of_one_chip = id == Some(own::CONCAT) && need.ops[0].inputs.len() as u64 != CHIPS;
    let for_all = [
        ops::ADD,
        own::CONCAT,
        ops::SAMPLE,
        own::CHOICE_BY_SCORES,
        own::ROUTED_CHOICE,
    ];
    let given = id.is_some_and(|id| for_all.contains(&id)) && !of_one_chip;
    if matches!(need.part, PartNeedWire::Whole) && given {
        for rank in 1..CHIPS {
            given_to(&mut built, rank);
        }
    }
    Ok(built)
}

/// The one result of `built` a second time, in a buffer of chip `rank`: what all chips read is a
/// result on each.
fn given_to(built: &mut BuiltWire, rank: u64) {
    let from = built.contract.outputs[0].view.cells[0].buffer;
    let to = BufferIxWire(built.buffers.len() as u64);
    let moved = |view: &ViewWire| {
        let mut view = view.clone();
        let cells = view.cells.iter_mut().chain(&mut view.write_units);
        cells.for_each(|c| c.buffer = to);
        view
    };
    let role = built.buffers.iter().find(|b| b.buffer == from);
    let role = BufferRoleWire {
        buffer: to,
        rank: Some(rank),
        ..role.expect("a result").clone()
    };
    built.buffers.push(role);
    let k = &mut built.contract;
    let output = OutputWire {
        view: moved(&k.outputs[0].view),
        ..k.outputs[0].clone()
    };
    k.outputs.push(output);
    let event = &mut k.events[0];
    let of = event.writes.iter().find(|v| v.cells[0].buffer == from);
    let write = moved(of.expect("the result is written"));
    event.writes.push(write);
    event.launches[0].args.push(ArgWire::Ptr {
        buffer: to,
        offset: AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        },
    });
    let target = built.binding.outputs[0].clone();
    built.binding.outputs.push(target);
}

/// Gives each unit that reads a choice an order behind the unit that makes it. The builder knows a
/// choice as chip 0's and gives a reader on another chip none, since the contracts of the mesh
/// speak for all chips; a merged unit needs none.
pub fn behind_the_choices(plans: &mut Plans, g: &ModelGraph) {
    let chooses = |n: &NodeIdWire| {
        let node = g.nodes.get(n.base.0 as usize);
        node.is_some_and(|n| {
            [own::CHOICE_BY_SCORES, own::ROUTED_CHOICE].contains(&&*g.ops[n.op].id)
        })
    };
    for plan in &mut plans.deployment.plans {
        let mut made: BTreeMap<NodeIxWire, UnitIxWire> = BTreeMap::new();
        for (i, u) in (0..).zip(&mut plan.units) {
            let read = u.binding.inputs.iter().filter(|t| chooses(&t.node));
            for unit in read.filter_map(|t| made.get(&t.node.base)) {
                if !u.waits.contains(unit) {
                    u.waits.push(*unit);
                }
            }
            let makes = u.binding.body_nodes.iter().filter(|n| chooses(n));
            made.extend(makes.map(|n| (n.base, UnitIxWire(i))));
        }
    }
}

/// **How the values of `m` lie on the chips**, as their own contracts will have them. The host has
/// the counts of closed blocks. Codes and turned numbers lie in two arrays, and the raw rows of the
/// two compressors of blocks of 4 in one: 1,024 values and gates of the attention's, then 256 of
/// the index's.
#[allow(
    dead_code,
    reason = "one of the tests that take this file stores nothing"
)]
pub fn stored_on_chips(m: &TokenModel) -> Stored {
    let rows = ChipRows {
        coded: 512,
        raw: vec![(1_024, 0, 10_240), (256, 8_192, 10_240)],
    };
    Stored {
        host_counts: true,
        chips: Some(rows),
        longest: MAX_REQUEST_TOKENS,
        ..as_stored(m).expect("formats")
    }
}

/// `plans` with the units of each step merged as far as they join, each merged unit under a made-up
/// digest: a stand-in has no origin, by which `in_programs` would name a program.
pub fn whole_steps(plans: Plans) -> Merged {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let mut made = merge(plans, &|_| Merging::WholeStep, &one).unwrap_or_else(|e| panic!("{e:?}"));
    for k in &mut made.plans.deployment.contracts {
        let mut launches = k.events.iter().flat_map(|e| &e.launches);
        if launches.any(|l| l.digest.is_empty()) {
            with_digest(k, &[7; 32]);
        }
    }
    made
}
