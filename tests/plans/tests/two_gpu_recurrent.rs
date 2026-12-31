//! **A recurrent layer split over two GPUs, on whole plans**: the law for splits by sections
//! (`coral/partition-sections`), which only such a layer needs. Its row `[q | k | v]` is one value
//! of the graph, so a GPU has a run of each of the three. The builder makes the plans of a small
//! Qwen3.6, one recurrent and one attention layer without experts, with half of the heads on each
//! GPU; the plan verifier takes them and refuses each planted wrong split for its own reason.
//!
//! The kernels are the CPU's (`coral-cpu-kernels`), each run by the GPU that the plan names. The
//! join of two halves is the CPU's contract of the same operator with a half on each GPU: a
//! stand-in, for no code of the CPU does that. Nothing here runs a plan.
//!
//! The same plans are asked for what only recurrent states or such a row have on two GPUs: that a
//! state is copied to the host and back on both, and that the two halves of each weight make up its
//! rows.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[path = "support/copy_plans.rs"]
#[allow(dead_code, reason = "each program asks its own part of it")]
mod copy_plans;

use coral_cpu_kernels::catalog_for;
use coral_test_plans::libraries::LmLibrary;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism, CONCAT};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_model_qwen36::tp2::HALVES;
use coral_plan_ir::refusal::{Refusal, Site};
use coral_plan_dataflow::reach_reindex::CAUSE_REINDEX_TARGET;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::*;
use coral_plan_schema::halves::PARTITION_SECTIONS;
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::*;
use coral_plan_schema::token_step::{ops, PromptForm, TokenModel};
use coral_test_plans::qwen36::{mixers_alone, placement, PUBLISHED};
use coral_test_plans::read::checked;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_model_qwen36::Qwen36;
use coral_plan_dataflow::host_copies::CAUSE_COPY_PART;
use coral_plan_dataflow::kept_states::CAUSE_STATE_WRITE;
use coral_plan_dataflow::restored_unit_whole::CAUSE_PAGE_PART;
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::token_step::TokenFamily;
use coral_planner_lm::plan::halves::split;
use coral_planner_lm::plan::{add_moves, TransferDirection};
use coral_test_plans::config;
use coral_test_plans::qwen36_h100::PUBLISHED as PUBLISHED_MODEL;
use copy_plans::{kept_both_ways, offload_plans, pieces_both, Said};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::LazyLock;

/// A step with a row of each request, and one with prompts in pieces, whose recurrent layer goes on
/// from row to row.
const CLASSES: [BatchBucketWire; 2] = [
    BatchBucketWire {
        requests: 4,
        tokens: 4,
    },
    BatchBucketWire {
        requests: 4,
        tokens: 8,
    },
];
/// The step with pieces.
const PIECES: BatchBucketWire = CLASSES[1];

/// The key heads and the value heads of the recurrent layer, and the numbers of one of either. With
/// these its product has as many outputs as the attention's `[query | gate]`, as in the real model:
/// the two are one operator.
const HEADS: [u64; 2] = [2, 4];
const HEAD: u64 = 24;
/// The row `[q | k | v]`.
const ROW: u64 = (2 * HEADS[0] + HEADS[1]) * HEAD;

fn model() -> TokenModel {
    let all: serde_json::Value = serde_json::from_str(PUBLISHED).expect("json");
    let mut config = all["config"].clone();
    let text = &mut config["text_config"];
    text["layer_types"]
        .as_array_mut()
        .expect("a list of layers")
        .truncate(2);
    text["num_hidden_layers"] = 2.into();
    for head in ["linear_key_head_dim", "linear_value_head_dim"] {
        text[head] = HEAD.into();
    }
    TokenModel {
        prompt: PromptForm::Pieces,
        ..mixers_alone(&config.to_string()).expect("a model")
    }
}

/// The CPU's kernel over the first `N` operations of `need`, run by the need's GPU. A copy goes by
/// the name of the GPU's first one, wherever the kernel names it: as what it computes, or as what
/// it reads and brings together.
fn on_rank<const N: usize>(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let mut kernels = catalog_for(&[need.bucket]);
    kernels.entries.retain(|e| e.covers.ops.len() == N);
    let whole = NeedWire {
        ops: need.ops.get(..N).ok_or("too few operations")?.to_vec(),
        part: PartNeedWire::Whole,
        ..need.clone()
    };
    let mut built = kernels
        .select(&whole)
        .map_err(|_| "the CPU has no kernel of these operators")?
        .built;
    if matches!(need.part, PartNeedWire::Copy { .. }) {
        let b = &mut built.binding;
        let targets = b.inputs.iter_mut().chain(&mut b.outputs);
        for n in b.body_nodes.iter_mut().chain(targets.map(|t| &mut t.node)) {
            if whole.ops.iter().any(|o| o.node == *n) {
                n.sub = 1;
            }
        }
    }
    Ok(built)
}

/// Whether `e` is the CPU's kernel that computes the one operator `id` for every row.
fn computes(e: &KernelEntryWire, id: &str) -> bool {
    matches!(&e.covers.ops[..], [o] if o.op == id && o.mode == OpModeWire::Compute && o.steps == StepsWire::All)
}

/// The join of two halves: the CPU's contract of its operator, in which GPU `q` reads half `q` and
/// writes the whole value to a buffer of its own. A step that gives fewer words than it has rows
/// joins those rows alone, which the contract names by the step's table of them.
fn join(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let id = &need
        .op_spec(&need.ops[0])
        .ok_or("an op is not in the plan's table")?
        .id;
    let kernels = catalog_for(&[need.bucket]);
    let kernel = kernels
        .entries
        .iter()
        .find(|e| computes(e, id))
        .ok_or("the CPU has no kernel of this join")?;
    let mut built = kernel.build.of(need)?;
    // The halves, the value, and the table of rows if there is one; then the second GPU's value.
    let [a, b, whole] = [0, 1, 2].map(BufferIxWire);
    let second = BufferIxWire(built.buffers.len() as u64);
    for (at, gpu) in [(0, 0), (1, 1), (2, 0)] {
        built.buffers[at].rank = Some(gpu);
    }
    built.buffers.push(BufferRoleWire {
        buffer: second,
        rank: Some(1),
        ..built.buffers[2].clone()
    });
    let there = |v: &ViewWire| {
        let mut v = v.clone();
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            assert_eq!(c.buffer, whole);
            c.buffer = second;
        }
        v
    };
    let event = &mut built.contract.events[0];
    let write = there(&event.writes[0]);
    event.writes.push(write);
    let ptr = |buffer| ArgWire::Ptr {
        buffer,
        offset: AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        },
    };
    event.launches = [(0, a, whole), (1, b, second)]
        .map(|(rank, half, value)| LaunchWire {
            kernel: 0,
            rank,
            device: need.ranks[rank as usize],
            digest: vec![0x70; 32],
            grid: vec![],
            block: vec![],
            peer: None,
            args: vec![ptr(half), ptr(value)],
            comm: Some(0),
        })
        .into();
    let output = OutputWire {
        view: there(&built.contract.outputs[0].view),
        ..built.contract.outputs[0].clone()
    };
    built.contract.outputs.push(output);
    let target = built.binding.outputs[0].clone();
    built.binding.outputs.push(target);
    Ok(built)
}

/// The kernels of two GPUs: the CPU's of one and of two operators, for a copy or a half, the
/// sampler on the first GPU alone, and the joins.
fn kernels() -> KernelCatalogWire {
    let half = |axis| PartPatternWire::Split { axis, count: 2 };
    let each = [
        PartPatternWire::Copy { count: 2 },
        half(AxisWire::Output),
        half(AxisWire::Reduction),
    ];
    let mut all = catalog_for(&CLASSES);
    let mut joins = vec![];
    for op in [CONCAT, ops::ADD] {
        let of = all
            .entries
            .iter()
            .find(|e| computes(e, op))
            .unwrap_or_else(|| panic!("no kernel of {op}"));
        for steps in [StepsWire::All, StepsWire::Emitting] {
            let mut e = of.clone();
            e.id = format!("t/join{op}/{steps:?}");
            e.covers.ops[0].steps = steps;
            e.covers.parts = vec![PartPatternWire::Whole];
            e.covers.buckets = CLASSES.to_vec();
            e.build = KernelBuild::Whole(join);
            joins.push(e);
        }
    }
    all.entries
        .retain(|e| (1..=2).contains(&e.covers.ops.len()));
    for e in &mut all.entries {
        e.covers.parts = if e.covers.ops[0].op == ops::SAMPLE {
            vec![PartPatternWire::Whole]
        } else {
            each.to_vec()
        };
        e.build = KernelBuild::Whole(if e.covers.ops.len() == 1 {
            on_rank::<1>
        } else {
            on_rank::<2>
        });
    }
    all.entries.extend(joins);
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 2,
        buckets: CLASSES.to_vec(),
    }];
    all
}

static PLANS: LazyLock<Plans> = LazyLock::new(|| {
    let at = Placement {
        devices: vec![1, 2],
        ..placement()
    };
    plans_on_gpus(&model(), &Parallelism::of(&[2], &HALVES), &kernels(), &at)
        .unwrap_or_else(|e| panic!("no plans: {e:?}"))
});

fn refusal(d: &DeploymentWire) -> Option<Refusal> {
    verify_plan::<LmLibrary>(&model_of(model().reference.data), &checked(d)).err()
}

/// The split of operator `id` over the two GPUs by its outputs, by its place in the table of
/// splits.
fn place(d: &DeploymentWire, id: &str) -> usize {
    let of = |p: &PartUseWire| {
        d.policy.ops[p.op as usize].id == id && p.extent == 2 && p.axis == AxisWire::Output
    };
    d.reference_graph
        .parts
        .iter()
        .position(of)
        .unwrap_or_else(|| panic!("{id} is not split"))
}

fn part<'d>(d: &'d mut DeploymentWire, id: &str) -> &'d mut PartUseWire {
    let at = place(d, id);
    &mut d.reference_graph.parts[at]
}

/// The slices of the row `[q | k | v]`, a GPU each.
fn row_slices(d: &mut DeploymentWire) -> OpListWire {
    part(d, "coral/conv-step")
        .out_slices
        .clone()
        .expect("slices")
}

/// One more operator in the table of `d`.
fn one_more(d: &mut DeploymentWire, id: &str, words: Vec<u64>) -> u64 {
    d.policy.ops.push(RegisteredSpecWire {
        id: id.into(),
        attributes: words,
    });
    // The graph says of each row what kind of operator it is.
    d.reference_graph.kinds.push(OpKindWire::Continuous);
    d.policy.ops.len() as u64 - 1
}

/// **The plan verifier takes the plans of both steps**, and the recurrent layer is in them as two
/// halves by the law for sections: each of its four operators, and the product that makes its row.
#[test]
fn a_recurrent_layer_on_two_gpus_is_accepted() {
    assert_eq!(refusal(&PLANS.deployment), None);
    let mut serving: Vec<BatchBucketWire> = PLANS
        .plans
        .iter()
        .filter_map(|p| match p.role {
            PlanRole::Serving(class) => Some(class),
            _ => None,
        })
        .collect();
    serving.sort_by_key(|c| c.tokens);
    assert_eq!(serving, CLASSES);
    let mut d = PLANS.deployment.clone();
    let row = row_slices(&mut d);
    let words = |d: &DeploymentWire, o: u64| {
        let r = &d.policy.ops[o as usize];
        (r.id.clone(), r.attributes.clone())
    };
    assert_eq!(row.ops.len(), 2);
    assert!(
        row.ops
            .iter()
            .all(|o| words(&d, *o).0 == "coral/section-slice"),
        "the row is cut in sections"
    );
    for id in [
        "coral/conv-shift",
        "coral/conv-step",
        "coral/gated-delta",
        "coral/gated-delta-read",
    ] {
        // The table of laws has a row for each split.
        assert_eq!(d.policy.parts[place(&d, id)].id, PARTITION_SECTIONS, "{id}");
    }
    let made = d
        .reference_graph
        .parts
        .iter()
        .filter(|p| p.out_slices.as_ref() == Some(&row))
        .filter(|p| words(&d, p.op).0 == ops::MATMUL)
        .count();
    assert_eq!(made, 1, "the product that makes the row");
}

/// **Planted: a split that is wrong in one thing.** What the law for sections refuses it says by
/// its name; what is no split of the graph at all the plan verifier says.
#[test]
fn a_wrong_split_is_refused() {
    let good = &PLANS.deployment;
    // A row that nothing names changes nothing: what is refused below is the fault, and not that
    // the table grew.
    let mut grown = good.clone();
    one_more(&mut grown, "coral/slice", vec![1, 8, 0, 4]);
    assert_eq!(refusal(&grown), None);
    let refused = |what: &str, why: &str, plant: &dyn Fn(&mut DeploymentWire)| {
        let mut d = good.clone();
        plant(&mut d);
        assert_ne!(&d, good, "{what}: nothing was planted");
        let said = format!("{:?}", refusal(&d));
        assert!(said.contains(why), "{what}: {said}");
    };
    let node =
        "a body node is not a computed node of the derived graph with the contract's op and inputs";
    let read = "partition-sections: an input's slices are not each part's run of every section or of the heads";
    let made = "partition-sections: the output's slices are not each part's run of every section or of the heads";
    // The attention's product [query | gate] is the same operator with the same words as the
    // recurrent layer's [q | k | v].
    refused("the attention's product by the recurrent row", node, &|d| {
        let row = row_slices(d);
        let matmul = |d: &DeploymentWire, o: u64| d.policy.ops[o as usize].id == ops::MATMUL;
        let recurrent = d
            .reference_graph
            .parts
            .iter()
            .find(|p| p.out_slices.as_ref() == Some(&row) && matmul(d, p.op))
            .expect("its split")
            .clone();
        let own = RewriteWire::Partition {
            axis: recurrent.axis,
            extent: recurrent.extent,
            parts: recurrent.parts,
        };
        let at = (0..d.cert.len()).find(|n| {
            d.reference_graph.nodes[*n].op == recurrent.op
                && matches!(d.cert[*n], RewriteWire::Partition { .. })
                && d.cert[*n] != own
        });
        d.cert[at.expect("the attention's product")] = own;
    });
    refused("a slice row twice with the same words", node, &|d| {
        let own = row_slices(d);
        let words: Vec<_> = own
            .ops
            .iter()
            .map(|o| d.policy.ops[*o as usize].attributes.clone())
            .collect();
        let ops = words
            .into_iter()
            .map(|w| one_more(d, "coral/section-slice", w))
            .collect();
        part(d, "coral/gated-delta").in_slices[1] = Some(OpListWire { ops });
    });
    refused("the memory one value head further", read, &|d| {
        let one = HEAD * HEAD;
        let (all, half) = (HEADS[1] * one, HEADS[1] / 2 * one);
        let ops = [one, half]
            .map(|first| one_more(d, "coral/slice", vec![1, all, first, half]))
            .into();
        part(d, "coral/gated-delta").in_slices[0] = Some(OpListWire { ops });
    });
    refused("q and k whole on one GPU", made, &|d| {
        let own = row_slices(d);
        let half = ROW / 2;
        let ops = [0, half].map(|first| one_more(d, "coral/slice", vec![1, ROW, first, half]));
        let plain = OpListWire { ops: ops.into() };
        for p in &mut d.reference_graph.parts {
            for l in p
                .in_slices
                .iter_mut()
                .chain([&mut p.out_slices])
                .filter(|l| l.as_ref() == Some(&own))
            {
                *l = Some(plain.clone());
            }
        }
    });
}

/// The plan of the step with prompts in pieces, by its number.
fn with_pieces() -> usize {
    PLANS
        .plans
        .iter()
        .position(|p| matches!(p.role, PlanRole::Serving(c) if c == PIECES))
        .expect("a serving plan")
}

/// Why the plan verifier refuses a copy of [`PLANS`] whose step with pieces `plant` changed, and
/// where: the unit and the port.
fn refused(plant: &dyn Fn(&mut PlanWire)) -> (String, Option<u64>, Option<u64>) {
    let mut d = PLANS.deployment.clone();
    let q = with_pieces();
    plant(&mut d.plans[q]);
    assert_ne!(d, PLANS.deployment, "nothing was planted");
    match refusal(&d) {
        Some(Refusal::Failed {
            cause,
            site: Site {
                plan, unit, port, ..
            },
            ..
        }) => {
            assert_eq!(plan, Some(q as u64), "{cause}");
            (cause.to_string(), unit.map(|u| u.0), port)
        }
        other => panic!("{other:?}"),
    }
}

/// The exit fact of the step with pieces that says where the second GPU's half of a recurrent state
/// ends.
fn second_state() -> usize {
    let of = |a: &AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.group.linear.constant == -2 && !target.index.words.is_empty() && target.node.sub == 2);
    PLANS.deployment.plans[with_pieces()]
        .exit
        .iter()
        .position(of)
        .expect("a state of the second GPU")
}

/// **Planted: the second GPU's state ends at the first row of the next request.** The first GPU's
/// is right.
#[test]
fn a_state_that_ends_a_row_late_on_one_gpu_is_refused() {
    let at = second_state();
    let said = refused(&|p| {
        if let AssertWire::Stores { target, .. } = &mut p.exit[at] {
            target.index.linear.constant += 1;
        }
    });
    assert_eq!(
        said,
        (CAUSE_REINDEX_TARGET.to_string(), None, Some(at as u64))
    );
}

/// **Planted: the second GPU keeps its half of a state as the first one's.** The next step would go
/// on from the wrong heads.
#[test]
fn a_state_kept_as_the_other_gpus_half_is_refused() {
    let at = second_state();
    let said = refused(&|p| {
        if let AssertWire::Stores { target, .. } = &mut p.exit[at] {
            target.node.sub = 1;
        }
    });
    assert_eq!(
        said,
        (CAUSE_REINDEX_TARGET.to_string(), None, Some(at as u64))
    );
}

/// **Planted: a recurrent layer on the second GPU goes on from the first GPU's half of the state.**
#[test]
fn a_layer_that_goes_on_from_the_other_gpus_state_is_refused() {
    let d = &PLANS.deployment;
    // The input of a unit that is the second GPU's half of a state which the unit's rows go on
    // from.
    let second = |u: &UnitWire| {
        let mut args = d.contracts[u.contract.0 as usize]
            .body
            .iter()
            .flat_map(|n| &n.args);
        let init = args.find_map(|a| {
            if let OperandWire::Carry { init, .. } = a {
                Some(*init as usize)
            } else {
                None
            }
        });
        init.filter(|i| u.binding.inputs[*i].node.sub == 2)
    };
    let (at, input) = (0..)
        .zip(&d.plans[with_pieces()].units)
        .find_map(|(n, u)| Some((n, second(u)?)))
        .expect("a unit of the second GPU");
    let said = refused(&|p| p.units[at].binding.inputs[input].node.sub = 1);
    let node =
        "a body node is not a computed node of the derived graph with the contract's op and inputs";
    assert_eq!(
        (said.0.as_str(), said.1, said.2),
        (node, Some(at as u64), None)
    );
}

/// Every slice row that the nodes of `op` name, and the words of its part.
fn slices_of(g: &ModelGraph, op: &str) -> Vec<(Vec<Vec<u64>>, u64)> {
    let mut g = g.clone();
    let s = split(&mut g, &HALVES, 2).expect("a split");
    let parts = s
        .parts
        .iter()
        .filter(|p| g.ops[p.op as usize].id == op && p.axis == AxisWire::Output);
    parts
        .map(|p| {
            let all = p.in_slices.iter().chain([&p.out_slices]);
            (
                all.map(|l| l.as_ref().map_or(vec![], |l| l.ops.clone()))
                    .collect(),
                p.extent,
            )
        })
        .collect()
}

/// **The row `[q | k | v]` is cut in one way wherever it stands**, in the published
/// Qwen3.6-35B-A3B: the five places name the same two rows of the operator table, by number.
#[test]
fn the_five_places_of_the_row_name_the_same_slices() {
    let m = Qwen36
        .read(config(PUBLISHED_MODEL).expect("a config"))
        .expect("a model");
    let row = &slices_of(&m.graph, "coral/conv-step")[0].0[3];
    assert_eq!(row.len(), 2);
    let made = slices_of(&m.graph, "coral/matmul")
        .iter()
        .filter(|(all, _)| all.last() == Some(row))
        .count();
    assert_eq!(made, 1, "the product that makes the row");
    let at = |op: &str, i: usize| slices_of(&m.graph, op)[0].0[i].clone();
    let there = [
        ("coral/conv-shift", 1),
        ("coral/conv-step", 1),
        ("coral/conv-step", 3),
        ("coral/gated-delta", 1),
        ("coral/gated-delta-read", 1),
    ];
    for (op, i) in there {
        assert_eq!(&at(op, i), row, "{op} {i}");
    }
    let mut g = m.graph.clone();
    split(&mut g, &HALVES, 2).expect("a split");
    let words = |n: u64| g.ops[n as usize].attributes.clone();
    let (q, v) = (2048, 4096);
    assert_eq!(words(row[0]), [1, 8192, q, 0, 1024, q, 0, 1024, v, 0, 2048]);
    assert_eq!(
        words(row[1]),
        [1, 8192, q, 1024, 1024, q, 1024, 1024, v, 2048, 2048]
    );
}

/// What a GPU takes of a weight: its rows, and of each section of a row the size, the first number
/// and the count.
type Cut = (u64, Vec<[u64; 3]>);

/// Whether the two GPUs' cuts of a weight leave no number out and take none twice.
fn make_up_the_rows(a: &Cut, b: &Cut) -> bool {
    let after = |x: &[u64; 3], y: &[u64; 3]| x[1] == 0 && x[2] == y[1] && y[1] + y[2] == x[0];
    let meet = |(x, y): (&[u64; 3], &[u64; 3])| x[0] == y[0] && (after(x, y) || after(y, x));
    a.0 == b.0 && !a.1.is_empty() && a.1.len() == b.1.len() && a.1.iter().zip(&b.1).all(meet)
}

/// **Each weight is whole on a GPU that has it, or the two GPUs' parts make up its rows**, section
/// by section, by the words of the load plan's own launches on the host. Planted: the second GPU
/// with the first one's half.
#[test]
fn each_weight_is_whole_or_in_two_halves() {
    let p = &*PLANS;
    let load = p
        .plans
        .iter()
        .position(|q| matches!(q.role, PlanRole::Load))
        .expect("a load plan");
    let mut taken: BTreeMap<u64, BTreeMap<u64, Option<Cut>>> = BTreeMap::new();
    for u in &p.deployment.plans[load].units {
        let launch = &p.deployment.contracts[u.contract.0 as usize].events[0].launches[0];
        // The host's unit that reads a weight. The upload after it has a peer, and a table's zeros
        // are no weight.
        let (Some(of), true) = (
            u.binding.outputs.first(),
            launch.device == 0 && launch.peer.is_none(),
        ) else {
            continue;
        };
        let number = |a: &ArgWire| match a {
            ArgWire::Scalar { value, .. } => u64::try_from(value.linear.constant).ok(),
            _ => None,
        };
        let cut = match launch.args.iter().filter_map(number).collect::<Vec<_>>()[..] {
            [_] => None,
            [rows, columns, first, count, _] => Some((rows, vec![[columns, first, count]])),
            [rows, _, _, ref runs @ ..] => {
                Some((rows, runs.chunks(3).map(|r| [r[0], r[1], r[2]]).collect()))
            }
            ref other => panic!("a launch of the words {other:?}"),
        };
        assert!(
            taken
                .entry(of.node.base.0)
                .or_default()
                .insert(launch.rank, cut)
                .is_none(),
            "read twice for a GPU"
        );
    }
    let (mut whole, mut halved, mut by_section) = (0, 0, vec![]);
    let weights = model().reference.data.weights;
    for w in &weights {
        let by = taken.remove(&w.node.0).unwrap_or_default();
        match by.values().collect::<Vec<_>>()[..] {
            [None] | [None, None] => whole += 1,
            [Some(a), Some(b)] if make_up_the_rows(a, b) => {
                assert!(!make_up_the_rows(a, a), "the planted fault was not seen");
                halved += 1;
                if a.1.len() == 3 {
                    by_section.push(&w.tensors[0].name[..]);
                }
            }
            _ => panic!("{:?}: {by:?}", w.tensors.first().map(|t| &t.name)),
        }
    }
    assert!(
        taken.is_empty(),
        "read, and no weight of the model: {taken:?}"
    );
    // The two of the recurrent layer whose rows are those of the row [q | k | v].
    by_section.sort_unstable();
    let layer = |name: &str| by_section.iter().filter(|n| n.ends_with(name)).count();
    assert_eq!(
        (
            by_section.len(),
            layer("linear_attn.conv1d.weight"),
            layer("linear_attn.in_proj_qkv.weight")
        ),
        (2, 1, 1),
        "{by_section:?}"
    );
    assert!(
        whole > 0 && halved > by_section.len(),
        "{whole} whole, {halved} in halves"
    );
}

/// **The engine finds the places of a record of each step**, with the states of both GPUs.
#[test]
fn a_record_of_each_step_has_its_places() {
    let d = checked(&PLANS.deployment);
    let serving = (0..)
        .zip(&PLANS.plans)
        .filter(|(_, p)| matches!(p.role, PlanRole::Serving(_)));
    for (q, plan) in serving {
        let places = open_places(&d, q, &mut 0);
        assert!(places.is_ok(), "{:?}: {:?}", plan.role, places.err());
    }
}

/// A copy of [`PLANS`], for the plans that copy to be added.
fn copied() -> Plans {
    let p = &*PLANS;
    Plans {
        deployment: p.deployment.clone(),
        origins: p.origins.clone(),
        plans: p.plans.clone(),
        stores: p.stores.clone(),
        store_of: p.store_of.clone(),
        unstated: p.unstated.clone(),
        regions: p.regions.clone(),
        work: p.work,
    }
}

/// The causes of the checks of kept values, by their names.
fn refused_causes(said: &[Said]) -> Vec<(&'static str, &str)> {
    said.iter()
        .filter_map(|(name, no, _)| Some((*name, no.as_ref()?.cause.as_str())))
        .collect()
}

/// The last plan with a role that `is` says.
fn last(p: &mut Plans, is: impl Fn(&PlanRole) -> bool) -> &mut PlanWire {
    let at = p
        .plans
        .iter()
        .rposition(|o| is(&o.role))
        .expect("a plan that copies");
    &mut p.deployment.plans[at]
}

/// **One record copies a page's and a state's pieces on both GPUs**, and brings them back on both:
/// one of two GPUs left out is refused.
#[test]
fn pages_and_states_come_back_on_both_gpus() {
    let both = kept_both_ways(copied(), &[1, 2], |_| {}).expect("plans that copy");
    println!("both ways: {both:?}");
    assert_eq!(refused_causes(&both), []);
    let page = |r: &PlanRole| {
        matches!(
            r,
            PlanRole::MovesPages {
                direction: TransferDirection::Restore,
                ..
            }
        )
    };
    let state = |r: &PlanRole| {
        matches!(
            r,
            PlanRole::MovesState {
                direction: TransferDirection::Restore,
                ..
            }
        )
    };
    // The second GPU's copies, and what the plan says of the values in their targets.
    let first_alone = |p: &mut PlanWire| {
        let second: BTreeSet<_> = p
            .units
            .iter()
            .filter(|u| u.stream.0 == 1)
            .flat_map(|u| u.binding.outputs.iter().map(|t| t.node.clone()))
            .collect();
        assert!(!second.is_empty());
        p.units.retain(|u| u.stream.0 != 1);
        p.exit.retain(
            |a| !matches!(a, AssertWire::Stores { target, .. } if second.contains(&target.node)),
        );
    };
    let said =
        kept_both_ways(copied(), &[1], |p| first_alone(last(p, page))).expect("plans that copy");
    assert_eq!(refused_causes(&said), [("pages", CAUSE_PAGE_PART)]);
    let said =
        kept_both_ways(copied(), &[1], |p| first_alone(last(p, state))).expect("plans that copy");
    assert_eq!(refused_causes(&said), [("states", CAUSE_STATE_WRITE)]);
    // Left out on the way there, each plan is right of itself, and what comes back was never taken
    // along.
    let page_out = |r: &PlanRole| {
        matches!(
            r,
            PlanRole::MovesPages {
                direction: TransferDirection::Offload,
                ..
            }
        )
    };
    let state_out = |r: &PlanRole| {
        matches!(
            r,
            PlanRole::MovesState {
                direction: TransferDirection::Offload,
                ..
            }
        )
    };
    let said = kept_both_ways(copied(), &[1], |p| first_alone(last(p, page_out)))
        .expect("plans that copy");
    assert_eq!(refused_causes(&said), [("whole", CAUSE_COPY_PART)]);
    let said = kept_both_ways(copied(), &[1], |p| first_alone(last(p, state_out)))
        .expect("plans that copy");
    assert_eq!(refused_causes(&said), [("whole", CAUSE_COPY_PART)]);
}

/// **`verify_plan` takes the plans of two GPUs with every plan that copies.**
#[test]
fn the_plan_check_takes_both_ways_on_two_gpus() {
    let mut p = copied();
    add_moves(&mut p, &[1, 2], &[1]).expect("plans that copy");
    for (ours, theirs) in pieces_both(&p).expect("caches and states") {
        assert!(!ours.is_empty());
        assert_eq!(ours, theirs, "a place is cut in another order");
    }
    assert_eq!(refusal(&p.deployment), None);
}

/// **There the copies stay on the steps' queue**: on the copy stream a record waits for them by one
/// end, which is of one GPU. Nothing is refused for it.
#[test]
fn on_two_gpus_no_copy_uses_the_copy_stream() {
    let mut p = copied();
    add_moves(&mut p, &[1], &[1]).expect("plans that copy");
    assert!(!copy_plans::copies_use_copy_stream(
        &p,
        &checked(&p.deployment)
    ));
}

/// **A session finds the plans of a transfer on two GPUs**: pages out by 1, 8 and 32, one page
/// back, and a state both ways, each with its pieces on both.
#[test]
fn a_session_finds_the_offload_plans_on_two_gpus() {
    assert_eq!(
        offload_plans::<LmLibrary>(copied(), &[1, 8, 32]),
        Ok((vec![1, 8, 32], true, Some(true)))
    );
}
