//! **Every kernel entry of Qwen3.6's FP8 catalog against the model's own FP8 graph.** A plan's
//! entry covers the next nodes in their order, so a contract that lists its operations otherwise is
//! right in itself and is never picked. Here the builder asks the catalog at every step of the
//! graph, and goes on past what nothing covers.
//!
//! No plan is built here: `tests/qwen36_h100_fp8_plan` does that.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]

use coral_qwen36_h100::H100_QWEN36;
use coral_kernel_h100::contracts::rows::experts_folded_many_fp8::folded_many_experts_fp8;
use coral_kernel_h100::contracts::rows::experts_folded_sorted_fp8::folded_sorted_experts_fp8;
use coral_kernel_h100::contracts::rows::experts_fp8::folded_experts_fp8;
use coral_kernel_h100::contracts::rows::experts_in_two_fp8::experts_in_two_fp8;
use coral_qwen36_h100_kernels::fp8 as fp8_catalog;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::kernel::BatchBucketWire;
use coral_kernel_h100::pools::HEADS_16_2;
use coral_planner_lm::plan::frame::{Pool, PoolRegion, PoolUnits};
use coral_planner_lm::plan::{survey, PlanLayout, Target};
use coral_model_qwen36::fp8_codec_specs;
use coral_model_qwen36::config::Qwen36Config;
use coral_model_qwen36::graph::{MixerNodes, Qwen36Model};
use coral_plan_schema::data::PolicyWire;
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::select::SelectError;
use coral_test_plans::config;
use coral_test_plans::qwen36_h100::{
    placement, with_classes_up_to, PAGES, PUBLISHED, PUBLISHED_FP8 as FP8,
};
use coral_qwen36_h100_fp8::kernels::PREFERENCES_WITH_DRAFTS;
use coral_qwen36_h100_fp8::H100_QWEN36_FP8;
use std::collections::{BTreeMap, BTreeSet};

/// What the catalog answers over the whole graph.
struct Asked {
    /// The entries that cover some step.
    picked: BTreeSet<String>,
    /// The operations that nothing covers, by their words, and how often.
    gaps: BTreeMap<(String, Vec<u64>), usize>,
}

/// The stores of the model as its server form has them: a page for each attention layer, and for
/// each recurrent layer a state of the convolution and one of the memory. With the region of each
/// node.
fn regions(m: &Qwen36Model, slots: u64) -> (Vec<PoolRegion>, Vec<Option<u64>>) {
    let numbers = |n: NodeIxWire| m.graph.nodes[n.0 as usize].len;
    let (mut regions, mut region_of) = (vec![], vec![None; m.graph.nodes.len()]);
    let mut add = |region: PoolRegion, nodes: &[NodeIxWire]| {
        nodes
            .iter()
            .for_each(|n| region_of[n.0 as usize] = Some(regions.len() as u64));
        regions.push(region);
    };
    let state = |bytes: u64| PoolRegion {
        store: 1,
        cells_per_unit: 1,
        unit_bytes: bytes,
        units: PoolUnits::Fixed(1 + slots),
        steps_read: None,
        stated: true,
    };
    for layer in &m.layers {
        match &layer.mixer {
            MixerNodes::Attention(a) => {
                let row = 2 * (numbers(a.rotated[1]) + numbers(a.kv[1]));
                let cells = HEADS_16_2.PAGE as u64;
                let nodes: Vec<_> = (layer.norm_in.0..=layer.sum_experts.0)
                    .map(NodeIxWire)
                    .collect();
                add(
                    PoolRegion {
                        store: 0,
                        cells_per_unit: cells,
                        unit_bytes: cells * row,
                        units: PoolUnits::Pages(ParamIxWire(0)),
                        steps_read: None,
                        stated: true,
                    },
                    &nodes,
                );
            }
            MixerNodes::Recurrent(r) => {
                add(state(2 * numbers(r.kept_inputs)), &[r.kept_inputs, r.conv]);
                add(state(4 * numbers(r.memory)), &[r.memory, r.read]);
            }
        }
    }
    (regions, region_of)
}

/// `catalog` asked at every step of the graph of the checkpoint in `text`, for its class `class`;
/// `all_give`: every row of a step gives a token, so no table of picks names them.
fn asked(text: &str, catalog: KernelCatalogWire, class: usize, all_give: bool) -> Asked {
    let read = Qwen36Config::read(&mut config(text).expect("a configuration"))
        .expect("a model of this family");
    let m = Qwen36Model::new(read).expect("its graph");
    let at = placement(PAGES);
    let (regions, region_of) = regions(&m, at.slots);
    let target = Target {
        device_kind: at.device_kind,
        backend: at.backend,
        ranks: at.devices,
        classes: catalog.batch_buckets[0].buckets.clone(),
        pool: Pool {
            regions,
            once: false,
        },
        pages: at.pages.iter().map(|n| (*n as i64, *n as i64)).collect(),
        slots: at.slots,
        width: std::num::NonZeroU64::MIN,
        silent_steps: !all_give,
        copy_digest: at.copy_digest,
        host_copy_digest: at.host_copy_digest,
        host_slice_digest: at.host_slice_digest,
        host_read_digest: at.host_read_digest,
    };
    let policy = PolicyWire {
        ops: m.graph.registered_specs(),
        codecs: fp8_codec_specs(),
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let step = m.step();
    let g1 = step.graph_data(&m.graph).expect("the graph as data");
    let layer_of = |n: NodeIxWire| region_of[n.0 as usize];
    let layout = PlanLayout::one_device(&m.graph, g1, policy, step.leaf_codecs(), &layer_of)
        .expect("a layout");
    let mut out = Asked {
        picked: BTreeSet::new(),
        gaps: BTreeMap::new(),
    };
    for (at, answer) in survey(&layout, &catalog, &target, class) {
        match answer {
            Ok((entry, _)) => drop(out.picked.insert(entry)),
            Err(SelectError::Uncovered(u)) => {
                *out.gaps.entry((u.op.clone(), u.words.clone())).or_default() += 1
            }
            Err(other) => panic!("step {at}: {other:?}"),
        }
    }
    out
}

/// The entries of `catalog` for the class with `rows` rows that a plan asks for along its graph:
/// all but the one that brings in the token of the step before, which a plan asks for beside the
/// graph, and the entries of the other kind of step. Where every row gives a token (`all_give`)
/// these are the gather of the picked rows with the head and the sampler after it, else the head
/// and the sampler of all rows. A step of one row has no gather. `head`: the name of the
/// checkpoint's product for the words.
fn of_class(
    catalog: &KernelCatalogWire,
    rows: u64,
    all_give: bool,
    head: &str,
) -> BTreeSet<String> {
    let entries = catalog
        .entries
        .iter()
        .filter(|e| e.covers.buckets.iter().any(|c| c.tokens == rows));
    let mut all: BTreeSet<_> = entries.map(|e| e.id.clone()).collect();
    let emitting = format!("{head}_emitting");
    let other: &[&str] = match all_give {
        // A step with a piece of a prompt has more rows than tokens. What feeds a row its token on
        // the device is there at every size, and only plans with that edge take it
        // (`feed/models.rs`): these have none.
        _ if rows > 32 => &["ind_2e3ec014_sm90"],
        true if rows == 1 => &["ind_2e3ec014_sm90"],
        true => &[
            "ind_2e3ec014_sm90",
            "head_rows_bf16",
            &emitting,
            "sample_bf16",
        ],
        false => &["ind_2e3ec014_sm90", head, "sample_bf16.rows"],
    };
    for beside in other {
        assert!(
            all.remove(&format!("coral.h100/{beside}")),
            "{rows} rows: {beside}"
        );
    }
    all
}

/// The classes of up to 8 requests with their rows, each for both kinds of step.
fn classes() -> impl Iterator<Item = (usize, u64, bool)> {
    [2, 4, 8]
        .into_iter()
        .enumerate()
        .flat_map(|(class, rows)| [false, true].map(|all_give| (class, rows, all_give)))
}

/// The control: over the 16-bit graph, whose plans are built and checked elsewhere, the same
/// questions leave no gap and pick every entry but the six whose operations the folded experts
/// compute: the experts apart, by the tile of the class, and the shared expert's five.
#[test]
fn every_entry_of_the_16_bit_catalog_is_picked_but_those_in_the_fold() {
    let tiles = [
        "m16_n32_k64_g1_w4_s4",
        "m16_n32_k64_g1_w4_s3",
        "m16_n128_k128_g1_w8_s3",
    ];
    for (class, rows, all_give) in classes() {
        let a = asked(
            PUBLISHED,
            with_classes_up_to(8, (H100_QWEN36.catalog)()),
            class,
            all_give,
        );
        assert_eq!(
            a.gaps,
            BTreeMap::new(),
            "{rows} rows, every row gives a word: {all_give}"
        );
        let experts = format!("q36_bf16_up_naive_{}", tiles[class]);
        let shared = [
            "lt_q36_shared_gu",
            "vllm034_silu_and_mul_bf16_v8",
            "lt_q36_shared_down",
            "lt_q36_shared_gate",
        ];
        let in_the_fold = [
            &shared[..],
            &[experts.as_str(), "moe_shared_gate_add_bf16_h2048"],
        ]
        .concat();
        let mut all = of_class(&(H100_QWEN36.catalog)(), rows, all_give, "lt_q36_head");
        for entry in in_the_fold {
            assert!(
                all.remove(&format!("coral.h100/{entry}")),
                "{rows} rows: {entry}"
            );
        }
        assert_eq!(a.picked, all, "{rows} rows");
    }
}

/// The same of the FP8 graph and its catalog, at all 21 sizes, those of its server among them: no
/// step is left without a kernel, and every entry is picked. The wide sizes have one kind of step,
/// since a piece of a prompt gives one token at most, and so has that of one row, which gives its
/// token.
#[test]
fn every_entry_of_the_fp8_catalog_is_picked() {
    let words = [2, 3, 4, 7, 8, 16, 24, 32]
        .map(|rows| [(rows, false), (rows, true)])
        .concat();
    let pieces = [
        64, 96, 512, 768, 1024, 1280, 2048, 4096, 6144, 8192, 12_288, 16_384,
    ]
    .map(|rows| (rows, false));
    let one_each = [1, 2, 3, 4, 7, 8, 16, 24, 32].map(|n| BatchBucketWire {
        requests: n,
        tokens: n,
    });
    let prompts = pieces.map(|(rows, _)| BatchBucketWire {
        requests: 32,
        tokens: rows,
    });
    let sizes = [&one_each[..], &prompts[..]].concat();
    let server = (H100_QWEN36_FP8.catalog)();
    assert!(
        server.batch_buckets[0]
            .buckets
            .iter()
            .all(|c| sizes.contains(c)),
        "a size of the server that is not asked"
    );
    let catalog = || {
        fp8_catalog::catalog_for(KernelChoice {
            classes: &sizes,
            preferences: PREFERENCES_WITH_DRAFTS,
        })
    };
    for (rows, all_give) in [vec![(1, true)], words, pieces.to_vec()].concat() {
        let class = sizes
            .iter()
            .position(|c| c.tokens == rows)
            .unwrap_or_else(|| panic!("no step of {rows} rows"));
        let a = asked(FP8, catalog(), class, all_give);
        assert_eq!(
            a.gaps,
            BTreeMap::new(),
            "{rows} rows, every row gives a word: {all_give}"
        );
        assert_eq!(
            a.picked,
            of_class(&catalog(), rows, all_give, "lt_q36fp8_head"),
            "{rows} rows"
        );
    }
}

/// An operation: its name and its words.
type Op = (String, Vec<u64>);

/// The operations of the first layer's experts in the graph of the FP8 checkpoint, in its order,
/// after the choice and its weights.
fn experts_of_the_graph() -> Vec<Op> {
    let read = Qwen36Config::read(&mut config(FP8).expect("a configuration"))
        .expect("a model of this family");
    let m = Qwen36Model::new(read).expect("its graph");
    let (specs, experts) = (m.graph.registered_specs(), m.layers[0].experts);
    let nodes = &m.graph.nodes[experts.weights.0 as usize + 1..=experts.out.0 as usize];
    nodes
        .iter()
        .map(|n| &specs[n.op])
        .map(|o| (o.id.clone(), o.attributes.clone()))
        .collect()
}

/// The operations of row `$nth` of `$contract` for `$rows` rows, one for each node of its body.
/// `$more`: what else the row takes.
macro_rules! operations {
    ($contract:ident, $nth:expr, $rows:expr $(, $more:expr)*) => {{
        let variant = $contract::variant($nth, ParamIxWire(7), $rows $(, $more)*).expect("a row");
        let ops = variant.ops().expect("operations");
        let words = |w: &[Option<u64>]| w.iter().map(|w| w.expect("a word that is known")).collect::<Vec<_>>();
        let body = variant.contract().expect("a contract").body;
        body.iter().map(|n| &ops[n.op as usize]).map(|o| (o.1.to_string(), words(&o.2))).collect::<Vec<Op>>()
    }};
}

/// **The folds list the operations of the model's graph**, in its order. A list that is not whole
/// is in no plan.
#[test]
fn the_folds_list_the_operations_of_the_graph() {
    let whole = experts_of_the_graph();
    assert_eq!(whole.len(), 22);
    for (nth, rows) in [(0, 8), (1, 32)] {
        assert_eq!(
            operations!(folded_sorted_experts_fp8, nth, rows, ParamIxWire(8), 32),
            whole,
            "in the order, {rows} rows"
        );
    }
    for rows in [96, 512, 8192] {
        assert_eq!(
            operations!(folded_many_experts_fp8, 0, rows, ParamIxWire(8), 32),
            whole,
            "in the order, {rows} rows"
        );
    }
    for rows in [512, 8192] {
        assert_eq!(
            operations!(experts_in_two_fp8, 0, rows, ParamIxWire(8), 32),
            whole,
            "on our two kernels, {rows} rows"
        );
    }
    for rows in [1, 4, 7] {
        assert_eq!(
            operations!(folded_experts_fp8, 0, rows, ParamIxWire(8), 32),
            whole,
            "one GPU, {rows} rows"
        );
    }
}
