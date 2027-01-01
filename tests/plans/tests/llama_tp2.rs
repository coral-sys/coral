//! Llama 3.1 8B over two devices: the partition rows the plan builder writes, run through the law
//! that judges them, over all 32 layers. Each kind of mistake has a twin the check refuses.
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_model_llama31::tp2::HALVES;
use coral_model_llama31::{Config, Model};
use coral_planner_lm::plan::halves::{split, Split};
use coral_planner_lm::plan::one_card::{target, StepsKept};
use coral_planner_lm::plan::{Src, WalkStep};
use coral_planner_lm::walk::Item;
use coral_graph_ir::plugin::law::LawSpec;
use coral_graph_ir::plugin::list::IdList;
use coral_graph_ir::plugin::op::OpList;
use coral_plan_schema::data::{AxisWire, PartUseWire, RewriteWire};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::PartNeedWire;
use coral_plan_schema::token_step::ops;
use coral_test_plans::llama;
use coral_test_plans::read::{checked, nothing};
use coral_test_plans::{config, Law, Ops};

/// The published settings of Llama 3.1 8B that Coral reads (`std/models/configs/README.md`).
const LLAMA31_8B_CONFIG: &str = include_str!("../../../std/models/configs/llama31_8b.config.json");

fn llama_8b_config() -> Result<Config, String> {
    Config::read(&mut config(LLAMA31_8B_CONFIG)?).map_err(|e| format!("{e:?}"))
}

fn plan(c: Config) -> Result<(Model, ModelGraph, Split), String> {
    let m = Model::new(c)?;
    let mut g = m.graph.clone();
    let s = split(&mut g, &HALVES, 2)?;
    Ok((m, g, s))
}

fn check(g: &ModelGraph, u: &PartUseWire) -> Result<(), &'static str> {
    let mut d = nothing();
    d.policy.ops = g.registered_specs();
    d.reference_graph.parts = vec![u.clone()];
    let d = checked(&d);
    <Law as LawSpec<Ops>>::check_part(&d.policy.ops, &[], &d.reference_graph.parts[0])
}

fn same_axis(a: &AxisWire, b: &AxisWire) -> bool {
    core::mem::discriminant(a) == core::mem::discriminant(b)
}

/// The partition row of a node, by its op and axis.
fn row_of<'a>(g: &ModelGraph, s: &'a Split, n: NodeIxWire) -> Option<&'a PartUseWire> {
    let (_, axis) = s.nodes.iter().find(|(m, _)| *m == n)?;
    let op = g.nodes[n.0 as usize].op as u64;
    s.parts
        .iter()
        .find(|p| p.op == op && same_axis(&p.axis, axis))
}

/// The nodes that a two-device plan splits by their op, found from the graph alone, and that `s`
/// leaves whole.
fn left_whole(g: &ModelGraph, s: &Split) -> Vec<u64> {
    let splits = [
        "coral/matmul",
        "coral/rotate",
        "coral/attention",
        "coral/gated-silu",
    ];
    (0..g.nodes.len() as u64)
        .filter(|&n| splits.contains(&g.ops[g.nodes[n as usize].op].id.as_str()))
        .filter(|&n| !s.nodes.iter().any(|(m, _)| m.0 == n))
        .collect()
}

#[test]
fn every_partition_row_passes_the_law() -> Result<(), String> {
    let (_, g, s) = plan(llama_8b_config()?)?;
    assert_eq!(s.parts.len(), s.laws.len());
    for (i, u) in s.parts.iter().enumerate() {
        let op = &g.ops[u.op as usize];
        assert_eq!(
            check(&g, u),
            Ok(()),
            "row {i}: {} {:?}",
            op.id,
            op.attributes
        );
    }
    Ok(())
}

/// Every split node has its row, and every product, rotation, attention and gate of the 32 layers
/// is split.
#[test]
fn every_layer_is_split() -> Result<(), String> {
    let (_, g, s) = plan(llama_8b_config()?)?;
    assert_eq!(left_whole(&g, &s), Vec::<u64>::new());
    assert_eq!(s.nodes.len(), 32 * 11 + 1);
    assert!(s.nodes.iter().all(|(n, _)| row_of(&g, &s, *n).is_some()));
    Ok(())
}

/// Each computed node is split, or it is the sampler, which runs once, or each device computes it
/// whole.
#[test]
fn every_other_node_is_computed_on_both_devices() -> Result<(), String> {
    let (m, g, s) = plan(llama_8b_config()?)?;
    let mut both = std::collections::BTreeMap::new();
    for n in (0..g.nodes.len() as u64).map(NodeIxWire) {
        let leaf = matches!(g.kind(n), Kind::Weight | Kind::ClientInput);
        if !leaf && n != m.sample && row_of(&g, &s, n).is_none() {
            *both
                .entry(g.ops[g.nodes[n.0 as usize].op].id.as_str())
                .or_insert(0) += 1;
        }
    }
    let want = [
        ("coral/add", 64),
        // The embedding, and the rotary table read by position.
        ("coral/lookup", 2),
        // Its cosines and its sines.
        ("coral/repeat-slice", 2),
        ("coral/rms-norm", 65),
    ];
    assert_eq!(both, want.into());
    Ok(())
}

/// An input read in parts comes from a weight or from a node split the same way: then core hands
/// part to part. Anything else would gather a value and cut it again.
#[test]
fn split_values_pass_from_part_to_part() -> Result<(), String> {
    let (_, g, s) = plan(llama_8b_config()?)?;
    let mut passed = 0;
    for (n, _) in &s.nodes {
        let u = row_of(&g, &s, *n).ok_or("no row")?;
        let inputs = &g.nodes[n.0 as usize].inputs;
        assert_eq!(u.in_slices.len(), inputs.len(), "node {}", n.0);
        for (slices, (source, _)) in u.in_slices.iter().zip(inputs) {
            let Some(cut) = slices else { continue };
            if g.kind(*source) == Kind::Weight {
                continue;
            }
            let out = row_of(&g, &s, *source)
                .and_then(|p| p.out_slices.as_ref())
                .map(|l| &l.ops);
            assert_eq!(
                out,
                Some(&cut.ops),
                "node {} reads node {} in parts",
                n.0,
                source.0
            );
            passed += 1;
        }
    }
    // A layer: two rotations, attention's three inputs, o, the gate's two inputs, down.
    assert_eq!(passed, 32 * 9);
    Ok(())
}

/// The words of every dense op row, the added ones too, are ones its operator accepts; and each
/// node's length is the one its operator gives for its inputs.
#[test]
fn op_rows_fit_their_operators() -> Result<(), String> {
    let (_, g, _) = plan(llama_8b_config()?)?;
    for r in &g.ops {
        if let Some(i) = <Ops as IdList>::find(&r.id) {
            assert!(
                <Ops as OpList>::check_at(i, &r.attributes).is_some(),
                "{} refuses {:?}",
                r.id,
                r.attributes
            );
        }
    }
    let mut checked = std::collections::BTreeMap::new();
    for (n, node) in g.nodes.iter().enumerate() {
        let r = &g.ops[node.op];
        // A leaf computes nothing: its length comes from the request or the checkpoint.
        if r.id == "coral/input" || r.id == "coral/weight" {
            continue;
        }
        if let Some(i) = <Ops as IdList>::find(&r.id) {
            let lens: Vec<u64> = node
                .inputs
                .iter()
                .map(|(s, _)| g.nodes[s.0 as usize].len)
                .collect();
            assert_eq!(
                <Ops as OpList>::out_len_at(i, &r.attributes, &lens),
                Some(node.len),
                "node {n}: {} {:?}",
                r.id,
                r.attributes
            );
            *checked.entry(r.id.as_str()).or_insert(0) += 1;
        }
    }
    let want = [
        ("coral/add", 64),
        ("coral/attention", 32),
        ("coral/gated-silu", 32),
        // The embedding, and the rotary table read by position.
        ("coral/lookup", 2),
        ("coral/matmul", 32 * 7 + 1),
        // The cosines and the sines of the rotary table.
        ("coral/repeat-slice", 2),
        ("coral/rms-norm", 65),
        ("coral/rotate", 64),
        ("coral/sample", 1),
    ];
    assert_eq!(checked, want.into());
    Ok(())
}

#[test]
fn a_wrong_axis_is_refused() -> Result<(), String> {
    let (_, g, s) = plan(llama_8b_config()?)?;
    for mut u in s.parts {
        let words = &g.ops[u.op as usize].attributes;
        u.axis = match u.axis {
            AxisWire::Output => AxisWire::Reduction,
            _ => AxisWire::Output,
        };
        assert!(check(&g, &u).is_err(), "{words:?} passes on the other axis");
        u.axis = AxisWire::Expert;
        assert_eq!(
            check(&g, &u),
            Err("partition: no split of this op along this axis is proved")
        );
    }
    Ok(())
}

/// One key head cannot be halved. The builder refuses the first node that would, and the law
/// refuses the rows that name heads in a plan from elsewhere.
#[test]
fn a_head_count_that_does_not_divide_is_refused() -> Result<(), String> {
    let why = plan(Config {
        kv_heads: 1,
        ..llama_8b_config()?
    })
    .err()
    .ok_or("one key head was halved")?;
    assert!(
        why.ends_with("(coral/rotate): heads or columns: 1 has no 2 equal parts"),
        "{why}"
    );
    let (m, mut g, s) = plan(llama_8b_config()?)?;
    // The word that counts the key heads, of the keys' rotation and of attention. An attention over
    // one key head has a split of its own, by the query heads: the plan's parts, each over half of
    // the key heads, are not that split's.
    let uneven = "partition: the extent does not divide the split dimension";
    let other_parts = "partition: a part's op is not the split op at the part's size";
    for (n, heads, cause) in [
        (m.layers[0].rotated[1], 1, uneven),
        (m.layers[0].attention, 2, other_parts),
    ] {
        let op = g.nodes[n.0 as usize].op;
        g.ops[op].attributes[heads] = 1;
        assert_eq!(check(&g, row_of(&g, &s, n).ok_or("no row")?), Err(cause));
    }
    Ok(())
}

/// One layer left whole computes the same values, so no law refuses it. It is a plan that does not
/// split its work, and `every_layer_is_split` is what notices.
#[test]
fn a_layer_left_whole_is_noticed() -> Result<(), String> {
    let (m, g, mut s) = plan(llama_8b_config()?)?;
    let first = m.layers[17].qkv[0].0;
    let last = m.layers[17].down.0;
    s.nodes.retain(|(n, _)| !(first..=last).contains(&n.0));
    let whole = left_whole(&g, &s);
    assert_eq!(whole.len(), 11);
    assert!(whole.iter().all(|n| (first..=last).contains(n)));
    Ok(())
}

/// **Each of two cards holds half of a layer's page**: the planner's own pool of the served
/// placement, 32 KiB of the 64 KiB that one card has. The pool that tests put together by hand is
/// the same one.
#[test]
fn two_cards_hold_half_of_each_page() -> Result<(), String> {
    let m = Model::new(llama_8b_config()?)?;
    let taken = m.token_model(m.reference().map_err(|e| format!("{e:?}"))?);
    let kernels = llama::catalog();
    for (gpus, bytes) in [(1, 65_536), (2, 32_768)] {
        let at = target(
            &taken,
            &kernels,
            &llama::placement(gpus),
            StepsKept::ONE_STEP,
            None,
            &[],
        );
        let pool = at.map_err(|e| format!("{e:?}"))?.pool;
        assert_eq!(
            pool.regions
                .iter()
                .map(|r| r.unit_bytes)
                .collect::<Vec<_>>(),
            [bytes; 32],
            "{gpus} GPUs"
        );
        assert_eq!(pool, llama::pool(&m, 16, gpus));
    }
    Ok(())
}

#[test]
fn the_8b_two_device_walk_has_parts_copies_and_joins() -> Result<(), String> {
    let (m, g, s) = plan(llama_8b_config()?)?;
    let steps = s.steps(&g).expect("steps");
    let joint: Vec<&WalkStep> = steps.iter().filter(|x| x.joint).collect();
    // o and down a layer, and the head.
    assert_eq!(joint.len(), 32 * 2 + 1);
    assert!(joint
        .iter()
        .all(|x| x.rank == 0 && x.part == PartNeedWire::Whole));
    // The sampler is one step of rank 0, whole, on the joined logits.
    let sampled: Vec<&WalkStep> = steps
        .iter()
        .filter(|x| x.item == Item::Compute(m.sample))
        .collect();
    assert!(
        matches!(sampled[..], [x] if (x.rank, x.joint) == (0, false) && x.part == PartNeedWire::Whole)
    );
    assert_eq!(sampled[0].inputs[0], Src::Node(m.logits, 0));
    let l = &m.layers[0];
    // q's parts read the norm's copy and the weight's two slice nodes.
    let q: Vec<&WalkStep> = steps
        .iter()
        .filter(|x| x.item == Item::Compute(l.qkv[0]))
        .collect();
    assert_eq!(q.len(), 2);
    assert_eq!(q[1].node, Src::Node(l.qkv[0], 2));
    assert_eq!(q[0].len * 2, g.nodes[l.qkv[0].0 as usize].len);
    assert!(matches!(q[0].inputs[0], Src::Copy(..)));
    assert!(
        matches!((q[0].inputs[1], q[1].inputs[1]), (Src::Node(w, a), Src::Node(_, b)) if g.kind(w) == Kind::Weight && a != b)
    );
    // Attention reads the rotated parts, chained.
    let a = steps
        .iter()
        .find(|x| x.item == Item::Compute(l.attention) && x.rank == 1)
        .expect("attention");
    assert_eq!(a.inputs[0], Src::Node(l.rotated[0], 2));
    // Between joins, rank 0's steps come before rank 1's.
    for w in steps.split(|x| x.joint) {
        let first_one = w.iter().position(|x| x.rank == 1).unwrap_or(w.len());
        assert!(w[first_one..].iter().all(|x| x.rank == 1));
    }
    Ok(())
}

#[test]
fn the_8b_split_chains_every_producer_to_its_consumer() -> Result<(), String> {
    let (m, g, s) = plan(llama_8b_config()?)?;
    let model_rows = m.graph.ops.len();
    // The model's rows are untouched; the split only appends.
    assert_eq!(g.ops[..model_rows], m.graph.ops[..]);
    // 11 split nodes a layer and the head.
    assert_eq!(s.nodes.len(), 32 * 11 + 1);
    // One row per distinct (op, axis): q (Output) and o (Reduction) share an op; k and v, gate and
    // up share rows. q, k|v, rotate q, rotate k, attention, o, gate|up, gated-silu, down, head.
    assert_eq!(s.parts.len(), 10);
    assert_eq!(s.laws.len(), s.parts.len());
    let row = |op: u64| {
        s.parts
            .iter()
            .find(|p| p.op == op && matches!(p.axis, AxisWire::Output))
            .expect("row")
    };
    let l = &m.layers[0];
    let op = |n: NodeIxWire| m.graph.nodes[n.0 as usize].op as u64;
    // Chaining: a consumer's sliced input is its producer's output slices, op for op.
    let q = row(op(l.qkv[0]));
    let rq = row(op(l.rotated[0]));
    assert_eq!(
        rq.in_slices[0].as_ref().map(|o| o.ops.clone()),
        q.out_slices.as_ref().map(|o| o.ops.clone())
    );
    let attn = row(op(l.attention));
    let v = row(op(l.qkv[2]));
    assert_eq!(
        attn.in_slices[2].as_ref().map(|o| o.ops.clone()),
        v.out_slices.as_ref().map(|o| o.ops.clone())
    );
    let o = s
        .parts
        .iter()
        .find(|p| matches!(p.axis, AxisWire::Reduction) && p.op == op(l.o))
        .expect("o");
    assert_eq!(
        o.in_slices[0].as_ref().map(|x| x.ops.clone()),
        attn.out_slices.as_ref().map(|x| x.ops.clone())
    );
    assert!(o.out_slices.is_none());
    assert_eq!(g.ops[o.combine as usize].id, ops::ADD);
    // in_axes is Some exactly where in_slices is.
    for p in &s.parts {
        assert!(p
            .in_axes
            .iter()
            .zip(&p.in_slices)
            .all(|(a, s)| a.is_some() == s.is_some()));
    }
    // The head's halves are 64,128 rows of the vocabulary each.
    let head = row(op(m.logits));
    assert_eq!(
        g.ops[head.ops[0] as usize].attributes,
        vec![1, 64_128, 4096, 0]
    );
    let cert = s.cert(m.graph.nodes.len());
    assert_eq!(
        cert.iter()
            .filter(|r| matches!(r, RewriteWire::Partition { .. }))
            .count(),
        32 * 11 + 1
    );
    Ok(())
}
