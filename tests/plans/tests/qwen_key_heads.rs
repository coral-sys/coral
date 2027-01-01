//! **Qwen3.6 with each attention taken a key head at a time is the usual Qwen3.6**, over the whole
//! model at the published sizes. The usual graph with a certificate that cuts each attention in
//! two, and nothing else, is put to the verified check of a rewritten graph (`check_rewrites`: the
//! certificate is well formed and the law of the split is true, so the rewritten graph has the
//! values of the usual one). The verified derivation lists the nodes of that graph, and they are
//! the nodes that `key_heads::by_key_head` makes: one for one, each with its operator, words,
//! length and inputs, in the same stages.
//!
//! That the usual graph is the authors' model is asked elsewhere (`std/models/qwen36`).
use coral_graph_ir::data::{GraphData, InputData, NodeIdData, OpKindData, PickData};
use coral_graph_ir::plugin::specs::GraphSpecs;
use coral_graph_ir::refusal::GraphRefusal;
use coral_graph_rewrites::derived::derive_expansions;
use coral_graph_verifier::rewrites::check_rewrites;
use coral_model_qwen36::key_heads::{by_key_head, ByKeyHead};
use coral_model_qwen36::{Qwen36, Qwen36ByHeads};
use coral_plan_schema::data::{
    AxisWire, DeploymentWire, IntervalsWire, OpListWire, PartUseWire, PolicyWire,
    RegisteredSpecWire, RewriteWire,
};
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::halves::PARTITION;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, TokenFamily, TokenModel};
use coral_test_plans::config;
use coral_test_plans::libraries::{LmLaws, LmOperators, LmHeld};
use coral_test_plans::qwen36_h100::PUBLISHED;
use coral_test_plans::read::{checked, nothing};
use std::collections::BTreeMap;
use std::time::Instant;

/// Key heads of an attention.
const HEADS: u64 = 2;

fn read(family: &dyn TokenFamily) -> Result<TokenModel, String> {
    family
        .read(config(PUBLISHED)?)
        .map_err(|e| format!("{e:?}"))
}

/// The usual graph as plan data, with a certificate that cuts each attention into its key heads and
/// leaves all other nodes as they are. `exchanged`: which of the inputs that are cut have their
/// runs the other way round.
fn cut_by_key_heads(m: &TokenModel, exchanged: &[usize]) -> Result<DeploymentWire, String> {
    let mut g = m.graph.clone();
    let row = |g: &mut ModelGraph, id: &str, words: Vec<u64>| {
        let at = g.op_index(id, &words, Kind::Continuous)?;
        Ok::<u64, String>(at as u64)
    };
    let attends = |g: &ModelGraph, n: usize| g.ops[g.nodes[n].op].id == ops::ATTENTION;
    let found: Vec<usize> = (0..g.nodes.len()).filter(|n| attends(&g, *n)).collect();
    let node = g.nodes[*found.first().ok_or("no attention")?].clone();
    if found.iter().any(|n| g.nodes[*n].op != node.op) {
        return Err("attentions of several kinds".into());
    }
    let runs = |g: &mut ModelGraph, width: u64| {
        let own = width / HEADS;
        let ops = (0..HEADS).map(|h| row(g, "coral/slice", vec![1, width, h * own, own]));
        ops.collect::<Result<Vec<u64>, _>>()
    };
    let mut in_slices = vec![];
    for (i, (s, _)) in node.inputs.iter().enumerate() {
        let width = g.nodes[s.0 as usize].len;
        let mut ops = runs(&mut g, width)?;
        if exchanged.contains(&i) {
            ops.reverse();
        }
        in_slices.push(Some(OpListWire { ops }));
    }
    let mut words = g.ops[node.op].attributes.clone();
    words[1] /= HEADS;
    words[2] /= HEADS;
    let part = row(&mut g, ops::ATTENTION, words)?;
    let join = [1].into_iter().chain((0..HEADS).map(|_| node.len / HEADS));
    let combine = row(&mut g, "coral/concat", join.collect())?;
    let parts: Vec<IntervalsWire> = (0..HEADS)
        .map(|h| IntervalsWire {
            ranges: vec![(h, h + 1)],
        })
        .collect();
    let out_slices = Some(OpListWire {
        ops: runs(&mut g, node.len)?,
    });
    let mut reference_graph = m.reference.data.graph.clone();
    reference_graph.kinds = g.kinds();
    reference_graph.parts = vec![PartUseWire {
        op: node.op as u64,
        axis: AxisWire::Output,
        extent: HEADS,
        parts: parts.clone(),
        ops: vec![part; HEADS as usize],
        combine,
        in_axes: vec![Some(AxisWire::Output); in_slices.len()],
        in_slices,
        out_slices,
    }];
    let cert = (0..g.nodes.len()).map(|n| {
        if found.contains(&n) {
            RewriteWire::Partition {
                axis: AxisWire::Output,
                extent: HEADS,
                parts: parts.clone(),
            }
        } else {
            RewriteWire::Identity
        }
    });
    Ok(DeploymentWire {
        cert: cert.collect(),
        reference_graph,
        policy: PolicyWire {
            ops: g.registered_specs(),
            parts: vec![RegisteredSpecWire {
                id: PARTITION.into(),
                attributes: vec![],
            }],
            ..nothing().policy
        },
        ..nothing()
    })
}

/// The verified check of the certificate and of its law.
fn accepted(d: &DeploymentWire) -> Result<(), GraphRefusal> {
    let d = checked(d);
    let specs = GraphSpecs {
        ops: &d.policy.ops,
        laws: &d.policy.laws,
        parts: &d.policy.parts,
    };
    let mut steps = 0;
    check_rewrites::<LmOperators, LmLaws<LmHeld>>(&d.reference_graph, &d.cert, &specs, &mut steps)
}

/// The nodes of the graph that `d` derives, by their two numbers, each with its length: the
/// operator and the inputs.
type Derived = BTreeMap<(u64, u64), (u64, Vec<InputData>, u64)>;

fn derived(d: &DeploymentWire) -> Result<Derived, String> {
    let d = checked(d);
    let mut steps = 0;
    let made = derive_expansions(&d.reference_graph, &d.cert, &mut steps);
    let (nodes, lens) = made.map_err(|e| format!("{e:?}"))?;
    let mut all = BTreeMap::new();
    for (b, (nodes, lens)) in (0..).zip(nodes.expansions.into_iter().zip(lens.expansion_lens)) {
        for sub in 0..nodes.subs.len() {
            if let (Some(Some(node)), Some(len)) = (nodes.subs.get(sub), lens.subs.get(sub)) {
                all.insert((b, sub), (node.op, node.inputs.clone(), *len));
            }
        }
    }
    Ok(all)
}

/// How a graph's operator is written: its id, its words and its kind.
fn operator(m: &[RegisteredSpecWire], g: &GraphData, op: u64) -> (String, Vec<u64>, &'static str) {
    let spec = &m[op as usize];
    let kind = match g.kinds[op as usize] {
        OpKindData::ClientInput => "client",
        OpKindData::Weight => "weight",
        OpKindData::Continuous => "continuous",
        OpKindData::Discrete => "choice",
    };
    (spec.id.clone(), spec.attributes.clone(), kind)
}

/// Whether two inputs reach the same steps. Every input of this model takes each step that it
/// reaches.
fn same_steps(a: &InputData, b: &InputData) -> bool {
    let each = |i: &InputData| matches!(i.pick, PickData::Each);
    (a.edge, a.lo, a.hi) == (b.edge, b.lo, b.hi) && each(a) && each(b)
}

const fn number(n: &NodeIdData) -> (u64, u64) {
    (n.base.0, n.sub)
}

/// **Whether the graph `new` is the one that `usual`, a graph with its certificate, derives, up to
/// the numbers of nodes**: how many nodes were compared, or the first difference. `made` says which
/// node of `new` has the value of each node of the usual graph; the nodes that the cut adds are
/// paired by the places where they are read, and then held to each other like all others.
fn same(usual: &DeploymentWire, new: &TokenModel, made: &ByKeyHead) -> Result<usize, String> {
    let from = derived(usual)?;
    let old = checked(usual);
    let data = checked(&DeploymentWire {
        reference_graph: new.reference.data.graph.clone(),
        ..nothing()
    });
    let (old, own) = (&old.reference_graph, &data.reference_graph);
    let named = |n: u64| own.nodes[n as usize].inputs.iter().map(|i| i.source.base.0);
    let mut to: BTreeMap<(u64, u64), u64> = BTreeMap::new();
    let mut pair = |a: (u64, u64), b: u64| match to.insert(a, b) {
        Some(other) if other != b => Err(format!("node {a:?} is both {other} and {b}")),
        _ => Ok(()),
    };
    for (n, at) in (0..).zip(&made.now) {
        pair((n, 0), at.0)?;
        if !matches!(usual.cert[n as usize], RewriteWire::Partition { .. }) {
            continue;
        }
        let (_, parts, _) = &from[&(n, 0)];
        for (part, b) in parts.iter().zip(named(at.0)) {
            let part = number(&part.source);
            pair(part, b)?;
            let (_, inputs, _) = &from[&part];
            for (i, b) in inputs.iter().zip(named(b)) {
                pair(number(&i.source), b)?;
            }
        }
    }
    let mut seen = vec![false; own.nodes.len()];
    for (a, (op, inputs, len)) in &from {
        let b = *to.get(a).ok_or(format!("nothing stands for node {a:?}"))? as usize;
        if std::mem::replace(&mut seen[b], true) {
            return Err(format!("node {b} stands for two"));
        }
        let (is, due) = (
            operator(&new.reference.data.ops, own, own.nodes[b].op),
            operator(&usual.policy.ops, old, *op),
        );
        if is != due {
            return Err(format!("node {b} is {is:?} and {a:?} is {due:?}"));
        }
        if own.lens[b] != *len || own.nodes[b].inputs.len() != inputs.len() {
            return Err(format!(
                "node {b} has another length or number of inputs than {a:?}"
            ));
        }
        for (i, (x, y)) in inputs.iter().zip(&own.nodes[b].inputs).enumerate() {
            if y.source.sub != 0 || to.get(&number(&x.source)) != Some(&y.source.base.0) {
                return Err(format!("input {i} of node {b} ({}) is another value", is.0));
            }
            if !same_steps(x, y) {
                return Err(format!(
                    "input {i} of node {b} ({}) reaches other steps",
                    is.0
                ));
            }
        }
    }
    if let Some(n) = seen.iter().position(|s| !s) {
        return Err(format!("node {n} stands for none"));
    }
    // A node is computed in the stages of the node that it was made of.
    for (k, (a, b)) in old.stages.iter().zip(&own.stages).enumerate() {
        let due = from.keys().filter(|(n, _)| a.nodes.contains(n));
        let mut due: Vec<u64> = due.map(|n| to[n]).collect();
        due.sort_unstable();
        let given: Vec<u64> = a.outputs.iter().map(|n| made.now[*n as usize].0).collect();
        if due != b.nodes || given != b.outputs {
            return Err(format!("stage {k} has other nodes"));
        }
    }
    if old.stages.len() != own.stages.len() {
        return Err("another number of stages".into());
    }
    Ok(from.len())
}

/// The same weights, leaves and rule beside the graph, by the nodes' new numbers.
fn the_rest(usual: &TokenModel, new: &TokenModel, made: &ByKeyHead) {
    let now = |n: NodeIxWire| made.now[n.0 as usize];
    let (mut old, own) = (usual.reference.clone(), &new.reference);
    old.data
        .weights
        .iter_mut()
        .for_each(|w| w.node = now(w.node));
    old.data
        .leaves
        .iter_mut()
        .for_each(|l| l.node = now(l.node));
    // The words of the rule that name nodes: the token, the sample, the position and the settings.
    for at in [3, 8, 9, 10] {
        let word = &mut old.data.decode[0].attributes[at];
        *word = now(NodeIxWire(*word)).0;
    }
    assert_eq!(old.data.weights, own.data.weights);
    assert_eq!(old.data.leaves, own.data.leaves);
    assert_eq!(old.data.decode, own.data.decode);
    assert_eq!(old.codecs, own.codecs);
    assert_eq!(usual.stores, new.stores);
}

#[test]
fn an_attention_by_key_heads_is_the_usual_one() -> Result<(), String> {
    let (usual, new) = (read(&Qwen36)?, read(&Qwen36ByHeads { runs: 1 })?);
    let made = by_key_head(&usual.graph)?;
    let began = Instant::now();
    let d = cut_by_key_heads(&usual, &[])?;
    let written = began.elapsed();
    let began = Instant::now();
    assert_eq!(accepted(&d), Ok(()));
    let judged = began.elapsed();
    let began = Instant::now();
    let nodes = same(&d, &new, &made)?;
    let compared = began.elapsed();
    the_rest(&usual, &new, &made);
    let attends = |m: &TokenModel| {
        let is = |n: &&coral_plan_schema::graph::Node| m.graph.ops[n.op].id == ops::ATTENTION;
        m.graph.nodes.iter().filter(is).count()
    };
    println!(
        "KEY HEADS: {} attentions of the usual graph are {}; {nodes} of {} nodes are those of the derived graph ({} before); written in {written:?}, certificate and law checked in {judged:?}, derived and compared in {compared:?}",
        attends(&usual),
        attends(&new),
        new.graph.nodes.len(),
        usual.graph.nodes.len(),
    );
    assert_eq!((attends(&usual), attends(&new)), (10, 20));
    // Six runs, an attention more and the node of the results side by side, for each of the ten.
    assert_eq!(new.graph.nodes.len(), usual.graph.nodes.len() + 10 * 8);
    // What a step keeps of a layer, in the order of the graph: a head's key, its value, then the
    // next head's.
    let kept = new.graph.nodes_read_over_steps();
    let of: Vec<(u64, Option<u64>)> = kept
        .iter()
        .map(|n| {
            (
                new.graph.nodes[n.0 as usize].len,
                new.region_of[n.0 as usize],
            )
        })
        .collect();
    assert_eq!(kept.len(), 4 * 10);
    // Each head has a region of its own, half as wide as the one of the layer was, which no other
    // head names.
    let mut regions = vec![];
    for head in of.chunks(2) {
        let [(256, Some(k)), (256, Some(v))] = head else {
            return Err(format!("a head keeps {head:?}"));
        };
        assert_eq!((k, new.regions[*k as usize].cell_bytes), (v, 2 * 256 * 2));
        regions.push(*k);
    }
    regions.dedup();
    assert_eq!(regions.len(), 20);
    // The plan builder makes one store and one attention of nodes that stand one behind the other:
    // both keys and values, then each head's queries and attention, then the join.
    for layer in kept.chunks(4) {
        let first = layer[0].0;
        assert_eq!(
            layer.iter().map(|n| n.0 - first).collect::<Vec<_>>(),
            [0, 1, 2, 3]
        );
        let after = (first + 4..first + 9).map(|n| {
            let node = &new.graph.nodes[n as usize];
            new.graph.ops[node.op].id.as_str()
        });
        let due = [
            "coral/slice",
            ops::ATTENTION,
            "coral/slice",
            ops::ATTENTION,
            "coral/concat",
        ];
        assert_eq!(after.collect::<Vec<_>>(), due);
        // Of them the attentions alone name a region.
        let named = (first + 4..first + 9).map(|n| new.region_of[n as usize]);
        let of = |n: usize| new.region_of[layer[n].0 as usize];
        assert_eq!(named.collect::<Vec<_>>(), [None, of(0), None, of(2), None]);
    }
    let bytes = |m: &TokenModel| m.regions.iter().map(|r| r.cell_bytes).sum::<u64>();
    assert_eq!(
        (new.regions.len(), bytes(&new)),
        (usual.regions.len() + 10, bytes(&usual))
    );
    for (k, v) in kept.iter().step_by(2).zip(kept.iter().skip(1).step_by(2)) {
        let readers = new.graph.nodes.iter().filter(|n| {
            let inputs: Vec<_> = n.inputs.iter().map(|i| i.0).collect();
            inputs.get(1..) == Some(&[*k, *v])
        });
        assert_eq!(
            readers.count(),
            1,
            "nodes {} and {} are of one head",
            k.0,
            v.0
        );
    }
    Ok(())
}

/// The planted faults: the two key heads exchanged, in the graph and in the certificate.
#[test]
fn exchanged_key_heads_are_refused() -> Result<(), String> {
    let (usual, new) = (read(&Qwen36)?, read(&Qwen36ByHeads { runs: 1 })?);
    let made = by_key_head(&usual.graph)?;
    let d = cut_by_key_heads(&usual, &[])?;
    let heads: Vec<usize> = (0..new.graph.nodes.len())
        .filter(|n| new.graph.ops[new.graph.nodes[*n].op].id == ops::ATTENTION)
        .collect();
    // Each is told by the first node that is another head's run of the keys or of the values.
    // In the graph of one layer in the middle: the keys alone, both what a head keeps, and the two
    // results.
    let (a, b) = (heads[8], heads[9]);
    let join = b + 1;
    let planted = |change: &dyn Fn(&mut TokenModel)| {
        let mut wrong = new.clone();
        change(&mut wrong);
        assert_ne!(wrong.reference.data.graph, new.reference.data.graph);
        same(&d, &wrong, &made).expect_err("a graph with a fault")
    };
    let exchange = |m: &mut TokenModel, inputs: &[usize]| {
        let nodes = &mut m.reference.data.graph.nodes;
        for i in inputs {
            let first = nodes[a].inputs[*i].source.clone();
            nodes[a].inputs[*i].source = nodes[b].inputs[*i].source.clone();
            nodes[b].inputs[*i].source = first;
        }
    };
    for inputs in [&[1][..], &[1, 2]] {
        let why = planted(&|m| exchange(m, inputs));
        println!("KEY HEADS planted, inputs {inputs:?} of nodes {a} and {b}: {why}");
        assert!(why.contains("coral/slice\", [1, 512, "), "{why}");
    }
    let why = planted(&|m| m.reference.data.graph.nodes[join].inputs.swap(0, 1));
    println!("KEY HEADS planted, the results of nodes {a} and {b}: {why}");
    assert!(why.contains("coral/slice\", [1, 512, "), "{why}");
    // One node reads another of the same length and kind, which no check but the comparison sees:
    // the gate behind the join takes the first layer's result.
    let first = heads[1] + 1;
    let why = planted(&|m| {
        let nodes = &mut m.reference.data.graph.nodes;
        let gate = nodes[join + 1]
            .inputs
            .iter_mut()
            .find(|i| i.source.base.0 == join as u64);
        gate.expect("what reads the join").source.base.0 = first as u64;
    });
    println!(
        "KEY HEADS planted, node {} reads node {first} for {join}: {why}",
        join + 1
    );
    assert!(
        why.contains(&format!("of node {} (", join + 1)) && why.contains("is another value"),
        "{why}"
    );
    // In the certificate: the law of the split refuses it.
    for exchanged in [&[1][..], &[1, 2], &[0]] {
        let refused = accepted(&cut_by_key_heads(&usual, exchanged)?);
        println!(
            "KEY HEADS planted, the runs of inputs {exchanged:?} in the certificate: {refused:?}"
        );
        let why = format!("{refused:?}");
        assert!(
            why.contains("an input's slices are not the parts' runs"),
            "{why}"
        );
    }
    Ok(())
}
