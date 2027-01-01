//! **Does the plan verifier take a plan that computes four of eight declared copies of a node, on
//! named ranks?** One layer of attention of a small Qwen3.6 without experts, over eight ranks of
//! one device: ranks 0 to 3 have key head 0 and ranks 4 to 7 key head 1, each its keys, its values,
//! their pages and its run of the queries. Each rank gives the query heads that are its own, and
//! one join puts the eight pieces side by side on every rank. Made-up kernels.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

mod ranks;

use coral_model_qwen36::graph::own_ops as own;
use coral_model_qwen36::key_heads::by_key_head;
use coral_plan_schema::data::*;
use coral_plan_schema::graph::{Kind, ModelGraph, Reach};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, PromptForm, TokenModel, TokenStep};
use coral_plan_verifier::model_wire::model_of;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::libraries::LmLibrary;
use coral_test_plans::made_up::{refusal, Kernels};
use coral_test_plans::qwen36::{classes, mixers_alone, PAGES, PAGE_ROWS, PUBLISHED};
use coral_test_plans::read::checked;
use coral_test_plans::tiny::paged::state_ranges;
use std::collections::BTreeSet;

const RANKS: u64 = 8;
const KEY_HEADS: u64 = 2;
/// The ranks that have a key head, which are as many as its query heads.
const GROUP: u64 = RANKS / KEY_HEADS;
const ROWS: u64 = 4;
/// What [`verdict`] says of a plan that is accepted.
const ACCEPTED: &str = "Ok(None)";

/// How a rank comes to its own query heads.
#[derive(Clone, Copy, PartialEq, Debug)]
enum Form {
    /// Its attention is of those heads alone, a node of its own.
    OwnAttention,
    /// It has a copy of the attention of all heads that read its key head, and cuts its own out of
    /// the result.
    CutBehind,
}

/// Which ranks compute a node.
#[derive(Clone, Copy, PartialEq, Debug)]
enum On {
    /// Each rank its copy.
    Every,
    /// The ranks of this key head, each its copy.
    KeyHead(u64),
    /// This rank alone.
    One(u64),
    /// All ranks together, one value on each.
    Together,
}

/// The model with its attention in the form, and who computes each node.
struct Made {
    m: TokenModel,
    on: Vec<On>,
    /// The attentions, by key head and then by the rank's place in its group.
    attends: Vec<NodeIxWire>,
    /// The nodes whose copies a key head's ranks alone compute.
    of_key_heads: Vec<NodeIxWire>,
    join: NodeIxWire,
}

fn usual() -> TokenModel {
    let all: serde_json::Value = serde_json::from_str(PUBLISHED).expect("json");
    let mut config = all["config"].clone();
    let text = &mut config["text_config"];
    // One layer of attention: the made-up kernels do not make a copy of a recurrent layer on each
    // rank.
    text["layer_types"] = vec!["full_attention"].into();
    text["full_attention_interval"] = 1.into();
    text["num_hidden_layers"] = 1.into();
    text["num_attention_heads"] = RANKS.into();
    text["num_key_value_heads"] = KEY_HEADS.into();
    TokenModel {
        prompt: PromptForm::OneToken,
        ..mixers_alone(&config.to_string()).expect("a model")
    }
}

fn made(form: Form) -> Result<Made, String> {
    let usual = usual();
    let heads = by_key_head(&usual.graph)?;
    let (regions, region) = heads.regions(&usual.regions, &usual.region_of);
    let mut g = ModelGraph::default();
    let (mut now, mut region_of): (Vec<NodeIxWire>, _) = (vec![], vec![]);
    let mut on: Vec<On> = vec![];
    // The pieces of each attention, one a rank.
    let mut pieces: Vec<(NodeIxWire, NodeIxWire)> = vec![];
    let (mut attends, mut join) = (vec![], None);
    for (n, node) in heads.graph.nodes.iter().enumerate() {
        let row = &heads.graph.ops[node.op];
        let new = NodeIxWire(g.nodes.len() as u64);
        let inputs: Vec<(NodeIxWire, Reach)> = node
            .inputs
            .iter()
            .map(|(s, reach)| (now.get(s.0 as usize).copied().unwrap_or(new), *reach))
            .collect();
        let of_pieces = |s: NodeIxWire| pieces.iter().filter(move |p| p.0 == s).map(|p| p.1);
        let at = if row.id == ops::ATTENTION {
            let head = heads.head[n].ok_or("an attention of no key head")?;
            for (s, _) in &inputs {
                on[s.0 as usize] = On::KeyHead(head);
            }
            let len = node.len / GROUP;
            let whole = (form == Form::CutBehind)
                .then(|| {
                    let op = g.op_index(&row.id, &row.attributes, row.kind)?;
                    g.node(op, &inputs, node.len)
                })
                .transpose()?;
            attends.extend(whole);
            on.extend(whole.map(|_| On::KeyHead(head)));
            for k in 0..GROUP {
                let cut = |g: &mut ModelGraph, of: NodeIxWire| {
                    let width = g.nodes[of.0 as usize].len;
                    let run = width / GROUP;
                    let op = g.op_index(own::SLICE, &[1, width, k * run, run], Kind::Continuous)?;
                    g.node(op, &[(of, Reach::Now)], run)
                };
                let rank = On::One(head * GROUP + k);
                let piece = match whole {
                    Some(all) => cut(&mut g, all)?,
                    None => {
                        let mut words = row.attributes.clone();
                        words[1] /= GROUP;
                        let queries = cut(&mut g, inputs[0].0)?;
                        on.push(rank);
                        let op = g.op_index(&row.id, &words, row.kind)?;
                        let reads = [(queries, Reach::Now), inputs[1], inputs[2]];
                        let own = g.node(op, &reads, len)?;
                        attends.push(own);
                        own
                    }
                };
                on.push(rank);
                pieces.push((NodeIxWire(n as u64), piece));
            }
            NodeIxWire(g.nodes.len() as u64 - 1)
        } else if node
            .inputs
            .iter()
            .any(|(s, _)| of_pieces(*s).next().is_some())
        {
            let all: Vec<_> = node
                .inputs
                .iter()
                .flat_map(|(s, _)| of_pieces(*s))
                .map(|p| (p, Reach::Now))
                .collect();
            let widths = all.iter().map(|(p, _)| g.nodes[p.0 as usize].len);
            let words: Vec<u64> = std::iter::once(1).chain(widths).collect();
            let op = g.op_index(own::CONCAT, &words, Kind::Continuous)?;
            on.push(On::Together);
            let at = g.node(op, &all, node.len)?;
            join = Some(at);
            at
        } else {
            on.push(On::Every);
            let op = g.op_index(&row.id, &row.attributes, row.kind)?;
            g.node(op, &inputs, node.len)?
        };
        now.push(at);
        // The attentions name the pages. Their runs and pieces name none.
        for x in region_of.len()..g.nodes.len() {
            let is = g.ops[g.nodes[x].op].id == row.id;
            region_of.push(region[n].filter(|_| is));
        }
    }
    let now = |n: NodeIxWire| now[heads.now[n.0 as usize].0 as usize];
    g.emitting = usual.graph.emitting.iter().map(|n| now(*n)).collect();
    g.loaded = usual.graph.loaded.iter().map(|n| now(*n)).collect();
    let mut reference = usual.reference.clone();
    let data = &mut reference.data;
    data.weights.iter_mut().for_each(|w| w.node = now(w.node));
    data.leaves.iter_mut().for_each(|l| l.node = now(l.node));
    // The words of the rule that name nodes: the token, the sample, the position and the settings.
    let [token, sample, position, settings] = [3, 8, 9, 10].map(|at| {
        let word = &mut data.decode[0].attributes[at];
        *word = now(NodeIxWire(*word)).0;
        NodeIxWire(*word)
    });
    let step = TokenStep {
        token,
        position,
        settings,
        logits: g.emitting[0],
        sample,
        vocab: g.nodes[g.emitting[0].0 as usize].len,
    };
    data.graph = step.graph_data(&g).map_err(|e| format!("{e:?}"))?;
    data.ops = g.registered_specs();
    let of_key_heads = (0..on.len())
        .filter(|n| matches!(on[*n], On::KeyHead(_)))
        .map(|n| NodeIxWire(n as u64))
        .collect();
    Ok(Made {
        m: TokenModel {
            graph: g,
            reference,
            regions,
            region_of,
            ..usual
        },
        on,
        attends,
        of_key_heads,
        join: join.ok_or("no join")?,
    })
}

/// Which ranks compute node `n`.
fn ranks_of(on: On) -> Vec<u64> {
    match on {
        On::Every | On::Together => (0..RANKS).collect(),
        On::KeyHead(h) => (h * GROUP..(h + 1) * GROUP).collect(),
        On::One(r) => vec![r],
    }
}

/// The builder's plans: it is told which rank computes a node that one rank has, and that all
/// others are computed whole. Which ranks a key head's nodes come to it finds by their readers.
fn plans(x: &Made) -> Plans {
    let (m, g) = (&x.m, &x.m.graph);
    let is = |n: &NodeIxWire| x.on[n.0 as usize];
    let computed = g.computed();
    // The runs of the queries that an attention of one rank reads are found by that too.
    let run = |n: &NodeIxWire| g.ops[g.nodes[n.0 as usize].op].id == own::SLICE;
    let found = |n: &NodeIxWire| {
        run(n)
            && g.nodes.iter().any(|c| {
                let reads = c.inputs.iter().any(|(s, _)| s == n);
                reads && g.ops[c.op].id == ops::ATTENTION
            })
    };
    let placed: Vec<(NodeIxWire, u64)> = computed
        .iter()
        .filter_map(|n| match is(n) {
            On::One(r) if !found(n) => Some((*n, r)),
            _ => None,
        })
        .collect();
    let whole: Vec<NodeIxWire> = computed
        .into_iter()
        .filter(|n| g.kind(*n) != Kind::Discrete && !placed.iter().any(|(p, _)| p == n))
        .collect();
    let on = Parallelism::of(&[RANKS as usize], &[]).on_one_device(&whole, &placed);
    let catalog = ranks::kernels(RANKS, &classes(ROWS));
    let at = ranks::placement(vec![1; RANKS as usize], PAGE_ROWS, PAGES);
    plans_on_gpus(m, &on, &catalog, &at).unwrap_or_else(|e| panic!("no plans: {e:?}"))
}

/// What `verify_deployment` says of `d`.
fn verdict(m: &TokenModel, d: &DeploymentWire) -> String {
    let mut d = checked(d);
    state_ranges(&mut d);
    let model = model_of(m.reference.data.clone());
    format!("{:?}", refusal::<LmLibrary<Kernels>>(&model, &d))
}

/// The plans of steps.
fn steps(p: &Plans) -> Vec<usize> {
    let serves = |q: &usize| matches!(p.plans[*q].role, PlanRole::Serving(_));
    (0..p.plans.len()).filter(serves).collect()
}

/// The ranks of the launches that compute node `n` in plan `q`.
fn computed_on(d: &DeploymentWire, q: usize, n: NodeIxWire) -> BTreeSet<u64> {
    let mut on = BTreeSet::new();
    for u in &d.plans[q].units {
        if u.binding.body_nodes.iter().any(|b| b.base == n) {
            let events = &d.contracts[u.contract.0 as usize].events;
            on.extend(events.iter().flat_map(|e| &e.launches).map(|l| l.rank));
        }
    }
    on
}

/// The place of `source` among the inputs of `reader`.
fn input_of(g: &ModelGraph, reader: NodeIxWire, source: NodeIxWire) -> u64 {
    let inputs = &g.nodes[reader.0 as usize].inputs;
    inputs
        .iter()
        .position(|(s, _)| *s == source)
        .expect("an input") as u64
}

/// Every port of the units that compute `reader` which reads `from` reads `to` instead. How many
/// there were.
fn read_instead(
    d: &mut DeploymentWire,
    reader: NodeIxWire,
    from: NodeIdWire,
    to: NodeIdWire,
) -> usize {
    let units = d.plans.iter_mut().flat_map(|p| &mut p.units);
    let mut changed = 0;
    for u in units.filter(|u| u.binding.body_nodes.iter().any(|b| b.base == reader)) {
        for port in u.binding.inputs.iter_mut().filter(|t| t.node == from) {
            port.node = to.clone();
            changed += 1;
        }
    }
    changed
}

/// The certificate's word for which copy of `source` that `reader` reads.
fn used(d: &mut DeploymentWire, reader: NodeIxWire, source: NodeIxWire, input: u64) -> &mut u64 {
    let RewriteWire::Replicate { uses, .. } = &mut d.cert[source.0 as usize] else {
        panic!("node {} is not copied", source.0)
    };
    let of =
        |u: &&mut UseWire| u.consumer.base == reader && u.consumer.sub == 0 && u.input == input;
    &mut uses.iter_mut().find(of).expect("a use").copy
}

fn asked(form: Form) {
    let x = made(form).expect("a model");
    let (m, g) = (&x.m, &x.m.graph);
    let mut p = plans(&x);
    let said = verdict(m, &p.deployment);
    let units: Vec<usize> = steps(&p)
        .into_iter()
        .map(|q| p.deployment.plans[q].units.len())
        .collect();
    eprintln!("KEY HEAD COPIES {form:?}: units {units:?}: {said}");
    // Four ranks compute each, in every plan of steps, and the certificate declares eight copies.
    assert!(!steps(&p).is_empty());
    for n in &x.of_key_heads {
        let id = &g.ops[g.nodes[n.0 as usize].op].id;
        let copies = match &p.deployment.cert[n.0 as usize] {
            RewriteWire::Replicate { copies, .. } => *copies,
            other => panic!("node {}: {other:?}", n.0),
        };
        for q in steps(&p) {
            let on = computed_on(&p.deployment, q, *n);
            eprintln!("KEY HEAD COPIES {form:?}: plan {q}, node {} ({id}): {copies} copies declared, computed on {on:?}", n.0);
            assert_eq!(on, ranks_of(x.on[n.0 as usize]).into_iter().collect());
        }
        assert_eq!(copies, RANKS);
    }
    assert_eq!(said, ACCEPTED);

    // Planted faults. The first attention reads the keys of head 0 on ranks 0 and on.
    let d = &mut p.deployment;
    let reader = x.attends[0];
    let keys = g.nodes[reader.0 as usize].inputs[1].0;
    let other = g.nodes[x.attends.last().expect("attentions").0 as usize].inputs[1].0;
    assert_ne!(keys, other);
    let copy = |base, rank: u64| NodeIdWire {
        base,
        sub: 1 + rank,
    };
    let mut planted =
        |what: &str, change: &dyn Fn(&mut DeploymentWire), back: &dyn Fn(&mut DeploymentWire)| {
            change(d);
            let said = verdict(m, d);
            eprintln!("KEY HEAD COPIES {form:?} planted, {what}: {said}");
            assert!(said.starts_with("Ok(Some("), "{what}: {said}");
            back(d);
        };
    // A port that reads other keys. In the form with copies of the attention, rank 0's copy alone
    // is changed.
    let swap = |from: NodeIdWire, to: NodeIdWire| {
        move |d: &mut DeploymentWire| {
            assert!(
                read_instead(d, reader, from.clone(), to.clone()) > 0,
                "no port reads it"
            );
        }
    };
    let mine = copy(keys, 0);
    planted(
        "a port reads the copy of rank 5, which nobody computes",
        &swap(mine.clone(), copy(keys, 5)),
        &swap(copy(keys, 5), mine.clone()),
    );
    planted(
        "a port reads the other key head's keys",
        &swap(mine.clone(), copy(other, 4)),
        &swap(copy(other, 4), mine.clone()),
    );
    if form == Form::OwnAttention {
        let input = input_of(g, reader, keys);
        // The port and the certificate agree on a copy that nobody computes.
        let both = |from: u64, to: u64| {
            move |d: &mut DeploymentWire| {
                swap(copy(keys, from), copy(keys, to))(d);
                *used(d, reader, keys, input) = to;
            }
        };
        planted(
            "a port and the certificate name the copy of rank 5, which nobody computes",
            &both(0, 5),
            &both(5, 0),
        );
    }
    let join = |d: &mut DeploymentWire| {
        let mut changed = 0;
        for u in d.plans.iter_mut().flat_map(|p| &mut p.units) {
            if u.binding.body_nodes.iter().any(|b| b.base == x.join) {
                let ports = &mut u.binding.inputs;
                assert_eq!(ports.len(), RANKS as usize);
                ports.swap(0, GROUP as usize);
                changed += 1;
            }
        }
        assert!(changed > 0, "no join");
    };
    planted(
        "the join takes the pieces of ranks 0 and 4 exchanged",
        &join,
        &join,
    );
    assert_eq!(verdict(m, d), ACCEPTED, "the plan as it was");
}

/// Each rank's attention is a node of its own.
#[test]
fn an_attention_of_its_own_on_each_rank() {
    asked(Form::OwnAttention);
}

/// Four copies of each attention, and a cut of its result on each rank.
#[test]
fn four_copies_of_an_attention_and_a_cut_behind() {
    asked(Form::CutBehind);
}
