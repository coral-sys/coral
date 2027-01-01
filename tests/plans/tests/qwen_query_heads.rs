//! **Qwen3.6 with an attention for each run of its query heads is Qwen3.6 with one for each key
//! head**, over the whole model at the published sizes. Both graphs are rewritten into the same
//! one. That by key heads has each attention cut by its query heads, on the same keys and values;
//! that by runs of query heads has each row of eight pieces put together as two rows of four.
//! `check_rewrites` takes both certificates, and the two derived graphs are the same, node for
//! node. `qwen_key_heads.rs` holds the graph by key heads against the usual one.
//!
//! Both laws are proved: the cut by query heads is a split of the served library
//! (`std/rewrites/dense/src/partition/attention_one_key.rs`), and a row of rows is a law of its own
//! that no server has (`std/rewrites/dense/src/row_of_rows.rs`). **So the two graphs have the same
//! values.**
//!
//! **The graph over ranks has one thing more**: of the number that the shared expert's gate is made
//! of there are eight equal ones, one a rank, and the first is taken. A third law says that this is
//! the number (`std/rewrites/dense/src/first_of_equals.rs`), and with one use of it a layer the
//! graph by runs of query heads derives that one, node for node.
use coral_graph_ir::data::{InputData, PickData};
use coral_graph_ir::list;
use coral_graph_ir::plugin::specs::GraphSpecs;
use coral_graph_rewrites::derived::derive_expansions;
use coral_graph_verifier::rewrites::check_rewrites;
use coral_rewrite_dense::first_of_equals::{FirstOfEquals, FirstRefusal};
use coral_rewrite_dense::row_of_rows::{RowOfRows, RowRefusal};
use coral_model_qwen36::key_heads::{by_key_head, by_query_heads, for_ranks, ByKeyHead};
use coral_model_qwen36::{Qwen36, Qwen36ByHeads};
use coral_plan_schema::data::*;
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::halves::PARTITION;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::token_step::{ops, TokenFamily, TokenModel, TokenStep};
use coral_test_plans::config;
use coral_test_plans::libraries::{LmHeld, LmLaws, LmOperators};
use coral_test_plans::qwen36_h100::PUBLISHED;
use coral_test_plans::read::{checked, nothing};
use std::collections::BTreeMap;

/// The runs of the query heads of a key head: as many as chips have that key head.
const RUNS: u64 = 4;
const KEY_HEADS: u64 = 2;
const ROW_OF_ROWS: &str = "coral/row-of-rows";
const FIRST_OF_EQUALS: &str = "coral/first-of-equals";

/// `made` as the reference graph of a step.
fn data_of(usual: &TokenModel, made: &ByKeyHead) -> Result<GraphWire, String> {
    let now = |n: NodeIxWire| made.now[n.0 as usize];
    let words = &usual.reference.data.decode[0].attributes;
    let at = |word: usize| now(NodeIxWire(words[word]));
    let logits = usual.graph.emitting[0];
    let step = TokenStep {
        token: at(3),
        sample: at(8),
        position: at(9),
        settings: at(10),
        logits: now(logits),
        vocab: usual.graph.nodes[logits.0 as usize].len,
    };
    step.graph_data(&made.graph).map_err(|e| format!("{e:?}"))
}

/// `laws`: the law of the graph's uses, by its id.
fn deployment(
    g: &ModelGraph,
    mut graph: GraphWire,
    cert: Vec<RewriteWire>,
    laws: &str,
) -> DeploymentWire {
    graph.kinds = g.kinds();
    let law = |id: &str| RegisteredSpecWire {
        id: id.into(),
        attributes: vec![],
    };
    DeploymentWire {
        cert,
        policy: PolicyWire {
            ops: g.registered_specs(),
            parts: vec![law(PARTITION); graph.parts.len()],
            laws: vec![law(laws); graph.laws.len()],
            ..nothing().policy
        },
        reference_graph: graph,
        ..nothing()
    }
}

fn nodes_of(g: &ModelGraph, id: &str, inputs: usize) -> Vec<usize> {
    let is = |n: &usize| g.ops[g.nodes[*n].op].id == id && g.nodes[*n].inputs.len() == inputs;
    (0..g.nodes.len()).filter(is).collect()
}

fn row(g: &mut ModelGraph, id: &str, words: &[u64]) -> Result<u64, String> {
    Ok(g.op_index(id, words, Kind::Continuous)? as u64)
}

/// The graph by key heads, each attention cut by its query heads. `later`: by how many heads the
/// second run begins later than it should.
fn cut_by_query_heads(usual: &TokenModel, later: u64) -> Result<DeploymentWire, String> {
    let made = by_key_head(&usual.graph)?;
    let mut graph = data_of(usual, &made)?;
    let mut g = made.graph;
    let all = nodes_of(&g, ops::ATTENTION, 3);
    let node = g.nodes[*all.first().ok_or("no attention")?].clone();
    if all.iter().any(|n| g.nodes[*n].op != node.op) {
        return Err("attentions of several kinds".into());
    }
    let mut words = g.ops[node.op].attributes.clone();
    if words[2] != 1 || !words[1].is_multiple_of(RUNS) {
        return Err(format!("an attention of the words {words:?}"));
    }
    words[1] /= RUNS;
    let (width, own, head) = (node.len, node.len / RUNS, words[3]);
    let part = row(&mut g, ops::ATTENTION, &words)?;
    let mut slices = |later: u64| {
        let ops = (0..RUNS).map(|k| {
            row(
                &mut g,
                "coral/slice",
                &[1, width, k * own + if k == 1 { later } else { 0 }, own],
            )
        });
        Ok::<_, String>(OpListWire {
            ops: ops.collect::<Result<_, _>>()?,
        })
    };
    let (queries, results) = (slices(later * head)?, slices(0)?);
    let combine = row(
        &mut g,
        "coral/concat",
        &[&[1][..], &[own; RUNS as usize]].concat(),
    )?;
    let parts: Vec<IntervalsWire> = (0..RUNS)
        .map(|k| IntervalsWire {
            ranges: vec![(k, k + 1)],
        })
        .collect();
    graph.parts = vec![PartUseWire {
        op: node.op as u64,
        axis: AxisWire::Output,
        extent: RUNS,
        parts: parts.clone(),
        ops: vec![part; RUNS as usize],
        combine,
        in_axes: vec![Some(AxisWire::Output), None, None],
        in_slices: vec![Some(queries), None, None],
        out_slices: Some(results),
    }];
    let cert = (0..g.nodes.len()).map(|n| {
        if all.contains(&n) {
            RewriteWire::Partition {
                axis: AxisWire::Output,
                extent: RUNS,
                parts: parts.clone(),
            }
        } else {
            RewriteWire::Identity
        }
    });
    let cert = cert.collect();
    Ok(deployment(&g, graph, cert, ROW_OF_ROWS))
}

/// The graph by runs of query heads, each row of eight pieces as two rows of four. `exchanged`: two
/// pieces of the row that change places.
fn rows_of_rows(
    usual: &TokenModel,
    exchanged: Option<(usize, usize)>,
) -> Result<(DeploymentWire, ByKeyHead), String> {
    let made = by_query_heads(&usual.graph, RUNS)?;
    let mut graph = data_of(usual, &made)?;
    let mut g = made.graph.clone();
    let pieces = (KEY_HEADS * RUNS) as usize;
    let rows = nodes_of(&g, "coral/concat", pieces);
    let first = &g.nodes[*rows.first().ok_or("no row")?];
    let (op, len) = (first.op, first.len);
    if rows.iter().any(|n| g.nodes[*n].op != op) {
        return Err("rows of several kinds".into());
    }
    let run = len / KEY_HEADS;
    let of_run = row(
        &mut g,
        "coral/concat",
        &[&[1][..], &[run / RUNS; RUNS as usize]].concat(),
    )?;
    let of_runs = row(
        &mut g,
        "coral/concat",
        &[&[1][..], &[run; KEY_HEADS as usize]].concat(),
    )?;
    let mut cert = vec![RewriteWire::Identity; g.nodes.len()];
    for n in rows {
        let mut inputs = graph.nodes[n].inputs.clone();
        if let Some((a, b)) = exchanged {
            inputs.swap(a, b);
        }
        let id = |sub: u64| NodeIdWire {
            base: NodeIxWire(n as u64),
            sub,
        };
        // An input of this step, as each piece is.
        let now = |sub: u64| InputWire {
            source: id(sub),
            ..inputs[0].clone()
        };
        let mut nodes = vec![(
            id(0),
            NodeWire {
                op: of_runs,
                inputs: (1..=KEY_HEADS).map(now).collect(),
            },
        )];
        let mut lens = vec![];
        for (sub, own) in (1..).zip(inputs.chunks(RUNS as usize)) {
            nodes.push((
                id(sub),
                NodeWire {
                    op: of_run,
                    inputs: own.to_vec(),
                },
            ));
            lens.push((
                id(sub),
                LenRuleWire {
                    konst: run,
                    coeff: 0,
                    of: id(0),
                },
            ));
        }
        graph.laws.push(LawUseWire {
            law: 0,
            node: n as u64,
            nodes,
            lens,
        });
        cert[n] = RewriteWire::ProvedLaw {
            law: 0,
            added: KEY_HEADS,
        };
    }
    Ok((deployment(&g, graph, cert, ROW_OF_ROWS), made))
}

type Laws = list![FirstOfEquals<LmHeld>, RowOfRows<LmHeld>, ..LmLaws<LmHeld>];

/// A derived node: its operator's id and words, its length, its inputs, and the stages of the node
/// that it was made of.
struct Derived {
    op: (String, Vec<u64>),
    len: u64,
    inputs: Vec<InputData>,
    stages: Vec<usize>,
}

/// The graph that `d` derives, once the check has taken it: its nodes by their two numbers.
fn derived(d: &DeploymentWire) -> Result<BTreeMap<(u64, u64), Derived>, String> {
    let c = checked(d);
    let specs = GraphSpecs {
        ops: &c.policy.ops,
        laws: &c.policy.laws,
        parts: &c.policy.parts,
    };
    check_rewrites::<LmOperators, Laws>(&c.reference_graph, &c.cert, &specs, &mut 0)
        .map_err(|e| format!("refused: {e:?}"))?;
    let (nodes, lens) =
        derive_expansions(&c.reference_graph, &c.cert, &mut 0).map_err(|e| format!("{e:?}"))?;
    let mut all = BTreeMap::new();
    for (b, (nodes, lens)) in (0..).zip(nodes.expansions.into_iter().zip(lens.expansion_lens)) {
        let stages = d.reference_graph.stages.iter().enumerate();
        let stages: Vec<usize> = stages
            .filter(|(_, s)| s.nodes.contains(&b))
            .map(|(k, _)| k)
            .collect();
        for (sub, node) in (0..nodes.subs.kept_len()).map(|k| nodes.subs.kept_at(k)) {
            let Some(node) = node else { continue };
            let len = lens.subs.get(sub).ok_or("a node without a length")?;
            let spec = &d.policy.ops[node.op as usize];
            let made = Derived {
                op: (spec.id.clone(), spec.attributes.clone()),
                len: *len,
                inputs: node.inputs.clone(),
                stages: stages.clone(),
            };
            all.insert((b, sub), made);
        }
    }
    Ok(all)
}

/// Whether two derived graphs are one, up to the numbers of nodes: how many nodes, or the first
/// difference. `roots`: nodes that have to be the same; all others are paired by the places where
/// they are read.
fn same(
    a: &BTreeMap<(u64, u64), Derived>,
    b: &BTreeMap<(u64, u64), Derived>,
    roots: impl Iterator<Item = (u64, u64)>,
) -> Result<usize, String> {
    let mut to: BTreeMap<(u64, u64), (u64, u64)> = BTreeMap::new();
    let mut from: BTreeMap<(u64, u64), (u64, u64)> = BTreeMap::new();
    let mut todo: Vec<_> = roots.map(|(x, y)| ((x, 0), (y, 0))).collect();
    while let Some((x, y)) = todo.pop() {
        match (to.insert(x, y), from.insert(y, x)) {
            (None, None) => {}
            (Some(z), Some(w)) if (z, w) == (y, x) => continue,
            other => return Err(format!("{x:?} and {y:?} are paired with {other:?} too")),
        }
        let (p, q) = (
            a.get(&x).ok_or(format!("no node {x:?}"))?,
            b.get(&y).ok_or(format!("no node {y:?}"))?,
        );
        let said = |d: &Derived| (d.op.clone(), d.len, d.stages.clone(), d.inputs.len());
        if said(p) != said(q) {
            return Err(format!("{x:?} is {:?} and {y:?} is {:?}", said(p), said(q)));
        }
        for (i, j) in p.inputs.iter().zip(&q.inputs) {
            let reach = |i: &InputData| (i.edge, i.lo, i.hi, matches!(i.pick, PickData::Each));
            if reach(i) != reach(j) {
                return Err(format!("an input of {x:?} and {y:?} reaches other steps"));
            }
            let id = |i: &InputData| (i.source.base.0, i.source.sub);
            todo.push((id(i), id(j)));
        }
    }
    if (to.len(), from.len()) == (a.len(), b.len()) {
        Ok(to.len())
    } else {
        Err(format!(
            "{} pairs for {} and {} nodes",
            to.len(),
            a.len(),
            b.len()
        ))
    }
}

/// The nodes of the usual graph in both.
fn roots(usual: &TokenModel, made: &ByKeyHead) -> Result<Vec<(u64, u64)>, String> {
    let heads = by_key_head(&usual.graph)?;
    let both = heads.now.iter().zip(&made.now);
    Ok(both.map(|(a, b)| (a.0, b.0)).collect())
}

fn read() -> Result<TokenModel, String> {
    Qwen36
        .read(config(PUBLISHED)?)
        .map_err(|e| format!("{e:?}"))
}

#[test]
fn an_attention_for_each_run_of_query_heads_is_one_for_each_key_head() -> Result<(), String> {
    let usual = read()?;
    let (by_runs, made) = rows_of_rows(&usual, None)?;
    let by_heads = cut_by_query_heads(&usual, 0)?;
    let (a, b) = (derived(&by_heads)?, derived(&by_runs)?);
    let nodes = same(&a, &b, roots(&usual, &made)?.into_iter())?;
    let attends = nodes_of(&made.graph, ops::ATTENTION, 3);
    println!(
        "QUERY HEADS: {} attentions of {:?}, {} rows by law 1, {} attentions by law 2; both graphs derive the same {nodes} nodes",
        attends.len(),
        made.graph.ops[made.graph.nodes[attends[0]].op].attributes,
        by_runs.reference_graph.laws.len(),
        by_heads.cert.iter().filter(|r| !matches!(r, RewriteWire::Identity)).count(),
    );
    assert_eq!(attends.len(), 80);
    // One unit makes the attentions of all chips: they stand one behind the other, their queries
    // before them and the row behind them.
    for layer in attends.chunks(8) {
        let id = |n: usize| made.graph.ops[made.graph.nodes[n].op].id.as_str();
        let around: Vec<&str> = (layer[0] - 8..layer[0] + 9).map(id).collect();
        let due = [
            &["coral/slice"; 8][..],
            &[ops::ATTENTION; 8],
            &["coral/concat"],
        ];
        assert_eq!(around, due.concat());
    }
    assert_eq!(by_runs.reference_graph.laws.len(), 10);
    Ok(())
}

/// The law of the cut refuses a run of query heads that begins one head later.
#[test]
fn a_run_that_begins_later_is_refused() -> Result<(), String> {
    let usual = read()?;
    let why = derived(&cut_by_query_heads(&usual, 1)?)
        .err()
        .ok_or("a run that begins a head later is taken")?;
    println!("QUERY HEADS planted, the second run a head later: {why}");
    assert!(
        why.contains("an input's slices are not the parts' runs"),
        "{why}"
    );
    Ok(())
}

/// The law of the rows refuses its planted faults by itself, on the real graph: two pieces that
/// change places, and **a row that reads one node twice**, with its runs reading the same.
#[test]
fn a_row_with_exchanged_pieces_or_one_read_twice_is_refused() -> Result<(), String> {
    let usual = read()?;
    let (exchanged, _) = rows_of_rows(&usual, Some((1, 6)))?;
    let (mut twice, _) = rows_of_rows(&usual, None)?;
    let row = &mut twice.reference_graph.laws[0];
    let node = &mut twice.reference_graph.nodes[row.node as usize];
    node.inputs[1] = node.inputs[0].clone();
    row.nodes[1].1.inputs[1] = node.inputs[0].clone();
    for (what, planted, cause) in [
        (
            "pieces 1 and 6 exchanged",
            &exchanged,
            RowRefusal::Pieces.cause(),
        ),
        ("piece 0 read twice", &twice, RowRefusal::ReadTwice.cause()),
    ] {
        let why = derived(planted).err().ok_or(what)?;
        println!("QUERY HEADS planted, {what}: {why}");
        assert!(why.contains(cause), "{what}: {why}");
    }
    Ok(())
}

/// The numbers that the shared experts' gates are made of, in the graph by runs of query heads: the
/// products that give one number.
fn gate_numbers(g: &ModelGraph) -> Vec<usize> {
    let one = |n: &usize| g.nodes[*n].len == 1;
    nodes_of(g, ops::MATMUL, 2)
        .into_iter()
        .filter(one)
        .collect()
}

/// The graph by runs of query heads, each gate's number as the first of eight equal ones. `other`:
/// a layer and a rank whose number is made of the row of the layer before.
fn firsts_of_equals(
    usual: &TokenModel,
    other: Option<(usize, usize)>,
) -> Result<(DeploymentWire, ByKeyHead), String> {
    let ranks = KEY_HEADS * RUNS;
    let made = by_query_heads(&usual.graph, RUNS)?;
    let mut graph = data_of(usual, &made)?;
    let mut g = made.graph.clone();
    let numbers = gate_numbers(&g);
    let side_by_side = row(&mut g, "coral/concat", &vec![1; 1 + ranks as usize])?;
    let the_first = row(&mut g, "coral/slice", &[1, ranks, 0, 1])?;
    let mut cert = vec![RewriteWire::Identity; g.nodes.len()];
    for (layer, n) in numbers.iter().copied().enumerate() {
        let node = graph.nodes[n].clone();
        let id = |sub: u64| NodeIdWire {
            base: NodeIxWire(n as u64),
            sub,
        };
        let now = |sub: u64| InputWire {
            source: id(sub),
            ..node.inputs[0].clone()
        };
        let mut nodes = vec![(
            id(0),
            NodeWire {
                op: the_first,
                inputs: vec![now(ranks + 1)],
            },
        )];
        nodes.extend((1..=ranks).map(|sub| (id(sub), node.clone())));
        if let Some((_, rank)) = other.filter(|(at, _)| *at == layer) {
            let before = graph.nodes[numbers[layer - 1]].inputs[0].clone();
            nodes[1 + rank].1.inputs[0] = before;
        }
        nodes.push((
            id(ranks + 1),
            NodeWire {
                op: side_by_side,
                inputs: (1..=ranks).map(now).collect(),
            },
        ));
        let rule = |konst: u64| LenRuleWire {
            konst,
            coeff: 0,
            of: id(0),
        };
        let mut lens: Vec<_> = (1..=ranks).map(|sub| (id(sub), rule(1))).collect();
        lens.push((id(ranks + 1), rule(ranks)));
        graph.laws.push(LawUseWire {
            law: 0,
            node: n as u64,
            nodes,
            lens,
        });
        cert[n] = RewriteWire::ProvedLaw {
            law: 0,
            added: ranks + 1,
        };
    }
    Ok((deployment(&g, graph, cert, FIRST_OF_EQUALS), made))
}

/// `made` as it is, with no rewrite.
fn as_it_is(usual: &TokenModel, made: &ByKeyHead) -> Result<DeploymentWire, String> {
    let cert = vec![RewriteWire::Identity; made.graph.nodes.len()];
    Ok(deployment(
        &made.graph,
        data_of(usual, made)?,
        cert,
        FIRST_OF_EQUALS,
    ))
}

/// **The served graph is the one by runs of query heads, by the law of the first of equal
/// numbers**, one use a layer, and by nothing else.
#[test]
fn the_gate_of_the_first_rank_is_the_gate() -> Result<(), String> {
    let usual = read()?;
    let served = for_ranks(&usual.graph, RUNS)?;
    let of_heads = Qwen36ByHeads { runs: RUNS }
        .read(config(PUBLISHED)?)
        .map_err(|e| format!("{e:?}"))?;
    assert_eq!(of_heads.graph.ops, served.graph.ops);
    assert_eq!(of_heads.graph.nodes, served.graph.nodes);
    let (by_law, plain) = firsts_of_equals(&usual, None)?;
    let (a, b) = (derived(&by_law)?, derived(&as_it_is(&usual, &served)?)?);
    let both = plain.now.iter().zip(&served.now).map(|(x, y)| (x.0, y.0));
    let nodes = same(&a, &b, both)?;
    let uses = &by_law.reference_graph.laws;
    // What each use replaces, and the two inputs that its eight numbers are made of.
    for u in uses {
        let read: Vec<String> = u.nodes[1]
            .1
            .inputs
            .iter()
            .map(|i| {
                let n = i.source.base.0 as usize;
                let node = &plain.graph.nodes[n];
                format!("node {n}, {} of {}", plain.graph.ops[node.op].id, node.len)
            })
            .collect();
        println!("GATE node {}: 8 numbers of {read:?}", u.node);
    }
    println!(
        "GATE: {} uses of the law taken, one a layer; the derived graph is the served one, {nodes} nodes",
        uses.len()
    );
    assert_eq!(uses.len(), 40, "a layer has one shared expert");
    Ok(())
}

/// **A number of another row is no equal one**: rank 1's of a layer in the middle, made of the row
/// of the layer before. The core refuses it before it asks the law, since that is no input of the
/// node that is replaced; a number that takes the node's own inputs the other way round the law
/// itself refuses; and a served graph with such a row is no longer the derived one.
#[test]
fn a_gate_of_another_row_is_refused() -> Result<(), String> {
    let usual = read()?;
    let (planted, plain) = firsts_of_equals(&usual, Some((20, 1)))?;
    let why = derived(&planted)
        .err()
        .ok_or("a number of another row is taken")?;
    println!("GATE planted, rank 1 has another layer's row: {why}");
    assert!(
        why.contains("law's input is neither the replaced node's nor"),
        "{why}"
    );
    let (mut turned, _) = firsts_of_equals(&usual, None)?;
    turned.reference_graph.laws[20].nodes[2].1.inputs.swap(0, 1);
    let why = derived(&turned)
        .err()
        .ok_or("a number with its inputs exchanged is taken")?;
    println!("GATE planted, rank 1 has its inputs exchanged: {why}");
    assert!(why.contains(FirstRefusal::NotEqual.cause()), "{why}");
    let mut served = for_ranks(&usual.graph, RUNS)?;
    let numbers = gate_numbers(&served.graph);
    assert_eq!(numbers.len(), 40 * 8);
    let (at, before) = (20 * 8 + 1, 19 * 8);
    served.graph.nodes[numbers[at]].inputs = served.graph.nodes[numbers[before]].inputs.clone();
    let (by_law, _) = firsts_of_equals(&usual, None)?;
    let (a, b) = (derived(&by_law)?, derived(&as_it_is(&usual, &served)?)?);
    let both = plain.now.iter().zip(&served.now).map(|(x, y)| (x.0, y.0));
    let why = same(&a, &b, both)
        .err()
        .ok_or("another graph is the derived one")?;
    println!("GATE planted in the served graph: {why}");
    Ok(())
}
