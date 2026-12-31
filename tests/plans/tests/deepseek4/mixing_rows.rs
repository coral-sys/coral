//! **The walk of a large step whose cards each mix their own rows**, on the model's own graph and
//! lines: what goes to a row's owner, what is brought to every card, and when. No kernel is asked
//! for.
use coral_deepseek4_h100::LINES;
use coral_model_deepseek4::cards::one_value;
use coral_model_deepseek4::graph::MixNodes;
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{PartNeedWire, BatchBucketWire};
use coral_planner_lm::plan::halves::split;
use coral_planner_lm::plan::{OwnRows, Src, WalkStep};
use coral_planner_lm::walk::Item;
use coral_test_plans::deepseek4::Tiny;
use std::collections::{BTreeMap, BTreeSet};

const CARDS: u64 = 4;

/// The model's graph with the split's rows, its walk on four cards, and that by rows.
fn walks(
    of: &Tiny,
    rows: u64,
) -> (
    ModelGraph,
    Vec<WalkStep>,
    Vec<WalkStep>,
    BTreeSet<NodeIxWire>,
) {
    let m = of.model();
    let nodes: BTreeSet<NodeIxWire> = one_value(&m.graph).mixing.into_iter().collect();
    let mut graph = m.graph.clone();
    let steps = split(&mut graph, LINES, CARDS)
        .and_then(|s| s.steps(&graph))
        .expect("a walk on four cards");
    let own = OwnRows {
        nodes: nodes.clone(),
        from: 512,
        start: BTreeSet::new(),
        alike: m.embed.into(),
    };
    let by_rows = own.walk(
        &graph,
        steps.clone(),
        (
            BatchBucketWire {
                requests: 32,
                tokens: rows,
            },
            CARDS,
        ),
        None,
    );
    (graph, steps, by_rows, nodes)
}

/// What a step reads of the graph.
fn read(g: &ModelGraph, s: &WalkStep) -> Vec<NodeIxWire> {
    match s.item {
        Item::Compute(n) => g.nodes[n.0 as usize]
            .inputs
            .iter()
            .map(|(x, _)| *x)
            .collect(),
        Item::Store(n) | Item::Gather(n) => vec![n],
    }
}

/// Every step finds what it reads where it reads it: a mixing its own rows, and any other step all
/// rows on its card.
#[test]
fn every_row_is_where_it_is_read() {
    let (g, before, steps, nodes) = walks(&Tiny::of(8), 512);
    // The cards that have some rows of a shared value of their own, and the values that every card
    // has whole.
    let (mut own, mut all) = (
        BTreeMap::<NodeIxWire, BTreeSet<u64>>::new(),
        BTreeSet::new(),
    );
    let mut brought: BTreeMap<String, usize> = BTreeMap::new();
    let part = PartNeedWire::ByRows { count: CARDS };
    for s in &steps {
        let n = s.item.node();
        let made = matches!(s.item, Item::Compute(_));
        for x in read(&g, s)
            .iter()
            .filter(|x| nodes.contains(x) || own.contains_key(x))
        {
            if s.by_rows && !s.joint {
                assert!(
                    own[x].contains(&s.rank),
                    "{:?} of card {} reads its rows of {x:?}",
                    s.item,
                    s.rank
                );
            } else if !(s.joint && s.by_rows) {
                assert!(
                    all.contains(x),
                    "{:?} of card {} reads all rows of {x:?}",
                    s.item,
                    s.rank
                );
            }
        }
        match (s.by_rows, s.joint, made) {
            (true, false, true) => {
                assert!(nodes.contains(&n) && s.part == part && s.node == Src::Node(n, 0));
                assert!(
                    own.entry(n).or_default().insert(s.rank),
                    "{n:?} twice on card {}",
                    s.rank
                );
            }
            // A sum whose rows go to their owners.
            (true, true, true) => {
                assert!(s.part == part && !nodes.contains(&n));
                own.insert(n, (0..CARDS).collect());
            }
            (true, true, false) => {
                assert!(
                    s.part == part && own[&n].len() as u64 == CARDS,
                    "all cards made their rows of {n:?}"
                );
                assert!(all.insert(n), "{n:?} is brought twice");
                *brought
                    .entry(g.registered_specs()[g.nodes[n.0 as usize].op].id.clone())
                    .or_default() += 1;
            }
            (true, false, false) => panic!("{:?} by rows", s.item),
            (false, ..) => assert!(!(made && nodes.contains(&n)), "{n:?} whole"),
        }
    }
    println!("BROUGHT {brought:?} of {} mixing nodes", nodes.len());
    assert!(
        nodes.iter().all(|n| own[n].len() as u64 == CARDS),
        "every card makes its rows of every mixing"
    );
    // The embedded word and its copies are one value on all cards.
    let embed = Tiny::of(8).model().embed;
    let alike = |steps: &[WalkStep]| {
        let of = steps
            .iter()
            .filter(|s| s.part == PartNeedWire::Alike { count: CARDS });
        of.map(|s| {
            (
                s.item.node(),
                s.joint,
                s.node == Src::Node(s.item.node(), 0),
            )
        })
        .collect::<Vec<_>>()
    };
    assert_eq!(alike(&steps), embed.map(|n| (n, true, true)));
    // Every other step is there as it was, on its card and in its card's order.
    let others = |steps: &[WalkStep], rank: u64| -> Vec<(Item, u64, bool)> {
        let shared = |n: NodeIxWire| own.contains_key(&n) || embed.contains(&n);
        let of = steps
            .iter()
            .filter(|s| s.rank == rank && !shared(s.item.node()));
        of.map(|s| (s.item, s.op, s.joint)).collect()
    };
    for rank in 0..CARDS {
        assert_eq!(others(&before, rank), others(&steps, rank), "card {rank}");
    }
}

/// In a step of fewer rows each mixing node is one step of all cards, behind the sum or the mixing
/// that it reads and before every reader; every other step is as it was.
#[test]
fn a_small_step_makes_one_value_on_all_cards() {
    let (g, before, steps, nodes) = walks(&Tiny::of(8), 128);
    let one: BTreeSet<NodeIxWire> = nodes
        .iter()
        .copied()
        .chain(Tiny::of(8).model().embed)
        .collect();
    let mut made = BTreeSet::new();
    let sums: BTreeSet<NodeIxWire> = before
        .iter()
        .filter(|s| s.joint && matches!(s.item, Item::Compute(_)))
        .map(|s| s.item.node())
        .collect();
    let mut summed = BTreeSet::new();
    for s in &steps {
        let n = s.item.node();
        for x in read(&g, s).iter().filter(|x| one.contains(x)) {
            assert!(
                made.contains(x),
                "{:?} of card {} reads {x:?} before it is made",
                s.item,
                s.rank
            );
        }
        let alike = s.part == PartNeedWire::Alike { count: CARDS };
        assert_eq!(
            alike,
            one.contains(&n) && matches!(s.item, Item::Compute(_)),
            "{:?}",
            s.item
        );
        if alike {
            assert!(
                s.joint && s.rank == 0 && !s.by_rows && s.node == Src::Node(n, 0) && made.insert(n),
                "{n:?}"
            );
            let sum = read(&g, s).into_iter().filter(|x| sums.contains(x));
            assert!(
                sum.into_iter().all(|x| summed.contains(&x)),
                "{n:?} reads a sum that is not there"
            );
        } else if s.joint {
            summed.insert(n);
        }
    }
    assert_eq!(made, one);
    for rank in 0..CARDS {
        let others = |steps: &[WalkStep]| -> Vec<(Item, u64, bool)> {
            let of = steps
                .iter()
                .filter(|s| s.rank == rank && !one.contains(&s.item.node()));
            of.map(|s| (s.item, s.op, s.joint)).collect()
        };
        assert_eq!(others(&before), others(&steps), "card {rank}");
    }
}

/// The nodes that the graph's operators give are those that the model names, and all of them.
#[test]
fn the_mixing_is_found_by_its_operators() {
    let m = Tiny::of(8).model();
    let of = |mix: &MixNodes| {
        [
            &[mix.weights][..],
            &mix.parts,
            &[mix.row, mix.norm, mix.out],
        ]
        .concat()
    };
    let mut all: Vec<NodeIxWire> = m
        .layers
        .iter()
        .flat_map(|l| [of(&l.mix_attention), of(&l.mix_experts)].concat())
        .collect();
    let read = |n: NodeIxWire, at: usize| m.graph.nodes[n.0 as usize].inputs[at].0;
    let row = read(m.norm_out, 0);
    all.extend([read(row, 1), row]);
    all.sort_unstable();
    let one = one_value(&m.graph);
    assert_eq!((one.alike, one.mixing), (m.embed.to_vec(), all));
}
