//! A small encoder cut by rows over two GPUs: what each GPU computes and reads, what is joined and
//! handed over, and what is refused.
use super::super::{split_but, Split, CONCAT, SLICE};
use super::*;
use crate::plan::projection::own_runs;
use crate::plan::{Src, WalkStep};
use crate::walk::Item;
use coral_plan_schema::graph::Kind;
use coral_plan_schema::kernel::PartNeedWire;
use coral_plan_schema::token_step::ops;
use std::collections::BTreeSet;

const NORM: &str = "t/norm";
const ATTEND: &str = "t/attend";
const SOME_ROWS: &str = "t/attend-rows";

const LINES: [DeviceOpRowSplit; 5] = [
    DeviceOpRowSplit::of(ops::MATMUL, &[0], 0),
    DeviceOpRowSplit::of(ops::REPEAT_SLICE, &[], 3),
    DeviceOpRowSplit::of(ops::ADD, &[0, 1], 0),
    DeviceOpRowSplit::of(NORM, &[0], 0),
    DeviceOpRowSplit {
        op: ATTEND,
        sliced_inputs: &[0],
        count_word: 0,
        part_op: Some((SOME_ROWS, &[0, 1])),
    },
];

/// Four rows of 8 numbers: a value that the first GPU makes, its product with a weight, a bias that
/// is added to it, a norm, an attention whose queries are its own rows and whose keys are all rows,
/// and a tail that reads all rows.
struct Small {
    g: ModelGraph,
    made: NodeIxWire,
    product: NodeIxWire,
    bias: NodeIxWire,
    sum: NodeIxWire,
    norm: NodeIxWire,
    q: NodeIxWire,
    k: NodeIxWire,
    attend: NodeIxWire,
    tail: NodeIxWire,
    weights: [NodeIxWire; 4],
}

fn small() -> Small {
    let mut g = ModelGraph::default();
    let mut leaf = |id: &str, words: &[u64], kind, len| {
        let r = g.op_index(id, words, kind).expect("a row");
        g.node(r, &[], len).expect("a leaf")
    };
    let x = leaf(ops::INPUT, &[3], Kind::ClientInput, 32);
    let weights = [(0, 64), (1, 8), (2, 64), (3, 64)]
        .map(|(i, n)| leaf(ops::WEIGHT, &[i, n], Kind::Weight, n));
    let mut node = |id: &str, words: &[u64], ins: &[NodeIxWire]| {
        let r = g.op_index(id, words, Kind::Continuous).expect("a row");
        let ins: Vec<_> = ins.iter().map(|n| (*n, Reach::Now)).collect();
        g.node(r, &ins, 32).expect("a node")
    };
    let product_words = [4, 8, 8, 0];
    let made = node("t/turn", &[32], &[x]);
    let product = node(ops::MATMUL, &product_words, &[made, weights[0]]);
    let bias = node(ops::REPEAT_SLICE, &[8, 0, 8, 4], &[weights[1]]);
    let sum = node(ops::ADD, &[32, 2, 0], &[product, bias]);
    let norm = node(NORM, &[4, 8], &[sum, weights[1]]);
    let q = node(ops::MATMUL, &product_words, &[norm, weights[2]]);
    let k = node(ops::MATMUL, &product_words, &[norm, weights[3]]);
    let attend = node(ATTEND, &[4, 2], &[q, k]);
    let tail = node("t/tail", &[32], &[attend]);
    Small {
        g,
        made,
        product,
        bias,
        sum,
        norm,
        q,
        k,
        attend,
        tail,
        weights,
    }
}

impl Small {
    fn cut(&self) -> Vec<NodeIxWire> {
        vec![
            self.product,
            self.bias,
            self.sum,
            self.norm,
            self.q,
            self.attend,
        ]
    }

    /// The split of the graph with `first` and `cut`, where every node belongs to the value's own
    /// steps.
    fn split(
        &mut self,
        lines: &[DeviceOpRowSplit],
        first: &[NodeIxWire],
        cut: &[NodeIxWire],
        cards: u64,
    ) -> Result<Split, String> {
        let own: BTreeSet<NodeIxWire> = self.g.computed().into_iter().collect();
        split_but(
            &mut self.g,
            &[],
            &own,
            Some(&ByRows { lines, first, cut }),
            cards,
        )
    }
}

fn of(steps: &[WalkStep], n: NodeIxWire) -> Vec<&WalkStep> {
    steps.iter().filter(|s| s.item.node() == n).collect()
}

/// Each GPU computes its two rows, and what every row reads is whole on each GPU.
#[test]
fn each_card_computes_its_rows_and_reads_theirs() {
    let mut m = small();
    let (first, cut) = ([m.made], m.cut());
    let s = m.split(&LINES, &first, &cut, 2).expect("a split");
    let g = &m.g;
    let steps = s.steps(g).expect("the steps");
    let words = |op: u64| {
        (
            g.ops[op as usize].id.as_str(),
            g.ops[op as usize].attributes.as_slice(),
        )
    };
    let half = |k: u64| (SLICE, vec![1, 32, k * 16, 16]);
    for (n, part, words_of) in [
        (m.product, ops::MATMUL, vec![2, 8, 8, 0]),
        (m.bias, ops::REPEAT_SLICE, vec![8, 0, 8, 2]),
        (m.sum, ops::ADD, vec![16, 2, 0]),
        (m.norm, NORM, vec![2, 8]),
        (m.q, ops::MATMUL, vec![2, 8, 8, 0]),
        (m.attend, SOME_ROWS, vec![2, 4, 2]),
    ] {
        let parts: Vec<_> = of(&steps, n).into_iter().filter(|x| !x.joint).collect();
        assert_eq!(parts.len(), 2, "node {}", n.0);
        for (k, x) in (0..).zip(parts) {
            assert_eq!(
                (x.rank, x.node, x.len, words(x.op)),
                (k, Src::Node(n, k + 1), 16, (part, &words_of[..]))
            );
            assert!(matches!(x.part, PartNeedWire::Split { index, count: 2, .. } if index == k));
        }
    }
    let input = |n: NodeIxWire, k: usize, i: usize| {
        of(&steps, n)
            .into_iter()
            .filter(|x| !x.joint)
            .nth(k)
            .expect("a part")
            .inputs[i]
    };
    for k in 0..2 {
        let sub = k as u64 + 1;
        // Its rows of what it computed itself, and all of the weight, the bias and the keys.
        assert_eq!(
            [input(m.sum, k, 0), input(m.sum, k, 1)],
            [Src::Node(m.product, sub), Src::Node(m.bias, sub)]
        );
        assert_eq!(
            [input(m.norm, k, 0), input(m.norm, k, 1)],
            [Src::Node(m.sum, sub), Src::Node(m.weights[1], 0)]
        );
        assert_eq!(
            [input(m.q, k, 0), input(m.q, k, 1)],
            [Src::Node(m.norm, sub), Src::Node(m.weights[2], 0)]
        );
        assert_eq!(
            [input(m.attend, k, 0), input(m.attend, k, 1)],
            [Src::Node(m.q, sub), Src::Copy(m.k, 0)]
        );
        assert_eq!(input(m.bias, k, 0), Src::Node(m.weights[1], 0));
        // Its rows of the value that was handed to it, which it cuts itself. The `sub` of a slice
        // is one more than the index of its operator's row.
        let Src::Node(n, cut) = input(m.product, k, 0) else {
            panic!("a copy")
        };
        assert_eq!(
            (n, words(cut - 1)),
            (m.made, (half(k as u64).0, &half(k as u64).1[..]))
        );
    }
    // Each GPU computes all of the keys itself, from the norm that both joined.
    let keys = of(&steps, m.k);
    assert!(
        keys.len() == 2
            && keys
                .iter()
                .all(|x| matches!(x.part, PartNeedWire::Copy { .. })
                    && x.inputs[0] == Src::Node(m.norm, 0))
    );
    // What is read whole is joined, once, and nothing else is.
    let joined: Vec<_> = steps
        .iter()
        .filter(|x| x.joint && matches!(x.item, Item::Compute(_)))
        .collect();
    assert_eq!(
        joined.iter().map(|x| x.item.node()).collect::<Vec<_>>(),
        [m.norm, m.attend]
    );
    assert!(joined
        .iter()
        .all(|x| words(x.op) == (CONCAT, &[1, 16, 16][..])));
    assert!(of(&steps, m.tail)
        .iter()
        .all(|x| x.inputs[0] == Src::Node(m.attend, 0)));
}

/// The first GPU's value is made once and handed to both GPUs. Then each cuts its rows out of it,
/// right before the product.
#[test]
fn what_the_first_card_makes_is_handed_over() {
    let mut m = small();
    let (first, cut) = ([m.made], m.cut());
    let s = m.split(&LINES, &first, &cut, 2).expect("a split");
    assert_eq!((&s.first, &s.handed), (&vec![m.made], &vec![m.made]));
    let steps = s.steps(&m.g).expect("the steps");
    let seen: Vec<_> = steps
        .iter()
        .take(4)
        .map(|x| (x.item, x.rank, x.joint, matches!(x.node, Src::Node(_, 0))))
        .collect();
    let (make, give) = (Item::Compute(m.made), Item::Gather(m.made));
    assert_eq!(
        seen,
        [
            (make, 0, false, true),
            (give, 0, true, true),
            (make, 0, false, false),
            (Item::Compute(m.product), 0, false, false)
        ]
    );
    // One slice a card.
    assert_eq!(of(&steps, m.made).len(), 4);
    // A value that every GPU makes for itself cannot be read by its rows: the second GPU's copy has
    // another name.
    let why = m
        .split(&LINES, &[], &cut, 2)
        .expect("a split")
        .steps(&m.g)
        .err();
    assert!(why.is_some_and(|w| w.contains("no value that was handed over")));
}

/// **What a GPU cuts of a value that was handed over is a run, and nothing else is one**: not the
/// value, not a GPU's own copy of it, whose number is not 0 either, and not what is cut of a value
/// that nobody gave to all. The place of a value goes by this.
#[test]
fn a_run_is_what_a_card_cuts_of_a_given_value() {
    let mut m = small();
    let (first, cut) = ([m.made], m.cut());
    let s = m.split(&LINES, &first, &cut, 2).expect("a split");
    let steps = s.steps(&m.g).expect("the steps");
    let read: BTreeSet<(u64, u64)> = of(&steps, m.product)
        .iter()
        .map(|x| match x.inputs[0] {
            Src::Node(n, sub) => (n.0, sub),
            Src::Copy(..) => panic!("a card reads its run"),
        })
        .collect();
    assert_eq!(read.len(), 2, "one for each card");
    assert!(read.iter().all(|(n, sub)| *n == m.made.0 && *sub != 0));
    assert_eq!(own_runs(&steps), read);
    // The gather and one of the slices, by themselves.
    let give = steps.iter().find(|s| s.gives_to_all() == Some(m.made));
    let give = give.expect("the gather").clone();
    let run = of(&steps, m.made)
        .into_iter()
        .find(|s| own_runs(&[give.clone(), (*s).clone()]).len() == 1);
    let run = run.expect("a slice").clone();
    assert_eq!(own_runs(std::slice::from_ref(&run)), BTreeSet::new());
    let copy = WalkStep {
        node: Src::Node(m.made, 1),
        inputs: vec![Src::Node(m.weights[0], 0)],
        ..run
    };
    assert_eq!(own_runs(&[give, copy]), BTreeSet::new());
}

/// With one GPU nothing is cut, and if no nodes are to be cut, each GPU computes everything.
#[test]
fn without_rows_all_is_as_it_was() {
    let mut m = small();
    let cut = m.cut();
    let one = m.split(&LINES, &[], &cut, 1).expect("a split");
    assert!(one.nodes.is_empty() && one.handed.is_empty());
    let whole = m.split(&LINES, &[], &[], 2).expect("a split");
    let steps = whole.steps(&m.g).expect("the steps");
    assert_eq!(
        (whole.nodes.len(), whole.parts.len(), steps.len()),
        (0, 0, 2 * m.g.computed().len())
    );
    assert!(steps
        .iter()
        .all(|x| matches!(x.part, PartNeedWire::Copy { .. })));
}

/// The nodes that only the first GPU computes, and the nodes that are cut.
type FirstAndCut = (Vec<NodeIxWire>, Vec<NodeIxWire>);

#[test]
fn what_cannot_be_cut_is_refused_by_its_node() {
    let why = |lines: &[DeviceOpRowSplit], change: &dyn Fn(&Small) -> FirstAndCut, cards| {
        let mut m = small();
        let (first, cut) = change(&m);
        m.split(lines, &first, &cut, cards)
            .err()
            .unwrap_or_default()
    };
    let all = |m: &Small| (vec![m.made], m.cut());
    assert_eq!(why(&LINES, &all, 2), "");
    assert!(why(&LINES[1..], &all, 2)
        .ends_with("(coral/matmul): the model does not say how it is cut by rows"));
    assert!(why(&LINES, &all, 3).ends_with("rows: 4 has no 3 equal parts"));
    assert!(
        why(&LINES, &|m| (vec![m.made], vec![m.made]), 2).contains("the first card alone makes it")
    );
    assert!(why(&LINES, &|m| (vec![], vec![m.weights[0]]), 2)
        .contains("no node of a value's own steps"));
    let odd = [DeviceOpRowSplit::of(NORM, &[2], 0)];
    assert!(why(&odd, &|m| (vec![], vec![m.norm]), 2).ends_with("it has no input 2"));
    let odd = [DeviceOpRowSplit::of(NORM, &[0], 5)];
    assert!(why(&odd, &|m| (vec![], vec![m.norm]), 2).ends_with("it has no word 5"));
}
