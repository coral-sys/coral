//! **A value of which each card makes its own rows**: card `q` of a plan makes rows `qQ` to
//! `qQ + Q - 1` of a step of `R` rows, where `Q` is `R` over the number of cards. It is one node,
//! made by as many units as there are cards, each for other rows, and not a copy of it on each
//! card.
//!
//! What such a node reads of a sum over all cards goes to the rows' owner alone. What another node
//! reads of it, or of such a sum, has to be brought to every card first, by a step of all cards
//! that gathers the rows of each.
//!
//! In a smaller step such a node is one value as well, since all plans share one graph: every card
//! computes it whole from its own copies, all in one unit.
//!
//! How many of its rows are live is a number of the record, one for each card, and the record's
//! upload states two facts of each.
use super::{Src, WalkStep};
use crate::walk::Item;
use coral_plan_schema::data::{AffineWire, AssertWire, BindingWire, LinearWire, VarWire};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::{PartNeedWire, BatchBucketWire};
use std::collections::{BTreeMap, BTreeSet};

/// The nodes that each card makes for its own rows alone, and from which size of a step on. The
/// default is none.
#[derive(Clone, Debug, Default)]
pub struct OwnRows {
    /// The nodes.
    pub nodes: BTreeSet<NodeIxWire>,
    /// The fewest rows of a step that is shared so. In a smaller one each of the nodes is one value
    /// too, which every card computes whole from its own copies.
    pub from: u64,
    /// More nodes of which each card computes its own rows in a step that is shared. In a smaller
    /// one each card has a copy of its own of these.
    pub start: BTreeSet<NodeIxWire>,
    /// The nodes that are one value on every card in a step of any size: what the others read that
    /// no sum gives.
    pub alike: BTreeSet<NodeIxWire>,
}

/// The rows of one card's part of a step of `rows`.
pub(super) fn share(bucket: BatchBucketWire, ranks: u64) -> BatchBucketWire {
    let steps = bucket.tokens / ranks;
    BatchBucketWire {
        requests: bucket.requests.min(steps),
        tokens: steps,
    }
}

impl OwnRows {
    /// Whether a step of `rows` over `ranks` cards is shared by rows.
    pub(super) fn serve(&self, bucket: BatchBucketWire, ranks: u64) -> bool {
        !self.nodes.is_empty()
            && ranks > 1
            && bucket.tokens >= self.from
            && bucket.tokens.is_multiple_of(ranks)
    }

    /// The walk `steps` of a step of `bucket`, behind which another plan reads the row `hands`.
    pub fn walk(
        &self,
        graph: &ModelGraph,
        steps: Vec<WalkStep>,
        (bucket, ranks): (BatchBucketWire, u64),
        hands: Option<NodeIxWire>,
    ) -> Vec<WalkStep> {
        if ranks < 2 || self.nodes.is_empty() && self.alike.is_empty() {
            steps
        } else if self.serve(bucket, ranks) {
            one_value(&self.alike, self.shared(graph, steps, ranks, hands), ranks)
        } else {
            one_value(
                &self.nodes.union(&self.alike).copied().collect(),
                steps,
                ranks,
            )
        }
    }

    /// The walk `steps` of a step that is shared.
    fn shared(
        &self,
        graph: &ModelGraph,
        steps: Vec<WalkStep>,
        ranks: u64,
        hands: Option<NodeIxWire>,
    ) -> Vec<WalkStep> {
        let part = PartNeedWire::ByRows { count: ranks };
        let own = |n: &NodeIxWire| self.nodes.contains(n) || self.start.contains(n);
        // A step that stores a value, or takes the rows of it that emit, reads the value itself.
        let read = |s: &WalkStep| match s.item {
            Item::Compute(n) => graph.nodes[n.0 as usize]
                .inputs
                .iter()
                .map(|(x, _)| *x)
                .collect(),
            Item::Store(n) | Item::Gather(n) => vec![n],
        };
        let made = |s: &WalkStep| match s.item {
            Item::Compute(n) => Some(n),
            _ => None,
        };
        let makes_own = |s: &WalkStep| made(s).is_some_and(|n| own(&n));
        // The sums that such a node reads.
        let summed: BTreeSet<NodeIxWire> = steps
            .iter()
            .filter(|s| s.joint)
            .filter_map(made)
            .filter(|n| steps.iter().any(|s| makes_own(s) && read(s).contains(n)))
            .collect();
        let shared = |n: &NodeIxWire| own(n) || summed.contains(n);
        // A shared value has one name on all cards: its own, or that of the copy which a kernel
        // stored.
        let inputs = |s: &WalkStep| {
            let one = |x: &Src| match *x {
                Src::Copy(n, _) | Src::Node(n, _) if shared(&n) => Src::Copy(n, 0),
                other => other,
            };
            s.inputs.iter().map(one).collect::<Vec<_>>()
        };
        let gather = |n: NodeIxWire| WalkStep {
            item: Item::Gather(n),
            rank: 0,
            joint: true,
            part,
            op: graph.nodes[n.0 as usize].op as u64,
            node: Src::Node(n, 0),
            len: graph.nodes[n.0 as usize].len,
            inputs: vec![Src::Node(n, 0)],
            by_rows: true,
        };
        let mut out: Vec<WalkStep> = vec![];
        let mut brought: BTreeSet<NodeIxWire> = BTreeSet::new();
        let mut at = 0;
        while at < steps.len() {
            let s = &steps[at];
            if s.joint {
                at += 1;
                match s.item {
                    // The gathers are put where they are needed.
                    Item::Gather(n) if shared(&n) => {}
                    Item::Compute(n) if summed.contains(&n) => {
                        // A sum adds the cards' parts, which have names of their own.
                        out.push(WalkStep {
                            part,
                            by_rows: true,
                            ..s.clone()
                        });
                    }
                    _ => {
                        let needs = read(s).into_iter();
                        let needs: Vec<_> = needs
                            .filter(|n| shared(n) && !brought.contains(n))
                            .collect();
                        out.extend(needs.iter().copied().map(gather));
                        brought.extend(needs);
                        out.push(WalkStep {
                            inputs: inputs(s),
                            ..s.clone()
                        });
                    }
                }
                continue;
            }
            // The steps up to the next one of all cards, card by card.
            let end = steps[at..]
                .iter()
                .position(|s| s.joint)
                .map_or(steps.len(), |n| at + n);
            let mut each: Vec<Vec<WalkStep>> = (0..ranks).map(|_| vec![]).collect();
            for s in &steps[at..end] {
                let n = s.item.node();
                let whole = WalkStep {
                    inputs: inputs(s),
                    ..s.clone()
                };
                if !makes_own(s) {
                    each[s.rank as usize].push(whole);
                    continue;
                }
                let alone = !steps[at..end]
                    .iter()
                    .any(|x| x.item == s.item && x.rank != s.rank);
                for q in if alone { 0..ranks } else { s.rank..s.rank + 1 } {
                    each[q as usize].push(WalkStep {
                        rank: q,
                        part,
                        node: Src::Node(n, 0),
                        by_rows: true,
                        ..whole.clone()
                    });
                }
            }
            // Each card's steps up to its first one that reads what has to be brought first; then
            // that is brought, and so on.
            loop {
                let wants = |s: &WalkStep| {
                    let all = read(s).into_iter();
                    let all: Vec<_> = all
                        .filter(|n| !s.by_rows && shared(n) && !brought.contains(n))
                        .collect();
                    (!all.is_empty()).then_some(all)
                };
                let mut needed: BTreeSet<NodeIxWire> = BTreeSet::new();
                for own in &mut each {
                    let stop = own
                        .iter()
                        .position(|s| wants(s).is_some())
                        .unwrap_or(own.len());
                    needed.extend(own.get(stop).and_then(wants).into_iter().flatten());
                    out.extend(own.drain(..stop));
                }
                if needed.is_empty() {
                    break;
                }
                out.extend(needed.iter().copied().map(gather));
                brought.extend(needed);
            }
            at = end;
        }
        // The other plan reads all of its rows on each card.
        out.extend(
            hands
                .filter(|n| shared(n) && !brought.contains(n))
                .map(gather),
        );
        out
    }
}

/// The walk `steps` where each of `nodes` is one value that every card computes, in one step of all
/// of them. Between two steps of all cards those come first, in the graph's order, that read
/// weights, sums over all cards and one another alone. One that reads what each card computes in
/// between stands behind that, on every card, and so does one that reads it.
fn one_value(nodes: &BTreeSet<NodeIxWire>, steps: Vec<WalkStep>, ranks: u64) -> Vec<WalkStep> {
    let inputs = |s: &WalkStep| {
        let one = |x: &Src| match *x {
            Src::Copy(n, _) | Src::Node(n, _) if nodes.contains(&n) => Src::Copy(n, 0),
            other => other,
        };
        s.inputs.iter().map(one).collect::<Vec<_>>()
    };
    let mut out: Vec<WalkStep> = vec![];
    for run in steps.chunk_by(|a, b| a.joint == b.joint) {
        // What the cards compute up to each value that stands behind their own steps, and that
        // value; `past` says how many of these each card has passed.
        let mut behind: Vec<(Vec<WalkStep>, Option<WalkStep>)> = vec![(vec![], None)];
        let mut past: BTreeMap<u64, usize> = BTreeMap::new();
        let mut made: BTreeSet<NodeIxWire> = BTreeSet::new();
        for s in run {
            let s = WalkStep {
                inputs: inputs(s),
                ..s.clone()
            };
            let at = past.entry(s.rank).or_default();
            match s.item {
                Item::Compute(n) if nodes.contains(&n) && !s.joint => {
                    let reads = |x: &Src| matches!(x, Src::Copy(m, _) | Src::Node(m, _) if made.contains(m));
                    let waits = s.inputs.iter().any(reads);
                    let first = s.rank == 0;
                    let one = WalkStep {
                        joint: true,
                        part: PartNeedWire::Alike { count: ranks },
                        node: Src::Node(n, 0),
                        ..s
                    };
                    if waits {
                        made.insert(n);
                        if first {
                            behind[*at].1 = Some(one);
                            behind.push((vec![], None));
                        }
                        *at += 1;
                    } else if first {
                        out.push(one);
                    }
                }
                item => {
                    if !s.joint {
                        made.insert(item.node());
                    }
                    behind[*at].0.push(s);
                }
            }
        }
        for (own, one) in behind {
            out.extend(own);
            out.extend(one);
        }
    }
    out
}

/// The names of a unit whose item `i` is the row `from + i` of the step.
pub(super) fn named_from(b: &mut BindingWire, from: u64) {
    let begin = |a: &mut AffineWire| {
        let rows: i64 = a
            .linear
            .terms
            .iter()
            .filter(|(_, v)| *v == VarWire::Dim(0))
            .map(|(k, _)| *k)
            .sum();
        a.linear.constant += rows * from as i64;
    };
    begin(&mut b.item_index);
    b.inputs
        .iter_mut()
        .chain(&mut b.outputs)
        .for_each(|t| begin(&mut t.index));
}

/// What a record says of how many live rows each card has, `counts` being the first card's
/// parameter: they are live ones, and the card has all of its rows that are. With the parameter's
/// range, from none to the card's share, that is one number.
pub(super) fn facts(bucket: BatchBucketWire, ranks: u64, counts: ParamIxWire) -> Vec<AssertWire> {
    let q = share(bucket, ranks).tokens as i64;
    let term = |constant, terms| AffineWire {
        linear: LinearWire {
            constant,
            terms,
            stride_terms: vec![],
        },
        words: vec![],
    };
    let live = VarWire::Param(ParamIxWire(1));
    let fact = |guard, conclusion| AssertWire::AllHold {
        rank: 0,
        bounds: vec![],
        guards: vec![guard],
        conclusion,
    };
    let of = |rank: u64| {
        let (from, n) = (
            rank as i64 * q,
            VarWire::Param(ParamIxWire(counts.0 + rank)),
        );
        let left = |less: i64| term(-from - less, vec![(1, live.clone()), (-1, n.clone())]);
        let mine = |less: i64| term(-less, vec![(1, n.clone())]);
        [fact(mine(1), left(0)), fact(left(1), mine(q))]
    };
    (0..ranks).flat_map(of).collect()
}
