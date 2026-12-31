//! **A unit that spans all GPUs**: a stretch of the graph whose parts, copies and joins are
//! computed by one kernel contract on all GPUs of a plan, such as a layer's experts with a part on
//! each GPU. The walk over several GPUs ([`super::halves`]) lists the steps of one GPU and then
//! those of the next, so it never offers all steps of such a contract as one need. [`gathered`]
//! does.
//!
//! The steps of a stretch are in the order of the walk: between two joins those of the first GPU,
//! then those of the second, and so on. A node that is not split is a copy on each GPU in the walk.
//! In a stretch the first GPU alone makes it if it is the last node of the stretch or if each of
//! its readers is made once: the unit itself writes on all GPUs whatever is kept of it. If no entry
//! covers such a list, the last node may stay a copy on each GPU, made from what that GPU has, as
//! the weights of a choice are.
//!
//! If no entry covers such a list, the steps stay those of the walk.
use super::projection::DoneBy;
use super::{asks::ReadSub, frame::RankIx, visit, Src, Walk, WalkStep};
use coral_plan_schema::declared::OpModeWire;
use crate::walk::Item;
use coral_plan_schema::data::ViewWire;
use coral_plan_schema::graph::{Kind, ModelGraph, Node};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{BuiltWire, CoversWire, PartNeedWire, PartPatternWire, BatchBucketWire};
use std::collections::{BTreeMap, BTreeSet};

impl Walk<'_> {
    /// The steps of a class, with the runs that one unit over all GPUs computes ([`gathered`]).
    pub(super) fn walked(&self, class: usize) -> Walked {
        let steps = self.steps_for(self.t.classes[class]);
        let count = self.t.ranks.len() as u64;
        let all = PartNeedWire::AllRanks { count };
        let over_all = |c: &&CoversWire| c.parts.contains(&PartPatternWire::AllRanks { count });
        let covers = self
            .catalog
            .entries
            .iter()
            .map(|e| &e.covers)
            .filter(over_all);
        // An entry that makes nothing compares what the cards have.
        let (mut compares, covers): (Vec<&CoversWire>, Vec<&CoversWire>) =
            covers.partition(|c| c.ops.iter().all(|o| o.mode == OpModeWire::Gather));
        let Some(most) = covers.iter().map(|c| c.ops.len()).max() else {
            return Walked {
                steps,
                runs: BTreeMap::new(),
            };
        };
        let firsts: Vec<CoversWire> = covers
            .iter()
            .map(|c| CoversWire {
                ops: c.ops[..c.ops.len().min(1)].to_vec(),
                followed_by: None,
                ..(*c).clone()
            })
            .collect();
        let need = |run: &[WalkStep]| self.need(run, all, class, &ReadSub::new());
        let begins = |s: &WalkStep| {
            let need = need(std::slice::from_ref(s));
            firsts.iter().any(|c| c.matches(&need))
        };
        let covered = |run: &[WalkStep]| {
            let need = need(run);
            covers.iter().any(|c| c.matches(&need))
        };
        let mut walked = gathered(self.graph, steps, most, begins, covered);
        // Behind the step the choices that several cards made are compared, as many at once as an
        // entry takes. One that no entry takes stays as it is: the plan's own check refuses it by
        // name.
        compares.sort_by_key(|c| std::cmp::Reverse(c.ops.len()));
        let choices = walked.choices(self.graph);
        let mut rest = &choices[..];
        while !rest.is_empty() {
            let taken = compares.iter().find_map(|c| {
                let (some, _) = rest.split_at_checked(c.ops.len() / count as usize)?;
                let run = taken_from_each(self.graph, some, count);
                c.matches(&need(&run)).then_some((some.len(), run))
            });
            let Some((some, run)) = taken.filter(|(some, _)| *some > 0) else {
                break;
            };
            walked.compare(run);
            rest = &rest[some..];
        }
        walked
    }

    /// The steps of a class. If every row of a plan invocation emits (one step for each request),
    /// the picks are the rows themselves and nothing is gathered to them. A joint gather, which
    /// brings a value to every rank, stays.
    fn steps_for(&self, bucket: BatchBucketWire) -> Vec<WalkStep> {
        let picks = self
            .steps
            .first()
            .is_none_or(|s| self.rows_at(s.item.node(), bucket).picks);
        let steps = if !picks {
            self.steps
                .iter()
                .filter(|s| s.gives_to_all().is_some() || !matches!(s.item, Item::Gather(_)))
                .cloned()
                .collect()
        } else {
            self.steps.to_vec()
        };
        // The draft model's passes and a value that is made have no such node.
        if self.makes || self.passes.is_some() {
            return steps;
        }
        self.own_rows.walk(
            self.graph,
            steps,
            (bucket, self.t.ranks.len() as u64),
            self.hands.as_ref().map(|h| h.0),
        )
    }
}

/// The steps of a class, and the runs among them that one unit over all GPUs computes: the first
/// step of each run and its number of steps.
pub(super) struct Walked {
    /// The steps, in the order of the plan's units.
    pub steps: Vec<WalkStep>,
    /// The runs.
    pub runs: BTreeMap<usize, usize>,
}

impl Walked {
    /// The end of the steps that a unit starting at `at` may compute, if no run begins at `at`: the
    /// start of the next run, or the end of the plan.
    pub fn end(&self, at: usize) -> usize {
        self.runs
            .range(at..)
            .next()
            .map_or(self.steps.len(), |(run, _)| *run)
    }

    /// Inserts `more` before the step at `at`, where no run begins.
    pub fn insert(&mut self, at: usize, more: Vec<WalkStep>) {
        if more.is_empty() {
            return;
        }
        let behind = self.runs.split_off(&at);
        self.runs
            .extend(behind.into_iter().map(|(run, len)| (run + more.len(), len)));
        self.steps.splice(at..at, more);
    }

    /// Takes the steps of `items` that rank `rank` does up to `at`, in their order, as far as they
    /// stand behind it and before the next step of all ranks.
    pub fn bring_next(&mut self, at: usize, rank: RankIx, items: &[Item]) {
        for (k, item) in items.iter().enumerate() {
            let behind = self.steps[at..]
                .iter()
                .take_while(|s| !s.joint)
                .position(|s| s.rank == rank.0 && s.item == *item);
            let Some(behind) = behind.filter(|n| *n >= k) else {
                return;
            };
            self.move_earlier(at + behind, at + k);
        }
    }

    /// The choices that a run makes and gives to every card, in the order of the runs: two cards
    /// may each make a right one and not the same.
    pub fn choices(&self, graph: &ModelGraph) -> Vec<NodeIxWire> {
        let of = |(at, len): (&usize, &usize)| {
            let run = &self.steps[*at..*at + *len];
            let given = |n: &NodeIxWire| run.iter().any(|s| s.item == Item::Gather(*n));
            let made = |s: &WalkStep| match s.item {
                Item::Compute(n) if graph.kind(n) == Kind::Discrete => Some(n),
                _ => None,
            };
            run.iter()
                .filter_map(made)
                .filter(given)
                .collect::<Vec<_>>()
        };
        self.runs.iter().flat_map(of).collect()
    }

    /// Puts `run`, one of [`taken_from_each`], behind all steps.
    pub fn compare(&mut self, run: Vec<WalkStep>) {
        self.runs.insert(self.steps.len(), run.len());
        self.steps.extend(run);
    }

    /// Whether the run at `at` compares: it makes nothing, and takes from each card what that one
    /// has.
    pub fn compares(&self, at: usize) -> bool {
        let run = self.runs.get(&at).map(|len| &self.steps[at..at + len]);
        run.is_some_and(|run| run.iter().all(|s| matches!(s.item, Item::Gather(_))))
    }

    /// Whether a run at `at` or behind it compares.
    pub fn compares_from(&self, at: usize) -> bool {
        self.runs.range(at..).any(|(run, _)| self.compares(*run))
    }

    /// Moves the step at `from` to `to`, before the step there. No run lies between the two.
    pub fn move_earlier(&mut self, from: usize, to: usize) {
        self.steps[to..=from].rotate_right(1);
    }
}

/// A walk by its items. The first GPU walks every item, so the items are numbered in graph order.
struct Items<'a> {
    steps: &'a [WalkStep],
    /// The number of each step's item.
    item_of: Vec<usize>,
    /// The items, by that number.
    items: Vec<ItemSteps>,
    /// Pairs of a node and a node that reads it.
    readers: BTreeSet<(u64, u64)>,
}

/// The places of an item's steps.
struct ItemSteps {
    item: Item,
    first: usize,
    last: usize,
    /// How many steps there are.
    steps: usize,
}

fn is_copy(s: &WalkStep) -> bool {
    matches!(s.part, PartNeedWire::Copy { .. })
}

impl<'a> Items<'a> {
    fn of(graph: &ModelGraph, steps: &'a [WalkStep]) -> Items<'a> {
        let mut items: Vec<ItemSteps> = vec![];
        let mut numbers: BTreeMap<Item, usize> = BTreeMap::new();
        let mut item_of = vec![];
        for (at, s) in steps.iter().enumerate() {
            let number = *numbers.entry(s.item).or_insert(items.len());
            if number == items.len() {
                items.push(ItemSteps {
                    item: s.item,
                    first: at,
                    last: at,
                    steps: 0,
                });
            }
            items[number].last = at;
            items[number].steps += 1;
            item_of.push(number);
        }
        let reads = |(n, node): (u64, &Node)| {
            node.inputs
                .iter()
                .map(move |(s, _)| (s.0, n))
                .collect::<Vec<_>>()
        };
        let readers = (0..).zip(&graph.nodes).flat_map(reads).collect();
        Items {
            steps,
            item_of,
            items,
            readers,
        }
    }

    /// The places of the steps of the items `from..to`, in the walk's order.
    fn places(&self, from: usize, to: usize) -> impl Iterator<Item = usize> + '_ {
        let of = &self.items[from..to];
        let (first, last) = (
            of.iter().map(|x| x.first).min(),
            of.iter().map(|x| x.last).max(),
        );
        let all = first
            .zip(last)
            .map_or(0..0, |(first, last)| first..last + 1);
        all.filter(move |at| (from..to).contains(&self.item_of[*at]))
    }

    /// The nodes of the items `from..=to` that one GPU makes: those that one GPU makes in the walk
    /// too, and the copies that a unit makes once, that of the last item only if `last_once`.
    fn made_once(&self, from: usize, to: usize, last_once: bool) -> BTreeSet<NodeIxWire> {
        let mut once = BTreeSet::new();
        for i in (from..=to).rev() {
            let ItemSteps {
                item: Item::Compute(n),
                first,
                steps,
                ..
            } = self.items[i]
            else {
                continue;
            };
            let first = &self.steps[first];
            let mut readers = self
                .readers
                .range((n.0, 0)..=(n.0, u64::MAX))
                .map(|(_, r)| NodeIxWire(*r))
                .peekable();
            let within = readers.peek().is_some() && readers.all(|r| once.contains(&r));
            if (steps == 1 && first.done_by() != DoneBy::AllRanks)
                || (is_copy(first) && (i == to && last_once || within))
            {
                once.insert(n);
            }
        }
        once
    }

    /// The steps of the items `from..=to`, as one unit over all GPUs computes them, the last item
    /// once or on each GPU.
    fn stretch(&self, from: usize, to: usize, last_once: bool) -> Vec<WalkStep> {
        let once = self.made_once(from, to, last_once);
        let made = |s: &WalkStep| match s.item {
            Item::Compute(n) if is_copy(s) && once.contains(&n) => {
                (s.rank == 0).then(|| WalkStep {
                    part: PartNeedWire::Whole,
                    ..s.clone()
                })
            }
            _ => Some(s.clone()),
        };
        self.places(from, to + 1)
            .filter_map(|at| made(&self.steps[at]))
            .collect()
    }
}

/// `steps`, a walk over several GPUs, with each stretch that a unit over all GPUs computes as one
/// run. Before a run stand, for every GPU, the steps that come before it in the graph, and after it
/// the rest. Of two stretches with the same start the longer one is taken. `begins` says whether a
/// step can be the first of an entry's list, `covered` whether an entry covers a whole list, and
/// `most` the number of steps of the longest list.
pub(super) fn gathered(
    graph: &ModelGraph,
    steps: Vec<WalkStep>,
    most: usize,
    begins: impl Fn(&WalkStep) -> bool,
    covered: impl Fn(&[WalkStep]) -> bool,
) -> Walked {
    let walk = Items::of(graph, &steps);
    let mut found: Vec<(usize, usize, Vec<WalkStep>)> = vec![];
    let mut from = 0;
    while from < walk.items.len() {
        // Each item gives at least one step.
        let last = walk.items.len().min(from.saturating_add(most));
        let run = if begins(&steps[walk.items[from].first]) {
            let both =
                |to| [true, false].map(|last_once| (from, to, walk.stretch(from, to, last_once)));
            (from..last)
                .rev()
                .flat_map(both)
                .find(|(_, _, run)| covered(run))
        } else {
            None
        };
        from = run.as_ref().map_or(from, |(_, to, _)| *to) + 1;
        found.extend(run);
    }
    if found.is_empty() {
        return Walked {
            steps,
            runs: BTreeMap::new(),
        };
    }
    let mut out = Walked {
        steps: vec![],
        runs: BTreeMap::new(),
    };
    let mut done = 0;
    let rest = |from: usize, to: usize, out: &mut Vec<WalkStep>| {
        out.extend(walk.places(from, to).map(|at| steps[at].clone()));
    };
    for (from, to, run) in found {
        rest(done, from, &mut out.steps);
        done = to + 1;
        out.runs.insert(out.steps.len(), run.len());
        out.steps.extend(run);
    }
    rest(done, walk.items.len(), &mut out.steps);
    out
}

/// The steps of one unit that takes the lists of `choices` from each of `cards` cards, the first
/// card's first.
pub(super) fn taken_from_each(
    graph: &ModelGraph,
    choices: &[NodeIxWire],
    cards: u64,
) -> Vec<WalkStep> {
    let of = |rank: u64, n: NodeIxWire| {
        let node = &graph.nodes[n.0 as usize];
        WalkStep {
            by_rows: false,
            item: Item::Gather(n),
            rank,
            joint: true,
            part: PartNeedWire::Whole,
            op: node.op as u64,
            node: Src::Node(n, 0),
            len: node.len,
            inputs: vec![Src::Node(n, 0)],
        }
    };
    (0..cards)
        .flat_map(|rank| choices.iter().map(move |n| of(rank, *n)))
        .collect()
}

/// The GPU of each name in a unit's binding. The name of a copy is local to its GPU, so the GPU
/// tells the copies of one node apart.
pub(super) struct Cards {
    /// The GPU of each node of the body.
    pub body: Vec<u64>,
    /// The GPU of each input.
    pub inputs: Vec<u64>,
    /// The GPU of each output.
    pub outputs: Vec<u64>,
}

impl Cards {
    /// For a unit that GPU `rank` runs.
    pub fn alone(built: &BuiltWire, rank: RankIx) -> Cards {
        let b = &built.binding;
        let [body, inputs, outputs] =
            [b.body_nodes.len(), b.inputs.len(), b.outputs.len()].map(|n| vec![rank.0; n]);
        Cards {
            body,
            inputs,
            outputs,
        }
    }

    /// For a unit over all GPUs that covers `run`. A port or an output is on the GPU of its buffer.
    /// A node of the body that is the `k`-th of its name is on the GPU of the `k`-th step that
    /// makes it. The error is a node that the contract makes more often than the run has steps for
    /// it.
    pub fn of(built: &BuiltWire, run: &[WalkStep]) -> Result<Cards, NodeIxWire> {
        let of_view = |v: &ViewWire| {
            let first = visit::view_cells(v).first().copied();
            built
                .buffers
                .iter()
                .find(|r| Some(r.buffer) == first)
                .and_then(|r| r.rank)
                .unwrap_or(0)
        };
        let nodes = &built.binding.body_nodes;
        let mut body = vec![];
        for (i, n) in nodes.iter().enumerate() {
            let before = nodes[..i]
                .iter()
                .filter(|m| (m.base, m.sub) == (n.base, n.sub))
                .count();
            let mut makes = run.iter().filter(|s| s.item == Item::Compute(n.base));
            // Any other node has the same name on every GPU.
            let copies = run
                .iter()
                .any(|s| s.item == Item::Compute(n.base) && is_copy(s));
            body.push(if copies {
                makes.nth(before).ok_or(n.base)?.rank
            } else {
                0
            });
        }
        Ok(Cards {
            body,
            inputs: built
                .contract
                .inputs
                .iter()
                .map(|p| of_view(&p.view))
                .collect(),
            outputs: built
                .contract
                .outputs
                .iter()
                .map(|o| of_view(&o.view))
                .collect(),
        })
    }
}

#[cfg(test)]
pub(super) mod tests;
