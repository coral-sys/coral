//! **A unit that spans all GPUs**: a stretch of the graph whose parts, copies and joins are
//! computed by one kernel contract on all GPUs of a plan, such as a layer's experts with a part on
//! each GPU. The walk over several GPUs ([`super::halves`]) lists the steps of one GPU and then
//! those of the next, so it never offers all steps of such a contract as one need. [`gathered`]
//! does.
//!
//! The steps of a stretch are in the order of the walk: between two joins those of the first GPU,
//! then those of the second, and so on. A node that is not split is a copy on each GPU in the walk.
//! In a stretch the first GPU that has it alone makes it if it is the last node of the stretch or
//! if that GPU alone makes each of its readers: the unit itself writes on all GPUs whatever is kept
//! of it. Readers that other GPUs make, each of them a part of a search or a node of its own, read
//! what their own GPU made. If no entry covers such a list, the last node may stay a copy on each
//! GPU, made from what that GPU has, as the weights of a choice are.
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
        if covers.is_empty() {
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
        let covered = |run: &[WalkStep], behind: Option<&WalkStep>| {
            let own = need(run);
            // An entry that wants a step to follow is asked with that step.
            let more: Vec<WalkStep> = run.iter().chain(behind).cloned().collect();
            let more = need(&more);
            covers
                .iter()
                .any(|c| c.matches(if c.followed_by.is_some() { &more } else { &own }))
        };
        // Ranks that share a device may each do what no other does. Then the steps do not tell the
        // graph's order, since those of a later rank stand behind all of the first one's.
        let of_first: BTreeSet<Item> = steps
            .iter()
            .filter(|s| s.joint || s.rank == 0)
            .map(|s| s.item)
            .collect();
        let order = if steps.iter().any(|s| !of_first.contains(&s.item)) {
            self.order
        } else {
            &[]
        };
        // An entry over all ranks takes a list of its own length alone (`CoversWire::matches`).
        let lengths: BTreeSet<usize> = covers.iter().map(|c| c.ops.len()).collect();
        let mut walked = gathered(self.graph, steps, order, &lengths, begins, covered);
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

/// A walk by its items, numbered in graph order: by their first steps where the first GPU walks
/// every item, else by the order that is given.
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
    fn of(graph: &ModelGraph, steps: &'a [WalkStep], order: &[Item]) -> Items<'a> {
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
        if !order.is_empty() {
            let place: BTreeMap<Item, usize> = order.iter().copied().zip(0..).collect();
            let mut by_place: Vec<usize> = (0..items.len()).collect();
            by_place.sort_by_key(|i| place.get(&items[*i].item).copied().unwrap_or(usize::MAX));
            let mut now = vec![0; items.len()];
            for (new, old) in by_place.iter().enumerate() {
                now[*old] = new;
            }
            item_of.iter_mut().for_each(|i| *i = now[*i]);
            let mut old: Vec<Option<ItemSteps>> = items.into_iter().map(Some).collect();
            items = by_place.iter().filter_map(|i| old[*i].take()).collect();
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

    /// The nodes of the items `from..=to` that one GPU makes alone, each with that GPU: those that
    /// one GPU makes in the walk too, and the copies that a unit makes once, on the first GPU that
    /// has one; that of the last item only if `last_once`. A node that another GPU makes alone, as
    /// its part of a search, reads that GPU's copies.
    fn made_once(&self, from: usize, to: usize, last_once: bool) -> BTreeMap<NodeIxWire, u64> {
        let mut once: BTreeMap<NodeIxWire, u64> = BTreeMap::new();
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
                .map(|(_, r)| once.get(&NodeIxWire(*r)))
                .peekable();
            let within =
                readers.peek().is_some() && readers.all(|made_by| made_by == Some(&first.rank));
            if (steps == 1 && first.done_by() != DoneBy::AllRanks)
                || (is_copy(first) && (i == to && last_once || within))
            {
                once.insert(n, first.rank);
            }
        }
        once
    }

    /// The step at `at` is a copy of a node of `once`, which the unit makes on one GPU alone.
    fn is_once(&self, at: usize, once: &BTreeMap<NodeIxWire, u64>) -> bool {
        let s = &self.steps[at];
        matches!(s.item, Item::Compute(n) if is_copy(s) && once.contains_key(&n))
    }

    /// The places of the steps of the items `from..=to` that one unit over all GPUs computes, which
    /// makes each node of `once` on the first GPU alone that has it.
    fn stretch<'s>(
        &'s self,
        from: usize,
        to: usize,
        once: &'s BTreeMap<NodeIxWire, u64>,
    ) -> impl Iterator<Item = usize> + 's {
        self.places(from, to + 1)
            .filter(|at| *at == self.items[self.item_of[*at]].first || !self.is_once(*at, once))
    }

    /// The step at `at` as that unit computes it.
    fn made(&self, at: usize, once: &BTreeMap<NodeIxWire, u64>) -> WalkStep {
        let s = self.steps[at].clone();
        if self.is_once(at, once) {
            WalkStep {
                part: PartNeedWire::Whole,
                ..s
            }
        } else {
            s
        }
    }
}

/// `steps`, a walk over several GPUs, with each stretch that a unit over all GPUs computes as one
/// run. Before a run stand, for every GPU, the steps that come before it in the graph, and after it
/// the rest. Of two stretches with the same start the longer one is taken. `begins` says whether a
/// step can be the first of an entry's list, `covered` whether an entry covers a whole list before
/// the step that follows it in the walk, and `lengths` how many steps the lists have: a stretch of
/// another length is not asked for, and not made. `order`: the items in graph order, if the first
/// GPU does not walk all of them, else empty.
pub(super) fn gathered(
    graph: &ModelGraph,
    steps: Vec<WalkStep>,
    order: &[Item],
    lengths: &BTreeSet<usize>,
    begins: impl Fn(&WalkStep) -> bool,
    covered: impl Fn(&[WalkStep], Option<&WalkStep>) -> bool,
) -> Walked {
    let walk = Items::of(graph, &steps, order);
    let most = lengths.last().copied().unwrap_or(0);
    let mut found: Vec<(usize, usize, Vec<WalkStep>)> = vec![];
    let mut from = 0;
    while from < walk.items.len() {
        // Not further than the longest list can reach: of a copy a unit may take one step, of any
        // other item it takes all.
        let mut room = most;
        let fits = |x: &&ItemSteps| {
            let least = if is_copy(&steps[x.first]) { 1 } else { x.steps };
            let left = room.checked_sub(least);
            room = left.unwrap_or(0);
            left.is_some()
        };
        let last = from + walk.items[from..].iter().take_while(fits).count();
        let run = if begins(&steps[walk.items[from].first]) {
            let both = |to| [(to, true), (to, false)];
            (from..last)
                .rev()
                .flat_map(both)
                .find_map(|(to, last_once)| {
                    let once = walk.made_once(from, to, last_once);
                    let fits = lengths.contains(&walk.stretch(from, to, &once).count());
                    let run: Vec<WalkStep> = fits
                        .then(|| walk.stretch(from, to, &once))?
                        .map(|at| walk.made(at, &once))
                        .collect();
                    covered(&run, walk.items.get(to + 1).map(|x| &steps[x.first]))
                        .then_some((from, to, run))
                })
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
