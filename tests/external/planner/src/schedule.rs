//! The choice: the order of the launches, their streams, what each waits for, and where each
//! computed value lies. It reads the graph and nothing else.
use coral_plan_schema::data::{GraphWire, OpKindWire};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

/// Which launch goes next, of those whose inputs are there.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Order {
    /// One that the last launch made ready: a branch is finished before the next one starts.
    DepthFirst,
    /// The one that has been ready the longest: the branches go on side by side.
    BreadthFirst,
}

/// How a graph is scheduled.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Strategy {
    /// The order of the launches.
    pub order: Order,
    /// The streams of the device. Launches on two streams may overlap in time.
    pub streams: usize,
}

/// One launch: the kernel of one node.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Launch {
    /// The node that it computes.
    pub node: u64,
    /// The stream that it goes to.
    pub stream: usize,
    /// The nodes of other streams whose launches it waits for.
    pub waits: Vec<u64>,
}

/// A schedule of one step.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Schedule {
    /// The launches in the order in which they are sent.
    pub launches: Vec<Launch>,
    /// The streams of the device.
    pub streams: usize,
    /// The slot of memory of each value, by its node. The step's output has a place of its own and
    /// no slot.
    pub place: BTreeMap<u64, usize>,
    /// The bytes of each slot.
    pub slots: Vec<u64>,
}

/// The nodes that a step computes, each with the computed nodes that it reads.
type Reads = BTreeMap<u64, Vec<u64>>;

fn reads(graph: &GraphWire) -> Result<Reads, String> {
    let computed = |n: u64| {
        let kind = graph
            .nodes
            .get(n as usize)
            .and_then(|node| graph.kinds.get(node.op as usize));
        matches!(kind, Some(OpKindWire::Continuous | OpKindWire::Discrete))
    };
    let mut all = Reads::new();
    for (n, node) in (0..).zip(&graph.nodes).filter(|(n, _)| computed(*n)) {
        let mut from = vec![];
        for input in &node.inputs {
            let source = input.source.base.0;
            if !computed(source) || from.contains(&source) {
                continue;
            }
            if (input.lo, input.hi) != (0, Some(1)) {
                return Err(format!("node {n} reads node {source} of an earlier step"));
            }
            from.push(source);
        }
        all.insert(n, from);
    }
    Ok(all)
}

/// The one node that a step gives out.
///
/// # Errors
/// The graph has another number of outputs than one.
pub fn output(graph: &GraphWire) -> Result<u64, String> {
    let all: Vec<u64> = graph
        .stages
        .iter()
        .flat_map(|s| s.outputs.iter().copied())
        .collect();
    match all[..] {
        [one] => Ok(one),
        _ => Err(format!("the graph has {} outputs and not one", all.len())),
    }
}

/// The nodes in an order in which each comes after what it reads.
fn ordered(reads: &Reads, order: Order) -> Result<Vec<u64>, String> {
    let (mut done, mut ready) = (vec![], VecDeque::new());
    while done.len() < reads.len() {
        let is_new = |n: &u64, from: &[u64]| {
            !done.contains(n)
                && !ready.contains(n)
                && from.iter().all(|source| done.contains(source))
        };
        let new: Vec<u64> = reads
            .iter()
            .filter(|(n, from)| is_new(n, from))
            .map(|(n, _)| *n)
            .collect();
        match order {
            Order::DepthFirst => new.into_iter().rev().for_each(|n| ready.push_front(n)),
            Order::BreadthFirst => ready.extend(new),
        }
        done.push(ready.pop_front().ok_or("the graph has a circle")?);
    }
    Ok(done)
}

/// **The schedule of `graph` by `strategy`.** A launch goes to the stream whose last launch made
/// one of its inputs, else to the one with the fewest. A value gets a slot that is free: every
/// launch that wrote or reads what lies there is ordered before the new writer, by its stream or by
/// waits.
///
/// # Errors
/// The graph has a form that this planner does not know, named in the text.
pub fn choose(graph: &GraphWire, strategy: Strategy) -> Result<Schedule, String> {
    let (reads, output, streams) = (reads(graph)?, output(graph)?, strategy.streams.max(1));
    let mut s = Schedule {
        launches: vec![],
        streams,
        place: BTreeMap::new(),
        slots: vec![],
    };
    // What was sent to each stream, what is ordered before each launch, and the value that lies in
    // each slot.
    let mut sent: Vec<Vec<u64>> = vec![vec![]; streams];
    let mut before: BTreeMap<u64, BTreeSet<u64>> = BTreeMap::new();
    let mut holds: Vec<u64> = vec![];
    for node in ordered(&reads, strategy.order)? {
        let from = &reads[&node];
        let goes_on =
            (0..streams).find(|q| sent[*q].last().is_some_and(|last| from.contains(last)));
        let stream = goes_on
            .or_else(|| (0..streams).min_by_key(|q| sent[*q].len()))
            .unwrap_or(0);
        let waits: Vec<u64> = from
            .iter()
            .copied()
            .filter(|source| !sent[stream].contains(source))
            .collect();
        let mut earlier = BTreeSet::new();
        for launch in waits.iter().chain(sent[stream].last()) {
            earlier.insert(*launch);
            earlier.extend(&before[launch]);
        }
        if node != output {
            let numbers = *graph
                .lens
                .get(node as usize)
                .ok_or("a node has no length")?;
            let need = 4 * numbers;
            let is_free = |q: &usize| {
                let value = holds[*q];
                earlier.contains(&value)
                    && reads
                        .iter()
                        .all(|(n, from)| !from.contains(&value) || earlier.contains(n))
            };
            let free: Vec<usize> = (0..holds.len()).filter(is_free).collect();
            // The smallest that is large enough, else the largest, which grows.
            let fits = free
                .iter()
                .copied()
                .filter(|q| s.slots[*q] >= need)
                .min_by_key(|q| s.slots[*q]);
            let slot = match fits.or_else(|| free.iter().copied().max_by_key(|q| s.slots[*q])) {
                Some(q) => {
                    s.slots[q] = s.slots[q].max(need);
                    holds[q] = node;
                    q
                }
                None => {
                    s.slots.push(need);
                    holds.push(node);
                    holds.len() - 1
                }
            };
            s.place.insert(node, slot);
        }
        before.insert(node, earlier);
        sent[stream].push(node);
        s.launches.push(Launch {
            node,
            stream,
            waits,
        });
    }
    Ok(s)
}
