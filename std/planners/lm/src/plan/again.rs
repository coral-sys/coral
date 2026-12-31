//! Finds what a unit has to compute again: values that an earlier unit on the same GPU computed for
//! itself alone and did not store.
use super::projection::steps_of;
use super::{Src, Walk, WalkStep, Walked};
use crate::walk::Item;
use coral_plan_schema::data::BindingWire;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::PartNeedWire;
use std::collections::{BTreeMap, BTreeSet};

/// What the units so far computed and stored on each GPU, by rank and base node.
pub(super) struct Done {
    /// The nodes of which the GPU computed its own copies, each with the number of the latest copy.
    computed: BTreeMap<(u64, u64), u64>,
    /// The nodes that a unit stored.
    kept: BTreeSet<(u64, u64)>,
}

impl Done {
    /// The state before the first unit.
    pub(super) fn none() -> Self {
        Self {
            computed: BTreeMap::new(),
            kept: BTreeSet::new(),
        }
    }

    /// Whether node `n` was computed on GPU `rank` but stored in no buffer.
    fn lost(&self, rank: u64, n: u64) -> bool {
        self.computed.contains_key(&(rank, n)) && !self.kept.contains(&(rank, n))
    }

    /// Renumbers the copies that a unit on GPU `rank` makes of a node, so that they follow those of
    /// the units before it. `own` says of which nodes the unit makes copies. A value that it only
    /// gathers or stores keeps the number of the copy that it is.
    pub(super) fn number(&self, rank: u64, unit: &mut BindingWire, own: impl Fn(u64) -> bool) {
        let BindingWire {
            body_nodes,
            outputs,
            ..
        } = unit;
        for n in body_nodes
            .iter_mut()
            .chain(outputs.iter_mut().map(|o| &mut o.node))
        {
            if n.sub >= 1 && own(n.base.0) {
                n.sub += self.computed.get(&(rank, n.base.0)).copied().unwrap_or(0);
            }
        }
    }

    /// Adds what a unit on GPU `rank` did, once its copies are numbered. `copied` says of which
    /// nodes the GPUs have copies.
    pub(super) fn add(&mut self, rank: u64, unit: &BindingWire, copied: impl Fn(u64) -> bool) {
        for n in unit
            .body_nodes
            .iter()
            .filter(|n| n.sub >= 1 && copied(n.base.0))
        {
            let most = self.computed.entry((rank, n.base.0)).or_insert(0);
            *most = (*most).max(n.sub);
        }
        self.kept
            .extend(unit.outputs.iter().map(|o| (rank, o.node.base.0)));
    }
}

/// The nodes that step `s` reads whole, as its GPU has them. A step that gathers or stores a value
/// reads that value, not the inputs it was computed from.
fn read_whole(s: &WalkStep) -> Vec<u64> {
    if !matches!(s.item, Item::Compute(_)) {
        return vec![s.item.node().0];
    }
    let whole = |x: &Src| match *x {
        Src::Copy(n, _) | Src::Node(n, 0) => Some(n.0),
        Src::Node(..) => None,
    };
    s.inputs.iter().filter_map(whole).collect()
}

impl Walk<'_> {
    /// The steps that a unit starting at `at` has to compute again. These are values that one of
    /// its next steps reads and that an earlier unit on the same GPU computed for itself alone
    /// without storing them, together with whatever they were computed from, as far as that is not
    /// stored either. They come in the walk's order, each as a copy of this unit's own. This
    /// applies only where several GPUs share a plan: on one GPU nothing is a copy, and a plan that
    /// reads such a value is refused, since nothing wrote it.
    pub(super) fn again(&self, walked: &Walked, at: usize, done: &Done) -> Vec<WalkStep> {
        let first = &walked.steps[at];
        if !matches!(first.part, PartNeedWire::Copy { .. }) || walked.runs.contains_key(&at) {
            return vec![];
        }
        let window = self.window(&walked.steps[..walked.end(at)], at, first.part);
        let mut made: BTreeSet<u64> = BTreeSet::new();
        let mut asked: Vec<u64> = vec![];
        for s in window {
            asked.extend(read_whole(s).into_iter().filter(|n| !made.contains(n)));
            made.insert(s.item.node().0);
        }
        let mut found: BTreeMap<usize, WalkStep> = BTreeMap::new();
        while let Some(n) = asked.pop() {
            if !done.lost(first.rank, n) {
                continue;
            }
            let mut before = steps_of(&walked.steps[..at], first.done_by()).rev();
            let Some((i, s)) = before.find(|(_, s)| s.item == Item::Compute(NodeIxWire(n))) else {
                continue;
            };
            if found.insert(i, s.clone()).is_none() {
                asked.extend(read_whole(s));
            }
        }
        found.into_values().collect()
    }
}
