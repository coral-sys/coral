//! **What the planner asks a kernel for**: the need of one step ([`need_op`]), which steps one
//! kernel may compute together ([`one_kernel`]), and, for a refusal, the entry that came closest
//! ([`closest`]).
use super::projection::stretch;
use super::{Src, WalkStep};
use coral_plan_schema::declared::OpModeWire;
use crate::walk::Item;
use coral_plan_schema::data::NodeIdWire;
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::kernel::{
    KernelCatalogWire, KernelEntryWire, NeedOpWire, NeedWire, PartNeedWire, StepsWire,
};
use coral_plan_schema::select::ClosestEntry;
use std::collections::BTreeMap;

/// The most steps that an entry of `catalog` asks about: those that it covers and the one that has
/// to follow them, if any. 0 for a catalog without entries.
pub(super) fn max_body_nodes(catalog: &KernelCatalogWire) -> usize {
    catalog
        .entries
        .iter()
        .map(|e| e.covers.ops.len() + usize::from(e.covers.followed_by.is_some()))
        .max()
        .unwrap_or(0)
}

/// The entry of `catalog` that takes the most steps of `need`, from the first on, though not all
/// that it covers. Of two that take equally many, the later one. If none takes the first step: of
/// the entries that begin with its operator, the one that differs in the fewest things, and the
/// first of these. `None`: no entry begins with that operator.
pub(super) fn closest(catalog: &KernelCatalogWire, need: &NeedWire<'_>) -> Option<ClosestEntry> {
    let best = catalog
        .entries
        .iter()
        .map(|e| (e.covers.takes(need), e))
        .max_by_key(|(n, _)| *n)
        .filter(|(n, _)| *n > 0);
    let operator = &need.op_spec(need.ops.first()?)?.id;
    let begins = |e: &&KernelEntryWire| e.covers.ops.first().is_some_and(|op| op.op == *operator);
    let nearest = || {
        let same = catalog.entries.iter().filter(begins).map(|e| (0, e));
        same.min_by_key(|(_, e)| e.covers.mismatches(need, 0).len())
    };
    let (takes, e) = best.or_else(nearest)?;
    let differs = e.covers.mismatches(need, takes);
    Some(ClosestEntry {
        entry: e.id.clone(),
        matched_ops: takes,
        total_ops: e.covers.ops.len(),
        differs,
    })
}

/// The `sub` that later readers name, by rank and base node: the copy that a unit stored.
pub(super) type ReadSub = BTreeMap<(u64, u64), u64>;

/// Whether one kernel for `part` may compute a step of part `next`. Both are of one kind (whole,
/// the same part of a split along one axis, or copies), or `next` is a copy on the rank whose split
/// part `part` is. A rotation of one rank's heads that looks up its own angles is an example.
pub(super) fn one_kernel(part: &PartNeedWire, next: &PartNeedWire) -> bool {
    match (part, next) {
        (PartNeedWire::Split { index, count, .. }, PartNeedWire::Copy { rank, count: ranks }) => {
            index == rank && count == ranks
        }
        _ => part == next,
    }
}

/// The part of a kernel that may take the step at `at` as a copy for itself. If that step is a
/// copy, this is the part of the first step after it on its GPU that is not a copy and comes before
/// any join, provided that this step is one GPU's part of a split or a choice that this GPU makes
/// alone.
pub(super) fn split_after_copy(
    graph: &ModelGraph,
    steps: &[WalkStep],
    at: usize,
) -> Option<PartNeedWire> {
    let first = &steps[at];
    if !matches!(first.part, PartNeedWire::Copy { .. }) {
        return None;
    }
    let after = stretch(steps, at).find(|s| !matches!(s.part, PartNeedWire::Copy { .. }))?;
    let chooses =
        after.part == PartNeedWire::Whole && graph.kind(after.item.node()) == Kind::Discrete;
    Some(after.part).filter(|part| chooses || matches!(part, PartNeedWire::Split { .. }))
}

/// The need of one step: its node and the `sub` of each source. A stored copy is named by the one
/// that the step's rank keeps. In a class where every row emits (`every_row_emits`), the emitting
/// nodes are asked for at every step and named by their row like any other node: the picks are the
/// rows, and no table names them.
pub(super) fn need_op(
    graph: &ModelGraph,
    s: &WalkStep,
    read_sub: &ReadSub,
    every_row_emits: bool,
) -> NeedOpWire {
    let n = s.item.node();
    let id = |x: &Src| match *x {
        Src::Node(b, sub) => NodeIdWire { base: b, sub },
        Src::Copy(b, sub) => NodeIdWire {
            base: b,
            sub: read_sub.get(&(s.rank, b.0)).copied().unwrap_or(sub),
        },
    };
    NeedOpWire {
        mode: match s.item {
            Item::Compute(_) => OpModeWire::Compute,
            // `check_regions` refuses a node that is read in both ways before any kernel is asked
            // for.
            Item::Store(n) => {
                OpModeWire::Store(graph.block_ends_read(n).ok().flatten().unwrap_or(1))
            }
            Item::Gather(_) => OpModeWire::Gather,
        },
        steps: if graph.emitting.contains(&n) && !every_row_emits {
            StepsWire::Emitting
        } else {
            StepsWire::All
        },
        node: id(&s.node),
        inputs: s.inputs.iter().map(id).collect(),
        op: s.op,
        len: s.len,
    }
}
