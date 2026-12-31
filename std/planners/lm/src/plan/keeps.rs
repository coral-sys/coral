//! **Lets one kernel compute a value and store it in the same launch.** The walk stores a value
//! right before its first reader ([`crate::walk`]), so that a kernel which stores several values
//! finds them side by side. Other steps may stand between a value and its store. If the catalog has
//! a kernel that does both, the store moves up to the value, for that kernel alone. That is safe
//! because nothing between the two places reads the stored value: the old place is right before the
//! first node that does. Without such a kernel the walk stays as it is.
use super::asks::split_after_copy;
use super::projection::steps_of;
use super::{one_kernel, ReadSub, Src, Walk, WalkStep, Walked};
use coral_plan_schema::declared::OpModeWire;
use crate::walk::Item;
use coral_plan_schema::kernel::{CoversWire, PartNeedWire};
use coral_plan_schema::select::SelectError;
use std::collections::BTreeSet;

/// How many steps an entry computes before its stores, if all it does is compute some steps and
/// then store.
fn computes_then_keeps(c: &CoversWire) -> Option<usize> {
    let made = c
        .ops
        .iter()
        .take_while(|o| o.mode == OpModeWire::Compute)
        .count();
    let kept = &c.ops[made..];
    (made > 0 && !kept.is_empty() && kept.iter().all(|o| matches!(o.mode, OpModeWire::Store(_))))
        .then_some(made)
}

/// Steps to compute with their stores right after them, as one kernel may take them.
struct AtOnce {
    /// How many steps it takes in all.
    covers: usize,
    /// How many of them it computes.
    made: usize,
    /// The places of the stores that it takes.
    kept: Vec<usize>,
    /// The ids of the entries that take these steps.
    entries: Vec<String>,
}

/// Whether `s` stores what one of the steps `run` computes, and the same part of it, since one GPU
/// may compute two parts of a node, one after the other. A copy that a GPU stores is the one that
/// it computed.
fn keeps_one_of(run: &[WalkStep], s: &WalkStep) -> bool {
    let made = |n: Src| {
        if let Src::Copy(n, _) = n {
            Src::Node(n, 0)
        } else {
            n
        }
    };
    run.iter().any(|x| {
        s.item == Item::Store(x.item.node()) && s.part == x.part && made(s.node) == made(x.node)
    })
}

impl Walk<'_> {
    /// Moves the stores of what one kernel computes from `at` on up behind those steps, if some
    /// entry then takes more steps than any entry covers in the walk as it stands. Refused: two
    /// entries that would take equally many steps in this way.
    pub(super) fn keep_at_once(
        &self,
        walked: &mut Walked,
        at: usize,
        class: usize,
    ) -> Result<(), SelectError> {
        let counts: BTreeSet<usize> = self
            .catalog
            .entries
            .iter()
            .filter_map(|e| computes_then_keeps(&e.covers))
            .collect();
        if counts.is_empty() || walked.runs.contains_key(&at) {
            return Ok(());
        }
        let (window, part) = self.next(walked, at, class);
        let as_they_stand = self.taking(window, part, class).0;
        // A GPU's kernel may mix copies with the GPU's own part, as one that stores a whole row and
        // rotates the queries of its own heads. The step at `at` alone does not show this until the
        // store stands behind it, so both parts are tried.
        let steps = &walked.steps[..walked.end(at)];
        let most = |part: PartNeedWire| {
            let mut best: Option<AtOnce> = None;
            for made in &counts {
                let Some(found) = self.at_once(walked, (at, *made), part, class) else {
                    continue;
                };
                match &mut best {
                    Some(b) if b.covers > found.covers => {}
                    Some(b) if b.covers == found.covers => b.entries.extend(found.entries),
                    _ => best = Some(found),
                }
            }
            best
        };
        let (own, half) = (
            most(steps[at].part),
            split_after_copy(self.graph, steps, at).and_then(most),
        );
        let taken = |b: &Option<AtOnce>| b.as_ref().map_or(0, |b| b.covers);
        let best = if taken(&half) > taken(&own) {
            half
        } else {
            own
        };
        let Some(mut best) = best.filter(|b| b.covers > as_they_stand) else {
            return Ok(());
        };
        if best.entries.len() > 1 {
            best.entries.sort();
            return Err(SelectError::Ambiguous {
                ops: best.covers,
                entries: best.entries,
            });
        }
        for (to, from) in (at + best.made..).zip(best.kept) {
            walked.move_earlier(from, to);
        }
        Ok(())
    }

    /// The most steps of `window` that an entry covers, from the first on, and the entries that
    /// cover that many.
    fn taking(
        &self,
        window: &[WalkStep],
        part: PartNeedWire,
        class: usize,
    ) -> (usize, Vec<String>) {
        let need = self.need(window, part, class, &ReadSub::new());
        let fits: Vec<_> = self
            .catalog
            .entries
            .iter()
            .filter(|e| e.covers.matches(&need))
            .collect();
        let most = fits.iter().map(|e| e.covers.ops.len()).max().unwrap_or(0);
        (
            most,
            fits.iter()
                .filter(|e| e.covers.ops.len() == most)
                .map(|e| e.id.clone())
                .collect(),
        )
    }

    /// The `made` steps from `at` on, if one kernel for `part` may compute them all, followed by
    /// their stores on the same GPU, with how much of that list an entry takes. `None` if no entry
    /// takes any store.
    fn at_once(
        &self,
        walked: &Walked,
        (at, made): (usize, usize),
        part: PartNeedWire,
        class: usize,
    ) -> Option<AtOnce> {
        let steps = &walked.steps[..walked.end(at)];
        let run = steps.get(at..at.checked_add(made)?)?;
        let first = &run[0];
        let one = |s: &WalkStep| {
            matches!(s.item, Item::Compute(_))
                && s.done_by() == first.done_by()
                && self.pass(s.item.node()) == self.pass(first.item.node())
                && one_kernel(&part, &s.part)
        };
        if !run.iter().all(one) {
            return None;
        }
        let behind = steps_of(&steps[at + made..], first.done_by());
        let mut kept: Vec<usize> = behind
            .filter(|(_, s)| keeps_one_of(run, s))
            .map(|(i, _)| at + made + i)
            .collect();
        let list: Vec<WalkStep> = run
            .iter()
            .chain(kept.iter().map(|i| &steps[*i]))
            .cloned()
            .collect();
        let (covers, entries) = self.taking(&list, part, class);
        kept.truncate(covers.checked_sub(made).filter(|n| *n > 0)?);
        Some(AtOnce {
            covers,
            made,
            kept,
            entries,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::AxisWire;
    use coral_plan_schema::graph::{Kind, ModelGraph};
    use coral_plan_schema::ids::NodeIxWire;

    /// A copy may be computed by the kernel of the split part that follows it on its GPU, or by the
    /// kernel of a choice that its GPU makes alone, whatever copies stand between. It may not be
    /// computed by a kernel that comes after a join, by another GPU's, or by that of any other step
    /// that one GPU does whole.
    #[test]
    fn a_copy_may_be_of_the_part_behind_it_on_its_card() {
        let mut g = ModelGraph::default();
        let [sum, choice] = [Kind::Continuous, Kind::Discrete].map(|kind| {
            let op_ix = g
                .op_index(
                    if kind == Kind::Discrete {
                        "t/choice"
                    } else {
                        "t/sum"
                    },
                    &[],
                    kind,
                )
                .expect("row");
            g.node(op_ix, &[], 8).expect("node")
        });
        let split = |index| PartNeedWire::Split {
            axis: AxisWire::Output,
            index,
            count: 4,
        };
        let step = |rank, joint, part| WalkStep {
            by_rows: false,
            item: Item::Compute(sum),
            rank,
            joint,
            part,
            op: 0,
            node: Src::Node(sum, 0),
            len: 8,
            inputs: vec![],
        };
        let copy = |rank| step(rank, false, PartNeedWire::Copy { rank, count: 4 });
        let part = |rank| step(rank, false, split(rank));
        assert_eq!(
            split_after_copy(&g, &[copy(2), copy(2), part(2), copy(2)], 0),
            Some(split(2))
        );
        assert_eq!(
            split_after_copy(&g, &[part(2), copy(2)], 0),
            None,
            "no copy"
        );
        assert_eq!(
            split_after_copy(&g, &[copy(2), part(3)], 0),
            None,
            "another card's"
        );
        assert_eq!(
            split_after_copy(
                &g,
                &[copy(2), step(0, true, PartNeedWire::Whole), part(2)],
                0
            ),
            None,
            "behind a join"
        );
        let whole = step(2, false, PartNeedWire::Whole);
        let chosen = WalkStep {
            item: Item::Compute(choice),
            ..whole.clone()
        };
        assert_eq!(
            split_after_copy(&g, &[copy(2), copy(2), chosen], 0),
            Some(PartNeedWire::Whole),
            "a choice of its own"
        );
        assert_eq!(
            split_after_copy(&g, &[copy(2), whole], 0),
            None,
            "another step of one card"
        );
    }

    /// One GPU computes a node in two parts: the store of the second part is not that of the first,
    /// though node, GPU and kernel are the same. A GPU's whole copy is stored as the copy that it
    /// is.
    #[test]
    fn a_keeping_is_of_the_part_that_was_made() {
        let (n, other) = (NodeIxWire(4), NodeIxWire(5));
        let step = |item, node| WalkStep {
            by_rows: false,
            item,
            rank: 0,
            joint: false,
            part: PartNeedWire::Whole,
            op: 0,
            node,
            len: 8,
            inputs: vec![],
        };
        let made = |sub| step(Item::Compute(n), Src::Node(n, sub));
        let kept = |sub| step(Item::Store(n), Src::Node(n, sub));
        assert!(keeps_one_of(&[made(1)], &kept(1)) && keeps_one_of(&[made(1), made(2)], &kept(2)));
        assert!(
            !keeps_one_of(&[made(1)], &kept(2)),
            "the keeping of the other part"
        );
        assert!(!keeps_one_of(
            &[made(1)],
            &step(Item::Store(other), Src::Node(other, 1))
        ));
        assert!(keeps_one_of(
            &[made(0)],
            &step(Item::Store(n), Src::Copy(n, 0))
        ));
    }
}
