//! The place where a plan invocation leaves the auxiliary input that it computes ([`Made`]). The
//! store on the GPU has room for several values, one after the other, and a frame parameter says
//! which place this value takes.
//!
//! A plan makes one value per execution: [`BlockOrigin::place`] refuses a class with several rows
//! or steps, since one parameter names one unit.
use super::feed::own_copy;
use super::WalkStep;
use coral_plan_schema::data::{AssertWire, LinearWire, NodeIdWire, TargetWire, VarWire, ViewWire};
use coral_plan_schema::graph::ModelGraph;
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::BatchBucketWire;
use std::collections::BTreeSet;

/// The values that `steps` compute for others: their nodes that none of them reads.
pub(super) fn results(graph: &ModelGraph, steps: &[WalkStep]) -> BTreeSet<u64> {
    let own: BTreeSet<u64> = steps.iter().map(|s| s.item.node().0).collect();
    let read = own
        .iter()
        .flat_map(|n| &graph.nodes[*n as usize].inputs)
        .map(|(s, _)| s.0)
        .collect();
    own.difference(&read).copied().collect()
}

/// Where the values that one plan makes are stored, at the same place on every GPU.
pub(super) struct Made<'a> {
    /// The parameter that names the unit.
    unit: ParamIxWire,
    /// The nodes that are such values. `None` if the plan makes none.
    of: Option<&'a BTreeSet<u64>>,
    /// How many units the store has, for each buffer placed so far.
    units: Vec<u64>,
}

impl<'a> Made<'a> {
    pub(super) fn new(unit: ParamIxWire, of: Option<&'a BTreeSet<u64>>) -> Self {
        Made {
            unit,
            of,
            units: vec![],
        }
    }

    /// The terms that the place of a buffer has beside its first byte, for a contract that holds
    /// `held` there (each node, and whether the contract stores it). If that is a value that this
    /// plan makes, the term is its unit; otherwise there is none. `bytes` are the contract's size
    /// of the buffer, which is one unit, and the size of the frame's buffer, which is as long as
    /// its longest reader needs.
    pub(super) fn place(
        &mut self,
        held: &[(NodeIdWire, bool)],
        bytes: (Option<u64>, Option<u64>),
        bucket: BatchBucketWire,
    ) -> Result<Vec<(i64, VarWire)>, &'static str> {
        let Some(of) = self.of else { return Ok(vec![]) };
        if !held
            .iter()
            .any(|(n, stored)| *stored && of.contains(&n.base.0))
        {
            return Ok(vec![]);
        }
        if (bucket.requests, bucket.tokens) != (1, 1) {
            return Err("its class has several rows or steps, and one parameter names one unit");
        }
        if held.len() != 1 {
            return Err("the buffer that holds the value holds another one too");
        }
        let (Some(unit @ 1..), Some(all)) = bytes else {
            return Err("its buffer has no length");
        };
        if all % unit != 0 {
            return Err("the buffer of its store is not a row of units of its length");
        }
        self.units.push(all / unit);
        let unit = i64::try_from(unit).map_err(|_| "a unit is too long")?;
        Ok(vec![(unit, VarWire::Param(self.unit))])
    }

    /// The range of the parameter. `None` for a plan that makes no value.
    pub(super) fn range(&self) -> Result<Option<(i64, i64)>, &'static str> {
        if self.of.is_none() {
            return Ok(None);
        }
        match self.units[..] {
            [first, ref rest @ ..] if rest.iter().all(|n| *n == first) => {
                Ok(Some((0, first as i64 - 1)))
            }
            [] => Err("no unit of the plan stores it"),
            _ => Err("the cards have stores of different lengths"),
        }
    }
}

/// The fact that a plan invocation leaves about the value that `view` and `t` store: the whole
/// value of its one step, on rank `rank`. The unit stays the last term of its place.
pub(super) fn left(view: &ViewWire, t: &TargetWire, rank: u64) -> Result<AssertWire, &'static str> {
    let step = |v: &VarWire| *v == VarWire::Dim(0);
    let mut view = ViewWire {
        write_units: vec![],
        ..view.clone()
    };
    let first = view.bounds.first_mut().ok_or("the output has no row")?;
    *first = LinearWire {
        constant: 1,
        terms: vec![],
        stride_terms: vec![],
    };
    for c in &mut view.cells {
        c.offset.linear.terms.retain(|(_, v)| !step(v));
    }
    if t.element.linear.terms.iter().any(|(_, v)| step(v)) {
        return Err("the name of its elements says the step");
    }
    let target = TargetWire {
        node: own_copy(&t.node, rank),
        ..t.clone()
    };
    Ok(AssertWire::Stores { view, target })
}

#[cfg(test)]
#[allow(clippy::expect_used, reason = "tests")]
mod tests {
    use super::super::Src;
    use super::*;
    use crate::walk::Item;
    use coral_plan_schema::graph::{Kind, Reach};
    use coral_plan_schema::ids::NodeIxWire;
    use coral_plan_schema::kernel::PartNeedWire;

    const ONE: BatchBucketWire = BatchBucketWire {
        requests: 1,
        tokens: 1,
    };

    fn node(base: u64) -> NodeIdWire {
        NodeIdWire {
            base: NodeIxWire(base),
            sub: 0,
        }
    }

    /// The place has the unit as one more term in every GPU's buffer, and the parameter's range is
    /// the number of units in the buffer.
    #[test]
    fn a_value_goes_to_the_unit_that_a_number_says() {
        let of = BTreeSet::from([7]);
        let mut made = Made::new(ParamIxWire(6), Some(&of));
        for _ in 0..2 {
            let terms = made.place(&[(node(7), true)], (Some(100), Some(1600)), ONE);
            assert_eq!(terms, Ok(vec![(100, VarWire::Param(ParamIxWire(6)))]));
        }
        assert_eq!(made.range(), Ok(Some((0, 15))));
        // A value that the plan only reads, and another node, get no such term.
        assert_eq!(
            made.place(&[(node(7), false)], (Some(100), Some(1600)), ONE),
            Ok(vec![])
        );
        assert_eq!(
            made.place(&[(node(8), true)], (Some(100), Some(1600)), ONE),
            Ok(vec![])
        );
        // A plan that makes no value has no such parameter.
        let mut none = Made::new(ParamIxWire(6), None);
        assert_eq!(
            none.place(&[(node(7), true)], (Some(100), Some(1600)), ONE),
            Ok(vec![])
        );
        assert_eq!(none.range(), Ok(None));
    }

    /// A stage makes the last of its nodes. It makes no difference whether a step of the model
    /// reads that node or nobody does.
    #[test]
    fn a_stage_makes_what_none_of_its_steps_reads() -> Result<(), String> {
        let mut g = ModelGraph::default();
        let leaf = g.op_index("test/leaf", &[1], Kind::ClientInput)?;
        let op = g.op_index("test/op", &[1], Kind::Continuous)?;
        let value = g.node(leaf, &[], 1)?;
        let first = g.node(op, &[(value, Reach::Now)], 1)?;
        let made = g.node(op, &[(first, Reach::Now)], 1)?;
        let reader = g.node(op, &[(value, Reach::Now)], 1)?;
        let step = |n: NodeIxWire| WalkStep {
            by_rows: false,
            item: Item::Compute(n),
            rank: 0,
            joint: false,
            part: PartNeedWire::Whole,
            op: 1,
            node: Src::Node(n, 0),
            len: 1,
            inputs: vec![],
        };
        let steps = [step(first), step(made)];
        assert_eq!(results(&g, &steps), BTreeSet::from([made.0]));
        g.read_aux_input(reader, made, 3)?;
        assert_eq!(results(&g, &steps), BTreeSet::from([made.0]));
        Ok(())
    }

    #[test]
    fn a_value_without_a_place_of_its_own_is_refused() {
        let of = BTreeSet::from([7]);
        let refused = |held: &[(NodeIdWire, bool)], bytes, rows| {
            Made::new(ParamIxWire(6), Some(&of))
                .place(held, bytes, rows)
                .expect_err("it is refused")
        };
        let (value, whole) = ([(node(7), true)], (Some(100), Some(1600)));
        for (rows, steps) in [(2, 2), (1, 2), (2, 1)] {
            assert!(refused(
                &value,
                whole,
                BatchBucketWire {
                    requests: rows,
                    tokens: steps
                }
            )
            .contains("several rows or steps"));
        }
        assert!(refused(&[(node(7), true), (node(8), true)], whole, ONE).contains("another one"));
        assert!(refused(&value, (Some(100), Some(1650)), ONE).contains("a row of units"));
        assert!(refused(&value, (None, Some(1600)), ONE).contains("no length"));
        // No GPU stores the value, or one GPU has room for more values than the other.
        let mut made = Made::new(ParamIxWire(6), Some(&of));
        assert!(made.range().is_err());
        assert!(made.place(&value, (Some(100), Some(200)), ONE).is_ok());
        assert!(made.place(&value, whole, ONE).is_ok());
        assert!(made.range().is_err());
    }
}
