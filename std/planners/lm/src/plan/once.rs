//! The unit of a contract that runs once in a step ([`BuiltWire::run_first`]). It stands before the
//! first unit that asks for it, and a later unit that asks for the same contract at the same places
//! relies on it too. The sources of its facts are found together with those of every other unit.
use super::copies::empty_binding;
use super::visit::view_cells;
use coral_plan_schema::data::{AssertWire, BindingWire, ContractWire, ViewWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::BuiltWire;
use coral_plan_schema::place::{place, PlaceError, Placed};

fn cells<'a>(views: impl Iterator<Item = &'a ViewWire>) -> Vec<BufferIxWire> {
    views.flat_map(view_cells).collect()
}

/// The buffers that the launches of `contract` write.
pub(super) fn writes(contract: &ContractWire) -> Vec<BufferIxWire> {
    cells(contract.events.iter().flat_map(|e| &e.writes))
}

/// The units of this kind so far in the plan whose launches would do the same if they ran again:
/// nothing has since written to a buffer that they read and do not write themselves. A fact says
/// what was written, not from what, so a unit whose tables changed in between runs again even if
/// all its facts still hold.
#[derive(Default)]
pub(super) struct Ran(Vec<RanOnce>);

/// One of them.
struct RanOnce {
    contract: ContractWire,
    /// The buffers that it reads and does not write.
    from_others: Vec<BufferIxWire>,
}

impl Ran {
    /// Adds a contract that ran, at its places.
    pub(super) fn add(&mut self, contract: ContractWire) {
        if self.has(&contract) {
            return;
        }
        let own = writes(&contract);
        let mut from_others = cells(contract.events.iter().flat_map(|e| &e.reads));
        from_others.retain(|b| !own.contains(b));
        self.0.push(RanOnce {
            contract,
            from_others,
        });
    }

    /// Whether `contract` ran at its places and would do the same again.
    fn has(&self, contract: &ContractWire) -> bool {
        self.0.iter().any(|ran| ran.contract == *contract)
    }

    /// Records that a later launch wrote `buffers`.
    pub(super) fn drop_overwritten(&mut self, buffers: &[BufferIxWire]) {
        self.0
            .retain(|ran| !ran.from_others.iter().any(|b| buffers.contains(b)));
    }
}

/// The contract `before`, which came with `built`, at `places` and with its binding. `None` if
/// there is none, or if it need not run again: the same contract has run (`ran`), with the same
/// arguments and tables, and every fact that it leaves still holds (`stands`), since nothing
/// overwrote its words. Its items are the rows of the unit that it came with.
pub(super) fn placed(
    before: Option<ContractWire>,
    built: &BuiltWire,
    places: &[Placed],
    stands: impl Fn(&AssertWire) -> bool,
    ran: &Ran,
) -> Result<Option<(ContractWire, BindingWire)>, PlaceError> {
    let Some(contract) = before else {
        return Ok(None);
    };
    let BindingWire {
        item_group,
        item_index,
        ..
    } = built.binding.clone();
    let binding = BindingWire {
        item_group,
        item_index,
        ..empty_binding()
    };
    let alone = place(
        BuiltWire {
            origin: None,
            contract,
            run_first: None,
            binding,
            buffers: built.buffers.clone(),
        },
        places,
    )?;
    let mut leaves = alone.0.events.iter().flat_map(|e| &e.int_post).peekable();
    // A contract that leaves no fact is never taken for one that ran.
    let again = leaves.peek().is_none() || !ran.has(&alone.0) || !leaves.all(stands);
    Ok(again.then_some(alone))
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::{AffineWire, CellWire, EventWire, LinearWire, WordKindWire, WordWire};

    fn number(constant: i64) -> LinearWire {
        LinearWire {
            constant,
            terms: vec![],
            stride_terms: vec![],
        }
    }

    /// The first word of `buffer` is not below 0.
    fn says(buffer: u64) -> AssertWire {
        let word = WordWire {
            buffer: BufferIxWire(buffer),
            index: number(0),
            kind: WordKindWire::I32,
        };
        let conclusion = AffineWire {
            linear: number(0),
            words: vec![(1, word)],
        };
        AssertWire::AllHold {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            conclusion,
        }
    }

    fn view(buffer: u64) -> ViewWire {
        let cell = CellWire {
            buffer: BufferIxWire(buffer),
            offset: AffineWire {
                linear: number(0),
                words: vec![],
            },
            width: 4,
        };
        ViewWire {
            rank: 0,
            bounds: vec![],
            guards: vec![],
            cells: vec![cell],
            write_units: vec![],
            codec: 0,
            lane: number(0),
        }
    }

    /// A call that reads the buffers `reads`, writes the buffers `leaves` and states a fact of each
    /// of these.
    fn call(reads: &[u64], leaves: &[u64]) -> ContractWire {
        let of = |all: &[u64]| all.iter().map(|b| view(*b)).collect();
        let event = EventWire {
            launches: vec![],
            preds: vec![],
            reads: of(reads),
            writes: of(leaves),
            int_pre: vec![],
            int_post: leaves.iter().map(|b| says(*b)).collect(),
        };
        let one = AffineWire {
            linear: number(1),
            words: vec![],
        };
        ContractWire {
            events: vec![event],
            items: one,
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        }
    }

    /// Whether a call that reads its table, buffer 2, and leaves the facts of `leaves` is put
    /// before a unit when the facts of `stand` hold and the calls in `ran` have run.
    fn put(leaves: &[u64], stand: &[u64], ran: &Ran) -> Result<bool, PlaceError> {
        let role = |b| coral_plan_schema::kernel::BufferRoleWire {
            buffer: BufferIxWire(b),
            role: format!("b{b}"),
            bytes: Some(4),
            scratch: false,
            rank: None,
            persistent: false,
        };
        let before = call(&[2], leaves);
        let built = BuiltWire {
            origin: None,
            contract: before.clone(),
            run_first: None,
            binding: empty_binding(),
            buffers: (0..3).map(role).collect(),
        };
        // The unit's buffers are 10, 11 and 12 in the frame, and the facts that hold are about
        // these.
        let places = [10, 11, 12].map(|b| Placed::whole(BufferIxWire(b)));
        let stand: Vec<AssertWire> = stand.iter().map(|b| says(*b)).collect();
        placed(Some(before), &built, &places, |f| stand.contains(f), ran)
            .map(|first| first.is_some())
    }

    /// **It runs again if one of its facts no longer holds**, as after a unit that wrote over one
    /// of its lists, or on another GPU, which has other buffers. Otherwise it does not.
    #[test]
    fn it_runs_where_its_facts_do_not_stand() -> Result<(), PlaceError> {
        let of = |contract| {
            let mut ran = Ran::default();
            ran.add(contract);
            ran
        };
        let ran = of(call(&[12], &[10, 11]));
        for (stand, runs) in [
            (vec![], true),
            (vec![10, 11], false),
            (vec![10], true),
            (vec![11], true),
            (vec![0, 1], true),
        ] {
            assert_eq!(put(&[0, 1], &stand, &ran)?, runs, "{stand:?} stand");
        }
        assert!(
            put(&[], &[10, 11], &of(call(&[12], &[])))?,
            "one that says nothing"
        );
        Ok(())
    }

    /// **It runs again if the facts hold but another call left them**, or if it left them itself
    /// from a table that was written since. Control: a write to a buffer that it writes itself, or
    /// to one that it does not read, does not make it run again. For its own buffers the facts say
    /// whether such a write matters.
    #[test]
    fn it_runs_where_its_facts_were_made_from_something_else() -> Result<(), PlaceError> {
        let own = || call(&[12], &[10, 11]);
        for (one, written, runs) in [
            (own(), 13, false),
            (own(), 10, false),
            (own(), 12, true),
            (call(&[13], &[10, 11]), 14, true),
        ] {
            let mut ran = Ran::default();
            ran.add(one);
            ran.drop_overwritten(&[BufferIxWire(written)]);
            assert_eq!(put(&[0, 1], &[10, 11], &ran)?, runs, "a write of {written}");
        }
        Ok(())
    }
}
