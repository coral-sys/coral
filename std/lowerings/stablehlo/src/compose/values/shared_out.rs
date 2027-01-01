//! **Operators by rows that the chips share out.** What every chip makes of the same operands, each
//! can make for all rows, or for its own run of them, and a gather then gives all rows to all.
//! **Which of the two a text has hangs on the unit alone** ([`shares_rows_out`]): no program asks
//! for it.
//!
//! An operator behind another one that is shared out goes on with the rows that the chip has: the
//! gather between them stands in the text, and a compiler takes it out where nothing else reads it.
//! It begins at a sum over the chips, of which each chip is sent the parts of its own rows alone
//! ([`Program::sum_shared_out`]), and ends where a chip needs all rows ([`dealt`]).
//! An operator that only moves the bits of numbers is not shared out.
use super::super::groups::Groups;
use super::super::ranks::{Does, Ranks};
use super::super::unit::{Said, Unit};
use super::{Program, Source};
use crate::calls::PinnedCalls;
use crate::emit::shared_out::{self, Shared, SharedInput};
use crate::emit::{is_choice, OperatorInput};
use crate::ir::Val;
use crate::proofs::operators::known_operator;
use crate::why::EmitError;
use coral_plan_schema::data::{BodyNodeWire, CellWire, OperandWire};
use coral_plan_schema::program::ProgramPlaceWire;

/// The operators that a chip can make for its own rows alone.
const OF_A_ROW: [&str; 10] = [
    "coral/add",
    "coral/hyper-in",
    "coral/hyper-last",
    "coral/hyper-out",
    "coral/hyper-weights",
    "coral/matmul",
    "coral/rms-norm",
    "coral/routed-choice",
    "coral/routed-weights",
    "coral/slice",
];

const CHOICE: &str = "coral/routed-choice";

/// From so many rows on the gathers cost less than the work that they save.
const MANY: u64 = 1024;

/// Whether the chips of a step of so many rows share them out: **of many rows, in a model that
/// mixes the copies of a row** (`coral/hyper-*`). There every chip would make four rows for one in
/// front of each half of a layer and behind it. Of other models all chips have a norm and little
/// else in common, and a gather costs more.
fn shares_rows_out(unit: &Unit<'_>, rows: u64, calls: &PinnedCalls) -> bool {
    #[cfg(test)]
    if let Some(from) = calls.shared_from {
        return rows >= from;
    }
    let _ = calls;
    let mixes = |n: &BodyNodeWire| {
        let op = unit.operator(n.op);
        op.is_ok_and(|o| o.id.starts_with("coral/hyper-"))
    };
    rows >= MANY && unit.contract.body.iter().any(mixes)
}

/// The written node of the body that an operand is.
fn node_of(unit: &Unit<'_>, ranks: &Ranks, o: &OperandWire, at: usize) -> Option<usize> {
    let j = match o {
        OperandWire::Carry { body, .. } | OperandWire::Extended { body, .. } => *body as usize,
        _ => match unit.source(o, at) {
            Ok(Source::Body(j)) => j,
            _ => return None,
        },
    };
    ranks.same.get(j).copied()
}

/// What [`dealt`] finds of each node of the body.
pub(super) struct Dealt {
    /// The chips make it by rows that they share out.
    pub nodes: Vec<bool>,
    /// A node that the chips share out goes on from there, at once or behind others like it. So
    /// where each chip makes it for itself, for all rows, the check has to show that all chips have
    /// the same. That holds too of one that was to be shared out and is not
    /// ([`Program::shared_out`]).
    pub alike: Vec<bool>,
}

/// **Which nodes of the body the chips make by rows that they share out.** From the last node to
/// the first, for it hangs on who reads a node whether any chip needs all of its rows.
///
/// A value that is read whole is sent to all once, which costs as much as half a sum. So a product
/// is shared only where nobody reads it whole: its rows are soon made, sooner than sent. And all
/// chips round all rows for themselves (`coral/quant-mx`): of a row that no float holds nothing is
/// said, so the check takes no rounded row from another chip.
pub(super) fn dealt(
    unit: &Unit<'_>,
    (said, groups): (&Said, &Groups),
    (ranks, chips): (&Ranks, u64),
    calls: &PinnedCalls,
) -> Dealt {
    let body = &unit.contract.body;
    let mut dealt = vec![false; body.len()];
    let mut alike = vec![false; body.len()];
    if chips < 2 || !shares_rows_out(unit, said.rows, calls) || !said.rows.is_multiple_of(chips) {
        return Dealt {
            nodes: dealt,
            alike,
        };
    }
    let id = |k: usize| unit.operator(body[k].op).map_or("", |o| &o.id[..]);
    let mut readers: Vec<Vec<usize>> = vec![vec![]; body.len()];
    for (k, node) in body.iter().enumerate() {
        for of in node.args.iter().filter_map(|o| node_of(unit, ranks, o, k)) {
            readers[of].push(ranks.same[k]);
        }
    }
    let made = body.len();
    let stored: Vec<usize> = (unit.contract.outputs.iter())
        .filter_map(|o| node_of(unit, ranks, &o.source, made))
        .collect();
    let can = |k: usize| {
        let does = match ranks.nodes[k] {
            Does::Operator => !groups.at.contains_key(&k) && !groups.inside.contains(&k),
            Does::Sum => id(k) == "coral/add",
            _ => false,
        };
        does && ranks.everyones[k] && OF_A_ROW.contains(&id(k))
    };
    for k in (0..made).rev() {
        let whole = stored.contains(&k) || readers[k].iter().any(|r| !dealt[*r]);
        dealt[k] = can(k) && (id(k) != "coral/matmul" || !whole);
        let own = ranks.everyones[k] && ranks.nodes[k] == Does::Operator;
        alike[k] = own && readers[k].iter().any(|r| dealt[*r] || alike[*r]);
    }
    Dealt {
        nodes: dealt,
        alike,
    }
}

impl Program<'_> {
    /// Value `x`, of which every chip has all rows, with the chip's own run of them: as it was made
    /// by shared rows, or cut out of the whole.
    fn shared(&mut self, x: Val) -> Result<Shared, EmitError> {
        if let Some(both) = self.runs.get(&x.0) {
            return Ok(*both);
        }
        let both = shared_out::own_rows_of(&mut self.b, x, self.said.rows)?;
        Ok(self.keep(both))
    }

    /// Keeps the chip's own rows beside all of them, for the nodes that go on from there.
    fn keep(&mut self, both: Shared) -> Shared {
        self.runs.insert(both.all.0, both);
        both
    }

    /// Whether every chip has the same of `o`: a node that is every chip's, an array that lies on
    /// all of them, or the chips' copies of one weight.
    fn is_alike(&self, o: &OperandWire) -> Result<bool, EmitError> {
        let i = match self.source(o)? {
            Source::Body(j) => return Ok(self.ranks.everyones[j]),
            Source::Port(i) => i,
        };
        let inputs = &self.unit.contract.inputs;
        let whole = |c: &CellWire| -> Result<bool, EmitError> {
            let place = self.unit.array(c.buffer)?.place;
            Ok(matches!(place, ProgramPlaceWire::Whole))
        };
        let copied =
            inputs[i].mirror.is_some() || inputs.iter().any(|p| p.mirror == Some(i as u64));
        for c in &inputs[i].view.cells {
            if !copied && !whole(c)? {
                return Ok(false);
            }
        }
        Ok(true)
    }

    /// The sum of all chips' parts `x` of each row, where the chips share the rows out: each is
    /// sent the parts of its own rows from all chips and adds them. So what follows works between
    /// the two halves of a sum, and no more bytes go over the chips than for a whole one.
    pub(super) fn sum_shared_out(&mut self, words: &[u64], x: Val) -> Result<Val, EmitError> {
        let both = shared_out::sum(&mut self.b, words, self.said.rows, x)?;
        Ok(self.keep(both).all)
    }

    /// The next node of the body, of which these are the operands, by rows that the chips share
    /// out; `None` where [`dealt`] has it otherwise, or it has no value for each row: then it is
    /// marked as one that is not.
    pub(super) fn shared_out(
        &mut self,
        (id, words): (&str, &[u64]),
        node: &BodyNodeWire,
        args: &[OperatorInput],
    ) -> Result<Option<OperatorInput>, EmitError> {
        let rows = self.said.rows;
        let may = self.dealt.nodes[self.body.len()];
        let by_row = |a: &OperatorInput| matches!(a, OperatorInput::Rows(_));
        let is_run = |a: &OperatorInput| match a {
            OperatorInput::Rows(v) => matches!(self.b.shape(*v), [all, _] if *all == rows),
            OperatorInput::Flat(_) => true,
        };
        if !may || !args.iter().any(by_row) || !args.iter().all(is_run) {
            self.dealt.nodes[self.body.len()] = false;
            return Ok(None);
        }
        // Chip 0 may choose for all by scores that it alone has: then nobody else can.
        if is_choice(id) {
            for o in &node.args {
                if !self.is_alike(o)? {
                    self.dealt.nodes[self.body.len()] = false;
                    return Ok(None);
                }
            }
        }
        let mut mine = vec![];
        for a in args {
            mine.push(match a {
                OperatorInput::Rows(v) => SharedInput::Rows(self.shared(*v)?),
                OperatorInput::Flat(v) => SharedInput::Flat(*v),
            });
        }
        let both = match (id, &mine[..]) {
            (CHOICE, [SharedInput::Rows(logits), SharedInput::Flat(bias)]) => {
                shared_out::chosen(&mut self.b, words, rows, *logits, Some(*bias))?
            }
            _ => {
                let of = known_operator(id).ok_or_else(|| EmitError::Operator {
                    unit: self.unit.number,
                    id: id.into(),
                })?;
                shared_out::operator(&mut self.b, of, words, rows, &mine)?
            }
        };
        Ok(Some(OperatorInput::Rows(self.keep(both).all)))
    }
}
