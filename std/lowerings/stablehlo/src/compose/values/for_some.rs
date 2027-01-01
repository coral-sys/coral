//! **What the check is told of the values that the program makes for the rows of a table alone**
//! ([`crate::checked::for_some`]): which operator of which operands each of them is, by which
//! table, and the note that it has. An operand with a row for every item was taken by the table
//! ([`Program::of_named`]); one that is such a value itself is named by its place in the list.
//!
//! It is a hint and no more. The check holds every word of it against the module and the contract,
//! and a list with one wrong entry is refused whole, with the unit. So only what the check can know
//! is told: an operator of which it has the length ([`long_of`]), with its note. Where something is
//! not known nothing is told, and the check refuses that node alone.
use super::super::closing::Closing;
use super::super::unit::Source;
use super::Program;
use crate::checked::for_some::{long_of, ForSome, RunOfLines, SomeOperand, SomeSeen};
use crate::checked::note::LoweringNote;
use crate::checked::unit::{NodeSeen, SeenAs, ValueSeen};
use crate::emit::OperatorInput;
use crate::ir::Val;
use crate::proofs::operators::known_operator;
use crate::why::EmitError;
use coral_plan_schema::data::{BodyNodeWire, OperandWire};

impl Program<'_> {
    /// Tells of the next node, whose value was made for the rows of table `by` after the first
    /// `before` notes. `whole` are its operands as they were before any was taken by the table.
    pub(super) fn tell_named(
        &mut self,
        (node, whole): (&BodyNodeWire, &[OperatorInput]),
        (id, words, long): (&str, &[u64], u64),
        (by, value, before): (Closing, OperatorInput, usize),
    ) -> Result<(), EmitError> {
        let which = self.input(by.which)?;
        let operand = |(o, x): (&OperandWire, &OperatorInput)| match (*x, self.named_rows(o)) {
            (OperatorInput::Flat(v), _) => Some(SomeOperand::Flat(v)),
            (OperatorInput::Rows(v), None) => Some(SomeOperand::Taken(v)),
            (OperatorInput::Rows(_), Some(_)) => match self.source(o) {
                Ok(Source::Body(j)) => self.told.get(&j).copied().map(SomeOperand::Same),
                _ => None,
            },
        };
        let operands: Option<Vec<_>> = node.args.iter().zip(whole).map(operand).collect();
        if let (Some(operands), OperatorInput::Rows(value)) = (operands, value) {
            self.tell((id, words, long), which, operands, (value, before));
        }
        Ok(())
    }

    /// Tells of the next node, an entry of a block that was made out of read rows for the rows that
    /// the list `which` names.
    pub(super) fn tell_read(
        &mut self,
        (id, words, long): (&str, &[u64], u64),
        which: Val,
        (value, before): (Val, usize),
    ) {
        let note = self.b.note_of(value, before);
        let Some(LoweringNote::OfLines(own)) = note.and_then(|n| self.b.note_at(n)) else {
            return;
        };
        let read = |run: &(u64, u64)| {
            SomeOperand::Read(RunOfLines {
                read: own.read,
                run: *run,
            })
        };
        let operands = own.runs.iter().map(read).collect();
        self.tell((id, words, long), which, operands, (value, before));
    }

    /// Tells of the next node, which joins what the chips have of `first`, each for the rows of
    /// table `by`.
    pub(super) fn tell_joined(
        &mut self,
        of: (&str, &[u64], u64),
        (first, by): (&OperandWire, Closing),
        made: (Val, usize),
    ) -> Result<(), EmitError> {
        let which = self.input(by.which)?;
        if let Ok(Source::Body(j)) = self.source(first) {
            if let Some(parts) = self.told.get(&j).copied() {
                self.tell(of, which, vec![SomeOperand::Parts(parts)], made);
            }
        }
        Ok(())
    }

    /// Writes the next node into the list, if the check knows its operator and it has a note.
    fn tell(
        &mut self,
        (id, words, long): (&str, &[u64], u64),
        which: Val,
        operands: Vec<SomeOperand>,
        (value, before): (Val, usize),
    ) {
        let of = known_operator(id).filter(|of| long_of(*of, words) == Some(long));
        if let (Some(of), Some(note)) = (of, self.b.note_of(value, before)) {
            self.told.insert(self.body.len(), self.some.len());
            self.some.push(ForSome {
                of,
                words: words.to_vec(),
                which,
                operands,
                value,
                note,
                items: self.said.rows,
                long,
            });
        }
    }

    /// Where node `twin` is on a chip, if it is one of those that were told.
    pub(super) fn seen_for_some(&self, chip: u64, twin: usize) -> Option<NodeSeen> {
        let by = *self.told.get(&twin)?;
        let own = &self.some[by];
        Some(NodeSeen {
            chip,
            at: ValueSeen {
                value: own.value,
                bits_of: None,
                of: SeenAs::ForSome(SomeSeen {
                    by,
                    items: own.items,
                    long: own.long,
                }),
            },
            note: usize::MAX,
        })
    }
}
