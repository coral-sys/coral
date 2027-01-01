//! **DeepSeek-V4's entry of a block** (`coral/block-entry`): the raw rows of the block's positions,
//! read as an attention reads its window, and their mean by [`crate::emit::entries`].
//!
//! **The contract gives an entry a row; the program makes those of the rows that end a block**,
//! by the table that names them ([`super::super::closing`]): row `k` of the value is the entry of
//! row `which[k]` of the step. What is made of it stays at the table's rows too, each other operand
//! taken by the same table ([`Program::of_named`]), up to the store, whose slots are taken so
//! ([`Program::named_places`]). That is right where all that comes of an entry is stored by the
//! slot of a row that ends a block, or read back by an attention that goes on with such rows
//! ([`Program::for_closing_rows`]). A launch without such a table gets every row's own.
use super::super::closing::Closing;
use super::super::kept::{By, Holds, KeptRun};
use super::super::pool::{Ends, Tables};
use super::super::unit::{Source, Stores};
use super::Program;
use crate::emit::raw_entry::raw_entry;
use crate::emit::reads::ReadBy;
use crate::emit::OperatorInput;
use crate::ir::{Element, Number, Order, Val};
use crate::why::EmitError;
use coral_plan_schema::data::{BodyNodeWire, OperandWire};

/// The body node whose value an operand is, or goes on with.
fn made_by(o: &OperandWire) -> Option<u64> {
    match o {
        OperandWire::Input(_) => None,
        OperandWire::Body(j) => Some(*j),
        OperandWire::Carry { body, .. } | OperandWire::Extended { body, .. } => Some(*body),
    }
}

impl<'a> Program<'a> {
    /// The entry of the block that each row ends.
    pub(super) fn block_entry(
        &mut self,
        (words, len): (&[u64], u64),
        node: &BodyNodeWire,
    ) -> Result<OperatorInput, EmitError> {
        let unit = self.unit;
        let other = "an entry of a block with other words or operands than it has";
        let ([block, before, width, _], [values, gates]) = (words, &node.args[..]) else {
            return Err(unit.no(other));
        };
        let times = before.checked_add(1).ok_or_else(|| unit.no(other))?;
        let (most, all) = (times.checked_mul(*block), times.checked_mul(*width));
        let (Some(most), Some(all)) = (most, all) else {
            return Err(unit.no(other));
        };
        let ((values, own_values), (gates, own_gates)) =
            (self.kept_run(values)?, self.kept_run(gates)?);
        let no = |why| Err(unit.view(values.buffer)(why));
        let one = |k: &KeptRun| (k.buffer, k.run.positions, k.run.position);
        let By::Window(tables, ends) = &values.by else {
            return no("an entry of rows that are not read through a window");
        };
        let same = one(values) == one(gates) && values.by == gates.by;
        let raw = [values, gates].map(|k| (k.holds, k.run.count)) == [(Holds::Wide, all); 2];
        if !same || !raw || tables.window.map(|w| w.size) != Some(most) {
            return no("an entry of other rows than its block's values and gates");
        }
        let pool = match (ends, own_values, own_gates) {
            (Ends::AtItsOwn, None, None) => self.input(values.buffer)?,
            (Ends::BeforeTheStep, Some(of_values), Some(of_gates)) => {
                self.stores_kept_rows(gates, tables, of_gates)?;
                let stores = self.stores_kept_rows(values, tables, of_values)?;
                self.left(values.buffer, stores, unit.array(values.buffer)?)?
            }
            _ => return no("an entry that has its step's rows twice or not at all"),
        };
        let of = self.requests(tables)?;
        let closing = self.said.closing.get(&self.body.len()).copied();
        let which = match closing {
            None => None,
            Some(closing) => {
                self.for_closing_rows(*block, tables)?;
                self.named.insert(self.body.len(), closing);
                Some(self.input(closing.which)?)
            }
        };
        let run = values.run;
        let by = ReadBy {
            rows: self.said.rows,
            places: most,
            page: run.positions,
            wide: run.position / run.number,
        };
        let firsts = [values, gates].map(|k| k.run.first / k.run.number);
        let before = self.b.notes_made();
        let made = raw_entry(&mut self.b, words, (of, which), (pool, by), firsts.into())?;
        if let Some(which) = which {
            self.tell_read(("coral/block-entry", words, len), which, (made, before));
        }
        Ok(OperatorInput::Rows(made))
    }

    /// The table of the rows for which the program has the value of `o`, where it has it for some
    /// alone.
    pub(super) fn named_rows(&self, o: &OperandWire) -> Option<Closing> {
        match self.source(o) {
            Ok(Source::Body(j)) => self.named.get(&j).copied(),
            _ => None,
        }
    }

    /// The table by which an operand of `node` is made for some rows alone: the node is made for
    /// the same.
    ///
    /// # Errors
    /// Operands that go by two tables.
    pub(super) fn named_by(&self, node: &BodyNodeWire) -> Result<Option<Closing>, EmitError> {
        let mut all = node.args.iter().filter_map(|o| self.named_rows(o));
        let first = all.next();
        if all.all(|c| Some(c) == first) {
            Ok(first)
        } else {
            Err(self
                .unit
                .no("an operator over values of the rows of two tables"))
        }
    }

    /// The operands `args` of `node` for the rows of the table alone. A place of the table without
    /// a row has the operands of some row, and nobody reads what is made of them.
    pub(super) fn of_named(
        &mut self,
        node: &BodyNodeWire,
        args: &mut [OperatorInput],
        by: Closing,
    ) -> Result<(), EmitError> {
        let which = self.input(by.which)?;
        for (x, o) in args.iter_mut().zip(&node.args) {
            if let (OperatorInput::Rows(v), None) = (*x, self.named_rows(o)) {
                *x = OperatorInput::Rows(self.b.take_rows(v, which)?);
            }
        }
        Ok(())
    }

    /// Of `places`, one a row of the step, those of the rows of the table: below 0 where the table
    /// has no row.
    pub(super) fn named_places(&mut self, places: Val, by: Closing) -> Result<Val, EmitError> {
        let which = self.input(by.which)?;
        let b = &mut self.b;
        let shape = [by.many];
        let taken = b.take_rows(places, which)?;
        let none = b.constant(Number::Int(0), Element::I32, &shape)?;
        let is_row = b.compare(Order::Ge, which, none)?;
        let nowhere = b.constant(Number::Int(-1), b.element(places), &shape)?;
        b.select(is_row, taken, nowhere)
    }

    /// Nothing is made of the next node's value but what the rows that end a block of `block`
    /// positions store: the program has the value of no other row. `tables` are those of its reads.
    fn for_closing_rows(&self, block: u64, tables: &Tables) -> Result<(), EmitError> {
        let unit = self.unit;
        let first = self.body.len() as u64;
        let mut of_it = vec![first];
        for (at, node) in (0..).zip(&unit.contract.body).skip(self.body.len() + 1) {
            let mut goes_on = false;
            for o in &node.args {
                if !made_by(o).is_some_and(|j| of_it.contains(&j)) {
                    continue;
                }
                match o {
                    OperandWire::Body(_) => goes_on = true,
                    // The rows that end the blocks up to the reader's own: which these are is asked
                    // where the operand is read. The reader's value is of every row again.
                    OperandWire::Extended { own, .. } if own.every == block => {}
                    _ => {
                        return Err(unit
                            .no("an entry that rows other than the one that ends its block read"))
                    }
                }
            }
            if !goes_on {
                continue;
            }
            of_it.push(at);
        }
        for (at, o) in unit.contract.outputs.iter().enumerate() {
            if !made_by(&o.source).is_some_and(|j| of_it.contains(&j)) {
                continue;
            }
            let by_slot = self.said.stores.iter().find_map(|(_, s)| match s {
                Stores::Rows { pieces, to, .. } if pieces.iter().any(|p| p.output == at) => {
                    Some(to)
                }
                _ => None,
            });
            let to = by_slot.filter(|to| to.block == block);
            let to = to.ok_or_else(|| {
                unit.no("an entry that is stored for rows that do not end its block")
            })?;
            self.slots_are_positions(tables, &to.slots)?;
        }
        Ok(())
    }
}
