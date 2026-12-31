//! A row of a contract as the catalogs and a start ask for it. Plain Rust: it hands over what
//! [`Builder::finish`] gave, by the names that they use.
use crate::alike_beside::alike_built;
use crate::buffer::OnGpu;
use crate::contract::{AskedSizes, Builder, BuiltContract};
use crate::declares::declaration_of;
use crate::formats::all_brought;
use crate::num::WhyNot;
use coral_plan_ir::ids::ParamIx;
use coral_plan_schema::declared::{codecs_of, possible, DeclaredWire};
use coral_plan_schema::ids::ParamIxWire;
use std::cell::OnceCell;
use std::ops::Deref;

mod for_catalogs;

impl AskedSizes {
    /// Nothing asked yet.
    #[must_use]
    pub fn nothing() -> AskedSizes {
        AskedSizes {
            sizes: vec![],
            params: vec![],
        }
    }

    /// The next live count, its number and the size it is captured at.
    #[must_use]
    pub fn live(self, n: ParamIxWire, size: usize) -> AskedSizes {
        self.param(n).size(size)
    }

    /// The next number of the plan.
    #[must_use]
    pub fn param(mut self, n: ParamIxWire) -> AskedSizes {
        self.params.push(ParamIx(n.0));
        self
    }

    /// The next size.
    #[must_use]
    pub fn size(mut self, n: usize) -> AskedSizes {
        self.sizes.push(n);
        self
    }
}

/// Row `nth` of a contract at the numbers and sizes asked. To have it costs next to nothing: who
/// looks for a row, or asks which one it is, asks many. What it says is built at the first question
/// for it, and once.
pub struct Variant<Row: 'static> {
    row: Row,
    of: Contract<Row>,
    nth: usize,
    asked: AskedSizes,
    built: OnceCell<Result<BuiltContract, WhyNot>>,
}

impl<Row: 'static> Deref for Variant<Row> {
    type Target = Row;

    fn deref(&self) -> &Row {
        &self.row
    }
}

/// On how many GPUs a contract runs, and how.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gpus {
    /// On one.
    One,
    /// The one text once on each of so many.
    Alike(usize),
    /// One text over so many.
    Together(usize),
}

/// How much of a row is said.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Saying {
    /// The counts and the values of the row: what tells it from the others, and that a list has a
    /// build for its sizes.
    RowAlone,
    /// That, and the text.
    Whole,
}

/// A contract as the attribute writes it: its name, the names of its sizes and of its numbers in
/// the header's order, and its text.
#[derive(Clone, Copy)]
pub struct Contract<Row: 'static> {
    /// Its name.
    pub name: &'static str,
    /// The sizes that its launches are captured at.
    pub sizes: &'static [&'static str],
    /// The numbers of the plan.
    pub numbers: &'static [&'static str],
    /// Says the row of a number to the builder, or its values alone; none for a number that has no
    /// row.
    pub say: fn(&mut Builder, usize, Saying) -> Option<Row>,
    /// The GPUs of a row.
    pub gpus: fn(&Row) -> Gpus,
}

impl<Row: Copy> Contract<Row> {
    /// Row `nth` for what is asked.
    ///
    /// # Errors
    ///
    /// There is no such row, or it has no build for a size that is asked. What its text refuses, a
    /// question for what it says does.
    pub fn variant(&self, nth: usize, asked: AskedSizes) -> Result<Variant<Row>, WhyNot> {
        let (row, _) = self.on(
            OnGpu { this: 0, of: 1 },
            false,
            nth,
            &asked,
            Saying::RowAlone,
        )?;
        Ok(Variant {
            row,
            of: *self,
            nth,
            asked,
            built: OnceCell::new(),
        })
    }

    /// Row `nth` as GPU `gpu` says it, or, `together`, as one text says it over all of them.
    fn on(
        &self,
        gpu: OnGpu,
        together: bool,
        nth: usize,
        asked: &AskedSizes,
        much: Saying,
    ) -> Result<(Row, Builder), WhyNot> {
        let again = AskedSizes {
            sizes: asked.sizes.clone(),
            params: asked.params.clone(),
        };
        let mut b = Builder::new(again, gpu);
        if together {
            b.together(usize::try_from(gpu.of).unwrap_or(0));
        }
        let row = (self.say)(&mut b, nth, much).ok_or("the contract has no such variant")?;
        b.refused.map_or(Ok((row, b)), Err)
    }

    /// All that the row `row`, number `nth`, says.
    fn whole(&self, row: &Row, nth: usize, asked: &AskedSizes) -> Result<BuiltContract, WhyNot> {
        let on = |this, of, together| {
            self.on(OnGpu { this, of }, together, nth, asked, Saying::Whole)?
                .1
                .finish()
        };
        match (self.gpus)(row) {
            Gpus::One | Gpus::Alike(1) => on(0, 1, false),
            Gpus::Alike(n) => {
                let each = (0..n as u64).map(|g| on(g, n as u64, false));
                alike_built(each.collect::<Result<_, _>>()?)
            }
            Gpus::Together(n) => on(0, n as u64, true),
        }
    }

    /// What row `nth` declares at the sizes `args`, its numbers counted in the header's order.
    ///
    /// # Errors
    ///
    /// The first refusal, or that the contract has no such row or other sizes.
    pub fn said(&self, nth: u64, args: &[i64]) -> Result<DeclaredWire, WhyNot> {
        if args.len() != self.sizes.len() {
            return Err("the contract has another number of sizes");
        }
        let sizes = args.iter().map(|n| usize::try_from(*n).ok());
        let asked = AskedSizes {
            sizes: sizes.collect::<Option<_>>().ok_or("a size is below 0")?,
            params: (0..self.numbers.len() as u64).map(ParamIx).collect(),
        };
        let nth = usize::try_from(nth).map_err(|_| "the contract has no such variant")?;
        let one = OnGpu { this: 0, of: 1 };
        let (row, _) = self.on(one, false, nth, &asked, Saying::RowAlone)?;
        let made = self.whole(&row, nth, &asked)?;
        let known = codecs_of(&all_brought(&made.buffers))?;
        let out = declaration_of(made, self.numbers, &known).ok_or("a fact of the contract is about a stored value, a buffer has no place, or a number format has no codec")?;
        possible(&out.contract)
            .ok_or("a bound that the contract states over sizes alone is false at these")?;
        Ok(out)
    }
}

#[cfg(test)]
#[path = "variant_tests.rs"]
mod tests;
