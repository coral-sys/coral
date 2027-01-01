//! **The picks of a fed step come from chip 0 alone**, asked of the finished module.
//!
//! All chips run one text, so where chip 0 is given the picks of the step before, every other chip
//! is given an array of its own ([`super::unit::Elsewhere`]), which holds the tokens of other
//! requests or of an older step. Each chip looks a row's pick up in its own array. What keeps those
//! arrays out of the step is one choice, the number if this is chip 0, else one that does not come
//! from there, and the sum over all chips behind it, which gives chip 0's to each. Here every value
//! that comes from such an argument is followed through the operations that the text is written
//! from. It has to end in that choice, and the choice in that sum and nowhere else; or in the
//! argument's own place, where the next picks lie. A call of a kernel, another sum and a result all
//! count as a use.
use crate::ir::{BinaryOperation, Element, Module, Number, Operation, Order, Instruction, Val};
use coral_plan_schema::program::{ProgramPlaceWire, ProgramTakesWire};

/// What makes each value: nothing for an input, else its operation.
struct Makers<'a> {
    inputs: usize,
    by: Vec<&'a Instruction>,
}

impl<'a> Makers<'a> {
    fn of(module: &'a Module) -> Self {
        let steps = module.steps.iter();
        Makers {
            inputs: module.inputs.len(),
            by: steps
                .flat_map(|s| s.results.iter().map(move |_| s))
                .collect(),
        }
    }

    fn step(&self, v: Val) -> Option<&'a Instruction> {
        let at = (v.0 as usize).checked_sub(self.inputs)?;
        self.by.get(at).copied()
    }

    /// The number that stands at every place of `v`.
    fn number(&self, v: Val) -> Option<i64> {
        match self.step(v)?.op {
            Operation::Constant(Number::Int(n)) => Some(n),
            _ => None,
        }
    }

    /// Whether `v` is the chip's own number, at every place.
    fn is_chips_number(&self, v: Val) -> bool {
        let Some(step) = self.step(v) else {
            return false;
        };
        match (&step.op, &step.operands[..]) {
            (Operation::ChipIndex, _) => true,
            (Operation::BroadcastInDim { .. } | Operation::Reshape, [x]) => {
                self.is_chips_number(*x)
            }
            // No chip's number is lost in 32 bits.
            (Operation::Convert, [x]) => {
                step.results[0].element == Element::I32 && self.is_chips_number(*x)
            }
            // The chip's part, where the parts are as many as the chips.
            (Operation::Binary(BinaryOperation::Divide), [x, by]) => {
                self.number(*by) == Some(1) && self.is_chips_number(*x)
            }
            _ => false,
        }
    }

    /// Whether `v` is true on chip 0 and false on every other.
    fn is_on_chip_0(&self, v: Val) -> bool {
        self.step(v)
            .is_some_and(|s| match (&s.op, &s.operands[..]) {
                (Operation::Compare(Order::Eq), [x, y]) => {
                    self.is_chips_number(*x) && self.number(*y) == Some(0)
                }
                _ => false,
            })
    }
}

/// The input of the text that chip 0 has for the launch's slot.
fn input_of(takes: &[ProgramTakesWire], slot: u32) -> Option<usize> {
    let on_chip_0 = |t: &&ProgramTakesWire| match t.array.place {
        ProgramPlaceWire::OnChip(chip) => chip == 0,
        ProgramPlaceWire::Whole | ProgramPlaceWire::Cut { .. } => true,
    };
    takes.iter().filter(on_chip_0).position(|t| t.slot == slot)
}

const WITHOUT_THE_SUM: &str =
    "the choice for chip 0 is used on each chip as it is, without the sum that gives it to all";

/// Whether what the other chips have in the place of the picks reaches nothing but its own place:
/// `slots` are chip 0's picks among the launch's arguments.
///
/// # Errors
/// A result that comes from such an argument by another way; the choice used without the sum over
/// the chips, by which a chip would go on with its own; or an argument that the text has not.
pub(super) fn picks_are_chip_0s(module: &Module, slots: &[u32]) -> Result<(), &'static str> {
    let makers = Makers::of(module);
    for slot in slots {
        let input = input_of(&module.takes, *slot);
        let input = input.ok_or("picks that the text is not given")?;
        // What comes from the argument, and what the choice made of it, chip by chip.
        let mut from = vec![false; module.inputs.len()];
        let mut chosen = from.clone();
        from[input] = true;
        for step in &module.steps {
            let is_sum = matches!(step.op, Operation::AllReduce { parts } if parts == module.chips);
            if !is_sum && step.operands.iter().any(|v| chosen[v.0 as usize]) {
                return Err(WITHOUT_THE_SUM);
            }
            let comes = |v: &Val| from[v.0 as usize];
            let kept_out = match (&step.op, &step.operands[..]) {
                (Operation::Select, [on, _, other]) => !comes(other) && makers.is_on_chip_0(*on),
                _ => false,
            };
            let any = step.operands.iter().any(comes);
            from.extend(step.results.iter().map(|_| any && !kept_out));
            chosen.extend(step.results.iter().map(|_| any && kept_out));
        }
        if module.outputs.iter().any(|v| chosen[v.0 as usize]) {
            return Err(WITHOUT_THE_SUM);
        }
        for (v, into) in module.outputs.iter().zip(&module.in_place) {
            if from[v.0 as usize] && *into != Some(input) {
                return Err("a result that takes something from what a chip has in the place of chip 0's picks");
            }
        }
    }
    Ok(())
}
