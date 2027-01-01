//! Units that compute an item whole, all its places in one step: the attention over keys and values
//! that the unit has made itself, and what is the same for all items beside what is each one's own.
use super::Program;
use crate::emit::{together, OperatorInput};
use crate::why::EmitError;
use coral_plan_schema::data::OperandWire;

impl Program<'_> {
    /// The attention of all places of an item over all of them, where that is what the words say:
    /// more than one place, and no mask. `None`: it is one over a pool.
    pub(super) fn attention_together(
        &mut self,
        id: &str,
        words: &[u64],
        args: &[OperandWire],
    ) -> Result<Option<OperatorInput>, EmitError> {
        let all_see_all = matches!(words, [n, _, _, _, 0, 0, 0, _] if *n > 1);
        if id != "coral/attention" || !all_see_all {
            return Ok(None);
        }
        let mut own = vec![];
        for a in args {
            let x = self.value(a)?;
            if !matches!(x, OperatorInput::Rows(_)) {
                let why = "an attention of all places together over what is no row";
                return Err(self.unit.no(why));
            }
            own.push(x);
        }
        let made = together::attend(&mut self.b, words, self.said.rows, 1, &own)?;
        Ok(Some(OperatorInput::Rows(made)))
    }

    /// The terms of a sum, each as rows: one that is the same for all items beside one that is not
    /// stands in every item's row.
    pub(super) fn terms(
        &mut self,
        id: &str,
        mut args: Vec<OperatorInput>,
    ) -> Result<Vec<OperatorInput>, EmitError> {
        let own = |a: &OperatorInput| matches!(a, OperatorInput::Rows(_));
        if id != "coral/add" || !args.iter().any(own) {
            return Ok(args);
        }
        for a in &mut args {
            if let OperatorInput::Flat(x) = *a {
                let all = self.b.shape(x).iter().product();
                let list = self.b.reshape(x, &[all])?;
                let each = self.b.broadcast(list, &[self.said.rows, all], &[1])?;
                *a = OperatorInput::Rows(each);
            }
        }
        Ok(args)
    }
}
