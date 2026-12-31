//! **Llama 3.1 and its drafter** ([`crate::drafter`]) as one value ([`ProposerInTwo`]), from which
//! the plan builder makes what a server with speculative decoding takes.
use crate::drafter::{Eagle3Step, Eagle3Config, Eagle3Keep, Eagle3Start, ANGLES, VOCABULARY};
use crate::{Config, Model};
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError};
use coral_plan_schema::model::{CheckpointTensorWire, WeightSourceWire};
use coral_plan_schema::rope::made_table;
use coral_plan_schema::token_step::{MadeTable, ProposerInTwo, ProposerOnward, ProposerStep};

/// The settings of both.
fn settings(source: &mut ConfigReader, window: u64) -> Result<(Config, Eagle3Config), ModelError> {
    let c = Config::read(source)?;
    let d = Eagle3Config::read(source, &c, window)?;
    Ok((c, d))
}

fn in_two(c: &Config, d: &Eagle3Config) -> Result<ProposerInTwo, String> {
    let (keep, draft) = (Eagle3Keep::new(c, d)?, Eagle3Step::new(c, d)?);
    let mut m = Model::new(c.clone())?;
    let mut reference = m.reference().map_err(|e| format!("{e:?}"))?;
    let rows = &mut reference.data.weights;
    let start = Eagle3Start::append(&mut m, rows.len() as u64)?;
    let projection = Eagle3Start::tensor(c);
    let tensors = vec![CheckpointTensorWire {
        name: projection.name,
        shape: projection.shape,
    }];
    let row = WeightSourceWire {
        node: start.weight,
        tensors,
        ..rows[0].clone()
    };
    rows.push(row);
    let weights = |own: &[_], all: Vec<_>| own.iter().copied().zip(all).collect();
    Ok(ProposerInTwo {
        model: m.token_model(reference),
        step: m.step(),
        start_node: start.row,
        onward: ProposerOnward {
            attention: draft.attention,
            made: draft.made,
            pick: draft.pick(c),
        },
        keep: ProposerStep {
            weights: weights(&keep.weights, Eagle3Keep::tensors(c, d)),
            graph: keep.graph,
            token: keep.token,
            position: keep.position,
            row: keep.row,
            kept: keep.kept,
        },
        propose: ProposerStep {
            weights: weights(&draft.weights, Eagle3Step::tensors(c, d)),
            graph: draft.graph,
            token: draft.token,
            position: draft.position,
            row: draft.row,
            kept: draft.kept,
        },
        whole_numbers: &[VOCABULARY],
    })
}

/// The model of `source` and its drafter, which attends to its last `window` positions. Reads the
/// settings of both; the caller refuses the keys that neither reads.
///
/// # Errors
/// What either does not compute, and a checkpoint without such a drafter.
pub fn read_with_drafter(
    source: &mut ConfigReader,
    window: u64,
) -> Result<ProposerInTwo, ModelError> {
    let (c, d) = settings(source, window)?;
    in_two(&c, &d).map_err(|why| ModelError::Unsupported(why, ConfigValue::Null))
}

/// The drafter's table [`ANGLES`].
///
/// # Errors
/// As [`read_with_drafter`], and a table that cannot be made.
pub fn drafter_angles(source: &mut ConfigReader, window: u64) -> Result<MadeTable, String> {
    let (c, d) = settings(source, window).map_err(|e| format!("config.json: {e:?}"))?;
    made_table(ANGLES, &d.angle_words(&c))
}

#[cfg(test)]
mod tests;
