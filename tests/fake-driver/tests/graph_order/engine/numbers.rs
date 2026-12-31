//! **The numbers of a step, as the server's engine sets them**: its rows, its requests, its
//! outputs, and where each GPU works on its own rows of a step how many it has. They are the plan's
//! parameters, and what a kernel computes hangs on them: with a GPU's own count at 0 a kernel that
//! goes by it has nothing to do and ends well. So none is worked out here. The engine's own
//! function sets each by the name that the plan verifier found for it, and refuses a number that
//! has several values and no name.
use coral_runtime_table_checks::batch::Batch;
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys;
use coral_runtime_table_checks::staged_facts::record_params::{InvocationParams, ParamNames};
use coral_runtime_table_checks::staged_facts::rows_most::BatchNumbers;
use coral_plan_units::key_forms::KeyParts;
use vstd::prelude::Ghost;

/// The parameter with the number of requests: no key of a plan counts with it, so the plan verifier
/// has no name for it.
const REQUESTS: u64 = 2;

/// The parameters of a step of the plan whose parameters lie in `ranges` and have the names
/// `names`: of `taken` rows for each request, with `outputs` outputs. The host feeds each token, so
/// the step finds no output that an earlier one left on a GPU. `unit`: the parameter that the
/// record sets beside its counts, and its value.
///
/// # Errors
/// The engine's, by the parameter's number.
pub fn of_step(
    names: &KeyParts,
    ranges: &[(i64, i64)],
    taken: &[i64],
    outputs: usize,
    unit: Option<(usize, i64)>,
) -> Result<Vec<i64>, String> {
    let told = |e| format!("the numbers of a step, {ranges:?}: {e:?}");
    let rows = taken
        .iter()
        .map(|n| usize::try_from(*n))
        .collect::<Result<Vec<_>, _>>()
        .map_err(|e| format!("the rows of a request: {e}"))?;
    let part = unit.map(|u| u.0 as u64);
    let names = ParamNames::new(names, Some(REQUESTS), part, Some(names.prev)).in_plan(ranges);
    let kind = if unit.is_some() {
        InvocationKind::TakesValue
    } else {
        InvocationKind::Tokens
    };
    let most = BatchNumbers {
        requests: rows.len(),
        steps: rows.iter().sum(),
        outputs,
        count: rows.iter().copied().max().unwrap_or(0),
        least: rows.iter().copied().min().unwrap_or(usize::MAX),
        end: 0,
    };
    // The numbers are all in `most`; the batch only says of which kind the record is.
    let batch = Batch {
        requests: vec![],
        load: Ghost::assume_new(),
        held: Ghost::assume_new(),
    };
    let value = u32::try_from(unit.map_or(0, |u| u.1)).map_err(|e| format!("a unit: {e}"))?;
    InvocationParams::open(ranges, names, kind)
        .map_err(told)?
        .of(&InvocationKeys::Tokens(&batch), &most, value, 0)
        .map_err(told)
}
