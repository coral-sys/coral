//! What the token rules make of a request that comes over HTTP. How their parameters are written is
//! said beside the rule's other words (`coral_plan_schema::token_step::params_of`).
use crate::web::{ClientSettings, RefusedRequest, RuleSettings};
use coral_plan_schema::token_step::params_of;
use coral_server_worker::wire::{tensor, NamedTensorWire};

/// **The settings of the token rules** (`DecodeRule::settings` of every language model): the
/// parameters by [`params_of`], an answer of as many tokens as the client asks for, and the stop
/// tokens as they come.
///
/// # Errors
/// The prompt and the answer need more positions than a request may take.
pub fn token_settings(
    _: &[u64],
    asked: ClientSettings<'_>,
) -> Result<RuleSettings, RefusedRequest> {
    let max_new = asked.budget()?;
    let mut params = vec![];
    let (sampling, seed) = (asked.sampling.words(), asked.sampling.seed);
    params_of(max_new, sampling, &asked.stop, seed, |name, words| {
        params.push(NamedTensorWire {
            name: name.to_owned(),
            data: tensor::of_u32s(words),
        });
    });
    Ok(RuleSettings {
        params,
        max_new,
        stop: asked.stop,
    })
}

#[cfg(test)]
mod tests;
