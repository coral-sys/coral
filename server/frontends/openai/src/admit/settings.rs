//! **What a request asks for beside its prompt, and what the served decode rule makes of it**
//! ([`DecodeRule::settings`](super::DecodeRule::settings)). Which parameters a rule reads, how long
//! its answer is and what ends it are the rule's own, so the application brings the function. The
//! frontend names no parameter of a rule.

use super::{sampling, RefusedRequest};
use crate::parse::json::Decimal;
use coral_runtime_requests::NamedTensorWire;

/// What a client asked for beside its prompt.
#[derive(Clone, Debug)]
pub struct ClientSettings<'a> {
    /// `max_tokens`, or its other name. `None`: not sent, or `null`.
    pub max_tokens: Option<u32>,
    /// The longest answer of a request that names none, as the endpoint has it. `None`: all the
    /// room there is.
    pub default_max_tokens: Option<u32>,
    /// `temperature`, as sent.
    pub temperature: Option<Decimal>,
    /// `top_p`, as sent.
    pub top_p: Option<Decimal>,
    /// `top_k`, as sent.
    pub top_k: Option<u32>,
    /// `min_p`, as sent.
    pub min_p: Option<Decimal>,
    /// `seed`, as sent.
    pub seed: Option<u64>,
    /// `stop_token_ids`, as sent.
    pub stop_token_ids: &'a [u32],
    /// These sampling settings, the model's default in the place of each that was not sent.
    pub sampling: sampling::Settings,
    /// The stop tokens: the model's own unless the client has them ignored, then those that were
    /// sent, without repeats.
    pub stop: Vec<u32>,
    /// The tokens of the prompt.
    pub prompt_tokens: usize,
    /// The positions that a request may take, its prompt's among them.
    pub limit: u32,
}

/// What a decode rule makes of it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleSettings {
    /// The parameters of the engine's request, by the names that the rule reads.
    pub params: Vec<NamedTensorWire>,
    /// How many tokens an answer has that nothing ends sooner.
    pub max_new: u32,
    /// The tokens that end an answer.
    pub stop: Vec<u32>,
}

impl ClientSettings<'_> {
    /// The most tokens of the answer: `max_tokens`, or the rest of the positions that a request may
    /// take.
    ///
    /// # Errors
    /// The prompt and these tokens need more positions than a request may take, or no position is
    /// left for a new token. The refusal has both numbers.
    pub fn budget(&self) -> Result<u32, RefusedRequest> {
        let limit = u64::from(self.limit);
        let used = u64::try_from(self.prompt_tokens).unwrap_or(u64::MAX);
        let max_new = match self.max_tokens.or(self.default_max_tokens) {
            Some(n) => u64::from(n),
            None => limit.saturating_sub(used),
        };
        let asked = used.saturating_add(max_new.max(1));
        if max_new == 0 || asked > limit {
            return Err(RefusedRequest::TooLarge { asked, limit });
        }
        u32::try_from(max_new).map_err(|_| RefusedRequest::TooLarge { asked, limit })
    }
}
