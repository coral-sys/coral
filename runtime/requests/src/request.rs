//! What a client asks for, and what the engine says it serves.
use crate::NamedTensorWire;

/// What a client asks for: named input tensors, named parameters, and which of the deployment's
/// decode rules serves it. Which names there are, and what they may hold, is that rule's.
///
/// An input's first axis is the steps that take it in: row `i` is what the `i`-th input step takes.
/// A parameter of one number is a tensor with no axis.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RequestWire {
    /// The inputs.
    pub inputs: Vec<NamedTensorWire>,
    /// The parameters.
    pub params: Vec<NamedTensorWire>,
    /// The decode rule: its place in [`ModelInfo::rules`].
    pub rule: u64,
    /// Any number of the asker's own. The session reads it nowhere and gives it back beside the
    /// request's root when it lets the request in
    /// ([`AdmittedRequestWire::label`](crate::AdmittedRequestWire::label)). It promises nothing of
    /// it. An asker that has to tell its requests apart gives each another one;
    /// `coral-server-worker` puts its own in.
    pub label: u64,
}

/// What the engine serves: the model's name, the decode rules a request may name, and how long a
/// request may be. What a frontend needs beyond that (a vocabulary) is in the words of the rule it
/// serves, read by that rule's own reader.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ModelInfo {
    /// The model's name, as the deployment gives it.
    pub name: Vec<u8>,
    /// The deployment's decode rules, in order.
    pub rules: Vec<RuleInfo>,
    /// The most steps a request may have, its input tokens included. A longer one is refused
    /// ([`SubmitErrorWire::TooLarge`](crate::SubmitErrorWire::TooLarge)).
    pub max_request_tokens: u64,
    /// The most steps that a record may add to a request after its input: one for its last token,
    /// and one for each proposed token that the session's decode rule judges after it. Each step
    /// past the second takes one of `max_request_tokens` that no token of the request can have,
    /// whether or not a plan has a step with proposed tokens. A server that counts with a wrong
    /// number only has requests refused.
    pub width: u32,
}

/// A decode rule of the deployment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RuleInfo {
    /// The rule's registered id (`org.name/kind`).
    pub id: String,
    /// Its attribute words.
    pub words: Vec<u64>,
}
