//! **The token step rules**: how a left-to-right token request advances, and what its client was
//! promised.
//!
//! - [`rule`]: what a token rule reads from the deployment: its place in the graph, the vocabulary
//!   and the leaves. The operator that its output comes from is `coral-op-dense`'s `Sample`.
//! - [`sample_one`]: `SampleOne`, the token rule. A record adds one step to a request, fed the
//!   token committed before it. If the rule's words allow more steps, a record can add several: one
//!   for that token and one for each draft token.
//! - [`counted`]: which steps of a record count: the first, and those of the draft tokens before
//!   the first mismatch.
//! - [`stream`]: the token stream's delivery history for a rule of any width, and the lemmas about
//!   it.
//! - [`shared`]: what the token rules share: the feed rule, the commit rule and the cut (stop token
//!   and budget).
//! - [`cut`]: which of the outputs are delivered to the client, as the release claim states it.
//! - [`values`]: what the rule's nodes mean: a known, fault-free value at the output node is one
//!   that `Sample`'s `rel` accepts.

pub mod counted;
pub mod rule;
pub mod sample_one;
pub mod stream;
pub mod cut;
pub mod shared;
pub mod values;
