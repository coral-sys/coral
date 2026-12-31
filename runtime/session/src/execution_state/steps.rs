//! **The step lemmas of the running session, as statements**: what each call shows of each clause
//! of the invariant, and what the producer's open lines take from it. Each statement is a lemma in
//! `proved/`; the tables at the head of the files here say in which file. Here are the words that
//! the statements are said in, and the joins, which make the whole invariant of them.
//!
//! **How a call shows the invariant.** `run::SessionTransition` has the state before a call, the
//! state after it, and a run of each. A predicate says what the call did, part by part, in the
//! words of the parts' own contracts (`submit::submitted` of a submission). One lemma a clause: the
//! invariant before, and what the call did, give the clause after. `lemma_has_run` gives the state
//! after the call a run to speak of, and the `_alike` lemmas of `steps::run` carry each clause from
//! that run to every other one of the same state.
//!
//! **The order**, which has no circle: the clauses without a run; `lemma_has_run`; how the two runs
//! go on from one another; the requests; then the rest. A lemma that takes a clause of the state
//! after the call names it in its `requires`, and that clause comes before it.
pub(crate) mod admit;
pub(crate) mod preemption;
mod preemption_run;
mod preemption_state;
pub(crate) mod deliver;
pub(crate) mod engine;
pub(crate) mod observe;
pub(crate) mod open;
pub(crate) mod propose;
pub(crate) mod lines;
pub(crate) mod quiet;
pub(crate) mod run;
pub(crate) mod still;
pub(crate) mod submit;
pub(crate) mod told_rows;
pub(crate) mod value;
pub(crate) mod value_go;
mod value_copies_proof;
mod value_grew_proof;
mod value_names_proof;
mod value_outputs_proof;
mod value_records_proof;
pub(crate) mod value_row;
pub(crate) mod value_went_proof;
mod value_requests_proof;
mod value_sources_proof;
mod value_units_proof;
