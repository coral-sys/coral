//! Proof of `crate::execution::kernel_contract::lemma_unit_step_at`:
//! `unit_step::lemma_unit_step_proof` has exactly its statement. The helpers are in `evals` (index
//! terms at a point and its prefix, across an event chain), `facts` (one elimination lemma per
//! premise fact, behind the opaque wrappers `binding_ok_opaque`, `frame_met_opaque`,
//! `inputs_hold_opaque`) and `stored` (what a readable miss left in memory). `present` proves
//! `crate::execution::kernel_contract::lemma_members_present`.
pub mod evals;
pub mod facts;
pub mod present;
pub mod stored;
pub mod unit_step;
