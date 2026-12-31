//! **What a batch record was given, read back** (`ExecutionParts::lemma_block_read`). It is the
//! converse of `lemma_record_written`, for a proof in another crate that goes from the values of
//! the record's steps to the bytes that its fills read.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::inbox_given::inbox_given;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    frame_names,
    last_step::{last_step_names, InvocationBatch},
};
use coral_runtime_table_checks::staged_facts::record_check::InvocationCheckInputs;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_check::block_checked;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_params::rows_counted;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::args::ints_den;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{batched_requests_of_kind, step_across::names_over};
use coral_spec::model::eval::Outcome;
use coral_spec::model::graph::ValueId;

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// **Record `k`, a batch record, was given a block that was checked** for its plan's places and
    /// entry facts, at its own arguments, steps and names, against the values that its steps took
    /// in. The names are those of its batched requests, without the outputs that the GPU holds
    /// (`kept_of`) and the values that the units hold (`Batch::held`). Each part of the block is
    /// what a host unit of the record read.
    pub proof fn lemma_block_read(self, k: int) -> (o: (InvocationCheckInputs, Seq<u8>))
        requires
            self.state_holds(),
            0 <= k < self.kinds.len() && self.kinds[k] is Tokens,
        ensures
            ({
                let (m, block) = o;
                let (p, s) = (self.path, self.path.lists.2[k]);
                let po = p.opened.0.spec_plans()[s.plan as int];
                &&& k < p.lists.0.len() && k < p.lists.2.len() && s.plan
                    < p.opened.0.spec_plans().len()
                &&& block_checked(block, m) && inbox_given(
                    p.lists.0[k].frame,
                    p.lists.0[k].ws,
                    m.parts,
                    block,
                )
                &&& m.parts == po.spec_table_places().parts@ && ints_den(m.params) == s.args.ints
                    && m.carried.len() == 0
                &&& m.leaves.steps == s.steps && names_over(
                    s.names,
                    self.kinds[k],
                    m.leaves.names,
                    kept_of(self.producer_session_parts(), k),
                )
                &&& self.kinds[k] matches SubmittedAs::Tokens(b) ==> m.leaves.names == frame_names(
                    b.den(),
                    StepId(0),
                )
                &&& m.leaves.facts == po.spec_plan_entry_facts().facts() && m.leaves.graph
                    == po.spec_plan_entry_facts().graph() && m.leaves.cx
                    == po.spec_plan_entry_facts().cx()
            }),
            forall|id: ValueId| #[trigger]
                o.0.leaves.values.contains_key(id) ==> self.took.values.contains_key(id)
                    && o.0.leaves.values[id] == Outcome::Ok(self.took.values[id]),
    {
        let (m, block) = self.lemma_made_of(k);
        let kind = self.kinds[k];
        assert(batched_requests_of_kind(kind).names(StepId(0)) == frame_names(
            kind->Tokens_0.den(),
            StepId(0),
        ));
        (m, block)
    }

    /// The block that the session's clause has of record `k`, which is a batch record or a record
    /// of one request.
    proof fn lemma_made_of(self, k: int) -> (o: (InvocationCheckInputs, Seq<u8>))
        requires
            self.state_holds(),
            0 <= k < self.kinds.len() && (self.kinds[k] is Tokens || self.kinds[k] is OneRequest),
        ensures
            record_made(self.ghost_written_records(), k, o.0, o.1) && record_written(
                self.ghost_written_records(),
                k,
            ),
            self.path.lists.0.len() == self.path.lists.2.len() && self.kinds.len()
                == self.path.lists.2.len(),
            self.path.lists.2[k].plan < self.path.opened.0.spec_plans().len(),
    {
        let x = self.ghost_written_records();
        assert(record_written(x, k) && x.lists.0.len() == x.lists.2.len() && x.kinds.len()
            == x.lists.2.len()) by {
            reveal(written_right);
            assert(written_right(x));
        }
        reveal(record_written);
        let (m, block) = choose|m: InvocationCheckInputs, block: Seq<u8>| #[trigger]
            record_made(x, k, m, block);
        (m, block)
    }

    /// **Record `k` of one request was given a block that was checked**, as `lemma_block_read` says
    /// it of a batch record, with three differences. Its names are those of its steps and nothing
    /// beside them. A client leaf may be carried (`m.carried`): this record did not compare it, and
    /// `block_checked` says of each such leaf that some point of it names an earlier record's step,
    /// which `m.leaves.rows` tells apart (`leaf_carried`). And its integers count the steps and the
    /// buffer part.
    pub proof fn lemma_last_block_read(self, k: int) -> (o: (InvocationCheckInputs, Seq<u8>))
        requires
            self.state_holds(),
            0 <= k < self.kinds.len() && self.kinds[k] is OneRequest,
        ensures
            ({
                let (m, block) = o;
                let (p, s) = (self.path, self.path.lists.2[k]);
                let po = p.opened.0.spec_plans()[s.plan as int];
                &&& k < p.lists.0.len() && k < p.lists.2.len() && s.plan
                    < p.opened.0.spec_plans().len()
                &&& block_checked(block, m) && inbox_given(
                    p.lists.0[k].frame,
                    p.lists.0[k].ws,
                    m.parts,
                    block,
                )
                &&& m.parts == po.spec_table_places().parts@ && ints_den(m.params) == s.args.ints
                &&& m.leaves.steps == s.steps && m.leaves.names == s.names && m.leaves.load
                    == StepId(0)
                &&& self.kinds[k] matches SubmittedAs::OneRequest { last_step, buffer_part }
                    ==> m.leaves.batch == InvocationBatch::Last(last_step) && s.names
                    == last_step_names(last_step, StepId(0)) && (po.spec_params() matches Some(ps)
                    && rows_counted(
                    ps.names,
                    s.args.ints,
                    InvocationBatch::Last(last_step),
                    0,
                    buffer_part,
                ))
                &&& m.leaves.facts == po.spec_plan_entry_facts().facts() && m.leaves.graph
                    == po.spec_plan_entry_facts().graph() && m.leaves.cx
                    == po.spec_plan_entry_facts().cx()
            }),
            forall|id: ValueId| #[trigger]
                o.0.leaves.values.contains_key(id) ==> self.took.values.contains_key(id)
                    && o.0.leaves.values[id] == Outcome::Ok(self.took.values[id]),
    {
        let (m, block) = self.lemma_made_of(k);
        reveal(record_written);
        (m, block)
    }
}

} // verus!
