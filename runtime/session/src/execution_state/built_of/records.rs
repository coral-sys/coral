//! **Each record is named as its batched requests are** (`names_recorded`, `kinds_opened_to`,
//! `batched_requests_end_right`, `batched_requests_all_give`), from its lines, in names that
//! another crate has: first for one record, then for all of them.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::*;
use coral_spec::execution::memory::{ItemKey, Names};
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::frame_names::{batch_steps, frame_names},
    coral_runtime_session_tables::lineage::{is_chain_to, input_edge},
    coral_runtime_execution::session::names::in_session::{
        kept_for, kinds_opened_to, lemma_ends_lines, lemma_kinds_lines, lemma_all_give_lines,
        lemma_recorded_lines, named_run, names_recorded, batched_requests_end_right,
        batched_requests_all_give,
    },
    coral_runtime_execution::session::names::items::record_kind,
    coral_runtime_execution::session::names::{
        lemma_load_names_key, lemma_load_names_step, lemma_named_lines,
        lemma_batched_requests_lines, load_names, batched_requests_of_kind, older_apart,
        step_across::{kind_backs_named, names_over},
    },
    coral_runtime_execution::session::names::kept_before::keeps_at,
    coral_runtime_execution::session::names::kept_there::lemma_none_written,
    coral_runtime_execution::session::names::served::rows_fit,
    coral_runtime_execution::session::names::staged::ends_staged,
};

verus! {

/// Of the load record.
pub proof fn lemma_record_load<'a, B: Backend, K: HostKernel<B>>(h: SessionParts<'a, B, K>, r: Run)
    requires
        h.kinds[0] is Load && h.lists.2[0].steps == seq![StepId(0)],
        h.lists.2[0].names == load_names(),
    ensures
        record_right(h, r, 0),
{
    lemma_named_lines(h.lists.2[0], 0, h.kinds[0], kept_for(h, 0));
    lemma_batched_requests_lines(r.step_graph, h.steps.schema(), h.kinds[0]);
}

/// The load record's names, key by key: `(-1, 0)` names the load step, and no other key has a name.
pub proof fn lemma_names_of_load(names: Names)
    requires
        forall|k: ItemKey| #[trigger]
            names.contains_key(k) <==> k == (ItemKey { group: -1, index: 0 }),
        names[(ItemKey { group: -1, index: 0 })] == StepId(0),
    ensures
        names == load_names(),
{
    lemma_load_names_key();
    lemma_load_names_step();
    assert(names =~= load_names()) by {
        assert(load_names().contains_key(ItemKey { group: -1, index: 0 }));
    }
}

/// Where no plan of the earlier records keeps an output, the GPU holds none.
pub proof fn lemma_none_kept_of<'a, B: Backend, K: HostKernel<B>>(h: SessionParts<'a, B, K>, q: int)
    requires
        forall|j: int|
            0 <= j < q ==> !h.opened.0.spec_plans()[(
            #[trigger] h.lists.2[j]).plan as int].spec_writes_kept_outputs(),
    ensures
        kept_of(h, q) == Seq::<StepId>::empty(),
{
    let writes = keeps_at(h.lists.2, h.opened.0.spec_plans());
    assert forall|j: int| 0 <= j < q implies !#[trigger] writes(j) by {
        assert(!h.opened.0.spec_plans()[h.lists.2[j].plan as int].spec_writes_kept_outputs());
    }
    lemma_none_written(h.kinds, writes, q);
}

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// Where no plan of the earlier records keeps an output, the GPU holds none: stated of a
    /// session's parts, whose fields a proof in another crate can read.
    pub proof fn lemma_none_kept(self, q: int)
        requires
            forall|j: int|
                0 <= j < q ==> !self.path.opened.0.spec_plans()[(
                #[trigger] self.path.lists.2[j]).plan as int].spec_writes_kept_outputs(),
        ensures
            kept_of(self.producer_session_parts(), q) == Seq::<StepId>::empty(),
    {
        lemma_none_kept_of(self.producer_session_parts(), q);
    }
}

/// What `names_recorded` needs of record `q`, a batch record with the batch `bt`.
pub proof fn lemma_record_tokens<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    q: int,
    bt: Batch,
)
    requires
        h.kinds[q] == SubmittedAs::Tokens(bt) && bt.wf(),
        names_over(
            h.lists.2[q].names,
            SubmittedAs::Tokens(bt),
            frame_names(bt.den(), StepId(0)),
            kept_of(h, q),
        ),
        h.lists.2[q].steps == batch_steps(bt.den(), bt.den().len() as int)
            && h.lists.2[q].steps.no_duplicates(),
        older_apart(SubmittedAs::Tokens(bt), h.lists.2[q].steps),
        counted(
            (named_run(h).param_names)(h.lists.2[q].plan),
            h.lists.2[q].args.ints,
            SubmittedAs::Tokens(bt),
        ),
        forall|s: int|
            0 <= s < bt.den().len() && (#[trigger] bt.den()[s]).chain.len() > 0 ==> is_chain_to(
                r.step_graph,
                bt.den()[s].chain.last(),
                input_edge(h.steps.schema())->Some_0,
                bt.den()[s].chain,
            ),
        kind_backs_named(SubmittedAs::Tokens(bt), h.lists.2[q], r.step_graph, h.steps.schema()),
    ensures
        record_right(h, r, q),
{
    lemma_named_lines(h.lists.2[q], q, h.kinds[q], kept_for(h, q));
    lemma_batched_requests_lines(r.step_graph, h.steps.schema(), h.kinds[q]);
    assert(batched_requests_of_kind(h.kinds[q]).names(StepId(0)) == frame_names(
        bt.den(),
        StepId(0),
    ));
    assert(batched_requests_of_kind(h.kinds[q]).steps() == batch_steps(
        bt.den(),
        bt.den().len() as int,
    ));
}

/// **`names_recorded`, from its lines**, a record at a time.
pub proof fn lemma_names_recorded<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    requires
        h.kinds.len() == h.lists.2.len() && h.kinds.len() > 0 && h.kinds[0] is Load,
        forall|q: int| 0 <= q <= k && q < h.lists.2.len() ==> #[trigger] record_right(h, r, q),
    ensures
        names_recorded(h, r, k),
{
    lemma_recorded_lines(h, r, k);
    assert forall|q: int| 0 <= q <= k && q < h.lists.2.len() implies {
        &&& #[trigger] named_as(h.lists.2[q], q, h.kinds[q], kept_for(h, q))
        &&& batched_requests_in_step_graph(r.step_graph, h.steps.schema(), h.kinds[q])
        &&& counted(
            (named_run(h).param_names)(h.lists.2[q].plan),
            h.lists.2[q].args.ints,
            h.kinds[q],
        )
        &&& kind_backs_named(h.kinds[q], h.lists.2[q], r.step_graph, h.steps.schema())
    } by {
        assert(record_right(h, r, q));
    }
}

/// **`kinds_opened_to`, from its lines.**
pub proof fn lemma_kinds_opened_to<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    k: nat,
)
    requires
        forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> record_kind(#[trigger] h.kinds[q])
                == h.opened.0.spec_plans()[h.lists.2[q].plan as int].spec_plan_invocation_kind(),
    ensures
        kinds_opened_to(h, k),
{
    lemma_kinds_lines(h, k);
}

/// **`batched_requests_end_right`, from its lines.**
pub proof fn lemma_batched_requests_end_right<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    r: Run,
    k: nat,
)
    requires
        forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> ends_staged(
                r.step_graph,
                h.links,
                #[trigger] h.kinds[q],
            ) && coral_runtime_execution::session::names::rows_run(h.kinds[q]),
    ensures
        batched_requests_end_right(h, r, k),
{
    lemma_ends_lines(h, r, k);
}

/// **`batched_requests_all_give`, from its lines.**
pub proof fn lemma_rows_all_give<'a, B: Backend, K: HostKernel<B>>(
    h: SessionParts<'a, B, K>,
    k: nat,
)
    requires
        forall|q: int|
            0 <= q <= k && q < h.lists.2.len() ==> rows_fit(
                h.opened.1.keys.plans@[h.lists.2[q].plan as int].stages@,
                h.links,
                #[trigger] h.kinds[q],
            ),
    ensures
        batched_requests_all_give(h, k),
{
    lemma_all_give_lines(h, k);
}

} // verus!
