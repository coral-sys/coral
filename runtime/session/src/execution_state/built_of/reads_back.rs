//! **What came back to a session between two calls, read from the whole invariant**
//! (`ExecutionParts::holds`), for a proof in another crate: the host reads, the outputs that were
//! written down and those that wait. Other files of this folder build a clause from its lines; this
//! one goes from the whole to its lines.
//!
//! Each lemma speaks of a run of the parts, and `holds` says that there is one
//! (`ExecutionParts::lemma_holds`).
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::reads::{output_at, ready_line};
use super::*;
use coral_runtime_execution::session::backed::Returned;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::deliver::candidates::readout_proved;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::host_read::listed_read;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_path;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::run_half::lemma_path_holds_run;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::emit::emitted_from;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::readouts::{
    lemma_ready_collected, lemma_written_in_turn, lemma_written_once,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::rules::logs_ordered::lemma_session_logs_ordered;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::session_run::lemma_records_are;
use coral_plan_verifier::output_fact::OutputFact;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::output_fact_ok;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::emitted_at;
use coral_spec::model::value::{TensorCodec, TensorDataV};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::StepId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{word_width, DeviceId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{exit_of, logs_ordered};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::Served;

verus! {

impl<O: OpList, R: StepRule<O>, P: PageReusePolicy, B: Backend, K: HostKernel<B>, W> ExecutionParts<
    O,
    R,
    P,
    B,
    K,
    W,
> {
    /// **What a run of the parts shares with them**: the deployment and the meaning, the outputs
    /// written down, the records as they were submitted, and the logs, in which the events of a row
    /// are in order.
    pub proof fn lemma_run_says(self, w: Served)
        requires
            self.holds(),
            self.is_run(w),
        ensures
            w.d == self.startup.d && w.sem == sem_of(self.startup.pe) && w.r.emitted
                == self.own.ghost_readouts().emitted,
            path_state(self.path, w.d),
            w.r.invocations.len() == self.path.lists.2.len(),
            forall|k: int|
                0 <= k < w.r.invocations.len() ==> (#[trigger] w.r.invocations[k]).plan
                    == self.path.lists.2[k].plan && w.r.invocations[k].args
                    == self.path.lists.2[k].args,
            self.path.sides.logs_are(w.r.logs) && logs_ordered(w.r),
    {
        self.own.lemma_reads();
        assert(self.run_holds(w));
        assert(path_holds(self.path, w.d, w.r));
        lemma_path(self.path, w.d, w.r);
        lemma_records_are(self.path.lists.2, w.r);
        let steps = self.handle.steps();
        assert(self.handle.inv() && self.ran() <= steps.step_graph().steps.len()
            && steps.no_group_crosses(self.ran())) by {
            reveal(engine_right);
        }
        self.handle.lemma_steps();
        assert(w.r.step_graph.steps.is_prefix_of(steps.step_graph().steps)
            && w.r.step_graph.steps.len() == self.ran() && w.r.step_graph.group
            == steps.step_graph().group);
        lemma_path_holds_run(self.path, w.d, w.r, &steps);
        lemma_session_logs_ordered(&self.path.sides, &steps, w.d, w.r);
    }

    /// **A session with nothing in flight**: every record was submitted whole, seen finished and
    /// collected, and no outbox waits to be read.
    pub proof fn lemma_at_rest(self)
        requires
            self.holds() && !self.stopped,
            self.own.ghost_readouts().flights.len() == 0,
        ensures
            self.path.sides.live() && self.path.landed.len() == 0,
            self.path.finished_records == self.own.ghost_readouts().collected && self.path.next
                == self.own.ghost_readouts().collected,
            self.path.lists.0.len() == self.path.next && self.path.lists.2.len() == self.path.next
                && self.kinds.len() == self.path.next,
    {
        self.own.lemma_reads();
        coral_runtime_execution::session::path::groups::lemma_state(self.path, self.startup.d);
        reveal(numbers_right);
        reveal(written_right);
    }

    /// **What output `i` rests on, as it was written down**: host read `x.0` of the list, of the
    /// output's own record, which returned it as row `x.3` of the tensor `x.2`, at the plan's
    /// output fact `x.1`.
    pub proof fn lemma_emission_says(self, w: Served, i: int) -> (x: (
        int,
        OutputFact,
        TensorDataV,
        int,
    ))
        requires
            self.holds(),
            self.is_run(w),
            0 <= i < self.own.ghost_readouts().emitted.len(),
        ensures
            ({
                let (q, f, t, row) = x;
                let e = self.own.ghost_readouts().emitted[i];
                let s = self.path.sides;
                let y = self.path.lists.1[q];
                let k = e.invocation as int;
                let l = R::links(self.startup.rule.words());
                let bytes = s.hosts()[y.j as int].ran()[y.n as int]->Read_bytes;
                &&& e.invocation < self.own.ghost_readouts().collected
                &&& 0 <= q < self.path.lists.1.len() && listed_read(s, y) && y.at == e.read
                    && e.read.step == e.invocation && e.read.local == 0
                &&& k < self.kinds.len() && k < w.r.invocations.len() && e.value.node == l.output
                    && output_at(self.kinds[k], row, e.value.step)
                &&& output_fact_ok(w.d, w.r.invocations[k].plan as nat, l.output, f) && f.exit
                    == e.via && f.unit == e.read.unit
                &&& t.codec matches TensorCodec::Int(c) && decodes_word(
                    w.sem.codecs,
                    exit_of(w.d, w.r, k)[f.exit as int]->Stores_view.codec,
                    c.den(),
                ) && f.width == word_width(c.den())
                &&& t.shape.len() == 2 && t.shape[1] == f.n && t.wf()
                &&& s.hosts()[y.j as int].host() == DeviceId(f.host as nat)
                &&& 0 <= row < t.shape[0] && t.row(row).meaning(w.sem.codecs) == Some(e.out)
                    && e.out.len() > 0
                &&& f.at + t.bytes.len() <= bytes.len() && t.bytes == bytes.subrange(
                    f.at as int,
                    f.at + t.bytes.len(),
                )
            }),
    {
        self.own.lemma_reads();
        assert(self.run_holds(w));
        let p = self.producer_session_parts();
        assert(p.emitted == self.own.ghost_readouts().emitted);
        assert(self.emitted_right(w));
        assert(coral_runtime_execution::session::readouts::emit::emitted_right(
            p,
            w,
            self.own.reads.collected(),
        ));
        reveal(coral_runtime_execution::session::readouts::emit::emitted_right);
        let e = p.emitted[i];
        assert(e.invocation < self.own.reads.collected());
        assert(exists|q: int, o: Returned| emitted_from(p, w, e, q, o));
        let (q, o) = choose|q: int, o: Returned| emitted_from(p, w, e, q, o);
        reveal(emitted_from);
        (q, o.output_fact, o.tensor, o.output_index)
    }

    /// **No output is written down twice.**
    pub proof fn lemma_emitted_apart(self)
        requires
            self.holds(),
        ensures
            forall|i: int, j: int|
                0 <= i < self.own.ghost_readouts().emitted.len() && 0 <= j
                    < self.own.ghost_readouts().emitted.len() && (
                #[trigger] self.own.ghost_readouts().emitted[i]).value == (
                #[trigger] self.own.ghost_readouts().emitted[j]).value ==> i == j,
    {
        self.own.lemma_reads();
        lemma_written_once(self.own.reads);
    }

    /// **The outputs are in the order of their records.**
    pub proof fn lemma_emitted_in_turn(self)
        requires
            self.holds(),
        ensures
            forall|i: int, j: int|
                0 <= i < j < self.own.ghost_readouts().emitted.len() ==> (
                #[trigger] self.own.ghost_readouts().emitted[i]).invocation <= (
                #[trigger] self.own.ghost_readouts().emitted[j]).invocation,
    {
        self.own.lemma_reads();
        lemma_written_in_turn(self.own.reads);
    }

    /// **An output that waits for its delivery was written down**: its record's entry for its step
    /// has the number that its bytes mean.
    pub proof fn lemma_ready_emitted(self, w: Served, i: int)
        requires
            self.holds(),
            self.is_run(w),
            0 <= i < self.own.ghost_readouts().ready.len(),
        ensures
            ({
                let x = self.own.ghost_readouts().ready[i];
                &&& x.record < self.own.ghost_readouts().collected && x.out.wf()
                &&& emitted_at(
                    w.sem,
                    w.r,
                    x.record as nat,
                    StepId(x.note.step as nat),
                    R::links(self.startup.rule.words()).output,
                    x.out,
                )
            }),
    {
        self.own.lemma_reads();
        assert(self.run_holds(w));
        let x = self.own.reads;
        lemma_ready_collected(x, i);
        assert(self.own.ghost_readouts().ready[i] == ready_line(x.numbers()[i], x.ready()[i]));
        // The outputs are said of the stitched run, whose record of what was put out is the run's
        // own.
        let seen = SeenOutputs {
            served: stitched(w, self.links(), self.later),
            links: self.links(),
            schema: self.handle.steps().schema(),
        };
        assert(readout_proved(seen, x.ready()[i])) by {
            reveal(outputs_right);
        }
        reveal(readout_proved);
        reveal(emitted_at);
    }
}

/// **A later state of a session begins with the outputs that an earlier one had written down**, in
/// the same order.
pub proof fn lemma_grew_emitted<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(new: ExecutionState<'a, P, L, R, F, B, K, W>, old: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        new.grew(&old),
    ensures
        parts_of(old).own.ghost_readouts().emitted.is_prefix_of(
            parts_of(new).own.ghost_readouts().emitted,
        ),
{
    parts_of(old).own.lemma_reads();
    parts_of(new).own.lemma_reads();
}

} // verus!
