//! What the lists of readouts say of the run: each output written down came from a host read
//! (`emitted_right`), and each output that a record owes, or that waits for its delivery, is of the
//! step and request for which it was noted (`outputs_right`).
#[cfg(verus_keep_ghost)]
use crate::session::backed::{fact_of_plan, Returned};
#[cfg(verus_keep_ghost)]
use crate::session::control::deliver::candidates::{
    readout_proved, lemma_no_value_later, reads_no_value, SeenOutputs,
};
#[cfg(verus_keep_ghost)]
use crate::session::control::deliver::grows::lemma_readout_proved_later;
#[cfg(verus_keep_ghost)]
use crate::session::control::deliver::{Readout, StepNote};
#[cfg(verus_keep_ghost)]
use crate::session::host_read::{listed_read, row_grew};
#[cfg(verus_keep_ghost)]
use crate::session::names::SubmittedAs;
#[cfg(verus_keep_ghost)]
use crate::session::session_run::SessionParts;
#[cfg(verus_keep_ghost)]
use crate::session::step_records::steps_in_turn;
#[cfg(verus_keep_ghost)]
use super::Readouts;
#[cfg(verus_keep_ghost)]
use super::counted::{compared_right, counts_seen, lemma_seen_later};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_picks::{output_count_before, gives, output_step};
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::record::kept::LoggedHostRead;
#[cfg(verus_keep_ghost)]
use coral_runtime_runner::runner::sides::Sides;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_parents_known_prefix, parents_known};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::step_rule::{
    emitted_at, records_extend, requests_kept, run_extends, same_inputs, same_request,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::{feed_parent, Served};
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::{StageId, StepId, ValueId};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::DeviceId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::{in_invocation, Emission};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What was written down
/// Output `i` of a record that was submitted as `kind` is of step `s`. For a record of tokens this
/// is the step of the output with that number, which is the `j`-th of batched request `x`; for a
/// record of one request, its one step.
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn output_place(kind: SubmittedAs, i: int, s: StepId) -> bool {
    match kind {
        SubmittedAs::Tokens(b) => exists|x: int, j: int| #[trigger]
            gives(b, x, j) && output_count_before(b, x) + j == i && s == output_step(b, x, j),
        SubmittedAs::OneRequest { last_step: rows, .. } => i == 0 && rows.last == Some(s),
        _ => false,
    }
}

/// The bytes that the host read `x` returned.
// verus-lint: allow(bytes): the bytes a host read returned, as `HostWorkEntry` keeps them
// verus-lint: allow(no-new-open-spec): the checked execution, in another crate, unfolds it
pub open spec fn read_bytes<B: Backend>(s: Sides<B>, x: LoggedHostRead) -> Seq<u8> {
    s.hosts()[x.j as int].ran()[x.n as int]->Read_bytes
}

/// **Emission `e` is output `o.i` of the host read `q` of the list.** The read is of `e`'s record
/// and is the unit that the plan has for its exit fact `e.via`, which hands the rule's output node
/// to the host. `o.t` holds the rows of the bytes that the read returned, `e.out` is what row `o.i`
/// of them decodes to and is not empty, and the step of `e` is the one that this row stands for in
/// the record. (`o.b`, `o.load` and `o.at` have no meaning here.) That the row's index word in
/// memory names the same step is shown with the names, from the bytes that the record was given.
#[verifier::opaque]
pub open spec fn emitted_from<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    e: Emission,
    q: int,
    o: Returned,
) -> bool {
    let (x, k) = (p.lists.1[q], e.invocation as int);
    &&& 0 <= q < p.lists.1.len() && listed_read(p.sides, x) && x.at == e.read && e.read.step
        == e.invocation && e.read.local == 0
    &&& k < p.kinds.len() && k < w.r.invocations.len() && e.value.node == p.links.output
        && output_place(p.kinds[k], o.output_index, e.value.step)
    &&& fact_of_plan(w.sem.codecs, w.d, w.r, k, p.links.output, o) && o.output_fact.exit == e.via
        && o.output_fact.unit
        == e.read.unit
    // The only place where the record's plan hands outputs over, as it was opened.
    &&& p.opened.0.spec_plans()[w.r.invocations[k].plan as int].spec_output() == Some(o.output_fact)
    &&& p.sides.hosts()[x.j as int].host() == DeviceId(o.output_fact.host as nat)
    &&& 0 <= o.output_index < o.tensor.shape[0] && o.tensor.row(o.output_index).meaning(
        w.sem.codecs,
    ) == Some(e.out) && e.out.len() > 0
    &&& o.output_fact.at + o.tensor.bytes.len() <= read_bytes(p.sides, x).len() && o.tensor.bytes
        == read_bytes(p.sides, x).subrange(
        o.output_fact.at as int,
        o.output_fact.at + o.tensor.bytes.len(),
    )
}

/// **Every output of `p.emitted` is of a record that was collected, and came from a host read of
/// the list** (`emitted_from`). `collected`: the number of the first record that was not collected.
/// It also says that the devices were seen to have decided alike for each collected record
/// (`compared_right`).
#[verifier::opaque]
pub open spec fn emitted_right<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    collected: nat,
) -> bool {
    &&& compared_right(p, w, collected)
    &&& forall|i: int|
        0 <= i < p.emitted.len() ==> (#[trigger] p.emitted[i]).invocation < collected && exists|
            q: int,
            o: Returned,
        |
            emitted_from(p, w, p.emitted[i], q, o)
}

/// `emitted_right` is preserved if one output of a collected record is written down as its host
/// read gave it.
pub(crate) proof fn lemma_emitted_more<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    collected: nat,
    more: nat,
    e: Emission,
    q: int,
    o: Returned,
)
    requires
        emitted_right(p, w, collected),
        collected <= more,
        compared_right(p, w, more),
        e.invocation < more,
        emitted_from(p, w, e, q, o),
    ensures
        emitted_right(SessionParts { emitted: p.emitted.push(e), ..p }, w, more),
{
    reveal(emitted_right);
    reveal(compared_right);
    let p2 = SessionParts { emitted: p.emitted.push(e), ..p };
    assert(compared_right(p2, w, more)) by {
        assert forall|k: int| 0 <= k < more implies #[trigger] counts_seen(p2, w, k) by {
            assert(counts_seen(p, w, k));
            lemma_seen_later(p, p2, w, w, k);
        }
    }
    assert forall|i: int| 0 <= i < p2.emitted.len() implies (#[trigger] p2.emitted[i]).invocation
        < more && exists|q: int, o: Returned| emitted_from(p2, w, p2.emitted[i], q, o) by {
        let x = p2.emitted[i];
        let (q1, o1) = if i < p.emitted.len() {
            assert(x == p.emitted[i]);
            choose|q: int, o: Returned| emitted_from(p, w, p.emitted[i], q, o)
        } else {
            (q, o)
        };
        assert(emitted_from(p, w, x, q1, o1));
        assert(emitted_from(p2, w, x, q1, o1)) by {
            reveal(emitted_from);
        }
    }
}

/// **What was written down stays right** for a longer session and another run: with more host reads
/// on the list, longer logs, more records, and a run whose records up to there have the same plans.
/// The bytes of a read never change, since the work of a host only grows.
pub proof fn lemma_emitted_later<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    p2: SessionParts<'a, B, K>,
    w: Served,
    w2: Served,
    collected: nat,
    more: nat,
)
    requires
        emitted_right(p, w, collected),
        collected <= more,
        p2.emitted == p.emitted && p2.links.output == p.links.output && p2.opened == p.opened,
        // Of the records that were collected since.
        collected < more ==> more <= w2.r.invocations.len(),
        forall|k: int| collected <= k < more ==> #[trigger] counts_seen(p2, w2, k),
        p.kinds.is_prefix_of(p2.kinds) && p.lists.1.is_prefix_of(p2.lists.1),
        p2.sides.hosts().len() == p.sides.hosts().len(),
        forall|j: int| 0 <= j < p.sides.hosts().len() ==> #[trigger] row_grew(p.sides, p2.sides, j),
        w2.d == w.d && w2.sem.codecs == w.sem.codecs,
        w.r.invocations.len() <= w2.r.invocations.len(),
        forall|k: int|
            0 <= k < w.r.invocations.len() ==> (#[trigger] w2.r.invocations[k]).plan
                == w.r.invocations[k].plan,
    ensures
        emitted_right(p2, w2, more),
{
    reveal(emitted_right);
    reveal(compared_right);
    assert forall|k: int| 0 <= k < more implies #[trigger] counts_seen(p2, w2, k) by {
        if k < collected {
            assert(counts_seen(p, w, k));
            lemma_seen_later(p, p2, w, w2, k);
        }
    }
    assert forall|i: int| 0 <= i < p2.emitted.len() implies (#[trigger] p2.emitted[i]).invocation
        < more && exists|q: int, o: Returned| emitted_from(p2, w2, p2.emitted[i], q, o) by {
        let e = p.emitted[i];
        let (q, o) = choose|q: int, o: Returned| emitted_from(p, w, p.emitted[i], q, o);
        assert(emitted_from(p, w, e, q, o));
        assert(emitted_from(p2, w2, e, q, o)) by {
            reveal(emitted_from);
            reveal(listed_read);
            let x = p.lists.1[q];
            assert(p2.lists.1[q] == x);
            assert(row_grew(p.sides, p2.sides, x.j as int));
            assert(p2.kinds[e.invocation as int] == p.kinds[e.invocation as int]);
            assert(w2.r.invocations[e.invocation as int].plan
                == w.r.invocations[e.invocation as int].plan);
        }
    }
}

/// Control: an empty output that is written down is refused.
proof fn lemma_empty_output_refused<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    collected: nat,
    i: int,
)
    requires
        0 <= i < p.emitted.len() && p.emitted[i].out.len() == 0,
    ensures
        !emitted_right(p, w, collected),
{
    reveal(emitted_right);
    reveal(emitted_from);
}

/// Control: an output that names no host read of the list is refused.
proof fn lemma_unread_output_refused<'a, B: Backend, K: HostKernel<B>>(
    p: SessionParts<'a, B, K>,
    w: Served,
    collected: nat,
    i: int,
)
    requires
        0 <= i < p.emitted.len(),
        forall|q: int|
            0 <= q < p.lists.1.len() ==> (#[trigger] p.lists.1[q]).at != p.emitted[i].read,
    ensures
        !emitted_right(p, w, collected),
{
    reveal(emitted_right);
    let e = p.emitted[i];
    if emitted_right(p, w, collected) {
        let (q, o) = choose|q: int, o: Returned| emitted_from(p, w, e, q, o);
        assert(emitted_from(p, w, e, q, o));
        reveal(emitted_from);
        assert(p.lists.1[q].at == e.read);
    }
}

// ---------------------------------------------------------------- What is owed, and what waits
/// Step `x` was noted, when its record was submitted, as it is in the run: all that
/// `readout_proved` says of an output except the output itself. So only the output is missing until
/// it is read back.
#[verifier::opaque]
pub open spec fn noted(v: SeenOutputs, x: StepNote, record: nat) -> bool {
    let (r, s) = (v.served.r, StepId(x.step as nat));
    let id = ValueId { step: s, node: v.links.input_node };
    &&& s.0 < r.step_graph.steps.len() && r.step_graph.steps[s.0 as int].stage == StageId(
        x.stage as nat,
    )
    &&& parents_known(r.step_graph, v.schema, s, x.parents@) && reads_no_value(
        r.step_graph,
        v.links,
        s,
    )
    &&& v.served.m.contains_key(x.req) && v.served.m[x.req].own.contains(s)
    &&& x.is_first_output ==> s == StepId(v.served.m[x.req].first_out)
        && r.step_graph.steps[s.0 as int].stage == v.links.first_stage
    &&& match x.fed {
        // For a step whose token was only on the GPU, `t` is a placeholder, as in `readout_proved`.
        Some(t) => r.engine_fed.contains(id) && r.ingress.contains_key(id) && t@.meaning(
            v.served.sem.codecs,
        ) == Some(r.ingress[id]),
        None => !r.engine_fed.contains(id),
    }
    &&& in_invocation(r, record as int, s)
}

/// **The outputs are the run's**: the records take its steps in turn, each output owed was noted
/// right, and each output that waits for its delivery was read back from its own step and record
/// (`readout_proved`, which includes the entry written down for it). `deliver` relies on the last.
///
/// Nothing is said of whether the request is over: a stop token may end one while its next output
/// already waits.
#[verifier::opaque]
pub open spec fn outputs_right(x: Readouts, v: SeenOutputs) -> bool {
    &&& steps_in_turn(v.served.r)
    &&& forall|k: int|
        0 <= k < x.owed().len() ==> noted(
            v,
            (#[trigger] x.owed()[k]).note,
            x.owed()[k].record as nat,
        )
    &&& forall|i: int| 0 <= i < x.ready().len() ==> readout_proved(v, #[trigger] x.ready()[i])
}

/// **An output that is read back is of the step for which it was noted.**
pub proof fn lemma_comes_back(v: SeenOutputs, x: Readout)
    requires
        noted(v, x.note, x.invocation.0 as nat),
        emitted_at(
            v.served.sem,
            v.served.r,
            x.invocation.0 as nat,
            StepId(x.note.step as nat),
            v.links.output,
            x.out@,
        ),
        x.out@.wf(),
    ensures
        readout_proved(v, x),
{
    reveal(noted);
    reveal(readout_proved);
}

/// What was noted of a step stays true when the run grows and the requests keep their steps.
proof fn lemma_noted_later(v: SeenOutputs, w2: Served, x: StepNote, record: nat)
    requires
        noted(v, x, record),
        w2.sem == v.served.sem,
        run_extends(v.served.r, w2.r),
        requests_kept(v.served.m, w2.m),
    ensures
        noted(SeenOutputs { served: w2, links: v.links, schema: v.schema }, x, record),
{
    let (r, r2, s) = (v.served.r, w2.r, StepId(x.step as nat));
    let id = ValueId { step: s, node: v.links.input_node };
    reveal(noted);
    reveal(run_extends);
    reveal(records_extend);
    reveal(same_inputs);
    reveal(requests_kept);
    assert(same_request(w2.m[x.req], v.served.m[x.req]));
    assert(r2.step_graph.steps[s.0 as int] == r.step_graph.steps[s.0 as int]);
    lemma_parents_known_prefix(r.step_graph, r2.step_graph, v.schema, s, x.parents@);
    lemma_no_value_later(r.step_graph, r2.step_graph, v.links, s);
    assert(r.ingress.contains_key(id) == r2.ingress.contains_key(id));
    assert(r.engine_fed.contains(id) == r2.engine_fed.contains(id));
    assert(r2.invocations[record as int].steps == r.invocations[record as int].steps);
}

/// **The outputs stay right** when the run grows and the requests keep their steps. The caller has
/// to show that the longer run takes its steps in turn.
pub proof fn lemma_outputs_later(x: Readouts, v: SeenOutputs, w2: Served)
    requires
        outputs_right(x, v),
        steps_in_turn(w2.r),
        w2.sem == v.served.sem,
        run_extends(v.served.r, w2.r),
        requests_kept(v.served.m, w2.m),
    ensures
        outputs_right(x, SeenOutputs { served: w2, links: v.links, schema: v.schema }),
{
    reveal(outputs_right);
    let v2 = SeenOutputs { served: w2, links: v.links, schema: v.schema };
    assert forall|k: int| 0 <= k < x.owed().len() implies noted(
        v2,
        (#[trigger] x.owed()[k]).note,
        x.owed()[k].record as nat,
    ) by {
        lemma_noted_later(v, w2, x.owed()[k].note, x.owed()[k].record as nat);
    }
    assert forall|i: int| 0 <= i < x.ready().len() implies readout_proved(
        v2,
        #[trigger] x.ready()[i],
    ) by {
        lemma_readout_proved_later(v, w2, x.ready()[i]);
    }
}

/// Control: an output owed under another request than that of its step is refused.
proof fn lemma_other_request_refused(x: Readouts, v: SeenOutputs, k: int)
    requires
        0 <= k < x.owed().len(),
        v.served.m.contains_key(x.owed()[k].note.req)
            ==> !v.served.m[x.owed()[k].note.req].own.contains(
            StepId(x.owed()[k].note.step as nat),
        ),
    ensures
        !outputs_right(x, v),
{
    reveal(outputs_right);
    reveal(noted);
}

/// Control: an output that waits but that no record wrote down is refused.
proof fn lemma_unwritten_ready_refused(x: Readouts, v: SeenOutputs, i: int)
    requires
        0 <= i < x.ready().len(),
        forall|e: int|
            0 <= e < v.served.r.emitted.len() ==> (#[trigger] v.served.r.emitted[e]).value.step.0
                != x.ready()[i].note.step,
    ensures
        !outputs_right(x, v),
{
    reveal(outputs_right);
    let y = x.ready()[i];
    if readout_proved(v, y) {
        reveal(readout_proved);
        reveal(emitted_at);
        let s = StepId(y.note.step as nat);
        let e = choose|e: int|
            0 <= e < v.served.r.emitted.len() && (#[trigger] v.served.r.emitted[e]).invocation
                == y.invocation.0 as nat && v.served.r.emitted[e].value == (ValueId {
                step: s,
                node: v.links.output,
            }) && y.out@.meaning(v.served.sem.codecs) == Some(v.served.r.emitted[e].out);
        assert(v.served.r.emitted[e].value.step == s);
    }
}

} // verus!
