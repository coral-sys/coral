//! **The buffer parts of the one-request records**, over a call that submits nothing and over a
//! submission. The statements are in `steps`.
//!
//! A use of a buffer part is read off the record's kind and the lines of the lineage, which only
//! grow. A submission adds records of the block table, which use no buffer part, and then the token
//! record, which uses one if it runs one request alone.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::clauses::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
use super::super::steps::submit::*;
use super::super::*;
use coral_runtime_execution::session::control::{StepsToLink, OpList, LinkInputs};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::{lemma_listed_push, lemma_one_rows};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::in_session::{lemma_recorded_lines, names_recorded};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    in_session::kept_for, lemma_batched_requests_lines, named_as, batched_requests_in_step_graph,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_build_asked, lemma_submit_listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::groups::lemma_state;
use coral_runtime_execution::session::buffer_part_sources::BufferUseHistory;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::buffer_part_sources::{lemma_buffer_part_held, buffer_part_held};
use coral_collections::ragged::Ragged;
use coral_runtime_table_checks::staged_facts::record_keys::OneRequestEntry;
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::linked_steps::lemma_linked_step;
use coral_runtime_session_tables::lineage::{Lineage, LineageLog, StepSchema, StepHandle};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{
    is_chain_to, input_edge, lemma_chain_prefix, lemma_chain_unique, lemma_linked_in_turn, line,
    linked_in_turn, linked_through, new_steps, last_ok, reqs_later, step_owners_ok, shape_ok,
};
use coral_spec::model::graph::{StepGraph, StepId};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What stays
/// `inputs_whole` of one record.
pub(super) closed spec fn input_whole(kind: SubmittedAs, t: LineageLog) -> bool {
    kind matches SubmittedAs::OneRequest { last_step, .. } ==> {
        let q = line(t.steps, last_step.input.last()).req;
        &&& last_step.input.len() > 0 && last_step.input.last().0 < t.steps.len()
        &&& q is Some && t.reqs.contains_key(q->0) && t.reqs[q->0].last == Some(
            last_step.input.last(),
        )
    }
}

/// What a record found in its buffer part depends only on the records up to it, so it stays when
/// others follow.
proof fn lemma_kept_before(w: BufferUseHistory, w2: BufferUseHistory, k: int)
    requires
        0 <= k < w.uses.len(),
        w.uses.is_prefix_of(w2.uses) && w.last_steps.is_prefix_of(w2.last_steps)
            && w.last_steps.len() == w.uses.len(),
        buffer_part_kept(w, k),
    ensures
        buffer_part_kept(w2, k),
{
    let by = choose|by: (int, int)|
        {
            &&& #[trigger] buffer_part_held(w, k, by)
            &&& forall|m: int|
                by.0 <= m <= k && (#[trigger] w.uses[m]) is Some && w.uses[m]->0.req
                    == w.uses[k]->0.req ==> w.last_steps[m].input == w.last_steps[k].input
        };
    reveal(buffer_part_held);
    assert forall|m: int| 0 <= m <= k implies #[trigger] w2.uses[m] == w.uses[m] && w2.last_steps[m]
        == w.last_steps[m] by {
        assert(w.uses[m] == w2.uses.subrange(0, w.uses.len() as int)[m] && w.last_steps[m]
            == w2.last_steps.subrange(0, w.last_steps.len() as int)[m]);
    }
    assert(buffer_part_held(w2, k, by));
}

/// **The buffer parts stay right when the lineage grows**: each use reads a line that stays, and a
/// request's last input step stays once it has one.
pub(super) proof fn lemma_lines_grow(
    request_buffers: RequestBuffers,
    kinds: Seq<SubmittedAs>,
    a: LineageLog,
    b: LineageLog,
)
    requires
        request_buffers_right(request_buffers, kinds, a),
        a.steps.is_prefix_of(b.steps) && reqs_later(a, b),
    ensures
        request_buffers_right(request_buffers, kinds, b),
{
    reveal(request_buffers_right);
    reveal(inputs_whole);
    reveal(reqs_later);
    assert forall|s: StepId| s.0 < a.steps.len() implies #[trigger] line(b.steps, s) == line(
        a.steps,
        s,
    ) by {
        assert(a.steps[s.0 as int] == b.steps.subrange(0, a.steps.len() as int)[s.0 as int]);
    }
    assert(buffer_use_history(kinds, b).uses =~= buffer_use_history(kinds, a).uses) by {
        assert forall|k: int| 0 <= k < kinds.len() implies buffer_use(#[trigger] kinds[k], b, k)
            == buffer_use(kinds[k], a, k) by {}
    }
    assert(buffer_use_history(kinds, b) == buffer_use_history(kinds, a));
}

/// **The buffer parts stay right when records of the block table follow**: such a record uses no
/// buffer part.
proof fn lemma_updates_follow(
    request_buffers: RequestBuffers,
    kinds: Seq<SubmittedAs>,
    more: Seq<SubmittedAs>,
    t: LineageLog,
)
    requires
        request_buffers_right(request_buffers, kinds, t),
        forall|i: int| 0 <= i < more.len() ==> #[trigger] more[i] is Update,
    ensures
        request_buffers_right(request_buffers, kinds + more, t),
    decreases more.len(),
{
    if more.len() == 0 {
        assert(kinds + more =~= kinds);
    } else {
        let less = more.drop_last();
        assert forall|i: int| 0 <= i < less.len() implies #[trigger] less[i] is Update by {
            assert(less[i] == more[i]);
        }
        lemma_updates_follow(request_buffers, kinds, less, t);
        assert(more[more.len() - 1] is Update);
        assert(kinds + more =~= (kinds + less).push(more.last()));
        assert(request_buffers.inv()) by {
            reveal(request_buffers_right);
        }
        lemma_record_follows((request_buffers, request_buffers), kinds + less, more.last(), t);
    }
}

/// **One more record on the list** keeps the buffer parts right if its use of a buffer part is
/// written down, its request's input is whole, and, where it goes on from an earlier step, the
/// buffer part held what it reads.
pub(super) proof fn lemma_record_follows(
    request_buffers: (RequestBuffers, RequestBuffers),
    kinds: Seq<SubmittedAs>,
    kind: SubmittedAs,
    t: LineageLog,
)
    requires
        request_buffers_right(request_buffers.0, kinds, t),
        request_buffers.1.inv(),
        request_buffers.1.uses() == match buffer_use(kind, t, kinds.len() as int) {
            Some(u) => request_buffers.0.uses().push(u),
            None => request_buffers.0.uses(),
        },
        kind is OneRequest ==> kinds.len() < u64::MAX && input_whole(kind, t),
        step_fits(kind),
        kind matches SubmittedAs::OneRequest { last_step, .. } && last_step.last is Some
            ==> buffer_part_kept(buffer_use_history(kinds.push(kind), t), kinds.len() as int),
    ensures
        request_buffers_right(request_buffers.1, kinds.push(kind), t),
{
    reveal(request_buffers_right);
    let (n, all) = (kinds.len() as int, kinds.push(kind));
    let (w, w2) = (buffer_use_history(kinds, t), buffer_use_history(all, t));
    let x = buffer_use(kind, t, n);
    assert(w2.uses =~= w.uses.push(x));
    lemma_listed_push(request_buffers.0.uses(), w.uses, x);
    assert(w.uses =~= w2.uses.subrange(0, n) && w.last_steps =~= w2.last_steps.subrange(0, n));
    assert(inputs_whole(all, t)) by {
        reveal(inputs_whole);
        assert forall|k: int| 0 <= k < all.len() implies input_whole(#[trigger] all[k], t) by {
            if k < n {
                assert(all[k] == kinds[k]);
            }
        }
    }
    assert forall|k: int|
        0 <= k < all.len() && ((#[trigger] w2.uses[k]) matches Some(u)
            && u.step is Some) implies buffer_part_kept(w2, k) by {
        if k < n {
            assert(w2.uses[k] == w.uses[k]);
            assert(buffer_part_kept(w, k));
            lemma_kept_before(w, w2, k);
        }
    }
    assert forall|k: int| 0 <= k < all.len() implies step_fits(#[trigger] all[k]) by {
        if k < n {
            assert(all[k] == kinds[k]);
        }
    }
}

// ---------------------------------------------------------------- The record that takes an input
// in
/// **After the one link of a record that takes in its request's whole input, that request's last
/// input step is the record's last one.**
proof fn lemma_input_taken(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    kind: SubmittedAs,
)
    requires
        a.inv() && b.inv(),
        linked_in_turn(a, links, b, o),
        kind_matches_links(a, links, kind),
        shape_ok(a.schema(), links[0]) && a.live_ok(links[0]) && a.inputs_continue_request(
            links[0],
        ),
        kind matches SubmittedAs::OneRequest { last_step, .. } && last_step.last is None
            && last_step.input.len() > 0,
    ensures
        input_whole(kind, b.requests()),
{
    let l = links[0];
    lemma_one_rows(a, l);
    assert(b.linked(a, l, o@[0])) by {
        reveal(linked_in_turn);
        reveal(linked_through);
        let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
        assert(ls[0] == a && ls[1] == b);
    }
    assert(l.take is Input);
    let n = new_steps(a.schema(), l);
    Lineage::lemma_linked_input_last(a, b, l, o@[0]);
    lemma_linked_step(a, b, l, o@[0], n - 1);
}

// ---------------------------------------------------------------- The round
/// The input steps of a one-request record are the chain of the last of them.
spec fn input_chained(step_graph: StepGraph, g: StepSchema, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::OneRequest { last_step, .. } ==> is_chain_to(
        step_graph,
        last_step.input.last(),
        input_edge(g)->Some_0,
        last_step.input,
    )
}

/// **A record that goes on from its request's input reads the whole of it.** The link's parent on
/// the input edge took all of it in, so that parent is the request's last input step, and the
/// record's input steps are that step's chain.
proof fn lemma_input_read(a: Lineage, l: StepsToLink, b: Lineage, kind: SubmittedAs)
    requires
        a.inv(),
        shape_ok(a.schema(), l) && a.live_ok(l),
        last_ahead_of(a, l, kind),
        kind matches SubmittedAs::OneRequest { last_step, .. } && last_step.last is Some,
        a.requests().steps.is_prefix_of(b.requests().steps) && reqs_later(
            a.requests(),
            b.requests(),
        ),
    ensures
        input_whole(kind, b.requests()),
{
    lemma_one_rows(a, l);
    assert(l.take is Parent);
    let p = l.parent(a.input_parent_index(l));
    a.lemma_fits(l);
    a.lemma_live_parent(l, a.input_parent_index(l));
    a.lemma_input_last(p);
    a.lemma_chain_parents(p);
    a.lemma_lines();
    let (q, x) = (a.fact_of(p).req, a.fact_of(p).step->0);
    assert(line(a.requests().steps, x).req == Some(q) && x.0 < a.requests().steps.len()) by {
        reveal(step_owners_ok);
        assert(last_ok(a.requests(), q));
    }
    reveal(reqs_later);
    assert(line(b.requests().steps, x) == b.requests().steps.subrange(
        0,
        a.requests().steps.len() as int,
    )[x.0 as int]);
}

/// `last_step_matches_link`, for the steps that a record is noted with.
spec fn last_ahead_of(a: Lineage, l: StepsToLink, kind: SubmittedAs) -> bool {
    kind matches SubmittedAs::OneRequest { last_step, .. } ==> last_step_matches_link(
        a,
        l,
        last_step,
    )
}

/// **The buffer part of a round held what the round reads**: the table says who left what there
/// (`RequestBuffers::lemma_left`), and the records of the request since then read the same input,
/// since each reads the chain of the request's last input step.
proof fn lemma_round_kept(
    request_buffers: RequestBuffers,
    kinds: Seq<SubmittedAs>,
    kind: SubmittedAs,
    t: LineageLog,
    step_graph: StepGraph,
    g: StepSchema,
)
    requires
        request_buffers_right(request_buffers, kinds, t),
        kind matches SubmittedAs::OneRequest { last_step, buffer_part } && last_step.last is Some
            && request_buffers.has_buffer_part(
            line(t.steps, last_step.input.last()).req->0,
            buffer_part,
        ) && (last_step.back matches Some(b) ==> b.0 <= usize::MAX && request_buffers.assignment(
            buffer_part as int,
        )->0.step == Some(b.0 as usize)),
        input_whole(kind, t) && input_chained(step_graph, g, kind),
        forall|k: int| 0 <= k < kinds.len() ==> input_chained(step_graph, g, #[trigger] kinds[k]),
    ensures
        buffer_part_kept(buffer_use_history(kinds.push(kind), t), kinds.len() as int),
{
    reveal(request_buffers_right);
    reveal(inputs_whole);
    let (n, all) = (kinds.len() as int, kinds.push(kind));
    let (w0, w) = (buffer_use_history(kinds, t), buffer_use_history(all, t));
    let (last_step, buffer_part) = (kind->last_step, kind->buffer_part);
    let q = line(t.steps, last_step.input.last()).req->0;
    let by = request_buffers.lemma_left(q, buffer_part);
    let entry = request_buffers.assignment(buffer_part as int)->0;
    assert(w.uses.take(n) =~= w0.uses);
    let a = lemma_buffer_part_held(w, n, request_buffers.uses(), entry, by);
    assert forall|m: int|
        a <= m <= n && (#[trigger] w.uses[m]) is Some && w.uses[m]->0.req
            == w.uses[n]->0.req implies w.last_steps[m].input == w.last_steps[n].input by {
        reveal(buffer_part_held);
        if m < n {
            assert(all[m] == kinds[m]);
            assert(input_chained(step_graph, g, kinds[m]));
            lemma_chain_unique(
                step_graph,
                last_step.input.last(),
                input_edge(g)->Some_0,
                w.last_steps[m].input,
                last_step.input,
            );
        }
    }
    assert(buffer_part_held(w, n, (a, entry.last as int)));
}

// ---------------------------------------------------------------- The two statements
/// A call that submits nothing keeps the buffer parts right: their uses are the same records', by
/// the same lines.
pub(in crate::execution_state) proof fn lemma_quiet_request_buffers<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>)
    requires
        t.before(),
        quiet_beside(t),
    ensures
        request_buffers_right(t.new.request_buffers, t.new.kinds@, t.new.handle.steps().requests()),
{
    t.old.lemma_request_buffers_right();
    reveal(quiet_beside);
    let (a, b) = (t.old.handle.steps().requests(), t.new.handle.steps().requests());
    assert(a.steps.is_prefix_of(b.steps));
    lemma_lines_grow(t.old.request_buffers, t.old.kinds@, a, b);
}

/// What a submission says of the lineage: `s.linked` is the engine's after it, and the links only
/// added.
proof fn lemma_sent_lineage<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        t.new.handle.steps() == s.linked.steps(),
        t.old.handle.steps().inv() && s.linked.steps().inv(),
        linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens),
        kind_matches_links(t.old.handle.steps(), s.links, s.kind),
        s.links.len() > 0 && shape_ok(t.old.handle.steps().schema(), s.links[0]),
        t.old.handle.steps().live_ok(s.links[0]) && t.old.handle.steps().inputs_continue_request(
            s.links[0],
        ),
        request_buffers_right(t.old.request_buffers, t.old.kinds@, s.linked.steps().requests()),
{
    t.old.lemma_engine_right();
    t.old.lemma_request_buffers_right();
    reveal(engine_right);
    reveal(sent_links);
    reveal(sent_record);
    let (a, b) = (t.old.handle.steps(), s.linked.steps());
    t.old.handle.lemma_steps();
    s.linked.lemma_steps();
    assert(t.old.handle.available(s.links[0]));
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    lemma_lines_grow(t.old.request_buffers, t.old.kinds@, a.requests(), b.requests());
}

/// What a submission says of the list: how many of its records are on it, and the kinds noted for
/// them.
proof fn lemma_sent_kinds<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        ({
            let (k, u, n) = (t.old.kinds@.len(), s.updates(), t.new.path.view().lists.2.len());
            &&& k <= n <= k + u + 1 && (on_list(t, s) <==> n == k + u + 1) && (n == k + u + 1 ==> k
                + u < u64::MAX)
            &&& t.new.kinds@ == (t.old.kinds@ + Seq::new(u, |i: int| SubmittedAs::Update).push(
                s.kind,
            )).take(n as int)
        }),
{
    t.old.lemma_path_state_and_numbers();
    t.old.lemma_written_right();
    reveal(written_right);
    reveal(numbers_right);
    reveal(sent_links);
    reveal(sent_path);
    reveal(sent_ghosts);
    let (p0, p1) = (t.old.path.view(), t.new.path.view());
    lemma_state(p0, t.old.path.startup().served().d());
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, t.old.path.startup().served().d());
}

/// What a submission says of the buffer parts: the use that was written down, the buffer part that
/// the token record's request had, and that the step from which the record goes on has a number
/// that fits in the buffer parts' table.
proof fn lemma_sent_use<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        t.new.request_buffers.inv(),
        t.new.request_buffers.uses() == match buffer_use(
            s.kind,
            s.linked.steps().requests(),
            (t.old.kinds@.len() + s.updates()) as int,
        ) {
            Some(u) if t.new.path.view().lists.2.len() == t.old.kinds@.len() + s.updates()
                + 1 => t.old.request_buffers.uses().push(u),
            _ => t.old.request_buffers.uses(),
        },
        buffer_part_was_request_owned(t, s.kind, s.linked.steps().requests()),
        s.kind matches SubmittedAs::OneRequest { last_step, .. } ==> (last_step.back matches Some(x)
            ==> x.0 <= usize::MAX),
        step_fits(s.kind),
{
    reveal(sent_ghosts);
    assert(step_fits(s.kind) && (s.kind matches SubmittedAs::OneRequest { last_step, .. } ==> (
    last_step.back matches Some(x) ==> x.0 <= usize::MAX))) by {
        reveal(sent_record);
        lemma_build_asked(t.old.path.view(), s.g, s.at.plan as int);
        reveal(OneRequestEntry::wf);
    }
}

/// **While the session goes on, the run of the state before has every step that was linked.** Each
/// record is on its path whole, and has the names of its batched requests.
proof fn lemma_old_named<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        t.w.r.step_graph == t.old.handle.steps().step_graph(),
        t.old.path.view().next == t.old.kinds@.len(),
        names_right(t.old.session(), t.w, t.old.path.view().lists.2.len()),
        t.old.kinds@.len() == t.old.path.view().lists.2.len(),
        inputs_whole(t.old.kinds@, t.old.handle.steps().requests()),
{
    let p = t.old.path.view();
    assert(t.old.fault is None) by {
        reveal(sent_links);
    }
    assert(names_right(t.old.session(), t.w, p.lists.2.len())) by {
        reveal(ExecutionState::run_holds);
    }
    t.old.lemma_path_state_and_numbers();
    t.old.lemma_written_right();
    t.old.lemma_caught_up();
    t.old.lemma_request_buffers_right();
    assert(p.next == t.old.kinds@.len() && t.old.kinds@.len() == p.lists.2.len()) by {
        reveal(numbers_right);
        reveal(written_right);
        lemma_state(p, t.old.path.startup().served().d());
    }
    assert(t.old.ran() == t.old.handle.steps().step_graph().steps.len()) by {
        reveal(caught_up);
    }
    assert(inputs_whole(t.old.kinds@, t.old.handle.steps().requests())) by {
        reveal(request_buffers_right);
    }
    reveal(ExecutionState::is_run);
    assert(t.w.r.step_graph.steps =~= t.old.handle.steps().step_graph().steps);
}

/// **Each older one-request record reads a chain of the lineage's steps**, as its name says of the
/// run (`names_right`). While the session goes on the run has every step that was linked, and later
/// links change no chain.
proof fn lemma_older_chained<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
    ensures
        forall|k: int|
            0 <= k < t.old.kinds@.len() ==> input_chained(
                s.linked.steps().step_graph(),
                s.linked.steps().schema(),
                #[trigger] t.old.kinds@[k],
            ),
{
    let (a, b) = (t.old.handle.steps(), s.linked.steps());
    let kinds = t.old.kinds@;
    lemma_sent_lineage(t, s);
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    lemma_old_named(t, s);
    let h = t.old.session();
    assert forall|k: int| 0 <= k < kinds.len() implies input_chained(
        b.step_graph(),
        b.schema(),
        #[trigger] kinds[k],
    ) by {
        assert(names_recorded(h, t.w.r, k as nat)) by {
            reveal(names_right);
        }
        lemma_recorded_lines(h, t.w.r, k as nat);
        assert(named_as(h.lists.2[k], k, h.kinds[k], kept_for(h, k)));
        lemma_batched_requests_lines(t.w.r.step_graph, a.schema(), kinds[k]);
        if let SubmittedAs::OneRequest { last_step, .. } = kinds[k] {
            assert(last_step.input.last().0 < a.step_graph().steps.len()) by {
                reveal(inputs_whole);
                a.lemma_lines();
            }
            assert forall|i: int|
                0 <= i < a.step_graph().steps.len() implies b.step_graph().steps[i]
                == a.step_graph().steps[i] by {
                assert(a.step_graph().steps[i] == b.step_graph().steps.subrange(
                    0,
                    a.step_graph().steps.len() as int,
                )[i]);
            }
            lemma_chain_prefix(
                t.w.r.step_graph,
                b.step_graph(),
                last_step.input.last(),
                input_edge(a.schema())->Some_0,
                last_step.input,
            );
        }
    }
}

/// **A record that runs one step of a request alone.** Its buffer part held the whole input of its
/// request and the output of the step from which it goes on, and each record of the request since
/// then reads that input.
proof fn lemma_round_submit_request_buffers<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, ups: Seq<SubmittedAs>)
    requires
        t.before(),
        submitted(t, s),
        batched_requests_in_step_graph(
            s.linked.steps().step_graph(),
            s.linked.steps().schema(),
            s.kind,
        ),
        s.kind matches SubmittedAs::OneRequest { last_step, .. } && last_step.last is Some,
        forall|i: int| 0 <= i < ups.len() ==> #[trigger] ups[i] is Update,
        request_buffers_right(
            t.old.request_buffers,
            t.old.kinds@ + ups,
            s.linked.steps().requests(),
        ),
    ensures
        input_whole(s.kind, s.linked.steps().requests()),
        buffer_part_kept(
            buffer_use_history((t.old.kinds@ + ups).push(s.kind), s.linked.steps().requests()),
            (t.old.kinds@ + ups).len() as int,
        ),
{
    let (a, b, kinds) = (t.old.handle.steps(), s.linked.steps(), t.old.kinds@ + ups);
    lemma_sent_lineage(t, s);
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    lemma_input_read(a, s.links[0], b, s.kind);
    lemma_batched_requests_lines(b.step_graph(), b.schema(), s.kind);
    lemma_older_chained(t, s);
    assert forall|k: int| 0 <= k < kinds.len() implies input_chained(
        b.step_graph(),
        b.schema(),
        #[trigger] kinds[k],
    ) by {
        if k < t.old.kinds@.len() {
            assert(kinds[k] == t.old.kinds@[k]);
        } else {
            assert(kinds[k] == ups[k - t.old.kinds@.len()]);
        }
    }
    lemma_sent_use(t, s);
    lemma_round_kept(
        t.old.request_buffers,
        kinds,
        s.kind,
        b.requests(),
        b.step_graph(),
        b.schema(),
    );
}

/// The use of the buffer part is the token record's, also if the record failed.
pub(in crate::execution_state) proof fn lemma_submit_request_buffers<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>)
    requires
        t.before(),
        submitted(t, s),
        batched_requests_in_step_graph(
            s.linked.steps().step_graph(),
            s.linked.steps().schema(),
            s.kind,
        ),
    ensures
        request_buffers_right(t.new.request_buffers, t.new.kinds@, t.new.handle.steps().requests()),
{
    lemma_sent_lineage(t, s);
    lemma_sent_kinds(t, s);
    let (a, b) = (t.old.handle.steps(), s.linked.steps());
    let (k, u, n) = (t.old.kinds@.len(), s.updates(), t.new.path.view().lists.2.len());
    let ups = Seq::new(u, |i: int| SubmittedAs::Update);
    let all = t.old.kinds@ + ups.push(s.kind);
    lemma_sent_use(t, s);
    if n == k + u + 1 {
        let before = t.old.kinds@ + ups;
        lemma_updates_follow(t.old.request_buffers, t.old.kinds@, ups, b.requests());
        assert(t.new.kinds@ =~= before.push(s.kind));
        if let SubmittedAs::OneRequest { last_step, .. } = s.kind {
            if last_step.last is None {
                lemma_batched_requests_lines(b.step_graph(), b.schema(), s.kind);
                lemma_input_taken(a, s.links, b, s.tokens, s.kind);
            } else {
                lemma_round_submit_request_buffers(t, s, ups);
            }
        }
        lemma_record_follows(
            (t.old.request_buffers, t.new.request_buffers),
            before,
            s.kind,
            b.requests(),
        );
    } else {
        let some = ups.take(n - k);
        assert(t.new.kinds@ =~= t.old.kinds@ + some);
        lemma_updates_follow(t.old.request_buffers, t.old.kinds@, some, b.requests());
        reveal(request_buffers_right);
    }
}

} // verus!
