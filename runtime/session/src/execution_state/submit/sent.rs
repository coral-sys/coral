//! **What a submission did, part by part** (`steps::submit::submitted`), from the contracts of the
//! calls that `send` makes: the links (`EngineHandle::record_batched_requests`), the path's answer
//! (`submit_gives`), and what the session noted. One lemma is one part.
//!
//! | Lemma | Part | Read of |
//! | --- | --- | --- |
//! | `lemma_links_sent` | `sent_links` | `can_send`, `linked_as` |
//! | `lemma_record_sent` | `sent_record` | `judged_right`, `env_ahead`, and `cells::lemma_cells_sent` |
//! | `lemma_path_sent` | `sent_path` | `answered` |
//! | `lemma_notes_sent` | `sent_notes` | `notes_as`, `places_held`, what `note_sent` gives |
//! | `lemma_ghosts_sent` | `sent_ghosts` | `answered`, `buffer_part_right` |
//! | `lemma_begins_sent` | `sent_begins` | `notes_as`, `no_first_output_missing` |
use super::super::*;
#[cfg(verus_keep_ghost)]
use super::unread::lemma_feed_linked;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_group::all_runs;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::names::{
    kept_there::lemma_kept_rows_named, rows_named, step_across::lemma_names_over,
};
use coral_runtime_table_checks::batch::Batch;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::written::block::env_grows;
#[cfg(verus_keep_ghost)]
use {
    super::block::{batch_as, Judged},
    super::cells::*,
    super::super::preempt::{may_resume, runs_right, delivered_matches_outputs, GhostResumptions},
    super::notes::*,
    super::parts::*,
    super::ready::{as_lent, ReadyInvocation},
    super::super::clauses::*,
    super::super::names::{AddedSteps, StepName},
    super::super::steps::quiet::engine_and_pages_same,
    super::super::steps::run::SessionTransition,
    super::super::steps::submit::*,
    coral_runtime_execution::session::control::deliver::StepNote,
    coral_runtime_execution::session::control::deliver::places::{
        each_placed, note_reqs, places_cover,
    },
    coral_runtime_execution::session::control::rows::{
        lemma_next_first, lemma_next_lines, lemma_numbers_at, lemma_steps_chain, lemma_steps_req,
        link_ready, next_are, steps_are, InvocationPart, BatchedRequestNumbers,
        BatchedRequestSteps,
    },
    coral_runtime_execution::session::control::{
        apart_rows::{lemma_links_next, links_next, taken_by},
        taken::cells_of,
    },
    coral_runtime_execution::session::control::writes::lemma_last_rows,
    coral_runtime_execution::session::control::writes::{links_of, ready, steps_before_request},
    coral_runtime_execution::session::control::{
        lemma_one_rows, last_step_of_link, runs_one, table_order, OpList,
    },
    coral_runtime_output_streams::emit::Emitter,
    coral_runtime_table_checks::frame_names::last_step::OneRequestInvocation,
    coral_runtime_request_state::request_cells::copy_conflicts::requests_conflict_free,
    coral_runtime_execution::session::leaves_given::leaf_value_rules,
    coral_runtime_execution::session::names::staged::gives_as,
    coral_runtime_execution::session::path::PathFault,
    coral_runtime_execution::session::path::calls::{TokenInvocationTarget, InvocationSteps},
    coral_runtime_execution::session::path::calls::given::{
        lemma_build_sends, lemma_submit_listed, lemma_submit_result_matches_list,
    },
    coral_runtime_execution::session::path::calls::submit_gives,
    coral_runtime_execution::session::path::{groups::lemma_state, view::PathTables},
    coral_runtime_execution::session::readouts::notes::owed_reqs,
    coral_runtime_execution::session::request_table::{is_first_out, table_next},
    coral_runtime_execution::session::steps_took::lemma_ran,
    coral_runtime_execution::session::steps_took::{steps_ran, took_next},
    coral_collections::ragged::Ragged,
    coral_runtime_table_checks::staged_facts::record_check::block_checked,
    coral_runtime_table_checks::staged_facts::record_group::{
        judged_for, step_checked, CheckedStepInvocations, CheckedStep,
    },
    coral_runtime_table_checks::staged_facts::record_keys::InvocationKeys,
    coral_runtime_session_tables::lineage::{
        first_out_ok, input_edge, lemma_first_ends, line, linked_in_turn, linked_through, may_link,
        new_steps, record_below, batched_request_made, links_compatible, shape_ok, Lineage,
        StepsToLink, StepHandle,
    },
    coral_runtime_session_tables::lineage::{
        lemma_fact_through, lemma_linked_in_turn, lemma_new_names,
    },
    coral_runtime_session_tables::origins::padded,
    coral_spec::model::graph::StepId,
    vstd::multiset::Multiset,
};
#[cfg(verus_keep_ghost)]
use coral_spec::serving::request::ReqId;
#[cfg(verus_keep_ghost)]
use super::super::steps::told_rows::{asked_ahead, one_step_at_most};
use vstd::prelude::*;

verus! {

/// **The batched requests are linked** (`EngineHandle::record_batched_requests`), and `s` has what
/// the submission has in hand.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn linked_as<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    v: ReadyInvocation<'_, '_>,
    s: Sending<'t, L::Ops, R>,
) -> bool {
    let (h, l, xs, j) = (was.handle, s.linked, v.x.requests@, v.judged@);
    let n = h.steps().step_graph().steps.len();
    &&& h.pages().apart_from(s.taken)
    &&& s.links == links_of(v.parts@) && s.taken == j.taken && s.c == v.c && s.g == j.g && s.kind
        == j.kind && s.at.plan == v.plan
    &&& s.at.steps@.steps == j.g.keys.steps() && s.at.steps@.names == names_told(
        was,
        links_of(v.parts@),
        j.kind,
        *j.g.keys,
    )
    &&& l.inv() && l.same_except_records(h) && l.chain_stores() == h.chain_stores()
    &&& l.taken() == padded(
        h.taken(),
        (was.path.view().next + all_runs(v.c.updates()).len()) as int,
        cells_of(h.chain_stores()),
    ).push(s.taken) && !s.taken.is_copy
    &&& l.steps().step_graph().steps.len() == n + steps_before_request(
        xs,
        n as int,
        xs.len() as int,
    )
    &&& linked_in_turn(h.steps(), s.links, l.steps(), s.tokens) && s.tokens@.len() == v.parts@.len()
    &&& forall|i: int|
        0 <= i < v.parts@.len() ==> (#[trigger] s.tokens@[i]).len() >= 1 && steps_are(
            l.steps(),
            s.tokens@[i].last(),
            xs[i].steps,
        )
}

/// **The path has the record `v` and answered `r`**: `new`'s path went on from `was`'s by what a
/// submission gives, for the record's plan and the steps and names that its keys foresee.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn path_submission_applied<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    v: ReadyInvocation<'_, '_>,
    r: Result<(), PathFault>,
) -> bool {
    let j = v.judged@;
    let steps = InvocationSteps {
        steps: j.g.keys.steps(),
        names: names_told(was, links_of(v.parts@), j.kind, *j.g.keys),
    };
    &&& new.path.inv() && new.path.startup() == was.path.startup()
    &&& submit_gives(
        (was.path.view(), new.path.view()),
        (was.path.table(), new.path.table()),
        v.c,
        TokenInvocationTarget { plan: v.plan, steps: Ghost(steps) },
        r,
    )
}

/// **The path has answered**, and the session set its ghosts (`note_ghosts`); after an error it
/// stopped.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn answered<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>) -> bool {
    let (was, new, n, steps) = (t.old, t.new, t.new.ran(), s.linked.steps());
    &&& new.path.inv() && new.path.startup() == was.path.startup() && s.tables == (
        was.path.table(),
        new.path.table(),
    )
    &&& submit_gives((was.path.view(), new.path.view()), s.tables, s.c, s.at, s.r)
    &&& new.handle.inv() && engine_and_pages_same(s.linked, new.handle) && new.handle.broken() == (
    s.r is Err)
    &&& new.policy == was.policy && new.session_num == was.session_num && new.intake == was.intake
        && new.gave == was.gave && new.ends == was.ends && new.passes == was.passes && new.runs
        == was.runs && new.copying == was.copying
    &&& new.fault is Some == (s.r is Err) && new.last_picks.named() == picks_after(t, s)
    &&& new.kinds@ == (was.kinds@ + Seq::new(s.updates(), |i: int| SubmittedAs::Update).push(
        s.kind,
    )).take(new.path.view().lists.2.len() as int)
    &&& new.table@ == table_next(
        t.w.m,
        record_below(steps.requests(), n),
        StepGraph { steps: steps.step_graph().steps.take(n as int), ..steps.step_graph() },
        was.links(),
    )
    &&& new.took@ == took_next(
        steps,
        t.w,
        was.links(),
        leaf_value_rules::<L::Ops, R>(was.handle.rule()),
        n,
    )
    &&& library_stores_after_submission(
        was.own,
        new.own,
        s.updates(),
        (s.kind, s.at.plan as int, s.c.record().made().words),
        asked_ahead(was.handle.steps(), s.links, store_batch(s.kind)),
    ) && (new.own.recorded_actions().last() is Some ==> one_step_at_most(
        was.handle.steps(),
        store_batch(s.kind),
        was.own.keeps(s.at.plan as int),
    ))
    &&& own_followed(
        new.own,
        new.recurrent_states,
        s.linked.states_name(),
        s.linked.steps().step_graph().steps.len(),
    )
    // The record names no unit that a copy in flight holds.
    &&& new.own.recorded_actions().last() matches Some(x) ==> requests_conflict_free::<
        DriverListOf<L>,
    >(was.handle.pages(), x)
}

/// **The use of the buffer part is noted** (`note_buffer_use`), if the token record is on the list.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn buffer_use_noted<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    v: ReadyInvocation<'_, '_>,
    s: Sending<'t, L::Ops, R>,
) -> bool {
    let (a, b) = (t.old.request_buffers, t.new.request_buffers);
    if on_list(t, s) && v.one is Some {
        let (e, q) = (v.one->0, v.x.requests@[0].steps.req);
        &&& b.inv() && b.uses().len() == a.uses().len() + 1 && a.uses().is_prefix_of(b.uses())
        &&& ({
            let u = b.uses().last();
            u.buffer_part == e.buffer_part && u.req == q && u.record == t.old.path.view().next
                + s.updates() && u.step == if e.entry.takes_input {
                None
            } else {
                Some(e.entry.first)
            } && u.input_tokens == if e.entry.takes_input {
                e.entry.input_tokens as u32
            } else {
                a.assignment(e.buffer_part as int)->0.input_tokens
            }
        })
    } else {
        b == a
    }
}

/// **What `note_sent` leaves**: an entry for each record, and the outputs `notes` that the token
/// record owes.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn reads_noted(
    a: Readouts,
    b: Readouts,
    runs: nat,
    plan: usize,
    ran: (nat, nat),
    notes: Seq<(StepNote, u32)>,
) -> bool {
    let new = new_owed_outputs(a.next_record() + runs, notes);
    &&& flights_more(a.flights(), b.flights(), ran, runs, plan, notes.len())
    &&& b.next_record() == a.next_record() + runs + 1 && b.owed() == a.owed() + new
    &&& b.waits() == a.waits().add(owed_reqs(new))
    &&& b.collected() == a.collected() && b.ready() == a.ready() && b.emitted() == a.emitted()
        && b.next_number() == a.next_number()
    &&& forall|x: u64| #[trigger] b.output(x) == a.output(x)
    &&& forall|x: u64| #[trigger] b.given(x) == a.given(x)
    &&& forall|k: u64, n: nat| #[trigger] b.number_at_place(k, n) == a.number_at_place(k, n)
    &&& forall|x: nat| #[trigger]
        b.notes().contains_key(x) == (a.notes().contains_key(x) || exists|i: int|
            0 <= i < notes.len() && (#[trigger] notes[i]).0.step == x)
    &&& forall|x: nat| a.notes().contains_key(x) ==> #[trigger] b.notes()[x] == a.notes()[x]
}

/// **The batched requests of `v` are linked**: what `record_batched_requests` did to the engine
/// `h`, whose record is number `k`. `o`: the steps that each link added.
#[verifier::opaque]
pub(in crate::execution_state) open spec fn parts_linked_in_engine<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: EngineHandle<O, R>,
    v: ReadyInvocation<'_, '_>,
    k: int,
    o: Ragged<StepHandle>,
) -> bool {
    let (xs, n) = (v.x.requests@, h.steps().step_graph().steps.len());
    &&& l.inv() && l.same_except_records(h) && l.chain_stores() == h.chain_stores()
    &&& l.taken() == padded(h.taken(), k, cells_of(h.chain_stores())).push(v.judged@.taken)
        && !v.judged@.taken.is_copy && h.pages().apart_from(v.judged@.taken)
    &&& l.steps().step_graph().steps.len() == n + steps_before_request(
        xs,
        n as int,
        xs.len() as int,
    )
    &&& linked_in_turn(h.steps(), links_of(v.parts@), l.steps(), o) && o@.len() == v.parts@.len()
    &&& forall|i: int|
        0 <= i < v.parts@.len() ==> (#[trigger] o@[i]).len() >= 1 && steps_are(
            l.steps(),
            o@[i].last(),
            xs[i].steps,
        )
}

/// **The notes of the linked batched requests are right**, all that `notes_of` says.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn request_notes_valid<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    b: Lineage,
    v: ReadyInvocation<'_, '_>,
    o: Ragged<StepHandle>,
    notes: Seq<(StepNote, u32)>,
) -> bool {
    &&& notes_as(
        b,
        (was.links(), was.resumptions()),
        v.x.requests@,
        v.ends@,
        v.judged@.kind,
        was.begun@,
        notes,
    )
    &&& notes_new(notes, was.handle.steps().step_graph().steps.len()) && no_first_output_missing(
        b,
        was.links(),
        (o, v.ends@),
        was.begun@,
        notes,
    )
}

/// **The session once the path has answered and the ghosts are set**, before it stops or notes the
/// record. All else is as the session `mid` had it.
#[verifier::opaque]
pub(in crate::execution_state) open(in crate::execution_state) spec fn posted<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    mid: ExecutionState<'a, P, L, R, F, B, K, W>,
    t: SessionTransition<'a, P, L, R, F, B, K, W>,
    v: ReadyInvocation<'_, '_>,
    s: Sending<'t, L::Ops, R>,
) -> bool {
    let (was, new, n, steps) = (t.old, t.new, t.new.ran(), s.linked.steps());
    &&& new == (ExecutionState {
        path: new.path,
        handle: s.linked,
        request_buffers: new.request_buffers,
        last_picks: new.last_picks,
        kinds: new.kinds,
        table: new.table,
        took: new.took,
        own: new.own,
        recurrent_states: new.recurrent_states,
        ..mid
    })
    &&& library_stores_after_submission(
        was.own,
        new.own,
        s.updates(),
        (s.kind, s.at.plan as int, s.c.record().made().words),
        asked_ahead(was.handle.steps(), s.links, store_batch(s.kind)),
    ) && (new.own.recorded_actions().last() is Some ==> one_step_at_most(
        was.handle.steps(),
        store_batch(s.kind),
        was.own.keeps(s.at.plan as int),
    ))
    &&& own_followed(
        new.own,
        new.recurrent_states,
        s.linked.states_name(),
        s.linked.steps().step_graph().steps.len(),
    )
    // The record names no unit that a copy in flight holds.
    &&& new.own.recorded_actions().last() matches Some(x) ==> requests_conflict_free::<
        DriverListOf<L>,
    >(was.handle.pages(), x)
    &&& new.last_picks.named() == picks_after(t, s)
    &&& new.path.inv() && new.path.startup() == was.path.startup() && s.tables == (
        was.path.table(),
        new.path.table(),
    )
    &&& submit_gives((was.path.view(), new.path.view()), s.tables, s.c, s.at, s.r)
    &&& buffer_use_noted(t, v, s)
    &&& new.kinds@ == (was.kinds@ + Seq::new(s.updates(), |i: int| SubmittedAs::Update).push(
        s.kind,
    )).take(new.path.view().lists.2.len() as int)
    &&& new.table@ == table_next(
        t.w.m,
        record_below(steps.requests(), n),
        StepGraph { steps: steps.step_graph().steps.take(n as int), ..steps.step_graph() },
        was.links(),
    )
    &&& new.took@ == took_next(
        steps,
        t.w,
        was.links(),
        leaf_value_rules::<L::Ops, R>(was.handle.rule()),
        n,
    )
}

/// `linked_as` holds of what the call has in hand.
pub(in crate::execution_state) proof fn lemma_made_linked<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    v: ReadyInvocation<'_, '_>,
    s: Sending<'t, L::Ops, R>,
)
    requires
        parts_linked_in_engine(
            was.handle,
            s.linked,
            v,
            (was.path.view().next + all_runs(v.c.updates()).len()) as int,
            s.tokens,
        ),
        s.links == links_of(v.parts@) && s.taken == v.judged@.taken && s.c == v.c && s.g
            == v.judged@.g,
        s.kind == v.judged@.kind && s.at.plan == v.plan && s.at.steps@.steps == s.g.keys.steps()
            && s.at.steps@.names == names_told(was, s.links, s.kind, *s.g.keys),
    ensures
        linked_as(was, v, s),
{
    reveal(parts_linked_in_engine);
    reveal(linked_as);
}

/// **What the submission has in hand**, line by line (`linked_as`).
pub(in crate::execution_state) proof fn lemma_in_hand<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    was: ExecutionState<'a, P, L, R, F, B, K, W>,
    v: ReadyInvocation<'_, '_>,
    s: Sending<'t, L::Ops, R>,
)
    requires
        linked_as(was, v, s),
    ensures
        s.links == links_of(v.parts@) && s.c == v.c && s.g == v.judged@.g && s.kind
            == v.judged@.kind && s.at.plan == v.plan,
        s.at.steps@.steps == s.g.keys.steps() && s.at.steps@.names == names_told(
            was,
            s.links,
            s.kind,
            *s.g.keys,
        ),
        s.linked.inv() && s.linked.chain_stores() == was.handle.chain_stores(),
        s.linked.steps().step_graph().steps.len() == was.handle.steps().step_graph().steps.len()
            + steps_before_request(
            v.x.requests@,
            was.handle.steps().step_graph().steps.len() as int,
            v.x.requests@.len() as int,
        ),
        linked_in_turn(was.handle.steps(), s.links, s.linked.steps(), s.tokens) && s.tokens@.len()
            == v.parts@.len(),
{
    reveal(linked_as);
}

/// The path's part of `answered`.
proof fn lemma_path_answered<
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
        answered(t, s),
    ensures
        t.new.path.inv() && t.new.path.startup() == t.old.path.startup() && s.tables == (
            t.old.path.table(),
            t.new.path.table(),
        ),
        submit_gives((t.old.path.view(), t.new.path.view()), s.tables, s.c, s.at, s.r),
        path_state(t.new.path.view(), t.old.path.startup().served().d()),
{
    reveal(answered);
    t.new.path.lemma_inv_view();
}

/// What the check of the block says for the cells: the pages are the batched requests' own, and
/// only a batch has cells.
proof fn lemma_judged_cells(c: CheckedStepInvocations, g: CheckedStep)
    requires
        judged_for(c.record(), g),
        step_checked(c.record(), c.updates(), c.tables()),
    ensures
        c.record().made().pages == g.pages@ && c.record().made().cells == g.places.cells@,
        c.record().made().cells.len() > 0 ==> c.record().made().batch is Some,
{
    reveal(judged_for);
    reveal(step_checked);
    reveal(block_checked);
}

/// Each entry of `first_output_steps_in` is from a note that is marked as a first output.
proof fn lemma_begins_from(notes: Seq<(StepNote, u32)>, q: u64)
    requires
        first_output_steps_in(notes).contains_key(q),
    ensures
        exists|i: int|
            0 <= i < notes.len() && (#[trigger] notes[i]).0.is_first_output && notes[i].0.req.0 == q
                && notes[i].0.step == first_output_steps_in(notes)[q],
    decreases notes.len(),
{
    if notes.len() > 0 {
        let (less, x) = (notes.drop_last(), notes.last().0);
        if x.is_first_output && x.req.0 == q {
            assert(notes[notes.len() - 1].0 == x);
        } else {
            lemma_begins_from(less, q);
            let i = choose|i: int|
                0 <= i < less.len() && (#[trigger] less[i]).0.is_first_output && less[i].0.req.0
                    == q && less[i].0.step == first_output_steps_in(less)[q];
            assert(notes[i] == less[i]);
        }
    }
}

/// A note that is marked as a first output has its entry.
proof fn lemma_begins_has(notes: Seq<(StepNote, u32)>, i: int)
    requires
        0 <= i < notes.len(),
        notes[i].0.is_first_output,
    ensures
        first_output_steps_in(notes).contains_key(notes[i].0.req.0),
    decreases notes.len(),
{
    let less = notes.drop_last();
    if i < less.len() {
        assert(less[i] == notes[i]);
        lemma_begins_has(less, i);
    }
}

impl<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
> ExecutionState<'a, P, L, R, F, B, K, W> {
    // ------------------------------------------------------------ The state before, and what is on
    // the list after
    /// **What a session that runs says of its records and steps**, in numbers.
    pub(in crate::execution_state) proof fn lemma_running(&self)
        requires
            self.holds() && self.fault is None,
        ensures
            ({
                let (p, h, x) = (self.path.view(), self.handle, self.reads);
                &&& path_state(p, self.path.startup().served().d()) && self.path.inv()
                    && p.sides.live()
                &&& p.next == p.lists.0.len() == p.lists.2.len() && p.next == self.kinds@.len()
                &&& h.inv() && h.rule() == self.path.startup().step_rule() && !h.broken()
                    && self.ran() == h.steps().step_graph().steps.len()
                &&& h.taken().len() <= p.next
                &&& readouts_holds(x) && x.next_record() == p.next
                &&& forall|s: nat| #[trigger]
                    x.notes().contains_key(s) ==> s < h.steps().step_graph().steps.len()
                &&& forall|i: int|
                    0 <= i < self.request_buffers.uses().len() ==> (
                    #[trigger] self.request_buffers.uses()[i]).record < p.next
                &&& self.request_buffers.inv()
            }),
    {
        self.lemma_path_state_and_numbers();
        self.lemma_path_inv();
        self.lemma_readouts_holds();
        self.lemma_engine_right();
        self.lemma_watermark_right();
        self.lemma_caught_up();
        self.lemma_written_right();
        self.lemma_notes_ran();
        self.lemma_request_buffers_right();
        let (p, d) = (self.path.view(), self.path.startup().served().d());
        lemma_state(p, d);
        coral_runtime_execution::session::path::calls::given::lemma_number_lists(p, d);
        reveal(numbers_right);
        reveal(engine_right);
        reveal(watermark_right);
        reveal(caught_up);
        reveal(written_right);
        reveal(notes_ran);
        reveal(request_buffers_right);
        reveal(coral_runtime_execution::session::control::uses_listed);
    }

    /// **What is on the list after the answer**: as many steps ran as are linked, if the token
    /// record is there, and as many as before if not.
    pub(in crate::execution_state) proof fn lemma_listed<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
        ensures
            ({
                let (p0, p1, n) = (
                    t.old.path.view(),
                    t.new.path.view(),
                    t.old.handle.steps().step_graph().steps.len(),
                );
                &&& t.new.ran() == if on_list(t, s) {
                    s.linked.steps().step_graph().steps.len()
                } else {
                    n
                }
                &&& t.old.ran() == n && n <= s.linked.steps().step_graph().steps.len()
                &&& p1.lists.2.len() <= p0.next + s.updates() + 1 && (s.r is Ok ==> on_list(t, s))
                &&& on_list(t, s) ==> ({
                    let sent = p1.lists.2[(p0.next + s.updates()) as int];
                    sent.names == s.at.steps@.names && sent.steps == s.at.steps@.steps
                })
                &&& p1.pools == p0.pools && p1.stores == p0.stores
            }),
    {
        mid.lemma_may_send(t.old, t.w, v);
        lemma_in_hand(t.old, v, s);
        lemma_path_answered(t, s);
        t.old.lemma_running();
        let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
        lemma_ran(p0.lists.2, p1.lists.2, all_runs(s.c.updates()).len(), s.at.steps@.steps);
        coral_runtime_execution::session::path::calls::given::lemma_later_parts(p0, p1);
        lemma_linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens);
    }

    /// **What `send` needs of the session before it sends**, for its calls.
    pub(in crate::execution_state) proof fn lemma_may_send(
        &self,
        was: Self,
        w: Served,
        v: ReadyInvocation<'_, '_>,
    )
        requires
            self.can_send(was, w, v),
        ensures
            was.holds() && was.is_run(w) && was.fault is None && *self == (ExecutionState {
                path: self.path,
                delivery: self.delivery,
                ..was
            }),
            self.path.view() == was.path.view() && self.path.table() == was.path.table()
                && self.path.startup() == was.path.startup() && self.path.inv(),
            coral_runtime_execution::session::path::calls::submit_asks(
                self.path.view(),
                self.path.table(),
                v.c,
            ),
            v.parts@.len() > 0 && ready(was.handle, v.parts@, *v.x) && table_order(v.parts@)
                && v.ends@.len() == v.parts@.len(),
            v.x.requests@.len() == v.parts@.len() && v.judged@.taken == taken_by(
                was.handle,
                v.parts@,
                *v.x,
            ),
            v.x.requests@[0].steps.first == was.handle.steps().step_graph().steps.len(),
            v.x.requests@.last().steps.first + v.x.requests@.last().steps.count <= usize::MAX,
            v.x.requests@.last().steps.first + v.x.requests@.last().steps.count
                == was.handle.steps().step_graph().steps.len() + steps_before_request(
                v.x.requests@,
                was.handle.steps().step_graph().steps.len() as int,
                v.x.requests@.len() as int,
            ),
            was.path.view().next + all_runs(v.c.updates()).len() + 1 < u64::MAX,
            v.judged@.kind is Tokens || v.judged@.kind is OneRequest,
            v.judged@.kind is OneRequest == v.one is Some,
            v.one matches Some(s) ==> v.parts@.len() == 1 && v.judged@.kind == (
            SubmittedAs::OneRequest { last_step: s.entry.den(), buffer_part: s.buffer_part })
                && was.buffer_part_right(
                v.parts@[0].link,
                v.x.requests@[0].steps.req,
                s.entry.takes_input,
                s,
            ),
            v.judged@.g.keys.steps() == steps_between(
                was.handle.steps().step_graph().steps.len(),
                (was.handle.steps().step_graph().steps.len() + steps_before_request(
                    v.x.requests@,
                    was.handle.steps().step_graph().steps.len() as int,
                    v.x.requests@.len() as int,
                )) as nat,
            ),
            v.one matches Some(s) ==> if s.entry.takes_input {
                s.buffer_part < was.request_buffers.count() && forall|x: u32|
                    was.request_buffers.has_buffer_part(v.x.requests@[0].steps.req, x) ==> x
                        == s.buffer_part
            } else {
                was.request_buffers.has_buffer_part(v.x.requests@[0].steps.req, s.buffer_part)
            },
    {
        reveal(ExecutionState::can_send);
        reveal(ExecutionState::judged_right);
        lemma_build_sends(was.path.view(), was.path.table(), v.judged@.g, v.c);
        assert(link_ready(was.handle.steps(), v.parts@[0].link));
        assert(link_ready(was.handle.steps(), v.parts@[v.parts@.len() - 1].link));
    }

    /// `path_submission_applied`, as `post` reads it: the path holds, and its answer says whether
    /// the token record is on the list.
    pub(in crate::execution_state) proof fn lemma_went(
        was: Self,
        new: Self,
        v: ReadyInvocation<'_, '_>,
        r: Result<(), PathFault>,
    )
        requires
            was.holds() && was.fault is None,
            path_submission_applied(was, new, v, r),
        ensures
            new.path.inv() && new.path.startup() == was.path.startup(),
            ({
                let k = was.path.view().next + all_runs(v.c.updates()).len();
                &&& (new.path.view().lists.2.len() == k + 1) == match r {
                    Ok(_) => true,
                    Err(e) => coral_runtime_execution::session::path::calls::reached(e, k as int),
                }
                &&& r is Ok ==> new.path.view().in_flight.len() == was.path.view().in_flight.len()
                    + 1
            }),
    {
        reveal(path_submission_applied);
        let j = v.judged@;
        let steps = InvocationSteps {
            steps: j.g.keys.steps(),
            names: names_told(was, links_of(v.parts@), j.kind, *j.g.keys),
        };
        Self::lemma_path_result_matches_list(
            was,
            new,
            (was.path.table(), new.path.table()),
            v.c,
            TokenInvocationTarget { plan: v.plan, steps: Ghost(steps) },
            r,
        );
    }

    /// **The path's answer says whether the token record is on the list**, and an `Ok` that one
    /// more submission is in flight.
    pub(in crate::execution_state) proof fn lemma_path_result_matches_list(
        was: Self,
        new: Self,
        tables: (PathTables, PathTables),
        c: CheckedStepInvocations,
        at: TokenInvocationTarget,
        r: Result<(), PathFault>,
    )
        requires
            was.holds() && was.fault is None,
            new.path.inv() && new.path.startup() == was.path.startup(),
            submit_gives((was.path.view(), new.path.view()), tables, c, at, r),
        ensures
            ({
                let k = was.path.view().next + all_runs(c.updates()).len();
                &&& (new.path.view().lists.2.len() == k + 1) == match r {
                    Ok(_) => true,
                    Err(e) => coral_runtime_execution::session::path::calls::reached(e, k as int),
                }
                &&& r is Ok ==> new.path.view().in_flight.len() == was.path.view().in_flight.len()
                    + 1
            }),
    {
        was.lemma_running();
        let (p0, p1, d) = (was.path.view(), new.path.view(), was.path.startup().served().d());
        new.path.lemma_inv_view();
        coral_runtime_execution::session::path::calls::given::lemma_number_lists(p1, d);
        lemma_submit_result_matches_list((p0, p1), tables, c, at, r);
    }

    /// **The steps that the links added are live**, and a name with the place of one stands for it.
    pub(in crate::execution_state) proof fn lemma_added_live(
        &self,
        was: Self,
        links: Seq<StepsToLink<'_>>,
        o: Ragged<StepHandle>,
        i: int,
        j: int,
        n: StepName,
    )
        requires
            linked_in_turn(was.handle.steps(), links, self.handle.steps(), o),
            0 <= i < o@.len() && 0 <= j < o@[i].len(),
            self.step_name_right(o@[i][j], n),
        ensures
            self.step(n) is Some,
    {
        lemma_token_live(was.handle.steps(), links, self.handle.steps(), o, i, j);
        let t = o@[i][j];
        self.handle.steps().lemma_same_place(
            t,
            choose|u: StepHandle| #[trigger] u.place() == (n.slot as nat, n.generation),
        );
    }

    /// **The names of those steps are new** (`new_names`): `steps` has them, link by link.
    pub(in crate::execution_state) proof fn lemma_added_new(
        &self,
        was: Self,
        links: Seq<StepsToLink<'_>>,
        o: Ragged<StepHandle>,
        steps: Seq<AddedSteps>,
    )
        requires
            linked_in_turn(was.handle.steps(), links, self.handle.steps(), o),
            forall|i: int|
                0 <= i < links.len() ==> shape_ok(was.handle.steps().schema(), #[trigger] links[i]),
            self.session_num == was.session_num && steps.len() == o@.len(),
            forall|i: int|
                0 <= i < steps.len() ==> (#[trigger] steps[i]).steps@.len() == o@[i].len(),
            forall|i: int, j: int|
                0 <= i < steps.len() && 0 <= j < steps[i].steps@.len() ==> self.step_name_right(
                    o@[i][j],
                    #[trigger] steps[i].steps@[j],
                ),
        ensures
            Self::new_names(&was, steps),
    {
        reveal(ExecutionState::new_names);
        lemma_new_names(was.handle.steps(), links, self.handle.steps(), o);
        assert forall|i: int, j: int|
            0 <= i < steps.len() && 0 <= j < steps[i].steps@.len() implies was.step(
            #[trigger] steps[i].steps@[j],
        ) is None by {
            let (t, n) = (o@[i][j], steps[i].steps@[j]);
            assert(self.step_name_right(t, n));
            was.handle.steps().lemma_same_place(
                t,
                choose|u: StepHandle| #[trigger] u.place() == (n.slot as nat, n.generation),
            );
        }
        assert forall|i: int, j: int, k: int, m: int|
            0 <= i < steps.len() && 0 <= j < steps[i].steps@.len() && 0 <= k < steps.len() && 0 <= m
                < steps[k].steps@.len() && #[trigger] steps[i].steps@[j]
                == #[trigger] steps[k].steps@[m] implies i == k && j == m by {
            assert(self.step_name_right(o@[i][j], steps[i].steps@[j]) && self.step_name_right(
                o@[k][m],
                steps[k].steps@[m],
            ));
            assert(o@[i][j].place() == o@[k][m].place());
        }
    }

    // ------------------------------------------------------------ All parts
    /// **What a submission did, whole.**
    pub(in crate::execution_state) proof fn lemma_submitted<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
            buffer_use_noted(t, v, s),
            notes_as(
                s.linked.steps(),
                (t.old.links(), t.old.resumptions()),
                v.x.requests@,
                v.ends@,
                s.kind,
                t.old.begun@,
                s.notes,
            ),
            no_first_output_missing(
                s.linked.steps(),
                t.old.links(),
                (s.tokens, v.ends@),
                t.old.begun@,
                s.notes,
            ),
            s.begins == first_output_steps_in(s.notes),
            t.new.delivery == mid.delivery,
            readouts_holds(t.new.reads),
            s.r is Err ==> t.new.reads == t.old.reads && t.new.begun@ == t.old.begun@,
            s.r is Ok ==> t.new.begun@ == t.old.begun@.union_prefer_right(s.begins) && reads_noted(
                t.old.reads,
                t.new.reads,
                s.updates(),
                v.plan,
                (t.old.ran(), t.new.ran()),
                s.notes,
            ),
        ensures
            submitted(t, s),
    {
        Self::lemma_links_sent(mid, t, v, s);
        Self::lemma_record_sent(mid, t, v, s);
        Self::lemma_path_sent(mid, t, v, s);
        Self::lemma_notes_sent(mid, t, v, s);
        Self::lemma_ghosts_sent(mid, t, v, s);
        Self::lemma_begins_sent(mid, t, v, s);
    }

    /// The session that stopped has what the path answered: it was stopped after that, and nothing
    /// else of it changed.
    proof fn lemma_error_answered<'t>(
        mid: Self,
        g: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            posted(mid, SessionTransition { new: g, ..t }, v, s),
            s.r is Err,
            t.new.fault is Some && t.new == (ExecutionState {
                fault: t.new.fault,
                handle: t.new.handle,
                ..g
            }),
            engine_and_pages_same(g.handle, t.new.handle) && t.new.handle.broken()
                && t.new.handle.inv(),
        ensures
            answered(t, s),
    {
        mid.lemma_may_send(t.old, t.w, v);
        t.old.lemma_running();
        lemma_in_hand(t.old, v, s);
        reveal(posted);
        reveal(answered);
    }

    /// The session that stopped also has what the call had noted before: the use of the buffer part
    /// and the places that it held, but no output and no beginning.
    proof fn lemma_error_buffer_part_kept<'t>(
        mid: Self,
        g: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            posted(mid, SessionTransition { new: g, ..t }, v, s),
            s.r is Err,
            t.new.fault is Some && t.new == (ExecutionState {
                fault: t.new.fault,
                handle: t.new.handle,
                ..g
            }),
            engine_and_pages_same(g.handle, t.new.handle) && t.new.handle.broken()
                && t.new.handle.inv(),
        ensures
            buffer_use_noted(t, v, s) && t.new.delivery == mid.delivery,
            readouts_holds(t.new.reads) && t.new.reads == t.old.reads && t.new.begun@
                == t.old.begun@,
    {
        mid.lemma_may_send(t.old, t.w, v);
        t.old.lemma_running();
        lemma_in_hand(t.old, v, s);
        reveal(posted);
        reveal(buffer_use_noted);
    }

    /// **What a submission did, whole, after an error**: `g`, the session when the path had
    /// answered, was stopped.
    pub(in crate::execution_state) proof fn lemma_submitted_stopped<'t>(
        mid: Self,
        g: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            posted(mid, SessionTransition { new: g, ..t }, v, s),
            request_notes_valid(t.old, s.linked.steps(), v, s.tokens, s.notes) && s.begins
                == first_output_steps_in(s.notes),
            s.r is Err,
            t.new.fault is Some && t.new == (ExecutionState {
                fault: t.new.fault,
                handle: t.new.handle,
                ..g
            }),
            engine_and_pages_same(g.handle, t.new.handle) && t.new.handle.broken()
                && t.new.handle.inv(),
        ensures
            submitted(t, s),
    {
        Self::lemma_error_answered(mid, g, t, v, s);
        Self::lemma_error_buffer_part_kept(mid, g, t, v, s);
        assert(notes_as(
            s.linked.steps(),
            (t.old.links(), t.old.resumptions()),
            v.x.requests@,
            v.ends@,
            s.kind,
            t.old.begun@,
            s.notes,
        ) && no_first_output_missing(
            s.linked.steps(),
            t.old.links(),
            (s.tokens, v.ends@),
            t.old.begun@,
            s.notes,
        )) by {
            lemma_in_hand(t.old, v, s);
            reveal(request_notes_valid);
        }
        Self::lemma_submitted(mid, t, v, s);
    }

    /// **What a submission did, whole, after an Ok**: from `g`, the session when the path had
    /// answered, it noted who begins and the records.
    pub(in crate::execution_state) proof fn lemma_submitted_noted<'t>(
        mid: Self,
        g: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            posted(mid, SessionTransition { new: g, ..t }, v, s),
            request_notes_valid(t.old, s.linked.steps(), v, s.tokens, s.notes) && s.begins
                == first_output_steps_in(s.notes),
            s.r is Ok,
            t.new == (ExecutionState { begun: t.new.begun, reads: t.new.reads, ..g }),
            t.new.begun@ == g.begun@.union_prefer_right(s.begins),
            readouts_holds(t.new.reads),
            reads_noted(
                g.reads,
                t.new.reads,
                s.updates(),
                v.plan,
                (
                    t.old.handle.steps().step_graph().steps.len(),
                    s.linked.steps().step_graph().steps.len(),
                ),
                s.notes,
            ),
        ensures
            submitted(t, s),
            t.new.next_record() == t.old.path.view().next + s.updates() + 1,
            s.notes.len() == outputs_given_below(v.ends@, v.parts@.len() as int),
    {
        Self::lemma_noted_answered(mid, g, t, v, s);
        Self::lemma_listed(mid, t, v, s);
        assert(notes_as(
            s.linked.steps(),
            (t.old.links(), t.old.resumptions()),
            v.x.requests@,
            v.ends@,
            s.kind,
            t.old.begun@,
            s.notes,
        ) && no_first_output_missing(
            s.linked.steps(),
            t.old.links(),
            (s.tokens, v.ends@),
            t.old.begun@,
            s.notes,
        )) by {
            lemma_in_hand(t.old, v, s);
            reveal(request_notes_valid);
        }
        Self::lemma_submitted(mid, t, v, s);
        assert(s.notes.len() == outputs_given_below(v.ends@, v.parts@.len() as int)) by {
            mid.lemma_may_send(t.old, t.w, v);
            reveal(notes_as);
            coral_runtime_execution::session::control::deliver::places::lemma_note_len(s.notes);
            lemma_emits_len(t.old.resumptions(), v.x.requests@, v.ends@, v.parts@.len() as int);
        }
        assert(t.new.reads.next_record() == t.old.path.view().next + s.updates() + 1) by {
            mid.lemma_may_send(t.old, t.w, v);
            t.old.lemma_running();
            reveal(reads_noted);
        }
    }

    /// `answered` after an Ok, with what the session noted beside it.
    proof fn lemma_noted_answered<'t>(
        mid: Self,
        g: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            posted(mid, SessionTransition { new: g, ..t }, v, s),
            s.r is Ok,
            t.new == (ExecutionState { begun: t.new.begun, reads: t.new.reads, ..g }),
        ensures
            answered(t, s) && buffer_use_noted(t, v, s) && t.new.delivery == mid.delivery && g.reads
                == t.old.reads && g.begun == t.old.begun,
    {
        assert(mid == (ExecutionState { path: mid.path, delivery: mid.delivery, ..t.old })
            && t.old.fault is None) by {
            mid.lemma_may_send(t.old, t.w, v);
        }
        assert(s.linked.inv() && !s.linked.broken()) by {
            mid.lemma_may_send(t.old, t.w, v);
            t.old.lemma_running();
            reveal(linked_as);
        }
        reveal(posted);
        reveal(answered);
        reveal(buffer_use_noted);
    }

    // ------------------------------------------------------------ The links
    /// What the look-up found of the batched requests' links, apart from what became of them.
    proof fn lemma_links_checked<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
    )
        requires
            mid.can_send(t.old, t.w, v),
        ensures
            t.old.fault is None && v.parts@.len() > 0,
            forall|i: int|
                0 <= i < v.parts@.len() ==> t.old.handle.available((#[trigger] v.parts@[i]).link)
                    && t.old.handle.steps().inputs_continue_request(v.parts@[i].link)
                    && coral_runtime_execution::session::readouts::early::feed_checked(
                    t.old.handle,
                    v.parts@[i].link,
                    t.old.reads.ready(),
                ),
            forall|i: int, j: int|
                0 <= i < j < v.parts@.len() && t.old.handle.steps().completed_input_request(
                    (#[trigger] v.parts@[i]).link,
                ) is Some ==> t.old.handle.steps().completed_input_request(v.parts@[i].link)
                    != t.old.handle.steps().completed_input_request((#[trigger] v.parts@[j]).link),
    {
        reveal(ExecutionState::can_send);
        let (h, parts) = (t.old.handle, v.parts@);
        assert(ready(h, parts, *v.x));
        assert forall|i: int| 0 <= i < parts.len() implies h.available((#[trigger] parts[i]).link)
            && h.steps().inputs_continue_request(parts[i].link) by {
            assert(link_ready(h.steps(), parts[i].link));
        }
        assert forall|i: int, j: int|
            0 <= i < j < parts.len() && h.steps().completed_input_request(
                (#[trigger] parts[i]).link,
            ) is Some implies h.steps().completed_input_request(parts[i].link)
            != h.steps().completed_input_request((#[trigger] parts[j]).link) by {
            lemma_last_rows(h, parts, v.x.requests@, i, j);
        }
    }

    /// `sent_links`.
    pub(in crate::execution_state) proof fn lemma_links_sent<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
        ensures
            sent_links(t, s),
    {
        Self::lemma_links_checked(mid, t, v);
        reveal(linked_as);
        reveal(answered);
        reveal(sent_links);
        let (h, parts) = (t.old.handle, v.parts@);
        assert forall|i: int| 0 <= i < s.links.len() implies h.available(#[trigger] s.links[i])
            && h.steps().inputs_continue_request(s.links[i])
            && coral_runtime_execution::session::readouts::early::feed_checked(
            h,
            s.links[i],
            t.old.reads.ready(),
        ) by {
            assert(s.links[i] == parts[i].link);
        }
        assert forall|i: int, j: int|
            0 <= i < j < s.links.len() && h.steps().completed_input_request(
                #[trigger] s.links[i],
            ) is Some implies h.steps().completed_input_request(s.links[i])
            != h.steps().completed_input_request(#[trigger] s.links[j]) by {
            assert(s.links[i] == parts[i].link && s.links[j] == parts[j].link);
        }
    }

    // ------------------------------------------------------------ The path
    /// `sent_path`.
    pub(in crate::execution_state) proof fn lemma_path_sent<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
        ensures
            sent_path(t, s),
    {
        mid.lemma_may_send(t.old, t.w, v);
        lemma_in_hand(t.old, v, s);
        lemma_path_answered(t, s);
        t.old.lemma_running();
        t.old.path.lemma_inv_view();
        reveal(sent_path);
    }

    // ------------------------------------------------------------ The block
    /// `sent_record`.
    pub(in crate::execution_state) proof fn lemma_record_sent<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
        ensures
            sent_record(t, s),
    {
        Self::lemma_listed(mid, t, v, s);
        if on_list(t, s) {
            Self::lemma_cells_of(mid, t, v, s);
            Self::lemma_values_of(mid, t, v, s);
        }
        lemma_feed_linked(mid, t.old, t.w, v, s);
        reveal(ExecutionState::can_send);
        reveal(linked_as);
        reveal(answered);
        reveal(ExecutionState::judged_right);
        reveal(sent_record);
    }

    /// What the block has for the leaves is what the run takes in.
    proof fn lemma_values_of<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
            on_list(t, s),
            t.new.ran() == s.linked.steps().step_graph().steps.len(),
        ensures
            env_grows(s.g.leaves.env@, took_env(t.new.took@)),
    {
        reveal(ExecutionState::can_send);
        reveal(linked_as);
        reveal(answered);
        reveal(ExecutionState::judged_right);
        s.linked.lemma_steps();
    }

    /// The token record has the names of its batch's batched requests, whatever outputs it names as
    /// well.
    proof fn lemma_batched_requests_beside<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
        b: Batch,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            s.kind == SubmittedAs::Tokens(b) && v.judged@.g.keys.names() == b.names(),
        ensures
            rows_named(s.at.steps@.names, b.den()),
            forall|z: StepId| #[trigger]
                s.at.steps@.steps.contains(z) ==> t.old.handle.steps().step_graph().steps.len()
                    <= z.0,
    {
        lemma_in_hand(t.old, v, s);
        let n = t.old.handle.steps().step_graph().steps.len();
        let xs = v.x.requests@;
        assert(v.judged@.g.keys.steps() == steps_between(
            n,
            (n + steps_before_request(xs, n as int, xs.len() as int)) as nat,
        )) by {
            reveal(ExecutionState::can_send);
            reveal(ExecutionState::judged_right);
        }
        b.lemma_batch();
        assert(b.load@ == StepId(0)) by {
            reveal(ExecutionState::can_send);
            reveal(ExecutionState::judged_right);
        }
        let across = across_told(t.old.handle.steps(), s.links, s.g.keys.steps().len());
        lemma_names_over(s.kind, b.names(), across, t.old.kept_now());
        lemma_kept_rows_named(s.at.steps@.names, b, t.old.kept_now());
    }

    /// The block names the cells that the record took.
    proof fn lemma_cells_of<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
            on_list(t, s),
            t.new.path.view().lists.2[(t.old.path.view().next + s.updates()) as int].names
                == s.at.steps@.names && t.new.path.view().lists.2[(t.old.path.view().next
                + s.updates()) as int].steps == s.at.steps@.steps,
            t.new.path.view().pools == t.old.path.view().pools && t.new.path.view().stores
                == t.old.path.view().stores,
        ensures
            cells_named(
                t.new.written(),
                s.c.record().made(),
                (t.old.path.view().next + s.updates()) as int,
            ),
    {
        let (m, k) = (s.c.record().made(), (t.old.path.view().next + s.updates()) as int);
        if m.cells.len() > 0 {
            mid.lemma_may_send(t.old, t.w, v);
            lemma_in_hand(t.old, v, s);
            mid.lemma_batch_sent(t.old, t.w, v);
            let b = s.kind->Tokens_0;
            let x = LinkedInvocationContext {
                h: (t.old.handle, s.linked),
                parts: v.parts@,
                xs: v.x.requests@,
                ends: v.ends@,
                o: s.tokens,
                b,
                pages: s.g.pages@,
                taken: s.taken,
            };
            assert(rows_sent(x)) by {
                t.old.lemma_running();
                reveal(ExecutionState::can_send);
                lemma_links_next(t.old.handle.steps(), v.parts@, v.x.requests@);
                reveal(linked_as);
                reveal(rows_sent);
            }
            let y = t.new.written();
            assert(y.taken[k] == s.taken && k < y.taken.len() && y.step_graph
                == s.linked.steps().step_graph()) by {
                t.old.lemma_running();
                reveal(answered);
                reveal(linked_as);
            }
            lemma_path_answered(t, s);
            assert(y.chain =~= chain_of(t.old.handle)) by {
                reveal(answered);
                reveal(linked_as);
            }
            assert(!(
            t.old.path.view().opened.0.spec_plans()[v.plan as int].spec_plan_invocation_kind() is Proposes))
                by {
                reveal(ExecutionState::can_send);
                reveal(ExecutionState::judged_right);
            }
            t.old.lemma_stores_are(v.plan as int);
            Self::lemma_batched_requests_beside(mid, t, v, s, b);
            lemma_cells_sent(x, y, m, k);
        }
    }

    /// **The batch of a block with cells**: the one that the numbers foresaw, with the batched
    /// requests' pages, under its own names.
    proof fn lemma_batch_sent(&self, was: Self, w: Served, v: ReadyInvocation<'_, '_>)
        requires
            self.can_send(was, w, v),
            v.c.record().made().cells.len() > 0,
        ensures
            ({
                let (j, m, d) = (v.judged@, v.c.record().made(), was.handle.steps());
                &&& v.plan < was.path.view().opened.0.spec_plans().len() && m.cells
                    == was.path.view().opened.0.spec_plans()[v.plan as int].spec_table_places().cells@
                &&& j.kind matches SubmittedAs::Tokens(b) && m.batch == Some(b) && m.pages
                    == j.g.pages@ && j.g.keys.names() == b.names() && batch_as(
                    d,
                    v.parts@,
                    v.x.requests@,
                    v.ends@,
                    b,
                ) && cells_taken_match_block(
                    was.handle,
                    v.parts@,
                    v.x.requests@,
                    j.g.pages@,
                    j.taken,
                )
            }),
    {
        let j = v.judged@;
        assert(was.judged_right(v.plan, v.parts@, (v.x.requests@, v.ends@), as_lent(v.one), v.c, j)
            && v.plan < was.path.view().opened.0.spec_plans().len()) by {
            reveal(ExecutionState::can_send);
        }
        reveal(ExecutionState::judged_right);
        coral_runtime_execution::session::path::calls::given::lemma_build_checked(
            (was.path.view(), was.path.view()),
            (was.path.table(), was.path.table()),
            j.g,
            v.c,
        );
        lemma_judged_cells(v.c, j.g);
        if let SubmittedAs::Tokens(b) = j.kind {
            b.lemma_batch();
        }
    }

    /// **The cells of `plan`, one that runs steps, are those of the engine's chain stores**, store
    /// by store; and the lineage's input edge is the rule's.
    proof fn lemma_stores_are(&self, plan: int)
        requires
            self.holds(),
            0 <= plan < self.path.view().opened.0.spec_plans().len() && !(
            self.path.view().opened.0.spec_plans()[plan].spec_plan_invocation_kind() is Proposes),
        ensures
            plan_cells_match_stores(
                self.handle.chain_stores(),
                self.path.view().opened.0.spec_plans()[plan].spec_table_places().cells@,
            ),
            input_edge(self.handle.steps().schema()) == Some(self.links().input_edge),
    {
        self.lemma_path_state();
        self.lemma_engine_right();
        self.lemma_stores_right();
        reveal(engine_right);
        let (p, h, l) = (self.path.view(), self.handle, self.links());
        lemma_state(p, self.path.startup().served().d());
        assert(input_edge(h.steps().schema()) == Some(l.input_edge)) by {
            h.lemma_schema();
            coral_runtime_session_tables::lineage::lemma_step_graph_links(l);
            coral_runtime_session_tables::lineage::lemma_input_edge(h.steps().schema());
            reveal(coral_runtime_session_tables::lineage::schema_links);
        }
        reveal(stores_right);
        assert(plan_cells_match_kind(h.chain_stores(), p.stores.0, p.opened.0.spec_plans()[plan]));
    }

    /// The rule's links are those of the lineage's graph.
    pub(in crate::execution_state) proof fn lemma_rule_links(&self)
        requires
            self.holds(),
        ensures
            coral_runtime_session_tables::lineage::links_of(
                self.handle.steps().schema(),
                self.links(),
            ),
    {
        self.lemma_engine_and_leaf_ground();
        reveal(engine_right);
        reveal(coral_runtime_execution::session::leaves_given::leaf_ground);
        reveal(coral_plan_ir::plugin::links::links_ok);
        reveal(coral_plan_ir::plugin::links::device_feed_ok);
        self.handle.lemma_schema();
        coral_runtime_session_tables::lineage::lemma_links_of(
            self.handle.steps().schema(),
            self.links(),
        );
    }

    // ------------------------------------------------------------ The notes
    /// `sent_notes`.
    pub(in crate::execution_state) proof fn lemma_notes_sent<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
            notes_as(
                s.linked.steps(),
                (t.old.links(), t.old.resumptions()),
                v.x.requests@,
                v.ends@,
                s.kind,
                t.old.begun@,
                s.notes,
            ),
            t.new.delivery == mid.delivery,
            readouts_holds(t.new.reads),
            s.r is Err ==> t.new.reads == t.old.reads,
            s.r is Ok ==> reads_noted(
                t.old.reads,
                t.new.reads,
                s.updates(),
                v.plan,
                (t.old.ran(), t.new.ran()),
                s.notes,
            ),
        ensures
            sent_notes(t, s),
    {
        reveal(ExecutionState::can_send);
        reveal(linked_as);
        reveal(notes_as);
        reveal(reads_noted);
        reveal(sent_notes);
        let (xs, d, reqs) = (v.x.requests@, t.old.delivery, note_reqs(s.notes));
        assert forall|i: int| 0 <= i < s.notes.len() implies d.emitter().request_is_served(
            (#[trigger] s.notes[i]).0.req,
        ) by {
            coral_runtime_execution::session::control::deliver::places::lemma_note_counts(
                s.notes,
                i,
            );
            assert(reqs.count(s.notes[i].0.req) > 0);
        }
        if t.old.path.view().opened.0.spec_plans()[v.plan as int].spec_plan_host_reads().len() == 0
            && s.notes.len() > 0 {
            lemma_none_emits(t.old.resumptions(), xs, v.ends@, xs.len() as int);
            coral_runtime_execution::session::control::deliver::places::lemma_note_counts(
                s.notes,
                0,
            );
        }
    }

    // ------------------------------------------------------------ The ghosts
    /// `sent_ghosts`.
    pub(in crate::execution_state) proof fn lemma_ghosts_sent<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            answered(t, s),
            buffer_use_noted(t, v, s),
            t.new.begun@ == if s.r is Ok {
                t.old.begun@.union_prefer_right(s.begins)
            } else {
                t.old.begun@
            },
        ensures
            sent_ghosts(t, s),
    {
        mid.lemma_may_send(t.old, t.w, v);
        lemma_in_hand(t.old, v, s);
        t.old.lemma_running();
        if s.kind is OneRequest {
            Self::lemma_buffer_part_of(mid, t, v, s);
        }
        reveal(answered);
        reveal(buffer_use_noted);
        reveal(sent_ghosts);
        if on_list(t, s) && s.kind is OneRequest {
            let u = t.new.request_buffers.uses().last();
            assert(t.new.request_buffers.uses() =~= t.old.request_buffers.uses().push(u));
        }
    }

    /// **The buffer part of a record of one request**: its request is the one whose input the
    /// record takes in or goes on from, and what the buffer parts' table said is
    /// `buffer_part_was_request_owned`.
    proof fn lemma_buffer_part_of<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            s.kind is OneRequest,
        ensures
            buffer_part_was_request_owned(t, s.kind, s.linked.steps().requests()),
            v.one matches Some(e) && s.kind == (SubmittedAs::OneRequest {
                last_step: e.entry.den(),
                buffer_part: e.buffer_part,
            }) && line(s.linked.steps().requests().steps, e.entry.den().input.last()).req == Some(
                v.x.requests@[0].steps.req,
            ),
            v.one matches Some(e) && if e.entry.takes_input {
                e.entry.den().last is None && e.entry.den().input.len() == e.entry.input_tokens
            } else {
                e.entry.den().last == Some(StepId(e.entry.first as nat))
                    && t.old.request_buffers.assignment(e.buffer_part as int)->0.input_tokens
                    == e.entry.den().input.len()
            },
    {
        mid.lemma_may_send(t.old, t.w, v);
        lemma_in_hand(t.old, v, s);
        t.old.lemma_running();
        let e = v.one->0;
        assert(s.tokens@[0].len() >= 1 && steps_are(
            s.linked.steps(),
            s.tokens@[0].last(),
            v.x.requests@[0].steps,
        )) by {
            reveal(linked_as);
        }
        lemma_links_next(t.old.handle.steps(), v.parts@, v.x.requests@);
        lemma_one_line(t.old.handle, s.linked, v.parts@, v.x.requests@, s.tokens, e.entry.den());
        reveal(coral_runtime_table_checks::staged_facts::record_keys::OneRequestEntry::wf);
    }

    // ------------------------------------------------------------ The requests that begin
    /// The links are made in turn on the lineage before the record, and no two of them take in one
    /// request's last input token.
    proof fn lemma_links_apart<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
        ensures
            linked_in_turn(t.old.handle.steps(), s.links, s.linked.steps(), s.tokens),
            t.old.handle.steps().inv() && s.linked.steps().inv(),
            links_compatible(t.old.handle.steps(), s.links, 0),
            s.links == links_of(v.parts@),
    {
        Self::lemma_links_checked(mid, t, v);
        mid.lemma_may_send(t.old, t.w, v);
        let a = t.old.handle.steps();
        assert(linked_in_turn(a, s.links, s.linked.steps(), s.tokens) && s.linked.inv() && s.links
            == links_of(v.parts@)) by {
            reveal(linked_as);
        }
        t.old.lemma_running();
        t.old.handle.lemma_steps();
        s.linked.lemma_steps();
        assert forall|i: int| 0 <= i < s.links.len() implies may_link(a, #[trigger] s.links[i]) by {
            assert(link_ready(a, v.parts@[i].link));
        }
        assert forall|i: int, j: int|
            0 <= i < j < s.links.len() && a.completed_input_request(
                #[trigger] s.links[i],
            ) is Some implies a.completed_input_request(s.links[i]) != a.completed_input_request(
            #[trigger] s.links[j],
        ) by {
            assert(s.links[i] == v.parts@[i].link && s.links[j] == v.parts@[j].link);
        }
        reveal(links_compatible);
    }

    /// **A batched request that may begin a served request gives an output**
    /// (`first_output_step_gives`): a served request is no later run, so nothing was delivered to
    /// its client before it, and the step at its input's end gives its first token.
    proof fn lemma_begins_give<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
        ensures
            s.links.len() == s.tokens@.len(),
            forall|i: int|
                0 <= i < s.links.len() ==> first_output_step_gives(
                    s.linked.steps(),
                    t.old.links(),
                    t.old.delivery.emitter(),
                    #[trigger] s.tokens@[i],
                    v.ends@[i],
                ),
    {
        Self::lemma_links_apart(mid, t, v, s);
        assert(t.old.holds() && forall|i: int|
            0 <= i < v.parts@.len() ==> stages_match_link(
                t.old.handle.steps(),
                (#[trigger] v.parts@[i]).link,
                t.old.links(),
                v.ends@[i],
            )) by {
            reveal(ExecutionState::can_send);
        }
        t.old.lemma_rule_links();
        let (a, b, l, e) = (
            t.old.handle.steps(),
            s.linked.steps(),
            t.old.links(),
            t.old.delivery.emitter(),
        );
        lemma_first_ends(a, s.links, b, s.tokens, l);
        assert forall|i: int| 0 <= i < s.links.len() implies first_output_step_gives(
            b,
            l,
            e,
            #[trigger] s.tokens@[i],
            v.ends@[i],
        ) by {
            let k = s.links[i];
            assert(k == v.parts@[i].link);
            assert(may_link(a, k)) by {
                reveal(links_compatible);
            }
            if e.request_is_served(a.taker(k)) && a.requests().reqs.contains_key(a.taker(k)) {
                t.old.lemma_live_delivered_none(a.taker(k));
            }
            lemma_batched_request_begins(a, b, k, l, e, s.tokens@[i], v.ends@[i]);
        }
    }

    /// Nothing was delivered to the client of a served request before it: the emitter admits no
    /// later run's number.
    proof fn lemma_live_delivered_none(&self, q: ReqId)
        requires
            self.holds(),
            self.delivery.emitter().request_is_served(q),
            self.handle.steps().requests().reqs.contains_key(q),
        ensures
            self.handle.steps().requests().reqs[q].delivered.len() == 0,
    {
        let (a, t, e) = (self.later(), self.handle.steps().requests(), self.delivery.emitter());
        assert(runs_right(
            self.runs,
            self.handle.outputs().client_by_later_run(),
            may_resume(self.links()),
            e.submitted(),
            e.next_id(),
        ) && delivered_matches_outputs(a, t, self.path.startup().served().pe().codecs)) by {
            self.lemma_runs_right();
            self.lemma_delivered_matches_outputs();
        }
        assert(e.submitted().contains_key(q)) by {
            super::super::theorem::lemma_emitter_kept(*self);
            e.lemma_live_admitted::<L::Ops, R>(&self.path.startup().step_rule(), q);
            e.lemma_submitted(q);
        }
        reveal(coral_runtime_plugin::plugin::request_map::resumption::is_later);
        reveal(runs_right);
        reveal(delivered_matches_outputs);
    }

    /// `sent_begins`.
    pub(in crate::execution_state) proof fn lemma_begins_sent<'t>(
        mid: Self,
        t: SessionTransition<'a, P, L, R, F, B, K, W>,
        v: ReadyInvocation<'_, '_>,
        s: Sending<'t, L::Ops, R>,
    )
        requires
            mid.can_send(t.old, t.w, v),
            linked_as(t.old, v, s),
            notes_as(
                s.linked.steps(),
                (t.old.links(), t.old.resumptions()),
                v.x.requests@,
                v.ends@,
                s.kind,
                t.old.begun@,
                s.notes,
            ),
            no_first_output_missing(
                s.linked.steps(),
                t.old.links(),
                (s.tokens, v.ends@),
                t.old.begun@,
                s.notes,
            ),
            s.begins == first_output_steps_in(s.notes),
        ensures
            sent_begins(t, s),
    {
        Self::lemma_begins_give(mid, t, v, s);
        let (b, l, emit) = (s.linked.steps(), t.old.links(), t.old.delivery.emitter());
        assert forall|q: ReqId| #[trigger]
            note_reqs(s.notes).count(q) > 0 implies emit.request_is_served(q) by {
            reveal(notes_as);
            reveal(ExecutionState::can_send);
        }
        assert(forall|i: int|
            0 <= i < s.notes.len() ==> client_note(
                b,
                l,
                t.old.resumptions(),
                (#[trigger] s.notes[i]).0,
            )) by {
            reveal(notes_as);
        }
        assert(forall|i: int|
            0 <= i < s.notes.len() && (#[trigger] s.notes[i]).0.is_first_output
                ==> !t.old.begun@.contains_key(s.notes[i].0.req.0)) by {
            reveal(notes_as);
        }
        assert(forall|i: int, j: int|
            0 <= i < j < s.notes.len() && (#[trigger] s.notes[i]).0.is_first_output && (
            #[trigger] s.notes[j]).0.is_first_output ==> s.notes[i].0.req != s.notes[j].0.req) by {
            reveal(notes_as);
        }
        lemma_begins_noted(b, l, t.old.resumptions(), s.notes);
        lemma_begins_batched_requests(b, l, emit, (s.tokens, v.ends@), t.old.begun@, s.notes);
        assert(sent_begins(t, s)) by {
            reveal(sent_begins);
            assert forall|q: u64| #[trigger]
                s.begins.contains_key(q) implies !t.old.begun@.contains_key(q)
                && emit.request_is_served(ReqId(q)) by {
                lemma_begins_from(s.notes, q);
                let i = choose|i: int|
                    0 <= i < s.notes.len() && (#[trigger] s.notes[i]).0.is_first_output
                        && s.notes[i].0.req.0 == q && s.notes[i].0.step == first_output_steps_in(
                        s.notes,
                    )[q];
                assert(s.notes[i].0.req == ReqId(q));
                coral_runtime_execution::session::control::deliver::places::lemma_note_counts(
                    s.notes,
                    i,
                );
                assert(note_reqs(s.notes).count(ReqId(q)) > 0);
            }
        }
    }
}

/// A note that is marked as a first output is of its request's first output step: the note of a
/// later run is never marked so.
proof fn lemma_note_begins(b: Lineage, l: LinksV, r: GhostResumptions, x: StepNote)
    requires
        client_note(b, l, r, x),
        x.is_first_output,
    ensures
        ({
            let t = b.requests();
            t.reqs.contains_key(x.req) && t.reqs[x.req].last is Some && is_first_out(
                t,
                b.step_graph(),
                l,
                x.req,
                t.reqs[x.req].last->0,
                StepId(x.step as nat),
            )
        }),
{
    reveal(later_note);
}

/// Request `q` begins by the step of a note that is marked as a first output.
proof fn lemma_begins_by(
    b: Lineage,
    l: LinksV,
    r: GhostResumptions,
    notes: Seq<(StepNote, u32)>,
    q: u64,
)
    requires
        forall|i: int| 0 <= i < notes.len() ==> client_note(b, l, r, (#[trigger] notes[i]).0),
        first_output_steps_in(notes).contains_key(q),
    ensures
        ({
            let t = b.requests();
            t.reqs.contains_key(ReqId(q)) && t.reqs[ReqId(q)].last is Some && is_first_out(
                t,
                b.step_graph(),
                l,
                ReqId(q),
                t.reqs[ReqId(q)].last->0,
                StepId(first_output_steps_in(notes)[q] as nat),
            )
        }),
{
    lemma_begins_from(notes, q);
    let i = choose|i: int|
        0 <= i < notes.len() && (#[trigger] notes[i]).0.is_first_output && notes[i].0.req.0 == q
            && notes[i].0.step == first_output_steps_in(notes)[q];
    let x = notes[i].0;
    assert(client_note(b, l, r, x) && x.is_first_output && x.req == ReqId(q) && x.step
        == first_output_steps_in(notes)[q]);
    lemma_note_begins(b, l, r, x);
}

/// The one note of a request that is marked as its first output gives the step that the request
/// begins by.
proof fn lemma_begins_once(notes: Seq<(StepNote, u32)>, i: int)
    requires
        forall|i: int, j: int|
            0 <= i < j < notes.len() && (#[trigger] notes[i]).0.is_first_output && (
            #[trigger] notes[j]).0.is_first_output ==> notes[i].0.req != notes[j].0.req,
        0 <= i < notes.len() && notes[i].0.is_first_output,
    ensures
        first_output_steps_in(notes).contains_pair(notes[i].0.req.0, notes[i].0.step),
{
    let q = notes[i].0.req.0;
    lemma_begins_has(notes, i);
    lemma_begins_from(notes, q);
    let j = choose|j: int|
        0 <= j < notes.len() && (#[trigger] notes[j]).0.is_first_output && notes[j].0.req.0 == q
            && notes[j].0.step == first_output_steps_in(notes)[q];
    assert(notes[j].0.req == notes[i].0.req);
    assert(!(i < j) && !(j < i));
}

/// **What the notes begin**: each request by its first output step, which is the step of its one
/// note that is marked as a first output.
proof fn lemma_begins_noted(b: Lineage, l: LinksV, r: GhostResumptions, notes: Seq<(StepNote, u32)>)
    requires
        forall|i: int| 0 <= i < notes.len() ==> client_note(b, l, r, (#[trigger] notes[i]).0),
        forall|i: int, j: int|
            0 <= i < j < notes.len() && (#[trigger] notes[i]).0.is_first_output && (
            #[trigger] notes[j]).0.is_first_output ==> notes[i].0.req != notes[j].0.req,
    ensures
        forall|q: u64| #[trigger]
            first_output_steps_in(notes).contains_key(q) ==> ({
                let t = b.requests();
                t.reqs.contains_key(ReqId(q)) && t.reqs[ReqId(q)].last is Some && is_first_out(
                    t,
                    b.step_graph(),
                    l,
                    ReqId(q),
                    t.reqs[ReqId(q)].last->0,
                    StepId(first_output_steps_in(notes)[q] as nat),
                )
            }),
        forall|i: int|
            0 <= i < notes.len() && (#[trigger] notes[i]).0.is_first_output
                ==> first_output_steps_in(notes).contains_pair(notes[i].0.req.0, notes[i].0.step),
{
    assert forall|q: u64| #[trigger] first_output_steps_in(notes).contains_key(q) implies ({
        let t = b.requests();
        t.reqs.contains_key(ReqId(q)) && t.reqs[ReqId(q)].last is Some && is_first_out(
            t,
            b.step_graph(),
            l,
            ReqId(q),
            t.reqs[ReqId(q)].last->0,
            StepId(first_output_steps_in(notes)[q] as nat),
        )
    }) by {
        lemma_begins_by(b, l, r, notes, q);
    }
    assert forall|i: int|
        0 <= i < notes.len() && (
        #[trigger] notes[i]).0.is_first_output implies first_output_steps_in(notes).contains_pair(
        notes[i].0.req.0,
        notes[i].0.step,
    ) by {
        lemma_begins_once(notes, i);
    }
}

/// **No served request that begins is left out**: its batched request gives an output, so it has a
/// note that is marked as its first output.
proof fn lemma_begins_batched_requests<S, W>(
    b: Lineage,
    l: LinksV,
    e: Emitter<S, W>,
    o: (Ragged<StepHandle>, Seq<BatchedRequestEnds>),
    begun: Map<u64, usize>,
    notes: Seq<(StepNote, u32)>,
)
    requires
        no_first_output_missing(b, l, o, begun, notes),
        forall|i: int|
            0 <= i < o.0@.len() ==> first_output_step_gives(b, l, e, #[trigger] o.0@[i], o.1[i]),
    ensures
        forall|i: int|
            0 <= i < o.0@.len() ==> (b.fact((#[trigger] o.0@[i]).last()) matches Some(f) && (
            f.step is Some && e.request_is_served(f.req) && !begun.contains_key(f.req.0)
                && b.requests().reqs[f.req].last is Some && first_out_ok(
                b.requests(),
                b.step_graph(),
                l,
                f.req,
                b.requests().reqs[f.req].last->0,
                f.step->0,
            ) ==> first_output_steps_in(notes).contains_key(f.req.0))),
{
    hide(first_out_ok);
    assert forall|i: int| 0 <= i < o.0@.len() implies (b.fact(
        (#[trigger] o.0@[i]).last(),
    ) matches Some(f) && (f.step is Some && e.request_is_served(f.req) && !begun.contains_key(
        f.req.0,
    ) && b.requests().reqs[f.req].last is Some && first_out_ok(
        b.requests(),
        b.step_graph(),
        l,
        f.req,
        b.requests().reqs[f.req].last->0,
        f.step->0,
    ) ==> first_output_steps_in(notes).contains_key(f.req.0))) by {
        assert(first_output_step_gives(b, l, e, o.0@[i], o.1[i]));
        reveal(no_first_output_missing);
        let q = b.fact(o.0@[i].last())->0.req;
        if has_note(notes, q) {
            let j = choose|j: int|
                0 <= j < notes.len() && (#[trigger] notes[j]).0.is_first_output && notes[j].0.req
                    == q;
            lemma_begins_has(notes, j);
        }
    }
}

/// `first_output_step_gives` of one batched request, which the link `k` made: its last step may be
/// its request's first output step where the link said so (`may_end_at_first_output`).
proof fn lemma_batched_request_begins<S, W>(
    a: Lineage,
    b: Lineage,
    k: StepsToLink,
    lk: LinksV,
    e: Emitter<S, W>,
    o: Seq<StepHandle>,
    r: BatchedRequestEnds,
)
    requires
        a.inv(),
        may_link(a, k),
        batched_request_made(a, b, k, o, lk),
        stages_match_link(a, k, lk, r),
        e.request_is_served(a.taker(k)) && a.requests().reqs.contains_key(a.taker(k))
            ==> a.requests().reqs[a.taker(k)].delivered.len() == 0,
    ensures
        first_output_step_gives(b, lk, e, o, r),
{
    hide(first_out_ok);
    if e.request_is_served(a.taker(k)) && a.may_end_at_first_output(k) {
        a.lemma_first_end_gives(k);
        assert(gives_as(a, k, r.gives)) by {
            reveal(stages_match_link);
        }
    }
}

/// The batched request that ends in the step token `o.last()` gives an output, if its last step may
/// be the first output step of a served request.
spec fn first_output_step_gives<S, W>(
    b: Lineage,
    lk: LinksV,
    e: Emitter<S, W>,
    o: Seq<StepHandle>,
    r: BatchedRequestEnds,
) -> bool {
    b.fact(o.last()) matches Some(f) && (f.step is Some && e.request_is_served(f.req)
        && b.requests().reqs[f.req].last is Some && first_out_ok(
        b.requests(),
        b.step_graph(),
        lk,
        f.req,
        b.requests().reqs[f.req].last->0,
        f.step->0,
    ) ==> r.gives.count > 0)
}

/// The step tokens of a link are live once all links are made.
proof fn lemma_token_live(
    a: Lineage,
    links: Seq<StepsToLink>,
    b: Lineage,
    o: Ragged<StepHandle>,
    i: int,
    j: int,
)
    requires
        linked_in_turn(a, links, b, o),
        0 <= i < o@.len() && 0 <= j < o@[i].len(),
    ensures
        b.fact(o@[i][j]) is Some,
{
    reveal(linked_in_turn);
    reveal(linked_through);
    let ls = choose|ls: Seq<Lineage>| #[trigger] linked_through(ls, a, links, b, o);
    assert(coral_runtime_session_tables::lineage::linked_each(ls, links, o)) by {
        reveal(coral_runtime_session_tables::lineage::linked_each);
    }
    assert(ls[i].inv() && ls[i + 1].linked(ls[i], links[i], o@[i]));
    Lineage::lemma_linked_live(ls[i], ls[i + 1], links[i], o@[i], j);
    lemma_fact_through(ls, links, o, i + 1, links.len() as int, o@[i][j]);
}

/// As many places are held as the batched requests have outputs.
pub(in crate::execution_state) proof fn lemma_emits_len(
    r: GhostResumptions,
    xs: Seq<coral_runtime_execution::session::control::rows::BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    n: int,
)
    requires
        0 <= n,
    ensures
        emit_reqs(r, xs, ends, n).len() == outputs_given_below(ends, n),
    decreases n,
{
    broadcast use vstd::multiset::group_multiset_axioms;

    if n > 0 {
        lemma_emits_len(r, xs, ends, n - 1);
        lemma_more_len(
            emit_reqs(r, xs, ends, n - 1),
            client(r, xs[n - 1].steps.req),
            ends[n - 1].gives.count as nat,
        );
    } else {
        assert(Multiset::<ReqId>::empty().len() == 0);
    }
}

/// `more_of` holds `k` more.
proof fn lemma_more_len(m: Multiset<ReqId>, q: ReqId, k: nat)
    ensures
        more_of(m, q, k).len() == m.len() + k,
    decreases k,
{
    broadcast use vstd::multiset::group_multiset_axioms;

    if k > 0 {
        lemma_more_len(m, q, (k - 1) as nat);
    }
}

/// No batched request gives an output, so no place is held.
proof fn lemma_none_emits(
    r: GhostResumptions,
    xs: Seq<coral_runtime_execution::session::control::rows::BatchedRequestNumbers>,
    ends: Seq<BatchedRequestEnds>,
    n: int,
)
    requires
        n <= ends.len(),
        forall|i: int| 0 <= i < ends.len() ==> (#[trigger] ends[i]).gives.count == 0,
    ensures
        emit_reqs(r, xs, ends, n) == Multiset::<ReqId>::empty(),
    decreases n,
{
    if n > 0 {
        lemma_none_emits(r, xs, ends, n - 1);
        assert(ends[n - 1].gives.count == 0);
    }
}

/// **The last input step of a record of one request is its request's**: a step that the record
/// adds, or one that the request had.
proof fn lemma_one_line<O: OpList, R: StepRule<O>>(
    h: EngineHandle<O, R>,
    l: EngineHandle<O, R>,
    parts: Seq<InvocationPart<'_>>,
    xs: Seq<BatchedRequestNumbers>,
    o: Ragged<StepHandle>,
    last_step: OneRequestInvocation,
)
    requires
        h.inv() && l.inv() && parts.len() == 1 && o@.len() == 1,
        links_next(h.steps(), parts, xs),
        linked_in_turn(h.steps(), links_of(parts), l.steps(), o),
        steps_are(l.steps(), o@[0].last(), xs[0].steps),
        last_step_matches_link(h.steps(), parts[0].link, last_step),
    ensures
        line(l.steps().requests().steps, last_step.input.last()).req == Some(xs[0].steps.req),
{
    let (d0, d1, k, r) = (h.steps(), l.steps(), parts[0].link, xs[0].steps);
    assert(link_ready(d0, parts[0].link) && next_are(d0, k, r.first as int, r) && r.first
        == d0.step_graph().steps.len()) by {
        reveal(links_next);
    }
    h.lemma_steps();
    l.lemma_steps();
    lemma_next_first(d0, k, r.first as int, r);
    // A record of one request takes in tokens of its input or goes on from it: none of its tokens
    // is fed, or was delivered to the client before.
    assert(!(k.take is Fed) && !(k.take is Delivered)) by {
        lemma_one_rows(d0, k);
    }
    if k.take is Input {
        lemma_line_new(d0, d1, k, o@[0].last(), r, last_step);
    } else {
        assert(d0.requests().steps.is_prefix_of(d1.requests().steps)) by {
            lemma_linked_in_turn(d0, links_of(parts), d1, o);
        }
        lemma_line_old(d0, d1, k, last_step);
    }
}

/// The record takes the input in: its last new step is the last input step.
proof fn lemma_line_new(
    d0: Lineage,
    d1: Lineage,
    k: StepsToLink,
    t: StepHandle,
    r: BatchedRequestSteps,
    last_step: OneRequestInvocation,
)
    requires
        d1.inv() && steps_are(d1, t, r) && k.take is Input,
        r.first == d0.step_graph().steps.len() && r.count >= 1 && r.count == new_steps(
            d0.schema(),
            k,
        ),
        runs_one(d0, k) && last_step == last_step_of_link(d0, k),
    ensures
        line(d1.requests().steps, last_step.input.last()).req == Some(r.req),
{
    lemma_one_rows(d0, k);
    lemma_steps_chain(d1, t, r);
    lemma_steps_req(d1, t, r);
    let c = d1.fact(t)->0.chain;
    lemma_numbers_at(c, r, r.count - 1);
    assert(c.last() == d1.fact(t)->0.step->0) by {
        d1.lemma_chain_parents(t);
    }
    assert(last_step.input.last() == c.last());
    d1.lemma_line_of(t);
}

/// The record goes on from the input: the last input step is the one that the link has for its
/// parent there.
proof fn lemma_line_old(d0: Lineage, d1: Lineage, k: StepsToLink, last_step: OneRequestInvocation)
    requires
        d0.inv() && shape_ok(d0.schema(), k) && d0.live_ok(k) && k.take is Parent,
        d0.requests().steps.is_prefix_of(d1.requests().steps),
        runs_one(d0, k) && last_step == last_step_of_link(d0, k),
    ensures
        line(d1.requests().steps, last_step.input.last()).req == Some(d0.taker(k)),
{
    let p = k.parent(d0.input_parent_index(k));
    lemma_one_rows(d0, k);
    d0.lemma_fits(k);
    d0.lemma_parent_live(k, d0.input_parent_index(k));
    assert(last_step.input.last() == d0.fact(p)->0.step->0) by {
        d0.lemma_chain_parents(p);
    }
    d0.lemma_line_of(p);
    let i = last_step.input.last().0 as int;
    let n = d0.requests().steps.len() as int;
    assert(d1.requests().steps.subrange(0, n)[i] == d1.requests().steps[i]);
}

} // verus!
