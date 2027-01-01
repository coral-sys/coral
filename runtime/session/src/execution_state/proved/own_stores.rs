//! **The stores of the library's own kinds** keep every record that was submitted
//! (`clauses::own_right`), as it was noted (`clauses::own_stores_match_records`): through a call
//! that submits nothing, and through a submission.
use super::super::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::steps::quiet::quiet_beside;
use super::super::steps::submit::Sending;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{
    on_list, sent_ghosts, sent_links, sent_notes, sent_path, sent_record, submitted,
};
#[cfg(verus_keep_ghost)]
use super::{
    written::{
        goes_on, lemma_before_sent, lemma_kinds_sent, lemma_quiet_goes_on, lemma_sent_goes_on,
    },
    written_tokens::lemma_token_made,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::opened_plans::tables_opened;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{
    lemma_build_asked, lemma_later_parts, lemma_submit_listed,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_states::{no_store, SpecUnitWords};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    served_list::{units_per_request_by_store, units_per_request_in_tables},
    store_driver::keeps_none,
};
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_execution::session::names::SubmittedAs,
    coral_runtime_table_checks::store_driver::{StoresWithHistories, RequestStores},
    coral_spec::execution::run::written::SubmittedInvocation,
};
#[cfg(verus_keep_ghost)]
use super::super::steps::{
    submit::{kind_matches_links, steps_between},
    told_rows::{asked_ahead, lemma_asked_rows, one_step_at_most},
};
#[cfg(verus_keep_ghost)]
use super::{
    kind::lemma_submit_kind,
    told_linked::{lemma_asked_linked, lemma_told_stays},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::frame_names::{
    batch_steps,
    told::{grows, lemma_told_batch, told_batch, Telling},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::lineage::{lemma_linked_in_turn, linked_in_turn};
use vstd::prelude::*;

verus! {

/// A call that submits nothing.
pub(in crate::execution_state) proof fn lemma_quiet_own<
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
        own_right(
            t.new.own,
            t.new.path.view().next as nat,
            t.new.reads.collected() as nat,
            t.new.fault is Some,
        ),
        own_stores_match_records(
            t.new.own,
            t.new.kinds@,
            t.new.path.view().lists.2,
            telling(t.new.handle.steps()),
        ),
        own_opened::<L::Kinds, K::Unit>(
            t.new.path.view().opened.1.raw,
            t.new.path.view().opened.1.keys.parts,
            t.new.own.drivers().units(),
            t.new.own.plans(),
            t.new.path.view().opened.0.spec_plans(),
        ),
        own_followed(
            t.new.own,
            t.new.recurrent_states,
            t.new.handle.states_name(),
            t.new.handle.steps().step_graph().steps.len(),
        ),
{
    lemma_quiet_goes_on(t);
    t.old.lemma_own_right();
    t.old.lemma_own_stores_match_records();
    t.old.lemma_own_opened();
    t.old.lemma_own_followed();
    reveal(quiet_beside);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    reveal(own_stores_match_records);
}

/// **The words of a submission**: those of the older records stay, and the record's own are the
/// ones that its block was checked for.
pub(super) proof fn lemma_words_sent<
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
            let (x0, x1, k) = (
                t.old.written(),
                t.new.written(),
                (t.old.path.view().next + s.updates()) as int,
            );
            &&& forall|j: int, w: Seq<SpecUnitWords>| #[trigger] (x0.gave)(j, w) ==> (x1.gave)(j, w)
            &&& (x1.gave)(k, s.c.record().made().words) || no_store(
                x1.opened[s.at.plan as int].spec_table_places().recurrent_states@,
            )
        }),
{
    t.old.lemma_own_opened();
    t.old.lemma_path_state();
    t.old.lemma_own_right();
    t.old.lemma_numbers_right();
    reveal(sent_links);
    reveal(sent_ghosts);
    let (a, b) = (t.old.own, t.new.own);
    assert forall|j: int, w: Seq<SpecUnitWords>| a.gave(j, w) implies #[trigger] b.gave(j, w) by {
        assert(b.recorded_actions()[j] == a.recorded_actions()[j]);
    }
    // A plan that keeps nothing in the stores has no table of one.
    if b.recorded_actions().last() is None {
        let (p, q) = (t.old.path.view(), s.at.plan as int);
        let (opened, st) = (
            p.opened.0.spec_plans(),
            p.opened.0.spec_plans()[q].spec_table_places().recurrent_states@,
        );
        assert(q < opened.len()) by {
            reveal(sent_record);
            lemma_build_asked(p, s.g, q);
        }
        lemma_before_sent(t, s);
        assert(t.new.path.view().opened == p.opened) by {
            let (p1, d) = (t.new.path.view(), t.old.path.startup().served().d());
            reveal(sent_path);
            lemma_submit_listed((p, p1), s.tables, s.c, s.at, s.r, d);
            lemma_later_parts(p, p1);
        }
        assert(own_opened::<L::Kinds, K::Unit>(
            p.opened.1.raw,
            p.opened.1.keys.parts,
            a.drivers().units(),
            a.plans(),
            opened,
        ));
        assert(a.plans()@[q] == units_per_request_by_store(st) && q < a.plans()@.len()) by {
            reveal(own_opened);
            reveal(tables_opened);
            assert(opened[q] == opened[q]);
        }
        lemma_keeps(a);
        assert(no_store(st)) by {
            reveal(keeps_none);
            reveal(no_store);
            assert forall|g: int| 0 <= g < st.len() implies #[trigger] st[g] is None by {
                assert(a.keeps(q)[g] == units_per_request_in_tables(st[g]));
            }
        }
    }
}

/// A submission, including one that failed.
pub(in crate::execution_state) proof fn lemma_submit_own<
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
        own_right(
            t.new.own,
            t.new.path.view().next as nat,
            t.new.reads.collected() as nat,
            t.new.fault is Some,
        ),
        own_stores_match_records(
            t.new.own,
            t.new.kinds@,
            t.new.path.view().lists.2,
            telling(t.new.handle.steps()),
        ),
        own_opened::<L::Kinds, K::Unit>(
            t.new.path.view().opened.1.raw,
            t.new.path.view().opened.1.keys.parts,
            t.new.own.drivers().units(),
            t.new.own.plans(),
            t.new.path.view().opened.0.spec_plans(),
        ),
        own_followed(
            t.new.own,
            t.new.recurrent_states,
            t.new.handle.states_name(),
            t.new.handle.steps().step_graph().steps.len(),
        ),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    lemma_submitted_stores_match(t, s);
    lemma_before_sent(t, s);
    // The next record number after the call: the one after the record, or at most the record's own
    // where the path failed.
    assert(p1.next <= p0.next + s.updates() + 1 && (s.r is Ok ==> p1.next == p0.next + s.updates()
        + 1)) by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
    }
    assert(p1.opened == p0.opened) by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
        lemma_later_parts(p0, p1);
    }
    assert(t.new.handle.states_name() == s.linked.states_name() && t.new.handle.steps()
        == s.linked.steps()) by {
        reveal(sent_links);
    }
    t.old.lemma_own_right();
    t.old.lemma_own_stores_match_records();
    t.old.lemma_own_opened();
    t.old.lemma_own_followed();
    t.old.lemma_path_state();
    reveal(sent_notes);
    reveal(sent_ghosts);
}

/// **The list after a submission, in terms of its own parts**: the older records, `u` updates, and
/// the last one, if it is on the list. `sent`: what that one is noted as, its plan and its words.
/// Nothing of a session is named here, so the proof has only these few facts before it.
proof fn lemma_own_stores_match_after_submit<S: RequestStores>(
    stores: (StoresWithHistories<S>, StoresWithHistories<S>),
    u: nat,
    sent: (SubmittedAs, int, Seq<SpecUnitWords>),
    old: (Seq<SubmittedAs>, Seq<SubmittedInvocation>),
    new: (Seq<SubmittedAs>, Seq<SubmittedInvocation>),
    told: (Telling, Telling),
)
    requires
        own_stores_match_records(stores.0, old.0, old.1, told.0)
            && stores.0.recorded_actions().len() == old.0.len() && library_stores_after_submission(
            stores.0,
            stores.1,
            u,
            sent,
            told_batch(told.1, store_batch(sent.0)),
        ),
        stores.1.recorded_actions().last() is Some ==> told_right(
            told.1,
            store_batch(sent.0),
            stores.0.keeps(sent.1),
        ),
        told.0.across == told.1.across && grows(told.0.graph, told.1.graph),
        new.0.len() <= old.0.len() + u + 1,
        forall|j: int| 0 <= j < old.0.len() ==> #[trigger] new.0[j] == old.0[j],
        forall|j: int| 0 <= j < old.0.len() ==> #[trigger] new.1[j] == old.1[j],
        forall|j: int|
            old.0.len() <= j < new.0.len() && j < old.0.len() + u ==> (
            #[trigger] new.0[j]) is Update,
        new.0.len() == old.0.len() + u + 1 ==> new.0.last() == sent.0 && new.1[(old.0.len()
            + u) as int].plan == sent.1 && (sent.0 is Tokens || sent.0 is OneRequest),
    ensures
        own_stores_match_records(stores.1, new.0, new.1, told.1),
{
    let ((a, b), n) = (stores, old.0.len());
    reveal(own_stores_match_records);
    assert forall|j: int| 0 <= j < new.0.len() implies said_as(
        b,
        j,
        #[trigger] new.0[j],
        new.1[j].plan as int,
        told.1,
    ) by {
        if j < n {
            assert(new.1[j] == old.1[j]);
            assert(said_as(a, j, old.0[j], old.1[j].plan as int, told.0));
            if a.recorded_actions()[j] is Some && (old.0[j] is Tokens || old.0[j] is OneRequest) {
                lemma_told_stays(
                    told.0,
                    told.1,
                    store_batch(old.0[j]),
                    a.keeps(old.1[j].plan as int),
                );
            }
        } else if j < n + u {
            assert(new.0[j] is Update);
        } else {
            assert(b.recorded_actions()[j] == b.recorded_actions().last());
        }
    }
}

/// The older records on the list stay as they were through a submission.
proof fn lemma_older_given<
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
        t.old.written().next == t.old.written().kinds.len() && t.old.written().lists.2.len()
            == t.old.written().kinds.len(),
        forall|j: int|
            0 <= j < t.old.written().kinds.len() ==> #[trigger] t.new.written().lists.2[j]
                == t.old.written().lists.2[j],
{
    let (x0, x1) = (t.old.written(), t.new.written());
    lemma_before_sent(t, s);
    assert forall|j: int| 0 <= j < x0.kinds.len() implies #[trigger] x1.lists.2[j]
        == x0.lists.2[j] by {
        lemma_sent_goes_on(t, s);
        reveal(goes_on);
    }
}

/// Where a submission lists a record of its own, after those of its updates, that record is of
/// tokens or the last one, and it has the submission's plan.
proof fn lemma_own_given<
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
        t.new.written().kinds.len() == t.old.written().kinds.len() + s.updates() + 1,
    ensures
        t.new.written().kinds.last() == s.kind && (s.kind is Tokens || s.kind is OneRequest),
        t.new.written().lists.2[(t.old.written().kinds.len() + s.updates()) as int].plan
            == s.at.plan,
{
    lemma_kinds_sent(t, s);
    lemma_before_sent(t, s);
    assert(on_list(t, s));
    lemma_token_made(t, s);
    reveal(sent_path);
    lemma_submit_listed(
        (t.old.path.view(), t.new.path.view()),
        s.tables,
        s.c,
        s.at,
        s.r,
        t.old.path.startup().served().d(),
    );
}

/// **The stores were told of the record what the step graph says, once its steps are linked.**
proof fn lemma_sent_told<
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
            let (a, b) = (t.old.handle.steps(), t.new.handle.steps());
            &&& telling(a).across == telling(b).across && grows(a.step_graph(), b.step_graph())
            &&& t.new.own.recorded_actions().last() is Some ==> told_batch(
                telling(b),
                store_batch(s.kind),
            ) == asked_ahead(a, s.links, store_batch(s.kind)) && told_right(
                telling(b),
                store_batch(s.kind),
                t.old.own.keeps(s.at.plan as int),
            )
        }),
{
    let (h, a, b) = (t.old.handle, t.old.handle.steps(), t.new.handle.steps());
    lemma_submit_kind(t, s);
    assert(h.inv() && t.new.handle.inv() && b == s.linked.steps() && linked_in_turn(
        a,
        s.links,
        b,
        s.tokens,
    ) && forall|i: int| 0 <= i < s.links.len() ==> h.available(#[trigger] s.links[i])) by {
        t.old.lemma_engine_right();
        reveal(engine_right);
        reveal(sent_links);
    }
    lemma_linked_in_turn(a, s.links, b, s.tokens);
    h.lemma_steps();
    t.new.handle.lemma_steps();
    assert(grows(a.step_graph(), b.step_graph())) by {
        reveal(grows);
        assert forall|i: int|
            0 <= i < a.step_graph().steps.len() implies #[trigger] b.step_graph().steps[i]
            == a.step_graph().steps[i] by {
            assert(b.step_graph().steps.subrange(0, a.step_graph().steps.len() as int)[i]
                == b.step_graph().steps[i]);
        }
    }
    if t.new.own.recorded_actions().last() is Some {
        assert(one_step_at_most(a, store_batch(s.kind), t.old.own.keeps(s.at.plan as int))) by {
            reveal(sent_ghosts);
        }
        if let SubmittedAs::Tokens(bt) = s.kind {
            assert(kind_matches_links(a, s.links, s.kind) && s.g.keys.steps() == batch_steps(
                bt.den(),
                bt.den().len() as int,
            ) && s.g.keys.steps() == steps_between(
                a.step_graph().steps.len(),
                b.step_graph().steps.len(),
            )) by {
                reveal(sent_record);
                bt.lemma_batch();
            }
            lemma_asked_linked(a, s.links, b, s.tokens, bt, t.old.own.keeps(s.at.plan as int));
        } else {
            let none = store_batch(s.kind);
            assert(none =~= Seq::empty());
            lemma_asked_rows(a, s.links, none);
            lemma_told_batch(telling(b), none);
            assert(told_batch(telling(b), none) =~= none);
            reveal(told_right);
            reveal(one_step_at_most);
        }
    }
}

/// Every record on the list has done in the stores what it is noted as: an older one stays, an
/// update did nothing, and the last one is the submission's own.
proof fn lemma_submitted_stores_match<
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
        own_stores_match_records(
            t.new.own,
            t.new.kinds@,
            t.new.path.view().lists.2,
            telling(t.new.handle.steps()),
        ),
{
    let (x0, x1, u) = (t.old.written(), t.new.written(), s.updates());
    let (a, b, n) = (t.old.own, t.new.own, x0.kinds.len());
    let sent = (s.kind, s.at.plan as int, s.c.record().made().words);
    let told = (telling(t.old.handle.steps()), telling(t.new.handle.steps()));
    lemma_sent_told(t, s);
    lemma_kinds_sent(t, s);
    lemma_older_given(t, s);
    assert(own_stores_match_records(a, x0.kinds, x0.lists.2, told.0) && a.recorded_actions().len()
        == n) by {
        reveal(ExecutionState::state_holds);
        lemma_before_sent(t, s);
    }
    assert(library_stores_after_submission(a, b, u, sent, told_batch(told.1, store_batch(s.kind))))
        by {
        reveal(sent_ghosts);
    }
    if x1.kinds.len() == n + u + 1 {
        lemma_own_given(t, s);
    }
    lemma_own_stores_match_after_submit(
        (a, b),
        u,
        sent,
        (x0.kinds, x0.lists.2),
        (x1.kinds, x1.lists.2),
        told,
    );
}

} // verus!
