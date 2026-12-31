//! **What each record that copies is about still belongs to its request**
//! (`copies_written::copies_right`), through a call that submits nothing, a submission, a pass, and
//! at the start. The lemma that they all use is `lemma_copies_go_on`: a call only adds records.
use super::super::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use super::super::clauses::*;
#[cfg(verus_keep_ghost)]
use super::super::{
    restored_by_record::{restore_fits, left_there, took},
    copies_filled::*,
    copies_held::*,
    copies_written::*,
    pages_named::{is_copying, named_by, says_out, written_by},
    pages_seen::*,
    restore_has_no_users::{lemma_back_owes_no_state, lemma_back_owes_none},
    own_state_restored::{restored_state_left, lemma_left_back},
    offload_has_no_writers::{lemma_out_owes_none, offload_writers_seen},
    states_held::{
        lemma_back_unit_held, lemma_out_unit_held, lemma_restored_state_said, lemma_said_nothing,
        lemma_said_step, lemma_shared_state_copies_seen, no_unit,
    },
};
#[cfg(verus_keep_ghost)]
use super::super::steps::quiet::quiet_beside;
use super::super::steps::propose::Passing;
#[cfg(verus_keep_ghost)]
use super::super::steps::propose::{
    restore_submitted_right, copy_ready, pass_listed, pass_sent, passed_out,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::open::offload_plans::{restores_one, RestorePlan};
use super::super::steps::submit::Sending;
#[cfg(verus_keep_ghost)]
use super::super::steps::submit::{sent_ghosts, sent_links, sent_notes, sent_path, submitted};
#[cfg(verus_keep_ghost)]
use super::{
    passed::{lemma_passed},
    written::{
        goes_on, lemma_before_sent, lemma_kinds_sent, lemma_quiet_goes_on, lemma_sent_goes_on,
        lemma_taken_sent,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::{
    calls::given::{lemma_later_parts, lemma_submit_listed},
    calls::path_later,
    ends_kept::{lemma_handed_len, lemma_later_handed},
    restored_from_slot::lemma_restored_from_slot_stays,
    submit::copy::{copy_gives, lemma_copy_listed},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::{
    request_cells::{
        host_transfers::CopyHold,
        states_seen::{units_of, units_since},
        copy_conflicts::requests_conflict_free,
    },
    store_driver::{
        restores_one_state, lemma_records_longer, records_longer, batch_named, skipped, tells,
        cells_of_actions, RestoredStateAt, RequestStores, SaidWords,
    },
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::control::prefix_cache::transfers::{
    copy_was_restored,
    took::{lemma_list_longer, lemma_move_of_state},
};
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::concurrent_copies::PageAt;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::request_cells::RequestSlotPages;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::BufferId;
#[cfg(verus_keep_ghost)]
use super::super::steps::told_rows::asked_ahead;
use vstd::prelude::*;

verus! {

/// How the states before and after a call are related, as `copies_go_on` asks it.
pub(in crate::execution_state) open spec fn only_adds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
) -> bool {
    let (p0, p1, a, b) = (old.path.view(), new.path.view(), old.handle.taken(), new.handle.taken());
    &&& path_later(p0, p1) && p1.opened == p0.opened && p1.pools == p0.pools && p1.stores
        == p0.stores && new.handle.chain_stores() == old.handle.chain_stores()
    &&& old.kinds@.is_prefix_of(new.kinds@) && p0.lists.2.is_prefix_of(p1.lists.2)
        && a.is_prefix_of(b)
    &&& forall|i: int|
        a.len() <= i < b.len() && i < old.kinds@.len() ==> (#[trigger] b[i]).requests.len() == 0
    &&& new.own.drivers().units() == old.own.drivers().units() && records_longer(
        old.own.records(),
        new.own.records(),
    ) && old.own.recorded_actions().is_prefix_of(new.own.recorded_actions())
}

/// So the clause's own view of the session goes on.
pub(in crate::execution_state) proof fn lemma_view_goes_on<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, new: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        old.state_holds(),
        only_adds(old, new),
    ensures
        copies_go_on(old.copied(), new.copied()) && copies_right(old.copied()),
        old.copied().kinds == old.kinds@ && new.copied().kinds == new.kinds@ && new.copied().records
            == new.path.view().lists.2,
{
    let (a, b) = (old.copied(), new.copied());
    lemma_later_parts(old.path.view(), new.path.view());
    assert(copies_right(a) && written_right(old.written()) && old.own.right()
        && own_stores_match_records(
        old.own,
        old.kinds@,
        old.path.view().lists.2,
        telling(old.handle.steps()),
    )) by {
        reveal(ExecutionState::state_holds);
    }
    assert(a.kinds.len() == a.records.len()) by {
        reveal(written_right);
    }
    assert(a.kinds.len() <= old.own.recorded_actions().len()) by {
        reveal(own_stores_match_records);
    }
    old.own.lemma_records_len();
    old.own.lemma_words(0);
    old.own.lemma_words_grow(&new.own);
    assert(b.chain =~= a.chain && b.of =~= a.of && b.caches =~= a.caches);
    assert(b.store_about =~= a.store_about);
    assert(b.came =~= a.came);
    assert forall|jk: (int, int), ae: (BufferId, BufferId), n: nat|
        (a.one_slot)(jk, ae, n) implies #[trigger] (b.one_slot)(jk, ae, n) by {
        lemma_restored_from_slot_stays(old.path.view(), new.path.view(), jk, ae, n);
    }
    reveal(records_longer);
    reveal(copies_go_on);
}

/// And what is said of the places in the host's memory still holds with it.
pub(in crate::execution_state) proof fn lemma_filled_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, new: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        old.state_holds() && new.copying == old.copying && call_fills_match(
            old.copied(),
            old.copying,
            old.policy,
            new.policy,
        ),
        old.kinds@.is_prefix_of(new.kinds@) && old.path.view().lists.2.is_prefix_of(
            new.path.view().lists.2,
        ) && new.path.view().opened == old.path.view().opened,
    ensures
        host_places_filled(new.copied(), new.copying, new.policy.host_cache),
{
    assert(host_places_filled(old.copied(), old.copying, old.policy.host_cache)) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_filled_goes_on(old.copied(), new.copied(), old.copying, old.policy, new.policy);
}

/// **And each record was submitted after every end that it has to wait for among the pages**
/// (`pages_seen`): the older ones wait for what they waited for before, and a new one has to have
/// what it shares collected before the call, which the path had seen by then.
proof fn lemma_seen_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    own: bool,
)
    requires
        old.state_holds() && copies_go_on(old.copied(), new.copied()),
        path_later(old.path.view(), new.path.view()) && new.path.inv() && new.kinds@.len()
            == new.path.view().lists.2.len(),
        forall|k: int|
            old.kinds@.len() <= k < new.kinds@.len() ==> #[trigger] shared_records_seen(
                new.copied(),
                k,
                old.reads.collected(),
                own,
            ),
    ensures
        pages_seen(new.copied(), new.path.view().finished_at_submission, own),
{
    let (p0, p1, a, b) = (old.path.view(), new.path.view(), old.copied(), new.copied());
    assert(pages_seen(a, p0.finished_at_submission, own) && old.reads.collected()
        <= p0.finished_records) by {
        reveal(ExecutionState::state_holds);
        reveal(numbers_right);
    }
    new.path.lemma_inv_state();
    lemma_handed_len(p1, new.path.startup().served().d());
    lemma_later_handed(p0, p1);
    assert(p0.finished_at_submission.len() == a.kinds.len()) by {
        reveal(pages_seen);
    }
    assert forall|k: int| a.kinds.len() <= k < b.kinds.len() implies shared_records_seen(
        b,
        k,
        #[trigger] p1.finished_at_submission[k],
        own,
    ) by {
        assert(shared_records_seen(b, k, old.reads.collected(), own));
        lemma_more_shared_records_seen(
            b,
            k,
            old.reads.collected(),
            p1.finished_at_submission[k],
            own,
        );
    }
    lemma_pages_seen_on(a, b, p0.finished_at_submission, p1.finished_at_submission, own);
}

/// **What the copies hold is still held**: a call releases only what belonged to copies that were
/// collected (`holds_preserved_until_seen`), and each new copy on the list holds its pages already.
pub(in crate::execution_state) proof fn lemma_holds_kept<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(old: ExecutionState<'a, P, L, R, F, B, K, W>, new: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        old.state_holds() && copies_go_on(old.copied(), new.copied()) && old.reads.collected()
            <= new.reads.collected(),
        new.fault is None ==> old.fault is None && holds_preserved_until_seen(
            old.copied(),
            (old.handle.pages(), offload_in_flight(old.policy.host_cache)),
            (new.handle.pages(), offload_in_flight(new.policy.host_cache)),
            new.reads.collected(),
        ),
        new.fault is None ==> forall|k: int, own: bool|
            old.copied().kinds.len() <= k < new.copied().kinds.len() && is_copying(new.copied(), k)
                ==> #[trigger] copy_held(
                new.copied(),
                new.handle.pages(),
                offload_in_flight(new.policy.host_cache),
                k,
                own,
            ),
        // Each new record on the list was submitted after every end that it has to wait for, of the
        // pages and of the states.
        path_later(old.path.view(), new.path.view()) && new.path.inv() && new.kinds@.len()
            == new.path.view().lists.2.len(),
        forall|k: int, own: bool|
            old.kinds@.len() <= k < new.kinds@.len() ==> #[trigger] shared_records_seen(
                new.copied(),
                k,
                old.reads.collected(),
                own,
            ),
    ensures
        holds_now(new),
{
    lemma_seen_kept(old, new, false);
    lemma_seen_kept(old, new, true);
    if new.fault is None {
        assert(holds_now(old)) by {
            reveal(ExecutionState::state_holds);
        }
        let (a, b) = (
            (old.handle.pages(), offload_in_flight(old.policy.host_cache)),
            (new.handle.pages(), offload_in_flight(new.policy.host_cache)),
        );
        // Of the pages, and of the units.
        lemma_held_on(old.copied(), a, b, old.reads.collected(), new.reads.collected(), false);
        lemma_held_on(old.copied(), a, b, old.reads.collected(), new.reads.collected(), true);
        lemma_held_listed(old.copied(), new.copied(), b.0, b.1, new.reads.collected(), false);
        lemma_held_listed(old.copied(), new.copied(), b.0, b.1, new.reads.collected(), true);
    }
}

/// A pass that proposes or copies has no new word for a place in the host cache.
proof fn lemma_passed_filled<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.before() && passed_out(t, s),
        path_later(t.old.path.view(), t.new.path.view()) && t.old.kinds@.is_prefix_of(t.new.kinds@)
            && t.new.copying == t.old.copying,
    ensures
        host_places_filled(t.new.copied(), t.new.copying, t.new.policy.host_cache),
{
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    assert(host_cache_same(t.old.policy.host_cache, t.new.policy.host_cache)) by {
        reveal(passed_out);
    }
    lemma_host_cache_same(t.old.policy.host_cache, t.new.policy.host_cache);
    if let (Some(was), Some(now)) = (t.old.policy.host_cache, t.new.policy.host_cache) {
        if t.new.policy.host_cache != t.old.policy.host_cache {
            lemma_same_fills_match(t.old.copied(), t.old.copying, was, now);
        }
    }
    lemma_filled_kept(t.old, t.new);
}

/// A call that submits nothing.
pub(in crate::execution_state) proof fn lemma_quiet_copies<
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
        copies_right(t.new.copied()) && t.new.copying_right() && host_places_filled(
            t.new.copied(),
            t.new.copying,
            t.new.policy.host_cache,
        ) && holds_now(t.new),
{
    reveal(quiet_beside);
    lemma_later_parts(t.old.path.view(), t.new.path.view());
    lemma_records_longer(t.old.own.records(), t.old.own.records(), t.old.own.records());
    let (k, l, a) = (t.old.kinds@, t.old.path.view().lists.2, t.old.handle.taken());
    assert(k.is_prefix_of(k) && l.is_prefix_of(l) && a.is_prefix_of(a));
    assert(t.new.copying == t.old.copying && t.old.copying_right()) by {
        reveal(quiet_beside);
        reveal(ExecutionState::state_holds);
    }
    lemma_filled_kept(t.old, t.new);
    lemma_view_goes_on(t.old, t.new);
    lemma_copies_go_on(t.old.copied(), t.new.copied());
    assert(t.old.kinds@.len() == t.old.path.view().lists.2.len()) by {
        reveal(ExecutionState::state_holds);
        reveal(written_right);
    }
    lemma_holds_kept(t.old, t.new);
}

/// A submission only adds records. It changes no copy plan and has no new word for a place in the
/// host cache.
proof fn lemma_submit_adds<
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
        only_adds(t.old, t.new) && t.new.copying == t.old.copying && t.old.copying_right()
            && t.new.policy == t.old.policy,
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (a, b, k0, k1) = (t.old.handle.taken(), t.new.handle.taken(), t.old.kinds@, t.new.kinds@);
    lemma_before_sent(t, s);
    lemma_sent_goes_on(t, s);
    lemma_taken_sent(t, s);
    lemma_kinds_sent(t, s);
    assert(path_later(p0, p1) && p1.opened == p0.opened && p1.pools == p0.pools && p1.stores
        == p0.stores) by {
        reveal(sent_path);
        lemma_submit_listed((p0, p1), s.tables, s.c, s.at, s.r, d);
        lemma_later_parts(p0, p1);
    }
    assert(t.new.handle.chain_stores() == t.old.handle.chain_stores()) by {
        reveal(sent_links);
    }
    assert(k0.is_prefix_of(k1) && p0.lists.2.is_prefix_of(p1.lists.2)) by {
        reveal(goes_on);
    }
    assert(b.take(a.len() as int) =~= a);
    assert(records_longer(t.old.own.records(), t.new.own.records()) && t.new.own.drivers().units()
        == t.old.own.drivers().units()) by {
        reveal(sent_ghosts);
    }
    assert(t.old.own.recorded_actions().is_prefix_of(t.new.own.recorded_actions())) by {
        reveal(sent_ghosts);
        assert(t.new.own.recorded_actions().subrange(0, t.old.own.recorded_actions().len() as int)
            =~= t.old.own.recorded_actions());
    }
    assert(t.new.copying == t.old.copying && t.old.copying_right()) by {
        reveal(sent_ghosts);
        reveal(ExecutionState::state_holds);
    }
    assert(t.new.policy == t.old.policy) by {
        reveal(sent_links);
    }
}

/// A submission, including one that failed: its records are updates of a block table and one that
/// runs steps.
pub(in crate::execution_state) proof fn lemma_submit_copies<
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
        copies_right(t.new.copied()) && t.new.copying_right() && host_places_filled(
            t.new.copied(),
            t.new.copying,
            t.new.policy.host_cache,
        ) && holds_now(t.new),
{
    let (k0, k1) = (t.old.kinds@, t.new.kinds@);
    lemma_submit_adds(t, s);
    lemma_before_sent(t, s);
    lemma_filled_kept(t.old, t.new);
    lemma_view_goes_on(t.old, t.new);
    assert forall|k: int| k0.len() <= k < k1.len() implies !((#[trigger] k1[k]) is Copies) by {
        lemma_new_no_copy(t, s, k);
    }
    lemma_copies_go_on(t.old.copied(), t.new.copied());
    assert(t.new.path.inv()) by {
        reveal(sent_path);
    }
    lemma_kinds_sent(t, s);
    lemma_taken_sent(t, s);
    assert forall|k: int, own: bool|
        k0.len() <= k < k1.len() implies #[trigger] shared_records_seen(
        t.new.copied(),
        k,
        t.old.reads.collected(),
        own,
    ) by {
        lemma_new_no_copy(t, s, k);
        if k < k0.len() + s.updates() {
            assert(took(t.new.copied(), k).requests.len() == 0);
            lemma_names_no_page(t.new.copied(), k, t.old.reads.collected());
            lemma_update_says_nothing(t, s, k);
            lemma_names_no_unit(t.new.copied(), k, t.old.reads.collected());
        } else if own {
            lemma_sent_shared_state_copies_seen(t, s);
        } else {
            lemma_sent_shared_copies_seen(t, s);
            lemma_step_owes_none(t.new.copied(), k, t.old.reads.collected());
        }
    }
    assert(t.old.fault is None && t.old.handle.pages().copy_holds().subset_of(
        t.new.handle.pages().copy_holds(),
    )) by {
        reveal(sent_links);
    }
    assert(t.new.reads.collected() == t.old.reads.collected()) by {
        reveal(sent_notes);
    }
    lemma_holds_kept(t.old, t.new);
}

/// **The step of a submission is submitted after the end of each copy with which it shares a page**
/// that one of the two writes: that copy was collected before the call. `s`: what the call had in
/// hand.
pub(in crate::execution_state) proof fn lemma_sent_shared_copies_seen<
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
        t.before() && submitted(t, s),
        t.old.kinds@.len() + s.updates() < t.new.kinds@.len(),
    ensures
        shared_copies_seen(
            t.new.copied(),
            (t.old.kinds@.len() + s.updates()) as int,
            t.old.reads.collected(),
        ),
{
    let (k, z) = ((t.old.kinds@.len() + s.updates()) as int, t.new.copied());
    lemma_submit_adds(t, s);
    lemma_view_goes_on(t.old, t.new);
    let x = t.old.handle.pages();
    assert(t.old.fault is None && x.apart_from(s.taken) && took(z, k) == s.taken) by {
        lemma_before_sent(t, s);
        lemma_taken_sent(t, s);
        reveal(sent_links);
    }
    assert(copies_held(
        t.old.copied(),
        x,
        offload_in_flight(t.old.policy.host_cache),
        t.old.reads.collected(),
        false,
    )) by {
        reveal(ExecutionState::state_holds);
    }
    assert forall|j: int| t.old.kinds@.len() <= j < z.kinds.len() implies !is_copying(z, j) by {
        lemma_new_no_copy(t, s, j);
    }
    lemma_held_listed(
        t.old.copied(),
        z,
        x,
        offload_in_flight(t.old.policy.host_cache),
        t.old.reads.collected(),
        false,
    );
    lemma_shared_copies_seen(
        z,
        x,
        offload_in_flight(t.old.policy.host_cache),
        k,
        t.old.reads.collected(),
    );
}

/// **And after the end of each copy with which it shares a unit of the states**: its batched
/// requests go on from the units of their own request slots, and none of these is held for a copy.
pub(in crate::execution_state) proof fn lemma_sent_shared_state_copies_seen<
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
        t.before() && submitted(t, s),
        t.old.kinds@.len() + s.updates() < t.new.kinds@.len(),
    ensures
        shared_records_seen(
            t.new.copied(),
            (t.old.kinds@.len() + s.updates()) as int,
            t.old.reads.collected(),
            true,
        ),
{
    let (k, z, own) = ((t.old.kinds@.len() + s.updates()) as int, t.new.copied(), t.new.own);
    let (x, offload, seen) = (
        t.old.handle.pages(),
        offload_in_flight(t.old.policy.host_cache),
        t.old.reads.collected(),
    );
    lemma_submit_adds(t, s);
    lemma_view_goes_on(t.old, t.new);
    lemma_before_sent(t, s);
    t.old.lemma_said_len();
    assert(copies_held(t.old.copied(), x, offload, seen, true)) by {
        reveal(ExecutionState::state_holds);
    }
    assert forall|j: int| t.old.kinds@.len() <= j < z.kinds.len() implies !is_copying(z, j) by {
        lemma_new_no_copy(t, s, j);
    }
    lemma_held_listed(t.old.copied(), z, x, offload, seen, true);
    assert(own.right() && own.recorded_actions().len() == k + 1 && own.recorded_actions()[k]
        == own.recorded_actions().last()) by {
        reveal(sent_ghosts);
    }
    // A record that touched no store names none of its units.
    if own.recorded_actions()[k] is None {
        lemma_said_nothing(own, z, k);
        lemma_names_no_unit(z, k, seen);
        return;
    }
    let of = (
        asked_ahead(t.old.handle.steps(), s.links, store_batch(s.kind)),
        t.old.own.keeps(s.at.plan as int),
    );
    assert(own.right() && own.recorded_actions().len() == k + 1 && (
    own.recorded_actions()[k] matches Some(r) && batch_named::<DriverListOf<L>>(
        r,
        of.0,
        of.1,
        own.drivers().units(),
    ) && requests_conflict_free::<DriverListOf<L>>(x, r))) by {
        reveal(sent_ghosts);
        assert(own.recorded_actions()[k] == own.recorded_actions().last());
    }
    lemma_said_step(own, z, x, k, of);
    lemma_shared_state_copies_seen(
        z,
        x,
        offload,
        k,
        seen,
        <DriverListOf<L> as RequestStores>::words_of(own.recorded_actions()[k]->0),
    );
}

/// The update of a table did nothing in the library's own stores.
proof fn lemma_update_says_nothing<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, k: int)
    requires
        t.before() && submitted(t, s) && t.old.fault is None,
        t.old.kinds@.len() <= k < t.old.kinds@.len() + s.updates(),
    ensures
        no_unit(t.new.copied(), k),
{
    let (a, b) = (t.old.own, t.new.own);
    t.old.lemma_said_len();
    assert(b.right() && b.recorded_actions() == (a.recorded_actions() + skipped::<DriverListOf<L>>(
        s.updates(),
    )).push(b.recorded_actions().last())) by {
        reveal(sent_ghosts);
    }
    assert(b.recorded_actions()[k] == skipped::<DriverListOf<L>>(s.updates())[k
        - a.recorded_actions().len()]);
    lemma_said_nothing(b, t.new.copied(), k);
}

/// So a step waits for nothing more among the pages: the only older records that matter are the
/// copies.
proof fn lemma_step_owes_none(z: CopiesKept, k: int, seen: nat)
    requires
        shared_copies_seen(z, k, seen) && !is_copying(z, k),
    ensures
        shared_records_seen(z, k, seen, false),
{
    reveal(shared_copies_seen);
    reveal(shared_records_seen);
    assert forall|j: int|
        0 <= j < k && is_copying(z, j) != is_copying(z, k) && #[trigger] share_page(
            z,
            j,
            k,
            false,
        ) implies j < seen by {
        let u = choose|u: PageAt|
            (u.0 < 0) == false && #[trigger] named_by(z, j).contains(u) && named_by(z, k).contains(
                u,
            ) && (written_by(z, j).contains(u) || written_by(z, k).contains(u));
        assert(u.0 >= 0 && is_copying(z, j) && named_by(z, j).contains(u));
    }
}

/// A record that a submission put on the list copies nothing.
proof fn lemma_new_no_copy<
    'a,
    't,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Sending<'t, L::Ops, R>, k: int)
    requires
        t.before(),
        submitted(t, s),
        t.old.kinds@.len() <= k < t.new.kinds@.len(),
    ensures
        !(t.new.kinds@[k] is Copies),
{
    lemma_kinds_sent(t, s);
    let all = t.old.kinds@ + Seq::new(s.updates(), |i: int| SubmittedAs::Update).push(s.kind);
    assert(t.new.kinds@[k] == all[k]) by {
        reveal(sent_ghosts);
    }
    if k == t.old.kinds@.len() + s.updates() {
        assert(s.kind is Tokens || s.kind is OneRequest) by {
            reveal(super::super::steps::submit::sent_record);
        }
    }
}

/// **A pass, or a record that copies**: what such a record is about is known before it is submitted
/// (`copy_ready`).
pub(in crate::execution_state) proof fn lemma_passed_copies<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.before(),
        passed_out(t, s),
    ensures
        copies_right(t.new.copied()) && t.new.copying_right() && host_places_filled(
            t.new.copied(),
            t.new.copying,
            t.new.policy.host_cache,
        ) && holds_now(t.new),
{
    let (p0, p1, d, n) = (
        t.old.path.view(),
        t.new.path.view(),
        t.old.path.startup().served().d(),
        t.old.kinds@.len() as int,
    );
    lemma_passed(t, s);
    lemma_later_parts(p0, p1);
    assert(t.new.handle.chain_stores() == t.old.handle.chain_stores() && (s.back() is None
        ==> t.new.handle.taken() == t.old.handle.taken())) by {
        reveal(passed_out);
    }
    if let Some(c) = s.back() {
        assert(copy_was_restored(t.old.handle, t.new.handle, c, (n + 1) as u64)
            && t.old.handle.taken().len() <= n < u64::MAX) by {
            reveal(passed_out);
        }
        lemma_list_longer(t.old.handle, t.new.handle, c, (n + 1) as u64);
    }
    assert(t.old.kinds@.is_prefix_of(t.new.kinds@) && t.new.own.drivers().units()
        == t.old.own.drivers().units() && records_longer(t.old.own.records(), t.new.own.records()))
        by {
        reveal(passed_out);
        assert(t.new.kinds@.subrange(0, n) =~= t.old.kinds@);
    }
    assert(t.old.own.recorded_actions().is_prefix_of(t.new.own.recorded_actions())) by {
        reveal(passed_out);
        assert(t.new.own.recorded_actions().subrange(0, t.old.own.recorded_actions().len() as int)
            =~= t.old.own.recorded_actions());
    }
    let a = t.old.handle.taken();
    assert(a.is_prefix_of(a));
    assert(t.new.copying == t.old.copying && t.old.copying_right()) by {
        reveal(passed_out);
        reveal(ExecutionState::state_holds);
    }
    lemma_passed_filled(t, s);
    if s.back() is Some && pass_listed(t) {
        let c = s.copy->0;
        assert(restore_submitted_right(t, s.plan as int, c) && copy_gives(
            (p0, p1),
            s.tables,
            (s.plan as int, c.ints, c.steps()),
            s.r,
        )) by {
            reveal(passed_out);
            reveal(pass_sent);
        }
        lemma_copy_listed((p0, p1), s.tables, (s.plan as int, c.ints, c.steps()), s.r, d);
        assert(said_of(p1.lists.2[n]) == c.said(s.plan as int));
        reveal(restore_submitted_right);
        assert(n < p1.next ==> t.new.fault is None) by {
            reveal(passed_out);
        }
        lemma_restore_listed(t.old, t.new, c.said(s.plan as int));
        lemma_passed_holds(t, s);
        return;
    }
    lemma_passed_out_copies(t, s);
    lemma_passed_holds(t, s);
}

/// The unit into which a copy brings a state is held for it, once its batched request is in the
/// pools and its entry in the stores.
proof fn lemma_back_units_held<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, n: int)
    requires
        t.before() && passed_out(t, s) && n == t.old.kinds@.len() && is_copying(t.new.copied(), n)
            && s.back() is Some,
        restore_fits(t.new.copied(), n, said_of(t.new.copied().records[n])) && takes_none(
            t.new.copied().raw,
            said_of(t.new.copied().records[n]).plan,
        ),
        t.new.handle.pages().record_pages_held((n + 1) as u64, n) && n < t.new.copied().taken.len()
            && n < u64::MAX && took(t.new.copied(), n).requests.len() > 0,
    ensures
        copy_held(
            t.new.copied(),
            t.new.handle.pages(),
            offload_in_flight(t.new.policy.host_cache),
            n,
            true,
        ),
{
    let (y, x, own, c) = (t.new.copied(), t.new.handle.pages(), t.new.own, s.back()->0);
    assert(t.old.fault is None) by {
        reveal(passed_out);
    }
    t.old.lemma_said_len();
    assert(own.right() && own.recorded_actions().len() == n + 1 && copy_was_restored(
        t.old.handle,
        t.new.handle,
        c,
        (n + 1) as u64,
    )) by {
        reveal(passed_out);
    }
    if c.recurrent_state is Some {
        let b = choose|b: RestoredStateAt| #[trigger]
            restores_one_state::<DriverListOf<L>>(
                own.recorded_actions()[n]->0,
                own.drivers().units(),
                b,
            ) && b.unit == c.moves.last().device_place;
        assert(own.recorded_actions()[n] is Some && restores_one_state::<DriverListOf<L>>(
            own.recorded_actions()[n]->0,
            own.drivers().units(),
            b,
        ) && b.unit == c.moves.last().device_place) by {
            reveal(passed_out);
        }
        lemma_restored_state_said(own, y, n, b);
        assert(x.copy_holds().contains(
            CopyHold {
                copy: (n + 1) as u64,
                store: -1,
                page: c.moves.last().device_place,
                alone: true,
            },
        )) by {
            reveal(copy_was_restored);
        }
        lemma_back_unit_held(
            y,
            x,
            offload_in_flight(t.new.policy.host_cache),
            n,
            c.moves.last().device_place,
        );
    } else {
        assert(own.recorded_actions()[n] is None) by {
            reveal(passed_out);
        }
        lemma_said_nothing(own, y, n);
        lemma_back_unit_held(y, x, offload_in_flight(t.new.policy.host_cache), n, 0);
    }
}

/// **A copy back was submitted after every step that names the unit into which its state comes**;
/// one that brings a page names no unit.
proof fn lemma_restored_state_users_seen<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, n: int)
    requires
        t.before() && passed_out(t, s) && only_adds(t.old, t.new) && copies_right(t.new.copied()),
        n == t.old.kinds@.len() && is_copying(t.new.copied(), n) && s.back() is Some && said_of(
            t.new.copied().records[n],
        ).plan == s.plan,
    ensures
        shared_records_seen(t.new.copied(), n, t.old.collected(), true),
{
    let (y, own, m) = (t.new.copied(), t.new.own, s.back()->0);
    assert(t.old.fault is None && pass_sent(t, s) && copy_was_restored(
        t.old.handle,
        t.new.handle,
        m,
        (n + 1) as u64,
    ) && n < u64::MAX && units_since(t.old.recurrent_states.seen(), units_of(t.old.handle.pages())))
        by {
        reveal(passed_out);
    }
    t.old.lemma_said_len();
    assert(own.right() && own.recorded_actions().len() == n + 1 && records_longer(
        t.old.own.records(),
        own.records(),
    )) by {
        reveal(passed_out);
    }
    assert(restore_submitted_right(t, s.plan as int, s.copy->0)) by {
        reveal(pass_sent);
    }
    reveal(restore_submitted_right);
    let b = choose|b: RestorePlan| #[trigger]
        restores_one(t.old.copying.over(), t.old.copying.plans(), b, m.page_store) && b.plan
            == s.plan;
    assert(y.raw == t.old.copying.over().raw && y.caches == t.old.copying.over().caches) by {
        assert(t.old.copying_right()) by {
            reveal(ExecutionState::state_holds);
        }
        lemma_view_goes_on(t.old, t.new);
        assert(y.caches =~= t.old.copying.over().caches);
    }
    // Where the state goes, if the copy brings one.
    let at: Option<RestoredStateAt> = if m.recurrent_state is Some {
        Some(
            choose|at: RestoredStateAt| #[trigger]
                restores_one_state::<DriverListOf<L>>(
                    own.recorded_actions()[n]->0,
                    own.drivers().units(),
                    at,
                ) && at.unit == m.moves.last().device_place,
        )
    } else {
        None
    };
    assert(match at {
        Some(at) => own.recorded_actions()[n] is Some && restores_one_state::<DriverListOf<L>>(
            own.recorded_actions()[n]->0,
            own.drivers().units(),
            at,
        ) && at.unit == m.moves.last().device_place,
        None => own.recorded_actions()[n] is None,
    }) by {
        reveal(passed_out);
    }
    if at is Some {
        lemma_move_of_state(t.old.handle, t.new.handle, m, (n + 1) as u64);
        assert(m.moves.last() == m.moves[0]);
    }
    lemma_left_back(t.old, t.new, n, at);
    assert(restored_state_left(y, n, at)) by {
        reveal(restored_state_left);
        let w = with_restore_applied(t.old, t.new);
        assert(w.histories == y.histories);
        assert forall|g: int| 0 <= g < y.histories.len() implies #[trigger] left_there(y, n, g)
            == left_there(w, n, g) by {}
    }
    t.old.own.lemma_words_grow(&own);
    lemma_back_owes_no_state(t.old, t.new.handle, y, n, m, b, at);
}

/// The one record that a pass put on the list, and what it says of itself.
proof fn lemma_new_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, k: int)
    requires
        t.before() && passed_out(t, s) && t.old.kinds@.len() <= k < t.new.kinds@.len(),
    ensures
        k == t.old.kinds@.len() && pass_listed(t) && s.kind() == t.new.kinds@[k] && pass_sent(t, s)
            && t.old.fault is None,
        t.old.path.view().lists.2.len() == k && t.new.copied().kinds.len() == k + 1
            && t.new.copied().raw == t.old.path.view().opened.1.raw,
        s.back() is None ==> t.old.handle.taken().len() <= k && t.new.copied().taken
            == t.old.handle.taken(),
        s.back() matches Some(m) ==> copy_was_restored(
            t.old.handle,
            t.new.handle,
            m,
            (k + 1) as u64,
        ) && k < u64::MAX,
        s.copy matches Some(c) ==> said_of(t.new.copied().records[k]) == c.said(s.plan as int),
{
    lemma_passed(t, s);
    reveal(passed_out);
    if let Some(c) = s.copy {
        reveal(pass_sent);
        lemma_copy_listed(
            (t.old.path.view(), t.new.path.view()),
            s.tables,
            (s.plan as int, c.ints, c.steps()),
            s.r,
            t.old.path.startup().served().d(),
        );
    }
}

/// **A copy that brings something is held from its submission on**: its batched request went into
/// the pools in the same call.
proof fn lemma_new_back_held<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, n: int, own: bool)
    requires
        t.before() && passed_out(t, s) && copies_right(t.new.copied()) && t.new.fault is None,
        t.old.kinds@.len() <= n < t.new.kinds@.len() && is_copying(t.new.copied(), n)
            && s.back() is Some,
    ensures
        copy_held(
            t.new.copied(),
            t.new.handle.pages(),
            offload_in_flight(t.new.policy.host_cache),
            n,
            own,
        ),
{
    let (y, x, offload, c, m) = (
        t.new.copied(),
        t.new.handle.pages(),
        offload_in_flight(t.new.policy.host_cache),
        s.copy->0,
        s.back()->0,
    );
    lemma_new_listed(t, s, n);
    reveal(pass_sent);
    assert(copy_fits(y, n, said_of(y.records[n]))) by {
        reveal(copies_right);
        assert(y.kinds[n] is Copies);
    }
    assert(takes_none(y.raw, s.plan as int)) by {
        reveal(restore_submitted_right);
    }
    assert(restore_fits(y, n, said_of(y.records[n]))) by {
        reveal(copy_fits);
    }
    assert(x.record_pages_held((n + 1) as u64, n) && t.new.handle.taken().len() == n + 1 && n
        < u64::MAX) by {
        reveal(passed_out);
        reveal(copy_was_restored);
        lemma_list_longer(t.old.handle, t.new.handle, m, (n + 1) as u64);
    }
    assert(y.taken == x.log().taken);
    assert(took(y, n).requests.len() > 0) by {
        reveal(RequestSlotPages::record_pages_held);
    }
    if own {
        lemma_back_units_held(t, s, n);
    } else {
        lemma_back_held(y, x, offload, n);
    }
}

/// **And one that goes out has been held since its transfer began** (`copy_ready`).
proof fn lemma_new_out_held<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, k: int, own: bool)
    requires
        t.before() && passed_out(t, s) && copies_go_on(t.old.copied(), t.new.copied())
            && copies_right(t.new.copied()) && t.new.fault is None,
        t.old.kinds@.len() <= k < t.new.kinds@.len() && is_copying(t.new.copied(), k)
            && s.back() is None,
        t.old.handle.pages().copy_holds().subset_of(t.new.handle.pages().copy_holds())
            && offload_in_flight(t.new.policy.host_cache) == offload_in_flight(
            t.old.policy.host_cache,
        ),
    ensures
        copy_held(
            t.new.copied(),
            t.new.handle.pages(),
            offload_in_flight(t.new.policy.host_cache),
            k,
            own,
        ),
{
    let (y, x, offload, n) = (
        t.new.copied(),
        t.new.handle.pages(),
        offload_in_flight(t.new.policy.host_cache),
        t.old.kinds@.len() as int,
    );
    lemma_new_listed(t, s, k);
    reveal(pass_sent);
    let c = s.copy->0;
    assert(copy_fits(y, k, said_of(y.records[k]))) by {
        reveal(copies_right);
        assert(y.kinds[k] is Copies);
    }
    assert(declared_offload_held(t.old.copied(), x, offload, n, c.said(s.plan as int), own)) by {
        let was = t.old.handle.pages();
        assert(declared_offload_held(t.old.copied(), was, offload, n, c.said(s.plan as int), own))
            by {
            reveal(copy_ready);
            reveal(passed_out);
        }
        // Whatever the pages held before the call they hold after it.
        reveal(declared_offload_held);
        assert forall|u: PageAt|
            (u.0 < 0) == own && #[trigger] says_out(
                t.old.copied(),
                c.said(s.plan as int),
                u,
            ) implies held_for_offload(x, offload, n, u) by {
            assert(held_for_offload(was, offload, n, u));
        }
    }
    assert(t.old.handle.taken().len() <= n && y.taken == t.old.handle.taken()) by {
        reveal(passed_out);
        reveal(ExecutionState::state_holds);
        reveal(caught_up);
    }
    assert forall|u: PageAt|
        (u.0 < 0) == own && #[trigger] says_out(
            y,
            said_of(y.records[k]),
            u,
        ) implies held_for_offload(x, offload, k, u) by {
        reveal(declared_offload_held);
        assert(says_out(t.old.copied(), c.said(s.plan as int), u)) by {
            reveal(copies_go_on);
        }
    }
    if own {
        t.old.lemma_said_len();
        assert(t.new.own.right() && t.new.own.recorded_actions().len() == n + 1
            && t.new.own.recorded_actions()[n] is None) by {
            reveal(passed_out);
        }
        lemma_said_nothing(t.new.own, y, n);
        lemma_out_unit_held(y, x, offload, k);
    } else {
        lemma_out_held(y, x, offload, k);
    }
}

/// **And it was submitted after every end that it has to wait for**: a pass that proposes waits for
/// none, and whoever made a copy has shown it for the copy.
proof fn lemma_new_shared_records_seen<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing, k: int, own: bool)
    requires
        t.before() && passed_out(t, s) && only_adds(t.old, t.new) && copies_right(t.new.copied()),
        t.old.kinds@.len() <= k < t.new.kinds@.len(),
    ensures
        shared_records_seen(t.new.copied(), k, t.old.reads.collected(), own),
{
    let (y, n) = (t.new.copied(), t.old.kinds@.len() as int);
    lemma_new_listed(t, s, k);
    reveal(pass_sent);
    lemma_view_goes_on(t.old, t.new);
    t.old.lemma_said_len();
    assert(t.new.own.right() && t.new.own.recorded_actions().len() == n + 1 && (s.back() is None
        || (s.back()->0).recurrent_state is None ==> t.new.own.recorded_actions()[n] is None)) by {
        reveal(passed_out);
    }
    match s.copy {
        None => {
            assert(y.kinds[k] is Proposes);
            assert(t.old.handle.taken().len() <= n && y.taken == t.old.handle.taken()) by {
                reveal(passed_out);
            }
            lemma_names_no_page(y, k, t.old.reads.collected());
            lemma_said_nothing(t.new.own, y, n);
            lemma_names_no_unit(y, k, t.old.reads.collected());
        },
        Some(c) => {
            assert(y.kinds[k] is Copies);
            if let Some(m) = c.back {
                assert(copy_was_restored(t.old.handle, t.new.handle, m, (n + 1) as u64) && n
                    < u64::MAX) by {
                    reveal(passed_out);
                }
                if own {
                    lemma_restored_state_users_seen(t, s, n);
                } else {
                    let b = choose|b: RestorePlan| #[trigger]
                        restores_one(t.old.copying.over(), t.old.copying.plans(), b, m.page_store)
                            && b.plan == s.plan;
                    assert(restores_one(
                        t.old.copying.over(),
                        t.old.copying.plans(),
                        b,
                        m.page_store,
                    ) && b.plan == s.plan) by {
                        reveal(restore_submitted_right);
                    }
                    assert(y.raw == t.old.copying.over().raw) by {
                        reveal(ExecutionState::state_holds);
                    }
                    lemma_back_owes_none(t.old, t.new.handle, y, n, m, b, m.page_store);
                }
            } else {
                assert(t.old.handle.taken().len() <= n && y.taken == t.old.handle.taken()) by {
                    reveal(passed_out);
                }
                assert(offload_writers_seen(
                    t.old.copied(),
                    c.said(s.plan as int),
                    t.old.collected(),
                )) by {
                    reveal(copy_ready);
                }
                lemma_said_nothing(t.new.own, y, n);
                lemma_out_owes_none(
                    t.old.copied(),
                    y,
                    n,
                    c.said(s.plan as int),
                    t.old.reads.collected(),
                    own,
                );
            }
        },
    }
}

/// **A copy is held from its submission on**: one that brings a page since its batched request went
/// into the pools, one that goes out since its transfer began.
proof fn lemma_passed_holds<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.before() && passed_out(t, s) && only_adds(t.old, t.new) && copies_right(t.new.copied()),
    ensures
        holds_now(t.new),
{
    let (y, x, offload, n) = (
        t.new.copied(),
        t.new.handle.pages(),
        offload_in_flight(t.new.policy.host_cache),
        t.old.kinds@.len() as int,
    );
    lemma_passed(t, s);
    lemma_view_goes_on(t.old, t.new);
    assert(t.new.reads.collected() == t.old.reads.collected() && t.old.fault is None) by {
        reveal(passed_out);
    }
    assert(t.old.handle.pages().copy_holds().subset_of(x.copy_holds()) && offload
        == offload_in_flight(t.old.policy.host_cache)) by {
        reveal(passed_out);
        reveal(copy_was_restored);
        lemma_host_cache_same(t.old.policy.host_cache, t.new.policy.host_cache);
    }
    if t.new.fault is None {
        assert forall|k: int, own: bool|
            n <= k < y.kinds.len() && is_copying(y, k) implies #[trigger] copy_held(
            y,
            x,
            offload,
            k,
            own,
        ) by {
            if s.back() is Some {
                lemma_new_back_held(t, s, k, own);
            } else {
                lemma_new_out_held(t, s, k, own);
            }
        }
    }
    assert forall|k: int, own: bool| n <= k < y.kinds.len() implies #[trigger] shared_records_seen(
        y,
        k,
        t.old.reads.collected(),
        own,
    ) by {
        lemma_new_shared_records_seen(t, s, k, own);
    }
    lemma_holds_kept(t.old, t.new);
}

/// For a pass that brings nothing back, or that the path did not list: what is said of what it
/// copies out is right, as it was before the call (`copy_ready`).
proof fn lemma_passed_out_copies<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.before() && passed_out(t, s) && !(s.back() is Some && pass_listed(t)),
        only_adds(t.old, t.new) && (s.back() is None ==> t.new.handle.taken()
            == t.old.handle.taken()),
    ensures
        copies_right(t.new.copied()),
{
    let (p0, p1, d, n) = (
        t.old.path.view(),
        t.new.path.view(),
        t.old.path.startup().served().d(),
        t.old.kinds@.len() as int,
    );
    lemma_passed(t, s);
    lemma_view_goes_on(t.old, t.new);
    let (x, y) = (t.old.copied(), t.new.copied());
    assert forall|k: int|
        n <= k < y.kinds.len() && (#[trigger] y.kinds[k]) is Copies implies copy_fits(
        y,
        k,
        said_of(y.records[k]),
    ) && (k < y.next ==> restored_values_were_offloaded(y, k, said_of(y.records[k]))) by {
        assert(k == n && pass_listed(t) && s.copy is Some && s.kind() == t.new.kinds@[n]) by {
            reveal(passed_out);
        }
        let c = s.copy->0;
        assert(pass_sent(t, s)) by {
            reveal(passed_out);
        }
        reveal(pass_sent);
        reveal(copy_ready);
        lemma_copy_listed((p0, p1), s.tables, (s.plan as int, c.ints, c.steps()), s.r, d);
        assert(said_of(y.records[k]) == c.said(s.plan as int));
        assert(y.taken == x.taken);
        lemma_left_by_pass(t, s);
        lemma_copy_goes_on(x, y, k, c.said(s.plan as int));
        assert(restored_values_were_offloaded(y, k, c.said(s.plan as int))) by {
            reveal(restored_values_were_offloaded);
        }
    }
    lemma_copies_go_on(x, y);
}

/// The session as the clause reads it at the point where the pages and the library's own stores
/// have the record already and the list of records does not: so the maker of the record can speak
/// of what it brings.
pub(in crate::execution_state) open spec fn with_restore_applied<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
) -> CopiesKept {
    CopiesKept {
        taken: new.handle.taken(),
        histories: new.own.records(),
        words: new.own.words(),
        ..old.copied()
    }
}

/// **A record that copies and brings something**: the pages took its batched request and a store of
/// states its entry, in the one call that lists it. What it is about was shown of the session with
/// these in it (`with_restore_applied`), before the path had the record; so it is right of the
/// session after the call. It needs nothing else of the call.
pub(in crate::execution_state) proof fn lemma_restore_listed<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(
    old: ExecutionState<'a, P, L, R, F, B, K, W>,
    new: ExecutionState<'a, P, L, R, F, B, K, W>,
    said: CopySaid,
)
    requires
        old.state_holds() && only_adds(old, new) && new.copying == old.copying,
        new.kinds@.len() == old.kinds@.len() + 1,
        said_of(new.path.view().lists.2[old.kinds@.len() as int]) == said && copy_fits(
            with_restore_applied(old, new),
            old.kinds@.len() as int,
            said,
        ),
        old.kinds@.len() < new.path.view().next ==> restored_values_were_offloaded(
            new.copied(),
            old.kinds@.len() as int,
            said,
        ),
        old.kinds@.len() <= old.path.view().next,
    ensures
        copies_right(new.copied()) && new.copying_right(),
{
    let (x, y, z, n) = (
        old.copied(),
        new.copied(),
        with_restore_applied(old, new),
        old.kinds@.len() as int,
    );
    assert(old.copying_right()) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_view_goes_on(old, new);
    old.own.lemma_words_grow(&new.own);
    assert(y.taken == z.taken && y.histories == z.histories && y.words == z.words);
    assert(copies_go_on(z, y)) by {
        reveal(copies_go_on);
        reveal(SaidWords::grows);
        assert(z.taken.is_prefix_of(z.taken));
        assert forall|g: int| 0 <= g < z.histories.len() implies n <= (
        #[trigger] z.histories[g]).records.len() && z.histories[g].records.is_prefix_of(
            y.histories[g].records,
        ) by {
            assert(x.histories[g].records.is_prefix_of(y.histories[g].records));
        }
    }
    assert forall|g: int| 0 <= g < z.histories.len() implies #[trigger] left_there(y, n, g)
        == left_there(z, n, g) by {}
    lemma_copy_goes_on(z, y, n, said);
    assert forall|k: int|
        n <= k < y.kinds.len() && (#[trigger] y.kinds[k]) is Copies implies copy_fits(
        y,
        k,
        said_of(y.records[k]),
    ) && (k < y.next ==> restored_values_were_offloaded(y, k, said_of(y.records[k]))) by {
        assert(k == n);
    }
    lemma_copies_go_on(x, y);
}

/// What the record left in the library's own stores is what was said of it before it was submitted:
/// nothing.
proof fn lemma_left_by_pass<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: Passing)
    requires
        t.before(),
        passed_out(t, s) && s.back() is None,
    ensures
        forall|g: int|
            0 <= g < t.old.copied().histories.len() ==> #[trigger] left_there(
                t.new.copied(),
                t.old.kinds@.len() as int,
                g,
            ) == left_there(t.old.copied(), t.old.kinds@.len() as int, g),
{
    let (a, b, n) = (t.old.own, t.new.own, t.old.kinds@.len() as int);
    assert(a.right() && b.right() && b.recorded_actions().len() == a.recorded_actions().len() + 1
        && b.recorded_actions().last() is None && records_longer(a.records(), b.records())) by {
        reveal(passed_out);
        reveal(ExecutionState::state_holds);
    }
    assert(n <= a.recorded_actions().len()) by {
        reveal(ExecutionState::state_holds);
        reveal(own_stores_match_records);
    }
    a.lemma_records_len();
    b.lemma_records_len();
    b.lemma_found();
    assert forall|g: int| 0 <= g < t.old.copied().histories.len() implies #[trigger] left_there(
        t.new.copied(),
        n,
        g,
    ) == left_there(t.old.copied(), n, g) by {
        reveal(records_longer);
        let (h, h1) = (a.records()[g].records, b.records()[g].records);
        assert(h.is_prefix_of(h1) && h1.len() == b.recorded_actions().len() && h.len()
            == a.recorded_actions().len());
        if n < h.len() {
            assert(h1[n] == h[n]);
        } else {
            assert(b.recorded_actions()[n] == b.recorded_actions().last());
            assert(h1[n] == cells_of_actions::<DriverListOf<L>>(b.recorded_actions()[n], g)) by {
                reveal(tells);
            }
        }
    }
}

/// The load copies nothing of a request.
pub(in crate::execution_state) proof fn lemma_opened_copies<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(s: ExecutionState<'a, P, L, R, F, B, K, W>)
    requires
        s.kinds@.len() == 1 && s.kinds@[0] is Load && s.policy.host_cache is None,
        s.path.inv() && s.path.view().lists.2.len() == 1,
    ensures
        copies_right(s.copied()) && host_places_filled(s.copied(), s.copying, s.policy.host_cache)
            && holds_now(s),
{
    reveal(copies_right);
    reveal(copies_held);
    s.path.lemma_inv_state();
    lemma_handed_len(s.path.view(), s.path.startup().served().d());
    reveal(pages_seen);
    reveal(shared_records_seen);
}

} // verus!
