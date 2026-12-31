//! **A record that computes values copies nothing, so what each copy was about stays the
//! request's** (`lemma_values_copies`). The call only adds a record, and that record is no copy.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo erases what reads them"
    )
)]
#[cfg(verus_keep_ghost)]
use super::super::{
    clauses::{caught_up, numbers_right, own_right, written_right},
    restored_by_record::took,
    copies_filled::host_places_filled,
    copies_held::holds_now,
    copies_written::{copies_right, lemma_copies_go_on},
    pages_seen::{lemma_names_no_page, lemma_names_no_unit, shared_records_seen},
    states_held::lemma_said_nothing,
    proved::copies_kept::{lemma_filled_kept, lemma_holds_kept, lemma_view_goes_on},
    proved::value_sent::lemma_value_sent,
};
use super::super::*;
use super::run::SessionTransition;
#[cfg(verus_keep_ghost)]
use super::value::{values_listed, values_out};
use super::value::ValuesSent;
#[cfg(verus_keep_ghost)]
use coral_runtime_execution::session::path::calls::given::{lemma_later_parts, lemma_submit_listed};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::store_driver::{
    records_longer, tells, cells_of_actions, StoresWithHistories, StoreDrivers,
};
#[cfg(verus_keep_ghost)]
use coral_runtime_session_tables::cells::CellHistory;
use vstd::prelude::*;

verus! {

/// Two states of the library's own stores, the later with one more entry, which touches none of
/// them. The histories go on, both states are right, and what a history says of a record is what
/// was said of it.
proof fn lemma_untouched_longer<S: StoreDrivers>(
    a: StoresWithHistories<S>,
    b: StoresWithHistories<S>,
)
    requires
        a.right() && b.right() && b.recorded_actions() == a.recorded_actions().push(None),
    ensures
        records_longer(a.records(), b.records()),
{
    a.lemma_found();
    b.lemma_found();
    reveal(tells);
    reveal(records_longer);
    let n = a.recorded_actions().len() as int;
    assert forall|g: int| 0 <= g < a.records().len() implies (#[trigger] b.records()[g]) == (
    CellHistory { records: b.records()[g].records, ..a.records()[g] })
        && a.records()[g].records.is_prefix_of(b.records()[g].records) by {
        let (x, y) = (a.records()[g], b.records()[g]);
        assert(x.gone == y.gone && x.overwrite_rule == y.overwrite_rule && x.records.len() == n
            && y.records.len() == n + 1);
        assert forall|j: int| 0 <= j < n implies #[trigger] x.records[j] == y.records[j] by {
            assert(a.recorded_actions()[j] == b.recorded_actions()[j]);
            assert(x.records[j] == cells_of_actions::<S>(a.recorded_actions()[j], g) && y.records[j]
                == cells_of_actions::<S>(b.recorded_actions()[j], g));
        }
        assert(x.records =~= y.records.subrange(0, n));
    }
}

/// `lemma_values_copies`.
pub(super) proof fn lemma_values_copies_stay<
    'a,
    P: PageReusePolicy,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
    W,
>(t: SessionTransition<'a, P, L, R, F, B, K, W>, s: ValuesSent)
    requires
        t.before(),
        values_out(t, s),
    ensures
        copies_right(t.new.copied()) && t.new.copying_right() && host_places_filled(
            t.new.copied(),
            t.new.copying,
            t.new.policy.host_cache,
        ) && holds_now(t.new),
{
    let (p0, p1, d) = (t.old.path.view(), t.new.path.view(), t.old.path.startup().served().d());
    let (k0, k1, a) = (t.old.kinds@, t.new.kinds@, t.old.handle.taken());
    reveal(values_out);
    assert(path_state(p0, d) && t.old.copying_right() && own_right(
        t.old.own,
        p0.next as nat,
        t.old.reads.collected() as nat,
        false,
    )) by {
        reveal(ExecutionState::state_holds);
    }
    lemma_submit_listed((p0, p1), s.tables, s.c, s.at(), s.r, d);
    lemma_later_parts(p0, p1);
    assert(k0.is_prefix_of(k1)) by {
        assert(k1.subrange(0, k0.len() as int) =~= k0);
    }
    lemma_untouched_longer(t.old.own, t.new.own);
    assert(t.old.own.recorded_actions().is_prefix_of(t.new.own.recorded_actions()));
    assert(a.is_prefix_of(a));
    lemma_filled_kept(t.old, t.new);
    lemma_view_goes_on(t.old, t.new);
    assert forall|k: int| k0.len() <= k < k1.len() implies !((#[trigger] k1[k]) is Copies) by {
        assert(values_listed(t) && k1[k] == s.kind());
    }
    // Every record on the list before the call was submitted whole.
    lemma_value_sent(t, s);
    lemma_copies_go_on(t.old.copied(), t.new.copied());
    t.old.lemma_said_len();
    assert forall|k: int, own: bool|
        k0.len() <= k < k1.len() implies #[trigger] shared_records_seen(
        t.new.copied(),
        k,
        t.old.reads.collected(),
        own,
    ) by {
        // It computes a value and takes no cell, so the list of what the records took ends before
        // it.
        assert(a.len() <= k0.len()) by {
            reveal(ExecutionState::state_holds);
            reveal(caught_up);
            reveal(written_right);
            reveal(numbers_right);
        }
        assert(took(t.new.copied(), k).requests.len() == 0);
        lemma_names_no_page(t.new.copied(), k, t.old.reads.collected());
        // And its entry in the library's own stores is empty.
        assert(t.new.own.recorded_actions()[k] is None);
        lemma_said_nothing(t.new.own, t.new.copied(), k);
        lemma_names_no_unit(t.new.copied(), k, t.old.reads.collected());
    }
    lemma_holds_kept(t.old, t.new);
}

} // verus!
