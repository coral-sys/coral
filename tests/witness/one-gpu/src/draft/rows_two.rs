//! **Where the steps stand** in a run whose token records have two steps each: record `k` runs the
//! steps `2 k - 1` and `2 k`, in its rows 0 and 1.
#[cfg(verus_keep_ghost)]
use {
    super::run::{n_records, n_steps},
    coral_spec::model::graph::StepId,
};
use vstd::prelude::*;

verus! {

/// How many steps record `k` runs.
pub open spec fn n_rows(k: nat) -> nat {
    if k == 0 {
        1
    } else {
        2
    }
}

/// The step of row `i` of record `k`.
pub open spec fn step_at(k: nat, i: nat) -> nat {
    if k == 0 {
        i
    } else {
        (2 * k - 1 + i) as nat
    }
}

/// The steps of record `k`, in order.
pub open spec fn steps_of(k: nat) -> Seq<StepId> {
    if k == 0 {
        seq![StepId(0)]
    } else {
        seq![StepId(step_at(k, 0)), StepId(step_at(k, 1))]
    }
}

/// The record that runs step `s`.
pub open spec fn step_record(s: nat) -> nat {
    if s == 0 {
        0
    } else if s <= 2 {
        1
    } else if s <= 4 {
        2
    } else {
        3
    }
}

/// Its row in that record.
pub open spec fn step_row(s: nat) -> nat {
    if s == 2 || s == 4 || s == 6 {
        1
    } else {
        0
    }
}

/// A step's record and row, and back.
pub proof fn lemma_step_at(k: nat, i: nat)
    requires
        k < n_records() && i < n_rows(k),
    ensures
        step_at(k, i) < n_steps() && step_record(step_at(k, i)) == k && step_row(step_at(k, i))
            == i,
        steps_of(k).len() == n_rows(k) && steps_of(k)[i as int] == StepId(step_at(k, i)),
{
}

/// And of a step.
pub proof fn lemma_step_of(s: nat)
    requires
        s < n_steps(),
    ensures
        step_record(s) < n_records() && step_row(s) < n_rows(step_record(s)) && step_at(
            step_record(s),
            step_row(s),
        ) == s,
{
}

} // verus!
