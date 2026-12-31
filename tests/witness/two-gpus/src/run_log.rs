//! **The run's submission logs**: what each entry of each device's log hands over, waits on and
//! knows. `serve_run` has the rest of the run and re-exports this.
//!
//! An entry holds what the runner's call holds, and no more: no ticket, and the completions of the
//! events below (`call_held`). Each log is one stream, so an entry comes after every earlier one of
//! its own log with no token for it.
//!
//! | Entry | Holds the completion of | Why |
//! |---|---|---|
//! | a host fill of record 2 | record 1's copy from the slot that it fills | the copy may still read the slot |
//! | a GPU's entry | the last host fill of its record before it | a copy reads what its fill left |
//! | a copy of record 2 | record 1's copy from its slot, too | the slot's last upload |
//! | record 2's readback | the host's read of record 1, too | the read may still read the outbox |
//! | the host's read | its readback | the bytes that it reads |
//!
//! After the last event each log has a `Saw` that holds the completion of the row's last event: the
//! session saw all three records finish.
#[cfg(verus_keep_ghost)]
use crate::deploy::host_place;
use crate::serve_run::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Staged copies
/// Event `j` is a staged upload: a copy to a GPU, of the load or of a serving record's client
/// values.
pub open spec fn is_staged(j: nat) -> bool {
    if j < 8 {
        !host_place(j as int)
    } else {
        op_place(j) < 12 && !host_place(op_place(j) as int)
    }
}

/// The GPU buffer that staged upload `j` writes.
pub open spec fn copy_lands(j: nat) -> nat {
    if j < 4 {
        22 + j
    } else if j < 8 {
        24 + j
    } else {
        landing(op_place(j) / 4, op_place(j) % 2)
    }
}

/// The bytes the host staged for event `j`: its destination buffer as the copy leaves it.
pub open spec fn staged_of(j: nat) -> Option<Mem> {
    if is_staged(j) {
        Some(
            Mem {
                bytes: IMap::new(|x: Addr| in_buf(x, copy_lands(j)), |x: Addr| wit_byte(j + 1, x)),
            },
        )
    } else {
        None
    }
}

// ---------------------------------------------------------------- The logs
/// Event `e` of the records has a part on device `x`.
pub open spec fn run_part(e: EventRef, x: DeviceId) -> bool {
    &&& e.step < 3 && e.unit < wit_n_units(e.step) && e.local < wit_n_events(e.step, e.unit)
    &&& on_dev(op_index(e.step, e.unit, e.local), x)
}

/// The position of event `e` in submission order.
pub open spec fn ref_index(e: EventRef) -> nat {
    op_index(e.step, e.unit, e.local)
}

/// The submitting host thread of the run.
pub open spec fn host_dev() -> DeviceId {
    DeviceId(2)
}

/// Device `x` is one of the run's host threads: the submitting one (2) or the reading one (3).
pub open spec fn is_host_row(x: DeviceId) -> bool {
    x == DeviceId(2) || x == DeviceId(3)
}

/// The last host fill of GPU event `j`'s record before it.
pub open spec fn last_fill(j: nat) -> nat {
    let l = if j < 8 {
        j
    } else {
        op_place(j)
    };
    (j - l) as nat + if l < 4 {
        1nat
    } else if l < 8 {
        5nat
    } else {
        9nat
    }
}

/// The last event with a part on device `x`.
pub open spec fn last_on(x: DeviceId) -> nat {
    if x.0 == 0 {
        62
    } else if x.0 == 1 {
        61
    } else if x.0 == 2 {
        45
    } else {
        63
    }
}

/// **The call of entry `j` of device `x`'s log held the completion of event `i`'s part on `y`.**
/// Entry 64 is the `Saw` at the end.
pub open spec fn call_held(j: nat, x: DeviceId, i: nat, y: DeviceId) -> bool {
    if j == 64 {
        i == last_on(x) && y == x
    } else if x.0 < 2 {
        ||| i == last_fill(j)
        ||| is_staged(j) && j >= 36 && i + 28 == j
        ||| j == 62 && i == 35
    } else if x.0 == 2 {
        j >= 36 && i + 26 == j
    } else {
        i + 1 == j
    }
}

/// What entry `j` of device `x`'s log waits on: what its call held the completion of.
pub open spec fn waits_of(j: nat, x: DeviceId) -> ISet<Wait> {
    ISet::new(
        |w: Wait|
            match w {
                Wait::Device(_, _) => false,
                Wait::HostObserved(e, y) => run_part(e, y) && ref_index(e) < j && call_held(
                    j,
                    x,
                    ref_index(e),
                    y,
                ),
            },
    )
}

/// The tokens that the call of entry `j` of device `x`'s log held: completions, and no ticket.
pub open spec fn known_of(j: nat, x: DeviceId) -> ISet<Know> {
    ISet::new(
        |k: Know|
            match k {
                Know::Submitted(_, _, _, _) => false,
                Know::Done(s, num, e, y) => s == 0 && num == ref_index(e) && run_part(e, y)
                    && ref_index(e) < j && call_held(j, x, ref_index(e), y),
            },
    )
}

/// What a note at entry `j` of device `x`'s log knows: nothing, but for the last one.
pub open spec fn saw_known(j: nat, x: DeviceId) -> ISet<Know> {
    if j == 64 {
        known_of(64, x)
    } else {
        ISet::empty()
    }
}

/// Device `x`'s log, all on one stream: entry `j` hands over event `j`'s part on `x` when it has
/// one, else it is an empty note; entry 64 notes that the row's last event finished. Opaque:
/// `lemma_dev_log` states its entries.
#[verifier::opaque]
pub open spec fn dev_log(x: DeviceId) -> SubmitLog {
    Seq::new(
        65,
        |j: int|
            if j < 64 && on_dev(j as nat, x) {
                Submission::Op {
                    at: op_ref(wit_op(j as nat)),
                    num: j as nat,
                    stream: 0,
                    sent: part_sent(j as nat, x),
                    staged: staged_of(j as nat),
                    waits: waits_of(j as nat, x),
                    known: known_of(j as nat, x),
                }
            } else {
                Submission::Saw {
                    refs: ISet::empty(),
                    num: j as nat,
                    known: saw_known(j as nat, x),
                }
            },
    )
}

/// The logs: one for each of the deployment's four devices (the two GPUs and the two host threads).
pub open spec fn run_logs() -> IMap<DeviceId, SubmitLog> {
    IMap::new(|x: DeviceId| x.0 < 4, |x: DeviceId| dev_log(x))
}

pub proof fn lemma_dev_log(x: DeviceId, j: nat)
    requires
        j < 65,
    ensures
        dev_log(x).len() == 65,
        j < 64 && on_dev(j, x) ==> dev_log(x)[j as int] == (Submission::Op {
            at: op_ref(wit_op(j)),
            num: j,
            stream: 0,
            sent: part_sent(j, x),
            staged: staged_of(j),
            waits: waits_of(j, x),
            known: known_of(j, x),
        }),
        !(j < 64 && on_dev(j, x)) ==> dev_log(x)[j as int] == (Submission::Saw {
            refs: ISet::empty(),
            num: j,
            known: saw_known(j, x),
        }),
{
    reveal(dev_log);
}

} // verus!
