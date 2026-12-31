//! **The memory of a run from its slots** (`run`): the bytes of a slot before each event, that an
//! event changes the slot alone that it writes, and which events and staged bytes a log may name.
//! One text for each example whose `run` says which slots there are, how long they are, and what
//! they hold.
#[cfg(verus_keep_ghost)]
use {
    super::run::*, coral_spec::execution::kernel_contract::*, coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
};
use vstd::prelude::*;

verus! {

/// Address `x` is a byte of slot `k`.
pub open spec fn in_slot(x: Addr, k: nat) -> bool {
    is_slot(k) && x.device == slot_row(k) && slot_first(k) <= x.offset < slot_first(k) + slot_size(
        k,
    )
}

/// The bytes of slot `k`.
pub open spec fn slot_bytes(k: nat) -> ISet<Addr> {
    ISet::new(|x: Addr| in_slot(x, k))
}

/// The byte at `x` before event `i`.
pub open spec fn run_byte(i: nat, x: Addr) -> u8 {
    let k = slot_of(x);
    if in_slot(x, k) {
        held_byte(i, k, (x.offset - slot_first(k)) as nat)
    } else {
        0
    }
}

/// Memory before event `i`: every byte has a value. Opaque: read through `lemma_run_mem`.
#[verifier::opaque]
pub open spec fn run_mem(i: nat) -> Mem {
    Mem { bytes: IMap::new(|x: Addr| true, |x: Addr| run_byte(i, x)) }
}

/// Memory before event `i` at one address.
pub proof fn lemma_run_mem(i: nat, x: Addr)
    ensures
        run_mem(i).bytes.contains_key(x),
        run_mem(i).bytes[x] == run_byte(i, x),
{
    reveal(run_mem);
}

/// Byte `o` of slot `k`.
pub proof fn lemma_slot_byte(i: nat, k: nat, o: nat)
    requires
        is_slot(k),
        o < slot_size(k),
    ensures
        in_slot(addr_plus(slot_addr(k), o as int), k),
        run_mem(i).bytes.contains_key(addr_plus(slot_addr(k), o as int)),
        run_mem(i).bytes[addr_plus(slot_addr(k), o as int)] == held_byte(i, k, o),
{
    let x = addr_plus(slot_addr(k), o as int);
    lemma_run_mem(i, x);
    lemma_slot_of(x, k);
}

/// The bytes that event `j` writes.
pub open spec fn stores_of(j: nat) -> ISet<Addr> {
    match writes_slot(j) {
        Some(k) => slot_bytes(k),
        None => ISet::empty(),
    }
}

/// The bytes that it reads.
pub open spec fn loads_of(j: nat) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|k: nat|
                reads_slot(j, k) && #[trigger] in_slot(x, k) && reads_byte(
                    j,
                    k,
                    (x.offset - slot_first(k)) as nat,
                ),
    )
}

/// Event `j`, with what it reads and writes, from memory `j` to memory `j + 1`.
pub open spec fn step_event(j: nat) -> EventExecution {
    EventExecution { m0: run_mem(j), m1: run_mem(j + 1), loads: loads_of(j), stores: stores_of(j) }
}

/// A slot's bytes change only at an event that writes it.
pub proof fn lemma_held_step(i: nat, k: nat, o: nat)
    requires
        i < n_events(),
        is_slot(k),
        held_byte(i + 1, k, o) != held_byte(i, k, o),
    ensures
        writes_slot(i) == Some(k),
{
}

/// **Event `j` changes memory at its stores alone.**
pub proof fn lemma_mem_step(j: nat)
    requires
        j < n_events(),
    ensures
        same_outside(run_mem(j), run_mem(j + 1), stores_of(j)),
        run_mem(j + 1) == apply(run_mem(j), step_event(j)),
{
    let (m0, m1, st) = (run_mem(j), run_mem(j + 1), stores_of(j));
    assert forall|x: Addr| !st.contains(x) implies run_byte(j, x) == run_byte(j + 1, x) by {
        let k = slot_of(x);
        let o = (x.offset - slot_first(k)) as nat;
        if in_slot(x, k) && held_byte(j, k, o) != held_byte(j + 1, k, o) {
            lemma_held_step(j, k, o);
        }
    }
    assert forall|x: Addr| #[trigger] st.complement().contains(x) implies (m0.bytes.contains_key(x)
        <==> m1.bytes.contains_key(x)) && (m0.bytes.contains_key(x) ==> m0.bytes[x]
        == m1.bytes[x]) by {
        lemma_run_mem(j, x);
        lemma_run_mem(j + 1, x);
    }
    assert forall|x: Addr| #[trigger] st.contains(x) implies m1.bytes.contains_key(x) by {
        lemma_run_mem(j + 1, x);
    }
    let a = apply(m0, step_event(j));
    assert forall|x: Addr| #[trigger]
        a.bytes.contains_key(x) == m1.bytes.contains_key(x) && (a.bytes.contains_key(x)
            ==> a.bytes[x] == m1.bytes[x]) by {
        lemma_run_mem(j, x);
        lemma_run_mem(j + 1, x);
    }
    assert(a.bytes =~= m1.bytes);
}

// ---------------------------------------------------------------- Events in a log
/// Event `e` is one of the run's, and `x` is its row.
pub open spec fn run_part(e: EventRef, x: DeviceId) -> bool {
    e.step < n_records() && e.unit < n_units(e.step) && e.local == 0 && row_of(
        event_at(e.step, e.unit),
    ) == x
}

/// Its number.
pub open spec fn index_of(e: EventRef) -> nat {
    event_at(e.step, e.unit)
}

/// The bytes that the host staged for upload `j`: the slot that it writes, as it leaves it.
pub open spec fn staged_of(j: nat) -> Option<Mem> {
    if is_upload_at(j) {
        Some(
            Mem {
                bytes: IMap::new(
                    |x: Addr| in_slot(x, writes_slot(j)->0),
                    |x: Addr| run_byte(j + 1, x),
                ),
            },
        )
    } else {
        None
    }
}

} // verus!
