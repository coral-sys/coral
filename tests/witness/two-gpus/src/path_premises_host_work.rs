//! **What the host did, as values**: the range and the bytes of each slot, the source that each
//! fill reads, and what the host did at each entry of its two rows. `path_premises_host` asks the
//! premises about host work of them.
#[cfg(verus_keep_ghost)]
use crate::log_order::*;
#[cfg(verus_keep_ghost)]
use crate::deploy::lane;
use crate::serve_run::*;
use coral_runtime_plugin::plugin::backend::DevRange;
use coral_spec::execution::host::HostWorkEntry;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Ranges and bytes
/// `x` is slot `k`, whole.
pub open spec fn is_range(x: DevRange, k: nat) -> bool {
    x.device() == run_device(k) && x.base() == 256 * k && x.len() == run_size(k)
}

/// `rs` holds the range of every slot below `n`. A range has no other form than the one
/// `DevRange::lemma_dev_range` returns, so the table is a parameter of what follows, and
/// `lemma_ranges` makes one.
#[verifier::opaque]
pub open spec fn ranges_to(rs: Seq<DevRange>, n: nat) -> bool {
    rs.len() == n && forall|k: int| 0 <= k < n ==> is_range(#[trigger] rs[k], k as nat)
}

/// The table of all 153 slots.
pub open spec fn ranges_ok(rs: Seq<DevRange>) -> bool {
    ranges_to(rs, 153)
}

/// The ranges of the slots below `n`.
proof fn lemma_ranges_to(n: nat) -> (rs: Seq<DevRange>)
    requires
        n <= 153,
    ensures
        ranges_to(rs, n),
    decreases n,
{
    reveal(ranges_to);
    if n == 0 {
        Seq::empty()
    } else {
        let k = (n - 1) as nat;
        let rs = lemma_ranges_to(k);
        let x = DevRange::lemma_dev_range(
            run_device(k).0 as u64,
            (256 * k) as u64,
            run_size(k) as u64,
        );
        assert(is_range(x, k));
        rs.push(x)
    }
}

/// There is such a table.
pub proof fn lemma_ranges() -> (rs: Seq<DevRange>)
    ensures
        ranges_ok(rs),
{
    lemma_ranges_to(153)
}

/// Entry `k` of the table is slot `k`.
pub proof fn lemma_slot_range(rs: Seq<DevRange>, k: nat)
    requires
        ranges_ok(rs),
        k < 153,
    ensures
        rs[k as int].device() == run_device(k),
        rs[k as int].base() == 256 * k,
        rs[k as int].len() == run_size(k),
{
    reveal(ranges_to);
    assert(is_range(rs[k as int], k));
}

/// The bytes of slot `k` before event `i`.
// verus-lint: allow(bytes): the bytes that a host fill took or left and a host read returned, as `HostWorkEntry` holds them
pub open spec fn slot_bytes(i: nat, k: nat) -> Seq<u8> {
    Seq::new(
        run_size(k) as nat,
        |o: int| wit_byte(i, Addr { device: run_device(k), offset: 256 * k + o }),
    )
}

/// The staging slot or outbox that event `j` uses: a fill and a readback write it, a copy to a GPU
/// and the host's read read it. `None`: it uses none.
pub open spec fn slot_used(j: nat) -> Option<nat> {
    if j < 8 {
        Some((70 + lane(j as int)) as nat)
    } else if op_place(j) < 12 {
        Some((74 + lane(op_place(j) as int)) as nat)
    } else if j == 34 || j == 35 || j == 62 || j == 63 {
        Some(86)
    } else {
        None
    }
}

/// The source that fill `j` reads: a weight, or a value of the request's inbox.
pub open spec fn source_of(j: nat) -> nat {
    if j < 8 {
        114 + j / 4
    } else if j < 36 {
        135 + op_place(j) / 4
    } else {
        147 + op_place(j) / 4
    }
}

// ---------------------------------------------------------------- What the host did
/// What the host did at entry `n` of row `h`: a fill copies its source into its slot, a read
/// returns the outbox, and every other entry is a note.
pub open spec fn did_at(rs: Seq<DevRange>, h: DeviceId, n: nat) -> HostWorkEntry {
    if h.0 == 2 && is_fill(n) {
        HostWorkEntry::Unit {
            src: rs[source_of(n) as int]@,
            from: slot_bytes(n, source_of(n)),
            dst: rs[slot_used(n)->0 as int]@,
            after: slot_bytes(n + 1, slot_used(n)->0),
        }
    } else if h.0 == 3 && (n == 35 || n == 63) {
        HostWorkEntry::Read { src: rs[86 as int]@, bytes: slot_bytes(n, 86) }
    } else {
        HostWorkEntry::Saw
    }
}

/// **What the host rows did** (`Sides::ran`), by row and entry.
pub open spec fn wit_ran(rs: Seq<DevRange>) -> IMap<(DeviceId, int), HostWorkEntry> {
    IMap::new(
        |x: (DeviceId, int)| (x.0.0 == 2 || x.0.0 == 3) && 0 <= x.1 < 65,
        |x: (DeviceId, int)| did_at(rs, x.0, x.1 as nat),
    )
}

} // verus!
