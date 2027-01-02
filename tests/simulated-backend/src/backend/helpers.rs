//! Refusal constants, small exec helpers, and proof helpers for `CpuBackend`.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(unused_imports, reason = "spec and proof items, erased by plain cargo")
)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_submission::tokens::Held;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::entry_has;

verus! {

/// The reason of the refusal of an allocation that does not fit.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OUT_OF_MEMORY: &'static str = "an allocation that does not fit";

/// The alignment of a staging slot's first host byte. A slot takes a whole number of blocks of this
/// size.
pub const SLOT_ALIGN: u64 = 256;

/// The reason of the refusal of a launch whose digest the kernel table lacks.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNKNOWN_KERNEL: &'static str = "a launch whose digest the kernel table lacks";

/// The reason of the refusal of a kernel or a copy that read or wrote outside every allocation.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OUT_OF_RANGE: &'static str =
    "a kernel or a copy that reads or writes outside every allocation";

/// The reason of the refusal of a call this device cannot take (a code of another length, a pointer
/// to another device, a scalar outside its width's range or of a width other than 4 or 8, a grid or
/// block of another rank).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const UNFIT: &'static str = "a call that this device cannot take";

/// The reason of the refusal of a call that does nothing: a launch with a zero grid or block
/// dimension, or a copy of zero bytes. It is refused, never skipped, since its record would say a
/// call ran.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const EMPTY: &'static str = "a call that does nothing";

/// The reason of the refusal of a packed op, graph or slot made by another handle.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OTHER_HANDLE: &'static str = "a packed op, graph, ticket or slot of another handle";

/// The reason of the refusal of a device allocation whose first byte is not a multiple of 256.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const MISALIGNED: &'static str =
    "a device allocation whose first byte is not a multiple of 256";

/// The reason of the refusal of a device allocation that meets one given before.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OVERLAP: &'static str = "a device allocation that meets one given before";

/// The reason of the refusal of a copy whose device range is of another device. The address alone
/// does not show it, since two rows may use one address.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OTHER_ROW: &'static str = "a copy whose device range is of another device";

/// The reason of the refusal of a copy whose two sides differ in length.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const OTHER_LENGTH: &'static str = "a copy whose two sides differ in length";

/// The alignment of every device allocation's first byte.
pub const DEVICE_ALIGN: u64 = 256;

/// The refusal of a call this device cannot take.
pub(super) fn unfit() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Backend, UNFIT, None)
}

/// The refusal of a call that does nothing.
pub(super) fn empty() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, EMPTY, None)
}

/// A slot, ticket or packed op of another handle, refused by name.
pub(super) fn other_handle() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, OTHER_HANDLE, None)
}

/// The refusal of a copy outside every allocation, before anything ran.
pub(super) fn out_of_range() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Backend, OUT_OF_RANGE, None)
}

/// The refusal of a copy whose range names another memory row, before anything ran.
pub(super) fn other_row() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, OTHER_ROW, None)
}

/// The refusal of a copy whose two sides differ in length, before anything ran.
pub(super) fn other_length() -> (f: Fault)
    ensures
        f.kind is NotEnqueued,
{
    Fault::ours(FaultKind::NotEnqueued, FaultOrigin::Contract, OTHER_LENGTH, None)
}

/// Three dimensions.
pub(super) fn dims3(v: &[u32]) -> (d: [u32; 3])
    requires
        v@.len() == 3,
    ensures
        d@ == v@,
{
    let d = [v[0], v[1], v[2]];
    assert(d@ =~= v@);
    d
}

/// Inserting a fresh key into a ghost map preserves every previously present value.
pub(super) proof fn lemma_map_values_subset<V>(
    old_map: Map<nat, V>,
    new_map: Map<nat, V>,
    k: nat,
    entry: V,
)
    requires
        !old_map.dom().contains(k),
        new_map == old_map.insert(k, entry),
    ensures
        ISet::new(
            |x: V| exists|j: nat| old_map.dom().contains(j) && #[trigger] old_map[j] == x,
        ).subset_of(
            ISet::new(
                |x: V| exists|j: nat| new_map.dom().contains(j) && #[trigger] new_map[j] == x,
            ),
        ),
{
    let s0 = ISet::new(
        |x: V| exists|j: nat| old_map.dom().contains(j) && #[trigger] old_map[j] == x,
    );
    let s1 = ISet::new(
        |x: V| exists|j: nat| new_map.dom().contains(j) && #[trigger] new_map[j] == x,
    );
    assert forall|y: V| #[trigger] s0.contains(y) implies s1.contains(y) by {
        let j = choose|j: nat| old_map.dom().contains(j) && #[trigger] old_map[j] == y;
        assert(new_map.dom().contains(j) && new_map[j] == y);
    }
}

impl CpuBackend {
    /// Post-`cpu_read` + `came_auth` insertion proof step for `CpuBackend::read_into`.
    pub(super) proof fn lemma_read_into_pushed(
        handles: (CpuBackend, CpuBackend),
        op: (u32, EventRef, DevRange, DevRange, Seq<u8>),
        waits: &Waits<CpuBackend>,
        held: Held,
        tok: Option<Submitted>,
    )
        requires
            ({
                let (old_self, new_self) = handles;
                let (stream, at, src, dst, bytes) = op;
                let known = held_known(held.tickets@, held.dones@);
                &&& old_self.wf()
                &&& src.device() == old_self.device@
                &&& src.len() == dst.len()
                &&& !old_self.came_auth@@.dom().contains(old_self.came_next@)
                &&& new_self.came_auth@.id() == old_self.came_auth@.id()
                &&& new_self.came_auth@@ == old_self.came_auth@@.insert(
                    old_self.came_next@,
                    (at, dst, bytes),
                )
                &&& new_self.device == old_self.device
                &&& new_self.host == old_self.host
                &&& new_self.sid == old_self.sid
                &&& new_self.deployment == old_self.deployment
                &&& new_self.caps == old_self.caps
                &&& new_self.gcomms == old_self.gcomms
                &&& new_self.usable == old_self.usable
                &&& new_self.in_flight == old_self.in_flight
                &&& new_self.live == old_self.live
                &&& new_self.number == old_self.number
                &&& new_self.grants == old_self.grants
                &&& new_self.retired == old_self.retired
                &&& new_self.settled == old_self.settled
                &&& new_self.hosts == old_self.hosts
                &&& new_self.host_given == old_self.host_given
                &&& held_waits(held.tickets@, held.dones@) == waits_of(
                    waits.sid@,
                    ticket_sets(waits.device@),
                    done_sets(waits.host@),
                )
                &&& known == known_of(ticket_sets(waits.device@), done_sets(waits.host@))
                &&& recorded(
                    old_self.log.entries(),
                    &new_self.log,
                    old_self.log.sid(),
                    old_self.log.dev(),
                    known,
                    Submission::Op {
                        at,
                        num: entry_num(new_self.log.entries().last()),
                        stream: stream as nat,
                        sent: seq![
                            cpu_copy_sent(
                                Addr { device: old_self.log.dev(), offset: src.base() as int },
                                dst.addr(),
                                src.len() as nat,
                            ),
                        ],
                        staged: None,
                        waits: held_waits(held.tickets@, held.dones@),
                        known,
                    },
                    true,
                    tok,
                )
            }),
        ensures
            ({
                let (old_self, new_self) = handles;
                let (stream, at, src, dst, _bytes) = op;
                let v0 = old_self.view();
                let v1 = new_self.view();
                let s1 = v1.log.last();
                let known = held_known(held.tickets@, held.dones@);
                &&& num_after(
                    old_self.log.entries(),
                    known,
                    entry_num(new_self.log.entries().last()),
                )
                &&& v1.log == v0.log.push(s1)
                &&& v0.came->0.subset_of(v1.came->0)
                &&& same_handle(v0, v1)
                &&& s1 == (Submission::Op {
                    at,
                    num: entry_num(s1),
                    stream: stream as nat,
                    sent: seq![copy_sent(Self::copy_code(), seq![(src, dst)])],
                    staged: None,
                    waits: waits_of(waits.sid@, ticket_sets(waits.device@), done_sets(waits.host@)),
                    known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
                })
                &&& tok is Some
                &&& tok matches Some(t) ==> t.sid() == old_self.log.sid() && t.dev()
                    == old_self.log.dev() && t.num() == entry_num(s1) && t.tokens() == entry_tokens(
                    old_self.log.sid(),
                    old_self.log.dev(),
                    s1,
                ) && forall|e: EventRef| t.refs().contains(e) <==> #[trigger] entry_has(s1, e)
            }),
    {
        let (old_self, new_self) = handles;
        let (stream, at, src, dst, bytes) = op;
        let known = held_known(held.tickets@, held.dones@);
        reveal(recorded);
        reveal(same_handle);
        lemma_one_copy(src, dst);
        assert(num_after(old_self.log.entries(), known, entry_num(new_self.log.entries().last())));
        let v0 = old_self.view();
        let v1 = new_self.view();
        let s1 = v1.log.last();
        assert(v1.log == v0.log.push(s1));
        assert(v1.sid == v0.sid && v1.device == v0.device);
        lemma_map_values_subset(
            old_self.came_auth@@,
            new_self.came_auth@@,
            old_self.came_next@,
            (at, dst, bytes),
        );
        assert(v0.came->0.subset_of(v1.came->0));
        assert(same_handle(v0, v1));
        assert(s1 == (Submission::Op {
            at,
            num: entry_num(s1),
            stream: stream as nat,
            sent: seq![copy_sent(Self::copy_code(), seq![(src, dst)])],
            staged: None,
            waits: waits_of(waits.sid@, ticket_sets(waits.device@), done_sets(waits.host@)),
            known: known_of(ticket_sets(waits.device@), done_sets(waits.host@)),
        }));
    }
}

} // verus!
