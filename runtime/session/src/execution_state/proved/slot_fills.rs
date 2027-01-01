//! **What a host fill leaves in its slot**: the slot has its source's bytes, as many as the fill
//! copies (`lemma_fill_left`), for any host kernel that meets the fill's contract. `records` uses
//! it for the load, `uploads_sent` for each later record.
#![cfg_attr(
    not(verus_keep_ghost),
    allow(
        unused_imports,
        dead_code,
        reason = "proofs: plain cargo strips what reads them"
    )
)]
use super::super::*;
use super::super::clauses::*;
use super::super::steps::open::*;
use super::super::steps::quiet::*;
use super::super::steps::run::*;
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::equal::{lemma_pair_bytes, same_byte};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::record_open::{fill_states, slot_whole};
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::const_len::{const_len, lemma_const_bytes};
#[cfg(verus_keep_ghost)]
use coral_runtime_table_checks::staged_facts::whole_write::{lemma_whole_bytes, writes_whole};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::bounds::{input_bounds_ok, lemma_bounds_unit};
use coral_plan_ir::data::DeploymentData;
#[cfg(verus_keep_ghost)]
use coral_plan_devices::devices::{lemma_contract_den, lemma_unit_contract};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::{lemma_event_den, pair_den};
use coral_plan_ir::ids::BufferIx;
use coral_runtime_plugin::plugin::backend::{DevRange, SlotView};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::{args_ok, contract_of};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::ints_hold;
use coral_spec::execution::memory::{Addr, Args, BufferId, Mem};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{addr_plus, byte_range, same_outside};
use vstd::prelude::*;

verus! {

/// **A fill of a plan, at a record's arguments**: unit `u` of plan `q` writes buffer `slot` from
/// buffer `inbox`, `n` bytes.
pub(crate) ghost struct FillAt {
    /// The plan data.
    pub(crate) d: DeploymentData,
    /// The plan and the unit.
    pub(crate) at: (int, int),
    /// The buffer that it fills.
    pub(crate) slot: BufferIx,
    /// The buffer that it reads.
    pub(crate) inbox: BufferIx,
    /// The bytes of each buffer.
    pub(crate) n: int,
    /// The record's arguments.
    pub(crate) args: Args,
}

impl FillAt {
    /// The first byte of the slot.
    pub(crate) open spec fn slot_at(self) -> Addr {
        self.args.base[BufferId(self.slot.0 as nat)]
    }

    /// The first byte of the inbox.
    pub(crate) open spec fn inbox_at(self) -> Addr {
        self.args.base[BufferId(self.inbox.0 as nat)]
    }

    /// **What verified startup checked of the fill**: its contract states that the two buffers'
    /// words are equal, it writes the whole slot, and the two buffers are `n` bytes each and share
    /// none. The arguments fit the plan.
    #[verifier::opaque]
    pub(crate) open spec fn right(self) -> bool {
        let (d, q, u) = (self.d, self.at.0, self.at.1);
        &&& input_bounds_ok(d) && 0 <= q < d.plans@.len() && args_ok(d.den(), q as nat, self.args)
        &&& fill_states(d, q, u, self.slot, self.inbox, self.n / 4) && self.n % 4 == 0
        &&& slot_whole(d, q, u, self.slot, self.n) && const_len(
            d.plans@[q].frame,
            self.inbox.0 as int,
            self.n,
        )
        &&& byte_range(self.inbox_at(), self.n as nat).disjoint(
            byte_range(self.slot_at(), self.n as nat),
        )
    }
}

/// Memory with the bytes `from` at `src` and nothing else.
// verus-lint: allow(bytes): the bytes that a memory holds at a range
pub(crate) open spec fn memory_with_only(src: DevRange, from: Seq<u8>) -> Mem {
    Mem {
        bytes: IMap::new(|x: Addr| src.addrs().contains(x), |x: Addr| from[x.offset - src.base()]),
    }
}

/// Memory `m` with the bytes `b` at `dst`.
// verus-lint: allow(bytes): the bytes that a memory holds at a range
pub(crate) open spec fn then_at(m: Mem, dst: DevRange, b: Seq<u8>) -> Mem {
    Mem { bytes: m.bytes.union_prefer_right(memory_with_only(dst, b).bytes) }
}

/// Two nonempty ranges with the same bytes are one range.
pub(crate) proof fn lemma_same_range(a: Addr, k: nat, b: Addr, n: nat)
    requires
        n > 0,
        byte_range(a, k) == byte_range(b, n),
    ensures
        a == b && k == n,
{
    let last = |x: Addr, l: nat| addr_plus(x, l - 1);
    assert(byte_range(b, n).contains(b) && byte_range(b, n).contains(last(b, n)));
    assert(byte_range(a, k).contains(b));
    assert(byte_range(a, k).contains(a) && byte_range(a, k).contains(last(a, k)));
    assert(byte_range(b, n).contains(a) && byte_range(b, n).contains(last(a, k)));
}

/// The memory after a fill: the source's bytes and what was left in the slot.
// verus-lint: allow(bytes): the bytes that a host unit read, as the log keeps them
pub(crate) open spec fn after_fill(src: DevRange, from: Seq<u8>, after: SlotView) -> Mem {
    then_at(memory_with_only(src, from), after.range, after.bytes)
}

/// **A fill's slot holds the bytes of its source**, for any host kernel. Only the unit's contract
/// says what a run left, and it states that the words of the slot equal those of the inbox. So the
/// inbox lies in what the unit read, the slot is the plan's buffer, and byte `i` of what was left
/// is byte `i` of the inbox.
pub(crate) proof fn lemma_fill_left<B: Backend, K: HostKernel<B>>(
    k: K,
    unit: K::Unit,
    f: FillAt,
    src: DevRange,
    from: Seq<u8>,
    after: SlotView,
)
    requires
        f.right(),
        k.contract(unit) == contract_of(f.d.den(), f.at.0 as nat, f.at.1),
        k.binds(unit, f.args, src, after.range) && k.runs(unit, from, src, after),
        from.len() == src.len() && after.bytes.len() == after.range.len(),
        src.addrs().disjoint(after.range.addrs()),
    ensures
        f.n > 0 && after.range.addr() == f.slot_at() && after.range.len() == f.n,
        byte_range(f.inbox_at(), f.n as nat).subset_of(src.addrs()),
        forall|i: int|
            0 <= i < f.n ==> #[trigger] after.bytes[i] == from[f.inbox_at().offset + i
                - src.base()],
{
    lemma_fill_contract(f);
    lemma_fill_pairs(k, unit, f, src, from, after);
    assert forall|i: int| 0 <= i < f.n implies #[trigger] after.bytes[i] == from[f.inbox_at().offset
        + i - src.base()] by {
        lemma_fill_byte(f, src, from, after, i);
    }
    assert forall|y: Addr| #[trigger]
        byte_range(f.inbox_at(), f.n as nat).contains(y) implies src.addrs().contains(y) by {
        let i = y.offset - f.inbox_at().offset;
        lemma_fill_byte(f, src, from, after, i);
        assert(y == addr_plus(f.inbox_at(), i));
    }
}

/// After the fill the slot and the inbox have the same bytes, and the slot is the plan's buffer.
proof fn lemma_fill_pairs<B: Backend, K: HostKernel<B>>(
    k: K,
    unit: K::Unit,
    f: FillAt,
    src: DevRange,
    from: Seq<u8>,
    after: SlotView,
)
    requires
        f.right(),
        k.contract(unit) == contract_of(f.d.den(), f.at.0 as nat, f.at.1),
        k.binds(unit, f.args, src, after.range) && k.runs(unit, from, src, after),
        from.len() == src.len() && after.bytes.len() == after.range.len(),
        src.addrs().disjoint(after.range.addrs()),
    ensures
        after.range.addr() == f.slot_at() && after.range.len() == f.n,
        forall|i: int|
            0 <= i < f.n ==> #[trigger] same_byte(
                after_fill(src, from, after),
                f.args,
                f.slot.0,
                f.inbox.0,
                i,
            ),
{
    let (m0, m1) = (memory_with_only(src, from), after_fill(src, from, after));
    let e = k.contract(unit).events[0];
    lemma_fill_contract(f);
    k.lemma_fits(unit, f.args, src, from, after, m0);
    let kd = f.d.contracts@[f.d.plans@[f.at.0].units@[f.at.1].contract.0 as int];
    lemma_whole_bytes(kd, f.slot, f.n, m0, f.args);
    lemma_same_range(after.range.addr(), after.range.len(), f.slot_at(), f.n as nat);
    lemma_fill_memory(src, from, after);
    let (a, b) = (pair_den(f.slot, f.inbox, f.n / 4), pair_den(f.inbox, f.slot, f.n / 4));
    assert(ints_hold(e.int_post, m1, f.args));
    let (i, j) = (e.int_post.index_of(a), e.int_post.index_of(b));
    assert(e.int_post[i] == a && e.int_post[j] == b);
    lemma_pair_bytes(m1, f.args, f.slot, f.inbox, f.n / 4);
}

/// The memory after a fill holds what it read and what it left, and is the one before it outside
/// the slot.
proof fn lemma_fill_memory(src: DevRange, from: Seq<u8>, after: SlotView)
    requires
        from.len() == src.len() && after.bytes.len() == after.range.len(),
        src.addrs().disjoint(after.range.addrs()),
    ensures
        same_outside(
            memory_with_only(src, from),
            after_fill(src, from, after),
            after.range.addrs(),
        ),
        holds_at(after_fill(src, from, after), after.range@, after.bytes),
        holds_at(after_fill(src, from, after), src@, from),
{
    reveal(holds_at);
    let m1 = after_fill(src, from, after);
    assert forall|i: int| 0 <= i < from.len() implies m1.bytes.contains_key(
        Addr { device: src.device(), offset: src.base() + i },
    ) && #[trigger] m1.bytes[Addr { device: src.device(), offset: src.base() + i }] == from[i] by {
        let x = Addr { device: src.device(), offset: src.base() + i };
        assert(src.addrs().contains(x));
        assert(!after.range.addrs().contains(x));
    }
}

/// One byte: the inbox's byte lies in the source, and is the slot's.
proof fn lemma_fill_byte(f: FillAt, src: DevRange, from: Seq<u8>, after: SlotView, i: int)
    requires
        0 <= i < f.n && from.len() == src.len(),
        after.range.addr() == f.slot_at() && after.range.len() == f.n,
        byte_range(f.inbox_at(), f.n as nat).disjoint(byte_range(f.slot_at(), f.n as nat)),
        same_byte(after_fill(src, from, after), f.args, f.slot.0, f.inbox.0, i),
    ensures
        src.addrs().contains(addr_plus(f.inbox_at(), i)),
        after.bytes[i] == from[f.inbox_at().offset + i - src.base()],
{
    let (x, y) = (addr_plus(f.slot_at(), i), addr_plus(f.inbox_at(), i));
    assert(byte_range(f.inbox_at(), f.n as nat).contains(y) && after.range.addrs().contains(x));
    assert(!after.range.addrs().contains(y));
}

/// The parts of a right fill, in the deployment's words: one event without preconditions that
/// writes the slot and states the pair both ways.
proof fn lemma_fill_contract(f: FillAt)
    requires
        f.right(),
    ensures
        ({
            let kd = f.d.contracts@[f.d.plans@[f.at.0].units@[f.at.1].contract.0 as int];
            &&& contract_of(f.d.den(), f.at.0 as nat, f.at.1) == kd.den()
            &&& kd.den().events[0] == kd.events@[0].den() && kd.den().events[0].int_pre.len() == 0
            &&& writes_whole(kd, f.slot, f.n)
            &&& kd.den().events[0].int_post.contains(pair_den(f.slot, f.inbox, f.n / 4))
            &&& kd.den().events[0].int_post.contains(pair_den(f.inbox, f.slot, f.n / 4))
        }),
        f.n > 0 && f.args.base.contains_key(BufferId(f.slot.0 as nat)) && f.args.base.contains_key(
            BufferId(f.inbox.0 as nat),
        ),
        byte_range(f.inbox_at(), f.n as nat).disjoint(byte_range(f.slot_at(), f.n as nat)),
        f.n % 4 == 0,
{
    reveal(FillAt::right);
    reveal(fill_states);
    reveal(slot_whole);
    let (d, q, u) = (f.d, f.at.0, f.at.1);
    lemma_bounds_unit(d, q, u);
    lemma_unit_contract(d, q, u);
    let kd = d.contracts@[d.plans@[q].units@[u].contract.0 as int];
    lemma_contract_den(kd);
    lemma_event_den(kd.events@[0]);
    lemma_const_bytes(d, q as nat, f.args, f.slot.0, f.n);
    lemma_const_bytes(d, q as nat, f.args, f.inbox.0, f.n);
    let (e, post) = (kd.events@[0], kd.den().events[0].int_post);
    let i = choose|i: int|
        0 <= i < e.int_post@.len() && (#[trigger] e.int_post@[i]).den() == pair_den(
            f.slot,
            f.inbox,
            f.n / 4,
        );
    let j = choose|i: int|
        0 <= i < e.int_post@.len() && (#[trigger] e.int_post@[i]).den() == pair_den(
            f.inbox,
            f.slot,
            f.n / 4,
        );
    assert(post[i] == e.int_post@[i].den() && post[j] == e.int_post@[j].den());
}

} // verus!
