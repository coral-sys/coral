//! **The units that the engine builds meet their contracts** (`engine_units_meet`, one half of
//! `host_built_ok_through`): every finished unit of a record at most `k` whose bytes are the
//! engine's (a host kernel's unit, or a staged upload) meets its contract.
//!
//! The run's facts speak of the memories of the trace's op (`host_works_did`). `meets` speaks of
//! the record's event, whose first memory is the memory in plan order and whose last is that memory
//! with the op's stores applied (`event_from` of `written`). The record's first memory agrees with
//! the op's on the unit's source and its whole slot range (`lemma_kept_agree`), so the kernel's
//! facts carry over to the record (`lemma_unit_record`), and the kernel's own proof
//! (`HostKernel::lemma_meets`) gives `meets`.
mod host_cache_slots;
pub mod planned;
pub mod said;

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::backend::{Backend, DevRange, HostKernel, SlotView};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::{
    holds_at, host_entries_own, host_work_did, names_honest, source_byte, sources_apart,
};
use coral_spec::execution::host::HostWorkEntry;
use coral_spec::execution::memory::DeviceId;
use coral_spec::execution::run::written::{BodyValues, SubmittedInvocation};
#[cfg(verus_keep_ghost)]
use coral_plan_devices::copy::meets::{copy_run, moved_addr, same_byte, CopyMove};
#[cfg(verus_keep_ghost)]
use {
    crate::session::slot_order::{lemma_one_writer, lemma_writes_at_record, pre_at},
    coral_plan_devices::host_static::uses::one_writer::host_buffer_one_writer,
    coral_plan_devices::host_static::writes_fixed::host_writes_fixed,
    coral_spec::execution::run::host_static::host_bytes_in_buffers,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::{lemma_written_no_op, lemma_written_shape};
#[cfg(verus_keep_ghost)]
use {
    coral_plan_devices::copy::meets::form_names,
    coral_plan_devices::copy::meets::named::{lemma_copy_reads_named, lemma_moved_named},
    coral_spec::execution::run::{received, SlotWord},
    coral_plan_devices::copy::meets::plan::lemma_plan_copy_meets,
    coral_plan_devices::copy::{copy_form, ports_inside},
    coral_plan_ir::data::{ContractData, FrameData},
    coral_plan_devices::host_reads::host_read_unit,
    coral_plan_analysis::ranges::params_in,
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    copies_exact, entry, event_chain_ok, event_ok, exit, ints_hold, item_count, item_faulted,
    item_inputs, item_ok, meets, mirrors_agree, numbers_stay, output_nonfinite, views_footprint,
    views_write_bytes, KernelContract, UnitEvent,
};
#[cfg(verus_keep_ghost)]
use planned::given::slots_filled;
#[cfg(verus_keep_ghost)]
use {
    crate::session::{
        restore_uploads::restore_uploads_send_offloaded_bytes, upload_fit::is_restore_upload,
    },
    coral_spec::execution::run::unfinished_run::unfinished_physical,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Sem;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use {coral_spec::execution::kernel_contract::EventExecution, coral_spec::execution::run::apply};
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::host::host_works_did,
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::run::unfinished_run::{
        host_built_ok_through, invocations_replay_through,
    },
    coral_spec::execution::run::written::{plans_run, written},
    coral_spec::execution::run::*,
};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::written::unstored::{lemma_kept_agree, source_kept, unstored_until};
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// **A host unit's facts, moved from the trace op to the record's event**: the op read `from` at
/// `src`, left `after` at the slot range `slot`, stored only in `slot` and changed nothing else. If
/// the record's first memory `rm0` agrees with the op's on `src` and on the slot bytes the op did
/// not store (none, when a finished unit counts as storing its whole slot), then the record's event
/// (from `rm0`, the op's stores applied) read `from` at `src`, left `after` at `slot`, and changed
/// nothing outside the op's stores.
pub proof fn lemma_unit_record(
    rm0: Mem,
    oe: EventExecution,
    src: DevRange,
    slot: DevRange,
    from: Seq<u8>,
    after: Seq<u8>,
)
    requires
        agree_on(rm0, oe.m0, src.addrs()),
        agree_on(rm0, oe.m0, slot.addrs().difference(oe.stores)),
        holds_at(oe.m0, src@, from),
        holds_at(oe.m1, slot@, after),
        oe.stores.subset_of(slot.addrs()),
        same_outside(oe.m0, oe.m1, oe.stores),
    ensures
        holds_at(rm0, src@, from),
        holds_at(apply(rm0, oe), slot@, after),
        same_outside(rm0, apply(rm0, oe), oe.stores),
{
    reveal(holds_at);
    assert(src.device() == src@.device() && src.base() == src@.base());
    assert(slot.device() == slot@.device() && slot.base() == slot@.base());
    let rm1 = apply(rm0, oe);
    assert forall|i: int| 0 <= i < from.len() implies #[trigger] rm0.bytes.contains_key(
        Addr { device: src.device(), offset: src.base() + i },
    ) && rm0.bytes[Addr { device: src.device(), offset: src.base() + i }] == from[i] by {
        let a = Addr { device: src.device(), offset: src.base() + i };
        assert(oe.m0.bytes[a] == from[i]);
        assert(src.addrs().contains(a));
    }
    assert forall|i: int| 0 <= i < after.len() implies #[trigger] rm1.bytes.contains_key(
        Addr { device: slot.device(), offset: slot.base() + i },
    ) && rm1.bytes[Addr { device: slot.device(), offset: slot.base() + i }] == after[i] by {
        let a = Addr { device: slot.device(), offset: slot.base() + i };
        assert(oe.m1.bytes[a] == after[i]);
        if !oe.stores.contains(a) {
            assert(slot.addrs().difference(oe.stores).contains(a));
            assert(oe.stores.complement().contains(a));
            assert(oe.m0.bytes.contains_key(a) <==> oe.m1.bytes.contains_key(a));
        }
    }
    assert forall|x: Addr| #[trigger] oe.stores.complement().contains(x) implies (
    rm0.bytes.contains_key(x) <==> rm1.bytes.contains_key(x)) && (rm0.bytes.contains_key(x)
        ==> rm0.bytes[x] == rm1.bytes[x]) by {}
    assert forall|x: Addr| #[trigger] oe.stores.contains(x) implies rm1.bytes.contains_key(x) by {
        assert(oe.m1.bytes.contains_key(x));
    }
}

/// Unit `x` of kernel `kern` ran as the host work `w`: it read a range of host memory whose view is
/// the source of `w`, bound there under `args`, and it left what `slot` has. A user of this fact
/// must know separately that `w` is a unit's work.
#[verifier::opaque]
// verus-lint: allow(no-new-open-spec): one host unit's run, which the session gives and `lemma_units_meet` reads
pub open spec fn ran_from_source<B: Backend, K: HostKernel<B>>(
    kern: K,
    x: K::Unit,
    args: Args,
    w: HostWorkEntry,
    slot: SlotView,
) -> bool {
    exists|src: DevRange|
        src@ == w->Unit_src && #[trigger] kern.binds(x, args, src, slot.range) && kern.runs(
            x,
            w->Unit_from,
            src,
            slot,
        )
}

/// The range that such a unit read.
pub proof fn lemma_source_of<B: Backend, K: HostKernel<B>>(
    kern: K,
    x: K::Unit,
    args: Args,
    w: HostWorkEntry,
    slot: SlotView,
) -> (src: DevRange)
    requires
        ran_from_source(kern, x, args, w, slot),
    ensures
        src@ == w->Unit_src,
        kern.binds(x, args, src, slot.range) && kern.runs(x, w->Unit_from, src, slot),
{
    reveal(ran_from_source);
    choose|src: DevRange|
        src@ == w->Unit_src && #[trigger] kern.binds(x, args, src, slot.range) && kern.runs(
            x,
            w->Unit_from,
            src,
            slot,
        )
}

/// `ran_from_source`, given the range.
pub proof fn lemma_ran_from<B: Backend, K: HostKernel<B>>(
    kern: K,
    x: K::Unit,
    args: Args,
    w: HostWorkEntry,
    slot: SlotView,
    src: DevRange,
)
    requires
        src@ == w->Unit_src,
        kern.binds(x, args, src, slot.range) && kern.runs(x, w->Unit_from, src, slot),
    ensures
        ran_from_source(kern, x, args, w, slot),
{
    reveal(ran_from_source);
}

/// **One finished host unit meets its contract, and numbers stay numbers in it.** Unit `x` of
/// kernel `k` ran as host entry `w`: it read `from` at `src` and left `after` in its slot range
/// `dst`, and `slot` is the slot after the run. The trace op `oe` is that work, finished
/// (`host_work_did` of a finished unit with honest sources). The record's event is `oe` from the
/// record's own first memory `rm0` (`event_from` of `written`), which agrees with `oe`'s on the
/// source. The session keeps the run facts of `x` (`runs`, and `binds` under the record's
/// arguments) and gives the body values, and verified startup checked the meaning (`means`). From
/// these the kernel's own proof gives `meets`.
pub proof fn lemma_unit_meets<B: Backend, K: HostKernel<B>>(
    k: K,
    x: K::Unit,
    sem: Sem,
    rec: UnitEvent,
    oe: EventExecution,
    w: HostWorkEntry,
    slot: SlotView,
)
    requires
        w matches HostWorkEntry::Unit { src, from, dst, after } && dst == slot.range@ && after
            == slot.bytes,
        rec.events.len() == 1,
        rec.events[0] == (EventExecution {
            m0: rec.events[0].m0,
            m1: apply(rec.events[0].m0, oe),
            loads: oe.loads,
            stores: oe.stores,
        }),
        oe.loads.subset_of(w->Unit_src.addrs()),
        oe.stores == slot.range.addrs(),
        same_outside(oe.m0, oe.m1, oe.stores),
        holds_at(oe.m1, slot.range@, slot.bytes),
        holds_at(oe.m0, w->Unit_src, w->Unit_from),
        agree_on(rec.events[0].m0, oe.m0, w->Unit_src.addrs()),
        ran_from_source(k, x, rec.args, w, slot),
        rec.body_values == k.body(x, sem, rec.events[0].m0, rec.args),
        k.means(x, sem),
    ensures
        meets(k.contract(x), sem, rec),
        numbers_stay(sem, k.contract(x), rec),
{
    let from = w->Unit_from;
    let src = lemma_source_of(k, x, rec.args, w, slot);
    let rm0 = rec.events[0].m0;
    assert(slot.range.addrs().difference(oe.stores) =~= ISet::<Addr>::empty());
    lemma_unit_record(rm0, oe, src, slot.range, from, slot.bytes);
    assert(rec.events[0].loads.subset_of(src.addrs()));
    assert(rec.events[0].stores.subset_of(slot.range.addrs()));
    k.lemma_meets(x, from, src, slot, sem, rec);
    let c = k.contract(x);
    assert forall|i: int|
        c.body.len() > 0 && 0 <= i < item_count(entry(rec), rec.args, c) && item_inputs(
            sem.codecs,
            entry(rec),
            rec.args,
            c,
            i,
        ) is Some implies !#[trigger] output_nonfinite(sem.codecs, c, rec, i) by {
        k.lemma_numbers(x, from, src, slot, sem, rec, i);
    }
    reveal(numbers_stay);
}

/// **A staged upload ran as a copy** (`copy_run`): the record's event is the op `oe` from the
/// record's first memory `rm0`; the op loaded nothing and stored exactly the staged bytes `b`
/// (`staged_ok`), which lie in the contract's write bytes; `rm0` holds, at each byte the reads
/// cover, the staged byte at its moved address (the slot's fill left it there, earlier in the same
/// record); and the integer facts after the copy hold when those before it do (the record check).
pub proof fn lemma_upload_run(
    k: KernelContract,
    mv: CopyMove,
    rec: UnitEvent,
    oe: EventExecution,
    b: Mem,
)
    requires
        rec.events.len() == 1,
        rec.events[0] == (EventExecution {
            m0: rec.events[0].m0,
            m1: apply(rec.events[0].m0, oe),
            loads: oe.loads,
            stores: oe.stores,
        }),
        oe.loads == ISet::<Addr>::empty(),
        oe.stores == b.bytes.dom(),
        forall|x: Addr| #[trigger]
            b.bytes.contains_key(x) ==> oe.m1.bytes.contains_key(x) && oe.m1.bytes[x] == b.bytes[x],
        oe.stores.subset_of(views_write_bytes(rec.events[0].m0, rec.args, k.events[0].writes)),
        rec.args.base.contains_key(mv.source) && rec.args.base.contains_key(mv.destination),
        eval_linear(rec.args, Seq::empty(), mv.shift) is Some,
        forall|y: Addr| #[trigger]
            views_footprint(rec.events[0].m0, rec.args, k.events[0].reads).contains(y)
                ==> rec.events[0].m0.bytes.contains_key(y) && b.bytes.contains_key(
                moved_addr(rec.args, mv, y),
            ) && rec.events[0].m0.bytes[y] == b.bytes[moved_addr(rec.args, mv, y)],
        ints_hold(k.events[0].int_pre, rec.events[0].m0, rec.args) ==> ints_hold(
            k.events[0].int_post,
            rec.events[0].m1,
            rec.args,
        ),
    ensures
        copy_run(k, mv, rec),
{
    reveal(copy_run);
    let (rm0, rm1, args) = (rec.events[0].m0, rec.events[0].m1, rec.args);
    assert forall|y: Addr|
        views_footprint(rm0, args, k.events[0].reads).contains(y) implies same_byte(
        rm1,
        #[trigger] moved_addr(args, mv, y),
        rm0,
        y,
    ) by {
        let z = moved_addr(args, mv, y);
        assert(oe.stores.contains(z));
        assert(rm1.bytes.contains_key(z) && rm1.bytes[z] == oe.m1.bytes[z]);
    }
    assert forall|x: Addr| #[trigger] oe.stores.complement().contains(x) implies (
    rm0.bytes.contains_key(x) <==> rm1.bytes.contains_key(x)) && (rm0.bytes.contains_key(x)
        ==> rm0.bytes[x] == rm1.bytes[x]) by {}
    assert forall|x: Addr| #[trigger] oe.stores.contains(x) implies rm1.bytes.contains_key(x) by {}
    assert(same_outside(rm0, rm1, rec.events[0].stores));
}

// ---------------------------------------------------------------- Child 3: the staged uploads
/// The copy form that the plan has for unit `u` of record `k2`: plan data `kd` whose meaning is the
/// unit's contract, in copy form with move `mv`, with its ports inside the read block of frame `f`,
/// and the record's arguments in `f`'s parameter ranges. Given by the plan verifier (`verified(d)`:
/// `copies_ok` and `ports_inside` of each plan) and the record's arguments.
pub closed spec fn copy_planned(
    d: Deployment,
    r: Run,
    k2: int,
    u: int,
    kd: ContractData,
    f: FrameData,
    mv: CopyMove,
) -> bool {
    &&& contract_of(d, r.invocations[k2].plan, u) == kd.den()
    &&& copy_form(kd) && form_names(kd, mv) && ports_inside(f, kd) && kd.outputs@.len() <= u64::MAX
    &&& params_in(r.invocations[k2].units[u].args, f.params@)
}

/// The staged op of unit `u` of record `k2`: op `i` belongs to the unit's one event, finished, and
/// stored exactly the staged bytes `b`, which it left (`staged_ok`). Given by `uploads_staged`, the
/// device half's `staged_ok`, and `ops_name_events`.
pub closed spec fn upload_ran(r: Run, k2: int, u: int, i: int, b: Mem) -> bool {
    &&& 0 <= i < r.trace.ops.len() && r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u
        && r.trace.ops[i].local == 0
    &&& finished(r.trace.ops[i]) && r.trace.ops[i].staged == Some(b) && staged_ok(r.trace.ops[i])
    &&& r.invocations[k2].units[u].events.len() == 1
}

/// A slot that holds the upload's bytes at its start (`slot_holds`) holds them as a range
/// (`holds_at`).
// verus-lint: allow(bytes): the bytes staged in the slot
proof fn lemma_slot_range(r: Run, k2: int, u: int, nm: (Addr, Addr, Seq<u8>), slot: DevRange)
    requires
        slot_holds(r, k2, u, nm),
        nm.0 == slot.addr() && nm.2.len() == slot.len(),
    ensures
        holds_at(r.invocations[k2].units[u].events[0].m0, slot@, nm.2),
{
    reveal(holds_at);
    let m0 = r.invocations[k2].units[u].events[0].m0;
    let at = |i: int| Addr { device: slot.device(), offset: slot.base() + i };
    assert forall|i: int| 0 <= i < nm.2.len() implies #[trigger] m0.bytes.contains_key(
        Addr { device: slot.device(), offset: slot.base() + i },
    ) by {
        assert(addr_plus(nm.0, i) == at(i));
        assert(m0.bytes.contains_key(addr_plus(nm.0, i)));
    }
    assert forall|i: int| 0 <= i < nm.2.len() implies #[trigger] m0.bytes[Addr {
        device: slot.device(),
        offset: slot.base() + i,
    }] == nm.2[i] by {
        assert(addr_plus(nm.0, i) == at(i));
        assert(m0.bytes.contains_key(addr_plus(nm.0, i)));
    }
}

/// An upload's integer facts, from the event's first memory `m0`: if the facts before the copy hold
/// there, every memory that has the staged bytes `b` and is `m0` elsewhere meets the facts after
/// it. Given by `entries_checked`, at the record's memory (`lemma_checked_after`).
#[verifier::opaque]
pub closed spec fn upload_ends(k: KernelContract, args: Args, m0: Mem, b: Mem) -> bool {
    ints_hold(k.events[0].int_pre, m0, args) ==> forall|m1: Mem|
        same_outside(m0, m1, b.bytes.dom()) && (forall|x: Addr| #[trigger]
            b.bytes.contains_key(x) ==> m1.bytes[x] == b.bytes[x]) ==> #[trigger] ints_hold(
            k.events[0].int_post,
            m1,
            args,
        )
}

/// What the record gives the upload at its event's first memory `m0`: the staged bytes lie in its
/// write views (`uploads_staged` with `copies_fixed`), the copy's two buffers have bases and its
/// shift a value, and its integer facts hold after it (`upload_ends`).
pub closed spec fn upload_fits(
    r: Run,
    k2: int,
    u: int,
    k: KernelContract,
    mv: CopyMove,
    b: Mem,
) -> bool {
    let rec = r.invocations[k2].units[u];
    let (m0, args) = (rec.events[0].m0, rec.args);
    &&& b.bytes.dom().subset_of(views_write_bytes(m0, args, k.events[0].writes))
    &&& args.base.contains_key(mv.source) && args.base.contains_key(mv.destination) && eval_linear(
        args,
        Seq::empty(),
        mv.shift,
    ) is Some
    &&& upload_ends(k, args, m0, b)
}

/// The upload's call at its record's first memory names `nm.0` (source), `nm.1` (destination) and
/// the length of `nm.2`. Given by the upload case of `built`, `copy_right(launches, dev, args,
/// slot, dst)`: at every memory the launches pack the one pair of `copy_sent`. At the record's
/// first memory these words are the slot's address, the address of `dst` and the slot's length. The
/// upload-source check makes the source the slot of the fill.
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
pub closed spec fn upload_words(
    r: Run,
    k2: int,
    u: int,
    k: KernelContract,
    nm: (Addr, Addr, Seq<u8>),
) -> bool {
    let rec = r.invocations[k2].units[u];
    let w = received(k.events[0].launches[0], rec.args, rec.events[0].m0);
    &&& w[0] == SlotWord::Ptr(Some(nm.0)) && w[1] == SlotWord::Ptr(Some(nm.1))
    &&& w[2] == SlotWord::Scalar(Some(nm.2.len() as int), 8)
}

/// **The slot holds the fill's bytes at the upload's start, in the record's memory**: `m0` holds
/// `nm.2` from `nm.0`. Given by two facts: the same record filled the slot earlier in plan order
/// (its record event leaves `after` there, `lemma_unit_record`), and nothing between the two in
/// plan order writes the slot (the plan's `host_buffer_one_writer`).
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
pub closed spec fn slot_holds(r: Run, k2: int, u: int, nm: (Addr, Addr, Seq<u8>)) -> bool {
    let m0 = r.invocations[k2].units[u].events[0].m0;
    forall|i: int|
        0 <= i < nm.2.len() ==> #[trigger] m0.bytes.contains_key(addr_plus(nm.0, i))
            && m0.bytes[addr_plus(nm.0, i)] == nm.2[i]
}

/// The slot's range from `nm.0`, `nm.2.len()` bytes.
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
// verus-lint: allow(no-new-open-spec): a byte range named so the facts below can say it; callers compare it with a slot's addresses
pub open spec fn slot_range(nm: (Addr, Addr, Seq<u8>)) -> ISet<Addr> {
    byte_range(nm.0, nm.2.len())
}

/// **The fill**: unit `uf` of record `k2`, with one event, leaves `nm.2` from `nm.0` at its end
/// (the last memory of its record event). Given by the host case for the fill (`lemma_unit_record`:
/// the record event leaves `after` at the slot range).
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
pub closed spec fn fill_left(r: Run, k2: int, uf: int, nm: (Addr, Addr, Seq<u8>)) -> bool {
    let m1 = r.invocations[k2].units[uf].events[0].m1;
    &&& r.invocations[k2].units[uf].events.len() == 1
    &&& forall|i: int|
        0 <= i < nm.2.len() ==> #[trigger] m1.bytes.contains_key(addr_plus(nm.0, i))
            && m1.bytes[addr_plus(nm.0, i)] == nm.2[i]
}

/// **Nothing between writes the slot**: each unit of record `k2` strictly between `uf` and `u`
/// leaves the bytes of `s` as they were. Given by the plan's `host_buffer_one_writer` (the slot's
/// one writer in the plan is the fill), since each record event stores only inside its write views
/// at the record's arguments.
pub closed spec fn units_keep(r: Run, k2: int, uf: int, u: int, s: ISet<Addr>) -> bool {
    forall|v: int|
        uf < v < u ==> #[trigger] agree_on(
            entry(r.invocations[k2].units[v]),
            exit(r.invocations[k2].units[v]),
            s,
        )
}

/// The facts about the plans and the run that the one-writer argument reads (`slot_order`'s
/// `lemma_writes_at_record`, `lemma_one_writer`).
pub closed spec fn writers_ctx(d: Deployment, r: Run) -> bool {
    &&& submission_prefix_rules(d, r) && invocations_args_ok(d, r) && device_trace_ops_wf(
        d,
        r.trace,
    )
    &&& host_writes_fixed(d) && host_bytes_in_buffers(d) && host_buffer_one_writer(d)
}

/// The ops of records at most `k` stayed in their events and met their integer preconditions. This
/// is the physical half for records up to `k`.
#[verifier::opaque]
pub closed spec fn ops_ok_through(d: Deployment, r: Run, k: nat) -> bool {
    forall|c: int|
        0 <= c < r.trace.ops.len() && (#[trigger] r.trace.ops[c]).step <= k ==> op_event_ok(d, r, c)
            && pre_at(d, r, c)
}

/// The fill's op: op `a` is event 0 of unit `uf` of record `k2`, and stored exactly `s` (a finished
/// host unit counts as storing its whole slot, `host_work_did`).
pub closed spec fn fill_op(r: Run, k2: int, uf: int, a: int, s: ISet<Addr>) -> bool {
    &&& 0 <= a < r.trace.ops.len() && r.trace.ops[a].step == k2 && r.trace.ops[a].unit == uf
        && r.trace.ops[a].local == 0
    &&& r.trace.ops[a].event.stores == s
}

/// **An op of the record other than the fill stores no byte of the fill's slot**: otherwise both
/// would write one host byte, and so they would be one occurrence.
proof fn lemma_op_misses(d: Deployment, r: Run, k: nat, a: int, c: int, x: Addr)
    requires
        writers_ctx(d, r),
        ops_ok_through(d, r, k),
        0 <= a < r.trace.ops.len() && 0 <= c < r.trace.ops.len(),
        r.trace.ops[a].step == r.trace.ops[c].step && r.trace.ops[a].step <= k,
        op_ref(r.trace.ops[a]) != op_ref(r.trace.ops[c]),
        r.trace.ops[a].event.stores.contains(x),
        is_host(d.devices, x.device),
    ensures
        !r.trace.ops[c].event.stores.contains(x),
{
    reveal(ops_ok_through);
    assert(op_event_ok(d, r, a) && pre_at(d, r, a));
    assert(op_event_ok(d, r, c) && pre_at(d, r, c));
    assert(contract_writes(d, r, a).contains(x));
    lemma_writes_at_record(d, r, a, x);
    if r.trace.ops[c].event.stores.contains(x) {
        assert(contract_writes(d, r, c).contains(x));
        lemma_writes_at_record(d, r, c, x);
        lemma_one_writer(d, r, a, c, x);
    }
}

/// **One event of a unit between the fill and the upload keeps the slot**: its op, if it has one,
/// stores no slot byte; if it has none, the event leaves memory as it was.
proof fn lemma_event_keeps(
    d: Deployment,
    r: Run,
    hr: HostRun,
    at: (int, int, int),
    fa: (int, int),
    s: ISet<Addr>,
)
    requires
        writers_ctx(d, r),
        ops_ok_through(d, r, hr.last_record),
        invocations_replay_through(d, r, hr.last_record),
        plans_run(d, hr.records),
        r.invocations == written(d, hr.records, r.trace, hr.bodies),
        0 <= at.0 <= hr.last_record && at.0 < r.invocations.len() && 0 <= at.1
            < r.invocations[at.0].units.len(),
        0 <= at.2 < r.invocations[at.0].units[at.1].events.len(),
        fill_op(r, at.0, fa.0, fa.1, s),
        fa.0 != at.1,
        forall|x: Addr| #[trigger] s.contains(x) ==> is_host(d.devices, x.device),
    ensures
        agree_on(
            r.invocations[at.0].units[at.1].events[at.2].m0,
            r.invocations[at.0].units[at.1].events[at.2].m1,
            s,
        ),
{
    let e = EventRef { step: at.0 as nat, unit: at.1 as nat, local: at.2 as nat };
    let ev = r.invocations[at.0].units[at.1].events[at.2];
    if exists|c: int| 0 <= c < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[c]) == e {
        let c = choose|c: int| 0 <= c < r.trace.ops.len() && op_ref(#[trigger] r.trace.ops[c]) == e;
        assert(r.trace.ops[c].step == at.0 && r.trace.ops[c].unit == at.1 && r.trace.ops[c].local
            == at.2);
        lemma_replayed(d, r, hr.last_record, c);
        assert forall|x: Addr| #[trigger]
            s.contains(x) implies !r.trace.ops[c].event.stores.contains(x) by {
            lemma_op_misses(d, r, hr.last_record, fa.1, c, x);
        }
        assert forall|x: Addr| #[trigger] s.contains(x) implies (ev.m0.bytes.contains_key(x)
            <==> ev.m1.bytes.contains_key(x)) && (ev.m0.bytes.contains_key(x) ==> ev.m0.bytes[x]
            == ev.m1.bytes[x]) by {
            assert(!r.trace.ops[c].event.stores.contains(x));
        }
    } else {
        lemma_written_shape(d, hr.records, r.trace, hr.bodies);
        lemma_written_no_op(d, hr.records, r.trace, hr.bodies, e);
    }
}

/// From a unit's start to the end of its event `j`, the record's memory keeps the slot.
proof fn lemma_unit_keeps_to(
    d: Deployment,
    r: Run,
    hr: HostRun,
    at: (int, int, int),
    fa: (int, int),
    s: ISet<Addr>,
)
    requires
        writers_ctx(d, r),
        ops_ok_through(d, r, hr.last_record),
        invocations_replay_through(d, r, hr.last_record),
        plans_run(d, hr.records),
        r.invocations == written(d, hr.records, r.trace, hr.bodies),
        0 <= at.0 <= hr.last_record && at.0 < r.invocations.len() && 0 <= at.1
            < r.invocations[at.0].units.len(),
        invocation_shape_ok(d, r.invocations[at.0]),
        0 <= at.2 < r.invocations[at.0].units[at.1].events.len(),
        fill_op(r, at.0, fa.0, fa.1, s),
        fa.0 != at.1,
        forall|x: Addr| #[trigger] s.contains(x) ==> is_host(d.devices, x.device),
    ensures
        agree_on(
            entry(r.invocations[at.0].units[at.1]),
            r.invocations[at.0].units[at.1].events[at.2].m1,
            s,
        ),
    decreases at.2,
{
    let un = r.invocations[at.0].units[at.1];
    lemma_event_keeps(d, r, hr, at, fa, s);
    if at.2 > 0 {
        let b = (at.0, at.1, at.2 - 1);
        lemma_unit_keeps_to(d, r, hr, b, fa, s);
        assert(event_chain_ok(un));
        assert(un.events[at.2 - 1].m1 == un.events[at.2 - 1 + 1].m0);
        assert forall|x: Addr| #[trigger] s.contains(x) implies (entry(un).bytes.contains_key(x)
            <==> un.events[at.2].m1.bytes.contains_key(x)) && (entry(un).bytes.contains_key(x)
            ==> entry(un).bytes[x] == un.events[at.2].m1.bytes[x]) by {
            assert(agree_on(entry(un), un.events[at.2 - 1].m1, s));
            assert(agree_on(un.events[at.2].m0, un.events[at.2].m1, s));
        }
    }
}

/// **No unit between the fill and the upload writes the slot** (`units_keep`).
proof fn lemma_units_keep(
    d: Deployment,
    r: Run,
    hr: HostRun,
    ku: (int, int),
    fa: (int, int),
    s: ISet<Addr>,
)
    requires
        writers_ctx(d, r),
        ops_ok_through(d, r, hr.last_record),
        invocations_replay_through(d, r, hr.last_record),
        plans_run(d, hr.records),
        r.invocations == written(d, hr.records, r.trace, hr.bodies),
        0 <= ku.0 <= hr.last_record && ku.0 < r.invocations.len() && ku.1
            <= r.invocations[ku.0].units.len(),
        invocation_shape_ok(d, r.invocations[ku.0]),
        fill_op(r, ku.0, fa.0, fa.1, s),
        forall|x: Addr| #[trigger] s.contains(x) ==> is_host(d.devices, x.device),
    ensures
        units_keep(r, ku.0, fa.0, ku.1, s),
{
    let st = r.invocations[ku.0];
    assert forall|v: int| fa.0 < v < ku.1 implies #[trigger] agree_on(
        entry(st.units[v]),
        exit(st.units[v]),
        s,
    ) by {
        assert(event_chain_ok(st.units[v]));
        let last = st.units[v].events.len() - 1;
        lemma_unit_keeps_to(d, r, hr, (ku.0, v, last), fa, s);
    }
}

/// **The fill leaves its bytes in the record's memory** (`fill_left`, `fill_op`): the fill is a
/// finished host unit (`unit_said`), so its op counts as storing its whole slot and left `after`
/// there, and its record event replays the op.
proof fn lemma_fill_left<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
    fill: ((int, int, int), ((DeviceId, int), K::Unit, SlotView)),
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        unit_said(kern, sem, d, r, hr.ran, fill.0, fill.1),
        fill.1.2.range.addr() == nm.0 && fill.1.2.bytes == nm.2,
        fill.0.0 <= hr.last_record && fill.0.0 < r.invocations.len() && 0 <= fill.0.1
            < r.invocations[fill.0.0].units.len(),
        host_works_did(d, r, hr.ran),
        submission_prefix_rules(d, r) && host_entries_own(d, r),
        invocations_replay_through(d, r, hr.last_record),
    ensures
        fill_left(r, fill.0.0, fill.0.1, nm),
        fill_op(r, fill.0.0, fill.0.1, fill.0.2, fill.1.2.range.addrs()),
        fill.1.2.bytes.len() == fill.1.2.range.len(),
{
    let i = fill.0.2;
    let slot = fill.1.2;
    let w = hr.ran[fill.1.0];
    let o = r.trace.ops[i];
    let e = r.invocations[fill.0.0].units[fill.0.1].events[0];
    reveal(host_works_did);
    reveal(host_work_did);
    assert(host_work_did(w, o, true));
    assert(o.event.stores == slot.range.addrs() && holds_at(o.event.m1, slot.range@, slot.bytes));
    assert(o.step <= hr.last_record && o.step < r.invocations.len() && o.unit
        < r.invocations[o.step as int].units.len());
    assert(o.local < r.invocations[o.step as int].units[o.unit as int].events.len());
    lemma_replayed(d, r, hr.last_record, i);
    assert(e == r.invocations[o.step as int].units[o.unit as int].events[o.local as int]);
    reveal(holds_at);
    assert(slot.range.device() == slot.range@.device() && slot.range.base() == slot.range@.base());
    assert forall|j: int| 0 <= j < nm.2.len() implies #[trigger] e.m1.bytes.contains_key(
        addr_plus(nm.0, j),
    ) && e.m1.bytes[addr_plus(nm.0, j)] == nm.2[j] by {
        assert(addr_plus(nm.0, j) == Addr {
            device: fill.1.2.range.device(),
            offset: fill.1.2.range.base() + j,
        });
        assert(r.trace.ops[fill.0.2].event.m1.bytes[Addr {
            device: fill.1.2.range.device(),
            offset: fill.1.2.range.base() + j,
        }] == fill.1.2.bytes[j]);
        assert(fill.1.2.range.addrs().contains(
            Addr { device: fill.1.2.range.device(), offset: fill.1.2.range.base() + j },
        ));
    }
}

/// From the fill's end to the start of unit `v`, the record's memory keeps `s`.
proof fn lemma_kept_to(d: Deployment, r: Run, k2: int, uf: int, v: int, s: ISet<Addr>)
    requires
        0 <= k2 < r.invocations.len(),
        invocation_shape_ok(d, r.invocations[k2]),
        0 <= uf < v < r.invocations[k2].units.len(),
        units_keep(r, k2, uf, v, s),
    ensures
        agree_on(exit(r.invocations[k2].units[uf]), entry(r.invocations[k2].units[v]), s),
    decreases v - uf,
{
    let st = r.invocations[k2];
    if v == uf + 1 {
        assert(exit(st.units[uf]) == entry(st.units[uf + 1]));
    } else {
        assert(units_keep(r, k2, uf, v - 1, s));
        lemma_kept_to(d, r, k2, uf, v - 1, s);
        assert(agree_on(entry(st.units[v - 1]), exit(st.units[v - 1]), s));
        assert(exit(st.units[v - 1]) == entry(st.units[v - 1 + 1]));
        assert forall|x: Addr| #[trigger] s.contains(x) implies (exit(
            st.units[uf],
        ).bytes.contains_key(x) <==> entry(st.units[v]).bytes.contains_key(x)) && (exit(
            st.units[uf],
        ).bytes.contains_key(x) ==> exit(st.units[uf]).bytes[x] == entry(st.units[v]).bytes[x]) by {
            assert(agree_on(exit(st.units[uf]), entry(st.units[v - 1]), s));
        }
    }
}

/// **`slot_holds` from the fill and the units between.**
proof fn lemma_slot_holds(
    d: Deployment,
    r: Run,
    k2: int,
    uf: int,
    u: int,
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        0 <= k2 < r.invocations.len(),
        invocation_shape_ok(d, r.invocations[k2]),
        0 <= uf < u < r.invocations[k2].units.len(),
        fill_left(r, k2, uf, nm),
        units_keep(r, k2, uf, u, slot_range(nm)),
    ensures
        slot_holds(r, k2, u, nm),
{
    let st = r.invocations[k2];
    lemma_kept_to(d, r, k2, uf, u, slot_range(nm));
    assert(exit(st.units[uf]) == st.units[uf].events[0].m1);
    assert forall|i: int|
        0 <= i < nm.2.len() implies #[trigger] st.units[u].events[0].m0.bytes.contains_key(
        addr_plus(nm.0, i),
    ) && st.units[u].events[0].m0.bytes[addr_plus(nm.0, i)] == nm.2[i] by {
        assert(slot_range(nm).contains(addr_plus(nm.0, i)));
        assert(st.units[uf].events[0].m1.bytes.contains_key(addr_plus(nm.0, i)));
    }
}

/// **`slot_holds`, given the fill.** Unit `fill.0` of the upload's record, before the upload, ran
/// as a host entry (`unit_said`, with op `fill.1` and entry `fill.2`). Its slot starts at `nm.0`
/// and was left holding `nm.2`. The ops of records up to `k` stayed in their events, the plan's
/// host buffers have one writer, and the slot is on a host.
pub proof fn lemma_slot_holds_given<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
    ku: (int, int, (int, int, ((DeviceId, int), K::Unit, SlotView))),
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        0 <= ku.0 <= hr.last_record && ku.0 < r.invocations.len() && 0 <= ku.2.0 < ku.1
            < r.invocations[ku.0].units.len(),
        unit_said(kern, sem, d, r, hr.ran, (ku.0, ku.2.0, ku.2.1), ku.2.2),
        ku.2.2.2.range.addr() == nm.0 && ku.2.2.2.bytes == nm.2,
        invocation_shape_ok(d, r.invocations[ku.0]),
        host_works_did(d, r, hr.ran),
        submission_prefix_rules(d, r) && host_entries_own(d, r),
        invocations_replay_through(d, r, hr.last_record),
        plans_run(d, hr.records),
        r.invocations == written(d, hr.records, r.trace, hr.bodies),
        writers_ctx(d, r),
        ops_ok_through(d, r, hr.last_record),
        nm.2.len() > 0 ==> is_host(d.devices, nm.0.device),
    ensures
        slot_holds(r, ku.0, ku.1, nm),
{
    let k2 = ku.0;
    let u = ku.1;
    let uf = ku.2.0;
    let a = ku.2.1;
    let entry = ku.2.2;
    let slot = entry.2;
    lemma_fill_left(kern, sem, d, r, hr, ((k2, uf, a), entry), nm);
    assert(slot.range.addrs() =~= slot_range(nm));
    assert forall|x: Addr| #[trigger] slot_range(nm).contains(x) implies is_host(
        d.devices,
        x.device,
    ) by {}
    lemma_units_keep(d, r, hr, (k2, u), (uf, a), slot_range(nm));
    lemma_slot_holds(d, r, k2, uf, u, nm);
}

/// Upload `ku_nm.0` (record, unit) names the triple `ku_nm.1`, and `fill` is its fill: unit
/// `fill.0` of the same record, before the upload, ran as a host entry (op `fill.1`, entry
/// `fill.2`) whose slot starts at the triple's source address and was left holding its bytes.
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
pub closed spec fn upload_fill_said<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    ku_nm: ((int, int), (Addr, Addr, Seq<u8>)),
    fill: (int, int, ((DeviceId, int), K::Unit, SlotView)),
) -> bool {
    &&& 0 <= fill.0 < ku_nm.0.1
    &&& unit_said(kern, sem, d, r, ran, (ku_nm.0.0, fill.0, fill.1), fill.2)
    &&& fill.2.2.range.addr() == ku_nm.1.0 && fill.2.2.bytes == ku_nm.1.2
}

/// Upload `ku_nm.0` has a fill for the triple `ku_nm.1` that it names, and a slot that holds a byte
/// is on a host.
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
#[verifier::opaque]
spec fn has_fill<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    ku_nm: ((int, int), (Addr, Addr, Seq<u8>)),
) -> bool {
    &&& ku_nm.1.2.len() > 0 ==> is_host(d.devices, ku_nm.1.0.device)
    &&& exists|fill: (int, int, ((DeviceId, int), K::Unit, SlotView))| #[trigger]
        upload_fill_said(kern, sem, d, r, ran, ku_nm, fill)
}

/// **Each upload has its fill**, and a slot that holds a byte is on a host. The upload case
/// of `entry_says` names the fill: a host unit of the same record whose slot is the upload's source
/// and whose `left` bytes the upload stages. That fill finished before the upload, so
/// `host_units_said` covers it. An upload out of a host cache slot has no fill
/// (`is_restore_upload`).
#[verifier::opaque]
pub closed spec fn uploads_have_fills<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
) -> bool {
    forall|k2: int, u: int, i: int, b: Mem, nm: (Addr, Addr, Seq<u8>)|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && #[trigger] upload_ran(r, k2, u, i, b) && !unit_host_built(
            d,
            r.invocations[k2].plan,
            u,
        ) && !is_restore_upload(d, r, i) && upload_words(
            r,
            k2,
            u,
            contract_of(d, r.invocations[k2].plan, u),
            nm,
        ) && #[trigger] staged_holds(b, nm) ==> has_fill(kern, sem, d, r, ran, ((k2, u), nm))
}

/// The fill of one upload, from `uploads_have_fills`.
proof fn lemma_fill_of<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
    up: (int, int, int, Mem),
    nm: (Addr, Addr, Seq<u8>),
) -> (fill: (int, int, ((DeviceId, int), K::Unit, SlotView)))
    requires
        uploads_have_fills(kern, sem, d, r, hr.ran, hr.last_record),
        0 <= up.0 <= hr.last_record && up.0 < r.invocations.len() && 0 <= up.1
            < r.invocations[up.0].units.len(),
        upload_ran(r, up.0, up.1, up.2, up.3),
        !unit_host_built(d, r.invocations[up.0].plan, up.1) && !is_restore_upload(d, r, up.2),
        upload_words(r, up.0, up.1, contract_of(d, r.invocations[up.0].plan, up.1), nm),
        staged_holds(up.3, nm),
    ensures
        nm.2.len() > 0 ==> is_host(d.devices, nm.0.device),
        upload_fill_said(kern, sem, d, r, hr.ran, ((up.0, up.1), nm), fill),
{
    assert(has_fill(kern, sem, d, r, hr.ran, ((up.0, up.1), nm))) by {
        reveal(uploads_have_fills);
    }
    reveal(has_fill);
    choose|fill: (int, int, ((DeviceId, int), K::Unit, SlotView))| #[trigger]
        upload_fill_said(kern, sem, d, r, hr.ran, ((up.0, up.1), nm), fill)
}

/// **Every upload's slot holds its bytes** (`slots_filled`). For an upload with a fill
/// (`uploads_have_fills`) this is `lemma_slot_holds_given`. For one out of a host cache slot it
/// follows from the copy that filled the slot (`lemma_host_cache_slot_holds`).
pub proof fn lemma_slots_filled<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
)
    requires
        uploads_have_fills(kern, sem, d, r, hr.ran, hr.last_record),
        forall|k2: int|
            0 <= k2 <= hr.last_record && k2 < r.invocations.len() ==> invocation_shape_ok(
                d,
                #[trigger] r.invocations[k2],
            ),
        host_works_did(d, r, hr.ran),
        submission_prefix_rules(d, r) && host_entries_own(d, r),
        invocations_replay_through(d, r, hr.last_record),
        plans_run(d, hr.records),
        r.invocations == written(d, hr.records, r.trace, hr.bodies),
        writers_ctx(d, r),
        ops_ok_through(d, r, hr.last_record),
        unfinished_physical(d, r, hr.last_record) && restore_uploads_send_offloaded_bytes(d, r),
    ensures
        slots_filled(d, r, hr.last_record),
{
    reveal(slots_filled);
    assert forall|k2: int, u: int, i: int, b: Mem, nm: (Addr, Addr, Seq<u8>)|
        0 <= k2 <= hr.last_record && k2 < r.invocations.len() && 0 <= u
            < r.invocations[k2].units.len() && #[trigger] upload_ran(r, k2, u, i, b)
            && !unit_host_built(d, r.invocations[k2].plan, u) && upload_words(
            r,
            k2,
            u,
            contract_of(d, r.invocations[k2].plan, u),
            nm,
        ) && #[trigger] staged_holds(b, nm) implies slot_holds(r, k2, u, nm) by {
        assert(invocation_shape_ok(d, r.invocations[k2]));
        if is_restore_upload(d, r, i) {
            host_cache_slots::lemma_host_cache_slot_holds(d, r, hr, (k2, u, i), b, nm);
        } else {
            let fill = lemma_fill_of(kern, sem, d, r, hr, (k2, u, i, b), nm);
            lemma_slot_holds_given(kern, sem, d, r, hr, (k2, u, fill), nm);
        }
    }
}

/// The staged bytes are `nm.2` from `nm.1`. Given by the upload case of `entry_says` (`staged ==
/// Some(staged_mem(dst, left.get(fill)))`, where the fill's work is `Host { dst: slot, .. }`),
/// which `entries_placed` keeps for every placed entry (`lemma_logged_entry`).
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
pub closed spec fn staged_holds(b: Mem, nm: (Addr, Addr, Seq<u8>)) -> bool {
    forall|i: int|
        0 <= i < nm.2.len() ==> #[trigger] b.bytes.contains_key(addr_plus(nm.1, i))
            && b.bytes[addr_plus(nm.1, i)] == nm.2[i]
}

/// The three facts about the bytes that the upload reads.
// verus-lint: allow(bytes): the slot's and the staged bytes, as the core memory model holds them
pub closed spec fn upload_named(
    r: Run,
    k2: int,
    u: int,
    k: KernelContract,
    b: Mem,
    nm: (Addr, Addr, Seq<u8>),
) -> bool {
    upload_words(r, k2, u, k, nm) && slot_holds(r, k2, u, nm) && staged_holds(b, nm)
}

/// **The bytes that the upload reads**: each byte that the copy reads at the record's first memory
/// holds the staged byte at its moved address. This follows from the copy's two named ranges
/// (`lemma_copy_reads_named`, `lemma_moved_named`) and the three facts of `upload_named`.
proof fn lemma_upload_reads(
    r: Run,
    k2: int,
    u: int,
    kd: ContractData,
    mv: CopyMove,
    b: Mem,
    nm: (Addr, Addr, Seq<u8>),
)
    requires
        copy_form(kd),
        form_names(kd, mv),
        upload_named(r, k2, u, kd.den(), b, nm),
    ensures
        forall|y: Addr| #[trigger]
            views_footprint(
                r.invocations[k2].units[u].events[0].m0,
                r.invocations[k2].units[u].args,
                kd.den().events[0].reads,
            ).contains(y) ==> r.invocations[k2].units[u].events[0].m0.bytes.contains_key(y)
                && b.bytes.contains_key(moved_addr(r.invocations[k2].units[u].args, mv, y))
                && r.invocations[k2].units[u].events[0].m0.bytes[y] == b.bytes[moved_addr(
                r.invocations[k2].units[u].args,
                mv,
                y,
            )],
{
    let rec = r.invocations[k2].units[u];
    let m0 = rec.events[0].m0;
    let args = rec.args;
    let n = nm.2.len() as int;
    lemma_copy_reads_named(kd, args, m0, nm.0, n);
    assert forall|y: Addr| #[trigger]
        views_footprint(m0, args, kd.den().events[0].reads).contains(
            y,
        ) implies m0.bytes.contains_key(y) && b.bytes.contains_key(moved_addr(args, mv, y))
        && m0.bytes[y] == b.bytes[moved_addr(args, mv, y)] by {
        let i = y.offset - nm.0.offset;
        assert(addr_plus(nm.0, i) == y);
        lemma_moved_named(kd, mv, args, m0, nm.0, nm.1, y);
        assert(moved_addr(args, mv, y) == addr_plus(nm.1, i));
        assert(m0.bytes.contains_key(addr_plus(nm.0, i)));
        assert(b.bytes.contains_key(addr_plus(nm.1, i)));
    }
}

/// What the session says of staged unit `u` of record `k2`: its plan's copy form, its staged op,
/// and what the record gives it.
pub closed spec fn upload_said(
    d: Deployment,
    r: Run,
    at: (int, int, int),
    kd: ContractData,
    f: FrameData,
    mv: CopyMove,
    b: Mem,
) -> bool {
    &&& copy_planned(d, r, at.0, at.1, kd, f, mv)
    &&& upload_ran(r, at.0, at.1, at.2, b)
    &&& upload_fits(r, at.0, at.1, kd.den(), mv, b)
    &&& exists|nm: (Addr, Addr, Seq<u8>)| #[trigger] upload_named(r, at.0, at.1, kd.den(), b, nm)
}

/// **The session's staged uploads**: `upload_said` holds of every finished staged unit of a record
/// at most `k` that is not host-built. `host_units_said` covers host-built units, whether their
/// bytes are staged or not.
#[verifier::opaque]
pub closed spec fn staged_units_said(d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, u: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && unit_staged(r, k2, u) && !unit_host_built(d, r.invocations[k2].plan, u)
            && #[trigger] unit_finished(r, k2, u) ==> exists|
            i: int,
            kd: ContractData,
            f: FrameData,
            mv: CopyMove,
            b: Mem,
        | #[trigger]
            upload_said(d, r, (k2, u, i), kd, f, mv, b)
}

/// **One finished staged unit meets its contract**: its op, replayed in the record, is a copy run
/// (`lemma_upload_run`), and the copy's own lemma gives `meets` (`lemma_plan_copy_meets`).
proof fn lemma_staged_unit(
    sem: Sem,
    d: Deployment,
    r: Run,
    k: nat,
    at: (int, int, int),
    up: (ContractData, FrameData, CopyMove, Mem),
)
    requires
        upload_said(d, r, at, up.0, up.1, up.2, up.3),
        at.0 <= k && at.0 < r.invocations.len() && 0 <= at.1 < r.invocations[at.0].units.len(),
        invocations_replay_through(d, r, k),
    ensures
        meets(contract_of(d, r.invocations[at.0].plan, at.1), sem, r.invocations[at.0].units[at.1]),
        numbers_stay(
            sem,
            contract_of(d, r.invocations[at.0].plan, at.1),
            r.invocations[at.0].units[at.1],
        ),
{
    let i = at.2;
    let rec = r.invocations[at.0].units[at.1];
    let o = r.trace.ops[i];
    assert(o.step <= k && o.step < r.invocations.len() && o.unit
        < r.invocations[o.step as int].units.len());
    assert(o.local < r.invocations[o.step as int].units[o.unit as int].events.len());
    lemma_replayed(d, r, k, i);
    assert(rec.events[0]
        == r.invocations[o.step as int].units[o.unit as int].events[o.local as int]);
    let nm = choose|nm: (Addr, Addr, Seq<u8>)| #[trigger]
        upload_named(r, at.0, at.1, up.0.den(), up.3, nm);
    lemma_upload_reads(r, at.0, at.1, up.0, up.2, up.3, nm);
    assert(o.staged == Some(up.3) && staged_ok(o));
    reveal(staged_ok);
    assert(o.event.loads == ISet::<Addr>::empty() && o.event.stores == up.3.bytes.dom());
    let k = up.0.den();
    if ints_hold(k.events[0].int_pre, rec.events[0].m0, rec.args) {
        reveal(upload_ends);
        assert(same_outside(rec.events[0].m0, rec.events[0].m1, up.3.bytes.dom()));
        assert(ints_hold(k.events[0].int_post, rec.events[0].m1, rec.args));
    }
    lemma_upload_run(k, up.2, rec, o.event, up.3);
    lemma_plan_copy_meets(sem, up.0, up.1, up.2, rec);
    reveal(numbers_stay);
}

// ---------------------------------------------------------------- The run: the host-built units
// meet their contracts
/// **Every finished unit of a record at most `k` whose bytes are the engine's meets its contract**,
/// and numbers stay numbers in it. This is one half of `host_built_ok_through`.
#[verifier::opaque]
pub closed spec fn engine_units_meet(sem: Sem, d: Deployment, r: Run, k: nat) -> bool {
    forall|k2: int, u: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && unit_engine_built(d, r, k2, u) && unit_finished(r, k2, u) ==> meets(
            contract_of(d, r.invocations[k2].plan, u),
            sem,
            #[trigger] r.invocations[k2].units[u],
        ) && numbers_stay(
            sem,
            contract_of(d, r.invocations[k2].plan, u),
            r.invocations[k2].units[u],
        )
}

/// `engine_units_meet` from its clause. For the witness that all premises hold together
/// (`tests/witness/two-gpus`); a proof about a session uses `lemma_host_meets_through`.
pub proof fn lemma_engine_units_meet_intro(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        forall|k2: int, u: int|
            0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
                && unit_engine_built(d, r, k2, u) && unit_finished(r, k2, u) ==> meets(
                contract_of(d, r.invocations[k2].plan, u),
                sem,
                #[trigger] r.invocations[k2].units[u],
            ) && numbers_stay(
                sem,
                contract_of(d, r.invocations[k2].plan, u),
                r.invocations[k2].units[u],
            ),
    ensures
        engine_units_meet(sem, d, r, k),
{
    reveal(engine_units_meet);
}

/// **`host_built_ok_through` from its two halves**: the physical one (`host_physical`'s
/// `lemma_host_built_given`) and `engine_units_meet`.
pub proof fn lemma_host_built_through(sem: Sem, d: Deployment, r: Run, k: nat)
    requires
        host_built_physical_ok(d, r),
        engine_units_meet(sem, d, r, k),
    ensures
        host_built_ok_through(sem, d, r, k),
{
    reveal(host_built_ok_through);
    reveal(engine_units_meet);
}

/// The run's host facts that `lemma_host_meets_through` reads: the work of each host entry (`ran`
/// of `host_works_did`), the submitted records and the body values that the plan invocations were
/// written with (chosen from `steps_written` of `holds_run`), and the last record that the lemma
/// covers.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only proofs build it"))]
pub ghost struct HostRun {
    /// Each host entry's work.
    pub ran: IMap<(DeviceId, int), HostWorkEntry>,
    /// The submitted records.
    pub records: Seq<SubmittedInvocation>,
    /// The body values.
    pub bodies: BodyValues,
    /// The last record covered.
    pub last_record: nat,
}

/// What the session says of host-built unit `u` of record `k2`, op `i` of its event, and the host
/// entry `(h, n)` that ran it. The entry's work is a unit of kernel `kern` whose contract is the
/// unit's. The kernel's unit binds at the record's arguments, its run left the slot `slot`, and it
/// means its op under `sem`. The body values are the kernel's at the record's first memory. The op
/// finished.
pub closed spec fn unit_said<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    at: (int, int, int),
    entry: ((DeviceId, int), K::Unit, SlotView),
) -> bool {
    let (k2, u, i) = at;
    let ((h, n), x, slot) = entry;
    let rec = r.invocations[k2].units[u];
    &&& 0 <= i < r.trace.ops.len() && r.trace.ops[i].step == k2 && r.trace.ops[i].unit == u
        && r.trace.ops[i].local == 0
    &&& finished(r.trace.ops[i]) && is_host(d.devices, h) && logged(
        r.logs,
        h,
        n,
        op_ref(r.trace.ops[i]),
    ) && ran.contains_key((h, n))
    &&& ran[(h, n)] matches HostWorkEntry::Unit { src, from, dst, after } && dst == slot.range@
        && after == slot.bytes && kern.contract(x) == contract_of(d, r.invocations[k2].plan, u)
        && ran_from_source(kern, x, rec.args, ran[(h, n)], slot)
    &&& kern.means(x, sem) && rec.events.len() == 1 && rec.body_values == kern.body(
        x,
        sem,
        rec.events[0].m0,
        rec.args,
    )
}

/// Unit `u` of plan `q` is the host's read of an outbox: the plan verifier found that it reads one
/// block and writes nothing.
pub closed spec fn reads_outbox(d: Deployment, q: nat, u: int) -> bool {
    exists|h: DeviceId, v: coral_spec::execution::memory::View| #[trigger]
        host_read_unit(d, q, u, h, v)
}

/// **A host's read claims no value**: its contract takes no input, computes nothing and gives no
/// output.
proof fn lemma_read_claims_nothing(d: Deployment, q: nat, u: int)
    requires
        reads_outbox(d, q, u),
    ensures
        contract_of(d, q, u).inputs.len() == 0 && contract_of(d, q, u).body.len() == 0
            && contract_of(d, q, u).outputs.len() == 0,
{
    let (h, v) = choose|h: DeviceId, v: coral_spec::execution::memory::View| #[trigger]
        host_read_unit(d, q, u, h, v);
    reveal(host_read_unit);
}

/// **A host's read of a finished record meets its contract**: its event stayed inside the contract
/// (`invocation_physical`), and the contract claims nothing else.
proof fn lemma_read_meets(sem: Sem, d: Deployment, st: PlanInvocation, u: int)
    requires
        invocation_physical(d, st),
        0 <= u < st.units.len(),
        reads_outbox(d, st.plan, u),
    ensures
        meets(contract_of(d, st.plan, u), sem, st.units[u]),
        numbers_stay(sem, contract_of(d, st.plan, u), st.units[u]),
{
    lemma_read_claims_nothing(d, st.plan, u);
    reveal(numbers_stay);
    reveal(invocation_physical);
    let (k, ev) = (contract_of(d, st.plan, u), st.units[u]);
    assert forall|j: int| 0 <= j < k.events.len() implies event_ok(
        #[trigger] k.events[j],
        ev.args,
        ev.events[j],
    ) by {
        assert(event_ok(contract_of(d, st.plan, u).events[j], st.args, st.units[u].events[j]));
    }
    assert forall|i: int| 0 <= i < item_count(entry(ev), ev.args, k) implies {
        &&& !item_faulted(sem.codecs, k, ev, i) && mirrors_agree(sem.codecs, k, ev, i)
            ==> #[trigger] item_ok(sem, k, ev, i)
        &&& copies_exact(sem.codecs, k, ev, i)
    } by {
        assert(item_inputs(sem.codecs, entry(ev), ev.args, k, i) is Some);
    }
}

/// **The session's host-built units**: every finished host-built unit of a record at most `k` ran
/// as a host entry of kernel `kern` (`unit_said`).
///
/// The parts of `unit_said` come from these facts. The host case of `entry_says`, which
/// `entries_placed` keeps, gives the unit, its call `sent`, `binds` at the arguments of the
/// record's frame, and a slot view with the record's `left` bytes that `runs` left. `built` and the
/// `is_contract` check of `open_host_units` give the equality of the contracts. `holds_run` gives
/// that the frame's arguments are the record's, and also the body values (`host_values_named`: the
/// kernel's body at the record's first memory). `host_works_did` links each entry to its op, so the
/// trace's `Unit` work is the entry's item. `host_units_match_policy` gives the meaning.
///
/// One kind of host-built unit is left out: the host's read of an outbox (`reads_outbox`), which no
/// kernel runs. `lemma_read_meets` covers it. `sem` is the one that `theorem_e2e` takes, whose
/// policy and number formats are the deployment's, as in `host_units_match_policy`.
#[verifier::opaque]
pub closed spec fn host_units_said<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
) -> bool {
    forall|k2: int, u: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && unit_host_built(d, r.invocations[k2].plan, u) && !reads_outbox(
            d,
            r.invocations[k2].plan,
            u,
        ) && #[trigger] unit_finished(r, k2, u) ==> exists|
            i: int,
            e: ((DeviceId, int), K::Unit, SlotView),
        | #[trigger]
            unit_said(kern, sem, d, r, ran, (k2, u, i), e)
}

/// **The sources of the host units are kept**: for each logged host entry of a record at most `k`
/// whose work is a unit, its source is kept (`source_kept`) at its op. It is shown as
/// `sources_ready` is (`host_sources`): the plan never writes an inbox (`open_places`), and the
/// session names each inbox so that it lies in no home and in no other inbox.
///
/// Nothing is said of a later record's entry, since it is not known yet that its ops meet their
/// integer preconditions.
#[verifier::opaque]
pub closed spec fn host_sources_kept(
    d: Deployment,
    r: Run,
    ran: IMap<(DeviceId, int), HostWorkEntry>,
    k: nat,
) -> bool {
    forall|h: DeviceId, n: int, i: int|
        is_host(d.devices, h) && 0 <= i < r.trace.ops.len() && r.trace.ops[i].step <= k
            && #[trigger] logged(r.logs, h, n, op_ref(r.trace.ops[i])) && ran.contains_key((h, n))
            && ran[(h, n)] is Unit ==> source_kept(r, ran[(h, n)]->Unit_src.addrs(), i)
}

/// Op `i` of a record at most `k` is replayed by its record event (`invocations_replay_through`,
/// read at one op).
proof fn lemma_replayed(d: Deployment, r: Run, k: nat, i: int)
    requires
        invocations_replay_through(d, r, k),
        0 <= i < r.trace.ops.len(),
        r.trace.ops[i].step <= k,
        r.trace.ops[i].step < r.invocations.len(),
        r.trace.ops[i].unit < r.invocations[r.trace.ops[i].step as int].units.len(),
        r.trace.ops[i].local
            < r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events.len(),
    ensures
        ({
            let e =
                r.invocations[r.trace.ops[i].step as int].units[r.trace.ops[i].unit as int].events[r.trace.ops[i].local as int];
            e == (EventExecution {
                m0: e.m0,
                m1: apply(e.m0, r.trace.ops[i].event),
                loads: r.trace.ops[i].event.loads,
                stores: r.trace.ops[i].event.stores,
            })
        }),
{
    reveal(invocations_replay_through);
}

/// **One finished host-built unit meets its contract**, from what the session says of it
/// (`unit_said`).
proof fn lemma_host_unit<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
    at: (int, int, int),
    entry: ((DeviceId, int), K::Unit, SlotView),
)
    requires
        unit_said(kern, sem, d, r, hr.ran, at, entry),
        at.0 <= hr.last_record && at.0 < r.invocations.len() && 0 <= at.1
            < r.invocations[at.0].units.len(),
        host_works_did(d, r, hr.ran),
        submission_prefix_rules(d, r) && host_entries_own(d, r),
        names_honest(hr.ran) && sources_apart(hr.ran),
        host_sources_kept(d, r, hr.ran, hr.last_record),
        invocations_replay_through(d, r, hr.last_record),
        plans_run(d, hr.records),
        r.invocations == written(d, hr.records, r.trace, hr.bodies),
        device_trace_wf(r.trace),
    ensures
        meets(contract_of(d, r.invocations[at.0].plan, at.1), sem, r.invocations[at.0].units[at.1]),
        numbers_stay(
            sem,
            contract_of(d, r.invocations[at.0].plan, at.1),
            r.invocations[at.0].units[at.1],
        ),
{
    let k2 = at.0;
    let u = at.1;
    let i = at.2;
    let x = entry.1;
    let slot = entry.2;
    let ran = hr.ran;
    let w = ran[entry.0];
    let o = r.trace.ops[i];
    let rec = r.invocations[k2].units[u];
    reveal(host_works_did);
    reveal(host_sources_kept);
    assert(source_kept(r, w->Unit_src.addrs(), i));
    assert(host_work_did(w, o, true));
    reveal(host_work_did);
    let e = rec.events[0];
    assert(e == r.invocations[o.step as int].units[o.unit as int].events[o.local as int]);
    assert(rec.events.len() == 1);
    assert(o.step <= hr.last_record);
    assert(o.step < r.invocations.len() && o.unit < r.invocations[o.step as int].units.len());
    assert(o.local < r.invocations[o.step as int].units[o.unit as int].events.len());
    lemma_replayed(d, r, hr.last_record, i);
    assert(e == (EventExecution {
        m0: e.m0,
        m1: apply(e.m0, o.event),
        loads: o.event.loads,
        stores: o.event.stores,
    }));
    lemma_kept_agree(d, hr.records, hr.bodies, r, w->Unit_src.addrs(), i);
    lemma_unit_meets(kern, x, sem, rec, o.event, w, slot);
}

/// **`engine_units_meet`, from `host_units_said`, `host_sources_kept`, `staged_units_said` and the
/// run facts.** The host's reads, which none of these three covers, come from the finished records
/// by `lemma_read_meets`.
pub proof fn lemma_host_meets_through<B: Backend, K: HostKernel<B>>(
    kern: K,
    sem: Sem,
    d: Deployment,
    r: Run,
    hr: HostRun,
)
    requires
        host_units_said(kern, sem, d, r, hr.ran, hr.last_record),
        host_sources_kept(d, r, hr.ran, hr.last_record),
        staged_units_said(d, r, hr.last_record),
        host_works_did(d, r, hr.ran),
        submission_prefix_rules(d, r) && host_entries_own(d, r),
        names_honest(hr.ran) && sources_apart(hr.ran),
        invocations_replay_through(d, r, hr.last_record),
        forall|k2: int|
            0 <= k2 <= hr.last_record && k2 < r.invocations.len() ==> invocation_physical(
                d,
                #[trigger] r.invocations[k2],
            ),
        plans_run(d, hr.records),
        r.invocations == written(d, hr.records, r.trace, hr.bodies),
        device_trace_wf(r.trace),
    ensures
        engine_units_meet(sem, d, r, hr.last_record),
{
    let k = hr.last_record;
    reveal(engine_units_meet);
    assert forall|k2: int, u: int|
        0 <= k2 <= k && k2 < r.invocations.len() && 0 <= u < r.invocations[k2].units.len()
            && unit_engine_built(d, r, k2, u) && unit_finished(r, k2, u) implies meets(
        contract_of(d, r.invocations[k2].plan, u),
        sem,
        #[trigger] r.invocations[k2].units[u],
    ) && numbers_stay(
        sem,
        contract_of(d, r.invocations[k2].plan, u),
        r.invocations[k2].units[u],
    ) by {
        if !unit_host_built(d, r.invocations[k2].plan, u) {
            assert(unit_staged(r, k2, u));
            reveal(staged_units_said);
            let (i, kd, f, mv, b) = choose|
                i: int,
                kd: ContractData,
                f: FrameData,
                mv: CopyMove,
                b: Mem,
            | #[trigger]
                upload_said(d, r, (k2, u, i), kd, f, mv, b);
            lemma_staged_unit(sem, d, r, k, (k2, u, i), (kd, f, mv, b));
        } else if reads_outbox(d, r.invocations[k2].plan, u) {
            lemma_read_meets(sem, d, r.invocations[k2], u);
        } else {
            reveal(host_units_said);
            let (i, e) = choose|i: int, e: ((DeviceId, int), K::Unit, SlotView)| #[trigger]
                unit_said(kern, sem, d, r, hr.ran, (k2, u, i), e);
            lemma_host_unit(kern, sem, d, r, hr, (k2, u, i), e);
        }
    }
}

} // verus!
