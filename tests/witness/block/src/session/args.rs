//! **The arguments of the four records of the real session are the example's** (`lemma_args_are`):
//! the plan's buffers and no other, each at its place, and the integers.
//!
//! | Buffer | Why it is where the example has it |
//! |---|---|
//! | W, P and B on the GPU | the home that the path has for it, compared (`homes_match`) |
//! | a staging slot | the upload's one call names it and its length, and only one home on the host has that length |
//! | the weight's source, the prompt's inbox | names at multiples of 256, in the records' order: between the first and the next free address there are two |
//! | an outbox | a premise: which of the two a round took is seen while it is on its way |
#[cfg(verus_keep_ghost)]
use {
    super::deploy::one_d,
    super::run::*,
    super::world::*,
    crate::plans::{
        buffer_at, buffers_of, contract_of_copy, copy_at, flat, frame_at, lemma_block_deployment,
        lemma_units, lin, num, part_terms, plain, BlockPart,
    },
    coral_runtime_execution::session::homes::is_source,
    coral_runtime_execution::session::path::args_of::{
        allocation_homes_of, copies_up, homes_of, lemma_args_keys, lemma_buffer_at,
        lemma_names_in_order, lemma_upload_slot,
    },
    coral_runtime_execution::session::path::groups::path_state,
    coral_runtime_execution::session::path::view::PathView,
    coral_runtime_plugin::plugin::backend::{copy_sent, packs, DevRange},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::*,
    vstd::view::View as _, // the trait behind `@`, which the core's `View` hides
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::ptr_word;
use coral_runtime_session::execution_state::look::SessionShown;
use coral_runtime_execution::session::homes::{kind_is_source, AllocationRange};
use coral_kernel_host::fill::FillKernel;
use coral_runtime_plugin::plugin::backend::Backend;
use vstd::prelude::*;

verus! {

/// A staging slot of the example is the one home of its length on the host's row.
pub open spec fn slot_here(h: AllocationRange) -> bool {
    h.device == 0 && !is_source(h) ==> (h.size == 4 ==> h.first == 8192) && (h.size == 24
        ==> h.first == 8960)
}

/// Every one of `xs` is below `n`.
pub open spec fn all_under(xs: Seq<usize>, n: int) -> bool {
    forall|a: int| 0 <= a < xs.len() ==> (#[trigger] xs[a]) < n
}

/// Plan `of` has W, P and B, its first three allocations, where the example has them.
pub open spec fn gpu_here(hs: Seq<AllocationRange>, of: Seq<usize>) -> bool {
    hs[of[0] as int].first == 4096 && hs[of[1] as int].first == 4352 && hs[of[2] as int].first
        == 4608
}

/// **The homes are where the example has them**: `hs` the homes now, `of` the homes of each plan's
/// allocations, `names` where the first name may start and the next one.
pub open spec fn homes_here(
    hs: Seq<AllocationRange>,
    of: Seq<Seq<usize>>,
    names: (int, int),
) -> bool {
    &&& of.len() == 3 && of[0].len() == 5 && of[1].len() == 4 && of[2].len() == 5
    &&& forall|q: int|
        0 <= q < 3 ==> all_under(#[trigger] of[q], hs.len() as int) && gpu_here(hs, of[q])
    &&& is_source(hs[of[0][3] as int]) && is_source(hs[of[2][3] as int])
    &&& forall|i: int| 0 <= i < hs.len() ==> slot_here(#[trigger] hs[i])
    &&& 9472 < names.0 && names.1 <= 10240
}

/// Whether each is below `n`.
fn are_under(xs: &[usize], n: usize) -> (b: bool)
    ensures
        b ==> all_under(xs@, n as int),
{
    let mut a: usize = 0;
    while a < xs.len()
        invariant
            a <= xs@.len(),
            forall|c: int| 0 <= c < a ==> (#[trigger] xs@[c]) < n,
        decreases xs@.len() - a,
    {
        if xs[a] >= n {
            return false;
        }
        a += 1;
    }
    true
}

/// Whether each staging slot is.
fn are_slots(hs: &[AllocationRange]) -> (b: bool)
    ensures
        b ==> forall|i: int| 0 <= i < hs@.len() ==> slot_here(#[trigger] hs@[i]),
{
    let mut i: usize = 0;
    while i < hs.len()
        invariant
            i <= hs@.len(),
            forall|c: int| 0 <= c < i ==> slot_here(#[trigger] hs@[c]),
        decreases hs@.len() - i,
    {
        let h = hs[i];
        if h.device == 0 && !kind_is_source(h.kind) && ((h.size == 4 && h.first != 8192) || (h.size
            == 24 && h.first != 8960)) {
            return false;
        }
        i += 1;
    }
    true
}

/// Whether plan `of` has W, P and B there.
fn gpu_matches(hs: &[AllocationRange], of: &[usize]) -> (b: bool)
    ensures
        b ==> of@.len() >= 3 && all_under(of@, hs@.len() as int) && gpu_here(hs@, of@),
{
    of.len() >= 3 && are_under(of, hs.len()) && hs[of[0]].first == 4096 && hs[of[1]].first == 4352
        && hs[of[2]].first == 4608
}

/// **Whether the look shows them there.**
pub fn homes_match(v: &SessionShown<'_>) -> (b: bool)
    ensures
        b ==> homes_here(v.homes@, v.plan_homes@, (v.names.0 as int, v.names.1 as int)),
{
    let hs = v.homes.as_slice();
    if v.plan_homes.rows() != 3 || v.names.0 <= 9472 || v.names.1 > 10240 {
        return false;
    }
    let (a, b, c) = (v.plan_homes.row(0), v.plan_homes.row(1), v.plan_homes.row(2));
    if a.len() != 5 || b.len() != 4 || c.len() != 5 || !gpu_matches(hs, a) || !gpu_matches(hs, b)
        || !gpu_matches(hs, c) || !are_slots(hs) {
        return false;
    }
    kind_is_source(hs[a[3]].kind) && kind_is_source(hs[c[3]].kind)
}

/// What the lemmas below ask: a path of the example with four records on their plans, whose homes
/// were compared, on the one GPU.
pub open spec fn four_here<B: Backend>(p: PathView<B, FillKernel>) -> bool {
    &&& path_state(p, one_d()) && p.next == 4 && p.lists.2.len() == 4
    &&& forall|k: int| 0 <= k < 4 ==> (#[trigger] p.lists.2[k]).plan == plan_of(k as nat)
    &&& homes_here(
        p.homes.homes(),
        p.homes.allocation_ranges_of_plans()@,
        (p.names.start(), p.names.next()),
    )
    &&& p.sides.devices().len() == 1 && p.sides.devices()[0].view().device == DeviceId(1)
}

/// Row 1 is the GPU, row 0 the host; and the frame of each plan.
proof fn lemma_frames()
    ensures
        !is_host(one_d().devices, DeviceId(1)) && is_host(one_d().devices, DeviceId(0))
            && one_d().plans.len() == 3,
        forall|q: int| 0 <= q < 3 ==> (#[trigger] one_d().plans[q]).frame == frame_at(q as nat),
{
    lemma_block_deployment();
}

/// Buffer `b` of plan `q` is an allocation of its own, of one tile.
proof fn lemma_buffer_frame(q: nat, b: nat)
    requires
        q < 3 && b < buffers_of(q),
    ensures
        ({
            let f = frame_at(q);
            &&& f.buffers.contains_key(BufferId(b)) && f.buffers[BufferId(b)] == (BufferFrame {
                alloc: AllocId(b),
                first: 0,
                count: 1,
            })
            &&& f.allocs.contains_key(AllocId(b)) && f.allocs[AllocId(b)] == (AllocFrame {
                device: DeviceId(buffer_at(q, b).0),
                tiles: seq![num(buffer_at(q, b).1)],
            })
        }),
{
}

/// Its span is its bytes.
proof fn lemma_span_of(args: Args, q: nat, b: nat)
    requires
        q < 3 && b < buffers_of(q),
    ensures
        buffer_span(args, frame_at(q), frame_at(q).buffers[BufferId(b)]) == Some(
            (0int, buffer_at(q, b).1),
        ),
{
    lemma_buffer_frame(q, b);
    let f = frame_at(q);
    let tiles = f.allocs[AllocId(b)].tiles;
    let n = buffer_at(q, b).1;
    assert(tiles[0] == num(n));
    assert(eval_linear(args, Seq::empty(), num(n)) == Some(n)) by {
        crate::bytes::lemma_num(args, n);
    }
    reveal_with_fuel(tile_offset, 2);
}

/// Buffer `b` of record `k` is on its row, at its home's first byte; a source or a staging slot is
/// as long as the example's.
proof fn lemma_at_home<B: Backend>(p: PathView<B, FillKernel>, k: nat, b: nat)
    requires
        four_here(p) && k < 4 && b < n_buffers(k),
    ensures
        ({
            let i = allocation_homes_of(p, k as int)[b as int] as int;
            let (h, now, s) = (homes_of(p, k as int)[i], p.homes.homes()[i], slot_at(k, b));
            &&& b < allocation_homes_of(p, k as int).len() && 0 <= i < p.homes.homes().len()
            &&& p.lists.2[k as int].args.base[BufferId(b)] == Addr {
                device: slot_row(s),
                offset: h.first as int,
            }
            &&& slot_size(s) <= h.size
            &&& slot_row(s) == DeviceId(1) ==> h == now
            &&& is_source(now) ==> p.names.start() <= h.first && h.first + h.size <= p.names.next()
                && h.first as int % 256 == 0
        }),
{
    let d = one_d();
    let (q, args) = (plan_of(k), p.lists.2[k as int].args);
    assert(p.lists.2[k as int].plan == q);
    lemma_frames();
    assert(d.plans[q as int].frame == frame_at(q));
    lemma_buffer_frame(q, b);
    lemma_span_of(args, q, b);
    lemma_buffer_at(p, d, k as int, BufferId(b));
    assert(DeviceId(buffer_at(q, b).0) == slot_row(slot_at(k, b)));
    assert(slot_size(slot_at(k, b)) <= buffer_at(q, b).1);
}

/// Record `k` has an address for buffer `b` of its plan.
proof fn lemma_has_buffer<B: Backend>(p: PathView<B, FillKernel>, k: nat, b: nat)
    requires
        four_here(p) && k < 4,
    ensures
        p.lists.2[k as int].args.base.contains_key(BufferId(b)) <==> b < n_buffers(k),
{
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_frames();
    lemma_args_keys(p, one_d(), k as int);
    assert(one_d().plans[plan_of(k) as int].frame == frame_at(plan_of(k)));
    assert(frame_at(plan_of(k)).buffers.contains_key(BufferId(b)) <==> b < n_buffers(k));
}

// ---------------------------------------------------------------- The staging slots
/// The contract of the upload of record `k`: the weight's or the prompt's.
pub open spec fn upload_no(k: nat) -> nat {
    if k == 0 {
        6
    } else {
        1
    }
}

/// The one event of unit 1 of record `k`'s plan.
pub open spec fn upload_event(k: nat) -> AtomicEvent {
    contract_of(one_d(), plan_of(k), 1).events[0]
}

/// **The upload of record `k`**: one copy from the host's row to the GPU, of the whole slot.
proof fn lemma_upload_event(k: nat)
    requires
        k < 2,
    ensures
        one_d().plans[plan_of(k) as int].units.len() > 1 && contract_of(
            one_d(),
            plan_of(k),
            1,
        ).events.len() == 1,
        ({
            let (l, x) = (upload_event(k).launches[0], copy_at(upload_no(k)));
            &&& upload_event(k).launches.len() == 1 && l.device == DeviceId(1) && l.peer == Some(
                DeviceId(0),
            ) && l.slots.len() == 3
            &&& l.slots[0] == (ArgSlot::Ptr {
                buffer: BufferId(4),
                offset: plain(lin(0, part_terms(BlockPart::Whole))),
            })
            &&& l.slots[2] == (ArgSlot::Scalar {
                value: plain(num(slot_size(slot_at(k, 4)) as int)),
                width: 8,
            })
            &&& upload_event(k).writes.len() == 1 && cells_in(
                upload_event(k).writes[0].write_units,
                BufferId(x.dst.0),
            ) && x.dst.0 < 2
        }),
{
    lemma_block_deployment();
    lemma_units();
    let (d, x) = (one_d(), copy_at(upload_no(k)));
    assert(d.plans[plan_of(k) as int].units[1].contract == ContractId(upload_no(k)));
    assert(contract_of(d, plan_of(k), 1) == contract_of_copy(x));
    assert(flat(x.dst.0, x.dst.1, x.n, true).write_units[0].buffer == BufferId(x.dst.0));
}

/// It is what the engine's lemma asks for.
proof fn lemma_copies_up(k: nat)
    requires
        k < 2,
    ensures
        copies_up(one_d(), plan_of(k), upload_event(k)) && launched_on(
            upload_event(k),
            DeviceId(1),
        ),
{
    reveal(copies_up);
    let (d, q, ev) = (one_d(), plan_of(k), upload_event(k));
    lemma_upload_event(k);
    lemma_frames();
    let b = copy_at(upload_no(k)).dst.0;
    lemma_buffer_frame(q, b);
    assert(d.plans[q as int].frame == frame_at(q));
    assert(buffer_device(d.plans[q as int].frame, BufferId(b)) == DeviceId(1));
    assert(cells_in(ev.writes[0].write_units, BufferId(b)));
    assert(ev.launches[0].device == DeviceId(1));
}

/// What a copy that is packed on the GPU says of its source: it starts where buffer 4 does, and is
/// `bytes` long.
proof fn lemma_packed_copy<B: Backend>(
    ls: Seq<Launch>,
    a: Args,
    m: Mem,
    e: (DevRange, DevRange),
    bytes: int,
)
    requires
        ls.len() == 1 && ls[0].device == DeviceId(1) && ls[0].slots.len() == 3,
        ls[0].slots[0] == (ArgSlot::Ptr {
            buffer: BufferId(4),
            offset: plain(lin(0, part_terms(BlockPart::Whole))),
        }),
        ls[0].slots[2] == (ArgSlot::Scalar { value: plain(num(bytes)), width: 8 }),
        a.base.contains_key(BufferId(4)),
        packs(ls, DeviceId(1), a, m, seq![copy_sent(B::copy_code(), seq![(e.0, e.1)])]),
    ensures
        e.0.addr() == a.base[BufferId(4)] && e.0.len() == bytes,
{
    let ss = seq![copy_sent(B::copy_code(), seq![(e.0, e.1)])];
    let all = Seq::new(ls.len(), |i: int| i);
    let on = |i: int| ls[i].device == DeviceId(1);
    assert(launches_on(ls, DeviceId(1)) =~= seq![0int]) by {
        reveal_with_fuel(Seq::filter, 2);
        assert(all.drop_last() =~= Seq::<int>::empty());
        assert(all.last() == 0 && on(0));
    }
    let w = received(ls[0], a, m);
    assert(ss[0].words == w) by {
        reveal(packs);
        assert(launches_on(ls, DeviceId(1))[0] == 0);
    }
    let base = a.base[BufferId(4)];
    assert(w.len() == 3 && w[0] == SlotWord::Ptr(Some(base)) && w[2] == SlotWord::Scalar(
        Some(bytes),
        8,
    )) by {
        reveal(received);
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        assert(eval_affine(m, a, Seq::empty(), plain(lin(0, part_terms(BlockPart::Whole)))) == Some(
            0int,
        ));
        assert(eval_affine(m, a, Seq::empty(), plain(num(bytes))) == Some(bytes));
        assert(addr_plus(base, 0) == base);
    }
    assert(ss[0].words[0] == ptr_word(e.0.addr()) && ss[0].words[2] == SlotWord::Scalar(
        Some(e.0.len() as int),
        8,
    )) by {
        reveal(copy_sent);
    }
}

/// The outbox buffer of a round is on the reading host's row, wherever it starts there.
pub proof fn lemma_outbox_row<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        four_here(p) && 2 <= k < 4,
    ensures
        p.lists.2[k as int].args.base[BufferId(outbox_buffer())].device == DeviceId(2),
{
    lemma_at_home(p, k, outbox_buffer());
}

/// **The staging slot of record `k`** is the example's: the upload's call names it, 24 or 4 bytes
/// long.
proof fn lemma_slot_base<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        four_here(p) && k < 2,
    ensures
        p.lists.2[k as int].args.base[BufferId(4)] == slot_addr(slot_at(k, 4)),
{
    let (args, m) = (p.lists.2[k as int].args, arbitrary::<Mem>());
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_upload_event(k);
    lemma_copies_up(k);
    lemma_has_buffer(p, k, 4);
    lemma_at_home(p, k, 4);
    let e = lemma_upload_slot(p, one_d(), k as int, (1, 0), 0, m);
    lemma_packed_copy::<B>(
        upload_event(k).launches,
        args,
        m,
        (e.0, e.1),
        slot_size(slot_at(k, 4)) as int,
    );
    assert(slot_here(p.homes.homes()[e.2]));
}

// ---------------------------------------------------------------- The names, and all of it
/// **The names of records 0 and 1** are the example's: two names in order, each at a multiple of
/// 256, between 9473 and 10240.
proof fn lemma_name_base<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        four_here(p) && k < 2,
    ensures
        p.lists.2[k as int].args.base[BufferId(3)] == slot_addr(slot_at(k, 3)),
{
    let first = |j: int| homes_of(p, j)[allocation_homes_of(p, j)[3] as int].first as int;
    assert(p.lists.2[0].plan == 2 && p.lists.2[1].plan == 0);
    lemma_at_home(p, 0, 3);
    lemma_at_home(p, 1, 3);
    lemma_names_in_order(p, one_d(), (0, 1), (3, 3));
    let (a, b) = (first(0), first(1));
    assert(9472 < a && a + 24 <= b && b + 4 <= 10240 && a % 256 == 0 && b % 256 == 0);
    assert(a == 9728 && b == 9984);
}

/// **The arguments of record `k` are the example's**, if its integers are
/// (`blocks::lemma_ints_are`) and, of a round, its outbox.
pub proof fn lemma_args_are<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        four_here(p) && k < 4,
        p.lists.2[k as int].args.ints == run_args(k).ints,
        k > 1 ==> p.lists.2[k as int].args.base[BufferId(3)] == slot_addr(outbox_of(k)),
    ensures
        p.lists.2[k as int].args == run_args(k),
{
    let args = p.lists.2[k as int].args;
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_run_args(k);
    assert forall|b: BufferId| b.0 < n_buffers(k) implies #[trigger] args.base[b] == slot_addr(
        slot_at(k, b.0),
    ) by {
        assert(BufferId(b.0) == b);
        if b.0 < 3 {
            lemma_at_home(p, k, b.0);
            assert(gpu_here(
                p.homes.homes(),
                p.homes.allocation_ranges_of_plans()@[plan_of(k) as int],
            ));
        } else if k < 2 && b.0 == 3 {
            lemma_name_base(p, k);
        } else if k < 2 {
            lemma_slot_base(p, k);
        }
    }
    assert(args.base =~= run_args(k).base) by {
        assert forall|b: BufferId|
            args.base.dom().contains(b) == run_args(k).base.dom().contains(b) by {
            lemma_has_buffer(p, k, b.0);
            assert(BufferId(b.0) == b && (run_args(k).base.contains_key(b) <==> b.0 < n_buffers(
                k,
            )));
        }
    }
    assert(args == run_args(k));
}

} // verus!
