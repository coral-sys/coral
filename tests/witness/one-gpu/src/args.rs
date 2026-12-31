//! **The arguments of the records of the real session are the example's** (`lemma_args_are`): the
//! plan's buffers and no other, each at its place, and its counts. Where homes alone do not say it
//! (a record's staging slot and outbox) the caller does.
//!
//! | Buffer | Why it is where the example has it |
//! |---|---|
//! | the table, the block, the token on the GPU | the home that the path has for it, compared (`homes_match`) |
//! | the staging slot | the upload's one call names it and its length, and only one home on the host has that length |
//! | the table's source, the inbox | a name of the record's own at a multiple of 256, in the records' order: between the first and the next free address there is room for one a record |
//! | the outbox | a premise: which of the two a record took is seen while it is on its way |
#[cfg(verus_keep_ghost)]
use {
    super::{
        copy_forms::{lemma_home, lemma_plan_keys},
        deploy::*,
        fits::*,
        plans::*,
        run::*,
        told::*,
        world::*,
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
use super::plan_numbers::*;
use super::told::{read_block_len, check_staged_block, LOAD_BUFFERS, NAMED, ON_GPU, TABLE_STAGED};
use coral_runtime_plugin::plugin::backend::Backend;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- What is compared
/// What holds of one home on the host's row that is no source: if it is as long as the table, it is
/// the table's staging slot, and if it is as long as a block, it is where a block is staged.
pub open spec fn slot_here(h: AllocationRange) -> bool {
    h.device == 0 && !is_source(h) ==> (h.size == 16 ==> h.first == TABLE_STAGED) && (h.size
        == block_len() ==> stages_block(h.first))
}

/// Every one of `xs` is below `n`.
pub open spec fn all_under(xs: Seq<usize>, n: int) -> bool {
    forall|a: int| 0 <= a < xs.len() ==> (#[trigger] xs[a]) < n
}

/// **The homes are where the example has them**: `hs` the homes now, `of` the homes of each plan's
/// allocations, `names` the first address that a name may have and the next free one.
pub open spec fn homes_here(
    hs: Seq<AllocationRange>,
    of: Seq<Seq<usize>>,
    names: (int, int),
) -> bool {
    &&& of.len() == 2 && of[LOAD_PLAN as int].len() == LOAD_BUFFERS && of[TOKEN_PLAN as int].len()
        == HOMES && all_under(of[LOAD_PLAN as int], hs.len() as int) && all_under(
        of[TOKEN_PLAN as int],
        hs.len() as int,
    )
    &&& hs[of[LOAD_PLAN as int][TABLE as int] as int].first == ON_GPU.0 && (LOAD_BUFFERS > 4
        ==> hs[of[LOAD_PLAN as int][BLOCK as int] as int].first == ON_GPU.2
        && hs[of[LOAD_PLAN as int][PICKED as int] as int].first == ON_GPU.1)
    &&& hs[of[TOKEN_PLAN as int][HOME_OF.0 as int] as int].first == ON_GPU.0
        && hs[of[TOKEN_PLAN as int][HOME_OF.1 as int] as int].first == ON_GPU.2
        && hs[of[TOKEN_PLAN as int][HOME_OF.4 as int] as int].first + PICKED_AT == ON_GPU.1
    &&& hs[of[TOKEN_PLAN as int][HOME_OF.3 as int] as int].first == ON_GPU.3
    &&& is_source(hs[of[LOAD_PLAN as int][TABLE_SOURCE as int] as int]) && is_source(
        hs[of[TOKEN_PLAN as int][HOME_OF.2 as int] as int],
    )
    &&& forall|i: int| 0 <= i < hs.len() ==> slot_here(#[trigger] hs[i])
    &&& NAMED.0 < names.0 && names.1 <= NAMED.1
}

/// Whether each is.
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
        if h.device == 0 && !kind_is_source(h.kind) && ((h.size == 16 && h.first != TABLE_STAGED)
            || (h.size == read_block_len() && !check_staged_block(h.first))) {
            return false;
        }
        i += 1;
    }
    true
}

/// **Whether the look shows them there.**
pub fn homes_match(v: &SessionShown<'_>) -> (b: bool)
    ensures
        b ==> homes_here(v.homes@, v.plan_homes@, (v.names.0 as int, v.names.1 as int)),
{
    let hs = v.homes.as_slice();
    if v.plan_homes.rows() != 2 || v.names.0 <= NAMED.0 || v.names.1 > NAMED.1 {
        return false;
    }
    let (a, b) = (v.plan_homes.row(LOAD_PLAN), v.plan_homes.row(TOKEN_PLAN));
    if a.len() != LOAD_BUFFERS || b.len() != HOMES || !are_under(a, hs.len()) || !are_under(
        b,
        hs.len(),
    ) || !are_slots(hs) {
        return false;
    }
    if LOAD_BUFFERS > 4 && (hs[a[BLOCK as usize]].first != ON_GPU.2 || hs[a[PICKED as usize]].first
        != ON_GPU.1) {
        return false;
    }
    hs[a[TABLE as usize]].first == ON_GPU.0 && hs[b[HOME_OF.0]].first == ON_GPU.0
        && hs[b[HOME_OF.1]].first == ON_GPU.2 && hs[b[HOME_OF.4]].first == ON_GPU.1 - PICKED_AT
        && hs[b[HOME_OF.3]].first == ON_GPU.3 && kind_is_source(hs[a[TABLE_SOURCE as usize]].kind)
        && kind_is_source(hs[b[HOME_OF.2]].kind)
}

/// The arguments `a` have record `k`'s staging slot and its outbox.
pub open spec fn slots_known(a: Args, k: nat) -> bool {
    a.base[BufferId(SLOT as nat)] == slot_addr(slot_at(k, SLOT as nat)) && a.base[BufferId(
        OUTBOX as nat,
    )] == slot_addr(outbox_of(k))
}

/// They have its counts, but for that of a record's rows.
pub open spec fn counts_known(a: Args, k: nat) -> bool {
    forall|x: ParamId| #[trigger]
        run_args(k).ints.contains_key(x) && (k == 0 || x != rows_param()) ==> a.ints[x] == run_args(
            k,
        ).ints[x]
}

// ---------------------------------------------------------------- The parts
/// What the lemmas below ask: a path of the example with all its records on their plans, whose
/// homes were compared, on the one GPU.
pub open spec fn three_here<B: Backend>(p: PathView<B, FillKernel>) -> bool {
    &&& path_state(p, one_d()) && p.next == n_records() && p.lists.2.len() == n_records()
    &&& forall|k: int| 0 <= k < n_records() ==> (#[trigger] p.lists.2[k]).plan == plan_of(k as nat)
    &&& homes_here(
        p.homes.homes(),
        p.homes.allocation_ranges_of_plans()@,
        (p.names.start(), p.names.next()),
    )
    &&& p.sides.devices().len() == 1 && p.sides.devices()[0].view().device == DeviceId(1)
}

/// Buffer `b` of record `k` is on its row, at its place in its home, and as long as the example's
/// slot.
proof fn lemma_at_home<B: Backend>(p: PathView<B, FillKernel>, k: nat, b: nat)
    requires
        three_here(p) && k < n_records() && b < n_buffers(k),
    ensures
        ({
            let i = allocation_homes_of(p, k as int)[home_no(plan_of(k), b) as int] as int;
            let (h, now, s) = (homes_of(p, k as int)[i], p.homes.homes()[i], slot_at(k, b));
            &&& home_no(plan_of(k), b) < allocation_homes_of(p, k as int).len() && 0 <= i
                < p.homes.homes().len()
            &&& p.lists.2[k as int].args.base[BufferId(b)] == Addr {
                device: slot_row(s),
                offset: h.first + home_at(plan_of(k), b),
            }
            &&& home_at(plan_of(k), b) + slot_size(s) <= h.size
            &&& slot_row(s) == DeviceId(1) ==> h == now
            &&& is_source(now) ==> p.names.start() <= h.first && h.first + h.size <= p.names.next()
                && h.first as int % 256 == 0
        }),
{
    hide(one_d);
    let d = one_d();
    let args = p.lists.2[k as int].args;
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_home(k, b, args);
    lemma_rows();
    lemma_buffer_at(p, d, k as int, BufferId(b));
}

/// Row 1 is the GPU, row 0 the host.
proof fn lemma_rows()
    ensures
        !is_host(one_d().devices, DeviceId(1)) && is_host(one_d().devices, DeviceId(0)),
{
    hide(one_d);
    lemma_parts();
}

/// The buffer that the upload of record `k` writes: the table, or the block.
pub open spec fn upload_to(k: nat) -> nat {
    if k == 0 {
        TABLE as nat
    } else {
        BLOCK as nat
    }
}

/// Its bytes.
pub open spec fn upload_bytes(k: nat) -> int {
    if k == 0 {
        16
    } else {
        block_len() as int
    }
}

/// The one event of unit 1 of record `k`'s plan.
pub open spec fn upload_event(k: nat) -> AtomicEvent {
    contract_of(one_d(), plan_of(k), 1).events[0]
}

/// The events of the two uploads on the list of contracts.
proof fn lemma_upload_contracts()
    ensures
        one_contracts()[unit_contract(LOAD_PLAN as nat, 1) as int].events == seq![table_upload()],
        one_contracts()[unit_contract(TOKEN_PLAN as nat, 1) as int].events == seq![block_upload()],
{
    lemma_contract_list();
}

/// Unit 1 of each plan is its upload.
proof fn lemma_upload_unit(k: nat)
    requires
        k < n_records(),
    ensures
        one_d().plans[plan_of(k) as int].units.len() > 1,
        contract_of(one_d(), plan_of(k), 1).events == (if k == 0 {
            seq![table_upload()]
        } else {
            seq![block_upload()]
        }),
{
    lemma_parts();
    lemma_unit_contracts();
    lemma_unit_contract(plan_of(k), 1);
    lemma_upload_contracts();
}

/// **The upload of record `k`**: one copy, from the host's row to the GPU, of the slot onto the
/// table or the block.
pub(crate) proof fn lemma_upload_event(k: nat)
    requires
        k < n_records(),
    ensures
        one_d().plans[plan_of(k) as int].units.len() > 1 && contract_of(
            one_d(),
            plan_of(k),
            1,
        ).events.len() == 1,
        upload_event(k).launches.len() == 1 && upload_event(k).launches[0].slots == copy_slots(
            SLOT as nat,
            upload_to(k),
            upload_bytes(k),
        ),
        upload_event(k).launches[0].device == DeviceId(1) && upload_event(k).launches[0].peer
            == Some(DeviceId(0)),
        upload_event(k).writes.len() == 1 && cells_in(
            upload_event(k).writes[0].write_units,
            BufferId(upload_to(k)),
        ),
{
    hide(one_d);
    lemma_upload_unit(k);
    if k == 0 {
        assert(table_upload().writes[0].write_units[0].buffer == BufferId(TABLE as nat));
    } else {
        assert(block_upload().writes[0].write_units[0].buffer == BufferId(BLOCK as nat));
    }
}

/// It is what the engine's lemma asks for.
proof fn lemma_copies_up(k: nat)
    requires
        k < n_records(),
    ensures
        copies_up(one_d(), plan_of(k), upload_event(k)) && launched_on(
            upload_event(k),
            DeviceId(1),
        ),
{
    hide(one_d);
    reveal(copies_up);
    let (d, q, ev) = (one_d(), plan_of(k), upload_event(k));
    lemma_upload_event(k);
    lemma_rows();
    let (f, b) = (d.plans[q as int].frame, BufferId(upload_to(k)));
    lemma_home(k, b.0, run_args(k));
    assert(buffer_device(f, b) == DeviceId(1));
    assert(cells_in(ev.writes[0].write_units, b));
    assert(ev.launches[0].device == DeviceId(1));
}

/// The words of a copy's call: where buffer `from` starts, and the length.
proof fn lemma_copy_words(l: Launch, a: Args, m: Mem, from: nat, to: nat, bytes: int)
    requires
        l.slots == copy_slots(from, to, bytes),
        a.base.contains_key(BufferId(from)),
    ensures
        received(l, a, m).len() == 3 && received(l, a, m)[0] == SlotWord::Ptr(
            Some(a.base[BufferId(from)]),
        ) && received(l, a, m)[2] == SlotWord::Scalar(Some(bytes), 8),
{
    reveal(received);
    lemma_num(m, a, Seq::empty(), 0);
    lemma_num(m, a, Seq::empty(), bytes);
    let base = a.base[BufferId(from)];
    assert(addr_plus(base, 0) == base);
    assert(l.slots[0] == start_of(from) && l.slots[2] == (ArgSlot::Scalar {
        value: plain(num(bytes)),
        width: 8,
    }));
}

/// The one launch of a list of one is the one on its device.
proof fn lemma_only_launch(ls: Seq<Launch>, x: DeviceId)
    requires
        ls.len() == 1 && ls[0].device == x,
    ensures
        launches_on(ls, x) == seq![0int],
{
    let all = Seq::new(ls.len(), |i: int| i);
    assert(all =~= Seq::<int>::empty().push(0int));
    let keep = |i: int| ls[i].device == x;
    assert(all.drop_last() =~= Seq::<int>::empty());
    reveal_with_fuel(Seq::filter, 2);
    assert(all.filter(keep) =~= seq![0int]);
}

/// What a copy that is packed on the GPU says of its two ends: `e.0` is where buffer `from` starts,
/// `bytes` long.
pub(crate) proof fn lemma_packed_copy<B: Backend>(
    ls: Seq<Launch>,
    a: Args,
    m: Mem,
    e: (DevRange, DevRange),
    from: nat,
    to: nat,
    bytes: int,
)
    requires
        ls.len() == 1 && ls[0].device == DeviceId(1) && ls[0].slots == copy_slots(from, to, bytes),
        a.base.contains_key(BufferId(from)),
        packs(ls, DeviceId(1), a, m, seq![copy_sent(B::copy_code(), seq![(e.0, e.1)])]),
    ensures
        e.0.addr() == a.base[BufferId(from)] && e.0.len() == bytes,
{
    let ss = seq![copy_sent(B::copy_code(), seq![(e.0, e.1)])];
    lemma_only_launch(ls, DeviceId(1));
    lemma_copy_words(ls[0], a, m, from, to, bytes);
    assert(ss[0].words == received(ls[0], a, m)) by {
        reveal(packs);
        assert(launches_on(ls, DeviceId(1))[0] == 0);
    }
    assert(ss[0].words[0] == ptr_word(e.0.addr()) && ss[0].words[2] == SlotWord::Scalar(
        Some(e.0.len() as int),
        8,
    )) by {
        reveal(copy_sent);
    }
}

/// Token record `k` is of the token plan, and its outbox buffer is on the reading host's row,
/// wherever it starts there.
pub proof fn lemma_outbox_row<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        three_here(p) && 1 <= k < n_records(),
    ensures
        k < p.lists.2.len() && p.lists.2[k as int].plan == plan_of(k),
        p.lists.2[k as int].args.base[BufferId(outbox_buffer())].device == DeviceId(2),
{
    hide(one_d);
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_at_home(p, k, outbox_buffer());
}

/// **The staging slot of record `k`** is one of the example's: the upload's call names it, as long
/// as the table or as a block.
pub proof fn lemma_slot_base<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        three_here(p) && k < n_records(),
    ensures
        ({
            let a = p.lists.2[k as int].args.base[BufferId(SLOT as nat)];
            &&& a.device == DeviceId(0) && (k == 0 ==> a == slot_addr(slot_at(0, SLOT as nat)))
            &&& k > 0 ==> exists|f: u64| a.offset == f && #[trigger] stages_block(f)
        }),
{
    hide(one_d);
    let (args, m) = (p.lists.2[k as int].args, arbitrary::<Mem>());
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_upload_event(k);
    lemma_copies_up(k);
    lemma_has_buffer(p, k, SLOT as nat);
    lemma_at_home(p, k, SLOT as nat);
    let e = lemma_upload_slot(p, one_d(), k as int, (1, 0), 0, m);
    lemma_packed_copy::<B>(
        upload_event(k).launches,
        args,
        m,
        (e.0, e.1),
        SLOT as nat,
        upload_to(k),
        upload_bytes(k),
    );
    assert(slot_here(p.homes.homes()[e.2]));
    assert(k > 0 ==> stages_block(p.homes.homes()[e.2].first));
}

/// Record `k` has an address for buffer `b` of its plan.
pub(crate) proof fn lemma_has_buffer<B: Backend>(p: PathView<B, FillKernel>, k: nat, b: nat)
    requires
        three_here(p) && k < n_records(),
    ensures
        p.lists.2[k as int].args.base.contains_key(BufferId(b)) <==> b < n_buffers(k),
{
    hide(one_d);
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_plan_keys(k);
    lemma_args_keys(p, one_d(), k as int);
    assert(one_d().plans[plan_of(k) as int].frame.buffers.contains_key(BufferId(b)) <==> b
        < n_buffers(k));
}

/// Record `k` has the run's integers and no other.
proof fn lemma_row_count<B: Backend>(p: PathView<B, FillKernel>, k: nat, x: ParamId)
    requires
        three_here(p) && k < n_records(),
    ensures
        p.lists.2[k as int].args.ints.contains_key(x) <==> run_args(k).ints.contains_key(x),
{
    hide(one_d);
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_plan_keys(k);
    lemma_args_keys(p, one_d(), k as int);
    lemma_params(k);
}

/// Where the name of record `j` begins.
spec fn name_first<B: Backend>(p: PathView<B, FillKernel>, j: int) -> int {
    homes_of(p, j)[allocation_homes_of(p, j)[home_no(
        plan_of(j as nat),
        source_buffer(j as nat),
    ) as int] as int].first as int
}

/// The name of record `k` is at a multiple of 256 between the first address and the next free one,
/// and an address lies between it and that of the record after it.
proof fn lemma_name_there<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        three_here(p) && k < n_records(),
    ensures
        name_first(p, k as int) % 256 == 0 && NAMED.0 < name_first(p, k as int) && name_first(
            p,
            k as int,
        ) + slot_size(name_slot(k)) <= NAMED.1,
        k + 1 < n_records() ==> name_first(p, k as int) + slot_size(name_slot(k)) < name_first(
            p,
            (k + 1) as int,
        ),
        p.lists.2[k as int].args.base[BufferId(source_buffer(k))] == (Addr {
            device: slot_row(slot_at(k, source_buffer(k))),
            offset: name_first(p, k as int),
        }),
{
    hide(one_d);
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_at_home(p, k, source_buffer(k));
    if k + 1 < n_records() {
        assert(p.lists.2[(k + 1) as int].plan == plan_of(k + 1));
        lemma_at_home(p, k + 1, source_buffer(k + 1));
        lemma_names_in_order(
            p,
            one_d(),
            (k as int, (k + 1) as int),
            (
                home_no(plan_of(k), source_buffer(k)) as int,
                home_no(plan_of(k + 1), source_buffer(k + 1)) as int,
            ),
        );
    }
}

/// So it is not before its place, by the records before it.
proof fn lemma_name_low<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        three_here(p) && k < n_records(),
    ensures
        name_first(p, k as int) >= slot_first(name_slot(k)),
    decreases k,
{
    hide(one_d);
    lemma_name_there(p, k);
    if k > 0 {
        lemma_name_low(p, (k - 1) as nat);
        lemma_name_there(p, (k - 1) as nat);
    }
}

/// Nor after it, by those that come after it.
proof fn lemma_name_high<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        three_here(p) && k < n_records(),
    ensures
        name_first(p, k as int) <= slot_first(name_slot(k)),
    decreases n_records() - k,
{
    hide(one_d);
    lemma_name_there(p, k);
    if k + 1 < n_records() {
        lemma_name_high(p, k + 1);
        lemma_name_there(p, k + 1);
    }
}

/// **The name of record `k`** is the run's: one name a record, in order, each at a multiple of 256,
/// in room for just as many.
proof fn lemma_name_base<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        three_here(p) && k < n_records(),
    ensures
        p.lists.2[k as int].args.base[BufferId(source_buffer(k))] == slot_addr(
            slot_at(k, source_buffer(k)),
        ),
{
    hide(one_d);
    lemma_name_there(p, k);
    lemma_name_low(p, k);
    lemma_name_high(p, k);
}

/// **The arguments of record `k` are the example's**, if its staging slot and its outbox are, and
/// its counts.
pub proof fn lemma_args_are<B: Backend>(p: PathView<B, FillKernel>, k: nat)
    requires
        three_here(p) && k < n_records(),
        counts_known(p.lists.2[k as int].args, k) && (k > 0 ==> slots_known(
            p.lists.2[k as int].args,
            k,
        )),
        k > 0 ==> p.lists.2[k as int].args.ints[rows_param()] == n_rows(k),
    ensures
        p.lists.2[k as int].args == run_args(k),
{
    hide(one_d);
    let args = p.lists.2[k as int].args;
    assert(p.lists.2[k as int].plan == plan_of(k));
    lemma_run_args(k);
    assert forall|b: BufferId| b.0 < n_buffers(k) implies #[trigger] args.base[b] == slot_addr(
        slot_at(k, b.0),
    ) by {
        assert(BufferId(b.0) == b);
        if b.0 == SLOT {
            if k == 0 {
                lemma_slot_base(p, k);
            }
        } else if b.0 == source_buffer(k) {
            lemma_name_base(p, k);
        } else if b.0 != OUTBOX {
            lemma_at_home(p, k, b.0);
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
    assert(args.ints =~= run_args(k).ints) by {
        assert forall|x: ParamId|
            args.ints.dom().contains(x) == run_args(k).ints.dom().contains(x) by {
            lemma_row_count(p, k, x);
        }
        lemma_row_count(p, k, rows_param());
        assert forall|x: ParamId| #[trigger] args.ints.contains_key(x) implies args.ints[x]
            == run_args(k).ints[x] by {
            lemma_row_count(p, k, x);
            lemma_params(k);
        }
    }
    assert(args == run_args(k));
}

} // verus!
