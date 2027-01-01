//! **What the uploads of the load plan state about integers holds for the zeros that they copy**
//! (`load_ints_ok`).
//!
//! An upload may state integer facts about its result. The plan verifier leaves these to the engine
//! (`copy::copies_ok`), since they are about bytes that the engine stages. For a step's block they
//! are checked before each record. The load plan has no such check, and its weights need none,
//! since they are not integers. But it also fills each page table from a block of zeros, and states
//! facts about the table there.
//!
//! So verified startup evaluates these facts once, at the parameters with which the load record
//! runs (`top_ints_of`). A copy that states an integer fact must copy a whole buffer. One unit must
//! fill that buffer, by copying another whole buffer into it and stating so, and that other buffer
//! must share no byte with a weight's file (`zero_filled`). Each fact of the copy must hold if both
//! of its buffers are zeros. Any other copy is refused, with the index of its unit.
//!
//! The path provides the other half: a host buffer of the load plan that has no weight's bytes gets
//! zeros.
use coral_runtime_table_checks::staged_facts::record_open::{check_fill_states, check_slot_whole};
use coral_plan_verifier::const_len::find_const_len;
use coral_runtime_table_checks::staged_facts::whole_write::{check_reads_whole, check_writes_whole};
use coral_runtime_table_checks::staged_facts::{facts_decided, FactScratch, StagedTable};
use coral_runtime_runner::loader::entry::ArrayLayout;
use coral_plan_ir::data::{AssertData, ContractData, DeploymentData, EventData, FrameData, ViewData};
use coral_plan_ir::facts::check_tiles_apart;
use coral_plan_ir::ids::BufferIx;
use coral_plan_verifier::only_upload::check_one_writer;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_table_checks::staged_facts::record_open::{fill_states, slot_whole},
    coral_plan_verifier::const_len::const_len,
    coral_runtime_table_checks::staged_facts::whole_write::{reads_whole, writes_whole},
    coral_plan_ir::bounds::input_bounds_ok,
    coral_plan_ir::place::tiles_apart,
    coral_spec::execution::run::staged_tables::only_upload_writes,
    coral_runtime_table_checks::staged_facts::{
        byte_in, fact_in, lemma_decided, params_are, staged_in, table_in,
    },
    crate::session::opened_ok::top_ints_of,
    crate::session::upload_checks::upload_checked,
    coral_runtime_plugin::plugin::backend::{lemma_holds_kept, DevRange},
    coral_spec::execution::kernel_contract::ints_hold,
    coral_spec::model::eval::no_codecs,
    coral_spec::execution::memory::{addr_plus, holds, same_outside, Addr, Args, BufferId, Mem},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;

verus! {

/// Why the integer facts of a copy of the load plan are refused.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LoadIntsCause {
    /// The copy has no contract, or does not copy one whole buffer to another.
    Shape,
    /// The content of the buffer that it copies is not known: another unit writes a byte of it, or
    /// the unit that fills it does not state that it copies another whole buffer there.
    Fill,
    /// That other buffer shares a byte with a weight's file.
    Weight,
    /// Some fact does not hold if the copied bytes are zeros, or zeros do not decide it.
    Fact,
}

/// The first `n` bytes of buffer `b` are zeros.
pub closed spec fn zeros_at(m: Mem, args: Args, b: BufferIx, n: int) -> bool {
    &&& args.base.contains_key(BufferId(b.0 as nat))
    &&& forall|i: int|
        0 <= i < n ==> byte_in(m, #[trigger] addr_plus(args.base[BufferId(b.0 as nat)], i), 0u8)
}

/// **Each of `facts` is about integers, and holds in every memory in which the first `n` bytes of
/// both buffers are zeros**, at the parameters `ints`.
#[verifier::opaque]
pub open spec fn hold_of_zeros(
    facts: Seq<AssertData>,
    ints: Seq<i64>,
    to: BufferIx,
    from: BufferIx,
    n: int,
) -> bool {
    &&& forall|i: int| 0 <= i < facts.len() ==> !(#[trigger] facts[i] is Stores)
    &&& forall|m: Mem, args: Args, i: int|
        0 <= i < facts.len() && params_are(ints, args) && zeros_at(m, args, to, n) && zeros_at(
            m,
            args,
            from,
            n,
        ) ==> #[trigger] fact_in(m, args, facts[i])
}

/// Event `e` is a copy (some launch of it has a peer) and states an integer fact about its result.
#[verifier::opaque]
pub open spec fn copy_states(e: EventData) -> bool {
    e.int_post@.len() > 0 && exists|l: int|
        0 <= l < e.launches@.len() && (#[trigger] e.launches@[l]).peer is Some
}

/// **Only unit `at.0` of plan `load` writes buffer `at.1`, and it writes all `n` bytes of it with
/// the words of buffer `at.2`**, which has the same length and shares no byte with a weight's file.
/// Bytes are compared here, not the indices of buffers, since a frame may give two buffers the same
/// bytes.
///
/// What a host kernel leaves in its slot is stated only by its contract, so without this condition
/// nothing would tie the copied bytes to the block of zeros.
#[verifier::opaque]
pub open spec fn zero_filled(
    d: DeploymentData,
    load: int,
    found: Seq<(usize, ArrayLayout)>,
    at: (int, BufferIx, BufferIx),
    n: int,
) -> bool {
    let (u, slot, inbox) = at;
    let f = d.plans@[load].frame;
    &&& only_upload_writes(d.den(), load as nat, u, 0, BufferId(slot.0 as nat))
    &&& fill_states(d, load, u, slot, inbox, n / 4) && n % 4
        == 0
    // The unit reads that same block, whole. Only the fact names the block, while the bytes known
    // to be zeros are those that the unit reads.
    &&& reads_whole(d.contracts@[d.plans@[load].units@[u].contract.0 as int], inbox, n)
    &&& slot_whole(d, load, u, slot, n) && const_len(f, inbox.0 as int, n)
    &&& tiles_apart(f.den(), BufferId(inbox.0 as nat), BufferId(slot.0 as nat))
    &&& forall|x: int|
        0 <= x < found.len() ==> tiles_apart(
            f.den(),
            BufferId(inbox.0 as nat),
            BufferId((#[trigger] found[x]).1.buffer as nat),
        )
}

/// Contract `k` copies the first `n` bytes of buffer `at.1` to buffer `at.0`. One unit fills `at.1`
/// from a block that is no weight (`zero_filled`), and each integer fact that `k` states holds for
/// zeros.
#[verifier::opaque]
pub open spec fn zeros_copied(
    d: DeploymentData,
    load: int,
    found: Seq<(usize, ArrayLayout)>,
    k: ContractData,
    at: (BufferIx, BufferIx),
    n: int,
) -> bool {
    let (p, to, from) = (d.plans@[load], at.0, at.1);
    &&& k.events@.len() == 1 && n >= 0 && writes_whole(k, to, n) && reads_whole(k, from, n)
        && const_len(p.frame, to.0 as int, n)
    &&& exists|u: int, inbox: BufferIx| #[trigger] zero_filled(d, load, found, (u, from, inbox), n)
    &&& hold_of_zeros(k.events@[0].int_post@, top_ints_of(p.frame), to, from, n)
}

/// **Each copy of plan `load` that states an integer fact copies zeros, and its facts hold for
/// them** (`zeros_copied`). `found` names the buffers that get the bytes of a weight.
#[verifier::opaque]
pub open spec fn load_ints_ok(
    d: DeploymentData,
    load: int,
    found: Seq<(usize, ArrayLayout)>,
) -> bool {
    let p = d.plans@[load];
    forall|u: int, j: int|
        0 <= u < p.units@.len() && 0 <= j
            < d.contracts@[p.units@[u].contract.0 as int].events@.len() && #[trigger] copy_states(
            d.contracts@[p.units@[u].contract.0 as int].events@[j],
        ) ==> exists|at: (BufferIx, BufferIx), n: int| #[trigger]
            zeros_copied(d, load, found, d.contracts@[p.units@[u].contract.0 as int], at, n)
}

/// **The upload's log entry is checked** (`upload_checks::upload_checked`) if the staged bytes are
/// zeros, the slot is the place of the source buffer, the destination is the place of the other
/// buffer, and the two share no byte. `held`: whatever the log left on the device before the
/// upload.
pub proof fn lemma_zeros_checked(
    k: ContractData,
    ints: Seq<i64>,
    at: (BufferIx, BufferIx),
    args: Args,
    ranges: (DevRange, DevRange),
    bytes: Seq<u8>,
    held: Mem,
)
    requires
        hold_of_zeros(k.events@[0].int_post@, ints, at.0, at.1, bytes.len() as int),
        params_are(ints, args),
        args.base.contains_key(BufferId(at.0.0 as nat)) && args.base[BufferId(at.0.0 as nat)]
            == ranges.0.addr(),
        args.base.contains_key(BufferId(at.1.0 as nat)) && args.base[BufferId(at.1.0 as nat)]
            == ranges.1.addr(),
        ranges.1.addrs().disjoint(ranges.0.addrs()),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0u8,
    ensures
        upload_checked(k.events@[0].den(), args, ranges.1, ranges.0, bytes, held),
{
    reveal(upload_checked);
    let (e, (dst, slot)) = (k.events@[0], ranges);
    assert forall|m0: Mem, m1: Mem|
        #![trigger ints_hold(e.den().int_pre, m0, args), ints_hold(e.den().int_post, m1, args)]
        ints_hold(e.den().int_pre, m0, args) && holds_at(m0, slot@, bytes) && same_outside(
            m0,
            m1,
            dst.addrs(),
        ) && holds_at(m1, dst@, bytes) implies ints_hold(e.den().int_post, m1, args) by {
        lemma_holds_kept(m0, m1, dst.addrs(), slot@, bytes);
        lemma_zeros_held(m1, args, at.0, dst, bytes);
        lemma_zeros_held(m1, args, at.1, slot, bytes);
        reveal(hold_of_zeros);
        reveal(EventData::den);
        reveal(AssertData::den);
        assert forall|i: int| 0 <= i < e.den().int_post.len() implies !(
        e.den().int_post[i] is Stores) && holds(
            no_codecs(),
            m1,
            args,
            IMap::empty(),
            #[trigger] e.den().int_post[i],
            IMap::empty(),
        ) by {
            assert(e.den().int_post[i] == e.int_post@[i].den());
            assert(fact_in(m1, args, e.int_post@[i]));
            reveal(fact_in);
        }
    }
}

/// If a range holds zeros, a buffer placed at that range holds zeros.
proof fn lemma_zeros_held(m: Mem, args: Args, b: BufferIx, at: DevRange, bytes: Seq<u8>)
    requires
        args.base.contains_key(BufferId(b.0 as nat)) && args.base[BufferId(b.0 as nat)]
            == at.addr(),
        holds_at(m, at@, bytes),
        forall|i: int| 0 <= i < bytes.len() ==> #[trigger] bytes[i] == 0u8,
    ensures
        zeros_at(m, args, b, bytes.len() as int),
{
    reveal(holds_at);
    assert(at.device() == at@.device() && at.base() == at@.base());
    assert forall|i: int| 0 <= i < bytes.len() implies byte_in(
        m,
        #[trigger] addr_plus(args.base[BufferId(b.0 as nat)], i),
        0u8,
    ) by {
        assert(m.bytes[Addr { device: at.device(), offset: at.base() + i }] == bytes[i]);
        assert(addr_plus(at.addr(), i) == Addr { device: at.device(), offset: at.base() + i });
    }
}

/// If both buffers hold zeros, memory agrees with the two staged tables.
proof fn lemma_zeros_staged(m: Mem, args: Args, ts: Seq<StagedTable>, n: int)
    requires
        ts.len() == 2,
        forall|t: int|
            0 <= t < 2 ==> (#[trigger] ts[t]).offset == 0 && ts[t].bytes@.len() == n && zeros_at(
                m,
                args,
                ts[t].buffer,
                n,
            ),
        forall|t: int, i: int| 0 <= t < 2 && 0 <= i < n ==> #[trigger] ts[t].bytes@[i] == 0u8,
    ensures
        staged_in(m, args, ts),
{
    reveal(staged_in);
    assert forall|t: int| 0 <= t < ts.len() implies table_in(m, args, #[trigger] ts[t]) by {
        reveal(table_in);
        let b = BufferId(ts[t].buffer.0 as nat);
        assert forall|i: int| 0 <= i < ts[t].bytes@.len() implies byte_in(
            m,
            addr_plus(args.base[b], ts[t].offset + i),
            #[trigger] ts[t].bytes@[i],
        ) by {
            assert(byte_in(m, addr_plus(args.base[b], i), 0u8));
        }
    }
}

/// Computes `top_ints_of`: the load record runs with these integers, and slots and captured frames
/// are measured with them.
pub(in crate::session) fn top_ints(f: &FrameData) -> (r: Vec<i64>)
    ensures
        r@ == top_ints_of(*f),
{
    let mut v: Vec<i64> = Vec::with_capacity(f.params.len());
    let mut i: usize = 0;
    while i < f.params.len()
        invariant
            i <= f.params@.len(),
            v@.len() == i,
            forall|j: int| 0 <= j < i ==> #[trigger] v@[j] == f.params@[j].1,
        decreases f.params@.len() - i,
    {
        v.push(f.params[i].1);
        i += 1;
    }
    assert(v@ =~= top_ints_of(*f));
    v
}

/// `n` zeros.
fn zeros(n: usize) -> (r: Vec<u8>)
    ensures
        r@.len() == n,
        forall|i: int| 0 <= i < n ==> #[trigger] r@[i] == 0u8,
{
    vec![0u8; n]
}

/// Decides `hold_of_zeros`. `false`: some fact does not hold for zeros, zeros do not decide it, or
/// it is not about integers.
fn check_zeros(facts: &[AssertData], ints: &[i64], to: BufferIx, from: BufferIx, n: usize) -> (r:
    bool)
    ensures
        r ==> hold_of_zeros(facts@, ints@, to, from, n as int),
{
    let block = zeros(n);
    let tables = [
        StagedTable { buffer: to, offset: 0, bytes: block.as_slice() },
        StagedTable { buffer: from, offset: 0, bytes: block.as_slice() },
    ];
    let before: [AssertData; 0] = [];
    let mut scratch = FactScratch::new();
    let d = match facts_decided(facts, &before, ints, &tables, &mut scratch) {
        Ok(d) => d,
        Err(_) => return false,
    };
    if !d.carried.is_empty() || !d.needs_proof.is_empty() {
        return false;
    }
    let mut i: usize = 0;
    while i < facts.len()
        invariant
            i <= facts@.len(),
            forall|j: int| 0 <= j < i ==> !(#[trigger] facts@[j] is Stores),
        decreases facts.len() - i,
    {
        if let AssertData::Stores { .. } = &facts[i] {
            return false;
        }
        i += 1;
    }
    proof {
        reveal(hold_of_zeros);
        assert forall|m: Mem, args: Args, i: int|
            0 <= i < facts@.len() && params_are(ints@, args) && zeros_at(m, args, to, n as int)
                && zeros_at(m, args, from, n as int) implies #[trigger] fact_in(
            m,
            args,
            facts@[i],
        ) by {
            lemma_zeros_staged(m, args, tables@, n as int);
            assert(!d.carried@.contains(i as usize) && !d.needs_proof@.contains(i as usize));
            lemma_decided(ints@, tables@, facts@[i], m, args);
        }
    }
    true
}

/// Decides `copy_states`.
fn states(e: &EventData) -> (r: bool)
    ensures
        r == copy_states(*e),
{
    proof {
        reveal(copy_states);
    }
    if e.int_post.is_empty() {
        return false;
    }
    let mut l: usize = 0;
    while l < e.launches.len()
        invariant
            l <= e.launches@.len(),
            e.int_post@.len() > 0,
            forall|l2: int| 0 <= l2 < l ==> (#[trigger] e.launches@[l2]).peer is None,
        decreases e.launches@.len() - l,
    {
        if e.launches[l].peer.is_some() {
            assert(e.launches@[l as int].peer is Some);
            proof {
                reveal(copy_states);
            }
            return true;
        }
        l += 1;
    }
    false
}

/// The buffer of the view's only cell, and the length in bytes: its only bound, at 4 bytes a word.
/// `None`: there is not exactly one view with one bound and one cell, or the length is negative or
/// above 1 GiB.
#[allow(clippy::manual_range_contains, reason = "Verus has no specification for RangeInclusive::contains")]
fn whole_of(vs: &[ViewData], written: bool) -> (r: Option<(BufferIx, usize)>) {
    if vs.len() != 1 || vs[0].bounds.len() != 1 {
        return None;
    }
    let cs = if written {
        vs[0].write_units.as_slice()
    } else {
        vs[0].cells.as_slice()
    };
    let n = vs[0].bounds[0].constant;
    if cs.len() != 1 || !(0 <= n && n <= 0x1000_0000) {
        return None;
    }
    Some((cs[0].buffer, 4 * n as usize))
}

/// Whether buffer `b` has the constant length of `n` bytes.
fn long_as(f: &FrameData, b: BufferIx, n: usize) -> (r: bool)
    ensures
        r ==> const_len(*f, b.0 as int, n as int),
{
    if b.0 >= f.buffers.len() as u64 {
        return false;
    }
    match find_const_len(f, b.0 as usize) {
        Some(m) => m == n,
        None => false,
    }
}

/// Checks `zero_filled` for buffer `slot`, with the unit that writes it and the buffer that this
/// unit reads. `Err` gives the cause.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn check_fill(
    d: &DeploymentData,
    q: usize,
    found: &[(usize, ArrayLayout)],
    slot: BufferIx,
    n: usize,
) -> (r: Result<(), LoadIntsCause>)
    requires
        input_bounds_ok(*d),
        q < d.plans@.len(),
    ensures
        r is Ok ==> exists|u: int, inbox: BufferIx| #[trigger]
            zero_filled(*d, q as int, found@, (u, slot, inbox), n as int),
{
    let p = &d.plans[q];
    if slot.0 >= p.frame.buffers.len() as u64 || n % 4 != 0 {
        return Err(LoadIntsCause::Fill);
    }
    let mut steps: u64 = 0;
    let u = match check_one_writer(d, q, slot.0 as usize, &mut steps) {
        Ok(Some((u, 0))) => u,
        _ => return Err(LoadIntsCause::Fill),
    };
    let c = p.units[u].contract.0;
    if c >= d.contracts.len() as u64 || d.contracts[c as usize].events.is_empty() {
        return Err(LoadIntsCause::Fill);
    }
    let inbox = match whole_of(d.contracts[c as usize].events[0].reads.as_slice(), false) {
        Some((b, _)) => b,
        None => return Err(LoadIntsCause::Fill),
    };
    if !check_fill_states(d, q, u, slot, inbox, (n / 4) as i64) {
        return Err(LoadIntsCause::Fill);
    }
    if check_slot_whole(d, q, u, slot, n).is_err() || !long_as(&p.frame, inbox, n)
        || !check_reads_whole(&d.contracts[c as usize], inbox, n) || !check_tiles_apart(
        &p.frame,
        inbox.0,
        slot.0,
    ) {
        return Err(LoadIntsCause::Fill);
    }
    let mut x: usize = 0;
    while x < found.len()
        invariant
            x <= found@.len(),
            forall|y: int|
                0 <= y < x ==> tiles_apart(
                    p.frame.den(),
                    BufferId(inbox.0 as nat),
                    BufferId((#[trigger] found@[y]).1.buffer as nat),
                ),
        decreases found@.len() - x,
    {
        if !check_tiles_apart(&p.frame, inbox.0, found[x].1.buffer) {
            return Err(LoadIntsCause::Weight);
        }
        x += 1;
    }
    assert(zero_filled(*d, q as int, found@, (u as int, slot, inbox), n as int)) by {
        reveal(zero_filled);
        assert(slot.0 as usize as nat == slot.0 as nat);
    }
    Ok(())
}

/// Checks `zeros_copied` for contract `k`, with the buffers that its views name.
fn check_copy(
    d: &DeploymentData,
    load: usize,
    found: &[(usize, ArrayLayout)],
    k: &ContractData,
    ints: &[i64],
) -> (r: Result<(), LoadIntsCause>)
    requires
        input_bounds_ok(*d),
        load < d.plans@.len(),
        ints@ == top_ints_of(d.plans@[load as int].frame),
    ensures
        r is Ok ==> exists|at: (BufferIx, BufferIx), n: int| #[trigger]
            zeros_copied(*d, load as int, found@, *k, at, n),
{
    if k.events.len() != 1 {
        return Err(LoadIntsCause::Shape);
    }
    let e = &k.events[0];
    let (to, n) = match whole_of(e.writes.as_slice(), true) {
        Some(x) => x,
        None => return Err(LoadIntsCause::Shape),
    };
    let (from, _) = match whole_of(e.reads.as_slice(), false) {
        Some(x) => x,
        None => return Err(LoadIntsCause::Shape),
    };
    if !check_writes_whole(k, to, n) || !check_reads_whole(k, from, n) || !long_as(
        &d.plans[load].frame,
        to,
        n,
    ) {
        return Err(LoadIntsCause::Shape);
    }
    check_fill(d, load, found, from, n)?;
    if !check_zeros(e.int_post.as_slice(), ints, to, from, n) {
        return Err(LoadIntsCause::Fact);
    }
    assert(zeros_copied(*d, load as int, found@, *k, (to, from), n as int)) by {
        reveal(zeros_copied);
    }
    Ok(())
}

/// **Decides `load_ints_ok`.** A refusal names the unit.
pub fn check_load_ints(d: &DeploymentData, load: usize, found: &[(usize, ArrayLayout)]) -> (r:
    Result<(), (usize, LoadIntsCause)>)
    requires
        input_bounds_ok(*d),
        load < d.plans@.len(),
    ensures
        r is Ok ==> load_ints_ok(*d, load as int, found@),
{
    let p = &d.plans[load];
    let ks = d.contracts.as_slice();
    let ints = top_ints(&p.frame);
    let mut u: usize = 0;
    while u < p.units.len()
        invariant
            input_bounds_ok(*d),
            load < d.plans@.len(),
            *p == d.plans@[load as int],
            u <= p.units@.len(),
            ks@ == d.contracts@,
            ints@ == top_ints_of(p.frame),
            forall|u2: int, j: int|
                0 <= u2 < u && 0 <= j < ks@[p.units@[u2].contract.0 as int].events@.len()
                    && #[trigger] copy_states(ks@[p.units@[u2].contract.0 as int].events@[j])
                    ==> exists|at: (BufferIx, BufferIx), n: int| #[trigger]
                    zeros_copied(
                        *d,
                        load as int,
                        found@,
                        ks@[p.units@[u2].contract.0 as int],
                        at,
                        n,
                    ),
        decreases p.units@.len() - u,
    {
        let c = p.units[u].contract.0;
        if c >= ks.len() as u64 {
            return Err((u, LoadIntsCause::Shape));
        }
        let k = &ks[c as usize];
        let mut j: usize = 0;
        let mut any = false;
        while j < k.events.len()
            invariant
                j <= k.events@.len(),
                !any ==> forall|j2: int| 0 <= j2 < j ==> !#[trigger] copy_states(k.events@[j2]),
            decreases k.events@.len() - j,
        {
            any = states(&k.events[j]) || any;
            j += 1;
        }
        if any {
            if let Err(e) = check_copy(d, load, found, k, ints.as_slice()) {
                return Err((u, e));
            }
        }
        u += 1;
    }
    proof {
        reveal(load_ints_ok);
    }
    Ok(())
}

} // verus!
