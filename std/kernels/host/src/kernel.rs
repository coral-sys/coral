//! **The host kernels as the runner runs them** (`coral_runtime_plugin`'s `HostKernel`): a unit is
//! a `HostSliceUnit`; its contract is `host_slice_spec` of what the unit names; a run cuts the part
//! into the slot (`slice_into`), and a copy is the part that keeps all of one row. The plan's op
//! row says which cut (`row_cuts`). The recorded call is the contract's launch
//! (`lemma_host_received`), and a run meets the contract (`lemma_host_slice_meets`).
use crate::contract::{self, HostSliceUnit};
use crate::fill::fill_from;
use coral_plan_devices::contract_bytes::key::same_contract;
use coral_op_dense::copy::Slice;
use coral_op_dense::sections::SectionSlice;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{ContractData, FrameData};
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::At;
use coral_graph_ir::plugin::text::same_text;
use crate::slice::{slice_into, HostSlice};
use coral_runtime_plugin::plugin::backend::{
    Backend, DevRange, HostKernel, HostKernelIn, InvocationFrame,
};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_runtime_plugin::plugin::resolve::base_value;
use coral_spec::execution::memory::Args;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::meets::data::unit_spec,
    crate::meets::launch::{host_words, lemma_host_received, lemma_host_words_ok},
    crate::meets::{
        host_slice_body, host_slice_run, host_slice_spec, lemma_copy_bytes, lemma_host_slice_fits,
        lemma_host_slice_meets, lemma_host_slice_numbers, lemma_host_slice_one_item,
        lemma_one_format, lemma_run_intro, op_is_slice, part_of, run_words, HostSliceSpec,
    },
    crate::slice::{lemma_cuts_inside, lemma_slice_byte_in, slice_byte},
    coral_graph_ir::plugin::law::operator_semantics_of,
    coral_graph_ir::plugin::list::{ids_distinct, lemma_index_of_entry},
    coral_graph_ir::plugin::op::{acceptable, attr_words},
    coral_math::index::row,
    coral_op_dense::copy::columns_of,
    coral_op_dense::places::{by_row, lemma_by_row_ext, single},
    coral_op_dense::sections::{
        section_runs, section_slice_exact, section_start, section_taken, taken_runs, SectionRun,
    },
    coral_runtime_plugin::plugin::backend::{frame_args, SlotView},
    coral_spec::execution::kernel_contract::{
        meets, views_footprint, views_write_bytes, KernelContract, UnitEvent,
    },
    coral_spec::model::eval::{Sem, Tensor},
    coral_spec::execution::memory::*,
    coral_spec::execution::run::{dims_eval, received, slot_words_valid, Sent, SlotWord},
};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;

verus! {

/// The host kernel that cuts a slice, or, for a unit with no op, copies.
pub struct HostSliceKernel;

/// Unit `u`'s part is well formed ([`HostSlice::wf`]), and a copy keeps all of one row.
pub closed spec fn unit_ok(u: HostSliceUnit) -> bool {
    u.slice.wf() && (u.op is None ==> u.slice.is_copy())
}

/// **Unit `u` runs at `src` and `dst` under `args`**: its two buffers start there, the two ranges
/// are exactly the whole weight and the part, the part is well formed, and the two first bytes and
/// the part's length fit a word (the runner builds the args).
#[verifier::opaque]
pub open spec fn unit_binds(u: HostSliceUnit, args: Args, src: DevRange, dst: DevRange) -> bool {
    let us = unit_spec(u);
    &&& unit_ok(u)
    &&& args.base.contains_key(us.src) && args.base.contains_key(us.dst)
    &&& addr_plus(args.base[us.src], us.src_at as int) == src.addr()
    &&& addr_plus(args.base[us.dst], us.dst_at as int) == dst.addr()
    &&& src.len() == u.slice.src_len() && dst.len() == u.slice.len()
    &&& src.addr().offset < 0x1_0000_0000_0000_0000 && dst.addr().offset < 0x1_0000_0000_0000_0000
    &&& dst.len() < 0x8000_0000_0000_0000
}

/// **A run of unit `u` from `from` left the slot `after`**: when the unit and the sizes fit, byte
/// `y` of the slot is the source's byte `slice_byte(y)`.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
pub open spec fn unit_runs(u: HostSliceUnit, from: Seq<u8>, after: SlotView) -> bool {
    unit_ok(u) && from.len() == u.slice.src_len() && after.bytes.len() == u.slice.len() ==> forall|
        y: int,
    |
        0 <= y < u.slice.len() ==> #[trigger] after.bytes[y] == from[slice_byte(u.slice, y)]
}

/// The words the unit's call receives: the source's and the destination's first bytes, then a
/// slice's words and the unit's own, or a copy's byte count.
pub closed spec fn sent_words(u: HostSliceUnit, src: DevRange, dst: DevRange) -> Seq<SlotWord> {
    host_words(unit_spec(u), src.addr(), dst.addr())
}

/// The bytes of the whole array.
pub(crate) fn whole_len(s: &HostSlice) -> (n: Option<u64>)
    ensures
        n matches Some(v) ==> v == s.src_len(),
{
    proof {
        reveal(HostSlice::src_len);
    }
    (s.rows as u64).checked_mul(s.columns as u64)?.checked_mul(s.width as u64)
}

/// The bytes of the part, of which a row has `kept` elements.
pub(crate) fn part_len(s: &HostSlice, kept: usize) -> (n: Option<u64>)
    requires
        kept == s.kept(),
    ensures
        n matches Some(v) ==> v == s.len(),
{
    proof {
        reveal(HostSlice::len);
    }
    (s.rows as u64).checked_mul(kept as u64)?.checked_mul(s.width as u64)
}

/// The part is all of one row.
fn copies(s: &HostSlice) -> (r: bool)
    ensures
        r ==> s.is_copy(),
{
    if s.rows != 1 || s.runs.len() != 1 {
        return false;
    }
    let run = &s.runs[0];
    proof {
        reveal(HostSlice::is_copy);
        let whole = SectionRun { width: s.columns as nat, first: 0, count: s.columns as nat };
        if run.section == s.columns && run.first == 0 && run.count == s.columns {
            assert(s.cuts() =~= seq![whole]);
        }
    }
    run.section == s.columns && run.first == 0 && run.count == s.columns
}

/// The `len` bytes from byte `at` of buffer `b` at the record's arguments.
pub(crate) fn at_base(frame: &InvocationFrame, b: u64, at: u64, len: u64) -> (r: Option<DevRange>)
    ensures
        r matches Some(x) ==> {
            let args = frame_args(*frame);
            &&& args.base.contains_key(BufferId(b as nat)) && addr_plus(
                args.base[BufferId(b as nat)],
                at as int,
            ) == x.addr()
            &&& x.len() == len && x.addr().offset < 0x1_0000_0000_0000_0000
        },
{
    let (device, base) = base_value(frame.bases.as_slice(), b)?;
    let first = base.checked_add(at)?;
    Some(DevRange::new(device, first, len))
}

/// The whole weight's range and the part's, at the record's arguments. `None` when the unit does
/// not run there.
pub fn unit_ranges(u: &HostSliceUnit, frame: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>)
    ensures
        r matches Some((src, dst)) ==> unit_binds(*u, frame_args(*frame), src, dst),
{
    let s = &u.slice;
    let kept = match s.fits() {
        Ok(n) => n,
        Err(_) => return None,
    };
    if u.op.is_none() && !copies(s) {
        return None;
    }
    let from = whole_len(s)?;
    let part = part_len(s, kept)?;
    if part >= 0x8000_0000_0000_0000 {
        return None;
    }
    let src = at_base(frame, u.src.0.0, u.src.1, from)?;
    let dst = at_base(frame, u.dst.0.0, u.dst.1, part)?;
    proof {
        reveal(unit_binds);
        reveal(unit_spec);
    }
    Some((src, dst))
}

impl<B: Backend> HostKernel<B> for HostSliceKernel {
    type Unit = HostSliceUnit;

    open spec fn contract(&self, u: HostSliceUnit) -> KernelContract {
        host_slice_spec(unit_spec(u))
    }

    /// A slice unit is a guess read off the contract; `is_contract` decides.
    open spec fn from(&self, u: HostSliceUnit, k: KernelContract) -> bool {
        true
    }

    fn unit_of(&self, c: &ContractData, f: &FrameData) -> (r: Option<HostSliceUnit>) {
        contract::unit_of(c)
    }

    /// The kernel's own contract for `u`, built (`host_slice_contract`) and compared with `c`
    /// whole.
    fn is_contract(&self, u: &HostSliceUnit, c: &ContractData) -> (r: bool) {
        match contract::host_slice_contract(u) {
            Some(mine) => same_contract(&mine, c),
            None => false,
        }
    }

    open spec fn binds(&self, u: HostSliceUnit, args: Args, src: DevRange, dst: DevRange) -> bool {
        unit_binds(u, args, src, dst)
    }

    fn bind(&self, u: &HostSliceUnit, frame: &InvocationFrame) -> (r: Option<
        (DevRange, DevRange),
    >) {
        unit_ranges(u, frame)
    }

    open spec fn body(&self, u: HostSliceUnit, sem: Sem, m0: Mem, args: Args) -> IMap<
        (int, int),
        Tensor,
    > {
        host_slice_body(sem, unit_spec(u), m0, args)
    }

    open spec fn sent(&self, u: HostSliceUnit, src: DevRange, dst: DevRange) -> Seq<Sent> {
        seq![
            Sent {
                code: u.digest@,
                words: sent_words(u, src, dst),
                grid: seq![],
                block: seq![],
                comm: None,
            },
        ]
    }

    proof fn lemma_sent(&self, u: HostSliceUnit, args: Args, src: DevRange, dst: DevRange, m: Mem) {
        reveal(unit_spec);
        reveal(unit_binds);
        let us = unit_spec(u);
        assert forall|i: int| 0 <= i < us.more.len() implies #[trigger] us.more[i] <= u64::MAX by {
            assert(us.more[i] == u.more@[i] as nat);
        }
        lemma_host_received(us, args, m);
        lemma_host_words_ok(us, src.addr(), dst.addr());
        lemma_cuts_inside(u.slice);
        lemma_host_slice_fits(us, args, m);
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
    open spec fn runs(
        &self,
        u: HostSliceUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
    ) -> bool {
        unit_runs(u, from, after)
    }

    /// A slice's op row relates every weight to its cut (`op_is_slice`); a copy names no op.
    open spec fn means(&self, u: HostSliceUnit, sem: Sem) -> bool {
        op_is_slice(sem, unit_spec(u))
    }

    proof fn lemma_meets(
        &self,
        u: HostSliceUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
    ) {
        reveal(unit_spec);
        lemma_run_of(u, from, src, after, sem, ev);
        lemma_host_slice_meets(sem, unit_spec(u), ev);
    }

    /// Each element of the part is one of the weight's.
    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_numbers` takes them
    proof fn lemma_numbers(
        &self,
        u: HostSliceUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
        i: int,
    ) {
        reveal(unit_spec);
        lemma_run_of(u, from, src, after, sem, ev);
        lemma_host_slice_one_item(sem, unit_spec(u), ev);
        lemma_one_format(sem, unit_spec(u));
        lemma_host_slice_numbers(sem, unit_spec(u), ev);
    }

    /// The slice's one event has no integer assertions; its read view covers the whole weight and
    /// its write view is exactly the part, wherever the unit binds.
    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_fits` takes them
    proof fn lemma_fits(
        &self,
        u: HostSliceUnit,
        args: Args,
        src: DevRange,
        from: Seq<u8>,
        after: SlotView,
        m0: Mem,
    ) {
        lemma_unit_fits(u, args, src, after.range, m0);
    }

    /// The part, cut into the slot. The unit binds, so the part is well formed, the source is the
    /// whole weight and the slot's range is the part's length: the cut cannot fail.
    fn run(
        &self,
        b: &B,
        u: &HostSliceUnit,
        from: &LiveHostSlice<'_>,
        args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    ) {
        proof {
            reveal(unit_runs);
            reveal(unit_binds);
            reveal(unit_spec);
        }
        // The part is the source as it stands, so it goes into the slot without a list between the
        // two.
        if copies(&u.slice) {
            proof {
                lemma_copy_bytes(u.slice);
            }
            fill_from(dst, from);
            return;
        }
        let mut part: Vec<u8> = Vec::new();
        let cut = slice_into(&from.bytes(), &u.slice, &mut part);
        assert(cut is Ok && part@.len() == dst.now().bytes.len());
        dst.fill(part.as_slice());
    }
}

/// **What a unit reads and may write, wherever it binds**: its one event has no integer assertions,
/// its read view covers the whole weight and its write view is exactly the part. It says nothing of
/// the bytes, so it holds of a unit that makes them too.
pub proof fn lemma_unit_fits(u: HostSliceUnit, args: Args, src: DevRange, dst: DevRange, m0: Mem)
    requires
        unit_binds(u, args, src, dst),
    ensures
        ({
            let k = host_slice_spec(unit_spec(u));
            &&& k.events.len() == 1 && k.events[0].int_pre.len() == 0 && k.events[0].int_post.len()
                == 0
            &&& src.addrs().subset_of(views_footprint(m0, args, k.events[0].reads))
            &&& dst.addrs() == views_write_bytes(m0, args, k.events[0].writes)
        }),
{
    reveal(unit_spec);
    reveal(unit_binds);
    lemma_cuts_inside(u.slice);
    lemma_host_slice_fits(unit_spec(u), args, m0);
}

/// **The op row `id` with the words `w` is the cut `s`.** It is `coral/section-slice` with the
/// array's rows and columns and three words a section, or, for a row that is one section,
/// `coral/slice` with rows, columns, the first and the count.
#[verifier::opaque]
pub open spec fn row_cuts(s: HostSlice, id: Seq<char>, w: Seq<nat>) -> bool {
    let z = s.cuts();
    ||| id == SectionSlice::id() && w == seq![s.rows as nat, s.columns as nat] + run_words(z)
    ||| id == Slice::id() && z.len() == 1 && w == seq![
        s.rows as nat,
        s.columns as nat,
        z[0].first,
        z[0].count,
    ]
}

/// Whether the op row `row` is the cut `s`.
fn is_cut_row(s: &HostSlice, row: &RegisteredSpec) -> (r: bool)
    ensures
        r ==> row_cuts(*s, row.id@, attr_words(row.attributes@)),
{
    let w = row.attributes.as_slice();
    proof {
        reveal(row_cuts);
    }
    if w.len() < 4 || w[0] != s.rows as u64 || w[1] != s.columns as u64 {
        return false;
    }
    if w.len() == 4 {
        if s.runs.len() != 1 || !same_text(&row.id, Slice::id_exec()) {
            return false;
        }
        proof {
            if w@[2] == s.runs@[0].first && w@[3] == s.runs@[0].count {
                assert(attr_words(w@) =~= seq![
                    s.rows as nat,
                    s.columns as nat,
                    s.cuts()[0].first,
                    s.cuts()[0].count,
                ]);
            }
        }
        return w[2] == s.runs[0].first as u64 && w[3] == s.runs[0].count as u64;
    }
    same_text(&row.id, SectionSlice::id_exec()) && are_runs(s, w)
}

/// Whether the words `w`, behind rows and columns, are the sections of `s` and their runs.
#[allow(clippy::manual_is_multiple_of, reason = "Verus specifies %")]
fn are_runs(s: &HostSlice, w: &[u64]) -> (r: bool)
    requires
        w@.len() >= 2 && w@[0] == s.rows && w@[1] == s.columns,
    ensures
        r ==> attr_words(w@) == seq![s.rows as nat, s.columns as nat] + run_words(s.cuts()),
{
    let words = w.len();
    if (words - 2) / 3 != s.runs.len() || (words - 2) % 3 != 0 {
        return false;
    }
    let mut k: usize = 0;
    while k < s.runs.len()
        invariant
            k <= s.runs@.len(),
            words == w@.len() && words == 2 + 3 * s.runs@.len(),
            w@[0] == s.rows && w@[1] == s.columns,
            forall|i: int|
                0 <= i < k ==> w@[3 * i + 2] == (#[trigger] s.runs@[i]).section && w@[3 * i + 3]
                    == s.runs@[i].first && w@[3 * i + 4] == s.runs@[i].count,
        decreases s.runs@.len() - k,
    {
        let run = &s.runs[k];
        if w[3 * k + 2] != run.section as u64 || w[3 * k + 3] != run.first as u64 || w[3 * k + 4]
            != run.count as u64 {
            return false;
        }
        k += 1;
    }
    proof {
        lemma_words_are_runs(*s, w@);
    }
    true
}

/// Words that say section after section are the words of the sections.
proof fn lemma_words_are_runs(s: HostSlice, w: Seq<u64>)
    requires
        w.len() == 2 + 3 * s.runs@.len(),
        w[0] == s.rows && w[1] == s.columns,
        forall|i: int|
            0 <= i < s.runs@.len() ==> w[3 * i + 2] == (#[trigger] s.runs@[i]).section && w[3 * i
                + 3] == s.runs@[i].first && w[3 * i + 4] == s.runs@[i].count,
    ensures
        attr_words(w) == seq![s.rows as nat, s.columns as nat] + run_words(s.cuts()),
{
    reveal(run_words);
    let (a, b) = (attr_words(w), seq![s.rows as nat, s.columns as nat] + run_words(s.cuts()));
    assert forall|j: int| 0 <= j < a.len() implies a[j] == b[j] by {
        if j >= 2 {
            let i = (j - 2) / 3;
            assert(s.cuts()[i] == SectionRun {
                width: s.runs@[i].section as nat,
                first: s.runs@[i].first as nat,
                count: s.runs@[i].count as nat,
            });
        }
    }
    assert(a =~= b);
}

/// **A row that is the cut has the cut's value**, for every weight of the whole array's size.
proof fn lemma_row_value(s: HostSlice, id: Seq<char>, w: Seq<nat>, t: Tensor)
    requires
        s.wf(),
        row_cuts(s, id, w),
        t.len() == s.whole(),
    ensures
        id == SectionSlice::id() ==> acceptable::<SectionSlice>(w, seq![seq![t]], part_of(s, t)),
        id != SectionSlice::id() ==> id == Slice::id() && acceptable::<Slice>(
            w,
            seq![seq![t]],
            part_of(s, t),
        ),
{
    reveal(row_cuts);
    reveal(part_of);
    reveal(HostSlice::wf);
    reveal(single);
    let (z, ins) = (s.cuts(), seq![seq![t]]);
    assert(single(ins, 1));
    lemma_ids_apart();
    if id == SectionSlice::id() {
        reveal(section_slice_exact);
        reveal(run_words);
        assert(section_runs(w) =~= z);
    } else {
        lemma_one_section(s, t);
    }
}

/// The two ops have names of their own.
proof fn lemma_ids_apart()
    ensures
        Slice::id() != SectionSlice::id(),
{
    reveal_strlit("coral/slice");
    reveal_strlit("coral/section-slice");
    assert(Slice::id().len() != SectionSlice::id().len());
}

/// A row that is one section is cut as `coral/slice` cuts it.
proof fn lemma_one_section(s: HostSlice, t: Tensor)
    requires
        s.wf(),
        s.cuts().len() == 1,
        t.len() == s.whole(),
    ensures
        part_of(s, t) == by_row(
            s.rows as nat,
            s.cuts()[0].count,
            |r: nat| columns_of(row(t, s.columns as nat, r), s.cuts()[0].first, s.cuts()[0].count),
        ),
{
    reveal(part_of);
    let (z, cols) = (s.cuts(), s.columns as nat);
    let (f, g) = (
        |r: nat| taken_runs(z, row(t, cols, r), z.len()),
        |r: nat| columns_of(row(t, cols, r), z[0].first, z[0].count),
    );
    reveal_with_fuel(section_start, 2);
    reveal_with_fuel(section_taken, 2);
    reveal_with_fuel(taken_runs, 2);
    assert forall|r: nat| r < s.rows implies #[trigger] f(r) == g(r) by {
        assert(f(r) =~= g(r));
    }
    lemma_by_row_ext(s.rows as nat, z[0].count, f, g);
}

/// Under a policy whose row `op` is the unit's cut, the unit's op means it.
proof fn lemma_row_is_cut<O: At<Slice, I> + At<SectionSlice, J>, I, J>(
    ops: Seq<RegisteredSpec>,
    sem: Sem,
    u: HostSliceSpec,
)
    requires
        ids_distinct::<O>(),
        sem.policy == operator_semantics_of::<O>(ops),
        u.out_codec == u.codec,
        u.op matches Some(op) && op.0 < ops.len() && row_cuts(
            u.slice,
            ops[op.0 as int].id@,
            attr_words(ops[op.0 as int].attributes@),
        ),
    ensures
        op_is_slice(sem, u),
{
    reveal(operator_semantics_of);
    reveal(op_is_slice);
    let row = ops[u.op.unwrap().0 as int];
    <O as At<Slice, I>>::lemma_at();
    <O as At<SectionSlice, J>>::lemma_at();
    lemma_index_of_entry::<O>(<O as At<Slice, I>>::pos() as int);
    lemma_index_of_entry::<O>(<O as At<SectionSlice, J>>::pos() as int);
    if u.slice.wf() {
        assert forall|t: Tensor| t.len() == u.slice.whole() implies (sem.policy.rel)(
            u.op.unwrap(),
            seq![seq![t]],
            #[trigger] part_of(u.slice, t),
        ) by {
            lemma_row_value(u.slice, row.id@, attr_words(row.attributes@), t);
        }
    }
}

/// `I` and `J` say where the library's list of operators holds the two that cut a row: one run of
/// it, and one of each section.
impl<B: Backend, O: At<Slice, I> + At<SectionSlice, J>, C: CodecList, I, J> HostKernelIn<
    B,
    O,
    C,
    (I, J),
> for HostSliceKernel {
    fn means_by(&self, u: &HostSliceUnit, ops: &[RegisteredSpec], codecs: &[RegisteredSpec]) -> (r:
        bool) {
        proof {
            reveal(unit_spec);
        }
        if u.out_codec != u.codec {
            return false;
        }
        let op = match u.op {
            Some(op) => op,
            None => {
                proof {
                    reveal(op_is_slice);
                }
                return true;
            },
        };
        if op >= ops.len() as u64 || !is_cut_row(&u.slice, &ops[op as usize]) {
            return false;
        }
        proof {
            assert forall|sem: Sem|
                ids_distinct::<O>() && sem.policy == operator_semantics_of::<O>(
                    ops@,
                ) implies #[trigger] op_is_slice(sem, unit_spec(*u)) by {
                lemma_row_is_cut::<O, I, J>(ops@, sem, unit_spec(*u));
            }
        }
        true
    }
}

/// A unit that binds at the range `part` binds at any slot range of the part's first byte and
/// length, so `run` accepts that slot (the twin of planted control `mut-host-run-part-longer`, a
/// slot one byte longer, refused).
pub proof fn lemma_part_slot_binds(
    u: HostSliceUnit,
    args: Args,
    src: DevRange,
    part: DevRange,
    slot: DevRange,
)
    requires
        unit_binds(u, args, src, part),
        slot.addr() == part.addr(),
        slot.len() == part.len(),
    ensures
        unit_binds(u, args, src, slot),
{
    reveal(unit_binds);
}

/// **What the runner's event gives is a run of the unit**: the source and the slot hold `from` and
/// `after` at the unit's two first bytes, the slot's bytes are the part, and the event loaded and
/// stored only there.
proof fn lemma_run_of(
    u: HostSliceUnit,
    from: Seq<u8>,
    src: DevRange,
    after: SlotView,
    sem: Sem,
    ev: UnitEvent,
)
    requires
        unit_runs(u, from, after),
        unit_binds(u, ev.args, src, after.range),
        ev.events.len() == 1,
        holds_at(ev.events[0].m0, src@, from),
        holds_at(ev.events[0].m1, after.range@, after.bytes),
        ev.events[0].loads.subset_of(src.addrs()),
        ev.events[0].stores.subset_of(after.range.addrs()),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
        ev.body_values == host_slice_body(sem, unit_spec(u), ev.events[0].m0, ev.args),
    ensures
        host_slice_run(sem, unit_spec(u), ev),
        unit_ok(u),
{
    reveal(unit_spec);
    reveal(unit_binds);
    reveal(unit_runs);
    reveal(holds_at);
    assert(src.device() == src@.device() && src.base() == src@.base());
    assert(after.range.device() == after.range@.device() && after.range.base()
        == after.range@.base());
    let us = unit_spec(u);
    let s = u.slice;
    let (m0, m1) = (ev.events[0].m0, ev.events[0].m1);
    let (bs, bd) = (src.addr(), after.range.addr());
    assert(unit_ok(u) && from.len() == s.src_len() && after.bytes.len() == s.len());
    assert forall|i: int| 0 <= i < s.src_len() implies #[trigger] m0.bytes.contains_key(
        addr_plus(bs, i),
    ) && m0.bytes[addr_plus(bs, i)] == from[i] by {
        assert(addr_plus(bs, i) == Addr { device: src.device(), offset: src.base() + i });
        assert(m0.bytes[Addr { device: src.device(), offset: src.base() + i }] == from[i]);
    }
    assert forall|y: int| 0 <= y < s.len() implies #[trigger] m1.bytes.contains_key(
        addr_plus(bd, y),
    ) && m1.bytes[addr_plus(bd, y)] == m0.bytes[addr_plus(bs, slice_byte(s, y))] by {
        assert(addr_plus(bd, y) == Addr {
            device: after.range.device(),
            offset: after.range.base() + y,
        });
        assert(m1.bytes[Addr { device: after.range.device(), offset: after.range.base() + y }]
            == after.bytes[y]);
        lemma_slice_byte_in(s, y);
        assert(after.bytes[y] == from[slice_byte(s, y)]);
        let x = slice_byte(s, y);
        assert(addr_plus(bs, x) == Addr { device: src.device(), offset: src.base() + x });
        assert(m0.bytes[Addr { device: src.device(), offset: src.base() + x }] == from[x]);
    }
    lemma_run_intro(sem, us, ev);
}

} // verus!
