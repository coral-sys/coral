//! **The host kernel that cuts a weight of codes and scales** ([`HostScaledKernel`]): a GPU's part
//! of an FP8 weight, whose numbers share a scale by blocks. It fills the slot with the part's codes
//! and, behind them, the part's scales: two cuts, each by `slice_into`.
//!
//! A run leaves each number of the slot with the code and the scale that it has in the whole
//! (`crate::scaled`), for all bytes of the weight, so it is the same number in any format, and
//! meets the contract where the plan's operator is that cut (`meets::scaled`). A run of numbers
//! that begins or ends inside a block is no unit.
use crate::kernel::{at_base, HostSliceKernel};
use crate::meets::scaled::data::{scaled_bytes, scaled_contract, scaled_parts_of, ScaledParts};
use crate::slice::slice_into;
use coral_collections::pieces::BytePieces;
use coral_op_dense::copy::Slice;
use coral_op_dense::sections::SectionSlice;
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{ContractData, FrameData};
use coral_plan_ir::plugin::codec::CodecList;
use coral_graph_ir::plugin::op::At;
use coral_plan_devices::contract_bytes::key::same_contract;
use coral_runtime_plugin::plugin::backend::{
    Backend, DevRange, HostKernel, HostKernelIn, InvocationFrame,
};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_spec::execution::memory::Args;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::meets::data::unit_spec,
    crate::meets::launch::{host_words, lemma_host_received, lemma_host_words_ok},
    crate::meets::op_is_slice,
    crate::meets::scaled::{
        dst_first, host_scaled_body, host_scaled_run, host_scaled_spec, lemma_host_scaled_meets,
        lemma_host_scaled_numbers, lemma_scaled_fits, lemma_scaled_launch, moved, part_bytes,
        scaled_ok, src_first, whole_bytes,
    },
    crate::meets::scaled::data::parts_spec,
    crate::scaled::{cut_from, scales_cut},
    crate::slice::{lemma_slice_byte_in, slice_byte, HostSlice},
    coral_plan_ir::plugin::library::codecs_of,
    coral_graph_ir::plugin::law::operator_semantics_of,
    coral_graph_ir::plugin::list::ids_distinct,
    coral_runtime_plugin::plugin::backend::{frame_args, SlotView},
    coral_spec::execution::kernel_contract::{KernelContract, UnitEvent},
    coral_spec::model::eval::{Sem, Tensor},
    coral_spec::execution::host::holds_at,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::Sent,
};

verus! {

/// The host kernel that cuts codes and their scales.
pub struct HostScaledKernel;

/// A unit: a cut whose numbers fit each other.
pub struct ScaledUnit {
    parts: ScaledParts,
}

impl ScaledUnit {
    #[verifier::type_invariant]
    spec fn fits(self) -> bool {
        scaled_ok(parts_spec(self.parts))
    }

    /// The cuts that the unit names.
    pub closed spec fn named(self) -> ScaledParts {
        self.parts
    }
}

/// **Unit `u` runs at `src` and `dst` under `args`**: its numbers fit, its two buffers start there,
/// the ranges are the whole and the part with their scales, and the addresses and the part's bytes
/// fit a word.
#[verifier::opaque]
pub open spec fn scaled_binds(u: ScaledUnit, args: Args, src: DevRange, dst: DevRange) -> bool {
    let us = parts_spec(u.named());
    &&& scaled_ok(us)
    &&& args.base.contains_key(us.cut.src) && args.base.contains_key(us.cut.dst)
    &&& src_first(us, args) == src.addr() && dst_first(us, args) == dst.addr()
    &&& src.len() == whole_bytes(us) && dst.len() == part_bytes(us)
    &&& src.addr().offset < 0x1_0000_0000_0000_0000 && dst.addr().offset < 0x1_0000_0000_0000_0000
    &&& dst.len() < 0x8000_0000_0000_0000
}

/// **A run of unit `u` from `from` left the slot `after`**: when the unit and the sizes fit, the
/// slot's codes are the cut of the source's codes, and its scales the cut of the source's scales.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
pub open spec fn scaled_runs(u: ScaledUnit, from: Seq<u8>, after: SlotView) -> bool {
    let us = parts_spec(u.named());
    let (s, t) = (us.cut.slice, us.scales);
    scaled_ok(us) && from.len() == whole_bytes(us) && after.bytes.len() == part_bytes(us) ==> {
        &&& cut_from(
            s,
            from.subrange(0, s.src_len() as int),
            after.bytes.subrange(0, s.len() as int),
        )
        &&& cut_from(
            t,
            from.subrange(s.src_len() as int, from.len() as int),
            after.bytes.subrange(s.len() as int, after.bytes.len() as int),
        )
    }
}

/// The part of `src`: its codes, then its scales.
fn cut_both(p: &ScaledParts, src: &BytePieces<'_>) -> (r: Vec<u8>)
    requires
        scaled_ok(parts_spec(*p)),
        src@.len() == whole_bytes(parts_spec(*p)),
    ensures
        r@.len() == part_bytes(parts_spec(*p)),
        ({
            let (s, t) = (p.cut.slice, p.scales);
            &&& cut_from(s, src@.subrange(0, s.src_len() as int), r@.subrange(0, s.len() as int))
            &&& cut_from(
                t,
                src@.subrange(s.src_len() as int, src@.len() as int),
                r@.subrange(s.len() as int, r@.len() as int),
            )
        }),
{
    proof {
        reveal(unit_spec);
        reveal(scaled_ok);
        reveal(scales_cut);
        reveal(HostSlice::src_len);
    }
    let (s, t) = (&p.cut.slice, &p.scales);
    let all = src.len();
    proof {
        vstd::arithmetic::mul::lemma_mul_basics(s.whole() as int);
        assert(s.rows * s.columns == s.src_len() && s.src_len() <= all);
    }
    let codes = s.rows * s.columns;
    let (mut part, mut scales): (Vec<u8>, Vec<u8>) = (Vec::new(), Vec::new());
    // The scales stand behind the codes; in the files' order they lie in a place of their own.
    let halves = (src.part(0, codes), src.part(codes, all - codes));
    assert(halves.0 is Some && halves.1 is Some);
    if let (Some(numbers), Some(theirs)) = halves {
        let one = slice_into(&numbers, s, &mut part);
        let two = slice_into(&theirs, t, &mut scales);
        assert(one is Ok && two is Ok);
    }
    let ghost (c, q) = (part@, scales@);
    part.append(&mut scales);
    proof {
        reveal(cut_from);
        assert(part@.subrange(0, s.len() as int) =~= c);
        assert(part@.subrange(s.len() as int, part@.len() as int) =~= q);
    }
    part
}

impl<B: Backend> HostKernel<B> for HostScaledKernel {
    type Unit = ScaledUnit;

    open spec fn contract(&self, u: ScaledUnit) -> KernelContract {
        host_scaled_spec(parts_spec(u.named()))
    }

    /// A unit is a guess read off the contract; `is_contract` decides.
    open spec fn from(&self, u: ScaledUnit, k: KernelContract) -> bool {
        true
    }

    fn unit_of(&self, c: &ContractData, f: &FrameData) -> (r: Option<ScaledUnit>) {
        let parts = scaled_parts_of(c)?;
        Some(ScaledUnit { parts })
    }

    /// The kernel's own contract for `u`, built (`scaled_contract`) and compared with `c` whole.
    fn is_contract(&self, u: &ScaledUnit, c: &ContractData) -> (r: bool) {
        match scaled_contract(&u.parts) {
            Some(mine) => same_contract(&mine, c),
            None => false,
        }
    }

    open spec fn binds(&self, u: ScaledUnit, args: Args, src: DevRange, dst: DevRange) -> bool {
        scaled_binds(u, args, src, dst)
    }

    fn bind(&self, u: &ScaledUnit, frame: &InvocationFrame) -> (r: Option<(DevRange, DevRange)>) {
        proof {
            use_type_invariant(u);
            reveal(scaled_binds);
            reveal(unit_spec);
        }
        let (whole, part) = scaled_bytes(&u.parts)?;
        if part >= 0x8000_0000_0000_0000 {
            return None;
        }
        let cut = &u.parts.cut;
        let src = at_base(frame, cut.src.0.0, cut.src.1, whole)?;
        let dst = at_base(frame, cut.dst.0.0, cut.dst.1, part)?;
        Some((src, dst))
    }

    open spec fn body(&self, u: ScaledUnit, sem: Sem, m0: Mem, args: Args) -> IMap<
        (int, int),
        Tensor,
    > {
        host_scaled_body(sem, parts_spec(u.named()), m0, args)
    }

    open spec fn sent(&self, u: ScaledUnit, src: DevRange, dst: DevRange) -> Seq<Sent> {
        let cut = u.named().cut;
        seq![
            Sent {
                code: cut.digest@,
                words: host_words(unit_spec(cut), src.addr(), dst.addr()),
                grid: seq![],
                block: seq![],
                comm: None,
            },
        ]
    }

    proof fn lemma_sent(&self, u: ScaledUnit, args: Args, src: DevRange, dst: DevRange, m: Mem) {
        reveal(scaled_binds);
        reveal(unit_spec);
        reveal(scaled_ok);
        let us = parts_spec(u.named());
        assert forall|i: int| 0 <= i < us.cut.more.len() implies #[trigger] us.cut.more[i]
            <= u64::MAX by {
            assert(us.cut.more[i] == u.named().cut.more@[i] as nat);
        }
        lemma_scaled_launch(us);
        lemma_host_received(us.cut, args, m);
        lemma_host_words_ok(us.cut, src.addr(), dst.addr());
        lemma_scaled_fits(us, args, m);
        assert(dst.addrs() =~= byte_range(dst.addr(), dst.len() as nat));
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
    open spec fn runs(&self, u: ScaledUnit, from: Seq<u8>, src: DevRange, after: SlotView) -> bool {
        scaled_runs(u, from, after)
    }

    /// The op's row relates every weight to its cut, as a slice's does.
    open spec fn means(&self, u: ScaledUnit, sem: Sem) -> bool {
        op_is_slice(sem, unit_spec(u.named().cut))
    }

    proof fn lemma_meets(
        &self,
        u: ScaledUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
    ) {
        lemma_scaled_run_of(u, from, src, after, sem, ev);
        lemma_host_scaled_meets(sem, parts_spec(u.named()), ev);
    }

    /// Each number of the part is one of the weight's.
    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_numbers` takes them
    proof fn lemma_numbers(
        &self,
        u: ScaledUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
        sem: Sem,
        ev: UnitEvent,
        i: int,
    ) {
        lemma_scaled_run_of(u, from, src, after, sem, ev);
        lemma_host_scaled_meets(sem, parts_spec(u.named()), ev);
        lemma_host_scaled_numbers(sem, parts_spec(u.named()), ev);
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `lemma_fits` takes them
    proof fn lemma_fits(
        &self,
        u: ScaledUnit,
        args: Args,
        src: DevRange,
        from: Seq<u8>,
        after: SlotView,
        m0: Mem,
    ) {
        reveal(scaled_binds);
        reveal(scaled_ok);
        lemma_scaled_fits(parts_spec(u.named()), args, m0);
        assert(src.addrs() =~= byte_range(src.addr(), src.len() as nat));
        assert(after.range.addrs() =~= byte_range(after.range.addr(), after.range.len() as nat));
    }

    fn run(
        &self,
        b: &B,
        u: &ScaledUnit,
        from: &LiveHostSlice<'_>,
        args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    ) {
        proof {
            reveal(scaled_runs);
            reveal(scaled_binds);
            reveal(unit_spec);
        }
        let part = cut_both(&u.parts, &from.bytes());
        dst.fill(part.as_slice());
    }
}

/// Its operator is a slice's, so the slice's check of the plan's row decides.
impl<B: Backend, O: At<Slice, I> + At<SectionSlice, J>, C: CodecList, I, J> HostKernelIn<
    B,
    O,
    C,
    (I, J),
> for HostScaledKernel {
    fn means_by(&self, u: &ScaledUnit, ops: &[RegisteredSpec], codecs: &[RegisteredSpec]) -> (r:
        bool) {
        let r = <HostSliceKernel as HostKernelIn<B, O, C, (I, J)>>::means_by(
            &HostSliceKernel,
            &u.parts.cut,
            ops,
            codecs,
        );
        proof {
            if r && ids_distinct::<O>() {
                assert forall|sem: Sem|
                    sem.policy == operator_semantics_of::<O>(ops@) && sem.codecs == codecs_of::<C>(
                        codecs@,
                    ) implies #[trigger] op_is_slice(sem, unit_spec(u.parts.cut)) by {
                    assert(<HostSliceKernel as HostKernel<B>>::means(
                        &HostSliceKernel,
                        u.parts.cut,
                        sem,
                    ));
                }
            }
        }
        r
    }
}

/// **Bytes that hold a cut were moved by it.** Memory `m.0` holds `bytes.0` at `at.0`, and `m.1`
/// holds `bytes.1` at `at.1`. The cut's array is `lo.0..hi.0` of the first, and its part is
/// `lo.1..hi.1` of the second.
// verus-lint: allow(bytes): the source is host bytes
proof fn lemma_moved_from(
    m: (Mem, Mem),
    at: (Addr, Addr),
    s: HostSlice,
    bytes: (Seq<u8>, Seq<u8>),
    lo: (int, int),
    hi: (int, int),
)
    requires
        s.wf(),
        0 <= lo.0 && lo.0 + s.src_len() == hi.0 && hi.0 <= bytes.0.len(),
        0 <= lo.1 && lo.1 + s.len() == hi.1 && hi.1 <= bytes.1.len(),
        cut_from(s, bytes.0.subrange(lo.0, hi.0), bytes.1.subrange(lo.1, hi.1)),
        forall|i: int|
            0 <= i < bytes.0.len() ==> #[trigger] m.0.bytes.contains_key(addr_plus(at.0, i))
                && m.0.bytes[addr_plus(at.0, i)] == bytes.0[i],
        forall|y: int|
            0 <= y < bytes.1.len() ==> #[trigger] m.1.bytes.contains_key(addr_plus(at.1, y))
                && m.1.bytes[addr_plus(at.1, y)] == bytes.1[y],
    ensures
        moved(m.0, m.1, addr_plus(at.0, lo.0), addr_plus(at.1, lo.1), s),
{
    reveal(moved);
    reveal(cut_from);
    let (a, d) = (addr_plus(at.0, lo.0), addr_plus(at.1, lo.1));
    assert forall|i: int| 0 <= i < s.src_len() implies #[trigger] m.0.bytes.contains_key(
        addr_plus(a, i),
    ) by {
        assert(addr_plus(a, i) == addr_plus(at.0, lo.0 + i));
    }
    assert forall|y: int| 0 <= y < s.len() implies #[trigger] m.1.bytes.contains_key(
        addr_plus(d, y),
    ) && m.1.bytes[addr_plus(d, y)] == m.0.bytes[addr_plus(a, slice_byte(s, y))] by {
        lemma_slice_byte_in(s, y);
        let x = slice_byte(s, y);
        assert(addr_plus(d, y) == addr_plus(at.1, lo.1 + y));
        assert(addr_plus(a, x) == addr_plus(at.0, lo.0 + x));
        assert(m.1.bytes.contains_key(addr_plus(at.1, lo.1 + y)));
        assert(m.0.bytes.contains_key(addr_plus(at.0, lo.0 + x)));
        assert(bytes.1.subrange(lo.1, hi.1)[y] == bytes.0.subrange(lo.0, hi.0)[x]);
    }
}

/// **What the runner's event gives is a run of the unit**: the source and the slot hold `from` and
/// `after` at the unit's two first bytes, and the event loaded and stored only there.
proof fn lemma_scaled_run_of(
    u: ScaledUnit,
    from: Seq<u8>,
    src: DevRange,
    after: SlotView,
    sem: Sem,
    ev: UnitEvent,
)
    requires
        scaled_runs(u, from, after),
        scaled_binds(u, ev.args, src, after.range),
        ev.events.len() == 1,
        holds_at(ev.events[0].m0, src@, from),
        holds_at(ev.events[0].m1, after.range@, after.bytes),
        ev.events[0].loads.subset_of(src.addrs()),
        ev.events[0].stores.subset_of(after.range.addrs()),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
        ev.body_values == host_scaled_body(sem, parts_spec(u.named()), ev.events[0].m0, ev.args),
    ensures
        host_scaled_run(sem, parts_spec(u.named()), ev),
        scaled_ok(parts_spec(u.named())),
{
    reveal(scaled_binds);
    reveal(scaled_runs);
    reveal(host_scaled_run);
    reveal(holds_at);
    let us = parts_spec(u.named());
    let (s, t) = (us.cut.slice, us.scales);
    let (m0, m1) = (ev.events[0].m0, ev.events[0].m1);
    let (a, d) = (src.addr(), after.range.addr());
    assert(s.wf() && t.wf()) by {
        reveal(scaled_ok);
        reveal(scales_cut);
    }
    assert(src.device() == src@.device() && src.base() == src@.base());
    assert(after.range.device() == after.range@.device() && after.range.base()
        == after.range@.base());
    assert forall|i: int| 0 <= i < from.len() implies #[trigger] m0.bytes.contains_key(
        addr_plus(a, i),
    ) && m0.bytes[addr_plus(a, i)] == from[i] by {
        assert(addr_plus(a, i) == Addr { device: src.device(), offset: src.base() + i });
        assert(m0.bytes[Addr { device: src.device(), offset: src.base() + i }] == from[i]);
    }
    assert forall|y: int| 0 <= y < after.bytes.len() implies #[trigger] m1.bytes.contains_key(
        addr_plus(d, y),
    ) && m1.bytes[addr_plus(d, y)] == after.bytes[y] by {
        assert(addr_plus(d, y) == Addr {
            device: after.range.device(),
            offset: after.range.base() + y,
        });
        assert(m1.bytes[Addr { device: after.range.device(), offset: after.range.base() + y }]
            == after.bytes[y]);
    }
    let bytes = (from, after.bytes);
    lemma_moved_from((m0, m1), (a, d), s, bytes, (0, 0), (s.src_len() as int, s.len() as int));
    lemma_moved_from(
        (m0, m1),
        (a, d),
        t,
        bytes,
        (s.src_len() as int, s.len() as int),
        (from.len() as int, after.bytes.len() as int),
    );
    assert(addr_plus(a, 0) == a && addr_plus(d, 0) == d);
    assert(src.addrs() =~= byte_range(a, whole_bytes(us)));
    assert(after.range.addrs() =~= byte_range(d, part_bytes(us)));
}

} // verus!
#[cfg(test)]
mod tests;
