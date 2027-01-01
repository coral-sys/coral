//! **The host kernel that makes bytes** ([`HostFp4Kernel`]): what a GPU's FP4 product reads of its
//! experts, from the checkpoint's own bytes. It lays the codes in tiles (`coral/fp4-tiles`) and the
//! scales in the card's order, less by one number (`coral/fp4-scales`).
//!
//! A unit is a slice's: a run of whole matrices, a byte an element. Its launch says, behind the
//! slice's words, how each matrix is made. So it has the slice's contract but for the operator of
//! its body, and touches what a slice touches. A run leaves in the slot the operator's value on the
//! weight's bytes, for every byte that they may have (`made_runs`). It meets the contract where the
//! plan's operator is that one, the format of what is written reads a byte as its own number, and
//! the weight's reads it as that or as none (`made_means`).
use crate::contract::{self, HostSliceUnit};
use crate::kernel::unit_ranges;
#[cfg(verus_keep_ghost)]
use crate::kernel::{sent_words, unit_binds, HostSliceKernel};
use coral_format_tensor::bounded::U8Within;
use coral_format_tensor::place::FormatAt;
use coral_op_quant::experts::SCALES;
use coral_op_quant::humming::card_scales::Fp4Scales;
use coral_op_quant::humming::tiled::Fp4Tiles;
use coral_op_quant::humming::written::{card_scales_in_place, tiles_in_place};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{ContractData, FrameData};
use coral_plan_ir::plugin::codec::{CodecList, NumberFormat};
use coral_graph_ir::plugin::list::Named;
use coral_graph_ir::plugin::op::{At, Holds, OpSpec, PlaceIn};
use coral_graph_ir::plugin::text::same_text;
use coral_plan_devices::contract_bytes::key::same_contract;
use coral_collections::parts::{FillWhole, PartRunner};
use coral_collections::pieces::BytePieces;
use coral_runtime_plugin::plugin::backend::{
    Backend, DevRange, HostKernel, HostKernelIn, InvocationFrame,
};
use coral_runtime_plugin::plugin::fill::FillSlot;
use coral_runtime_plugin::plugin::host_sources::LiveHostSlice;
use coral_spec::execution::memory::Args;
use coral_spec::model::value::WordKindData;
use core::marker::PhantomData;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    crate::meets::data::unit_spec,
    crate::meets::made::{
        host_made_body, host_made_run, lemma_host_made_meets, lemma_host_made_numbers,
        lemma_made_intro, lemma_made_sizes, made_ok, made_value, matrix_bytes, one_scales_row,
        lemma_between_made, lemma_between_or_none, op_makes, reads_between, reads_bytes,
        reads_bytes_or_none, reads_made,
    },
    crate::meets::{host_slice_spec, lemma_touched_intro, HostSliceSpec},
    crate::slice::HostSlice,
    coral_format_tensor::bounded::u8_within,
    coral_math::index::lemma_split_digits,
    coral_op_quant::humming::card_scales::card_scales_fit,
    coral_op_quant::humming::tiled::tiles_fit,
    coral_op_quant::humming::written::numbers,
    coral_graph_ir::plugin::law::operator_semantics_of,
    coral_plan_ir::plugin::codec::CodecSpec,
    coral_plan_ir::plugin::library::codecs_of,
    coral_graph_ir::plugin::list::{ids_distinct, lemma_index_of_entry},
    coral_graph_ir::plugin::op::{acceptable, attr_words},
    coral_runtime_plugin::plugin::backend::{frame_args, SlotView},
    coral_spec::execution::kernel_contract::{KernelContract, UnitEvent},
    coral_spec::model::eval::{CodecId, Scalar, Sem, Tensor},
    coral_spec::execution::host::holds_at,
    coral_spec::execution::memory::*,
    coral_spec::execution::run::Sent,
};

verus! {

/// The host kernel that makes bytes. `H` finds the two operators in the library's list by their
/// types ([`Holds`]), and `N` the number format of a file's scales in its list of formats: a
/// library without them does not compile with it.
pub struct HostFp4Kernel<H, N>(pub PhantomData<(H, N)>);

/// Unit `u` runs at `src` and `dst` as a slice does, and its words say how whole matrices are made.
#[verifier::opaque]
pub open spec fn made_binds(u: HostSliceUnit, args: Args, src: DevRange, dst: DevRange) -> bool {
    unit_binds(u, args, src, dst) && made_ok(attr_words(u.more@), u.slice)
}

/// **A run of unit `u` from `from` left the slot `after`**: when the unit and the sizes fit, the
/// slot's bytes are what the kernel makes of the source's.
#[verifier::opaque]
// verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
pub open spec fn made_runs(u: HostSliceUnit, from: Seq<u8>, after: SlotView) -> bool {
    made_ok(attr_words(u.more@), u.slice) && from.len() == u.slice.src_len() && after.bytes.len()
        == u.slice.len() ==> numbers(after.bytes) == made_value(
        attr_words(u.more@),
        u.slice,
        numbers(from),
    )
}

/// What unit `u` needs of the plan: its operator means what the kernel makes, the number format of
/// the weight reads a byte as its own number or as none, and that of the part reads what the kernel
/// makes as its own number.
// verus-lint: allow(no-new-open-spec): three conditions, each opaque
pub open spec fn made_means(u: HostSliceUnit, sem: Sem) -> bool {
    op_makes(sem, unit_spec(u)) && reads_bytes_or_none(sem, unit_spec(u).codec) && reads_made(
        sem,
        unit_spec(u),
    )
}

/// Whether the words of `u` say how whole matrices are made.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn makes_whole(u: &HostSliceUnit) -> (r: bool)
    ensures
        r ==> made_ok(attr_words(u.more@), u.slice),
{
    proof {
        reveal(made_ok);
    }
    let (s, w) = (&u.slice, &u.more);
    if s.fits().is_err() || s.rows != 1 || s.width != 1 || s.runs.len() != 1 {
        return false;
    }
    let one = if w.len() == 3 && w[0] == 0 {
        if w[1] == 0 || w[2] == 0 || w[1] % 64 != 0 || w[2] % 64 != 0 {
            return false;
        }
        match w[1].checked_mul(w[2]) {
            Some(codes) => codes / 2,
            None => return false,
        }
    } else if w.len() == 4 && w[0] == 1 {
        // The operator's own check, so that what it asks of a shift stands in one place.
        let row = vec![w[1], w[2], 1, 0, 1, w[3]];
        proof {
            assert(attr_words(row@) =~= one_scales_row(attr_words(w@)));
        }
        if Fp4Scales::check(&row).is_none() {
            return false;
        }
        match w[1].checked_mul(w[2]) {
            Some(scales) => scales,
            None => return false,
        }
    } else {
        return false;
    };
    let run = &s.runs[0];
    one >= 1 && run.first as u64 % one == 0 && run.count as u64 % one == 0
}

/// What unit `unit` makes of the bytes `src` of the whole weight.
struct Making<'a> {
    unit: &'a HostSliceUnit,
    src: BytePieces<'a>,
}

impl FillWhole for Making<'_> {
    closed spec fn takes(&self, len: int) -> bool {
        let (words, s) = (attr_words(self.unit.more@), self.unit.slice);
        made_ok(words, s) && self.src@.len() == s.src_len() && len == s.len() && len
            < 0x8000_0000_0000_0000
    }

    // verus-lint: allow(bytes): a host buffer
    closed spec fn made(&self, bytes: Seq<u8>) -> bool {
        numbers(bytes) == made_value(
            attr_words(self.unit.more@),
            self.unit.slice,
            numbers(self.src@),
        )
    }

    fn make<S: PartRunner>(&self, out: &mut [u8]) {
        let (u, src) = (self.unit, self.src);
        let ghost words = attr_words(u.more@);
        proof {
            lemma_made_sizes(words, u.slice, numbers(src@));
            reveal(made_value);
            reveal(made_ok);
            assert forall|i: int| 0 <= i < u.more@.len() implies words[i] == u.more@[i] as nat by {}
        }
        let (w, run) = (&u.more, &u.slice.runs[0]);
        let first = run.first as u64;
        let made = if w[0] == 0 {
            proof {
                coral_op_quant::humming::tiles::lemma_whole(words[1], words[2]);
                lemma_one_fits(words, u.slice);
            }
            let one = w[1] * w[2] / 2;
            tiles_in_place::<S>(&src, w[1], w[2], first / one, run.count as u64 / one, out)
        } else {
            proof {
                lemma_one_fits(words, u.slice);
            }
            let one = w[1] * w[2];
            card_scales_in_place::<S>(
                &src,
                w[1],
                w[2],
                first / one,
                run.count as u64 / one,
                w[3],
                out,
            )
        };
        assert(made is Some);
    }
}

/// The sizes of one matrix fit a machine word, because a part holds at least one whole matrix.
proof fn lemma_one_fits(made: Seq<nat>, s: HostSlice)
    requires
        made_ok(made, s),
        s.len() < 0x8000_0000_0000_0000,
    ensures
        1 <= matrix_bytes(made) <= s.len(),
        made[1] * made[2] <= u64::MAX,
{
    lemma_made_sizes(made, s, Seq::empty());
    reveal(made_ok);
    let (one, count) = (matrix_bytes(made), s.cuts()[0].count);
    vstd::arithmetic::mul::lemma_mul_inequality(1, (count / one) as int, one as int);
}

impl<B: Backend, H: Send + Sync + 'static, N: Send + Sync + 'static> HostKernel<
    B,
> for HostFp4Kernel<H, N> {
    type Unit = HostSliceUnit;

    open spec fn contract(&self, u: HostSliceUnit) -> KernelContract {
        host_slice_spec(unit_spec(u))
    }

    /// A unit is a guess read off the contract; `is_contract` decides.
    open spec fn from(&self, u: HostSliceUnit, k: KernelContract) -> bool {
        true
    }

    fn unit_of(&self, c: &ContractData, f: &FrameData) -> (r: Option<HostSliceUnit>) {
        contract::made_unit_of(c)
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
        made_binds(u, args, src, dst)
    }

    fn bind(&self, u: &HostSliceUnit, frame: &InvocationFrame) -> (r: Option<
        (DevRange, DevRange),
    >) {
        if !makes_whole(u) {
            return None;
        }
        proof {
            reveal(made_binds);
        }
        unit_ranges(u, frame)
    }

    open spec fn body(&self, u: HostSliceUnit, sem: Sem, m0: Mem, args: Args) -> IMap<
        (int, int),
        Tensor,
    > {
        host_made_body(sem, unit_spec(u), m0, args)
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
        reveal(made_binds);
        <HostSliceKernel as HostKernel<B>>::lemma_sent(&HostSliceKernel, u, args, src, dst, m);
    }

    // verus-lint: allow(bytes): the source is host bytes, as the trait's `runs` takes them
    open spec fn runs(
        &self,
        u: HostSliceUnit,
        from: Seq<u8>,
        src: DevRange,
        after: SlotView,
    ) -> bool {
        made_runs(u, from, after)
    }

    open spec fn means(&self, u: HostSliceUnit, sem: Sem) -> bool {
        made_means(u, sem)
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
        lemma_made_run_of(u, from, src, after, sem, ev);
        lemma_host_made_meets(sem, unit_spec(u), ev);
    }

    /// A byte is a number.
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
        lemma_made_run_of(u, from, src, after, sem, ev);
        lemma_host_made_meets(sem, unit_spec(u), ev);
        lemma_host_made_numbers(sem, unit_spec(u), ev);
    }

    /// It touches what a slice touches, whatever it makes.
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
        reveal(made_binds);
        crate::kernel::lemma_unit_fits(u, args, src, after.range, m0);
    }

    fn run(
        &self,
        b: &B,
        u: &HostSliceUnit,
        from: &LiveHostSlice<'_>,
        args: Ghost<Args>,
        dst: FillSlot<'_, B>,
    ) {
        proof {
            reveal(made_runs);
            reveal(made_binds);
            reveal(unit_binds);
        }
        proof {
            lemma_made_sizes(attr_words(u.more@), u.slice, numbers(from@));
            reveal(made_ok);
        }
        dst.fill_by(u.slice.runs[0].count, &Making { unit: u, src: from.bytes() });
    }
}

/// **What the runner's event gives is a run of the unit**: the source and the slot hold `from` and
/// `after` at the unit's two first bytes, and the event loaded and stored only there.
proof fn lemma_made_run_of(
    u: HostSliceUnit,
    from: Seq<u8>,
    src: DevRange,
    after: SlotView,
    sem: Sem,
    ev: UnitEvent,
)
    requires
        made_runs(u, from, after),
        made_binds(u, ev.args, src, after.range),
        ev.events.len() == 1,
        holds_at(ev.events[0].m0, src@, from),
        holds_at(ev.events[0].m1, after.range@, after.bytes),
        ev.events[0].loads.subset_of(src.addrs()),
        ev.events[0].stores.subset_of(after.range.addrs()),
        same_outside(ev.events[0].m0, ev.events[0].m1, ev.events[0].stores),
        ev.body_values == host_made_body(sem, unit_spec(u), ev.events[0].m0, ev.args),
    ensures
        host_made_run(sem, unit_spec(u), ev),
        made_ok(unit_spec(u).more, unit_spec(u).slice),
{
    reveal(made_binds);
    reveal(unit_binds);
    reveal(unit_spec);
    reveal(made_runs);
    reveal(holds_at);
    let us = unit_spec(u);
    let s = u.slice;
    let (m0, m1) = (ev.events[0].m0, ev.events[0].m1);
    let (bs, bd) = (src.addr(), after.range.addr());
    lemma_made_sizes(us.more, s, numbers(from));
    assert(src.device() == src@.device() && src.base() == src@.base());
    assert(after.range.device() == after.range@.device() && after.range.base()
        == after.range@.base());
    assert(from.len() == s.src_len() && after.bytes.len() == s.len());
    assert forall|i: int| 0 <= i < s.src_len() implies #[trigger] m0.bytes.contains_key(
        addr_plus(bs, i),
    ) && m0.bytes[addr_plus(bs, i)] == from[i] by {
        assert(addr_plus(bs, i) == Addr { device: src.device(), offset: src.base() + i });
        assert(m0.bytes[Addr { device: src.device(), offset: src.base() + i }] == from[i]);
    }
    assert forall|y: int| 0 <= y < s.len() implies #[trigger] m1.bytes.contains_key(
        addr_plus(bd, y),
    ) && m1.bytes[addr_plus(bd, y)] == after.bytes[y] by {
        assert(addr_plus(bd, y) == Addr {
            device: after.range.device(),
            offset: after.range.base() + y,
        });
        assert(m1.bytes[Addr { device: after.range.device(), offset: after.range.base() + y }]
            == after.bytes[y]);
    }
    lemma_touched_intro(us, ev);
    lemma_made_intro(sem, us, ev, from, after.bytes);
}

// ---------------------------------------------------------------- The plan's op row
/// **The op row `id` with the words `w` is what unit words `made` make of the run `s`.**
#[verifier::opaque]
pub open spec fn row_makes(made: Seq<nat>, s: HostSlice, id: Seq<char>, w: Seq<nat>) -> bool {
    let (one, run) = (matrix_bytes(made), s.cuts()[0]);
    &&& (made[0] == 0 && id == Fp4Tiles::id() && w.len() == 5) || (made[0] == 1 && id
        == Fp4Scales::id() && w.len() == 6 && w[5] == made[3])
    &&& w[0] == made[1] && w[1] == made[2]
    &&& w[2] * one == s.columns && w[3] * one == run.first && w[4] * one == run.count
}

/// Whether the op row `row` is what unit `u` makes.
pub fn is_made_row(u: &HostSliceUnit, row: &RegisteredSpec) -> (r: bool)
    ensures
        r ==> made_ok(attr_words(u.more@), u.slice) && row_makes(
            attr_words(u.more@),
            u.slice,
            row.id@,
            attr_words(row.attributes@),
        ),
{
    if !makes_whole(u) {
        return false;
    }
    proof {
        reveal(row_makes);
        reveal(made_ok);
    }
    let (m, w, run) = (&u.more, &row.attributes, &u.slice.runs[0]);
    let known = if m[0] == 0 {
        w.len() == 5 && same_text(&row.id, Fp4Tiles::id_exec())
    } else {
        w.len() == 6 && same_text(&row.id, Fp4Scales::id_exec()) && w[5] == m[3]
    };
    if !known || w[0] != m[1] || w[1] != m[2] {
        return false;
    }
    let one = match m[1].checked_mul(m[2]) {
        Some(numbers) => if m[0] == 0 {
            numbers / 2
        } else {
            numbers
        },
        None => return false,
    };
    w[2].checked_mul(one) == Some(u.slice.columns as u64) && w[3].checked_mul(one) == Some(
        run.first as u64,
    ) && w[4].checked_mul(one) == Some(run.count as u64)
}

/// **Such a row has the value that the kernel makes**, for every weight of its size.
proof fn lemma_row_makes(made: Seq<nat>, s: HostSlice, id: Seq<char>, w: Seq<nat>, t: Tensor)
    requires
        made_ok(made, s),
        row_makes(made, s, id, w),
        t.len() == s.whole(),
    ensures
        made[0] == 0 ==> id == Fp4Tiles::id() && acceptable::<Fp4Tiles>(
            w,
            seq![seq![t]],
            made_value(made, s, t),
        ),
        made[0] != 0 ==> id == Fp4Scales::id() && acceptable::<Fp4Scales>(
            w,
            seq![seq![t]],
            made_value(made, s, t),
        ),
{
    reveal(row_makes);
    reveal(made_ok);
    reveal(made_value);
    lemma_made_sizes(made, s, t);
    let one = matrix_bytes(made);
    lemma_split_digits(w[3], 0, one);
    lemma_split_digits(w[4], 0, one);
    if made[0] == 0 {
        reveal(tiles_fit);
    } else {
        reveal(card_scales_fit);
    }
}

/// Under a policy whose row `op` is what the unit makes, the unit's op means it.
pub proof fn lemma_row_is_made<O: At<Fp4Tiles, I> + At<Fp4Scales, J>, I, J>(
    ops: Seq<RegisteredSpec>,
    sem: Sem,
    u: HostSliceSpec,
)
    requires
        ids_distinct::<O>(),
        sem.policy == operator_semantics_of::<O>(ops),
        made_ok(u.more, u.slice),
        u.op matches Some(op) && op.0 < ops.len() && row_makes(
            u.more,
            u.slice,
            ops[op.0 as int].id@,
            attr_words(ops[op.0 as int].attributes@),
        ),
    ensures
        op_makes(sem, u),
{
    reveal(operator_semantics_of);
    reveal(op_makes);
    let row = ops[u.op.unwrap().0 as int];
    <O as At<Fp4Tiles, I>>::lemma_at();
    <O as At<Fp4Scales, J>>::lemma_at();
    lemma_index_of_entry::<O>(<O as At<Fp4Tiles, I>>::pos() as int);
    lemma_index_of_entry::<O>(<O as At<Fp4Scales, J>>::pos() as int);
    assert forall|t: Tensor| t.len() == u.slice.whole() implies (sem.policy.rel)(
        u.op.unwrap(),
        seq![seq![t]],
        #[trigger] made_value(u.more, u.slice, t),
    ) by {
        lemma_row_makes(u.more, u.slice, row.id@, attr_words(row.attributes@), t);
    }
}

/// **Whether row `c` of the plan's number formats reads a byte as its own number**: the library's
/// format of that name is the core's one-byte word.
fn reads_a_byte<C: CodecList>(codecs: &[RegisteredSpec], c: u64) -> (r: bool)
    ensures
        r ==> forall|sem: Sem|
            sem.codecs == codecs_of::<C>(codecs@) ==> #[trigger] reads_bytes(
                sem,
                CodecId(c as nat),
            ),
{
    if c >= codecs.len() as u64 || C::len_exec().is_none() {
        return false;
    }
    let row = &codecs[c as usize];
    let at = match C::find(&row.id) {
        Some(at) => at,
        None => return false,
    };
    let whole =
        matches!(C::format_at_exec(at, &row.attributes), Some(NumberFormat::Word(WordKindData::U8)));
    proof {
        if whole {
            let w = attr_words(row.attributes@);
            C::lemma_word_at(at as int, w);
            reveal(codecs_of);
            reveal(reads_bytes);
            assert forall|sem: Sem|
                sem.codecs == codecs_of::<C>(codecs@) implies #[trigger] reads_bytes(
                sem,
                CodecId(c as nat),
            ) by {
                assert forall|b: u8| #[trigger]
                    (sem.codecs.decode)(CodecId(c as nat), 0, seq![seq![b]]) == Scalar::Finite(
                        b as real,
                    ) by {
                    assert(C::decode_at(at as int, w, 0, seq![seq![b]]) == Scalar::Finite(
                        decode_word(WordKind::U8, seq![b]) as real,
                    ));
                }
            }
        }
    }
    whole
}

/// Row `c` of the format of a byte between two bounds reads the bytes from `least` to `most`.
proof fn lemma_row_between<C: FormatAt<U8Within, P>, P>(
    codecs: Seq<RegisteredSpec>,
    c: nat,
    least: nat,
    most: nat,
)
    requires
        c < codecs.len(),
        C::index_of(codecs[c as int].id@) == <C as FormatAt<U8Within, P>>::format_pos(),
        attr_words(codecs[c as int].attributes@) =~= seq![least, most],
    ensures
        forall|sem: Sem|
            sem.codecs == codecs_of::<C>(codecs) ==> #[trigger] reads_between(
                sem,
                CodecId(c),
                least,
                most,
            ),
{
    <C as FormatAt<U8Within, P>>::lemma_format_at();
    reveal(codecs_of);
    reveal(reads_between);
    let at = <C as FormatAt<U8Within, P>>::format_pos() as int;
    let w = attr_words(codecs[c as int].attributes@);
    assert forall|sem: Sem| sem.codecs == codecs_of::<C>(codecs) implies #[trigger] reads_between(
        sem,
        CodecId(c),
        least,
        most,
    ) by {
        assert forall|b: u8| #[trigger]
            (sem.codecs.decode)(CodecId(c), 0, seq![seq![b]]) == u8_within(least, most, b) by {
            let cells = seq![seq![b]];
            assert((sem.codecs.decode)(CodecId(c), 0, cells) == C::decode_at(at, w, 0, cells));
            assert(C::decode_at(at, w, 0, cells) == U8Within::decode(w, 0, cells));
            assert(cells[0][0] == b);
        }
    }
}

/// **The bounds of row `c` of the plan's number formats**, if it is the format of a byte between
/// two bounds: a byte between them is its own number, and any other is none.
fn bounds_of<C: FormatAt<U8Within, P>, P>(codecs: &[RegisteredSpec], c: u64) -> (r: Option<
    (u64, u64),
>)
    ensures
        r matches Some(b) ==> forall|sem: Sem|
            sem.codecs == codecs_of::<C>(codecs@) ==> #[trigger] reads_between(
                sem,
                CodecId(c as nat),
                b.0 as nat,
                b.1 as nat,
            ),
{
    if c >= codecs.len() as u64 || C::len_exec().is_none() {
        return None;
    }
    let row = &codecs[c as usize];
    let at = C::find(&row.id)?;
    if row.attributes.len() != 2 || !<C as FormatAt<U8Within, P>>::is_format_at(at) {
        return None;
    }
    let bounds = (row.attributes[0], row.attributes[1]);
    proof {
        let (least, most) = (bounds.0 as nat, bounds.1 as nat);
        assert(attr_words(row.attributes@) =~= seq![least, most]);
        lemma_row_between::<C, P>(codecs@, c as nat, least, most);
    }
    Some(bounds)
}

/// Whether `of` has scales alone and `to` has each stored one, for a unit whose words `more` say
/// that it makes stored scales.
fn bounds_scales(more: &[u64], of: (u64, u64), to: (u64, u64)) -> (r: bool)
    ensures
        r ==> more@.len() == 4 && more@[0] == 1 && more@[3] < of.0 && of.1 <= more@[3] + SCALES
            && to.0 <= 1 && SCALES <= to.1,
{
    more.len() == 4 && more[0] == 1 && more[3] < of.0 && of.0 <= of.1 && of.1 - more[3] <= SCALES
        && to.0 <= 1 && to.1 >= SCALES
}

/// **The two formats of a unit that makes stored numbers do**: that of the weight, a byte between
/// the bounds `of` or a plain one, and that of the part, a plain byte or one between the bounds
/// `to`, for stored scales.
proof fn lemma_formats_do(
    sem: Sem,
    u: HostSliceSpec,
    of: Option<(u64, u64)>,
    to: Option<(u64, u64)>,
    plain: bool,
)
    requires
        of matches Some(a) ==> reads_between(sem, u.codec, a.0 as nat, a.1 as nat),
        of is None ==> reads_bytes(sem, u.codec),
        plain ==> reads_bytes(sem, u.out_codec),
        !plain ==> match (of, to) {
            (Some(a), Some(b)) => {
                &&& reads_between(sem, u.out_codec, b.0 as nat, b.1 as nat)
                &&& u.more.len() == 4 && u.more[0] == 1
                &&& u.more[3] < a.0 && a.1 <= u.more[3] + SCALES
                &&& b.0 <= 1 && SCALES <= b.1
            },
            _ => false,
        },
    ensures
        reads_bytes_or_none(sem, u.codec) && reads_made(sem, u),
{
    if let Some(a) = of {
        lemma_between_or_none(sem, u.codec, a.0 as nat, a.1 as nat);
    } else {
        reveal(reads_bytes);
        reveal(reads_bytes_or_none);
    }
    if plain {
        reveal(reads_made);
    } else {
        let (a, b) = (of->0, to->0);
        lemma_between_made(sem, u, (a.0 as nat, a.1 as nat), (b.0 as nat, b.1 as nat));
    }
}

impl<
    B: Backend,
    O: At<Fp4Tiles, PlaceIn<H, Fp4Tiles>> + At<Fp4Scales, PlaceIn<H, Fp4Scales>>,
    C: FormatAt<U8Within, PlaceIn<N, U8Within>>,
    I,
    H: Holds<Fp4Tiles> + Holds<Fp4Scales> + Send + Sync + 'static,
    N: Holds<U8Within> + Send + Sync + 'static,
> HostKernelIn<B, O, C, I> for HostFp4Kernel<H, N> {
    fn means_by(&self, u: &HostSliceUnit, ops: &[RegisteredSpec], codecs: &[RegisteredSpec]) -> (r:
        bool) {
        let op = match u.op {
            Some(op) => op,
            None => return false,
        };
        if op >= ops.len() as u64 || !is_made_row(u, &ops[op as usize]) {
            return false;
        }
        let of = bounds_of::<C, PlaceIn<N, U8Within>>(codecs, u.codec);
        if of.is_none() && !reads_a_byte::<C>(codecs, u.codec) {
            return false;
        }
        let plain = reads_a_byte::<C>(codecs, u.out_codec);
        let to = bounds_of::<C, PlaceIn<N, U8Within>>(codecs, u.out_codec);
        let scales = match (of, to) {
            (Some(of), Some(to)) => bounds_scales(&u.more, of, to),
            _ => false,
        };
        if !plain && !scales {
            return false;
        }
        proof {
            reveal(unit_spec);
            assert forall|sem: Sem|
                ids_distinct::<O>() && sem.policy == operator_semantics_of::<O>(ops@) && sem.codecs
                    == codecs_of::<C>(codecs@) implies #[trigger] made_means(*u, sem) by {
                lemma_row_is_made::<O, PlaceIn<H, Fp4Tiles>, PlaceIn<H, Fp4Scales>>(
                    ops@,
                    sem,
                    unit_spec(*u),
                );
                lemma_formats_do(sem, unit_spec(*u), of, to, plain);
            }
        }
        true
    }
}

} // verus!
#[cfg(test)]
mod tests;
