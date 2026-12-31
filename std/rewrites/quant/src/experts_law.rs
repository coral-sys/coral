//! **The split law for whole experts with FP4 weights.** A row of the partition table is a proved
//! split when every part is the whole operator with its own run of the experts, reads the weights
//! and scales of just those, and the parts' results are added. Any number of GPUs is allowed, one
//! too. Any other partition is refused with a fixed phrase.
//!
//! The whole reads the weights' bytes as the checkpoint has them. The parts read them in one of two
//! forms, the same for all of them. In form 0 they read the checkpoint's bytes too, by slices. In
//! form 1 they read the codes laid out in tiles, by the operator that lays them out (`Fp4Tiles`),
//! and the scales in the order that the GPU's product takes, each less by one number (`Fp4Scales`).
//! The last word but one of a part names the form. The last word is the whole's shift, the number
//! by which the scales are less in form 1. The slices have to agree with both words.
use crate::whole_experts::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_experts::whole::bounds_ok;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::cuts::*;
#[cfg(verus_keep_ghost)]
use coral_rewrite_dense::partition::division::*;
use coral_rewrite_dense::partition::law::PartitionRefusal;
use coral_rewrite_dense::partition::small_ops::*;
use coral_rewrite_dense::partition::runs::*;
#[cfg(verus_keep_ghost)]
use coral_math::sum::{lemma_sum_range_ext, sum_range};
use coral_op_dense::copy::Slice;
use coral_op_dense::linear::Add;
use coral_op_quant::experts::RoundedExperts;
#[cfg(verus_keep_ghost)]
use coral_op_quant::experts::{expert_lens, experts_fit};
use coral_op_quant::humming::card_scales::Fp4Scales;
#[cfg(verus_keep_ghost)]
use coral_op_quant::humming::card_scales::{card_scales_fit, lemma_card_scales_zeros};
use coral_op_quant::humming::tiled::Fp4Tiles;
#[cfg(verus_keep_ghost)]
use coral_op_quant::humming::tiled::{lemma_tiles_zero, tiles_fit, tiles_of};
#[cfg(verus_keep_ghost)]
use coral_op_quant::humming::tiles::whole_tiles;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::data::{ops_den, opt_ops, parts_den};
use coral_graph_ir::data::{AxisData, LawUseData, NodeData, PartUseData, RegisteredSpec};
use coral_graph_ir::plugin::law::LawSpec;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::law::{part_use_ok, operator_semantics_of};
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::list::ids_distinct;
use coral_graph_ir::plugin::list::Named;
#[cfg(verus_keep_ghost)]
use coral_graph_ir::plugin::op::{attr_words, OpSpec};
use coral_graph_ir::plugin::op::{At, Holds, PlaceIn};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::preservation::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::OpId;
use core::marker::PhantomData;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_basics;
use vstd::prelude::*;

verus! {

/// Why a partition is not a split this law proves.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RoundedRefusal {
    /// What any split needs is missing.
    Partition(PartitionRefusal),
    /// The operator names experts that the model does not have, or no expert.
    NoSuchExperts,
    /// A row of a matrix is not a whole number of bytes or of blocks, or has no number.
    Blocks,
    /// The parts read codes in tiles and the matrices are not whole tiles, or a part's word names
    /// no form.
    Tiles,
}

impl RoundedRefusal {
    /// The phrase a refusal reports.
    pub fn cause(self) -> &'static str {
        match self {
            RoundedRefusal::Partition(
                PartitionRefusal::ReductionSlices,
            ) => "partition-rounded-experts: a split by experts gives slices of its result",
            RoundedRefusal::Partition(
                PartitionRefusal::ReductionCombine,
            ) => "partition-rounded-experts: the parts are not added up",
            RoundedRefusal::Partition(e) => e.cause(),
            RoundedRefusal::NoSuchExperts => "partition-rounded-experts: the operator names experts that the model does not have",
            RoundedRefusal::Blocks => "partition-rounded-experts: a row of a weight has no whole blocks of codes",
            RoundedRefusal::Tiles => "partition-rounded-experts: the parts read a weight in a form that it cannot have",
        }
    }
}

/// The words of the op that lays out part `k`'s matrices in tiles, for a weight in which each
/// expert has a matrix of `shape`: its rows and its columns.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn tile_words(x: SplitAxis, shape: (nat, nat), w: nat, k: int) -> Seq<nat> {
    seq![shape.0, shape.1, x.extent as nat * w, lo_of(x.parts@, k) * w, x.width(k, w)]
}

/// The listed ops lay out the parts' matrices in tiles, in order.
#[verifier::opaque]
pub open spec fn tiles_are(x: SplitAxis, list: Seq<u64>, shape: (nat, nat), w: nat) -> bool {
    &&& list.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < list.len() ==> op_is::<Fp4Tiles>(
            x.ops@,
            OpId(#[trigger] list[k] as nat),
            tile_words(x, shape, w, k),
        )
}

/// The words of the op that lays out part `k`'s scales, each less by `shift`, for a weight in which
/// each expert has scales of `sizes`: its rows and the scales of a row.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn scale_words(x: SplitAxis, sizes: (nat, nat), w: nat, shift: nat, k: int) -> Seq<
    nat,
> {
    seq![sizes.0, sizes.1, x.extent as nat * w, lo_of(x.parts@, k) * w, x.width(k, w), shift]
}

/// The listed ops lay out the parts' scales, each less by `shift`, in order.
#[verifier::opaque]
pub open spec fn scales_are(
    x: SplitAxis,
    list: Seq<u64>,
    sizes: (nat, nat),
    w: nat,
    shift: nat,
) -> bool {
    &&& list.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < list.len() ==> op_is::<Fp4Scales>(
            x.ops@,
            OpId(#[trigger] list[k] as nat),
            scale_words(x, sizes, w, shift, k),
        )
}

/// The listed ops take what the parts read of weight input `i`.
// verus-lint: allow(no-new-open-spec): what the op table must hold; the check ensures it and the op's lemma unfolds it
pub open spec fn takes_weight(
    x: SplitAxis,
    list: Seq<u64>,
    z: RoundedWords,
    form: nat,
    w: nat,
    i: int,
) -> bool {
    if form == 1 && (i == 3 || i == 5) {
        tiles_are(x, list, z.shape(i), w)
    } else if form == 1 {
        scales_are(x, list, (z.shape(i - 1).0, z.groups(i - 1)), w, z.shift)
    } else {
        slices_are(x, list, 1, w * z.unit(i))
    }
}

/// **The split's ops, for units of `w` experts.** The whole and every part are the same operator,
/// each part with its own run of the experts, which are the model's. A part reads the row, the
/// chosen experts and their shares whole, and of each weight what its own experts have, in the form
/// `form`. The results are added.
#[verifier::opaque]
pub open spec fn rounded_ops(
    x: SplitAxis,
    u: PartUseData,
    z: RoundedWords,
    from: nat,
    w: nat,
    form: nat,
) -> bool {
    &&& op_is::<RoundedExperts>(x.ops@, OpId(u.op as nat), z.words(from, x.extent as nat * w, 0))
    &&& z.form_ok(form) && w > 0
    &&& u.ops@.len() == x.parts@.len()
    &&& forall|k: int|
        0 <= k < u.ops@.len() ==> op_is::<RoundedExperts>(
            x.ops@,
            OpId(#[trigger] u.ops@[k] as nat),
            z.words(from + lo_of(x.parts@, k) * w, x.width(k, w), form),
        )
    &&& u.in_slices@.len() == 7
    &&& forall|i: int| 0 <= i < 3 ==> (#[trigger] u.in_slices@[i]) is None
    &&& forall|i: int|
        3 <= i < 7 ==> ((#[trigger] u.in_slices@[i]) matches Some(l) && takes_weight(
            x,
            l.ops@,
            z,
            form,
            w,
            i,
        ))
    &&& u.out_slices is None
    &&& op_is::<Add>(x.ops@, OpId(u.combine as nat), sum_words(x, z.width, z.format))
}

/// The fourteen words of the whole operator, in order.
type WholeWords = [u64; 14];

/// What the whole's words say, as the law's statement takes it.
spec fn sizes_of(v: Seq<u64>, shift: u64) -> RoundedWords {
    RoundedWords {
        experts: v[0] as nat,
        chosen: v[1] as nat,
        width: v[2] as nat,
        inner: v[3] as nat,
        limit: v[4] as nat,
        over: v[5] as nat,
        group: v[6] as nat,
        least: v[7] as nat,
        block: v[8] as nat,
        format: v[11] as nat,
        shift: shift as nat,
    }
}

/// How the parts read the weights: the form, and the whole's shift, by which their scales are less
/// in form 1.
#[derive(Clone, Copy)]
struct Kept {
    form: u64,
    shift: u64,
}

/// Every part is the operator with its own run of the experts.
fn check_parts(x: &SplitAxis, u: &PartUseData, v: &WholeWords, w: u64, kept: Kept) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> u.ops@.len() == x.parts@.len() && forall|k: int|
            0 <= k < u.ops@.len() ==> op_is::<RoundedExperts>(
                x.ops@,
                OpId(#[trigger] u.ops@[k] as nat),
                sizes_of(v@, kept.shift).words(
                    v@[9] as nat + lo_of(x.parts@, k) * w as nat,
                    x.width(k, w as nat),
                    kept.form as nat,
                ),
            ),
{
    if u.ops.len() != x.parts.len() {
        return false;
    }
    let mut k: usize = 0;
    while k < x.parts.len()
        invariant
            x.wf(),
            u.ops@.len() == x.parts@.len(),
            k <= x.parts@.len(),
            forall|i: int|
                0 <= i < k ==> op_is::<RoundedExperts>(
                    x.ops@,
                    OpId(#[trigger] u.ops@[i] as nat),
                    sizes_of(v@, kept.shift).words(
                        v@[9] as nat + lo_of(x.parts@, i) * w as nat,
                        x.width(i, w as nat),
                        kept.form as nat,
                    ),
                ),
        decreases x.parts@.len() - k,
    {
        let (at, count) = match x.run(k, w) {
            Some(run) => run,
            None => return false,
        };
        let first = match v[9].checked_add(at) {
            Some(first) => first,
            None => return false,
        };
        let words = [
            v[0],
            v[1],
            v[2],
            v[3],
            v[4],
            v[5],
            v[6],
            v[7],
            v[8],
            first,
            count,
            v[11],
            kept.form,
            kept.shift,
        ];
        if !check_op_is::<RoundedExperts>(x.ops, u.ops[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= sizes_of(v@, kept.shift).words(
            v@[9] as nat + lo_of(x.parts@, k as int) * w as nat,
            x.width(k as int, w as nat),
            kept.form as nat,
        ));
        k += 1;
    }
    true
}

/// What the parts read of one weight input.
#[derive(Clone, Copy)]
enum Read {
    /// Its run, as the checkpoint has it.
    Run,
    /// Its run laid out in tiles: a matrix has this many rows and columns.
    Tiles(u64, u64),
    /// Its run of the scales, in the GPU's order: a matrix has this many rows, with this many
    /// scales each. Each scale is less by the last number.
    Scales(u64, u64, u64),
}

/// The listed ops read a weight of `unit` entries an expert as `read` says, `w` experts a unit of
/// the axis.
spec fn reads_as(x: SplitAxis, list: Seq<u64>, read: Read, w: nat, unit: nat) -> bool {
    match read {
        Read::Run => slices_are(x, list, 1, w * unit),
        Read::Tiles(rows, columns) => tiles_are(x, list, (rows as nat, columns as nat), w),
        Read::Scales(rows, groups, shift) => scales_are(
            x,
            list,
            (rows as nat, groups as nat),
            w,
            shift as nat,
        ),
    }
}

/// Weight input `i`, of `unit` entries an expert, is read as `read` says, `w` experts a unit of the
/// axis.
fn check_weight(x: &SplitAxis, u: &PartUseData, i: usize, w: u64, unit: u64, read: Read) -> (r:
    Result<(), PartitionRefusal>)
    requires
        x.wf(),
        i < u.in_slices@.len(),
    ensures
        r is Ok ==> (u.in_slices@[i as int] matches Some(l) && reads_as(
            *x,
            l.ops@,
            read,
            w as nat,
            unit as nat,
        )),
{
    let each = match product(w, unit) {
        Some(each) => each,
        None => return Err(PartitionRefusal::TooLarge),
    };
    match &u.in_slices[i] {
        None => Err(PartitionRefusal::InputShape),
        Some(l) => {
            let right = match read {
                Read::Run => check_slices(x, &l.ops, 1, each),
                Read::Tiles(rows, columns) => check_tiles(x, &l.ops, (rows, columns), w),
                Read::Scales(rows, groups, shift) => check_scales(
                    x,
                    &l.ops,
                    (rows, groups),
                    w,
                    shift,
                ),
            };
            if right {
                Ok(())
            } else {
                Err(PartitionRefusal::InputSlices)
            }
        },
    }
}

/// **The listed ops lay out the parts' scales, each less by `shift`**, `w` experts a unit of the
/// axis.
fn check_scales(x: &SplitAxis, list: &[u64], sizes: (u64, u64), w: u64, shift: u64) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> scales_are(*x, list@, (sizes.0 as nat, sizes.1 as nat), w as nat, shift as nat),
{
    let n = x.parts.len();
    if list.len() != n {
        return false;
    }
    let all = match product(x.extent, w) {
        Some(all) => all,
        None => return false,
    };
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len(),
            list@.len() == n,
            k <= n,
            all == x.extent * w,
            forall|i: int|
                0 <= i < k ==> op_is::<Fp4Scales>(
                    x.ops@,
                    OpId(#[trigger] list@[i] as nat),
                    scale_words(*x, (sizes.0 as nat, sizes.1 as nat), w as nat, shift as nat, i),
                ),
        decreases n - k,
    {
        let (first, count) = match x.run(k, w) {
            Some(run) => run,
            None => return false,
        };
        let words = [sizes.0, sizes.1, all, first, count, shift];
        if !check_op_is::<Fp4Scales>(x.ops, list[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= scale_words(
            *x,
            (sizes.0 as nat, sizes.1 as nat),
            w as nat,
            shift as nat,
            k as int,
        ));
        k += 1;
    }
    reveal(scales_are);
    true
}

/// **The listed ops lay out the parts' matrices in tiles**, `w` experts a unit of the axis.
fn check_tiles(x: &SplitAxis, list: &[u64], shape: (u64, u64), w: u64) -> (r: bool)
    requires
        x.wf(),
    ensures
        r ==> tiles_are(*x, list@, (shape.0 as nat, shape.1 as nat), w as nat),
{
    let n = x.parts.len();
    if list.len() != n {
        return false;
    }
    let all = match product(x.extent, w) {
        Some(all) => all,
        None => return false,
    };
    let mut k: usize = 0;
    while k < n
        invariant
            x.wf(),
            n == x.parts@.len(),
            list@.len() == n,
            k <= n,
            all == x.extent * w,
            forall|i: int|
                0 <= i < k ==> op_is::<Fp4Tiles>(
                    x.ops@,
                    OpId(#[trigger] list@[i] as nat),
                    tile_words(*x, (shape.0 as nat, shape.1 as nat), w as nat, i),
                ),
        decreases n - k,
    {
        let (first, count) = match x.run(k, w) {
            Some(run) => run,
            None => return false,
        };
        let words = [shape.0, shape.1, all, first, count];
        if !check_op_is::<Fp4Tiles>(x.ops, list[k], &words) {
            return false;
        }
        assert(attr_words(words@) =~= tile_words(
            *x,
            (shape.0 as nat, shape.1 as nat),
            w as nat,
            k as int,
        ));
        k += 1;
    }
    reveal(tiles_are);
    true
}

/// The words of the whole, which reads the weights as the checkpoint has them, and the number of
/// experts in a unit.
fn check_whole(x: &SplitAxis, u: &PartUseData) -> (r: Result<(WholeWords, u64), RoundedRefusal>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok((v, w)) ==> {
            let z = sizes_of(v@, 0);
            &&& u.axis is Expert && w > 0
            &&& z.whole_blocks() && z.width > 0 && z.inner > 0
            &&& op_is::<RoundedExperts>(
                x.ops@,
                OpId(u.op as nat),
                sizes_of(v@, v@[13]).words(v@[9] as nat, x.extent as nat * w as nat, 0),
            )
        },
{
    if !matches!(u.axis, AxisData::Expert) || !check_op_family::<RoundedExperts>(x.ops, u.op) {
        return Err(RoundedRefusal::Partition(PartitionRefusal::UnknownSplit));
    }
    let words = x.ops[u.op as usize].attributes.as_slice();
    if words.len() != 14 || words[12] != 0 {
        return Err(RoundedRefusal::Partition(PartitionRefusal::UnknownSplit));
    }
    let v: WholeWords = [
        words[0],
        words[1],
        words[2],
        words[3],
        words[4],
        words[5],
        words[6],
        words[7],
        words[8],
        words[9],
        words[10],
        words[11],
        words[12],
        words[13],
    ];
    assert(v@ =~= words@);
    let (width, inner, block, count) = (v[2], v[3], v[8], v[10]);
    if count == 0 || v[9] > v[0] || count > v[0] - v[9] {
        return Err(RoundedRefusal::NoSuchExperts);
    }
    if block < 2 || block % 2 != 0 || width == 0 || inner == 0 || width % block != 0 || inner
        % block != 0 {
        return Err(RoundedRefusal::Blocks);
    }
    let w = count / x.extent;
    if w == 0 || product(x.extent, w) != Some(count) {
        return Err(RoundedRefusal::Partition(PartitionRefusal::UnevenUnits));
    }
    assert(attr_words(words@) =~= sizes_of(v@, v@[13]).words(
        v@[9] as nat,
        x.extent as nat * w as nat,
        0,
    ));
    Ok((v, w))
}

/// How the parts read the weights. The first part's words name the form, and `check_parts` checks
/// that all parts name the same one. Every part names the whole's shift.
#[allow(clippy::manual_is_multiple_of, reason = "Verus has no specification for is_multiple_of")]
fn kept_of(x: &SplitAxis, u: &PartUseData, v: &WholeWords) -> (r: Result<Kept, RoundedRefusal>)
    ensures
        r matches Ok(kept) ==> kept.shift == v@[13] && sizes_of(v@, kept.shift).form_ok(
            kept.form as nat,
        ),
{
    if u.ops.is_empty() {
        return Ok(Kept { form: 0, shift: v[13] });
    }
    let form = word_of(x.ops, u.ops[0], 12);
    if form > 1 || form == 1 && (v[2] % 64 != 0 || v[3] % 64 != 0) {
        return Err(RoundedRefusal::Tiles);
    }
    Ok(Kept { form, shift: v[13] })
}

/// The entries that an expert has in each of the four weight inputs.
fn units_of(v: &WholeWords) -> (r: Option<[u64; 4]>)
    requires
        sizes_of(v@, 0).whole_blocks(),
    ensures
        r matches Some(units) ==> forall|j: int, shift: u64|
            0 <= j < 4 ==> #[trigger] units@[j] == (#[trigger] sizes_of(v@, shift)).unit(j + 3),
{
    let (inner, block) = (v[3], v[8]);
    let matrix = product(inner, v[2])?;
    // The scales of the gate and the up are twice those of a matrix, which has at most one scale
    // for two codes.
    let scales = matrix / block;
    assert(2 * scales <= matrix) by {
        vstd::arithmetic::div_mod::lemma_fundamental_div_mod(matrix as int, block as int);
        vstd::arithmetic::mul::lemma_mul_inequality(2, block as int, scales as int);
        vstd::arithmetic::div_mod::lemma_mod_bound(matrix as int, block as int);
    }
    let units = [matrix, 2 * scales, matrix / 2, scales];
    Some(units)
}

/// The parts read the row, the chosen experts and their shares whole, and each weight in the form
/// that `kept` names.
fn check_inputs(x: &SplitAxis, u: &PartUseData, v: &WholeWords, w: u64, kept: Kept) -> (r: Result<
    (),
    PartitionRefusal,
>)
    requires
        x.wf(),
        sizes_of(v@, 0).whole_blocks(),
        kept.form <= 1,
    ensures
        r is Ok ==> {
            &&& u.in_slices@.len() == 7
            &&& forall|i: int| 0 <= i < 3 ==> (#[trigger] u.in_slices@[i]) is None
            &&& forall|i: int|
                3 <= i < 7 ==> ((#[trigger] u.in_slices@[i]) matches Some(l) && takes_weight(
                    *x,
                    l.ops@,
                    sizes_of(v@, kept.shift),
                    kept.form as nat,
                    w as nat,
                    i,
                ))
        },
{
    let units = match units_of(v) {
        Some(units) => units,
        None => return Err(PartitionRefusal::TooLarge),
    };
    if u.in_slices.len() != 7 || u.in_slices[0].is_some() || u.in_slices[1].is_some()
        || u.in_slices[2].is_some() {
        return Err(PartitionRefusal::InputShape);
    }
    let reads = if kept.form == 1 {
        match v[3].checked_mul(2) {
            Some(rows) => [
                Read::Tiles(rows, v[2]),
                Read::Scales(rows, v[2] / v[8], kept.shift),
                Read::Tiles(v[2], v[3]),
                Read::Scales(v[2], v[3] / v[8], kept.shift),
            ],
            None => return Err(PartitionRefusal::TooLarge),
        }
    } else {
        [Read::Run, Read::Run, Read::Run, Read::Run]
    };
    let ghost z = sizes_of(v@, kept.shift);
    let mut i: usize = 0;
    while i < 4
        invariant
            i <= 4,
            x.wf(),
            u.in_slices@.len() == 7,
            z == sizes_of(v@, kept.shift),
            forall|j: int| 0 <= j < 4 ==> #[trigger] units@[j] == z.unit(j + 3),
            forall|j: int, l: Seq<u64>|
                0 <= j < 4 ==> #[trigger] reads_as(*x, l, reads@[j], w as nat, z.unit(j + 3))
                    == takes_weight(*x, l, z, kept.form as nat, w as nat, j + 3),
            forall|j: int|
                3 <= j < 3 + i ==> ((#[trigger] u.in_slices@[j]) matches Some(l) && takes_weight(
                    *x,
                    l.ops@,
                    z,
                    kept.form as nat,
                    w as nat,
                    j,
                )),
        decreases 4 - i,
    {
        check_weight(x, u, i + 3, w, units[i], reads[i])?;
        assert(units@[i as int] == z.unit(i + 3));
        assert(reads_as(
            *x,
            u.in_slices@[i + 3]->Some_0.ops@,
            reads@[i as int],
            w as nat,
            z.unit(i + 3),
        ));
        i += 1;
    }
    Ok(())
}

/// The partition is a split by whole experts. The result is the operator's sizes, its first expert,
/// the number of experts in a unit, and the form.
fn check_experts(x: &SplitAxis, u: &PartUseData) -> (r: Result<
    (Ghost<RoundedWords>, Ghost<nat>, u64, u64),
    RoundedRefusal,
>)
    requires
        x.wf(),
        x.extent > 0,
    ensures
        r matches Ok((z, from, w, form)) ==> u.axis is Expert && z@.whole_blocks() && z@.width > 0
            && z@.inner > 0 && rounded_ops(*x, *u, z@, from@, w as nat, form as nat),
{
    let (v, w) = check_whole(x, u)?;
    let kept = kept_of(x, u, &v)?;
    if !check_parts(x, u, &v, w, kept) {
        return Err(RoundedRefusal::Partition(PartitionRefusal::PartOp));
    }
    if let Err(e) = check_inputs(x, u, &v, w, kept) {
        return Err(RoundedRefusal::Partition(e));
    }
    if u.out_slices.is_some() {
        return Err(RoundedRefusal::Partition(PartitionRefusal::ReductionSlices));
    }
    let sum = [v[2], x.parts.len() as u64, v[11]];
    if !check_op_is::<Add>(x.ops, u.combine, &sum) {
        // A sum in another number format is refused as that.
        return Err(
            RoundedRefusal::Partition(
                if check_sum(x, u.combine, v[2]) {
                    PartitionRefusal::Format
                } else {
                    PartitionRefusal::ReductionCombine
                },
            ),
        );
    }
    let ghost z = sizes_of(v@, kept.shift);
    proof {
        assert(attr_words(sum@) =~= sum_words(*x, z.width, z.format));
        reveal(rounded_ops);
    }
    Ok((Ghost(z), Ghost(v@[9] as nat), w, kept.form))
}

/// How the axis cuts each weight.
proof fn lemma_axis(x: SplitAxis, z: RoundedWords, w: nat)
    requires
        x.wf(),
    ensures
        bounds_ok(x.cuts(1, 1).b),
        x.cuts(1, 1).b.len() - 1 == x.parts@.len(),
        x.cuts(1, 1).b.last() == x.extent,
        forall|i: int| #[trigger] z.cuts(x.cuts(1, 1).b, w, i) == x.cuts(1, w * z.unit(i)),
{
    lemma_axis_cuts(x, 1, 1);
}

/// How weight input `i` is cut into what the parts read.
spec fn division(x: SplitAxis, z: RoundedWords, form: nat, w: nat, i: int) -> Division {
    let b = x.cuts(1, 1).b;
    Division { at: z.cuts(b, w, i), cut: |t: Tensor, k: int| z.taken(b, w, form, i, t, k) }
}

/// The ops of weight `i` take its parts, and a part of zeros is zeros.
proof fn lemma_weight_parts<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D>,
    E,
    S,
    T,
    D,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, from: nat, w: nat, form: nat, i: int)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rounded_ops(x, u, z, from, w, form),
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        3 <= i < 7,
    ensures
        u.den().in_slices[i] matches Some(ops) && takes_parts(
            operator_semantics_of::<O>(x.ops@),
            ops,
            division(x, z, form, w, i),
        ),
        division(x, z, form, w, i).wf(),
        division(x, z, form, w, i).len() == z.cuts(x.cuts(1, 1).b, w, i).width(),
{
    let (p, d, c) = (
        operator_semantics_of::<O>(x.ops@),
        division(x, z, form, w, i),
        z.cuts(x.cuts(1, 1).b, w, i),
    );
    let list = u.in_slices@[i]->Some_0.ops@;
    lemma_axis(x, z, w);
    lemma_axis_cuts(x, 1, w * z.unit(i));
    lemma_mul_basics(c.width() as int);
    assert(u.in_slices@.len() == 7 && u.in_slices@[i] is Some && takes_weight(
        x,
        list,
        z,
        form,
        w,
        i,
    ) && z.form_ok(form)) by {
        reveal(rounded_ops);
    }
    assert(u.den().in_slices[i] == opt_ops(u.in_slices@[i]));
    if form == 1 && (i == 3 || i == 5) {
        lemma_tiled_parts::<O, T>(x, list, z, w, i);
    } else if form == 1 {
        lemma_laid_scales::<O, D>(x, list, z, w, i);
    } else {
        lemma_slices_take::<O, S>(x, list, 1, w * z.unit(i));
        lemma_takes_one_run(p, ops_den(list), c);
        lemma_one_run(c);
        assert(d.cut =~= one_run(c).cut);
    }
}

/// `lemma_weight_parts` for a weight of codes that the parts read in tiles.
proof fn lemma_tiled_parts<O: At<Fp4Tiles, T>, T>(
    x: SplitAxis,
    list: Seq<u64>,
    z: RoundedWords,
    w: nat,
    i: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        tiles_are(x, list, z.shape(i), w),
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(1),
        i == 3 || i == 5,
    ensures
        takes_parts(operator_semantics_of::<O>(x.ops@), ops_den(list), division(x, z, 1, w, i)),
        division(x, z, 1, w, i).wf(),
{
    let (p, d, b) = (operator_semantics_of::<O>(x.ops@), division(x, z, 1, w, i), x.cuts(1, 1).b);
    let ((n, k), unit) = (z.shape(i), z.unit(i));
    lemma_axis(x, z, w);
    lemma_axis_cuts(x, 1, w * unit);
    lemma_shapes(z);
    assert(whole_tiles(n, k) && n * k / 2 == unit);
    lemma_run_of(x.extent as int, w, unit);
    lemma_mul_basics(d.at.width() as int);
    assert(d.len() == (x.extent * w) * unit);
    assert(ops_den(list).len() == x.parts@.len()) by {
        reveal(tiles_are);
    }
    assert forall|q: int, t: Tensor| 0 <= q < ops_den(list).len() implies #[trigger] (p.exact)(
        ops_den(list)[q],
        seq![seq![t]],
    ) == if t.len() == d.len() {
        Some((d.cut)(t, q))
    } else {
        None
    } by {
        lemma_run_at(x.parts@, x.extent as nat, q);
        assert(op_is::<Fp4Tiles>(x.ops@, OpId(list[q] as nat), tile_words(x, (n, k), w, q))) by {
            reveal(tiles_are);
        }
        lemma_row_means::<O, Fp4Tiles, T>(
            x.ops@,
            OpId(list[q] as nat),
            tile_words(x, (n, k), w, q),
            seq![seq![t]],
        );
        reveal(tiles_fit);
    }
    assert(ops_den(list).len() == d.at.n());
    reveal(takes_parts);
    assert forall|q: int| 0 <= q < d.at.n() implies #[trigger] (d.cut)(zero_tensor(d.len()), q)
        == zero_tensor(d.part_len(q)) by {
        let (first, count) = (b[q] * w, ((b[q + 1] - b[q]) * w) as nat);
        coral_rewrite_experts::whole::lemma_own_count(b, w, q, 0);
        lemma_mul_basics(d.at.part_width(q) as int);
        lemma_run_of(b[q + 1] - b[q], w, unit);
        vstd::arithmetic::mul::lemma_mul_inequality(
            (first + count) as int,
            (b.last() * w) as int,
            unit as int,
        );
        lemma_tiles_zero(zero_tensor(d.len()), n, k, first, count);
        assert((d.cut)(zero_tensor(d.len()), q) =~= zero_tensor(d.part_len(q)));
    }
    reveal(Division::keeps_zeros);
}

/// `lemma_weight_parts` for the scales of such a weight, which the parts read in the GPU's order,
/// each less by the shift.
proof fn lemma_laid_scales<O: At<Fp4Scales, D>, D>(
    x: SplitAxis,
    list: Seq<u64>,
    z: RoundedWords,
    w: nat,
    i: int,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        scales_are(x, list, (z.shape(i - 1).0, z.groups(i - 1)), w, z.shift),
        z.whole_blocks() && z.width > 0 && z.inner > 0 && z.form_ok(1),
        i == 4 || i == 6,
    ensures
        takes_parts(operator_semantics_of::<O>(x.ops@), ops_den(list), division(x, z, 1, w, i)),
        division(x, z, 1, w, i).wf(),
{
    let (p, d, b) = (operator_semantics_of::<O>(x.ops@), division(x, z, 1, w, i), x.cuts(1, 1).b);
    let (sizes, unit) = ((z.shape(i - 1).0, z.groups(i - 1)), z.unit(i));
    lemma_axis(x, z, w);
    lemma_axis_cuts(x, 1, w * unit);
    lemma_shapes(z);
    assert(sizes.0 * sizes.1 == unit && whole_tiles(z.shape(i - 1).0, z.shape(i - 1).1));
    lemma_some_scales(z);
    assert(sizes.1 >= 1) by {
        if sizes.1 == 0 {
            lemma_mul_basics(sizes.0 as int);
        }
    }
    lemma_run_of(x.extent as int, w, unit);
    lemma_mul_basics(d.at.width() as int);
    assert(d.len() == (x.extent * w) * unit);
    assert(ops_den(list).len() == x.parts@.len()) by {
        reveal(scales_are);
    }
    assert forall|q: int, t: Tensor| 0 <= q < ops_den(list).len() implies #[trigger] (p.exact)(
        ops_den(list)[q],
        seq![seq![t]],
    ) == if t.len() == d.len() {
        Some((d.cut)(t, q))
    } else {
        None
    } by {
        let (o, words) = (OpId(list[q] as nat), scale_words(x, sizes, w, z.shift, q));
        lemma_run_at(x.parts@, x.extent as nat, q);
        assert(op_is::<Fp4Scales>(x.ops@, o, words)) by {
            reveal(scales_are);
        }
        lemma_row_means::<O, Fp4Scales, D>(x.ops@, o, words, seq![seq![t]]);
        reveal(card_scales_fit);
    }
    assert(ops_den(list).len() == d.at.n());
    reveal(takes_parts);
    assert forall|q: int| 0 <= q < d.at.n() implies #[trigger] (d.cut)(zero_tensor(d.len()), q)
        == zero_tensor(d.part_len(q)) by {
        let (first, count) = (b[q] * w, ((b[q + 1] - b[q]) * w) as nat);
        coral_rewrite_experts::whole::lemma_own_count(b, w, q, 0);
        lemma_mul_basics(d.at.part_width(q) as int);
        lemma_run_of(b[q + 1] - b[q], w, unit);
        vstd::arithmetic::mul::lemma_mul_inequality(
            (first + count) as int,
            (b.last() * w) as int,
            unit as int,
        );
        lemma_card_scales_zeros(zero_tensor(d.len()), sizes, (first, count), z.shift);
        assert((d.cut)(zero_tensor(d.len()), q) =~= zero_tensor(d.part_len(q)));
    }
    reveal(Division::keeps_zeros);
}

/// **What the op of part `k` gives of weight `i`**: what the law says the part takes, for a value
/// of the weight's length, and no value for any other length.
proof fn lemma_weight_at<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D>,
    E,
    S,
    T,
    D,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, h: ExpertShare, i: int, k: int, t: Tensor)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rounded_ops(x, u, z, h.from, h.w, h.form),
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        3 <= i < 7,
        0 <= k < x.parts@.len(),
    ensures
        ({
            let (b, c) = (x.cuts(1, 1).b, z.cuts(x.cuts(1, 1).b, h.w, i));
            u.den().in_slices[i] matches Some(ops) && ops.len() == x.parts@.len() && (
            operator_semantics_of::<O>(x.ops@).exact)(ops[k], seq![seq![t]]) == if t.len()
                == c.width() {
                Some(z.taken(b, h.w, h.form, i, t, k))
            } else {
                None
            }
        }),
{
    let (from, w, form) = (h.from, h.w, h.form);
    let b = x.cuts(1, 1).b;
    lemma_axis(x, z, w);
    lemma_weight_parts::<O, E, S, T, D>(x, u, z, from, w, form, i);
    reveal(takes_parts);
    let d = division(x, z, form, w, i);
    assert((d.cut)(t, k) == z.taken(b, w, form, i, t, k));
}

/// What part `k` is and what it reads, where the weights are as long as all the parts' together.
proof fn lemma_part_at<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D>,
    E,
    S,
    T,
    D,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, h: ExpertShare, cs: Seq<Seq<Tensor>>, k: int)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rounded_ops(x, u, z, h.from, h.w, h.form),
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        0 <= k < x.parts@.len(),
        weights_long(z, x.cuts(1, 1).b, h.w, cs),
    ensures
        slices_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        (operator_semantics_of::<O>(x.ops@).exact)(
            u.den().parts[k],
            part_inputs(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
        ) == RoundedExperts::exact(
            z.part(h.from, x.cuts(1, 1).b, h.w, h.form, k),
            part_reads(z, x.cuts(1, 1).b, h.w, h.form, cs, k),
        ),
{
    reveal(weights_long);
    let (from, w, form) = (h.from, h.w, h.form);
    let (p, po, b) = (operator_semantics_of::<O>(x.ops@), u.den(), x.cuts(1, 1).b);
    let ins = part_inputs(p, po, cs, k);
    lemma_axis(x, z, w);
    lemma_run_at(x.parts@, x.extent as nat, k);
    assert(u.in_slices@.len() == 7 && forall|i: int|
        0 <= i < 3 ==> (#[trigger] u.in_slices@[i]) is None) by {
        reveal(rounded_ops);
    }
    assert forall|i: int| 0 <= i < 7 implies po.in_slices[i] == opt_ops(
        #[trigger] u.in_slices@[i],
    ) by {}
    assert forall|i: int| 3 <= i < 7 implies #[trigger] ins[i] == seq![
        z.taken(b, w, form, i, cs[i][0], k),
    ] && (p.exact)(po.in_slices[i]->Some_0[k], seq![seq![cs[i][0]]]) is Some by {
        lemma_weight_at::<O, E, S, T, D>(x, u, z, ExpertShare { from, w, form }, i, k, cs[i][0]);
        assert(cs[i].len() == 1);
        assert(ins[i] =~= seq![z.taken(b, w, form, i, cs[i][0], k)]);
    }
    assert(ins =~= part_reads(z, b, w, form, cs, k)) by {
        assert forall|i: int| 0 <= i < 7 implies ins[i] == part_reads(z, b, w, form, cs, k)[i] by {
            if i < 3 {
                assert(u.in_slices@[i] is None);
            }
        }
    }
    assert(slices_defined(p, po, cs, k)) by {
        assert forall|i: int, j: int|
            #![trigger po.in_slices[i], cs[i][j]]
            0 <= i < cs.len() && po.in_slices[i] is Some && 0 <= j < cs[i].len() implies ((p.exact)(
            po.in_slices[i]->Some_0[k],
            seq![seq![cs[i][j]]],
        )) is Some by {
            assert(i >= 3) by {
                assert(i < 3 ==> u.in_slices@[i] is None);
            }
            assert(ins[i].len() == 1);
            assert(cs[i].len() == 1 && j == 0);
        }
    }
    assert(op_is::<RoundedExperts>(x.ops@, po.parts[k], z.part(from, b, w, form, k))) by {
        reveal(rounded_ops);
        assert(po.parts[k] == OpId(u.ops@[k] as nat));
        assert(z.part(from, b, w, form, k) == z.words(
            from + lo_of(x.parts@, k) * w,
            x.width(k, w),
            form,
        ));
    }
    lemma_row_means::<O, RoundedExperts, E>(x.ops@, po.parts[k], z.part(from, b, w, form, k), ins);
}

/// The whole's value is that of the operator with the whole's words.
proof fn lemma_whole_at<O: At<RoundedExperts, E>, E>(
    x: SplitAxis,
    u: PartUseData,
    z: RoundedWords,
    from: nat,
    w: nat,
    form: nat,
    cs: Seq<Seq<Tensor>>,
)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rounded_ops(x, u, z, from, w, form),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) == RoundedExperts::exact(
            z.words(from, x.cuts(1, 1).b.last() * w, 0),
            cs,
        ),
{
    lemma_axis(x, z, w);
    assert(op_is::<RoundedExperts>(
        x.ops@,
        OpId(u.op as nat),
        z.words(from, x.cuts(1, 1).b.last() * w, 0),
    )) by {
        reveal(rounded_ops);
    }
    lemma_row_means::<O, RoundedExperts, E>(
        x.ops@,
        OpId(u.op as nat),
        z.words(from, x.cuts(1, 1).b.last() * w, 0),
        cs,
    );
}

/// The parts add up wherever the whole has a value.
proof fn lemma_sums<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D>,
    E,
    S,
    T,
    D,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, from: nat, w: nat, form: nat, cs: Seq<Seq<Tensor>>)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rounded_ops(x, u, z, from, w, form),
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
    ensures
        sums_at(operator_semantics_of::<O>(x.ops@), OpId(u.op as nat), u.den(), z.width, cs),
{
    let (p, po, op, b) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        x.cuts(1, 1).b,
    );
    let n = x.parts@.len() as int;
    lemma_axis(x, z, w);
    lemma_whole_at::<O, E>(x, u, z, from, w, form, cs);
    lemma_whole_long(z, from, b, w, cs);
    lemma_whole_fits(z, from, b, w, cs);
    assert(po.parts.len() == n && z.form_ok(form)) by {
        reveal(rounded_ops);
    }
    lemma_experts_add(z, from, b, w, form, cs);
    let y = (p.exact)(op, cs)->Some_0;
    let part = |k: int|
        RoundedExperts::exact(z.part(from, b, w, form, k), part_reads(z, b, w, form, cs, k));
    assert forall|k: int| 0 <= k < n implies #[trigger] part_defined(p, po, cs, k) && part_value(
        p,
        po,
        cs,
        k,
    ) == part(k)->Some_0 && part_value(p, po, cs, k).len() == z.width by {
        lemma_part_at::<O, E, S, T, D>(x, u, z, ExpertShare { from, w, form }, cs, k);
        assert(part(k) is Some);
    }
    assert forall|i: int| 0 <= i < y.len() implies #[trigger] y[i] == sum_range(
        |k: int| part_value(p, po, cs, k)[i],
        0,
        n,
    ) by {
        let f = |k: int| part(k)->Some_0[i];
        let g = |k: int| part_value(p, po, cs, k)[i];
        assert forall|k: int| 0 <= k < n implies #[trigger] f(k) == g(k) by {
            assert(part_defined(p, po, cs, k));
        }
        lemma_sum_range_ext(f, g, 0, n);
    }
    reveal(sums_at);
}

/// Where a part has a value, the weights are as long as all the parts' together.
proof fn lemma_part_long<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D>,
    E,
    S,
    T,
    D,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, h: ExpertShare, cs: Seq<Seq<Tensor>>, k: int)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rounded_ops(x, u, z, h.from, h.w, h.form),
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        0 <= k < x.parts@.len(),
        part_defined(operator_semantics_of::<O>(x.ops@), u.den(), cs, k),
    ensures
        weights_long(z, x.cuts(1, 1).b, h.w, cs),
{
    reveal(weights_long);
    let (from, w, form) = (h.from, h.w, h.form);
    let (p, po, b) = (operator_semantics_of::<O>(x.ops@), u.den(), x.cuts(1, 1).b);
    let ins = part_inputs(p, po, cs, k);
    let own = z.words(from + lo_of(x.parts@, k) * w, x.width(k, w), form);
    lemma_axis(x, z, w);
    assert(op_is::<RoundedExperts>(x.ops@, po.parts[k], own) && u.in_slices@.len() == 7) by {
        reveal(rounded_ops);
        assert(po.parts[k] == OpId(u.ops@[k] as nat));
    }
    lemma_row_means::<O, RoundedExperts, E>(x.ops@, po.parts[k], own, ins);
    assert(experts_fit(own, ins));
    assert(ins.len() == 7 && cs.len() == 7 && forall|i: int|
        0 <= i < 7 ==> (#[trigger] ins[i]).len() == 1) by {
        reveal(experts_fit);
    }
    assert forall|i: int| 3 <= i < 7 implies (#[trigger] cs[i]).len() == 1 && cs[i][0].len()
        == z.cuts(b, w, i).width() by {
        assert(ins[i].len() == 1);
        lemma_weight_at::<O, E, S, T, D>(x, u, z, ExpertShare { from, w, form }, i, k, cs[i][0]);
        assert(ins[i].len() == cs[i].len());
        assert((p.exact)(po.in_slices[i]->Some_0[k], seq![seq![cs[i][0]]]) is Some);
    }
}

/// Where every part has a value, the whole has one.
proof fn lemma_all_parts<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D>,
    E,
    S,
    T,
    D,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, from: nat, w: nat, form: nat, cs: Seq<Seq<Tensor>>)
    requires
        x.wf(),
        ids_distinct::<O>(),
        rounded_ops(x, u, z, from, w, form),
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        forall|k: int|
            0 <= k < x.parts@.len() ==> #[trigger] part_defined(
                operator_semantics_of::<O>(x.ops@),
                u.den(),
                cs,
                k,
            ),
    ensures
        (operator_semantics_of::<O>(x.ops@).exact)(OpId(u.op as nat), cs) is Some,
{
    let (p, po, b, n) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.cuts(1, 1).b,
        x.parts@.len(),
    );
    let all = z.words(from, b.last() * w, 0);
    lemma_axis(x, z, w);
    assert(z.form_ok(form)) by {
        reveal(rounded_ops);
    }
    assert forall|k: int| 0 <= k < n implies #[trigger] run_scales_ok(z, b, w, cs, k) && lens_fit(
        all,
        cs,
    ) && weights_long(z, b, w, cs) by {
        assert(part_defined(p, po, cs, k));
        lemma_part_long::<O, E, S, T, D>(x, u, z, ExpertShare { from, w, form }, cs, k);
        lemma_part_at::<O, E, S, T, D>(x, u, z, ExpertShare { from, w, form }, cs, k);
        lemma_part_fits(z, from, b, w, form, cs, k);
    }
    assert(run_scales_ok(z, b, w, cs, 0));
    lemma_whole_fits(z, from, b, w, cs);
    lemma_whole_at::<O, E>(x, u, z, from, w, form, cs);
}

/// **The core's condition on zeros for this partition** (`partition_zero`): what a part takes of
/// zeros is zeros.
proof fn lemma_zeros<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D>,
    E,
    S,
    T,
    D,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, from: nat, w: nat, form: nat)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        rounded_ops(x, u, z, from, w, form),
        z.whole_blocks() && z.width > 0 && z.inner > 0,
    ensures
        partition_zero(
            operator_semantics_of::<O>(x.ops@),
            u.den(),
            u.axis.den(),
            u.extent as nat,
            parts_den(u.parts@),
        ),
{
    let (p, po, any, parts) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        x.cuts(1, 1),
        parts_den(u.parts@),
    );
    let ds = Seq::new(
        7,
        |i: int|
            if i < 3 {
                one_run(any)
            } else {
                division(x, z, form, w, i)
            },
    );
    lemma_axis_cuts(x, 1, 1);
    lemma_axis(x, z, w);
    lemma_one_run(any);
    assert(u.out_slices is None && u.in_slices@.len() == 7 && w > 0 && forall|i: int|
        0 <= i < 3 ==> (#[trigger] u.in_slices@[i]) is None) by {
        reveal(rounded_ops);
    }
    assert(divided(p, po, ds, one_run(any))) by {
        assert forall|i: int|
            #![trigger ds[i]]
            0 <= i < ds.len() && po.in_slices[i] is Some implies ds[i].wf() && ds[i].at.b == any.b
            && takes_parts(p, po.in_slices[i]->Some_0, ds[i]) by {
            assert(po.in_slices[i] == opt_ops(u.in_slices@[i]));
            assert(i >= 3) by {
                assert(i < 3 ==> u.in_slices@[i] is None);
            }
            lemma_weight_parts::<O, E, S, T, D>(x, u, z, from, w, form, i);
        }
        reveal(divided);
    }
    lemma_checked_runs(x.parts@, x.extent as nat);
    lemma_division_zero(p, po, u.axis.den(), ds, one_run(any), parts);
}

/// **The split by whole experts is exact**: core's statement for the partition.
pub proof fn lemma_rounded_split<
    O: At<RoundedExperts, E> + At<Slice, S> + At<Fp4Tiles, T> + At<Fp4Scales, D> + At<Add, A>,
    E,
    S,
    T,
    D,
    A,
>(x: SplitAxis, u: PartUseData, z: RoundedWords, from: nat, w: nat, form: nat)
    requires
        x.wf(),
        x.parts@ == u.parts@ && x.extent == u.extent,
        ids_distinct::<O>(),
        u.axis is Expert,
        z.whole_blocks() && z.width > 0 && z.inner > 0,
        rounded_ops(x, u, z, from, w, form),
    ensures
        part_use_ok(operator_semantics_of::<O>(x.ops@), u),
{
    let (p, po, op, len) = (
        operator_semantics_of::<O>(x.ops@),
        u.den(),
        OpId(u.op as nat),
        z.width,
    );
    lemma_axis(x, z, w);
    assert(u.ops@.len() == x.parts@.len() && u.out_slices is None && u.in_slices@.len() == 7
        && is_sum(x, OpId(u.combine as nat), len)) by {
        reveal(rounded_ops);
        reveal(is_sum);
    }
    assert(parts_add_to(p, op, po, len)) by {
        assert forall|cs: Seq<Seq<Tensor>>| #[trigger] (p.exact)(op, cs) is Some implies sums_at(
            p,
            op,
            po,
            len,
            cs,
        ) by {
            lemma_sums::<O, E, S, T, D>(x, u, z, from, w, form, cs);
        }
        reveal(parts_add_to);
    }
    lemma_sum_adds::<O, A>(x, po.combine, len);
    lemma_reduction_exact(p, op, po, len);
    assert(partition_defined(p, op, po)) by {
        reveal(partition_defined);
        assert forall|cs: Seq<Seq<Tensor>>|
            #![trigger (p.exact)(op, cs)]
            (forall|k: int|
                0 <= k < po.parts.len() ==> slices_defined(p, po, cs, k) && (#[trigger] (p.exact)(
                    po.parts[k],
                    part_inputs(p, po, cs, k),
                )) is Some) implies (p.exact)(op, cs) is Some by {
            assert forall|k: int| 0 <= k < x.parts@.len() implies #[trigger] part_defined(
                p,
                po,
                cs,
                k,
            ) by {
                assert((p.exact)(po.parts[k], part_inputs(p, po, cs, k)) is Some);
            }
            lemma_all_parts::<O, E, S, T, D>(x, u, z, from, w, form, cs);
        }
    }
    lemma_zeros::<O, E, S, T, D>(x, u, z, from, w, form);
}

/// The split law for whole experts with FP4 weights over an op list. `H` stands for the list and
/// finds the ops by their types ([`Holds`]): a list without one of them does not compile, so only a
/// library that links the experts can hold this law.
pub struct PartitionRoundedExperts<H>(PhantomData<H>);

impl<
    H: Holds<RoundedExperts> + Holds<Slice> + Holds<Fp4Tiles> + Holds<Fp4Scales> + Holds<Add>,
> PartitionRoundedExperts<H> {
    /// The partition is a proved split, or the first reason it is not.
    pub fn check_partition_use<O>(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r:
        Result<(), RoundedRefusal>) where
        O: At<RoundedExperts, PlaceIn<H, RoundedExperts>> + At<Slice, PlaceIn<H, Slice>> + At<
            Fp4Tiles,
            PlaceIn<H, Fp4Tiles>,
        > + At<Fp4Scales, PlaceIn<H, Fp4Scales>> + At<Add, PlaceIn<H, Add>>,

        ensures
            r is Ok && ids_distinct::<O>() ==> part_use_ok(operator_semantics_of::<O>(ops@), *u),
    {
        if !binds.is_empty() {
            return Err(RoundedRefusal::Partition(PartitionRefusal::LawWords));
        }
        if let Err(e) = check_runs(&u.parts, u.extent) {
            return Err(RoundedRefusal::Partition(PartitionRefusal::Parts(e)));
        }
        let x = SplitAxis { ops, parts: &u.parts, extent: u.extent };
        proof {
            lemma_run_at(u.parts@, u.extent as nat, u.parts@.len() - 1);
        }
        let (z, from, w, form) = check_experts(&x, u)?;
        proof {
            if ids_distinct::<O>() {
                lemma_rounded_split::<
                    O,
                    PlaceIn<H, RoundedExperts>,
                    PlaceIn<H, Slice>,
                    PlaceIn<H, Fp4Tiles>,
                    PlaceIn<H, Fp4Scales>,
                    PlaceIn<H, Add>,
                >(x, *u, z@, from@, w as nat, form as nat);
            }
        }
        Ok(())
    }
}

impl<H> Named for PartitionRoundedExperts<H> {
    open spec fn id() -> Seq<char> {
        "coral/partition-rounded-experts"@
    }

    fn id_exec() -> (s: &'static str) {
        "coral/partition-rounded-experts"
    }
}

impl<
    O,
    H: Holds<RoundedExperts> + Holds<Slice> + Holds<Fp4Tiles> + Holds<Fp4Scales> + Holds<Add>,
> LawSpec<O> for PartitionRoundedExperts<H> where
    O: At<RoundedExperts, PlaceIn<H, RoundedExperts>> + At<Slice, PlaceIn<H, Slice>> + At<
        Fp4Tiles,
        PlaceIn<H, Fp4Tiles>,
    > + At<Fp4Scales, PlaceIn<H, Fp4Scales>> + At<Add, PlaceIn<H, Add>>,
 {
    fn check_part(ops: &[RegisteredSpec], binds: &[u64], u: &PartUseData) -> (r: Result<
        (),
        &'static str,
    >) {
        match Self::check_partition_use::<O>(ops, binds, u) {
            Ok(()) => Ok(()),
            Err(e) => Err(e.cause()),
        }
    }

    fn check_rewrite(ops: &[RegisteredSpec], binds: &[u64], u: &LawUseData, node: &NodeData) -> (r:
        Result<(), &'static str>) {
        Err("partition-rounded-experts: this law only splits")
    }
}

} // verus!
