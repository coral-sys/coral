//! The head's units. Each rank runs alone the upload of its head slice (load step) and its share of
//! the logits (each serving step): `local` units, so their bindings follow from `local_ok`. The
//! joint all-gather computes the whole logits (one body node, `concat`) and stores them on each
//! rank rank-major; each rank's permute copies them into row-major order. This file states the
//! gather's and the permute's contracts and bindings (opaque literals with field lemmas);
//! `gather.rs` and `permute.rs` prove their bindings.
//!
//! Memory, all from the arguments:
//! - rank `r`'s final norm rows: `t_fnorm(r)` (the final norm reads the sum where the all-reduce
//!   left it, `row_view(r)`);
//! - rank `r`'s share rows: `t_share(r)`;
//! - rank `q`'s all-gather buffer: `b_gather(q)`, two blocks of `cap` rows of `p_share()` elements,
//!   block `r` holding rank `r`'s share; read through the rank-major view `rm_view(q)`
//!   (`head_view.rs` proves its facts);
//! - rank `q`'s row-major logits: `t_logits(q)`.
use crate::head_model::*;
use crate::local::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::ranks::{lemma_load_key, lemma_load_target, load_id, load_key, load_target, step_id, p_same};
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Parameters and buffers
/// Elements of a share (`S = V/2`) and the bytes between two share rows.
pub open spec fn p_share() -> ParamId {
    ParamId(30)
}

pub open spec fn p_shrow() -> ParamId {
    ParamId(31)
}

/// Elements of the logits (`V`) and the bytes between two logits rows.
pub open spec fn p_v() -> ParamId {
    ParamId(32)
}

pub open spec fn p_vrow() -> ParamId {
    ParamId(33)
}

/// Elements of a rank's head slice and of the whole head weight.
pub open spec fn p_hs() -> ParamId {
    ParamId(34)
}

pub open spec fn p_hw() -> ParamId {
    ParamId(35)
}

/// `-S`: a view guard states `e - q * S >= 0` as `e + q * (-S)` (a stride term has no coefficient).
pub open spec fn p_nshare() -> ParamId {
    ParamId(36)
}

/// The bytes from block 0's row `i` element `c` to block 1's, less `elem_bytes() * S` (the guard's
/// shift of `e`): `elem_bytes() * S * (cap - 1)`.
pub open spec fn p_qstride() -> ParamId {
    ParamId(37)
}

/// The number of ranks the gather collects from: the served permute's `world` argument, pinned
/// to 2. It bounds the rank-major view's block coordinate.
pub open spec fn p_world() -> ParamId {
    ParamId(71)
}

pub open spec fn b_hslice(r: nat) -> BufferId {
    BufferId(30 + r)
}

pub open spec fn b_hhost() -> BufferId {
    BufferId(32)
}

pub open spec fn b_share(r: nat) -> BufferId {
    BufferId(34 + r)
}

pub open spec fn b_gather(q: nat) -> BufferId {
    BufferId(36 + q)
}

pub open spec fn b_logits(q: nat) -> BufferId {
    BufferId(40 + q)
}

/// Rank `r`'s final norm rows, on device `r`.
pub open spec fn b_fnorm(r: nat) -> BufferId {
    BufferId(50 + r)
}

pub open spec fn t_hslice(r: nat) -> Tile {
    Tile {
        buffer: b_hslice(r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_same(),
        len: p_hs(),
    }
}

pub open spec fn t_hupload(r: nat) -> Tile {
    Tile { buffer: b_hslice(r), width: elem_bytes(), items: None, stride: p_same(), len: p_hs() }
}

pub open spec fn t_hhost() -> Tile {
    Tile { buffer: b_hhost(), width: elem_bytes(), items: None, stride: p_same(), len: p_hw() }
}

pub open spec fn t_share(r: nat) -> Tile {
    Tile {
        buffer: b_share(r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_shrow(),
        len: p_share(),
    }
}

pub open spec fn t_logits(q: nat) -> Tile {
    Tile {
        buffer: b_logits(q),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_vrow(),
        len: p_v(),
    }
}

/// Rank `r`'s final norm rows: `n` elements a row, packed as the sum's rows (`p_row()`).
pub open spec fn t_fnorm(r: nat) -> Tile {
    Tile {
        buffer: b_fnorm(r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_row(),
        len: p_n(),
    }
}

// ---------------------------------------------------------------- The rank-major view
/// Element `e` of item `i` at the point `(i, 0, e, k)` whose `k` is `e`'s block:
/// `0 <= e - k * S < S`.
pub open spec fn rm_lo() -> Affine {
    aff(
        Linear {
            constant: 0,
            terms: seq![(1int, dim(2))],
            stride_terms: seq![(DimId(3), p_nshare())],
        },
        seq![],
    )
}

pub open spec fn rm_hi() -> Affine {
    aff(
        Linear {
            constant: -1,
            terms: seq![(1int, Var::Param(p_share())), (-1int, dim(2))],
            stride_terms: seq![(DimId(3), p_share())],
        },
        seq![],
    )
}

/// The element's bytes: `elem_bytes() * e + i * p_shrow() + k * p_qstride()`, that is block `k`,
/// row `i`, column `e - k * S`.
pub open spec fn rm_cell(q: nat) -> Cell {
    Cell {
        buffer: b_gather(q),
        offset: aff(
            Linear {
                constant: 0,
                terms: seq![(elem_bytes() as int, dim(2))],
                stride_terms: seq![(DimId(0), p_shrow()), (DimId(3), p_qstride())],
            },
            seq![],
        ),
        dtype: DType { width: elem_bytes() },
    }
}

/// Rank `q`'s rank-major copy of the logits: point `(item, 0, element, block)`. Opaque:
/// `lemma_rank_major_view` states its fields.
#[verifier::opaque]
pub open spec fn rm_view(q: nat, codec: CodecId) -> View {
    View {
        rank: 4,
        bounds: seq![param(p_b()), lin(1, seq![]), param(p_v()), param(p_world())],
        guards: seq![rm_lo(), rm_hi()],
        cells: seq![rm_cell(q)],
        write_units: seq![rm_cell(q)],
        codec,
        lane: lin(0, seq![]),
    }
}

pub proof fn lemma_rank_major_view(q: nat, codec: CodecId)
    ensures
        rm_view(q, codec).rank == 4,
        rm_view(q, codec).bounds == seq![
            param(p_b()),
            lin(1, seq![]),
            param(p_v()),
            param(p_world()),
        ],
        rm_view(q, codec).guards == seq![rm_lo(), rm_hi()],
        rm_view(q, codec).cells == seq![rm_cell(q)],
        rm_view(q, codec).write_units == seq![rm_cell(q)],
        rm_view(q, codec).codec == codec,
        rm_view(q, codec).lane == lin(0, seq![]),
{
    reveal(rm_view);
}

/// The view's arguments: `b` items, shares of `s` elements packed in rows, `cap >= b` rows a block.
pub open spec fn rm_ok(args: Args, q: nat, b: nat, s: nat, cap: nat) -> bool {
    &&& args.ints.contains_key(p_b()) && args.ints[p_b()] == b
    &&& args.ints.contains_key(p_share()) && args.ints[p_share()] == s
    &&& args.ints.contains_key(p_nshare()) && args.ints[p_nshare()] == -s
    &&& args.ints.contains_key(p_v()) && args.ints[p_v()] == 2 * s
    &&& args.ints.contains_key(p_shrow()) && args.ints[p_shrow()] == elem_bytes() * s
    &&& args.ints.contains_key(p_qstride()) && args.ints[p_qstride()] == elem_bytes() * s * (cap
        - 1)
    &&& args.ints.contains_key(p_world()) && args.ints[p_world()] == 2
    &&& args.base.contains_key(b_gather(q))
    &&& b <= cap
    &&& 1 <= s
}

// ---------------------------------------------------------------- The two local kernels
/// Rank `r`'s final norm: the RMS norm of the sum, where the all-reduce left it, into the rank's
/// final norm rows. Opaque: `lemma_fnorm_local` states its fields.
#[verifier::opaque]
pub open spec fn fnorm_local(r: nat, codec: CodecId) -> Local {
    Local {
        launch: rank_launch(10, r, seq![b_acc(r), b_fnorm(r)]),
        op: op_fnorm(),
        items: param(p_b()),
        len: param(p_n()),
        ins: seq![row_view(r, codec)],
        out: tile_view(t_fnorm(r), codec),
        side_reads: seq![],
        side_writes: seq![],
    }
}

pub proof fn lemma_fnorm_local(r: nat, codec: CodecId)
    ensures
        fnorm_local(r, codec).launch == rank_launch(10, r, seq![b_acc(r), b_fnorm(r)]),
        fnorm_local(r, codec).op == op_fnorm(),
        fnorm_local(r, codec).items == param(p_b()),
        fnorm_local(r, codec).len == param(p_n()),
        fnorm_local(r, codec).ins.len() == 1,
        fnorm_local(r, codec).ins[0] == row_view(r, codec),
        fnorm_local(r, codec).out == tile_view(t_fnorm(r), codec),
        fnorm_local(r, codec).side_reads == Seq::<View>::empty(),
        fnorm_local(r, codec).side_writes == Seq::<View>::empty(),
{
    reveal(fnorm_local);
}

/// Opaque: `lemma_fnorm_names` states its fields.
#[verifier::opaque]
pub open spec fn fnorm_names(r: nat) -> LocalNames {
    LocalNames { ins: seq![item_target(n_sum())], out: item_target(n_fnorm(r)) }
}

pub proof fn lemma_fnorm_names(r: nat)
    ensures
        fnorm_names(r).ins.len() == 1,
        fnorm_names(r).ins[0] == item_target(n_sum()),
        fnorm_names(r).out == item_target(n_fnorm(r)),
{
    reveal(fnorm_names);
}

/// Rank `r`'s share: its head slice times its copy of the final norm. Opaque: `lemma_share_local`
/// states its fields.
#[verifier::opaque]
pub open spec fn share_local(r: nat, codec: CodecId) -> Local {
    Local {
        launch: rank_launch(5, r, seq![b_hslice(r), b_fnorm(r), b_share(r)]),
        op: op_hpart(r),
        items: param(p_b()),
        len: param(p_share()),
        ins: seq![tile_view(t_hslice(r), codec), tile_view(t_fnorm(r), codec)],
        out: tile_view(t_share(r), codec),
        side_reads: seq![],
        side_writes: seq![],
    }
}

pub proof fn lemma_share_local(r: nat, codec: CodecId)
    ensures
        share_local(r, codec).launch == rank_launch(
            5,
            r,
            seq![b_hslice(r), b_fnorm(r), b_share(r)],
        ),
        share_local(r, codec).op == op_hpart(r),
        share_local(r, codec).items == param(p_b()),
        share_local(r, codec).len == param(p_share()),
        share_local(r, codec).ins.len() == 2,
        share_local(r, codec).ins[0] == tile_view(t_hslice(r), codec),
        share_local(r, codec).ins[1] == tile_view(t_fnorm(r), codec),
        share_local(r, codec).out == tile_view(t_share(r), codec),
        share_local(r, codec).side_reads == Seq::<View>::empty(),
        share_local(r, codec).side_writes == Seq::<View>::empty(),
{
    reveal(share_local);
}

/// Opaque: `lemma_share_names` states its fields.
#[verifier::opaque]
pub open spec fn share_names(r: nat) -> LocalNames {
    LocalNames {
        ins: seq![load_target(n_hslice(r)), item_target(n_fnorm(r))],
        out: item_target(n_hpart(r)),
    }
}

pub proof fn lemma_share_names(r: nat)
    ensures
        share_names(r).ins.len() == 2,
        share_names(r).ins[0] == load_target(n_hslice(r)),
        share_names(r).ins[1] == item_target(n_fnorm(r)),
        share_names(r).out == item_target(n_hpart(r)),
{
    reveal(share_names);
}

// ---------------------------------------------------------------- The gather and the permute
pub open spec fn gather_event(codec: CodecId) -> AtomicEvent {
    AtomicEvent {
        launches: seq![
            group_launch(6, 0, seq![b_share(0), b_gather(0)]),
            group_launch(6, 1, seq![b_share(1), b_gather(1)]),
        ],
        preds: seq![],
        reads: seq![tile_view(t_share(0), codec), tile_view(t_share(1), codec)],
        writes: seq![rm_view(0, codec), rm_view(1, codec)],
        int_pre: seq![],
        int_post: seq![],
    }
}

/// The joint all-gather: one atomic event with a launch on each rank. Item `i` reads both ranks'
/// shares, computes the whole logits (`concat`, `V` long) and stores them on each rank rank-major.
/// Opaque: `lemma_gather_contract` states its fields.
#[verifier::opaque]
pub open spec fn gather_contract(codec: CodecId) -> KernelContract {
    KernelContract {
        events: seq![gather_event(codec)],
        items: aff(param(p_b()), seq![]),
        inputs: seq![
            port(tile_view(t_share(0), codec), one_member()),
            port(tile_view(t_share(1), codec), one_member()),
        ],
        body: seq![
            BodyNode {
                op: op_concat(),
                args: seq![Operand::Input(0), Operand::Input(1)],
                len: aff(param(p_v()), seq![]),
            },
        ],
        outputs: seq![
            out(rm_view(0, codec), Operand::Body(0)),
            out(rm_view(1, codec), Operand::Body(0)),
        ],
    }
}

pub proof fn lemma_gather_contract(codec: CodecId)
    ensures
        gather_contract(codec).events == seq![gather_event(codec)],
        gather_contract(codec).items == aff(param(p_b()), seq![]),
        gather_contract(codec).inputs.len() == 2,
        gather_contract(codec).inputs[0] == (port(tile_view(t_share(0), codec), one_member())),
        gather_contract(codec).inputs[1] == (port(tile_view(t_share(1), codec), one_member())),
        gather_contract(codec).body.len() == 1,
        gather_contract(codec).body[0].op == op_concat(),
        gather_contract(codec).body[0].args == seq![Operand::Input(0), Operand::Input(1)],
        gather_contract(codec).body[0].len == aff(param(p_v()), seq![]),
        gather_contract(codec).outputs.len() == 2,
        gather_contract(codec).outputs[0] == out(rm_view(0, codec), Operand::Body(0)),
        gather_contract(codec).outputs[1] == out(rm_view(1, codec), Operand::Body(0)),
{
    reveal(gather_contract);
}

/// The gather's names: the two shares in, the logits out on both ranks. Opaque:
/// `lemma_gather_binding` states its fields.
#[verifier::opaque]
pub open spec fn gather_binding() -> Binding {
    Binding {
        body_nodes: seq![n_logits()],
        item_group: item_target(n_logits()).group,
        item_index: item_target(n_logits()).index,
        inputs: seq![item_target(n_hpart(0)), item_target(n_hpart(1))],
        outputs: seq![item_target(n_logits()), item_target(n_logits())],
    }
}

pub proof fn lemma_gather_binding()
    ensures
        gather_binding().body_nodes == seq![n_logits()],
        gather_binding().item_group == item_target(n_logits()).group,
        gather_binding().item_index == item_target(n_logits()).index,
        gather_binding().inputs == seq![item_target(n_hpart(0)), item_target(n_hpart(1))],
        gather_binding().outputs == seq![item_target(n_logits()), item_target(n_logits())],
{
    reveal(gather_binding);
}

pub open spec fn permute_event(q: nat, codec: CodecId) -> AtomicEvent {
    AtomicEvent {
        launches: seq![rank_launch(7, q, seq![b_gather(q), b_logits(q)])],
        preds: seq![],
        reads: seq![rm_view(q, codec)],
        writes: seq![tile_view(t_logits(q), codec)],
        int_pre: seq![],
        int_post: seq![],
    }
}

/// Rank `q`'s permute: a copy (no body node) of the logits from the rank-major view into row-major
/// rows. Opaque: `lemma_permute_contract` states its fields.
#[verifier::opaque]
pub open spec fn permute_contract(q: nat, codec: CodecId) -> KernelContract {
    KernelContract {
        events: seq![permute_event(q, codec)],
        items: aff(param(p_b()), seq![]),
        inputs: seq![port(rm_view(q, codec), one_member())],
        body: seq![],
        outputs: seq![out(tile_view(t_logits(q), codec), Operand::Input(0))],
    }
}

pub proof fn lemma_permute_contract(q: nat, codec: CodecId)
    ensures
        permute_contract(q, codec).events == seq![permute_event(q, codec)],
        permute_contract(q, codec).items == aff(param(p_b()), seq![]),
        permute_contract(q, codec).inputs == seq![port(rm_view(q, codec), one_member())],
        permute_contract(q, codec).body.len() == 0,
        permute_contract(q, codec).outputs == seq![
            out(tile_view(t_logits(q), codec), Operand::Input(0)),
        ],
{
    reveal(permute_contract);
}

/// The permute's names: the logits in, the same logits out (a copy). Opaque:
/// `lemma_permute_binding` states its fields.
#[verifier::opaque]
pub open spec fn permute_binding() -> Binding {
    Binding {
        body_nodes: seq![],
        item_group: item_target(n_logits()).group,
        item_index: item_target(n_logits()).index,
        inputs: seq![item_target(n_logits())],
        outputs: seq![item_target(n_logits())],
    }
}

pub proof fn lemma_permute_binding()
    ensures
        permute_binding().body_nodes == Seq::<GraphNodeId>::empty(),
        permute_binding().item_group == item_target(n_logits()).group,
        permute_binding().item_index == item_target(n_logits()).index,
        permute_binding().inputs == seq![item_target(n_logits())],
        permute_binding().outputs == seq![item_target(n_logits())],
{
    reveal(permute_binding);
}

// ---------------------------------------------------------------- Sizes and names
/// The sizes: `n` the sum and the final norm, `hs` a head slice, `hw` the head weight, `sh` a
/// share, `v` the logits.
pub struct HeadSizes {
    pub n: nat,
    pub hs: nat,
    pub hw: nat,
    pub sh: nat,
    pub v: nat,
}

/// Item `i` names a serving step that loads from the named load step, and the head's values have
/// their sizes.
pub open spec fn head_item(w: EvaluationContext, names: Names, z: HeadSizes, i: int) -> bool {
    let k = ItemKey { group: -2, index: i };
    &&& names.contains_key(k) && names.contains_key(load_key())
    &&& names[k].0 < w.step_graph.steps.len()
    &&& w.step_graph.steps[names[k].0 as int].stage == split_stage()
    &&& loads_from(w.step_graph, names[k], names[load_key()])
    &&& (w.operator_graph.lens)(step_id(names, i, n_sum())) == z.n
    &&& (w.operator_graph.lens)(step_id(names, i, n_fnorm(0))) == z.n
    &&& (w.operator_graph.lens)(step_id(names, i, n_fnorm(1))) == z.n
    &&& (w.operator_graph.lens)(step_id(names, i, n_hpart(0))) == z.sh
    &&& (w.operator_graph.lens)(step_id(names, i, n_hpart(1))) == z.sh
    &&& (w.operator_graph.lens)(step_id(names, i, n_logits())) == z.v
    &&& (w.operator_graph.lens)(load_id(names, n_hslice(0))) == z.hs
    &&& (w.operator_graph.lens)(load_id(names, n_hslice(1))) == z.hs
    &&& 0 < z.n && 0 < z.sh && 0 < z.v && 0 < z.hs
}

/// The batch's items are serving steps, all different.
pub open spec fn head_ok(w: EvaluationContext, names: Names, z: HeadSizes, b: nat) -> bool {
    &&& forall|i: int| 0 <= i < b ==> #[trigger] head_item(w, names, z, i)
    &&& forall|i: int, j: int|
        0 <= i < b && 0 <= j < b && i != j ==> #[trigger] names[ItemKey { group: -2, index: i }]
            != #[trigger] names[ItemKey { group: -2, index: j }]
}

/// The load key names a load step, where the head weight and its slices have their sizes.
pub open spec fn head_load_ok(w: EvaluationContext, names: Names, z: HeadSizes) -> bool {
    &&& names.contains_key(load_key())
    &&& names[load_key()].0 < w.step_graph.steps.len()
    &&& w.step_graph.steps[names[load_key()].0 as int].stage == load_stage()
    &&& (w.operator_graph.lens)(load_id(names, n_hw())) == z.hw
    &&& (w.operator_graph.lens)(load_id(names, n_hslice(0))) == z.hs
    &&& (w.operator_graph.lens)(load_id(names, n_hslice(1))) == z.hs
    &&& 0 < z.hw && 0 < z.hs
}

// ---------------------------------------------------------------- Names at a point
/// A serving unit's item `i` is step `names[(-2, i)]`.
proof fn lemma_head_serve_step(
    m: Mem,
    args: Args,
    names: Names,
    ln: LocalNames,
    n: GraphNodeId,
    i: int,
)
    requires
        ln.out == item_target(n),
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        item_step(m, args, names, local_binding(ln), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
{
    lemma_local_bound(ln);
    lemma_item_key(m, args, seq![i], n);
}

/// A port that names node `n` of the item's step.
proof fn lemma_head_serve_member(m: Mem, args: Args, names: Names, n: GraphNodeId, i: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        member_id(m, args, names, item_target(n), i, 0) == Some(step_id(names, i, n)),
{
    lemma_item_key(m, args, seq![i, 0], n);
    lemma_item_target(n);
}

/// A port that names node `n` of the load step.
proof fn lemma_head_load_member(m: Mem, args: Args, names: Names, n: GraphNodeId, i: int)
    requires
        names.contains_key(load_key()),
    ensures
        member_id(m, args, names, load_target(n), i, 0) == Some(load_id(names, n)),
{
    lemma_load_key(m, args, seq![i, 0], n);
    lemma_load_target(n);
}

proof fn lemma_head_key_dims(n: GraphNodeId)
    ensures
        affine_dims_below(item_target(n).group, 1),
        affine_dims_below(item_target(n).index, 1),
        affine_dims_below(load_target(n).group, 1),
        affine_dims_below(load_target(n).index, 1),
        target_no_index_words(item_target(n)),
        target_no_index_words(load_target(n)),
{
    lemma_item_target(n);
    lemma_load_target(n);
}

/// A tile output: `b` items, owned and defined.
proof fn lemma_head_tile_out(m: Mem, args: Args, l: Local, t: Tile, codec: CodecId, b: nat, n: nat)
    requires
        tile_packed(args, t, b, n),
        l.out == tile_view(t, codec),
        l.items == tile_items(t),
    ensures
        local_out(l, args, m, b),
{
    lemma_tile_view(t, codec);
    lemma_tile_items(args, Seq::empty(), t, b, n);
    lemma_tile_within(m, args, t, codec, b, n);
    lemma_tile_injective(m, args, t, codec, b, n);
    lemma_tile_defined(m, args, t, codec, b, n);
}

/// Two items of a batch are two steps.
proof fn lemma_head_distinct(
    w: EvaluationContext,
    names: Names,
    z: HeadSizes,
    b: nat,
    args: Args,
    m: Mem,
    ln: LocalNames,
    n: GraphNodeId,
)
    requires
        head_ok(w, names, z, b),
        ln.out == item_target(n),
    ensures
        forall|i1: int, i2: int|
            0 <= i1 < b && 0 <= i2 < b && i1 != i2 ==> #[trigger] item_step(
                m,
                args,
                names,
                local_binding(ln),
                i1,
            ) != #[trigger] item_step(m, args, names, local_binding(ln), i2),
{
    assert forall|i1: int, i2: int|
        0 <= i1 < b && 0 <= i2 < b && i1 != i2 implies #[trigger] item_step(
        m,
        args,
        names,
        local_binding(ln),
        i1,
    ) != #[trigger] item_step(m, args, names, local_binding(ln), i2) by {
        assert(head_item(w, names, z, i1) && head_item(w, names, z, i2));
        lemma_head_serve_step(m, args, names, ln, n, i1);
        lemma_head_serve_step(m, args, names, ln, n, i2);
    }
}

// ---------------------------------------------------------------- The final norm
/// The final norm's graph node and views, and it reads no index word.
proof fn lemma_fnorm_static(w: EvaluationContext, r: nat, codec: CodecId)
    requires
        is_split_head(w.operator_graph),
        r < 2,
    ensures
        local_node(w.operator_graph, fnorm_local(r, codec), fnorm_names(r)),
        local_no_index_words(fnorm_local(r, codec), fnorm_names(r)),
{
    lemma_fnorm_local(r, codec);
    lemma_fnorm_names(r);
    lemma_fnorm_node(w.operator_graph, r);
    lemma_head_key_dims(n_sum());
    lemma_head_key_dims(n_fnorm(r));
    lemma_item_target(n_sum());
    lemma_item_target(n_fnorm(r));
    lemma_row_view(r, codec);
    lemma_tile_no_index_words(t_fnorm(r), codec);
}

/// Item `i` of the final norm is its step's copy, and it reads the step's sum, whole, where the
/// all-reduce left it.
// verus-lint: allow(spinoff-prover-cap): rlimit 456k -> 371k with the spinoff; without its hides it costs 456k
#[verifier::spinoff_prover]
proof fn lemma_fnorm_item(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        args_ok(args, b, z.n),
        tile_ok(args, t_fnorm(r), b, z.n),
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        local_item(w, fnorm_local(r, codec), fnorm_names(r), args, names, m, i),
        local_port(w, fnorm_local(r, codec), fnorm_names(r), args, names, m, 0, i),
{
    reveal(local_item);
    reveal(local_port);
    let s = names[ItemKey { group: -2, index: i }];
    lemma_fnorm_local(r, codec);
    lemma_fnorm_names(r);
    lemma_fnorm_node(w.operator_graph, r);
    lemma_item_target(n_sum());
    lemma_item_target(n_fnorm(r));
    lemma_head_serve_step(m, args, names, fnorm_names(r), n_fnorm(r), i);
    lemma_head_serve_member(m, args, names, n_sum(), i);
    lemma_now_window(w.step_graph, s, n_sum());
    lemma_lin_var(args, seq![i], Var::Param(p_n()), z.n as int);
    lemma_head_row_covered(m, args, r, codec, b, z.n, i);
    lemma_tile_row(m, args, t_fnorm(r), codec, b, z.n, i);
}

/// **The final norm's binding is valid** on each rank: every item normalizes its step's sum into
/// the rank's rows.
pub proof fn lemma_fnorm_ok(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        args_ok(args, b, z.n),
        tile_packed(args, t_fnorm(r), b, z.n),
        head_ok(w, names, z, b),
    ensures
        local_ok(w, fnorm_local(r, codec), fnorm_names(r), args, names, m, b),
        local_no_index_words(fnorm_local(r, codec), fnorm_names(r)),
        binding_ok(
            w,
            local_contract(fnorm_local(r, codec)),
            local_binding(fnorm_names(r)),
            args,
            names,
            m,
        ),
{
    let (l, ln) = (fnorm_local(r, codec), fnorm_names(r));
    lemma_fnorm_local(r, codec);
    lemma_fnorm_names(r);
    lemma_fnorm_static(w, r, codec);
    lemma_head_tile_out(m, args, l, t_fnorm(r), codec, b, z.n);
    assert forall|i: int| 0 <= i < b implies #[trigger] local_item(w, l, ln, args, names, m, i) by {
        assert(head_item(w, names, z, i));
        lemma_fnorm_item(w, r, codec, args, names, m, z, b, i);
    }
    assert forall|p: int, i: int| 0 <= p < l.ins.len() && 0 <= i < b implies #[trigger] local_port(
        w,
        l,
        ln,
        args,
        names,
        m,
        p,
        i,
    ) by {
        assert(head_item(w, names, z, i));
        lemma_fnorm_item(w, r, codec, args, names, m, z, b, i);
    }
    lemma_head_distinct(w, names, z, b, args, m, ln, n_fnorm(r));
    lemma_local_intro(w, l, ln, args, names, m, b);
    lemma_local_binding(w, l, ln, args, names, m, b);
}

// ---------------------------------------------------------------- The share
/// The share's graph node and views.
proof fn lemma_share_node(w: EvaluationContext, r: nat, codec: CodecId)
    requires
        is_split_head(w.operator_graph),
        r < 2,
    ensures
        local_node(w.operator_graph, share_local(r, codec), share_names(r)),
{
    lemma_share_local(r, codec);
    lemma_share_names(r);
    lemma_hpart_node(w.operator_graph, r);
    lemma_head_key_dims(n_hpart(r));
    lemma_load_target(n_hslice(r));
    lemma_item_target(n_fnorm(r));
    lemma_item_target(n_hpart(r));
    lemma_tile_no_index_words(t_hslice(r), codec);
    lemma_tile_no_index_words(t_share(r), codec);
    lemma_tile_no_index_words(t_fnorm(r), codec);
}

/// The share reads no index word.
proof fn lemma_share_words(r: nat, codec: CodecId)
    ensures
        local_no_index_words(share_local(r, codec), share_names(r)),
{
    lemma_share_local(r, codec);
    lemma_share_names(r);
    lemma_head_key_dims(n_hslice(r));
    lemma_head_key_dims(n_fnorm(r));
    lemma_head_key_dims(n_hpart(r));
    lemma_tile_no_index_words(t_hslice(r), codec);
    lemma_tile_no_index_words(t_share(r), codec);
    lemma_tile_no_index_words(t_fnorm(r), codec);
}

proof fn lemma_share_static(w: EvaluationContext, r: nat, codec: CodecId)
    requires
        is_split_head(w.operator_graph),
        r < 2,
    ensures
        local_node(w.operator_graph, share_local(r, codec), share_names(r)),
        local_no_index_words(share_local(r, codec), share_names(r)),
{
    lemma_share_node(w, r, codec);
    lemma_share_words(r, codec);
}

proof fn lemma_share_item(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        tile_ok(args, t_share(r), b, z.sh),
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        local_item(w, share_local(r, codec), share_names(r), args, names, m, i),
{
    reveal(local_item);
    lemma_share_local(r, codec);
    lemma_share_names(r);
    lemma_hpart_node(w.operator_graph, r);
    lemma_item_target(n_hpart(r));
    lemma_head_serve_step(m, args, names, share_names(r), n_hpart(r), i);
    lemma_lin_var(args, seq![i], Var::Param(p_share()), z.sh as int);
    lemma_tile_row(m, args, t_share(r), codec, b, z.sh, i);
}

/// The share's two graph inputs.
proof fn lemma_share_inputs(g: OperatorGraph, r: nat)
    requires
        is_split_head(g),
        r < 2,
    ensures
        g.nodes[n_hpart(r)].inputs[0] == loaded(n_hslice(r)),
        g.nodes[n_hpart(r)].inputs[1] == cur(n_fnorm(r)),
{
    lemma_hpart_node(g, r);
}

/// The share's slice port names the load step's slice, the one step of its load window.
proof fn lemma_share_slice_names(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        item_step(m, args, names, local_binding(share_names(r)), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
        window_steps(
            w.step_graph,
            names[ItemKey { group: -2, index: i }],
            w.operator_graph.nodes[share_names(r).out.node].inputs[0].window,
        ) == seq![names[load_key()]],
        member_id(m, args, names, share_names(r).ins[0], i, 0) == Some(
            ValueId { step: names[load_key()], node: share_names(r).ins[0].node },
        ),
{
    let s = names[ItemKey { group: -2, index: i }];
    lemma_share_names(r);
    lemma_share_inputs(w.operator_graph, r);
    lemma_item_target(n_hpart(r));
    lemma_head_serve_step(m, args, names, share_names(r), n_hpart(r), i);
    lemma_load_target(n_hslice(r));
    lemma_head_load_member(m, args, names, n_hslice(r), i);
    lemma_load_window(w.step_graph, s, names[load_key()], n_hslice(r));
}

/// The slice port's view: item `i`'s one member is the whole slice.
proof fn lemma_share_slice_row(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, hs: nat, i: int)
    requires
        tile_ok(args, t_hslice(r), b, hs),
        0 <= i < b,
    ensures
        member_len(args, share_local(r, codec).ins[0], i, 0) == hs,
        member_len_defined(args, share_local(r, codec).ins[0], i, 0),
        row_covered(m, args, share_local(r, codec).ins[0], i),
{
    lemma_share_local(r, codec);
    lemma_tile_row(m, args, t_hslice(r), codec, b, hs, i);
}

/// The share reads the one head slice of the load step.
proof fn lemma_share_slice(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        tile_ok(args, t_hslice(r), b, z.hs),
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        local_port(w, share_local(r, codec), share_names(r), args, names, m, 0, i),
{
    let s = names[ItemKey { group: -2, index: i }];
    let s0 = names[load_key()];
    lemma_share_names(r);
    lemma_load_target(n_hslice(r));
    lemma_share_slice_names(w, r, codec, args, names, m, z, b, i);
    lemma_share_slice_row(m, args, r, codec, b, z.hs, i);
    assert((w.operator_graph.lens)(ValueId { step: s0, node: share_names(r).ins[0].node }) == z.hs);
    lemma_port_intro(w, share_local(r, codec), share_names(r), args, names, m, 0, i, s, s0);
}

/// A rank's sum row is whole.
proof fn lemma_head_row_covered(m: Mem, args: Args, r: nat, codec: CodecId, b: nat, n: nat, i: int)
    requires
        args_ok(args, b, n),
        0 <= i < b,
    ensures
        member_len(args, row_view(r, codec), i, 0) == n,
        member_len_defined(args, row_view(r, codec), i, 0),
        row_covered(m, args, row_view(r, codec), i),
{
    lemma_row_view(r, codec);
    lemma_row_len(args, r, codec, b, n, i, 0);
    lemma_lin_var(args, seq![i, 0], Var::Param(p_n()), n as int);
    assert forall|e: int| 0 <= e < n implies #[trigger] has_point(
        m,
        args,
        row_view(r, codec),
        i,
        0,
        e,
    ) by {
        lemma_row_has_point(m, args, r, codec, b, n, i, e);
    }
}

/// Item `i` of the share runs at its name's step, and its norm input is that step's value.
proof fn lemma_share_fnorm_names(r: nat, args: Args, names: Names, m: Mem, i: int)
    requires
        r < 2,
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        item_step(m, args, names, local_binding(share_names(r)), i) == Some(
            names[ItemKey { group: -2, index: i }],
        ),
        member_id(m, args, names, item_target(n_fnorm(r)), i, 0) == Some(
            step_id(names, i, n_fnorm(r)),
        ),
{
    lemma_share_names(r);
    lemma_item_target(n_hpart(r));
    lemma_head_serve_step(m, args, names, share_names(r), n_hpart(r), i);
    lemma_item_target(n_fnorm(r));
    lemma_head_serve_member(m, args, names, n_fnorm(r), i);
}

/// Item `i` has a name, and rank `r`'s final norm has its length there.
proof fn lemma_head_fnorm_len(w: EvaluationContext, names: Names, z: HeadSizes, i: int, r: nat)
    requires
        r < 2,
        head_item(w, names, z, i),
    ensures
        names.contains_key(ItemKey { group: -2, index: i }),
        (w.operator_graph.lens)(step_id(names, i, n_fnorm(r))) == z.n && 0 < z.n,
{
}

/// The share reads the norm of its own step.
proof fn lemma_share_fnorm_window(w: EvaluationContext, r: nat, s: StepId)
    requires
        is_split_head(w.operator_graph),
        r < 2,
    ensures
        window_steps(
            w.step_graph,
            s,
            w.operator_graph.nodes[share_names(r).out.node].inputs[1].window,
        ) == seq![s],
{
    lemma_share_names(r);
    lemma_share_inputs(w.operator_graph, r);
    lemma_item_target(n_hpart(r));
    lemma_now_window(w.step_graph, s, n_fnorm(r));
}

/// The share reads its rank's copy of the final norm, at the current step.
proof fn lemma_share_fnorm(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
    i: int,
)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        tile_ok(args, t_fnorm(r), b, z.n),
        0 <= i < b,
        head_item(w, names, z, i),
    ensures
        local_port(w, share_local(r, codec), share_names(r), args, names, m, 1, i),
{
    lemma_head_fnorm_len(w, names, z, i, r);
    let s = names[ItemKey { group: -2, index: i }];
    lemma_share_local(r, codec);
    lemma_share_names(r);
    lemma_share_fnorm_names(r, args, names, m, i);
    lemma_item_target(n_fnorm(r));
    lemma_share_fnorm_window(w, r, s);
    lemma_tile_row(m, args, t_fnorm(r), codec, b, z.n, i);
    lemma_port_intro(w, share_local(r, codec), share_names(r), args, names, m, 1, i, s, s);
}

/// **The share's binding is valid** on each rank: every item reads the one uploaded head slice and
/// its rank's final norm row.
pub proof fn lemma_share_ok(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: HeadSizes,
    b: nat,
)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        tile_ok(args, t_fnorm(r), b, z.n),
        tile_ok(args, t_hslice(r), b, z.hs),
        tile_packed(args, t_share(r), b, z.sh),
        head_ok(w, names, z, b),
    ensures
        local_ok(w, share_local(r, codec), share_names(r), args, names, m, b),
        local_no_index_words(share_local(r, codec), share_names(r)),
        binding_ok(
            w,
            local_contract(share_local(r, codec)),
            local_binding(share_names(r)),
            args,
            names,
            m,
        ),
{
    let (l, ln) = (share_local(r, codec), share_names(r));
    lemma_share_local(r, codec);
    lemma_share_names(r);
    lemma_share_static(w, r, codec);
    lemma_head_tile_out(m, args, l, t_share(r), codec, b, z.sh);
    assert forall|i: int| 0 <= i < b implies #[trigger] local_item(w, l, ln, args, names, m, i) by {
        assert(head_item(w, names, z, i));
        lemma_share_item(w, r, codec, args, names, m, z, b, i);
    }
    assert forall|p: int, i: int| 0 <= p < l.ins.len() && 0 <= i < b implies #[trigger] local_port(
        w,
        l,
        ln,
        args,
        names,
        m,
        p,
        i,
    ) by {
        assert(head_item(w, names, z, i));
        if p == 0 {
            lemma_share_slice(w, r, codec, args, names, m, z, b, i);
        } else {
            lemma_share_fnorm(w, r, codec, args, names, m, z, b, i);
        }
    }
    lemma_head_distinct(w, names, z, b, args, m, ln, n_hpart(r));
    lemma_local_intro(w, l, ln, args, names, m, b);
    lemma_local_binding(w, l, ln, args, names, m, b);
}

} // verus!
