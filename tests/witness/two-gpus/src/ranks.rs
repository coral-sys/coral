//! The units a rank runs alone: its copy of the norm and its part of the sum, each serving step,
//! and the upload of its weight slice, once, in the load step. Each is a `local` unit, so its
//! binding and its step follow from `local_ok`.
use crate::local::*;
use crate::model::*;
#[cfg(verus_keep_ghost)]
use crate::sampler::sample_codecs;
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
/// Elements of a hidden row, and the bytes between two.
pub open spec fn p_h() -> ParamId {
    ParamId(13)
}

pub open spec fn p_hrow() -> ParamId {
    ParamId(14)
}

/// Bytes an element of the input row takes: one `u32` word, since a session takes in a client's row
/// as integer words.
pub open spec fn row_elem_bytes() -> nat {
    4
}

/// The bytes between two input rows.
pub open spec fn p_xrow() -> ParamId {
    ParamId(18)
}

/// Elements of a rank's weight slice and of the whole weight.
pub open spec fn p_s() -> ParamId {
    ParamId(15)
}

pub open spec fn p_w() -> ParamId {
    ParamId(16)
}

/// Zero: every item reads the one slice.
pub open spec fn p_same() -> ParamId {
    ParamId(17)
}

/// The number format of the input row: the sampler's words' (`u32`).
pub open spec fn row_codec(codec: CodecId) -> CodecId {
    sample_codecs(codec).word
}

/// Rank `r`'s input rows, norm rows and weight slice, and the host's copy of the weight.
pub open spec fn t_x(r: nat) -> Tile {
    Tile {
        buffer: BufferId(20 + r),
        width: row_elem_bytes(),
        items: Some(p_b()),
        stride: p_xrow(),
        len: p_h(),
    }
}

pub open spec fn t_norm(r: nat) -> Tile {
    Tile {
        buffer: BufferId(22 + r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_hrow(),
        len: p_h(),
    }
}

/// The served norm is fused with the residual add before it: it also reads the residual rows and
/// the norm weight, writes the new residual rows, and has a sticky error word (an atomic or: read
/// and written). This model's norm reads one input and writes one output, so these are side views:
/// the contract lists their bytes and claims nothing about the new residual's value or the error
/// word's meaning.
pub open spec fn t_resid(r: nat) -> Tile {
    Tile {
        buffer: BufferId(60 + r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_hrow(),
        len: p_h(),
    }
}

/// The norm weight: one row of `p_h()`, read by every item.
pub open spec fn t_nweight(r: nat) -> Tile {
    Tile {
        buffer: BufferId(62 + r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_same(),
        len: p_h(),
    }
}

pub open spec fn t_resid_out(r: nat) -> Tile {
    Tile {
        buffer: BufferId(64 + r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_hrow(),
        len: p_h(),
    }
}

/// The error word: 4 bytes, as two 2-byte cells (`p_errn()` = 2), the same for every item.
pub open spec fn p_errn() -> ParamId {
    ParamId(70)
}

pub open spec fn t_err(r: nat) -> Tile {
    Tile {
        buffer: BufferId(66 + r),
        width: elem_bytes(),
        items: None,
        stride: p_same(),
        len: p_errn(),
    }
}

/// The slice as a batch reads it, and as the upload writes it.
pub open spec fn t_slice(r: nat) -> Tile {
    Tile {
        buffer: BufferId(24 + r),
        width: elem_bytes(),
        items: Some(p_b()),
        stride: p_same(),
        len: p_s(),
    }
}

pub open spec fn t_upload(r: nat) -> Tile {
    Tile {
        buffer: BufferId(24 + r),
        width: elem_bytes(),
        items: None,
        stride: p_same(),
        len: p_s(),
    }
}

pub open spec fn t_host() -> Tile {
    Tile { buffer: BufferId(26), width: elem_bytes(), items: None, stride: p_same(), len: p_w() }
}

/// The load step's key: a negative group, which no item has.
pub open spec fn load_key() -> ItemKey {
    ItemKey { group: -1, index: 0 }
}

/// The load step's value of `n`, at every point. Opaque: `lemma_load_target` states its fields.
#[verifier::opaque]
pub open spec fn load_target(n: GraphNodeId) -> TargetName {
    target(n, aff(lin(-1, seq![]), seq![]), aff(lin(0, seq![]), seq![]), elem_affine())
}

pub proof fn lemma_load_target(n: GraphNodeId)
    ensures
        load_target(n).node == n,
        load_target(n).group == aff(lin(-1, seq![]), seq![]),
        load_target(n).index == aff(lin(0, seq![]), seq![]),
        load_target(n).element == elem_affine(),
        load_target(n).pin.get() is None,
{
    lemma_no_pin();
    reveal(load_target);
}

// ---------------------------------------------------------------- The three kernels
/// The norm on rank `r`.
pub open spec fn norm_local(r: nat, codec: CodecId) -> Local {
    Local {
        launch: rank_launch(
            1,
            r,
            seq![
                t_x(r).buffer,
                t_resid(r).buffer,
                t_nweight(r).buffer,
                t_err(r).buffer,
                t_norm(r).buffer,
                t_resid_out(r).buffer,
            ],
        ),
        op: op_norm(),
        items: param(p_b()),
        len: param(p_h()),
        ins: seq![tile_view(t_x(r), row_codec(codec))],
        out: tile_view(t_norm(r), codec),
        side_reads: seq![
            tile_view(t_resid(r), codec),
            tile_view(t_nweight(r), codec),
            tile_view(t_err(r), codec),
        ],
        side_writes: seq![tile_view(t_resid_out(r), codec), tile_view(t_err(r), codec)],
    }
}

pub open spec fn norm_names(r: nat) -> LocalNames {
    LocalNames { ins: seq![item_target(n_x())], out: item_target(n_norm(r)) }
}

/// Rank `r`'s part of the sum: its slice times its norm rows, into the rows the all-reduce sums in
/// place. Opaque: `lemma_part_local` states its fields.
#[verifier::opaque]
pub open spec fn part_local(r: nat, codec: CodecId) -> Local {
    Local {
        launch: rank_launch(2, r, seq![t_slice(r).buffer, t_norm(r).buffer, b_acc(r)]),
        op: op_part(r),
        items: param(p_b()),
        len: param(p_n()),
        ins: seq![tile_view(t_slice(r), codec), tile_view(t_norm(r), codec)],
        out: row_view(r, codec),
        side_reads: seq![],
        side_writes: seq![],
    }
}

/// Opaque: `lemma_part_names` states its fields.
#[verifier::opaque]
pub open spec fn part_names(r: nat) -> LocalNames {
    LocalNames {
        ins: seq![load_target(n_slice(r)), item_target(n_norm(r))],
        out: item_target(n_part(r)),
    }
}

pub proof fn lemma_part_local(r: nat, codec: CodecId)
    ensures
        part_local(r, codec).op == op_part(r),
        part_local(r, codec).items == param(p_b()),
        part_local(r, codec).len == param(p_n()),
        part_local(r, codec).ins.len() == 2,
        part_local(r, codec).ins[0] == tile_view(t_slice(r), codec),
        part_local(r, codec).ins[1] == tile_view(t_norm(r), codec),
        part_local(r, codec).out == row_view(r, codec),
        part_local(r, codec).side_reads == Seq::<View>::empty(),
        part_local(r, codec).side_writes == Seq::<View>::empty(),
{
    reveal(part_local);
}

pub proof fn lemma_part_names(r: nat)
    ensures
        part_names(r).ins.len() == 2,
        part_names(r).ins[0] == load_target(n_slice(r)),
        part_names(r).ins[1] == item_target(n_norm(r)),
        part_names(r).out == item_target(n_part(r)),
{
    reveal(part_names);
}

// ---------------------------------------------------------------- Arguments and names
/// The sizes: `h` a hidden row, `s` a slice, `n` a sum, `w` the weight.
pub struct RankSizes {
    pub h: nat,
    pub s: nat,
    pub n: nat,
    pub w: nat,
}

/// The value of the load step's node `n`.
pub open spec fn load_id(names: Names, n: GraphNodeId) -> ValueId {
    ValueId { step: names[load_key()], node: n }
}

pub open spec fn step_id(names: Names, i: int, n: GraphNodeId) -> ValueId {
    ValueId { step: names[ItemKey { group: -2, index: i }], node: n }
}

/// Item `i` names a serving step that loads from the named load step, and rank `r`'s values have
/// their sizes.
pub open spec fn serve_item(
    w: EvaluationContext,
    names: Names,
    z: RankSizes,
    r: nat,
    i: int,
) -> bool {
    let k = ItemKey { group: -2, index: i };
    &&& names.contains_key(k) && names.contains_key(load_key())
    &&& names[k].0 < w.step_graph.steps.len()
    &&& w.step_graph.steps[names[k].0 as int].stage == split_stage()
    &&& loads_from(w.step_graph, names[k], names[load_key()])
    &&& (w.operator_graph.lens)(step_id(names, i, n_x())) == z.h
    &&& (w.operator_graph.lens)(step_id(names, i, n_norm(r))) == z.h
    &&& (w.operator_graph.lens)(step_id(names, i, n_part(r))) == z.n
    &&& (w.operator_graph.lens)(load_id(names, n_slice(r))) == z.s
    &&& 0 < z.h && 0 < z.n && 0 < z.s
}

/// The batch's items are serving steps, all different.
pub open spec fn serve_ok(
    w: EvaluationContext,
    names: Names,
    z: RankSizes,
    r: nat,
    b: nat,
) -> bool {
    &&& forall|i: int| 0 <= i < b ==> #[trigger] serve_item(w, names, z, r, i)
    &&& forall|i: int, j: int|
        0 <= i < b && 0 <= j < b && i != j ==> #[trigger] names[ItemKey { group: -2, index: i }]
            != #[trigger] names[ItemKey { group: -2, index: j }]
}

/// The load key names a load step, where the weight and rank `r`'s slice have their sizes.
pub open spec fn load_ok(w: EvaluationContext, names: Names, z: RankSizes, r: nat) -> bool {
    &&& names.contains_key(load_key())
    &&& names[load_key()].0 < w.step_graph.steps.len()
    &&& w.step_graph.steps[names[load_key()].0 as int].stage == load_stage()
    &&& (w.operator_graph.lens)(load_id(names, n_w())) == z.w
    &&& (w.operator_graph.lens)(load_id(names, n_slice(r))) == z.s
    &&& 0 < z.w && 0 < z.s
}

// ---------------------------------------------------------------- Names at a point
pub proof fn lemma_load_key(m: Mem, args: Args, pt: Point, n: GraphNodeId)
    ensures
        eval_affine(m, args, pt, load_target(n).group) == Some(-1int),
        eval_affine(m, args, pt, load_target(n).index) == Some(0int),
{
    lemma_load_target(n);
    lemma_lin_const(args, pt, -1);
    lemma_lin_const(args, pt, 0);
    lemma_aff_without_words(m, args, pt, lin(-1, seq![]));
    lemma_aff_without_words(m, args, pt, lin(0, seq![]));
}

/// A serving unit's item `i` is step `names[(-2, i)]`.
proof fn lemma_serve_step(m: Mem, args: Args, names: Names, ln: LocalNames, n: GraphNodeId, i: int)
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
proof fn lemma_serve_member(m: Mem, args: Args, names: Names, n: GraphNodeId, i: int)
    requires
        names.contains_key(ItemKey { group: -2, index: i }),
    ensures
        member_id(m, args, names, item_target(n), i, 0) == Some(step_id(names, i, n)),
{
    lemma_item_key(m, args, seq![i, 0], n);
    lemma_item_target(n);
}

/// A port that names node `n` of the load step.
proof fn lemma_load_member(m: Mem, args: Args, names: Names, n: GraphNodeId, i: int)
    requires
        names.contains_key(load_key()),
    ensures
        member_id(m, args, names, load_target(n), i, 0) == Some(load_id(names, n)),
{
    lemma_load_key(m, args, seq![i, 0], n);
    lemma_load_target(n);
}

/// A name's item key reads at most the item coordinate.
proof fn lemma_key_dims(n: GraphNodeId)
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

// ---------------------------------------------------------------- The norm
proof fn lemma_norm_static(w: EvaluationContext, r: nat, codec: CodecId)
    requires
        is_split(w.operator_graph),
        r < 2,
    ensures
        local_node(w.operator_graph, norm_local(r, codec), norm_names(r)),
        local_no_index_words(norm_local(r, codec), norm_names(r)),
{
    lemma_norm_node(w.operator_graph, r);
    lemma_key_dims(n_x());
    lemma_key_dims(n_norm(r));
    lemma_item_target(n_x());
    lemma_item_target(n_norm(r));
    lemma_tile_no_index_words(t_x(r), row_codec(codec));
    lemma_tile_no_index_words(t_norm(r), codec);
}

proof fn lemma_norm_item(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: RankSizes,
    b: nat,
    i: int,
)
    requires
        is_split(w.operator_graph),
        r < 2,
        tile_ok(args, t_x(r), b, z.h),
        tile_ok(args, t_norm(r), b, z.h),
        0 <= i < b,
        serve_item(w, names, z, r, i),
    ensures
        local_item(w, norm_local(r, codec), norm_names(r), args, names, m, i),
        local_port(w, norm_local(r, codec), norm_names(r), args, names, m, 0, i),
{
    reveal(local_item);
    reveal(local_port);
    let s = names[ItemKey { group: -2, index: i }];
    lemma_norm_node(w.operator_graph, r);
    lemma_item_target(n_x());
    lemma_item_target(n_norm(r));
    lemma_serve_step(m, args, names, norm_names(r), n_norm(r), i);
    lemma_serve_member(m, args, names, n_x(), i);
    lemma_now_window(w.step_graph, s, n_x());
    lemma_lin_var(args, seq![i], Var::Param(p_h()), z.h as int);
    lemma_tile_row(m, args, t_x(r), row_codec(codec), b, z.h, i);
    lemma_tile_row(m, args, t_norm(r), codec, b, z.h, i);
}

/// **The norm's binding is valid** on each rank.
pub proof fn lemma_norm_ok(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: RankSizes,
    b: nat,
)
    requires
        is_split(w.operator_graph),
        r < 2,
        tile_ok(args, t_x(r), b, z.h),
        tile_packed(args, t_norm(r), b, z.h),
        serve_ok(w, names, z, r, b),
    ensures
        local_ok(w, norm_local(r, codec), norm_names(r), args, names, m, b),
        local_no_index_words(norm_local(r, codec), norm_names(r)),
        binding_ok(
            w,
            local_contract(norm_local(r, codec)),
            local_binding(norm_names(r)),
            args,
            names,
            m,
        ),
{
    let (l, ln) = (norm_local(r, codec), norm_names(r));
    lemma_norm_static(w, r, codec);
    lemma_tile_out(m, args, l, t_norm(r), codec, b, z.h);
    assert forall|i: int| 0 <= i < b implies #[trigger] local_item(w, l, ln, args, names, m, i) by {
        assert(serve_item(w, names, z, r, i));
        lemma_norm_item(w, r, codec, args, names, m, z, b, i);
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
        assert(serve_item(w, names, z, r, i));
        lemma_norm_item(w, r, codec, args, names, m, z, b, i);
    }
    lemma_serve_distinct(w, names, z, r, b, args, m, ln, n_norm(r));
    lemma_local_intro(w, l, ln, args, names, m, b);
    lemma_local_binding(w, l, ln, args, names, m, b);
}

/// A tile output: `b` items, owned and defined.
proof fn lemma_tile_out(m: Mem, args: Args, l: Local, t: Tile, codec: CodecId, b: nat, n: nat)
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
proof fn lemma_serve_distinct(
    w: EvaluationContext,
    names: Names,
    z: RankSizes,
    r: nat,
    b: nat,
    args: Args,
    m: Mem,
    ln: LocalNames,
    n: GraphNodeId,
)
    requires
        serve_ok(w, names, z, r, b),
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
        assert(serve_item(w, names, z, r, i1) && serve_item(w, names, z, r, i2));
        lemma_serve_step(m, args, names, ln, n, i1);
        lemma_serve_step(m, args, names, ln, n, i2);
    }
}

// ---------------------------------------------------------------- The part of the sum
proof fn lemma_part_static(w: EvaluationContext, r: nat, codec: CodecId)
    requires
        is_split(w.operator_graph),
        r < 2,
    ensures
        local_node(w.operator_graph, part_local(r, codec), part_names(r)),
        local_no_index_words(part_local(r, codec), part_names(r)),
{
    lemma_part_local(r, codec);
    lemma_part_names(r);
    lemma_part_node(w.operator_graph, r);
    lemma_key_dims(n_slice(r));
    lemma_key_dims(n_norm(r));
    lemma_key_dims(n_part(r));
    lemma_load_target(n_slice(r));
    lemma_item_target(n_norm(r));
    lemma_item_target(n_part(r));
    lemma_tile_no_index_words(t_slice(r), codec);
    lemma_tile_no_index_words(t_norm(r), codec);
    lemma_row_view(r, codec);
}

proof fn lemma_part_item(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: RankSizes,
    b: nat,
    i: int,
)
    requires
        is_split(w.operator_graph),
        r < 2,
        args_ok(args, b, z.n),
        0 <= i < b,
        serve_item(w, names, z, r, i),
    ensures
        local_item(w, part_local(r, codec), part_names(r), args, names, m, i),
{
    reveal(local_item);
    lemma_part_local(r, codec);
    lemma_part_names(r);
    lemma_part_node(w.operator_graph, r);
    lemma_item_target(n_part(r));
    lemma_serve_step(m, args, names, part_names(r), n_part(r), i);
    lemma_lin_var(args, seq![i], Var::Param(p_n()), z.n as int);
    lemma_row_covered(m, args, r, codec, b, z.n, i);
}

/// The part's two graph inputs.
proof fn lemma_part_inputs(g: OperatorGraph, r: nat)
    requires
        is_split(g),
        r < 2,
    ensures
        g.nodes[n_part(r)].inputs[0] == loaded(n_slice(r)),
        g.nodes[n_part(r)].inputs[1] == cur(n_norm(r)),
{
    lemma_part_node(g, r);
}

/// The part reads the one slice of the load step.
proof fn lemma_part_slice(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: RankSizes,
    b: nat,
    i: int,
)
    requires
        is_split(w.operator_graph),
        r < 2,
        tile_ok(args, t_slice(r), b, z.s),
        0 <= i < b,
        serve_item(w, names, z, r, i),
    ensures
        local_port(w, part_local(r, codec), part_names(r), args, names, m, 0, i),
{
    let s = names[ItemKey { group: -2, index: i }];
    lemma_part_local(r, codec);
    lemma_part_names(r);
    lemma_part_inputs(w.operator_graph, r);
    lemma_item_target(n_part(r));
    lemma_serve_step(m, args, names, part_names(r), n_part(r), i);
    lemma_load_target(n_slice(r));
    lemma_load_member(m, args, names, n_slice(r), i);
    lemma_load_window(w.step_graph, s, names[load_key()], n_slice(r));
    lemma_tile_row(m, args, t_slice(r), codec, b, z.s, i);
    lemma_port_intro(
        w,
        part_local(r, codec),
        part_names(r),
        args,
        names,
        m,
        0,
        i,
        s,
        names[load_key()],
    );
}

/// The part reads its rank's norm row.
proof fn lemma_part_norm(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: RankSizes,
    b: nat,
    i: int,
)
    requires
        is_split(w.operator_graph),
        r < 2,
        tile_ok(args, t_norm(r), b, z.h),
        0 <= i < b,
        serve_item(w, names, z, r, i),
    ensures
        local_port(w, part_local(r, codec), part_names(r), args, names, m, 1, i),
{
    let s = names[ItemKey { group: -2, index: i }];
    lemma_part_local(r, codec);
    lemma_part_names(r);
    lemma_part_inputs(w.operator_graph, r);
    lemma_item_target(n_part(r));
    lemma_serve_step(m, args, names, part_names(r), n_part(r), i);
    lemma_item_target(n_norm(r));
    lemma_serve_member(m, args, names, n_norm(r), i);
    lemma_now_window(w.step_graph, s, n_norm(r));
    lemma_tile_row(m, args, t_norm(r), codec, b, z.h, i);
    lemma_port_intro(w, part_local(r, codec), part_names(r), args, names, m, 1, i, s, s);
}

/// **The part's binding is valid** on each rank: every item reads the one uploaded slice.
pub proof fn lemma_part_ok(
    w: EvaluationContext,
    r: nat,
    codec: CodecId,
    args: Args,
    names: Names,
    m: Mem,
    z: RankSizes,
    b: nat,
)
    requires
        is_split(w.operator_graph),
        r < 2,
        args_ok(args, b, z.n),
        tile_ok(args, t_slice(r), b, z.s),
        tile_ok(args, t_norm(r), b, z.h),
        serve_ok(w, names, z, r, b),
    ensures
        local_ok(w, part_local(r, codec), part_names(r), args, names, m, b),
        local_no_index_words(part_local(r, codec), part_names(r)),
        binding_ok(
            w,
            local_contract(part_local(r, codec)),
            local_binding(part_names(r)),
            args,
            names,
            m,
        ),
{
    let (l, ln) = (part_local(r, codec), part_names(r));
    lemma_part_local(r, codec);
    lemma_part_names(r);
    lemma_part_static(w, r, codec);
    lemma_row_out(m, args, l, r, codec, b, z.n);
    assert forall|i: int| 0 <= i < b implies #[trigger] local_item(w, l, ln, args, names, m, i) by {
        assert(serve_item(w, names, z, r, i));
        lemma_part_item(w, r, codec, args, names, m, z, b, i);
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
        assert(serve_item(w, names, z, r, i));
        if p == 0 {
            lemma_part_slice(w, r, codec, args, names, m, z, b, i);
        } else {
            lemma_part_norm(w, r, codec, args, names, m, z, b, i);
        }
    }
    lemma_serve_distinct(w, names, z, r, b, args, m, ln, n_part(r));
    lemma_local_intro(w, l, ln, args, names, m, b);
    lemma_local_binding(w, l, ln, args, names, m, b);
}

proof fn lemma_row_out(m: Mem, args: Args, l: Local, r: nat, codec: CodecId, b: nat, n: nat)
    requires
        args_ok(args, b, n),
        r < 2,
        l.out == row_view(r, codec),
        l.items == param(p_b()),
    ensures
        local_out(l, args, m, b),
{
    lemma_row_view(r, codec);
    lemma_lin_var(args, Seq::empty(), Var::Param(p_b()), b as int);
    lemma_row_owned(m, args, r, codec, b, n);
}

} // verus!
