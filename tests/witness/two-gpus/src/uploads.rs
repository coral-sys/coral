//! A sharded weight's way to a rank: the host cuts the rank's shard out of the whole weight, in
//! host memory, and a plain copy moves it to the rank's device.
//!
//! Two units, for each rank and each of the two weights (the body's `w`, the head's):
//! - `shard_local`: a host launch with one body node, the slice op. It reads the whole weight and
//!   defines the slice's value, in a pinned host buffer. That it cuts the right half is a duty of
//!   the engine's own host code;
//! - `shard_copy`: a copy (no body node), enqueued on the rank's own stream, from that host buffer
//!   to the device buffer the serving step reads. It defines no value, so the device copy is the
//!   slice under the same name.
//!
//! One launch cannot do both: a launch that defines a value is a kernel, and a kernel touches its
//! own device only. A copy of half of the weight is no way around it either: a copy's output has
//! the length of the value it names (`cover_outputs`), and the half is a value of its own, which
//! the serving step names.
#[cfg(verus_keep_ghost)]
use crate::block::{block_read, block_write, whole_of};
use crate::copy::*;
#[cfg(verus_keep_ghost)]
use crate::deploy::{p_hsb, p_sb};
use crate::head_model::*;
use crate::head_units::*;
use crate::joint::*;
use crate::local::*;
use crate::model::*;
use crate::ranks::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- One shard
/// The host buffer of rank `r`'s shard of the body weight, and of the head weight.
pub open spec fn b_shard(r: nat) -> BufferId {
    BufferId(70 + r)
}

pub open spec fn b_hshard(r: nat) -> BufferId {
    BufferId(72 + r)
}

/// A shard: the whole weight `whole` on the host (`src`), the slice `part` = `op(whole)`, its host
/// buffer (`cut`) and its device buffer (`dst`), `len` elements each; the last two are of `bytes`
/// bytes.
pub struct Shard {
    pub src: Tile,
    pub cut: Tile,
    pub dst: Tile,
    pub whole: GraphNodeId,
    pub part: GraphNodeId,
    pub op: OpId,
    pub len: ParamId,
    pub bytes: ParamId,
    pub on_host: Launch,
    pub on_rank: Launch,
}

/// Rank `r`'s shard of the body weight.
pub open spec fn w_shard(r: nat) -> Shard {
    Shard {
        src: t_host(),
        cut: Tile {
            buffer: b_shard(r),
            width: elem_bytes(),
            items: None,
            stride: p_same(),
            len: p_s(),
        },
        dst: t_upload(r),
        whole: n_w(),
        part: n_slice(r),
        op: op_slice(r),
        len: p_s(),
        bytes: p_sb(),
        on_host: launch(3, r, 2),
        on_rank: upload_launch(12, r, b_shard(r), t_upload(r).buffer, p_sb()),
    }
}

/// Rank `r`'s shard of the head weight.
pub open spec fn hw_shard(r: nat) -> Shard {
    Shard {
        src: t_hhost(),
        cut: Tile {
            buffer: b_hshard(r),
            width: elem_bytes(),
            items: None,
            stride: p_same(),
            len: p_hs(),
        },
        dst: t_hupload(r),
        whole: n_hw(),
        part: n_hslice(r),
        op: op_hslice(r),
        len: p_hs(),
        bytes: p_hsb(),
        on_host: launch(4, r, 2),
        on_rank: upload_launch(13, r, b_hshard(r), t_hupload(r).buffer, p_hsb()),
    }
}

// ---------------------------------------------------------------- The two units
/// The host's cut.
pub open spec fn shard_local(s: Shard, codec: CodecId) -> Local {
    Local {
        launch: s.on_host,
        op: s.op,
        items: lin(1, seq![]),
        len: param(s.len),
        ins: seq![tile_view(s.src, codec)],
        out: tile_view(s.cut, codec),
        side_reads: seq![],
        side_writes: seq![],
    }
}

pub open spec fn shard_names(s: Shard) -> LocalNames {
    LocalNames { ins: seq![load_target(s.whole)], out: load_target(s.part) }
}

/// The copy to the device.
pub open spec fn shard_copy(s: Shard, codec: CodecId) -> Copy {
    Copy {
        launch: s.on_rank,
        items: lin(1, seq![]),
        src: tile_view(s.cut, codec),
        dst: tile_view(s.dst, codec),
        read: block_read(whole_of(s.cut.buffer, s.bytes)),
        write: block_write(whole_of(s.dst.buffer, s.bytes)),
    }
}

/// What the copy names, in and out: the slice.
pub open spec fn shard_target(s: Shard) -> TargetName {
    load_target(s.part)
}

// ---------------------------------------------------------------- What a load step supplies
/// The graph has the slice as the op of the whole weight, in the load stage; the names' load key is
/// a load step; the weight and the slice have `nw` and `ns` elements.
#[verifier::opaque]
pub open spec fn shard_ok(w: EvaluationContext, names: Names, s: Shard, nw: nat, ns: nat) -> bool {
    &&& w.operator_graph.padding.pad is None
    &&& w.operator_graph.nodes.contains_key(s.part)
    &&& w.operator_graph.nodes[s.part] == node(s.op, seq![cur(s.whole)])
    &&& w.operator_graph.kinds.contains_key(s.op) && w.operator_graph.kinds[s.op] is Continuous
    &&& w.operator_graph.stages.contains_key(load_stage())
        && w.operator_graph.stages[load_stage()].contains(s.part)
    &&& names.contains_key(load_key())
    &&& names[load_key()].0 < w.step_graph.steps.len()
    &&& w.step_graph.steps[names[load_key()].0 as int].stage == load_stage()
    &&& (w.operator_graph.lens)(load_id(names, s.whole)) == nw
    &&& (w.operator_graph.lens)(load_id(names, s.part)) == ns
    &&& 0 < nw && 0 < ns
}

/// The three buffers are placed, with their sizes.
pub open spec fn shard_placed(args: Args, s: Shard, nw: nat, ns: nat) -> bool {
    &&& tile_ok(args, s.src, 1, nw)
    &&& tile_ok(args, s.cut, 1, ns)
    &&& tile_ok(args, s.dst, 1, ns)
    &&& s.cut.len == s.len && s.cut.items is None && s.dst.items is None
}

/// Rank `r`'s body shard, from the body's load facts.
pub proof fn lemma_w_shard_ok(w: EvaluationContext, names: Names, z: RankSizes, r: nat)
    requires
        is_split(w.operator_graph),
        r < 2,
        load_ok(w, names, z, r),
    ensures
        shard_ok(w, names, w_shard(r), z.w, z.s),
{
    reveal(shard_ok);
    lemma_slice_node(w.operator_graph, r);
}

/// Rank `r`'s head shard, from the head's load facts.
pub proof fn lemma_hw_shard_ok(w: EvaluationContext, names: Names, z: HeadSizes, r: nat)
    requires
        is_split_head(w.operator_graph),
        r < 2,
        head_load_ok(w, names, z),
    ensures
        shard_ok(w, names, hw_shard(r), z.hw, z.hs),
{
    reveal(shard_ok);
    lemma_hslice_node(w.operator_graph, r);
}

// ---------------------------------------------------------------- Names
/// The load target's key at any point, and that it reads no coordinate past the item's.
proof fn lemma_shard_key(m: Mem, args: Args, names: Names, n: GraphNodeId, i: int)
    requires
        names.contains_key(load_key()),
    ensures
        member_id(m, args, names, load_target(n), i, 0) == Some(load_id(names, n)),
        affine_dims_below(load_target(n).group, 1),
        affine_dims_below(load_target(n).index, 1),
        target_no_index_words(load_target(n)),
{
    lemma_load_key(m, args, seq![i, 0], n);
    lemma_load_target(n);
}

// ---------------------------------------------------------------- The cut
/// The cut's node, port and output are the graph's.
proof fn lemma_shard_static(
    w: EvaluationContext,
    names: Names,
    s: Shard,
    codec: CodecId,
    nw: nat,
    ns: nat,
    m: Mem,
    args: Args,
)
    requires
        shard_ok(w, names, s, nw, ns),
    ensures
        local_node(w.operator_graph, shard_local(s, codec), shard_names(s)),
        local_no_index_words(shard_local(s, codec), shard_names(s)),
{
    reveal(shard_ok);
    lemma_shard_key(m, args, names, s.whole, 0);
    lemma_shard_key(m, args, names, s.part, 0);
    lemma_load_target(s.whole);
    lemma_load_target(s.part);
    lemma_tile_no_index_words(s.src, codec);
    lemma_tile_no_index_words(s.cut, codec);
}

/// Its one item: the load step's slice, read from the load step's whole weight.
proof fn lemma_shard_item(
    w: EvaluationContext,
    names: Names,
    s: Shard,
    codec: CodecId,
    nw: nat,
    ns: nat,
    m: Mem,
    args: Args,
)
    requires
        shard_ok(w, names, s, nw, ns),
        shard_placed(args, s, nw, ns),
    ensures
        local_item(w, shard_local(s, codec), shard_names(s), args, names, m, 0),
        local_port(w, shard_local(s, codec), shard_names(s), args, names, m, 0, 0),
{
    reveal(local_item);
    reveal(local_port);
    reveal(shard_ok);
    let ln = shard_names(s);
    lemma_load_target(s.whole);
    lemma_load_target(s.part);
    lemma_local_bound(ln);
    lemma_load_key(m, args, seq![0int], s.part);
    assert(item_step(m, args, names, local_binding(ln), 0) == Some(names[load_key()]));
    lemma_shard_key(m, args, names, s.whole, 0);
    lemma_now_window(w.step_graph, names[load_key()], s.whole);
    lemma_lin_var(args, seq![0int], Var::Param(s.len), ns as int);
    lemma_tile_row(m, args, s.src, codec, 1, nw, 0);
    lemma_tile_row(m, args, s.cut, codec, 1, ns, 0);
}

/// The cut's output buffer is its own.
proof fn lemma_shard_out(s: Shard, codec: CodecId, nw: nat, ns: nat, m: Mem, args: Args)
    requires
        shard_placed(args, s, nw, ns),
    ensures
        local_out(shard_local(s, codec), args, m, 1),
{
    lemma_tile_view(s.cut, codec);
    lemma_tile_items(args, Seq::empty(), s.cut, 1, ns);
    lemma_tile_within(m, args, s.cut, codec, 1, ns);
    lemma_tile_injective(m, args, s.cut, codec, 1, ns);
    lemma_tile_defined(m, args, s.cut, codec, 1, ns);
}

/// **The host's cut is a valid unit**: it defines the slice.
pub proof fn lemma_shard_local_ok(
    w: EvaluationContext,
    names: Names,
    s: Shard,
    codec: CodecId,
    nw: nat,
    ns: nat,
    m: Mem,
    args: Args,
)
    requires
        shard_ok(w, names, s, nw, ns),
        shard_placed(args, s, nw, ns),
    ensures
        local_ok(w, shard_local(s, codec), shard_names(s), args, names, m, 1),
        local_no_index_words(shard_local(s, codec), shard_names(s)),
        binding_ok(
            w,
            local_contract(shard_local(s, codec)),
            local_binding(shard_names(s)),
            args,
            names,
            m,
        ),
{
    let (l, ln) = (shard_local(s, codec), shard_names(s));
    lemma_shard_static(w, names, s, codec, nw, ns, m, args);
    lemma_shard_out(s, codec, nw, ns, m, args);
    lemma_shard_item(w, names, s, codec, nw, ns, m, args);
    lemma_local_intro(w, l, ln, args, names, m, 1);
    lemma_local_binding(w, l, ln, args, names, m, 1);
}

// ---------------------------------------------------------------- The copy
/// The copy's one item: the slice, whole, on both sides.
proof fn lemma_shard_copy_item(
    w: EvaluationContext,
    names: Names,
    s: Shard,
    codec: CodecId,
    nw: nat,
    ns: nat,
    m: Mem,
    args: Args,
)
    requires
        shard_ok(w, names, s, nw, ns),
        shard_placed(args, s, nw, ns),
    ensures
        copy_item(w, shard_copy(s, codec), shard_target(s), args, names, m, 0),
{
    reveal(copy_item);
    reveal(shard_ok);
    lemma_shard_key(m, args, names, s.part, 0);
    lemma_tile_row(m, args, s.cut, codec, 1, ns, 0);
    lemma_tile_row(m, args, s.dst, codec, 1, ns, 0);
}

/// **The copy to the device is a valid unit**: the device buffer holds the slice, under the slice's
/// own name.
pub proof fn lemma_shard_copy_ok(
    w: EvaluationContext,
    names: Names,
    s: Shard,
    codec: CodecId,
    nw: nat,
    ns: nat,
    m: Mem,
    args: Args,
)
    requires
        shard_ok(w, names, s, nw, ns),
        shard_placed(args, s, nw, ns),
    ensures
        copy_ok(w, shard_copy(s, codec), shard_target(s), args, names, m, 1),
        copy_no_index_words(args, shard_copy(s, codec), shard_target(s)),
        binding_ok(
            w,
            copy_contract(shard_copy(s, codec)),
            copy_binding(shard_target(s)),
            args,
            names,
            m,
        ),
{
    let (c, t) = (shard_copy(s, codec), shard_target(s));
    assert(names.contains_key(load_key())) by {
        reveal(shard_ok);
    }
    lemma_shard_key(m, args, names, s.part, 0);
    lemma_load_target(s.part);
    lemma_tile_view(s.cut, codec);
    lemma_tile_view(s.dst, codec);
    lemma_tile_no_index_words(s.cut, codec);
    lemma_tile_no_index_words(s.dst, codec);
    lemma_view_reads_no_index_words(args, c.src, t);
    lemma_view_reads_no_index_words(args, c.dst, t);
    lemma_lin_const(args, Seq::empty(), 1);
    lemma_tile_within(m, args, s.dst, codec, 1, ns);
    lemma_tile_injective(m, args, s.dst, codec, 1, ns);
    lemma_tile_defined(m, args, s.dst, codec, 1, ns);
    lemma_shard_copy_item(w, names, s, codec, nw, ns, m, args);
    assert forall|i: int| 0 <= i < 1 implies #[trigger] copy_item(w, c, t, args, names, m, i) by {
        assert(i == 0);
    }
    lemma_view_single_plain(c.src, args, m);
    lemma_copy_intro(w, c, t, args, names, m, 1);
    lemma_copy_binding(w, c, t, args, names, m, 1);
}

} // verus!
