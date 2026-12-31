//! **What a plan's frame gives**: arguments that fit it keep every view the plan uses inside its
//! own buffer, and the buffers apart. The frame pins every size to the shape, so a buffer of `cap`
//! rows holds any admitted batch.
use crate::block::*;
use crate::buffers::*;
use crate::deploy::*;
use crate::flow::*;
use crate::full::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::local::*;
use crate::model::*;
use crate::places::*;
use crate::ranks::*;
use crate::token::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use crate::sampler::*;
use crate::table::*;
use crate::uploads::*;
use crate::ingress_copy::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use crate::terms::*;
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// The table of plan `q`.
pub open spec fn plan_flow(q: nat, codec: CodecId) -> Flow {
    if q == 0 {
        load_flow(codec)
    } else {
        serve_flow(codec)
    }
}

/// Plan `q` has buffer `k`.
pub open spec fn plan_buffer(q: nat, k: nat) -> bool {
    if q == 0 {
        is_load_buffer(BufferId(k))
    } else {
        is_serve_buffer(BufferId(k))
    }
}

pub open spec fn plan_frame(q: nat, z: RunShape) -> ArgFrame {
    if q == 0 {
        load_frame(z)
    } else {
        serve_frame(z)
    }
}

/// Buffer `k`'s bytes: its size is one pinned parameter. A buffer the plan does not have has none.
pub open spec fn frame_region(z: RunShape, q: nat, args: Args) -> Regions {
    |k: nat|
        if plan_buffer(q, k) {
            byte_range(args.base[BufferId(k)], args.ints[buffer_size(k)] as nat)
        } else {
            ISet::empty()
        }
}

/// The two-GPU run's deployment, by what builds it: the graph, its split, the shape and the codec
/// (`d_split`).
pub struct SplitRun {
    pub reference_graph: OperatorGraph,
    pub p: WeightCuts,
    pub z: RunShape,
    pub codec: CodecId,
}

/// The arguments fit plan `q`'s frame.
pub open spec fn fits(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
) -> bool {
    q < 2 && shape_ok(z) && coral_spec::execution::plan_verifier::args_ok(
        d_split(g1, p, z, codec),
        q,
        args,
    )
}

/// A pinned parameter has its value.
proof fn lemma_pinned(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
    x: ParamId,
)
    requires
        fits(g1, p, z, codec, q, args),
        x != p_b(),
        if q == 0 {
            is_load_param(x)
        } else {
            is_serve_param(x)
        },
    ensures
        args.ints.contains_key(x),
        args.ints[x] == shape_value(z, x),
{
    lemma_split_frames(g1, p, z, codec);
    lemma_serve_frame(z);
    lemma_load_frame(z);
    assert(plan_frame(q, z).params.contains_key(x));
}

/// The batch is between one and the capacity.
proof fn lemma_batch(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId, args: Args)
    requires
        fits(g1, p, z, codec, 1, args),
    ensures
        args.ints.contains_key(p_b()),
        1 <= args.ints[p_b()] <= z.cap,
{
    lemma_serve_params(g1, p, z, codec, args);
}

/// Buffer `k` has a base, and its size parameter has its value, which is not negative.
proof fn lemma_buffer(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
    k: nat,
)
    requires
        fits(g1, p, z, codec, q, args),
        plan_buffer(q, k),
    ensures
        args.base.contains_key(BufferId(k)),
        args.ints.contains_key(buffer_size(k)),
        args.ints[buffer_size(k)] == shape_value(z, buffer_size(k)),
        args.ints[buffer_size(k)] >= 0,
{
    lemma_split_frames(g1, p, z, codec);
    lemma_serve_frame(z);
    lemma_load_frame(z);
    assert(plan_frame(q, z).buffers.contains_key(BufferId(k)));
    lemma_pinned(g1, p, z, codec, q, args, buffer_size(k));
    lemma_sizes(z, buffer_size(k));
}

/// No pinned byte size is negative.
proof fn lemma_sizes(z: RunShape, x: ParamId)
    requires
        shape_ok(z),
        x == p_ab() || x == p_xb() || x == p_rowb() || x == p_sb() || x == p_wb() || x == p_hsb()
            || x == p_hwb() || x == p_shb() || x == p_gb() || x == p_lb() || x == p_tb() || x
            == p_nwb() || x == p_errb() || x == p_wdb() || x == p_posb(),
    ensures
        shape_value(z, x) >= 0,
{
    let (e, cap) = (elem_bytes() as int, z.cap as int);
    lemma_mul_nonnegative(e * (z.n as int), cap);
    lemma_mul_nonnegative(e * (z.h as int), cap);
    lemma_mul_nonnegative(row_elem_bytes() as int * (z.h as int), cap);
    lemma_mul_nonnegative(e * (z.share as int), cap);
    lemma_mul_nonnegative(e * (2 * (z.share as int)), cap);
}

/// Plan `q`'s frame has buffer `k`, alone in an allocation of its own.
proof fn lemma_frame_own(z: RunShape, q: nat, k: nat)
    requires
        plan_buffer(q, k),
    ensures
        plan_frame(q, z).buffers.contains_key(BufferId(k)) && plan_frame(q, z).buffers[BufferId(k)]
            == own_buffer(k),
        plan_frame(q, z).allocs[AllocId(k)] == own_alloc(k),
{
    lemma_serve_frame(z);
    lemma_load_frame(z);
}

/// A buffer alone in its allocation, in any frame, has the bytes from its base that its size
/// parameter counts.
proof fn lemma_own_bytes(args: Args, f: ArgFrame, k: nat, n: int)
    requires
        f.buffers[BufferId(k)] == own_buffer(k),
        f.allocs[AllocId(k)] == own_alloc(k),
        args.base.contains_key(BufferId(k)),
        args.ints.contains_key(buffer_size(k)) && args.ints[buffer_size(k)] == n,
        n >= 0,
    ensures
        buffer_bytes(args, f, BufferId(k)) == byte_range(args.base[BufferId(k)], n as nat),
{
    let ts = f.allocs[AllocId(k)].tiles;
    lemma_lin_var(args, Seq::empty(), Var::Param(buffer_size(k)), n);
    assert(ts[0] == param(buffer_size(k)));
    reveal_with_fuel(tile_offset, 2);
    assert(tile_offset(args, ts, 0) == Some(0int));
    assert(tile_offset(args, ts, 1) == Some(n));
}

/// Buffer `k`'s bytes in the core's terms.
pub proof fn lemma_region_bytes(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
    k: nat,
)
    requires
        fits(g1, p, z, codec, q, args),
        plan_buffer(q, k),
    ensures
        plan_frame(q, z).buffers.contains_key(BufferId(k)),
        plan_frame(q, z).buffers[BufferId(k)].alloc == AllocId(k),
        buffer_bytes(args, plan_frame(q, z), BufferId(k)) == frame_region(z, q, args)(k),
{
    lemma_frame_own(z, q, k);
    lemma_buffer(g1, p, z, codec, q, args, k);
    lemma_own_bytes(args, plan_frame(q, z), k, args.ints[buffer_size(k)]);
}

/// **Different buffers share no byte.**
proof fn lemma_regions_apart(sr: SplitRun, q: nat, args: Args, k1: nat, k2: nat)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        k1 != k2,
    ensures
        frame_region(sr.z, q, args)(k1).disjoint(frame_region(sr.z, q, args)(k2)),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    if plan_buffer(q, k1) && plan_buffer(q, k2) {
        let f = plan_frame(q, z);
        lemma_split_frames(g1, p, z, codec);
        lemma_region_bytes(g1, p, z, codec, q, args, k1);
        lemma_region_bytes(g1, p, z, codec, q, args, k2);
        assert(f.buffers[BufferId(k1)].alloc != f.buffers[BufferId(k2)].alloc);
        assert(buffer_bytes(args, f, BufferId(k1)).disjoint(buffer_bytes(args, f, BufferId(k2))));
    }
}

// ---------------------------------------------------------------- Views in their buffers
/// A tile, its codec and the name its place stores.
pub struct TileAt {
    pub t: Tile,
    pub codec: CodecId,
    pub target: TargetName,
}

/// A tile whose rows fit its buffer is placed in it.
proof fn lemma_tile_placed(z: RunShape, q: nat, args: Args, ta: TileAt, b: nat, n: nat)
    requires
        plan_buffer(q, ta.t.buffer.0),
        tile_ok(args, ta.t, b, n),
        0 <= args.ints[ta.t.stride],
        b >= 1,
        args.ints[buffer_size(ta.t.buffer.0)] >= 0,
        (b - 1) * args.ints[ta.t.stride] + ta.t.width * n <= args.ints[buffer_size(ta.t.buffer.0)],
        target_no_index_words(ta.target),
    ensures
        placed(
            args,
            frame_region(z, q, args),
            FlowPlace { buf: ta.t.buffer.0, view: tile_view(ta.t, ta.codec), target: ta.target },
        ),
{
    let (t, codec, target) = (ta.t, ta.codec, ta.target);
    let size = args.ints[buffer_size(t.buffer.0)] as nat;
    assert(tile_fits(args, t, b, n, size));
    lemma_tile_inside(args, t, codec, b, n, size);
    assert(BufferId(t.buffer.0) == t.buffer);
}

/// Names read no index word.
proof fn lemma_names_no_index_words(n: GraphNodeId)
    ensures
        target_no_index_words(item_target(n)),
        target_no_index_words(load_target(n)),
{
    lemma_item_target(n);
    lemma_load_target(n);
}

/// A serving tile of packed rows: `len` elements a row, `cap` rows in its buffer. Its cells are in
/// the format `of`.
proof fn lemma_rows_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    t: Tile,
    of: CodecId,
    target: TargetName,
)
    requires
        fits(g1, p, z, codec, 1, args),
        plan_buffer(1, t.buffer.0),
        t.items == Some(p_b()),
        is_serve_param(t.stride) && t.stride != p_b(),
        is_serve_param(t.len) && t.len != p_b(),
        shape_value(z, t.len) >= 0,
        shape_value(z, t.stride) == t.width as int * shape_value(z, t.len),
        shape_value(z, buffer_size(t.buffer.0)) == t.width as int * shape_value(z, t.len) * (
        z.cap as int),
        target_no_index_words(target),
    ensures
        placed(
            args,
            frame_region(z, 1, args),
            FlowPlace { buf: t.buffer.0, view: tile_view(t, of), target },
        ),
{
    let (b, n) = (args.ints[p_b()] as nat, shape_value(z, t.len) as nat);
    lemma_batch(g1, p, z, codec, args);
    lemma_buffer(g1, p, z, codec, 1, args, t.buffer.0);
    lemma_pinned(g1, p, z, codec, 1, args, t.stride);
    lemma_pinned(g1, p, z, codec, 1, args, t.len);
    assert(BufferId(t.buffer.0) == t.buffer);
    // `b` packed rows of `width * n` bytes, at most `cap` of them, fit the buffer.
    let r = (t.width * n) as int;
    lemma_mul_nonnegative(t.width as int, n as int);
    lemma_mul_is_distributive_sub_other_way(r, b as int, 1);
    lemma_mul_inequality(b as int, z.cap as int, r);
    lemma_mul_is_commutative(z.cap as int, r);
    lemma_tile_placed(z, 1, args, TileAt { t, codec: of, target }, b, n);
}

/// A one-row tile, read by every item of a batch or written once.
proof fn lemma_slice_placed(sr: SplitRun, q: nat, args: Args, t: Tile, target: TargetName)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        plan_buffer(q, t.buffer.0),
        t.items == None::<ParamId> || (q == 1 && t.items == Some(p_b())),
        t.stride == p_same(),
        if q == 0 {
            is_load_param(t.len)
        } else {
            is_serve_param(t.len)
        },
        t.len != p_b(),
        shape_value(sr.z, t.len) >= 0,
        t.width == elem_bytes(),
        shape_value(sr.z, buffer_size(t.buffer.0)) == elem_bytes() * shape_value(sr.z, t.len),
        target_no_index_words(target),
    ensures
        placed(
            args,
            frame_region(sr.z, q, args),
            FlowPlace { buf: t.buffer.0, view: tile_view(t, sr.codec), target },
        ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    if t.items is Some {
        lemma_batch(g1, p, z, codec, args);
    }
    let b: nat = match t.items {
        Some(_) => args.ints[p_b()] as nat,
        None => 1,
    };
    let n = shape_value(z, t.len) as nat;
    lemma_buffer(g1, p, z, codec, q, args, t.buffer.0);
    lemma_pinned(g1, p, z, codec, q, args, p_same());
    lemma_pinned(g1, p, z, codec, q, args, t.len);
    assert(BufferId(t.buffer.0) == t.buffer);
    lemma_mul_basics(b - 1);
    lemma_tile_placed(z, q, args, TileAt { t, codec, target }, b, n);
}

/// The rank-major logits fit the gather buffer.
proof fn lemma_gather_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    q: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        q < 2,
    ensures
        placed(args, frame_region(z, 1, args), pl_gather(q, codec)),
{
    let (b, s, cap) = (args.ints[p_b()] as nat, z.share, z.cap);
    lemma_batch(g1, p, z, codec, args);
    lemma_buffer(g1, p, z, codec, 1, args, 36 + q);
    lemma_pinned(g1, p, z, codec, 1, args, p_share());
    lemma_pinned(g1, p, z, codec, 1, args, p_nshare());
    lemma_pinned(g1, p, z, codec, 1, args, p_v());
    lemma_pinned(g1, p, z, codec, 1, args, p_shrow());
    lemma_pinned(g1, p, z, codec, 1, args, p_qstride());
    lemma_pinned(g1, p, z, codec, 1, args, p_world());
    assert(rm_ok(args, q, b, s, cap));
    lemma_rank_major_inside(args, q, codec, b, s, cap, args.ints[p_gb()] as nat);
    lemma_names_no_index_words(n_logits());
}

/// The accumulator rows fit their buffer, holding a part or the sum.
proof fn lemma_acc_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
    target: TargetName,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
        target_no_index_words(target),
    ensures
        placed(
            args,
            frame_region(z, 1, args),
            FlowPlace { buf: 10 + r, view: row_view(r, codec), target },
        ),
{
    lemma_row_is_tile(r, codec);
    lemma_rows_placed(g1, p, z, codec, args, t_acc(r), codec, target);
}

/// The thirteen kinds of place a rank has.
pub open spec fn kind_place(k: int, r: nat, codec: CodecId) -> FlowPlace {
    if k == 0 {
        pl_x(r, codec)
    } else if k == 1 {
        pl_norm(r, codec)
    } else if k == 2 {
        pl_slice(r, codec)
    } else if k == 3 {
        pl_part(r, codec)
    } else if k == 4 {
        pl_sum(r, codec)
    } else if k == 5 {
        pl_hslice(r, codec)
    } else if k == 6 {
        pl_share(r, codec)
    } else if k == 7 {
        pl_gather(r, codec)
    } else if k == 8 {
        pl_rows(r, codec)
    } else if k == 9 {
        pl_token(r, codec)
    } else if k == 10 {
        pl_fnorm(r, codec)
    } else if k == 11 {
        pl_words(r, codec)
    } else {
        pl_pos(r, codec)
    }
}

/// Output `o` of unit `u` is kind `out_kind` of rank `out_rank`.
pub open spec fn out_kind(u: int) -> int {
    if u < 2 {
        1
    } else if u < 4 {
        3
    } else if u == 4 {
        4
    } else if u < 7 {
        10
    } else if u < 9 {
        6
    } else if u == 9 {
        7
    } else if u < 12 {
        8
    } else {
        9
    }
}

pub open spec fn out_rank(u: int, o: int) -> nat {
    if u == 4 || u == 9 || u == 12 {
        o as nat
    } else if u == 5 || u == 7 {
        0
    } else if u == 6 || u == 8 {
        1
    } else {
        (u % 2) as nat
    }
}

/// The input rows, the norm rows and the accumulator.
proof fn lemma_body_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: int,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
        k == 0 || k == 1 || k == 3 || k == 4,
    ensures
        placed(args, frame_region(z, 1, args), kind_place(k, r, codec)),
{
    lemma_names_no_index_words(n_x());
    lemma_names_no_index_words(n_norm(r));
    lemma_names_no_index_words(n_part(r));
    lemma_names_no_index_words(n_sum());
    if k == 0 {
        lemma_rows_placed(g1, p, z, codec, args, t_x(r), row_codec(codec), item_target(n_x()));
    } else if k == 1 {
        lemma_rows_placed(g1, p, z, codec, args, t_norm(r), codec, item_target(n_norm(r)));
    } else if k == 3 {
        lemma_acc_placed(g1, p, z, codec, args, r, item_target(n_part(r)));
    } else {
        lemma_acc_placed(g1, p, z, codec, args, r, item_target(n_sum()));
    }
}

/// The two weight slices.
proof fn lemma_slices_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: int,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
        k == 2 || k == 5,
    ensures
        placed(args, frame_region(z, 1, args), kind_place(k, r, codec)),
{
    lemma_names_no_index_words(n_slice(r));
    lemma_names_no_index_words(n_hslice(r));
    if k == 2 {
        lemma_slice_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            1,
            args,
            t_slice(r),
            load_target(n_slice(r)),
        );
    } else {
        lemma_slice_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            1,
            args,
            t_hslice(r),
            load_target(n_hslice(r)),
        );
    }
}

/// The final norms, the shares, the two copies of the logits and the tokens.
proof fn lemma_head_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: int,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
        6 <= k < 11,
        k != 9,
    ensures
        placed(args, frame_region(z, 1, args), kind_place(k, r, codec)),
{
    lemma_names_no_index_words(n_fnorm(r));
    lemma_names_no_index_words(n_hpart(r));
    lemma_names_no_index_words(n_logits());
    lemma_names_no_index_words(n_token());
    if k == 6 {
        lemma_rows_placed(g1, p, z, codec, args, t_share(r), codec, item_target(n_hpart(r)));
    } else if k == 7 {
        lemma_gather_placed(g1, p, z, codec, args, r);
    } else if k == 8 {
        lemma_rows_placed(g1, p, z, codec, args, t_logits(r), codec, item_target(n_logits()));
    } else {
        lemma_rows_placed(g1, p, z, codec, args, t_fnorm(r), codec, item_target(n_fnorm(r)));
    }
}

/// A rank's sampler table in buffer `k`: `cap` rows of `n` elements of `width` bytes.
proof fn lemma_table_placed(
    sr: SplitRun,
    args: Args,
    k: nat,
    width: nat,
    n: nat,
    c: CodecId,
    t: TargetName,
)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, 1, args),
        plan_buffer(1, k),
        1 <= width,
        shape_value(sr.z, buffer_size(k)) == width * n * sr.z.cap,
        target_no_index_words(t),
    ensures
        placed(
            args,
            frame_region(sr.z, 1, args),
            FlowPlace { buf: k, view: table_view(BufferId(k), width, n, c), target: t },
        ),
{
    let (g1, p, z, codec) = (sr.reference_graph, sr.p, sr.z, sr.codec);
    let b = args.ints[p_b()] as nat;
    lemma_batch(g1, p, z, codec, args);
    lemma_buffer(g1, p, z, codec, 1, args, k);
    let size = args.ints[buffer_size(k)] as nat;
    lemma_mul_inequality(b as int, z.cap as int, (width * n) as int);
    lemma_mul_is_commutative(z.cap as int, (width * n) as int);
    lemma_table_inside(args, BufferId(k), width, n, c, b, size);
}

/// The sampler's tables on rank `r`: tokens (kind 9), words (11) and position (12).
proof fn lemma_sampler_tables_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: int,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
        k == 9 || k == 11 || k == 12,
    ensures
        placed(args, frame_region(z, 1, args), kind_place(k, r, codec)),
{
    let c = sample_codecs(codec);
    lemma_names_no_index_words(n_token());
    lemma_names_no_index_words(n_words());
    lemma_names_no_index_words(n_pos());
    if k == 9 {
        lemma_table_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            args,
            42 + r,
            8,
            1,
            c.long,
            item_target(n_token()),
        );
    } else if k == 11 {
        lemma_table_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            args,
            44 + r,
            4,
            words(),
            c.word,
            item_target(n_words()),
        );
    } else {
        lemma_table_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            args,
            46 + r,
            8,
            1,
            c.long,
            item_target(n_pos()),
        );
    }
}

/// A long table's fact reads only its buffer: rows `0 .. p_b()` of 8 bytes each (a position table,
/// on a rank or staged).
pub proof fn lemma_long_fact_inside(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        k == 46 || k == 47 || k == 78 || k == 79,
    ensures
        fact_inside(args, long_fact(BufferId(k)), frame_region(z, 1, args)(k)),
{
    lemma_batch(g1, p, z, codec, args);
    lemma_buffer(g1, p, z, codec, 1, args, k);
    let r = frame_region(z, 1, args)(k);
    assert(args.ints[buffer_size(k)] == 8 * z.cap);
    assert forall|m: Mem| #[trigger] footprint(m, args, long_fact(BufferId(k))).subset_of(r) by {
        assert forall|x: Addr|
            footprint(m, args, long_fact(BufferId(k))).contains(x) implies r.contains(x) by {
            lemma_long_fact_byte(args, m, k, z.cap, x);
        }
    }
}

/// A byte the long fact on buffer `k` reads at `m` lies in the buffer's first `8 * cap` bytes, for
/// a batch of at most `cap` rows.
proof fn lemma_long_fact_byte(args: Args, m: Mem, k: nat, cap: nat, x: Addr)
    requires
        args.ints.contains_key(p_b()),
        1 <= args.ints[p_b()] <= cap,
        footprint(m, args, long_fact(BufferId(k))).contains(x),
    ensures
        byte_range(args.base[BufferId(k)], 8 * cap).contains(x),
{
    let b = args.ints[p_b()] as nat;
    let w = Word { buffer: BufferId(k), index: lin(0, seq![(1int, dim(0))]), kind: WordKind::I64 };
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, 1, seq![param(p_b())]) && (guards_reads(
            args,
            pt,
            Seq::<Affine>::empty(),
        ).contains(x) || (guards_hold(m, args, pt, Seq::<Affine>::empty()) && affine_reads(
            args,
            pt,
            aff(lin(0, seq![]), seq![(1int, w)]),
        ).contains(x)));
    lemma_lin_var(args, pt, Var::Param(p_b()), b as int);
    assert(eval_linear(args, pt, seq![param(p_b())][0]) == Some(b as int));
    assert(0 <= pt[0] < b);
    assert(!guards_reads(args, pt, Seq::<Affine>::empty()).contains(x));
    lemma_lin_var(args, pt, dim(0), pt[0]);
    assert(word_bytes(args, pt, w).contains(x));
    assert(8 * pt[0] + 8 <= 8 * cap);
}

/// Every place of a rank is in its buffer.
proof fn lemma_kind_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    k: int,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
        0 <= k < 13,
    ensures
        placed(args, frame_region(z, 1, args), kind_place(k, r, codec)),
{
    if k == 2 || k == 5 {
        lemma_slices_placed(g1, p, z, codec, args, k, r);
    } else if k < 5 {
        lemma_body_placed(g1, p, z, codec, args, k, r);
    } else if k == 9 || k == 11 || k == 12 {
        lemma_sampler_tables_placed(g1, p, z, codec, args, k, r);
    } else {
        lemma_head_placed(g1, p, z, codec, args, k, r);
    }
}

proof fn lemma_out_is(u: int, o: int, codec: CodecId)
    requires
        0 <= u < 13,
        0 <= o < body_outs(u, codec).len(),
    ensures
        out_rank(u, o) < 2,
        body_outs(u, codec)[o] == kind_place(out_kind(u), out_rank(u, o), codec),
{
}

/// A word table's buffer is in the serving frame, and holds `words()` words of 4 bytes a request.
proof fn lemma_words_table_size(z: RunShape, k: nat)
    requires
        k == 76 || k == 77 || k == 81,
    ensures
        plan_buffer(1, k),
        shape_value(z, buffer_size(k)) == 4 * words() * z.cap,
{
}

/// A table of the sampler's words on a value's way in lies inside its buffer.
proof fn lemma_words_table_placed(sr: SplitRun, args: Args, k: nat, t: TargetName)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, 1, args),
        k == 76 || k == 77 || k == 81,
        target_no_index_words(t),
    ensures
        placed(
            args,
            frame_region(sr.z, 1, args),
            FlowPlace {
                buf: k,
                view: table_view(BufferId(k), 4, words(), sample_codecs(sr.codec).word),
                target: t,
            },
        ),
{
    lemma_words_table_size(sr.z, k);
    lemma_table_placed(sr, args, k, 4, words(), sample_codecs(sr.codec).word, t);
}

/// So does a position table.
proof fn lemma_pos_table_placed(sr: SplitRun, args: Args, k: nat, t: TargetName)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, 1, args),
        k == 78 || k == 79 || k == 82,
        target_no_index_words(t),
    ensures
        placed(
            args,
            frame_region(sr.z, 1, args),
            FlowPlace {
                buf: k,
                view: table_view(BufferId(k), 8, 1, sample_codecs(sr.codec).long),
                target: t,
            },
        ),
{
    lemma_table_placed(sr, args, k, 8, 1, sample_codecs(sr.codec).long, t);
}

/// A long table, `n` elements of `width` bytes a row, in buffer `k`: what a staging or inbox buffer
/// holds.
proof fn lemma_long_table_placed(sr: SplitRun, args: Args, k: nat, v: nat, t: TargetName)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, 1, args),
        1 <= v < 3,
        k == 76 || k == 77 || k == 78 || k == 79 || k == 81 || k == 82,
        v == 1 <==> (k == 76 || k == 77 || k == 81),
        target_no_index_words(t),
    ensures
        v == 1 ==> placed(
            args,
            frame_region(sr.z, 1, args),
            FlowPlace {
                buf: k,
                view: table_view(BufferId(k), 4, words(), sample_codecs(sr.codec).word),
                target: t,
            },
        ),
        v == 2 ==> placed(
            args,
            frame_region(sr.z, 1, args),
            FlowPlace {
                buf: k,
                view: table_view(BufferId(k), 8, 1, sample_codecs(sr.codec).long),
                target: t,
            },
        ),
{
    if v == 1 {
        lemma_words_table_placed(sr, args, k, t);
    } else {
        lemma_pos_table_placed(sr, args, k, t);
    }
}

/// Value `v`'s rows in rank `r`'s staging lie in that staging buffer.
proof fn lemma_stage_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    v: nat,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        v < 3,
        r < 2,
    ensures
        placed(args, frame_region(z, 1, args), pl_stage(v, r, codec)),
{
    let n = feed_of(v, codec).node;
    lemma_names_no_index_words(n_x());
    lemma_names_no_index_words(n_words());
    lemma_names_no_index_words(n_pos());
    if v == 0 {
        lemma_rows_placed(
            g1,
            p,
            z,
            codec,
            args,
            t_row(b_stage(Client::Row, r)),
            row_codec(codec),
            item_target(n),
        );
    } else {
        lemma_long_table_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            args,
            b_stage(client_of(v), r).0,
            v,
            item_target(n),
        );
    }
}

/// Value `v`'s rows in the step's inbox lie in its inbox buffer.
proof fn lemma_inbox_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    v: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        v < 3,
    ensures
        placed(args, frame_region(z, 1, args), pl_inbox(v, codec)),
{
    let n = feed_of(v, codec).node;
    lemma_names_no_index_words(n_x());
    lemma_names_no_index_words(n_words());
    lemma_names_no_index_words(n_pos());
    if v == 0 {
        lemma_rows_placed(
            g1,
            p,
            z,
            codec,
            args,
            t_row(b_inbox(Client::Row)),
            row_codec(codec),
            item_target(n),
        );
    } else {
        lemma_long_table_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            args,
            b_inbox(client_of(v)).0,
            v,
            item_target(n),
        );
    }
}

/// Output `o` of unit `u` is in its buffer.
proof fn lemma_out_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    u: int,
    o: int,
)
    requires
        fits(g1, p, z, codec, 1, args),
        0 <= u < 27,
        0 <= o < unit_outs(u, codec).len(),
    ensures
        placed(args, frame_region(z, 1, args), unit_outs(u, codec)[o]),
{
    if u < 12 && host_place(u) {
        lemma_stage_placed(g1, p, z, codec, args, copy_unit_value(u), copy_unit_rank(u));
    } else if u < 12 {
        let (v, r) = (copy_unit_value(u), copy_unit_rank(u));
        lemma_kind_placed(
            g1,
            p,
            z,
            codec,
            args,
            if v == 0 {
                0
            } else if v == 1 {
                11int
            } else {
                12int
            },
            r,
        );
    } else if u < 25 {
        lemma_out_is(u - 12, o, codec);
        lemma_kind_placed(g1, p, z, codec, args, out_kind(u - 12), out_rank(u - 12, o));
    } else {
        lemma_names_no_index_words(n_token());
        lemma_table_placed(
            SplitRun { reference_graph: g1, p, z, codec },
            args,
            86,
            8,
            1,
            sample_codecs(codec).long,
            item_target(n_token()),
        );
    }
}

/// Entry fact `x` is in its buffer: the four slices, then the inbox's three client values.
proof fn lemma_entry_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    x: int,
)
    requires
        fits(g1, p, z, codec, 1, args),
        0 <= x < 7,
    ensures
        placed(args, frame_region(z, 1, args), entry_places(codec)[x]),
{
    let e = entry_places(codec);
    if x == 0 {
        lemma_kind_placed(g1, p, z, codec, args, 2, 0);
        assert(e[0] == kind_place(2, 0, codec));
    } else if x == 1 {
        lemma_kind_placed(g1, p, z, codec, args, 2, 1);
        assert(e[1] == kind_place(2, 1, codec));
    } else if x == 2 {
        lemma_kind_placed(g1, p, z, codec, args, 5, 0);
        assert(e[2] == kind_place(5, 0, codec));
    } else if x == 3 {
        lemma_kind_placed(g1, p, z, codec, args, 5, 1);
        assert(e[3] == kind_place(5, 1, codec));
    } else if x == 4 {
        lemma_inbox_placed(g1, p, z, codec, args, 0);
        assert(e[4] == pl_inbox(0, codec));
    } else if x == 5 {
        lemma_inbox_placed(g1, p, z, codec, args, 1);
        assert(e[5] == pl_inbox(1, codec));
    } else {
        lemma_inbox_placed(g1, p, z, codec, args, 2);
        assert(e[6] == pl_inbox(2, codec));
    }
}

/// Every entry fact and every output of the serving plan is in its buffer.
proof fn lemma_serve_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 1, args),
    ensures
        ({
            let (fl, rg) = (serve_flow(codec), frame_region(z, 1, args));
            &&& forall|x: int| 0 <= x < fl.entry.len() ==> placed(args, rg, #[trigger] fl.entry[x])
            &&& forall|u: int, o: int|
                0 <= u < fl.units.len() && 0 <= o < fl.units[u].outs.len() ==> placed(
                    args,
                    rg,
                    #[trigger] fl.units[u].outs[o],
                )
            &&& forall|u: int, x: int|
                0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_writes.len() ==> view_inside(
                    args,
                    (#[trigger] fl.units[u].side_writes[x]).view,
                    rg(fl.units[u].side_writes[x].buf),
                )
            &&& forall|u: int, x: int|
                0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_reads.len() ==> view_inside(
                    args,
                    (#[trigger] fl.units[u].side_reads[x]).view,
                    rg(fl.units[u].side_reads[x].buf),
                )
        }),
{
    lemma_serve_entries_placed(g1, p, z, codec, args);
    lemma_serve_outs_placed(g1, p, z, codec, args);
    lemma_serve_sides_placed(g1, p, z, codec, args);
}

proof fn lemma_serve_entries_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 1, args),
    ensures
        forall|x: int|
            0 <= x < serve_flow(codec).entry.len() ==> placed(
                args,
                frame_region(z, 1, args),
                #[trigger] serve_flow(codec).entry[x],
            ),
{
    lemma_serve_flow_ends(codec);
    assert forall|x: int| 0 <= x < serve_flow(codec).entry.len() implies placed(
        args,
        frame_region(z, 1, args),
        #[trigger] serve_flow(codec).entry[x],
    ) by {
        lemma_entry_placed(g1, p, z, codec, args, x);
    }
}

proof fn lemma_serve_outs_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 1, args),
    ensures
        forall|u: int, o: int|
            0 <= u < serve_flow(codec).units.len() && 0 <= o < serve_flow(codec).units[u].outs.len()
                ==> placed(
                args,
                frame_region(z, 1, args),
                #[trigger] serve_flow(codec).units[u].outs[o],
            ),
{
    let fl = serve_flow(codec);
    lemma_serve_flow_ends(codec);
    assert forall|u: int, o: int|
        0 <= u < fl.units.len() && 0 <= o < fl.units[u].outs.len() implies placed(
        args,
        frame_region(z, 1, args),
        #[trigger] fl.units[u].outs[o],
    ) by {
        lemma_serve_flow_unit(codec, u);
        lemma_out_placed(g1, p, z, codec, args, u, o);
    }
}

proof fn lemma_serve_sides_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 1, args),
    ensures
        ({
            let (fl, rg) = (serve_flow(codec), frame_region(z, 1, args));
            &&& forall|u: int, x: int|
                0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_writes.len() ==> view_inside(
                    args,
                    (#[trigger] fl.units[u].side_writes[x]).view,
                    rg(fl.units[u].side_writes[x].buf),
                )
            &&& forall|u: int, x: int|
                0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_reads.len() ==> view_inside(
                    args,
                    (#[trigger] fl.units[u].side_reads[x]).view,
                    rg(fl.units[u].side_reads[x].buf),
                )
        }),
{
    let (fl, rg) = (serve_flow(codec), frame_region(z, 1, args));
    lemma_serve_flow_ends(codec);
    assert forall|u: int, x: int|
        0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_writes.len() implies view_inside(
        args,
        (#[trigger] fl.units[u].side_writes[x]).view,
        rg(fl.units[u].side_writes[x].buf),
    ) by {
        lemma_serve_flow_unit(codec, u);
        lemma_side_placed(g1, p, z, codec, args, u);
    }
    assert forall|u: int, x: int|
        0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_reads.len() implies view_inside(
        args,
        (#[trigger] fl.units[u].side_reads[x]).view,
        rg(fl.units[u].side_reads[x].buf),
    ) by {
        lemma_serve_flow_unit(codec, u);
        lemma_side_placed(g1, p, z, codec, args, u);
    }
}

/// The norm's residual read lies inside its buffer.
proof fn lemma_norm_side_resid(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
    ensures
        unit_side_reads(12 + r as int, codec).len() == 3,
        view_inside(
            args,
            unit_side_reads(12 + r as int, codec)[0].view,
            frame_region(z, 1, args)(unit_side_reads(12 + r as int, codec)[0].buf),
        ),
{
    lemma_names_no_index_words(n_x());
    lemma_rows_placed(g1, p, z, codec, args, t_resid(r), codec, item_target(n_x()));
    assert(unit_side_reads(12 + r as int, codec)[0].buf == t_resid(r).buffer.0);
}

/// The norm's weight read lies inside its buffer.
proof fn lemma_norm_side_weight(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
    ensures
        unit_side_reads(12 + r as int, codec).len() == 3,
        view_inside(
            args,
            unit_side_reads(12 + r as int, codec)[1].view,
            frame_region(z, 1, args)(unit_side_reads(12 + r as int, codec)[1].buf),
        ),
{
    lemma_names_no_index_words(n_x());
    lemma_slice_placed(
        SplitRun { reference_graph: g1, p, z, codec },
        1,
        args,
        t_nweight(r),
        item_target(n_x()),
    );
    assert(unit_side_reads(12 + r as int, codec)[1].buf == t_nweight(r).buffer.0);
}

/// The norm's error word read lies inside its buffer.
proof fn lemma_norm_side_err(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
    ensures
        unit_side_reads(12 + r as int, codec).len() == 3,
        view_inside(
            args,
            unit_side_reads(12 + r as int, codec)[2].view,
            frame_region(z, 1, args)(unit_side_reads(12 + r as int, codec)[2].buf),
        ),
{
    lemma_names_no_index_words(n_x());
    lemma_slice_placed(
        SplitRun { reference_graph: g1, p, z, codec },
        1,
        args,
        t_err(r),
        item_target(n_x()),
    );
    assert(unit_side_reads(12 + r as int, codec)[2].buf == t_err(r).buffer.0);
}

/// The norm's side reads (the residual, its weight, the error word) lie inside their buffers.
proof fn lemma_norm_side_reads(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
    ensures
        forall|x: int|
            0 <= x < unit_side_reads(12 + r as int, codec).len() ==> view_inside(
                args,
                (#[trigger] unit_side_reads(12 + r as int, codec)[x]).view,
                frame_region(z, 1, args)(unit_side_reads(12 + r as int, codec)[x].buf),
            ),
{
    lemma_norm_side_resid(g1, p, z, codec, args, r);
    lemma_norm_side_weight(g1, p, z, codec, args, r);
    lemma_norm_side_err(g1, p, z, codec, args, r);
    let side = unit_side_reads(12 + r as int, codec);
    assert forall|x: int| 0 <= x < side.len() implies view_inside(
        args,
        (#[trigger] side[x]).view,
        frame_region(z, 1, args)(side[x].buf),
    ) by {
        assert(x == 0 || x == 1 || x == 2);
    }
}

/// So do its side writes (the new residual, the error word).
proof fn lemma_norm_side_writes(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    r: nat,
)
    requires
        fits(g1, p, z, codec, 1, args),
        r < 2,
    ensures
        forall|x: int|
            0 <= x < unit_side_writes(12 + r as int, codec).len() ==> view_inside(
                args,
                (#[trigger] unit_side_writes(12 + r as int, codec)[x]).view,
                frame_region(z, 1, args)(unit_side_writes(12 + r as int, codec)[x].buf),
            ),
{
    let (u, t) = (12 + r as int, item_target(n_x()));
    lemma_names_no_index_words(n_x());
    lemma_rows_placed(g1, p, z, codec, args, t_resid_out(r), codec, t);
    lemma_slice_placed(SplitRun { reference_graph: g1, p, z, codec }, 1, args, t_err(r), t);
    assert(unit_side_writes(u, codec)[0].buf == t_resid_out(r).buffer.0);
    assert(unit_side_writes(u, codec)[1].buf == t_err(r).buffer.0);
}

/// A buffer's whole block lies in the buffer.
proof fn lemma_whole_placed(sr: SplitRun, q: nat, args: Args, k: nat)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, q, args),
        plan_buffer(q, k),
    ensures
        view_inside(
            args,
            block_read(whole_of(BufferId(k), buffer_size(k))),
            frame_region(sr.z, q, args)(k),
        ),
        view_inside(
            args,
            block_write(whole_of(BufferId(k), buffer_size(k))),
            frame_region(sr.z, q, args)(k),
        ),
{
    lemma_buffer(sr.reference_graph, sr.p, sr.z, sr.codec, q, args, k);
    lemma_block_param(args, BufferId(k), buffer_size(k));
    let n = args.ints[buffer_size(k)] as nat;
    lemma_block_inside(args, whole_of(BufferId(k), buffer_size(k)), n, n);
}

/// So does the first word of a token buffer.
proof fn lemma_word_placed(sr: SplitRun, args: Args, k: nat)
    requires
        fits(sr.reference_graph, sr.p, sr.z, sr.codec, 1, args),
        k == 42 || k == 86,
    ensures
        view_inside(args, block_read(word_of(BufferId(k))), frame_region(sr.z, 1, args)(k)),
        view_inside(args, block_write(word_of(BufferId(k))), frame_region(sr.z, 1, args)(k)),
{
    lemma_buffer(sr.reference_graph, sr.p, sr.z, sr.codec, 1, args, k);
    lemma_block_word(args, BufferId(k));
    assert(shape_value(sr.z, buffer_size(k)) == 8 * sr.z.cap);
    lemma_block_inside(args, word_of(BufferId(k)), 8, args.ints[buffer_size(k)] as nat);
}

/// The side views lie in their buffers. A copy's are two whole buffers, or a token's word; the
/// norms': residual and new residual rows like the norm's, the norm weight one row, the error word
/// its 4 bytes.
proof fn lemma_side_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    u: int,
)
    requires
        fits(g1, p, z, codec, 1, args),
        0 <= u < 27,
    ensures
        forall|x: int|
            0 <= x < unit_side_reads(u, codec).len() ==> view_inside(
                args,
                (#[trigger] unit_side_reads(u, codec)[x]).view,
                frame_region(z, 1, args)(unit_side_reads(u, codec)[x].buf),
            ),
        forall|x: int|
            0 <= x < unit_side_writes(u, codec).len() ==> view_inside(
                args,
                (#[trigger] unit_side_writes(u, codec)[x]).view,
                frame_region(z, 1, args)(unit_side_writes(u, codec)[x].buf),
            ),
{
    if 12 <= u < 14 {
        let r = (u - 12) as nat;
        assert(12 + r as int == u);
        lemma_norm_side_reads(g1, p, z, codec, args, r);
        lemma_norm_side_writes(g1, p, z, codec, args, r);
    } else if u < 12 {
        let sr = SplitRun { reference_graph: g1, p, z, codec };
        let (from, to) = (copy_ports(u, codec)[0].buf, copy_outs(u, codec)[0].buf);
        assert(buffer_size(from) == feed_bytes(client_of(copy_unit_value(u))) && buffer_size(to)
            == feed_bytes(client_of(copy_unit_value(u))));
        lemma_whole_placed(sr, 1, args, from);
        lemma_whole_placed(sr, 1, args, to);
    } else if u >= 25 {
        lemma_word_placed(SplitRun { reference_graph: g1, p, z, codec }, args, 42);
        lemma_word_placed(SplitRun { reference_graph: g1, p, z, codec }, args, 86);
    }
}

/// The two blocks of a copy of the load plan lie in their buffers.
proof fn lemma_load_sides_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    u: int,
)
    requires
        fits(g1, p, z, codec, 0, args),
        0 <= u < 8,
    ensures
        forall|x: int|
            0 <= x < load_flow(codec).units[u].side_writes.len() ==> view_inside(
                args,
                (#[trigger] load_flow(codec).units[u].side_writes[x]).view,
                frame_region(z, 0, args)(load_flow(codec).units[u].side_writes[x].buf),
            ),
        forall|x: int|
            0 <= x < load_flow(codec).units[u].side_reads.len() ==> view_inside(
                args,
                (#[trigger] load_flow(codec).units[u].side_reads[x]).view,
                frame_region(z, 0, args)(load_flow(codec).units[u].side_reads[x].buf),
            ),
{
    lemma_load_flow_unit(codec, u);
    if !host_place(u) {
        let n = lane(u);
        let (from, to) = (pl_cut(n, codec).buf, pl_up(n, codec).buf);
        lemma_load_lane(u);
        assert(buffer_size(from) == up_shard(n).bytes && buffer_size(to) == up_shard(n).bytes);
        lemma_whole_placed(SplitRun { reference_graph: g1, p, z, codec }, 0, args, from);
        lemma_whole_placed(SplitRun { reference_graph: g1, p, z, codec }, 0, args, to);
    }
}

/// Every place of the load plan is in its buffer.
proof fn lemma_load_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 0, args),
    ensures
        ({
            let (fl, rg) = (load_flow(codec), frame_region(z, 0, args));
            &&& forall|x: int| 0 <= x < fl.entry.len() ==> placed(args, rg, #[trigger] fl.entry[x])
            &&& forall|u: int, o: int|
                0 <= u < fl.units.len() && 0 <= o < fl.units[u].outs.len() ==> placed(
                    args,
                    rg,
                    #[trigger] fl.units[u].outs[o],
                )
            &&& forall|u: int, x: int|
                0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_writes.len() ==> view_inside(
                    args,
                    (#[trigger] fl.units[u].side_writes[x]).view,
                    rg(fl.units[u].side_writes[x].buf),
                )
            &&& forall|u: int, x: int|
                0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_reads.len() ==> view_inside(
                    args,
                    (#[trigger] fl.units[u].side_reads[x]).view,
                    rg(fl.units[u].side_reads[x].buf),
                )
        }),
{
    let (fl, rg) = (load_flow(codec), frame_region(z, 0, args));
    lemma_hosts_placed(g1, p, z, codec, args);
    lemma_ups_placed(g1, p, z, codec, args);
    lemma_cuts_placed(g1, p, z, codec, args);
    lemma_load_flow_ends(codec);
    assert forall|u: int, o: int|
        0 <= u < fl.units.len() && 0 <= o < fl.units[u].outs.len() implies placed(
        args,
        rg,
        #[trigger] fl.units[u].outs[o],
    ) by {
        lemma_load_flow_unit(codec, u);
    }
    assert forall|u: int, x: int|
        0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_writes.len() implies view_inside(
        args,
        (#[trigger] fl.units[u].side_writes[x]).view,
        rg(fl.units[u].side_writes[x].buf),
    ) by {
        lemma_load_sides_placed(g1, p, z, codec, args, u);
    }
    assert forall|u: int, x: int|
        0 <= u < fl.units.len() && 0 <= x < fl.units[u].side_reads.len() implies view_inside(
        args,
        (#[trigger] fl.units[u].side_reads[x]).view,
        rg(fl.units[u].side_reads[x].buf),
    ) by {
        lemma_load_sides_placed(g1, p, z, codec, args, u);
    }
}

/// The host's weights are in their buffers.
proof fn lemma_hosts_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 0, args),
    ensures
        placed(args, frame_region(z, 0, args), pl_host(codec)),
        placed(args, frame_region(z, 0, args), pl_hhost(codec)),
{
    lemma_names_no_index_words(n_w());
    lemma_names_no_index_words(n_hw());
    lemma_slice_placed(
        SplitRun { reference_graph: g1, p, z, codec },
        0,
        args,
        t_host(),
        load_target(n_w()),
    );
    lemma_slice_placed(
        SplitRun { reference_graph: g1, p, z, codec },
        0,
        args,
        t_hhost(),
        load_target(n_hw()),
    );
}

/// The four uploaded slices are in their buffers.
proof fn lemma_ups_placed(g1: OperatorGraph, p: WeightCuts, z: RunShape, codec: CodecId, args: Args)
    requires
        fits(g1, p, z, codec, 0, args),
    ensures
        forall|u: int|
            0 <= u < 4 ==> placed(args, frame_region(z, 0, args), #[trigger] pl_up(u, codec)),
{
    assert forall|u: int| 0 <= u < 4 implies placed(
        args,
        frame_region(z, 0, args),
        #[trigger] pl_up(u, codec),
    ) by {
        lemma_names_no_index_words(up_node(u));
        if u < 2 {
            lemma_slice_placed(
                SplitRun { reference_graph: g1, p, z, codec },
                0,
                args,
                t_upload(u as nat),
                load_target(up_node(u)),
            );
        } else {
            lemma_slice_placed(
                SplitRun { reference_graph: g1, p, z, codec },
                0,
                args,
                t_hupload((u - 2) as nat),
                load_target(up_node(u)),
            );
        }
    }
}

/// The host's four cuts are in their buffers.
proof fn lemma_cuts_placed(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 0, args),
    ensures
        forall|u: int|
            0 <= u < 4 ==> placed(args, frame_region(z, 0, args), #[trigger] pl_cut(u, codec)),
{
    assert forall|u: int| 0 <= u < 4 implies placed(
        args,
        frame_region(z, 0, args),
        #[trigger] pl_cut(u, codec),
    ) by {
        lemma_names_no_index_words(up_node(u));
        if u < 2 {
            lemma_slice_placed(
                SplitRun { reference_graph: g1, p, z, codec },
                0,
                args,
                w_shard(u as nat).cut,
                load_target(up_node(u)),
            );
        } else {
            lemma_slice_placed(
                SplitRun { reference_graph: g1, p, z, codec },
                0,
                args,
                hw_shard((u - 2) as nat).cut,
                load_target(up_node(u)),
            );
        }
    }
}

/// **Arguments that fit a plan's frame keep every view in its buffer and the buffers apart.**
pub proof fn lemma_frame_regions(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
)
    requires
        fits(g1, p, z, codec, q, args),
    ensures
        regions_ok(args, plan_flow(q, codec), frame_region(z, q, args)),
{
    if q == 0 {
        lemma_load_placed(g1, p, z, codec, args);
    } else {
        lemma_serve_placed(g1, p, z, codec, args);
    }
    lemma_frame_apart(g1, p, z, codec, q, args);
    lemma_frame_pres(g1, p, z, codec, q, args);
    reveal(regions_ok);
}

/// Different buffers of plan `q`'s frame share no byte.
proof fn lemma_frame_apart(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
)
    requires
        fits(g1, p, z, codec, q, args),
    ensures
        forall|b1: nat, b2: nat|
            b1 != b2 ==> (#[trigger] frame_region(z, q, args)(b1)).disjoint(
                #[trigger] frame_region(z, q, args)(b2),
            ),
{
    assert forall|b1: nat, b2: nat| b1 != b2 implies (#[trigger] frame_region(z, q, args)(
        b1,
    )).disjoint(#[trigger] frame_region(z, q, args)(b2)) by {
        lemma_regions_apart(SplitRun { reference_graph: g1, p, z, codec }, q, args, b1, b2);
    }
}

/// The integer facts plan `q`'s events assume read only their buffers.
proof fn lemma_frame_pres(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    q: nat,
    args: Args,
)
    requires
        fits(g1, p, z, codec, q, args),
    ensures
        forall|u: int, e: int, f: int|
            0 <= u < plan_flow(q, codec).units.len() && 0 <= e < unit_pres(
                plan_flow(q, codec).units[u],
            ).len() && 0 <= f < unit_pres(plan_flow(q, codec).units[u])[e].len() ==> fact_inside(
                args,
                (#[trigger] unit_pres(plan_flow(q, codec).units[u])[e][f]).fact,
                frame_region(z, q, args)(unit_pres(plan_flow(q, codec).units[u])[e][f].buf),
            ),
{
    let fl = plan_flow(q, codec);
    lemma_sampler_pres_inside(g1, p, z, codec, args);
    if q == 0 {
        lemma_load_flow_ends(codec);
    } else {
        lemma_serve_flow_ends(codec);
    }
    assert forall|u: int, e: int, f: int|
        0 <= u < fl.units.len() && 0 <= e < unit_pres(fl.units[u]).len() && 0 <= f < unit_pres(
            fl.units[u],
        )[e].len() implies fact_inside(
        args,
        (#[trigger] unit_pres(fl.units[u])[e][f]).fact,
        frame_region(z, q, args)(unit_pres(fl.units[u])[e][f].buf),
    ) by {
        if q == 0 {
            lemma_load_flow_unit(codec, u);
        } else {
            lemma_serve_flow_unit(codec, u);
        }
    }
}

/// An integer precondition of a serving unit is the fact of the position table it names.
proof fn lemma_unit_pre_is(codec: CodecId, u: int, e: int, f: int) -> (k: nat)
    requires
        0 <= u < 27,
        0 <= e < unit_pres(serve_flow(codec).units[u]).len(),
        0 <= f < unit_pres(serve_flow(codec).units[u])[e].len(),
    ensures
        k == 46 || k == 47,
        unit_pres(serve_flow(codec).units[u])[e][f].fact == long_fact(BufferId(k)),
        unit_pres(serve_flow(codec).units[u])[e][f].buf == k,
{
    lemma_serve_flow_split(codec, u);
    lemma_long_fact(0);
    lemma_long_fact(1);
    unit_pres(serve_flow(codec).units[u])[e][f].buf
}

/// One serving unit's integer preconditions lie inside its frame: the sampler's read a position
/// table.
proof fn lemma_unit_pres_inside(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
    u: int,
)
    requires
        fits(g1, p, z, codec, 1, args),
        0 <= u < 27,
    ensures
        forall|e: int, f: int|
            0 <= e < unit_pres(serve_flow(codec).units[u]).len() && 0 <= f < unit_pres(
                serve_flow(codec).units[u],
            )[e].len() ==> fact_inside(
                args,
                (#[trigger] unit_pres(serve_flow(codec).units[u])[e][f]).fact,
                frame_region(z, 1, args)(unit_pres(serve_flow(codec).units[u])[e][f].buf),
            ),
{
    assert forall|e: int, f: int|
        0 <= e < unit_pres(serve_flow(codec).units[u]).len() && 0 <= f < unit_pres(
            serve_flow(codec).units[u],
        )[e].len() implies fact_inside(
        args,
        (#[trigger] unit_pres(serve_flow(codec).units[u])[e][f]).fact,
        frame_region(z, 1, args)(unit_pres(serve_flow(codec).units[u])[e][f].buf),
    ) by {
        let k = lemma_unit_pre_is(codec, u, e, f);
        lemma_long_fact_inside(g1, p, z, codec, args, k);
    }
}

/// The serving plan's facts read only their buffers: the sampler's on each rank's table.
proof fn lemma_sampler_pres_inside(
    g1: OperatorGraph,
    p: WeightCuts,
    z: RunShape,
    codec: CodecId,
    args: Args,
)
    requires
        fits(g1, p, z, codec, 1, args) || fits(g1, p, z, codec, 0, args),
    ensures
        fits(g1, p, z, codec, 1, args) ==> forall|u: int, e: int, f: int|
            0 <= u < 27 && 0 <= e < unit_pres(serve_flow(codec).units[u]).len() && 0 <= f
                < unit_pres(serve_flow(codec).units[u])[e].len() ==> fact_inside(
                args,
                (#[trigger] unit_pres(serve_flow(codec).units[u])[e][f]).fact,
                frame_region(z, 1, args)(unit_pres(serve_flow(codec).units[u])[e][f].buf),
            ),
{
    if fits(g1, p, z, codec, 1, args) {
        assert forall|u: int, e: int, f: int|
            0 <= u < 27 && 0 <= e < unit_pres(serve_flow(codec).units[u]).len() && 0 <= f
                < unit_pres(serve_flow(codec).units[u])[e].len() implies fact_inside(
            args,
            (#[trigger] unit_pres(serve_flow(codec).units[u])[e][f]).fact,
            frame_region(z, 1, args)(unit_pres(serve_flow(codec).units[u])[e][f].buf),
        ) by {
            lemma_unit_pres_inside(g1, p, z, codec, args, u);
        }
    }
}

} // verus!
