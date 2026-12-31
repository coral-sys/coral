//! **The run's entry facts**: every record's entry assertions hold where the run says they come
//! from. The load record's weights and each serving record's inbox block (the request's row, words
//! and position) hold their leaf values at the record's entry: trusted ingress, checked here on the
//! run's bytes. Each serving record's slices and head slices are carried from the load record's
//! exit: nothing in between writes them, and the batch's view re-attaches the upload's
//! (`lemma_we_tile_selects`).
use crate::buffers::*;
use crate::deploy::*;
use crate::full::*;
use crate::head_model::*;
use crate::head_units::*;
use crate::ingress_copy::*;
use crate::model::*;
use crate::one_item::*;
use crate::packed_rows::*;
use crate::ranks::*;
use crate::sampler::*;
use crate::serve_meets_body::*;
use crate::serve_meets_head::*;
use crate::serve_meets_run::*;
use crate::serve_run::*;
use crate::serve_trace::*;
use crate::table::*;
use crate::terms::*;
use crate::tile::*;
use crate::token::*;
use crate::unit::*;
use crate::units::*;
use crate::uploads::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::graph::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::optimization::graph::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use coral_spec::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- A tile holds its named value
/// The element coordinate of a view point.
pub proof fn lemma_we_elem(m: Mem, args: Args, pt: Point)
    requires
        pt.len() == 3,
    ensures
        eval_affine(m, args, pt, elem_affine()) == Some(pt[2]),
{
    lemma_lin_var(args, pt, dim(2), pt[2]);
    lemma_aff_without_words(m, args, pt, lin(0, seq![(1int, dim(2))]));
    assert(elem_affine() == aff(lin(0, seq![(1int, dim(2))]), seq![]));
}

/// The step a target names at every point of a one-item tile: `load_target` names the load key's
/// step, `item_target` item 0's.
pub open spec fn names_at(names: Names, t: TargetName, step: StepId) -> bool {
    ||| (t == load_target(t.node) && names.contains_key(load_key()) && names[load_key()] == step)
    ||| (t == item_target(t.node) && names.contains_key(ItemKey { group: -2, index: 0 })
        && names[ItemKey { group: -2, index: 0 }] == step)
}

/// What a named target resolves to at a point of item 0.
pub proof fn lemma_we_target(
    m: Mem,
    args: Args,
    names: Names,
    tg: TargetName,
    step: StepId,
    pt: Point,
)
    requires
        names_at(names, tg, step),
        pt.len() == 3,
        pt[0] == 0,
    ensures
        target_id(m, args, names, tg, pt) == Some((ValueId { step, node: tg.node }, pt[2])),
{
    lemma_we_elem(m, args, pt);
    if tg == load_target(tg.node) && names.contains_key(load_key()) && names[load_key()] == step {
        lemma_load_key(m, args, pt, tg.node);
        lemma_load_target(tg.node);
    } else {
        lemma_item_key(m, args, pt, tg.node);
        lemma_item_target(tg.node);
    }
}

// ---------------------------------------------------------------- A one-row view holds its named
// value
/// `a` holds in `m` for every choice of the values it is checked for (`holds_for` at every `of`).
/// Opaque: the step that reads it reveals it.
#[verifier::opaque]
pub open spec fn holds_every(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
) -> bool {
    forall|of: spec_fn(ValueId) -> bool| holds_for(cx, m, args, names, a, env, of)
}

/// **A one-row view holds its named value, for either kind of value**: its points are row 0's
/// elements, they decode to `x`, and `env` has `x` for the value the target names there.
pub proof fn lemma_we_holds_row(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: View,
    x: Tensor,
    names: Names,
    tg: TargetName,
    step: StepId,
    env: Env,
)
    requires
        row_stores(cx, m, args, v, x),
        v.guards.len() == 0,
        forall|pt: Point| #[trigger] point_ok(m, args, v, pt) <==> row_point(1, x.len(), pt),
        names_at(names, tg, step),
        env.contains_key(ValueId { step, node: tg.node }),
        env[(ValueId { step, node: tg.node })] == Outcome::Ok(x),
    ensures
        holds(cx, m, args, names, MemAssert::Stores { view: v, target: tg }, env),
        holds_every(cx, m, args, names, MemAssert::Stores { view: v, target: tg }, env),
{
    reveal(holds_every);
    assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies guards_defined(
        m,
        args,
        pt,
        v.guards,
    ) && (guards_hold(m, args, pt, v.guards) ==> stores_at(cx, m, args, names, v, tg, env, pt))
        && target_id(m, args, names, tg, pt) is Some by {
        assert(point_ok(m, args, v, pt));
        assert(row_point(1, x.len(), pt));
        reveal(row_stores);
        lemma_we_target(m, args, names, tg, step, pt);
    }
    assert forall|of: spec_fn(ValueId) -> bool|
        holds_for(cx, m, args, names, MemAssert::Stores { view: v, target: tg }, env, of) by {
        assert forall|pt: Point| #[trigger]
            in_box(args, pt, v.rank, v.bounds) implies guards_defined(m, args, pt, v.guards) && (
        guards_hold(m, args, pt, v.guards) ==> match target_id(m, args, names, tg, pt) {
            Some((id, e)) => of(id) ==> stores_at(cx, m, args, names, v, tg, env, pt),
            None => false,
        }) by {
            assert(in_box(args, pt, v.rank, v.bounds));
        }
    }
}

/// A one-item tile in state `i` holds its named value, from its bytes at its base.
pub proof fn lemma_we_holds_tile(
    rec: nat,
    i: nat,
    t: Tile,
    codec: CodecId,
    x: Tensor,
    names: Names,
    tg: TargetName,
    step: StepId,
    env: Env,
)
    requires
        tile_ok(run_args(rec), t, 1, x.len()),
        row_decodes(wit_codecs(), codec, wit_mem(i), run_args(rec).base[t.buffer], t.width, x),
        names_at(names, tg, step),
        env.contains_key(ValueId { step, node: tg.node }),
        env[(ValueId { step, node: tg.node })] == Outcome::Ok(x),
    ensures
        holds(
            wit_codecs(),
            wit_mem(i),
            run_args(rec),
            names,
            MemAssert::Stores { view: tile_view(t, codec), target: tg },
            env,
        ),
        holds_every(
            wit_codecs(),
            wit_mem(i),
            run_args(rec),
            names,
            MemAssert::Stores { view: tile_view(t, codec), target: tg },
            env,
        ),
{
    let (m, args, v) = (wit_mem(i), run_args(rec), tile_view(t, codec));
    lemma_tile_holds(wit_codecs(), m, args, t, codec, x);
    lemma_tile_view(t, codec);
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) <==> row_point(1, x.len(), pt) by {
        lemma_tile_point(m, args, t, codec, 1, x.len(), pt);
    }
    lemma_we_holds_row(wit_codecs(), m, args, v, x, names, tg, step, env);
}

/// A one-row integer table in state `i` holds its named value, from its bytes at its base.
pub proof fn lemma_we_holds_table(
    rec: nat,
    i: nat,
    b: BufferId,
    w: nat,
    codec: CodecId,
    x: Tensor,
    names: Names,
    tg: TargetName,
    step: StepId,
    env: Env,
)
    requires
        table_ok(run_args(rec), b, 1),
        row_decodes(wit_codecs(), codec, wit_mem(i), run_args(rec).base[b], w, x),
        names_at(names, tg, step),
        env.contains_key(ValueId { step, node: tg.node }),
        env[(ValueId { step, node: tg.node })] == Outcome::Ok(x),
    ensures
        holds(
            wit_codecs(),
            wit_mem(i),
            run_args(rec),
            names,
            MemAssert::Stores { view: table_view(b, w, x.len(), codec), target: tg },
            env,
        ),
        holds_every(
            wit_codecs(),
            wit_mem(i),
            run_args(rec),
            names,
            MemAssert::Stores { view: table_view(b, w, x.len(), codec), target: tg },
            env,
        ),
{
    let (m, args, v) = (wit_mem(i), run_args(rec), table_view(b, w, x.len(), codec));
    lemma_table_holds(wit_codecs(), m, args, b, w, codec, x);
    lemma_table_view(b, w, x.len(), codec);
    assert forall|pt: Point| #[trigger] point_ok(m, args, v, pt) <==> row_point(1, x.len(), pt) by {
        lemma_table_point(m, args, b, w, x.len(), codec, 1, pt);
    }
    lemma_we_holds_row(wit_codecs(), m, args, v, x, names, tg, step, env);
}

// ---------------------------------------------------------------- An integer table's bytes
/// The run's integer formats: `u32` cells for the words, `i64` for positions and tokens.
pub open spec fn int_codec(k: nat) -> CodecId {
    if cell_width(k) == 4 {
        CodecId(1)
    } else {
        CodecId(2)
    }
}

/// Integer table `k`'s slot in state `i` holds its values, cell by cell.
pub proof fn lemma_we_int_slot(i: nat, k: nat)
    requires
        is_witness_buffer(k),
        is_int_buf(k),
    ensures
        row_decodes(
            wit_codecs(),
            int_codec(k),
            wit_mem(i),
            run_addr(k),
            cell_width(k),
            sr_vals(i, k),
        ),
{
    reveal(row_decodes);
    reveal(sr_vals);
    let (m, a, w, x) = (wit_mem(i), run_addr(k), cell_width(k), sr_vals(i, k));
    assert forall|e: int| 0 <= e < x.len() implies #[trigger] cell_decodes(
        wit_codecs(),
        int_codec(k),
        m,
        addr_plus(a, w * e),
        w,
        Scalar::Finite(x[e]),
    ) by {
        let v = wit_val(i, k, e as nat);
        lemma_witness_val_range(i, k, e as nat);
        let c = addr_plus(a, w * e);
        assert forall|b: int| 0 <= b < w implies #[trigger] m.bytes.contains_key(addr_plus(c, b))
            && m.bytes[addr_plus(c, b)] == (if b == 0 {
            v as u8
        } else {
            0u8
        }) by {
            lemma_witness_int_cell(i, k, e as nat, b as nat);
            assert(addr_plus(c, b) == (Addr {
                device: run_device(k),
                offset: (256 * k + w * e + b) as int,
            }));
        }
        let bs = Seq::new(w, |b: int| m.bytes[addr_plus(c, b)]);
        lemma_witness_decode(int_codec(k), 0, seq![bs]);
        assert forall|b: int| 0 <= b < w implies #[trigger] bs[b] == (if b == 0 {
            v as u8
        } else {
            0u8
        }) by {
            assert(m.bytes.contains_key(addr_plus(c, b)));
        }
        if w == 4 {
            assert(bs[0] == v as u8 && bs[1] == 0u8 && bs[2] == 0u8 && bs[3] == 0u8);
            assert(le_u32(bs) == v);
        } else {
            assert(bs[0] == v as u8 && bs[1] == 0u8 && bs[2] == 0u8 && bs[3] == 0u8);
            assert(bs[4] == 0u8 && bs[5] == 0u8 && bs[6] == 0u8 && bs[7] == 0u8);
            assert(le_u32(bs.subrange(0, 4)) == v && le_u32(bs.subrange(4, 8)) == 0);
            assert(le_u64(bs) == v);
        }
        reveal(cell_decodes);
    }
}

// ---------------------------------------------------------------- The leaves
/// The optimized graph is the whole graph that `derive` gives: no padding, the client inputs and
/// weights as `full_kinds` says.
pub proof fn lemma_we_optimized_graph(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        is_full(optimized_graph(wit_d(g1, p))),
        optimized_graph(wit_d(g1, p)).padding == no_padding(),
        forall|s: StepId|
            !#[trigger] is_pad(optimized_graph(wit_d(g1, p)), wit_run().step_graph, s),
{
    lemma_full_derived(g1, full_cert(p), p);
    reveal(is_full);
    assert(optimized_graph(wit_d(g1, p)).padding == no_padding());
}

/// What the run reads of the optimized graph, from `is_full` once: the client inputs and weights
/// and their stages, the slices' kinds, and the serving stage's output. Opaque: the callers read
/// only these.
#[verifier::opaque]
pub open spec fn optimized_graph_facts(g: OperatorGraph) -> bool {
    &&& g.padding == no_padding()
    &&& g.stages.contains_key(split_stage()) && g.stages.contains_key(load_stage())
    &&& forall|n: GraphNodeId|
        (n == n_x() || n == n_words() || n == n_pos()) ==> {
            &&& g.nodes.contains_key(n) && g.kinds.contains_key(g.nodes[n].op)
            &&& #[trigger] g.kinds[g.nodes[n].op] is ClientInput
            &&& g.stages[split_stage()].contains(n) && !g.stages[load_stage()].contains(n)
        }
    &&& forall|n: GraphNodeId|
        (n == n_w() || n == n_hw()) ==> {
            &&& g.nodes.contains_key(n) && g.kinds.contains_key(g.nodes[n].op)
            &&& #[trigger] g.kinds[g.nodes[n].op] is Weight
            &&& g.stages[load_stage()].contains(n) && !g.stages[split_stage()].contains(n)
        }
    &&& forall|r: nat|
        r < 2 ==> !(#[trigger] g.kinds[g.nodes[n_slice(r)].op] is ClientInput) && !(
        g.kinds[g.nodes[n_slice(r)].op] is Weight)
    &&& forall|r: nat|
        r < 2 ==> !(#[trigger] g.kinds[g.nodes[n_hslice(r)].op] is ClientInput) && !(
        g.kinds[g.nodes[n_hslice(r)].op] is Weight)
    &&& g.outputs.contains_key(split_stage()) && g.outputs[split_stage()] == seq![n_token()]
}

/// The optimized graph's facts, from its derivation (`lemma_we_optimized_graph`).
pub proof fn lemma_we_facts(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        optimized_graph_facts(optimized_graph(wit_d(g1, p))),
        forall|s: StepId|
            !#[trigger] is_pad(optimized_graph(wit_d(g1, p)), wit_run().step_graph, s),
{
    let g = optimized_graph(wit_d(g1, p));
    lemma_we_optimized_graph(g1, p);
    lemma_full_parts(g);
    reveal(is_full);
    reveal(optimized_graph_facts);
    assert(is_full_node(n_x()) && is_full_node(n_words()) && is_full_node(n_pos()) && is_full_node(
        n_w(),
    ) && is_full_node(n_hw()));
    assert(!is_full_load(n_x()) && !is_full_load(n_words()) && !is_full_load(n_pos())
        && is_full_load(n_w()) && is_full_load(n_hw()));
    assert forall|r: nat| r < 2 implies !(#[trigger] g.kinds[g.nodes[n_slice(r)].op] is ClientInput)
        && !(g.kinds[g.nodes[n_slice(r)].op] is Weight) by {
        lemma_slice_node(g, r);
    }
    assert forall|r: nat| r < 2 implies !(#[trigger] g.kinds[g.nodes[n_hslice(
        r,
    )].op] is ClientInput) && !(g.kinds[g.nodes[n_hslice(r)].op] is Weight) by {
        lemma_hslice_node(g, r);
    }
}

/// The run's step graph and leaves (what the leaf lemmas read of the run).
proof fn lemma_we_run_leaves()
    ensures
        wit_run().step_graph == run_step_graph(),
        wit_run().ingress == wit_ingress(),
        wit_run().weights == wit_weights(),
{
    reveal(wit_run);
}

/// Request `s`'s value of client input `node`: row `s`, words 0, position `s - 1`.
pub open spec fn req_val(s: nat, node: GraphNodeId) -> Tensor {
    if node == n_x() {
        seq![s as real]
    } else if node == n_words() {
        Seq::new(7, |e: int| 0real)
    } else {
        seq![(s - 1) as real]
    }
}

/// The leaf values: each serving step's request and the pinned weights.
pub proof fn lemma_we_leaf(g1: OperatorGraph, p: WeightCuts, id: ValueId)
    requires
        split_source_ok(g1, p),
        leaf_env(wit_d(g1, p), wit_run()).contains_key(id),
    ensures
        ((id.step == StepId(1) || id.step == StepId(2)) && (id.node == n_x() || id.node == n_words()
            || id.node == n_pos()) && leaf_env(wit_d(g1, p), wit_run())[id] == Outcome::Ok(
            req_val(id.step.0, id.node),
        )) || ((id.node == n_w() || id.node == n_hw()) && leaf_env(wit_d(g1, p), wit_run())[id]
            == Outcome::Ok(seq![1real, 2real])),
{
    lemma_we_facts(g1, p);
    reveal(optimized_graph_facts);
    lemma_we_run_leaves();
    assert(n_w() != n_hw());
    let d = wit_d(g1, p);
    if (id.step == StepId(1) || id.step == StepId(2)) && id.node == n_words() {
        assert(wit_ingress()[id] =~= Seq::new(7, |e: int| 0real));
    }
}

/// Request `s`'s value of client input `node` is a leaf of the run, with its value.
pub proof fn lemma_we_req(g1: OperatorGraph, p: WeightCuts, s: nat, node: GraphNodeId)
    requires
        split_source_ok(g1, p),
        s == 1 || s == 2,
        node == n_x() || node == n_words() || node == n_pos(),
    ensures
        leaf_env(wit_d(g1, p), wit_run()).contains_key(ValueId { step: StepId(s), node }),
        leaf_env(wit_d(g1, p), wit_run())[(ValueId { step: StepId(s), node })] == Outcome::Ok(
            req_val(s, node),
        ),
{
    let (d, r, id) = (wit_d(g1, p), wit_run(), ValueId { step: StepId(s), node });
    lemma_we_facts(g1, p);
    reveal(optimized_graph_facts);
    lemma_we_run_leaves();
    lemma_run_step_graph();
    assert(r.step_graph.steps[s as int].stage == split_stage());
    assert(instantiated(optimized_graph(d), r.step_graph, id));
    assert(wit_ingress().contains_key(id));
    if node == n_words() {
        assert(wit_ingress()[id] =~= Seq::new(7, |e: int| 0real));
    }
}

/// Weight `node` at the load step is a leaf of the run, with its value `[1, 2]`.
pub proof fn lemma_we_weight(g1: OperatorGraph, p: WeightCuts, node: GraphNodeId)
    requires
        split_source_ok(g1, p),
        node == n_w() || node == n_hw(),
    ensures
        leaf_env(wit_d(g1, p), wit_run()).contains_key(ValueId { step: StepId(0), node }),
        leaf_env(wit_d(g1, p), wit_run())[(ValueId { step: StepId(0), node })] == Outcome::Ok(
            seq![1real, 2real],
        ),
{
    let (d, r, id) = (wit_d(g1, p), wit_run(), ValueId { step: StepId(0), node });
    lemma_we_facts(g1, p);
    reveal(optimized_graph_facts);
    lemma_we_run_leaves();
    lemma_run_step_graph();
    assert(r.step_graph.steps[0].stage == load_stage());
    assert(instantiated(optimized_graph(d), r.step_graph, id));
    assert(wit_weights().contains_key(node));
}

/// **Every leaf tensor has its value length**, with the optimized graph's lengths at the run's
/// shape.
pub proof fn lemma_we_leaf_lens(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
    ensures
        forall|id: ValueId| #[trigger]
            leaf_env(wit_d(g1, p), wit_run()).contains_key(id) ==> ok_value(
                leaf_env(wit_d(g1, p), wit_run())[id],
            ).len() == (optimized_graph(wit_d(g1, p)).lens)(id),
{
    let d = wit_d(g1, p);
    assert forall|id: ValueId| #[trigger] leaf_env(d, wit_run()).contains_key(id) implies ok_value(
        leaf_env(d, wit_run())[id],
    ).len() == (optimized_graph(d).lens)(id) by {
        lemma_we_leaf_len(g1, p, id);
    }
}

/// One leaf tensor has its value's length.
proof fn lemma_we_leaf_len(g1: OperatorGraph, p: WeightCuts, id: ValueId)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
        leaf_env(wit_d(g1, p), wit_run()).contains_key(id),
    ensures
        ok_value(leaf_env(wit_d(g1, p), wit_run())[id]).len() == (optimized_graph(
            wit_d(g1, p),
        ).lens)(id),
{
    lemma_we_leaf(g1, p, id);
    crate::startup_bind::lemma_lens_at(optimized_graph(wit_d(g1, p)), run_shape(), id.step);
}

/// Which entry facts are leaf facts: the weights and the inbox block are, the slices and head
/// slices are not.
pub proof fn lemma_we_kinds(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        is_ingress_assert(wit_d(g1, p), weight_stored(wit_codec())),
        is_ingress_assert(wit_d(g1, p), hweight_stored(wit_codec())),
        forall|v: nat|
            v < 3 ==> #[trigger] is_ingress_assert(wit_d(g1, p), inbox_stored(v, wit_codec())),
        forall|r: nat|
            r < 2 ==> !#[trigger] is_ingress_assert(wit_d(g1, p), slice_read(r, wit_codec())),
        forall|r: nat|
            r < 2 ==> !#[trigger] is_ingress_assert(wit_d(g1, p), hslice_read(r, wit_codec())),
{
    lemma_we_facts(g1, p);
    reveal(optimized_graph_facts);
    lemma_load_target(n_w());
    lemma_load_target(n_hw());
    assert forall|v: nat| v < 3 implies #[trigger] is_ingress_assert(
        wit_d(g1, p),
        inbox_stored(v, wit_codec()),
    ) by {
        lemma_item_target(feed_of(v, wit_codec()).node);
    }
    assert forall|r: nat| r < 2 implies !#[trigger] is_ingress_assert(
        wit_d(g1, p),
        slice_read(r, wit_codec()),
    ) by {
        lemma_load_target(n_slice(r));
    }
    assert forall|r: nat| r < 2 implies !#[trigger] is_ingress_assert(
        wit_d(g1, p),
        hslice_read(r, wit_codec()),
    ) by {
        lemma_load_target(n_hslice(r));
    }
}

// ---------------------------------------------------------------- The records' entries
/// Record `k`'s plan, entry memory, arguments and names.
pub proof fn lemma_we_rec(g1: OperatorGraph, p: WeightCuts, k: nat)
    requires
        k < 3,
    ensures
        wit_run().invocations.len() == 3,
        entry_of(wit_d(g1, p), wit_run(), k as int) == (if k == 0 {
            wit_plan(0).entry
        } else {
            wit_plan(1).entry
        }),
        exit_of(wit_d(g1, p), wit_run(), k as int) == (if k == 0 {
            wit_plan(0).exit
        } else {
            wit_plan(1).exit
        }),
        invocation_entry(wit_run().invocations[k as int]) == wit_mem(
            if k == 0 {
                0nat
            } else {
                rec_base(k)
            },
        ),
        invocation_exit(wit_run().invocations[k as int]) == wit_mem(
            if k == 0 {
                8nat
            } else if k == 1 {
                rec_base(2)
            } else {
                64nat
            },
        ),
        wit_run().invocations[k as int].args == run_args(k),
        wit_run().invocations[k as int].names == run_names(k),
        wit_run().invocations[k as int].steps == seq![StepId(k)],
{
    lemma_wit_run();
    lemma_witness_contract_of(
        g1,
        p,
        if k == 0 {
            0nat
        } else {
            1nat
        },
        0,
    );
    let st = wit_invocation(k);
    let n = wit_n_units(k);
    assert(wit_run().invocations[k as int] == st);
    assert(st.units[0] == wit_unit(k, 0) && st.units.last() == wit_unit(k, (n - 1) as nat));
    lemma_witness_unit_ends(k, 0);
    lemma_witness_unit_ends(k, (n - 1) as nat);
    assert(op_index(k, (n - 1) as nat, (wit_n_events(k, (n - 1) as nat) - 1) as nat) + 1 == (if k
        == 0 {
        8nat
    } else if k == 1 {
        rec_base(2)
    } else {
        64nat
    }));
}

/// Record `k`'s entry and exit memories, arguments, names and steps (what does not depend on the
/// deployment).
pub proof fn lemma_we_rec_mem(k: nat)
    requires
        k < 3,
    ensures
        wit_run().invocations.len() == 3,
        invocation_entry(wit_run().invocations[k as int]) == wit_mem(
            if k == 0 {
                0nat
            } else {
                rec_base(k)
            },
        ),
        invocation_exit(wit_run().invocations[k as int]) == wit_mem(
            if k == 0 {
                8nat
            } else if k == 1 {
                rec_base(2)
            } else {
                64nat
            },
        ),
        wit_run().invocations[k as int].args == run_args(k),
        wit_run().invocations[k as int].names == run_names(k),
        wit_run().invocations[k as int].steps == seq![StepId(k)],
{
    lemma_we_rec(arbitrary(), arbitrary(), k);
}

/// The run's three records.
proof fn lemma_we_run_steps()
    ensures
        wit_run().invocations.len() == 3,
        wit_run().invocations[0] == wit_invocation(0),
        wit_run().invocations[1] == wit_invocation(1),
        wit_run().invocations[2] == wit_invocation(2),
{
    reveal(wit_run);
}

/// Serving record `s`'s entry facts are the serving plan's.
proof fn lemma_we_entry_of(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        s == 1 || s == 2,
    ensures
        entry_of(wit_d(g1, p), wit_run(), s as int) == wit_plan(1).entry,
        wit_plan(1).entry.len() == 7,
{
    lemma_we_plans(g1, p);
    lemma_we_run_steps();
    lemma_we_serve_entry_len();
}

/// The deployment's two plans are the run's.
proof fn lemma_we_plans(g1: OperatorGraph, p: WeightCuts)
    ensures
        wit_d(g1, p).plans.len() == 2,
        wit_d(g1, p).plans[0] == wit_plan(0),
        wit_d(g1, p).plans[1] == wit_plan(1),
{
}

/// The serving plan's entry has seven facts.
proof fn lemma_we_serve_entry_len()
    ensures
        wit_plan(1).entry.len() == 7,
{
    lemma_we_serve_entry();
}

/// The load plan's entry: its two weights.
pub proof fn lemma_we_load_entry()
    ensures
        wit_plan(0).entry == seq![weight_stored(wit_codec()), hweight_stored(wit_codec())],
{
    reveal(load_plan);
}

/// The load plan's exit: both slices and both head slices.
pub proof fn lemma_we_load_exit()
    ensures
        wit_plan(0).exit == seq![
            slice_stored(0, wit_codec()),
            slice_stored(1, wit_codec()),
            hslice_stored(0, wit_codec()),
            hslice_stored(1, wit_codec()),
        ],
{
    reveal(load_plan);
}

/// The serving plan's entry: the slices, the head slices and the inbox block.
pub proof fn lemma_we_serve_entry()
    ensures
        wit_plan(1).entry == seq![
            slice_read(0, wit_codec()),
            slice_read(1, wit_codec()),
            hslice_read(0, wit_codec()),
            hslice_read(1, wit_codec()),
            inbox_stored(0, wit_codec()),
            inbox_stored(1, wit_codec()),
            inbox_stored(2, wit_codec()),
        ],
{
    reveal(serve_plan);
}

/// The plans' entries: the load's two weights; the serving plan's slices, head slices and the inbox
/// block.
pub proof fn lemma_we_entries()
    ensures
        wit_plan(0).entry == seq![weight_stored(wit_codec()), hweight_stored(wit_codec())],
        wit_plan(1).entry == seq![
            slice_read(0, wit_codec()),
            slice_read(1, wit_codec()),
            hslice_read(0, wit_codec()),
            hslice_read(1, wit_codec()),
            inbox_stored(0, wit_codec()),
            inbox_stored(1, wit_codec()),
            inbox_stored(2, wit_codec()),
        ],
        wit_plan(0).exit == seq![
            slice_stored(0, wit_codec()),
            slice_stored(1, wit_codec()),
            hslice_stored(0, wit_codec()),
            hslice_stored(1, wit_codec()),
        ],
{
    lemma_we_load_entry();
    lemma_we_load_exit();
    lemma_we_serve_entry();
}

// ---------------------------------------------------------------- Ingress, one fact at a time
/// The load record's weight facts hold their leaf values at its entry.
pub proof fn lemma_we_weights(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        holds_every(
            wit_codecs(),
            wit_mem(0),
            run_args(0),
            run_names(0),
            weight_stored(wit_codec()),
            leaf_env(wit_d(g1, p), wit_run()),
        ),
        holds_every(
            wit_codecs(),
            wit_mem(0),
            run_args(0),
            run_names(0),
            hweight_stored(wit_codec()),
            leaf_env(wit_d(g1, p), wit_run()),
        ),
{
    let env = leaf_env(wit_d(g1, p), wit_run());
    lemma_body_tiles_load(0);
    lemma_body_upload_vals(0);
    lemma_we_weight(g1, p, n_w());
    lemma_we_weight(g1, p, n_hw());
    lemma_load_target(n_w());
    lemma_load_target(n_hw());
    lemma_serving_state_row(0, 0, 26);
    lemma_serving_state_row(0, 0, 32);
    assert(sr_vals(0, 115) == seq![1real, 2real]) by {
        reveal(sr_vals);
        assert(sr_vals(0, 115) =~= seq![1real, 2real]);
    }
    lemma_we_holds_tile(
        0,
        0,
        t_host(),
        wit_codec(),
        seq![1real, 2real],
        run_names(0),
        load_target(n_w()),
        StepId(0),
        env,
    );
    lemma_we_holds_tile(
        0,
        0,
        t_hhost(),
        wit_codec(),
        seq![1real, 2real],
        run_names(0),
        load_target(n_hw()),
        StepId(0),
        env,
    );
}

/// The slot that record `s` gives the plan's inbox buffer for client value `v`.
pub open spec fn inbox_slot(s: nat, v: nat) -> nat {
    rec_slot(s, 80 + v)
}

/// Record `s`'s inbox row holds request `s`'s row at its entry.
pub proof fn lemma_we_inbox_row(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        split_source_ok(g1, p),
        s == 1 || s == 2,
    ensures
        holds_every(
            wit_codecs(),
            wit_mem(rec_base(s)),
            run_args(s),
            run_names(s),
            inbox_stored(0, wit_codec()),
            leaf_env(wit_d(g1, p), wit_run()),
        ),
{
    let env = leaf_env(wit_d(g1, p), wit_run());
    lemma_we_req(g1, p, s, n_x());
    lemma_item_target(n_x());
    lemma_we_row_bytes(s);
    lemma_we_holds_tile(
        s,
        rec_base(s),
        t_row(BufferId(80)),
        CodecId(1),
        seq![s as real],
        run_names(s),
        item_target(n_x()),
        StepId(s),
        env,
    );
}

/// Record `s`'s inbox row: its tile, its bytes (request `s`'s row) and its name.
proof fn lemma_we_row_bytes(s: nat)
    requires
        s == 1 || s == 2,
    ensures
        tile_ok(run_args(s), t_row(BufferId(80)), 1, 1),
        row_decodes(
            wit_codecs(),
            CodecId(1),
            wit_mem(rec_base(s)),
            run_args(s).base[BufferId(80)],
            row_elem_bytes(),
            seq![s as real],
        ),
        names_at(run_names(s), item_target(n_x()), StepId(s)),
        inbox_stored(0, wit_codec()) == (MemAssert::Stores {
            view: tile_view(t_row(BufferId(80)), CodecId(1)),
            target: item_target(n_x()),
        }),
{
    let (c, i, k, b) = (wit_codec(), rec_base(s), inbox_slot(s, 0), BufferId(80));
    lemma_run_base(s);
    lemma_run_ints(s);
    lemma_item_target(n_x());
    lemma_witness_sample_codecs();
    assert(feed_of(0, c).node == n_x() && feed_of(0, c).inbox == tile_view(t_row(b), CodecId(1)));
    assert(names_at(run_names(s), item_target(n_x()), StepId(s)));
    assert(run_args(s).base[b] == run_addr(k));
    lemma_we_int_slot(i, k);
    assert(sr_vals(i, k) == seq![s as real]) by {
        reveal(sr_vals);
        assert(sr_vals(i, k) =~= seq![s as real]);
    }
}

/// Record `s`'s inbox words hold request `s`'s words at its entry.
pub proof fn lemma_we_inbox_words(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        split_source_ok(g1, p),
        s == 1 || s == 2,
    ensures
        holds_every(
            wit_codecs(),
            wit_mem(rec_base(s)),
            run_args(s),
            run_names(s),
            inbox_stored(1, wit_codec()),
            leaf_env(wit_d(g1, p), wit_run()),
        ),
{
    let env = leaf_env(wit_d(g1, p), wit_run());
    lemma_we_req(g1, p, s, n_words());
    lemma_item_target(n_words());
    lemma_we_words_bytes(s);
    lemma_we_holds_table(
        s,
        rec_base(s),
        BufferId(81),
        4,
        CodecId(1),
        req_val(s, n_words()),
        run_names(s),
        item_target(n_words()),
        StepId(s),
        env,
    );
}

/// Record `s`'s inbox words: its table, its bytes (request `s`'s words) and its name.
proof fn lemma_we_words_bytes(s: nat)
    requires
        s == 1 || s == 2,
    ensures
        table_ok(run_args(s), BufferId(81), 1),
        row_decodes(
            wit_codecs(),
            CodecId(1),
            wit_mem(rec_base(s)),
            run_args(s).base[BufferId(81)],
            4,
            req_val(s, n_words()),
        ),
        names_at(run_names(s), item_target(n_words()), StepId(s)),
        req_val(s, n_words()).len() == words(),
        inbox_stored(1, wit_codec()) == (MemAssert::Stores {
            view: table_view(BufferId(81), 4, req_val(s, n_words()).len(), CodecId(1)),
            target: item_target(n_words()),
        }),
{
    let (c, i, k, b) = (wit_codec(), rec_base(s), inbox_slot(s, 1), BufferId(81));
    let x = Seq::new(7, |e: int| 0real);
    lemma_run_base(s);
    lemma_run_ints(s);
    lemma_item_target(n_words());
    lemma_witness_sample_codecs();
    assert(feed_of(1, c).node == n_words() && feed_of(1, c).inbox == table_view(
        b,
        4,
        words(),
        CodecId(1),
    ));
    assert(names_at(run_names(s), item_target(n_words()), StepId(s)));
    assert(run_args(s).base[b] == run_addr(k));
    lemma_we_int_slot(i, k);
    assert(sr_vals(i, k) == x) by {
        reveal(sr_vals);
        assert(sr_vals(i, k) =~= x);
    }
    assert(req_val(s, n_words()) =~= x);
}

/// Record `s`'s inbox position holds request `s`'s position at its entry.
pub proof fn lemma_we_inbox_pos(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        split_source_ok(g1, p),
        s == 1 || s == 2,
    ensures
        holds_every(
            wit_codecs(),
            wit_mem(rec_base(s)),
            run_args(s),
            run_names(s),
            inbox_stored(2, wit_codec()),
            leaf_env(wit_d(g1, p), wit_run()),
        ),
{
    let env = leaf_env(wit_d(g1, p), wit_run());
    lemma_we_req(g1, p, s, n_pos());
    lemma_item_target(n_pos());
    lemma_we_pos_bytes(s);
    lemma_we_holds_table(
        s,
        rec_base(s),
        BufferId(82),
        8,
        CodecId(2),
        req_val(s, n_pos()),
        run_names(s),
        item_target(n_pos()),
        StepId(s),
        env,
    );
}

/// Record `s`'s inbox position: its table, its bytes (request `s`'s position) and its name.
proof fn lemma_we_pos_bytes(s: nat)
    requires
        s == 1 || s == 2,
    ensures
        table_ok(run_args(s), BufferId(82), 1),
        row_decodes(
            wit_codecs(),
            CodecId(2),
            wit_mem(rec_base(s)),
            run_args(s).base[BufferId(82)],
            8,
            req_val(s, n_pos()),
        ),
        names_at(run_names(s), item_target(n_pos()), StepId(s)),
        req_val(s, n_pos()).len() == 1,
        inbox_stored(2, wit_codec()) == (MemAssert::Stores {
            view: table_view(BufferId(82), 8, req_val(s, n_pos()).len(), CodecId(2)),
            target: item_target(n_pos()),
        }),
{
    let (c, i, k, b) = (wit_codec(), rec_base(s), inbox_slot(s, 2), BufferId(82));
    let x = seq![(s - 1) as real];
    lemma_run_base(s);
    lemma_run_ints(s);
    lemma_item_target(n_pos());
    lemma_witness_sample_codecs();
    assert(feed_of(2, c).node == n_pos() && feed_of(2, c).inbox == table_view(b, 8, 1, CodecId(2)));
    assert(names_at(run_names(s), item_target(n_pos()), StepId(s)));
    assert(run_args(s).base[b] == run_addr(k));
    lemma_we_int_slot(i, k);
    assert(sr_vals(i, k) == x) by {
        reveal(sr_vals);
        assert(sr_vals(i, k) =~= x);
    }
    assert(req_val(s, n_pos()) =~= x);
}

/// Every leaf fact of record `k` holds at its entry, for every choice of values. Opaque:
/// `lemma_witness_ingress` reveals it.
#[verifier::opaque]
pub open spec fn ingress_every(d: Deployment, k: int) -> bool {
    forall|x: int|
        0 <= x < entry_of(d, wit_run(), k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, wit_run(), k)[x],
        ) ==> holds_every(
            wit_codecs(),
            invocation_entry(wit_run().invocations[k]),
            wit_run().invocations[k].args,
            wit_run().invocations[k].names,
            entry_of(d, wit_run(), k)[x],
            leaf_env(d, wit_run()),
        )
}

/// The load record's weights hold their leaf values at its entry.
pub proof fn lemma_view_values_load_ingress(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        ingress_every(wit_d(g1, p), 0),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    reveal(ingress_every);
    lemma_we_rec(g1, p, 0);
    lemma_we_load_entry();
    lemma_we_weights(g1, p);
    assert forall|x: int|
        0 <= x < entry_of(d, r, 0).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, 0)[x],
        ) implies holds_every(
        wit_codecs(),
        invocation_entry(r.invocations[0]),
        r.invocations[0].args,
        r.invocations[0].names,
        entry_of(d, r, 0)[x],
        leaf_env(d, r),
    ) by {
        assert(x == 0 || x == 1);
    }
}

/// Serving record `s`'s inbox block holds request `s` at its entry; its slice reads are not leaf
/// facts.
pub proof fn lemma_we_ingress_serve(g1: OperatorGraph, p: WeightCuts, s: nat)
    requires
        split_source_ok(g1, p),
        s == 1 || s == 2,
    ensures
        ingress_every(wit_d(g1, p), s as int),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    reveal(ingress_every);
    lemma_we_rec_mem(s);
    lemma_we_entry_of(g1, p, s);
    assert forall|x: int|
        0 <= x < entry_of(d, r, s as int).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, s as int)[x],
        ) implies holds_every(
        wit_codecs(),
        invocation_entry(r.invocations[s as int]),
        r.invocations[s as int].args,
        r.invocations[s as int].names,
        entry_of(d, r, s as int)[x],
        leaf_env(d, r),
    ) by {
        lemma_we_ingress_fact(g1, p, s, x);
    }
}

/// Serving record `s`'s entry fact `x`, if a leaf fact, holds: the slice reads (0 to 3) are not
/// leaf facts, and the inbox block (4 to 6) holds request `s`.
proof fn lemma_we_ingress_fact(g1: OperatorGraph, p: WeightCuts, s: nat, x: int)
    requires
        split_source_ok(g1, p),
        s == 1 || s == 2,
        0 <= x < 7,
    ensures
        is_ingress_assert(wit_d(g1, p), wit_plan(1).entry[x]) ==> holds_every(
            wit_codecs(),
            wit_mem(rec_base(s)),
            run_args(s),
            run_names(s),
            wit_plan(1).entry[x],
            leaf_env(wit_d(g1, p), wit_run()),
        ),
{
    lemma_we_serve_entry();
    lemma_we_kinds(g1, p);
    if x == 4 {
        lemma_we_inbox_row(g1, p, s);
    } else if x == 5 {
        lemma_we_inbox_words(g1, p, s);
    } else if x == 6 {
        lemma_we_inbox_pos(g1, p, s);
    }
}

/// **Trusted ingress holds on the run** (`ingress_ok`): leaf lengths are the optimized graph's, and
/// each leaf fact holds at its record's entry, for the client's values and for the engine's.
pub proof fn lemma_witness_ingress(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
        shape_lens(optimized_graph(wit_d(g1, p)), run_shape()),
    ensures
        ingress_ok(wit_codecs(), wit_d(g1, p), wit_run()),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_we_leaf_lens(g1, p);
    lemma_view_values_load_ingress(g1, p);
    lemma_we_ingress_serve(g1, p, 1);
    lemma_we_ingress_serve(g1, p, 2);
    lemma_wit_run();
    let client = |id: ValueId| client_value(d, r, id);
    let engine = |id: ValueId| !client_value(d, r, id);
    reveal(ingress_every);
    reveal(holds_every);
    assert forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && is_ingress_assert(
            d,
            #[trigger] entry_of(d, r, k)[x],
        ) implies holds_for(
        wit_codecs(),
        invocation_entry(#[trigger] r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        entry_of(d, r, k)[x],
        leaf_env(d, r),
        client,
    ) && holds_for(
        wit_codecs(),
        invocation_entry(r.invocations[k]),
        r.invocations[k].args,
        r.invocations[k].names,
        entry_of(d, r, k)[x],
        leaf_env(d, r),
        engine,
    ) by {
        assert(k == 0 || k == 1 || k == 2);
    }
}

// ---------------------------------------------------------------- Where each entry fact comes from
/// The load record's weight facts arrive there (trusted ingress at record 0).
pub proof fn lemma_view_values_load_sourced(g1: OperatorGraph, p: WeightCuts, x: int)
    requires
        split_source_ok(g1, p),
        0 <= x < 2,
    ensures
        entry_sourced(wit_d(g1, p), wit_run(), 0, x),
{
    lemma_we_kinds(g1, p);
    lemma_we_rec(g1, p, 0);
    lemma_we_load_entry();
    lemma_load_target(n_w());
    lemma_load_target(n_hw());
    lemma_we_facts(g1, p);
    reveal(optimized_graph_facts);
}

/// Every point of client-input fact `a` at record `k`'s entry names a step of record `k`
/// (`arrives`' client half). Opaque: `lemma_arrives_of` reveals it.
#[verifier::opaque]
pub open spec fn names_own_steps(r: Run, k: int, a: MemAssert) -> bool {
    match a {
        MemAssert::Stores { view, target } => forall|pt: Point| #[trigger]
            point_ok(invocation_entry(r.invocations[k]), r.invocations[k].args, view, pt)
                ==> match target_id(
                invocation_entry(r.invocations[k]),
                r.invocations[k].args,
                r.invocations[k].names,
                target,
                pt,
            ) {
                Some((id, e)) => r.invocations[k].steps.contains(id.step),
                None => false,
            },
        _ => false,
    }
}

/// A client-input fact whose points name the record's own steps arrives there.
proof fn lemma_arrives_of(d: Deployment, r: Run, k: int, a: MemAssert)
    requires
        a is Stores,
        optimized_graph(d).kinds[optimized_graph(d).nodes[a->target.node].op] is ClientInput,
        names_own_steps(r, k, a),
    ensures
        arrives(d, r, k, a),
{
    reveal(names_own_steps);
}

/// Serving record `s`'s inbox fact `v`: every point names step `s`'s value.
proof fn lemma_we_inbox_own(s: nat, v: nat)
    requires
        s == 1 || s == 2,
        v < 3,
    ensures
        names_own_steps(wit_run(), s as int, inbox_stored(v, wit_codec())),
{
    reveal(names_own_steps);
    let r = wit_run();
    let c = wit_codec();
    let node = feed_of(v, c).node;
    let (m, args, names, view) = (
        wit_mem(rec_base(s)),
        run_args(s),
        run_names(s),
        feed_of(v, c).inbox,
    );
    lemma_wit_run();
    lemma_we_rec_mem(s);
    lemma_item_target(node);
    lemma_run_base(s);
    lemma_run_ints(s);
    assert(names_at(names, item_target(node), StepId(s)));
    assert(r.invocations[s as int].steps[0] == StepId(s));
    let b = BufferId((80 + v) as nat);
    assert forall|pt: Point| #[trigger] point_ok(m, args, view, pt) implies match target_id(
        m,
        args,
        names,
        item_target(node),
        pt,
    ) {
        Some((id, e)) => r.invocations[s as int].steps.contains(id.step),
        None => false,
    } by {
        if v == 0 {
            lemma_tile_point(m, args, t_row(b), sample_codecs(c).word, 1, 1, pt);
        } else if v == 1 {
            lemma_table_point(m, args, b, 4, words(), sample_codecs(c).word, 1, pt);
        } else {
            lemma_table_point(m, args, b, 8, 1, sample_codecs(c).long, 1, pt);
        }
        lemma_we_target(m, args, names, item_target(node), StepId(s), pt);
    }
}

/// Serving record `s`'s inbox fact `v` arrives there: every point names step `s`'s value.
// verus-lint: allow(spinoff-prover-cap): rlimit 518k -> 333k with the spinoff
#[verifier::spinoff_prover]
pub proof fn lemma_we_sourced_inbox(g1: OperatorGraph, p: WeightCuts, s: nat, v: nat)
    requires
        split_source_ok(g1, p),
        s == 1 || s == 2,
        v < 3,
    ensures
        entry_sourced(wit_d(g1, p), wit_run(), s as int, (4 + v) as int),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    let a = inbox_stored(v, wit_codec());
    lemma_we_rec(g1, p, s);
    lemma_we_serve_entry();
    lemma_we_kinds(g1, p);
    lemma_item_target(feed_of(v, wit_codec()).node);
    lemma_we_facts(g1, p);
    reveal(optimized_graph_facts);
    lemma_we_inbox_own(s, v);
    assert(entry_of(d, r, s as int)[(4 + v) as int] == a);
    lemma_arrives_of(d, r, s as int, a);
}

/// No record between record 0's exit and record `k`'s entry stores into fact `a0`'s footprint.
/// Opaque.
#[verifier::opaque]
pub open spec fn carry_kept(r: Run, k: int, a0: MemAssert) -> bool {
    protected(r, 0, k, footprint(invocation_exit(r.invocations[0]), r.invocations[0].args, a0))
}

/// Store fact `a1` at record `k`'s entry re-attaches the names of store fact `a0` of record 0's
/// exit. Opaque.
#[verifier::opaque]
pub open spec fn carry_sel(r: Run, k: int, a0: MemAssert, a1: MemAssert) -> bool {
    match (a0, a1) {
        (
            MemAssert::Stores { view: v0, target: t0 },
            MemAssert::Stores { view: v1, target: t1 },
        ) => selects(
            invocation_entry(r.invocations[k]),
            r.invocations[0].args,
            r.invocations[0].names,
            v0,
            t0,
            r.invocations[k].args,
            r.invocations[k].names,
            v1,
            t1,
        ),
        _ => false,
    }
}

/// Exit fact `x` of record 0 is carried to entry fact `x` of record `k` when both halves of its
/// carry hold.
proof fn lemma_carried_of(d: Deployment, r: Run, k: int, x: int, a0: MemAssert, a1: MemAssert)
    requires
        exit_of(d, r, 0)[x] == a0,
        entry_of(d, r, k)[x] == a1,
        carry_kept(r, k, a0),
        carry_sel(r, k, a0, a1),
    ensures
        carried(d, r, 0, x, k, x),
{
    reveal(carry_kept);
    reveal(carry_sel);
}

/// Record 0's slice or head slice `x` is not written before serving record `s`.
proof fn lemma_we_carry_kept(s: nat, x: nat)
    requires
        s == 1 || s == 2,
        x < 4,
    ensures
        carry_kept(wit_run(), s as int, wit_plan(0).exit[x as int]),
{
    reveal(carry_kept);
    lemma_we_rec_mem(0);
    lemma_we_protected(s, x);
}

/// The batch's view of slice or head slice `x` in serving record `s` re-attaches the upload's
/// names.
proof fn lemma_we_carry_sel(s: nat, x: nat)
    requires
        s == 1 || s == 2,
        x < 4,
    ensures
        carry_sel(wit_run(), s as int, wit_plan(0).exit[x as int], wit_plan(1).entry[x as int]),
{
    lemma_we_serve_entry();
    lemma_we_load_exit();
    if x < 2 {
        lemma_we_carry_slice(s, x);
    } else {
        lemma_we_carry_hslice(s, (x - 2) as nat);
    }
}

/// Rank `q`'s slice: the batch's view re-attaches the upload's names.
proof fn lemma_we_carry_slice(s: nat, q: nat)
    requires
        s == 1 || s == 2,
        q < 2,
    ensures
        carry_sel(wit_run(), s as int, slice_stored(q, wit_codec()), slice_read(q, wit_codec())),
{
    reveal(carry_sel);
    lemma_we_rec_mem(0);
    lemma_we_rec_mem(s);
    lemma_we_kept(s, q);
    lemma_we_tile_selects(
        wit_mem(rec_base(s)),
        t_upload(q),
        t_slice(q),
        n_slice(q),
        wit_codec(),
        run_args(0),
        run_names(0),
        run_args(s),
        run_names(s),
        1,
        1,
    );
}

/// Rank `q`'s head slice: the batch's view re-attaches the upload's names.
proof fn lemma_we_carry_hslice(s: nat, q: nat)
    requires
        s == 1 || s == 2,
        q < 2,
    ensures
        carry_sel(wit_run(), s as int, hslice_stored(q, wit_codec()), hslice_read(q, wit_codec())),
{
    reveal(carry_sel);
    lemma_we_rec_mem(0);
    lemma_we_rec_mem(s);
    lemma_we_kept(s, q);
    lemma_we_tile_selects(
        wit_mem(rec_base(s)),
        t_hupload(q),
        t_hslice(q),
        n_hslice(q),
        wit_codec(),
        run_args(0),
        run_names(0),
        run_args(s),
        run_names(s),
        1,
        1,
    );
}

/// Serving record `s`'s slice and head slice reads (entries 0 to 3) are carried from the load
/// record's exit.
pub proof fn lemma_we_sourced_slice(g1: OperatorGraph, p: WeightCuts, s: nat, x: nat)
    requires
        s == 1 || s == 2,
        x < 4,
    ensures
        entry_sourced(wit_d(g1, p), wit_run(), s as int, x as int),
{
    hide(wit_d);
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_we_rec(g1, p, 0);
    lemma_we_rec(g1, p, s);
    lemma_we_carry_kept(s, x);
    lemma_we_carry_sel(s, x);
    lemma_carried_of(
        d,
        r,
        s as int,
        x as int,
        wit_plan(0).exit[x as int],
        wit_plan(1).entry[x as int],
    );
    lemma_we_load_exit();
    coral_theorems::execution::run::emissions_explained::points::lemma_whole_carry(
        d,
        r,
        0,
        x as int,
        s as int,
        x as int,
    );
}

/// A one-element tile of a frame buffer at its own slot touches only that buffer's bytes.
pub proof fn lemma_we_tile_inside(rec: nat, t: Tile, k: nat)
    requires
        tile_ok(run_args(rec), t, 1, 1),
        t.buffer == BufferId(k),
        run_buffer(t.buffer),
        rec_slot(rec, k) == k,
        is_witness_buffer(k),
        run_size(k) == 2 && t.width == elem_bytes(),
    ensures
        view_inside(run_args(rec), tile_view(t, wit_codec()), buf_bytes(k)),
{
    let (args, v) = (run_args(rec), tile_view(t, wit_codec()));
    lemma_run_base(rec);
    lemma_tile_view(t, wit_codec());
    assert(args.base[t.buffer] == run_addr(k));
    assert forall|m: Mem, pt: Point, x: Addr|
        #![trigger point_ok(m, args, v, pt), buf_bytes(k).contains(x)]
        point_ok(m, args, v, pt) && (cells_bytes(m, args, pt, v.cells).contains(x) || cells_bytes(
            m,
            args,
            pt,
            v.write_units,
        ).contains(x)) implies buf_bytes(k).contains(x) by {
        lemma_tile_point(m, args, t, wit_codec(), 1, 1, pt);
        lemma_tile_cell(m, args, t, 1, 1, pt);
        assert(pt[0] * args.ints[t.stride] == 0);
        assert(pt[2] == 0);
    }
    assert(index_free(v));
    assert forall|m: Mem| #[trigger] view_defined(m, args, v) by {
        lemma_tile_defined(m, args, t, wit_codec(), 1, 1);
    }
    lemma_view_inside(args, v, buf_bytes(k));
}

/// Two different buffers of the run share no byte.
pub proof fn lemma_we_bufs_apart(x: Addr, b: nat, k: nat)
    requires
        in_buf(x, b),
        in_buf(x, k),
    ensures
        b == k,
{
    assert(run_size(b) <= 32 && run_size(k) <= 32);
}

/// No event of serving record 1 stores into a slice or head slice.
pub proof fn lemma_we_rec1_apart(j: nat, k: nat, a: Addr)
    requires
        8 <= j < 36,
        k == 24 || k == 25 || k == 30 || k == 31,
        buf_bytes(k).contains(a),
    ensures
        !wit_stores(j).contains(a),
{
    if wit_stores(j).contains(a) {
        let b = choose|b: nat| writes_at(j, b) && #[trigger] in_buf(a, b);
        lemma_we_bufs_apart(a, b, k);
        assert(op_record(j) == 1);
    }
}

/// The load's exit fact `x` (a slice or head slice) lies in its buffer's bytes.
pub proof fn lemma_we_exit_in(x: nat)
    requires
        x < 4,
    ensures
        footprint(wit_mem(8), run_args(0), wit_plan(0).exit[x as int]).subset_of(
            buf_bytes(
                if x < 2 {
                    t_upload(x % 2).buffer.0
                } else {
                    t_hupload(x % 2).buffer.0
                },
            ),
        ),
{
    let c = wit_codec();
    let q = x % 2;
    let t = if x < 2 {
        t_upload(q)
    } else {
        t_hupload(q)
    };
    let n = if x < 2 {
        n_slice(q)
    } else {
        n_hslice(q)
    };
    lemma_we_load_exit();
    lemma_body_tiles_load(q);
    lemma_load_target(n);
    assert(wit_plan(0).exit[x as int] == MemAssert::Stores {
        view: tile_view(t, c),
        target: load_target(n),
    });
    lemma_we_tile_inside(0, t, t.buffer.0);
    lemma_inside_footprint(
        wit_mem(8),
        run_args(0),
        tile_view(t, c),
        load_target(n),
        buf_bytes(t.buffer.0),
    );
}

/// Nothing between the load record and serving record `s` writes the load's exit fact `x`'s bytes:
/// record 1 writes no slice.
pub proof fn lemma_we_protected(s: nat, x: nat)
    requires
        s == 1 || s == 2,
        x < 4,
    ensures
        protected(
            wit_run(),
            0,
            s as int,
            footprint(wit_mem(8), run_args(0), wit_plan(0).exit[x as int]),
        ),
{
    let r = wit_run();
    let k = if x < 2 {
        t_upload(x % 2).buffer.0
    } else {
        t_hupload(x % 2).buffer.0
    };
    let fp = footprint(wit_mem(8), run_args(0), wit_plan(0).exit[x as int]);
    lemma_we_exit_in(x);
    assert(k == 24 || k == 25 || k == 30 || k == 31);
    lemma_wit_run();
    assert forall|k2: int, u: int, e: int|
        #![trigger r.invocations[k2].units[u].events[e]]
        0 < k2 < s && 0 <= u < r.invocations[k2].units.len() && 0 <= e
            < r.invocations[k2].units[u].events.len() implies r.invocations[k2].units[u].events[e].stores.disjoint(
    fp) by {
        assert(k2 == 1);
        assert(r.invocations[1] == wit_invocation(1));
        lemma_witness_unit(1, u as nat);
        lemma_witness_record(1, u as nat, e as nat);
        let j = op_index(1, u as nat, e as nat);
        lemma_op_index(1, u as nat, e as nat);
        assert forall|a: Addr| #[trigger] wit_stores(j).contains(a) implies !fp.contains(a) by {
            if fp.contains(a) {
                lemma_we_rec1_apart(j, k, a);
            }
        }
    }
}

/// The serving record keeps rank `q`'s slice and head slice where the load record stored them,
/// under the same load step.
pub proof fn lemma_we_kept(s: nat, q: nat)
    requires
        s == 1 || s == 2,
        q < 2,
    ensures
        tile_kept(
            t_upload(q),
            t_slice(q),
            run_args(0),
            run_names(0),
            run_args(s),
            run_names(s),
            1,
            1,
        ),
        tile_kept(
            t_hupload(q),
            t_hslice(q),
            run_args(0),
            run_names(0),
            run_args(s),
            run_names(s),
            1,
            1,
        ),
{
    lemma_body_tiles_load(q);
    lemma_body_tiles_part(s, q);
    lemma_head_tiles(s, q);
    lemma_run_ints(s);
    lemma_run_base(0);
    lemma_run_base(s);
}

/// **Every entry fact of the run has a source** (`entry_sourced`).
pub proof fn lemma_witness_entry_sourced(g1: OperatorGraph, p: WeightCuts)
    requires
        split_source_ok(g1, p),
    ensures
        forall|k: int, x: int|
            0 <= k < wit_run().invocations.len() && 0 <= x < entry_of(
                wit_d(g1, p),
                wit_run(),
                k,
            ).len() ==> #[trigger] entry_sourced(wit_d(g1, p), wit_run(), k, x),
{
    let (d, r) = (wit_d(g1, p), wit_run());
    lemma_we_rec(g1, p, 0);
    lemma_we_rec(g1, p, 1);
    lemma_we_rec(g1, p, 2);
    lemma_we_entries();
    assert forall|k: int, x: int|
        0 <= k < r.invocations.len() && 0 <= x < entry_of(
            d,
            r,
            k,
        ).len() implies #[trigger] entry_sourced(d, r, k, x) by {
        if k == 0 {
            lemma_view_values_load_sourced(g1, p, x);
        } else if x < 4 {
            lemma_we_sourced_slice(g1, p, k as nat, x as nat);
        } else {
            lemma_we_sourced_inbox(g1, p, k as nat, (x - 4) as nat);
        }
    }
}

// ---------------------------------------------------------------- Any uploaded tile, carried
/// An upload tile `t0` (one row) and the batch's read tile `t1` of one buffer: same base, same
/// cells, same length, the batch reads at stride zero, both steps name one load step.
pub open spec fn tile_kept(
    t0: Tile,
    t1: Tile,
    args0: Args,
    names0: Names,
    args1: Args,
    names1: Names,
    b: nat,
    s: nat,
) -> bool {
    &&& t0.items is None
    &&& t1.buffer == t0.buffer && t1.width == t0.width
    &&& tile_ok(args0, t0, 1, s)
    &&& tile_ok(args1, t1, b, s)
    &&& args1.ints[t1.stride] == 0
    &&& args1.base[t1.buffer] == args0.base[t0.buffer]
    &&& names0.contains_key(load_key()) && names1.contains_key(load_key())
    &&& names1[load_key()] == names0[load_key()]
}

/// The point of one item: it is a point of the other tile, and its cell has the same address.
proof fn lemma_we_tile_cell(
    m: Mem,
    t: (Tile, Tile),
    n: GraphNodeId,
    codec: CodecId,
    on0: (Args, Names),
    on1: (Args, Names),
    at: (nat, nat, Point),
)
    requires
        tile_kept(t.0, t.1, on0.0, on0.1, on1.0, on1.1, at.0, at.1),
        point_ok(m, on1.0, tile_view(t.1, codec), at.2),
    ensures
        point_ok(m, on0.0, tile_view(t.0, codec), row_pt(0, at.2[2])),
        cell_addr(m, on1.0, at.2, tile_cell(t.1)) == cell_addr(
            m,
            on0.0,
            row_pt(0, at.2[2]),
            tile_cell(t.0),
        ),
{
    let ((t0, t1), (args0, names0), (args1, names1), (b, s, pt)) = (t, on0, on1, at);
    let p0 = row_pt(0, pt[2]);
    lemma_tile_point(m, args1, t1, codec, b, s, pt);
    lemma_tile_point(m, args0, t0, codec, 1, s, p0);
    lemma_tile_cell(m, args1, t1, b, s, pt);
    lemma_tile_cell(m, args0, t0, 1, s, p0);
    vstd::arithmetic::mul::lemma_mul_basics(pt[0]);
    assert(pt[0] * args1.ints[t1.stride] == 0);
}

/// Its lane is the same.
proof fn lemma_we_tile_lane(
    m: Mem,
    t: (Tile, Tile),
    n: GraphNodeId,
    codec: CodecId,
    on0: (Args, Names),
    on1: (Args, Names),
    at: (nat, nat, Point),
)
    requires
        tile_kept(t.0, t.1, on0.0, on0.1, on1.0, on1.1, at.0, at.1),
        point_ok(m, on1.0, tile_view(t.1, codec), at.2),
    ensures
        eval_linear(on1.0, at.2, tile_view(t.1, codec).lane) == eval_linear(
            on0.0,
            row_pt(0, at.2[2]),
            tile_view(t.0, codec).lane,
        ),
{
    let ((t0, t1), (args0, names0), (args1, names1), (b, s, pt)) = (t, on0, on1, at);
    let p0 = row_pt(0, pt[2]);
    lemma_tile_view(t1, codec);
    lemma_tile_view(t0, codec);
    lemma_lin_const(args1, pt, 0);
    lemma_lin_const(args0, p0, 0);
}

/// Its value and element are the same, and there is one.
proof fn lemma_we_tile_id(
    m: Mem,
    t: (Tile, Tile),
    n: GraphNodeId,
    codec: CodecId,
    on0: (Args, Names),
    on1: (Args, Names),
    at: (nat, nat, Point),
)
    requires
        tile_kept(t.0, t.1, on0.0, on0.1, on1.0, on1.1, at.0, at.1),
        point_ok(m, on1.0, tile_view(t.1, codec), at.2),
    ensures
        target_id(m, on1.0, on1.1, load_target(n), at.2) == target_id(
            m,
            on0.0,
            on0.1,
            load_target(n),
            row_pt(0, at.2[2]),
        ),
        target_id(m, on0.0, on0.1, load_target(n), row_pt(0, at.2[2])) is Some,
{
    let ((t0, t1), (args0, names0), (args1, names1), (b, s, pt)) = (t, on0, on1, at);
    let p0 = row_pt(0, pt[2]);
    lemma_tile_point(m, args1, t1, codec, b, s, pt);
    lemma_tile_point(m, args0, t0, codec, 1, s, p0);
    lemma_load_key(m, args1, pt, n);
    lemma_load_key(m, args0, p0, n);
    lemma_load_target(n);
    lemma_we_elem(m, args1, pt);
    lemma_we_elem(m, args0, p0);
}

/// One point: same bytes, same lane, same value and element.
proof fn lemma_we_tile_point(
    m: Mem,
    t0: Tile,
    t1: Tile,
    n: GraphNodeId,
    codec: CodecId,
    args0: Args,
    names0: Names,
    args1: Args,
    names1: Names,
    b: nat,
    s: nat,
    pt: Point,
)
    requires
        tile_kept(t0, t1, args0, names0, args1, names1, b, s),
        point_ok(m, args1, tile_view(t1, codec), pt),
    ensures
        point_ok(m, args0, tile_view(t0, codec), row_pt(0, pt[2])),
        cell_addr(m, args1, pt, tile_cell(t1)) == cell_addr(
            m,
            args0,
            row_pt(0, pt[2]),
            tile_cell(t0),
        ),
        eval_linear(args1, pt, tile_view(t1, codec).lane) == eval_linear(
            args0,
            row_pt(0, pt[2]),
            tile_view(t0, codec).lane,
        ),
        target_id(m, args1, names1, load_target(n), pt) == target_id(
            m,
            args0,
            names0,
            load_target(n),
            row_pt(0, pt[2]),
        ),
        target_id(m, args0, names0, load_target(n), row_pt(0, pt[2])) is Some,
{
    lemma_we_tile_cell(m, (t0, t1), n, codec, (args0, names0), (args1, names1), (b, s, pt));
    lemma_we_tile_lane(m, (t0, t1), n, codec, (args0, names0), (args1, names1), (b, s, pt));
    lemma_we_tile_id(m, (t0, t1), n, codec, (args0, names0), (args1, names1), (b, s, pt));
}

/// **The batch's view of an uploaded tile re-attaches the upload's** (`selects`).
// verus-lint: allow(spinoff-prover-cap): rlimit 2989k -> 196k with the spinoff
#[verifier::spinoff_prover]
pub proof fn lemma_we_tile_selects(
    m: Mem,
    t0: Tile,
    t1: Tile,
    n: GraphNodeId,
    codec: CodecId,
    args0: Args,
    names0: Names,
    args1: Args,
    names1: Names,
    b: nat,
    s: nat,
)
    requires
        tile_kept(t0, t1, args0, names0, args1, names1, b, s),
    ensures
        selects(
            m,
            args0,
            names0,
            tile_view(t0, codec),
            load_target(n),
            args1,
            names1,
            tile_view(t1, codec),
            load_target(n),
        ),
{
    hide(in_box);
    hide(cell_addr);
    hide(eval_linear);
    hide(target_id);
    hide(tile_kept);
    let (v0, v1, t) = (tile_view(t0, codec), tile_view(t1, codec), load_target(n));
    lemma_tile_view(t0, codec);
    lemma_tile_view(t1, codec);
    assert(t1.width == t0.width) by {
        reveal(tile_kept);
    }
    assert forall|pt1: Point| #[trigger]
        in_box(args1, pt1, v1.rank, v1.bounds) implies guards_defined(m, args1, pt1, v1.guards) && (
    guards_hold(m, args1, pt1, v1.guards) ==> exists|pt0: Point| #[trigger]
        point_ok(m, args0, v0, pt0) && (forall|c: int|
            0 <= c < v0.cells.len() ==> #[trigger] cell_addr(m, args1, pt1, v1.cells[c])
                == cell_addr(m, args0, pt0, v0.cells[c])) && eval_linear(args1, pt1, v1.lane)
            == eval_linear(args0, pt0, v0.lane) && target_id(m, args1, names1, t, pt1) == target_id(
            m,
            args0,
            names0,
            t,
            pt0,
        ) && target_id(m, args0, names0, t, pt0) is Some) by {
        assert(point_ok(m, args1, v1, pt1));
        lemma_we_tile_point(m, t0, t1, n, codec, args0, names0, args1, names1, b, s, pt1);
        assert(point_ok(m, args0, v0, row_pt(0, pt1[2])));
    }
}

} // verus!
