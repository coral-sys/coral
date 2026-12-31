//! **A point goes over to its image**: the substitution keeps each cell, scalar and address of a
//! piece.
use super::*;

verus! {

/// A word-free term evaluates as its linear part, in any memory.
proof fn lemma_free_eval(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m, args, pt, a) == eval_linear(args, pt, a.linear),
{
    reveal_with_fuel(sum_words, 1);
}

/// Cells with the same address and width at two points read the same bytes.
proof fn lemma_cells_same(m: Mem, args: Args, pt: Point, q: Point, va: View, vb: View)
    requires
        view_free(va),
        view_free(vb),
        va.cells.len() == vb.cells.len(),
        forall|k: int|
            0 <= k < va.cells.len() ==> (#[trigger] va.cells[k]).dtype == vb.cells[k].dtype,
        forall|k: int|
            0 <= k < va.cells.len() ==> free_addr(args, pt, #[trigger] va.cells[k]) == free_addr(
                args,
                q,
                vb.cells[k],
            ),
    ensures
        forall|k: int|
            0 <= k < va.cells.len() ==> #[trigger] cell_value(m, args, pt, va.cells[k])
                == cell_value(m, args, q, vb.cells[k]),
{  /* reveals */
    reveal(free_addr);
    reveal(view_free);
    assert forall|k: int| 0 <= k < va.cells.len() implies #[trigger] cell_value(
        m,
        args,
        pt,
        va.cells[k],
    ) == cell_value(m, args, q, vb.cells[k]) by {
        lemma_free_eval(m, args, pt, va.cells[k].offset);
        lemma_free_eval(m, args, q, vb.cells[k].offset);
        assert(cell_addr(m, args, pt, va.cells[k]) == free_addr(args, pt, va.cells[k]));
        assert(cell_addr(m, args, q, vb.cells[k]) == free_addr(args, q, vb.cells[k]));
    }
}

/// The slice point and its image decode the same scalar.
proof fn lemma_scalar_same(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    pt: Point,
    q: Point,
    va: View,
    vb: View,
)
    requires
        view_free(va),
        view_free(vb),
        va.codec == vb.codec,
        va.cells.len() == vb.cells.len(),
        forall|k: int|
            0 <= k < va.cells.len() ==> (#[trigger] va.cells[k]).dtype == vb.cells[k].dtype,
        forall|k: int|
            0 <= k < va.cells.len() ==> free_addr(args, pt, #[trigger] va.cells[k]) == free_addr(
                args,
                q,
                vb.cells[k],
            ),
        eval_linear(args, pt, va.lane) == eval_linear(args, q, vb.lane),
    ensures
        view_scalar(cx, m, args, va, pt) == view_scalar(cx, m, args, vb, q),
{
    lemma_cells_same(m, args, pt, q, va, vb);
    let sa = Seq::new(va.cells.len(), |k: int| cell_value(m, args, pt, va.cells[k]).unwrap());
    let sb = Seq::new(vb.cells.len(), |k: int| cell_value(m, args, q, vb.cells[k]).unwrap());
    assert(sa =~= sb);
    if forall|k: int|
        0 <= k < va.cells.len() ==> (#[trigger] cell_value(m, args, pt, va.cells[k])) is Some {
        assert forall|k: int| 0 <= k < vb.cells.len() implies (#[trigger] cell_value(
            m,
            args,
            q,
            vb.cells[k],
        )) is Some by {
            assert(cell_value(m, args, pt, va.cells[k]) == cell_value(m, args, q, vb.cells[k]));
        }
    }
    if forall|k: int|
        0 <= k < vb.cells.len() ==> (#[trigger] cell_value(m, args, q, vb.cells[k])) is Some {
        assert forall|k: int| 0 <= k < va.cells.len() implies (#[trigger] cell_value(
            m,
            args,
            pt,
            va.cells[k],
        )) is Some by {
            assert(cell_value(m, args, pt, va.cells[k]) == cell_value(m, args, q, vb.cells[k]));
        }
    }
}

/// One slice point holds, from the source's `Stores` at its image.
pub(super) proof fn lemma_point_holds(
    ctx: (CodecEnv, Mem, Names, Env),
    args: Args,
    sa: (View, TargetName),
    sb: (View, TargetName),
    sig: Seq<Linear>,
    pt: Point,
)
    requires
        reindex_ok(
            args,
            MemAssert::Stores { view: sa.0, target: sa.1 },
            MemAssert::Stores { view: sb.0, target: sb.1 },
            sig,
        ),
        holds(ctx.0, ctx.1, args, ctx.2, MemAssert::Stores { view: sb.0, target: sb.1 }, ctx.3),
        in_box(args, pt, sa.0.rank, sa.0.bounds),
    ensures
        guards_defined(ctx.1, args, pt, sa.0.guards),
        guards_hold(ctx.1, args, pt, sa.0.guards) ==> stores_at(
            ctx.0,
            ctx.1,
            args,
            ctx.2,
            sa.0,
            sa.1,
            ctx.3,
            pt,
        ),
{  /* reveals */
    reveal(free_addr);
    reveal(lin_def);
    reveal(linear_parts_hold);
    reveal(point_moves);
    reveal(reindex_ok);
    reveal(sig_def);
    reveal(sub_at);
    reveal(target_loads_no_word);
    reveal(view_free);
    let cx = ctx.0;
    let m = ctx.1;
    let names = ctx.2;
    let env = ctx.3;
    let va = sa.0;
    let ta = sa.1;
    let vb = sb.0;
    let tb = sb.1;
    assert(point_moves(args, pt, va, ta, vb, tb, sig));
    assert forall|k: int| 0 <= k < va.guards.len() implies (#[trigger] eval_affine(
        m,
        args,
        pt,
        va.guards[k],
    )) is Some by {
        lemma_free_eval(m, args, pt, va.guards[k]);
        assert(eval_linear(args, pt, va.guards[k].linear) is Some);
    }
    if guards_hold(m, args, pt, va.guards) {
        assert forall|k: int| 0 <= k < va.guards.len() implies match #[trigger] eval_linear(
            args,
            pt,
            va.guards[k].linear,
        ) {
            Some(g) => g >= 0,
            None => false,
        } by {
            lemma_free_eval(m, args, pt, va.guards[k]);
            assert(match eval_affine(m, args, pt, va.guards[k]) {
                Some(g) => g >= 0,
                None => false,
            });
        }
        let q = sub_at(args, pt, sig);
        assert(in_box(args, q, vb.rank, vb.bounds));
        assert(guards_hold(m, args, q, vb.guards)) by {
            assert forall|k: int| 0 <= k < vb.guards.len() implies match #[trigger] eval_affine(
                m,
                args,
                q,
                vb.guards[k],
            ) {
                Some(g) => g >= 0,
                None => false,
            } by {
                lemma_free_eval(m, args, q, vb.guards[k]);
                assert(match eval_linear(args, q, vb.guards[k].linear) {
                    Some(g) => g >= 0,
                    None => false,
                });
            }
        }
        assert(stores_at(cx, m, args, names, vb, tb, env, q));
        lemma_scalar_same(cx, m, args, pt, q, va, vb);
        lemma_free_eval(m, args, pt, ta.group);
        lemma_free_eval(m, args, pt, ta.index);
        lemma_free_eval(m, args, pt, ta.element);
        lemma_free_eval(m, args, q, tb.group);
        lemma_free_eval(m, args, q, tb.index);
        lemma_free_eval(m, args, q, tb.element);
        assert(target_id(m, args, names, ta, pt) == target_id(m, args, names, tb, q));
    }
}

/// A term that reads no dimension has the same total value at every point.
proof fn lemma_lv_params(args: Args, pt: Point, l: Linear, np: nat)
    requires
        vars_in(l, 0, np),
    ensures
        lv(args, pt, l) == lv(args, Seq::empty(), l),
{
    assert forall|n: nat| n <= l.terms.len() implies term_sum(args, pt, l.terms, n) == term_sum(
        args,
        Seq::empty(),
        l.terms,
        n,
    ) by {
        lemma_tsum_params(args, pt, l, np, n);
    }
}

proof fn lemma_tsum_params(args: Args, pt: Point, l: Linear, np: nat, n: nat)
    requires
        vars_in(l, 0, np),
        n <= l.terms.len(),
    ensures
        term_sum(args, pt, l.terms, n) == term_sum(args, Seq::empty(), l.terms, n),
    decreases n,
{  /* reveals */
    reveal(vars_in);
    if n > 0 {
        lemma_tsum_params(args, pt, l, np, (n - 1) as nat);
        let v = l.terms[n - 1].1;
        assert(vars_in(l, 0, np));
        match v {
            Var::Param(p) => {},
            _ => {},
        }
    }
}

/// The tile offset of a frame whose first `n` tiles read only parameters is their total size.
proof fn lemma_tile_offset(args: Args, tiles: Seq<Linear>, n: nat, np: nat)
    requires
        n <= tiles.len(),
        params_known(args, np),
        forall|t: int| 0 <= t < n ==> vars_in(#[trigger] tiles[t], 0, np),
        tile_offset(args, tiles, n) is Some,
    ensures
        tile_offset(args, tiles, n) == Some(start_at(args, Seq::empty(), tiles, n)),
    decreases n,
{
    if n > 0 {
        assert(tile_offset(args, tiles, (n - 1) as nat) is Some);
        lemma_tile_offset(args, tiles, (n - 1) as nat, np);
        lemma_vars_eval(args, Seq::empty(), tiles[n - 1], 0, np);
    }
}

proof fn lemma_start_pt(args: Args, pt: Point, tiles: Seq<Linear>, n: nat, np: nat)
    requires
        n <= tiles.len(),
        forall|t: int| 0 <= t < n ==> vars_in(#[trigger] tiles[t], 0, np),
    ensures
        start_at(args, pt, tiles, n) == start_at(args, Seq::empty(), tiles, n),
    decreases n,
{
    if n > 0 {
        lemma_start_pt(args, pt, tiles, (n - 1) as nat, np);
        lemma_lv_params(args, pt, tiles[n - 1], np);
    }
}

/// Buffer `b`'s span starts at `buf_start`.
proof fn lemma_span_start(args: Args, pt: Point, f: ArgFrame, b: BufferId, np: nat)
    requires
        args_frame(args, f),
        params_known(args, np),
        f.buffers.contains_key(b),
        forall|t: int|
            0 <= t < f.buffers[b].first ==> vars_in(
                #[trigger] f.allocs[f.buffers[b].alloc].tiles[t],
                0,
                np,
            ),
    ensures
        buffer_span(args, f, f.buffers[b]) is Some,
        buffer_span(args, f, f.buffers[b]).unwrap().0 == buf_start(args, pt, f, b),
        args.base.contains_key(b),
        args.base[b].device == f.allocs[f.buffers[b].alloc].device,
{  /* reveals */
    reveal(args_frame);
    reveal(buf_start);
    reveal(params_known);
    reveal(vars_in);
    let bf = f.buffers[b];
    let tiles = f.allocs[bf.alloc].tiles;
    assert(buffer_span(args, f, bf) is Some);
    assert(tile_offset(args, tiles, bf.first) is Some);
    lemma_tile_offset(args, tiles, bf.first, np);
    lemma_start_pt(args, pt, tiles, bf.first, np);
}

/// The two cells' addresses agree at the slice point and its image.
pub(super) proof fn lemma_addr_moves(
    args: Args,
    pt: Point,
    f: ArgFrame,
    a: Cell,
    b: Cell,
    sig: Seq<Linear>,
    ns: (nat, nat, nat),
)
    requires
        args_frame(args, f),
        params_known(args, ns.2),
        sig_total(args, pt, sig),
        vars_in(a.offset.linear, ns.0, ns.2),
        ns.0 <= pt.len(),
        vars_in(b.offset.linear, ns.1, ns.2),
        ns.1 == sig.len(),
        addr_eq(f, a, b, sig, ns.2),
    ensures
        free_addr(args, pt, a) == free_addr(args, sub_at(args, pt, sig), b),
{  /* reveals */
    reveal(addr_eq);
    reveal(free_addr);
    reveal(params_known);
    reveal(sig_total);
    reveal(sub_at);
    reveal(vars_in);
    let na = ns.0;
    let nb = ns.1;
    let np = ns.2;
    let q = sub_at(args, pt, sig);
    lemma_vars_eval(args, pt, a.offset.linear, na, np);
    lemma_vars_eval(args, q, b.offset.linear, nb, np);
    lemma_span_start(args, pt, f, a.buffer, np);
    lemma_span_start(args, pt, f, b.buffer, np);
    reveal(args_frame);
    assert(f.buffers.contains_key(a.buffer) && f.buffers.contains_key(b.buffer));
    assert(args.base[a.buffer].offset - buffer_span(args, f, f.buffers[a.buffer]).unwrap().0
        == args.base[b.buffer].offset - buffer_span(args, f, f.buffers[b.buffer]).unwrap().0);
}

} // verus!
