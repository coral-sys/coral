//! One row of a packed view, from its bytes: a tile (reals) and an integer table read and store the
//! tensor their bytes decode to; an `i64` table whose word is not negative satisfies the position's
//! integer fact.
use crate::ingress_copy::*;
use crate::one_item::*;
use crate::sampler::*;
use crate::table::*;
use crate::terms::*;
use crate::tile::*;
use crate::unit::*;
use crate::units::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::View; // explicit: vstd's prelude also exports a `View` trait
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// A tile of one item, from its bytes, whatever the width of its cells.
pub proof fn lemma_tile_holds(cx: CodecEnv, m: Mem, args: Args, t: Tile, codec: CodecId, x: Tensor)
    requires
        tile_ok(args, t, 1, x.len()),
        row_decodes(cx, codec, m, args.base[t.buffer], t.width, x),
    ensures
        row_stores(cx, m, args, tile_view(t, codec), x),
        row_reads(cx, m, args, tile_view(t, codec), x),
{
    let (v, a) = (tile_view(t, codec), args.base[t.buffer]);
    lemma_tile_view(t, codec);
    assert(row_stores(cx, m, args, v, x)) by {
        reveal(row_stores);
        reveal(row_decodes);
        assert forall|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && pt.len() >= 1 && pt[0] == 0 implies pt.len() >= 3 && pt[1]
            == 0 && 0 <= pt[2] < x.len() && view_scalar(cx, m, args, v, pt) == Some(
            Scalar::Finite(x[pt[2]]),
        ) by {
            lemma_tile_point(m, args, t, codec, 1, x.len(), pt);
            lemma_tile_cell(m, args, t, 1, x.len(), pt);
            assert(0 * args.ints[t.stride] == 0);
            assert(cell_decodes(
                cx,
                codec,
                m,
                addr_plus(a, t.width * pt[2]),
                t.width,
                Scalar::Finite(x[pt[2]]),
            ));
            lemma_cell_decodes(
                cx,
                m,
                args,
                v,
                pt,
                addr_plus(a, t.width * pt[2]),
                Scalar::Finite(x[pt[2]]),
            );
        }
    }
    lemma_tile_row(m, args, t, codec, 1, x.len(), 0);
    assert(bounds_in_order(v));
    lemma_row_reads(cx, m, args, v, x);
}

/// An integer table of one row, from its bytes.
pub proof fn lemma_table_holds(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    b: BufferId,
    width: nat,
    codec: CodecId,
    x: Tensor,
)
    requires
        table_ok(args, b, 1),
        row_decodes(cx, codec, m, args.base[b], width, x),
    ensures
        row_stores(cx, m, args, table_view(b, width, x.len(), codec), x),
        row_reads(cx, m, args, table_view(b, width, x.len(), codec), x),
{
    let (v, a, n) = (table_view(b, width, x.len(), codec), args.base[b], x.len());
    lemma_table_view(b, width, n, codec);
    assert(row_stores(cx, m, args, v, x)) by {
        reveal(row_stores);
        reveal(row_decodes);
        assert forall|pt: Point| #[trigger]
            point_ok(m, args, v, pt) && pt.len() >= 1 && pt[0] == 0 implies pt.len() >= 3 && pt[1]
            == 0 && 0 <= pt[2] < x.len() && view_scalar(cx, m, args, v, pt) == Some(
            Scalar::Finite(x[pt[2]]),
        ) by {
            lemma_table_point(m, args, b, width, n, codec, 1, pt);
            lemma_table_cell(m, args, b, width, n, pt);
            assert((width * n) * 0 == 0);
            assert(cell_decodes(
                cx,
                codec,
                m,
                addr_plus(a, width * pt[2]),
                width,
                Scalar::Finite(x[pt[2]]),
            ));
            lemma_cell_decodes(
                cx,
                m,
                args,
                v,
                pt,
                addr_plus(a, width * pt[2]),
                Scalar::Finite(x[pt[2]]),
            );
        }
    }
    lemma_table_row(m, args, b, width, n, codec, 1, 0);
    assert(bounds_in_order(v));
    lemma_row_reads(cx, m, args, v, x);
}

/// The word of row `i` of an `i64` table.
pub proof fn lemma_long_word(m: Mem, args: Args, b: BufferId, i: int)
    requires
        args.base.contains_key(b),
    ensures
        long_fact(b) is AllHold,
        eval_affine(m, args, seq![i], long_fact(b)->conclusion) == (match read_bytes(
            m,
            addr_plus(args.base[b], 8 * i),
            8,
        ) {
            Some(bs) => Some(decode_word(WordKind::I64, bs)),
            None => None,
        }),
{
    let w = Word { buffer: b, index: lin(0, seq![(1int, dim(0))]), kind: WordKind::I64 };
    let c = aff(lin(0, seq![]), seq![(1int, w)]);
    let pt: Point = seq![i];
    lemma_lin_var(args, pt, dim(0), i);
    lemma_lin_const(args, pt, 0);
    assert(word_addr(args, pt, w) == Some(addr_plus(args.base[b], 8 * i)));
    reveal_with_fuel(sum_words, 2);
    assert(c.words[0] == (1int, w));
    assert(sum_words(m, args, pt, c.words, 0) == Some(0int));
    if let Some(bs) = read_bytes(m, addr_plus(args.base[b], 8 * i), 8) {
        let x = decode_word(WordKind::I64, bs);
        assert(word_value(m, args, pt, w) == Some(x));
        assert(sum_words(m, args, pt, c.words, 1) == Some(0 + 1 * x));
    } else {
        assert(word_value(m, args, pt, w) is None);
        assert(sum_words(m, args, pt, c.words, 1) is None);
    }
}

/// A one-row `i64` table whose word is not negative satisfies `long_fact`.
pub proof fn lemma_long_fact_holds(m: Mem, args: Args, b: BufferId, bs: Seq<u8>)
    requires
        table_ok(args, b, 1),
        read_bytes(m, args.base[b], 8) == Some(bs),
        decode_word(WordKind::I64, bs) >= 0,
    ensures
        ints_hold(seq![long_fact(b)], m, args),
{
    let f = long_fact(b);
    assert forall|pt: Point| #[trigger] in_box(args, pt, 1, seq![param(p_b())]) implies eval_affine(
        m,
        args,
        pt,
        f->conclusion,
    ) == Some(decode_word(WordKind::I64, bs)) by {
        lemma_lin_var(args, pt, Var::Param(p_b()), 1);
        assert(eval_linear(args, pt, seq![param(p_b())][0]) == Some(1int));
        assert(pt =~= seq![0int]);
        assert(addr_plus(args.base[b], 8 * 0int) == args.base[b]);
        lemma_long_word(m, args, b, 0);
    }
    assert(seq![f][0] == f);
}

} // verus!
