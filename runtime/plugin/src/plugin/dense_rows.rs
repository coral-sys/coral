//! What the bytes of a dense host view mean, row by row: the integer tensor read back from the
//! bytes of a view of whole rows (`dense_rows`) has, as row `i`'s meaning, exactly the view's
//! elements of item `i`. The readout of a sampled token reads it.
#[cfg(verus_keep_ghost)]
use super::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::{TensorCodec, TensorDataV, numel};
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_plan_verifier::output_fact::dense_rows;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::plugin::library::decodes_word;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::finite_val;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    addr_plus, agree_on, cell_addr, cell_value, decode_word, eval_affine, eval_linear, in_box,
    read_bytes, view_scalar, word_width, Addr, Args, BufferId, Mem, Point, View,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{
    lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_associative,
    lemma_mul_is_distributive_add_other_way, lemma_mul_nonnegative,
};
use vstd::prelude::*;

verus! {

/// Element `e` of item `i`, member 0: the point a dense view reads it at.
// verus-lint: allow(no-new-open-spec): a point, spelled out
pub open spec fn row_pt(i: int, e: int) -> Point {
    seq![i, 0, e]
}

/// Memory `m` holds `bytes` at buffer `b` from byte `at` on.
// verus-lint: allow(bytes): a tensor's bytes, as the core memory model's Mem.bytes holds them
pub closed spec fn holds_bytes(m: Mem, args: Args, b: BufferId, at: nat, bytes: Seq<u8>) -> bool {
    &&& args.base.contains_key(b)
    &&& forall|x: int|
        #![trigger bytes[x]]
        0 <= x < bytes.len() ==> m.bytes.contains_key(addr_plus(args.base[b], at + x))
            && m.bytes[addr_plus(args.base[b], at + x)] == bytes[x]
}

/// **A slot's bytes, carried to a later memory, are held at the buffer it backs**: if memory `m`
/// holds `bytes` at range `rg`, buffer `b` from byte `at` starts at `rg`'s first byte, and `m2`
/// agrees with `m` on `rg`, then `m2` holds `bytes` at `b` from `at` on.
// verus-lint: allow(bytes): the slot's bytes, as the core memory model's Mem.bytes holds them
pub proof fn lemma_holds_from_slot(
    m: Mem,
    m2: Mem,
    args: Args,
    b: BufferId,
    at: nat,
    rg: DevRange,
    bytes: Seq<u8>,
)
    requires
        holds_at(m, rg@, bytes),
        args.base.contains_key(b),
        addr_plus(args.base[b], at as int) == rg.addr(),
        agree_on(m, m2, rg.addrs()),
    ensures
        holds_bytes(m2, args, b, at, bytes),
{
    reveal(holds_at);
    assert(rg.device() == rg@.device() && rg.base() == rg@.base());
    reveal(holds_bytes);
    let base = args.base[b];
    assert forall|x: int| 0 <= x < bytes.len() implies #[trigger] m2.bytes.contains_key(
        addr_plus(base, at + x),
    ) by {
        assert(m.bytes[Addr { device: rg.device(), offset: rg.base() + x }] == bytes[x]);
        assert(addr_plus(base, at + x) == Addr { device: rg.device(), offset: rg.base() + x });
        assert(rg.addrs().contains(Addr { device: rg.device(), offset: rg.base() + x }));
    }
    assert forall|x: int| 0 <= x < bytes.len() implies m2.bytes[addr_plus(base, at + x)]
        == #[trigger] bytes[x] by {
        assert(m.bytes[Addr { device: rg.device(), offset: rg.base() + x }] == bytes[x]);
        assert(addr_plus(base, at + x) == Addr { device: rg.device(), offset: rg.base() + x });
        assert(rg.addrs().contains(Addr { device: rg.device(), offset: rg.base() + x }));
    }
    assert forall|x: int| #![trigger bytes[x]] 0 <= x < bytes.len() implies m2.bytes.contains_key(
        addr_plus(base, at + x),
    ) && m2.bytes[addr_plus(base, at + x)] == bytes[x] by {
        assert(m2.bytes.contains_key(addr_plus(base, at + x)));
    }
}

/// **An integer tensor read back from a dense view's bytes means, row by row, what the view
/// decodes**: if `t` is a two-axis tensor of words of kind `k`, the view's codec decodes one such
/// word as the core does, the view reads `t`'s rows densely, its offset has a value at each of them
/// and memory holds `t`'s bytes there, then each row `i` of `t` means exactly the view's elements
/// of item `i`, each a finite number.
pub proof fn lemma_dense_rows(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    v: View,
    b: BufferId,
    at: nat,
    t: TensorDataV,
)
    requires
        t.codec matches TensorCodec::Int(k) && decodes_word(cx, v.codec, k.den()),
        t.shape.len() == 2,
        t.wf(),
        dense_rows(v, b, at, t.shape[1], word_width(t.codec->Int_0.den())),
        holds_bytes(m, args, b, at, t.bytes),
        forall|i: int, e: int|
            0 <= i < t.shape[0] && 0 <= e < t.shape[1] ==> #[trigger] in_box(
                args,
                row_pt(i, e),
                v.rank,
                v.bounds,
            ),
        forall|i: int, e: int|
            0 <= i < t.shape[0] && 0 <= e < t.shape[1] ==> eval_linear(
                args,
                #[trigger] row_pt(i, e),
                v.cells[0].offset.linear,
            ) is Some,
    ensures
        forall|i: int, e: int|
            0 <= i < t.shape[0] && 0 <= e < t.shape[1] ==> #[trigger] view_scalar(
                cx,
                m,
                args,
                v,
                row_pt(i, e),
            ) matches Some(Scalar::Finite(_)),
        forall|i: int|
            0 <= i < t.shape[0] ==> #[trigger] t.row(i).meaning(cx) == Some(
                Seq::new(
                    t.shape[1],
                    |e: int| finite_val(view_scalar(cx, m, args, v, row_pt(i, e))),
                ),
            ),
{
    let k = t.codec->Int_0.den();
    let w = word_width(k) as int;
    let n = t.shape[1] as int;
    lemma_rows_shape(t);
    assert forall|i: int, e: int| 0 <= i < t.shape[0] && 0 <= e < n implies #[trigger] view_scalar(
        cx,
        m,
        args,
        v,
        row_pt(i, e),
    ) == Some(Scalar::Finite(decode_word(k, t.row(i).cell(e)) as real)) by {
        let pt = row_pt(i, e);
        lemma_dense_point(args, v, b, at, n as nat, w as nat, pt);
        lemma_row_cell(m, args, b, at, t, i, e);
        lemma_one_cell(cx, m, args, v, pt, t.row(i).cell(e));
        assert((cx.decode)(v.codec, 0, seq![t.row(i).cell(e)]) == Scalar::Finite(
            decode_word(k, t.row(i).cell(e)) as real,
        )) by {
            reveal(decodes_word);
        }
    }
    assert forall|i: int| 0 <= i < t.shape[0] implies #[trigger] t.row(i).meaning(cx) == Some(
        Seq::new(t.shape[1], |e: int| finite_val(view_scalar(cx, m, args, v, row_pt(i, e)))),
    ) by {
        assert(t.row(i).meaning(cx)->Some_0 =~= Seq::new(
            t.shape[1],
            |e: int| finite_val(view_scalar(cx, m, args, v, row_pt(i, e))),
        ));
    }
}

/// At a point in its box, a dense view's one cell is `width` bytes of `b` at
/// `at + (pt[0] * n + pt[2]) * width`, read with no index word, at lane 0.
proof fn lemma_dense_point(args: Args, v: View, b: BufferId, at: nat, n: nat, width: nat, pt: Point)
    requires
        dense_rows(v, b, at, n, width),
        in_box(args, pt, v.rank, v.bounds),
        eval_linear(args, pt, v.cells[0].offset.linear) is Some,
    ensures
        v.cells.len() == 1,
        v.cells[0].buffer == b && v.cells[0].dtype.width == width && v.cells[0].offset.words.len()
            == 0,
        v.lane == lin_c(0),
        eval_linear(args, pt, v.cells[0].offset.linear) == Some(at + (pt[0] * n + pt[2]) * width),
{
    reveal(dense_rows);
}

/// A view of one cell with no index word, at lane 0, decodes at `pt` the bytes stored at the cell's
/// address there.
proof fn lemma_one_cell(cx: CodecEnv, m: Mem, args: Args, v: View, pt: Point, bs: Seq<u8>)
    requires
        v.cells.len() == 1,
        v.cells[0].offset.words.len() == 0,
        v.lane == lin_c(0),
        args.base.contains_key(v.cells[0].buffer),
        eval_linear(args, pt, v.cells[0].offset.linear) matches Some(o) && read_bytes(
            m,
            addr_plus(args.base[v.cells[0].buffer], o),
            v.cells[0].dtype.width,
        ) == Some(bs),
    ensures
        view_scalar(cx, m, args, v, pt) == Some((cx.decode)(v.codec, 0, seq![bs])),
{
    let o = eval_linear(args, pt, v.cells[0].offset.linear)->Some_0;
    assert(eval_linear(args, pt, v.lane) == Some(0int));
    assert(eval_affine(m, args, pt, v.cells[0].offset) == Some(o));
    assert(cell_addr(m, args, pt, v.cells[0]) == Some(addr_plus(args.base[v.cells[0].buffer], o)));
    assert(cell_value(m, args, pt, v.cells[0]) == Some(bs));
    assert(Seq::new(1, |c: int| cell_value(m, args, pt, v.cells[c]).unwrap()) =~= seq![bs]);
}

/// A well-formed two-axis integer tensor has `shape[0] * shape[1]` words of its kind's width, and
/// each row is the next `shape[1]` of them.
proof fn lemma_rows_shape(t: TensorDataV)
    requires
        t.codec is Int,
        t.shape.len() == 2,
        t.wf(),
    ensures
        ({
            let (w, n, rows) = (t.cell_width() as int, t.shape[1] as int, t.shape[0] as int);
            &&& w == word_width(t.codec->Int_0.den())
            &&& t.bytes.len() == rows * (n * w)
            &&& forall|i: int|
                0 <= i < rows ==> {
                    &&& (#[trigger] t.row(i)).codec == t.codec
                    &&& t.row(i).count() == n
                    &&& t.row(i).cell_width() == w
                    &&& t.row(i).bytes == t.bytes.subrange(i * (n * w), i * (n * w) + n * w)
                    &&& 0 <= i * (n * w) && i * (n * w) + n * w <= t.bytes.len()
                }
        }),
{
    let (w, n, rows) = (t.cell_width() as int, t.shape[1] as int, t.shape[0] as int);
    assert(t.shape.drop_last() =~= seq![t.shape[0]]);
    let one = seq![t.shape[0]];
    assert(one.drop_last() =~= Seq::<nat>::empty());
    assert(numel(one.drop_last()) == 1);
    assert(numel(one) == numel(one.drop_last()) * one.last());
    lemma_mul_basics(rows);
    assert(numel(one) == t.shape[0]);
    assert(t.count() == rows * n);
    lemma_mul_is_associative(rows, n, w);
    lemma_mul_nonnegative(n, w);
    assert forall|i: int| 0 <= i < rows implies {
        &&& (#[trigger] t.row(i)).codec == t.codec
        &&& t.row(i).count() == n
        &&& t.row(i).cell_width() == w
        &&& t.row(i).bytes == t.bytes.subrange(i * (n * w), i * (n * w) + n * w)
        &&& 0 <= i * (n * w) && i * (n * w) + n * w <= t.bytes.len()
    } by {
        assert(t.bytes.len() as int / rows == n * w) by {
            vstd::arithmetic::div_mod::lemma_div_multiples_vanish(n * w, rows);
        }
        assert(t.row(i).shape =~= seq![t.shape[1]]);
        assert(t.row(i).shape.drop_last() =~= Seq::<nat>::empty());
        assert(t.row(i).count() == n);
        lemma_mul_nonnegative(i, n * w);
        lemma_mul_inequality(i + 1, rows, n * w);
        lemma_mul_is_distributive_add_other_way(n * w, i, 1);
    }
}

/// The `width` bytes at element `e` of row `i` of a dense layout of `t` are row `i`'s cell `e`.
proof fn lemma_row_cell(m: Mem, args: Args, b: BufferId, at: nat, t: TensorDataV, i: int, e: int)
    requires
        t.codec is Int,
        t.shape.len() == 2,
        t.wf(),
        holds_bytes(m, args, b, at, t.bytes),
        0 <= i < t.shape[0],
        0 <= e < t.shape[1],
    ensures
        read_bytes(
            m,
            addr_plus(args.base[b], at + (i * t.shape[1] + e) * t.cell_width()),
            t.cell_width(),
        ) == Some(t.row(i).cell(e)),
        t.row(i).cell(e).len() == t.cell_width(),
{
    reveal(holds_bytes);
    lemma_rows_shape(t);
    let (w, n, rows) = (t.cell_width() as int, t.shape[1] as int, t.shape[0] as int);
    let r = t.row(i);
    let base = args.base[b];
    let o = at + (i * n + e) * w;
    lemma_mul_nonnegative(e, w);
    lemma_mul_inequality(e + 1, n, w);
    lemma_mul_is_distributive_add_other_way(w, e, 1);
    assert(r.cell(e).len() == w);
    assert forall|j: int| 0 <= j < w implies {
        &&& m.bytes.contains_key(#[trigger] addr_plus(addr_plus(base, o), j))
        &&& m.bytes[addr_plus(addr_plus(base, o), j)] == r.cell(e)[j]
    } by {
        let x = (i * n + e) * w + j;
        lemma_mul_is_distributive_add_other_way(w, i * n, e);
        lemma_mul_is_associative(i, n, w);
        assert(x == i * (n * w) + (e * w + j));
        assert(0 <= x < t.bytes.len());
        assert(addr_plus(addr_plus(base, o), j) == addr_plus(base, at + x));
        assert(r.cell(e)[j] == r.bytes[e * w + j]);
        assert(r.bytes[e * w + j] == t.bytes[x]);
        assert(m.bytes.contains_key(addr_plus(base, at + x)) && m.bytes[addr_plus(base, at + x)]
            == t.bytes[x]);
    }
    let bs = read_bytes(m, addr_plus(base, o), w as nat);
    assert(bs is Some);
    assert(bs->Some_0 =~= r.cell(e));
}

} // verus!
