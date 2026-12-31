//! **A copied integer is the same 8 bytes.** The core judges a copy by values
//! (`execution::kernel_contract::copies_exact`). A 64-bit integer format decodes as `decode_word`
//! (`CodecSpec::lemma_word`), which gives two different 8-byte strings two numbers
//! (`lemma_word_bytes`). So what a unit copies in such a format it copies byte for byte
//! (`lemma_copied_word`), whether the value is right or wrong: a sampled token that a gather brings
//! to every GPU is the same sample on all of them.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{
    KernelContract, Port, UnitEvent, all_int_pre, copies_exact, copy_source, elem_at, elem_point,
    entry, exit, item_count, meets_frame, member_count, member_len, member_tensor, zero_at,
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::{CodecEnv, Scalar};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{
    cell_value, decode_word, eval_linear, le_u32, le_u64, point_ok, view_scalar, Args, Mem, Point,
    View, WordKind,
};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse;
use vstd::prelude::*;

verus! {

/// Two runs of four bytes with one little-endian number are the same bytes.
proof fn lemma_four(a: Seq<u8>, b: Seq<u8>)
    requires
        a.len() == 4,
        b.len() == 4,
        le_u32(a) == le_u32(b),
    ensures
        a == b,
{
    let x = le_u32(a);
    let (a1, b1) = (a[1] + 256 * a[2] + 65536 * a[3], b[1] + 256 * b[2] + 65536 * b[3]);
    let (a2, b2) = (a[2] + 256 * a[3], b[2] + 256 * b[3]);
    // A number has only one lowest byte and one remainder above it.
    lemma_fundamental_div_mod_converse(x, 256, a1, a[0] as int);
    lemma_fundamental_div_mod_converse(x, 256, b1, b[0] as int);
    lemma_fundamental_div_mod_converse(a1, 256, a2, a[1] as int);
    lemma_fundamental_div_mod_converse(a1, 256, b2, b[1] as int);
    lemma_fundamental_div_mod_converse(a2, 256, a[3] as int, a[2] as int);
    lemma_fundamental_div_mod_converse(a2, 256, b[3] as int, b[2] as int);
    assert(a =~= b);
}

/// Four bytes are a number below 2^32.
proof fn lemma_below(a: Seq<u8>)
    requires
        a.len() == 4,
    ensures
        0 <= le_u32(a) < 4294967296,
{
}

/// **Two 64-bit integers with one number are the same 8 bytes.**
pub proof fn lemma_word_bytes(a: Seq<u8>, b: Seq<u8>)
    requires
        a.len() == 8,
        b.len() == 8,
        decode_word(WordKind::I64, a) == decode_word(WordKind::I64, b),
    ensures
        a == b,
{
    hide(le_u32);
    let (a0, a1, b0, b1) = (a.subrange(0, 4), a.subrange(4, 8), b.subrange(0, 4), b.subrange(4, 8));
    lemma_below(a0);
    lemma_below(a1);
    lemma_below(b0);
    lemma_below(b1);
    assert(le_u64(a) == le_u64(b));
    lemma_fundamental_div_mod_converse(le_u64(a), 4294967296, le_u32(a1), le_u32(a0));
    lemma_fundamental_div_mod_converse(le_u64(a), 4294967296, le_u32(b1), le_u32(b0));
    lemma_four(a0, b0);
    lemma_four(a1, b1);
    assert(a =~= a0 + a1);
    assert(b =~= b0 + b1);
}

/// The view has one cell of 8 bytes at `pt`, whose format is that of a 64-bit integer.
#[verifier::opaque]
pub open spec fn word_view(cx: CodecEnv, args: Args, v: View, pt: Point) -> bool {
    &&& v.cells.len() == 1 && v.cells[0].dtype.width == 8 && eval_linear(args, pt, v.lane) == Some(
        0int,
    )
    &&& forall|c: Seq<u8>|
        c.len() == 8 ==> #[trigger] (cx.decode)(v.codec, 0, seq![c]) == Scalar::Finite(
            decode_word(WordKind::I64, c) as real,
        )
}

/// What such a view reads at `pt`: the number of the 8 bytes there.
proof fn lemma_word_view(cx: CodecEnv, m: Mem, args: Args, v: View, pt: Point)
    requires
        word_view(cx, args, v, pt),
    ensures
        match cell_value(m, args, pt, v.cells[0]) {
            Some(b) => b.len() == 8 && view_scalar(cx, m, args, v, pt) == Some(
                Scalar::Finite(decode_word(WordKind::I64, b) as real),
            ),
            None => view_scalar(cx, m, args, v, pt) is None,
        },
{
    reveal(word_view);
    match cell_value(m, args, pt, v.cells[0]) {
        Some(b) => {
            let cs = Seq::new(v.cells.len(), |k: int| cell_value(m, args, pt, v.cells[k]).unwrap());
            assert(cs =~= seq![b]);
        },
        None => {},
    }
}

/// Item `i` of port `p` has one member of one word, the bytes `a` at `q`: as a tensor, their
/// number.
proof fn lemma_port_word(cx: CodecEnv, m: Mem, args: Args, p: Port, i: int, q: Point, a: Seq<u8>)
    requires
        member_len(args, p.view, i, 0) == 1,
        elem_point(m, args, p.view, i, 0, 0) == Some(q) && !zero_at(m, args, p, q),
        view_scalar(cx, m, args, p.view, q) == Some(
            Scalar::Finite(decode_word(WordKind::I64, a) as real),
        ),
    ensures
        member_tensor(cx, m, args, p, i, 0) == Some(seq![decode_word(WordKind::I64, a) as real]),
{
    let x = decode_word(WordKind::I64, a) as real;
    assert(elem_at(cx, m, args, p, i, 0, 0) == Some(Scalar::Finite(x)));
    assert forall|e: int| 0 <= e < 1 implies (#[trigger] elem_at(
        cx,
        m,
        args,
        p,
        i,
        0,
        e,
    )) matches Some(Scalar::Finite(_)) by {}
    let t = member_tensor(cx, m, args, p, i, 0);
    assert(t->0 =~= seq![x]);
}

/// What output `o` stores for item `i` when it copies a member of one value `x`.
proof fn lemma_stores(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    o: int,
    i: int,
    pt: Point,
    x: real,
)
    requires
        copies_exact(cx, k, ev, i),
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len(),
        member_count(entry(ev), ev.args, k.inputs[copy_source(k, o)], i) == 1,
        member_tensor(cx, entry(ev), ev.args, k.inputs[copy_source(k, o)], i, 0) == Some(seq![x]),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt) && pt.len() >= 3 && pt[0] == i && pt[1]
            == 0,
    ensures
        view_scalar(cx, exit(ev), ev.args, k.outputs[o].view, pt) == Some(Scalar::Finite(x)),
{
    assert(member_tensor(
        cx,
        entry(ev),
        ev.args,
        k.inputs[copy_source(k, o)],
        i,
        pt[1],
    ).unwrap().len() == 1);
}

/// **If output `o` copies a port with one word per item, its item `i` holds the port's own 8
/// bytes**: `q` is the port's point, `pt` the output's. It needs of the call that it kept to its
/// contract's frame (`meets_frame`), not that any value is right. With two such outputs, one per
/// GPU, both hold the same bytes.
pub proof fn lemma_copied_word(
    cx: CodecEnv,
    k: KernelContract,
    ev: UnitEvent,
    o: int,
    i: int,
    q: Point,
    pt: Point,
)
    requires
        meets_frame(k, cx, ev) && all_int_pre(k, ev),
        0 <= i < item_count(entry(ev), ev.args, k),
        0 <= o < k.outputs.len() && 0 <= copy_source(k, o) < k.inputs.len(),
        ({
            let p = k.inputs[copy_source(k, o)];
            &&& member_count(entry(ev), ev.args, p, i) == 1 && member_len(ev.args, p.view, i, 0)
                == 1
            &&& elem_point(entry(ev), ev.args, p.view, i, 0, 0) == Some(q) && !zero_at(
                entry(ev),
                ev.args,
                p,
                q,
            )
            &&& word_view(cx, ev.args, p.view, q) && cell_value(
                entry(ev),
                ev.args,
                q,
                p.view.cells[0],
            ) is Some
        }),
        point_ok(exit(ev), ev.args, k.outputs[o].view, pt) && word_view(
            cx,
            ev.args,
            k.outputs[o].view,
            pt,
        ),
        pt.len() >= 3 && pt[0] == i && pt[1] == 0,
    ensures
        cell_value(exit(ev), ev.args, pt, k.outputs[o].view.cells[0]) == cell_value(
            entry(ev),
            ev.args,
            q,
            k.inputs[copy_source(k, o)].view.cells[0],
        ),
{
    // Hidden: 396,129 with it, 406,631 without (dearest of four seeds).
    hide(copies_exact);
    hide(member_tensor);
    hide(member_count);
    hide(member_len);
    hide(point_ok);
    hide(view_scalar);
    hide(cell_value);
    hide(zero_at);
    hide(all_int_pre);
    hide(item_count);
    let p = k.inputs[copy_source(k, o)];
    let (m0, m1, args) = (entry(ev), exit(ev), ev.args);
    assert(copies_exact(cx, k, ev, i)) by {
        reveal(meets_frame);
    }
    lemma_word_view(cx, m0, args, p.view, q);
    lemma_word_view(cx, m1, args, k.outputs[o].view, pt);
    let a = cell_value(m0, args, q, p.view.cells[0])->0;
    lemma_port_word(cx, m0, args, p, i, q, a);
    lemma_stores(cx, k, ev, o, i, pt, decode_word(WordKind::I64, a) as real);
    lemma_word_bytes(a, cell_value(m1, args, pt, k.outputs[o].view.cells[0])->0);
}

} // verus!
