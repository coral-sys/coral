//! **The copy of a step's words to the host, written down** (`lemma_brought`): it is the copy of a
//! block (`block_copy`), of all rows of the step, also those that have no request, of which the
//! copy's contract says nothing. Where the sampler left the words that the session read, the host
//! finds in the block the bytes that it read.
use super::block_copy::*;
#[cfg(verus_keep_ghost)]
use super::ports::const_affine;
use super::elements::*;
use super::formats::*;
use super::frame::*;
use super::met::*;
use super::rows::*;
use super::wished::*;
#[cfg(verus_keep_ghost)]
use super::last::bound_reaches;
use coral_runtime_session::execution_state::serial::build::*;
use coral_runtime_session::execution_state::serial::can::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::lin_c;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::host::holds_at;
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::apply;
use coral_spec::model::eval::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- The form
/// The cells are 4 bytes each, one a point, from the start of buffer `b` on.
pub open spec fn half_cells(cs: Seq<Cell>, b: BufferId) -> bool {
    let l = cs[0].offset.linear;
    &&& cs.len() == 1 && cs[0].buffer == b && cs[0].dtype.width == 4
    &&& cs[0].offset.words.len() == 0 && l.constant == 0 && l.stride_terms.len() == 0
    &&& l.terms.len() == 1 && l.terms[0] == (4int, Var::Dim(DimId(0)))
}

/// The view has `n` points in one row, and no guard.
pub open spec fn one_row(v: View, n: nat) -> bool {
    v.rank == 1 && v.bounds.len() == 1 && v.bounds[0] == lin_c(n as int) && v.guards.len() == 0
}

/// **The contract copies `rows` words of 8 bytes, those that the view `w` has on the GPU, to the
/// block that `r` reads on the host.** Its event may write the whole block. Of a row past the
/// step's requests the contract says nothing.
#[verifier::opaque]
pub open spec fn brings_block(
    cx: CodecEnv,
    k: KernelContract,
    ps: Seq<Ivl>,
    w: View,
    r: View,
    rows: nat,
) -> bool {
    let (e, q, x) = (k.events[0], k.inputs[0], k.outputs[0]);
    let b = x.view.cells[0].buffer;
    &&& k.events.len() == 1 && e.int_pre.len() == 0 && e.int_post.len() == 0 && e.launches.len()
        <= 1
    &&& k.body.len() == 0 && k.inputs.len() == 1 && k.outputs.len() == 1 && x.source
        == Operand::Input(0)
    &&& q.zero.len() == 0 && q.pin.get() is None && q.members == const_affine(1)
    &&& plain_read(q.view) && q.view.rank == 3 && q.view.bounds.len() == 3 && q.view.bounds[2]
        == lin_c(1) && q.view.cells == w.cells
    &&& reads_as(cx, q.view.codec, CellFormat::Word(WordKind::I64)) && x.view.codec == q.view.codec
    &&& word_rows(x.view) && bound_reaches(x.view.bounds[0], lin_c(rows as int), ps)
    &&& word_rows(w) && w.bounds[0] == lin_c(rows as int)
    &&& bound_reaches(q.view.bounds[0], lin_c(rows as int), ps) && q.view.bounds[1] == lin_c(1)
    &&& e.writes.len() == 1 && one_row(e.writes[0], 2 * rows) && half_cells(
        e.writes[0].write_units,
        b,
    )
    &&& one_row(r, 2 * rows) && half_cells(r.cells, b) && r.write_units.len() == 0
}

// ---------------------------------------------------------------- The block's bytes
/// A cell of a half word is `4 d` bytes into the buffer.
proof fn lemma_half(m: Mem, args: Args, cs: Seq<Cell>, b: BufferId, d: int)
    requires
        half_cells(cs, b),
    ensures
        eval_affine(m, args, seq![d], cs[0].offset) == Some(4 * d),
{
    reveal_with_fuel(sum_terms, 2);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// A point of such a row.
proof fn lemma_in_row(args: Args, v: View, n: nat, d: int)
    requires
        one_row(v, n),
    ensures
        in_box(args, seq![d], v.rank, v.bounds) <==> 0 <= d < n,
{
    lemma_const_at(args, seq![d], n as int);
    assert(eval_linear(args, seq![d], v.bounds[0]) == Some(n as int));
}

/// The buffer's first `8 rows` bytes are bytes that the host reads.
proof fn lemma_block_is_read(m: Mem, args: Args, r: View, b: BufferId, rows: nat, a: Addr)
    requires
        one_row(r, 2 * rows) && half_cells(r.cells, b) && args.base.contains_key(b),
        byte_range(args.base[b], 8 * rows).contains(a),
    ensures
        view_footprint(m, args, r).contains(a),
{
    let d = (a.offset - args.base[b].offset) / 4;
    lemma_in_row(args, r, 2 * rows, d);
    lemma_half(m, args, r.cells, b, d);
    assert(cell_bytes(m, args, seq![d], r.cells[0]).contains(a));
    assert(cells_bytes(m, args, seq![d], r.cells).contains(a));
    assert(in_box(args, seq![d], r.rank, r.bounds) && guards_hold(m, args, seq![d], r.guards));
}

/// And the host reads no other.
proof fn lemma_read_in_block(m: Mem, args: Args, r: View, b: BufferId, rows: nat, a: Addr)
    requires
        one_row(r, 2 * rows) && half_cells(r.cells, b) && r.write_units.len() == 0,
        view_footprint(m, args, r).contains(a),
    ensures
        args.base.contains_key(b) && byte_range(args.base[b], 8 * rows).contains(a),
{
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, r.rank, r.bounds) && (guards_reads(args, pt, r.guards).contains(a)
            || cells_reads(args, pt, r.cells).contains(a) || cells_reads(
            args,
            pt,
            r.write_units,
        ).contains(a) || (guards_hold(m, args, pt, r.guards) && cells_bytes(
            m,
            args,
            pt,
            r.cells,
        ).contains(a)));
    assert(pt =~= seq![pt[0]]);
    lemma_in_row(args, r, 2 * rows, pt[0]);
    lemma_half(m, args, r.cells, b, pt[0]);
    assert(!cells_reads(args, pt, r.cells).contains(a)) by {
        assert(r.cells[0].offset.words.len() == 0);
    }
    assert(cell_bytes(m, args, pt, r.cells[0]).contains(a));
}

// ---------------------------------------------------------------- The copy
/// Every byte of the block is one that the copy may write.
proof fn lemma_block_written(v: View, b: BufferId, rows: nat, m: Mem, args: Args, a: Addr)
    requires
        one_row(v, 2 * rows) && half_cells(v.write_units, b) && args.base.contains_key(b),
        byte_range(args.base[b], 8 * rows).contains(a),
    ensures
        view_write_bytes(m, args, v).contains(a),
{
    let d = (a.offset - args.base[b].offset) / 4;
    lemma_in_row(args, v, 2 * rows, d);
    lemma_half(m, args, v.write_units, b, d);
    assert(cell_bytes(m, args, seq![d], v.write_units[0]).contains(a));
    assert(cells_bytes(m, args, seq![d], v.write_units).contains(a));
    assert(point_ok(m, args, v, seq![d]));
}

/// The place of row `i` in the buffer.
proof fn lemma_row_at(args: Args, pt: Point, c: Cell)
    requires
        row_offset(c.offset) && pt.len() == 3 && pt[2] == 0 && args.base.contains_key(c.buffer),
    ensures
        forall|m: Mem| #[trigger]
            cell_addr(m, args, pt, c) == Some(addr_plus(args.base[c.buffer], 8 * pt[0])),
{
    assert forall|m: Mem| #[trigger]
        cell_addr(m, args, pt, c) == Some(addr_plus(args.base[c.buffer], 8 * pt[0])) by {
        lemma_row_offset(m, args, pt, c.offset);
    }
}

/// **The copy of the words is one of a block**: from the sampler's rows, all of them, to the block
/// that the host reads.
proof fn lemma_words_move(
    cx: CodecEnv,
    k: KernelContract,
    ps: Seq<Ivl>,
    (w, r): (View, View),
    rows: nat,
    args: Args,
)
    requires
        brings_block(cx, k, ps, w, r, rows) && params_in(args, ps),
        args.base.contains_key(w.cells[0].buffer) && args.base.contains_key(
            k.outputs[0].view.cells[0].buffer,
        ),
    ensures
        moves_block(
            k,
            args,
            (args.base[w.cells[0].buffer], args.base[k.outputs[0].view.cells[0].buffer]),
            8 * rows,
        ),
{
    reveal(brings_block);
    let (q, x, e) = (k.inputs[0], k.outputs[0], k.events[0]);
    let (c, z) = (q.view.cells[0], x.view.cells[0]);
    let ab = (args.base[c.buffer], args.base[z.buffer]);
    assert forall|m: Mem|
        byte_range(ab.1, 8 * rows).subset_of(#[trigger] views_write_bytes(m, args, e.writes)) by {
        assert forall|a: Addr| #[trigger]
            byte_range(ab.1, 8 * rows).contains(a) implies views_write_bytes(
            m,
            args,
            e.writes,
        ).contains(a) by {
            lemma_block_written(e.writes[0], z.buffer, rows, m, args, a);
        }
    }
    assert(same_places(q, x, args, ab, 8 * rows)) by {
        assert forall|pt: Point| #[trigger] in_box(args, pt, 3, x.view.bounds) implies (exists|
            at: int,
        | #[trigger]
            stands_at((c, z), args, pt, ab, 8 * rows, at)) && forall|m: Mem| #[trigger]
            in_member(q, args, m, pt) by {
            lemma_row_point(args, x.view, pt);
            lemma_const_at(args, pt, rows as int);
            assert(eval_linear(args, pt, x.view.bounds[0]) is Some);
            lemma_row_at(args, pt, c);
            lemma_row_at(args, pt, z);
            assert(stands_at((c, z), args, pt, ab, 8 * rows, 8 * pt[0]));
            assert forall|m: Mem| #[trigger] in_member(q, args, m, pt) by {
                lemma_one_member(m, args, q, pt[0]);
                lemma_const_at(args, seq![pt[0], pt[1]], 1);
            }
        }
        reveal(same_places);
    }
    reveal(moves_block);
}

/// Byte `i` of the words that were read stands in the sampler's rows.
proof fn lemma_word_byte(m: Mem, args: Args, w: View, rows: nat, b: Seq<u8>, i: int)
    requires
        words_say(m, args, w, b) && word_rows(w) && w.bounds[0] == lin_c(rows as int),
        b.len() == 8 * rows && 0 <= i < b.len(),
    ensures
        args.base.contains_key(w.cells[0].buffer),
        held(m, addr_plus(args.base[w.cells[0].buffer], i), b[i]),
{
    let (n, j, c) = (i / 8, i % 8, w.cells[0]);
    let pt = seq![n, 0int, 0int];
    lemma_const_at(args, pt, rows as int);
    lemma_const_at(args, pt, 1);
    assert forall|d: int|
        #![trigger eval_linear(args, pt, w.bounds[d])]
        0 <= d < 3 implies match eval_linear(args, pt, w.bounds[d]) {
        Some(y) => 0 <= pt[d] < y,
        None => false,
    } by {
        assert(d == 0 || d == 1 || d == 2);
    }
    assert(point_ok(m, args, w, pt));
    assert(cell_value(m, args, pt, c) == Some(row_bytes(b, n))) by {
        reveal(words_say);
    }
    lemma_row_offset(m, args, pt, c.offset);
    let a = addr_plus(args.base[c.buffer], 8 * n);
    assert(read_bytes(m, a, 8) == Some(row_bytes(b, n)));
    assert(m.bytes.contains_key(addr_plus(a, j)));
    assert(row_bytes(b, n)[j] == m.bytes[addr_plus(a, j)] && row_bytes(b, n)[j] == b[i]);
    assert(addr_plus(a, j) == addr_plus(args.base[c.buffer], i));
}

/// The byte at `y` is `x`.
spec fn held(m: Mem, y: Addr, x: u8) -> bool {
    m.bytes.contains_key(y) && m.bytes[y] == x
}

/// `holds_at`, byte by byte from the block's first.
proof fn lemma_block_held(m: Mem, src: MemRange, b: Seq<u8>)
    requires
        b.len() == src.len,
        forall|i: int|
            #![trigger addr_plus(src.addr(), i)]
            0 <= i < b.len() ==> held(m, addr_plus(src.addr(), i), b[i]),
    ensures
        holds_at(m, src, b),
{
    let at = |i: int| Addr { device: src.device(), offset: src.base() + i };
    assert forall|i: int| 0 <= i < b.len() implies held(m, #[trigger] at(i), b[i]) by {
        assert(held(m, addr_plus(src.addr(), i), b[i]));
        assert(at(i) == addr_plus(src.addr(), i));
    }
    // Said apart: the solver meets a byte's value only after it knows that the byte is there.
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m.bytes.contains_key(
        Addr { device: src.device(), offset: src.base() + i },
    ) by {
        assert(held(m, at(i), b[i]));
    }
    assert forall|i: int| 0 <= i < b.len() implies #[trigger] m.bytes[Addr {
        device: src.device(),
        offset: src.base() + i,
    }] == b[i] by {
        assert(held(m, at(i), b[i]));
    }
    reveal(holds_at);
}

/// The slot that the host reads starts where the buffer does.
proof fn lemma_block_start(m: Mem, args: Args, r: View, b: BufferId, rows: nat, src: MemRange)
    requires
        one_row(r, 2 * rows) && half_cells(r.cells, b) && r.write_units.len() == 0,
        src.len > 0 && src.addrs() == view_footprint(m, args, r),
    ensures
        args.base.contains_key(b) && args.base[b] == src.addr(),
{
    let (first, base) = (src.addr(), args.base[b]);
    assert(src.addrs().contains(first));
    lemma_read_in_block(m, args, r, b, rows, first);
    lemma_block_is_read(m, args, r, b, rows, base);
    assert(src.addrs().contains(base));
}

/// **From a memory whose GPUs have the words that the session read, the copy can go on well to one
/// where the host finds them.**
pub proof fn lemma_brought(
    sem: Sem,
    (d, q, u): (Deployment, nat, int),
    ps: Seq<Ivl>,
    (w, r): (View, View),
    rows: nat,
    args: Args,
    m: Mem,
    src: MemRange,
    b: Seq<u8>,
    next: spec_fn(Mem) -> bool,
)
    requires
        ({
            let k = contract_of(d, q, u);
            &&& brings_block(sem.codecs, k, ps, w, r, rows) && params_in(args, ps) && contract_on(
                args,
                super::homes::gpus(d.devices),
                k,
            )
        }),
        words_say(m, args, w, b) && b.len() == 8 * rows && src.len == b.len() && src.len > 0,
        forall|m2: Mem| src.addrs() == #[trigger] view_footprint(m2, args, r),
        forall|m2: Mem| #[trigger] next(m2) == holds_at(m2, src, b),
    ensures
        can_give(sem, d, q, u, args, m, next),
{
    let (k, near) = (contract_of(d, q, u), super::homes::gpus(d.devices));
    let (from, to) = (w.cells[0].buffer, k.outputs[0].view.cells[0].buffer);
    assert(word_rows(w) && w.bounds[0] == lin_c(rows as int) && k.events.len() == 1 && one_row(
        r,
        2 * rows,
    ) && half_cells(r.cells, to) && r.write_units.len() == 0 && k.inputs.len() == 1
        && k.inputs[0].view.cells == w.cells) by {
        reveal(brings_block);
    }
    lemma_block_start(m, args, r, to, rows, src);
    lemma_word_byte(m, args, w, rows, b, 0);
    let ab = (args.base[from], args.base[to]);
    lemma_words_move(sem.codecs, k, ps, (w, r), rows, args);
    assert(near.contains(ab.0.device)) by {
        assert(port_on(args, near, k.inputs[0])) by {
            reveal(contract_on);
        }
        reveal(port_on);
        reveal(view_on);
        assert(buffer_on(args, near, k.inputs[0].view.cells[0].buffer));
    }
    let x = block_copy(ab, m, 8 * rows);
    assert forall|m2: Mem, g: Mem|
        gpus_hold(d, m, g) && #[trigger] gpus_hold(d, m2, g) implies one_is_good(
        sem,
        k,
        args,
        x,
        IMap::empty(),
        m2,
    ) by {
        lemma_gpus_agree(d, m, m2, g, near);
        lemma_block_good(sem, k, args, ab, 8 * rows, near, (m, m2));
    }
    let after = apply(m, x);
    assert forall|i: int| #![trigger addr_plus(ab.1, i)] 0 <= i < b.len() implies held(
        after,
        addr_plus(ab.1, i),
        b[i],
    ) by {
        lemma_word_byte(m, args, w, rows, b, i);
        lemma_byte_moved(ab, 8 * rows, near, (m, m), i);
    }
    lemma_block_held(after, src, b);
    lemma_unit_gives(sem, (d, q, u), args, (m, next), x, IMap::empty());
}

} // verus!
