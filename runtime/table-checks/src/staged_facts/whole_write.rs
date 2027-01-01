//! **An event that writes the whole of one buffer** (`writes_whole`), or reads the whole of one
//! (`reads_whole`, the same form): its one view is the run of 32-bit words from the buffer's first,
//! as many as the buffer has. `check_writes_whole` reads this from the plan's data, and
//! `lemma_whole_bytes` says what it means for the event's bytes, under any arguments and in any
//! memory. Verified startup requires it of the upload of each device block
//! (`record_open::part_copy`): an upload that moved less would leave words on the device that no
//! record sent.
use coral_plan_ir::data::{CellData, ContractData, VarData, ViewData};
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_plan_ir::data::EventData,
    coral_spec::execution::kernel_contract::{views_footprint, views_write_bytes},
    coral_spec::execution::memory::*,
};

verus! {

/// At coordinate `pt`, cell `c` is the 32-bit word `pt[0]` of buffer `b`.
#[verifier::opaque]
spec fn word_cell(c: CellData, b: BufferIx) -> bool {
    let l = c.offset.linear;
    &&& c.buffer == b && c.width == 4 && c.offset.words@.len() == 0
    &&& l.constant == 0 && l.stride_terms@.len() == 0 && l.terms@.len() == 1 && l.terms@[0] == (
        4i64,
        VarData::Dim(0),
    )
}

/// View `v`, through its cells `cs`, is the first `n` bytes of buffer `b` and nothing else. It has
/// one coordinate, which counts the words, and one cell.
#[verifier::opaque]
spec fn whole_view(v: ViewData, cs: Seq<CellData>, b: BufferIx, n: int) -> bool {
    &&& v.rank == 1 && v.bounds@.len() == 1 && v.guards@.len() == 0
    &&& 4 * v.bounds@[0].constant == n && v.bounds@[0].terms@.len() == 0
        && v.bounds@[0].stride_terms@.len() == 0
    &&& cs.len() == 1 && word_cell(cs[0], b)
}

/// **The first event of `k` writes buffer `b`'s first `n` bytes and nothing else**: one view of
/// `n / 4` coordinates, one word each.
pub closed spec fn writes_whole(k: ContractData, b: BufferIx, n: int) -> bool {
    let e = k.events@[0];
    k.events@.len() > 0 && e.writes@.len() == 1 && whole_view(
        e.writes@[0],
        e.writes@[0].write_units@,
        b,
        n,
    )
}

/// **The first event of `k` reads buffer `b`'s first `n` bytes and nothing else.**
pub closed spec fn reads_whole(k: ContractData, b: BufferIx, n: int) -> bool {
    let e = k.events@[0];
    k.events@.len() > 0 && e.reads@.len() == 1 && whole_view(e.reads@[0], e.reads@[0].cells@, b, n)
}

/// The one write unit of an event that writes the whole of `b` lies in `b`.
pub(super) proof fn lemma_whole_unit(k: ContractData, b: BufferIx, n: int, w: int, c: int)
    requires
        writes_whole(k, b, n),
        0 <= w < k.events@[0].writes@.len() && 0 <= c < k.events@[0].writes@[w].write_units@.len(),
    ensures
        k.events@[0].writes@[w].write_units@[c].buffer.0 == b.0,
{
    reveal(whole_view);
    reveal(word_cell);
}

/// Decides `word_cell`.
fn check_word_cell(c: &CellData, b: BufferIx) -> (r: bool)
    ensures
        r ==> word_cell(*c, b),
{
    let l = &c.offset.linear;
    if c.buffer.0 != b.0 || c.width != 4 || !c.offset.words.is_empty() || l.constant != 0
        || !l.stride_terms.is_empty() || l.terms.len() != 1 {
        return false;
    }
    let (k, v) = &l.terms[0];
    let r = *k == 4 && matches!(v, VarData::Dim(0));
    proof {
        reveal(word_cell);
    }
    r
}

/// Decides `whole_view`.
fn check_whole_view(v: &ViewData, cs: &[CellData], b: BufferIx, n: usize) -> (r: bool)
    ensures
        r ==> whole_view(*v, cs@, b, n as int),
{
    proof {
        reveal(whole_view);
    }
    if v.rank != 1 || v.bounds.len() != 1 || !v.guards.is_empty() || cs.len() != 1 {
        return false;
    }
    let t = &v.bounds[0];
    t.terms.is_empty() && t.stride_terms.is_empty() && 4 * t.constant as i128 == n as i128
        && check_word_cell(&cs[0], b)
}

/// Decides `writes_whole`.
pub fn check_writes_whole(k: &ContractData, b: BufferIx, n: usize) -> (r: bool)
    ensures
        r ==> writes_whole(*k, b, n as int),
{
    if k.events.is_empty() || k.events[0].writes.len() != 1 {
        return false;
    }
    let v = &k.events[0].writes[0];
    check_whole_view(v, v.write_units.as_slice(), b, n)
}

/// Decides `reads_whole`.
pub fn check_reads_whole(k: &ContractData, b: BufferIx, n: usize) -> (r: bool)
    ensures
        r ==> reads_whole(*k, b, n as int),
{
    if k.events.is_empty() || k.events[0].reads.len() != 1 {
        return false;
    }
    let v = &k.events[0].reads[0];
    check_whole_view(v, v.cells.as_slice(), b, n)
}

/// The cell at coordinate `y` is word `y` of the buffer.
proof fn lemma_word_cell(m: Mem, args: Args, c: CellData, b: BufferIx, y: int)
    requires
        word_cell(c, b),
        args.base.contains_key(BufferId(b.0 as nat)),
    ensures
        cell_bytes(m, args, seq![y], c.den()) == byte_range(
            addr_plus(args.base[BufferId(b.0 as nat)], 4 * y),
            4,
        ),
{
    reveal(word_cell);
    let l = c.offset.linear.den();
    let pt = seq![y];
    assert(l.terms.len() == 1 && l.terms[0] == (4int, Var::Dim(DimId(0))));
    assert(var_val(args, pt, l.terms[0].1) == Some(y)) by {
        assert(pt[0] == y);
    }
    assert(sum_terms(args, pt, l.terms, 1) == Some(4 * y)) by {
        reveal_with_fuel(sum_terms, 2);
    }
    assert(sum_strides(args, seq![y], l.stride_terms, 0) == Some(0int)) by {
        reveal_with_fuel(sum_strides, 1);
    }
    assert(sum_words(m, args, seq![y], c.offset.den().words, 0) == Some(0int)) by {
        reveal_with_fuel(sum_words, 1);
    }
    assert(eval_affine(m, args, seq![y], c.offset.den()) == Some(4 * y));
}

/// The bound of a view of one coordinate and `n` points, as a number.
proof fn lemma_whole_box(args: Args, v: ViewData, n: int, y: int)
    requires
        v.rank == 1 && v.bounds@.len() == 1,
        v.bounds@[0].constant == n && v.bounds@[0].terms@.len() == 0
            && v.bounds@[0].stride_terms@.len() == 0,
    ensures
        in_box(args, seq![y], v.den().rank, v.den().bounds) == (0 <= y < n),
{
    reveal(ViewData::den);
    let l = v.den().bounds[0];
    assert(l == v.bounds@[0].den());
    assert(eval_linear(args, seq![y], l) == Some(n)) by {
        reveal_with_fuel(sum_terms, 1);
        reveal_with_fuel(sum_strides, 1);
    }
    let p = seq![y];
    if in_box(args, p, v.den().rank, v.den().bounds) {
        assert(0 <= p[0] < n);
    }
}

/// **What `reads_whole` means**: under any arguments that place the buffer, in any memory, the
/// event reads each of the buffer's first `n` bytes.
pub proof fn lemma_whole_reads(k: ContractData, b: BufferIx, n: int, m: Mem, args: Args)
    requires
        reads_whole(k, b, n),
        args.base.contains_key(BufferId(b.0 as nat)),
        0 <= n,
    ensures
        byte_range(args.base[BufferId(b.0 as nat)], n as nat).subset_of(
            views_footprint(m, args, k.events@[0].den().reads),
        ),
{
    reveal(whole_view);
    let v = k.events@[0].reads@[0];
    let rs = k.events@[0].den().reads;
    let w4 = v.bounds@[0].constant as int;
    let base = args.base[BufferId(b.0 as nat)];
    assert(rs.len() == 1 && rs[0] == v.den()) by {
        reveal(EventData::den);
    }
    let w = v.den();
    assert(w.guards.len() == 0 && w.cells.len() == 1 && w.cells[0] == v.cells@[0].den() && w.rank
        == 1) by {
        reveal(ViewData::den);
    }
    assert forall|x: Addr|
        byte_range(base, n as nat).contains(x) implies #[trigger] views_footprint(
        m,
        args,
        rs,
    ).contains(x) by {
        let y = (x.offset - base.offset) / 4;
        let pt = seq![y];
        lemma_whole_box(args, v, w4, y);
        lemma_word_cell(m, args, v.cells@[0], b, y);
        assert(cell_bytes(m, args, pt, w.cells[0]).contains(x));
        assert(cells_bytes(m, args, pt, w.cells).contains(x));
        assert(guards_hold(m, args, pt, w.guards));
        assert(in_box(args, pt, w.rank, w.bounds));
        assert(view_footprint(m, args, rs[0]).contains(x));
    }
}

/// **What `writes_whole` means**: under any arguments that place the buffer, in any memory, the
/// event's write bytes are the buffer's first `n`.
pub proof fn lemma_whole_bytes(k: ContractData, b: BufferIx, n: int, m: Mem, args: Args)
    requires
        writes_whole(k, b, n),
        args.base.contains_key(BufferId(b.0 as nat)),
        0 <= n,
    ensures
        views_write_bytes(m, args, k.events@[0].den().writes) == byte_range(
            args.base[BufferId(b.0 as nat)],
            n as nat,
        ),
{
    reveal(whole_view);
    let v = k.events@[0].writes@[0];
    let ws = k.events@[0].den().writes;
    let w4 = v.bounds@[0].constant as int;
    let base = args.base[BufferId(b.0 as nat)];
    assert(ws.len() == 1 && ws[0] == v.den()) by {
        reveal(EventData::den);
    }
    let w = v.den();
    assert(w.guards.len() == 0 && w.write_units.len() == 1 && w.write_units[0]
        == v.write_units@[0].den() && w.rank == 1) by {
        reveal(ViewData::den);
    }
    assert forall|x: Addr| #[trigger]
        views_write_bytes(m, args, ws).contains(x) == byte_range(base, n as nat).contains(x) by {
        if views_write_bytes(m, args, ws).contains(x) {
            assert(view_write_bytes(m, args, ws[0]).contains(x));
            let pt = choose|pt: Point| #[trigger]
                point_ok(m, args, w, pt) && cells_bytes(m, args, pt, w.write_units).contains(x);
            assert(pt =~= seq![pt[0]]);
            lemma_whole_box(args, v, w4, pt[0]);
            lemma_word_cell(m, args, v.write_units@[0], b, pt[0]);
            assert(cell_bytes(m, args, pt, w.write_units[0]).contains(x));
        }
        if byte_range(base, n as nat).contains(x) {
            let y = (x.offset - base.offset) / 4;
            let pt = seq![y];
            lemma_whole_box(args, v, w4, y);
            lemma_word_cell(m, args, v.write_units@[0], b, y);
            assert(point_ok(m, args, w, pt));
            assert(cell_bytes(m, args, pt, w.write_units[0]).contains(x));
            assert(cells_bytes(m, args, pt, w.write_units).contains(x));
            assert(view_write_bytes(m, args, ws[0]).contains(x));
        }
    }
    assert(views_write_bytes(m, args, ws) =~= byte_range(base, n as nat));
}

} // verus!
