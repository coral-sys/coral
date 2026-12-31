//! The store of a step's keys and values into the pool, `kv_write` of the H100, with the calls that
//! its text becomes (`std/kernels/h100-attention/src/contracts/paged/kv_write.rs` and the part
//! `kv_store`): [`kv_write`] gives a contract that `is_kv_write` describes. What the facts about
//! the slots say is `slots_of`'s own.
use crate::boxes::*;
use crate::buffer::*;
use crate::contract::*;
use crate::num::{add, mul, sub};
use crate::num::*;
use crate::said::*;
use crate::proved::slots_of::*;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::data::views_den;
use coral_spec::model::eval::{CodecEnv, Env};
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[allow(unused_imports)]
use vstd::view::View as _;

verus! {

/// The numbers of a row: the pool's shape and the kernel's constants, by their names in the text.
#[derive(Clone, Copy)]
pub struct KvSizes {
    /// Key and value heads.
    pub kv_heads: usize,
    /// Elements a head.
    pub head: usize,
    /// Positions a page.
    pub page: usize,
    /// Elements of a key or value row.
    pub kv: usize,
    /// Bytes of a page.
    pub page_bytes: usize,
    /// The first byte of the keys in a page.
    pub k_at: usize,
    /// The first byte of the values in a page.
    pub v_at: usize,
    /// Table entries a request.
    pub table_row: usize,
    /// The most requests that a table holds.
    pub max_slots: usize,
    /// The most pages of the pool.
    pub max_pages: usize,
    /// Elements from one row of values to the next.
    pub fused: usize,
}

/// The formats of the buffers.
#[derive(Clone, Copy)]
pub struct KvFormats {
    /// Of the keys and values.
    pub of: NumFormat,
    /// Of the slots.
    pub slot: NumFormat,
    /// Of the table, the lengths and the starts.
    pub word: NumFormat,
}

/// The buffers of the text.
#[derive(Clone, Copy)]
pub struct KvBuffers {
    /// The rows of keys.
    pub k: Buf,
    /// The rows of values.
    pub v: Buf,
    /// The pool.
    pub kv: Buf,
    /// The pool row of each row.
    pub slots: Buf,
    /// The pages of each request.
    pub table: Buf,
    /// The length of each request.
    pub lens: Buf,
    /// Where the rows of each request start.
    pub starts: Buf,
}

/// The counts of the text.
#[derive(Clone, Copy)]
pub struct KvCounts {
    /// The rows.
    pub tokens: LiveCount,
    /// The requests.
    pub requests: LiveCount,
    /// The pages of the pool.
    pub pages: LiveCount,
    /// The rows of the table.
    pub held: LiveCount,
}

/// The word of row `pt[0]` in `slots`.
spec fn slot_at(m: Mem, args: Args, pt: Point, slots: Buf) -> Option<int> {
    word_at(m, args, slots.ix, slots.format.word->0, Some(pt[0]))
}

/// The point `pt` is position `slots[t]` of the pool, for its page and place, and row `t` has one.
spec fn is_its_slot(m: Mem, args: Args, pt: Point, slots: Buf, page: int) -> bool {
    slot_at(m, args, pt, slots) matches Some(k) && 0 <= k && k == page * pt[3] + pt[4]
}

/// The view `v` stores element `e` of row `t` at the points `[t, 0, e, p, i]` where place `i` of
/// page `p` is the row's slot: at byte `page_bytes * p + at + width * (kv * i + e)` of the pool.
spec fn stores_row(v: View, x: KvBuffers, n: KvCounts, s: KvSizes, at: usize) -> bool {
    &&& v.rank == 5 && v.bounds.len() == 5 && v.cells.len() == 1 && v.write_units == v.cells
    &&& v.cells[0].buffer == BufferId(x.kv.ix.0 as nat) && v.cells[0].dtype.width
        == x.kv.format.bits / 8
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        n.tokens.val(m, args, pt) == eval_linear(args, pt, v.bounds[0])
    &&& forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, v.bounds[1]) == Some(1int)
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[2]) == Some(s.kv as int)
    &&& forall|m: Mem, args: Args, pt: Point| #[trigger]
        n.pages.val(m, args, pt) == eval_linear(args, pt, v.bounds[3])
    &&& forall|args: Args, pt: Point| #[trigger]
        eval_linear(args, pt, v.bounds[4]) == Some(s.page as int)
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 5 ==> #[trigger] eval_affine(m, args, pt, v.cells[0].offset) == Some(
            s.page_bytes * pt[3] + at + (x.kv.format.bits / 8) * (s.kv * pt[4] + pt[2]),
        )
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() == 5 ==> #[trigger] guards_hold(m, args, pt, v.guards) == is_its_slot(
            m,
            args,
            pt,
            x.slots,
            s.page as int,
        )
}

/// `S.PAGE_BYTES * p + at + size(F) * (S.KV * i + el)`
fn byte_of(x: KvBuffers, s: KvSizes, at: usize, (el, p, i): (Coord, Coord, Coord)) -> (r: Num)
    ensures
        r.ok() && el.place == 2 && p.place == 3 && i.place == 4 ==> forall|
            m: Mem,
            args: Args,
            pt: Point,
        |
            pt.len() == 5 ==> #[trigger] r.says(m, args, pt) == Some(
                s.page_bytes * pt[3] + at + (x.kv.format.bits / 8) * (s.kv * pt[4] + pt[2]),
            ),
{
    proof {
        reveal(always::<Num>);
    }
    let page = mul(s.page_bytes, p);
    let ghost g_page = page;
    let first = add(page, at);
    let ghost g_first = first;
    let row = mul(s.kv, i);
    let ghost g_row = row;
    let place = add(row, el);
    let ghost g_place = place;
    let wide = size(x.kv.format);
    let ghost g_wide = wide;
    let inside = mul(wide, place);
    let ghost g_inside = inside;
    let r = add(first, inside);
    proof {
        if r.ok() && el.place == 2 && p.place == 3 && i.place == 4 {
            let width = (x.kv.format.bits / 8) as int;
            assert forall|m: Mem, args: Args, pt: Point| pt.len() == 5 implies #[trigger] r.says(
                m,
                args,
                pt,
            ) == Some(s.page_bytes * pt[3] + at + width * (s.kv * pt[4] + pt[2])) by {
                assert(p.val(m, args, pt) == Some(pt[3]) && i.val(m, args, pt) == Some(pt[4]));
                assert(el.val(m, args, pt) == Some(pt[2]));
                assert(g_page.says(m, args, pt) == Some(s.page_bytes * pt[3]));
                assert(g_first.says(m, args, pt) == Some(s.page_bytes * pt[3] + at));
                assert(g_row.says(m, args, pt) == Some(s.kv * pt[4]));
                assert(g_place.says(m, args, pt) == Some(s.kv * pt[4] + pt[2]));
                assert(g_wide.val(m, args, pt) == Some(width));
                assert(g_inside.says(m, args, pt) == Some(width * (s.kv * pt[4] + pt[2])));
            }
        }
    }
    r
}

/// `live(0 <= slots[t])` and `only(slots[t] <= S.PAGE * p + i && S.PAGE * p + i <= slots[t])`
fn its_place(x: KvBuffers, s: KvSizes, (t, p, i): (Coord, Coord, Coord)) -> (r: (Cond, Cond))
    ensures
        r.0.ok() && r.1.ok() ==> r.0.guards().len() == 0 && r.1.guards().len() == 0,
        r.0.ok() && r.1.ok() && t.place == 0 && p.place == 3 && i.place == 4 ==> forall|
            m: Mem,
            args: Args,
            pt: Point,
        |
            pt.len() == 5 ==> #[trigger] guards_hold(m, args, pt, r.0.terms() + r.1.terms())
                == is_its_slot(m, args, pt, x.slots, s.page as int),
        r.0.ok() && t.place == 0 ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() > 0 ==> #[trigger] guards_hold(m, args, pt, r.0.terms()) == (slot_at(
                m,
                args,
                pt,
                x.slots,
            ) matches Some(k) && 0 <= k),
{
    let has = le(0i32, x.slots.at(t));
    let whole = mul(s.page, p);
    let ghost g_whole = whole;
    let spot = add(whole, i);
    let again = spot.again();
    let (word, same) = (x.slots.at(t), x.slots.at(t));
    let ghost (g_spot, g_again) = (spot, again);
    let not_over = le(word, spot);
    let not_under = le(again, same);
    let ghost (a, b) = (not_over, not_under);
    let its = and(not_over, not_under);
    proof {
        if has.ok() && t.place == 0 {
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() > 0 implies #[trigger] guards_hold(m, args, pt, has.terms()) == (slot_at(
                m,
                args,
                pt,
                x.slots,
            ) matches Some(k) && 0 <= k) by {
                assert(t.val(m, args, pt) == Some(pt[0]));
                assert(has.holds(m, args, pt) == guards_hold(m, args, pt, has.terms()));
            }
        }
    }
    proof {
        if has.ok() && its.ok() && t.place == 0 && p.place == 3 && i.place == 4 {
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 5 implies #[trigger] guards_hold(m, args, pt, has.terms() + its.terms())
                == is_its_slot(m, args, pt, x.slots, s.page as int) by {
                guards_joined(m, args, pt, has.terms(), its.terms());
                assert(p.val(m, args, pt) == Some(pt[3]) && i.val(m, args, pt) == Some(pt[4]));
                assert(t.val(m, args, pt) == Some(pt[0]));
                assert(g_whole.val(m, args, pt) == Some(s.page * pt[3]));
                assert(g_spot.says(m, args, pt) == Some(s.page * pt[3] + pt[4]));
                assert(g_again.val(m, args, pt) == g_spot.val(m, args, pt));
                assert(has.holds(m, args, pt) == guards_hold(m, args, pt, has.terms()));
                assert(its.holds(m, args, pt) == guards_hold(m, args, pt, its.terms()));
                assert(a.holds(m, args, pt) == (slot_at(m, args, pt, x.slots) matches Some(k) && k
                    <= s.page * pt[3] + pt[4]));
                assert(b.holds(m, args, pt) == (slot_at(m, args, pt, x.slots) matches Some(k)
                    && s.page * pt[3] + pt[4] <= k));
            }
        }
    }
    (has, its)
}

/// `k_cell` and `v_cell` of the text: the place of row `t` in its page, from byte `at` on.
fn cell(x: KvBuffers, n: KvCounts, s: KvSizes, at: usize) -> (r: ViewOf)
    ensures
        r.ok() ==> stores_row(r.view(true), x, n, s, at) && r.pins() == no_pin(),
        r.ok() ==> forall|m: Mem, args: Args, pt: Point|
            pt.len() > 0 ==> #[trigger] guards_hold(m, args, pt, r.lives()) == (slot_at(
                m,
                args,
                pt,
                x.slots,
            ) matches Some(k) && 0 <= k),
{
    proof {
        reveal(always::<i32>);
        reveal(always::<usize>);
    }
    let mut q = bounds();
    let t = q.below(n.tokens);
    let ghost b0 = q.bounds();
    let _ = q.below(1i32);
    let ghost b1 = q.bounds();
    let el = q.below(s.kv);
    let ghost b2 = q.bounds();
    let p = q.below(n.pages);
    let ghost b3 = q.bounds();
    let i = q.below(s.page);
    let ghost b4 = q.bounds();
    let offset = byte_of(x, s, at, (el, p, i));
    let ghost to = offset;
    let v = q.view(x.kv.byte(offset));
    let ghost whole = v;
    let (has, its) = its_place(x, s, (t, p, i));
    let ghost (c1, c2) = (has, its);
    let r = v.live(has).only(its);
    proof {
        if r.ok() {
            let w = r.view(true);
            assert(whole.ok() && c1.ok() && c2.ok());
            assert(w.bounds == b4 && w.cells =~= whole.view(false).cells);
            assert(b0.len() == 1 && b1.len() == 2 && b2.len() == 3 && b3.len() == 4 && b4.len()
                == 5);
            assert(b4[0] == b0[0] && b4[1] == b1[1] && b4[2] == b2[2] && b4[3] == b3[3]);
            says_so(1i32, 1, w.bounds[1]);
            says_so(s.kv, s.kv as int, w.bounds[2]);
            says_so(s.page, s.page as int, w.bounds[4]);
            assert forall|m: Mem, args: Args, pt: Point|
                pt.len() == 5 implies #[trigger] eval_affine(m, args, pt, w.cells[0].offset)
                == Some(
                s.page_bytes * pt[3] + at + (x.kv.format.bits / 8) * (s.kv * pt[4] + pt[2]),
            ) by {
                assert(to.val(m, args, pt) == eval_affine(m, args, pt, w.cells[0].offset));
                assert(to.says(m, args, pt) == to.val(m, args, pt));
            }
            assert(w.guards =~= c1.terms() + c2.terms());
            assert(r.lives() =~= c1.terms());
        }
    }
    r
}

/// `n`, which is always `k`, bounds a coordinate by `b`: so does `k`.
proof fn says_so<N: IntoNum>(n: N, k: int, b: Linear)
    requires
        always(n, k),
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            n.val(m, args, pt) == eval_linear(args, pt, b),
    ensures
        forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, b) == Some(k),
{
    reveal(always::<_>);
    assert forall|args: Args, pt: Point| #[trigger] eval_linear(args, pt, b) == Some(k) by {
        let m: Mem = arbitrary();
        assert(n.val(m, args, pt) == eval_linear(args, pt, b));
    }
}

/// `b` is the buffer `x` of the name `name`, with elements of `format`, for `usage`.
spec fn is_buffer(
    b: BufferSaid,
    x: Buf,
    name: &'static str,
    format: NumFormat,
    usage: Usage,
) -> bool {
    b.buffer == x && b.name == name && x.format == format && x.usage == usage
}

/// The buffers that the text says, behind nothing.
spec fn are_buffers(
    all: Seq<BufferSaid>,
    x: KvBuffers,
    n: KvCounts,
    s: KvSizes,
    f: KvFormats,
) -> bool {
    &&& all.len() == 7
    &&& is_buffer(all[0], x.k, "k", f.of, Usage::Read)
    &&& is_buffer(all[1], x.v, "v", f.of, Usage::Read)
    &&& is_buffer(all[2], x.kv, "kv", f.of, Usage::Pool)
    &&& is_buffer(all[3], x.slots, "slots", f.slot, Usage::Read)
    &&& is_buffer(all[4], x.table, "table", f.word, Usage::Fact)
    &&& is_buffer(all[5], x.lens, "lens", f.word, Usage::Fact)
    &&& is_buffer(all[6], x.starts, "starts", f.word, Usage::Fact)
    &&& x.k.rows == RowCount::Live(n.tokens) && x.k.len == Some(s.kv) && x.k.stride == s.kv
    &&& x.v.rows == RowCount::Live(n.tokens) && x.v.len == Some(s.kv) && x.v.stride == s.fused
    &&& x.slots.rows == RowCount::Live(n.tokens) && x.slots.len is None && x.slots.stride == 1
    &&& x.k.ix.0 == 0 && x.v.ix.0 == 1 && x.kv.ix.0 == 2 && x.slots.ix.0 == 3 && x.table.ix.0 == 4
        && x.lens.ix.0 == 5 && x.starts.ix.0 == 6
}

/// `x` is the only GPU.
spec fn one_gpu() -> OnGpu {
    OnGpu { this: 0, of: 1 }
}

/// On the only GPU a buffer's number is its place.
proof fn first_number(x: Buf, gpu: OnGpu)
    requires
        gpu == one_gpu(),
        x.ix.0 == x.place * gpu.of + gpu.this,
    ensures
        x.ix.0 == x.place,
{
    assert(x.place * 1 == x.place);
}

/// The buffers of the text that a launch is given.
fn declare_rows(b: &mut Builder, n: KvCounts, s: KvSizes, f: KvFormats) -> (x: (Buf, Buf, Buf, Buf))
    requires
        old(b).ok() ==> old(b).said().buffers.len() == 0 && old(b).said().gpu == one_gpu(),
    ensures
        final(b).ok() ==> old(b).ok() && ({
            let all = final(b).said().buffers;
            let (k, v, kv, slots) = x;
            &&& all.len() == 4 && is_buffer(all[0], k, "k", f.of, Usage::Read) && is_buffer(
                all[1],
                v,
                "v",
                f.of,
                Usage::Read,
            )
            &&& is_buffer(all[2], kv, "kv", f.of, Usage::Pool) && is_buffer(
                all[3],
                slots,
                "slots",
                f.slot,
                Usage::Read,
            )
            &&& k.rows == RowCount::Live(n.tokens) && k.len == Some(s.kv) && k.stride == s.kv
            &&& v.rows == RowCount::Live(n.tokens) && v.len == Some(s.kv) && v.stride == s.fused
            &&& slots.rows == RowCount::Live(n.tokens) && slots.len is None && slots.stride == 1
            &&& k.ix.0 == 0 && v.ix.0 == 1 && kv.ix.0 == 2 && slots.ix.0 == 3
            &&& final(b).said() == (Said { buffers: all, ..old(b).said() })
        }),
{
    proof {
        reveal(is_shape);
    }
    let (rows, wide) = (dim(n.tokens), dim(s.kv));
    let (of_k, of_v) = (vec![rows, wide], vec![rows, wide]);
    let ghost sizes = of_k@;
    proof {
        assert(sizes =~= seq![rows, wide]);
        assert(of_v@ =~= sizes);
        reveal_with_fuel(elements_of, 3);
        assert(elements_of(sizes, 2) == s.kv);
    }
    let k = Buf::input(b, "k", f.of, of_k);
    let ghost b1 = *b;
    let v = Buf::input_apart(b, "v", f.of, of_v, s.fused);
    let ghost b2 = *b;
    let kv = Buf::pool(b, "kv", f.of, n.pages);
    let ghost b3 = *b;
    let one = vec![dim(n.tokens)];
    assert(one@ =~= seq![RowCount::Live(n.tokens)]);
    let slots = Buf::input(b, "slots", f.slot, one);
    proof {
        if b.ok() {
            assert(b1.ok() && b2.ok() && b3.ok());
            assert(b1.said().buffers.len() == 1 && b2.said().buffers.len() == 2
                && b3.said().buffers.len() == 3);
            let all = b.said().buffers;
            assert(all[0] == b1.said().buffers[0] && all[1] == b2.said().buffers[1] && all[2]
                == b3.said().buffers[2]);
            let one = one_gpu();
            assert(b1.said().gpu == one && b2.said().gpu == one && b3.said().gpu == one);
            first_number(k, one);
            first_number(v, one);
            first_number(kv, one);
            first_number(slots, one);
        }
    }
    (k, v, kv, slots)
}

/// Those that facts alone name, behind four others.
fn declare_tables(b: &mut Builder, n: KvCounts, s: KvSizes, f: KvFormats) -> (x: (Buf, Buf, Buf))
    requires
        old(b).ok() ==> old(b).said().buffers.len() == 4 && old(b).said().gpu == one_gpu(),
    ensures
        final(b).ok() ==> old(b).ok() && ({
            let all = final(b).said().buffers;
            let (table, lens, starts) = x;
            &&& all.len() == 7 && forall|i: int|
                0 <= i < 4 ==> #[trigger] all[i] == old(b).said().buffers[i]
            &&& is_buffer(all[4], table, "table", f.word, Usage::Fact) && is_buffer(
                all[5],
                lens,
                "lens",
                f.word,
                Usage::Fact,
            ) && is_buffer(all[6], starts, "starts", f.word, Usage::Fact)
            &&& table.ix.0 == 4 && lens.ix.0 == 5 && starts.ix.0 == 6
            &&& final(b).said() == (Said { buffers: all, ..old(b).said() })
        }),
{
    let table = Buf::table(
        b,
        "table",
        f.word,
        rows_of(n.requests.size(), n.held, s.max_slots),
        s.table_row,
    );
    let ghost b5 = *b;
    let lens = Buf::facts(b, "lens", f.word, vec![dim(n.requests.size())]);
    let ghost b6 = *b;
    let starts = Buf::facts(b, "starts", f.word, vec![dim(add(n.requests.size(), 1i32))]);
    proof {
        if b.ok() {
            assert(b5.ok() && b6.ok());
            assert(b5.said().buffers.len() == 5 && b6.said().buffers.len() == 6);
            let all = b.said().buffers;
            assert(all[4] == b5.said().buffers[4] && all[5] == b6.said().buffers[5]);
            let one = one_gpu();
            assert(b5.said().gpu == one && b6.said().gpu == one);
            first_number(table, one);
            first_number(lens, one);
            first_number(starts, one);
        }
    }
    (table, lens, starts)
}

/// The buffers of the text.
fn declare(b: &mut Builder, n: KvCounts, s: KvSizes, f: KvFormats) -> (x: KvBuffers)
    requires
        old(b).ok() ==> old(b).said().buffers.len() == 0 && old(b).said().gpu == one_gpu(),
    ensures
        final(b).ok() ==> old(b).ok() && are_buffers(final(b).said().buffers, x, n, s, f)
            && final(b).said() == (Said { buffers: final(b).said().buffers, ..old(b).said() }),
{
    let (k, v, kv, slots) = declare_rows(b, n, s, f);
    let (table, lens, starts) = declare_tables(b, n, s, f);
    KvBuffers { k, v, kv, slots, table, lens, starts }
}

/// What the launch reads: the rows of keys and of values, and the slots, each whole.
spec fn reads_whole(all: Seq<View>, x: KvBuffers) -> bool {
    all.len() == 3 && shows_all(all[0], x.k) && shows_all(all[1], x.v) && shows_all(all[2], x.slots)
}

/// The affine `a` is the number `k` at every point.
#[verifier::opaque]
spec fn is_always(a: Affine, k: int) -> bool {
    forall|m: Mem, args: Args, pt: Point| #[trigger] eval_affine(m, args, pt, a) == Some(k)
}

/// What a parameter of the kernel gets.
#[allow(clippy::large_enum_variant, reason = "a ghost value: it is never stored")]
ghost enum Gets {
    /// A pointer into the buffer, so many bytes from its start.
    At(Buf, int),
    /// The number.
    Count(int),
    /// Something that the claim does not say.
    Unsaid,
}

/// The launch's lines that point to a buffer: the parameter's name, and what it gets.
spec fn pointers(x: KvBuffers, s: KvSizes) -> Seq<(Seq<char>, Gets)> {
    seq![
        ("key"@, Gets::At(x.k, 0)),
        ("value"@, Gets::At(x.v, 0)),
        ("key_cache"@, Gets::At(x.kv, s.k_at as int)),
        ("value_cache"@, Gets::At(x.kv, s.v_at as int)),
        ("slot_mapping"@, Gets::At(x.slots, 0)),
    ]
}

/// The other lines.
spec fn numbers(s: KvSizes) -> Seq<(Seq<char>, Gets)> {
    seq![
        ("block_stride"@, Gets::Unsaid),
        ("page_stride"@, Gets::Count(s.kv as int)),
        ("head_stride"@, Gets::Count(s.head as int)),
        ("key_stride"@, Gets::Count(s.kv as int)),
        ("value_stride"@, Gets::Count(s.fused as int)),
        ("num_heads"@, Gets::Count(s.kv_heads as int)),
        ("head_size"@, Gets::Count(s.head as int)),
        ("block_size"@, Gets::Count(s.page as int)),
        ("k_scale"@, Gets::Unsaid),
        ("v_scale"@, Gets::Unsaid),
        ("kv_scale_stride"@, Gets::Unsaid),
    ]
}

/// All of them.
spec fn arguments(x: KvBuffers, s: KvSizes) -> Seq<(Seq<char>, Gets)> {
    pointers(x, s) + numbers(s)
}

/// The argument `a` is what `w` says.
spec fn is_arg(a: ArgSlot, w: Gets) -> bool {
    match w {
        Gets::At(x, n) => a matches ArgSlot::Ptr { buffer, offset } && buffer == BufferId(
            x.ix.0 as nat,
        ) && is_always(offset, n),
        Gets::Count(n) => a matches ArgSlot::Scalar { value, .. } && is_always(value, n),
        Gets::Unsaid => true,
    }
}

/// The arguments of the kernel, by the names of its parameters.
spec fn gets(build: LaunchBuild, given: Seq<ArgSlot>, x: KvBuffers, s: KvSizes) -> bool {
    &&& given.len() == build.params@.len()
    &&& forall|i: int, j: int|
        0 <= i < given.len() && 0 <= j < arguments(x, s).len() && !(build.params@[i].takes is Null)
            && (#[trigger] build.params@[i]).name@ == (#[trigger] arguments(x, s)[j]).0 ==> is_arg(
            given[i],
            arguments(x, s)[j].1,
        )
}

/// No view on a slot's line was refused.
spec fn all_views_fine(all: Seq<NamedSlot>) -> bool {
    forall|j: int| 0 <= j < all.len() ==> (#[trigger] all[j]).given().views_fine()
}

/// What stands behind a name is what `w` says, unless it was refused.
spec fn is_slot(a: SlotArg, w: Gets) -> bool {
    !(a is Fields) && (a.fine() ==> match w {
        Gets::At(x, n) => !holds_nothing(x) && (a matches SlotArg::Pointer(b, m) && b == x
            && is_always(m.sum(), n)),
        Gets::Count(n) => a matches SlotArg::Number(m) && is_always(m.sum(), n),
        Gets::Unsaid => true,
    })
}

/// The slot `a` is the line `w`.
spec fn is_line(a: NamedSlot, w: (Seq<char>, Gets)) -> bool {
    a.name() == w.0 && is_slot(a.given().arg(), w.1)
}

/// The slots are the first lines of `t`.
#[verifier::opaque]
spec fn are_lines(all: Seq<NamedSlot>, t: Seq<(Seq<char>, Gets)>) -> bool {
    all.len() <= t.len() && forall|j: int| 0 <= j < all.len() ==> is_line(#[trigger] all[j], t[j])
}

/// No slot is a struct or has a view on its line.
#[verifier::opaque]
spec fn are_bare(all: Seq<NamedSlot>) -> bool {
    forall|j: int| 0 <= j < all.len() ==> is_bare((#[trigger] all[j]).given())
}

/// Nothing yet.
fn no_slots() -> (r: Vec<NamedSlot>)
    ensures
        r@ == Seq::<NamedSlot>::empty(),
        are_bare(r@) && forall|t: Seq<(Seq<char>, Gets)>| #[trigger] are_lines(r@, t),
{
    proof {
        reveal(are_lines);
        reveal(are_bare);
    }
    Vec::new()
}

/// One line more, the next of `t`.
fn put(r: &mut Vec<NamedSlot>, a: NamedSlot, Ghost(t): Ghost<Seq<(Seq<char>, Gets)>>)
    ensures
        final(r)@ == old(r)@.push(a),
        are_bare(old(r)@) && is_bare(a.given()) ==> are_bare(final(r)@),
        are_lines(old(r)@, t) && old(r)@.len() < t.len() && is_line(a, t[old(r)@.len() as int])
            ==> are_lines(final(r)@, t),
{
    proof {
        reveal(are_lines);
        reveal(are_bare);
    }
    r.push(a);
}

/// `&x` is the start of `x`, and the launch reads it whole.
proof fn seen_whole(x: Buf, g: SlotGiven)
    requires
        !holds_nothing(x),
        exists|b: Buf, v: ViewOf| #[trigger]
            x.shows(b, v) && g.points(b, shown_of(b, v), Seq::empty()) && (g.views_fine()
                && !holds_nothing(b) ==> v.ok()),
    ensures
        is_slot(g.arg(), Gets::At(x, 0)),
        g.views(true) == Seq::<View>::empty(),
        g.views(false).len() == 1,
        g.views_fine() ==> shows_all(g.views(false)[0], x),
{
    let (b, v) = choose|b: Buf, v: ViewOf| #[trigger]
        x.shows(b, v) && g.points(b, shown_of(b, v), Seq::empty()) && (g.views_fine()
            && !holds_nothing(b) ==> v.ok());
    assert(b == x);
    assert(cores(Seq::empty(), true) =~= Seq::<View>::empty());
    assert(cores(seq![v], false) =~= seq![v.view(false)]);
    if g.arg().fine() {
        reveal(always::<i32>);
        stands_for_constant(0i32, g.arg()->Pointer_1.sum(), 0);
    }
}

/// Slots from `n` on without a view add none.
proof fn views_of_first(all: Seq<NamedSlot>, n: int, written: bool)
    requires
        0 <= n <= all.len(),
        forall|j: int|
            n <= j < all.len() ==> (#[trigger] all[j]).given().views(written) == Seq::<
                View,
            >::empty(),
    ensures
        views_beside(all, written) == views_beside(all.take(n), written),
    decreases all.len() - n,
{
    if n < all.len() {
        let less = all.drop_last();
        assert(all.last() == all[all.len() - 1]);
        assert forall|j: int| n <= j < less.len() implies (#[trigger] less[j]).given().views(
            written,
        ) == Seq::<View>::empty() by {
            assert(less[j] == all[j]);
        }
        views_of_first(less, n, written);
        assert(less.take(n) =~= all.take(n));
        assert(views_beside(less, written) + Seq::<View>::empty() =~= views_beside(less, written));
    } else {
        assert(all.take(n) =~= all);
    }
}

/// `name: &x`
fn whole_slot(name: &'static str, x: Buf) -> (r: NamedSlot)
    ensures
        r.name() == name@,
        !holds_nothing(x) ==> {
            &&& is_slot(r.given().arg(), Gets::At(x, 0))
            &&& r.given().views(true) == Seq::<View>::empty() && r.given().views(false).len() == 1
            &&& r.given().views_fine() ==> shows_all(r.given().views(false)[0], x)
        },
{
    let r = slot(name, seen(x));
    proof {
        if !holds_nothing(x) {
            seen_whole(x, r.given());
        }
    }
    r
}

/// The buffers of the launch hold something.
spec fn are_there(x: KvBuffers) -> bool {
    !holds_nothing(x.k) && !holds_nothing(x.v) && !holds_nothing(x.kv) && !holds_nothing(x.slots)
}

/// It is no struct, and no view stands on its line.
spec fn is_bare(g: SlotGiven) -> bool {
    !(g.arg() is Fields) && g.views(true) == Seq::<View>::empty() && g.views(false) == Seq::<
        View,
    >::empty()
}

/// Without a view none was refused.
proof fn no_views(g: SlotGiven)
    requires
        g.views(false) == Seq::<View>::empty(),
        g.views(true) == Seq::<View>::empty(),
    ensures
        g.views_fine(),
{
    reveal(all_fine);
    assert(g.views(false).len() == g.reads@.len());
    assert(g.views(true).len() == g.writes@.len());
}

/// What `x + at` is, from what `plus_bytes` promises.
proof fn points_inside(x: Buf, at: usize, g: SlotGiven)
    requires
        exists|h: SlotGiven| #[trigger]
            x.gives(h) && g.views(false) == h.views(false) && g.views(true) == h.views(true) && (
            g.fine() ==> is_further(h, at, g)),
        !(g.arg() is Fields),
    ensures
        !holds_nothing(x) ==> is_slot(g.arg(), Gets::At(x, at as int)),
        is_bare(g),
{
    reveal(stands_for::<i32>);
    reveal(stands_for::<usize>);
    reveal(is_sum::<usize>);
    let from = choose|h: SlotGiven| #[trigger]
        x.gives(h) && g.views(false) == h.views(false) && g.views(true) == h.views(true) && (
        g.fine() ==> is_further(h, at, g));
    let n = choose|n: Num|
        (n.ok() ==> stands_for(0i32, n.sum())) && #[trigger] from.is_alone(SlotArg::Pointer(x, n));
    assert(from.is_alone(SlotArg::Pointer(x, n)));
    no_views(g);
    if g.arg().fine() {
        assert(g.fine());
        let k = g.arg()->Pointer_1;
        assert(is_further(from, at, g));
        assert(is_sum(n, at, k));
        assert forall|m: Mem, args: Args, pt: Point| #[trigger]
            eval_affine(m, args, pt, k.sum()) == at.val(m, args, pt) by {
            assert(k.says(m, args, pt) == plus(n.says(m, args, pt), at.val(m, args, pt)));
            assert(eval_affine(m, args, pt, n.sum()) == 0i32.val(m, args, pt));
        }
        reveal(always::<usize>);
        stands_for_constant(at, k.sum(), at as int);
    }
}

/// `name: x + at`
fn inside_slot(name: &'static str, x: Buf, at: usize) -> (r: NamedSlot)
    ensures
        r.name() == name@,
        !holds_nothing(x) ==> is_slot(r.given().arg(), Gets::At(x, at as int)),
        is_bare(r.given()),
{
    let g = plus_bytes(x, at);
    let r = slot(name, g);
    proof {
        assert(r.given() == g);
        points_inside(x, at, g);
    }
    r
}

/// `name: n`
fn number_slot(name: &'static str, n: usize) -> (r: NamedSlot)
    ensures
        r.name() == name@,
        is_slot(r.given().arg(), Gets::Count(n as int)),
        is_bare(r.given()),
{
    let r = slot(name, n);
    proof {
        if r.given().arg().fine() {
            reveal(always::<usize>);
            stands_for_constant(n, r.given().arg()->Number_0.sum(), n as int);
        }
    }
    r
}

/// `name: NULL`, and the slots whose numbers the statement leaves out.
fn other_slot<X: IntoGiven>(name: &'static str, x: X) -> (r: NamedSlot)
    requires
        forall|g: SlotGiven| #[trigger] x.gives(g) ==> is_bare(g),
    ensures
        r.name() == name@,
        is_bare(r.given()),
{
    slot(name, x)
}

/// The slots of the launch that point to a buffer.
fn pointers_of_launch(x: KvBuffers, s: KvSizes) -> (r: Vec<NamedSlot>)
    ensures
        r@.len() == 5,
        are_there(x) ==> {
            &&& are_lines(r@, pointers(x, s))
            &&& views_beside(r@, true) == Seq::<View>::empty()
            &&& all_views_fine(r@) ==> reads_whole(views_beside(r@, false), x)
        },
{
    let k = whole_slot("key", x.k);
    let v = whole_slot("value", x.v);
    let to_k = inside_slot("key_cache", x.kv, s.k_at);
    let to_v = inside_slot("value_cache", x.kv, s.v_at);
    let at = whole_slot("slot_mapping", x.slots);
    let ghost t = pointers(x, s);
    let mut r = no_slots();
    put(&mut r, k, Ghost(t));
    put(&mut r, v, Ghost(t));
    put(&mut r, to_k, Ghost(t));
    put(&mut r, to_v, Ghost(t));
    put(&mut r, at, Ghost(t));
    proof {
        if are_there(x) {
            let all = r@;
            assert(all[0] == k && all[1] == v && all[2] == to_k && all[3] == to_v && all[4] == at);
            views_of_first(all, 0, true);
            assert(all.take(0).len() == 0);
            views_of_five(all, false);
            assert(views_beside(all, false) =~= k.given().views(false) + v.given().views(false)
                + at.given().views(false));
        }
    }
    r
}

/// The views on five slots' lines, one after the other.
proof fn views_of_five(all: Seq<NamedSlot>, written: bool)
    requires
        all.len() == 5,
    ensures
        views_beside(all, written) == all[0].given().views(written) + all[1].given().views(written)
            + all[2].given().views(written) + all[3].given().views(written) + all[4].given().views(
            written,
        ),
{
    let (a, b, c, d) = (all.drop_last(), all.take(3), all.take(2), all.take(1));
    assert(a.drop_last() =~= b && b.drop_last() =~= c && c.drop_last() =~= d && d.drop_last()
        =~= all.take(0));
    assert(a.last() == all[3] && b.last() == all[2] && c.last() == all[1] && d.last() == all[0]
        && all.last() == all[4]);
    assert(views_beside(all.take(0), written) == Seq::<View>::empty());
    assert(views_beside(d, written) == views_beside(d.drop_last(), written)
        + d.last().given().views(written));
    assert(views_beside(d, written) =~= all[0].given().views(written));
    assert(views_beside(c, written) == views_beside(c.drop_last(), written)
        + c.last().given().views(written));
    assert(views_beside(b, written) == views_beside(b.drop_last(), written)
        + b.last().given().views(written));
    assert(views_beside(a, written) == views_beside(a.drop_last(), written)
        + a.last().given().views(written));
    assert(views_beside(all, written) == views_beside(all.drop_last(), written)
        + all.last().given().views(written));
}

/// The other slots of the launch: numbers, and two that take nothing.
fn numbers_of_launch(s: KvSizes, f: KvFormats) -> (r: Vec<NamedSlot>)
    ensures
        r@.len() == 11 && are_bare(r@) && are_lines(r@, numbers(s)),
{
    let ghost t = numbers(s);
    let mut r = no_slots();
    put(&mut r, other_slot("block_stride", div(s.page_bytes, size(f.of))), Ghost(t));
    put(&mut r, number_slot("page_stride", s.kv), Ghost(t));
    put(&mut r, number_slot("head_stride", s.head), Ghost(t));
    put(&mut r, number_slot("key_stride", s.kv), Ghost(t));
    put(&mut r, number_slot("value_stride", s.fused), Ghost(t));
    put(&mut r, number_slot("num_heads", s.kv_heads), Ghost(t));
    put(&mut r, number_slot("head_size", s.head), Ghost(t));
    put(&mut r, number_slot("block_size", s.page), Ghost(t));
    put(&mut r, other_slot("k_scale", null()), Ghost(t));
    put(&mut r, other_slot("v_scale", null()), Ghost(t));
    put(&mut r, other_slot("kv_scale_stride", 0i32), Ghost(t));
    r
}

/// The slots of the launch, by their names.
fn slots_of_launch(x: KvBuffers, s: KvSizes, f: KvFormats) -> (r: Vec<NamedSlot>)
    ensures
        are_there(x) ==> {
            &&& all_views_fine(r@) ==> reads_whole(views_beside(r@, false), x)
            &&& views_beside(r@, true) == Seq::<View>::empty()
            &&& r@.len() == 16 && are_lines(r@, arguments(x, s))
        },
{
    let mut r = pointers_of_launch(x, s);
    let ghost first = r@;
    let mut more = numbers_of_launch(s, f);
    let ghost second = more@;
    r.append(&mut more);
    proof {
        if are_there(x) {
            let all = r@;
            reveal(are_lines);
            reveal(are_bare);
            assert(all.take(5) =~= first);
            assert forall|j: int| 0 <= j < 5 implies #[trigger] all[j] == first[j] by {}
            assert forall|j: int| 5 <= j < 16 implies #[trigger] all[j] == second[j - 5] by {}
            views_of_first(all, 5, true);
            views_of_first(all, 5, false);
            if all_views_fine(all) {
                assert forall|j: int| 0 <= j < first.len() implies (
                #[trigger] first[j]).given().views_fine() by {
                    assert(all[j].given().views_fine());
                }
            }
        }
    }
    r
}

/// None of the slots gives a struct, so the words given are the slots' own.
proof fn words_are_slots(all: Seq<NamedSlot>)
    requires
        forall|j: int| 0 <= j < all.len() ==> !((#[trigger] all[j]).given().arg() is Fields),
    ensures
        words_given(all).len() == all.len(),
        forall|j: int|
            0 <= j < all.len() ==> #[trigger] words_given(all)[j] == (
                all[j].name(),
                all[j].given().arg(),
            ),
    decreases all.len(),
{
    if all.len() > 0 {
        let less = all.drop_last();
        assert forall|j: int| 0 <= j < less.len() implies !((
        #[trigger] less[j]).given().arg() is Fields) by {
            assert(less[j] == all[j]);
        }
        words_are_slots(less);
        assert(all.last() == all[all.len() - 1]);
        assert forall|j: int| 0 <= j < all.len() implies #[trigger] words_given(all)[j] == (
            all[j].name(),
            all[j].given().arg(),
        ) by {
            if j < less.len() {
                assert(words_given(less)[j] == (less[j].name(), less[j].given().arg()));
            }
        }
    }
}

/// The parameter `p` gets what the slot `j`, which has its name, gives.
proof fn gets_slot(all: Seq<NamedSlot>, build: LaunchBuild, j: int, i: int)
    requires
        forall|j: int| 0 <= j < all.len() ==> !((#[trigger] all[j]).given().arg() is Fields),
        all_given(words_given(all), build),
        0 <= j < all.len() && 0 <= i < build.params@.len(),
        !(build.params@[i].takes is Null),
        all[j].name() == build.params@[i].name@,
    ensures
        given_to(words_given(all), build.params@[i]) == all[j].given().arg().core(
            build.params@[i].takes,
        ),
        suits(all[j].given().arg(), build.params@[i]),
{
    reveal(all_given);
    reveal(is_given);
    words_are_slots(all);
    let (words, p) = (words_given(all), build.params@[i]);
    assert(is_given(words, p));
    assert(words[j] == (all[j].name(), all[j].given().arg()));
    assert(is_word(words, p.name@, j));
}

/// A number that fits a parameter was not refused.
proof fn fits_is_fine(n: Num, p: BuildParam)
    requires
        fits(n, p),
    ensures
        n.ok(),
{
    reveal(fits);
    reveal(always::<_>);
}

/// What suits a parameter was not refused.
proof fn suits_is_fine(a: SlotArg, p: BuildParam)
    requires
        suits(a, p),
    ensures
        a.fine(),
{
    reveal(suits);
    match a {
        SlotArg::Pointer(_, n) | SlotArg::As(_, n) | SlotArg::Map(_, n, _) => {
            if !(p.takes is Null) {
                fits_is_fine(n, p);
            }
        },
        SlotArg::Number(n) => {
            fits_is_fine(n, p);
        },
        _ => {},
    }
}

/// A slot that is what `w` says gives the core an argument that is.
proof fn is_core_arg(a: SlotArg, p: BuildParam, w: Gets)
    requires
        suits(a, p),
        is_slot(a, w),
    ensures
        is_arg(a.core(p.takes), w),
{
    suits_is_fine(a, p);
}

/// `n` stands for the constant `k` at every point.
proof fn stands_for_constant<N: IntoNum>(n: N, a: Affine, k: int)
    requires
        stands_for(n, a),
        always(n, k),
    ensures
        is_always(a, k),
{
    reveal(is_always);
    reveal(stands_for::<_>);
    reveal(always::<_>);
    assert forall|w: Mem, args: Args, pt: Point| #[trigger]
        eval_affine(w, args, pt, a) == Some(k) by {
        assert(eval_affine(w, args, pt, a) == n.val(w, args, pt));
    }
}

/// What the slots of the launch give, the parameters of the kernel get.
proof fn all_get(all: Seq<NamedSlot>, build: LaunchBuild, x: KvBuffers, s: KvSizes)
    requires
        all.len() == 16 && are_lines(all, arguments(x, s)),
        all_given(words_given(all), build),
    ensures
        gets(build, build.params@.map_values(|p: BuildParam| given_to(words_given(all), p)), x, s),
{
    reveal(are_lines);
    let given = build.params@.map_values(|p: BuildParam| given_to(words_given(all), p));
    let t = arguments(x, s);
    assert forall|i: int, j: int|
        0 <= i < given.len() && 0 <= j < t.len() && !(build.params@[i].takes is Null) && (
        #[trigger] build.params@[i]).name@ == (#[trigger] t[j]).0 implies is_arg(
        given[i],
        t[j].1,
    ) by {
        assert(is_line(all[j], t[j]));
        gets_slot(all, build, j, i);
        is_core_arg(all[j].given().arg(), build.params@[i], t[j].1);
    }
}

/// The one launch of the text: over a block a row, each parameter given what its name says, the
/// keys, the values and the slots read whole, and nothing written beside a slot.
spec fn is_launch(
    e: AtomicEvent,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    s: KvSizes,
) -> bool {
    &&& e.launches.len() == 1 && e.launches[0].rank == RankId(0) && e.launches[0].grid.len() == 3
        && stands_for(n.tokens.size, e.launches[0].grid[0])
    &&& gets(build, e.launches[0].slots, x, s)
    &&& reads_whole(e.reads, x)
    &&& e.preds == Seq::<EventId>::empty()
}

/// The launch of the text.
fn launch(
    b: &mut Builder,
    build: &LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    s: KvSizes,
    f: KvFormats,
) -> (l: LaunchRef)
    requires
        old(b).ok() ==> old(b).said().gpu == one_gpu() && !(x.k.usage is Scratch) && !(
        x.v.usage is Scratch) && !(x.slots.usage is Scratch) && !(x.kv.usage is Scratch),
    ensures
        l.event == old(b).said().contract.events.len(),
        final(b).ok() ==> old(b).ok() && ({
            let e = final(b).said().contract.events.last();
            &&& is_launch(e, *build, x, n, s)
            &&& e.writes == Seq::<View>::empty()
            &&& e.int_pre == Seq::<MemAssert>::empty() && e.int_post == Seq::<MemAssert>::empty()
            &&& final(b).said() == (Said {
                contract: KernelContract {
                    events: old(b).said().contract.events.push(e),
                    ..old(b).said().contract
                },
                builds: old(b).said().builds.push(build.entry),
                masks: old(b).said().masks || build.masks,
                ..old(b).said()
            })
        }),
{
    let slots = slots_of_launch(x, s, f);
    let ghost all = slots@;
    let mut grid: Vec<Num> = Vec::new();
    grid.push(num_of(n.tokens.size()));
    let ghost size = grid@[0];
    let ghost sizes = grid@;
    let l = b.launch(grid, build, slots);
    proof {
        if b.ok() {
            assert(are_there(x));
            assert(all_views_fine(all));
            all_get(all, *build, x, s);
            let e = b.said().contract.events.last();
            assert(e == event_of(old(b).said().gpu, sizes, *build, all));
            assert(sizes[0] == size && size.ok());
            assert(e.launches.len() == 1 && e.launches[0].grid.len() == 3);
            assert(e.launches[0].grid[0] == size.sum());
            assert(gets(*build, e.launches[0].slots, x, s));
            assert(reads_whole(e.reads, x));
        }
    }
    l
}

/// What the text says beside the shape of the pool.
#[derive(Clone, Copy)]
pub struct KvText {
    /// The pool's shape and the kernel's constants.
    pub s: KvSizes,
    /// Positions of the longest request.
    pub longest: usize,
    /// The width of the model.
    pub hidden: usize,
    /// The values of a head that are turned.
    pub turned: usize,
    /// The keys are turned ones and others, joined head by head.
    pub joined: bool,
}

/// The buffers that the facts about the slots read.
spec fn tables_of(x: KvBuffers) -> StepTables {
    StepTables { slots: x.slots, table: x.table, lens: x.lens, starts: x.starts }
}

/// The sizes that they go by.
spec fn pool_of(z: KvText) -> PoolSizes {
    PoolSizes { page: z.s.page, table_row: z.s.table_row, longest: z.longest, most: z.s.max_slots }
}

/// The plan gives each live count.
spec fn knows_counts(n: KvCounts, args: Args) -> bool {
    is_known(n.tokens, args) && is_known(n.requests, args) && is_known(n.pages, args)
}

/// The number that the plan gives for `n` lies between its least and its captured size.
spec fn is_within(n: LiveCount, args: Args) -> bool {
    n.least <= count(n, args) <= n.size
}

/// **What has to be true before the launch starts**: the slots are right (`slots_fit`), each live
/// count is in its range, and the pool is no larger than the most that the kernel's distances
/// reach.
spec fn may_start(m: Mem, args: Args, x: KvBuffers, n: KvCounts, z: KvText) -> bool {
    &&& slots_fit(m, args, tables_of(x), pool_of(z), n.tokens, n.requests, n.pages)
    &&& is_within(n.tokens, args) && is_within(n.requests, args) && is_within(n.pages, args)
    &&& n.pages.size <= z.s.max_pages
}

/// The input shows the live rows of `x`, one value an item.
spec fn is_rows(p: Port, x: Buf) -> bool {
    &&& shows_live(p.view, x) && stands_for(1i32, p.members)
    &&& p.zero == Seq::<Affine>::empty() && p.mirror is None && p.pin == no_pin()
}

/// The output stores the value of input `of` as `stores_row` says, for the rows whose slot is 0 or
/// more.
spec fn is_stored(o: Output, x: KvBuffers, n: KvCounts, s: KvSizes, at: usize, of: nat) -> bool {
    &&& stores_row(o.view, x, n, s, at) && o.source == Operand::Input(of) && o.pin == no_pin()
    &&& forall|m: Mem, args: Args, pt: Point|
        pt.len() > 0 ==> #[trigger] guards_hold(m, args, pt, o.live) == (slot_at(
            m,
            args,
            pt,
            x.slots,
        ) matches Some(k) && 0 <= k)
}

/// The operation keeps its value in state, under this name and with these words.
spec fn is_store(o: OpSaid, name: Seq<char>, words: Seq<int>) -> bool {
    &&& o.does == OpDoes::Store(1) && o.name@ == name && o.words@.len() == words.len()
    &&& forall|i: int|
        0 <= i < words.len() ==> (#[trigger] o.words@[i] matches Some(k) && k == words[i])
}

/// The operation whose value is the keys that are stored.
spec fn is_key_store(o: OpSaid, z: KvText, f: KvFormats) -> bool {
    if z.joined {
        is_store(
            o,
            "coral/concat"@,
            seq![z.s.kv_heads as int, z.turned as int, z.s.head - z.turned],
        )
    } else {
        f.of.code matches Some(code) && is_store(
            o,
            "coral/rotate"@,
            seq![1, z.s.kv_heads as int, z.s.head as int, code as int],
        )
    }
}

/// The operation whose value is the values that are stored.
spec fn is_value_store(o: OpSaid, z: KvText, f: KvFormats) -> bool {
    f.of.code matches Some(code) && is_store(
        o,
        "coral/matmul"@,
        seq![1, z.s.kv as int, z.hidden as int, code as int],
    )
}

/// The live counts of the header, and the number of rows that the table has.
fn counts(b: &mut Builder) -> (n: KvCounts)
    requires
        old(b).said().lives.len() == 0,
    ensures
        final(b).ok() ==> old(b).ok() && final(b).said() == (Said {
            params: final(b).said().params,
            lives: seq![n.tokens, n.requests, n.pages],
            names: final(b).said().names,
            ..old(b).said()
        }) && n.tokens.least == 0 && n.requests.least == 0 && n.pages.least == 1,
{
    let tokens = b.live("tokens", "ROWS", 0);
    let requests = b.live("requests", "REQS", 0);
    let pages = b.live("pages", "PAGES", 1);
    let held = b.param("slots");
    assert(b.said().lives =~= seq![tokens, requests, pages]);
    KvCounts { tokens, requests, pages, held }
}

/// What is done to the one launch of a contract is done to its one event.
proof fn at_the_one(s: Said, l: Seq<LaunchRef>, g: spec_fn(AtomicEvent) -> AtomicEvent)
    requires
        s.contract.events.len() == 1,
        l.len() == 1 && l[0].event == 0,
    ensures
        at(s, l, g) == (Said {
            contract: KernelContract { events: seq![g(s.contract.events[0])], ..s.contract },
            ..s
        }),
{
    reveal(at);
    assert(at(s, l, g).contract.events =~= seq![g(s.contract.events[0])]);
}

/// `f` are the facts about the slots.
spec fn asks_slots(f: Seq<MemAssert>, x: KvBuffers, n: KvCounts, z: KvText) -> bool {
    forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
        knows_counts(n, args) ==> #[trigger] all_hold(cx, m, args, names, env, f) == slots_fit(
            m,
            args,
            tables_of(x),
            pool_of(z),
            n.tokens,
            n.requests,
            n.pages,
        )
}

/// The two views that the launch writes.
fn writes_rows(b: &mut Builder, l: LaunchRef, x: KvBuffers, n: KvCounts, z: KvText)
    requires
        old(b).ok() ==> old(b).said().contract.events.len() == 1 && l.event == 0 && old(
            b,
        ).said().contract.events[0].writes == Seq::<View>::empty(),
    ensures
        final(b).ok() ==> old(b).ok() && ({
            let (e, was) = (final(b).said().contract.events[0], old(b).said().contract.events[0]);
            &&& e == (AtomicEvent { writes: e.writes, ..was })
            &&& e.writes.len() == 2 && stores_row(e.writes[0], x, n, z.s, z.s.k_at) && stores_row(
                e.writes[1],
                x,
                n,
                z.s,
                z.s.v_at,
            )
            &&& final(b).said() == (Said {
                contract: KernelContract { events: seq![e], ..old(b).said().contract },
                ..old(b).said()
            })
        }),
{
    let ghost s1 = b.said();
    let key = cell(x, n, z.s, z.s.k_at);
    let ghost c1 = key;
    b.writes_at(l, key);
    let ghost s2 = b.said();
    let ghost ok2 = b.ok();
    let value = cell(x, n, z.s, z.s.v_at);
    let ghost c2 = value;
    b.writes_at(l, value);
    proof {
        if b.ok() {
            assert(ok2);
            one_view(c1);
            one_view(c2);
            let one = seq![l];
            at_the_one(s1, one, more_views(cores(seq![c1], true), true));
            at_the_one(s2, one, more_views(cores(seq![c2], true), true));
            assert(b.said().contract.events[0].writes =~= seq![c1.view(true), c2.view(true)]);
        }
    }
}

/// A list of one view.
proof fn one_view(c: ViewOf)
    ensures
        cores(seq![c], true) == seq![c.view(true)],
        all_fine(seq![c]) ==> c.ok(),
{
    reveal(all_fine);
    assert(cores(seq![c], true) =~= seq![c.view(true)]);
    assert(seq![c][0] == c);
}

/// `kv_store` up to its writes: the facts about the slots at the launch, and the two views that it
/// writes.
fn asks_and_writes(
    b: &mut Builder,
    l: LaunchRef,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
)
    requires
        old(b).ok() ==> old(b).said().contract.events.len() == 1 && l.event == 0 && old(
            b,
        ).said().contract.events[0].writes == Seq::<View>::empty() && old(
            b,
        ).said().contract.events[0].int_pre == Seq::<MemAssert>::empty(),
    ensures
        final(b).ok() ==> old(b).ok() && ({
            let (e, was) = (final(b).said().contract.events[0], old(b).said().contract.events[0]);
            &&& e == (AtomicEvent { int_pre: e.int_pre, writes: e.writes, ..was })
            &&& e.writes.len() == 2 && stores_row(e.writes[0], x, n, z.s, z.s.k_at) && stores_row(
                e.writes[1],
                x,
                n,
                z.s,
                z.s.v_at,
            )
            &&& asks_slots(e.int_pre, x, n, z)
            &&& final(b).said() == (Said {
                contract: KernelContract { events: seq![e], ..old(b).said().contract },
                ..old(b).said()
            })
        }),
{
    let tables = StepTables { slots: x.slots, table: x.table, lens: x.lens, starts: x.starts };
    let sizes = PoolSizes {
        page: z.s.page,
        table_row: z.s.table_row,
        longest: z.longest,
        most: z.s.max_slots,
    };
    let ghost s0 = b.said();
    let asked = slots_of(
        (f.slot, f.word),
        sizes,
        (n.tokens, n.requests, n.pages, n.held),
        tables,
        b,
    );
    let ghost facts = asked;
    b.requires_at(l, asked);
    let ghost ok1 = b.ok();
    proof {
        if b.ok() {
            at_the_one(s0, seq![l], more_facts(facts.says(), false));
        }
    }
    writes_rows(b, l, x, n, z);
    proof {
        if b.ok() {
            assert(ok1 && facts.ok());
            assert(b.said().contract.events[0].int_pre =~= facts.asserts());
        }
    }
}

/// Each of `words` stands for the number at its place in `numbers`, unless it was refused.
spec fn stand_for(words: Seq<Option<Num>>, numbers: Seq<int>) -> bool {
    words.len() == numbers.len() && forall|i: int|
        0 <= i < words.len() ==> (#[trigger] words[i] matches Some(w) && (w.ok() ==> always(
            w,
            numbers[i],
        )))
}

/// `n`, which is `k`, as a word of an operation.
fn word_for<N: IntoNum>(n: N, Ghost(k): Ghost<int>) -> (r: Option<Num>)
    requires
        n.fine() ==> always(n, k),
    ensures
        r matches Some(w) && (w.ok() ==> n.fine() && always(w, k)),
{
    let r = word(n);
    proof {
        reveal(stands_for::<_>);
        reveal(always::<_>);
        let w = r->0;
        if w.ok() {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                w.val(m, args, pt) == Some(k) by {
                assert(eval_affine(m, args, pt, w.sum()) == n.val(m, args, pt));
            }
        }
    }
    r
}

/// The size `n` as a word.
fn size_word(n: usize) -> (r: Option<Num>)
    ensures
        r matches Some(w) && (w.ok() ==> always(w, n as int)),
{
    proof {
        reveal(always::<usize>);
    }
    word_for(n, Ghost(n as int))
}

/// The words of the keys' store, where they are joined.
fn joined_words(z: KvText) -> (r: Vec<Option<Num>>)
    ensures
        stand_for(r@, seq![z.s.kv_heads as int, z.turned as int, z.s.head - z.turned]),
{
    let rest = sub(z.s.head, z.turned);
    proof {
        reveal(always::<_>);
        if rest.ok() {
            assert forall|m: Mem, args: Args, pt: Point| #[trigger]
                rest.val(m, args, pt) == Some(z.s.head - z.turned) by {
                assert(rest.says(m, args, pt) == rest.val(m, args, pt));
            }
        }
    }
    let last = word_for(rest, Ghost(z.s.head - z.turned));
    let (first, second) = (size_word(z.s.kv_heads), size_word(z.turned));
    let mut words = Vec::new();
    words.push(first);
    words.push(second);
    words.push(last);
    words
}

/// The words `1`, `a`, `b` and the number of the format.
fn coded_words(a: usize, b: usize, f: KvFormats) -> (r: Vec<Option<Num>>)
    ensures
        stand_for(r@, seq![1, a as int, b as int, f.of.code->0 as int]),
        r@[3]->0.ok() ==> f.of.code is Some,
{
    proof {
        reveal(always::<i32>);
    }
    let one = word_for(1i32, Ghost(1int));
    let last = word_for(code(f.of), Ghost(f.of.code->0 as int));
    let (second, third) = (size_word(a), size_word(b));
    let mut words = Vec::new();
    words.push(one);
    words.push(second);
    words.push(third);
    words.push(last);
    words
}

/// A number is one alone.
proof fn one_number(w: Num, a: int, b: int)
    requires
        always(w, a) && always(w, b),
    ensures
        a == b,
{
    reveal(always::<_>);
    let (m, args, pt) = arbitrary::<(Mem, Args, Point)>();
    assert(w.val(m, args, pt) == Some(a) && w.val(m, args, pt) == Some(b));
}

/// An operation with words that stand for `numbers` has these numbers.
proof fn op_is_store(o: OpSaid, name: &'static str, words: Seq<Option<Num>>, numbers: Seq<int>)
    requires
        is_op(o, OpDoes::Store(1), name, words),
        stand_for(words, numbers),
    ensures
        is_store(o, name@, numbers),
        forall|i: int| 0 <= i < words.len() ==> (#[trigger] words[i])->0.ok(),
{
    reveal(is_op);
    assert forall|i: int| 0 <= i < words.len() implies (#[trigger] words[i])->0.ok() && (
    o.words@[i] matches Some(k) && k == numbers[i]) by {
        let w = words[i]->0;
        one_number(w, o.words@[i]->0 as int, numbers[i]);
    }
    assert forall|i: int| 0 <= i < numbers.len() implies (#[trigger] o.words@[i] matches Some(k)
        && k == numbers[i]) by {
        assert(words[i]->0.ok());
    }
}

/// Behind `s` the text stores input `nth` at byte `at` of a page's row, with the operation of that
/// number.
spec fn stores_next(
    s: Said,
    t: Said,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    at: usize,
    nth: nat,
) -> bool {
    let last = t.contract.outputs.last();
    &&& t.contract.outputs == s.contract.outputs.push(last) && is_stored(last, x, n, z.s, at, nth)
    &&& t.ops.len() == nth + 1 && s.ops == t.ops.drop_last() && t.copies == s.copies.push(
        Some(nth as u64),
    )
    &&& t == (Said {
        contract: KernelContract { outputs: t.contract.outputs, ..s.contract },
        ops: t.ops,
        copies: t.copies,
        ..s
    })
}

/// What `store` adds, where no operation before has its name.
proof fn is_next_store(
    s: Said,
    t: Said,
    c: ViewOf,
    of: u64,
    name: &'static str,
    words: Seq<Option<Num>>,
    numbers: Seq<int>,
)
    requires
        exists|at: nat, o: OpSaid|
            is_op(o, OpDoes::Store(1), name, words) && stands_at(s.ops, at, o) && t
                == #[trigger] with_copy(s, c, at, o, ValueRef::Port(of)),
        stand_for(words, numbers),
        forall|i: int| 0 <= i < s.ops.len() ==> (#[trigger] s.ops[i]).name@ != name@,
    ensures
        t.ops.len() == s.ops.len() + 1 && s.ops == t.ops.drop_last() && is_store(
            t.ops.last(),
            name@,
            numbers,
        ),
        t.copies == s.copies.push(Some(s.ops.len() as u64)),
        t.contract.outputs == s.contract.outputs.push(
            Output {
                view: c.view(true),
                source: Operand::Input(of as nat),
                live: c.lives(),
                pin: c.pins(),
            },
        ),
        t == (Said {
            contract: KernelContract { outputs: t.contract.outputs, ..s.contract },
            ops: t.ops,
            copies: t.copies,
            ..s
        }),
        forall|i: int| 0 <= i < words.len() ==> (#[trigger] words[i])->0.ok(),
{
    let (at, o) = choose|at: nat, o: OpSaid|
        is_op(o, OpDoes::Store(1), name, words) && stands_at(s.ops, at, o) && t
            == #[trigger] with_copy(s, c, at, o, ValueRef::Port(of));
    op_is_store(o, name, words, numbers);
    assert(at == s.ops.len());
    assert(t.ops == s.ops.push(o));
    assert(t.ops.drop_last() =~= s.ops);
}

/// One `output!` of the text: input `of`, at byte `at` of a page's row.
fn store_one(
    b: &mut Builder,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    (at, name, of): (usize, &'static str, ValueRef),
    words: Vec<Option<Num>>,
    Ghost(numbers): Ghost<Seq<int>>,
)
    requires
        stand_for(words@, numbers),
        old(b).ok() ==> of is Port && of->Port_0 == old(b).said().ops.len() && forall|i: int|
            0 <= i < old(b).said().ops.len() ==> (#[trigger] old(b).said().ops[i]).name@ != name@,
    ensures
        final(b).ok() ==> old(b).ok() && stores_next(
            old(b).said(),
            final(b).said(),
            x,
            n,
            z,
            at,
            old(b).said().ops.len(),
        ) && is_store(final(b).said().ops.last(), name@, numbers) && forall|i: int|
            0 <= i < words@.len() ==> (#[trigger] words@[i])->0.ok(),
{
    let ghost s = b.said();
    let ghost all = words@;
    let view = cell(x, n, z.s, at);
    let ghost c = view;
    b.store(view, name, words, of);
    proof {
        if b.ok() {
            is_next_store(s, b.said(), c, of->Port_0, name, all, numbers);
            assert(b.said().contract.outputs.last() == (Output {
                view: c.view(true),
                source: Operand::Input(of->Port_0 as nat),
                live: c.lives(),
                pin: c.pins(),
            }));
        }
    }
}

/// The first `output!` of the text: the keys.
fn store_keys(b: &mut Builder, x: KvBuffers, n: KvCounts, z: KvText, f: KvFormats, key: ValueRef)
    requires
        old(b).ok() ==> key == ValueRef::Port(0) && old(b).said().ops.len() == 0,
    ensures
        final(b).ok() ==> old(b).ok() && stores_next(
            old(b).said(),
            final(b).said(),
            x,
            n,
            z,
            z.s.k_at,
            0,
        ) && is_key_store(final(b).said().ops[0], z, f),
{
    if z.joined {
        let ghost numbers = seq![z.s.kv_heads as int, z.turned as int, z.s.head - z.turned];
        store_one(b, x, n, z, (z.s.k_at, "coral/concat", key), joined_words(z), Ghost(numbers));
    } else {
        let words = coded_words(z.s.kv_heads, z.s.head, f);
        let ghost last = words@[3];
        let ghost numbers = seq![1, z.s.kv_heads as int, z.s.head as int, f.of.code->0 as int];
        store_one(b, x, n, z, (z.s.k_at, "coral/rotate", key), words, Ghost(numbers));
        assert(b.ok() ==> last->0.ok());
    }
}

/// The second: the values.
fn store_values(
    b: &mut Builder,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
    value: ValueRef,
)
    requires
        old(b).ok() ==> value == ValueRef::Port(1) && old(b).said().ops.len() == 1 && is_key_store(
            old(b).said().ops[0],
            z,
            f,
        ),
    ensures
        final(b).ok() ==> old(b).ok() && stores_next(
            old(b).said(),
            final(b).said(),
            x,
            n,
            z,
            z.s.v_at,
            1,
        ) && is_value_store(final(b).said().ops[1], z, f),
{
    proof {
        if b.ok() {
            other_name(b.said().ops[0], z, f);
            reveal_strlit("coral/matmul");
            assert("coral/matmul"@[6] == 'm');
        }
    }
    let words = coded_words(z.s.kv, z.hidden, f);
    let ghost last = words@[3];
    let ghost numbers = seq![1, z.s.kv as int, z.hidden as int, f.of.code->0 as int];
    store_one(b, x, n, z, (z.s.v_at, "coral/matmul", value), words, Ghost(numbers));
    assert(b.ok() ==> last->0.ok());
}

/// The keys' operation has another name than the values'.
proof fn other_name(a: OpSaid, z: KvText, f: KvFormats)
    requires
        is_key_store(a, z, f),
    ensures
        a.name@.len() > 6 && a.name@[6] != 'm',
{
    reveal_strlit("coral/concat");
    reveal_strlit("coral/rotate");
    reveal_strlit("coral/matmul");
    assert("coral/concat"@[6] == 'c' && "coral/rotate"@[6] == 'r' && "coral/matmul"@[6] == 'm');
}

/// What the inputs and outputs of the text are.
#[verifier::opaque]
spec fn is_computed(t: Said, x: KvBuffers, n: KvCounts, z: KvText, f: KvFormats) -> bool {
    let c = t.contract;
    &&& stands_for(n.tokens, c.items)
    &&& c.inputs.len() == 2 && is_rows(c.inputs[0], x.k) && is_rows(c.inputs[1], x.v)
    &&& c.outputs.len() == 2 && is_stored(c.outputs[0], x, n, z.s, z.s.k_at, 0) && is_stored(
        c.outputs[1],
        x,
        n,
        z.s,
        z.s.v_at,
        1,
    )
    &&& t.ops.len() == 2 && is_key_store(t.ops[0], z, f) && is_value_store(t.ops[1], z, f)
    &&& t.copies == seq![Some(0u64), Some(1u64)]
}

/// `items![n]` and `let [key, value] = ports![k, v]`
fn takes_rows(b: &mut Builder, x: KvBuffers, n: KvCounts) -> (r: (ValueRef, ValueRef))
    requires
        old(b).ok() ==> old(b).said().contract.inputs.len() == 0,
    ensures
        final(b).ok() ==> old(b).ok() && r.0 == ValueRef::Port(0) && r.1 == ValueRef::Port(1) && ({
            let c = final(b).said().contract;
            &&& stands_for(n.tokens, c.items) && c.inputs.len() == 2 && is_rows(c.inputs[0], x.k)
                && is_rows(c.inputs[1], x.v)
            &&& final(b).said() == (Said {
                contract: KernelContract {
                    items: c.items,
                    inputs: c.inputs,
                    ..old(b).said().contract
                },
                ..old(b).said()
            })
        }),
{
    b.items(n.tokens);
    let k = live_rows(x.k);
    let ghost p1 = k;
    let key = b.port(k);
    let ghost ok2 = b.ok();
    let v = live_rows(x.v);
    let ghost p2 = v;
    let value = b.port(v);
    proof {
        if b.ok() {
            assert(ok2 && p1.ok() && p2.ok());
            assert(b.said().contract.inputs =~= seq![port_of(p1), port_of(p2)]);
        }
    }
    (key, value)
}

/// `kv_store` behind its writes: the items, the two inputs and the two stores.
fn computes(b: &mut Builder, x: KvBuffers, n: KvCounts, z: KvText, f: KvFormats)
    requires
        old(b).ok() ==> is_blank(old(b).said()),
    ensures
        final(b).ok() ==> old(b).ok() && is_computed(final(b).said(), x, n, z, f) && final(b).said()
            == (Said {
            contract: KernelContract {
                events: old(b).said().contract.events,
                body: old(b).said().contract.body,
                ..final(b).said().contract
            },
            ops: final(b).said().ops,
            copies: final(b).said().copies,
            ..old(b).said()
        }),
{
    proof {
        reveal(is_computed);
    }
    let (key, value) = takes_rows(b, x, n);
    let ghost s3 = b.said();
    store_keys(b, x, n, z, f, key);
    let ghost s4 = b.said();
    store_values(b, x, n, z, f, value);
    proof {
        if b.ok() {
            two_stores(s3, s4, b.said(), x, n, z);
        }
    }
}

/// Two stores behind nothing.
proof fn two_stores(s: Said, t: Said, u: Said, x: KvBuffers, n: KvCounts, z: KvText)
    requires
        s.contract.outputs.len() == 0 && s.ops.len() == 0 && s.copies.len() == 0,
        stores_next(s, t, x, n, z, z.s.k_at, 0),
        stores_next(t, u, x, n, z, z.s.v_at, 1),
    ensures
        u.contract.outputs.len() == 2 && is_stored(u.contract.outputs[0], x, n, z.s, z.s.k_at, 0)
            && is_stored(u.contract.outputs[1], x, n, z.s, z.s.v_at, 1),
        u.ops.len() == 2 && u.ops[0] == t.ops[0] && u.copies == seq![Some(0u64), Some(1u64)],
{
    assert(u.contract.outputs[0] == t.contract.outputs.last() && u.contract.outputs[1]
        == u.contract.outputs.last());
    assert(u.ops[0] == u.ops.drop_last()[0]);
    assert(u.copies =~= seq![Some(0u64), Some(1u64)]);
}

/// No value is taken or stored yet.
spec fn is_blank(t: Said) -> bool {
    t.contract.inputs.len() == 0 && t.contract.outputs.len() == 0 && t.ops.len() == 0
        && t.copies.len() == 0
}

/// The text up to the writes of its launch.
#[verifier::opaque]
spec fn is_launched(
    t: Said,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
) -> bool {
    let (c, e) = (t.contract, t.contract.events[0]);
    &&& are_buffers(t.buffers, x, n, z.s, f) && t.lives == seq![n.tokens, n.requests, n.pages]
    &&& n.tokens.least == 0 && n.requests.least == 0 && n.pages.least == 1
    &&& c.events.len() == 1 && is_launch(e, build, x, n, z.s) && t.builds == seq![build.entry]
    &&& e.writes.len() == 2 && stores_row(e.writes[0], x, n, z.s, z.s.k_at) && stores_row(
        e.writes[1],
        x,
        n,
        z.s,
        z.s.v_at,
    )
    &&& asks_slots(e.int_pre, x, n, z) && e.int_post == Seq::<MemAssert>::empty() && c.body
        == Seq::<BodyNode>::empty()
    &&& t.masked.len() == 0 && t.places.len() == 0 && t.keyed.len() == 0 && t.keys.len() == 0
        && t.idle.len() == 0 && t.once == 0 && !t.over
}

/// The facts `f` are all that is asked before the launch (`may_start`).
spec fn asks_all(f: Seq<MemAssert>, x: KvBuffers, n: KvCounts, z: KvText) -> bool {
    forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
        knows_counts(n, args) ==> #[trigger] all_hold(cx, m, args, names, env, f) == may_start(
            m,
            args,
            x,
            n,
            z,
        )
}

/// **The contract that the text of `kv_write` gives**: its buffers; one launch, which reads the
/// keys, the values and the slots, writes both into the pool, and may start where `may_start` says;
/// the live rows as items; and each row's key and value stored in the pool row of its slot.
pub closed spec fn is_kv_write(
    k: BuiltContract,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
) -> bool {
    let c = k.contract.den();
    let e = c.events[0];
    &&& are_buffers(k.buffers@, x, n, z.s, f)
    &&& n.tokens.least == 0 && n.requests.least == 0 && n.pages.least == 1
    &&& c.events.len() == 1 && is_launch(e, build, x, n, z.s) && k.builds@ == seq![build.entry]
    &&& e.writes.len() == 2 && stores_row(e.writes[0], x, n, z.s, z.s.k_at) && stores_row(
        e.writes[1],
        x,
        n,
        z.s,
        z.s.v_at,
    )
    &&& asks_all(e.int_pre, x, n, z)
    &&& e.int_post == Seq::<MemAssert>::empty()
    &&& stands_for(n.tokens, c.items) && c.body == Seq::<BodyNode>::empty()
    &&& c.inputs.len() == 2 && is_rows(c.inputs[0], x.k) && is_rows(c.inputs[1], x.v)
    &&& c.outputs.len() == 2 && is_stored(c.outputs[0], x, n, z.s, z.s.k_at, 0) && is_stored(
        c.outputs[1],
        x,
        n,
        z.s,
        z.s.v_at,
        1,
    )
    &&& k.ops@.len() == 2 && is_key_store(k.ops@[0], z, f) && is_value_store(k.ops@[1], z, f)
    &&& k.copies@ == seq![Some(0u64), Some(1u64)]
    &&& k.once == 0 && k.together is None && k.masked@.len() == 0 && k.places@.len() == 0
        && k.keyed@.len() == 0 && k.keys@.len() == 0 && k.idle@.len() == 0
}

/// The first three ranges are those of the three counts.
proof fn three_ranges(n: KvCounts, m: Mem, args: Args, pt: Point)
    requires
        knows_counts(n, args),
    ensures
        in_first_ranges(seq![n.tokens, n.requests, n.pages], 3, m, args, pt) == (is_within(
            n.tokens,
            args,
        ) && is_within(n.requests, args) && is_within(n.pages, args)),
{
    reveal(in_first_ranges);
    let lives = seq![n.tokens, n.requests, n.pages];
    assert(lives[0] == n.tokens && lives[1] == n.requests && lives[2] == n.pages);
    assert(in_range(n.tokens, m, args, pt) == is_within(n.tokens, args));
    assert(in_range(n.requests, m, args, pt) == is_within(n.requests, args));
    assert(in_range(n.pages, m, args, pt) == is_within(n.pages, args));
    if in_first_ranges(lives, 3, m, args, pt) {
        assert(in_range(lives[0], m, args, pt) && in_range(lives[1], m, args, pt) && in_range(
            lives[2],
            m,
            args,
            pt,
        ));
    }
    if is_within(n.tokens, args) && is_within(n.requests, args) && is_within(n.pages, args) {
        assert forall|k: int| 0 <= k < 3 implies in_range(#[trigger] lives[k], m, args, pt) by {}
    }
}

/// The facts `r` of the ranges hold where each count is within its own.
proof fn ranges_hold(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    r: Seq<MemAssert>,
    n: KvCounts,
)
    requires
        in_ranges(seq![n.tokens, n.requests, n.pages], r),
        knows_counts(n, args),
    ensures
        all_hold(cx, m, args, names, env, r) == (is_within(n.tokens, args) && is_within(
            n.requests,
            args,
        ) && is_within(n.pages, args)),
{
    reveal(in_ranges);
    let lives = seq![n.tokens, n.requests, n.pages];
    let c = choose|c: Cond|
        r == #[trigger] c.says() && c.guards().len() == 0 && forall|m: Mem, args: Args, pt: Point|
         #[trigger]
            c.holds(m, args, pt) == in_first_ranges(lives, lives.len() as int, m, args, pt);
    let pt = Seq::<int>::empty();
    lemma_says(cx, m, args, names, env, c);
    assert(c.holds(m, args, pt) == in_first_ranges(lives, 3, m, args, pt));
    three_ranges(n, m, args, pt);
}

/// At one memory: the facts about the slots, the ranges of the live counts and the room of the
/// pool, one behind the other, say `may_start`.
proof fn asked_there(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    env: Env,
    (a, r, room): (Seq<MemAssert>, Seq<MemAssert>, Cond),
    n: KvCounts,
)
    requires
        in_ranges(seq![n.tokens, n.requests, n.pages], r),
        knows_counts(n, args),
        room.guards().len() == 0,
    ensures
        all_hold(cx, m, args, names, env, a + r + room.says()) == (all_hold(
            cx,
            m,
            args,
            names,
            env,
            a,
        ) && is_within(n.tokens, args) && is_within(n.requests, args) && is_within(n.pages, args)
            && room.holds(m, args, Seq::empty())),
{
    lemma_joined(cx, m, args, names, env, a + r, room.says());
    lemma_joined(cx, m, args, names, env, a, r);
    ranges_hold(cx, m, args, names, env, r, n);
    lemma_says(cx, m, args, names, env, room);
}

/// They say it at every one.
proof fn all_asked(
    a: Seq<MemAssert>,
    r: Seq<MemAssert>,
    room: Cond,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
)
    requires
        asks_slots(a, x, n, z),
        in_ranges(seq![n.tokens, n.requests, n.pages], r),
        room.guards().len() == 0,
        forall|m: Mem, args: Args, pt: Point| #[trigger]
            room.holds(m, args, pt) == (n.pages.size <= z.s.max_pages),
    ensures
        asks_all(a + r + room.says(), x, n, z),
{
    assert forall|cx: CodecEnv, m: Mem, args: Args, names: Names, env: Env|
        knows_counts(n, args) implies #[trigger] all_hold(
        cx,
        m,
        args,
        names,
        env,
        a + r + room.says(),
    ) == may_start(m, args, x, n, z) by {
        asked_there(cx, m, args, names, env, (a, r, room), n);
        assert(all_hold(cx, m, args, names, env, a) == slots_fit(
            m,
            args,
            tables_of(x),
            pool_of(z),
            n.tokens,
            n.requests,
            n.pages,
        ));
        assert(room.holds(m, args, Seq::empty()) == (n.pages.size <= z.s.max_pages));
    }
}

/// What the finished contract has beside its launch and its values: nothing.
proof fn nothing_beside(k: BuiltContract, t: Said)
    requires
        k.is(t),
        t.masked.len() == 0 && t.places.len() == 0 && t.keyed.len() == 0 && t.keys.len() == 0
            && t.idle.len() == 0 && t.once == 0 && !t.over,
    ensures
        k.once == 0 && k.together is None && k.masked@.len() == 0 && k.places@.len() == 0
            && k.keyed@.len() == 0 && k.keys@.len() == 0 && k.idle@.len() == 0,
{
    assert(views_den(k.masked@).len() == k.masked@.len());
}

/// The text up to its launch.
#[verifier::opaque]
spec fn is_opened(
    t: Said,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
) -> bool {
    let (c, e) = (t.contract, t.contract.events[0]);
    &&& are_buffers(t.buffers, x, n, z.s, f) && t.lives == seq![n.tokens, n.requests, n.pages]
    &&& n.tokens.least == 0 && n.requests.least == 0 && n.pages.least == 1
    &&& c.events.len() == 1 && is_launch(e, build, x, n, z.s) && t.builds == seq![build.entry]
    &&& e.writes == Seq::<View>::empty() && e.int_pre == Seq::<MemAssert>::empty() && e.int_post
        == Seq::<MemAssert>::empty() && c.body == Seq::<BodyNode>::empty()
    &&& t.masked.len() == 0 && t.places.len() == 0 && t.keyed.len() == 0 && t.keys.len() == 0
        && t.idle.len() == 0 && t.once == 0 && !t.over
    &&& is_blank(t)
}

/// The counts, the buffers and the launch.
fn opens(asked: AskedSizes, build: &LaunchBuild, z: KvText, f: KvFormats) -> (r: (
    Builder,
    LaunchRef,
    KvBuffers,
    KvCounts,
))
    ensures
        r.0.ok() ==> is_opened(r.0.said(), *build, r.2, r.3, z, f) && r.1.event == 0,
{
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    let n = counts(&mut b);
    let x = declare(&mut b, n, z.s, f);
    let l = launch(&mut b, build, x, n, z.s, f);
    proof {
        if b.ok() {
            assert(b.said().builds =~= seq![build.entry]);
            assert(b.said().contract.events[0] == b.said().contract.events.last());
            reveal(is_opened);
        }
    }
    (b, l, x, n)
}

/// What the facts and the writes ask of the launch.
proof fn opened_is_bare(
    t: Said,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
)
    requires
        is_opened(t, build, x, n, z, f),
    ensures
        t.contract.events.len() == 1 && t.contract.events[0].writes == Seq::<View>::empty()
            && t.contract.events[0].int_pre == Seq::<MemAssert>::empty(),
{
    reveal(is_opened);
}

/// With them it is the text up to the writes.
proof fn opened_and_written(
    s: Said,
    t: Said,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
)
    requires
        is_opened(s, build, x, n, z, f),
        ({
            let (e, was) = (t.contract.events[0], s.contract.events[0]);
            &&& e == (AtomicEvent { int_pre: e.int_pre, writes: e.writes, ..was })
            &&& e.writes.len() == 2 && stores_row(e.writes[0], x, n, z.s, z.s.k_at) && stores_row(
                e.writes[1],
                x,
                n,
                z.s,
                z.s.v_at,
            )
            &&& asks_slots(e.int_pre, x, n, z)
            &&& t == (Said { contract: KernelContract { events: seq![e], ..s.contract }, ..s })
        }),
    ensures
        is_launched(t, build, x, n, z, f) && is_blank(t),
{
    reveal(is_opened);
    reveal(is_launched);
}

/// The text up to the writes of its launch.
fn begins(asked: AskedSizes, build: &LaunchBuild, z: KvText, f: KvFormats) -> (r: (
    Builder,
    KvBuffers,
    KvCounts,
))
    ensures
        r.0.ok() ==> is_launched(r.0.said(), *build, r.1, r.2, z, f) && is_blank(r.0.said()),
{
    let (mut b, l, x, n) = opens(asked, build, z, f);
    let ghost s = b.said();
    proof {
        if b.ok() {
            opened_is_bare(s, *build, x, n, z, f);
        }
    }
    asks_and_writes(&mut b, l, x, n, z, f);
    proof {
        if b.ok() {
            opened_and_written(s, b.said(), *build, x, n, z, f);
        }
    }
    (b, x, n)
}

/// The ranges and the condition `c` are asked at the one launch, one behind the other.
proof fn is_the_end(s: Said, t: Said, u: Said, c: Cond, n: KvCounts, z: KvText)
    requires
        s.contract.events.len() == 1 && s.lives == seq![n.tokens, n.requests, n.pages],
        exists|g: Seq<MemAssert>|
            in_ranges(s.lives, g) && t == at(s, every_launch(s), #[trigger] more_facts(g, false)),
        u == at(t, seq![LaunchRef { event: 0 }], more_facts(c.says(), false)),
        is_room(c, n, z),
    ensures
        is_ended(s, u, n, z),
{
    reveal(is_ended);
    let ranges = choose|g: Seq<MemAssert>|
        in_ranges(s.lives, g) && t == at(s, every_launch(s), #[trigger] more_facts(g, false));
    assert(every_launch(s) =~= seq![LaunchRef { event: 0 }]);
    at_the_one(s, every_launch(s), more_facts(ranges, false));
    at_the_one(t, seq![LaunchRef { event: 0 }], more_facts(c.says(), false));
    assert(u.contract.events[0].int_pre == s.contract.events[0].int_pre + ranges + c.says());
}

/// Its end: `in_ranges![]`, `requires![PAGES <= S.MAX_PAGES]` and `finish`.
fn ends(b: Builder, n: KvCounts, z: KvText) -> (r: Result<BuiltContract, WhyNot>)
    requires
        b.ok() ==> b.said().contract.events.len() == 1 && b.said().lives == seq![
            n.tokens,
            n.requests,
            n.pages,
        ],
    ensures
        r matches Ok(k) ==> b.ok() && exists|t: Said|
            k.is(t) && #[trigger] is_ended(b.said(), t, n, z),
{
    let mut b = b;
    let ghost s5 = b.said();
    let ghost ok5 = b.ok();
    b.in_ranges();
    let ghost s6 = b.said();
    let ghost ok6 = b.ok();
    let room = le(n.pages.size(), z.s.max_pages);
    let ghost most = room;
    b.requires(room);
    let ghost s7 = b.said();
    let ghost ok7 = b.ok();
    let r = b.finish();
    proof {
        if r is Ok {
            assert(ok5 && ok6 && ok7 && most.ok());
            is_the_end(s5, s6, s7, most, n, z);
        }
    }
    r
}

/// The condition `c` is that the pool has no more pages than the most.
spec fn is_room(c: Cond, n: KvCounts, z: KvText) -> bool {
    c.guards().len() == 0 && forall|m: Mem, args: Args, pt: Point| #[trigger]
        c.holds(m, args, pt) == (n.pages.size <= z.s.max_pages)
}

/// Behind `s` the text says the ranges of its live counts and the room of the pool, at its one
/// launch.
#[verifier::opaque]
spec fn is_ended(s: Said, t: Said, n: KvCounts, z: KvText) -> bool {
    let (was, e) = (s.contract.events[0], t.contract.events[0]);
    &&& exists|g: Seq<MemAssert>, c: Cond|
        in_ranges(seq![n.tokens, n.requests, n.pages], g) && is_room(c, n, z) && e.int_pre
            == #[trigger] (was.int_pre + g + c.says())
    &&& t == (Said {
        contract: KernelContract {
            events: seq![AtomicEvent { int_pre: e.int_pre, ..was }],
            ..s.contract
        },
        ..s
    })
}

/// The values that the text computes change nothing of its launch.
proof fn still_launched(
    s: Said,
    t: Said,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
)
    requires
        is_launched(s, build, x, n, z, f),
        t == (Said {
            contract: KernelContract {
                events: s.contract.events,
                body: s.contract.body,
                ..t.contract
            },
            ops: t.ops,
            copies: t.copies,
            ..s
        }),
    ensures
        is_launched(t, build, x, n, z, f),
        t.contract.events.len() == 1 && t.lives == seq![n.tokens, n.requests, n.pages],
{
    reveal(is_launched);
}

/// What the finished contract of the whole text is.
proof fn is_whole(
    k: BuiltContract,
    s: Said,
    build: LaunchBuild,
    x: KvBuffers,
    n: KvCounts,
    z: KvText,
    f: KvFormats,
)
    requires
        exists|t: Said| k.is(t) && #[trigger] is_ended(s, t, n, z),
        is_launched(s, build, x, n, z, f),
        is_computed(s, x, n, z, f),
    ensures
        is_kv_write(k, build, x, n, z, f),
{
    let t = choose|t: Said| k.is(t) && #[trigger] is_ended(s, t, n, z);
    reveal(is_computed);
    reveal(is_ended);
    reveal(is_launched);
    let (was, e) = (s.contract.events[0], t.contract.events[0]);
    let (g, c) = choose|g: Seq<MemAssert>, c: Cond|
        in_ranges(seq![n.tokens, n.requests, n.pages], g) && is_room(c, n, z) && e.int_pre
            == #[trigger] (was.int_pre + g + c.says());
    all_asked(was.int_pre, g, c, x, n, z);
    nothing_beside(k, t);
}

/// **The text of `kv_write`, for a row of the sizes `z` and the build `build`, at what the caller
/// asks: what `finish` gives for it `is_kv_write`.** The formats are constants of the list, which
/// stand outside of what is proved.
pub fn kv_write(asked: AskedSizes, build: &LaunchBuild, z: KvText, f: KvFormats) -> (r: Result<
    BuiltContract,
    WhyNot,
>)
    ensures
        r matches Ok(k) ==> exists|x: KvBuffers, n: KvCounts| #[trigger]
            is_kv_write(k, *build, x, n, z, f),
{
    let (mut b, x, n) = begins(asked, build, z, f);
    let ghost before = b.said();
    computes(&mut b, x, n, z, f);
    let ghost s = b.said();
    proof {
        if b.ok() {
            still_launched(before, s, *build, x, n, z, f);
        }
    }
    let r = ends(b, n, z);
    proof {
        if r is Ok {
            is_whole(r->Ok_0, s, *build, x, n, z, f);
        }
    }
    r
}

} // verus!
