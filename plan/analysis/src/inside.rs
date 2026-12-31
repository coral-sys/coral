//! A view stays inside the buffers it names, at every argument in the plan's frame.
//!
//! The room left is `buffer size - (offset + width)`, kept as one linear form over the parameters
//! (`room`): the tile sizes are added, the offset's largest value subtracted, and what is left must
//! never be negative. The offset itself must not be negative either.
//!
//! Sound, not exact. A cell whose offset loads a page number fits by the event's range facts on
//! that page word (`paged::paged_fits`); any other cell offset that loads a word is refused.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_graph_ir::steps::*;
use crate::paged::*;
use coral_plan_ir::place::*;
use crate::ranges::*;
use crate::room::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::graph::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_unary_negation;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- From room to bytes
/// The byte size of buffer `b` under `args`, where its tiles evaluate.
// verus-lint: allow(no-new-open-spec): the span of a buffer as one number; the room lemmas compute with it
pub open spec fn size_of(args: Args, f: ArgFrame, b: BufferId) -> Option<int> {
    match buffer_span(args, f, f.buffers[b]) {
        Some((s, e)) => Some(e - s),
        None => None,
    }
}

/// Buffer `b`'s size, as a form over the parameters.
fn size_room(f: &FrameData, b: usize) -> (r: Option<Room>)
    requires
        buffer_wf(*f, b as int),
    ensures
        r matches Some(x) ==> room_in(x, f.params@.len() as int) && forall|args: Args| #[trigger]
            params_in(args, f.params@) ==> (size_of(args, f.den(), BufferId(b as nat)) matches Some(
                n,
            ) ==> x.val(args) == n),
{
    proof {
        reveal(grown);
        reveal(params_in);
        reveal(room_in);
    }
    proof {
        reveal(tile_offset);
    }
    proof {
        reveal(FrameData::den);
    }
    let bf = &f.buffers[b];
    let (na, nb) = (f.allocs.len(), f.buffers.len());
    assert(bf == &f.buffers@[b as int] && bf.alloc < na);
    let al = bf.alloc as usize;
    let tiles = &f.allocs[al].tiles;
    let ghost ts = linears_den(tiles@);
    let ghost e = Seq::<int>::empty();
    let mut r = zero_room(f.params.len());
    let nt = tiles.len();
    let mut j: u64 = 0;
    while j < bf.count
        invariant
            j <= bf.count,
            bf.first + bf.count <= nt,
            nt == tiles@.len(),
            ts == linears_den(tiles@),
            e == Seq::<int>::empty(),
            room_in(r, f.params@.len() as int),
            forall|args: Args| #[trigger]
                params_in(args, f.params@) && tile_offset(args, ts, (bf.first + j) as nat) is Some
                    ==> r.val(args) == tile_offset(args, ts, (bf.first + j) as nat)->Some_0
                    - tile_offset(args, ts, bf.first as nat)->Some_0,
        decreases bf.count - j,
    {
        proof {
            reveal(grown);
            reveal(params_in);
            reveal(room_in);
        }
        proof {
            reveal(tile_offset);
        }
        let k = (bf.first + j) as usize;
        let ghost r1 = r;
        if !add_linear(&mut r, &tiles[k], 1, &f.params) {
            return None;
        }
        proof {
            assert(ts[k as int] == tiles@[k as int].den());
            assert forall|args: Args| #[trigger]
                params_in(args, f.params@) && tile_offset(
                    args,
                    ts,
                    (bf.first + j + 1) as nat,
                ) is Some implies r.val(args) == tile_offset(
                args,
                ts,
                (bf.first + j + 1) as nat,
            )->Some_0 - tile_offset(args, ts, bf.first as nat)->Some_0 by {
                assert(eval_linear(args, e, ts[k as int]) is Some);
                assert(r.val(args) == r1.val(args) + 1 * eval_linear(
                    args,
                    e,
                    ts[k as int],
                )->Some_0);
            }
        }
        j += 1;
    }
    proof {
        assert(f.den().buffers[BufferId(b as nat)] == bf.den());
        assert(f.den().allocs[AllocId(al as nat)].tiles == ts);
    }
    Some(r)
}

/// Over the box, `k * l` is not negative and leaves `w` bytes inside buffer `b`.
#[verifier::opaque]
pub open spec fn fits(f: FrameData, b: int, l: Linear, bs: Seq<Linear>, k: int, w: int) -> bool {
    forall|args: Args, pt: Point|
        #![trigger eval_linear(args, pt, l), at_box(args, pt, bs), params_in(args, f.params@)]
        params_in(args, f.params@) && at_box(args, pt, bs) && size_of(
            args,
            f.den(),
            BufferId(b as nat),
        ) is Some ==> {
            &&& eval_linear(args, pt, l) is Some
            &&& 0 <= k * eval_linear(args, pt, l)->Some_0
            &&& k * eval_linear(args, pt, l)->Some_0 + w <= size_of(
                args,
                f.den(),
                BufferId(b as nat),
            )->Some_0
        }
}

/// `fits`, soundly.
pub fn check_range_in_buffer(
    f: &FrameData,
    b: u64,
    l: &LinearData,
    bs: &Vec<LinearData>,
    k: i64,
    w: u64,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> buffer_wf(*f, b as int) && fits(
            *f,
            b as int,
            l.den(),
            linears_den(bs@),
            k as int,
            w as int,
        ),
{
    proof {
        reveal(below);
        reveal(fits);
        reveal(params_in);
        reveal(room_in);
    }
    if b >= f.buffers.len() as u64 || !buffer_ok(f, b as usize) || w > i64::MAX as u64 || k
        == i64::MIN {
        return false;
    }
    // The buffer's tiles, and the index term twice.

    let nl = add_steps(l.terms.len() as u64, l.stride_terms.len() as u64);
    let adds = add_steps(f.buffers[b as usize].count, add_steps(nl, nl));
    *steps = add_steps(*steps, adds);
    let mut hi = match size_room(f, b as usize) {
        Some(r) => r,
        None => return false,
    };
    let ghost h0 = hi;
    if !add_const(&mut hi, -(w as i64)) {
        return false;
    }
    let ghost h1 = hi;
    if !sub_max(&mut hi, l, bs, k, &f.params) || !room_left(&hi, &f.params) {
        return false;
    }
    let mut lo = zero_room(f.params.len());
    let ghost l0 = lo;
    if !sub_max(&mut lo, l, bs, -k, &f.params) || !room_left(&lo, &f.params) {
        return false;
    }
    // Each of those additions scans the form, whose length is the number of parameters named so
    // far.

    let named = add_steps(hi.t.len() as u64, lo.t.len() as u64);
    *steps = add_steps(*steps, mul_steps(adds, named));
    proof {
        let (d, ds) = (l.den(), linears_den(bs@));
        let i = BufferId(b as nat);
        assert forall|args: Args, pt: Point|
            #![trigger eval_linear(args, pt, d), at_box(args, pt, ds), params_in(args, f.params@)]
            params_in(args, f.params@) && at_box(args, pt, ds) && size_of(
                args,
                f.den(),
                i,
            ) is Some implies {
            &&& eval_linear(args, pt, d) is Some
            &&& 0 <= k * eval_linear(args, pt, d)->Some_0
            &&& k * eval_linear(args, pt, d)->Some_0 + w <= size_of(args, f.den(), i)->Some_0
        } by {
            let o = eval_linear(args, pt, d)->Some_0;
            assert(hi.val(args) <= h1.val(args) - k * o);
            assert(h1.val(args) == h0.val(args) - w);
            assert(lo.val(args) <= l0.val(args) - (-k) * o);
            lemma_mul_unary_negation(k as int, o);
        }
    }
    true
}

/// From byte `l` of buffer `b` to the buffer's end there are at most `n` bytes, for every argument
/// the frame admits.
#[verifier::opaque]
pub open spec fn past(f: FrameData, b: int, l: Linear, n: int) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) && size_of(args, f.den(), BufferId(b as nat)) is Some ==> {
            &&& eval_linear(args, Seq::empty(), l) is Some
            &&& size_of(args, f.den(), BufferId(b as nat))->Some_0 - eval_linear(
                args,
                Seq::empty(),
                l,
            )->Some_0 <= n
        }
}

/// **The most bytes from byte `l` of buffer `b` to the buffer's end**, `past`; `None` where they
/// cannot be counted: a stride or a coordinate in `l`, a buffer that the frame has not, or a number
/// past 64 bits.
#[allow(clippy::question_mark, reason = "Verus reads the explicit match; `?` has no specification for Option here")]
pub fn find_bytes_to_buffer_end(f: &FrameData, b: u64, l: &LinearData, steps: &mut u64) -> (r:
    Option<i64>)
    ensures
        r matches Some(n) ==> buffer_wf(*f, b as int) && past(*f, b as int, l.den(), n as int),
{
    if b >= f.buffers.len() as u64 || !buffer_ok(f, b as usize) {
        return None;
    }
    *steps = add_steps(*steps, add_steps(f.buffers[b as usize].count, l.terms.len() as u64));
    let mut left = match size_room(f, b as usize) {
        Some(r) => r,
        None => return None,
    };
    let ghost size = left;
    if !add_linear(&mut left, l, -1, &f.params) {
        return None;
    }
    let s = match room_range(&left, &f.params) {
        Some(s) => s,
        None => return None,
    };
    proof {
        reveal(past);
        reveal(grown);
        let (d, i) = (l.den(), BufferId(b as nat));
        assert forall|args: Args| #[trigger]
            params_in(args, f.params@) && size_of(args, f.den(), i) is Some implies {
            &&& eval_linear(args, Seq::empty(), d) is Some
            &&& size_of(args, f.den(), i)->Some_0 - eval_linear(args, Seq::empty(), d)->Some_0
                <= s.1
        } by {
            assert(left.val(args) == size.val(args) + (-1) * eval_linear(
                args,
                Seq::empty(),
                d,
            )->Some_0);
            assert(within(left.val(args), s));
        }
    }
    Some(s.1)
}

/// `x` reads or writes only inside its buffer.
// verus-lint: allow(no-new-open-spec): one subset over the core's byte sets; every in-bounds lemma ends in it
pub open spec fn cell_in(m: Mem, args: Args, f: ArgFrame, pt: Point, c: Cell) -> bool {
    cell_bytes(m, args, pt, c).subset_of(buffer_bytes(args, f, c.buffer))
}

/// The word is loaded from inside its buffer.
// verus-lint: allow(no-new-open-spec): one subset over the core's byte sets; every in-bounds lemma ends in it
pub open spec fn word_in(args: Args, f: ArgFrame, pt: Point, w: Word) -> bool {
    word_bytes(args, pt, w).subset_of(buffer_bytes(args, f, w.buffer))
}

/// Every word of `a` is loaded from inside its buffer.
#[verifier::opaque]
pub open spec fn words_in(args: Args, f: ArgFrame, pt: Point, a: Affine) -> bool {
    forall|k: int| 0 <= k < a.words.len() ==> word_in(args, f, pt, (#[trigger] a.words[k]).1)
}

/// Every cell is inside its buffer.
#[verifier::opaque]
pub open spec fn cells_in(m: Mem, args: Args, f: ArgFrame, pt: Point, cs: Seq<Cell>) -> bool {
    forall|k: int| 0 <= k < cs.len() ==> cell_in(m, args, f, pt, #[trigger] cs[k])
}

/// **Everything a view touches is inside the buffers it names**: over the whole box, its cells, its
/// write units, and the index words of its guards.
#[verifier::opaque]
pub open spec fn view_in(m: Mem, args: Args, f: ArgFrame, v: View) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, v.rank, v.bounds) ==> cells_in(m, args, f, pt, v.cells) && cells_in(
            m,
            args,
            f,
            pt,
            v.write_units,
        ) && forall|k: int|
            0 <= k < v.guards.len() ==> words_in(args, f, pt, #[trigger] v.guards[k])
}

/// Buffer `b` has a size and a base.
// verus-lint: allow(no-new-open-spec): two facts of args_ok under one trigger
pub open spec fn buf_ready(args: Args, f: FrameData, b: int) -> bool {
    size_of(args, f.den(), BufferId(b as nat)) is Some && args.base.contains_key(BufferId(b as nat))
}

/// Parameter `p` is in its range.
proof fn lemma_param_in(d: Deployment, q: nat, args: Args, f: FrameData, p: int)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        0 <= p < f.params@.len(),
    ensures
        args.ints.contains_key(ParamId(p as nat)),
        f.params@[p].0 <= args.ints[ParamId(p as nat)] <= f.params@[p].1,
{
    reveal(args_ok);
    reveal(FrameData::den);
    let (g, i) = (f.den(), ParamId(p as nat));
    assert(g.params.contains_key(i));
    assert(g.params[i] == ParamRange { lo: f.params@[p].0 as int, hi: f.params@[p].1 as int });
}

/// The frame's arguments keep the parameters in range and give every buffer a size.
pub proof fn lemma_frame_params(d: Deployment, q: nat, args: Args, f: FrameData)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
    ensures
        params_in(args, f.params@),
        forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buf_ready(args, f, b),
{
    reveal(params_in);
    reveal(args_ok);
    reveal(FrameData::den);
    let g = f.den();
    let ps: Seq<Ivl> = f.params@;
    assert(params_in(args, ps)) by {
        // Two facts, one trigger each: the goal's first clause does not mention `ps[p]`.
        assert forall|p: int| 0 <= p < ps.len() implies #[trigger] args.ints.contains_key(
            ParamId(p as nat),
        ) by {
            lemma_param_in(d, q, args, f, p);
        }
        assert forall|p: int| 0 <= p < ps.len() implies args.ints.contains_key(ParamId(p as nat))
            && within(args.ints[ParamId(p as nat)], #[trigger] ps[p]) by {
            lemma_param_in(d, q, args, f, p);
        }
    }
    assert forall|b: int| 0 <= b < f.buffers@.len() implies #[trigger] buf_ready(args, f, b) by {
        assert(g.buffers.contains_key(BufferId(b as nat)));
    }
}

/// A cell whose offset loads no word and fits is inside its buffer.
pub proof fn lemma_cell_in(
    m: Mem,
    args: Args,
    f: FrameData,
    pt: Point,
    c: CellData,
    bs: Seq<Linear>,
)
    requires
        params_in(args, f.params@),
        at_box(args, pt, bs),
        size_of(args, f.den(), BufferId(c.buffer.0 as nat)) is Some,
        args.base.contains_key(BufferId(c.buffer.0 as nat)),
        c.offset.words@.len() == 0,
        fits(f, c.buffer.0 as int, c.offset.linear.den(), bs, 1, c.width as int),
    ensures
        cell_in(m, args, f.den(), pt, c.den()),
{
    reveal(fits);
    reveal(params_in);
    reveal(sum_words);
    let l = c.offset.linear.den();
    let o = eval_linear(args, pt, l)->Some_0;
    assert(eval_linear(args, pt, l) is Some && 0 <= 1 * o && 1 * o + c.width <= size_of(
        args,
        f.den(),
        BufferId(c.buffer.0 as nat),
    )->Some_0);
    assert(sum_words(m, args, pt, c.den().offset.words, 0) == Some(0int));
}

/// A word whose index fits is loaded from inside its buffer.
pub proof fn lemma_word_in(args: Args, f: FrameData, pt: Point, w: WordData, bs: Seq<Linear>)
    requires
        params_in(args, f.params@),
        at_box(args, pt, bs),
        size_of(args, f.den(), BufferId(w.buffer.0 as nat)) is Some,
        fits(
            f,
            w.buffer.0 as int,
            w.index.den(),
            bs,
            word_width(w.kind.den()) as int,
            word_width(w.kind.den()) as int,
        ),
    ensures
        word_in(args, f.den(), pt, w.den()),
{
    reveal(fits);
    reveal(params_in);
    let l = w.index.den();
    let o = eval_linear(args, pt, l)->Some_0;
    let k = word_width(w.kind.den()) as int;
    assert(eval_linear(args, pt, l) is Some && 0 <= k * o && k * o + k <= size_of(
        args,
        f.den(),
        BufferId(w.buffer.0 as nat),
    )->Some_0);
}

/// A cell fits: its offset loads no word and fits, or it is a paged cell of view `v` that fits by
/// the facts `pre`.
// verus-lint: allow(no-new-open-spec): the two cases of a cell; its quantified parts are opaque
pub open spec fn cell_fits(
    f: FrameData,
    c: CellData,
    bs: Seq<Linear>,
    v: ViewData,
    pre: Seq<AssertData>,
) -> bool {
    &&& buffer_wf(f, c.buffer.0 as int)
    &&& (c.offset.words@.len() == 0 && fits(
        f,
        c.buffer.0 as int,
        c.offset.linear.den(),
        bs,
        1,
        c.width as int,
    )) || paged_fits(f, c, bs, v, pre)
}

/// Every cell of view `v` fits.
#[verifier::opaque]
pub open spec fn cells_fit_pre(
    f: FrameData,
    cs: Seq<CellData>,
    bs: Seq<Linear>,
    v: ViewData,
    pre: Seq<AssertData>,
) -> bool {
    forall|k: int| 0 <= k < cs.len() ==> cell_fits(f, #[trigger] cs[k], bs, v, pre)
}

/// Every word of `a` has an index that fits its table over the box.
#[verifier::opaque]
pub open spec fn words_fit(f: FrameData, a: AffineData, bs: Seq<Linear>) -> bool {
    forall|k: int|
        0 <= k < a.words@.len() ==> {
            let w = (#[trigger] a.words@[k]).1;
            buffer_wf(f, w.buffer.0 as int) && fits(
                f,
                w.buffer.0 as int,
                w.index.den(),
                bs,
                word_width(w.kind.den()) as int,
                word_width(w.kind.den()) as int,
            )
        }
}

/// View `v` of an event whose facts are `pre` stays in bounds.
#[verifier::opaque]
pub open spec fn view_fits_pre(f: FrameData, v: ViewData, pre: Seq<AssertData>) -> bool {
    &&& v.rank == v.bounds@.len()
    &&& cells_fit_pre(f, v.cells@, linears_den(v.bounds@), v, pre)
    &&& cells_fit_pre(f, v.write_units@, linears_den(v.bounds@), v, pre)
    &&& forall|k: int|
        0 <= k < v.guards@.len() ==> words_fit(f, #[trigger] v.guards@[k], linears_den(v.bounds@))
}

fn check_cells_fit_given_facts(
    f: &FrameData,
    cs: &Vec<CellData>,
    v: &ViewData,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> cells_fit_pre(*f, cs@, linears_den(v.bounds@), *v, pre@),
{
    proof {
        reveal(cells_fit_pre);
    }
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            forall|j: int|
                0 <= j < k ==> cell_fits(*f, #[trigger] cs@[j], linears_den(v.bounds@), *v, pre@),
        decreases cs@.len() - k,
    {
        proof {
            reveal(cells_fit_pre);
        }
        let c = &cs[k];
        let ok = if c.offset.words.is_empty() {
            check_range_in_buffer(f, c.buffer.0, &c.offset.linear, &v.bounds, 1, c.width, steps)
        } else {
            check_paged_cell_fits(f, c, &v.bounds, v, pre, steps)
        };
        if !ok {
            return false;
        }
        k += 1;
    }
    true
}

/// `words_fit`, soundly.
pub fn check_words_fit(f: &FrameData, a: &AffineData, bs: &Vec<LinearData>, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> words_fit(*f, *a, linears_den(bs@)),
{
    proof {
        reveal(fits);
        reveal(words_fit);
    }
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            forall|j: int|
                0 <= j < k ==> {
                    let w = (#[trigger] a.words@[j]).1;
                    buffer_wf(*f, w.buffer.0 as int) && fits(
                        *f,
                        w.buffer.0 as int,
                        w.index.den(),
                        linears_den(bs@),
                        word_width(w.kind.den()) as int,
                        word_width(w.kind.den()) as int,
                    )
                },
        decreases a.words@.len() - k,
    {
        proof {
            reveal(fits);
            reveal(words_fit);
        }
        let w = &a.words[k].1;
        let n = kind_width(&w.kind);
        if !check_range_in_buffer(f, w.buffer.0, &w.index, bs, n as i64, n, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// **The in-bounds check of one view** of an event whose facts are `pre`, sound.
pub fn check_view_fits_given_facts(
    f: &FrameData,
    v: &ViewData,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> view_fits_pre(*f, *v, pre@),
{
    proof {
        reveal(view_fits_pre);
        reveal(words_fit);
    }
    if v.rank != v.bounds.len() as u64 || !check_cells_fit_given_facts(f, &v.cells, v, pre, steps)
        || !check_cells_fit_given_facts(f, &v.write_units, v, pre, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            forall|j: int|
                0 <= j < k ==> words_fit(*f, #[trigger] v.guards@[j], linears_den(v.bounds@)),
        decreases v.guards@.len() - k,
    {
        proof {
            reveal(view_fits_pre);
            reveal(words_fit);
        }
        if !check_words_fit(f, &v.guards[k], &v.bounds, steps) {
            return false;
        }
        k += 1;
    }
    true
}

// ---------------------------------------------------------------- Views that load no page number,
// at any memory
/// Every cell loads no word and fits.
#[verifier::opaque]
pub open spec fn cells_fit(f: FrameData, cs: Seq<CellData>, bs: Seq<Linear>) -> bool {
    forall|k: int|
        0 <= k < cs.len() ==> {
            let c = #[trigger] cs[k];
            c.offset.words@.len() == 0 && buffer_wf(f, c.buffer.0 as int) && fits(
                f,
                c.buffer.0 as int,
                c.offset.linear.den(),
                bs,
                1,
                c.width as int,
            )
        }
}

/// The view stays in bounds and its cells load no word: no fact and no memory matters.
#[verifier::opaque]
pub open spec fn view_fits(f: FrameData, v: ViewData) -> bool {
    &&& v.rank == v.bounds@.len()
    &&& cells_fit(f, v.cells@, linears_den(v.bounds@))
    &&& cells_fit(f, v.write_units@, linears_den(v.bounds@))
    &&& forall|k: int|
        0 <= k < v.guards@.len() ==> words_fit(f, #[trigger] v.guards@[k], linears_den(v.bounds@))
}

proof fn lemma_cells_fit_pre(
    f: FrameData,
    cs: Seq<CellData>,
    bs: Seq<Linear>,
    v: ViewData,
    pre: Seq<AssertData>,
)
    requires
        cells_fit(f, cs, bs),
    ensures
        cells_fit_pre(f, cs, bs, v, pre),
{
    reveal(cells_fit);
    reveal(cells_fit_pre);
    assert forall|k: int| 0 <= k < cs.len() implies cell_fits(f, #[trigger] cs[k], bs, v, pre) by {}
}

/// Such a view fits whatever its event's facts are.
pub proof fn lemma_view_fits_pre(f: FrameData, v: ViewData, pre: Seq<AssertData>)
    requires
        view_fits(f, v),
    ensures
        view_fits_pre(f, v, pre),
{
    reveal(view_fits);
    reveal(view_fits_pre);
    lemma_cells_fit_pre(f, v.cells@, linears_den(v.bounds@), v, pre);
    lemma_cells_fit_pre(f, v.write_units@, linears_den(v.bounds@), v, pre);
}

fn check_cells_fit(f: &FrameData, cs: &Vec<CellData>, bs: &Vec<LinearData>, steps: &mut u64) -> (ok:
    bool)
    ensures
        ok ==> cells_fit(*f, cs@, linears_den(bs@)),
{
    proof {
        reveal(cells_fit);
        reveal(fits);
    }
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            forall|j: int|
                0 <= j < k ==> {
                    let c = #[trigger] cs@[j];
                    c.offset.words@.len() == 0 && buffer_wf(*f, c.buffer.0 as int) && fits(
                        *f,
                        c.buffer.0 as int,
                        c.offset.linear.den(),
                        linears_den(bs@),
                        1,
                        c.width as int,
                    )
                },
        decreases cs@.len() - k,
    {
        proof {
            reveal(cells_fit);
            reveal(fits);
        }
        let c = &cs[k];
        if !c.offset.words.is_empty() || !check_range_in_buffer(
            f,
            c.buffer.0,
            &c.offset.linear,
            bs,
            1,
            c.width,
            steps,
        ) {
            return false;
        }
        k += 1;
    }
    true
}

/// **The in-bounds check of one view**, sound (`lemma_view_in`).
pub fn check_view_fits(f: &FrameData, v: &ViewData, steps: &mut u64) -> (ok: bool)
    ensures
        ok ==> view_fits(*f, *v),
{
    proof {
        reveal(view_fits);
        reveal(words_fit);
    }
    if v.rank != v.bounds.len() as u64 || !check_cells_fit(f, &v.cells, &v.bounds, steps)
        || !check_cells_fit(f, &v.write_units, &v.bounds, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            forall|j: int|
                0 <= j < k ==> words_fit(*f, #[trigger] v.guards@[j], linears_den(v.bounds@)),
        decreases v.guards@.len() - k,
    {
        proof {
            reveal(view_fits);
            reveal(words_fit);
        }
        if !check_words_fit(f, &v.guards[k], &v.bounds, steps) {
            return false;
        }
        k += 1;
    }
    true
}

proof fn lemma_cells_in(
    m: Mem,
    args: Args,
    f: FrameData,
    pt: Point,
    cs: Seq<CellData>,
    bs: Seq<Linear>,
)
    requires
        params_in(args, f.params@),
        at_box(args, pt, bs),
        forall|b: int| 0 <= b < f.buffers@.len() ==> #[trigger] buf_ready(args, f, b),
        cells_fit(f, cs, bs),
    ensures
        cells_in(m, args, f.den(), pt, cells_den(cs)),
{
    reveal(cells_fit);
    reveal(cells_in);
    reveal(params_in);
    assert forall|k: int| 0 <= k < cs.len() implies cell_in(
        m,
        args,
        f.den(),
        pt,
        #[trigger] cells_den(cs)[k],
    ) by {
        let b = cs[k].buffer.0 as int;
        assert(buf_ready(args, f, b));
        lemma_cell_in(m, args, f, pt, cs[k], bs);
    }
}

/// **A view that passes stays inside its buffers**, for every argument the frame admits, whatever
/// memory holds.
pub proof fn lemma_view_in(d: Deployment, q: nat, args: Args, m: Mem, f: FrameData, v: ViewData)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
        view_fits(f, v),
    ensures
        view_in(m, args, f.den(), v.den()),
{
    reveal(cells_in);
    reveal(view_fits);
    reveal(view_in);
    reveal(words_fit);
    reveal(words_in);
    reveal(ViewData::den);
    let (g, w, bs) = (f.den(), v.den(), linears_den(v.bounds@));
    lemma_frame_params(d, q, args, f);
    assert forall|pt: Point| #[trigger] in_box(args, pt, w.rank, w.bounds) implies cells_in(
        m,
        args,
        g,
        pt,
        w.cells,
    ) && cells_in(m, args, g, pt, w.write_units) && forall|k: int|
        0 <= k < w.guards.len() ==> words_in(args, g, pt, #[trigger] w.guards[k]) by {
        assert(at_box(args, pt, bs));
        lemma_cells_in(m, args, f, pt, v.cells@, bs);
        lemma_cells_in(m, args, f, pt, v.write_units@, bs);
        assert forall|k: int| 0 <= k < w.guards.len() implies words_in(
            args,
            g,
            pt,
            #[trigger] w.guards[k],
        ) by {
            let a = v.guards@[k];
            assert(words_fit(f, a, bs));
            assert forall|j: int| 0 <= j < a.words@.len() implies word_in(
                args,
                g,
                pt,
                (#[trigger] a.den().words[j]).1,
            ) by {
                let b = a.words@[j].1.buffer.0 as int;
                assert(buf_ready(args, f, b));
                lemma_word_in(args, f, pt, a.words@[j].1, bs);
            }
        }
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_spec::model::value::WordKindData;

    fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
        LinearData {
            constant: c,
            terms,
            stride_terms: vec![],
        }
    }

    fn aff(l: LinearData, words: Vec<(i64, WordData)>) -> AffineData {
        AffineData { linear: l, words }
    }

    /// Parameter 0 is the row count, 1..=8. Buffer 0 is rows x 16 floats; buffer 1 is 8 index
    /// words.
    fn frame() -> FrameData {
        let tiles = vec![
            lin(0, vec![(64, VarData::Param(ParamIx(0)))]),
            lin(32, vec![]),
        ];
        let buf = |first| BufferData {
            alloc: 0,
            first,
            count: 1,
        };
        FrameData {
            params: vec![(1, 8)],
            allocs: vec![AllocData { device: 0, tiles }],
            buffers: vec![buf(0), buf(1)],
        }
    }

    /// Rows x `cols` floats from byte `at`, with a guard loading index word `row + word`.
    fn view(at: i64, cols: i64, word: i64) -> ViewData {
        let cell = || CellData {
            buffer: BufferIx(0),
            offset: aff(
                lin(at, vec![(64, VarData::Dim(0)), (4, VarData::Dim(1))]),
                vec![],
            ),
            width: 4,
        };
        let guard = aff(
            lin(0, vec![]),
            vec![(
                1,
                WordData {
                    buffer: BufferIx(1),
                    index: lin(word, vec![(1, VarData::Dim(0))]),
                    kind: WordKindData::U32,
                },
            )],
        );
        ViewData {
            rank: 2,
            bounds: vec![
                lin(0, vec![(1, VarData::Param(ParamIx(0)))]),
                lin(cols, vec![]),
            ],
            guards: vec![guard],
            cells: vec![cell()],
            write_units: vec![cell()],
            codec: 0,
            lane: lin(0, vec![]),
        }
    }

    #[test]
    fn size_and_offset_may_grow_together() {
        assert!(check_view_fits(&frame(), &view(0, 16, 0), &mut 0));
    }

    /// Positions `0..=start + t` of 64 positions of 32 bytes, for tokens `t` below `n`: `start` is
    /// parameter 0 and `n` parameter 1.
    fn window(most: i64, extra: i64) -> bool {
        let tiles = vec![lin(2048, vec![])];
        let f = FrameData {
            params: vec![(0, most), (1, 8)],
            allocs: vec![AllocData { device: 0, tiles }],
            buffers: vec![BufferData {
                alloc: 0,
                first: 0,
                count: 1,
            }],
        };
        let cell = CellData {
            buffer: BufferIx(0),
            offset: aff(
                lin(0, vec![(32, VarData::Dim(1)), (4, VarData::Dim(2))]),
                vec![],
            ),
            width: 4,
        };
        let bounds = vec![
            lin(0, vec![(1, VarData::Param(ParamIx(1)))]),
            lin(
                extra,
                vec![(1, VarData::Param(ParamIx(0))), (1, VarData::Dim(0))],
            ),
            lin(8, vec![]),
        ];
        let v = ViewData {
            rank: 3,
            bounds,
            guards: vec![],
            cells: vec![cell],
            write_units: vec![],
            codec: 0,
            lane: lin(0, vec![]),
        };
        check_view_fits(&f, &v, &mut 0)
    }

    #[test]
    fn a_window_may_grow_with_the_token() {
        assert!(window(56, 1));
        // One more earlier position, or a window one longer, runs past the last position.
        assert!(!window(57, 1));
        assert!(!window(56, 2));
    }

    #[test]
    fn views_past_an_end_are_refused() {
        let f = frame();
        // One column too many; four bytes late; four bytes early; an index word past, then before,
        // its table.
        assert!(!check_view_fits(&f, &view(0, 17, 0), &mut 0));
        assert!(!check_view_fits(&f, &view(4, 16, 0), &mut 0));
        assert!(!check_view_fits(&f, &view(-4, 16, 0), &mut 0));
        assert!(!check_view_fits(&f, &view(0, 16, 1), &mut 0));
        assert!(!check_view_fits(&f, &view(0, 16, -1), &mut 0));
    }
}
