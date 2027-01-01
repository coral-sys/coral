//! **Every byte that the views of an event touch lies in one of the arrays** (`check_reads_held`,
//! `check_writes_held`), whatever the plan's numbers and the memory are, if the event's facts about
//! whole numbers hold.
//!
//! A cell whose place is a term of the point is reckoned by its range. One whose place is named by
//! a word of memory, as a page of the attention is, needs an array that is the whole buffer: that
//! it stays in the buffer is what the plan's own check of the view shows.
use crate::places::*;
use crate::steps::*;
use coral_plan_analysis::box_ranges::*;
use coral_plan_analysis::inside::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::paged::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::*;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::touch::*;
use coral_plan_ir::data::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;

verus! {

/// Every word that term `a` loads over the box `bs` is held.
#[verifier::opaque]
spec fn words_held(f: FrameData, ps: Seq<ArrayPlace>, a: AffineData, bs: Seq<Linear>) -> bool {
    forall|args: Args, pt: Point, x: Addr|
        #![trigger ready(args, f), affine_reads(args, pt, a.den()).contains(x)]
        ready(args, f) && at_box(args, pt, bs) && affine_reads(args, pt, a.den()).contains(x)
            ==> held(args, ps, x)
}

/// Every byte of cell `c` at the points of view `v` is held, where the facts `pre` hold.
#[verifier::opaque]
spec fn cell_held(
    f: FrameData,
    ps: Seq<ArrayPlace>,
    c: CellData,
    v: ViewData,
    pre: Seq<AssertData>,
) -> bool {
    forall|args: Args, m: Mem, pt: Point, x: Addr|
        #![trigger ready(args, f), cell_bytes(m, args, pt, c.den()).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && point_ok(m, args, v.den(), pt)
            && cell_bytes(m, args, pt, c.den()).contains(x) ==> held(args, ps, x)
}

/// No point is in the box of view `v`.
#[verifier::opaque]
spec fn no_point(f: FrameData, v: ViewData) -> bool {
    forall|args: Args, pt: Point|
        params_in(args, f.params@) ==> !#[trigger] in_box(args, pt, v.den().rank, v.den().bounds)
}

/// Every byte that a read through `v` touches is held.
#[verifier::opaque]
spec fn read_held(f: FrameData, ps: Seq<ArrayPlace>, v: ViewData, pre: Seq<AssertData>) -> bool {
    forall|args: Args, m: Mem, x: Addr|
        #![trigger ready(args, f), view_footprint(m, args, v.den()).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && view_footprint(
            m,
            args,
            v.den(),
        ).contains(x) ==> held(args, ps, x)
}

/// Every byte that a write through `v` may store is held.
#[verifier::opaque]
spec fn write_held(f: FrameData, ps: Seq<ArrayPlace>, v: ViewData, pre: Seq<AssertData>) -> bool {
    forall|args: Args, m: Mem, x: Addr|
        #![trigger ready(args, f), view_write_bytes(m, args, v.den()).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && view_write_bytes(
            m,
            args,
            v.den(),
        ).contains(x) ==> held(args, ps, x)
}

/// Every byte that the reads `vs` touch is held.
#[verifier::opaque]
pub open spec fn reads_held(
    f: FrameData,
    ps: Seq<ArrayPlace>,
    vs: Seq<ViewData>,
    pre: Seq<AssertData>,
) -> bool {
    forall|args: Args, m: Mem, x: Addr|
        #![trigger ready(args, f), views_footprint(m, args, views_den(vs)).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && views_footprint(
            m,
            args,
            views_den(vs),
        ).contains(x) ==> held(args, ps, x)
}

/// Every byte that the writes `vs` may store is held.
#[verifier::opaque]
pub open spec fn writes_held(
    f: FrameData,
    ps: Seq<ArrayPlace>,
    vs: Seq<ViewData>,
    pre: Seq<AssertData>,
) -> bool {
    forall|args: Args, m: Mem, x: Addr|
        #![trigger ready(args, f), views_write_bytes(m, args, views_den(vs)).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && views_write_bytes(
            m,
            args,
            views_den(vs),
        ).contains(x) ==> held(args, ps, x)
}

/// Whether the box of `v` has no point at any step of the server.
fn check_no_point(f: &FrameData, v: &ViewData) -> (r: bool)
    ensures
        r ==> no_point(*f, *v),
{
    let mut k: usize = 0;
    while k < v.bounds.len()
        invariant
            k <= v.bounds@.len(),
        decreases v.bounds@.len() - k,
    {
        if let Some(n) = fixed(f, &v.bounds[k], v.bounds.len()) {
            if n <= 0 {
                proof {
                    reveal(no_point);
                    reveal(ViewData::den);
                    let bs = v.den().bounds;
                    assert(bs[k as int] == v.bounds@[k as int].den());
                    assert forall|args: Args, pt: Point|
                        params_in(args, f.params@) implies !#[trigger] in_box(
                        args,
                        pt,
                        v.den().rank,
                        bs,
                    ) by {
                        if in_box(args, pt, v.den().rank, bs) {
                            assert(pt.len() == v.bounds@.len());
                            assert(eval_linear(args, pt, bs[k as int]) == Some(n as int));
                        }
                    }
                }
                return true;
            }
        }
        k += 1;
    }
    false
}

/// Whether word `w` of a term over the box `bs` is held.
fn check_word_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    w: &WordData,
    bs: &Vec<LinearData>,
    ds: &Option<Vec<Ivl>>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        ds matches Some(x) ==> box_in(*f, linears_den(bs@), x@),
    ensures
        ok ==> forall|args: Args, pt: Point, x: Addr|
            #![trigger ready(args, *f), word_bytes(args, pt, w.den()).contains(x)]
            ready(args, *f) && at_box(args, pt, linears_den(bs@)) && word_bytes(
                args,
                pt,
                w.den(),
            ).contains(x) ==> held(args, ps@, x),
{
    let n = kind_width(&w.kind);
    let ghost k = n as int;
    if let Some(ds) = ds {
        if let Some(s) = linear_range(&w.index, &f.params, ds) {
            proof {
                // A word has 1, 4 or 8 bytes.
                if n == 1 {
                    assert(s.0 * n == s.0 && s.1 * n == s.1);
                } else if n == 4 {
                    assert(s.0 * n == s.0 * 4 && s.1 * n == s.1 * 4);
                } else {
                    assert(s.0 * n == s.0 * 8 && s.1 * n == s.1 * 8);
                }
            }
            let from = s.0 as i128 * n as i128;
            let to = s.1 as i128 * n as i128 + n as i128;
            if check_range(ps, w.buffer.0, from, to) {
                proof {
                    assert forall|args: Args, pt: Point, x: Addr|
                        #![trigger ready(args, *f), word_bytes(args, pt, w.den()).contains(x)]
                        ready(args, *f) && at_box(args, pt, linears_den(bs@)) && word_bytes(
                            args,
                            pt,
                            w.den(),
                        ).contains(x) implies held(args, ps@, x) by {
                        reveal(ready);
                        assert(in_ranges(args, pt, f.params@, ds@)) by {
                            reveal(box_in);
                        }
                        let i = eval_linear(args, pt, w.index.den());
                        assert(val_in(i, s));
                        let i = i->Some_0;
                        lemma_mul_inequality(s.0 as int, i, k);
                        lemma_mul_inequality(i, s.1 as int, k);
                        lemma_mul_is_commutative(k, i);
                        lemma_range_held(
                            args,
                            ps@,
                            w.buffer.0,
                            (from as int, to as int),
                            k * i,
                            n as nat,
                            x,
                        );
                    }
                }
                return true;
            }
        }
    }
    if check_range_in_buffer(f, w.buffer.0, &w.index, bs, n as i64, n, steps) && check_whole(
        f,
        ps,
        w.buffer.0,
        steps,
    ) {
        proof {
            assert forall|args: Args, pt: Point, x: Addr|
                #![trigger ready(args, *f), word_bytes(args, pt, w.den()).contains(x)]
                ready(args, *f) && at_box(args, pt, linears_den(bs@)) && word_bytes(
                    args,
                    pt,
                    w.den(),
                ).contains(x) implies held(args, ps@, x) by {
                reveal(ready);
                assert(buf_ready(args, *f, w.buffer.0 as int));
                lemma_word_in(args, *f, pt, *w, linears_den(bs@));
                lemma_whole_held(args, *f, ps@, w.buffer.0, x);
            }
        }
        return true;
    }
    false
}

/// The words of a term, held one by one.
proof fn lemma_words_held(f: FrameData, ps: Seq<ArrayPlace>, a: AffineData, bs: Seq<Linear>)
    requires
        forall|j: int, args: Args, pt: Point, x: Addr|
            #![trigger ready(args, f), word_bytes(args, pt, a.words@[j].1.den()).contains(x)]
            0 <= j < a.words@.len() && ready(args, f) && at_box(args, pt, bs) && word_bytes(
                args,
                pt,
                a.words@[j].1.den(),
            ).contains(x) ==> held(args, ps, x),
    ensures
        words_held(f, ps, a, bs),
{
    reveal(words_held);
    reveal(affine_reads);
    assert forall|args: Args, pt: Point, x: Addr|
        #![trigger ready(args, f), affine_reads(args, pt, a.den()).contains(x)]
        ready(args, f) && at_box(args, pt, bs) && affine_reads(args, pt, a.den()).contains(
            x,
        ) implies held(args, ps, x) by {
        let ws = a.den().words;
        let j = choose|j: int|
            0 <= j < ws.len() && #[trigger] word_bytes(args, pt, ws[j].1).contains(x);
        assert(ws[j].1 == a.words@[j].1.den());
        assert(word_bytes(args, pt, a.words@[j].1.den()).contains(x));
    }
}

/// `words_held`, soundly.
fn check_words_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    a: &AffineData,
    bs: &Vec<LinearData>,
    ds: &Option<Vec<Ivl>>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        ds matches Some(x) ==> box_in(*f, linears_den(bs@), x@),
    ensures
        ok ==> words_held(*f, ps@, *a, linears_den(bs@)),
{
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            ds matches Some(x) ==> box_in(*f, linears_den(bs@), x@),
            forall|j: int, args: Args, pt: Point, x: Addr|
                #![trigger ready(args, *f), word_bytes(args, pt, a.words@[j].1.den()).contains(x)]
                0 <= j < k && ready(args, *f) && at_box(args, pt, linears_den(bs@)) && word_bytes(
                    args,
                    pt,
                    a.words@[j].1.den(),
                ).contains(x) ==> held(args, ps@, x),
        decreases a.words@.len() - k,
    {
        if !check_word_held(f, ps, &a.words[k].1, bs, ds, steps) {
            return false;
        }
        k += 1;
    }
    proof {
        lemma_words_held(*f, ps@, *a, linears_den(bs@));
    }
    true
}

/// A view with what was found of it once.
pub(crate) struct Viewed<'a> {
    /// The view.
    pub(crate) view: &'a ViewData,
    /// The facts of its event.
    pub(crate) pre: Ghost<Seq<AssertData>>,
    /// The ranges of its coordinates, if they are known.
    pub(crate) ds: Option<Vec<Ivl>>,
    /// Whether the plan's own check has shown that its cells stay in their buffers.
    pub(crate) fits: bool,
}

impl Viewed<'_> {
    /// It was found in this frame.
    pub(crate) open spec fn right(&self, f: FrameData) -> bool {
        &&& self.view.rank == self.view.bounds@.len()
        &&& self.ds matches Some(x) ==> box_in(f, linears_den(self.view.bounds@), x@)
        &&& self.fits ==> view_fits_pre(f, *self.view, self.pre@)
    }
}

/// What is found of a view once. `None`: its rank is not that of its bounds.
pub(crate) fn view_once<'a>(
    f: &FrameData,
    v: &'a ViewData,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (r: Option<Viewed<'a>>)
    ensures
        r matches Some(x) ==> x.right(*f) && *x.view == *v && x.pre@ == pre@,
{
    if v.rank != v.bounds.len() as u64 {
        return None;
    }
    Some(
        Viewed {
            view: v,
            pre: Ghost(pre@),
            ds: find_box_ranges(f, &v.bounds),
            fits: check_view_fits_given_facts(f, v, pre, steps),
        },
    )
}

/// `cell_held`, soundly, for a cell of the view.
fn check_cell_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    c: &CellData,
    x: &Viewed<'_>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        x.right(*f),
        x.fits ==> cell_fits(*f, *c, linears_den(x.view.bounds@), *x.view, x.pre@),
    ensures
        ok ==> cell_held(*f, ps@, *c, *x.view, x.pre@),
{
    let (v, pre, ds, fits) = (x.view, x.pre, &x.ds, x.fits);
    if c.offset.words.is_empty() {
        if let Some(ds) = ds {
            if let Some(s) = linear_range(&c.offset.linear, &f.params, ds) {
                let (from, to) = (s.0 as i128, s.1 as i128 + c.width as i128);
                if check_range(ps, c.buffer.0, from, to) {
                    proof {
                        reveal(cell_held);
                        assert forall|args: Args, m: Mem, pt: Point, x: Addr|
                            #![trigger ready(args, *f), cell_bytes(m, args, pt, c.den()).contains(x)]
                            ready(args, *f) && ints_hold(asserts_den(pre@), m, args) && point_ok(
                                m,
                                args,
                                v.den(),
                                pt,
                            ) && cell_bytes(m, args, pt, c.den()).contains(x) implies held(
                            args,
                            ps@,
                            x,
                        ) by {
                            reveal(ready);
                            reveal(ViewData::den);
                            reveal(sum_words);
                            assert(at_box(args, pt, linears_den(v.bounds@)));
                            assert(in_ranges(args, pt, f.params@, ds@)) by {
                                reveal(box_in);
                            }
                            let o = eval_linear(args, pt, c.offset.linear.den());
                            assert(val_in(o, s));
                            lemma_range_held(
                                args,
                                ps@,
                                c.buffer.0,
                                (from as int, to as int),
                                o->Some_0,
                                c.width as nat,
                                x,
                            );
                        }
                    }
                    return true;
                }
            }
        }
    }
    if !fits || !check_whole(f, ps, c.buffer.0, steps) {
        return false;
    }
    proof {
        reveal(cell_held);
        assert forall|args: Args, m: Mem, pt: Point, x: Addr|
            #![trigger ready(args, *f), cell_bytes(m, args, pt, c.den()).contains(x)]
            ready(args, *f) && ints_hold(asserts_den(pre@), m, args) && point_ok(
                m,
                args,
                v.den(),
                pt,
            ) && cell_bytes(m, args, pt, c.den()).contains(x) implies held(args, ps@, x) by {
            reveal(ready);
            reveal(ViewData::den);
            let bs = linears_den(v.bounds@);
            assert(at_box(args, pt, bs));
            assert(buf_ready(args, *f, c.buffer.0 as int));
            if c.offset.words@.len() == 0 && coral_plan_analysis::inside::fits(
                *f,
                c.buffer.0 as int,
                c.offset.linear.den(),
                bs,
                1,
                c.width as int,
            ) {
                lemma_cell_in(m, args, *f, pt, *c, bs);
            } else {
                lemma_paged_cell_in(m, args, *f, pt, *c, *v, pre@);
            }
            lemma_whole_held(args, *f, ps@, c.buffer.0, x);
        }
    }
    true
}

/// `cell_held` of each cell of `cs`.
fn check_cells_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    cs: &Vec<CellData>,
    x: &Viewed<'_>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        x.right(*f),
        x.fits ==> cells_fit_pre(*f, cs@, linears_den(x.view.bounds@), *x.view, x.pre@),
    ensures
        ok ==> forall|k: int|
            0 <= k < cs@.len() ==> cell_held(*f, ps@, #[trigger] cs@[k], *x.view, x.pre@),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            x.right(*f),
            x.fits ==> cells_fit_pre(*f, cs@, linears_den(x.view.bounds@), *x.view, x.pre@),
            forall|j: int| 0 <= j < k ==> cell_held(*f, ps@, #[trigger] cs@[j], *x.view, x.pre@),
        decreases cs@.len() - k,
    {
        proof {
            reveal(cells_fit_pre);
        }
        if !check_cell_held(f, ps, &cs[k], x, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// Whether the words that name the places of `cs` are held.
fn check_offsets_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    cs: &Vec<CellData>,
    bs: &Vec<LinearData>,
    ds: &Option<Vec<Ivl>>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        ds matches Some(x) ==> box_in(*f, linears_den(bs@), x@),
    ensures
        ok ==> forall|k: int|
            0 <= k < cs@.len() ==> words_held(
                *f,
                ps@,
                (#[trigger] cs@[k]).offset,
                linears_den(bs@),
            ),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            ds matches Some(x) ==> box_in(*f, linears_den(bs@), x@),
            forall|j: int|
                0 <= j < k ==> words_held(*f, ps@, (#[trigger] cs@[j]).offset, linears_den(bs@)),
        decreases cs@.len() - k,
    {
        if !check_words_held(f, ps, &cs[k].offset, bs, ds, steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `read_held`, soundly.
fn check_read_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    v: &ViewData,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> read_held(*f, ps@, *v, pre@),
{
    if check_no_point(f, v) {
        proof {
            reveal(no_point);
            reveal(read_held);
            reveal(ready);
            reveal(view_footprint);
        }
        return true;
    }
    let Some(one) = view_once(f, v, pre, steps) else {
        return false;
    };
    proof {
        reveal(view_fits_pre);
    }
    if !check_cells_held(f, ps, &v.cells, &one, steps) || !check_offsets_held(
        f,
        ps,
        &v.cells,
        &v.bounds,
        &one.ds,
        steps,
    ) || !check_offsets_held(f, ps, &v.write_units, &v.bounds, &one.ds, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            one.right(*f) && one.view == v,
            forall|j: int|
                0 <= j < k ==> words_held(*f, ps@, #[trigger] v.guards@[j], linears_den(v.bounds@)),
        decreases v.guards@.len() - k,
    {
        if !check_words_held(f, ps, &v.guards[k], &v.bounds, &one.ds, steps) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(read_held);
        assert forall|args: Args, m: Mem, x: Addr|
            #![trigger ready(args, *f), view_footprint(m, args, v.den()).contains(x)]
            ready(args, *f) && ints_hold(asserts_den(pre@), m, args) && view_footprint(
                m,
                args,
                v.den(),
            ).contains(x) implies held(args, ps@, x) by {
            lemma_read_held(m, args, *f, ps@, *v, pre@, x);
        }
    }
    true
}

/// Every index word of view `v`, over its box, is held.
#[verifier::opaque]
pub(crate) open spec fn index_held(f: FrameData, ps: Seq<ArrayPlace>, v: ViewData) -> bool {
    forall|args: Args, x: Addr|
        #![trigger ready(args, f), view_index_words(args, v.den()).contains(x)]
        ready(args, f) && view_index_words(args, v.den()).contains(x) ==> held(args, ps, x)
}

/// `index_held`, soundly.
pub(crate) fn check_index_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    v: &ViewData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> index_held(*f, ps@, *v),
{
    let none: Vec<AssertData> = Vec::new();
    let Some(one) = view_once(f, v, &none, steps) else {
        return false;
    };
    if !check_offsets_held(f, ps, &v.cells, &v.bounds, &one.ds, steps) || !check_offsets_held(
        f,
        ps,
        &v.write_units,
        &v.bounds,
        &one.ds,
        steps,
    ) {
        return false;
    }
    let mut k: usize = 0;
    while k < v.guards.len()
        invariant
            k <= v.guards@.len(),
            one.right(*f) && one.view == v,
            forall|j: int|
                0 <= j < k ==> words_held(*f, ps@, #[trigger] v.guards@[j], linears_den(v.bounds@)),
        decreases v.guards@.len() - k,
    {
        if !check_words_held(f, ps, &v.guards[k], &v.bounds, &one.ds, steps) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(index_held);
        assert forall|args: Args, x: Addr|
            #![trigger ready(args, *f), view_index_words(args, v.den()).contains(x)]
            ready(args, *f) && view_index_words(args, v.den()).contains(x) implies held(
            args,
            ps@,
            x,
        ) by {
            lemma_index_held(args, *f, ps@, *v, x);
        }
    }
    true
}

/// The words of a view, held one by one, are all of them.
proof fn lemma_index_held(args: Args, f: FrameData, ps: Seq<ArrayPlace>, v: ViewData, x: Addr)
    requires
        ready(args, f),
        v.rank == v.bounds@.len(),
        forall|k: int|
            0 <= k < v.cells@.len() ==> words_held(
                f,
                ps,
                (#[trigger] v.cells@[k]).offset,
                linears_den(v.bounds@),
            ),
        forall|k: int|
            0 <= k < v.write_units@.len() ==> words_held(
                f,
                ps,
                (#[trigger] v.write_units@[k]).offset,
                linears_den(v.bounds@),
            ),
        forall|k: int|
            0 <= k < v.guards@.len() ==> words_held(
                f,
                ps,
                #[trigger] v.guards@[k],
                linears_den(v.bounds@),
            ),
        view_index_words(args, v.den()).contains(x),
    ensures
        held(args, ps, x),
{
    reveal(ViewData::den);
    let (w, bs) = (v.den(), linears_den(v.bounds@));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, w.rank, w.bounds) && (guards_reads(args, pt, w.guards).contains(x)
            || cells_reads(args, pt, w.cells).contains(x) || cells_reads(
            args,
            pt,
            w.write_units,
        ).contains(x));
    assert(at_box(args, pt, bs));
    reveal(words_held);
    if guards_reads(args, pt, w.guards).contains(x) {
        let k = choose|k: int|
            0 <= k < w.guards.len() && #[trigger] affine_reads(args, pt, w.guards[k]).contains(x);
        assert(w.guards[k] == v.guards@[k].den());
        assert(words_held(f, ps, v.guards@[k], bs));
    } else if cells_reads(args, pt, w.cells).contains(x) {
        let k = choose|k: int|
            0 <= k < w.cells.len() && #[trigger] affine_reads(args, pt, w.cells[k].offset).contains(
                x,
            );
        assert(w.cells[k].offset == v.cells@[k].offset.den());
        assert(words_held(f, ps, v.cells@[k].offset, bs));
    } else {
        let k = choose|k: int|
            0 <= k < w.write_units.len() && #[trigger] affine_reads(
                args,
                pt,
                w.write_units[k].offset,
            ).contains(x);
        assert(w.write_units[k].offset == v.write_units@[k].offset.den());
        assert(words_held(f, ps, v.write_units@[k].offset, bs));
    }
}

/// The parts of a view that is read, held one by one, are the whole.
proof fn lemma_read_held(
    m: Mem,
    args: Args,
    f: FrameData,
    ps: Seq<ArrayPlace>,
    v: ViewData,
    pre: Seq<AssertData>,
    x: Addr,
)
    requires
        ready(args, f),
        ints_hold(asserts_den(pre), m, args),
        v.rank == v.bounds@.len(),
        forall|k: int| 0 <= k < v.cells@.len() ==> cell_held(f, ps, #[trigger] v.cells@[k], v, pre),
        forall|k: int|
            0 <= k < v.cells@.len() ==> words_held(
                f,
                ps,
                (#[trigger] v.cells@[k]).offset,
                linears_den(v.bounds@),
            ),
        forall|k: int|
            0 <= k < v.write_units@.len() ==> words_held(
                f,
                ps,
                (#[trigger] v.write_units@[k]).offset,
                linears_den(v.bounds@),
            ),
        forall|k: int|
            0 <= k < v.guards@.len() ==> words_held(
                f,
                ps,
                #[trigger] v.guards@[k],
                linears_den(v.bounds@),
            ),
        view_footprint(m, args, v.den()).contains(x),
    ensures
        held(args, ps, x),
{
    reveal(ViewData::den);
    reveal(view_footprint);
    reveal(guards_reads);
    reveal(cells_reads);
    reveal(cells_bytes);
    let (w, bs) = (v.den(), linears_den(v.bounds@));
    let pt = choose|pt: Point| #[trigger]
        in_box(args, pt, w.rank, w.bounds) && (guards_reads(args, pt, w.guards).contains(x)
            || cells_reads(args, pt, w.cells).contains(x) || cells_reads(
            args,
            pt,
            w.write_units,
        ).contains(x) || (guards_hold(m, args, pt, w.guards) && cells_bytes(
            m,
            args,
            pt,
            w.cells,
        ).contains(x)));
    assert(at_box(args, pt, bs));
    if guards_reads(args, pt, w.guards).contains(x) {
        let k = choose|k: int|
            0 <= k < w.guards.len() && #[trigger] affine_reads(args, pt, w.guards[k]).contains(x);
        assert(w.guards[k] == v.guards@[k].den());
        assert(words_held(f, ps, v.guards@[k], bs));
        reveal(words_held);
    } else if cells_reads(args, pt, w.cells).contains(x) {
        let k = choose|k: int|
            0 <= k < w.cells.len() && #[trigger] affine_reads(args, pt, w.cells[k].offset).contains(
                x,
            );
        assert(w.cells[k].offset == v.cells@[k].offset.den());
        assert(words_held(f, ps, v.cells@[k].offset, bs));
        reveal(words_held);
    } else if cells_reads(args, pt, w.write_units).contains(x) {
        let k = choose|k: int|
            0 <= k < w.write_units.len() && #[trigger] affine_reads(
                args,
                pt,
                w.write_units[k].offset,
            ).contains(x);
        assert(w.write_units[k].offset == v.write_units@[k].offset.den());
        assert(words_held(f, ps, v.write_units@[k].offset, bs));
        reveal(words_held);
    } else {
        let k = choose|k: int|
            0 <= k < w.cells.len() && #[trigger] cell_bytes(m, args, pt, w.cells[k]).contains(x);
        assert(w.cells[k] == v.cells@[k].den());
        assert(cell_held(f, ps, v.cells@[k], v, pre));
        assert(point_ok(m, args, w, pt));
        reveal(cell_held);
    }
}

/// The cells of a view that is written, held one by one.
proof fn lemma_write_held(f: FrameData, ps: Seq<ArrayPlace>, v: ViewData, pre: Seq<AssertData>)
    requires
        forall|k: int|
            0 <= k < v.write_units@.len() ==> cell_held(
                f,
                ps,
                #[trigger] v.write_units@[k],
                v,
                pre,
            ),
    ensures
        write_held(f, ps, v, pre),
{
    reveal(write_held);
    assert forall|args: Args, m: Mem, x: Addr|
        #![trigger ready(args, f), view_write_bytes(m, args, v.den()).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && view_write_bytes(
            m,
            args,
            v.den(),
        ).contains(x) implies held(args, ps, x) by {
        reveal(ViewData::den);
        reveal(view_write_bytes);
        reveal(cells_bytes);
        let w = v.den();
        let pt = choose|pt: Point| #[trigger]
            point_ok(m, args, w, pt) && cells_bytes(m, args, pt, w.write_units).contains(x);
        let k = choose|k: int|
            0 <= k < w.write_units.len() && #[trigger] cell_bytes(
                m,
                args,
                pt,
                w.write_units[k],
            ).contains(x);
        assert(w.write_units[k] == v.write_units@[k].den());
        assert(cell_held(f, ps, v.write_units@[k], v, pre));
        reveal(cell_held);
    }
}

/// `write_held`, soundly.
fn check_write_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    v: &ViewData,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> write_held(*f, ps@, *v, pre@),
{
    if check_no_point(f, v) {
        proof {
            reveal(no_point);
            reveal(write_held);
            reveal(ready);
            reveal(view_write_bytes);
        }
        return true;
    }
    let Some(one) = view_once(f, v, pre, steps) else {
        return false;
    };
    proof {
        reveal(view_fits_pre);
    }
    if !check_cells_held(f, ps, &v.write_units, &one, steps) {
        return false;
    }
    proof {
        lemma_write_held(*f, ps@, *v, pre@);
    }
    true
}

/// The views of a list, held one by one.
proof fn lemma_reads_held(
    f: FrameData,
    ps: Seq<ArrayPlace>,
    vs: Seq<ViewData>,
    pre: Seq<AssertData>,
)
    requires
        forall|j: int| 0 <= j < vs.len() ==> read_held(f, ps, #[trigger] vs[j], pre),
    ensures
        reads_held(f, ps, vs, pre),
{
    reveal(reads_held);
    assert forall|args: Args, m: Mem, x: Addr|
        #![trigger ready(args, f), views_footprint(m, args, views_den(vs)).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && views_footprint(
            m,
            args,
            views_den(vs),
        ).contains(x) implies held(args, ps, x) by {
        reveal(views_footprint);
        let ws = views_den(vs);
        let j = choose|j: int|
            0 <= j < ws.len() && #[trigger] view_footprint(m, args, ws[j]).contains(x);
        assert(ws[j] == vs[j].den());
        assert(read_held(f, ps, vs[j], pre));
        reveal(read_held);
    }
}

/// Whether every byte that the reads `vs` touch lies in one of the arrays.
pub fn check_reads_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    vs: &Vec<ViewData>,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> reads_held(*f, ps@, vs@, pre@),
{
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len(),
            forall|j: int| 0 <= j < k ==> read_held(*f, ps@, #[trigger] vs@[j], pre@),
        decreases vs@.len() - k,
    {
        if !check_read_held(f, ps, &vs[k], pre, steps) {
            return false;
        }
        k += 1;
    }
    proof {
        lemma_reads_held(*f, ps@, vs@, pre@);
    }
    true
}

/// The views of a list, held one by one.
proof fn lemma_writes_held(
    f: FrameData,
    ps: Seq<ArrayPlace>,
    vs: Seq<ViewData>,
    pre: Seq<AssertData>,
)
    requires
        forall|j: int| 0 <= j < vs.len() ==> write_held(f, ps, #[trigger] vs[j], pre),
    ensures
        writes_held(f, ps, vs, pre),
{
    reveal(writes_held);
    assert forall|args: Args, m: Mem, x: Addr|
        #![trigger ready(args, f), views_write_bytes(m, args, views_den(vs)).contains(x)]
        ready(args, f) && ints_hold(asserts_den(pre), m, args) && views_write_bytes(
            m,
            args,
            views_den(vs),
        ).contains(x) implies held(args, ps, x) by {
        reveal(views_write_bytes);
        let ws = views_den(vs);
        let j = choose|j: int|
            0 <= j < ws.len() && #[trigger] view_write_bytes(m, args, ws[j]).contains(x);
        assert(ws[j] == vs[j].den());
        assert(write_held(f, ps, vs[j], pre));
        reveal(write_held);
    }
}

/// Whether every byte that the writes `vs` may store lies in one of the arrays.
pub fn check_writes_held(
    f: &FrameData,
    ps: &Vec<ArrayPlace>,
    vs: &Vec<ViewData>,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> writes_held(*f, ps@, vs@, pre@),
{
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len(),
            forall|j: int| 0 <= j < k ==> write_held(*f, ps@, #[trigger] vs@[j], pre@),
        decreases vs@.len() - k,
    {
        if !check_write_held(f, ps, &vs[k], pre, steps) {
            return false;
        }
        k += 1;
    }
    proof {
        lemma_writes_held(*f, ps@, vs@, pre@);
    }
    true
}

} // verus!
