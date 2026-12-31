//! A view whose cell offset loads a page number.
//!
//! A paged cell is `l + k * pw`: one index word `pw` (the page number, or a place that a sorted
//! list names), `k > 0` bytes a page. It is accepted when the event's integer facts and the view's
//! guards put `pw` between 0 and `up`, a term over the plan's parameters (`word_range`,
//! `page_bound`), and the cell stays in its buffer both at `l` and at `l + k * up`. The page word
//! itself is loaded from inside its table, also at points where the guards fail.
//!
//! The facts are the event's `int_pre`, so the byte lemma holds at a memory where they hold.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_graph_ir::steps::add_steps;
use crate::inside::*;
use coral_plan_ir::facts::*;
use coral_plan_ir::place::*;
use crate::ranges::*;
use crate::room::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use crate::word_range::*;
use crate::page_bound::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- What a paged cell must meet
/// The page word lies in `0..=up` by the facts `pre`, and the cell stays in its buffer on page
/// `up`.
#[verifier::opaque]
pub open spec fn pages_fit(
    f: FrameData,
    c: CellData,
    bs: Seq<Linear>,
    v: ViewData,
    pre: Seq<AssertData>,
    up: Linear,
) -> bool {
    let (k, w) = (c.offset.words@[0].0 as int, c.offset.words@[0].1);
    &&& up.stride_terms.len() == 0
    &&& low_known(f.params@, v, pre, w.den())
    &&& word_below(f.params@, v, pre, w.den(), up)
    &&& fits(f, c.buffer.0 as int, with_page(c.offset.linear.den(), k, up), bs, 1, c.width as int)
}

/// A paged cell of view `v` that fits, by the facts `pre`.
#[verifier::opaque]
pub open spec fn paged_fits(
    f: FrameData,
    c: CellData,
    bs: Seq<Linear>,
    v: ViewData,
    pre: Seq<AssertData>,
) -> bool {
    &&& c.offset.words@.len() == 1
    &&& c.offset.words@[0].0 > 0
    &&& buffer_wf(f, c.offset.words@[0].1.buffer.0 as int)
    &&& fits(
        f,
        c.offset.words@[0].1.buffer.0 as int,
        c.offset.words@[0].1.index.den(),
        bs,
        word_width(c.offset.words@[0].1.kind.den()) as int,
        word_width(c.offset.words@[0].1.kind.den()) as int,
    )
    &&& fits(f, c.buffer.0 as int, c.offset.linear.den(), bs, 1, c.width as int)
    &&& exists|up: Linear| #[trigger] pages_fit(f, c, bs, v, pre, up)
}

// ---------------------------------------------------------------- The check
/// The cell at `l` stays in its buffer on page `up` of `k` bytes.
fn check_cell_fits_at_last_page(
    f: &FrameData,
    c: &CellData,
    k: i64,
    up: &LinearData,
    bs: &Vec<LinearData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> fits(
            *f,
            c.buffer.0 as int,
            with_page(c.offset.linear.den(), k as int, up.den()),
            linears_den(bs@),
            1,
            c.width as int,
        ),
{
    match compute_offset_at_page_bound(&c.offset.linear, k, up) {
        Some(top) => check_range_in_buffer(f, c.buffer.0, &top, bs, 1, c.width, steps),
        None => false,
    }
}

/// Some guard of the view bounds the page word, and the cell stays in its buffer on the last page
/// that the guard admits.
fn check_cell_fits_by_guard(
    f: &FrameData,
    c: &CellData,
    bs: &Vec<LinearData>,
    v: &ViewData,
    Ghost(pre): Ghost<Seq<AssertData>>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        c.offset.words@.len() == 1,
        low_known(f.params@, *v, pre, c.offset.words@[0].1.den()),
    ensures
        ok ==> exists|up: Linear| #[trigger] pages_fit(*f, *c, linears_den(bs@), *v, pre, up),
{
    let k = c.offset.words[0].0;
    let w = &c.offset.words[0].1;
    let mut g: usize = 0;
    while g < v.guards.len()
        invariant
            g <= v.guards@.len(),
            c.offset.words@.len() == 1 && c.offset.words@[0].0 == k && *w == c.offset.words@[0].1,
            low_known(f.params@, *v, pre, w.den()),
        decreases v.guards@.len() - g,
    {
        *steps = add_steps(*steps, 1);
        if let Some(up) = find_word_bound_in_guard(v, g, w) {
            let fits = check_cell_fits_at_last_page(f, c, k, up, bs, steps);
            if fits {
                proof {
                    reveal(pages_fit);
                    assert(word_below(f.params@, *v, pre, w.den(), up.den()));
                    assert(up.den().stride_terms.len() == 0);
                    assert(pages_fit(*f, *c, linears_den(bs@), *v, pre, up.den()));
                }
                return true;
            }
        }
        g += 1;
    }
    false
}

/// **A paged cell fits**, soundly.
pub fn check_paged_cell_fits(
    f: &FrameData,
    c: &CellData,
    bs: &Vec<LinearData>,
    v: &ViewData,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> buffer_wf(*f, c.buffer.0 as int) && paged_fits(*f, *c, linears_den(bs@), *v, pre@),
{
    proof {
        reveal(paged_fits);
    }
    if c.offset.words.len() != 1 || c.offset.words[0].0 <= 0 {
        return false;
    }
    let k = c.offset.words[0].0;
    let w = &c.offset.words[0].1;
    let n = kind_width(&w.kind);
    if !check_range_in_buffer(f, w.buffer.0, &w.index, bs, n as i64, n, steps)
        || !check_range_in_buffer(f, c.buffer.0, &c.offset.linear, bs, 1, c.width, steps)
        || !check_word_not_negative(&f.params, v, pre, w, steps) {
        return false;
    }
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
            c.offset.words@.len() == 1 && c.offset.words@[0].0 == k && k > 0 && *w
                == c.offset.words@[0].1,
            buffer_wf(*f, c.buffer.0 as int),
            buffer_wf(*f, w.buffer.0 as int),
            n == word_width(w.kind.den()),
            fits(*f, w.buffer.0 as int, w.index.den(), linears_den(bs@), n as int, n as int),
            fits(*f, c.buffer.0 as int, c.offset.linear.den(), linears_den(bs@), 1, c.width as int),
            low_known(f.params@, *v, pre@, w.den()),
        decreases pre@.len() - i,
    {
        *steps = add_steps(*steps, 1);
        if let Some(up) = find_word_bound_in_fact(&f.params, v, &pre[i], w) {
            if check_cell_fits_at_last_page(f, c, k, up, bs, steps) {
                proof {
                    reveal(paged_fits);
                    reveal(pages_fit);
                    assert(pre@.contains(pre@[i as int]));
                    assert(word_below(f.params@, *v, pre@, w.den(), up.den()));
                    assert(up.den().stride_terms.len() == 0);
                    assert(pages_fit(*f, *c, linears_den(bs@), *v, pre@, up.den()));
                }
                return true;
            }
        }
        i += 1;
    }
    check_cell_fits_by_guard(f, c, bs, v, Ghost(pre@), steps)
}

// ---------------------------------------------------------------- Bytes
/// A one-word offset `l + k * w` evaluates to `o + k * q`.
proof fn lemma_paged_offset(at: At, a: Affine, k: int, w: Word, o: int, q: int)
    requires
        a.words == seq![(k, w)],
        eval_linear(at.args, at.pt, a.linear) == Some(o),
        word_value(at.m, at.args, at.pt, w) == Some(q),
    ensures
        eval_affine(at.m, at.args, at.pt, a) == Some(o + k * q),
{
    let At { m, args, pt } = at;
    reveal_with_fuel(sum_words, 2);
}

/// **A paged cell at a point of its view is inside its buffer**, at a memory where the facts hold.
pub proof fn lemma_paged_cell_in(
    m: Mem,
    args: Args,
    f: FrameData,
    pt: Point,
    c: CellData,
    v: ViewData,
    pre: Seq<AssertData>,
)
    requires
        params_in(args, f.params@),
        at_box(args, pt, linears_den(v.bounds@)),
        size_of(args, f.den(), BufferId(c.buffer.0 as nat)) is Some,
        args.base.contains_key(BufferId(c.buffer.0 as nat)),
        paged_fits(f, c, linears_den(v.bounds@), v, pre),
        ints_hold(asserts_den(pre), m, args),
        in_box(args, pt, v.den().rank, v.den().bounds),
        guards_hold(m, args, pt, v.den().guards),
    ensures
        cell_in(m, args, f.den(), pt, c.den()),
{
    reveal(fits);
    reveal(paged_fits);
    reveal(params_in);
    reveal(guards_hold);
    reveal(in_box);
    reveal(ints_hold);
    reveal(ViewData::den);
    let bs = linears_den(v.bounds@);
    reveal(pages_fit);
    let up = choose|up: Linear| #[trigger] pages_fit(f, c, bs, v, pre, up);
    let (k, w) = (c.offset.words@[0].0 as int, c.offset.words@[0].1);
    let (wd, vd) = (w.den(), v.den());
    assert(point_ok(m, args, vd, pt));
    lemma_word_below(At { m, args, pt }, f.params@, v, pre, wd, up);
    lemma_word_low(At { m, args, pt }, f.params@, v, pre, wd);
    let q = word_value(m, args, pt, wd)->Some_0;
    let cd = c.den();
    let l = c.offset.linear.den();
    assert(cd.offset.words =~= seq![(k, wd)]);
    if eval_linear(args, pt, l) is Some {
        let o = eval_linear(args, pt, l)->Some_0;
        lemma_paged_offset(At { m, args, pt }, cd.offset, k, wd, o, q);
        let size = size_of(args, f.den(), BufferId(c.buffer.0 as nat))->Some_0;
        let u = eval_linear(args, pt, up)->Some_0;
        lemma_with_page(args, pt, l, k, up);
        assert(0 <= 1 * o);
        assert(1 * (o + k * u) + c.width <= size);
        // Page `q` of `0..=u`, `k` bytes a page, leaves the cell inside when page `u` does.
        lemma_mul_nonnegative(k, q);
        lemma_mul_inequality(q, u, k);
        lemma_mul_is_commutative(k, q);
        lemma_mul_is_commutative(k, u);
    }
}

} // verus!
