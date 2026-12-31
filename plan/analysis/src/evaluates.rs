//! A view is defined over its whole box (`execution::memory::view_defined`) wherever its event's
//! integer precondition holds, also when it loads index words: the guards' words are initialized by
//! a fact that loads them (`guard_words`), and a paged cell's page word by a fact over its whole
//! table. A view that loads no word needs only known names (`defined`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_plan_ir::data::*;
use crate::defined::*;
use coral_plan_ir::facts::*;
use crate::guard_words::*;
use coral_plan_ir::ids::*;
use crate::inside::*;
use crate::ranges::*;
use crate::room::*;
use crate::table_words::*;
use crate::word_range::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::View;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// The index word of a paged cell.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn page_word(c: CellData) -> Word {
    c.offset.words@[0].1.den()
}

/// A paged cell: its offset is a known term plus `k` times one page word, and a fact of `pre`
/// without guards initializes every entry of the page table that the box can reach (`table_words`),
/// so the word has a value at every point, guard false included.
#[verifier::opaque]
pub open spec fn paged_cell_known(
    ps: Seq<Ivl>,
    v: ViewData,
    pre: Seq<AssertData>,
    c: CellData,
    nb: nat,
) -> bool {
    &&& c.offset.words@.len() == 1
    &&& linear_known(c.offset.linear.den(), v.rank as nat, ps.len())
    &&& (c.buffer.0 as nat) < nb
    &&& exists|i: int|
        0 <= i < pre.len() && word_tabled(
            ps,
            linears_den(v.bounds@),
            (#[trigger] pre[i]).den(),
            page_word(c),
        )
}

/// A cell of `v` is word-free over known names, or paged with its table fact.
// verus-lint: allow(no-new-open-spec): a short term or conjunction the checks read field by field
pub open spec fn cell_evaluates(
    f: FrameData,
    v: ViewData,
    pre: Seq<AssertData>,
    c: CellData,
) -> bool {
    ||| cell_known(c.den(), v.rank as nat, f.params@.len() as nat, f.buffers@.len() as nat)
    ||| paged_cell_known(f.params@, v, pre, c, f.buffers@.len() as nat)
}

/// A view with paged cells or guard words: the facts initialize every word its guards load, its
/// lane is known, and every cell and write unit meets `cell_evaluates`.
#[verifier::opaque]
pub open spec fn view_evaluates(f: FrameData, v: ViewData, pre: Seq<AssertData>) -> bool {
    &&& v.rank == v.bounds@.len()
    &&& guard_words_known(v.den(), asserts_den(pre), f.params@)
    &&& linear_known(v.lane.den(), v.rank as nat, f.params@.len() as nat)
    &&& forall|k: int| 0 <= k < v.cells@.len() ==> cell_evaluates(f, v, pre, #[trigger] v.cells@[k])
    &&& forall|k: int|
        0 <= k < v.write_units@.len() ==> cell_evaluates(f, v, pre, #[trigger] v.write_units@[k])
}

// ---------------------------------------------------------------- Soundness
/// The frame's arguments give every parameter a value and every buffer a base.
pub proof fn lemma_frame_known(d: Deployment, q: nat, args: Args, f: FrameData)
    requires
        args_ok(d, q, args),
        d.plans[q as int].frame == f.den(),
    ensures
        params_in(args, f.params@),
        ints_in(args, f.params@.len() as nat),
        bases_in(args, f.buffers@.len() as nat),
{
    reveal(bases_in);
    reveal(ints_in);
    reveal(params_in);
    reveal(FrameData::den);
    lemma_frame_params(d, q, args, f);
    lemma_params_ints(args, f.params@);
    assert forall|b: BufferId| b.0 < f.buffers@.len() implies #[trigger] args.base.contains_key(
        b,
    ) by {
        assert(buf_ready(args, f, b.0 as int));
    }
}

/// A word-free cell over known names has an address.
proof fn lemma_cell_addr(m: Mem, args: Args, pt: Point, c: Cell, np: nat, nb: nat)
    requires
        cell_known(c, pt.len(), np, nb),
        ints_in(args, np),
        bases_in(args, nb),
    ensures
        cell_addr(m, args, pt, c) is Some,
{
    reveal(bases_in);
    reveal(ints_in);
    reveal(cell_addr);
    reveal(sum_words);
    lemma_linear_known(args, pt, c.offset.linear, np);
    assert(args.base.contains_key(c.buffer));
}

/// A paged cell evaluates at every point of the box: its table fact initializes the page word
/// there.
proof fn lemma_paged_addr(
    at: At,
    ps: Seq<Ivl>,
    v: ViewData,
    pre: Seq<AssertData>,
    c: CellData,
    nb: nat,
)
    requires
        paged_cell_known(ps, v, pre, c, nb),
        ints_hold(asserts_den(pre), at.m, at.args),
        params_in(at.args, ps),
        ints_in(at.args, ps.len()),
        bases_in(at.args, nb),
        v.rank == v.bounds@.len(),
        in_box(at.args, at.pt, v.rank as nat, linears_den(v.bounds@)),
    ensures
        cell_addr(at.m, at.args, at.pt, c.den()) is Some,
{
    reveal(bases_in);
    reveal(ints_in);
    reveal(paged_cell_known);
    reveal(params_in);
    reveal(word_tabled);
    let At { m, args, pt } = at;
    reveal(in_box);
    reveal(ints_hold);
    reveal(sum_words);
    let w = page_word(c);
    let bs = linears_den(v.bounds@);
    assert(bs.len() == v.rank);
    assert(at_box(args, pt, bs));
    let i = choose|i: int| 0 <= i < pre.len() && word_tabled(ps, bs, (#[trigger] pre[i]).den(), w);
    assert(asserts_den(pre)[i] == pre[i].den());
    assert(holds(no_codecs(), m, args, IMap::empty(), asserts_den(pre)[i], IMap::empty()));
    lemma_word_tabled(m, args, ps, bs, pre[i].den(), w, pt);
    let l = c.offset.linear.den();
    let k = c.offset.words@[0].0 as int;
    assert(pt.len() == v.rank);
    lemma_linear_known(args, pt, l, ps.len());
    assert(c.den().offset.words =~= seq![(k, w)]);
    assert(c.den().offset == Affine { linear: l, words: seq![(k, w)] });
    reveal_with_fuel(sum_words, 2);
    assert(args.base.contains_key(c.den().buffer));
}

/// A view with paged cells is defined wherever the event's integer precondition holds.
pub proof fn lemma_view_evaluates(
    m: Mem,
    args: Args,
    f: FrameData,
    v: ViewData,
    pre: Seq<AssertData>,
)
    requires
        view_evaluates(f, v, pre),
        ints_hold(asserts_den(pre), m, args),
        params_in(args, f.params@),
        ints_in(args, f.params@.len() as nat),
        bases_in(args, f.buffers@.len() as nat),
    ensures
        view_defined(m, args, v.den()),
{
    reveal(bases_in);
    reveal(ints_in);
    reveal(params_in);
    reveal(view_evaluates);
    reveal(guards_defined);
    reveal(in_box);
    reveal(ints_hold);
    reveal(view_defined);
    reveal(ViewData::den);
    let (vd, np, nb) = (v.den(), f.params@.len() as nat, f.buffers@.len() as nat);
    assert(vd.bounds == linears_den(v.bounds@) && vd.rank == v.rank as nat);
    assert(vd.cells == cells_den(v.cells@) && vd.write_units == cells_den(v.write_units@));
    assert forall|pt: Point| #[trigger] in_box(args, pt, vd.rank, vd.bounds) implies {
        &&& guards_defined(m, args, pt, vd.guards)
        &&& eval_linear(args, pt, vd.lane) is Some
        &&& forall|k: int|
            0 <= k < vd.cells.len() ==> (#[trigger] cell_addr(m, args, pt, vd.cells[k])) is Some
        &&& forall|k: int|
            0 <= k < vd.write_units.len() ==> (#[trigger] cell_addr(
                m,
                args,
                pt,
                vd.write_units[k],
            )) is Some
    } by {
        assert(pt.len() == vd.rank);
        lemma_guard_words(m, args, vd, asserts_den(pre), f.params@, pt);
        lemma_linear_known(args, pt, vd.lane, np);
        assert forall|k: int| 0 <= k < vd.cells.len() implies (#[trigger] cell_addr(
            m,
            args,
            pt,
            vd.cells[k],
        )) is Some by {
            assert(vd.cells[k] == v.cells@[k].den());
            assert(cell_evaluates(f, v, pre, v.cells@[k]));
            if cell_known(v.cells@[k].den(), v.rank as nat, np, nb) {
                lemma_cell_addr(m, args, pt, v.cells@[k].den(), np, nb);
            } else {
                lemma_paged_addr(At { m, args, pt }, f.params@, v, pre, v.cells@[k], nb);
            }
        }
        assert forall|k: int| 0 <= k < vd.write_units.len() implies (#[trigger] cell_addr(
            m,
            args,
            pt,
            vd.write_units[k],
        )) is Some by {
            assert(vd.write_units[k] == v.write_units@[k].den());
            assert(cell_evaluates(f, v, pre, v.write_units@[k]));
            if cell_known(v.write_units@[k].den(), v.rank as nat, np, nb) {
                lemma_cell_addr(m, args, pt, v.write_units@[k].den(), np, nb);
            } else {
                lemma_paged_addr(At { m, args, pt }, f.params@, v, pre, v.write_units@[k], nb);
            }
        }
    }
}

// ---------------------------------------------------------------- The check
/// `paged_cell_known`, soundly.
fn check_paged_cell_known(
    f: &FrameData,
    v: &ViewData,
    pre: &Vec<AssertData>,
    c: &CellData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> paged_cell_known(f.params@, *v, pre@, *c, f.buffers@.len() as nat),
{
    proof {
        reveal(linear_known);
        reveal(paged_cell_known);
        reveal(word_tabled);
    }
    if c.offset.words.len() != 1 || !check_linear_known(
        &c.offset.linear,
        v.rank,
        f.params.len() as u64,
    ) || c.buffer.0 >= f.buffers.len() as u64 {
        return false;
    }
    let w = &c.offset.words[0].1;
    assert(page_word(*c) == w.den());
    let mut i: usize = 0;
    while i < pre.len()
        invariant
            i <= pre@.len(),
            page_word(*c) == w.den(),
            c.offset.words@.len() == 1,
            linear_known(c.offset.linear.den(), v.rank as nat, f.params@.len() as nat),
            (c.buffer.0 as nat) < f.buffers@.len(),
        decreases pre@.len() - i,
    {
        proof {
            reveal(linear_known);
            reveal(paged_cell_known);
            reveal(word_tabled);
        }
        *steps = steps.saturating_add(1);
        if check_word_tabled(&f.params, &v.bounds, &pre[i], w, steps) {
            assert(word_tabled(
                f.params@,
                linears_den(v.bounds@),
                pre@[i as int].den(),
                page_word(*c),
            ));
            return true;
        }
        i += 1;
    }
    false
}

/// `cell_evaluates`, soundly.
fn check_cell_evaluates(
    f: &FrameData,
    v: &ViewData,
    pre: &Vec<AssertData>,
    c: &CellData,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> cell_evaluates(*f, *v, pre@, *c),
{
    if c.offset.words.is_empty() && check_linear_known(
        &c.offset.linear,
        v.rank,
        f.params.len() as u64,
    ) && c.buffer.0 < f.buffers.len() as u64 {
        assert(c.den().offset.words.len() == 0);
        assert(cell_known(c.den(), v.rank as nat, f.params@.len() as nat, f.buffers@.len() as nat));
        return true;
    }
    check_paged_cell_known(f, v, pre, c, steps)
}

/// Every cell of `cs` meets `cell_evaluates`, soundly.
fn check_cells_evaluate(
    f: &FrameData,
    v: &ViewData,
    pre: &Vec<AssertData>,
    cs: &Vec<CellData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> forall|k: int|
            0 <= k < cs@.len() ==> cell_evaluates(*f, *v, pre@, #[trigger] cs@[k]),
{
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            forall|i: int| 0 <= i < k ==> cell_evaluates(*f, *v, pre@, #[trigger] cs@[i]),
        decreases cs@.len() - k,
    {
        if !check_cell_evaluates(f, v, pre, &cs[k], steps) {
            return false;
        }
        k += 1;
    }
    true
}

/// `view_evaluates`, soundly.
pub fn check_view_evaluates(
    f: &FrameData,
    v: &ViewData,
    pre: &Vec<AssertData>,
    steps: &mut u64,
) -> (ok: bool)
    ensures
        ok ==> view_evaluates(*f, *v, pre@),
{
    proof {
        reveal(view_evaluates);
    }
    proof {
        reveal(ViewData::den);
    }
    if v.rank != v.bounds.len() as u64 {
        return false;
    }
    if !check_guard_words_known(v, pre, &f.params, steps) {
        return false;
    }
    check_linear_known(&v.lane, v.rank, f.params.len() as u64) && check_cells_evaluate(
        f,
        v,
        pre,
        &v.cells,
        steps,
    ) && check_cells_evaluate(f, v, pre, &v.write_units, steps)
}

} // verus!
