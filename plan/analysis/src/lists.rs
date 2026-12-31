//! Fill an event's tile lists from its declaration, checking on the way that all it names is in
//! bounds. The result meets `touch::event_fits` and `touch::event_listed`; `None` refuses the
//! event.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_graph_ir::steps::add_steps;
use crate::tiles::*;
use crate::inside::*;
use crate::order::*;
use coral_plan_ir::place::*;
use crate::touch::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The first tile number of every allocation and the number of tiles.
pub struct Tiles {
    /// `bases[a]`: the number of allocation `a`'s first tile.
    pub bases: Vec<usize>,
    /// The number of tiles in all allocations.
    pub nt: usize,
}

#[verifier::opaque]
pub open spec fn tiles_ok(f: FrameData, t: Tiles) -> bool {
    &&& t.bases@.len() == f.allocs@.len()
    &&& t.nt == first_tile_index(f.allocs@, f.allocs@.len())
    &&& forall|a: int|
        0 <= a < t.bases@.len() ==> #[trigger] t.bases@[a] == first_tile_index(f.allocs@, a as nat)
}

/// `t` has every tile of `s`.
#[verifier::opaque]
pub open spec fn grows(s: Seq<usize>, t: Seq<usize>) -> bool {
    forall|k: int| #[trigger] has(s, k) ==> has(t, k)
}

#[verifier::opaque]
pub open spec fn tiles_below(ts: Seq<usize>, nt: int) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> #[trigger] ts[i] < nt
}

// ---------------------------------------------------------------- What is listed stays listed
pub(crate) proof fn lemma_run_grows(f: FrameData, s: Seq<usize>, t: Seq<usize>, b: int)
    requires
        grows(s, t),
        run_listed(f, s, b),
    ensures
        run_listed(f, t, b),
{
    reveal(grows);
    reveal(has);
    reveal(run_listed);
    assert forall|k: int|
        f.buffers@[b].first <= k < f.buffers@[b].first + f.buffers@[b].count implies has(
        t,
        #[trigger] tile_no(f, b, k),
    ) by {
        assert(has(s, tile_no(f, b, k)));
    }
}

proof fn lemma_words_grow(f: FrameData, s: Seq<usize>, t: Seq<usize>, a: AffineData)
    requires
        grows(s, t),
        words_listed(f, s, a),
    ensures
        words_listed(f, t, a),
{
    reveal(grows);
    reveal(run_listed);
    reveal(words_listed);
    assert forall|k: int| 0 <= k < a.words@.len() implies run_listed(
        f,
        t,
        (#[trigger] a.words@[k]).1.buffer.0 as int,
    ) by {
        lemma_run_grows(f, s, t, a.words@[k].1.buffer.0 as int);
    }
}

pub proof fn lemma_affines_grow(f: FrameData, s: Seq<usize>, t: Seq<usize>, x: Seq<AffineData>)
    requires
        grows(s, t),
        affines_listed(f, s, x),
    ensures
        affines_listed(f, t, x),
{
    reveal(affines_listed);
    reveal(grows);
    reveal(words_listed);
    assert forall|k: int| 0 <= k < x.len() implies words_listed(f, t, #[trigger] x[k]) by {
        lemma_words_grow(f, s, t, x[k]);
    }
}

proof fn lemma_cells_grow(f: FrameData, s: Seq<usize>, t: Seq<usize>, cs: Seq<CellData>)
    requires
        grows(s, t),
        cells_listed(f, s, cs),
    ensures
        cells_listed(f, t, cs),
{
    reveal(cells_listed);
    reveal(grows);
    reveal(run_listed);
    assert forall|k: int| 0 <= k < cs.len() implies run_listed(
        f,
        t,
        (#[trigger] cs[k]).buffer.0 as int,
    ) by {
        lemma_run_grows(f, s, t, cs[k].buffer.0 as int);
    }
}

proof fn lemma_offsets_grow(f: FrameData, s: Seq<usize>, t: Seq<usize>, cs: Seq<CellData>)
    requires
        grows(s, t),
        offsets_listed(f, s, cs),
    ensures
        offsets_listed(f, t, cs),
{
    reveal(grows);
    reveal(offsets_listed);
    reveal(words_listed);
    assert forall|k: int| 0 <= k < cs.len() implies words_listed(
        f,
        t,
        (#[trigger] cs[k]).offset,
    ) by {
        lemma_words_grow(f, s, t, cs[k].offset);
    }
}

proof fn lemma_index_grows(f: FrameData, s: Seq<usize>, t: Seq<usize>, v: ViewData)
    requires
        grows(s, t),
        index_listed(f, s, v),
    ensures
        index_listed(f, t, v),
{
    lemma_affines_grow(f, s, t, v.guards@);
    lemma_offsets_grow(f, s, t, v.cells@);
    lemma_offsets_grow(f, s, t, v.write_units@);
}

proof fn lemma_assert_grows(f: FrameData, s: Seq<usize>, t: Seq<usize>, a: AssertData)
    requires
        grows(s, t),
        assert_listed(f, s, a),
    ensures
        assert_listed(f, t, a),
{
    match a {
        AssertData::Stores { view: _, target: _ } => {},
        AssertData::AllHold { rank: _, bounds: _, guards, conclusion } => {
            lemma_affines_grow(f, s, t, guards@);
            lemma_words_grow(f, s, t, conclusion);
        },
        AssertData::Distinct { rank: _, bounds: _, guards, value } => {
            lemma_affines_grow(f, s, t, guards@);
            lemma_words_grow(f, s, t, value);
        },
        AssertData::Apart { left, right } => {
            lemma_affines_grow(f, s, t, left.guards@);
            lemma_words_grow(f, s, t, left.value);
            lemma_affines_grow(f, s, t, right.guards@);
            lemma_words_grow(f, s, t, right.value);
        },
    }
}

proof fn lemma_prefix_grows(s: Seq<usize>, t: Seq<usize>)
    requires
        s.is_prefix_of(t),
    ensures
        grows(s, t),
{
    reveal(grows);
    reveal(has);
    assert forall|k: int| #[trigger] has(s, k) implies has(t, k) by {
        let i = choose|i: int| 0 <= i < s.len() && #[trigger] s[i] == k;
        assert(t[i] == s[i]);
    }
}

// ---------------------------------------------------------------- Filling
fn list_buffer(f: &FrameData, t: &Tiles, b: BufferIx, ts: &mut Vec<usize>, steps: &mut u64)
    requires
        tiles_ok(*f, *t),
        buffer_wf(*f, b.0 as int),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        run_listed(*f, final(ts)@, b.0 as int),
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
{
    proof {
        reveal(grows);
        reveal(tiles_below);
        reveal(run_listed);
        reveal(tiles_ok);
    }
    let nb = f.buffers.len();
    assert(b.0 < nb);
    list_run(f, &t.bases, t.nt, b.0 as usize, ts, steps);
    proof {
        lemma_prefix_grows(old(ts)@, ts@);
    }
}

/// The buffers a term's words come from; the words must fit (`inside::check_words_fit`).
fn list_words(
    f: &FrameData,
    t: &Tiles,
    a: &AffineData,
    bs: &Vec<LinearData>,
    ts: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        ok ==> words_fit(*f, *a, linears_den(bs@)) && words_listed(*f, final(ts)@, *a),
{
    proof {
        reveal(words_fit);
    }
    proof {
        reveal(grows);
        reveal(tiles_below);
        reveal(run_listed);
        reveal(tiles_ok);
        reveal(words_listed);
    }
    if !check_words_fit(f, a, bs, steps) {
        return false;
    }
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            tiles_ok(*f, *t),
            words_fit(*f, *a, linears_den(bs@)),
            tiles_below(ts@, t.nt as int),
            grows(old(ts)@, ts@),
            forall|j: int|
                0 <= j < k ==> run_listed(*f, ts@, (#[trigger] a.words@[j]).1.buffer.0 as int),
        decreases a.words@.len() - k,
    {
        proof {
            reveal(words_fit);
        }
        proof {
            reveal(grows);
            reveal(tiles_below);
            reveal(run_listed);
            reveal(tiles_ok);
            reveal(words_listed);
        }
        let ghost t0 = ts@;
        let b = a.words[k].1.buffer;
        assert(buffer_wf(*f, a.words@[k as int].1.buffer.0 as int));
        list_buffer(f, t, b, ts, steps);
        proof {
            assert forall|j: int| 0 <= j < k + 1 implies run_listed(
                *f,
                ts@,
                (#[trigger] a.words@[j]).1.buffer.0 as int,
            ) by {
                if j < k {
                    lemma_run_grows(*f, t0, ts@, a.words@[j].1.buffer.0 as int);
                }
            }
        }
        k += 1;
    }
    true
}

/// Add the tiles every affine of `s` loads from (its words), if they are in bounds under the bounds
/// `bs`.
pub fn list_affines(
    f: &FrameData,
    t: &Tiles,
    s: &Vec<AffineData>,
    bs: &Vec<LinearData>,
    ts: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        ok ==> guards_fit(*f, s@, linears_den(bs@)) && affines_listed(*f, final(ts)@, s@),
{
    proof {
        reveal(affines_listed);
        reveal(grows);
        reveal(guards_fit);
        reveal(tiles_below);
        reveal(tiles_ok);
        reveal(words_listed);
    }
    let mut k: usize = 0;
    while k < s.len()
        invariant
            k <= s@.len(),
            tiles_ok(*f, *t),
            tiles_below(ts@, t.nt as int),
            grows(old(ts)@, ts@),
            forall|j: int| 0 <= j < k ==> words_fit(*f, #[trigger] s@[j], linears_den(bs@)),
            affines_listed(*f, ts@, s@.take(k as int)),
        decreases s@.len() - k,
    {
        proof {
            reveal(affines_listed);
            reveal(grows);
            reveal(guards_fit);
            reveal(tiles_below);
            reveal(tiles_ok);
            reveal(words_listed);
        }
        let ghost t0 = ts@;
        if !list_words(f, t, &s[k], bs, ts, steps) {
            return false;
        }
        proof {
            lemma_affines_grow(*f, t0, ts@, s@.take(k as int));
            assert forall|j: int| 0 <= j < k + 1 implies words_listed(
                *f,
                ts@,
                #[trigger] s@.take(k + 1)[j],
            ) by {
                if j < k {
                    assert(s@.take(k as int)[j] == s@[j]);
                }
            }
        }
        k += 1;
    }
    assert(s@.take(k as int) =~= s@);
    true
}

/// The buffers of cells that fit.
pub fn list_cells(
    f: &FrameData,
    t: &Tiles,
    cs: &Vec<CellData>,
    ts: &mut Vec<usize>,
    steps: &mut u64,
)
    requires
        tiles_ok(*f, *t),
        forall|k: int| 0 <= k < cs@.len() ==> buffer_wf(*f, (#[trigger] cs@[k]).buffer.0 as int),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        cells_listed(*f, final(ts)@, cs@),
{
    proof {
        reveal(cells_listed);
        reveal(grows);
        reveal(tiles_below);
        reveal(run_listed);
        reveal(tiles_ok);
    }
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            tiles_ok(*f, *t),
            forall|k: int|
                0 <= k < cs@.len() ==> buffer_wf(*f, (#[trigger] cs@[k]).buffer.0 as int),
            tiles_below(ts@, t.nt as int),
            grows(old(ts)@, ts@),
            forall|j: int| 0 <= j < k ==> run_listed(*f, ts@, (#[trigger] cs@[j]).buffer.0 as int),
        decreases cs@.len() - k,
    {
        proof {
            reveal(cells_listed);
            reveal(grows);
            reveal(tiles_below);
            reveal(run_listed);
            reveal(tiles_ok);
        }
        let ghost t0 = ts@;
        assert(buffer_wf(*f, cs@[k as int].buffer.0 as int));
        list_buffer(f, t, cs[k].buffer, ts, steps);
        proof {
            assert forall|j: int| 0 <= j < k + 1 implies run_listed(
                *f,
                ts@,
                (#[trigger] cs@[j]).buffer.0 as int,
            ) by {
                if j < k {
                    lemma_run_grows(*f, t0, ts@, cs@[j].buffer.0 as int);
                }
            }
        }
        k += 1;
    }
}

/// The buffers the cells' offsets load words from (a paged cell's page word); those words must fit.
pub fn list_offsets(
    f: &FrameData,
    t: &Tiles,
    cs: &Vec<CellData>,
    bs: &Vec<LinearData>,
    ts: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        ok ==> offsets_listed(*f, final(ts)@, cs@),
{
    proof {
        reveal(grows);
        reveal(tiles_below);
        reveal(offsets_listed);
        reveal(tiles_ok);
        reveal(words_listed);
    }
    let mut k: usize = 0;
    while k < cs.len()
        invariant
            k <= cs@.len(),
            tiles_ok(*f, *t),
            tiles_below(ts@, t.nt as int),
            grows(old(ts)@, ts@),
            forall|j: int| 0 <= j < k ==> words_listed(*f, ts@, (#[trigger] cs@[j]).offset),
        decreases cs@.len() - k,
    {
        proof {
            reveal(grows);
            reveal(tiles_below);
            reveal(offsets_listed);
            reveal(tiles_ok);
            reveal(words_listed);
        }
        let ghost t0 = ts@;
        if !list_words(f, t, &cs[k].offset, bs, ts, steps) {
            return false;
        }
        proof {
            assert forall|j: int| 0 <= j < k + 1 implies words_listed(
                *f,
                ts@,
                (#[trigger] cs@[j]).offset,
            ) by {
                if j < k {
                    lemma_words_grow(*f, t0, ts@, cs@[j].offset);
                }
            }
        }
        k += 1;
    }
    true
}

/// A view's index words: its guards' and its offsets'.
pub fn list_index(
    f: &FrameData,
    t: &Tiles,
    v: &ViewData,
    ts: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        ok ==> index_listed(*f, final(ts)@, *v),
{
    proof {
        reveal(grows);
        reveal(tiles_below);
        reveal(tiles_ok);
    }
    if !list_affines(f, t, &v.guards, &v.bounds, ts, steps) {
        return false;
    }
    let ghost t1 = ts@;
    if !list_offsets(f, t, &v.cells, &v.bounds, ts, steps) {
        return false;
    }
    let ghost t2 = ts@;
    if !list_offsets(f, t, &v.write_units, &v.bounds, ts, steps) {
        return false;
    }
    proof {
        lemma_affines_grow(*f, t1, ts@, v.guards@);
        lemma_offsets_grow(*f, t2, ts@, v.cells@);
    }
    true
}

/// Add the tiles an integer fact loads from, if they are in bounds.
pub fn list_assert(
    f: &FrameData,
    t: &Tiles,
    a: &AssertData,
    ts: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        ok ==> assert_fits(*f, *a) && assert_listed(*f, final(ts)@, *a),
{
    proof {
        reveal(assert_fits);
        reveal(grows);
        reveal(tiles_below);
        reveal(tiles_ok);
    }
    match a {
        AssertData::Stores { view: _, target: _ } => false,
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if *rank != bounds.len() as u64 || !list_affines(f, t, guards, bounds, ts, steps) {
                return false;
            }
            let ghost t1 = ts@;
            let ok = list_words(f, t, conclusion, bounds, ts, steps);
            proof {
                lemma_affines_grow(*f, t1, ts@, guards@);
            }
            ok
        },
        AssertData::Distinct { rank, bounds, guards, value } => {
            if *rank != bounds.len() as u64 || !list_affines(f, t, guards, bounds, ts, steps) {
                return false;
            }
            let ghost t1 = ts@;
            let ok = list_words(f, t, value, bounds, ts, steps);
            proof {
                lemma_affines_grow(*f, t1, ts@, guards@);
            }
            ok
        },
        AssertData::Apart { left, right } => {
            if left.rank != left.bounds.len() as u64 || right.rank != right.bounds.len() as u64 {
                return false;
            }
            if !list_affines(f, t, &left.guards, &left.bounds, ts, steps) {
                return false;
            }
            let ghost t1 = ts@;
            if !list_words(f, t, &left.value, &left.bounds, ts, steps) {
                return false;
            }
            let ghost t2 = ts@;
            if !list_affines(f, t, &right.guards, &right.bounds, ts, steps) {
                return false;
            }
            let ghost t3 = ts@;
            let ok = list_words(f, t, &right.value, &right.bounds, ts, steps);
            proof {
                lemma_affines_grow(*f, t1, ts@, left.guards@);
                lemma_words_grow(*f, t2, ts@, left.value);
                lemma_affines_grow(*f, t3, ts@, right.guards@);
            }
            ok
        },
    }
}

/// Add the tiles every fact of `s` loads from, if they are in bounds.
pub fn list_asserts(
    f: &FrameData,
    t: &Tiles,
    s: &Vec<AssertData>,
    ts: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        ok ==> asserts_listed(*f, final(ts)@, s@) && forall|k: int|
            0 <= k < s@.len() ==> assert_fits(*f, #[trigger] s@[k]),
{
    proof {
        reveal(assert_fits);
        reveal(asserts_listed);
        reveal(grows);
        reveal(tiles_below);
        reveal(tiles_ok);
    }
    let mut k: usize = 0;
    while k < s.len()
        invariant
            k <= s@.len(),
            tiles_ok(*f, *t),
            tiles_below(ts@, t.nt as int),
            grows(old(ts)@, ts@),
            forall|j: int| 0 <= j < k ==> assert_fits(*f, #[trigger] s@[j]),
            forall|j: int| 0 <= j < k ==> assert_listed(*f, ts@, #[trigger] s@[j]),
        decreases s@.len() - k,
    {
        proof {
            reveal(assert_fits);
            reveal(asserts_listed);
            reveal(grows);
            reveal(tiles_below);
            reveal(tiles_ok);
        }
        let ghost t0 = ts@;
        if !list_assert(f, t, &s[k], ts, steps) {
            return false;
        }
        proof {
            assert forall|j: int| 0 <= j < k + 1 implies assert_listed(
                *f,
                ts@,
                #[trigger] s@[j],
            ) by {
                if j < k {
                    lemma_assert_grows(*f, t0, ts@, s@[j]);
                }
            }
        }
        k += 1;
    }
    true
}

proof fn lemma_read_grows(f: FrameData, s: Seq<usize>, t: Seq<usize>, v: ViewData)
    requires
        grows(s, t),
        read_listed(f, s, v),
    ensures
        read_listed(f, t, v),
{
    lemma_index_grows(f, s, t, v);
    lemma_cells_grow(f, s, t, v.cells@);
}

proof fn lemma_write_grows(
    f: FrameData,
    s: Seq<usize>,
    t: Seq<usize>,
    s2: Seq<usize>,
    t2: Seq<usize>,
    v: ViewData,
)
    requires
        grows(s, t),
        grows(s2, t2),
        write_listed(f, s, s2, v),
    ensures
        write_listed(f, t, t2, v),
{
    lemma_index_grows(f, s, t, v);
    lemma_cells_grow(f, s2, t2, v.write_units@);
}

fn list_reads(
    f: &FrameData,
    t: &Tiles,
    vs: &Vec<ViewData>,
    pre: &Vec<AssertData>,
    ts: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(ts)@, t.nt as int),
    ensures
        tiles_below(final(ts)@, t.nt as int),
        grows(old(ts)@, final(ts)@),
        ok ==> forall|k: int| 0 <= k < vs@.len() ==> read_listed(*f, final(ts)@, #[trigger] vs@[k]),
        ok ==> forall|k: int| 0 <= k < vs@.len() ==> view_fits_pre(*f, #[trigger] vs@[k], pre@),
{
    proof {
        reveal(view_fits_pre);
    }
    proof {
        reveal(grows);
        reveal(tiles_below);
        reveal(tiles_ok);
    }
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len(),
            tiles_ok(*f, *t),
            tiles_below(ts@, t.nt as int),
            grows(old(ts)@, ts@),
            forall|j: int| 0 <= j < k ==> read_listed(*f, ts@, #[trigger] vs@[j]),
            forall|j: int| 0 <= j < k ==> view_fits_pre(*f, #[trigger] vs@[j], pre@),
        decreases vs@.len() - k,
    {
        proof {
            reveal(view_fits_pre);
        }
        proof {
            reveal(grows);
            reveal(tiles_below);
            reveal(tiles_ok);
        }
        let v = &vs[k];
        let ghost t0 = ts@;
        if !check_view_fits_given_facts(f, v, pre, steps) || !list_index(f, t, v, ts, steps) {
            return false;
        }
        let ghost t1 = ts@;
        proof {
            reveal(cells_fit_pre);
            assert forall|j: int| 0 <= j < v.cells@.len() implies buffer_wf(
                *f,
                (#[trigger] v.cells@[j]).buffer.0 as int,
            ) by {
                assert(cell_fits(*f, v.cells@[j], linears_den(v.bounds@), *v, pre@));
            }
        }
        list_cells(f, t, &v.cells, ts, steps);
        proof {
            lemma_index_grows(*f, t1, ts@, *v);
            assert forall|j: int| 0 <= j < k + 1 implies read_listed(
                *f,
                ts@,
                #[trigger] vs@[j],
            ) by {
                if j < k {
                    lemma_read_grows(*f, t0, ts@, vs@[j]);
                }
            }
        }
        k += 1;
    }
    true
}

fn list_writes(
    f: &FrameData,
    t: &Tiles,
    vs: &Vec<ViewData>,
    pre: &Vec<AssertData>,
    rs: &mut Vec<usize>,
    ws: &mut Vec<usize>,
    steps: &mut u64,
) -> (ok: bool)
    requires
        tiles_ok(*f, *t),
        tiles_below(old(rs)@, t.nt as int),
        tiles_below(old(ws)@, t.nt as int),
    ensures
        tiles_below(final(rs)@, t.nt as int),
        tiles_below(final(ws)@, t.nt as int),
        grows(old(rs)@, final(rs)@),
        ok ==> forall|k: int|
            0 <= k < vs@.len() ==> write_listed(*f, final(rs)@, final(ws)@, #[trigger] vs@[k]),
        ok ==> forall|k: int| 0 <= k < vs@.len() ==> view_fits_pre(*f, #[trigger] vs@[k], pre@),
{
    proof {
        reveal(view_fits_pre);
    }
    proof {
        reveal(grows);
        reveal(tiles_below);
        reveal(tiles_ok);
    }
    let mut k: usize = 0;
    while k < vs.len()
        invariant
            k <= vs@.len(),
            tiles_ok(*f, *t),
            tiles_below(rs@, t.nt as int),
            tiles_below(ws@, t.nt as int),
            grows(old(rs)@, rs@),
            forall|j: int| 0 <= j < k ==> write_listed(*f, rs@, ws@, #[trigger] vs@[j]),
            forall|j: int| 0 <= j < k ==> view_fits_pre(*f, #[trigger] vs@[j], pre@),
        decreases vs@.len() - k,
    {
        proof {
            reveal(view_fits_pre);
        }
        proof {
            reveal(grows);
            reveal(tiles_below);
            reveal(tiles_ok);
        }
        let v = &vs[k];
        let ghost (r0, w0) = (rs@, ws@);
        if !check_view_fits_given_facts(f, v, pre, steps) || !list_index(f, t, v, rs, steps) {
            return false;
        }
        proof {
            reveal(cells_fit_pre);
            assert forall|j: int| 0 <= j < v.write_units@.len() implies buffer_wf(
                *f,
                (#[trigger] v.write_units@[j]).buffer.0 as int,
            ) by {
                assert(cell_fits(*f, v.write_units@[j], linears_den(v.bounds@), *v, pre@));
            }
        }
        list_cells(f, t, &v.write_units, ws, steps);
        proof {
            assert forall|j: int| 0 <= j < k + 1 implies write_listed(
                *f,
                rs@,
                ws@,
                #[trigger] vs@[j],
            ) by {
                if j < k {
                    lemma_write_grows(*f, r0, rs@, w0, ws@, vs@[j]);
                }
            }
        }
        k += 1;
    }
    true
}

/// **An event's lists**: they name all it touches, and all it names is in bounds.
pub fn event_lists(f: &FrameData, t: &Tiles, e: &EventData, steps: &mut u64) -> (r: Option<Access>)
    requires
        tiles_ok(*f, *t),
    ensures
        r matches Some(a) ==> event_fits(*f, *e) && event_listed(*f, a, *e) && tiles_below(
            a.reads@,
            t.nt as int,
        ) && tiles_below(a.writes@, t.nt as int),
{
    proof {
        reveal(affines_listed);
        reveal(assert_fits);
        reveal(asserts_listed);
        reveal(cells_listed);
        reveal(has);
        reveal(words_listed);
    }
    proof {
        reveal(event_fits);
        reveal(names_all);
        reveal(tiles_below);
        reveal(tiles_ok);
    }
    let mut rs: Vec<usize> = Vec::new();
    let mut ws: Vec<usize> = Vec::new();
    if !list_reads(f, t, &e.reads, &e.int_pre, &mut rs, steps) {
        return None;
    }
    let ghost r1 = rs@;
    if !list_writes(f, t, &e.writes, &e.int_pre, &mut rs, &mut ws, steps) {
        return None;
    }
    let ghost r2 = rs@;
    if !list_asserts(f, t, &e.int_pre, &mut rs, steps) {
        return None;
    }
    let ghost r3 = rs@;
    if !list_asserts(f, t, &e.int_post, &mut rs, steps) {
        return None;
    }
    let a = Access { reads: rs, writes: ws };
    proof {
        reveal(grows);
        reveal(names_all);
        reveal(asserts_listed);
        assert forall|k: int| 0 <= k < e.reads@.len() implies read_listed(
            *f,
            a.reads@,
            #[trigger] e.reads@[k],
        ) by {
            lemma_read_grows(*f, r1, a.reads@, e.reads@[k]);
        }
        assert forall|k: int| 0 <= k < e.writes@.len() implies write_listed(
            *f,
            a.reads@,
            a.writes@,
            #[trigger] e.writes@[k],
        ) by {
            lemma_write_grows(*f, r2, a.reads@, a.writes@, a.writes@, e.writes@[k]);
        }
        assert forall|k: int| 0 <= k < e.int_pre@.len() implies assert_listed(
            *f,
            a.reads@,
            #[trigger] e.int_pre@[k],
        ) by {
            lemma_assert_grows(*f, r3, a.reads@, e.int_pre@[k]);
        }
        assert(event_listed(*f, a, *e));
        reveal(event_fits);
        reveal(tiles_below);
        assert(event_fits(*f, *e));
        assert(tiles_below(a.reads@, t.nt as int) && tiles_below(a.writes@, t.nt as int));
    }
    Some(a)
}

/// A tile named by `s` is named by `t0 + s`.
proof fn lemma_has_append(t0: Seq<usize>, s: Seq<usize>, k: int)
    ensures
        has(s, k) ==> has(t0 + s, k),
{
    reveal(has);
    if has(s, k) {
        let i = choose|i: int| 0 <= i < s.len() && #[trigger] s[i] == k;
        assert((t0 + s)[t0.len() + i] == k);
    }
}

/// Append `s` to `t`.
pub fn append_list(t: &mut Vec<usize>, s: &Vec<usize>, steps: &mut u64, Ghost(nt): Ghost<int>)
    requires
        tiles_below(old(t)@, nt),
        tiles_below(s@, nt),
    ensures
        tiles_below(final(t)@, nt),
        grows(old(t)@, final(t)@),
        grows(s@, final(t)@),
        final(t)@ == old(t)@ + s@,
{
    proof {
        reveal(grows);
        reveal(has);
        reveal(tiles_below);
    }
    let ghost t0 = t@;
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            t@ == t0 + s@.take(i as int),
        decreases s@.len() - i,
    {
        proof {
            reveal(grows);
            reveal(has);
            reveal(tiles_below);
        }
        *steps = add_steps(*steps, 1);
        t.push(s[i]);
        assert(t@ =~= t0 + s@.take(i + 1));
        i += 1;
    }
    proof {
        assert(s@.take(i as int) =~= s@);
        assert forall|k: int| 0 <= k < t@.len() implies #[trigger] t@[k] < nt by {
            if k >= t0.len() {
                assert(t@[k] == s@[k - t0.len()]);
            } else {
                assert(t@[k] == t0[k]);
            }
        }
        lemma_prefix_grows(t0, t@);
        assert forall|k: int| #[trigger] has(s@, k) implies has(t@, k) by {
            lemma_has_append(t0, s@, k);
        }
    }
}

} // verus!
