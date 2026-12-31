//! Proof of `crate::execution::memory::lemma_frame` over the guarded footprint; its per-point
//! agreement lemmas are public (the point-by-point carry uses them). Where an index word lies never
//! depends on memory (`word_bytes`), so agreement on an assertion's footprint fixes every word
//! value, hence every guard, cell address, target and conclusion; at a point whose guards hold it
//! also fixes the cells' bytes, hence the decoded element.
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::View;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// Agreement on a set gives agreement on any subset.
proof fn lemma_agree_sub(m0: Mem, m1: Mem, s: ISet<Addr>, t: ISet<Addr>)
    requires
        agree_on(m0, m1, t),
        forall|x: Addr| #[trigger] s.contains(x) ==> t.contains(x),
    ensures
        agree_on(m0, m1, s),
{
}

/// Agreement on a byte range fixes the bytes read there.
pub proof fn lemma_read_agree(m0: Mem, m1: Mem, a: Addr, width: nat)
    requires
        agree_on(m0, m1, byte_range(a, width)),
    ensures
        read_bytes(m0, a, width) == read_bytes(m1, a, width),
{
    assert forall|k: int| 0 <= k < width implies (#[trigger] m0.bytes.contains_key(addr_plus(a, k))
        == m1.bytes.contains_key(addr_plus(a, k))) && (m0.bytes.contains_key(addr_plus(a, k))
        ==> m0.bytes[addr_plus(a, k)] == m1.bytes[addr_plus(a, k)]) by {
        assert(byte_range(a, width).contains(addr_plus(a, k)));
    }
    let c0 = forall|k: int| 0 <= k < width ==> #[trigger] m0.bytes.contains_key(addr_plus(a, k));
    let c1 = forall|k: int| 0 <= k < width ==> #[trigger] m1.bytes.contains_key(addr_plus(a, k));
    if c0 {
        assert forall|k: int| 0 <= k < width implies #[trigger] m1.bytes.contains_key(
            addr_plus(a, k),
        ) by {
            assert(m0.bytes.contains_key(addr_plus(a, k)));
        }
        let s0 = Seq::new(width, |k: int| m0.bytes[addr_plus(a, k)]);
        let s1 = Seq::new(width, |k: int| m1.bytes[addr_plus(a, k)]);
        assert forall|k: int| 0 <= k < width implies s0[k] == s1[k] by {
            assert(m0.bytes.contains_key(addr_plus(a, k)));
        }
        assert(s0 =~= s1);
    } else if c1 {
        assert forall|k: int| 0 <= k < width implies #[trigger] m0.bytes.contains_key(
            addr_plus(a, k),
        ) by {
            assert(m1.bytes.contains_key(addr_plus(a, k)));
        }
    }
}

/// Agreement on a word's bytes fixes its value.
proof fn lemma_word_agree(m0: Mem, m1: Mem, args: Args, pt: Point, w: Word)
    requires
        agree_on(m0, m1, word_bytes(args, pt, w)),
    ensures
        word_value(m0, args, pt, w) == word_value(m1, args, pt, w),
{
    if let Some(a) = word_addr(args, pt, w) {
        lemma_read_agree(m0, m1, a, word_width(w.kind));
    }
}

/// Agreement on the first `n` words' bytes fixes their weighted sum.
proof fn lemma_words_agree(m0: Mem, m1: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len(),
        forall|k: int| 0 <= k < n ==> agree_on(m0, m1, #[trigger] word_bytes(args, pt, ws[k].1)),
    ensures
        sum_words(m0, args, pt, ws, n) == sum_words(m1, args, pt, ws, n),
    decreases n,
{
    if n > 0 {
        lemma_words_agree(m0, m1, args, pt, ws, (n - 1) as nat);
        assert(agree_on(m0, m1, word_bytes(args, pt, ws[n - 1].1)));
        lemma_word_agree(m0, m1, args, pt, ws[n - 1].1);
    }
}

/// Agreement on an affine term's word bytes fixes its value.
pub proof fn lemma_affine_agree(m0: Mem, m1: Mem, args: Args, pt: Point, a: Affine)
    requires
        agree_on(m0, m1, affine_reads(args, pt, a)),
    ensures
        eval_affine(m0, args, pt, a) == eval_affine(m1, args, pt, a),
{
    assert forall|k: int| 0 <= k < a.words.len() implies agree_on(
        m0,
        m1,
        #[trigger] word_bytes(args, pt, a.words[k].1),
    ) by {
        assert forall|x: Addr| #[trigger]
            word_bytes(args, pt, a.words[k].1).contains(x) implies affine_reads(
            args,
            pt,
            a,
        ).contains(x) by {}
        lemma_agree_sub(m0, m1, word_bytes(args, pt, a.words[k].1), affine_reads(args, pt, a));
    }
    lemma_words_agree(m0, m1, args, pt, a.words, a.words.len());
}

/// Agreement on the guards' word bytes fixes every guard.
pub proof fn lemma_guards_agree(m0: Mem, m1: Mem, args: Args, pt: Point, gs: Seq<Affine>)
    requires
        agree_on(m0, m1, guards_reads(args, pt, gs)),
    ensures
        forall|k: int|
            0 <= k < gs.len() ==> #[trigger] eval_affine(m0, args, pt, gs[k]) == eval_affine(
                m1,
                args,
                pt,
                gs[k],
            ),
        guards_defined(m0, args, pt, gs) == guards_defined(m1, args, pt, gs),
        guards_hold(m0, args, pt, gs) == guards_hold(m1, args, pt, gs),
{
    assert forall|k: int| 0 <= k < gs.len() implies #[trigger] eval_affine(m0, args, pt, gs[k])
        == eval_affine(m1, args, pt, gs[k]) by {
        lemma_guard_agree(m0, m1, args, pt, gs, k);
    }
    if guards_defined(m0, args, pt, gs) {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m1,
            args,
            pt,
            gs[k],
        )) is Some by {
            assert(eval_affine(m0, args, pt, gs[k]) == eval_affine(m1, args, pt, gs[k]));
        }
    }
    if guards_defined(m1, args, pt, gs) {
        assert forall|k: int| 0 <= k < gs.len() implies (#[trigger] eval_affine(
            m0,
            args,
            pt,
            gs[k],
        )) is Some by {
            assert(eval_affine(m0, args, pt, gs[k]) == eval_affine(m1, args, pt, gs[k]));
        }
    }
    if guards_hold(m0, args, pt, gs) {
        assert forall|k: int| 0 <= k < gs.len() implies match #[trigger] eval_affine(
            m1,
            args,
            pt,
            gs[k],
        ) {
            Some(g) => g >= 0,
            None => false,
        } by {
            assert(eval_affine(m0, args, pt, gs[k]) == eval_affine(m1, args, pt, gs[k]));
        }
    }
    if guards_hold(m1, args, pt, gs) {
        assert forall|k: int| 0 <= k < gs.len() implies match #[trigger] eval_affine(
            m0,
            args,
            pt,
            gs[k],
        ) {
            Some(g) => g >= 0,
            None => false,
        } by {
            assert(eval_affine(m0, args, pt, gs[k]) == eval_affine(m1, args, pt, gs[k]));
        }
    }
}

/// One guard: agreement on the guards' word bytes fixes guard `k`.
proof fn lemma_guard_agree(m0: Mem, m1: Mem, args: Args, pt: Point, gs: Seq<Affine>, k: int)
    requires
        agree_on(m0, m1, guards_reads(args, pt, gs)),
        0 <= k < gs.len(),
    ensures
        eval_affine(m0, args, pt, gs[k]) == eval_affine(m1, args, pt, gs[k]),
{
    assert forall|x: Addr| #[trigger]
        affine_reads(args, pt, gs[k]).contains(x) implies guards_reads(args, pt, gs).contains(
        x,
    ) by {}
    lemma_agree_sub(m0, m1, affine_reads(args, pt, gs[k]), guards_reads(args, pt, gs));
    lemma_affine_agree(m0, m1, args, pt, gs[k]);
}

/// One cell: agreement on the cells' offset words fixes cell `k`'s address.
proof fn lemma_cell_at_agree(m0: Mem, m1: Mem, args: Args, pt: Point, cs: Seq<Cell>, k: int)
    requires
        agree_on(m0, m1, cells_reads(args, pt, cs)),
        0 <= k < cs.len(),
    ensures
        cell_addr(m0, args, pt, cs[k]) == cell_addr(m1, args, pt, cs[k]),
        cell_bytes(m0, args, pt, cs[k]) == cell_bytes(m1, args, pt, cs[k]),
{
    assert forall|x: Addr| #[trigger]
        affine_reads(args, pt, cs[k].offset).contains(x) implies cells_reads(args, pt, cs).contains(
        x,
    ) by {}
    lemma_agree_sub(m0, m1, affine_reads(args, pt, cs[k].offset), cells_reads(args, pt, cs));
    lemma_affine_agree(m0, m1, args, pt, cs[k].offset);
}

/// Agreement on the cells' offset words fixes every cell address, so the cells' bytes.
pub proof fn lemma_cells_at_agree(m0: Mem, m1: Mem, args: Args, pt: Point, cs: Seq<Cell>)
    requires
        agree_on(m0, m1, cells_reads(args, pt, cs)),
    ensures
        forall|k: int|
            0 <= k < cs.len() ==> #[trigger] cell_addr(m0, args, pt, cs[k]) == cell_addr(
                m1,
                args,
                pt,
                cs[k],
            ),
        cells_bytes(m0, args, pt, cs) == cells_bytes(m1, args, pt, cs),
{
    assert forall|k: int| 0 <= k < cs.len() implies #[trigger] cell_addr(m0, args, pt, cs[k])
        == cell_addr(m1, args, pt, cs[k]) by {
        lemma_cell_at_agree(m0, m1, args, pt, cs, k);
    }
    let (b0, b1) = (cells_bytes(m0, args, pt, cs), cells_bytes(m1, args, pt, cs));
    assert forall|x: Addr| b0.contains(x) implies b1.contains(x) by {
        assert forall|k: int|
            0 <= k < cs.len() && #[trigger] cell_bytes(m0, args, pt, cs[k]).contains(
                x,
            ) implies b1.contains(x) by {
            lemma_cell_at_agree(m0, m1, args, pt, cs, k);
            assert(cell_bytes(m1, args, pt, cs[k]).contains(x));
        }
    }
    assert forall|x: Addr| b1.contains(x) implies b0.contains(x) by {
        assert forall|k: int|
            0 <= k < cs.len() && #[trigger] cell_bytes(m1, args, pt, cs[k]).contains(
                x,
            ) implies b0.contains(x) by {
            lemma_cell_at_agree(m0, m1, args, pt, cs, k);
            assert(cell_bytes(m0, args, pt, cs[k]).contains(x));
        }
    }
    assert(b0 =~= b1);
}

/// One cell: with its address fixed, agreement on the cells' bytes fixes its value.
proof fn lemma_cell_value_agree(m0: Mem, m1: Mem, args: Args, pt: Point, cs: Seq<Cell>, k: int)
    requires
        0 <= k < cs.len(),
        cell_addr(m0, args, pt, cs[k]) == cell_addr(m1, args, pt, cs[k]),
        agree_on(m0, m1, cells_bytes(m0, args, pt, cs)),
    ensures
        cell_value(m0, args, pt, cs[k]) == cell_value(m1, args, pt, cs[k]),
{
    if let Some(a) = cell_addr(m0, args, pt, cs[k]) {
        assert forall|x: Addr| #[trigger]
            byte_range(a, cs[k].dtype.width).contains(x) implies cells_bytes(
            m0,
            args,
            pt,
            cs,
        ).contains(x) by {
            assert(cell_bytes(m0, args, pt, cs[k]).contains(x));
        }
        lemma_agree_sub(m0, m1, byte_range(a, cs[k].dtype.width), cells_bytes(m0, args, pt, cs));
        lemma_read_agree(m0, m1, a, cs[k].dtype.width);
    }
}

/// With the cell addresses fixed, agreement on the cells' bytes fixes the decoded element.
proof fn lemma_scalar_agree(cx: CodecEnv, m0: Mem, m1: Mem, args: Args, v: View, pt: Point)
    requires
        forall|k: int|
            0 <= k < v.cells.len() ==> #[trigger] cell_addr(m0, args, pt, v.cells[k]) == cell_addr(
                m1,
                args,
                pt,
                v.cells[k],
            ),
        agree_on(m0, m1, cells_bytes(m0, args, pt, v.cells)),
    ensures
        view_scalar(cx, m0, args, v, pt) == view_scalar(cx, m1, args, v, pt),
{
    assert forall|k: int| 0 <= k < v.cells.len() implies #[trigger] cell_value(
        m0,
        args,
        pt,
        v.cells[k],
    ) == cell_value(m1, args, pt, v.cells[k]) by {
        assert(cell_addr(m0, args, pt, v.cells[k]) == cell_addr(m1, args, pt, v.cells[k]));
        lemma_cell_value_agree(m0, m1, args, pt, v.cells, k);
    }
    let c0 = forall|k: int|
        0 <= k < v.cells.len() ==> (#[trigger] cell_value(m0, args, pt, v.cells[k])) is Some;
    let c1 = forall|k: int|
        0 <= k < v.cells.len() ==> (#[trigger] cell_value(m1, args, pt, v.cells[k])) is Some;
    if c0 {
        assert forall|k: int| 0 <= k < v.cells.len() implies (#[trigger] cell_value(
            m1,
            args,
            pt,
            v.cells[k],
        )) is Some by {
            assert(cell_value(m0, args, pt, v.cells[k]) == cell_value(m1, args, pt, v.cells[k]));
        }
        let s0 = Seq::new(v.cells.len(), |k: int| cell_value(m0, args, pt, v.cells[k]).unwrap());
        let s1 = Seq::new(v.cells.len(), |k: int| cell_value(m1, args, pt, v.cells[k]).unwrap());
        assert forall|k: int| 0 <= k < v.cells.len() implies s0[k] == s1[k] by {
            assert(cell_value(m0, args, pt, v.cells[k]) == cell_value(m1, args, pt, v.cells[k]));
        }
        assert(s0 =~= s1);
    } else if c1 {
        assert forall|k: int| 0 <= k < v.cells.len() implies (#[trigger] cell_value(
            m0,
            args,
            pt,
            v.cells[k],
        )) is Some by {
            assert(cell_value(m0, args, pt, v.cells[k]) == cell_value(m1, args, pt, v.cells[k]));
        }
    }
}

/// At a `Stores` point, guarded-footprint agreement fixes the guards; where they hold, also the
/// cells and element.
proof fn lemma_stores_point(
    cx: CodecEnv,
    m0: Mem,
    m1: Mem,
    args: Args,
    names: Names,
    vt: (View, TargetName),
    env: Env,
    pt: Point,
)
    requires
        in_box(args, pt, vt.0.rank, vt.0.bounds),
        agree_on(m0, m1, footprint(m0, args, MemAssert::Stores { view: vt.0, target: vt.1 })),
    ensures
        guards_defined(m0, args, pt, vt.0.guards) == guards_defined(m1, args, pt, vt.0.guards),
        guards_hold(m0, args, pt, vt.0.guards) == guards_hold(m1, args, pt, vt.0.guards),
        guards_hold(m0, args, pt, vt.0.guards) ==> cells_bytes(m0, args, pt, vt.0.cells)
            == cells_bytes(m1, args, pt, vt.0.cells),
        guards_hold(m0, args, pt, vt.0.guards) ==> stores_at(
            cx,
            m0,
            args,
            names,
            vt.0,
            vt.1,
            env,
            pt,
        ) == stores_at(cx, m1, args, names, vt.0, vt.1, env, pt),
{
    let (v, t) = vt;
    let fp = footprint(m0, args, MemAssert::Stores { view: v, target: t });
    assert forall|x: Addr| #[trigger]
        guards_reads(args, pt, v.guards).contains(x) implies fp.contains(x) by {}
    lemma_agree_sub(m0, m1, guards_reads(args, pt, v.guards), fp);
    lemma_guards_agree(m0, m1, args, pt, v.guards);
    if guards_hold(m0, args, pt, v.guards) {
        assert forall|x: Addr| #[trigger]
            cells_reads(args, pt, v.cells).contains(x) implies fp.contains(x) by {}
        lemma_agree_sub(m0, m1, cells_reads(args, pt, v.cells), fp);
        lemma_cells_at_agree(m0, m1, args, pt, v.cells);
        assert forall|x: Addr| #[trigger]
            affine_reads(args, pt, t.group).contains(x) implies fp.contains(x) by {
            assert(target_reads(args, pt, t).contains(x));
        }
        assert forall|x: Addr| #[trigger]
            affine_reads(args, pt, t.index).contains(x) implies fp.contains(x) by {
            assert(target_reads(args, pt, t).contains(x));
        }
        assert forall|x: Addr| #[trigger]
            affine_reads(args, pt, t.element).contains(x) implies fp.contains(x) by {
            assert(target_reads(args, pt, t).contains(x));
        }
        lemma_agree_sub(m0, m1, affine_reads(args, pt, t.group), fp);
        lemma_agree_sub(m0, m1, affine_reads(args, pt, t.index), fp);
        lemma_agree_sub(m0, m1, affine_reads(args, pt, t.element), fp);
        lemma_affine_agree(m0, m1, args, pt, t.group);
        lemma_affine_agree(m0, m1, args, pt, t.index);
        lemma_affine_agree(m0, m1, args, pt, t.element);
        assert(target_id(m0, args, names, t, pt) == target_id(m1, args, names, t, pt));
        assert forall|x: Addr| #[trigger]
            cells_bytes(m0, args, pt, v.cells).contains(x) implies fp.contains(x) by {}
        lemma_agree_sub(m0, m1, cells_bytes(m0, args, pt, v.cells), fp);
        lemma_scalar_agree(cx, m0, m1, args, v, pt);
    }
}

/// At a point of an `AllHold` / `Distinct` box, guarded agreement fixes the guards, and where they
/// hold the term.
proof fn lemma_term_point(
    m0: Mem,
    m1: Mem,
    args: Args,
    pt: Point,
    gs: Seq<Affine>,
    c: Affine,
    fp: ISet<Addr>,
)
    requires
        agree_on(m0, m1, fp),
        forall|x: Addr| #[trigger] guards_reads(args, pt, gs).contains(x) ==> fp.contains(x),
        guards_hold(m0, args, pt, gs) ==> forall|x: Addr| #[trigger]
            affine_reads(args, pt, c).contains(x) ==> fp.contains(x),
    ensures
        guards_defined(m0, args, pt, gs) == guards_defined(m1, args, pt, gs),
        guards_hold(m0, args, pt, gs) == guards_hold(m1, args, pt, gs),
        guards_hold(m0, args, pt, gs) ==> eval_affine(m0, args, pt, c) == eval_affine(
            m1,
            args,
            pt,
            c,
        ),
{
    lemma_agree_sub(m0, m1, guards_reads(args, pt, gs), fp);
    lemma_guards_agree(m0, m1, args, pt, gs);
    if guards_hold(m0, args, pt, gs) {
        lemma_agree_sub(m0, m1, affine_reads(args, pt, c), fp);
        lemma_affine_agree(m0, m1, args, pt, c);
    }
}

/// **The guarded footprint is frame-sound**: agreement on it preserves every assertion kind, and
/// the footprint.
pub proof fn lemma_frame_proof(
    cx: CodecEnv,
    m0: Mem,
    m1: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env: Env,
)
    requires
        holds(cx, m0, args, names, a, env),
        agree_on(m0, m1, footprint(m0, args, a)),
    ensures
        holds(cx, m1, args, names, a, env),
        footprint(m1, args, a) == footprint(m0, args, a),
{
    match a {
        MemAssert::Stores { view: v, target: t } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, v.rank, v.bounds) implies guards_defined(m1, args, pt, v.guards)
                && (guards_hold(m1, args, pt, v.guards) ==> stores_at(
                cx,
                m1,
                args,
                names,
                v,
                t,
                env,
                pt,
            )) by {
                lemma_stores_point(cx, m0, m1, args, names, (v, t), env, pt);
            }
            let (f0, f1) = (footprint(m0, args, a), footprint(m1, args, a));
            assert forall|x: Addr| f0.contains(x) == f1.contains(x) by {
                assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies (
                guards_hold(m0, args, pt, v.guards) == guards_hold(m1, args, pt, v.guards) && (
                guards_hold(m0, args, pt, v.guards) ==> cells_bytes(m0, args, pt, v.cells)
                    == cells_bytes(m1, args, pt, v.cells))) by {
                    lemma_stores_point(cx, m0, m1, args, names, (v, t), env, pt);
                }
            }
            assert(f1 =~= f0);
        },
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            let fp = footprint(m0, args, a);
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) implies guards_defined(m0, args, pt, guards)
                == guards_defined(m1, args, pt, guards) && guards_hold(m0, args, pt, guards)
                == guards_hold(m1, args, pt, guards) && (guards_hold(m0, args, pt, guards)
                ==> eval_affine(m0, args, pt, conclusion) == eval_affine(
                m1,
                args,
                pt,
                conclusion,
            )) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, conclusion).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, guards, conclusion, fp);
            }
            assert(footprint(m1, args, a) =~= footprint(m0, args, a));
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            let fp = footprint(m0, args, a);
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, rank, bounds) implies guards_defined(m0, args, pt, guards)
                == guards_defined(m1, args, pt, guards) && guards_hold(m0, args, pt, guards)
                == guards_hold(m1, args, pt, guards) && (guards_hold(m0, args, pt, guards)
                ==> eval_affine(m0, args, pt, value) == eval_affine(m1, args, pt, value)) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, value).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, guards, value, fp);
            }
            assert(footprint(m1, args, a) =~= footprint(m0, args, a));
        },
        MemAssert::Apart { left, right } => {
            let fp = footprint(m0, args, a);
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) implies guards_defined(
                m0,
                args,
                pt,
                left.guards,
            ) == guards_defined(m1, args, pt, left.guards) && guards_hold(m0, args, pt, left.guards)
                == guards_hold(m1, args, pt, left.guards) && (guards_hold(m0, args, pt, left.guards)
                ==> eval_affine(m0, args, pt, left.value) == eval_affine(
                m1,
                args,
                pt,
                left.value,
            )) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, left.guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, left.guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, left.value).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, left.guards, left.value, fp);
            }
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, right.rank, right.bounds) implies guards_defined(
                m0,
                args,
                pt,
                right.guards,
            ) == guards_defined(m1, args, pt, right.guards) && guards_hold(
                m0,
                args,
                pt,
                right.guards,
            ) == guards_hold(m1, args, pt, right.guards) && (guards_hold(m0, args, pt, right.guards)
                ==> eval_affine(m0, args, pt, right.value) == eval_affine(
                m1,
                args,
                pt,
                right.value,
            )) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, right.guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, right.guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, right.value).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, right.guards, right.value, fp);
            }
            assert forall|p1: Point, p2: Point| #[trigger]
                in_box(args, p1, left.rank, left.bounds) && #[trigger] in_box(
                    args,
                    p2,
                    right.rank,
                    right.bounds,
                ) && guards_hold(m1, args, p1, left.guards) && guards_hold(
                    m1,
                    args,
                    p2,
                    right.guards,
                ) implies eval_affine(m1, args, p1, left.value) != eval_affine(
                m1,
                args,
                p2,
                right.value,
            ) by {}
            assert(footprint(m1, args, a) =~= footprint(m0, args, a));
        },
    }
}

/// `crate::execution::memory::lemma_footprint_agree`, proved: agreement on an assertion's footprint
/// fixes the footprint, whether or not the assertion holds (the footprint half of
/// `lemma_frame_proof`, which never reads `holds`).
pub proof fn lemma_footprint_agree_proof(m0: Mem, m1: Mem, args: Args, a: MemAssert)
    requires
        agree_on(m0, m1, footprint(m0, args, a)),
    ensures
        footprint(m1, args, a) == footprint(m0, args, a),
{
    let fp = footprint(m0, args, a);
    match a {
        MemAssert::Stores { view: v, target: t } => {
            assert forall|x: Addr| fp.contains(x) == footprint(m1, args, a).contains(x) by {
                assert forall|pt: Point| #[trigger] in_box(args, pt, v.rank, v.bounds) implies (
                guards_hold(m0, args, pt, v.guards) == guards_hold(m1, args, pt, v.guards) && (
                guards_hold(m0, args, pt, v.guards) ==> cells_bytes(m0, args, pt, v.cells)
                    == cells_bytes(m1, args, pt, v.cells))) by {
                    lemma_stores_point(
                        no_codecs(),
                        m0,
                        m1,
                        args,
                        IMap::empty(),
                        (v, t),
                        IMap::empty(),
                        pt,
                    );
                }
            }
            assert(footprint(m1, args, a) =~= fp);
        },
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies guards_hold(
                m0,
                args,
                pt,
                guards,
            ) == guards_hold(m1, args, pt, guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, conclusion).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, guards, conclusion, fp);
            }
            assert(footprint(m1, args, a) =~= fp);
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies guards_hold(
                m0,
                args,
                pt,
                guards,
            ) == guards_hold(m1, args, pt, guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, value).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, guards, value, fp);
            }
            assert(footprint(m1, args, a) =~= fp);
        },
        MemAssert::Apart { left, right } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) implies guards_hold(
                m0,
                args,
                pt,
                left.guards,
            ) == guards_hold(m1, args, pt, left.guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, left.guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, left.guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, left.value).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, left.guards, left.value, fp);
            }
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, right.rank, right.bounds) implies guards_hold(
                m0,
                args,
                pt,
                right.guards,
            ) == guards_hold(m1, args, pt, right.guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, right.guards).contains(x) implies fp.contains(x) by {}
                if guards_hold(m0, args, pt, right.guards) {
                    assert forall|x: Addr| #[trigger]
                        affine_reads(args, pt, right.value).contains(x) implies fp.contains(x) by {}
                }
                lemma_term_point(m0, m1, args, pt, right.guards, right.value, fp);
            }
            assert(footprint(m1, args, a) =~= fp);
        },
    }
}

/// `crate::execution::memory::lemma_footprint_guards`, proved: agreement on the guard words fixes
/// `guards_hold` at every box point, and the conclusion / value words do not depend on memory.
pub proof fn lemma_footprint_guards_proof(m0: Mem, m1: Mem, args: Args, a: MemAssert)
    requires
        !(a is Stores),
        agree_on(m0, m1, guard_bytes(args, a)),
    ensures
        footprint(m0, args, a) == footprint(m1, args, a),
{
    match a {
        MemAssert::Stores { .. } => {},
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies guards_hold(
                m0,
                args,
                pt,
                guards,
            ) == guards_hold(m1, args, pt, guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, guards).contains(x) implies guard_bytes(
                    args,
                    a,
                ).contains(x) by {}
                lemma_agree_sub(m0, m1, guards_reads(args, pt, guards), guard_bytes(args, a));
                lemma_guards_agree(m0, m1, args, pt, guards);
            }
            assert(footprint(m0, args, a) =~= footprint(m1, args, a));
        },
        MemAssert::Distinct { rank, bounds, guards, value } => {
            assert forall|pt: Point| #[trigger] in_box(args, pt, rank, bounds) implies guards_hold(
                m0,
                args,
                pt,
                guards,
            ) == guards_hold(m1, args, pt, guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, guards).contains(x) implies guard_bytes(
                    args,
                    a,
                ).contains(x) by {}
                lemma_agree_sub(m0, m1, guards_reads(args, pt, guards), guard_bytes(args, a));
                lemma_guards_agree(m0, m1, args, pt, guards);
            }
            assert(footprint(m0, args, a) =~= footprint(m1, args, a));
        },
        MemAssert::Apart { left, right } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, left.rank, left.bounds) implies guards_hold(
                m0,
                args,
                pt,
                left.guards,
            ) == guards_hold(m1, args, pt, left.guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, left.guards).contains(x) implies guard_bytes(
                    args,
                    a,
                ).contains(x) by {}
                lemma_agree_sub(m0, m1, guards_reads(args, pt, left.guards), guard_bytes(args, a));
                lemma_guards_agree(m0, m1, args, pt, left.guards);
            }
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, right.rank, right.bounds) implies guards_hold(
                m0,
                args,
                pt,
                right.guards,
            ) == guards_hold(m1, args, pt, right.guards) by {
                assert forall|x: Addr| #[trigger]
                    guards_reads(args, pt, right.guards).contains(x) implies guard_bytes(
                    args,
                    a,
                ).contains(x) by {}
                lemma_agree_sub(m0, m1, guards_reads(args, pt, right.guards), guard_bytes(args, a));
                lemma_guards_agree(m0, m1, args, pt, right.guards);
            }
            assert(footprint(m0, args, a) =~= footprint(m1, args, a));
        },
    }
}

} // verus!
