//! The words of a view over the primed atoms: its guards, its cells, and that each names only what
//! the frame has.
#[cfg(verus_keep_ghost)]
use super::{atoms_den, word_map_as_nat, word_maps_as_nat};
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
use coral_spec::execution::memory::*;
use crate::reach_lin::*;
use crate::reach_reindex::*;
use crate::reindex_words::*;
use crate::values_pieces::*;
use super::{WordMap, kind_eq, linearize_over_atoms, primed_bounds, word_eq};
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// The guards linearized over the atoms from `rank` on.
pub(super) fn build_primed_guards(gs: &Vec<AffineData>, rank: u64, gx: &Vec<WordMap>) -> (r: Option<
    Vec<AffineData>,
>)
    requires
        gx@.len() == gs@.len(),
        forall|i: int| 0 <= i < gs@.len() ==> (#[trigger] gx@[i])@.len() == gs@[i].words@.len(),
        forall|i: int, k: int|
            0 <= i < gs@.len() && 0 <= k < gs@[i].words@.len() ==> kind_ok(
                (#[trigger] gs@[i].words@[k]).1.kind.den(),
            ),
    ensures
        r matches Some(p) ==> affines_den(p@) == Seq::new(
            affines_den(gs@).len(),
            |i: int|
                without_words(
                    linear_over_atoms(
                        affines_den(gs@)[i],
                        rank as nat,
                        word_maps_as_nat(gx@)[i].atom_index,
                    ),
                ),
        ),
{
    let mut out: Vec<AffineData> = Vec::new();
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            gx@.len() == gs@.len(),
            out@.len() == i,
            forall|x: int| 0 <= x < gs@.len() ==> (#[trigger] gx@[x])@.len() == gs@[x].words@.len(),
            forall|x: int, k: int|
                0 <= x < gs@.len() && 0 <= k < gs@[x].words@.len() ==> kind_ok(
                    (#[trigger] gs@[x].words@[k]).1.kind.den(),
                ),
            forall|x: int|
                0 <= x < i ==> (#[trigger] out@[x]).den() == without_words(
                    linear_over_atoms(gs@[x].den(), rank as nat, word_map_as_nat(gx@[x]@)),
                ),
        decreases gs@.len() - i,
    {
        let l = linearize_over_atoms(&gs[i], rank, &gx[i].atom_index)?;
        let g = AffineData { linear: l, words: Vec::new() };
        proof {
            assert(g.den().words =~= Seq::<(int, Word)>::empty());
        }
        out.push(g);
        i += 1;
    }
    proof {
        let want = Seq::new(
            affines_den(gs@).len(),
            |i: int|
                without_words(
                    linear_over_atoms(
                        affines_den(gs@)[i],
                        rank as nat,
                        word_maps_as_nat(gx@)[i].atom_index,
                    ),
                ),
        );
        assert forall|x: int| 0 <= x < out@.len() implies #[trigger] affines_den(out@)[x]
            == want[x] by {
            assert(affines_den(gs@)[x] == gs@[x].den());
            assert(word_maps_as_nat(gx@)[x].atom_index == word_map_as_nat(gx@[x]@));
        }
        assert(affines_den(out@) =~= want);
    }
    Some(out)
}

/// The cells with offsets linearized over the atoms from `rank` on.
pub(super) fn build_primed_cells(cs: &Vec<CellData>, rank: u64, cx: &Vec<WordMap>) -> (r: Option<
    Vec<CellData>,
>)
    requires
        cx@.len() == cs@.len(),
        forall|i: int|
            0 <= i < cs@.len() ==> (#[trigger] cx@[i])@.len() == cs@[i].offset.words@.len(),
        forall|i: int, k: int|
            0 <= i < cs@.len() && 0 <= k < cs@[i].offset.words@.len() ==> kind_ok(
                (#[trigger] cs@[i].offset.words@[k]).1.kind.den(),
            ),
    ensures
        r matches Some(p) ==> cells_den(p@) == Seq::new(
            cells_den(cs@).len(),
            |k: int|
                Cell {
                    buffer: cells_den(cs@)[k].buffer,
                    offset: without_words(
                        linear_over_atoms(
                            cells_den(cs@)[k].offset,
                            rank as nat,
                            word_maps_as_nat(cx@)[k].atom_index,
                        ),
                    ),
                    dtype: cells_den(cs@)[k].dtype,
                },
        ),
{
    let mut out: Vec<CellData> = Vec::new();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            cx@.len() == cs@.len(),
            out@.len() == i,
            forall|x: int|
                0 <= x < cs@.len() ==> (#[trigger] cx@[x])@.len() == cs@[x].offset.words@.len(),
            forall|x: int, k: int|
                0 <= x < cs@.len() && 0 <= k < cs@[x].offset.words@.len() ==> kind_ok(
                    (#[trigger] cs@[x].offset.words@[k]).1.kind.den(),
                ),
            forall|x: int|
                0 <= x < i ==> (#[trigger] out@[x]).den() == (Cell {
                    buffer: cs@[x].den().buffer,
                    offset: without_words(
                        linear_over_atoms(
                            cs@[x].den().offset,
                            rank as nat,
                            word_map_as_nat(cx@[x]@),
                        ),
                    ),
                    dtype: cs@[x].den().dtype,
                }),
        decreases cs@.len() - i,
    {
        let l = linearize_over_atoms(&cs[i].offset, rank, &cx[i].atom_index)?;
        let c = CellData {
            buffer: cs[i].buffer,
            offset: AffineData { linear: l, words: Vec::new() },
            width: cs[i].width,
        };
        proof {
            assert(c.den().offset.words =~= Seq::<(int, Word)>::empty());
        }
        out.push(c);
        i += 1;
    }
    proof {
        let want = Seq::new(
            cells_den(cs@).len(),
            |k: int|
                Cell {
                    buffer: cells_den(cs@)[k].buffer,
                    offset: without_words(
                        linear_over_atoms(
                            cells_den(cs@)[k].offset,
                            rank as nat,
                            word_maps_as_nat(cx@)[k].atom_index,
                        ),
                    ),
                    dtype: cells_den(cs@)[k].dtype,
                },
        );
        assert forall|x: int| 0 <= x < out@.len() implies #[trigger] cells_den(out@)[x]
            == want[x] by {
            assert(cells_den(cs@)[x] == cs@[x].den());
            assert(word_maps_as_nat(cx@)[x].atom_index == word_map_as_nat(cx@[x]@));
        }
        assert(cells_den(out@) =~= want);
    }
    Some(out)
}

/// The primed view (`primed`): guards and cell offsets linearized over the atoms, the atoms' spans
/// appended.
pub fn build_primed_view(
    v: &ViewData,
    at: &Vec<WordData>,
    gx: &Vec<WordMap>,
    cx: &Vec<WordMap>,
) -> (r: Option<ViewData>)
    requires
        gx@.len() == v.guards@.len(),
        cx@.len() == v.cells@.len(),
        forall|i: int|
            0 <= i < v.guards@.len() ==> (#[trigger] gx@[i])@.len() == v.guards@[i].words@.len(),
        forall|i: int|
            0 <= i < v.cells@.len() ==> (#[trigger] cx@[i])@.len()
                == v.cells@[i].offset.words@.len(),
        forall|i: int, k: int|
            0 <= i < v.guards@.len() && 0 <= k < v.guards@[i].words@.len() ==> kind_ok(
                (#[trigger] v.guards@[i].words@[k]).1.kind.den(),
            ),
        forall|i: int, k: int|
            0 <= i < v.cells@.len() && 0 <= k < v.cells@[i].offset.words@.len() ==> kind_ok(
                (#[trigger] v.cells@[i].offset.words@[k]).1.kind.den(),
            ),
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
    ensures
        r matches Some(p) ==> p.den() == primed(
            v.den(),
            atoms_den(at@),
            word_maps_as_nat(gx@),
            word_maps_as_nat(cx@),
        ),
{
    let rank = v.rank.checked_add(at.len() as u64)?;
    let bounds = primed_bounds(&v.bounds, at);
    let (guards, cells) = match (
        build_primed_guards(&v.guards, v.rank, gx),
        build_primed_cells(&v.cells, v.rank, cx),
    ) {
        (Some(g), Some(c)) => (g, c),
        _ => return None,
    };
    let r = ViewData {
        rank,
        bounds,
        guards,
        cells,
        write_units: copy_cells(&v.write_units),
        codec: v.codec,
        lane: copy_linear(&v.lane),
    };
    proof {
        reveal(ViewData::den);
    }
    Some(r)
}

// ---------------------------------------------------------------- Word maps
/// The atom that is the word, if listed.
pub fn find_atom(at: &Vec<WordData>, w: &WordData) -> (r: Option<usize>)
    ensures
        r matches Some(j) ==> j < at@.len() && at@[j as int].den() == w.den(),
{
    let mut j: usize = 0;
    while j < at.len()
        invariant
            j <= at@.len(),
        decreases at@.len() - j,
    {
        if word_eq(&at[j], w) {
            return Some(j);
        }
        j += 1;
    }
    None
}

/// The source word is the atom read through `sig` (`word_match`).
pub fn check_word_match(w: &WordData, a: &WordData, sig: &Vec<LinearData>) -> (r: bool)
    ensures
        r ==> word_match(w.den(), a.den(), sig_den(sig@)),
{
    w.buffer.0 == a.buffer.0 && kind_eq(&w.kind, &a.kind) && check_same_at(&a.index, &w.index, sig)
}

/// Each slice word's atom.
pub(super) fn map_words(at: &Vec<WordData>, ws: &Vec<(i64, WordData)>) -> (r: Option<Vec<u64>>)
    ensures
        r matches Some(ix) ==> ix@.len() == ws@.len() && forall|k: int|
            0 <= k < ix@.len() ==> (#[trigger] ix@[k]) < at@.len() && at@[ix@[k] as int].den()
                == ws@[k].1.den(),
{
    let mut ix: Vec<u64> = Vec::new();
    let mut k: usize = 0;
    while k < ws.len()
        invariant
            k <= ws@.len(),
            ix@.len() == k,
            forall|x: int|
                0 <= x < k ==> (#[trigger] ix@[x]) < at@.len() && at@[ix@[x] as int].den()
                    == ws@[x].1.den(),
        decreases ws@.len() - k,
    {
        match find_atom(at, &ws[k].1) {
            Some(j) => ix.push(j as u64),
            None => return None,
        }
        k += 1;
    }
    Some(ix)
}

/// A slice term's word map, as `maps_ok` states it.
pub(super) proof fn lemma_maps_slice(
    a: AffineData,
    at: Seq<WordData>,
    ix: Seq<u64>,
    sig: Seq<Linear>,
)
    requires
        ix.len() == a.words@.len(),
        forall|k: int|
            0 <= k < ix.len() ==> (#[trigger] ix[k]) < at.len() && at[ix[k] as int].den()
                == a.words@[k].1.den(),
    ensures
        maps_ok(a.den(), atoms_den(at), word_map_as_nat(ix), sig, true),
{
    reveal(maps_ok);
    assert forall|k: int|
        #![trigger word_map_as_nat(ix)[k]]
        0 <= k < word_map_as_nat(ix).len() implies word_map_as_nat(ix)[k] < atoms_den(at).len()
        && atoms_den(at)[word_map_as_nat(ix)[k] as int] == a.den().words[k].1 by {
        assert(word_map_as_nat(ix)[k] == ix[k] as nat);
        assert(ix[k] < at.len());
        assert(a.den().words[k] == (a.words@[k].0 as int, a.words@[k].1.den()));
    }
}

// ---------------------------------------------------------------- Variables
/// Every word's index reads coordinates below `nd` and known parameters.
pub(crate) fn check_words_in_frame(ws: &Vec<(i64, WordData)>, nd: u64, np: u64) -> (r: bool)
    ensures
        r ==> forall|k: int|
            0 <= k < ws@.len() ==> vars_in((#[trigger] ws@[k]).1.index.den(), nd as nat, np as nat),
{
    let mut k: usize = 0;
    while k < ws.len()
        invariant
            k <= ws@.len(),
            forall|x: int|
                0 <= x < k ==> vars_in((#[trigger] ws@[x]).1.index.den(), nd as nat, np as nat),
        decreases ws@.len() - k,
    {
        if !check_vars_in(&ws[k].1.index, nd, np) {
            return false;
        }
        k += 1;
    }
    true
}

/// Every atom fits and its index reads coordinates below `nd` and known parameters.
pub fn check_atoms_in_frame(at: &Vec<WordData>, nd: u64, np: u64) -> (r: bool)
    ensures
        r ==> forall|k: int|
            0 <= k < at@.len() ==> vars_in((#[trigger] at@[k]).index.den(), nd as nat, np as nat),
{
    let mut k: usize = 0;
    while k < at.len()
        invariant
            k <= at@.len(),
            forall|x: int|
                0 <= x < k ==> vars_in((#[trigger] at@[x]).index.den(), nd as nat, np as nat),
        decreases at@.len() - k,
    {
        if !check_vars_in(&at[k].index, nd, np) {
            return false;
        }
        k += 1;
    }
    true
}

/// Every guard's linear part reads coordinates below `nd` and known parameters, and so does every
/// word's index when `words`.
pub fn check_guard_vars_in_frame(gs: &Vec<AffineData>, nd: u64, np: u64, words: bool) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < gs@.len() ==> vars_in((#[trigger] gs@[i]).linear.den(), nd as nat, np as nat),
        r && words ==> forall|i: int, k: int|
            0 <= i < gs@.len() && 0 <= k < gs@[i].words@.len() ==> vars_in(
                (#[trigger] gs@[i].words@[k]).1.index.den(),
                nd as nat,
                np as nat,
            ),
{
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            forall|x: int|
                0 <= x < i ==> vars_in((#[trigger] gs@[x]).linear.den(), nd as nat, np as nat),
            words ==> forall|x: int, k: int|
                0 <= x < i && 0 <= k < gs@[x].words@.len() ==> vars_in(
                    (#[trigger] gs@[x].words@[k]).1.index.den(),
                    nd as nat,
                    np as nat,
                ),
        decreases gs@.len() - i,
    {
        if !check_vars_in(&gs[i].linear, nd, np) || (words && !check_words_in_frame(
            &gs[i].words,
            nd,
            np,
        )) {
            return false;
        }
        i += 1;
    }
    true
}

/// As `check_guard_vars_in_frame`, for the cells' offsets.
pub fn check_cells_in_frame(cs: &Vec<CellData>, nd: u64, np: u64, words: bool) -> (r: bool)
    ensures
        r ==> forall|i: int|
            0 <= i < cs@.len() ==> vars_in(
                (#[trigger] cs@[i]).offset.linear.den(),
                nd as nat,
                np as nat,
            ),
        r && words ==> forall|i: int, k: int|
            0 <= i < cs@.len() && 0 <= k < cs@[i].offset.words@.len() ==> vars_in(
                (#[trigger] cs@[i].offset.words@[k]).1.index.den(),
                nd as nat,
                np as nat,
            ),
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|x: int|
                0 <= x < i ==> vars_in(
                    (#[trigger] cs@[x]).offset.linear.den(),
                    nd as nat,
                    np as nat,
                ),
            words ==> forall|x: int, k: int|
                0 <= x < i && 0 <= k < cs@[x].offset.words@.len() ==> vars_in(
                    (#[trigger] cs@[x].offset.words@[k]).1.index.den(),
                    nd as nat,
                    np as nat,
                ),
        decreases cs@.len() - i,
    {
        if !check_vars_in(&cs[i].offset.linear, nd, np) || (words && !check_words_in_frame(
            &cs[i].offset.words,
            nd,
            np,
        )) {
            return false;
        }
        i += 1;
    }
    true
}

// ---------------------------------------------------------------- Primed substitution and hints
/// The primed substitution (`WordReindex::primed_substitution`): the source's terms, then atom `i`
/// of the source is slice coordinate `ra + i`.
pub(super) fn build_primed_substitution(sig: &Vec<LinearData>, n: u64, ra: u64) -> (r: Option<
    Vec<LinearData>,
>)
    ensures
        r matches Some(s) ==> sig_den(s@) == sig_den(sig@) + atom_sig(n as nat, ra as nat),
{
    if ra > 0x1000_0000 || n > 0x1000_0000 {
        return None;
    }
    let mut s = copy_linears(sig);
    let ghost s0 = s@;
    let mut i: u64 = 0;
    while i < n
        invariant
            ra <= 0x1000_0000,
            n <= 0x1000_0000,
            i <= n,
            s@.len() == s0.len() + i,
            forall|x: int| 0 <= x < s0.len() ==> (#[trigger] s@[x]) == s0[x],
            forall|x: int|
                0 <= x < i ==> (#[trigger] s@[s0.len() + x]).den() == atom_sig(
                    n as nat,
                    ra as nat,
                )[x],
        decreases n - i,
    {
        let l = LinearData {
            constant: 0,
            terms: vec![(1i64, VarData::Dim(ra + i))],
            stride_terms: Vec::new(),
        };
        proof {
            assert(l.den().terms =~= seq![(1int, Var::Dim(DimId(ra as nat + i as nat)))]);
            assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
        }
        s.push(l);
        i += 1;
    }
    proof {
        reveal(sig_den);
        assert(sig_den(s0) == sig_den(sig@)) by {
            assert(linears_den(s0) == linears_den(sig@));
        }
        assert(linears_den(s0).len() == s0.len() && linears_den(sig@).len() == sig@.len());
        assert forall|x: int| 0 <= x < s@.len() implies #[trigger] sig_den(s@)[x] == (sig_den(sig@)
            + atom_sig(n as nat, ra as nat))[x] by {
            if x < s0.len() {
                assert(linears_den(s0)[x] == s0[x].den());
                assert(linears_den(sig@)[x] == sig@[x].den());
            } else {
                assert(s@[s0.len() + (x - s0.len())] == s@[x]);
            }
        }
        assert(sig_den(s@) =~= sig_den(sig@) + atom_sig(n as nat, ra as nat));
    }
    Some(s)
}

/// One hint with the slice's guard and parameter facts moved past the atoms' `2n` box facts.
pub(super) fn shift_hint(h: &MultipliersData, ra: u64, n: u64) -> (r: Option<MultipliersData>) {
    let mut pairs: Vec<(i64, u64)> = Vec::new();
    let mut j: usize = 0;
    while j < h.pairs.len()
        decreases h.pairs@.len() - j,
    {
        let (m, x) = h.pairs[j];
        let x2 = if x >= ra {
            x.checked_add(n)?
        } else {
            x
        };
        pairs.push((m, x2));
        j += 1;
    }
    Some(MultipliersData { pairs })
}

/// The primed certificate's hints: the plan's hints renumbered, and the atoms' box goals (each one
/// slice fact). Untrusted, as the plan's: the reindex check verifies them.
pub(super) fn primed_hints(hs: &Vec<MultipliersData>, ra: u64, rb: u64, n: u64) -> (r: Option<
    Vec<MultipliersData>,
>) {
    let (ra2, rb2, n2) = match (ra.checked_mul(2), rb.checked_mul(2), n.checked_mul(2)) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return None,
    };
    let total = (hs.len() as u64).checked_add(n2)?;
    if (hs.len() as u64) < rb2 || ra2.checked_add(n2).is_none() {
        return None;
    }
    let mut out: Vec<MultipliersData> = Vec::new();
    let mut g: u64 = 0;
    while g < total
        invariant
            (hs@.len() as u64) >= rb2,
            total == hs@.len() + n2,
            ra2 + n2 <= u64::MAX,
        decreases total - g,
    {
        let h = if g < rb2 {
            shift_hint(&hs[g as usize], ra2, n2)
        } else if g < rb2 + n2 {
            Some(MultipliersData { pairs: vec![(1i64, ra2 + (g - rb2))] })
        } else {
            shift_hint(&hs[(g - n2) as usize], ra2, n2)
        };
        match h {
            Some(h) => out.push(h),
            None => return None,
        }
        g += 1;
    }
    Some(out)
}

} // verus!
