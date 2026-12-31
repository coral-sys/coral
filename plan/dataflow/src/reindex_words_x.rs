//! The reindex through words, computed: the slice's atoms, every word's atom, and the primed views
//! (`reindex_words`), built from the plan data with their meaning proved.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::match_like_matches_macro,
    reason = "Verus reads each match arm; the kind checks state their meaning per arm"
)]
mod kept;
mod primed;

#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::ArgFrame;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use crate::reach_lin::*;
use crate::reindex_alias_x::*;
use crate::reach_reindex::*;
use crate::reindex_words::*;
use coral_plan_analysis::table_words::*;
use coral_plan_ir::terms::*;
use crate::values_pieces::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;

use primed::{build_primed_substitution, map_words, primed_hints};
pub use primed::{
    build_primed_view, check_atoms_in_frame, check_cells_in_frame, check_guard_vars_in_frame,
    check_word_match, find_atom,
};
pub(crate) use primed::check_words_in_frame;
#[cfg(verus_keep_ghost)]
use primed::lemma_maps_slice;

#[cfg(verus_keep_ghost)]
use kept::{lemma_bounded, lemma_wf_intro};
#[cfg(verus_keep_ghost)]
pub use kept::{lemma_frame_known, lemma_view_rank};

verus! {

// ---------------------------------------------------------------- Meanings of the computed maps
/// The atoms the data lists.
// verus-lint: allow(no-new-open-spec): the atoms the data lists; one line
pub open spec fn atoms_den(at: Seq<WordData>) -> Seq<Word> {
    at.map_values(|w: WordData| w.den())
}

/// One guard's or cell's word map: the atom of each of its words.
pub struct WordMap {
    /// Word `k`'s atom.
    pub atom_index: Vec<u64>,
}

impl vstd::view::View for WordMap {
    type V = Seq<u64>;

    /// The atoms, as the statements read them.
    // verus-lint: allow(no-new-open-spec): the map's meaning is its list; the proofs unfold it
    open spec fn view(&self) -> Seq<u64> {
        self.atom_index@
    }
}

/// A word map as naturals.
// verus-lint: allow(no-new-open-spec): a word map as naturals; one line
pub open spec fn word_map_as_nat(ix: Seq<u64>) -> Seq<nat> {
    ix.map_values(|x: u64| x as nat)
}

/// A list of word maps as naturals.
// verus-lint: allow(no-new-open-spec): the word maps as naturals; one line
pub open spec fn word_maps_as_nat(ixs: Seq<WordMap>) -> Seq<AtomMap> {
    ixs.map_values(|v: WordMap| AtomMap { atom_index: word_map_as_nat(v@) })
}

// ---------------------------------------------------------------- Kinds
/// The word kinds are one.
fn kind_eq(a: &WordKindData, b: &WordKindData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    match (a, b) {
        (WordKindData::U8, WordKindData::U8) => true,
        (WordKindData::U32, WordKindData::U32) => true,
        (WordKindData::I32, WordKindData::I32) => true,
        (WordKindData::U64, WordKindData::U64) => true,
        (WordKindData::I64, WordKindData::I64) => true,
        _ => false,
    }
}

/// The kind fits an atom.
pub fn check_word_kind_fits(k: &WordKindData) -> (r: bool)
    ensures
        r == kind_ok(k.den()),
{
    match k {
        WordKindData::U8 | WordKindData::U32 | WordKindData::I32 => true,
        _ => false,
    }
}

/// The kind's shift.
pub fn compute_kind_shift(k: &WordKindData) -> (r: i64)
    ensures
        r as int == kind_shift(k.den()),
{
    match k {
        WordKindData::I32 => 2147483648,
        _ => 0,
    }
}

/// The kind's span.
pub(crate) fn compute_kind_span(k: &WordKindData) -> (r: i64)
    ensures
        r as int == kind_span(k.den()),
{
    match k {
        WordKindData::U8 => 256,
        _ => 4294967296,
    }
}

/// The two words denote one word.
fn word_eq(a: &WordData, b: &WordData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    a.buffer.0 == b.buffer.0 && kind_eq(&a.kind, &b.kind) && linear_eq(&a.index, &b.index)
}

/// A copy of the word.
pub(crate) fn copy_word(w: &WordData) -> (r: WordData)
    ensures
        r.den() == w.den(),
{
    WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind }
}

// ---------------------------------------------------------------- Atoms
/// Adds the words of `ws` that are not yet atoms to the atoms. False: a new word's kind does not
/// fit, or too many atoms.
fn add_words(at: &mut Vec<WordData>, ws: &Vec<(i64, WordData)>) -> (ok: bool)
    requires
        forall|j: int| 0 <= j < old(at)@.len() ==> kind_ok((#[trigger] old(at)@[j]).kind.den()),
    ensures
        forall|j: int| 0 <= j < final(at)@.len() ==> kind_ok((#[trigger] final(at)@[j]).kind.den()),
{
    let mut k: usize = 0;
    while k < ws.len()
        invariant
            k <= ws@.len(),
            forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
        decreases ws@.len() - k,
    {
        let w = &ws[k].1;
        let mut found = false;
        let mut j: usize = 0;
        while j < at.len()
            invariant
                j <= at@.len(),
                forall|y: int| 0 <= y < at@.len() ==> kind_ok((#[trigger] at@[y]).kind.den()),
            decreases at@.len() - j,
        {
            if word_eq(&at[j], w) {
                found = true;
            }
            j += 1;
        }
        if !found {
            if !check_word_kind_fits(&w.kind) || at.len() >= 0x1000_0000 {
                return false;
            }
            at.push(copy_word(w));
        }
        k += 1;
    }
    true
}

// ---------------------------------------------------------------- Linearization
/// The affine term as a linear term over the point and the atoms' coordinates from `base` on
/// (`linear_over_atoms`), when its constant and the shifted coefficients fit and it has no runtime
/// stride.
pub fn linearize_over_atoms(a: &AffineData, base: u64, ix: &Vec<u64>) -> (r: Option<LinearData>)
    requires
        ix@.len() == a.words@.len(),
        forall|k: int| 0 <= k < a.words@.len() ==> kind_ok((#[trigger] a.words@[k]).1.kind.den()),
    ensures
        r matches Some(l) ==> l.den() == linear_over_atoms(
            a.den(),
            base as nat,
            word_map_as_nat(ix@),
        ),
{
    if a.linear.stride_terms.len() != 0 {
        return None;
    }
    let ghost ad = a.den();
    let ghost n0 = a.linear.terms@.len();
    let mut terms = copy_terms(&a.linear.terms);
    proof {
        assert forall|i: int| 0 <= i < n0 implies (#[trigger] terms@[i]).0 as int
            == ad.linear.terms[i].0 && terms@[i].1.den() == ad.linear.terms[i].1 by {
            assert(ad.linear.terms[i] == (a.linear.terms@[i].0 as int, a.linear.terms@[i].1.den()));
        }
    }
    let mut c: i64 = a.linear.constant;
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            ad == a.den(),
            n0 == a.linear.terms@.len(),
            ix@.len() == a.words@.len(),
            k <= a.words@.len(),
            terms@.len() == n0 + k,
            forall|i: int|
                0 <= i < n0 ==> (#[trigger] terms@[i]).0 as int == ad.linear.terms[i].0
                    && terms@[i].1.den() == ad.linear.terms[i].1,
            forall|i: int|
                0 <= i < k ==> (#[trigger] terms@[n0 + i]).0 as int == ad.words[i].0 && terms@[n0
                    + i].1.den() == Var::Dim(DimId(base as nat + word_map_as_nat(ix@)[i])),
            c as int == a.linear.constant as int - word_shift_sum(ad.words, k as nat),
            forall|i: int|
                0 <= i < a.words@.len() ==> kind_ok((#[trigger] a.words@[i]).1.kind.den()),
        decreases a.words@.len() - k,
    {
        let coef = a.words[k].0;
        let sh = compute_kind_shift(&a.words[k].1.kind);
        let d = base.checked_add(ix[k])?;
        let p = coef.checked_mul(sh)?;
        c = c.checked_sub(p)?;
        proof {
            assert(ad.words[k as int] == (coef as int, a.words@[k as int].1.den()));
            assert(word_map_as_nat(ix@)[k as int] == ix@[k as int] as nat);
        }
        terms.push((coef, VarData::Dim(d)));
        k += 1;
    }
    let l = LinearData { constant: c, terms, stride_terms: Vec::new() };
    proof {
        lemma_linear_over_atoms_data(ad, l, base as nat, word_map_as_nat(ix@));
    }
    Some(l)
}

/// The computed linear term is `linear_over_atoms`.
proof fn lemma_linear_over_atoms_data(ad: Affine, l: LinearData, base: nat, ix: Seq<nat>)
    requires
        l.stride_terms@.len() == 0,
        ad.linear.stride_terms.len() == 0,
        l.constant as int == ad.linear.constant - word_shift_sum(ad.words, ad.words.len()),
        l.terms@.len() == ad.linear.terms.len() + ad.words.len(),
        forall|i: int|
            0 <= i < ad.linear.terms.len() ==> (#[trigger] l.terms@[i]).0 as int
                == ad.linear.terms[i].0 && l.terms@[i].1.den() == ad.linear.terms[i].1,
        forall|i: int|
            0 <= i < ad.words.len() ==> (#[trigger] l.terms@[ad.linear.terms.len() + i]).0 as int
                == ad.words[i].0 && l.terms@[ad.linear.terms.len() + i].1.den() == Var::Dim(
                DimId(base + ix[i]),
            ),
    ensures
        l.den() == linear_over_atoms(ad, base, ix),
{
    let ln = linear_over_atoms(ad, base, ix);
    let n0 = ad.linear.terms.len();
    assert(l.den().stride_terms =~= ln.stride_terms);
    assert forall|i: int| 0 <= i < l.terms@.len() implies #[trigger] l.den().terms[i]
        == ln.terms[i] by {
        if i >= n0 {
            assert(l.terms@[n0 + (i - n0)] == l.terms@[i]);
        }
    }
    assert(l.den().terms =~= ln.terms);
}

/// The span bound of an atom.
fn span_lin(w: &WordData) -> (r: LinearData)
    requires
        kind_ok(w.kind.den()),
    ensures
        r.den() == (Linear {
            constant: kind_span(w.kind.den()),
            terms: Seq::empty(),
            stride_terms: Seq::empty(),
        }),
{
    let r = LinearData {
        constant: compute_kind_span(&w.kind),
        terms: Vec::new(),
        stride_terms: Vec::new(),
    };
    proof {
        assert(r.den().terms =~= Seq::<(int, Var)>::empty());
        assert(r.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
    }
    r
}

/// The bounds and the atoms' span bounds.
fn primed_bounds(bs: &Vec<LinearData>, at: &Vec<WordData>) -> (r: Vec<LinearData>)
    requires
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
    ensures
        linears_den(r@) == linears_den(bs@) + span_bounds(atoms_den(at@)),
{
    let mut bounds = copy_linears(bs);
    let ghost b0 = bounds@;
    let mut j: usize = 0;
    while j < at.len()
        invariant
            j <= at@.len(),
            bounds@.len() == b0.len() + j,
            linears_den(b0) == linears_den(bs@),
            forall|i: int| 0 <= i < b0.len() ==> (#[trigger] bounds@[i]) == b0[i],
            forall|i: int|
                0 <= i < j ==> (#[trigger] bounds@[b0.len() + i]).den() == span_bounds(
                    atoms_den(at@),
                )[i],
            forall|i: int| 0 <= i < at@.len() ==> kind_ok((#[trigger] at@[i]).kind.den()),
        decreases at@.len() - j,
    {
        bounds.push(span_lin(&at[j]));
        j += 1;
    }
    proof {
        let want = linears_den(bs@) + span_bounds(atoms_den(at@));
        assert(b0.len() == linears_den(b0).len() && bs@.len() == linears_den(bs@).len());
        assert forall|x: int| 0 <= x < bounds@.len() implies #[trigger] linears_den(bounds@)[x]
            == want[x] by {
            if x < b0.len() {
                assert(linears_den(b0)[x] == b0[x].den());
            } else {
                assert(bounds@[b0.len() + (x - b0.len())] == bounds@[x]);
            }
        }
        assert(linears_den(bounds@) =~= want);
    }
    bounds
}

// ---------------------------------------------------------------- Word maps of a view
/// Each slice guard's word map.
pub fn slice_guard_maps(at: &Vec<WordData>, gs: &Vec<AffineData>, sig: &Vec<LinearData>) -> (r:
    Option<Vec<WordMap>>)
    requires
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
    ensures
        r matches Some(x) ==> {
            &&& x@.len() == gs@.len()
            &&& forall|i: int|
                0 <= i < gs@.len() ==> (#[trigger] x@[i])@.len() == gs@[i].words@.len() && maps_ok(
                    gs@[i].den(),
                    atoms_den(at@),
                    word_map_as_nat(x@[i]@),
                    sig_den(sig@),
                    true,
                )
            &&& forall|i: int, k: int|
                0 <= i < gs@.len() && 0 <= k < gs@[i].words@.len() ==> kind_ok(
                    (#[trigger] gs@[i].words@[k]).1.kind.den(),
                )
        },
{
    let mut x: Vec<WordMap> = Vec::new();
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            x@.len() == i,
            forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
            forall|y: int|
                0 <= y < i ==> (#[trigger] x@[y])@.len() == gs@[y].words@.len() && maps_ok(
                    gs@[y].den(),
                    atoms_den(at@),
                    word_map_as_nat(x@[y]@),
                    sig_den(sig@),
                    true,
                ),
            forall|y: int, k: int|
                0 <= y < i && 0 <= k < gs@[y].words@.len() ==> kind_ok(
                    (#[trigger] gs@[y].words@[k]).1.kind.den(),
                ),
        decreases gs@.len() - i,
    {
        let ix = map_words(at, &gs[i].words)?;
        proof {
            lemma_maps_slice(gs@[i as int], at@, ix@, sig_den(sig@));
            assert forall|k: int| 0 <= k < gs@[i as int].words@.len() implies kind_ok(
                (#[trigger] gs@[i as int].words@[k]).1.kind.den(),
            ) by {
                assert(ix@[k] < at@.len());
            }
        }
        x.push(WordMap { atom_index: ix });
        i += 1;
    }
    Some(x)
}

/// Each slice cell's word map.
pub fn slice_cell_maps(at: &Vec<WordData>, cs: &Vec<CellData>, sig: &Vec<LinearData>) -> (r: Option<
    Vec<WordMap>,
>)
    requires
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
    ensures
        r matches Some(x) ==> {
            &&& x@.len() == cs@.len()
            &&& forall|i: int|
                0 <= i < cs@.len() ==> (#[trigger] x@[i])@.len() == cs@[i].offset.words@.len()
                    && maps_ok(
                    cs@[i].offset.den(),
                    atoms_den(at@),
                    word_map_as_nat(x@[i]@),
                    sig_den(sig@),
                    true,
                )
            &&& forall|i: int, k: int|
                0 <= i < cs@.len() && 0 <= k < cs@[i].offset.words@.len() ==> kind_ok(
                    (#[trigger] cs@[i].offset.words@[k]).1.kind.den(),
                )
        },
{
    let mut x: Vec<WordMap> = Vec::new();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            x@.len() == i,
            forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
            forall|y: int|
                0 <= y < i ==> (#[trigger] x@[y])@.len() == cs@[y].offset.words@.len() && maps_ok(
                    cs@[y].offset.den(),
                    atoms_den(at@),
                    word_map_as_nat(x@[y]@),
                    sig_den(sig@),
                    true,
                ),
            forall|y: int, k: int|
                0 <= y < i && 0 <= k < cs@[y].offset.words@.len() ==> kind_ok(
                    (#[trigger] cs@[y].offset.words@[k]).1.kind.den(),
                ),
        decreases cs@.len() - i,
    {
        let ix = map_words(at, &cs[i].offset.words)?;
        proof {
            lemma_maps_slice(cs@[i as int].offset, at@, ix@, sig_den(sig@));
            assert forall|k: int| 0 <= k < cs@[i as int].offset.words@.len() implies kind_ok(
                (#[trigger] cs@[i as int].offset.words@[k]).1.kind.den(),
            ) by {
                assert(ix@[k] < at@.len());
            }
        }
        x.push(WordMap { atom_index: ix });
        i += 1;
    }
    Some(x)
}

/// Every word of `ws` is linked: `ix[k]` is its atom and `os[k]` its alias entry (`link_word`).
spec fn term_linked(
    ws: Seq<(i64, WordData)>,
    at: Seq<WordData>,
    xo: (Seq<u64>, Seq<Option<usize>>),
    sig: Seq<LinearData>,
    al: (Seq<AliasOk>, Seq<u64>, Seq<MemAssert>),
) -> bool {
    &&& xo.0.len() == ws.len()
    &&& xo.1.len() == ws.len()
    &&& forall|k: int|
        0 <= k < ws.len() ==> (#[trigger] xo.0[k]) < at.len() && word_link(
            ws[k].1.den(),
            at[xo.0[k] as int].den(),
            sig_den(sig),
            (al.2, via_of(al.0, xo.1[k]).steps, al.1[xo.0[k] as int] as int),
        )
}

/// Each word of `ws` linked to an atom: word `k` to the atom `given.0[k]` where `given.1`, else to
/// the first that fits.
fn link_term(
    ws: &Vec<(i64, WordData)>,
    at: &Vec<WordData>,
    sig: &Vec<LinearData>,
    al: (&Vec<AliasOk>, &Vec<u64>),
    fs: Ghost<Seq<MemAssert>>,
    given: (&Vec<u64>, bool),
) -> (r: Option<(Vec<u64>, Vec<Option<usize>>)>)
    requires
        al.1@.len() == at@.len(),
        alias_entries_hold(al.0@, at@, fs@, al.1@),
    ensures
        r matches Some(x) ==> term_linked(ws@, at@, (x.0@, x.1@), sig@, (al.0@, al.1@, fs@)) && (
        given.1 ==> x.0@ == given.0@),
{
    if given.1 && given.0.len() != ws.len() {
        return None;
    }
    let mut ix: Vec<u64> = Vec::new();
    let mut os: Vec<Option<usize>> = Vec::new();
    let mut k: usize = 0;
    while k < ws.len()
        invariant
            k <= ws@.len(),
            ix@.len() == k,
            os@.len() == k,
            al.1@.len() == at@.len(),
            alias_entries_hold(al.0@, at@, fs@, al.1@),
            given.1 ==> given.0@.len() == ws@.len(),
            given.1 ==> forall|y: int| 0 <= y < k ==> ix@[y] == given.0@[y],
            forall|y: int|
                0 <= y < k ==> (#[trigger] ix@[y]) < at@.len() && word_link(
                    ws@[y].1.den(),
                    at@[ix@[y] as int].den(),
                    sig_den(sig@),
                    (fs@, via_of(al.0@, os@[y]).steps, al.1@[ix@[y] as int] as int),
                ),
        decreases ws@.len() - k,
    {
        let g = if given.1 {
            if given.0[k] >= at.len() as u64 {
                return None;
            }
            Some(given.0[k] as usize)
        } else {
            None
        };
        let (j, o) = link_word(&ws[k].1, at, sig, al, fs, g)?;
        ix.push(j as u64);
        os.push(o);
        k += 1;
    }
    proof {
        if given.1 {
            assert(ix@ =~= given.0@);
        }
    }
    Some((ix, os))
}

/// A linked source term, as `links_ok` states it.
proof fn lemma_links(
    a: AffineData,
    at: Seq<WordData>,
    xo: (Seq<u64>, Seq<Option<usize>>),
    sig: Seq<LinearData>,
    al: (Seq<AliasOk>, Seq<u64>, Seq<MemAssert>),
)
    requires
        term_linked(a.words@, at, xo, sig, al),
        al.1.len() == at.len(),
        forall|j: int| 0 <= j < at.len() ==> kind_ok((#[trigger] at[j]).kind.den()),
    ensures
        links_ok(
            a.den(),
            atoms_den(at),
            word_map_as_nat(xo.0),
            aliases_of_term(xo.1, al.0).aliases,
            sig_den(sig),
            (al.2, lims_of(al.1)),
        ),
        forall|k: int| 0 <= k < a.words@.len() ==> kind_ok((#[trigger] a.words@[k]).1.kind.den()),
{
    reveal(links_ok);
    let ix = xo.0;
    assert forall|k: int|
        #![trigger word_map_as_nat(ix)[k]]
        0 <= k < word_map_as_nat(ix).len() implies word_map_as_nat(ix)[k] < atoms_den(at).len()
        && word_map_as_nat(ix)[k] < lims_of(al.1).len() && word_link(
        a.den().words[k].1,
        atoms_den(at)[word_map_as_nat(ix)[k] as int],
        sig_den(sig),
        (
            al.2,
            aliases_of_term(xo.1, al.0).aliases[k].steps,
            lims_of(al.1)[word_map_as_nat(ix)[k] as int],
        ),
    ) by {
        assert(word_map_as_nat(ix)[k] == ix[k] as nat);
        assert(ix[k] < at.len());
        assert(a.den().words[k] == (a.words@[k].0 as int, a.words@[k].1.den()));
    }
    assert forall|k: int| 0 <= k < a.words@.len() implies kind_ok(
        (#[trigger] a.words@[k]).1.kind.den(),
    ) by {
        assert(xo.0[k] < at.len());
        assert(word_link(
            a.words@[k].1.den(),
            at[xo.0[k] as int].den(),
            sig_den(sig),
            (al.2, via_of(al.0, xo.1[k]).steps, al.1[xo.0[k] as int] as int),
        ));
    }
}

/// Each source guard's words linked to atoms (searched).
fn source_guard_maps(
    at: &Vec<WordData>,
    gs: &Vec<AffineData>,
    sig: &Vec<LinearData>,
    al: (&Vec<AliasOk>, &Vec<u64>),
    fs: Ghost<Seq<MemAssert>>,
) -> (r: Option<(Vec<WordMap>, Vec<ViaMap>)>)
    requires
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
        al.1@.len() == at@.len(),
        alias_entries_hold(al.0@, at@, fs@, al.1@),
    ensures
        r matches Some(x) ==> {
            &&& x.0@.len() == gs@.len() && x.1@.len() == gs@.len()
            &&& forall|i: int|
                0 <= i < gs@.len() ==> (#[trigger] x.0@[i])@.len() == gs@[i].words@.len()
                    && links_ok(
                    gs@[i].den(),
                    atoms_den(at@),
                    word_map_as_nat(x.0@[i]@),
                    aliases_of_term(x.1@[i].entries@, al.0@).aliases,
                    sig_den(sig@),
                    (fs@, lims_of(al.1@)),
                )
            &&& forall|i: int, k: int|
                0 <= i < gs@.len() && 0 <= k < gs@[i].words@.len() ==> kind_ok(
                    (#[trigger] gs@[i].words@[k]).1.kind.den(),
                )
        },
{
    let mut x: Vec<WordMap> = Vec::new();
    let mut v: Vec<ViaMap> = Vec::new();
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            x@.len() == i && v@.len() == i,
            forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
            al.1@.len() == at@.len(),
            alias_entries_hold(al.0@, at@, fs@, al.1@),
            forall|y: int|
                0 <= y < i ==> (#[trigger] x@[y])@.len() == gs@[y].words@.len() && links_ok(
                    gs@[y].den(),
                    atoms_den(at@),
                    word_map_as_nat(x@[y]@),
                    aliases_of_term(v@[y].entries@, al.0@).aliases,
                    sig_den(sig@),
                    (fs@, lims_of(al.1@)),
                ),
            forall|y: int, k: int|
                0 <= y < i && 0 <= k < gs@[y].words@.len() ==> kind_ok(
                    (#[trigger] gs@[y].words@[k]).1.kind.den(),
                ),
        decreases gs@.len() - i,
    {
        let (ix, os) = link_term(&gs[i].words, at, sig, al, fs, (&Vec::new(), false))?;
        proof {
            lemma_links(gs@[i as int], at@, (ix@, os@), sig@, (al.0@, al.1@, fs@));
        }
        x.push(WordMap { atom_index: ix });
        v.push(ViaMap { entries: os });
        i += 1;
    }
    Some((x, v))
}

/// Each source cell's words linked to the atoms of the slice cell's map `cx` (cells pair word by
/// word).
fn source_cells_given(
    at: &Vec<WordData>,
    cs: &Vec<CellData>,
    cx: &Vec<WordMap>,
    sig: &Vec<LinearData>,
    al: (&Vec<AliasOk>, &Vec<u64>),
    fs: Ghost<Seq<MemAssert>>,
) -> (r: Option<Vec<ViaMap>>)
    requires
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
        al.1@.len() == at@.len(),
        alias_entries_hold(al.0@, at@, fs@, al.1@),
    ensures
        r matches Some(v) ==> {
            &&& cx@.len() == cs@.len() && v@.len() == cs@.len()
            &&& forall|i: int|
                0 <= i < cs@.len() ==> (#[trigger] cx@[i])@.len() == cs@[i].offset.words@.len()
                    && links_ok(
                    cs@[i].offset.den(),
                    atoms_den(at@),
                    word_map_as_nat(cx@[i]@),
                    aliases_of_term(v@[i].entries@, al.0@).aliases,
                    sig_den(sig@),
                    (fs@, lims_of(al.1@)),
                )
            &&& forall|i: int, k: int|
                0 <= i < cs@.len() && 0 <= k < cs@[i].offset.words@.len() ==> kind_ok(
                    (#[trigger] cs@[i].offset.words@[k]).1.kind.den(),
                )
        },
{
    if cx.len() != cs.len() {
        return None;
    }
    let mut v: Vec<ViaMap> = Vec::new();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            cx@.len() == cs@.len(),
            v@.len() == i,
            forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
            al.1@.len() == at@.len(),
            alias_entries_hold(al.0@, at@, fs@, al.1@),
            forall|y: int|
                0 <= y < i ==> (#[trigger] cx@[y])@.len() == cs@[y].offset.words@.len() && links_ok(
                    cs@[y].offset.den(),
                    atoms_den(at@),
                    word_map_as_nat(cx@[y]@),
                    aliases_of_term(v@[y].entries@, al.0@).aliases,
                    sig_den(sig@),
                    (fs@, lims_of(al.1@)),
                ),
            forall|y: int, k: int|
                0 <= y < i && 0 <= k < cs@[y].offset.words@.len() ==> kind_ok(
                    (#[trigger] cs@[y].offset.words@[k]).1.kind.den(),
                ),
        decreases cs@.len() - i,
    {
        let (ix, os) = link_term(&cs[i].offset.words, at, sig, al, fs, (&cx[i].atom_index, true))?;
        proof {
            lemma_links(cs@[i as int].offset, at@, (ix@, os@), sig@, (al.0@, al.1@, fs@));
            assert(ix@ == cx@[i as int]@);
        }
        v.push(ViaMap { entries: os });
        i += 1;
    }
    Some(v)
}

/// The slice's atoms: every word of its guards and cells, each once.
pub fn slice_atoms(va: &ViewData) -> (r: Option<Vec<WordData>>)
    ensures
        r matches Some(at) ==> at@.len() <= 0x1000_0000 && forall|j: int|
            0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
{
    let mut at: Vec<WordData> = Vec::new();
    let mut i: usize = 0;
    while i < va.guards.len()
        invariant
            at@.len() <= 0x1000_0000,
            forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
        decreases va.guards@.len() - i,
    {
        if !add_words(&mut at, &va.guards[i].words) || at.len() > 0x1000_0000 {
            return None;
        }
        i += 1;
    }
    let mut i: usize = 0;
    while i < va.cells.len()
        invariant
            at@.len() <= 0x1000_0000,
            forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
        decreases va.cells@.len() - i,
    {
        if !add_words(&mut at, &va.cells[i].offset.words) || at.len() > 0x1000_0000 {
            return None;
        }
        i += 1;
    }
    Some(at)
}

/// The atoms of a slice and its name: `slice_atoms`, then every word of the name (group, index,
/// element) not among them.
fn read_atoms(va: &ViewData, ta: &TargetData) -> (r: Option<Vec<WordData>>)
    ensures
        r matches Some(at) ==> at@.len() <= 0x1000_0000 && forall|j: int|
            0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
{
    let mut at = slice_atoms(va)?;
    if !add_words(&mut at, &ta.group.words) || !add_words(&mut at, &ta.index.words) || !add_words(
        &mut at,
        &ta.element.words,
    ) || at.len() > 0x1000_0000 {
        return None;
    }
    Some(at)
}

// ---------------------------------------------------------------- Names
/// One name term's word map, the same for the slice and the source, and the source's aliases.
struct NameMap {
    /// Word `k`'s atom.
    atom_index: Vec<u64>,
    /// Word `k`'s alias entry on the source's side (`None`: the atom's own block).
    entries: Vec<Option<usize>>,
}

/// The maps of a name's three terms.
struct NameMaps {
    /// The group's.
    group: NameMap,
    /// The index's.
    index: NameMap,
    /// The element's.
    element: NameMap,
}

/// The three terms' atoms, as the certificate names them.
spec fn tx_of(n: NameMaps) -> Seq<AtomMap> {
    seq![
        AtomMap { atom_index: word_map_as_nat(n.group.atom_index@) },
        AtomMap { atom_index: word_map_as_nat(n.index.atom_index@) },
        AtomMap { atom_index: word_map_as_nat(n.element.atom_index@) },
    ]
}

/// The source's three terms' aliases, as the certificate names them.
spec fn tv_of(n: NameMaps, oks: Seq<AliasOk>) -> Seq<ViaRow> {
    seq![
        aliases_of_term(n.group.entries@, oks),
        aliases_of_term(n.index.entries@, oks),
        aliases_of_term(n.element.entries@, oks),
    ]
}

/// The slice's term `t.0` and the source's term `t.1` are paired by `x` (`pair_ok`), and their
/// words are of kinds an atom may have.
spec fn term_paired(
    t: (AffineData, AffineData),
    x: NameMap,
    b: Built,
    sg: (Seq<LinearData>, Seq<MemAssert>),
    n: Ranks,
) -> bool {
    &&& x.atom_index@.len() == t.0.words@.len() && x.atom_index@.len() == t.1.words@.len()
    &&& pair_ok(
        (t.0.den(), t.1.den()),
        (word_map_as_nat(x.atom_index@), aliases_of_term(x.entries@, b.alias_entries@).aliases),
        ((atoms_den(b.atoms@), sig_den(sg.0)), (sg.1, lims_of(b.lims@))),
        n,
    )
    &&& forall|k: int|
        0 <= k < t.0.words@.len() ==> kind_ok((#[trigger] t.0.words@[k]).1.kind.den())
    &&& forall|k: int|
        0 <= k < t.1.words@.len() ==> kind_ok((#[trigger] t.1.words@[k]).1.kind.den())
}

/// The three terms of the slice's name `ts.0` and of the source's `ts.1` are paired.
#[verifier::opaque]
spec fn names_paired(
    ts: (TargetData, TargetData),
    x: NameMaps,
    b: Built,
    sg: (Seq<LinearData>, Seq<MemAssert>),
    n: Ranks,
) -> bool {
    &&& term_paired((ts.0.group, ts.1.group), x.group, b, sg, n)
    &&& term_paired((ts.0.index, ts.1.index), x.index, b, sg, n)
    &&& term_paired((ts.0.element, ts.1.element), x.element, b, sg, n)
}

/// What the code of `pair_term` finds is `term_paired`: the slice's words are the atoms `x` names,
/// and the source's words are linked to those same atoms.
proof fn lemma_term_paired(
    t: (AffineData, AffineData),
    x: NameMap,
    b: Built,
    sg: (Seq<LinearData>, Seq<MemAssert>),
    n: Ranks,
)
    requires
        built_atoms(b, sg.1),
        x.atom_index@.len() == t.0.words@.len(),
        forall|k: int|
            0 <= k < x.atom_index@.len() ==> (#[trigger] x.atom_index@[k]) < b.atoms@.len()
                && b.atoms@[x.atom_index@[k] as int].den() == t.0.words@[k].1.den(),
        term_linked(
            t.1.words@,
            b.atoms@,
            (x.atom_index@, x.entries@),
            sg.0,
            (b.alias_entries@, b.lims@, sg.1),
        ),
        vars_in(t.0.linear.den(), n.0, n.2),
        vars_in(t.1.linear.den(), n.1, n.2),
        forall|k: int|
            0 <= k < t.1.words@.len() ==> vars_in(
                (#[trigger] t.1.words@[k]).1.index.den(),
                n.1,
                n.2,
            ),
    ensures
        term_paired(t, x, b, sg, n),
{
    let (sl, sr) = t;
    lemma_maps_slice(sl, b.atoms@, x.atom_index@, sig_den(sg.0));
    lemma_links(sr, b.atoms@, (x.atom_index@, x.entries@), sg.0, (b.alias_entries@, b.lims@, sg.1));
    assert forall|k: int| 0 <= k < sl.words@.len() implies kind_ok(
        (#[trigger] sl.words@[k]).1.kind.den(),
    ) by {
        assert(x.atom_index@[k] < b.atoms@.len());
    }
    assert forall|k: int| 0 <= k < sr.den().words.len() implies vars_in(
        (#[trigger] sr.den().words[k]).1.index,
        n.1,
        n.2,
    ) by {
        assert(sr.den().words[k] == (sr.words@[k].0 as int, sr.words@[k].1.den()));
    }
    reveal(pair_ok);
}

/// Pairs the words of one name term: word `k` of the source's is word `k` of the slice's, in its
/// block or through an alias.
fn pair_term(
    t: (&AffineData, &AffineData),
    b: &Built,
    sig: &Vec<LinearData>,
    fs: Ghost<Seq<MemAssert>>,
    n: (u64, u64, u64),
) -> (r: Result<NameMap, &'static str>)
    requires
        built_atoms(*b, fs@),
    ensures
        r matches Ok(x) ==> term_paired(
            (*t.0, *t.1),
            x,
            *b,
            (sig@, fs@),
            (n.0 as nat, n.1 as nat, n.2 as nat),
        ),
{
    let (sl, sr) = t;
    if !check_vars_in(&sl.linear, n.0, n.2) || !check_vars_in(&sr.linear, n.1, n.2)
        || !check_words_in_frame(&sr.words, n.1, n.2) {
        return Err(CAUSE_REINDEX_VARS);
    }
    let own = match map_words(&b.atoms, &sl.words) {
        Some(ix) => ix,
        None => return Err(CAUSE_WORDS_NAME),
    };
    let (ix, o) = match link_term(
        &sr.words,
        &b.atoms,
        sig,
        (&b.alias_entries, &b.lims),
        fs,
        (&own, true),
    ) {
        Some(x) => x,
        None => return Err(CAUSE_WORDS_NAME),
    };
    let x = NameMap { atom_index: ix, entries: o };
    proof {
        lemma_term_paired((*sl, *sr), x, *b, (sig@, fs@), (n.0 as nat, n.1 as nat, n.2 as nat));
    }
    Ok(x)
}

/// Pairs the words of the slice's name `ts.0` with those of the source's `ts.1`.
fn pair_names(
    ts: (&TargetData, &TargetData),
    b: &Built,
    sig: &Vec<LinearData>,
    fs: Ghost<Seq<MemAssert>>,
    n: (u64, u64, u64),
) -> (r: Result<NameMaps, &'static str>)
    requires
        built_atoms(*b, fs@),
    ensures
        r matches Ok(x) ==> names_paired(
            (*ts.0, *ts.1),
            x,
            *b,
            (sig@, fs@),
            (n.0 as nat, n.1 as nat, n.2 as nat),
        ),
{
    let group = pair_term((&ts.0.group, &ts.1.group), b, sig, fs, n)?;
    let index = pair_term((&ts.0.index, &ts.1.index), b, sig, fs, n)?;
    let element = pair_term((&ts.0.element, &ts.1.element), b, sig, fs, n)?;
    proof {
        reveal(names_paired);
    }
    Ok(NameMaps { group, index, element })
}

/// The name, linearized over the atoms (`primed_target`).
pub fn build_primed_target(ta: &TargetData, ra: u64, tx: (&Vec<u64>, &Vec<u64>, &Vec<u64>)) -> (r:
    Option<TargetData>)
    requires
        tx.0@.len() == ta.group.words@.len() && tx.1@.len() == ta.index.words@.len() && tx.2@.len()
            == ta.element.words@.len(),
        forall|k: int|
            0 <= k < ta.group.words@.len() ==> kind_ok(
                (#[trigger] ta.group.words@[k]).1.kind.den(),
            ),
        forall|k: int|
            0 <= k < ta.index.words@.len() ==> kind_ok(
                (#[trigger] ta.index.words@[k]).1.kind.den(),
            ),
        forall|k: int|
            0 <= k < ta.element.words@.len() ==> kind_ok(
                (#[trigger] ta.element.words@[k]).1.kind.den(),
            ),
    ensures
        r matches Some(p) ==> p.den() == primed_target(
            ta.den(),
            ra as nat,
            seq![
                AtomMap { atom_index: word_map_as_nat(tx.0@) },
                AtomMap { atom_index: word_map_as_nat(tx.1@) },
                AtomMap { atom_index: word_map_as_nat(tx.2@) },
            ],
        ),
{
    let g = linearize_over_atoms(&ta.group, ra, tx.0)?;
    let i = linearize_over_atoms(&ta.index, ra, tx.1)?;
    let e = linearize_over_atoms(&ta.element, ra, tx.2)?;
    let p = TargetData {
        node: NodeIdData { base: ta.node.base, sub: ta.node.sub },
        group: AffineData { linear: g, words: Vec::new() },
        index: AffineData { linear: i, words: Vec::new() },
        element: AffineData { linear: e, words: Vec::new() },
        pin: None,
    };
    proof {
        let txs = seq![
            AtomMap { atom_index: word_map_as_nat(tx.0@) },
            AtomMap { atom_index: word_map_as_nat(tx.1@) },
            AtomMap { atom_index: word_map_as_nat(tx.2@) },
        ];
        let want = primed_target(ta.den(), ra as nat, txs);
        assert(p.den().group.words =~= want.group.words);
        assert(p.den().index.words =~= want.index.words);
        assert(p.den().element.words =~= want.element.words);
        assert(p.den() == want);
    }
    Some(p)
}

// ---------------------------------------------------------------- The check
/// The slice's computed word maps: the atoms fit, and every slice guard and cell word has its atom
/// (`x0`, `x1`).
#[verifier::opaque]
spec fn maps_slice(
    va: ViewData,
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    x0: Seq<WordMap>,
    x1: Seq<WordMap>,
) -> bool {
    &&& forall|j: int| 0 <= j < at.len() ==> kind_ok((#[trigger] at[j]).kind.den())
    &&& x0.len() == va.guards@.len()
    &&& forall|i: int|
        0 <= i < va.guards@.len() ==> (#[trigger] x0[i])@.len() == va.guards@[i].words@.len()
            && maps_ok(
            va.guards@[i].den(),
            atoms_den(at),
            word_map_as_nat(x0[i]@),
            sig_den(sig),
            true,
        )
    &&& forall|i: int, k: int|
        0 <= i < va.guards@.len() && 0 <= k < va.guards@[i].words@.len() ==> kind_ok(
            (#[trigger] va.guards@[i].words@[k]).1.kind.den(),
        )
    &&& x1.len() == va.cells@.len()
    &&& forall|i: int|
        0 <= i < va.cells@.len() ==> (#[trigger] x1[i])@.len() == va.cells@[i].offset.words@.len()
            && maps_ok(
            va.cells@[i].offset.den(),
            atoms_den(at),
            word_map_as_nat(x1[i]@),
            sig_den(sig),
            true,
        )
    &&& forall|i: int, k: int|
        0 <= i < va.cells@.len() && 0 <= k < va.cells@[i].offset.words@.len() ==> kind_ok(
            (#[trigger] va.cells@[i].offset.words@[k]).1.kind.den(),
        )
}

/// The source's computed word maps: every source guard word is linked to its atom (`x.1`, aliases
/// `vf.1`), and every source cell's words to the atoms of its slice cell's map (`x.0`, aliases
/// `vf.0`); carried facts `vf.2`, atom bounds `vf.3`.
#[verifier::opaque]
spec fn maps_source(
    vb: ViewData,
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    x: (Seq<WordMap>, Seq<WordMap>),
    vf: AliasView,
) -> bool {
    &&& vf.3.len() == at.len()
    &&& x.1.len() == vb.guards@.len() && vf.1.len() == vb.guards@.len()
    &&& forall|i: int|
        0 <= i < vb.guards@.len() ==> (#[trigger] x.1[i])@.len() == vb.guards@[i].words@.len()
            && links_ok(
            vb.guards@[i].den(),
            atoms_den(at),
            word_map_as_nat(x.1[i]@),
            vf.1[i].aliases,
            sig_den(sig),
            (vf.2, vf.3),
        )
    &&& forall|i: int, k: int|
        0 <= i < vb.guards@.len() && 0 <= k < vb.guards@[i].words@.len() ==> kind_ok(
            (#[trigger] vb.guards@[i].words@[k]).1.kind.den(),
        )
    &&& x.0.len() == vb.cells@.len() && vf.0.len() == vb.cells@.len()
    &&& forall|i: int|
        0 <= i < vb.cells@.len() ==> (#[trigger] x.0[i])@.len() == vb.cells@[i].offset.words@.len()
            && links_ok(
            vb.cells@[i].offset.den(),
            atoms_den(at),
            word_map_as_nat(x.0[i]@),
            vf.0[i].aliases,
            sig_den(sig),
            (vf.2, vf.3),
        )
    &&& forall|i: int, k: int|
        0 <= i < vb.cells@.len() && 0 <= k < vb.cells@[i].offset.words@.len() ==> kind_ok(
            (#[trigger] vb.cells@[i].offset.words@[k]).1.kind.den(),
        )
}

/// The slice side's terms (atoms, bounds, substitution, guards, cells, lane) name coordinates below
/// its rank and known parameters. The name's terms are `pair_ok`'s.
#[verifier::opaque]
spec fn vars_slice(va: ViewData, sig: Seq<LinearData>, at: Seq<WordData>, np: nat) -> bool {
    &&& forall|j: int|
        0 <= j < at.len() ==> vars_in((#[trigger] at[j]).index.den(), va.rank as nat, np)
    &&& forall|k: int|
        0 <= k < va.bounds@.len() ==> vars_in((#[trigger] va.bounds@[k]).den(), va.rank as nat, np)
    &&& forall|k: int| 0 <= k < sig.len() ==> vars_in((#[trigger] sig[k]).den(), va.rank as nat, np)
    &&& forall|i: int|
        0 <= i < va.guards@.len() ==> vars_in(
            (#[trigger] va.guards@[i]).linear.den(),
            va.rank as nat,
            np,
        )
    &&& forall|i: int|
        0 <= i < va.cells@.len() ==> vars_in(
            (#[trigger] va.cells@[i]).offset.linear.den(),
            va.rank as nat,
            np,
        )
    &&& vars_in(va.lane.den(), va.rank as nat, np)
}

/// As `vars_slice`, for the source, including its words' indices.
#[verifier::opaque]
spec fn vars_source(vb: ViewData, np: nat) -> bool {
    &&& forall|k: int|
        0 <= k < vb.bounds@.len() ==> vars_in((#[trigger] vb.bounds@[k]).den(), vb.rank as nat, np)
    &&& forall|i: int|
        0 <= i < vb.guards@.len() ==> vars_in(
            (#[trigger] vb.guards@[i]).linear.den(),
            vb.rank as nat,
            np,
        )
    &&& forall|i: int, k: int|
        0 <= i < vb.guards@.len() && 0 <= k < vb.guards@[i].words@.len() ==> vars_in(
            (#[trigger] vb.guards@[i].words@[k]).1.index.den(),
            vb.rank as nat,
            np,
        )
    &&& forall|i: int|
        0 <= i < vb.cells@.len() ==> vars_in(
            (#[trigger] vb.cells@[i]).offset.linear.den(),
            vb.rank as nat,
            np,
        )
    &&& forall|i: int, k: int|
        0 <= i < vb.cells@.len() && 0 <= k < vb.cells@[i].offset.words@.len() ==> vars_in(
            (#[trigger] vb.cells@[i].offset.words@[k]).1.index.den(),
            vb.rank as nat,
            np,
        )
    &&& vars_in(vb.lane.den(), vb.rank as nat, np)
}

/// The source side's aliases: the cells' and the guards' chains, the carried facts and the atoms'
/// bounds.
type AliasView = (Seq<ViaRow>, Seq<ViaRow>, Seq<MemAssert>, Seq<int>);

/// One word map per guard or cell.
type WordMaps = Vec<WordMap>;

/// The atoms, word maps and aliases of a slice and its source.
struct Built {
    /// The atoms.
    atoms: Vec<WordData>,
    /// The slice's guards' maps.
    slice_guard_maps: WordMaps,
    /// The slice's (and the source's) cells' maps.
    cell_maps: WordMaps,
    /// The source's guards' maps.
    source_guard_maps: WordMaps,
    /// The source's guards' aliases.
    guard_aliases: Vec<ViaMap>,
    /// The source's cells' aliases.
    cell_aliases: Vec<ViaMap>,
    /// The checked alias entries.
    alias_entries: Vec<AliasOk>,
    /// Each atom's bound.
    lims: Vec<u64>,
}

/// The atoms of `b` are of kinds an atom may have, and its alias entries are checked against the
/// carried facts `fs`.
spec fn built_atoms(b: Built, fs: Seq<MemAssert>) -> bool {
    &&& forall|j: int| 0 <= j < b.atoms@.len() ==> kind_ok((#[trigger] b.atoms@[j]).kind.den())
    &&& b.lims@.len() == b.atoms@.len()
    &&& alias_entries_hold(b.alias_entries@, b.atoms@, fs, b.lims@)
}

/// The aliases and bounds of `b`, with the carried facts `fs`.
spec fn vf_of(b: Built, fs: Seq<MemAssert>) -> AliasView {
    (
        vias_of(b.cell_aliases@, b.alias_entries@),
        vias_of(b.guard_aliases@, b.alias_entries@),
        fs,
        lims_of(b.lims@),
    )
}

/// The atoms, word maps and aliases of the slice `va`, with its name `ta`, and of the source `vb`
/// under `sig`, with the carried facts and alias entries `fa`.
fn build_maps(
    va: &ViewData,
    ta: &TargetData,
    vb: &ViewData,
    sig: &Vec<LinearData>,
    fa: (&Vec<AssertData>, &Vec<EqualBlockWordData>),
    f: &FrameData,
) -> (r: Result<Built, &'static str>)
    ensures
        r matches Ok(b) ==> {
            &&& b.atoms@.len() <= 0x1000_0000 && built_atoms(b, asserts_den(fa.0@))
            &&& maps_slice(*va, sig@, b.atoms@, b.slice_guard_maps@, b.cell_maps@)
            &&& maps_source(
                *vb,
                sig@,
                b.atoms@,
                (b.cell_maps@, b.source_guard_maps@),
                vf_of(b, asserts_den(fa.0@)),
            )
            &&& lims_hold(va.den(), b.atoms@, b.lims@, f.den())
        },
{
    if va.cells.len() != vb.cells.len() {
        return Err(CAUSE_REINDEX_SHAPE);
    }
    let at = match read_atoms(va, ta) {
        Some(at) => at,
        None => return Err(CAUSE_WORDS_KIND),
    };
    let (oks, lims) = match check_aliases(va, &at, fa.0, fa.1, f) {
        Some(x) => x,
        None => return Err(CAUSE_WORDS_ALIAS),
    };
    let ghost fs = asserts_den(fa.0@);
    let (gx, cx) = match (
        slice_guard_maps(&at, &va.guards, sig),
        slice_cell_maps(&at, &va.cells, sig),
    ) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(CAUSE_WORDS_UNMATCHED),
    };
    let (gbx, gv) = match source_guard_maps(&at, &vb.guards, sig, (&oks, &lims), Ghost(fs)) {
        Some(x) => x,
        None => return Err(CAUSE_WORDS_UNMATCHED),
    };
    let cv = match source_cells_given(&at, &vb.cells, &cx, sig, (&oks, &lims), Ghost(fs)) {
        Some(v) => v,
        None => return Err(CAUSE_WORDS_UNMATCHED),
    };
    let b = Built {
        atoms: at,
        slice_guard_maps: gx,
        cell_maps: cx,
        source_guard_maps: gbx,
        guard_aliases: gv,
        cell_aliases: cv,
        alias_entries: oks,
        lims,
    };
    proof {
        reveal(maps_slice);
        reveal(maps_source);
        let vf = vf_of(b, fs);
        assert forall|i: int| 0 <= i < vb.guards@.len() implies vf.1[i] == aliases_of_term(
            b.guard_aliases@[i].entries@,
            b.alias_entries@,
        ) by {}
        assert forall|i: int| 0 <= i < vb.cells@.len() implies vf.0[i] == aliases_of_term(
            b.cell_aliases@[i].entries@,
            b.alias_entries@,
        ) by {}
    }
    Ok(b)
}

/// `vars_slice` and `vars_source`, computed.
fn check_vars(
    va: &ViewData,
    vb: &ViewData,
    sig: &Vec<LinearData>,
    at: &Vec<WordData>,
    np: u64,
) -> (r: bool)
    ensures
        r ==> vars_slice(*va, sig@, at@, np as nat) && vars_source(*vb, np as nat),
{
    let ra = va.rank;

    let rb = vb.rank;
    let ok = check_atoms_in_frame(at, ra, np) && check_linears_in_frame(&va.bounds, ra, np)
        && check_linears_in_frame(&vb.bounds, rb, np) && check_linears_in_frame(sig, ra, np)
        && check_guard_vars_in_frame(&va.guards, ra, np, false) && check_guard_vars_in_frame(
        &vb.guards,
        rb,
        np,
        true,
    ) && check_cells_in_frame(&va.cells, ra, np, false) && check_cells_in_frame(
        &vb.cells,
        rb,
        np,
        true,
    ) && check_vars_in(&va.lane, ra, np) && check_vars_in(&vb.lane, rb, np);
    proof {
        reveal(vars_slice);
        reveal(vars_source);
    }
    ok
}

/// The primed slice and source.
fn primed_both(
    va: &ViewData,
    vb: &ViewData,
    at: &Vec<WordData>,
    x: (&WordMaps, &WordMaps, &WordMaps),
    sig: Ghost<Seq<LinearData>>,
    vf: Ghost<AliasView>,
) -> (r: Option<(ViewData, ViewData)>)
    requires
        maps_slice(*va, sig@, at@, x.0@, x.1@),
        maps_source(*vb, sig@, at@, (x.1@, x.2@), vf@),
    ensures
        r matches Some(p) ==> p.0.den() == primed(
            va.den(),
            atoms_den(at@),
            word_maps_as_nat(x.0@),
            word_maps_as_nat(x.1@),
        ) && p.1.den() == primed(
            vb.den(),
            atoms_den(at@),
            word_maps_as_nat(x.2@),
            word_maps_as_nat(x.1@),
        ),
{
    proof {
        reveal(maps_slice);
        reveal(maps_source);
    }
    match (build_primed_view(va, at, x.0, x.1), build_primed_view(vb, at, x.2, x.1)) {
        (Some(a), Some(b)) => Some((a, b)),
        _ => None,
    }
}

/// The certificate that the computed maps denote.
spec fn words_of(
    vs: (ViewData, ViewData),
    ts: (TargetData, TargetData),
    sig: Seq<LinearData>,
    b: Built,
    x: NameMaps,
    fs: Seq<MemAssert>,
    np: nat,
) -> WordReindex {
    let vf = vf_of(b, fs);
    WordReindex {
        slice_view: vs.0.den(),
        slice_target: ts.0.den(),
        source_view: vs.1.den(),
        source_target: ts.1.den(),
        sig: sig_den(sig),
        atoms: atoms_den(b.atoms@),
        slice_guard_atoms: word_maps_as_nat(b.slice_guard_maps@),
        slice_cell_atoms: word_maps_as_nat(b.cell_maps@),
        source_guard_atoms: word_maps_as_nat(b.source_guard_maps@),
        source_cell_atoms: word_maps_as_nat(b.cell_maps@),
        source_guard_aliases: vf.1,
        source_cell_aliases: vf.0,
        name_atoms: tx_of(x),
        name_aliases: tv_of(x, b.alias_entries@),
        facts: vf.2,
        lim: vf.3,
        param_count: np,
    }
}

/// Refused: an alias entry does not check: no slice word has its index, its bound does not hold
/// over the box, or a step's facts are not two halves of an equal-block copy from the chain's
/// current block (same kind, block length at least the bound).
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WORDS_ALIAS: &'static str =
    "an alias entry does not check: no slice word has its index, its bound does not hold over the slice's box, or a step's facts are not an equal-block copy from the chain's block";

/// Refused: a slice word's kind is not u8, u32 or i32, or the slice reads too many words.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WORDS_KIND: &'static str =
    "a slice word's kind is not u8, u32 or i32, or the slice reads too many words";

/// Refused: a source word reads no slice word under the substitution (another buffer, kind or
/// index), or a source cell's words are not its slice cell's.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WORDS_UNMATCHED: &'static str =
    "a source word reads no slice word under the substitution (another buffer, kind or index), or a source cell's words are not its slice cell's";

/// Refused: a word of the source's name is not the word at the same place of the read's name.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WORDS_NAME: &'static str =
    "a word of the source's name is not the word at the same place of the read's name (another block with no alias, another kind or index), or one name has more words";

/// Refused: a term over the words' coordinates, or the primed certificate, does not fit its integer
/// type.
#[allow(clippy::redundant_static_lifetimes, reason = "Verus needs the named lifetime on a const")]
pub const CAUSE_WORDS_SIZE: &'static str =
    "a term over the words' coordinates, or the primed certificate, does not fit its integer type";

/// The two sides of a read, as the plan's data: each view with its name, the slice's first.
type Sides<'a> = ((&'a ViewData, &'a TargetData), (&'a ViewData, &'a TargetData));

/// What `build_words` has shown of the maps `b` and the name's maps `x`: every word has its atom,
/// every term reads the coordinates it may, the names are paired, and the atoms keep their bounds
/// over the slice's box.
#[verifier::opaque]
spec fn words_built(
    vs: (ViewData, ViewData),
    ts: (TargetData, TargetData),
    sg: (Seq<LinearData>, Seq<MemAssert>),
    b: Built,
    x: NameMaps,
    f: FrameData,
) -> bool {
    let np = f.params@.len() as nat;
    &&& vs.0.bounds@.len() == vs.0.rank && vs.1.bounds@.len() == vs.1.rank && sg.0.len()
        == vs.1.rank
    &&& maps_slice(vs.0, sg.0, b.atoms@, b.slice_guard_maps@, b.cell_maps@)
    &&& maps_source(vs.1, sg.0, b.atoms@, (b.cell_maps@, b.source_guard_maps@), vf_of(b, sg.1))
    &&& vars_slice(vs.0, sg.0, b.atoms@, np)
    &&& vars_source(vs.1, np)
    &&& names_paired(ts, x, b, sg, (vs.0.rank as nat, vs.1.rank as nat, np))
    &&& b.lims@.len() == b.atoms@.len()
    &&& lims_hold(vs.0.den(), b.atoms@, b.lims@, f.den())
}

/// The atoms, the maps of both sides and of their names, checked.
fn build_words(
    s: Sides<'_>,
    sig: &Vec<LinearData>,
    f: &FrameData,
    fa: (&Vec<AssertData>, &Vec<EqualBlockWordData>),
) -> (r: Result<(Built, NameMaps), &'static str>)
    ensures
        r matches Ok(x) ==> words_built(
            (*s.0.0, *s.1.0),
            (*s.0.1, *s.1.1),
            (sig@, asserts_den(fa.0@)),
            x.0,
            x.1,
            *f,
        ),
{
    let ((va, ta), (vb, tb)) = s;
    let np = f.params.len() as u64;
    let (ra, rb) = (va.rank, vb.rank);
    if ra > 0x1000_0000 || rb > 0x1000_0000 || va.bounds.len() as u64 != ra
        || vb.bounds.len() as u64 != rb || sig.len() as u64 != rb {
        return Err(CAUSE_REINDEX_SHAPE);
    }
    let b = build_maps(va, ta, vb, sig, fa, f)?;
    if !check_vars(va, vb, sig, &b.atoms, np) {
        return Err(CAUSE_REINDEX_VARS);
    }
    let x = pair_names((ta, tb), &b, sig, Ghost(asserts_den(fa.0@)), (ra, rb, np))?;
    proof {
        reveal(words_built);
    }
    Ok((b, x))
}

/// The primed views and names of a certificate `w`.
#[verifier::opaque]
spec fn primed_as(p: ((ViewData, TargetData), (ViewData, TargetData)), w: WordReindex) -> bool {
    p.0.0.den() == w.primed_slice() && p.0.1.den() == w.primed_slice_target() && p.1.0.den()
        == w.primed_source() && p.1.1.den() == w.primed_source_target()
}

/// What `names_paired` says it of: the maps, the substitution with the carried facts, and the
/// ranks.
type Paired = (Built, (Seq<LinearData>, Seq<MemAssert>), Ranks);

/// The two names over the atoms' coordinates, for views of ranks `ra` and `rb`.
fn prime_names(
    ts: (&TargetData, &TargetData),
    x: &NameMaps,
    ra: u64,
    rb: u64,
    g: Ghost<Paired>,
) -> (r: Option<(TargetData, TargetData)>)
    requires
        names_paired((*ts.0, *ts.1), *x, g@.0, g@.1, g@.2),
    ensures
        r matches Some(p) ==> p.0.den() == primed_target(ts.0.den(), ra as nat, tx_of(*x))
            && p.1.den() == primed_target(ts.1.den(), rb as nat, tx_of(*x)),
{
    proof {
        reveal(names_paired);
    }
    let tx = (&x.group.atom_index, &x.index.atom_index, &x.element.atom_index);
    Some((build_primed_target(ts.0, ra, tx)?, build_primed_target(ts.1, rb, tx)?))
}

/// Both sides over the atoms' coordinates.
fn prime_words(
    s: Sides<'_>,
    sig: Ghost<Seq<LinearData>>,
    fs: Ghost<Seq<MemAssert>>,
    bx: (&Built, &NameMaps),
    f: &FrameData,
) -> (r: Option<((ViewData, TargetData), (ViewData, TargetData))>)
    requires
        words_built((*s.0.0, *s.1.0), (*s.0.1, *s.1.1), (sig@, fs@), *bx.0, *bx.1, *f),
    ensures
        r matches Some(p) ==> primed_as(
            p,
            words_of(
                (*s.0.0, *s.1.0),
                (*s.0.1, *s.1.1),
                sig@,
                *bx.0,
                *bx.1,
                fs@,
                f.params@.len() as nat,
            ),
        ),
{
    let ((va, ta), (vb, tb)) = s;
    let (b, x) = bx;
    proof {
        reveal(words_built);
        reveal(primed_as);
        lemma_view_rank(*va);
        lemma_view_rank(*vb);
    }
    let (pa, pb) = primed_both(
        va,
        vb,
        &b.atoms,
        (&b.slice_guard_maps, &b.cell_maps, &b.source_guard_maps),
        sig,
        Ghost(vf_of(*b, fs@)),
    )?;
    let (pta, ptb) = prime_names(
        (ta, tb),
        x,
        va.rank,
        vb.rank,
        Ghost((*b, (sig@, fs@), (va.rank as nat, vb.rank as nat, f.params@.len() as nat))),
    )?;
    Some(((pa, pta), (pb, ptb)))
}

/// What the check gives for every argument the frame admits: the parameters are known, the slice's
/// box keeps the atoms within their bounds, and the primed slice is the primed source read through
/// the substitution.
#[verifier::opaque]
spec fn words_out(f: ArgFrame, w: WordReindex) -> bool {
    forall|args: Args| #[trigger]
        args_frame(args, f) ==> params_known(args, w.param_count) && atoms_bounded(args, w)
            && reindex_ok(
            args,
            MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
            MemAssert::Stores { view: w.primed_source(), target: w.primed_source_target() },
            w.primed_substitution(),
        )
}

/// The maps are a well-formed certificate, and it keeps the atoms' bounds at every argument.
proof fn lemma_words_built(
    vs: (ViewData, ViewData),
    ts: (TargetData, TargetData),
    sg: (Seq<LinearData>, Seq<MemAssert>),
    b: Built,
    x: NameMaps,
    f: FrameData,
)
    requires
        words_built(vs, ts, sg, b, x, f),
    ensures
        words_wf(words_of(vs, ts, sg.0, b, x, sg.1, f.params@.len() as nat)),
        forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> params_known(args, f.params@.len() as nat)
                && atoms_bounded(args, words_of(vs, ts, sg.0, b, x, sg.1, f.params@.len() as nat)),
{
    reveal(words_built);
    let np = f.params@.len() as nat;
    lemma_wf_intro(vs, ts, sg.0, b, x, sg.1, np);
    lemma_frame_known(f);
    lemma_bounded(vs.0, b.atoms@, b.lims@, f, words_of(vs, ts, sg.0, b, x, sg.1, np));
}

/// The word-free check on the primed views and names gives `words_out`.
proof fn lemma_words_out(
    p: ((ViewData, TargetData), (ViewData, TargetData)),
    sig: Seq<LinearData>,
    f: ArgFrame,
    w: WordReindex,
)
    requires
        primed_as(p, w),
        sig_den(sig) == w.primed_substitution(),
        forall|args: Args| #[trigger]
            args_frame(args, f) ==> params_known(args, w.param_count) && atoms_bounded(args, w),
        forall|args: Args| #[trigger]
            args_frame(args, f) ==> reindex_ok(
                args,
                stores_den(p.0.0, p.0.1),
                stores_den(p.1.0, p.1.1),
                sig_den(sig),
            ),
    ensures
        words_out(f, w),
{
    reveal(primed_as);
    reveal(stores_den);
    reveal(words_out);
}

/// **The reindex check through words**: the slice `(va, ta)` and the source `(vb, tb)` read index
/// words; each word becomes a coordinate (an atom), the source's words are the slice's under
/// `rx.sig` (in guards, cells and the name), and the primed views and names pass the reindex check
/// (`check_reindex`). `lemma_words_trans` turns this into the piece's carry where the slice's
/// guards are defined.
pub fn check_words_reindex(
    va: &ViewData,
    ta: &TargetData,
    vb: &ViewData,
    tb: &TargetData,
    rx: &ReindexData,
    f: &FrameData,
    fa: (&Vec<AssertData>, &Vec<EqualBlockWordData>),
) -> (r: Result<Ghost<WordReindex>, &'static str>)
    ensures
        r matches Ok(w) ==> {
            &&& w@.slice_view == va.den() && w@.slice_target == ta.den() && w@.source_view
                == vb.den() && w@.source_target == tb.den()
            &&& w@.param_count == f.params@.len()
            &&& w@.facts == asserts_den(fa.0@)
            &&& words_wf(w@)
            &&& forall|args: Args| #[trigger]
                args_frame(args, f.den()) ==> params_known(args, w@.param_count) && atoms_bounded(
                    args,
                    w@,
                ) && reindex_ok(
                    args,
                    MemAssert::Stores { view: w@.primed_slice(), target: w@.primed_slice_target() },
                    MemAssert::Stores {
                        view: w@.primed_source(),
                        target: w@.primed_source_target(),
                    },
                    w@.primed_substitution(),
                )
        },
{
    let s = ((va, ta), (vb, tb));
    let (b, x) = build_words(s, &rx.sig, f, fa)?;
    let ghost fs = asserts_den(fa.0@);
    let ghost w = words_of((*va, *vb), (*ta, *tb), rx.sig@, b, x, fs, f.params@.len() as nat);
    let n = b.atoms.len() as u64;
    let (p, sig, hints) = match (
        prime_words(s, Ghost(rx.sig@), Ghost(fs), (&b, &x), f),
        build_primed_substitution(&rx.sig, n, va.rank),
        primed_hints(&rx.hints, va.rank, vb.rank, n),
    ) {
        (Some(p), Some(c), Some(d)) => (p, c, d),
        _ => return Err(CAUSE_WORDS_SIZE),
    };
    let rx2 = ReindexData { sig, hints };
    check_reindex(&p.0.0, &p.0.1, &p.1.0, &p.1.1, &rx2, f)?;
    proof {
        lemma_words_built((*va, *vb), (*ta, *tb), (rx.sig@, fs), b, x, *f);
        lemma_view_rank(*va);
        lemma_words_out(p, rx2.sig@, f.den(), w);
        reveal(words_out);
    }
    Ok(Ghost(w))
}

} // verus!
