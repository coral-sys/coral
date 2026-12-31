//! The gather's reindex, computed: `check_gather_reindex` builds the certificate of
//! `reindex_gather` from the plan data and the hints, and runs the word-free reindex check from the
//! primed slice to the source.
//!
//! The hints: the substitution `rx.sig` is over the primed slice's coordinates (the slice's, then
//! the atoms' in the order `reindex_words_x::slice_atoms` lists them), and `rx.hints` number the
//! primed slice's facts (its box, the atoms' boxes, its guards;
//! `reindex_words_x::build_primed_view`'s order). The alias entries are `reindex_alias_x`'s: they
//! link the name's words to the atoms.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use crate::reach_lin::*;
use crate::reach_reindex::*;
use crate::reindex_alias_x::*;
use crate::reindex_gather::*;
use crate::reindex_words::*;
use crate::reindex_words_x::*;
use coral_plan_ir::terms::{kind_eq, linear_eq};
use crate::values_pieces::{copy_affine, copy_linear};
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use vstd::prelude::*;
use vstd::view::View as _;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::WordKindData;

verus! {

/// The source loads an index word: the gather's substitution may name the atoms only of a word-free
/// source.
pub const CAUSE_GATHER_SOURCE: &'static str = "a gather's source loads an index word";

/// A word of the read's name is no atom, and no alias entry reaches it from one.
pub const CAUSE_GATHER_NAME: &'static str =
    "a word of the read's name is no atom, and no alias entry reaches it";

/// An atom of the read is no word of a slice guard, so nothing says it has a value.
pub const CAUSE_GATHER_UNGUARDED: &'static str = "an atom of the read is no word of its guards";

/// The read's name terms do not fit the coordinates and parameters, or it has a pin.
pub const CAUSE_GATHER_VARS: &'static str =
    "a gather's term names a coordinate or parameter it may not";

// ---------------------------------------------------------------- The name's links
/// One name word: its atom, or an alias entry from an atom with its index that ends in the word's
/// block.
fn link_name_word(
    w: &WordData,
    at: &Vec<WordData>,
    oks: &Vec<AliasOk>,
    lims: &Vec<u64>,
    fs: Ghost<Seq<MemAssert>>,
) -> (r: Option<(usize, Option<usize>)>)
    requires
        lims@.len() == at@.len(),
        alias_entries_hold(oks@, at@, fs@, lims@),
    ensures
        r matches Some(h) ==> h.0 < at@.len() && slice_link(
            w.den(),
            at@[h.0 as int].den(),
            (fs@, via_of(oks@, h.1).steps, lims@[h.0 as int] as int),
        ),
{
    if let Some(j) = find_atom(at, w) {
        return Some((j, None));
    }
    let mut e: usize = 0;
    while e < oks.len()
        invariant
            lims@.len() == at@.len(),
            alias_entries_hold(oks@, at@, fs@, lims@),
        decreases oks@.len() - e,
    {
        let a = oks[e].atom;
        if a < at.len() && oks[e].end == w.buffer.0 && linear_eq(&at[a].index, &w.index) && kind_eq(
            &at[a].kind,
            &w.kind,
        ) {
            proof {
                reveal(alias_entries_hold);
                assert(oks@[e as int] == oks@[e as int]);
            }
            return Some((a, Some(e)));
        }
        e += 1;
    }
    None
}

/// Each word of a name term: its atom, or an alias entry from an atom with its index that ends in
/// the word's block.
fn find_name_links(
    ws: &Vec<(i64, WordData)>,
    at: &Vec<WordData>,
    oks: &Vec<AliasOk>,
    lims: &Vec<u64>,
    fs: Ghost<Seq<MemAssert>>,
) -> (r: Option<(Vec<u64>, Vec<Option<usize>>)>)
    requires
        lims@.len() == at@.len(),
        alias_entries_hold(oks@, at@, fs@, lims@),
    ensures
        r matches Some(x) ==> x.0@.len() == ws@.len() && x.1@.len() == ws@.len() && forall|k: int|
            0 <= k < ws@.len() ==> (#[trigger] x.0@[k]) < at@.len() && slice_link(
                ws@[k].1.den(),
                at@[x.0@[k] as int].den(),
                (fs@, via_of(oks@, x.1@[k]).steps, lims@[x.0@[k] as int] as int),
            ),
{
    let mut ix: Vec<u64> = Vec::new();
    let mut os: Vec<Option<usize>> = Vec::new();
    let mut k: usize = 0;
    while k < ws.len()
        invariant
            k <= ws@.len(),
            ix@.len() == k && os@.len() == k,
            lims@.len() == at@.len(),
            alias_entries_hold(oks@, at@, fs@, lims@),
            forall|y: int|
                0 <= y < k ==> (#[trigger] ix@[y]) < at@.len() && slice_link(
                    ws@[y].1.den(),
                    at@[ix@[y] as int].den(),
                    (fs@, via_of(oks@, os@[y]).steps, lims@[ix@[y] as int] as int),
                ),
        decreases ws@.len() - k,
    {
        let found = link_name_word(&ws[k].1, at, oks, lims, fs);
        match found {
            Some((j, o)) => {
                ix.push(j as u64);
                os.push(o);
            },
            None => return None,
        }
        k += 1;
    }
    Some((ix, os))
}

/// A linked name term, as `name_words_linked` states it.
proof fn lemma_name_words_linked(
    a: AffineData,
    at: Seq<WordData>,
    xo: (Seq<u64>, Seq<Option<usize>>),
    oks: Seq<AliasOk>,
    fl: (Seq<MemAssert>, Seq<u64>),
)
    requires
        xo.0.len() == a.words@.len() && xo.1.len() == a.words@.len(),
        fl.1.len() == at.len(),
        forall|k: int|
            0 <= k < a.words@.len() ==> (#[trigger] xo.0[k]) < at.len() && slice_link(
                a.words@[k].1.den(),
                at[xo.0[k] as int].den(),
                (fl.0, via_of(oks, xo.1[k]).steps, fl.1[xo.0[k] as int] as int),
            ),
    ensures
        name_words_linked(
            a.den(),
            atoms_den(at),
            word_map_as_nat(xo.0),
            aliases_of_term(xo.1, oks).aliases,
            (fl.0, lims_of(fl.1)),
        ),
        forall|k: int|
            0 <= k < a.words@.len() ==> (#[trigger] xo.0[k]) < at.len() && a.words@[k].1.kind
                == at[xo.0[k] as int].kind,
{
    reveal(name_words_linked);
    let ix = xo.0;
    assert forall|k: int|
        #![trigger word_map_as_nat(ix)[k]]
        0 <= k < word_map_as_nat(ix).len() implies word_map_as_nat(ix)[k] < atoms_den(at).len()
        && word_map_as_nat(ix)[k] < lims_of(fl.1).len() && slice_link(
        a.den().words[k].1,
        atoms_den(at)[word_map_as_nat(ix)[k] as int],
        (
            fl.0,
            aliases_of_term(xo.1, oks).aliases[k].steps,
            lims_of(fl.1)[word_map_as_nat(ix)[k] as int],
        ),
    ) by {
        assert(word_map_as_nat(ix)[k] == ix[k] as nat);
        assert(ix[k] < at.len());
        assert(a.den().words[k] == (a.words@[k].0 as int, a.words@[k].1.den()));
    }
    assert forall|k: int| 0 <= k < a.words@.len() implies (#[trigger] xo.0[k]) < at.len()
        && a.words@[k].1.kind == at[xo.0[k] as int].kind by {
        assert(slice_link(
            a.words@[k].1.den(),
            at[xo.0[k] as int].den(),
            (fl.0, via_of(oks, xo.1[k]).steps, fl.1[xo.0[k] as int] as int),
        ));
        kind_den_inj(a.words@[k].1.kind, at[xo.0[k] as int].kind);
    }
}

/// Equal denotations, equal kinds.
proof fn kind_den_inj(a: WordKindData, b: WordKindData)
    requires
        a.den() == b.den(),
    ensures
        a == b,
{
}

// ---------------------------------------------------------------- Plain checks
/// Every guard reads no word.
fn check_guards_without_words(gs: &Vec<AffineData>) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < gs@.len() ==> (#[trigger] gs@[i]).words@.len() == 0,
{
    let mut i: usize = 0;
    while i < gs.len()
        invariant
            i <= gs@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] gs@[x]).words@.len() == 0,
        decreases gs@.len() - i,
    {
        if gs[i].words.len() != 0 {
            return false;
        }
        i += 1;
    }
    true
}

/// Every cell's offset reads no word.
fn check_cells_without_words(cs: &Vec<CellData>) -> (r: bool)
    ensures
        r ==> forall|i: int| 0 <= i < cs@.len() ==> (#[trigger] cs@[i]).offset.words@.len() == 0,
{
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len(),
            forall|x: int| 0 <= x < i ==> (#[trigger] cs@[x]).offset.words@.len() == 0,
        decreases cs@.len() - i,
    {
        if cs[i].offset.words.len() != 0 {
            return false;
        }
        i += 1;
    }
    true
}

// ---------------------------------------------------------------- Guarded atoms
/// For each atom, a slice guard and the position of the atom's word in it.
fn atom_guards(n: usize, gx: &Vec<WordMap>) -> (r: Option<Vec<(u64, u64)>>)
    ensures
        r matches Some(x) ==> x@.len() == n && forall|j: int|
            0 <= j < n ==> (#[trigger] x@[j]).0 < gx@.len() && x@[j].1 < gx@[x@[j].0 as int]@.len()
                && gx@[x@[j].0 as int]@[x@[j].1 as int] == j,
{
    let mut x: Vec<(u64, u64)> = Vec::new();
    let mut j: usize = 0;
    while j < n
        invariant
            j <= n,
            x@.len() == j,
            forall|y: int|
                0 <= y < j ==> (#[trigger] x@[y]).0 < gx@.len() && x@[y].1
                    < gx@[x@[y].0 as int]@.len() && gx@[x@[y].0 as int]@[x@[y].1 as int] == y,
        decreases n - j,
    {
        let mut hit: Option<(u64, u64)> = None;
        let mut i: usize = 0;
        while i < gx.len()
            invariant
                i <= gx@.len(),
                hit matches Some(h) ==> h.0 < gx@.len() && h.1 < gx@[h.0 as int]@.len()
                    && gx@[h.0 as int]@[h.1 as int] == j,
            decreases gx@.len() - i,
        {
            let mut k: usize = 0;
            while k < gx[i].atom_index.len()
                invariant
                    i < gx@.len(),
                    k <= gx@[i as int]@.len(),
                    hit matches Some(h) ==> h.0 < gx@.len() && h.1 < gx@[h.0 as int]@.len()
                        && gx@[h.0 as int]@[h.1 as int] == j,
                decreases gx@[i as int]@.len() - k,
            {
                if gx[i].atom_index[k] == j as u64 {
                    hit = Some((i as u64, k as u64));
                }
                k += 1;
            }
            i += 1;
        }
        match hit {
            Some(h) => x.push(h),
            None => return None,
        }
        j += 1;
    }
    Some(x)
}

// ---------------------------------------------------------------- The three sides, checked
/// One name term's links: each word's atom and alias entry.
type Links = (Seq<u64>, Seq<Option<usize>>);

/// One name term's links, as the code holds them.
type NameTermLinks = (Vec<u64>, Vec<Option<usize>>);

/// The slice side's maps, the atoms' guards and the primed view.
type CheckedSlice = (Vec<WordMap>, Vec<WordMap>, Vec<(u64, u64)>, ViewData);

/// The slice side: its atoms fit and read the slice's coordinates, every guard and cell word is its
/// atom, every atom is a guard word (`occ`), and the slice's terms read the coordinates they may.
#[verifier::opaque]
spec fn slice_side_holds(
    va: ViewData,
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    x: (Seq<WordMap>, Seq<WordMap>, Seq<(u64, u64)>),
    np: nat,
) -> bool {
    let gx = x.0;
    let cx = x.1;
    let occ = x.2;
    let ra = va.rank as nat;
    &&& va.bounds@.len() == ra
    &&& forall|j: int|
        0 <= j < at.len() ==> kind_ok((#[trigger] at[j]).kind.den()) && vars_in(
            at[j].index.den(),
            ra,
            np,
        )
    &&& forall|k: int|
        0 <= k < va.bounds@.len() ==> vars_in((#[trigger] va.bounds@[k]).den(), ra, np)
    &&& forall|k: int| 0 <= k < sig.len() ==> vars_in((#[trigger] sig[k]).den(), ra + at.len(), np)
    &&& gx.len() == va.guards@.len()
    &&& forall|i: int|
        0 <= i < va.guards@.len() ==> (#[trigger] gx[i])@.len() == va.guards@[i].words@.len()
            && maps_ok(
            va.guards@[i].den(),
            atoms_den(at),
            word_map_as_nat(gx[i]@),
            sig_den(sig),
            true,
        ) && vars_in(va.guards@[i].linear.den(), ra, np)
    &&& cx.len() == va.cells@.len()
    &&& forall|i: int|
        0 <= i < va.cells@.len() ==> maps_ok(
            va.cells@[i].offset.den(),
            atoms_den(at),
            word_map_as_nat((#[trigger] cx[i])@),
            sig_den(sig),
            true,
        ) && vars_in(va.cells@[i].offset.linear.den(), ra, np)
    &&& vars_in(va.lane.den(), ra, np)
    &&& occ.len() == at.len()
    &&& forall|j: int|
        0 <= j < at.len() ==> (#[trigger] occ[j]).0 < gx.len() && occ[j].1
            < gx[occ[j].0 as int]@.len() && gx[occ[j].0 as int]@[occ[j].1 as int] == j
}

/// The slice side, checked, with its primed view. `Err` names the cause.
fn check_slice_side(va: &ViewData, sig: &Vec<LinearData>, at: &Vec<WordData>, np: u64) -> (r:
    Result<CheckedSlice, &'static str>)
    requires
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
        at@.len() <= 0x1000_0000,
        va.rank <= 0x1000_0000,
    ensures
        r matches Ok(x) ==> slice_side_holds(*va, sig@, at@, (x.0@, x.1@, x.2@), np as nat)
            && x.3.den() == primed(
            va.den(),
            atoms_den(at@),
            word_maps_as_nat(x.0@),
            word_maps_as_nat(x.1@),
        ),
{
    let ra = va.rank;
    let n = at.len() as u64;
    if va.bounds.len() as u64 != ra {
        return Err(CAUSE_REINDEX_SHAPE);
    }
    let (gx, cx) = match (
        slice_guard_maps(at, &va.guards, sig),
        slice_cell_maps(at, &va.cells, sig),
    ) {
        (Some(a), Some(b)) => (a, b),
        _ => return Err(CAUSE_WORDS_UNMATCHED),
    };
    let occ = match atom_guards(at.len(), &gx) {
        Some(x) => x,
        None => return Err(CAUSE_GATHER_UNGUARDED),
    };
    if !check_atoms_in_frame(at, ra, np) || !check_linears_in_frame(&va.bounds, ra, np)
        || !check_linears_in_frame(sig, ra + n, np) || !check_guard_vars_in_frame(
        &va.guards,
        ra,
        np,
        false,
    ) || !check_cells_in_frame(&va.cells, ra, np, false) || !check_vars_in(&va.lane, ra, np) {
        return Err(CAUSE_GATHER_VARS);
    }
    let pa = match build_primed_view(va, at, &gx, &cx) {
        Some(p) => p,
        None => return Err(CAUSE_WORDS_SIZE),
    };
    proof {
        reveal(slice_side_holds);
    }
    Ok((gx, cx, occ, pa))
}

/// The source side: word-free, its terms read its coordinates, and its name is word-free.
#[verifier::opaque]
spec fn source_side_holds(vb: ViewData, tb: TargetData, np: nat) -> bool {
    let rb = vb.rank as nat;
    &&& vb.bounds@.len() == rb
    &&& forall|k: int|
        0 <= k < vb.bounds@.len() ==> vars_in((#[trigger] vb.bounds@[k]).den(), rb, np)
    &&& forall|i: int|
        0 <= i < vb.guards@.len() ==> (#[trigger] vb.guards@[i]).words@.len() == 0 && vars_in(
            vb.guards@[i].linear.den(),
            rb,
            np,
        )
    &&& forall|i: int|
        0 <= i < vb.cells@.len() ==> (#[trigger] vb.cells@[i]).offset.words@.len() == 0 && vars_in(
            vb.cells@[i].offset.linear.den(),
            rb,
            np,
        )
    &&& vars_in(vb.lane.den(), rb, np)
    &&& target_loads_no_word(tb.den())
    &&& vars_in(tb.den().group.linear, rb, np) && vars_in(tb.den().index.linear, rb, np) && vars_in(
        tb.den().element.linear,
        rb,
        np,
    )
}

/// The source side, checked. `Err` names the cause.
fn check_source_side(vb: &ViewData, tb: &TargetData, np: u64) -> (r: Result<(), &'static str>)
    ensures
        r is Ok ==> source_side_holds(*vb, *tb, np as nat),
{
    let rb = vb.rank;
    if !check_guards_without_words(&vb.guards) || !check_cells_without_words(&vb.cells) {
        return Err(CAUSE_GATHER_SOURCE);
    }
    if vb.bounds.len() as u64 != rb || !check_linears_in_frame(&vb.bounds, rb, np)
        || !check_guard_vars_in_frame(&vb.guards, rb, np, false) || !check_cells_in_frame(
        &vb.cells,
        rb,
        np,
        false,
    ) || !check_vars_in(&vb.lane, rb, np) || !check_target_in_frame(tb, rb, np) {
        return Err(CAUSE_GATHER_VARS);
    }
    proof {
        reveal(source_side_holds);
    }
    Ok(())
}

/// The name side: no pin, its terms read the slice's coordinates, and every name word is its linked
/// atom.
#[verifier::opaque]
spec fn name_side_holds(
    ta: TargetData,
    at: Seq<WordData>,
    tl: (Links, Links, Links),
    al: (Seq<AliasOk>, Seq<u64>, Seq<AssertData>),
    rn: (nat, nat),
) -> bool {
    let oks = al.0;
    let lims = al.1;
    let facts = al.2;
    let ra = rn.0;
    let np = rn.1;
    let fl = (asserts_den(facts), lims_of(lims));
    &&& vars_in(ta.group.linear.den(), ra, np) && vars_in(ta.index.linear.den(), ra, np) && vars_in(
        ta.element.linear.den(),
        ra,
        np,
    )
    &&& name_words_linked(
        ta.group.den(),
        atoms_den(at),
        word_map_as_nat(tl.0.0),
        aliases_of_term(tl.0.1, oks).aliases,
        fl,
    )
    &&& name_words_linked(
        ta.index.den(),
        atoms_den(at),
        word_map_as_nat(tl.1.0),
        aliases_of_term(tl.1.1, oks).aliases,
        fl,
    )
    &&& name_words_linked(
        ta.element.den(),
        atoms_den(at),
        word_map_as_nat(tl.2.0),
        aliases_of_term(tl.2.1, oks).aliases,
        fl,
    )
}

/// One name term's words, linked to their atoms (`name_words_linked`), each of a kind an atom may
/// have.
fn check_name_term(
    t: &AffineData,
    at: &Vec<WordData>,
    al: (&Vec<AliasOk>, &Vec<u64>, &Vec<AssertData>),
) -> (r: Option<NameTermLinks>)
    requires
        al.1@.len() == at@.len(),
        alias_entries_hold(al.0@, at@, asserts_den(al.2@), al.1@),
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
    ensures
        r matches Some(x) ==> {
            &&& x.0@.len() == t.words@.len()
            &&& name_words_linked(
                t.den(),
                atoms_den(at@),
                word_map_as_nat(x.0@),
                aliases_of_term(x.1@, al.0@).aliases,
                (asserts_den(al.2@), lims_of(al.1@)),
            )
            &&& forall|k: int|
                0 <= k < t.words@.len() ==> kind_ok((#[trigger] t.words@[k]).1.kind.den())
        },
{
    let (oks, lims, facts) = al;
    let ghost fs = asserts_den(facts@);
    let x = find_name_links(&t.words, at, oks, lims, Ghost(fs))?;
    proof {
        lemma_name_words_linked(*t, at@, (x.0@, x.1@), oks@, (fs, lims@));
        assert forall|k: int| 0 <= k < t.words@.len() implies kind_ok(
            (#[trigger] t.words@[k]).1.kind.den(),
        ) by {
            assert(x.0@[k] < at@.len());
        }
    }
    Some(x)
}

/// The name side, checked, with the primed name.
fn check_name_side(
    ta: &TargetData,
    at: &Vec<WordData>,
    al: (&Vec<AliasOk>, &Vec<u64>, &Vec<AssertData>),
    ra: u64,
    np: u64,
) -> (r: Result<(NameTermLinks, NameTermLinks, NameTermLinks, TargetData), &'static str>)
    requires
        al.1@.len() == at@.len(),
        alias_entries_hold(al.0@, at@, asserts_den(al.2@), al.1@),
        forall|j: int| 0 <= j < at@.len() ==> kind_ok((#[trigger] at@[j]).kind.den()),
    ensures
        r matches Ok(x) ==> {
            &&& name_side_holds(
                *ta,
                at@,
                ((x.0.0@, x.0.1@), (x.1.0@, x.1.1@), (x.2.0@, x.2.1@)),
                (al.0@, al.1@, al.2@),
                (ra as nat, np as nat),
            )
            &&& x.3.den() == primed_target(
                ta.den(),
                ra as nat,
                seq![
                    AtomMap { atom_index: word_map_as_nat(x.0.0@) },
                    AtomMap { atom_index: word_map_as_nat(x.1.0@) },
                    AtomMap { atom_index: word_map_as_nat(x.2.0@) },
                ],
            )
        },
{
    if ta.pin.is_some() || !check_vars_in(&ta.group.linear, ra, np) || !check_vars_in(
        &ta.index.linear,
        ra,
        np,
    ) || !check_vars_in(&ta.element.linear, ra, np) {
        return Err(CAUSE_GATHER_VARS);
    }
    let (t0, t1, t2) = match (
        check_name_term(&ta.group, at, al),
        check_name_term(&ta.index, at, al),
        check_name_term(&ta.element, at, al),
    ) {
        (Some(a), Some(b), Some(c)) => (a, b, c),
        _ => return Err(CAUSE_GATHER_NAME),
    };
    let pta = match build_primed_target(ta, ra, (&t0.0, &t1.0, &t2.0)) {
        Some(p) => p,
        None => return Err(CAUSE_WORDS_SIZE),
    };
    proof {
        reveal(name_side_holds);
    }
    Ok((t0, t1, t2, pta))
}

// ---------------------------------------------------------------- The check
/// The certificate the checked data denote.
spec fn gather_of(
    vs: (ViewData, TargetData, ViewData, TargetData),
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    maps: (Seq<WordMap>, Seq<WordMap>, Seq<(u64, u64)>),
    tl: (Links, Links, Links),
    al: (Seq<AliasOk>, Seq<u64>, Seq<AssertData>),
    np: nat,
) -> GatherReindex {
    GatherReindex {
        slice_view: vs.0.den(),
        slice_target: vs.1.den(),
        source_view: vs.2.den(),
        source_target: vs.3.den(),
        sig: sig_den(sig),
        atoms: atoms_den(at),
        guard_atoms: word_maps_as_nat(maps.0),
        cell_atoms: word_maps_as_nat(maps.1),
        name_atoms: seq![
            AtomMap { atom_index: word_map_as_nat(tl.0.0) },
            AtomMap { atom_index: word_map_as_nat(tl.1.0) },
            AtomMap { atom_index: word_map_as_nat(tl.2.0) },
        ],
        name_aliases: seq![
            aliases_of_term(tl.0.1, al.0),
            aliases_of_term(tl.1.1, al.0),
            aliases_of_term(tl.2.1, al.0),
        ],
        atom_guard_places: maps.2.map_values(|o: (u64, u64)| (o.0 as nat, o.1 as nat)),
        facts: asserts_den(al.2),
        lim: lims_of(al.1),
        param_count: np,
    }
}

/// Everything the gather's check builds before the reindex check: the atoms, the alias entries and
/// bounds, the word maps, the atoms' guards, the name's links, and the primed slice and name.
struct GatherBuilt {
    /// The atoms.
    atoms: Vec<WordData>,
    /// The checked alias entries.
    alias_entries: Vec<AliasOk>,
    /// Each atom's bound.
    lims: Vec<u64>,
    /// The slice's guards' maps, cells' maps, and each atom's guard.
    slice: CheckedSlice,
    /// The name's links.
    name_links: (NameTermLinks, NameTermLinks, NameTermLinks),
    /// The primed name.
    primed_target: TargetData,
}

/// The certificate the built data denote.
spec fn w_of(
    vs: (ViewData, TargetData, ViewData, TargetData),
    sig: Seq<LinearData>,
    facts: Seq<AssertData>,
    b: GatherBuilt,
    np: nat,
) -> GatherReindex {
    gather_of(
        vs,
        sig,
        b.atoms@,
        (b.slice.0@, b.slice.1@, b.slice.2@),
        (
            (b.name_links.0.0@, b.name_links.0.1@),
            (b.name_links.1.0@, b.name_links.1.1@),
            (b.name_links.2.0@, b.name_links.2.1@),
        ),
        (b.alias_entries@, b.lims@, facts),
        np,
    )
}

/// The built data's facts: the three sides checked, the primed slice and name, and the atoms'
/// bounds.
#[verifier::opaque]
spec fn built_ok(
    vs: (ViewData, TargetData, ViewData, TargetData),
    sig: Seq<LinearData>,
    fl: (Seq<AssertData>, ArgFrame),
    b: GatherBuilt,
    np: nat,
) -> bool {
    let va = vs.0;
    let ta = vs.1;
    let vb = vs.2;
    let tb = vs.3;
    let x = (b.slice.0@, b.slice.1@, b.slice.2@);
    let tl = (
        (b.name_links.0.0@, b.name_links.0.1@),
        (b.name_links.1.0@, b.name_links.1.1@),
        (b.name_links.2.0@, b.name_links.2.1@),
    );
    &&& sig.len() == vb.rank && va.cells@.len() == vb.cells@.len() && b.lims@.len()
        == b.atoms@.len()
    &&& slice_side_holds(va, sig, b.atoms@, x, np)
    &&& source_side_holds(vb, tb, np)
    &&& name_side_holds(ta, b.atoms@, tl, (b.alias_entries@, b.lims@, fl.0), (va.rank as nat, np))
    &&& b.slice.3.den() == primed(
        va.den(),
        atoms_den(b.atoms@),
        word_maps_as_nat(b.slice.0@),
        word_maps_as_nat(b.slice.1@),
    )
    &&& b.primed_target.den() == primed_target(
        ta.den(),
        va.rank as nat,
        seq![
            AtomMap { atom_index: word_map_as_nat(b.name_links.0.0@) },
            AtomMap { atom_index: word_map_as_nat(b.name_links.1.0@) },
            AtomMap { atom_index: word_map_as_nat(b.name_links.2.0@) },
        ],
    )
    &&& lims_hold(va.den(), b.atoms@, b.lims@, fl.1)
}

/// The three sides of the gather, checked and built.
fn build_gather_sides(
    vs: (&ViewData, &TargetData, &ViewData, &TargetData),
    rx: &ReindexData,
    f: &FrameData,
    fa: (&Vec<AssertData>, &Vec<EqualBlockWordData>),
) -> (r: Result<GatherBuilt, &'static str>)
    ensures
        r matches Ok(b) ==> built_ok(
            (*vs.0, *vs.1, *vs.2, *vs.3),
            rx.sig@,
            (fa.0@, f.den()),
            b,
            f.params@.len() as nat,
        ),
{
    let (va, ta, vb, tb) = vs;
    let (facts, alias) = fa;
    let np = f.params.len() as u64;
    if va.rank > 0x1000_0000 || vb.rank > 0x1000_0000 || vb.bounds.len() as u64 != vb.rank
        || rx.sig.len() as u64 != vb.rank || va.cells.len() != vb.cells.len() {
        return Err(CAUSE_REINDEX_SHAPE);
    }
    check_source_side(vb, tb, np)?;
    let at = match slice_atoms(va) {
        Some(at) => at,
        None => return Err(CAUSE_WORDS_KIND),
    };
    let (oks, lims) = match check_aliases(va, &at, facts, alias, f) {
        Some(x) => x,
        None => return Err(CAUSE_WORDS_ALIAS),
    };
    let sl = check_slice_side(va, &rx.sig, &at, np)?;
    let (t0, t1, t2, pta) = check_name_side(ta, &at, (&oks, &lims, facts), va.rank, np)?;
    let b = GatherBuilt {
        atoms: at,
        alias_entries: oks,
        lims,
        slice: sl,
        name_links: (t0, t1, t2),
        primed_target: pta,
    };
    proof {
        reveal(built_ok);
    }
    Ok(b)
}

/// The built data give a well-formed certificate.
proof fn lemma_built_wf(
    vs: (ViewData, TargetData, ViewData, TargetData),
    sig: Seq<LinearData>,
    fl: (Seq<AssertData>, ArgFrame),
    b: GatherBuilt,
    np: nat,
)
    requires
        built_ok(vs, sig, fl, b, np),
    ensures
        gather_wf(w_of(vs, sig, fl.0, b, np)),
{
    reveal(built_ok);
    let w = w_of(vs, sig, fl.0, b, np);
    lemma_gather_intro(
        vs,
        sig,
        b.atoms@,
        (b.slice.0@, b.slice.1@, b.slice.2@),
        (
            (b.name_links.0.0@, b.name_links.0.1@),
            (b.name_links.1.0@, b.name_links.1.1@),
            (b.name_links.2.0@, b.name_links.2.1@),
        ),
        (b.alias_entries@, b.lims@, fl.0),
        w,
    );
}

/// What the check gives for every argument the frame admits: the parameters are known, the slice's
/// box keeps the linked atoms within their bounds, and the primed slice and name are the source
/// read through the substitution.
#[verifier::opaque]
pub open spec fn gather_out(f: ArgFrame, w: GatherReindex) -> bool {
    forall|args: Args| #[trigger]
        args_frame(args, f) ==> params_known(args, w.param_count) && gather_bounded(args, w)
            && reindex_ok(
            args,
            MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
            MemAssert::Stores { view: w.source_view, target: w.source_target },
            w.sig,
        )
}

/// **The gather's reindex check**: the slice `(va, ta)` reads index words and the source `(vb, tb)`
/// none; the substitution names the slice's coordinates and its atoms'; every atom is a word of a
/// slice guard; the name's words are atoms or reached from one by an alias entry; the primed slice
/// passes the word-free reindex check to the source. `reindex_gather::lemma_gather_trans` turns
/// this into the piece's carry (`gather_out` gives its premises per argument).
pub fn check_gather_reindex(
    vs: (&ViewData, &TargetData, &ViewData, &TargetData),
    rx: &ReindexData,
    f: &FrameData,
    fa: (&Vec<AssertData>, &Vec<EqualBlockWordData>),
) -> (r: Result<Ghost<GatherReindex>, &'static str>)
    ensures
        r matches Ok(w) ==> {
            &&& w@.slice_view == vs.0.den() && w@.slice_target == vs.1.den() && w@.source_view
                == vs.2.den() && w@.source_target == vs.3.den()
            &&& w@.param_count == f.params@.len()
            &&& w@.facts == asserts_den(fa.0@)
            &&& gather_wf(w@)
            &&& gather_out(f.den(), w@)
        },
{
    let b = build_gather_sides(vs, rx, f, fa)?;
    let ghost w = w_of((*vs.0, *vs.1, *vs.2, *vs.3), rx.sig@, fa.0@, b, f.params@.len() as nat);
    proof {
        lemma_built_wf(
            (*vs.0, *vs.1, *vs.2, *vs.3),
            rx.sig@,
            (fa.0@, f.den()),
            b,
            f.params@.len() as nat,
        );
    }
    check_primed_gather(vs, rx, f, fa, &b)?;
    Ok(Ghost(w))
}

/// The word-free reindex check from the primed slice and name to the source, and its meaning for
/// the certificate.
fn check_primed_gather(
    vs: (&ViewData, &TargetData, &ViewData, &TargetData),
    rx: &ReindexData,
    f: &FrameData,
    fa: (&Vec<AssertData>, &Vec<EqualBlockWordData>),
    b: &GatherBuilt,
) -> (r: Result<(), &'static str>)
    requires
        built_ok(
            (*vs.0, *vs.1, *vs.2, *vs.3),
            rx.sig@,
            (fa.0@, f.den()),
            *b,
            f.params@.len() as nat,
        ),
    ensures
        r is Ok ==> gather_out(
            f.den(),
            w_of((*vs.0, *vs.1, *vs.2, *vs.3), rx.sig@, fa.0@, *b, f.params@.len() as nat),
        ),
{
    check_reindex(&b.slice.3, &b.primed_target, vs.2, vs.3, rx, f)?;
    proof {
        reveal(built_ok);
        reveal(gather_out);
        let w = w_of((*vs.0, *vs.1, *vs.2, *vs.3), rx.sig@, fa.0@, *b, f.params@.len() as nat);
        lemma_gather_out(vs, (&b.slice.3, &b.primed_target), rx, f, (&b.atoms, &b.lims), w);
    }
    Ok(())
}

/// The certificate's primed views are the code's, and the slice's box keeps the linked atoms within
/// their bounds.
proof fn lemma_gather_out(
    vs: (&ViewData, &TargetData, &ViewData, &TargetData),
    ps: (&ViewData, &TargetData),
    rx: &ReindexData,
    f: &FrameData,
    al: (&Vec<WordData>, &Vec<u64>),
    w: GatherReindex,
)
    requires
        w.slice_view == vs.0.den() && w.slice_target == vs.1.den() && w.source_view == vs.2.den()
            && w.source_target == vs.3.den() && w.sig == sig_den(rx.sig@),
        w.param_count == f.params@.len() && w.atoms == atoms_den(al.0@) && w.lim == lims_of(al.1@),
        ps.0.den() == primed(vs.0.den(), w.atoms, w.guard_atoms, w.cell_atoms),
        ps.1.den() == primed_target(vs.1.den(), vs.0.rank as nat, w.name_atoms),
        al.1@.len() == al.0@.len(),
        lims_hold(vs.0.den(), al.0@, al.1@, f.den()),
        forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> reindex_ok(
                args,
                stores_den(*ps.0, *ps.1),
                stores_den(*vs.2, *vs.3),
                sig_den(rx.sig@),
            ),
    ensures
        forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> params_known(args, w.param_count) && gather_bounded(
                args,
                w,
            ) && reindex_ok(
                args,
                MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
                MemAssert::Stores { view: w.source_view, target: w.source_target },
                w.sig,
            ),
{
    lemma_frame_known(*f);
    reveal(stores_den);
    reveal(ViewData::den);
    assert(w.primed_slice_target() == ps.1.den());
    assert(w.primed_slice() == ps.0.den());
    assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies params_known(
        args,
        w.param_count,
    ) && gather_bounded(args, w) && reindex_ok(
        args,
        MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
        MemAssert::Stores { view: w.source_view, target: w.source_target },
        w.sig,
    ) by {
        reveal(gather_bounded);
        reveal(gather_within);
        reveal(lims_hold);
        assert forall|pt: Point| #[trigger]
            in_box(args, pt, w.slice_view.rank, w.slice_view.bounds) implies gather_within(
            args,
            pt,
            w,
        ) by {
            assert forall|j: int|
                #![trigger w.lim[j]]
                0 <= j < w.atoms.len() && 0 < w.lim[j] implies 0 <= lv(args, pt, w.atoms[j].index)
                < w.lim[j] by {
                assert(w.atoms[j] == al.0@[j].den());
                assert(w.lim[j] == al.1@[j] as int);
                assert(0 < al.1@[j]);
            }
        }
    }
}

/// The slice side's part of `gather_wf`.
proof fn lemma_intro_slice(
    va: ViewData,
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    x: (Seq<WordMap>, Seq<WordMap>, Seq<(u64, u64)>),
    w: GatherReindex,
)
    requires
        slice_side_holds(va, sig, at, x, w.param_count),
        w.slice_view == va.den() && w.sig == sig_den(sig) && w.atoms == atoms_den(at)
            && w.guard_atoms == word_maps_as_nat(x.0) && w.cell_atoms == word_maps_as_nat(x.1),
        w.atom_guard_places == x.2.map_values(|o: (u64, u64)| (o.0 as nat, o.1 as nat)),
    ensures
        w.slice_view.bounds.len() == w.slice_view.rank,
        forall|i: int|
            0 <= i < w.atoms.len() ==> kind_ok((#[trigger] w.atoms[i]).kind) && vars_in(
                w.atoms[i].index,
                w.slice_view.rank,
                w.param_count,
            ),
        forall|k: int|
            0 <= k < w.slice_view.rank ==> vars_in(
                #[trigger] w.slice_view.bounds[k],
                w.slice_view.rank,
                w.param_count,
            ),
        forall|k: int|
            0 <= k < w.sig.len() ==> vars_in(
                #[trigger] w.sig[k],
                w.slice_view.rank + w.atoms.len(),
                w.param_count,
            ),
        w.guard_atoms.len() == w.slice_view.guards.len(),
        forall|i: int|
            0 <= i < w.slice_view.guards.len() ==> vars_in(
                (#[trigger] w.slice_view.guards[i]).linear,
                w.slice_view.rank,
                w.param_count,
            ) && maps_ok(w.slice_view.guards[i], w.atoms, w.guard_atoms[i].atom_index, w.sig, true),
        w.cell_atoms.len() == w.slice_view.cells.len(),
        forall|k: int|
            0 <= k < w.slice_view.cells.len() ==> vars_in(
                (#[trigger] w.slice_view.cells[k]).offset.linear,
                w.slice_view.rank,
                w.param_count,
            ) && maps_ok(
                w.slice_view.cells[k].offset,
                w.atoms,
                w.cell_atoms[k].atom_index,
                w.sig,
                true,
            ),
        vars_in(w.slice_view.lane, w.slice_view.rank, w.param_count),
        w.atom_guard_places.len() == w.atoms.len(),
        forall|j: int|
            0 <= j < w.atoms.len() ==> (#[trigger] w.atom_guard_places[j]).0
                < w.slice_view.guards.len() && w.atom_guard_places[j].1
                < w.guard_atoms[w.atom_guard_places[j].0 as int].atom_index.len()
                && w.guard_atoms[w.atom_guard_places[j].0 as int].atom_index[w.atom_guard_places[j].1 as int]
                == j,
{
    reveal(slice_side_holds);
    reveal(ViewData::den);
    reveal(sig_den);
    let (gx, cx, occ) = x;
    assert forall|i: int| 0 <= i < w.atoms.len() implies kind_ok((#[trigger] w.atoms[i]).kind)
        && vars_in(w.atoms[i].index, w.slice_view.rank, w.param_count) by {
        assert(w.atoms[i] == at[i].den());
    }
    assert forall|k: int| 0 <= k < w.slice_view.rank implies vars_in(
        #[trigger] w.slice_view.bounds[k],
        w.slice_view.rank,
        w.param_count,
    ) by {
        assert(w.slice_view.bounds[k] == va.bounds@[k].den());
    }
    assert forall|k: int| 0 <= k < w.sig.len() implies vars_in(
        #[trigger] w.sig[k],
        w.slice_view.rank + w.atoms.len(),
        w.param_count,
    ) by {
        assert(w.sig[k] == sig[k].den());
    }
    assert forall|i: int| 0 <= i < w.slice_view.guards.len() implies vars_in(
        (#[trigger] w.slice_view.guards[i]).linear,
        w.slice_view.rank,
        w.param_count,
    ) && maps_ok(w.slice_view.guards[i], w.atoms, w.guard_atoms[i].atom_index, w.sig, true) by {
        assert(w.slice_view.guards[i] == va.guards@[i].den());
        assert(w.guard_atoms[i].atom_index == word_map_as_nat(gx[i]@));
    }
    assert forall|k: int| 0 <= k < w.slice_view.cells.len() implies vars_in(
        (#[trigger] w.slice_view.cells[k]).offset.linear,
        w.slice_view.rank,
        w.param_count,
    ) && maps_ok(
        w.slice_view.cells[k].offset,
        w.atoms,
        w.cell_atoms[k].atom_index,
        w.sig,
        true,
    ) by {
        assert(w.slice_view.cells[k] == va.cells@[k].den());
        assert(w.cell_atoms[k].atom_index == word_map_as_nat(cx[k]@));
    }
    assert forall|j: int| 0 <= j < w.atoms.len() implies (#[trigger] w.atom_guard_places[j]).0
        < w.slice_view.guards.len() && w.atom_guard_places[j].1
        < w.guard_atoms[w.atom_guard_places[j].0 as int].atom_index.len()
        && w.guard_atoms[w.atom_guard_places[j].0 as int].atom_index[w.atom_guard_places[j].1 as int]
        == j by {
        assert(w.atom_guard_places[j] == (occ[j].0 as nat, occ[j].1 as nat));
        let i = occ[j].0 as int;
        assert(w.guard_atoms[i].atom_index == word_map_as_nat(gx[i]@));
    }
}

/// The source side's part of `gather_wf`.
proof fn lemma_intro_source(vb: ViewData, tb: TargetData, w: GatherReindex)
    requires
        source_side_holds(vb, tb, w.param_count),
        w.source_view == vb.den() && w.source_target == tb.den(),
    ensures
        w.source_view.bounds.len() == w.source_view.rank,
        forall|k: int|
            0 <= k < w.source_view.rank ==> vars_in(
                #[trigger] w.source_view.bounds[k],
                w.source_view.rank,
                w.param_count,
            ),
        forall|i: int|
            0 <= i < w.source_view.guards.len() ==> (#[trigger] w.source_view.guards[i]).words.len()
                == 0 && vars_in(w.source_view.guards[i].linear, w.source_view.rank, w.param_count),
        forall|k: int|
            0 <= k < w.source_view.cells.len() ==> (
            #[trigger] w.source_view.cells[k]).offset.words.len() == 0 && vars_in(
                w.source_view.cells[k].offset.linear,
                w.source_view.rank,
                w.param_count,
            ),
        vars_in(w.source_view.lane, w.source_view.rank, w.param_count),
        target_loads_no_word(w.source_target),
        vars_in(w.source_target.group.linear, w.source_view.rank, w.param_count) && vars_in(
            w.source_target.index.linear,
            w.source_view.rank,
            w.param_count,
        ) && vars_in(w.source_target.element.linear, w.source_view.rank, w.param_count),
{
    reveal(source_side_holds);
    reveal(ViewData::den);
    assert forall|k: int| 0 <= k < w.source_view.rank implies vars_in(
        #[trigger] w.source_view.bounds[k],
        w.source_view.rank,
        w.param_count,
    ) by {
        assert(w.source_view.bounds[k] == vb.bounds@[k].den());
    }
    assert forall|i: int| 0 <= i < w.source_view.guards.len() implies (
    #[trigger] w.source_view.guards[i]).words.len() == 0 && vars_in(
        w.source_view.guards[i].linear,
        w.source_view.rank,
        w.param_count,
    ) by {
        assert(w.source_view.guards[i] == vb.guards@[i].den());
    }
    assert forall|k: int| 0 <= k < w.source_view.cells.len() implies (
    #[trigger] w.source_view.cells[k]).offset.words.len() == 0 && vars_in(
        w.source_view.cells[k].offset.linear,
        w.source_view.rank,
        w.param_count,
    ) by {
        assert(w.source_view.cells[k] == vb.cells@[k].den());
    }
}

/// The certificate is well formed, from the checks' results.
proof fn lemma_gather_intro(
    vs: (ViewData, TargetData, ViewData, TargetData),
    sig: Seq<LinearData>,
    at: Seq<WordData>,
    x: (Seq<WordMap>, Seq<WordMap>, Seq<(u64, u64)>),
    tl: (Links, Links, Links),
    al: (Seq<AliasOk>, Seq<u64>, Seq<AssertData>),
    w: GatherReindex,
)
    requires
        w == gather_of(vs, sig, at, x, tl, al, w.param_count),
        sig.len() == vs.2.rank && vs.0.cells@.len() == vs.2.cells@.len() && al.1.len() == at.len(),
        slice_side_holds(vs.0, sig, at, x, w.param_count),
        source_side_holds(vs.2, vs.3, w.param_count),
        name_side_holds(vs.1, at, tl, al, (vs.0.rank as nat, w.param_count)),
    ensures
        gather_wf(w),
{
    reveal(gather_wf);
    reveal(name_side_holds);
    reveal(ViewData::den);
    reveal(sig_den);
    lemma_intro_slice(vs.0, sig, at, x, w);
    lemma_intro_source(vs.2, vs.3, w);
}

} // verus!
