//! The gather through words: a read whose source coordinate is an index word. The gather reads row
//! `W[p]` of a buffer that a unit stored row by row under `(-2, t)`; its certificate says
//! `t := W[p]`. The slice's words are atoms (`reindex_words`): each becomes a coordinate of the
//! augmented point, and here the substitution may name those coordinates. The source loads no word,
//! so it needs no primed copy: the word-free reindex check runs from the primed slice to the source
//! as it is, and the source point is the substitution at the augmented point.
//!
//! The slice's name may load words (`(-2, W[p])`). Each name word is an atom read through a chain
//! of equal blocks (`reindex_words::chain_ok`, empty for the atom's own word), and the name is
//! linearized over the atoms.
//!
//! The source's box asks `0 <= W[p] < N`: the slice's guards say it (they bound `W[p]` at every
//! point that counts), and their primed form is linear in the atom's coordinate. Every atom is a
//! word of a slice guard, so it has a value wherever the guards evaluate.
//!
//! The premises at the real level: the slice's guards evaluate over its box, every carried fact
//! holds (`facts_all`, for the name's chains), and over the slice's box every atom with a bound is
//! inside it (`gather_bounded`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use crate::reach_lin::*;
use crate::reach_reindex::*;
use crate::reach_values::*;
use crate::reindex_words::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The certificate
/// The gather's certificate: the real views, the substitution over the augmented slice point, the
/// slice's atoms and word maps, the name's links and the atoms' bounds.
pub struct GatherReindex {
    /// The slice's view.
    pub slice_view: View,
    /// The slice's target.
    pub slice_target: TargetName,
    /// The source's view (word-free).
    pub source_view: View,
    /// The source's target (word-free).
    pub source_target: TargetName,
    /// The substitution, one term per source coordinate, over the slice's coordinates and the
    /// atoms'.
    pub sig: Seq<Linear>,
    /// The slice's atoms.
    pub atoms: Seq<Word>,
    /// The slice's guards' atoms.
    pub guard_atoms: Seq<AtomMap>,
    /// The slice's cells' atoms.
    pub cell_atoms: Seq<AtomMap>,
    /// The name's three terms' atoms (group, index, element).
    pub name_atoms: Seq<AtomMap>,
    /// The name's three terms' links.
    pub name_aliases: Seq<ViaRow>,
    /// For each atom, a slice guard and the position of the atom's word in it.
    pub atom_guard_places: Seq<(nat, nat)>,
    /// The carried facts.
    pub facts: Seq<MemAssert>,
    /// Each atom's index bound over the slice's box (0: none claimed).
    pub lim: Seq<int>,
    /// The parameter count.
    pub param_count: nat,
}

impl GatherReindex {
    /// The primed slice: guards and cells over the atoms.
    // verus-lint: allow(no-new-open-spec): the primed slice; one line
    pub open spec fn primed_slice(self) -> View {
        primed(self.slice_view, self.atoms, self.guard_atoms, self.cell_atoms)
    }

    /// The primed name.
    // verus-lint: allow(no-new-open-spec): the primed name; one line
    pub open spec fn primed_slice_target(self) -> TargetName {
        primed_target(self.slice_target, self.slice_view.rank, self.name_atoms)
    }
}

/// Slice word `w` is atom `a` read through `steps`: one kind and index, and the steps join the
/// atom's block to the word's.
// verus-lint: allow(no-new-open-spec): kind, index and chain; the link lemma reads the three facts
pub open spec fn slice_link(w: Word, a: Word, ch: (Seq<MemAssert>, Seq<EqStep>, int)) -> bool {
    w.kind == a.kind && w.index == a.index && chain_ok(ch.0, ch.1, a.buffer, w.buffer, a.kind, ch.2)
}

/// Every word of slice term `t` is its atom `ix[k]` read through `vs[k]`.
#[verifier::opaque]
pub open spec fn name_words_linked(
    t: Affine,
    at: Seq<Word>,
    ix: Seq<nat>,
    vs: Seq<Via>,
    fl: (Seq<MemAssert>, Seq<int>),
) -> bool {
    &&& ix.len() == t.words.len()
    &&& vs.len() == t.words.len()
    &&& forall|k: int|
        #![trigger ix[k]]
        0 <= k < ix.len() ==> ix[k] < at.len() && ix[k] < fl.1.len() && slice_link(
            t.words[k].1,
            at[ix[k] as int],
            (fl.0, vs[k].steps, fl.1[ix[k] as int]),
        )
}

/// The certificate is well formed: every term reads the coordinates it may, the slice's words are
/// maps, the source is word-free, the name's words are linked atoms, and every atom is a word of a
/// slice guard.
#[verifier::opaque]
pub open spec fn gather_wf(w: GatherReindex) -> bool {
    let va = w.slice_view;
    let vb = w.source_view;
    let at = w.atoms;
    let np = w.param_count;
    let n = at.len();
    &&& va.bounds.len() == va.rank
    &&& vb.bounds.len() == vb.rank
    &&& w.sig.len() == vb.rank
    &&& w.lim.len() == n
    &&& forall|i: int|
        0 <= i < n ==> kind_ok((#[trigger] at[i]).kind) && vars_in(at[i].index, va.rank, np)
    &&& forall|k: int| 0 <= k < va.rank ==> vars_in(#[trigger] va.bounds[k], va.rank, np)
    &&& forall|k: int| 0 <= k < vb.rank ==> vars_in(#[trigger] vb.bounds[k], vb.rank, np)
    &&& forall|k: int| 0 <= k < w.sig.len() ==> vars_in(#[trigger] w.sig[k], va.rank + n, np)
    &&& w.guard_atoms.len() == va.guards.len()
    &&& forall|i: int|
        0 <= i < va.guards.len() ==> vars_in((#[trigger] va.guards[i]).linear, va.rank, np)
            && maps_ok(va.guards[i], at, w.guard_atoms[i].atom_index, w.sig, true)
    &&& forall|i: int|
        0 <= i < vb.guards.len() ==> (#[trigger] vb.guards[i]).words.len() == 0 && vars_in(
            vb.guards[i].linear,
            vb.rank,
            np,
        )
    &&& w.cell_atoms.len() == va.cells.len() && va.cells.len() == vb.cells.len()
    &&& forall|k: int|
        0 <= k < va.cells.len() ==> {
            &&& vars_in((#[trigger] va.cells[k]).offset.linear, va.rank, np)
            &&& maps_ok(va.cells[k].offset, at, w.cell_atoms[k].atom_index, w.sig, true)
            &&& vb.cells[k].offset.words.len() == 0
            &&& vars_in(vb.cells[k].offset.linear, vb.rank, np)
        }
    &&& vars_in(va.lane, va.rank, np) && vars_in(vb.lane, vb.rank, np)
    &&& w.name_atoms.len() == 3 && w.name_aliases.len() == 3
    &&& vars_in(w.slice_target.group.linear, va.rank, np) && vars_in(
        w.slice_target.index.linear,
        va.rank,
        np,
    ) && vars_in(w.slice_target.element.linear, va.rank, np)
    &&& name_words_linked(
        w.slice_target.group,
        at,
        w.name_atoms[0].atom_index,
        w.name_aliases[0].aliases,
        (w.facts, w.lim),
    )
    &&& name_words_linked(
        w.slice_target.index,
        at,
        w.name_atoms[1].atom_index,
        w.name_aliases[1].aliases,
        (w.facts, w.lim),
    )
    &&& name_words_linked(
        w.slice_target.element,
        at,
        w.name_atoms[2].atom_index,
        w.name_aliases[2].aliases,
        (w.facts, w.lim),
    )
    &&& target_loads_no_word(w.source_target)
    &&& vars_in(w.source_target.group.linear, vb.rank, np) && vars_in(
        w.source_target.index.linear,
        vb.rank,
        np,
    ) && vars_in(w.source_target.element.linear, vb.rank, np)
    &&& w.atom_guard_places.len() == n
    &&& forall|j: int|
        0 <= j < n ==> (#[trigger] w.atom_guard_places[j]).0 < va.guards.len()
            && w.atom_guard_places[j].1
            < w.guard_atoms[w.atom_guard_places[j].0 as int].atom_index.len()
            && w.guard_atoms[w.atom_guard_places[j].0 as int].atom_index[w.atom_guard_places[j].1 as int]
            == j
}

/// At `pt`, every atom with a bound has its index inside it.
#[verifier::opaque]
pub open spec fn gather_within(args: Args, pt: Point, w: GatherReindex) -> bool {
    forall|j: int|
        #![trigger w.lim[j]]
        0 <= j < w.atoms.len() && 0 < w.lim[j] ==> 0 <= lv(args, pt, w.atoms[j].index) < w.lim[j]
}

/// Every point of the slice's box is within (`gather_within`).
#[verifier::opaque]
pub open spec fn gather_bounded(args: Args, w: GatherReindex) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, w.slice_view.rank, w.slice_view.bounds) ==> gather_within(args, pt, w)
}

// ---------------------------------------------------------------- Words at a point
/// An atom's word and a block word of the same buffer and kind at the atom's index read the same
/// bytes.
proof fn lemma_atom_block(m: Mem, args: Args, pt: Point, a: Word, np: nat, d: int)
    requires
        params_known(args, np),
        vars_in(a.index, pt.len(), np),
        d == lv(args, pt, a.index),
    ensures
        word_value(m, args, pt, a) == word_value(m, args, seq![d], block_word(a.buffer, a.kind)),
{
    lemma_vars_eval(args, pt, a.index, pt.len(), np);
    lemma_first_coordinate_at(args, d);
    lemma_word_at(m, args, pt, seq![d], a, block_word(a.buffer, a.kind));
}

/// A word along a chain from atom `a` at the same index has the atom's value.
proof fn lemma_chain_word(
    m: Mem,
    args: Args,
    pt: Point,
    a: Word,
    y: BufferId,
    ch: (Seq<MemAssert>, Seq<EqStep>, int),
    np: nat,
)
    requires
        params_known(args, np),
        vars_in(a.index, pt.len(), np),
        facts_all(m, args, ch.0),
        chain_ok(ch.0, ch.1, a.buffer, y, a.kind, ch.2),
        ch.1.len() > 0 ==> 0 <= lv(args, pt, a.index) < ch.2,
    ensures
        word_value(m, args, pt, a) == word_value(
            m,
            args,
            seq![lv(args, pt, a.index)],
            block_word(y, a.kind),
        ),
{
    let d = lv(args, pt, a.index);
    lemma_atom_block(m, args, pt, a, np, d);
    if ch.1.len() > 0 {
        lemma_chain(m, args, ch.0, ch.1, (a.buffer, y), a.kind, (ch.2, d));
    } else {
        assert(a.buffer == y);
    }
}

/// A chain with steps has a positive length bound.
proof fn lemma_chain_lim(
    fs: Seq<MemAssert>,
    steps: Seq<EqStep>,
    x: BufferId,
    y: BufferId,
    kind: WordKind,
    l: int,
)
    requires
        chain_ok(fs, steps, x, y, kind, l),
        steps.len() > 0,
    ensures
        0 < l,
{
    assert(step_ok(fs, steps[0], x, kind, l));
}

/// Every atom's word has a value where the slice's guards evaluate, so its coordinate is its value
/// plus the shift.
proof fn lemma_atoms_defined(m: Mem, args: Args, pt: Point, w: GatherReindex)
    requires
        gather_wf(w),
        guards_defined(m, args, pt, w.slice_view.guards),
    ensures
        forall|j: int|
            0 <= j < w.atoms.len() ==> (#[trigger] word_value(m, args, pt, w.atoms[j])) is Some,
        forall|j: int|
            0 <= j < w.atoms.len() ==> #[trigger] word_coordinate(m, args, pt, w.atoms[j])
                == word_value(m, args, pt, w.atoms[j])->Some_0 + kind_shift(w.atoms[j].kind),
{
    reveal(gather_wf);
    reveal(maps_ok);
    assert forall|j: int| 0 <= j < w.atoms.len() implies (#[trigger] word_value(
        m,
        args,
        pt,
        w.atoms[j],
    )) is Some by {
        let (i, k) = (w.atom_guard_places[j].0 as int, w.atom_guard_places[j].1 as int);
        let g = w.slice_view.guards[i];
        assert(maps_ok(g, w.atoms, w.guard_atoms[i].atom_index, w.sig, true));
        assert(eval_affine(m, args, pt, g) is Some);
        lemma_sum_words_some(m, args, pt, g.words, g.words.len());
        assert(w.atoms[w.guard_atoms[i].atom_index[k] as int] == g.words[k].1);
        assert(word_value(m, args, pt, g.words[k].1) is Some);
    }
}

// ---------------------------------------------------------------- The augmented point
/// The augmented point: the real coordinates, then the atoms' coordinates.
proof fn lemma_augmented_point(m: Mem, args: Args, pt: Point, w: GatherReindex)
    requires
        pt.len() == w.slice_view.rank,
    ensures
        augmented_point(m, args, pt, w.atoms).len() == w.slice_view.rank + w.atoms.len(),
        forall|k: int|
            0 <= k < w.slice_view.rank ==> augmented_point(m, args, pt, w.atoms)[k] == pt[k],
        forall|i: int|
            0 <= i < w.atoms.len() ==> augmented_point(m, args, pt, w.atoms)[w.slice_view.rank + i]
                == word_coordinate(m, args, pt, w.atoms[i]),
{
}

/// The augmented point of a slice point is in the primed box.
proof fn lemma_augmented_point_in_box(m: Mem, args: Args, pt: Point, w: GatherReindex)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        in_box(args, pt, w.slice_view.rank, w.slice_view.bounds),
    ensures
        in_box(
            args,
            augmented_point(m, args, pt, w.atoms),
            w.primed_slice().rank,
            w.primed_slice().bounds,
        ),
{
    reveal(gather_wf);
    let pa = augmented_point(m, args, pt, w.atoms);
    let ra = w.slice_view.rank;
    let bs = w.primed_slice().bounds;
    lemma_augmented_point(m, args, pt, w);
    assert forall|k: int|
        #![trigger eval_linear(args, pa, bs[k])]
        0 <= k < w.primed_slice().rank implies match eval_linear(args, pa, bs[k]) {
        Some(b) => 0 <= pa[k] < b,
        None => false,
    } by {
        if k < ra {
            assert(bs[k] == w.slice_view.bounds[k]);
            lemma_linear_value_agrees(args, pt, pa, w.slice_view.bounds[k], ra, w.param_count);
            assert(eval_linear(args, pt, w.slice_view.bounds[k]) is Some);
        } else {
            let i = k - ra;
            assert(bs[k] == span_bounds(w.atoms)[i]);
            lemma_word_coordinate_range(m, args, pt, w.atoms[i]);
            reveal_with_fuel(sum_terms, 1);
            reveal_with_fuel(sum_strides, 1);
            assert(eval_linear(args, pa, bs[k]) == Some(kind_span(w.atoms[i].kind)));
        }
    }
}

/// A slice term whose words are its atoms evaluates as its linearization at the augmented point,
/// where every atom has a value.
proof fn lemma_mapped_term(m: Mem, args: Args, pt: Point, w: GatherReindex, t: Affine, ix: Seq<nat>)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        vars_in(t.linear, w.slice_view.rank, w.param_count),
        ix.len() == t.words.len(),
        forall|k: int|
            0 <= k < ix.len() ==> (#[trigger] ix[k]) < w.atoms.len() && word_value(
                m,
                args,
                pt,
                t.words[k].1,
            ) == word_value(m, args, pt, w.atoms[ix[k] as int]) && t.words[k].1.kind
                == w.atoms[ix[k] as int].kind,
        forall|j: int|
            0 <= j < w.atoms.len() ==> (#[trigger] word_value(m, args, pt, w.atoms[j])) is Some,
    ensures
        eval_affine(m, args, pt, t) == eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            linear_over_atoms(t, w.slice_view.rank, ix),
        ),
        eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            linear_over_atoms(t, w.slice_view.rank, ix),
        ) is Some,
{
    let pa = augmented_point(m, args, pt, w.atoms);
    lemma_augmented_point(m, args, pt, w);
    lemma_vars_eval(args, pt, t.linear, w.slice_view.rank, w.param_count);
    lemma_vars_terms(args, pt, t.linear, w.slice_view.rank, w.param_count);
    reveal(vars_in);
    assert(atoms_at(m, args, pt, pa, t.words, w.slice_view.rank, ix)) by {
        reveal(atoms_at);
        assert forall|k: int|
            #![trigger t.words[k]]
            0 <= k < t.words.len() implies w.slice_view.rank + ix[k] < pa.len() && pa[(
        w.slice_view.rank + ix[k]) as int] == word_coordinate(m, args, pt, t.words[k].1) by {
            assert(ix[k] < w.atoms.len());
            assert(word_value(m, args, pt, t.words[k].1) == word_value(
                m,
                args,
                pt,
                w.atoms[ix[k] as int],
            ));
        }
    }
    lemma_sum_words_some(m, args, pt, t.words, t.words.len());
    assert forall|k: int| 0 <= k < t.words.len() implies (#[trigger] word_value(
        m,
        args,
        pt,
        t.words[k].1,
    )) is Some by {
        assert(ix[k] < w.atoms.len());
        assert(word_value(m, args, pt, w.atoms[ix[k] as int]) is Some);
    }
    lemma_linear_over_atoms_eval(m, args, pt, pa, t, w.slice_view.rank, ix);
}

/// A slice guard or cell offset: its words are its atoms (`maps_ok`).
proof fn lemma_slice_mapped(
    m: Mem,
    args: Args,
    pt: Point,
    w: GatherReindex,
    t: Affine,
    ix: Seq<nat>,
)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        vars_in(t.linear, w.slice_view.rank, w.param_count),
        maps_ok(t, w.atoms, ix, w.sig, true),
        forall|j: int|
            0 <= j < w.atoms.len() ==> (#[trigger] word_value(m, args, pt, w.atoms[j])) is Some,
    ensures
        eval_affine(m, args, pt, t) == eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            linear_over_atoms(t, w.slice_view.rank, ix),
        ),
        eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            linear_over_atoms(t, w.slice_view.rank, ix),
        ) is Some,
{
    reveal(maps_ok);
    assert forall|k: int| 0 <= k < ix.len() implies (#[trigger] ix[k]) < w.atoms.len()
        && word_value(m, args, pt, t.words[k].1) == word_value(m, args, pt, w.atoms[ix[k] as int])
        && t.words[k].1.kind == w.atoms[ix[k] as int].kind by {
        assert(w.atoms[ix[k] as int] == t.words[k].1);
    }
    lemma_mapped_term(m, args, pt, w, t, ix);
}

/// A name term: its words are its atoms read through their links.
proof fn lemma_name_term(
    m: Mem,
    args: Args,
    pt: Point,
    w: GatherReindex,
    t: Affine,
    xv: (Seq<nat>, Seq<Via>),
)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        vars_in(t.linear, w.slice_view.rank, w.param_count),
        name_words_linked(t, w.atoms, xv.0, xv.1, (w.facts, w.lim)),
        facts_all(m, args, w.facts),
        gather_within(args, pt, w),
        forall|j: int|
            0 <= j < w.atoms.len() ==> (#[trigger] word_value(m, args, pt, w.atoms[j])) is Some,
    ensures
        eval_affine(m, args, pt, t) == eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            linear_over_atoms(t, w.slice_view.rank, xv.0),
        ),
        eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            linear_over_atoms(t, w.slice_view.rank, xv.0),
        ) is Some,
{
    reveal(name_words_linked);
    reveal(gather_wf);
    let ix = xv.0;
    assert forall|k: int| 0 <= k < ix.len() implies (#[trigger] ix[k]) < w.atoms.len()
        && word_value(m, args, pt, t.words[k].1) == word_value(m, args, pt, w.atoms[ix[k] as int])
        && t.words[k].1.kind == w.atoms[ix[k] as int].kind by {
        let j = ix[k] as int;
        let a = w.atoms[j];
        let ws = t.words[k].1;
        let ch = (w.facts, xv.1[k].steps, w.lim[j]);
        assert(slice_link(ws, a, ch));
        if ch.1.len() > 0 {
            lemma_chain_lim(w.facts, ch.1, a.buffer, ws.buffer, a.kind, w.lim[j]);
            reveal(gather_within);
        }
        lemma_chain_word(m, args, pt, a, ws.buffer, ch, w.param_count);
        // The name word is the block word of its buffer at the atom's index.
        lemma_atom_block(m, args, pt, ws, w.param_count, lv(args, pt, a.index));
    }
    lemma_mapped_term(m, args, pt, w, t, ix);
}

/// Where the slice's guards hold at the point, the primed guards hold at the augmented point.
proof fn lemma_primed_guards_hold(m: Mem, args: Args, pt: Point, w: GatherReindex)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        guards_defined(m, args, pt, w.slice_view.guards),
        guards_hold(m, args, pt, w.slice_view.guards),
    ensures
        linear_parts_hold(args, augmented_point(m, args, pt, w.atoms), w.primed_slice().guards),
{
    reveal(linear_parts_hold);
    reveal(gather_wf);
    let va = w.slice_view;
    let pa = augmented_point(m, args, pt, w.atoms);
    lemma_atoms_defined(m, args, pt, w);
    assert forall|i: int|
        0 <= i < w.primed_slice().guards.len() implies match #[trigger] eval_linear(
        args,
        pa,
        w.primed_slice().guards[i].linear,
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(w.primed_slice().guards[i] == primed_guards(va, w.guard_atoms)[i]);
        assert(eval_affine(m, args, pt, va.guards[i]) is Some);
        lemma_slice_mapped(m, args, pt, w, va.guards[i], w.guard_atoms[i].atom_index);
        assert(match eval_affine(m, args, pt, va.guards[i]) {
            Some(g) => g >= 0,
            None => false,
        });
    }
}

// ---------------------------------------------------------------- One point
/// The slice's scalar and name at the point are the source's at its image, where the primed cells,
/// lane and name agree.
proof fn lemma_slice_reads_source(cx: CodecEnv, m: Mem, args: Args, pt: Point, w: GatherReindex)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        guards_defined(m, args, pt, w.slice_view.guards),
        facts_all(m, args, w.facts),
        gather_within(args, pt, w),
        w.slice_view.codec == w.source_view.codec,
        forall|k: int|
            0 <= k < w.slice_view.cells.len() ==> (#[trigger] w.slice_view.cells[k]).dtype
                == w.source_view.cells[k].dtype,
        forall|k: int|
            0 <= k < w.primed_slice().cells.len() ==> free_addr(
                args,
                augmented_point(m, args, pt, w.atoms),
                #[trigger] w.primed_slice().cells[k],
            ) == free_addr(
                args,
                sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig),
                w.source_view.cells[k],
            ),
        eval_linear(args, augmented_point(m, args, pt, w.atoms), w.slice_view.lane) == eval_linear(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig),
            w.source_view.lane,
        ),
    ensures
        view_scalar(cx, m, args, w.slice_view, pt) == view_scalar(
            cx,
            m,
            args,
            w.source_view,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig),
        ),
{
    reveal(gather_wf);
    reveal(free_addr);
    let va = w.slice_view;
    let vb = w.source_view;
    let pa = augmented_point(m, args, pt, w.atoms);
    let q = sub_at(args, pa, w.sig);
    lemma_atoms_defined(m, args, pt, w);
    lemma_augmented_point(m, args, pt, w);
    assert forall|k: int| 0 <= k < va.cells.len() implies #[trigger] cell_value(
        m,
        args,
        pt,
        va.cells[k],
    ) == cell_value(m, args, q, vb.cells[k]) by {
        let ca = va.cells[k];
        let cb = vb.cells[k];
        assert(w.primed_slice().cells[k] == primed_cells(va, w.cell_atoms)[k]);
        lemma_slice_mapped(m, args, pt, w, ca.offset, w.cell_atoms[k].atom_index);
        lemma_free_affine(m, args, q, cb.offset);
        assert(cell_addr(m, args, pt, ca) == free_addr(args, pa, w.primed_slice().cells[k]));
        assert(cell_addr(m, args, q, cb) == free_addr(args, q, cb));
    }
    lemma_linear_value_agrees(args, pt, pa, va.lane, va.rank, w.param_count);
    let sa = Seq::new(va.cells.len(), |k: int| cell_value(m, args, pt, va.cells[k]).unwrap());
    let sb = Seq::new(vb.cells.len(), |k: int| cell_value(m, args, q, vb.cells[k]).unwrap());
    assert(sa =~= sb);
    if forall|k: int|
        0 <= k < va.cells.len() ==> (#[trigger] cell_value(m, args, pt, va.cells[k])) is Some {
        assert forall|k: int| 0 <= k < vb.cells.len() implies (#[trigger] cell_value(
            m,
            args,
            q,
            vb.cells[k],
        )) is Some by {
            assert(cell_value(m, args, pt, va.cells[k]) == cell_value(m, args, q, vb.cells[k]));
        }
    }
    if forall|k: int|
        0 <= k < vb.cells.len() ==> (#[trigger] cell_value(m, args, q, vb.cells[k])) is Some {
        assert forall|k: int| 0 <= k < va.cells.len() implies (#[trigger] cell_value(
            m,
            args,
            pt,
            va.cells[k],
        )) is Some by {
            assert(cell_value(m, args, pt, va.cells[k]) == cell_value(m, args, q, vb.cells[k]));
        }
    }
}

/// The slice's name at the point is the source's at its image, where the primed name's terms agree.
proof fn lemma_slice_name_is_source_name(m: Mem, args: Args, pt: Point, w: GatherReindex)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        guards_defined(m, args, pt, w.slice_view.guards),
        facts_all(m, args, w.facts),
        gather_within(args, pt, w),
        w.slice_target.node == w.source_target.node,
        eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            w.primed_slice_target().group.linear,
        ) == eval_linear(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig),
            w.source_target.group.linear,
        ),
        eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            w.primed_slice_target().index.linear,
        ) == eval_linear(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig),
            w.source_target.index.linear,
        ),
        eval_linear(
            args,
            augmented_point(m, args, pt, w.atoms),
            w.primed_slice_target().element.linear,
        ) == eval_linear(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig),
            w.source_target.element.linear,
        ),
    ensures
        forall|names: Names| #[trigger]
            target_id(m, args, names, w.slice_target, pt) == target_id(
                m,
                args,
                names,
                w.source_target,
                sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig),
            ),
{
    reveal(gather_wf);
    reveal(target_loads_no_word);
    let q = sub_at(args, augmented_point(m, args, pt, w.atoms), w.sig);
    lemma_atoms_defined(m, args, pt, w);
    lemma_name_term(
        m,
        args,
        pt,
        w,
        w.slice_target.group,
        (w.name_atoms[0].atom_index, w.name_aliases[0].aliases),
    );
    lemma_name_term(
        m,
        args,
        pt,
        w,
        w.slice_target.index,
        (w.name_atoms[1].atom_index, w.name_aliases[1].aliases),
    );
    lemma_name_term(
        m,
        args,
        pt,
        w,
        w.slice_target.element,
        (w.name_atoms[2].atom_index, w.name_aliases[2].aliases),
    );
    lemma_free_affine(m, args, q, w.source_target.group);
    lemma_free_affine(m, args, q, w.source_target.index);
    lemma_free_affine(m, args, q, w.source_target.element);
}

/// One slice point holds, from the source's `Stores` at its image, through the primed reindex.
pub proof fn lemma_gather_point(
    ctx: (CodecEnv, Mem, Names, Env),
    args: Args,
    w: GatherReindex,
    pt: Point,
)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        reindex_ok(
            args,
            MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
            MemAssert::Stores { view: w.source_view, target: w.source_target },
            w.sig,
        ),
        holds(
            ctx.0,
            ctx.1,
            args,
            ctx.2,
            MemAssert::Stores { view: w.source_view, target: w.source_target },
            ctx.3,
        ),
        in_box(args, pt, w.slice_view.rank, w.slice_view.bounds),
        guards_defined(ctx.1, args, pt, w.slice_view.guards),
        guards_hold(ctx.1, args, pt, w.slice_view.guards),
        facts_all(ctx.1, args, w.facts),
        gather_within(args, pt, w),
    ensures
        stores_at(ctx.0, ctx.1, args, ctx.2, w.slice_view, w.slice_target, ctx.3, pt),
{
    let (cx, m, names, env) = ctx;
    reveal(reindex_ok);
    reveal(point_moves);
    reveal(linear_parts_hold);
    let va = w.slice_view;
    let vb = w.source_view;
    let pa = augmented_point(m, args, pt, w.atoms);
    let q = sub_at(args, pa, w.sig);
    lemma_augmented_point_in_box(m, args, pt, w);
    assert(point_moves(
        args,
        pa,
        w.primed_slice(),
        w.primed_slice_target(),
        vb,
        w.source_target,
        w.sig,
    ));
    lemma_primed_guards_hold(m, args, pt, w);
    assert(in_box(args, q, vb.rank, vb.bounds));
    lemma_holds_at_point((cx, m, names, env), args, vb, w.source_target, q);
    assert(guards_hold(m, args, q, vb.guards)) by {
        reveal(gather_wf);
        assert forall|i: int|
            #![trigger eval_affine(m, args, q, vb.guards[i])]
            0 <= i < vb.guards.len() implies match eval_affine(m, args, q, vb.guards[i]) {
            Some(g) => g >= 0,
            None => false,
        } by {
            lemma_free_affine(m, args, q, vb.guards[i]);
            assert(match eval_linear(args, q, vb.guards[i].linear) {
                Some(g) => g >= 0,
                None => false,
            });
        }
    }
    assert forall|k: int| 0 <= k < va.cells.len() implies (#[trigger] va.cells[k]).dtype
        == vb.cells[k].dtype by {
        assert(w.primed_slice().cells[k].dtype == va.cells[k].dtype);
    }
    assert(va.codec == vb.codec);
    lemma_slice_reads_source(cx, m, args, pt, w);
    assert(w.primed_slice_target().node == w.slice_target.node);
    lemma_slice_name_is_source_name(m, args, pt, w);
}

// ---------------------------------------------------------------- The piece
/// **The gather's reindex gives the slice from the source** (`trans_ok`), where the carried facts
/// make the slice's guards evaluate over its box, every carried fact is live at the reader, and the
/// slice's box keeps the atoms within their bounds.
pub proof fn lemma_gather_trans(
    args: Args,
    w: GatherReindex,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        gather_wf(w),
        params_known(args, w.param_count),
        reindex_ok(
            args,
            MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
            MemAssert::Stores { view: w.source_view, target: w.source_target },
            w.sig,
        ),
        guards_live(args, w.slice_view, F, c),
        gather_bounded(args, w),
        w.facts.len() == F.len(),
        forall|k: int|
            0 <= k < F.len() ==> w.facts[k] == F[k].0 && #[trigger] fact_live_at(F[k].1, c),
    ensures
        trans_ok(
            args,
            MemAssert::Stores { view: w.source_view, target: w.source_target },
            MemAssert::Stores { view: w.slice_view, target: w.slice_target },
            F,
            c,
        ),
{
    reveal(guards_live);
    reveal(trans_ok);
    let a2 = MemAssert::Stores { view: w.slice_view, target: w.slice_target };
    let b = MemAssert::Stores { view: w.source_view, target: w.source_target };
    assert forall|cx: CodecEnv, m: Mem, names: Names, env: Env| #[trigger]
        holds(cx, m, args, names, a2, env) || (holds(cx, m, args, names, b, env) && facts_live(
            F,
            c,
            m,
            args,
        ) ==> holds(cx, m, args, names, a2, env)) by {
        if holds(cx, m, args, names, b, env) && facts_live(F, c, m, args) {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, w.slice_view.rank, w.slice_view.bounds) implies guards_defined(
                m,
                args,
                pt,
                w.slice_view.guards,
            ) && (guards_hold(m, args, pt, w.slice_view.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                w.slice_view,
                w.slice_target,
                env,
                pt,
            )) by {
                assert(guards_defined(m, args, pt, w.slice_view.guards));
                if guards_hold(m, args, pt, w.slice_view.guards) {
                    assert(facts_all(m, args, w.facts)) by {
                        reveal(facts_all);
                        reveal(facts_live);
                        assert forall|k: int|
                            0 <= k < w.facts.len() implies #[trigger] int_fact_holds(
                            m,
                            args,
                            w.facts[k],
                        ) by {
                            assert(fact_live_at(F[k].1, c));
                        }
                    }
                    assert(gather_within(args, pt, w)) by {
                        reveal(gather_bounded);
                    }
                    lemma_gather_point((cx, m, names, env), args, w, pt);
                }
            }
        }
    }
}

} // verus!
