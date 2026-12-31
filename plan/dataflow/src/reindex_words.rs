//! The reindex piece through index words, as paged reads need it. A word term is an atom: the
//! slice's words become extra coordinates of its point (each word's value plus a shift that puts it
//! in `[0, span)`), and each source word maps to the slice word it equals (same buffer and kind,
//! the same index under the substitution, so the same address in the same memory). The word-free
//! reindex check (`reach_reindex`) then runs on the primed views, and the bridge here carries its
//! result back to the real views at each memory.
//!
//! The three terms of a name (group, index, element) go the same way as a cell's offset: word `k`
//! of the source's term is word `k` of the slice's, read through an alias where the source reads
//! another block (`pair_ok`). So an entry fact that names a state by a word of the uploaded block
//! is the source of a port that names it by the word's copy.
//!
//! This file has the proofs: the atoms' coordinates, the linearization of an affine term over them
//! (`linear_over_atoms`, `lemma_linear_over_atoms_eval`), the primed views and the bridge. The
//! check itself is `reindex_words_x`.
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
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::pair_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::facts::word_d0_den;
#[cfg(verus_keep_ghost)]
use coral_plan_ir::ids::BufferIx;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Atoms
/// The word kinds an atom may have: values fit a span of at most 2^32.
// verus-lint: allow(no-new-open-spec): the atom kinds; the coordinate lemmas read the three cases
pub open spec fn kind_ok(k: WordKind) -> bool {
    k is U8 || k is U32 || k is I32
}

/// The shift that puts a word's value at or above 0.
// verus-lint: allow(no-new-open-spec): a word kind's shift, a constant per kind that the lemmas compute with
pub open spec fn kind_shift(k: WordKind) -> int {
    if k is I32 {
        2147483648
    } else {
        0
    }
}

/// The span of a word's shifted values.
// verus-lint: allow(no-new-open-spec): a word kind's span, a constant per kind that the bounds compute with
pub open spec fn kind_span(k: WordKind) -> int {
    if k is U8 {
        256
    } else {
        4294967296
    }
}

/// A word's coordinate at `pt`: its value plus the shift, or the shift where it has no value.
// verus-lint: allow(no-new-open-spec): a word's coordinate; the evaluation lemmas unfold it at each word
pub open spec fn word_coordinate(m: Mem, args: Args, pt: Point, w: Word) -> int {
    match word_value(m, args, pt, w) {
        Some(v) => v + kind_shift(w.kind),
        None => kind_shift(w.kind),
    }
}

/// A word of a kind with a span lies in `[0, span)` after the shift.
pub proof fn lemma_word_coordinate_range(m: Mem, args: Args, pt: Point, w: Word)
    requires
        kind_ok(w.kind),
    ensures
        0 <= word_coordinate(m, args, pt, w) < kind_span(w.kind),
{
    match word_addr(args, pt, w) {
        Some(a) => match read_bytes(m, a, word_width(w.kind)) {
            Some(bs) => {
                assert(bs.len() == word_width(w.kind));
                assert(0 <= bs[0] <= 255);
                if !(w.kind is U8) {
                    assert(0 <= bs[1] <= 255 && 0 <= bs[2] <= 255 && 0 <= bs[3] <= 255);
                    assert(0 <= le_u32(bs) < 4294967296);
                }
            },
            None => {},
        },
        None => {},
    }
}

// ---------------------------------------------------------------- Sums
/// `sum ws[k].0 * kind_shift(ws[k].1.kind)` over the first `n` words.
// verus-lint: allow(no-new-open-spec): a recursive sum its own lemmas unfold step by step
pub open spec fn word_shift_sum(ws: Seq<(int, Word)>, n: nat) -> int
    decreases n,
{
    if n == 0 {
        0
    } else {
        word_shift_sum(ws, (n - 1) as nat) + ws[n - 1].0 * kind_shift(ws[n - 1].1.kind)
    }
}

/// The words' terms over the atoms' coordinates: word `k` on coordinate `base + ix[k]`.
// verus-lint: allow(no-new-open-spec): the atoms' terms of a linearized term; one line the evaluation lemmas index
pub open spec fn word_terms(ws: Seq<(int, Word)>, base: nat, ix: Seq<nat>) -> Seq<(int, Var)> {
    Seq::new(ws.len(), |k: int| (ws[k].0, Var::Dim(DimId(base + ix[k]))))
}

/// The affine term as a linear term over the point and the atoms' coordinates (from `base` on).
// verus-lint: allow(no-new-open-spec): the linearization; the checks compare it field by field
pub open spec fn linear_over_atoms(a: Affine, base: nat, ix: Seq<nat>) -> Linear {
    Linear {
        constant: a.linear.constant - word_shift_sum(a.words, a.words.len()),
        terms: a.linear.terms + word_terms(a.words, base, ix),
        stride_terms: a.linear.stride_terms,
    }
}

/// A sum over two term lists is the sum of the sums.
pub proof fn lemma_term_sum_add(
    args: Args,
    pt: Point,
    s: Seq<(int, Var)>,
    t: Seq<(int, Var)>,
    n: nat,
)
    requires
        n <= t.len(),
    ensures
        term_sum(args, pt, s + t, s.len() + n) == term_sum(args, pt, s, s.len()) + term_sum(
            args,
            pt,
            t,
            n,
        ),
    decreases n,
{
    if n == 0 {
        lemma_term_sum_prefix(args, pt, s, s + t, s.len());
    } else {
        lemma_term_sum_add(args, pt, s, t, (n - 1) as nat);
        assert((s + t)[s.len() + n - 1] == t[n - 1]);
    }
}

/// A sum over a prefix two lists share is the same.
pub proof fn lemma_term_sum_prefix(
    args: Args,
    pt: Point,
    s: Seq<(int, Var)>,
    u: Seq<(int, Var)>,
    n: nat,
)
    requires
        n <= s.len(),
        n <= u.len(),
        forall|k: int| 0 <= k < n ==> s[k] == u[k],
    ensures
        term_sum(args, pt, s, n) == term_sum(args, pt, u, n),
    decreases n,
{
    if n > 0 {
        lemma_term_sum_prefix(args, pt, s, u, (n - 1) as nat);
    }
}

/// Terms over coordinates below `nd` (and parameters) have one sum at two points that agree below
/// `nd`.
pub proof fn lemma_term_sum_agree(
    args: Args,
    p1: Point,
    p2: Point,
    t: Seq<(int, Var)>,
    n: nat,
    nd: nat,
)
    requires
        n <= t.len(),
        nd <= p1.len(),
        nd <= p2.len(),
        forall|k: int| 0 <= k < nd ==> p1[k] == p2[k],
        forall|k: int|
            0 <= k < n ==> match (#[trigger] t[k]).1 {
                Var::Dim(d) => d.0 < nd,
                Var::Param(_) => true,
                _ => false,
            },
    ensures
        term_sum(args, p1, t, n) == term_sum(args, p2, t, n),
    decreases n,
{
    if n > 0 {
        lemma_term_sum_agree(args, p1, p2, t, (n - 1) as nat, nd);
        let v = t[n - 1].1;
        match v {
            Var::Dim(d) => {
                assert(var_val(args, p1, v) == Some(p1[d.0 as int]));
                assert(var_val(args, p2, v) == Some(p2[d.0 as int]));
            },
            _ => {},
        }
    }
}

/// The words' coordinates at the augmented point: word `k`'s coordinate is its own at the base
/// point.
#[verifier::opaque]
pub open spec fn atoms_at(
    m: Mem,
    args: Args,
    p: Point,
    pa: Point,
    ws: Seq<(int, Word)>,
    base: nat,
    ix: Seq<nat>,
) -> bool {
    &&& ix.len() == ws.len()
    &&& forall|k: int|
        #![trigger ws[k]]
        0 <= k < ws.len() ==> base + ix[k] < pa.len() && pa[(base + ix[k]) as int]
            == word_coordinate(m, args, p, ws[k].1)
}

/// The words' sum, where every word has a value, is the sum of their coordinates less the shifts.
pub proof fn lemma_word_sum(
    m: Mem,
    args: Args,
    p: Point,
    pa: Point,
    ws: Seq<(int, Word)>,
    at: (nat, Seq<nat>),
    n: nat,
)
    requires
        n <= ws.len(),
        atoms_at(m, args, p, pa, ws, at.0, at.1),
        sum_words(m, args, p, ws, n) is Some,
    ensures
        sum_words(m, args, p, ws, n) == Some(
            term_sum(args, pa, word_terms(ws, at.0, at.1), n) - word_shift_sum(ws, n),
        ),
    decreases n,
{
    reveal(atoms_at);
    if n > 0 {
        lemma_word_sum(m, args, p, pa, ws, at, (n - 1) as nat);
        let base = at.0;
        let ix = at.1;
        let k = n - 1;
        let wt = word_terms(ws, base, ix);
        assert(wt[k] == (ws[k].0, Var::Dim(DimId(base + ix[k]))));
        let x = word_value(m, args, p, ws[k].1)->Some_0;
        assert(word_coordinate(m, args, p, ws[k].1) == x + kind_shift(ws[k].1.kind));
        assert(var_val(args, pa, Var::Dim(DimId(base + ix[k]))) == Some(pa[(base + ix[k]) as int]));
        vstd::arithmetic::mul::lemma_mul_is_distributive_add(ws[k].0, x, kind_shift(ws[k].1.kind));
    }
}

/// **An affine term evaluates as its linearization over the augmented point**, where its words have
/// values and its linear part reads only coordinates below `base` (where the two points agree) and
/// known parameters.
pub proof fn lemma_linear_over_atoms_eval(
    m: Mem,
    args: Args,
    p: Point,
    pa: Point,
    a: Affine,
    base: nat,
    ix: Seq<nat>,
)
    requires
        base == p.len(),
        base <= pa.len(),
        forall|k: int| 0 <= k < base ==> p[k] == pa[k],
        a.linear.stride_terms.len() == 0,
        terms_def(args, p, a.linear.terms),
        forall|k: int|
            0 <= k < a.linear.terms.len() ==> match (#[trigger] a.linear.terms[k]).1 {
                Var::Dim(d) => d.0 < base,
                Var::Param(_) => true,
                _ => false,
            },
        atoms_at(m, args, p, pa, a.words, base, ix),
        sum_words(m, args, p, a.words, a.words.len()) is Some,
    ensures
        eval_affine(m, args, p, a) == eval_linear(args, pa, linear_over_atoms(a, base, ix)),
        eval_linear(args, pa, linear_over_atoms(a, base, ix)) is Some,
{
    reveal(atoms_at);
    let l = linear_over_atoms(a, base, ix);
    let wt = word_terms(a.words, base, ix);
    lemma_linear_value_eval(args, p, a.linear);
    lemma_word_sum(m, args, p, pa, a.words, (base, ix), a.words.len());
    assert(l.terms == a.linear.terms + wt);
    assert(terms_def(args, pa, l.terms)) by {
        reveal(terms_def);
        assert forall|i: int| 0 <= i < l.terms.len() implies (#[trigger] var_val(
            args,
            pa,
            l.terms[i].1,
        )) is Some by {
            if i < a.linear.terms.len() {
                assert(l.terms[i] == a.linear.terms[i]);
                assert(var_val(args, p, a.linear.terms[i].1) is Some);
            } else {
                let k = i - a.linear.terms.len();
                assert(l.terms[i] == wt[k]);
                assert(base + ix[k] < pa.len());
            }
        }
    }
    lemma_linear_value_eval(args, pa, l);
    lemma_term_sum_add(args, pa, a.linear.terms, wt, wt.len());
    lemma_term_sum_agree(args, p, pa, a.linear.terms, a.linear.terms.len(), base);
}

// ---------------------------------------------------------------- The primed views
/// The atoms' coordinates appended to a point.
// verus-lint: allow(no-new-open-spec): the augmented point; one line the point lemmas index
pub open spec fn augmented_point(m: Mem, args: Args, pt: Point, at: Seq<Word>) -> Point {
    pt + Seq::new(at.len(), |i: int| word_coordinate(m, args, pt, at[i]))
}

/// The atoms' span bounds.
// verus-lint: allow(no-new-open-spec): the atoms' bounds; one line the box lemmas index
pub open spec fn span_bounds(at: Seq<Word>) -> Seq<Linear> {
    Seq::new(
        at.len(),
        |i: int|
            Linear {
                constant: kind_span(at[i].kind),
                terms: Seq::empty(),
                stride_terms: Seq::empty(),
            },
    )
}

/// The atoms' identity terms in the substitution: source coordinate `rb + i` is slice coordinate
/// `base + i`.
// verus-lint: allow(no-new-open-spec): the atoms' identity terms; one line the substitution lemmas index
pub open spec fn atom_sig(n: nat, base: nat) -> Seq<Linear> {
    Seq::new(
        n,
        |i: int|
            Linear {
                constant: 0,
                terms: seq![(1int, Var::Dim(DimId(base + i as nat)))],
                stride_terms: Seq::empty(),
            },
    )
}

/// A word-free affine term.
// verus-lint: allow(no-new-open-spec): a word-free term; one line
pub open spec fn without_words(l: Linear) -> Affine {
    Affine { linear: l, words: Seq::empty() }
}

/// The atoms of one guard's or cell's words, in word order (a word map).
pub struct AtomMap {
    /// Word `k`'s atom.
    pub atom_index: Seq<nat>,
}

/// The primed view: guards and cell offsets linearized over the atoms (word maps `gx` and `cx`),
/// the atoms' span bounds appended.
// verus-lint: allow(no-new-open-spec): the primed view; the reindex lemmas read its fields
pub open spec fn primed(v: View, at: Seq<Word>, gx: Seq<AtomMap>, cx: Seq<AtomMap>) -> View {
    View {
        rank: v.rank + at.len(),
        bounds: v.bounds + span_bounds(at),
        guards: primed_guards(v, gx),
        cells: primed_cells(v, cx),
        ..v
    }
}

/// The primed view's guards: each linearized over the atoms with its word map.
// verus-lint: allow(no-new-open-spec): the primed guards; one line the reindex lemmas index
pub open spec fn primed_guards(v: View, gx: Seq<AtomMap>) -> Seq<Affine> {
    Seq::new(
        v.guards.len(),
        |i: int| without_words(linear_over_atoms(v.guards[i], v.rank, gx[i].atom_index)),
    )
}

/// The primed view's cells: each offset linearized over the atoms with its word map.
// verus-lint: allow(no-new-open-spec): the primed cells; one line the reindex lemmas index
pub open spec fn primed_cells(v: View, cx: Seq<AtomMap>) -> Seq<Cell> {
    Seq::new(
        v.cells.len(),
        |k: int|
            Cell {
                buffer: v.cells[k].buffer,
                offset: without_words(
                    linear_over_atoms(v.cells[k].offset, v.rank, cx[k].atom_index),
                ),
                dtype: v.cells[k].dtype,
            },
    )
}

/// A name linearized over the atoms, term by term (`tx`: group, index, element). No pin: at a point
/// of a view the pinned coordinate is the point's own, and `target_id` reads no pin.
// verus-lint: allow(no-new-open-spec): the primed name; one line the target lemmas read
pub open spec fn primed_target(t: TargetName, base: nat, tx: Seq<AtomMap>) -> TargetName {
    TargetName {
        node: t.node,
        group: without_words(linear_over_atoms(t.group, base, tx[0].atom_index)),
        index: without_words(linear_over_atoms(t.index, base, tx[1].atom_index)),
        element: without_words(linear_over_atoms(t.element, base, tx[2].atom_index)),
        pin: no_pin(),
    }
}

/// Word `w` of the source is atom `a` of the slice: one buffer and kind, and its index under the
/// substitution is the atom's index.
// verus-lint: allow(no-new-open-spec): one buffer, kind and index; the word lemmas read the three facts
pub open spec fn word_match(w: Word, a: Word, sig: Seq<Linear>) -> bool {
    w.buffer == a.buffer && w.kind == a.kind && same_after_substitution(a.index, w.index, sig)
}

/// Every word of affine `t` has its atom `ix[k]`, which is the word itself (slice side) or matches
/// it (source side).
#[verifier::opaque]
pub open spec fn maps_ok(
    t: Affine,
    at: Seq<Word>,
    ix: Seq<nat>,
    sig: Seq<Linear>,
    slice: bool,
) -> bool {
    &&& ix.len() == t.words.len()
    &&& forall|k: int|
        #![trigger ix[k]]
        0 <= k < ix.len() ==> ix[k] < at.len() && if slice {
            at[ix[k] as int] == t.words[k].1
        } else {
            word_match(t.words[k].1, at[ix[k] as int], sig)
        }
}

/// One step of a word alias: carried facts `forward_fact` and `back` say block `x` (the step's
/// start) equals block `reached_buffer` word by word over `[0, word_count)` (`eq_form` both ways).
pub struct EqStep {
    /// The fact `x[d] - reached_buffer[d] >= 0`.
    pub forward_fact: nat,
    /// The fact `reached_buffer[d] - x[d] >= 0`.
    pub back: nat,
    /// The block the step reaches.
    pub reached_buffer: BufferId,
    /// The block length.
    pub word_count: int,
}

/// A source word's alias: the steps from its atom's buffer to its own (none: the same buffer).
pub struct Via {
    /// The steps.
    pub steps: Seq<EqStep>,
}

/// The aliases of one source guard's or cell's words.
pub struct ViaRow {
    /// Word `k`'s alias.
    pub aliases: Seq<Via>,
}

/// The index `d0` of a rank-1 fact.
// verus-lint: allow(no-new-open-spec): the block index term; one line
pub open spec fn first_coordinate() -> Linear {
    Linear { constant: 0, terms: seq![(1int, Var::Dim(DimId(0)))], stride_terms: Seq::empty() }
}

/// The word of block `x` at `d0`.
// verus-lint: allow(no-new-open-spec): a block word; one line
pub open spec fn block_word(x: BufferId, kind: WordKind) -> Word {
    Word { buffer: x, index: first_coordinate(), kind }
}

/// The fact `x[d] - y[d] >= 0` for `d < n` (one half of a block copy's equality, `words_equal`).
/// Word `d` of one block is word `d` of the other: only a copy that keeps each word's index joins
/// two blocks, so a shifted copy does not alias.
// verus-lint: allow(no-new-open-spec): the fact's form; the checks compare it whole
pub open spec fn eq_form(x: BufferId, y: BufferId, kind: WordKind, n: int) -> MemAssert {
    MemAssert::AllHold {
        rank: 1,
        bounds: seq![Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() }],
        guards: Seq::empty(),
        conclusion: Affine {
            linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
            words: seq![(1int, block_word(x, kind)), (-1int, block_word(y, kind))],
        },
    }
}

/// `eq_form` on 32-bit words is the meaning of `copy::host::words_equal`'s fact (`pair_den`): the
/// one text of a block copy's equality.
pub proof fn lemma_eq_form_words_equal(x: BufferIx, y: BufferIx, n: int)
    ensures
        eq_form(BufferId(x.0 as nat), BufferId(y.0 as nat), WordKind::I32, n) == pair_den(x, y, n),
{
    assert(block_word(BufferId(x.0 as nat), WordKind::I32) == word_d0_den(x));
    assert(block_word(BufferId(y.0 as nat), WordKind::I32) == word_d0_den(y));
}

/// Step `st` from block `x`: its two facts are `x = st.reached_buffer` both ways, over a block that
/// covers `[0, l)`, on 32-bit words: exactly the two facts `copy::host::words_equal` states
/// (`lemma_eq_form_words_equal`).
// verus-lint: allow(no-new-open-spec): one step's facts; the chain lemma reads them
pub open spec fn step_ok(
    fs: Seq<MemAssert>,
    st: EqStep,
    x: BufferId,
    kind: WordKind,
    l: int,
) -> bool {
    kind == WordKind::I32 && st.forward_fact < fs.len() && st.back < fs.len() && 0 < l
        <= st.word_count && fs[st.forward_fact as int] == eq_form(
        x,
        st.reached_buffer,
        kind,
        st.word_count,
    ) && fs[st.back as int] == eq_form(st.reached_buffer, x, kind, st.word_count)
}

/// The steps lead from block `x` to block `y`.
// verus-lint: allow(no-new-open-spec): a recursive chain its own lemma unfolds step by step
pub open spec fn chain_ok(
    fs: Seq<MemAssert>,
    steps: Seq<EqStep>,
    x: BufferId,
    y: BufferId,
    kind: WordKind,
    l: int,
) -> bool
    decreases steps.len(),
{
    if steps.len() == 0 {
        x == y
    } else {
        step_ok(fs, steps[0], x, kind, l) && chain_ok(
            fs,
            steps.drop_first(),
            steps[0].reached_buffer,
            y,
            kind,
            l,
        )
    }
}

/// Source word `w` is atom `a` read through the alias `steps`: one kind, one index under the
/// substitution, and the steps join the atom's buffer to the word's.
// verus-lint: allow(no-new-open-spec): kind, index and chain; the word lemma reads the three facts
pub open spec fn word_link(
    w: Word,
    a: Word,
    sig: Seq<Linear>,
    ch: (Seq<MemAssert>, Seq<EqStep>, int),
) -> bool {
    w.kind == a.kind && same_after_substitution(a.index, w.index, sig) && chain_ok(
        ch.0,
        ch.1,
        a.buffer,
        w.buffer,
        a.kind,
        ch.2,
    )
}

/// Every word of source term `t` is its atom `ix[k]` read through its alias `vs[k]` (atom bounds
/// `lim`).
#[verifier::opaque]
pub open spec fn links_ok(
    t: Affine,
    at: Seq<Word>,
    ix: Seq<nat>,
    vs: Seq<Via>,
    sig: Seq<Linear>,
    fl: (Seq<MemAssert>, Seq<int>),
) -> bool {
    &&& ix.len() == t.words.len()
    &&& vs.len() == t.words.len()
    &&& forall|k: int|
        #![trigger ix[k]]
        0 <= k < ix.len() ==> ix[k] < at.len() && ix[k] < fl.1.len() && word_link(
            t.words[k].1,
            at[ix[k] as int],
            sig,
            (fl.0, vs[k].steps, fl.1[ix[k] as int]),
        )
}

/// The ranks of the slice and of the source, and the parameter count.
pub type Ranks = (nat, nat, nat);

/// The atoms and the substitution, then the carried facts and the atoms' bounds.
pub type AtomView = ((Seq<Word>, Seq<Linear>), (Seq<MemAssert>, Seq<int>));

/// Slice term `t.0` and source term `t.1` read their words in pairs: word `k` of the slice's is
/// atom `xv.0[k]`, and word `k` of the source's is that same atom read through the alias `xv.1[k]`.
/// Each term reads coordinates of its own side.
#[verifier::opaque]
pub open spec fn pair_ok(
    t: (Affine, Affine),
    xv: (Seq<nat>, Seq<Via>),
    e: AtomView,
    n: Ranks,
) -> bool {
    &&& vars_in(t.0.linear, n.0, n.2)
    &&& vars_in(t.1.linear, n.1, n.2)
    &&& maps_ok(t.0, e.0.0, xv.0, e.0.1, true)
    &&& links_ok(t.1, e.0.0, xv.0, xv.1, e.0.1, e.1)
    &&& forall|k: int|
        0 <= k < t.1.words.len() ==> vars_in((#[trigger] t.1.words[k]).1.index, n.1, n.2)
}

/// Every carried fact holds at `m`.
#[verifier::opaque]
pub open spec fn facts_all(m: Mem, args: Args, fs: Seq<MemAssert>) -> bool {
    forall|k: int| 0 <= k < fs.len() ==> #[trigger] int_fact_holds(m, args, fs[k])
}

/// The reindex through words: the real views, the substitution, the slice's atoms and every word's
/// atom.
pub struct WordReindex {
    /// The slice's view.
    pub slice_view: View,
    /// The slice's target.
    pub slice_target: TargetName,
    /// The source's view.
    pub source_view: View,
    /// The source's target.
    pub source_target: TargetName,
    /// The substitution, one term per source coordinate.
    pub sig: Seq<Linear>,
    /// The slice's atoms.
    pub atoms: Seq<Word>,
    /// The slice's guards' atoms.
    pub slice_guard_atoms: Seq<AtomMap>,
    /// The slice's cells' atoms.
    pub slice_cell_atoms: Seq<AtomMap>,
    /// The source's guards' atoms.
    pub source_guard_atoms: Seq<AtomMap>,
    /// The source's cells' atoms.
    pub source_cell_atoms: Seq<AtomMap>,
    /// The source's guards' aliases.
    pub source_guard_aliases: Seq<ViaRow>,
    /// The source's cells' aliases.
    pub source_cell_aliases: Seq<ViaRow>,
    /// The atoms of the name's three terms (group, index, element), the same for the slice and the
    /// source.
    pub name_atoms: Seq<AtomMap>,
    /// The aliases of the source's name's three terms.
    pub name_aliases: Seq<ViaRow>,
    /// The carried facts the aliases name.
    pub facts: Seq<MemAssert>,
    /// Each atom's index bound over the slice's box (0: none claimed).
    pub lim: Seq<int>,
    /// The parameter count.
    pub param_count: nat,
}

impl WordReindex {
    /// The primed slice.
    // verus-lint: allow(no-new-open-spec): the primed slice; one line
    pub open spec fn primed_slice(self) -> View {
        primed(self.slice_view, self.atoms, self.slice_guard_atoms, self.slice_cell_atoms)
    }

    /// The primed source.
    // verus-lint: allow(no-new-open-spec): the primed source; one line
    pub open spec fn primed_source(self) -> View {
        primed(self.source_view, self.atoms, self.source_guard_atoms, self.source_cell_atoms)
    }

    /// The primed slice's name.
    // verus-lint: allow(no-new-open-spec): the primed slice's name; one line
    pub open spec fn primed_slice_target(self) -> TargetName {
        primed_target(self.slice_target, self.slice_view.rank, self.name_atoms)
    }

    /// The primed source's name.
    // verus-lint: allow(no-new-open-spec): the primed source's name; one line
    pub open spec fn primed_source_target(self) -> TargetName {
        primed_target(self.source_target, self.source_view.rank, self.name_atoms)
    }

    /// The pairing of slice term `t.0` with source term `t.1` as name term `k` (`pair_ok`).
    // verus-lint: allow(no-new-open-spec): `pair_ok` on the certificate's fields; one line
    pub open spec fn name_pair(self, t: (Affine, Affine), k: int) -> bool {
        pair_ok(
            t,
            (self.name_atoms[k].atom_index, self.name_aliases[k].aliases),
            ((self.atoms, self.sig), (self.facts, self.lim)),
            (self.slice_view.rank, self.source_view.rank, self.param_count),
        )
    }

    /// The primed substitution.
    // verus-lint: allow(no-new-open-spec): the primed substitution; one line
    pub open spec fn primed_substitution(self) -> Seq<Linear> {
        self.sig + atom_sig(self.atoms.len(), self.slice_view.rank)
    }
}

/// At `pt`, every atom with a bound has its index in `[0, bound)`.
#[verifier::opaque]
pub open spec fn atoms_within(args: Args, pt: Point, w: WordReindex) -> bool {
    forall|j: int|
        #![trigger w.lim[j]]
        0 <= j < w.atoms.len() && 0 < w.lim[j] ==> 0 <= lv(args, pt, w.atoms[j].index) < w.lim[j]
}

/// Every point of the slice's box has its atoms within their bounds.
#[verifier::opaque]
pub open spec fn atoms_bounded(args: Args, w: WordReindex) -> bool {
    forall|pt: Point| #[trigger]
        in_box(args, pt, w.slice_view.rank, w.slice_view.bounds) ==> atoms_within(args, pt, w)
}

/// What the aliases need at one memory and point: the carried facts hold and the atoms are within
/// their bounds.
// verus-lint: allow(no-new-open-spec): two facts the source lemmas pass on
pub open spec fn links_live(m: Mem, args: Args, pt: Point, w: WordReindex) -> bool {
    facts_all(m, args, w.facts) && atoms_within(args, pt, w)
}

/// Every term reads coordinates below the rank and known parameters, the words are maps, and the
/// cells and the name's terms pair word by word.
#[verifier::opaque]
pub open spec fn words_wf(w: WordReindex) -> bool {
    let va = w.slice_view;
    let vb = w.source_view;
    let sig = w.sig;
    let at = w.atoms;
    let np = w.param_count;
    &&& va.bounds.len() == va.rank
    &&& vb.bounds.len() == vb.rank
    &&& sig.len() == vb.rank
    &&& forall|i: int|
        0 <= i < at.len() ==> kind_ok((#[trigger] at[i]).kind) && vars_in(at[i].index, va.rank, np)
    &&& forall|k: int| 0 <= k < va.rank ==> vars_in(#[trigger] va.bounds[k], va.rank, np)
    &&& forall|k: int| 0 <= k < vb.rank ==> vars_in(#[trigger] vb.bounds[k], vb.rank, np)
    &&& forall|k: int| 0 <= k < sig.len() ==> vars_in(#[trigger] sig[k], va.rank, np)
    &&& w.slice_guard_atoms.len() == va.guards.len()
    &&& forall|i: int|
        0 <= i < va.guards.len() ==> vars_in((#[trigger] va.guards[i]).linear, va.rank, np)
            && maps_ok(va.guards[i], at, w.slice_guard_atoms[i].atom_index, sig, true)
    &&& w.source_guard_atoms.len() == vb.guards.len() && w.source_guard_aliases.len()
        == vb.guards.len() && w.lim.len() == at.len()
    &&& forall|i: int|
        0 <= i < vb.guards.len() ==> vars_in((#[trigger] vb.guards[i]).linear, vb.rank, np)
            && links_ok(
            vb.guards[i],
            at,
            w.source_guard_atoms[i].atom_index,
            w.source_guard_aliases[i].aliases,
            sig,
            (w.facts, w.lim),
        ) && forall|k: int|
            0 <= k < vb.guards[i].words.len() ==> vars_in(
                (#[trigger] vb.guards[i].words[k]).1.index,
                vb.rank,
                np,
            )
    &&& w.slice_cell_atoms.len() == va.cells.len() && w.source_cell_atoms.len() == vb.cells.len()
        && w.source_cell_aliases.len() == vb.cells.len() && va.cells.len() == vb.cells.len()
    &&& forall|k: int|
        0 <= k < va.cells.len() ==> {
            &&& vars_in((#[trigger] va.cells[k]).offset.linear, va.rank, np)
            &&& vars_in(vb.cells[k].offset.linear, vb.rank, np)
            &&& maps_ok(va.cells[k].offset, at, w.slice_cell_atoms[k].atom_index, sig, true)
            &&& links_ok(
                vb.cells[k].offset,
                at,
                w.source_cell_atoms[k].atom_index,
                w.source_cell_aliases[k].aliases,
                sig,
                (w.facts, w.lim),
            )
            &&& w.slice_cell_atoms[k] == w.source_cell_atoms[k]
            &&& forall|i: int|
                0 <= i < vb.cells[k].offset.words.len() ==> vars_in(
                    (#[trigger] vb.cells[k].offset.words[i]).1.index,
                    vb.rank,
                    np,
                )
        }
    &&& vars_in(va.lane, va.rank, np) && vars_in(vb.lane, vb.rank, np)
    &&& w.name_atoms.len() == 3 && w.name_aliases.len() == 3
    &&& w.name_pair((w.slice_target.group, w.source_target.group), 0)
    &&& w.name_pair((w.slice_target.index, w.source_target.index), 1)
    &&& w.name_pair((w.slice_target.element, w.source_target.element), 2)
}

// ---------------------------------------------------------------- Points and words
/// A sum of words has a value exactly when every word has one.
pub proof fn lemma_sum_words_some(m: Mem, args: Args, p: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len(),
    ensures
        (sum_words(m, args, p, ws, n) is Some) == (forall|k: int|
            0 <= k < n ==> (#[trigger] word_value(m, args, p, ws[k].1)) is Some),
    decreases n,
{
    if n > 0 {
        lemma_sum_words_some(m, args, p, ws, (n - 1) as nat);
        if sum_words(m, args, p, ws, n) is Some {
            assert forall|k: int| 0 <= k < n implies (#[trigger] word_value(
                m,
                args,
                p,
                ws[k].1,
            )) is Some by {
                if k < n - 1 {
                    assert(sum_words(m, args, p, ws, (n - 1) as nat) is Some);
                }
            }
        }
    }
}

/// A source word reads the address its atom reads at the slice point, so the same value.
pub proof fn lemma_word_same(
    m: Mem,
    args: Args,
    pt: Point,
    sig: Seq<Linear>,
    ws: Word,
    a: Word,
    ns: (nat, nat, nat),
)
    requires
        params_known(args, ns.2),
        pt.len() == ns.0,
        sig.len() == ns.1,
        forall|k: int| 0 <= k < sig.len() ==> vars_in(#[trigger] sig[k], ns.0, ns.2),
        vars_in(a.index, ns.0, ns.2),
        vars_in(ws.index, ns.1, ns.2),
        word_match(ws, a, sig),
    ensures
        word_value(m, args, sub_at(args, pt, sig), ws) == word_value(m, args, pt, a),
        word_coordinate(m, args, sub_at(args, pt, sig), ws) == word_coordinate(m, args, pt, a),
{
    reveal(same_after_substitution);
    reveal(sig_total);
    reveal(sub_at);
    let q = sub_at(args, pt, sig);
    assert forall|d: int| 0 <= d < sig.len() implies #[trigger] eval_linear(args, pt, sig[d])
        == Some(lv(args, pt, sig[d])) by {
        lemma_vars_eval(args, pt, sig[d], ns.0, ns.2);
    }
    assert(sig_total(args, pt, sig));
    lemma_vars_eval(args, pt, a.index, ns.0, ns.2);
    assert(q.len() == ns.1);
    lemma_vars_eval(args, q, ws.index, ns.1, ns.2);
    assert(lv(args, pt, a.index) == lv(args, q, ws.index));
    assert(word_addr(args, q, ws) == word_addr(args, pt, a));
}

/// Two words of one buffer and kind whose indices have one value read the same bytes.
pub proof fn lemma_word_at(m: Mem, args: Args, p1: Point, p2: Point, w1: Word, w2: Word)
    requires
        w1.buffer == w2.buffer,
        w1.kind == w2.kind,
        eval_linear(args, p1, w1.index) == eval_linear(args, p2, w2.index),
    ensures
        word_value(m, args, p1, w1) == word_value(m, args, p2, w2),
{
    assert(word_addr(args, p1, w1) == word_addr(args, p2, w2));
}

/// The block index at the point `[v]` is `v`.
pub proof fn lemma_first_coordinate_at(args: Args, v: int)
    ensures
        eval_linear(args, seq![v], first_coordinate()) == Some(v),
{
    let l = first_coordinate();
    let p = seq![v];
    assert(var_val(args, p, Var::Dim(DimId(0))) == Some(v));
    assert(sum_terms(args, p, l.terms, 0) == Some(0int));
    assert(sum_terms(args, p, l.terms, 1) == Some(0 + 1 * v));
    assert(sum_strides(args, p, l.stride_terms, 0) == Some(0int));
}

/// A two-word sum with a value: both words have values, and the sum is theirs.
pub proof fn lemma_two_word_sum(m: Mem, args: Args, p: Point, ws: Seq<(int, Word)>)
    requires
        ws.len() == 2,
        sum_words(m, args, p, ws, 2) is Some,
    ensures
        word_value(m, args, p, ws[0].1) is Some,
        word_value(m, args, p, ws[1].1) is Some,
        sum_words(m, args, p, ws, 2) == Some(
            ws[0].0 * word_value(m, args, p, ws[0].1)->Some_0 + ws[1].0 * word_value(
                m,
                args,
                p,
                ws[1].1,
            )->Some_0,
        ),
{
    assert(sum_words(m, args, p, ws, 1) is Some);
    assert(sum_words(m, args, p, ws, 0) == Some(0int));
}

/// Where `x[d] - y[d] >= 0` holds and `0 <= v < n`, the fact's conclusion has a value at `[v]` and
/// it is not negative.
proof fn lemma_equal_words_conclusion(
    m: Mem,
    args: Args,
    xy: (BufferId, BufferId),
    kind: WordKind,
    n: int,
    v: int,
)
    requires
        int_fact_holds(m, args, eq_form(xy.0, xy.1, kind, n)),
        0 <= v < n,
    ensures
        ({
            let c = Affine {
                linear: Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() },
                words: seq![(1int, block_word(xy.0, kind)), (-1int, block_word(xy.1, kind))],
            };
            &&& eval_affine(m, args, seq![v], c) is Some
            &&& eval_affine(m, args, seq![v], c)->Some_0 >= 0
        }),
{
    let p = seq![v];
    let b = Linear { constant: n, terms: Seq::empty(), stride_terms: Seq::empty() };
    assert(sum_terms(args, p, b.terms, 0) == Some(0int));
    assert(sum_strides(args, p, b.stride_terms, 0) == Some(0int));
    assert(eval_linear(args, p, b) == Some(n));
    match eq_form(xy.0, xy.1, kind, n) {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(bounds[0] == b);
            assert(in_box(args, p, rank, bounds));
            assert(guards_hold(m, args, p, guards));
        },
        _ => {},
    }
}

/// Where `x[d] - y[d] >= 0` holds and `0 <= v < n`, both words at `v` have values and
/// `x[v] >= y[v]`.
pub proof fn lemma_eq_half(
    m: Mem,
    args: Args,
    xy: (BufferId, BufferId),
    kind: WordKind,
    n: int,
    v: int,
)
    requires
        int_fact_holds(m, args, eq_form(xy.0, xy.1, kind, n)),
        0 <= v < n,
    ensures
        word_value(m, args, seq![v], block_word(xy.0, kind)) is Some,
        word_value(m, args, seq![v], block_word(xy.1, kind)) is Some,
        word_value(m, args, seq![v], block_word(xy.0, kind))->Some_0 >= word_value(
            m,
            args,
            seq![v],
            block_word(xy.1, kind),
        )->Some_0,
{
    let p = seq![v];
    let z = Linear { constant: 0, terms: Seq::empty(), stride_terms: Seq::empty() };
    let ws = seq![(1int, block_word(xy.0, kind)), (-1int, block_word(xy.1, kind))];
    let c = Affine { linear: z, words: ws };
    lemma_equal_words_conclusion(m, args, xy, kind, n, v);
    assert(sum_terms(args, p, z.terms, 0) == Some(0int));
    assert(sum_strides(args, p, z.stride_terms, 0) == Some(0int));
    assert(eval_linear(args, p, z) == Some(0int));
    assert(sum_words(m, args, p, ws, 2) is Some);
    lemma_two_word_sum(m, args, p, ws);
}

/// Where both halves of `x = y` hold and `0 <= v < n`, the two blocks' words at `v` have one value.
pub proof fn lemma_eq_step(
    m: Mem,
    args: Args,
    xy: (BufferId, BufferId),
    kind: WordKind,
    n: int,
    v: int,
)
    requires
        int_fact_holds(m, args, eq_form(xy.0, xy.1, kind, n)),
        int_fact_holds(m, args, eq_form(xy.1, xy.0, kind, n)),
        0 <= v < n,
    ensures
        word_value(m, args, seq![v], block_word(xy.0, kind)) == word_value(
            m,
            args,
            seq![v],
            block_word(xy.1, kind),
        ),
{
    lemma_eq_half(m, args, xy, kind, n, v);
    lemma_eq_half(m, args, (xy.1, xy.0), kind, n, v);
}

/// Along a chain of equal blocks, the first block's word at `v` and the last's have one value.
pub proof fn lemma_chain(
    m: Mem,
    args: Args,
    fs: Seq<MemAssert>,
    steps: Seq<EqStep>,
    xy: (BufferId, BufferId),
    kind: WordKind,
    lv: (int, int),
)
    requires
        facts_all(m, args, fs),
        chain_ok(fs, steps, xy.0, xy.1, kind, lv.0),
        0 <= lv.1 < lv.0,
    ensures
        word_value(m, args, seq![lv.1], block_word(xy.0, kind)) == word_value(
            m,
            args,
            seq![lv.1],
            block_word(xy.1, kind),
        ),
    decreases steps.len(),
{
    if steps.len() > 0 {
        reveal(facts_all);
        let st = steps[0];
        assert(int_fact_holds(m, args, fs[st.forward_fact as int]));
        assert(int_fact_holds(m, args, fs[st.back as int]));
        lemma_eq_step(m, args, (xy.0, st.reached_buffer), kind, st.word_count, lv.1);
        lemma_chain(m, args, fs, steps.drop_first(), (st.reached_buffer, xy.1), kind, lv);
    }
}

/// A source word read through its alias has its atom's value at the slice point, so its coordinate.
pub proof fn lemma_word_link(
    m: Mem,
    args: Args,
    pt: Point,
    sig: Seq<Linear>,
    wa: (Word, Word),
    ch: (Seq<MemAssert>, Seq<EqStep>, int),
    ns: (nat, nat, nat),
)
    requires
        params_known(args, ns.2),
        pt.len() == ns.0,
        sig.len() == ns.1,
        forall|k: int| 0 <= k < sig.len() ==> vars_in(#[trigger] sig[k], ns.0, ns.2),
        vars_in(wa.1.index, ns.0, ns.2),
        vars_in(wa.0.index, ns.1, ns.2),
        word_link(wa.0, wa.1, sig, ch),
        facts_all(m, args, ch.0),
        0 < ch.2 ==> 0 <= lv(args, pt, wa.1.index) < ch.2,
    ensures
        word_value(m, args, sub_at(args, pt, sig), wa.0) == word_value(m, args, pt, wa.1),
        word_coordinate(m, args, sub_at(args, pt, sig), wa.0) == word_coordinate(m, args, pt, wa.1),
{
    let ws = wa.0;
    let a = wa.1;
    reveal(same_after_substitution);
    reveal(sig_total);
    reveal(sub_at);
    let q = sub_at(args, pt, sig);
    assert forall|d: int| 0 <= d < sig.len() implies #[trigger] eval_linear(args, pt, sig[d])
        == Some(lv(args, pt, sig[d])) by {
        lemma_vars_eval(args, pt, sig[d], ns.0, ns.2);
    }
    assert(sig_total(args, pt, sig));
    lemma_vars_eval(args, pt, a.index, ns.0, ns.2);
    assert(q.len() == ns.1);
    lemma_vars_eval(args, q, ws.index, ns.1, ns.2);
    let v = lv(args, pt, a.index);
    assert(v == lv(args, q, ws.index));
    if ch.1.len() == 0 {
        lemma_word_at(m, args, q, pt, ws, a);
    } else {
        assert(step_ok(ch.0, ch.1[0], a.buffer, a.kind, ch.2));
        lemma_first_coordinate_at(args, v);
        lemma_word_at(m, args, pt, seq![v], a, block_word(a.buffer, a.kind));
        lemma_word_at(m, args, q, seq![v], ws, block_word(ws.buffer, a.kind));
        lemma_chain(m, args, ch.0, ch.1, (a.buffer, ws.buffer), a.kind, (ch.2, v));
    }
}

/// The augmented point, the image of the real point, and the image of the augmented point: they
/// agree on the real coordinates, and the image's atom coordinates are the slice's.
pub proof fn lemma_image(m: Mem, args: Args, pt: Point, w: WordReindex)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
    ensures
        augmented_point(m, args, pt, w.atoms).len() == w.slice_view.rank + w.atoms.len(),
        forall|k: int|
            0 <= k < w.slice_view.rank ==> augmented_point(m, args, pt, w.atoms)[k] == pt[k],
        forall|i: int|
            0 <= i < w.atoms.len() ==> augmented_point(m, args, pt, w.atoms)[w.slice_view.rank + i]
                == word_coordinate(m, args, pt, w.atoms[i]),
        sub_at(args, pt, w.sig).len() == w.source_view.rank,
        sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution()).len()
            == w.source_view.rank + w.atoms.len(),
        forall|k: int|
            0 <= k < w.source_view.rank ==> sub_at(
                args,
                augmented_point(m, args, pt, w.atoms),
                w.primed_substitution(),
            )[k] == sub_at(args, pt, w.sig)[k],
        forall|i: int|
            0 <= i < w.atoms.len() ==> sub_at(
                args,
                augmented_point(m, args, pt, w.atoms),
                w.primed_substitution(),
            )[w.source_view.rank + i] == word_coordinate(m, args, pt, w.atoms[i]),
{
    reveal(words_wf);
    reveal(sub_at);
    let (ra, rb, k_) = (w.slice_view.rank, w.source_view.rank, w.atoms.len());
    let pa = augmented_point(m, args, pt, w.atoms);
    let ps = w.primed_substitution();
    assert forall|k: int| 0 <= k < rb implies sub_at(args, pa, ps)[k] == sub_at(
        args,
        pt,
        w.sig,
    )[k] by {
        assert(ps[k] == w.sig[k]);
        lemma_vars_eval(args, pt, w.sig[k], ra, w.param_count);
        lemma_vars_eval(args, pa, w.sig[k], ra, w.param_count);
        reveal(vars_in);
        lemma_term_sum_agree(args, pt, pa, w.sig[k].terms, w.sig[k].terms.len(), ra);
    }
    assert forall|i: int| 0 <= i < k_ implies sub_at(args, pa, ps)[rb + i] == word_coordinate(
        m,
        args,
        pt,
        w.atoms[i],
    ) by {
        let l = atom_sig(k_, ra)[i];
        assert(ps[rb + i] == l);
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        assert(l.terms[0] == (1int, Var::Dim(DimId(ra + i as nat))));
        assert(var_val(args, pa, Var::Dim(DimId(ra + i as nat))) == Some(pa[ra + i]));
        assert(l.terms.len() == 1 && l.stride_terms.len() == 0 && l.constant == 0);
        assert(sum_terms(args, pa, l.terms, 0) == Some(0int));
        assert(sum_terms(args, pa, l.terms, 1) == Some(0 + 1 * pa[ra + i]));
        assert(sum_strides(args, pa, l.stride_terms, 0) == Some(0int));
        assert(eval_linear(args, pa, l) == Some(pa[ra + i]));
    }
}

/// A term over coordinates below `nd` and known parameters has every variable defined at a point of
/// rank `nd` or more.
pub proof fn lemma_vars_terms(args: Args, p: Point, l: Linear, nd: nat, np: nat)
    requires
        params_known(args, np),
        vars_in(l, nd, np),
        nd <= p.len(),
    ensures
        terms_def(args, p, l.terms),
{
    reveal(terms_def);
    reveal(vars_in);
    reveal(params_known);
    assert forall|i: int| 0 <= i < l.terms.len() implies (#[trigger] var_val(
        args,
        p,
        l.terms[i].1,
    )) is Some by {
        match l.terms[i].1 {
            Var::Param(q) => {
                assert(args.ints.contains_key(ParamId(q.0)));
            },
            _ => {},
        }
    }
}

/// A word-free term evaluates as its linear part, in any memory.
pub proof fn lemma_free_affine(m: Mem, args: Args, pt: Point, a: Affine)
    requires
        a.words.len() == 0,
    ensures
        eval_affine(m, args, pt, a) == eval_linear(args, pt, a.linear),
{
    reveal_with_fuel(sum_words, 1);
}

/// A term over coordinates below `nd` evaluates the same at two points that agree below `nd`.
pub proof fn lemma_linear_value_agrees(
    args: Args,
    p1: Point,
    p2: Point,
    l: Linear,
    nd: nat,
    np: nat,
)
    requires
        params_known(args, np),
        vars_in(l, nd, np),
        nd <= p1.len(),
        nd <= p2.len(),
        forall|k: int| 0 <= k < nd ==> p1[k] == p2[k],
    ensures
        eval_linear(args, p1, l) == eval_linear(args, p2, l),
        eval_linear(args, p1, l) == Some(lv(args, p1, l)),
{
    lemma_vars_eval(args, p1, l, nd, np);
    lemma_vars_eval(args, p2, l, nd, np);
    reveal(vars_in);
    lemma_term_sum_agree(args, p1, p2, l.terms, l.terms.len(), nd);
}

/// The augmented point of a slice point is in the primed box.
pub proof fn lemma_augmented_point_in_primed_box(m: Mem, args: Args, pt: Point, w: WordReindex)
    requires
        words_wf(w),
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
    reveal(words_wf);
    let pa = augmented_point(m, args, pt, w.atoms);
    let ra = w.slice_view.rank;
    let bs = w.primed_slice().bounds;
    lemma_image(m, args, pt, w);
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

/// One affine term with its word map: it evaluates, where its words have values, as its primed
/// linear term at the augmented point (slice side: its words are the atoms).
pub proof fn lemma_slice_term(
    m: Mem,
    args: Args,
    pt: Point,
    w: WordReindex,
    t: Affine,
    ix: Seq<nat>,
)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        vars_in(t.linear, w.slice_view.rank, w.param_count),
        maps_ok(t, w.atoms, ix, w.sig, true),
        sum_words(m, args, pt, t.words, t.words.len()) is Some,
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
    reveal(atoms_at);
    let pa = augmented_point(m, args, pt, w.atoms);
    lemma_image(m, args, pt, w);
    lemma_vars_eval(args, pt, t.linear, w.slice_view.rank, w.param_count);
    lemma_vars_terms(args, pt, t.linear, w.slice_view.rank, w.param_count);
    reveal(vars_in);
    assert(atoms_at(m, args, pt, pa, t.words, w.slice_view.rank, ix)) by {
        assert forall|k: int|
            #![trigger t.words[k]]
            0 <= k < t.words.len() implies w.slice_view.rank + ix[k] < pa.len() && pa[(
        w.slice_view.rank + ix[k]) as int] == word_coordinate(m, args, pt, t.words[k].1) by {
            assert(ix[k] < w.atoms.len() && w.atoms[ix[k] as int] == t.words[k].1);
        }
    }
    lemma_linear_over_atoms_eval(m, args, pt, pa, t, w.slice_view.rank, ix);
}

/// The same for a source term at the image: its words read what their atoms read at the slice
/// point.
pub proof fn lemma_source_term(
    m: Mem,
    args: Args,
    pt: Point,
    w: WordReindex,
    t: Affine,
    xv: (Seq<nat>, Seq<Via>),
)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        vars_in(t.linear, w.source_view.rank, w.param_count),
        links_ok(t, w.atoms, xv.0, xv.1, w.sig, (w.facts, w.lim)),
        links_live(m, args, pt, w),
        forall|k: int|
            0 <= k < t.words.len() ==> vars_in(
                (#[trigger] t.words[k]).1.index,
                w.source_view.rank,
                w.param_count,
            ),
        sum_words(m, args, sub_at(args, pt, w.sig), t.words, t.words.len()) is Some,
    ensures
        eval_affine(m, args, sub_at(args, pt, w.sig), t) == eval_linear(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution()),
            linear_over_atoms(t, w.source_view.rank, xv.0),
        ),
{
    let ix = xv.0;
    reveal(links_ok);
    reveal(atoms_at);
    reveal(atoms_within);
    reveal(words_wf);
    let q = sub_at(args, pt, w.sig);
    let qa = sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution());
    lemma_image(m, args, pt, w);
    reveal(vars_in);
    lemma_vars_eval(args, q, t.linear, w.source_view.rank, w.param_count);
    lemma_vars_terms(args, q, t.linear, w.source_view.rank, w.param_count);
    assert(atoms_at(m, args, q, qa, t.words, w.source_view.rank, ix)) by {
        assert forall|k: int|
            #![trigger t.words[k]]
            0 <= k < t.words.len() implies w.source_view.rank + ix[k] < qa.len() && qa[(
        w.source_view.rank + ix[k]) as int] == word_coordinate(m, args, q, t.words[k].1) by {
            let j = ix[k] as int;
            assert(j < w.atoms.len());
            let ch = (w.facts, xv.1[k].steps, w.lim[j]);
            assert(word_link(t.words[k].1, w.atoms[j], w.sig, ch));
            lemma_word_link(
                m,
                args,
                pt,
                w.sig,
                (t.words[k].1, w.atoms[j]),
                ch,
                (w.slice_view.rank, w.source_view.rank, w.param_count),
            );
        }
    }
    lemma_linear_over_atoms_eval(m, args, q, qa, t, w.source_view.rank, ix);
}

/// **Two paired terms**: the slice's term at the point has a value exactly when the source's has
/// one at the image, and then each is its linearization, the slice's at the augmented point and the
/// source's at that point's image.
pub proof fn lemma_pair_term(
    m: Mem,
    args: Args,
    pt: Point,
    w: WordReindex,
    t: (Affine, Affine),
    xv: (Seq<nat>, Seq<Via>),
)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        links_live(m, args, pt, w),
        pair_ok(
            t,
            xv,
            ((w.atoms, w.sig), (w.facts, w.lim)),
            (w.slice_view.rank, w.source_view.rank, w.param_count),
        ),
    ensures
        ({
            let pa = augmented_point(m, args, pt, w.atoms);
            let b = eval_affine(m, args, sub_at(args, pt, w.sig), t.1);
            match eval_affine(m, args, pt, t.0) {
                Some(v) => {
                    &&& eval_linear(args, pa, linear_over_atoms(t.0, w.slice_view.rank, xv.0))
                        == Some(v)
                    &&& b is Some
                    &&& b == eval_linear(
                        args,
                        sub_at(args, pa, w.primed_substitution()),
                        linear_over_atoms(t.1, w.source_view.rank, xv.0),
                    )
                },
                None => b is None,
            }
        }),
{
    reveal(pair_ok);
    let q = sub_at(args, pt, w.sig);
    let (a, b) = t;
    let ix = xv.0;
    let (na, nb) = (a.words.len(), b.words.len());
    // Each word of the slice's term has the value of the source's word at the same place.
    assert forall|i: int| 0 <= i < na implies word_value(m, args, pt, (#[trigger] a.words[i]).1)
        == word_value(m, args, q, b.words[i].1) by {
        reveal(maps_ok);
        reveal(links_ok);
        reveal(atoms_within);
        reveal(words_wf);
        let j = ix[i] as int;
        assert(w.atoms[j] == a.words[i].1);
        let ch = (w.facts, xv.1[i].steps, w.lim[j]);
        assert(word_link(b.words[i].1, w.atoms[j], w.sig, ch));
        lemma_word_link(
            m,
            args,
            pt,
            w.sig,
            (b.words[i].1, w.atoms[j]),
            ch,
            (w.slice_view.rank, w.source_view.rank, w.param_count),
        );
    }
    assert(na == nb) by {
        reveal(maps_ok);
        reveal(links_ok);
    }
    lemma_sum_words_some(m, args, pt, a.words, na);
    lemma_sum_words_some(m, args, q, b.words, nb);
    if sum_words(m, args, pt, a.words, na) is Some {
        assert forall|i: int| 0 <= i < nb implies (#[trigger] word_value(
            m,
            args,
            q,
            b.words[i].1,
        )) is Some by {
            assert(word_value(m, args, pt, a.words[i].1) == word_value(m, args, q, b.words[i].1));
        }
        lemma_slice_term(m, args, pt, w, a, ix);
        lemma_source_term(m, args, pt, w, b, xv);
        lemma_image(m, args, pt, w);
        lemma_vars_eval(args, q, b.linear, w.source_view.rank, w.param_count);
    } else {
        let i = choose|i: int|
            0 <= i < na && (#[trigger] word_value(m, args, pt, a.words[i].1)) is None;
        assert(word_value(m, args, pt, a.words[i].1) == word_value(m, args, q, b.words[i].1));
        assert(sum_words(m, args, q, b.words, nb) is None);
    }
}

/// Cell `k` of the slice at the point and cell `k` of the source at its image read the same bytes,
/// where their primed addresses agree.
pub proof fn lemma_cell_same(m: Mem, args: Args, pt: Point, w: WordReindex, k: int)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        0 <= k < w.slice_view.cells.len(),
        links_live(m, args, pt, w),
        w.slice_view.cells[k].dtype == w.source_view.cells[k].dtype,
        free_addr(args, augmented_point(m, args, pt, w.atoms), w.primed_slice().cells[k])
            == free_addr(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution()),
            w.primed_source().cells[k],
        ),
    ensures
        cell_value(m, args, pt, w.slice_view.cells[k]) == cell_value(
            m,
            args,
            sub_at(args, pt, w.sig),
            w.source_view.cells[k],
        ),
{
    let (ca, cb) = (w.slice_view.cells[k], w.source_view.cells[k]);
    let xv = (w.slice_cell_atoms[k].atom_index, w.source_cell_aliases[k].aliases);
    assert(pair_ok(
        (ca.offset, cb.offset),
        xv,
        ((w.atoms, w.sig), (w.facts, w.lim)),
        (w.slice_view.rank, w.source_view.rank, w.param_count),
    ) && w.slice_cell_atoms[k] == w.source_cell_atoms[k] && w.slice_view.cells.len()
        == w.source_view.cells.len()) by {
        reveal(words_wf);
        reveal(pair_ok);
    }
    lemma_pair_term(m, args, pt, w, (ca.offset, cb.offset), xv);
    reveal(free_addr);
    let q = sub_at(args, pt, w.sig);
    assert(w.primed_slice().cells[k] == primed_cells(w.slice_view, w.slice_cell_atoms)[k]);
    assert(w.primed_source().cells[k] == primed_cells(w.source_view, w.source_cell_atoms)[k]);
    assert(cell_addr(m, args, pt, ca) == cell_addr(m, args, q, cb));
}

// ---------------------------------------------------------------- The bridge
/// Where the carried facts hold, every guard of the slice evaluates at every point of its box.
#[verifier::opaque]
pub open spec fn guards_live(
    args: Args,
    va: View,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
) -> bool {
    forall|m: Mem, pt: Point|
        #![trigger facts_live(F, c, m, args), in_box(args, pt, va.rank, va.bounds)]
        facts_live(F, c, m, args) && in_box(args, pt, va.rank, va.bounds) ==> guards_defined(
            m,
            args,
            pt,
            va.guards,
        )
}

/// One slice point holds, from the source's `Stores` at its image, through the primed reindex.
pub proof fn lemma_words_point(
    ctx: (CodecEnv, Mem, Names, Env),
    args: Args,
    w: WordReindex,
    pt: Point,
)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        reindex_ok(
            args,
            MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
            MemAssert::Stores { view: w.primed_source(), target: w.primed_source_target() },
            w.primed_substitution(),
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
        links_live(ctx.1, args, pt, w),
    ensures
        stores_at(ctx.0, ctx.1, args, ctx.2, w.slice_view, w.slice_target, ctx.3, pt),
{
    let cx = ctx.0;
    let m = ctx.1;
    let names = ctx.2;
    let env = ctx.3;
    reveal(reindex_ok);
    reveal(point_moves);
    let va = w.slice_view;
    let vb = w.source_view;
    let pa = augmented_point(m, args, pt, w.atoms);
    let q = sub_at(args, pt, w.sig);
    let qa = sub_at(args, pa, w.primed_substitution());
    lemma_image(m, args, pt, w);
    lemma_augmented_point_in_primed_box(m, args, pt, w);
    assert(point_moves(
        args,
        pa,
        w.primed_slice(),
        w.primed_slice_target(),
        w.primed_source(),
        w.primed_source_target(),
        w.primed_substitution(),
    ));
    lemma_slice_guards(m, args, pt, w);
    assert(in_box(args, qa, w.primed_source().rank, w.primed_source().bounds));
    assert(linear_parts_hold(args, qa, w.primed_source().guards));
    lemma_image_in_box(m, args, pt, w);
    lemma_holds_at_point((cx, m, names, env), args, vb, w.source_target, q);
    lemma_source_guards(m, args, pt, w);
    // The cells, the lane and the target agree.
    assert forall|k: int| 0 <= k < va.cells.len() implies (#[trigger] va.cells[k]).dtype
        == vb.cells[k].dtype by {
        assert(w.primed_slice().cells[k].dtype == va.cells[k].dtype);
        assert(w.primed_source().cells[k].dtype == vb.cells[k].dtype);
    }
    lemma_scalar_moves(cx, m, args, pt, w);
    assert(w.primed_slice_target().node == w.slice_target.node && w.primed_source_target().node
        == w.source_target.node);
    lemma_target_same(m, args, pt, w);
}

/// Where the slice's guards hold at the point, the primed guards hold at the augmented point.
pub proof fn lemma_slice_guards(m: Mem, args: Args, pt: Point, w: WordReindex)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        guards_defined(m, args, pt, w.slice_view.guards),
        guards_hold(m, args, pt, w.slice_view.guards),
    ensures
        linear_parts_hold(args, augmented_point(m, args, pt, w.atoms), w.primed_slice().guards),
{
    reveal(words_wf);
    reveal(linear_parts_hold);
    let va = w.slice_view;
    let pa = augmented_point(m, args, pt, w.atoms);
    assert forall|i: int|
        0 <= i < w.primed_slice().guards.len() implies match #[trigger] eval_linear(
        args,
        pa,
        w.primed_slice().guards[i].linear,
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(eval_affine(m, args, pt, va.guards[i]) is Some);
        assert(sum_words(m, args, pt, va.guards[i].words, va.guards[i].words.len()) is Some);
        lemma_slice_term(m, args, pt, w, va.guards[i], w.slice_guard_atoms[i].atom_index);
        assert(match eval_affine(m, args, pt, va.guards[i]) {
            Some(g) => g >= 0,
            None => false,
        });
    }
}

/// Where the primed source guards hold at the image of the augmented point, and the source's guards
/// evaluate at the image, they hold there.
pub proof fn lemma_source_guards(m: Mem, args: Args, pt: Point, w: WordReindex)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        links_live(m, args, pt, w),
        linear_parts_hold(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution()),
            w.primed_source().guards,
        ),
        guards_defined(m, args, sub_at(args, pt, w.sig), w.source_view.guards),
    ensures
        guards_hold(m, args, sub_at(args, pt, w.sig), w.source_view.guards),
{
    reveal(words_wf);
    reveal(linear_parts_hold);
    let vb = w.source_view;
    let q = sub_at(args, pt, w.sig);
    let qa = sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution());
    assert forall|i: int| 0 <= i < vb.guards.len() implies match #[trigger] eval_affine(
        m,
        args,
        q,
        vb.guards[i],
    ) {
        Some(g) => g >= 0,
        None => false,
    } by {
        assert(eval_affine(m, args, q, vb.guards[i]) is Some);
        assert(sum_words(m, args, q, vb.guards[i].words, vb.guards[i].words.len()) is Some);
        lemma_source_term(
            m,
            args,
            pt,
            w,
            vb.guards[i],
            (w.source_guard_atoms[i].atom_index, w.source_guard_aliases[i].aliases),
        );
        assert(match eval_linear(args, qa, w.primed_source().guards[i].linear) {
            Some(g) => g >= 0,
            None => false,
        });
    }
}

/// Where the image of the augmented point is in the primed source box, the image of the point is in
/// the source box.
pub proof fn lemma_image_in_box(m: Mem, args: Args, pt: Point, w: WordReindex)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        in_box(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution()),
            w.primed_source().rank,
            w.primed_source().bounds,
        ),
    ensures
        in_box(args, sub_at(args, pt, w.sig), w.source_view.rank, w.source_view.bounds),
{
    reveal(words_wf);
    let vb = w.source_view;
    let q = sub_at(args, pt, w.sig);
    let qa = sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution());
    lemma_image(m, args, pt, w);
    assert forall|k: int|
        #![trigger eval_linear(args, q, vb.bounds[k])]
        0 <= k < vb.rank implies match eval_linear(args, q, vb.bounds[k]) {
        Some(b) => 0 <= q[k] < b,
        None => false,
    } by {
        assert(w.primed_source().bounds[k] == vb.bounds[k]);
        lemma_linear_value_agrees(args, q, qa, vb.bounds[k], vb.rank, w.param_count);
        assert(eval_linear(args, qa, w.primed_source().bounds[k]) is Some);
    }
}

/// The slice's scalar at the point is the source's at its image, where the primed cells and lanes
/// agree.
pub proof fn lemma_scalar_moves(cx: CodecEnv, m: Mem, args: Args, pt: Point, w: WordReindex)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        w.slice_view.cells.len() == w.source_view.cells.len(),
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
                sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution()),
                w.primed_source().cells[k],
            ),
        eval_linear(args, augmented_point(m, args, pt, w.atoms), w.slice_view.lane) == eval_linear(
            args,
            sub_at(args, augmented_point(m, args, pt, w.atoms), w.primed_substitution()),
            w.source_view.lane,
        ),
        w.slice_view.codec == w.source_view.codec,
        links_live(m, args, pt, w),
    ensures
        view_scalar(cx, m, args, w.slice_view, pt) == view_scalar(
            cx,
            m,
            args,
            w.source_view,
            sub_at(args, pt, w.sig),
        ),
{
    reveal(words_wf);
    let va = w.slice_view;
    let vb = w.source_view;
    let pa = augmented_point(m, args, pt, w.atoms);
    let q = sub_at(args, pt, w.sig);
    let qa = sub_at(args, pa, w.primed_substitution());
    lemma_image(m, args, pt, w);
    assert forall|k: int| 0 <= k < va.cells.len() implies #[trigger] cell_value(
        m,
        args,
        pt,
        va.cells[k],
    ) == cell_value(m, args, q, vb.cells[k]) by {
        assert(w.primed_slice().cells[k] == w.primed_slice().cells[k]);
        lemma_cell_same(m, args, pt, w, k);
    }
    lemma_linear_value_agrees(args, pt, pa, va.lane, va.rank, w.param_count);
    lemma_linear_value_agrees(args, q, qa, vb.lane, vb.rank, w.param_count);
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
    assert(va.codec == vb.codec);
}

/// The slice's name at the point is the source's at the image, where the primed names' terms agree.
pub proof fn lemma_target_same(m: Mem, args: Args, pt: Point, w: WordReindex)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        pt.len() == w.slice_view.rank,
        links_live(m, args, pt, w),
        w.slice_target.node == w.source_target.node,
        ({
            let pa = augmented_point(m, args, pt, w.atoms);
            let qa = sub_at(args, pa, w.primed_substitution());
            &&& eval_linear(args, pa, w.primed_slice_target().group.linear) == eval_linear(
                args,
                qa,
                w.primed_source_target().group.linear,
            )
            &&& eval_linear(args, pa, w.primed_slice_target().index.linear) == eval_linear(
                args,
                qa,
                w.primed_source_target().index.linear,
            )
            &&& eval_linear(args, pa, w.primed_slice_target().element.linear) == eval_linear(
                args,
                qa,
                w.primed_source_target().element.linear,
            )
        }),
    ensures
        forall|names: Names| #[trigger]
            target_id(m, args, names, w.slice_target, pt) == target_id(
                m,
                args,
                names,
                w.source_target,
                sub_at(args, pt, w.sig),
            ),
{
    assert(w.name_pair((w.slice_target.group, w.source_target.group), 0) && w.name_pair(
        (w.slice_target.index, w.source_target.index),
        1,
    ) && w.name_pair((w.slice_target.element, w.source_target.element), 2)) by {
        reveal(words_wf);
    }
    lemma_pair_term(
        m,
        args,
        pt,
        w,
        (w.slice_target.group, w.source_target.group),
        (w.name_atoms[0].atom_index, w.name_aliases[0].aliases),
    );
    lemma_pair_term(
        m,
        args,
        pt,
        w,
        (w.slice_target.index, w.source_target.index),
        (w.name_atoms[1].atom_index, w.name_aliases[1].aliases),
    );
    lemma_pair_term(
        m,
        args,
        pt,
        w,
        (w.slice_target.element, w.source_target.element),
        (w.name_atoms[2].atom_index, w.name_aliases[2].aliases),
    );
}

/// A `Stores` that holds holds at each point of its box where its guards hold.
pub proof fn lemma_holds_at_point(
    ctx: (CodecEnv, Mem, Names, Env),
    args: Args,
    v: View,
    t: TargetName,
    pt: Point,
)
    requires
        holds(ctx.0, ctx.1, args, ctx.2, MemAssert::Stores { view: v, target: t }, ctx.3),
        in_box(args, pt, v.rank, v.bounds),
    ensures
        guards_defined(ctx.1, args, pt, v.guards),
        guards_hold(ctx.1, args, pt, v.guards) ==> stores_at(
            ctx.0,
            ctx.1,
            args,
            ctx.2,
            v,
            t,
            ctx.3,
            pt,
        ),
{
    let a = MemAssert::Stores { view: v, target: t };
    match a {
        MemAssert::Stores { view, target } => {
            assert(view == v && target == t);
            assert(in_box(args, pt, view.rank, view.bounds));
        },
        _ => {},
    }
}

/// **The primed reindex gives the slice from the source** (`trans_ok`), where the carried facts
/// make the slice's guards evaluate over its box.
pub proof fn lemma_words_trans(
    args: Args,
    w: WordReindex,
    F: Seq<(MemAssert, IntFactSource)>,
    c: int,
)
    requires
        words_wf(w),
        params_known(args, w.param_count),
        reindex_ok(
            args,
            MemAssert::Stores { view: w.primed_slice(), target: w.primed_slice_target() },
            MemAssert::Stores { view: w.primed_source(), target: w.primed_source_target() },
            w.primed_substitution(),
        ),
        guards_live(args, w.slice_view, F, c),
        atoms_bounded(args, w),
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
                    assert(atoms_within(args, pt, w)) by {
                        reveal(atoms_bounded);
                    }
                    lemma_words_point((cx, m, names, env), args, w, pt);
                }
            }
        }
    }
}

} // verus!
