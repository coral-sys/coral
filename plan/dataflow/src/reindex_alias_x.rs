//! The word alias, computed: a source word that reads another block than its slice atom, joined by
//! carried facts that say the blocks are equal word by word (`reindex_words::chain_ok`). The plan's
//! `EqualBlockWordData` names, per atom index, a bound over the slice's box (checked by the box
//! half of the reindex check) and the fact pairs of each step (checked against `eq_form`).
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::len_zero,
    reason = "Verus specifies Vec::len, which the proofs read"
)]
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use crate::reach_lin::*;
use crate::reach_reindex::*;
use crate::reindex_words::*;
use crate::reindex_words_x::*;
use coral_plan_ir::terms::*;
use crate::values_pieces::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_spec::model::value::WordKindData;

verus! {

// ---------------------------------------------------------------- Checked aliases
/// One checked alias entry: its atom, the block its chain ends in, the atom's bound and the chain.
pub struct AliasOk {
    /// The atom.
    pub atom: usize,
    /// The last block.
    pub end: u64,
    /// The atom's index bound.
    pub lim: u64,
    /// The chain.
    pub via: Ghost<Via>,
}

/// One source term's words' aliases: the entry each word goes through (`None`: the atom's own
/// block).
pub struct ViaMap {
    /// Word `k`'s entry.
    pub entries: Vec<Option<usize>>,
}

/// The alias an entry gives (none for `None`).
// verus-lint: allow(no-new-open-spec): an entry's chain; the source lemmas read it
pub open spec fn via_of(oks: Seq<AliasOk>, o: Option<usize>) -> Via {
    match o {
        Some(e) => if e < oks.len() {
            oks[e as int].via@
        } else {
            Via { steps: Seq::empty() }
        },
        None => Via { steps: Seq::empty() },
    }
}

/// The aliases of one term's words.
// verus-lint: allow(no-new-open-spec): a row's chains; one line
pub open spec fn aliases_of_term(os: Seq<Option<usize>>, oks: Seq<AliasOk>) -> ViaRow {
    ViaRow { aliases: os.map_values(|o: Option<usize>| via_of(oks, o)) }
}

/// The aliases of a list of terms.
// verus-lint: allow(no-new-open-spec): the rows' chains; one line
pub open spec fn vias_of(rows: Seq<ViaMap>, oks: Seq<AliasOk>) -> Seq<ViaRow> {
    rows.map_values(|r: ViaMap| aliases_of_term(r.entries@, oks))
}

/// The bounds as integers.
// verus-lint: allow(no-new-open-spec): the bounds as integers; one line
pub open spec fn lims_of(lims: Seq<u64>) -> Seq<int> {
    lims.map_values(|x: u64| x as int)
}

/// Every entry's chain joins its atom's block to its end, under its atom's bound.
#[verifier::opaque]
pub open spec fn alias_entries_hold(
    oks: Seq<AliasOk>,
    at: Seq<WordData>,
    fs: Seq<MemAssert>,
    lims: Seq<u64>,
) -> bool {
    forall|e: int|
        #![trigger oks[e]]
        0 <= e < oks.len() ==> {
            let o = oks[e];
            &&& o.atom < at.len() && o.atom < lims.len() && lims[o.atom as int] == o.lim && 0
                < o.lim
            &&& chain_ok(
                fs,
                o.via@.steps,
                at[o.atom as int].den().buffer,
                BufferId(o.end as nat),
                at[o.atom as int].den().kind,
                o.lim as int,
            )
        }
}

/// Every atom with a bound has its index within it at every point of the slice's box, for every
/// argument that fits.
#[verifier::opaque]
pub open spec fn lims_hold(va: View, at: Seq<WordData>, lims: Seq<u64>, f: ArgFrame) -> bool {
    forall|args: Args, pt: Point, j: int|
        #![trigger args_frame(args, f), in_box(args, pt, va.rank, va.bounds), lims[j]]
        args_frame(args, f) && in_box(args, pt, va.rank, va.bounds) && 0 <= j < at.len() && j
            < lims.len() && 0 < lims[j] ==> 0 <= lv(args, pt, at[j].den().index) < lims[j]
}

// ---------------------------------------------------------------- Equal-block facts
/// The fact's form, if it is `eq_form(x, y, i32, n)`: one half of `copy::host::words_equal` (32-bit
/// words only).
pub(crate) fn find_equal_words_form(a: &AssertData) -> (r: Option<(u64, u64, WordKindData, i64)>)
    ensures
        r matches Some(t) ==> t.2.den() == WordKind::I32 && a.den() == eq_form(
            BufferId(t.0 as nat),
            BufferId(t.1 as nat),
            t.2.den(),
            t.3 as int,
        ),
{
    proof {
        reveal(AssertData::den);
    }
    if let AssertData::AllHold { rank, bounds, guards, conclusion } = a {
        if *rank != 1 || bounds.len() != 1 || guards.len() != 0 || bounds[0].terms.len() != 0
            || bounds[0].stride_terms.len() != 0 {
            return None;
        }
        let c = conclusion;
        if c.linear.constant != 0 || c.linear.terms.len() != 0 || c.linear.stride_terms.len() != 0
            || c.words.len() != 2 || c.words[0].0 != 1 || c.words[1].0 != -1 {
            return None;
        }
        let (wx, wy) = (&c.words[0].1, &c.words[1].1);
        let i32_words = matches!(wx.kind, WordKindData::I32)
            && matches!(wy.kind, WordKindData::I32);
        if !i32_words || !check_first_coordinate_term(&wx.index) || !check_first_coordinate_term(
            &wy.index,
        ) {
            return None;
        }
        let n = bounds[0].constant;
        proof {
            let want = eq_form(
                BufferId(wx.buffer.0 as nat),
                BufferId(wy.buffer.0 as nat),
                wx.kind.den(),
                n as int,
            );
            assert(linears_den(bounds@) =~= seq![
                Linear { constant: n as int, terms: Seq::empty(), stride_terms: Seq::empty() },
            ]) by {
                assert(bounds@[0].den().terms =~= Seq::<(int, Var)>::empty());
                assert(bounds@[0].den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
            }
            assert(affines_den(guards@) =~= Seq::<Affine>::empty());
            assert(c.den().linear.terms =~= Seq::<(int, Var)>::empty());
            assert(c.den().linear.stride_terms =~= Seq::<(DimId, ParamId)>::empty());
            assert(c.den().words =~= seq![
                (1int, block_word(BufferId(wx.buffer.0 as nat), wx.kind.den())),
                (-1int, block_word(BufferId(wy.buffer.0 as nat), wx.kind.den())),
            ]);
            assert(a.den() == want);
        }
        Some((wx.buffer.0, wy.buffer.0, wx.kind, n))
    } else {
        None
    }
}

/// The term is `d0` (one term, coefficient 1, on dimension 0).
fn check_first_coordinate_term(l: &LinearData) -> (r: bool)
    ensures
        r ==> l.den() == first_coordinate(),
{
    let ok = l.constant == 0 && l.stride_terms.len() == 0 && l.terms.len() == 1 && l.terms[0].0 == 1
        && match &l.terms[0].1 {
        VarData::Dim(d) => *d == 0,
        _ => false,
    };
    proof {
        if ok {
            assert(l.den().terms =~= seq![(1int, Var::Dim(DimId(0)))]);
            assert(l.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
        }
    }
    ok
}

/// A chain that reaches `y`, then one step from `y`, reaches the step's block.
proof fn lemma_chain_push(
    fs: Seq<MemAssert>,
    steps: Seq<EqStep>,
    xy: (BufferId, BufferId),
    st: EqStep,
    kind: WordKind,
    l: int,
)
    requires
        chain_ok(fs, steps, xy.0, xy.1, kind, l),
        step_ok(fs, st, xy.1, kind, l),
    ensures
        chain_ok(fs, steps.push(st), xy.0, st.reached_buffer, kind, l),
    decreases steps.len(),
{
    if steps.len() == 0 {
        assert(xy.0 == xy.1);
        assert(steps.push(st)[0] == st);
        assert(steps.push(st).drop_first() =~= Seq::<EqStep>::empty());
        assert(chain_ok(
            fs,
            steps.push(st).drop_first(),
            st.reached_buffer,
            st.reached_buffer,
            kind,
            l,
        ));
    } else {
        lemma_chain_push(fs, steps.drop_first(), (steps[0].reached_buffer, xy.1), st, kind, l);
        assert(steps.push(st)[0] == steps[0]);
        assert(steps.push(st).drop_first() =~= steps.drop_first().push(st));
    }
}

// ---------------------------------------------------------------- One entry
/// A view of a box only: no guards, cells or lane terms.
pub fn box_view(dims: u64, bounds: &Vec<LinearData>) -> (r: ViewData)
    ensures
        r.den().rank == dims as nat,
        r.den().bounds == linears_den(bounds@),
        r.den().guards.len() == 0,
        r.den().cells.len() == 0,
{
    let r = ViewData {
        rank: dims,
        bounds: copy_linears(bounds),
        guards: Vec::new(),
        cells: Vec::new(),
        write_units: Vec::new(),
        codec: 0,
        lane: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
    };
    proof {
        reveal(ViewData::den);
    }
    r
}

/// The zero term.
fn zero_term() -> (r: AffineData) {
    AffineData {
        linear: LinearData { constant: 0, terms: Vec::new(), stride_terms: Vec::new() },
        words: Vec::new(),
    }
}

/// A target with zero terms, for the box half of the reindex check.
pub fn box_target() -> (r: TargetData) {
    TargetData {
        node: NodeIdData { base: NodeIx(0), sub: 0 },
        group: zero_term(),
        index: zero_term(),
        element: zero_term(),
        pin: None,
    }
}

/// A copy of the hints.
pub fn copy_hints(hs: &Vec<MultipliersData>) -> (r: Vec<MultipliersData>) {
    let mut r: Vec<MultipliersData> = Vec::new();
    let mut i: usize = 0;
    while i < hs.len()
        decreases hs@.len() - i,
    {
        let mut pairs: Vec<(i64, u64)> = Vec::new();
        let mut j: usize = 0;
        while j < hs[i].pairs.len()
            invariant
                i < hs@.len(),
            decreases hs@[i as int].pairs@.len() - j,
        {
            pairs.push(hs[i].pairs[j]);
            j += 1;
        }
        r.push(MultipliersData { pairs });
        i += 1;
    }
    r
}

/// The index `e.index` lies in `[0, e.bound)` at every point of the slice's box: the box half of
/// the reindex check on the slice's box and the one-dimensional box `[bound]`.
fn check_alias_index_in_bound(va: &ViewData, e: &EqualBlockWordData, f: &FrameData) -> (r: bool)
    ensures
        r ==> 0 < e.bound <= 0x7fff_ffff_ffff_ffff,
        r ==> forall|args: Args, pt: Point|
            #![trigger args_frame(args, f.den()), in_box(args, pt, va.den().rank, va.den().bounds)]
            args_frame(args, f.den()) && in_box(args, pt, va.den().rank, va.den().bounds) ==> 0
                <= lv(args, pt, e.index.den()) < e.bound,
{
    let np = f.params.len() as u64;
    if e.bound == 0 || e.bound > 0x7fff_ffff_ffff_ffff || !check_vars_in(&e.index, va.rank, np) {
        return false;
    }
    let v0 = box_view(va.rank, &va.bounds);
    let bv =
        vec![LinearData { constant: e.bound as i64, terms: Vec::new(), stride_terms: Vec::new() }];
    let vf = box_view(1, &bv);
    let t = box_target();
    let rx = ReindexData { sig: vec![copy_linear(&e.index)], hints: copy_hints(&e.hints) };
    if check_reindex(&v0, &t, &vf, &t, &rx, f).is_err() {
        return false;
    }
    proof {
        reveal(ViewData::den);
        reveal(stores_den);
        reveal(sig_den);
        lemma_frame_known(*f);
        let bl = bv@[0];
        assert(sig_den(rx.sig@) =~= seq![e.index.den()]);
        assert(bl.den().terms =~= Seq::<(int, Var)>::empty());
        assert(bl.den().stride_terms =~= Seq::<(DimId, ParamId)>::empty());
        assert(vf.den().bounds =~= seq![
            Linear { constant: e.bound as int, terms: Seq::empty(), stride_terms: Seq::empty() },
        ]);
        lemma_box_half(
            f.den(),
            va.den(),
            (v0.den(), vf.den()),
            t.den(),
            e.index.den(),
            (e.bound as int, np as nat),
        );
    }
    true
}

/// One point of a guard-free box moves into the target box under the box half of the reindex check.
pub proof fn lemma_box_point(
    args: Args,
    pt: Point,
    vs: (View, View),
    t: TargetName,
    sd: Seq<Linear>,
)
    requires
        vs.0.guards.len() == 0,
        reindex_ok(
            args,
            MemAssert::Stores { view: vs.0, target: t },
            MemAssert::Stores { view: vs.1, target: t },
            sd,
        ),
        in_box(args, pt, vs.0.rank, vs.0.bounds),
    ensures
        in_box(args, sub_at(args, pt, sd), vs.1.rank, vs.1.bounds),
{
    reveal(reindex_ok);
    reveal(point_moves);
    reveal(linear_parts_hold);
    assert(point_moves(args, pt, vs.0, t, vs.1, t, sd));
    assert(linear_parts_hold(args, pt, vs.0.guards));
}

/// The box half of the reindex check on a guard-free copy of the slice's box and the box `[bound]`,
/// with the map `[idx]`, puts `idx` in `[0, bound)` at every point of the slice's box.
proof fn lemma_box_half(
    fr: ArgFrame,
    vd: View,
    vs: (View, View),
    t: TargetName,
    idx: Linear,
    bn: (int, nat),
)
    requires
        vs.0.rank == vd.rank && vs.0.bounds == vd.bounds && vs.0.guards.len() == 0,
        vs.1.rank == 1 && vs.1.bounds == seq![
            Linear { constant: bn.0, terms: Seq::empty(), stride_terms: Seq::empty() },
        ],
        vars_in(idx, vd.rank, bn.1),
        forall|args: Args| #[trigger] args_frame(args, fr) ==> params_known(args, bn.1),
        forall|args: Args| #[trigger]
            args_frame(args, fr) ==> reindex_ok(
                args,
                MemAssert::Stores { view: vs.0, target: t },
                MemAssert::Stores { view: vs.1, target: t },
                seq![idx],
            ),
    ensures
        forall|args: Args, pt: Point|
            #![trigger args_frame(args, fr), in_box(args, pt, vd.rank, vd.bounds)]
            args_frame(args, fr) && in_box(args, pt, vd.rank, vd.bounds) ==> 0 <= lv(args, pt, idx)
                < bn.0,
{
    reveal(sub_at);
    let sd = seq![idx];
    let bl = Linear { constant: bn.0, terms: Seq::empty(), stride_terms: Seq::empty() };
    assert forall|args: Args, pt: Point|
        #![trigger args_frame(args, fr), in_box(args, pt, vd.rank, vd.bounds)]
        args_frame(args, fr) && in_box(args, pt, vd.rank, vd.bounds) implies 0 <= lv(args, pt, idx)
        < bn.0 by {
        assert(in_box(args, pt, vs.0.rank, vs.0.bounds));
        lemma_box_point(args, pt, vs, t, sd);
        let q = sub_at(args, pt, sd);
        lemma_vars_eval(args, pt, idx, vd.rank, bn.1);
        assert(q[0] == lv(args, pt, idx));
        assert(sum_terms(args, q, bl.terms, 0) == Some(0int));
        assert(sum_strides(args, q, bl.stride_terms, 0) == Some(0int));
        assert(eval_linear(args, q, vs.1.bounds[0]) == Some(bn.0));
    }
}

/// One alias entry, checked: its atom (the slice word with its index), its box bound, and its chain
/// of equal blocks.
fn check_alias(
    va: &ViewData,
    at: &Vec<WordData>,
    facts: &Vec<AssertData>,
    e: &EqualBlockWordData,
    f: &FrameData,
) -> (r: Option<AliasOk>)
    ensures
        r matches Some(o) ==> {
            &&& o.atom < at@.len() && o.lim == e.bound && 0 < o.lim
            &&& at@[o.atom as int].index.den() == e.index.den()
            &&& chain_ok(
                asserts_den(facts@),
                o.via@.steps,
                at@[o.atom as int].den().buffer,
                BufferId(o.end as nat),
                at@[o.atom as int].den().kind,
                o.lim as int,
            )
            &&& forall|args: Args, pt: Point|
                #![trigger args_frame(args, f.den()), in_box(args, pt, va.den().rank, va.den().bounds)]
                args_frame(args, f.den()) && in_box(args, pt, va.den().rank, va.den().bounds) ==> 0
                    <= lv(args, pt, e.index.den()) < e.bound
        },
{
    if !check_alias_index_in_bound(va, e, f) {
        return None;
    }
    let mut j: usize = 0;
    while j < at.len() && !linear_eq(&at[j].index, &e.index)
        invariant
            j <= at@.len(),
        decreases at@.len() - j,
    {
        j += 1;
    }
    if j >= at.len() {
        return None;
    }
    let ghost fs = asserts_den(facts@);
    let ghost a = at@[j as int].den();
    let kind = &at[j].kind;
    let mut cur: u64 = at[j].buffer.0;
    let ghost mut steps: Seq<EqStep> = Seq::empty();
    let mut k: usize = 0;
    while k < e.pairs.len()
        invariant
            j < at@.len(),
            a == at@[j as int].den(),
            fs == asserts_den(facts@),
            *kind == at@[j as int].kind,
            0 < e.bound <= 0x7fff_ffff_ffff_ffff,
            chain_ok(fs, steps, a.buffer, BufferId(cur as nat), a.kind, e.bound as int),
        decreases e.pairs@.len() - k,
    {
        let (p1, p2) = e.pairs[k];
        if p1 >= facts.len() as u64 || p2 >= facts.len() as u64 {
            return None;
        }
        let (x, y, k1, n) = find_equal_words_form(&facts[p1 as usize])?;
        let (y2, x2, k2, n2) = find_equal_words_form(&facts[p2 as usize])?;
        if x != cur || y2 != y || x2 != x || n2 != n || !kind_eq(&k1, kind) || !kind_eq(&k2, kind)
            || n < e.bound as i64 {
            return None;
        }
        let ghost st = EqStep {
            forward_fact: p1 as nat,
            back: p2 as nat,
            reached_buffer: BufferId(y as nat),
            word_count: n as int,
        };
        proof {
            assert(fs[p1 as int] == facts@[p1 as int].den());
            assert(fs[p2 as int] == facts@[p2 as int].den());
            assert(a.kind == kind.den());
            assert(step_ok(fs, st, BufferId(cur as nat), a.kind, e.bound as int));
            lemma_chain_push(
                fs,
                steps,
                (a.buffer, BufferId(cur as nat)),
                st,
                a.kind,
                e.bound as int,
            );
            steps = steps.push(st);
        }
        cur = y;
        k += 1;
    }
    Some(AliasOk { atom: j, end: cur, lim: e.bound, via: Ghost(Via { steps }) })
}

// ---------------------------------------------------------------- All entries
/// Every alias entry, checked, and each atom's bound (0: none). Two entries of one atom must claim
/// one bound.
pub fn check_aliases(
    va: &ViewData,
    at: &Vec<WordData>,
    facts: &Vec<AssertData>,
    alias: &Vec<EqualBlockWordData>,
    f: &FrameData,
) -> (r: Option<(Vec<AliasOk>, Vec<u64>)>)
    ensures
        r matches Some(x) ==> {
            &&& x.1@.len() == at@.len()
            &&& alias_entries_hold(x.0@, at@, asserts_den(facts@), x.1@)
            &&& lims_hold(va.den(), at@, x.1@, f.den())
        },
{
    let mut lims: Vec<u64> = Vec::new();
    let mut j: usize = 0;
    while j < at.len()
        invariant
            j <= at@.len(),
            lims@.len() == j,
            forall|y: int| 0 <= y < j ==> lims@[y] == 0,
        decreases at@.len() - j,
    {
        lims.push(0);
        j += 1;
    }
    let ghost fs = asserts_den(facts@);
    let mut oks: Vec<AliasOk> = Vec::new();
    let mut i: usize = 0;
    proof {
        reveal(alias_entries_hold);
        reveal(lims_hold);
    }
    while i < alias.len()
        invariant
            i <= alias@.len(),
            lims@.len() == at@.len(),
            fs == asserts_den(facts@),
            alias_entries_hold(oks@, at@, fs, lims@),
            lims_hold(va.den(), at@, lims@, f.den()),
        decreases alias@.len() - i,
    {
        let o = check_alias(va, at, facts, &alias[i], f)?;
        let a = o.atom;
        if lims[a] != 0 && lims[a] != o.lim {
            return None;
        }
        let ghost lims0 = lims@;
        let ghost oks0 = oks@;
        let ghost og = o;
        lims.set(a, o.lim);
        proof {
            reveal(alias_entries_hold);
            reveal(lims_hold);
            assert(lims@ =~= lims0.update(a as int, o.lim));
            assert forall|args: Args, pt: Point, y: int|
                #![trigger args_frame(args, f.den()), in_box(args, pt, va.den().rank, va.den().bounds), lims@[y]]
                args_frame(args, f.den()) && in_box(args, pt, va.den().rank, va.den().bounds) && 0
                    <= y < at@.len() && y < lims@.len() && 0 < lims@[y] implies 0 <= lv(
                args,
                pt,
                at@[y].den().index,
            ) < lims@[y] by {
                if y != a as int {
                    assert(lims0[y] == lims@[y]);
                }
            }
        }
        oks.push(o);
        proof {
            reveal(alias_entries_hold);
            assert forall|e: int| #![trigger oks@[e]] 0 <= e < oks@.len() implies {
                let o2 = oks@[e];
                &&& o2.atom < at@.len() && o2.atom < lims@.len() && lims@[o2.atom as int] == o2.lim
                    && 0 < o2.lim
                &&& chain_ok(
                    fs,
                    o2.via@.steps,
                    at@[o2.atom as int].den().buffer,
                    BufferId(o2.end as nat),
                    at@[o2.atom as int].den().kind,
                    o2.lim as int,
                )
            } by {
                if e < oks0.len() {
                    assert(oks@[e] == oks0[e]);
                    assert(alias_entries_hold(oks0, at@, fs, lims0));
                    assert(lims0[oks0[e].atom as int] == oks0[e].lim);
                    assert(0 < oks0[e].lim);
                } else {
                    assert(oks@[e] == og);
                    assert(lims@[og.atom as int] == og.lim);
                }
            }
        }
        i += 1;
    }
    Some((oks, lims))
}

// ---------------------------------------------------------------- Linking a source word
/// Source word `w` read through an atom: `j` is its atom and `o` its entry (`None`: the atom's own
/// block).
pub fn link_word(
    w: &WordData,
    at: &Vec<WordData>,
    sig: &Vec<LinearData>,
    al: (&Vec<AliasOk>, &Vec<u64>),
    fs: Ghost<Seq<MemAssert>>,
    given: Option<usize>,
) -> (r: Option<(usize, Option<usize>)>)
    requires
        al.1@.len() == at@.len(),
        alias_entries_hold(al.0@, at@, fs@, al.1@),
    ensures
        r matches Some(x) ==> x.0 < at@.len() && (given matches Some(g) ==> x.0 == g) && word_link(
            w.den(),
            at@[x.0 as int].den(),
            sig_den(sig@),
            (fs@, via_of(al.0@, x.1).steps, al.1@[x.0 as int] as int),
        ),
{
    let oks = al.0;
    let lims = al.1;
    let mut j: usize = 0;
    while j < at.len()
        invariant
            j <= at@.len(),
        decreases at@.len() - j,
    {
        let take = match given {
            Some(g) => g == j,
            None => true,
        };
        if take && check_word_match(w, &at[j], sig) {
            return Some((j, None));
        }
        j += 1;
    }
    let mut e: usize = 0;
    while e < oks.len()
        invariant
            e <= oks@.len(),
            lims@.len() == at@.len(),
            alias_entries_hold(oks@, at@, fs@, lims@),
            oks@ == al.0@,
            lims@ == al.1@,
        decreases oks@.len() - e,
    {
        proof {
            reveal(alias_entries_hold);
            assert(oks@[e as int] == oks[e as int]);
        }
        let a = oks[e].atom;
        let take = match given {
            Some(g) => g == a,
            None => true,
        };
        if take && oks[e].end == w.buffer.0 && kind_eq(&w.kind, &at[a].kind) && check_same_at(
            &at[a].index,
            &w.index,
            sig,
        ) {
            proof {
                reveal(alias_entries_hold);
                let o = oks@[e as int];
                assert(o.atom == a && o.end == w.buffer.0);
                assert(lims@[a as int] == o.lim);
                assert(chain_ok(
                    fs@,
                    o.via@.steps,
                    at@[a as int].den().buffer,
                    BufferId(o.end as nat),
                    at@[a as int].den().kind,
                    o.lim as int,
                ));
                assert(via_of(oks@, Some(e)) == o.via@);
                assert(w.den().buffer == BufferId(o.end as nat));
                assert(w.den().kind == at@[a as int].den().kind);
                assert(same_after_substitution(
                    at@[a as int].den().index,
                    w.den().index,
                    sig_den(sig@),
                ));
                assert(chain_ok(
                    fs@,
                    via_of(oks@, Some(e)).steps,
                    at@[a as int].den().buffer,
                    w.den().buffer,
                    at@[a as int].den().kind,
                    lims@[a as int] as int,
                ));
                assert(word_link(
                    w.den(),
                    at@[a as int].den(),
                    sig_den(sig@),
                    (fs@, via_of(oks@, Some(e)).steps, lims@[a as int] as int),
                ));
            }
            let r = Some((a, Some(e)));
            proof {
                let x = r->Some_0;
                assert(x.0 == a && x.1 == Some(e));
                assert(word_link(
                    w.den(),
                    at@[x.0 as int].den(),
                    sig_den(sig@),
                    (fs@, via_of(al.0@, x.1).steps, al.1@[x.0 as int] as int),
                ));
            }
            return r;
        }
        e += 1;
    }
    None
}

} // verus!
