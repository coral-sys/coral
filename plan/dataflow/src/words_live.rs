//! The slice's guard words have values wherever the carried facts hold (`guards_live`, the premise
//! of `reindex_words::lemma_words_trans`): each guard word is a word of a carried `AllHold` fact,
//! read at a point of that fact's box. A fact's guard words have values over its whole box, and so
//! do its conclusion's words when it has no guards.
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
use crate::reach_values::*;
use crate::reindex_words::*;
use crate::reindex_words_x::*;
use crate::values_pieces::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

// ---------------------------------------------------------------- Statements
/// Every fact of `fs` holds at `m`.
#[verifier::opaque]
pub open spec fn facts_hold(m: Mem, args: Args, fs: Seq<MemAssert>) -> bool {
    forall|k: int| 0 <= k < fs.len() ==> #[trigger] int_fact_holds(m, args, fs[k])
}

/// Where the facts `fs` hold, the slice's guards have values at every point of its box.
#[verifier::opaque]
pub open spec fn guards_live_from(args: Args, va: View, fs: Seq<MemAssert>) -> bool {
    forall|m: Mem, pt: Point|
        #![trigger facts_hold(m, args, fs), in_box(args, pt, va.rank, va.bounds)]
        facts_hold(m, args, fs) && in_box(args, pt, va.rank, va.bounds) ==> guards_defined(
            m,
            args,
            pt,
            va.guards,
        )
}

/// The carried facts' assertions.
// verus-lint: allow(no-new-open-spec): the carried facts' assertions; one line
pub open spec fn facts_of(F: Seq<(MemAssert, IntFactSource)>) -> Seq<MemAssert> {
    F.map_values(|x: (MemAssert, IntFactSource)| x.0)
}

/// Every carried fact is live at unit `c`.
#[verifier::opaque]
pub open spec fn all_live(F: Seq<(MemAssert, IntFactSource)>, c: int) -> bool {
    forall|k: int| 0 <= k < F.len() ==> #[trigger] fact_live_at(F[k].1, c)
}

/// One more live fact.
pub proof fn lemma_all_live_push(
    F: Seq<(MemAssert, IntFactSource)>,
    f: (MemAssert, IntFactSource),
    c: int,
)
    requires
        all_live(F, c),
        fact_live_at(f.1, c),
    ensures
        all_live(F.push(f), c),
{
    reveal(all_live);
    let G = F.push(f);
    assert forall|k: int| 0 <= k < G.len() implies #[trigger] fact_live_at(G[k].1, c) by {
        if k < F.len() {
            assert(G[k] == F[k]);
            assert(fact_live_at(F[k].1, c));
        }
    }
}

/// With every carried fact live at unit `c`, the facts give `guards_live`.
pub proof fn lemma_guards_live(args: Args, va: View, F: Seq<(MemAssert, IntFactSource)>, c: int)
    requires
        guards_live_from(args, va, facts_of(F)),
        forall|k: int| 0 <= k < F.len() ==> #[trigger] fact_live_at(F[k].1, c),
    ensures
        guards_live(args, va, F, c),
{
    reveal(guards_live);
    reveal(facts_hold);
    reveal(guards_live_from);
    reveal(facts_live);
    let fs = facts_of(F);
    assert forall|m: Mem, pt: Point|
        facts_live(F, c, m, args) && in_box(args, pt, va.rank, va.bounds) implies guards_defined(
        m,
        args,
        pt,
        va.guards,
    ) by {
        assert forall|k: int| 0 <= k < fs.len() implies #[trigger] int_fact_holds(
            m,
            args,
            fs[k],
        ) by {
            assert(fact_live_at(F[k].1, c));
            assert(fs[k] == F[k].0);
        }
        assert(facts_hold(m, args, fs));
    }
}

/// An `AllHold` fact's rank and bounds.
// verus-lint: allow(no-new-open-spec): an AllHold fact's box; the box lemmas read its two parts
pub open spec fn fact_box(a: MemAssert) -> (nat, Seq<Linear>) {
    match a {
        MemAssert::AllHold { rank, bounds, .. } => (rank, bounds),
        _ => (0, Seq::empty()),
    }
}

/// The word of an `AllHold` fact at `loc`: word `loc.1` of guard `loc.0`, or, with `loc.0 == -1`
/// and no guards, of the conclusion. Such a word has a value at every point of the fact's box where
/// the fact holds.
#[verifier::opaque]
pub open spec fn fact_word(a: MemAssert, loc: (int, int)) -> Option<Word> {
    match a {
        MemAssert::AllHold { guards, conclusion, .. } => if 0 <= loc.0 < guards.len() && 0 <= loc.1
            < guards[loc.0].words.len() {
            Some(guards[loc.0].words[loc.1].1)
        } else if loc.0 == -1 && guards.len() == 0 && 0 <= loc.1 < conclusion.words.len() {
            Some(conclusion.words[loc.1].1)
        } else {
            None
        },
        _ => None,
    }
}

/// Entry `e` (a fact of `fs` and a point map): every point of the slice's box maps into the fact's
/// box.
#[verifier::opaque]
pub open spec fn entry_box(
    args: Args,
    va: View,
    fs: Seq<MemAssert>,
    e: (nat, Seq<Linear>),
) -> bool {
    &&& e.0 < fs.len()
    &&& fs[e.0 as int] is AllHold
    &&& forall|pt: Point| #[trigger]
        in_box(args, pt, va.rank, va.bounds) ==> in_box(
            args,
            sub_at(args, pt, e.1),
            fact_box(fs[e.0 as int]).0,
            fact_box(fs[e.0 as int]).1,
        )
}

// ---------------------------------------------------------------- Proof
/// A slice word that is a fact's word read at a point of the fact's box has a value where the fact
/// holds.
pub proof fn lemma_word_live(
    m: Mem,
    args: Args,
    pt: Point,
    fe: (MemAssert, Seq<Linear>),
    sw: Word,
    loc: (int, int),
    ns: (nat, nat, nat),
)
    requires
        int_fact_holds(m, args, fe.0),
        fe.0 is AllHold,
        fact_box(fe.0).0 == ns.1,
        in_box(args, sub_at(args, pt, fe.1), fact_box(fe.0).0, fact_box(fe.0).1),
        fact_word(fe.0, loc) is Some,
        word_match(fact_word(fe.0, loc).unwrap(), sw, fe.1),
        params_known(args, ns.2),
        pt.len() == ns.0,
        fe.1.len() == ns.1,
        forall|k: int| 0 <= k < fe.1.len() ==> vars_in(#[trigger] fe.1[k], ns.0, ns.2),
        vars_in(sw.index, ns.0, ns.2),
        vars_in(fact_word(fe.0, loc).unwrap().index, ns.1, ns.2),
    ensures
        word_value(m, args, pt, sw) is Some,
{
    reveal(fact_word);
    let a = fe.0;
    let mu = fe.1;
    let fw = fact_word(a, loc).unwrap();
    let q = sub_at(args, pt, mu);
    lemma_word_same(m, args, pt, mu, fw, sw, ns);
    match a {
        MemAssert::AllHold { rank, bounds, guards, conclusion } => {
            assert(in_box(args, q, rank, bounds));
            assert(guards_defined(m, args, q, guards));
            if 0 <= loc.0 < guards.len() {
                let g = guards[loc.0];
                assert(eval_affine(m, args, q, g) is Some);
                lemma_sum_words_some(m, args, q, g.words, g.words.len());
                assert(word_value(m, args, q, g.words[loc.1].1) is Some);
            } else {
                assert(guards_hold(m, args, q, guards));
                assert(eval_affine(m, args, q, conclusion) is Some);
                lemma_sum_words_some(m, args, q, conclusion.words, conclusion.words.len());
                assert(word_value(m, args, q, conclusion.words[loc.1].1) is Some);
            }
        },
        _ => {},
    }
}

/// A guard whose linear part reads known variables and whose words have values has a value.
pub proof fn lemma_guard_value(m: Mem, args: Args, pt: Point, g: Affine, ns: (nat, nat))
    requires
        params_known(args, ns.1),
        pt.len() == ns.0,
        vars_in(g.linear, ns.0, ns.1),
        forall|k: int|
            0 <= k < g.words.len() ==> (#[trigger] word_value(m, args, pt, g.words[k].1)) is Some,
    ensures
        eval_affine(m, args, pt, g) is Some,
{
    lemma_vars_eval(args, pt, g.linear, ns.0, ns.1);
    lemma_sum_words_some(m, args, pt, g.words, g.words.len());
}

/// Where each guard word's witness is checked (`words_found`), the slice's guards are live.
proof fn lemma_live_from(
    args: Args,
    va: View,
    fs: Seq<MemAssert>,
    es: Seq<(nat, Seq<Linear>)>,
    wit: Seq<LocRow>,
    np: nat,
)
    requires
        params_known(args, np),
        forall|i: int|
            0 <= i < va.guards.len() ==> vars_in((#[trigger] va.guards[i]).linear, va.rank, np),
        forall|e: int| 0 <= e < es.len() ==> #[trigger] entry_box(args, va, fs, es[e]),
        forall|e: int|
            0 <= e < es.len() ==> (#[trigger] es[e]).1.len() == fact_box(fs[es[e].0 as int]).0
                && forall|k: int|
                0 <= k < es[e].1.len() ==> vars_in(#[trigger] es[e].1[k], va.rank, np),
        words_found(va, fs, es, wit, np),
    ensures
        guards_live_from(args, va, fs),
{
    reveal(wit_ok);
    reveal(entry_box);
    reveal(facts_hold);
    reveal(guards_live_from);
    reveal(words_found);
    assert forall|m: Mem, pt: Point|
        facts_hold(m, args, fs) && in_box(args, pt, va.rank, va.bounds) implies guards_defined(
        m,
        args,
        pt,
        va.guards,
    ) by {
        assert forall|i: int| 0 <= i < va.guards.len() implies (#[trigger] eval_affine(
            m,
            args,
            pt,
            va.guards[i],
        )) is Some by {
            let g = va.guards[i];
            assert forall|k: int| 0 <= k < g.words.len() implies (#[trigger] word_value(
                m,
                args,
                pt,
                g.words[k].1,
            )) is Some by {
                let x = wit[i].w[k];
                let e = es[x.0];
                assert(entry_box(args, va, fs, e));
                assert(in_box(
                    args,
                    sub_at(args, pt, e.1),
                    fact_box(fs[e.0 as int]).0,
                    fact_box(fs[e.0 as int]).1,
                ));
                assert(int_fact_holds(m, args, fs[e.0 as int]));
                lemma_word_live(
                    m,
                    args,
                    pt,
                    (fs[e.0 as int], e.1),
                    g.words[k].1,
                    (x.1, x.2),
                    (va.rank, fact_box(fs[e.0 as int]).0, np),
                );
            }
            lemma_guard_value(m, args, pt, g, (va.rank, np));
        }
    }
}

/// One guard's word witnesses, as integers.
pub struct LocRow {
    /// Word `k`'s witness.
    pub w: Seq<(int, int, int)>,
}

/// Witness `x = (entry, guard or -1, word)` for slice word `sw`: the entry's fact has that word,
/// which reads known variables, and it is `sw` read through the entry's point map.
#[verifier::opaque]
pub open spec fn wit_ok(
    fs: Seq<MemAssert>,
    es: Seq<(nat, Seq<Linear>)>,
    sw: Word,
    x: (int, int, int),
    np: nat,
) -> bool {
    &&& 0 <= x.0 < es.len()
    &&& fact_word(fs[es[x.0].0 as int], (x.1, x.2)) is Some
    &&& word_match(fact_word(fs[es[x.0].0 as int], (x.1, x.2)).unwrap(), sw, es[x.0].1)
    &&& vars_in(
        fact_word(fs[es[x.0].0 as int], (x.1, x.2)).unwrap().index,
        fact_box(fs[es[x.0].0 as int]).0,
        np,
    )
}

/// Each guard word of the slice reads known variables and has its witness `wit[i].w[k]`.
#[verifier::opaque]
pub open spec fn words_found(
    va: View,
    fs: Seq<MemAssert>,
    es: Seq<(nat, Seq<Linear>)>,
    wit: Seq<LocRow>,
    np: nat,
) -> bool {
    &&& wit.len() == va.guards.len()
    &&& forall|i: int|
        0 <= i < va.guards.len() ==> (#[trigger] wit[i]).w.len() == va.guards[i].words.len()
    &&& forall|i: int, k: int|
        #![trigger wit[i].w[k]]
        0 <= i < va.guards.len() && 0 <= k < va.guards[i].words.len() ==> wit_ok(
            fs,
            es,
            va.guards[i].words[k].1,
            wit[i].w[k],
            np,
        ) && vars_in(va.guards[i].words[k].1.index, va.rank, np)
}

// ---------------------------------------------------------------- The check
/// The entries' facts and point maps.
// verus-lint: allow(no-new-open-spec): the entries' facts and maps; one line
pub open spec fn entries_of(live: Seq<FactInstanceData>) -> Seq<(nat, Seq<Linear>)> {
    live.map_values(|e: FactInstanceData| (e.fact as nat, sig_den(e.map.sig@)))
}

/// A witness as integers (`None`: the conclusion, -1).
// verus-lint: allow(no-new-open-spec): a witness as integers; the proofs read its three parts
pub open spec fn loc_of(x: (usize, Option<usize>, usize)) -> (int, int, int) {
    (
        x.0 as int,
        match x.1 {
            Some(g) => g as int,
            None => -1,
        },
        x.2 as int,
    )
}

/// The witnesses of one guard's words.
pub struct WitRow {
    /// Word `k`'s witness.
    pub w: Vec<(usize, Option<usize>, usize)>,
}

impl vstd::view::View for WitRow {
    type V = Seq<(usize, Option<usize>, usize)>;

    /// The witnesses, as the statements read them.
    // verus-lint: allow(no-new-open-spec): the row's meaning is its list; the proofs unfold it
    open spec fn view(&self) -> Seq<(usize, Option<usize>, usize)> {
        self.w@
    }
}

/// The witnesses as integers.
// verus-lint: allow(no-new-open-spec): the witnesses as integers; one line
pub open spec fn wits_of(w: Seq<WitRow>) -> Seq<LocRow> {
    w.map_values(
        |v: WitRow| LocRow { w: v@.map_values(|x: (usize, Option<usize>, usize)| loc_of(x)) },
    )
}

/// A view of a box only: no guards, cells or lane terms.
fn box_view(rank: u64, bounds: &Vec<LinearData>) -> (r: ViewData)
    ensures
        r.den().rank == rank as nat,
        r.den().bounds == linears_den(bounds@),
        r.den().guards.len() == 0,
        r.den().cells.len() == 0,
{
    let r = ViewData {
        rank,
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
fn box_target() -> (r: TargetData) {
    TargetData {
        node: NodeIdData { base: NodeIx(0), sub: 0 },
        group: zero_term(),
        index: zero_term(),
        element: zero_term(),
        pin: None,
    }
}

/// Entry `e`'s point map sends the slice's box into its fact's box, at every argument that fits the
/// frame: the box half of the reindex check, on guard-free views of the two boxes.
pub(crate) fn check_entry(
    va: &ViewData,
    facts: &Vec<AssertData>,
    e: &FactInstanceData,
    f: &FrameData,
) -> (r: bool)
    ensures
        r ==> {
            &&& (e.fact as int) < facts@.len()
            &&& asserts_den(facts@)[e.fact as int] is AllHold
            &&& e.map.sig@.len() == fact_box(asserts_den(facts@)[e.fact as int]).0
            &&& forall|k: int|
                0 <= k < e.map.sig@.len() ==> vars_in(
                    (#[trigger] e.map.sig@[k]).den(),
                    va.rank as nat,
                    f.params@.len() as nat,
                )
            &&& forall|args: Args| #[trigger]
                args_frame(args, f.den()) ==> entry_box(
                    args,
                    va.den(),
                    asserts_den(facts@),
                    (e.fact as nat, sig_den(e.map.sig@)),
                )
        },
{
    proof {
        reveal(entry_box);
    }
    if e.fact >= facts.len() as u64 {
        return false;
    }
    match &facts[e.fact as usize] {
        AssertData::AllHold { rank, bounds, guards, conclusion } => {
            if e.map.sig.len() as u64 != *rank || !check_linears_in_frame(
                &e.map.sig,
                va.rank,
                f.params.len() as u64,
            ) {
                return false;
            }
            let v0 = box_view(va.rank, &va.bounds);
            let vf = box_view(*rank, bounds);
            let t = box_target();
            if check_reindex(&v0, &t, &vf, &t, &e.map, f).is_err() {
                return false;
            }
            proof {
                let fs = asserts_den(facts@);
                let a = facts@[e.fact as int];
                assert(fs[e.fact as int] == a.den());
                reveal(AssertData::den);
                reveal(ViewData::den);
                reveal(stores_den);
                reveal(reindex_ok);
                reveal(point_moves);
                reveal(linear_parts_hold);
                let sd = sig_den(e.map.sig@);
                assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies entry_box(
                    args,
                    va.den(),
                    fs,
                    (e.fact as nat, sd),
                ) by {
                    assert(reindex_ok(args, stores_den(v0, t), stores_den(vf, t), sd));
                    assert forall|pt: Point| #[trigger]
                        in_box(args, pt, va.den().rank, va.den().bounds) implies in_box(
                        args,
                        sub_at(args, pt, sd),
                        fact_box(fs[e.fact as int]).0,
                        fact_box(fs[e.fact as int]).1,
                    ) by {
                        assert(in_box(args, pt, v0.den().rank, v0.den().bounds));
                        assert(point_moves(args, pt, v0.den(), t.den(), vf.den(), t.den(), sd));
                        assert(linear_parts_hold(args, pt, v0.den().guards));
                    }
                }
            }
            true
        },
        _ => false,
    }
}

/// The witness of slice word `sw`: an entry and a word of its fact that is `sw` read through the
/// entry's map.
fn find_word(sw: &WordData, facts: &Vec<AssertData>, live: &Vec<FactInstanceData>, np: u64) -> (r:
    Option<(usize, Option<usize>, usize)>)
    requires
        forall|e: int| 0 <= e < live@.len() ==> ((#[trigger] live@[e]).fact as int) < facts@.len(),
    ensures
        r matches Some(x) ==> wit_ok(
            asserts_den(facts@),
            entries_of(live@),
            sw.den(),
            loc_of(x),
            np as nat,
        ),
{
    proof {
        reveal(wit_ok);
        reveal(fact_word);
    }
    let mut e: usize = 0;
    while e < live.len()
        invariant
            e <= live@.len(),
            forall|y: int|
                0 <= y < live@.len() ==> ((#[trigger] live@[y]).fact as int) < facts@.len(),
        decreases live@.len() - e,
    {
        if live[e].fact >= facts.len() as u64 {
            return None;
        }
        let fi = live[e].fact as usize;
        let sig = &live[e].map.sig;
        let ghost fs = asserts_den(facts@);
        let ghost es = entries_of(live@);
        proof {
            assert(fi as int == live@[e as int].fact as int);
            assert(es[e as int] == (live@[e as int].fact as nat, sig_den(sig@)));
            assert(fs[fi as int] == facts@[fi as int].den());
            reveal(AssertData::den);
        }
        if let AssertData::AllHold { rank, bounds, guards, conclusion } = &facts[fi] {
            proof {
                assert(fs[fi as int] == MemAssert::AllHold {
                    rank: *rank as nat,
                    bounds: linears_den(bounds@),
                    guards: affines_den(guards@),
                    conclusion: conclusion.den(),
                });
            }
            let mut g: usize = 0;
            while g < guards.len()
                invariant
                    g <= guards@.len(),
                    e < live@.len(),
                    (fi as int) < facts@.len(),
                    fs == asserts_den(facts@),
                    es == entries_of(live@),
                    fs[fi as int] == (MemAssert::AllHold {
                        rank: *rank as nat,
                        bounds: linears_den(bounds@),
                        guards: affines_den(guards@),
                        conclusion: conclusion.den(),
                    }),
                    es[e as int].0 as int == fi as int,
                    es[e as int].1 == sig_den(sig@),
                decreases guards@.len() - g,
            {
                let mut i: usize = 0;
                while i < guards[g].words.len()
                    invariant
                        g < guards@.len(),
                        i <= guards@[g as int].words@.len(),
                        e < live@.len(),
                        (fi as int) < facts@.len(),
                        fs == asserts_den(facts@),
                        es == entries_of(live@),
                        fs[fi as int] == (MemAssert::AllHold {
                            rank: *rank as nat,
                            bounds: linears_den(bounds@),
                            guards: affines_den(guards@),
                            conclusion: conclusion.den(),
                        }),
                        es[e as int].0 as int == fi as int,
                        es[e as int].1 == sig_den(sig@),
                    decreases guards@[g as int].words@.len() - i,
                {
                    let w = &guards[g].words[i].1;
                    if check_word_match(w, sw, sig) && check_vars_in(&w.index, *rank, np) {
                        proof {
                            let gd = affines_den(guards@);
                            assert(gd[g as int] == guards@[g as int].den());
                            assert(gd[g as int].words[i as int] == (
                                guards@[g as int].words@[i as int].0 as int,
                                w.den(),
                            ));
                            assert(fs[fi as int] == MemAssert::AllHold {
                                rank: *rank as nat,
                                bounds: linears_den(bounds@),
                                guards: gd,
                                conclusion: conclusion.den(),
                            });
                            reveal(fact_word);
                            reveal(wit_ok);
                            assert(fact_word(fs[fi as int], (g as int, i as int)) == Some(w.den()));
                            assert(es[e as int].0 as int == fi as int);
                            assert(es[e as int].1 == sig_den(sig@));
                            assert(loc_of((e, Some(g), i)) == (e as int, g as int, i as int));
                        }
                        return Some((e, Some(g), i));
                    }
                    i += 1;
                }
                g += 1;
            }
            if guards.len() == 0 {
                let mut i: usize = 0;
                while i < conclusion.words.len()
                    invariant
                        i <= conclusion.words@.len(),
                        guards@.len() == 0,
                        e < live@.len(),
                        (fi as int) < facts@.len(),
                        fs == asserts_den(facts@),
                        es == entries_of(live@),
                        fs[fi as int] == (MemAssert::AllHold {
                            rank: *rank as nat,
                            bounds: linears_den(bounds@),
                            guards: affines_den(guards@),
                            conclusion: conclusion.den(),
                        }),
                        es[e as int].0 as int == fi as int,
                        es[e as int].1 == sig_den(sig@),
                    decreases conclusion.words@.len() - i,
                {
                    let w = &conclusion.words[i].1;
                    if check_word_match(w, sw, sig) && check_vars_in(&w.index, *rank, np) {
                        proof {
                            assert(conclusion.den().words[i as int] == (
                                conclusion.words@[i as int].0 as int,
                                w.den(),
                            ));
                            let gd = affines_den(guards@);
                            assert(gd.len() == 0);
                            assert(fs[fi as int] == MemAssert::AllHold {
                                rank: *rank as nat,
                                bounds: linears_den(bounds@),
                                guards: gd,
                                conclusion: conclusion.den(),
                            });
                            reveal(fact_word);
                            reveal(wit_ok);
                            assert(fact_word(fs[fi as int], (-1, i as int)) == Some(w.den()));
                            assert(es[e as int].0 as int == fi as int);
                            assert(es[e as int].1 == sig_den(sig@));
                            assert(loc_of((e, None::<usize>, i)) == (e as int, -1int, i as int));
                        }
                        return Some((e, None, i));
                    }
                    i += 1;
                }
            }
        }
        e += 1;
    }
    None
}

/// **The guards-live check**: every guard word of the slice is a word of a carried `AllHold` fact
/// read at a point of that fact's box (the entries `live`, each checked by the box half of the
/// reindex check). Then, at every argument that fits the frame, the slice's guards have values over
/// its box wherever the facts hold.
pub fn check_guards_live(
    va: &ViewData,
    facts: &Vec<AssertData>,
    live: &Vec<FactInstanceData>,
    f: &FrameData,
) -> (r: bool)
    ensures
        r ==> forall|args: Args| #[trigger]
            args_frame(args, f.den()) ==> guards_live_from(args, va.den(), asserts_den(facts@)),
{
    let np = f.params.len() as u64;
    let ghost fs = asserts_den(facts@);
    let ghost es = entries_of(live@);
    let mut e: usize = 0;
    while e < live.len()
        invariant
            e <= live@.len(),
            np == f.params@.len(),
            fs == asserts_den(facts@),
            es == entries_of(live@),
            forall|y: int|
                0 <= y < e ==> ((#[trigger] live@[y]).fact as int) < facts@.len() && es[y].1.len()
                    == fact_box(fs[es[y].0 as int]).0 && (forall|k: int|
                    0 <= k < es[y].1.len() ==> vars_in(
                        #[trigger] es[y].1[k],
                        va.rank as nat,
                        np as nat,
                    )) && (forall|args: Args| #[trigger]
                    args_frame(args, f.den()) ==> entry_box(args, va.den(), fs, es[y])),
        decreases live@.len() - e,
    {
        if !check_entry(va, facts, &live[e], f) {
            return false;
        }
        proof {
            reveal(sig_den);
            let sd = sig_den(live@[e as int].map.sig@);
            assert(es[e as int] == (live@[e as int].fact as nat, sd));
            assert forall|k: int| 0 <= k < sd.len() implies vars_in(
                #[trigger] sd[k],
                va.rank as nat,
                np as nat,
            ) by {
                assert(sd[k] == live@[e as int].map.sig@[k].den());
            }
        }
        e += 1;
    }
    if !check_guard_vars_in_frame(&va.guards, va.rank, np, true) {
        return false;
    }
    let mut wit: Vec<WitRow> = Vec::new();
    let mut i: usize = 0;
    while i < va.guards.len()
        invariant
            i <= va.guards@.len(),
            wit@.len() == i,
            fs == asserts_den(facts@),
            es == entries_of(live@),
            forall|y: int|
                0 <= y < live@.len() ==> ((#[trigger] live@[y]).fact as int) < facts@.len(),
            forall|y: int| 0 <= y < i ==> (#[trigger] wit@[y])@.len() == va.guards@[y].words@.len(),
            forall|y: int, k: int|
                #![trigger wit@[y]@[k]]
                0 <= y < i && 0 <= k < va.guards@[y].words@.len() ==> wit_ok(
                    fs,
                    es,
                    va.guards@[y].words@[k].1.den(),
                    loc_of(wit@[y]@[k]),
                    np as nat,
                ),
        decreases va.guards@.len() - i,
    {
        let mut row: Vec<(usize, Option<usize>, usize)> = Vec::new();
        let mut k: usize = 0;
        while k < va.guards[i].words.len()
            invariant
                i < va.guards@.len(),
                k <= va.guards@[i as int].words@.len(),
                row@.len() == k,
                fs == asserts_den(facts@),
                es == entries_of(live@),
                forall|y: int|
                    0 <= y < live@.len() ==> ((#[trigger] live@[y]).fact as int) < facts@.len(),
                forall|x: int|
                    0 <= x < k ==> wit_ok(
                        fs,
                        es,
                        va.guards@[i as int].words@[x].1.den(),
                        loc_of(#[trigger] row@[x]),
                        np as nat,
                    ),
            decreases va.guards@[i as int].words@.len() - k,
        {
            match find_word(&va.guards[i].words[k].1, facts, live, np) {
                Some(x) => row.push(x),
                None => return false,
            }
            k += 1;
        }
        wit.push(WitRow { w: row });
        i += 1;
    }
    proof {
        let vd = va.den();
        let ws = wits_of(wit@);
        reveal(ViewData::den);
        assert(words_found(vd, fs, es, ws, np as nat)) by {
            reveal(words_found);
            assert forall|y: int| 0 <= y < vd.guards.len() implies (#[trigger] ws[y]).w.len()
                == vd.guards[y].words.len() by {
                assert(vd.guards[y] == va.guards@[y].den());
            }
            assert forall|y: int, k: int|
                #![trigger ws[y].w[k]]
                0 <= y < vd.guards.len() && 0 <= k < vd.guards[y].words.len() implies wit_ok(
                fs,
                es,
                vd.guards[y].words[k].1,
                ws[y].w[k],
                np as nat,
            ) && vars_in(vd.guards[y].words[k].1.index, vd.rank, np as nat) by {
                assert(vd.guards[y] == va.guards@[y].den());
                assert(vd.guards[y].words[k] == (
                    va.guards@[y].words@[k].0 as int,
                    va.guards@[y].words@[k].1.den(),
                ));
                assert(ws[y].w == wit@[y]@.map_values(
                    |x: (usize, Option<usize>, usize)| loc_of(x),
                ));
                assert(ws[y].w[k] == loc_of(wit@[y]@[k]));
            }
        }
        assert forall|args: Args| #[trigger] args_frame(args, f.den()) implies guards_live_from(
            args,
            vd,
            fs,
        ) by {
            assert(params_known(args, np as nat)) by {
                reveal(FrameData::den);
                reveal(args_frame);
                reveal(params_known);
                assert forall|p: nat| p < np as nat implies #[trigger] args.ints.contains_key(
                    ParamId(p),
                ) by {
                    assert(f.den().params.contains_key(ParamId(p)));
                }
            }
            assert forall|y: int| 0 <= y < vd.guards.len() implies vars_in(
                (#[trigger] vd.guards[y]).linear,
                vd.rank,
                np as nat,
            ) by {
                assert(vd.guards[y] == va.guards@[y].den());
            }
            assert forall|y: int| 0 <= y < es.len() implies #[trigger] entry_box(
                args,
                vd,
                fs,
                es[y],
            ) by {
                assert((live@[y].fact as int) < facts@.len());
                assert(entry_box(args, va.den(), fs, es[y]));
            }
            assert forall|y: int| 0 <= y < es.len() implies (#[trigger] es[y]).1.len() == fact_box(
                fs[es[y].0 as int],
            ).0 && forall|k: int|
                0 <= k < es[y].1.len() ==> vars_in(#[trigger] es[y].1[k], vd.rank, np as nat) by {
                assert((live@[y].fact as int) < facts@.len());
            }
            lemma_live_from(args, vd, fs, es, ws, np as nat);
        }
    }
    true
}

} // verus!
