//! **The read of a port in its own words, as data**: found from the port's own guards, and checked
//! against the port (`own_words::in_own_words`).
//!
//! The search promises nothing. A port that names its value by another GPU's tables has, for each
//! word of the name, the two guards that it is equal to a word of its own (`word_gap`). So the
//! first word of the name that has such a guard says which buffer is the other GPU's. The own name
//! has the own word in the place of each word of that buffer, and the own guards are those that
//! load no word of it: without the pin's two, and without the equalities.
//!
//! What is checked is the port against what was found, term by term, and that each guard left out
//! loads its words within the tables, over the whole box (`check_loads_below`): there the carried
//! facts of the two tables give every word a value (`card_rows::same_tables`).
//! [`check_read_in_own_words`] puts the three together.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
use super::*;
#[cfg(verus_keep_ghost)]
use crate::reindex_words::{block_word, lemma_first_coordinate_at, lemma_word_at};
use crate::card_rows::same_tables::check_same_words;
#[cfg(verus_keep_ghost)]
use crate::card_rows::same_tables::{lemma_same_words_carried, one_table};
#[cfg(verus_keep_ghost)]
use crate::fact_spans::spans_ok;
#[cfg(verus_keep_ghost)]
use crate::reach_reindex::stores_den;
use crate::values_pieces::ReadAt;
#[cfg(verus_keep_ghost)]
use crate::values_src::{contracts_named, lemma_plan_den};
#[cfg(verus_keep_ghost)]
use crate::words_live::all_live;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::inside::lemma_frame_params;
use coral_plan_analysis::box_ranges::find_box_ranges;
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::box_ranges::box_in;
use coral_plan_analysis::ranges::{linear_range, Ivl};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::ranges::{params_in, val_in, within};
#[cfg(verus_keep_ghost)]
use coral_plan_analysis::room::at_box;
use coral_plan_ir::data::*;
use coral_plan_ir::facts::word_eq;
use coral_plan_ir::terms::{affine_eq, cells_eq, linear_eq, linears_eq};
use coral_spec::model::value::WordKindData;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- The search, which promises
// nothing
/// The own word that a guard says is at least the word `w` of another table: the guard is their gap
/// and nothing else, the own word first, and both stand at one place of their tables. A guard that
/// compares two different tables, as that of a group's end does, has more terms or other places.
fn own_word_for(guards: &Vec<AffineData>, w: &WordData) -> (r: Option<WordData>) {
    let mut k: usize = 0;
    while k < guards.len()
        decreases guards@.len() - k,
    {
        let g = &guards[k];
        if g.words.len() == 2 && g.words[0].1.buffer.0 != w.buffer.0 && linear_eq(
            &g.words[0].1.index,
            &w.index,
        ) && is_gap(g, &g.words[0].1, w) {
            return Some(g.words[0].1.clone());
        }
        k += 1;
    }
    None
}

/// The buffer of the other GPU's tables: that of the first word of `a` that has an own word.
fn find_other_buffer(guards: &Vec<AffineData>, a: &AffineData) -> (r: Option<u64>) {
    let mut k: usize = 0;
    while k < a.words.len()
        decreases a.words@.len() - k,
    {
        if own_word_for(guards, &a.words[k].1).is_some() {
            return Some(a.words[k].1.buffer.0);
        }
        k += 1;
    }
    None
}

/// The term `a` loads a word of buffer `b`.
fn loads_from(a: &AffineData, b: u64) -> (r: bool) {
    let mut k: usize = 0;
    while k < a.words.len()
        decreases a.words@.len() - k,
    {
        if a.words[k].1.buffer.0 == b {
            return true;
        }
        k += 1;
    }
    false
}

/// `a` with the own word in the place of each word of buffer `other`. `None`: one has no own word.
fn in_own(guards: &Vec<AffineData>, a: &AffineData, other: u64) -> (r: Option<AffineData>) {
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut k: usize = 0;
    while k < a.words.len()
        decreases a.words@.len() - k,
    {
        let (c, w) = (a.words[k].0, &a.words[k].1);
        words.push(
            (
                c,
                if w.buffer.0 == other {
                    own_word_for(guards, w)?
                } else {
                    w.clone()
                },
            ),
        );
        k += 1;
    }
    Some(AffineData { linear: a.linear.clone(), words })
}

/// The pin in own words. A pin says nothing of a stored element, so nothing is asked of it.
fn pin_in_own(guards: &Vec<AffineData>, p: &PinData, other: u64) -> (r: Option<PinData>) {
    let mut own: Vec<AffineData> = Vec::new();
    let mut k: usize = 0;
    while k < p.guards.len()
        decreases p.guards@.len() - k,
    {
        own.push(in_own(guards, &p.guards[k], other)?);
        k += 1;
    }
    Some(PinData { guards: own, count: p.count.clone() })
}

/// **The read `(v, t)` in its own words.** `None`: no word of its name has an own word, so it is in
/// its own words as it stands.
pub fn find_own_read(v: &ViewData, t: &TargetData) -> (r: Option<(ViewData, TargetData)>) {
    let other = match find_other_buffer(&v.guards, &t.index) {
        Some(b) => b,
        None => find_other_buffer(&v.guards, &t.group)?,
    };
    let mut guards: Vec<AffineData> = Vec::new();
    let mut k: usize = 0;
    while k < v.guards.len()
        decreases v.guards@.len() - k,
    {
        if !loads_from(&v.guards[k], other) {
            guards.push(v.guards[k].clone());
        }
        k += 1;
    }
    let pin = match &t.pin {
        Some(p) => Some(pin_in_own(&v.guards, p, other)?),
        None => None,
    };
    let name = TargetData {
        node: t.node.clone(),
        group: in_own(&v.guards, &t.group, other)?,
        index: in_own(&v.guards, &t.index, other)?,
        element: t.element.clone(),
        pin,
    };
    let view = ViewData {
        rank: v.rank,
        bounds: v.bounds.clone(),
        guards,
        cells: v.cells.clone(),
        write_units: v.write_units.clone(),
        codec: v.codec,
        lane: v.lane.clone(),
    };
    Some((view, name))
}

// ---------------------------------------------------------------- The port against what was found
/// Whether `g` is one of the guards.
fn check_among(guards: &Vec<AffineData>, g: &AffineData) -> (r: bool)
    ensures
        r ==> affines_den(guards@).contains(g.den()),
{
    let ghost all = affines_den(guards@);
    let mut k: usize = 0;
    while k < guards.len()
        invariant
            k <= guards@.len(),
            all == affines_den(guards@),
        decreases guards@.len() - k,
    {
        if affine_eq(&guards[k], g) {
            assert(all[k as int] == guards@[k as int].den());
            return true;
        }
        k += 1;
    }
    false
}

/// The guard is `a - b >= 0`.
fn is_gap(g: &AffineData, a: &WordData, b: &WordData) -> (r: bool)
    ensures
        r ==> g.den() == word_gap(a.den(), b.den()),
{
    if g.linear.constant == 0 && g.linear.terms.len() == 0 && g.linear.stride_terms.len() == 0
        && g.words.len() == 2 && g.words[0].0 == 1 && g.words[1].0 == -1 && word_eq(
        &g.words[0].1,
        a,
    ) && word_eq(&g.words[1].1, b) {
        proof {
            let (x, y) = (g.den(), word_gap(a.den(), b.den()));
            assert(x.linear.terms =~= y.linear.terms && x.linear.stride_terms
                =~= y.linear.stride_terms);
            assert(x.words =~= y.words);
        }
        true
    } else {
        false
    }
}

/// Whether the guards say that `a` is at least `b`.
fn check_at_least(guards: &Vec<AffineData>, a: &WordData, b: &WordData) -> (r: bool)
    ensures
        r ==> affines_den(guards@).contains(word_gap(a.den(), b.den())),
{
    let ghost all = affines_den(guards@);
    let mut k: usize = 0;
    while k < guards.len()
        invariant
            k <= guards@.len(),
            all == affines_den(guards@),
        decreases guards@.len() - k,
    {
        if is_gap(&guards[k], a, b) {
            assert(all[k as int] == guards@[k as int].den());
            return true;
        }
        k += 1;
    }
    false
}

/// `same_but_words`, decided.
fn check_same_but_words(guards: &Vec<AffineData>, x: &AffineData, y: &AffineData) -> (r: bool)
    ensures
        r ==> same_but_words(affines_den(guards@), x.den(), y.den()),
{
    if !linear_eq(&x.linear, &y.linear) || x.words.len() != y.words.len() {
        return false;
    }
    let ghost gs = affines_den(guards@);
    let mut k: usize = 0;
    while k < x.words.len()
        invariant
            k <= x.words@.len() == y.words@.len(),
            gs == affines_den(guards@),
            forall|j: int|
                0 <= j < k ==> (#[trigger] x.den().words[j]).0 == y.den().words[j].0 && (
                x.den().words[j].1 == y.den().words[j].1 || says_equal(
                    gs,
                    x.den().words[j].1,
                    y.den().words[j].1,
                )),
        decreases x.words@.len() - k,
    {
        let ((c, a), (e, b)) = (&x.words[k], &y.words[k]);
        if *c != *e {
            return false;
        }
        if !word_eq(a, b) && !(check_at_least(guards, a, b) && check_at_least(guards, b, a)) {
            return false;
        }
        assert(x.den().words[k as int] == (*c as int, a.den()) && y.den().words[k as int] == (
            *e as int,
            b.den(),
        ));
        k += 1;
    }
    proof {
        reveal(same_but_words);
        assert(x.den().words.len() == x.words@.len() && y.den().words.len() == y.words@.len());
    }
    true
}

/// **`in_own_words`, decided**: the read `own` against the port.
pub fn check_in_own_words(own: (&ViewData, &TargetData), port: (&ViewData, &TargetData)) -> (r:
    bool)
    ensures
        r ==> in_own_words(own.0.den(), own.1.den(), port.0.den(), port.1.den()),
{
    let ((v, t), (w, s)) = (own, port);
    if v.rank != w.rank || v.codec != w.codec || !linear_eq(&v.lane, &w.lane) || !linears_eq(
        &v.bounds,
        &w.bounds,
    ) || !cells_eq(&v.cells, &w.cells) {
        return false;
    }
    if t.node.base.0 != s.node.base.0 || t.node.sub != s.node.sub || !affine_eq(
        &t.element,
        &s.element,
    ) || !check_same_but_words(&w.guards, &t.group, &s.group) || !check_same_but_words(
        &w.guards,
        &t.index,
        &s.index,
    ) {
        return false;
    }
    let mut j: usize = 0;
    while j < v.guards.len()
        invariant
            j <= v.guards@.len(),
            forall|i: int|
                0 <= i < j ==> affines_den(w.guards@).contains(#[trigger] v.guards@[i].den()),
        decreases v.guards@.len() - j,
    {
        if !check_among(&w.guards, &v.guards[j]) {
            return false;
        }
        j += 1;
    }
    proof {
        reveal(in_own_words);
        reveal(ViewData::den);
        let (a, b) = (v.den(), w.den());
        assert(a.guards == affines_den(v.guards@) && b.guards == affines_den(w.guards@));
        assert forall|i: int| 0 <= i < a.guards.len() implies b.guards.contains(
            #[trigger] a.guards[i],
        ) by {
            assert(a.guards[i] == v.guards@[i].den());
        }
    }
    true
}

// ---------------------------------------------------------------- The guards left out have values
/// **The term `a` loads words of the tables `x` and `y` alone, 32-bit words below `n`, over the
/// whole box**, and the rest of it has a value.
#[verifier::opaque]
pub open spec fn loads_below(
    f: FrameData,
    bs: Seq<Linear>,
    a: Affine,
    xy: (BufferId, BufferId),
    n: int,
) -> bool {
    &&& forall|args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] at_box(args, pt, bs) ==> eval_linear(
            args,
            pt,
            a.linear,
        ) is Some
    &&& forall|k: int|
        0 <= k < a.words.len() ==> word_below(f, bs, (#[trigger] a.words[k]).1, xy, n)
}

/// The word `w` is one of the first `n` of the table `x` or `y`, at every point of the box.
#[verifier::opaque]
pub open spec fn word_below(
    f: FrameData,
    bs: Seq<Linear>,
    w: Word,
    xy: (BufferId, BufferId),
    n: int,
) -> bool {
    &&& (w.buffer == xy.0 || w.buffer == xy.1) && w.kind == WordKind::I32
    &&& forall|args: Args, pt: Point|
        params_in(args, f.params@) && #[trigger] at_box(args, pt, bs) ==> (eval_linear(
            args,
            pt,
            w.index,
        ) matches Some(i) && 0 <= i < n)
}

/// A term that loads such words has a value where the tables have theirs.
proof fn lemma_loaded(
    at: (Mem, Args, Point),
    f: FrameData,
    bs: Seq<Linear>,
    a: Affine,
    xy: (BufferId, BufferId),
    n: int,
)
    requires
        loads_below(f, bs, a, xy, n),
        one_table(at.0, at.1, xy, n),
        params_in(at.1, f.params@) && at_box(at.1, at.2, bs),
    ensures
        eval_affine(at.0, at.1, at.2, a) is Some,
{
    let (m, args, pt) = at;
    reveal(loads_below);
    reveal(one_table);
    assert forall|k: int| 0 <= k < a.words.len() implies word_value(
        m,
        args,
        pt,
        (#[trigger] a.words[k]).1,
    ) is Some by {
        let w = a.words[k].1;
        assert(word_below(f, bs, w, xy, n));
        reveal(word_below);
        let i = eval_linear(args, pt, w.index)->Some_0;
        lemma_first_coordinate_at(args, i);
        lemma_word_at(m, args, pt, seq![i], w, block_word(w.buffer, WordKind::I32));
        assert(word_value(m, args, seq![i], block_word(xy.0, WordKind::I32)) is Some);
    }
    lemma_sum_there(m, args, pt, a.words, a.words.len());
}

/// A sum of words that all have values has one.
proof fn lemma_sum_there(m: Mem, args: Args, pt: Point, ws: Seq<(int, Word)>, n: nat)
    requires
        n <= ws.len(),
        forall|k: int| 0 <= k < ws.len() ==> word_value(m, args, pt, (#[trigger] ws[k]).1) is Some,
    ensures
        sum_words(m, args, pt, ws, n) is Some,
    decreases n,
{
    if n > 0 {
        lemma_sum_there(m, args, pt, ws, (n - 1) as nat);
        assert(word_value(m, args, pt, ws[n - 1].1) is Some);
    }
}

/// `loads_below`, soundly, by the ranges of the box.
pub fn check_loads_below(
    f: &FrameData,
    bs: &Vec<LinearData>,
    ds: &Vec<Ivl>,
    a: &AffineData,
    xy: (u64, u64),
    n: i64,
) -> (r: bool)
    requires
        box_in(*f, linears_den(bs@), ds@),
    ensures
        r ==> loads_below(
            *f,
            linears_den(bs@),
            a.den(),
            (BufferId(xy.0 as nat), BufferId(xy.1 as nat)),
            n as int,
        ),
{
    let ghost (ls, tables) = (linears_den(bs@), (BufferId(xy.0 as nat), BufferId(xy.1 as nat)));
    let Some(rest) = linear_range(&a.linear, &f.params, ds) else { return false };
    let mut k: usize = 0;
    while k < a.words.len()
        invariant
            k <= a.words@.len(),
            ls == linears_den(bs@) && tables == (BufferId(xy.0 as nat), BufferId(xy.1 as nat)),
            box_in(*f, ls, ds@),
            forall|j: int|
                0 <= j < k ==> word_below(
                    *f,
                    ls,
                    (#[trigger] a.den().words[j]).1,
                    tables,
                    n as int,
                ),
        decreases a.words@.len() - k,
    {
        let w = &a.words[k].1;
        if !matches!(w.kind, WordKindData::I32) || (w.buffer.0 != xy.0 && w.buffer.0 != xy.1) {
            return false;
        }
        let Some(i) = linear_range(&w.index, &f.params, ds) else { return false };
        if i.0 < 0 || i.1 >= n {
            return false;
        }
        proof {
            assert(a.den().words[k as int].1 == w.den());
            assert(word_below(*f, ls, w.den(), tables, n as int)) by {
                reveal(word_below);
                reveal(box_in);
                assert forall|args: Args, pt: Point|
                    params_in(args, f.params@) && #[trigger] at_box(args, pt, ls) implies (
                eval_linear(args, pt, w.den().index) matches Some(x) && 0 <= x < n) by {
                    assert(val_in(eval_linear(args, pt, w.index.den()), i));
                }
            }
        }
        k += 1;
    }
    proof {
        reveal(loads_below);
        reveal(box_in);
        assert(a.den().words.len() == a.words@.len());
        assert forall|args: Args, pt: Point|
            params_in(args, f.params@) && #[trigger] at_box(args, pt, ls) implies eval_linear(
            args,
            pt,
            a.den().linear,
        ) is Some by {
            assert(val_in(eval_linear(args, pt, a.linear.den()), rest));
        }
    }
    true
}

/// **Each guard of the port `w` that is not one of `v` loads words of the two tables alone, within
/// them.**
#[verifier::opaque]
pub open spec fn others_load_below(
    f: FrameData,
    v: View,
    w: View,
    xy: (BufferId, BufferId),
    n: int,
) -> bool {
    &&& w.bounds.len() == w.rank
    &&& forall|k: int|
        0 <= k < w.guards.len() && !v.guards.contains(#[trigger] w.guards[k]) ==> loads_below(
            f,
            w.bounds,
            w.guards[k],
            xy,
            n,
        )
}

/// `others_load_below`, decided.
pub fn check_others_load_below(
    f: &FrameData,
    own: &ViewData,
    port: &ViewData,
    xy: (u64, u64),
    n: i64,
) -> (r: bool)
    ensures
        r ==> others_load_below(
            *f,
            own.den(),
            port.den(),
            (BufferId(xy.0 as nat), BufferId(xy.1 as nat)),
            n as int,
        ),
{
    if port.bounds.len() as u64 != port.rank {
        return false;
    }
    let Some(ds) = find_box_ranges(f, &port.bounds) else { return false };
    let ghost tables = (BufferId(xy.0 as nat), BufferId(xy.1 as nat));
    let mut k: usize = 0;
    while k < port.guards.len()
        invariant
            k <= port.guards@.len(),
            tables == (BufferId(xy.0 as nat), BufferId(xy.1 as nat)),
            box_in(*f, linears_den(port.bounds@), ds@),
            forall|j: int|
                0 <= j < k ==> affines_den(own.guards@).contains((#[trigger] port.guards@[j]).den())
                    || loads_below(
                    *f,
                    linears_den(port.bounds@),
                    port.guards@[j].den(),
                    tables,
                    n as int,
                ),
        decreases port.guards@.len() - k,
    {
        if !check_among(&own.guards, &port.guards[k]) && !check_loads_below(
            f,
            &port.bounds,
            &ds,
            &port.guards[k],
            xy,
            n,
        ) {
            return false;
        }
        k += 1;
    }
    proof {
        reveal(others_load_below);
        reveal(ViewData::den);
        let (v, w) = (own.den(), port.den());
        assert(v.guards == affines_den(own.guards@) && w.guards == affines_den(port.guards@));
        assert(w.bounds == linears_den(port.bounds@));
        assert forall|j: int|
            0 <= j < w.guards.len() && !v.guards.contains(
                #[trigger] w.guards[j],
            ) implies loads_below(*f, w.bounds, w.guards[j], tables, n as int) by {
            assert(w.guards[j] == port.guards@[j].den());
        }
    }
    true
}

/// **So the guards left out have values wherever the two tables have theirs.**
pub proof fn lemma_others_have_values(
    m: Mem,
    args: Args,
    f: FrameData,
    v: View,
    w: View,
    xy: (BufferId, BufferId),
    n: int,
)
    requires
        others_load_below(f, v, w, xy, n),
        one_table(m, args, xy, n),
        params_in(args, f.params@),
    ensures
        other_guards_have_values(m, args, v, w),
{
    reveal(others_load_below);
    reveal(other_guards_have_values);
    assert forall|pt: Point, k: int|
        #![trigger in_box(args, pt, w.rank, w.bounds), w.guards[k]]
        in_box(args, pt, w.rank, w.bounds) && 0 <= k < w.guards.len() && !v.guards.contains(
            w.guards[k],
        ) implies eval_affine(m, args, pt, w.guards[k]) is Some by {
        assert(at_box(args, pt, w.bounds));
        lemma_loaded((m, args, pt), f, w.bounds, w.guards[k], xy, n);
    }
}

// ---------------------------------------------------------------- The whole step, for a read of a
// plan
/// **The read `a` before unit `c` is `own` at fewer points in every run**: by carried facts, each
/// with its source, that nobody writes between.
#[verifier::opaque]
pub open spec fn read_through(d: Deployment, q: nat, c: int, own: MemAssert, a: MemAssert) -> bool {
    exists|more: Seq<(MemAssert, IntFactSource)>| #[trigger]
        all_live(more, c) && forall|args: Args| #[trigger]
            args_ok(d, q, args) ==> facts_quiet(d, q, args, c, more) && reads_less_by(
                args,
                own,
                a,
                more,
                c,
            )
}

/// So what is found of `own` is found of `a`.
pub proof fn lemma_read_through(d: Deployment, q: nat, c: int, own: MemAssert, a: MemAssert)
    requires
        own is Stores,
        read_found(d, q, c, own) || pieces_found(d, q, c, own),
        read_through(d, q, c, own, a),
    ensures
        pieces_found(d, q, c, a),
{
    reveal(read_through);
    let more = choose|more: Seq<(MemAssert, IntFactSource)>| #[trigger]
        all_live(more, c) && forall|args: Args| #[trigger]
            args_ok(d, q, args) ==> facts_quiet(d, q, args, c, more) && reads_less_by(
                args,
                own,
                a,
                more,
                c,
            );
    lemma_own_words(d, q, c, own, a, more);
}

/// The two tables whose words the guards left out load, and how many words of them they need.
/// `None`: they are not two, or a range is not known. It promises nothing.
fn find_tables(f: &FrameData, own: &ViewData, port: &ViewData) -> (r: Option<((u64, u64), i64)>) {
    let ds = find_box_ranges(f, &port.bounds)?;
    let mut first: Option<u64> = None;
    let mut other: Option<u64> = None;
    let mut most: i64 = 0;
    let mut k: usize = 0;
    while k < port.guards.len()
        decreases port.guards@.len() - k,
    {
        let g = &port.guards[k];
        if !check_among(&own.guards, g) {
            let mut j: usize = 0;
            while j < g.words.len()
                decreases g.words@.len() - j,
            {
                let w = &g.words[j].1;
                let b = w.buffer.0;
                match (first, other) {
                    (None, _) => first = Some(b),
                    (Some(x), None) => if x != b {
                        other = Some(b);
                    },
                    (Some(x), Some(y)) => if x != b && y != b {
                        return None;
                    },
                }
                let i = linear_range(&w.index, &f.params, &ds)?;
                if i.1 > most {
                    most = i.1;
                }
                j += 1;
            }
        }
        k += 1;
    }
    match (first, other) {
        (Some(x), Some(y)) => Some(((x, y), most.checked_add(1)?)),
        _ => None,
    }
}

/// **The port's read is its read `own` at fewer points**: the port is `own` in other words
/// (`in_own_words`), the guards left out load words of two tables alone, and the units before
/// `rd.c` filled those two alike, as far as the guards look.
pub fn check_read_in_own_words(
    d: &DeploymentData,
    rd: &ReadAt,
    own: (&ViewData, &TargetData),
    port: (&ViewData, &TargetData),
    steps: &mut u64,
) -> (r: bool)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        rd.c <= d.plans@[rd.q as int].units@.len(),
        spans_ok(*d, rd.q as int, *rd.spans),
    ensures
        r ==> read_through(
            d.den(),
            rd.q as nat,
            rd.c as int,
            stores_den(*own.0, *own.1),
            stores_den(*port.0, *port.1),
        ),
{
    let (q, c) = (rd.q, rd.c);
    let f = &d.plans[q].frame;
    let Some((xy, n)) = find_tables(f, own.0, port.0) else { return false };
    if xy.0 == xy.1 || n < 1 || !check_in_own_words(own, port) || !check_others_load_below(
        f,
        own.0,
        port.0,
        xy,
        n,
    ) {
        return false;
    }
    if !check_same_words(d, q, c, xy, n as u64, rd.spans, steps) {
        return false;
    }
    proof {
        let (dd, tables) = (d.den(), (BufferId(xy.0 as nat), BufferId(xy.1 as nat)));
        let (v, t, w, s) = (own.0.den(), own.1.den(), port.0.den(), port.1.den());
        let more = lemma_same_words_carried(dd, q as nat, c as int, tables, n as int);
        let (a, b) = (stores_den(*own.0, *own.1), stores_den(*port.0, *port.1));
        assert(a == MemAssert::Stores { view: v, target: t } && b == MemAssert::Stores {
            view: w,
            target: s,
        }) by {
            reveal(stores_den);
        }
        lemma_plan_den(*d, q as nat);
        assert forall|args: Args| #[trigger] args_ok(dd, q as nat, args) implies facts_quiet(
            dd,
            q as nat,
            args,
            c as int,
            more,
        ) && reads_less_by(args, a, b, more, c as int) by {
            lemma_frame_params(dd, q as nat, args, *f);
            assert forall|m: Mem| #[trigger] facts_live(more, c as int, m, args) implies reads_less(
                m,
                args,
                a,
                b,
            ) by {
                assert(one_table(m, args, tables, n as int));
                lemma_others_have_values(m, args, *f, v, w, tables, n as int);
                lemma_in_own_words(m, args, (v, t), (w, s));
            }
            reveal(reads_less_by);
        }
        reveal(read_through);
        assert(all_live(more, c as int));
    }
    true
}

} // verus!
