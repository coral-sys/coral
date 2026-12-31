//! **A card's read found and said as the step's**, as data: which tokens of the step a unit has,
//! the facts that say so, and the step's read. The search proves nothing; what it finds is compared
//! with `card_rows::card_read`, and the facts are carried to the unit by `check_facts`.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the lifetime written out"
)]
#![allow(
    clippy::manual_map,
    reason = "the explicit match is what the proof reads"
)]
#![allow(
    non_shorthand_field_patterns,
    reason = "Verus writes out the fields of a let-else pattern"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#![allow(
    clippy::needless_range_loop,
    reason = "the invariant speaks of the index"
)]
use super::unit::copy_source;
use super::*;
use crate::fact_spans::*;
use crate::reach_values::*;
use crate::same_step_kv_read_check::{constant_data, one_coordinate_data};
pub use coral_plan_analysis::moved_tokens::data::*;
use crate::values_facts::check_facts;
use crate::values_in_window::find_fact_source;
use crate::values_pieces::*;
#[cfg(verus_keep_ghost)]
use crate::values_src::contracts_named;
#[cfg(verus_keep_ghost)]
use crate::words_live::{all_live, facts_of};
use coral_plan_units::key_forms::check_is_constant;
use coral_graph_ir::steps::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::*;
use coral_plan_ir::terms::{affine_eq, linear_eq};
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// A unit with tokens `c` onwards of the step reads by a count of its own, and no fact ties that
/// count to the step's tables.
pub const CAUSE_CARD_COUNT: &'static str =
    "no fact ties a GPU's own count of closed blocks to the step's tables";

/// A unit with tokens `c` onwards of the step has a read that `card_rows` cannot say as the step's.
pub const CAUSE_CARD_READ: &'static str =
    "a GPU's read of the step's tokens is not one of the step's with its token moved";

// ---------------------------------------------------------------- A card's own count, as data
/// `l` speaks of the first `n` coordinates and of parameters alone.
fn check_of_coordinates(l: &LinearData, n: u64) -> (r: bool)
    ensures
        r ==> of_coordinates(l.den(), n as nat),
{
    if l.stride_terms.len() != 0 {
        return false;
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            forall|k: int|
                0 <= k < i ==> match (#[trigger] l.den().terms[k]).1 {
                    Var::Dim(d) => d.0 < n,
                    Var::Param(_) => true,
                    _ => false,
                },
        decreases l.terms@.len() - i,
    {
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        match &l.terms[i].1 {
            VarData::Dim(d) => if *d >= n {
                return false;
            },
            VarData::Param(_) => {},
            _ => return false,
        }
        i += 1;
    }
    proof {
        reveal(of_coordinates);
        assert(l.den().stride_terms.len() == 0);
    }
    true
}

/// `turned_linear` as data.
fn turn_linear(l: &LinearData) -> (r: Option<LinearData>)
    ensures
        r matches Some(x) ==> of_coordinates(l.den(), 2) && x.den() == turned_linear(l.den()),
{
    if !check_of_coordinates(l, 2) {
        return None;
    }
    let mut r = copy_linear(l);
    assert(r.den().terms.len() == r.terms@.len() && l.den().terms.len() == l.terms@.len());
    assert(r.den().constant == r.constant && l.den().constant == l.constant);
    let mut i: usize = 0;
    while i < r.terms.len()
        invariant
            i <= r.terms@.len() && r.terms@.len() == l.terms@.len(),
            r.constant == l.constant && r.den().stride_terms == l.den().stride_terms,
            forall|k: int|
                0 <= k < i ==> (#[trigger] r.den().terms[k]) == request_fourth(l.den().terms[k]),
            forall|k: int|
                i <= k < l.terms@.len() ==> (#[trigger] r.den().terms[k]) == l.den().terms[k],
        decreases r.terms@.len() - i,
    {
        let ghost was = r;
        assert(was.den().terms[i as int] == l.den().terms[i as int]);
        assert(was.den().terms[i as int] == (
            was.terms@[i as int].0 as int,
            was.terms@[i as int].1.den(),
        ));
        let k = r.terms[i].0;
        let second = match &r.terms[i].1 {
            VarData::Dim(d) => *d == 1,
            _ => false,
        };
        if second {
            r.terms.set(i, (k, VarData::Dim(3)));
        }
        assert forall|j: int| 0 <= j < l.terms@.len() && j != i implies #[trigger] r.den().terms[j]
            == was.den().terms[j] by {
            assert(r.terms@[j] == was.terms@[j]);
        }
        i += 1;
    }
    assert(r.den().terms =~= turned_linear(l.den()).terms);
    Some(r)
}

/// `turned` as data.
fn turn_affine(a: &AffineData) -> (r: Option<AffineData>)
    ensures
        r matches Some(x) ==> affine_of_coordinates(a.den(), 2) && x.den() == turned(a.den()),
{
    let linear = turn_linear(&a.linear)?;
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() && words@.len() == i,
            forall|k: int|
                0 <= k < i ==> of_coordinates((#[trigger] a.den().words[k]).1.index, 2) && (
                    words@[k].0 as int,
                    words@[k].1.den(),
                ) == turned(a.den()).words[k],
        decreases a.words@.len() - i,
    {
        let w = &a.words[i].1;
        let index = turn_linear(&w.index)?;
        words.push((a.words[i].0, WordData { buffer: w.buffer, index, kind: w.kind }));
        proof {
            assert(a.den().words[i as int] == (
                a.words@[i as int].0 as int,
                a.words@[i as int].1.den(),
            ));
        }
        i += 1;
    }
    let r = AffineData { linear, words };
    proof {
        reveal(affine_of_coordinates);
        assert(r.den().words =~= turned(a.den()).words);
    }
    Some(r)
}

/// `count_guard` as data.
fn count_guard_data(w: &WordData) -> (r: AffineData)
    ensures
        r.den() == count_guard(w.den()),
{
    let r = AffineData {
        linear: one_coordinate_data(-1, -1, 1),
        words: vec![(1, WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind })],
    };
    proof {
        assert(r.den().words =~= count_guard(w.den()).words);
    }
    r
}

/// That `closed[t]` has a value for each token of the card, as data.
fn count_defined_data(rows: &LinearData, w: &WordData) -> (r: AssertData)
    ensures
        r.den() == (MemAssert::AllHold {
            rank: 1,
            bounds: seq![rows.den()],
            guards: seq![],
            conclusion: Affine { linear: linear_sum(0, seq![]), words: seq![(1, w.den())] },
        }),
{
    let conclusion = AffineData {
        linear: constant_data(0),
        words: vec![(1, WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind })],
    };
    let bounds = vec![copy_linear(rows)];
    let r = AssertData::AllHold { rank: 1, bounds, guards: Vec::new(), conclusion };
    proof {
        reveal(AssertData::den);
        assert(conclusion.den().words =~= seq![(1int, w.den())]);
        assert(linears_den(bounds@) =~= seq![rows.den()]);
        assert(affines_den(Seq::<AffineData>::empty()) =~= seq![]);
    }
    r
}

/// `without_count` as data.
fn without_count_data(e: &AffineData, at: usize) -> (r: Option<AffineData>)
    requires
        at < e.words@.len(),
    ensures
        r matches Some(x) ==> affine_of_coordinates(e.den(), 2) && x.den() == without_count(
            e.den(),
            at as int,
        ),
{
    let mut a = turn_affine(e)?;
    let ghost was = a;
    assert(a.den().words.len() == a.words@.len());
    let by = e.words[at].0;
    a.linear.constant = a.linear.constant.checked_add(by)?;
    a.linear.terms.push((by, VarData::Dim(1)));
    let _taken = a.words.remove(at);
    proof {
        let w = without_count(e.den(), at as int);
        assert(e.den().words[at as int].0 == by);
        assert(a.den().linear.terms =~= w.linear.terms);
        assert(a.den().linear.stride_terms =~= w.linear.stride_terms);
        assert(a.den().words =~= w.words);
    }
    Some(a)
}

/// The guards of `v` with the card's own count taken out by the fact `f` (`counted`); `defined`
/// says that the count has a value.
fn take_count_out(v: &ViewData, f: &AssertData, defined: &AssertData) -> (r: Option<
    Vec<AffineData>,
>)
    ensures
        r matches Some(gs) ==> counted(v.den(), affines_den(gs@), f.den(), defined.den()),
{
    if v.rank <= 3 || v.bounds.len() as u64 != v.rank || v.guards.len() <= 2 {
        return None;
    }
    let AssertData::AllHold { rank, bounds, guards, conclusion } = f else {
        return None;
    };
    if *rank != 2 || bounds.len() != 2 || guards.len() != 2 || !linear_eq(&bounds[0], &v.bounds[0])
        || !linear_eq(&bounds[1], &v.bounds[3]) || !check_of_coordinates(&v.bounds[0], 0)
        || !check_of_coordinates(&v.bounds[3], 0) || !affine_eq(
        &turn_affine(&guards[0])?,
        &v.guards[0],
    ) || !affine_eq(&turn_affine(&guards[1])?, &v.guards[1]) {
        return None;
    }
    let mut at: usize = 0;
    while at < conclusion.words.len()
        invariant
            at <= conclusion.words@.len(),
            v.rank > 3 && v.bounds@.len() == v.rank && v.guards@.len() > 2,
            *f == (AssertData::AllHold {
                rank: *rank,
                bounds: *bounds,
                guards: *guards,
                conclusion: *conclusion,
            }),
            *rank == 2 && bounds@.len() == 2 && guards@.len() == 2,
            bounds@[0].den() == v.bounds@[0].den() && bounds@[1].den() == v.bounds@[3].den(),
            of_coordinates(v.bounds@[0].den(), 0) && of_coordinates(v.bounds@[3].den(), 0),
            affine_of_coordinates(guards@[0].den(), 2) && affine_of_coordinates(
                guards@[1].den(),
                2,
            ),
            turned(guards@[0].den()) == v.guards@[0].den() && turned(guards@[1].den())
                == v.guards@[1].den(),
        decreases conclusion.words@.len() - at,
    {
        let (by, w) = &conclusion.words[at];
        if *by < 0 && check_of_coordinates(&w.index, 1) && affine_eq(
            &v.guards[2],
            &count_guard_data(w),
        ) && check_same_fact(defined, &count_defined_data(&v.bounds[0], w)) {
            let wider = without_count_data(conclusion, at)?;
            let mut gs = copy_affines(&v.guards);
            gs.set(2, wider);
            proof {
                reveal(counted);
                reveal(AssertData::den);
                reveal(ViewData::den);
                let (dv, e) = (v.den(), conclusion.den());
                assert(e.words[at as int] == (*by as int, w.den()));
                assert(dv.bounds[0] == v.bounds@[0].den() && dv.bounds[3] == v.bounds@[3].den());
                assert(linears_den(bounds@) =~= seq![dv.bounds[0], dv.bounds[3]]);
                assert(affines_den(guards@)[0] == guards@[0].den() && affines_den(guards@)[1]
                    == guards@[1].den());
                assert(dv.guards[0] == v.guards@[0].den() && dv.guards[1] == v.guards@[1].den()
                    && dv.guards[2] == v.guards@[2].den());
                assert(affines_den(gs@) =~= dv.guards.update(2, without_count(e, at as int)));
            }
            return Some(gs);
        }
        at += 1;
    }
    None
}

// ---------------------------------------------------------------- The search
/// The parameter alone that `a` is.
fn one_param(a: &LinearData) -> (r: Option<ParamIx>) {
    if a.constant != 0 || a.stride_terms.len() != 0 || a.terms.len() != 1 || a.terms[0].0 != 1 {
        return None;
    }
    match &a.terms[0].1 {
        VarData::Param(p) => Some(*p),
        _ => None,
    }
}

/// If `f` is the rows fact of a unit with `own` tokens from token `c` on: the step's parameter, and
/// whether it asks for a token.
fn rows_said(f: &AssertData, c: i64, own: ParamIx) -> (r: Option<(ParamIx, bool)>)
    requires
        c >= 0,
{
    let AssertData::AllHold { guards, conclusion, .. } = f else {
        return None;
    };
    if conclusion.linear.terms.len() != 2 {
        return None;
    }
    let step = match &conclusion.linear.terms[0].1 {
        VarData::Param(p) => *p,
        _ => return None,
    };
    let some = guards.len() != 0;
    if step.0 != own.0 && check_same_fact(
        f,
        &rows_fact_data(CardTokensData { c, own, step }, some),
    ) {
        Some((step, some))
    } else {
        None
    }
}

/// A fact that says which tokens of the step a GPU has, and who leaves it.
pub(crate) struct RowsLeft {
    /// Who leaves it.
    pub(crate) src: SrcData,
    /// The first unit behind that: 0 for a fact of the plan's entry.
    pub(crate) after: usize,
    /// The tokens.
    pub(crate) tokens: CardTokensData,
    /// Whether it asks for a token.
    pub(crate) some: bool,
}

/// The tokens that `f` speaks of, if it is the rows fact of any GPU, and whether it asks for a
/// token.
fn rows_of(f: &AssertData) -> (r: Option<(CardTokensData, bool)>)
    ensures
        r matches Some(x) ==> x.0.c >= 0,
{
    let AssertData::AllHold { conclusion, .. } = f else {
        return None;
    };
    let (k, ts) = (conclusion.linear.constant, &conclusion.linear.terms);
    if ts.len() != 2 || k > 0 || k == i64::MIN {
        return None;
    }
    let (c, own) = match &ts[1].1 {
        VarData::Param(p) => (-k, *p),
        _ => return None,
    };
    let (step, some) = rows_said(f, c, own)?;
    Some((CardTokensData { c, own, step }, some))
}

/// Adds each fact of `facts` that says which tokens a GPU has: those of the plan's entry, or with
/// `by` those that event `by.1` of unit `by.0` leaves. `after` is the first unit behind them.
fn add_rows_left(
    facts: &Vec<AssertData>,
    by: Option<(usize, usize)>,
    after: usize,
    out: &mut Vec<RowsLeft>,
    steps: &mut u64,
) {
    count(steps, facts.len() as u64);
    for i in 0..facts.len() {
        if let Some((tokens, some)) = rows_of(&facts[i]) {
            out.push(RowsLeft { src: left_by(by, i), after, tokens, some });
        }
    }
}

/// Fact `i` of the plan's entry, or with `by` of what event `by.1` of unit `by.0` leaves, as a
/// source.
fn left_by(by: Option<(usize, usize)>, i: usize) -> (r: SrcData) {
    match by {
        None => SrcData::Entry(i as u64),
        Some((x, j)) => SrcData::Post { unit: x as u64, event: j as u64, index: i as u64 },
    }
}

/// **Every fact of plan `q` that says which tokens of the step a GPU has**, in the plan's order.
/// None: no GPU has tokens of its own, and no unit has to be asked for them.
pub(crate) fn find_rows_left(d: &DeploymentData, q: usize, steps: &mut u64) -> (r: Vec<RowsLeft>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int),
{
    let p = &d.plans[q];
    let mut out: Vec<RowsLeft> = Vec::new();
    add_rows_left(&p.entry, None, 0, &mut out, steps);
    // The lengths are machine words, so the unit's number and the next one keep their size.
    let (n, m) = (p.units.len(), d.contracts.len());
    for x in 0..n
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int) && p == &d.plans@[q as int],
            n == p.units@.len() && m == d.contracts@.len(),
    {
        assert(p.units@[x as int].contract.0 < m) by {
            reveal(contracts_named);
        }
        let k = &d.contracts[p.units[x].contract.0 as usize];
        for j in 0..k.events.len()
            invariant
                x < n,
        {
            add_rows_left(&k.events[j].int_post, Some((x, j)), x + 1, &mut out, steps);
        }
    }
    out
}

/// The place of the fact `want` among `facts`.
fn find_same_fact(facts: &Vec<AssertData>, want: &AssertData, steps: &mut u64) -> (r: Option<
    usize,
>) {
    for i in 0..facts.len() {
        count(steps, 1);
        if check_same_fact(&facts[i], want) {
            return Some(i);
        }
    }
    None
}

/// **Who leaves the step's own fact `want` before unit `u`**, where the unit does not start with
/// it: a GPU's unit may ask it of its own tokens alone.
pub(crate) fn find_left_fact(
    d: &DeploymentData,
    q: usize,
    u: usize,
    want: &AssertData,
    steps: &mut u64,
) -> (r: Option<SrcData>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u <= d.plans@[q as int].units@.len(),
{
    let p = &d.plans[q];
    if let Some(i) = find_same_fact(&p.entry, want, steps) {
        return Some(left_by(None, i));
    }
    let m = d.contracts.len();
    for x in 0..u
        invariant
            q < d.plans@.len() && contracts_named(*d, q as int) && p == &d.plans@[q as int],
            u <= p.units@.len() && m == d.contracts@.len(),
    {
        assert(p.units@[x as int].contract.0 < m) by {
            reveal(contracts_named);
        }
        let k = &d.contracts[p.units[x].contract.0 as usize];
        for j in 0..k.events.len() {
            if let Some(i) = find_same_fact(&k.events[j].int_post, want, steps) {
                return Some(left_by(Some((x, j)), i));
            }
        }
    }
    None
}

/// **Which tokens of the step unit `u` has**, whether the fact that says so asks for a token, and
/// who leaves it. The number of the unit's items is a parameter of its own, and its first item is
/// token `c`. `None`: the unit has all of them, or nobody says that its tokens are tokens of the
/// step, and then its reads are asked as they stand.
pub fn find_card_tokens(
    d: &DeploymentData,
    q: usize,
    u: usize,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Option<(CardTokensData, bool, SrcData)>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u <= d.plans@[q as int].units@.len(),
    ensures
        r matches Some((x, _, _)) ==> x.c >= 0,
{
    let p = &d.plans[q];
    if u >= p.units.len() {
        return None;
    }
    assert(p.units@[u as int].contract.0 < d.contracts@.len()) by {
        reveal(contracts_named);
    }
    let x = &p.units[u];
    let k = &d.contracts[x.contract.0 as usize];
    let (own, c) = (one_param(&k.items.linear)?, x.binding.item_index.linear.constant);
    if k.items.words.len() != 0 || x.binding.item_index.words.len() != 0 || c < 0 {
        return None;
    }
    let mut j: usize = 0;
    while j < k.events.len() && j < x.int_srcs.len()
        invariant
            c >= 0,
        decreases k.events@.len() - j,
    {
        let (pre, srcs) = (&k.events[j].int_pre, &x.int_srcs[j].srcs);
        let mut i: usize = 0;
        while i < pre.len()
            invariant
                c >= 0,
            decreases pre@.len() - i,
        {
            count(steps, 1);
            if let Some((step, some)) = rows_said(&pre[i], c, own) {
                if let Some(s) = find_fact_source(pre, srcs, &pre[i]) {
                    return Some((CardTokensData { c, own, step }, some, s));
                }
            }
            i += 1;
        }
        j += 1;
    }
    let x = first_rows_left(spans, u, c, own, steps)?;
    Some((CardTokensData { c, own, step: x.tokens.step }, x.some, copy_source(&x.src)))
}

/// The word `closed[t]`, if the third guard of the read is `closed[t] - 1 - j`.
fn count_word(v: &ViewData) -> (r: Option<&WordData>) {
    if v.guards.len() != 5 || v.guards[2].words.len() != 1 {
        return None;
    }
    let w = &v.guards[2].words[0].1;
    if affine_eq(&v.guards[2], &count_guard_data(w)) {
        Some(w)
    } else {
        None
    }
}

/// The two facts of unit `u` by which its own count `w` is taken out of the read `v`.
fn find_count_facts(
    d: &DeploymentData,
    q: usize,
    u: usize,
    v: &ViewData,
    w: &WordData,
    steps: &mut u64,
) -> (r: Option<(SrcData, SrcData)>)
    requires
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
        v.bounds@.len() > 0,
{
    let x = &d.plans[q].units[u];
    assert(x.contract.0 < d.contracts@.len()) by {
        reveal(contracts_named);
    }
    let k = &d.contracts[x.contract.0 as usize];
    let defined = count_defined_data(&v.bounds[0], w);
    let mut j: usize = 0;
    while j < k.events.len() && j < x.int_srcs.len()
        decreases k.events@.len() - j,
    {
        let (pre, srcs) = (&k.events[j].int_pre, &x.int_srcs[j].srcs);
        if let Some(b) = find_fact_source(pre, srcs, &defined) {
            let mut i: usize = 0;
            while i < pre.len()
                decreases pre@.len() - i,
            {
                count(steps, 1);
                if take_count_out(v, &pre[i], &defined).is_some() {
                    return match find_fact_source(pre, srcs, &pre[i]) {
                        Some(a) => Some((a, b)),
                        None => None,
                    };
                }
                i += 1;
            }
        }
        j += 1;
    }
    None
}

// ---------------------------------------------------------------- The check
/// **A GPU's read of kept rows, said as the step's.** `None`: the unit has the step's tokens, or
/// the read is no read of kept rows of its tokens, and it is asked as it stands.
pub fn check_card_read(
    d: &DeploymentData,
    rd: &ReadAt,
    v: &ViewData,
    t: &TargetData,
    steps: &mut u64,
) -> (r: Result<Option<(ViewData, TargetData)>, Refusal>)
    requires
        rd.q < d.plans@.len(),
        contracts_named(*d, rd.q as int),
        spans_ok(*d, rd.q as int, *rd.spans),
        rd.c <= d.plans@[rd.q as int].units@.len(),
    ensures
        r matches Ok(Some((v2, t2))) ==> part_of_read(
            d.den(),
            rd.q as nat,
            rd.c as int,
            MemAssert::Stores { view: v2.den(), target: t2.den() },
            MemAssert::Stores { view: v.den(), target: t.den() },
        ),
{
    let (q, c, at) = (rd.q, rd.c, rd.at);
    if v.rank != 6 || v.bounds.len() != 6 || v.guards.len() < 5 {
        return Ok(None);
    }
    let Some((x, some, rows)) = find_card_tokens(d, q, c, rd.spans, steps) else {
        return Ok(None);
    };
    if !linear_eq(&v.bounds[0], &parameter_plus_data(x.own, 0)) || c >= d.plans[q].units.len() {
        return Ok(None);
    }
    count_view(steps, v);
    let mut facts: Vec<SrcData> = vec![rows];
    let counts = match count_word(v) {
        Some(w) => match find_count_facts(d, q, c, v, w, steps) {
            Some((a, b)) => {
                facts.push(a);
                facts.push(b);
                true
            },
            None => return Err(refuse_piece(q, at, CAUSE_CARD_COUNT, vec![x.c])),
        },
        None => false,
    };
    let (more, xs, _live) = check_facts(d, q, c, &facts, rd.spans, (at.0, at.1, 0), steps)?;
    if xs.len() != (if counts {
        3
    } else {
        1
    }) || !check_same_fact(&xs[0], &rows_fact_data(x, some)) {
        return Err(refuse_piece(q, at, CAUSE_CARD_READ, vec![x.c]));
    }
    let gs = if counts {
        match take_count_out(v, &xs[1], &xs[2]) {
            Some(gs) => gs,
            None => return Err(refuse_piece(q, at, CAUSE_CARD_COUNT, vec![x.c])),
        }
    } else {
        copy_affines(&v.guards)
    };
    let Some((v2, t2)) = say_as_step(v, t, &gs, x) else {
        return Err(refuse_piece(q, at, CAUSE_CARD_READ, vec![x.c]));
    };
    proof {
        let (r, r2) = ((v.den(), t.den()), (v2.den(), t2.den()));
        let fs = facts_of(more@);
        assert(fs.len() == xs@.len());
        assert(fs[0] == xs@[0].den());
        if counts {
            assert(fs[1] == xs@[1].den() && fs[2] == xs@[2].den());
        } else {
            assert(affines_den(v.guards@) == v.den().guards) by {
                reveal(ViewData::den);
            }
        }
        assert(card_read(r, r2, fs)) by {
            reveal(card_read);
            assert(said_as_step(r, affines_den(gs@), r2, x.den()) && rows_fact(x.den(), some)
                == fs[0]);
        }
        lemma_part_of_read(d.den(), q as nat, c as int, r, r2, more@);
    }
    Ok(Some((v2, t2)))
}

/// `all_tokens` as data.
pub fn all_tokens_data(x: &CardTokensData) -> (r: AffineData)
    ensures
        r.den() == all_tokens(x.den()),
{
    let r = AffineData { linear: parameter_plus_data(x.step, 0), words: Vec::new() };
    proof {
        assert(r.den().words =~= seq![]);
    }
    r
}

/// **Which tokens of the step unit `u` has** (`has_tokens`), where it has those of one GPU.
pub fn check_has_tokens(
    d: &DeploymentData,
    q: usize,
    u: usize,
    spans: &FactSpans,
    steps: &mut u64,
) -> (r: Option<CardTokensData>)
    requires
        spans_ok(*d, q as int, *spans),
        q < d.plans@.len() && contracts_named(*d, q as int) && u < d.plans@[q as int].units@.len(),
    ensures
        r matches Some(x) ==> has_tokens(d.den(), q as nat, u as int, x.den()),
{
    let (x, some, rows) = find_card_tokens(d, q, u, spans, steps)?;
    assert(d.plans@[q as int].units@[u as int].contract.0 < d.contracts@.len()) by {
        reveal(contracts_named);
    }
    // The length, a machine word, bounds a contract's number, so the cast keeps it.
    let n = d.contracts.len();
    assert(d.plans@[q as int].units@[u as int].contract.0 < n);
    let b = &d.plans[q].units[u].binding;
    let k = &d.contracts[d.plans[q].units[u].contract.0 as usize];
    let first = AffineData { linear: one_coordinate_data(x.c, 1, 0), words: Vec::new() };
    let all = AffineData { linear: parameter_plus_data(x.own, 0), words: Vec::new() };
    if !check_is_constant(&b.item_group, -2) || !affine_eq(&b.item_index, &first) || !affine_eq(
        &k.items,
        &all,
    ) {
        return None;
    }
    let facts: Vec<SrcData> = vec![rows];
    let (more, xs, _live) = check_facts(d, q, u, &facts, spans, (Some(u), 0, 0), steps).ok()?;
    if xs.len() != 1 || !check_same_fact(&xs[0], &rows_fact_data(x, some)) {
        return None;
    }
    proof {
        crate::values_src::lemma_unit_den(*d, q as nat, u as int);
        reveal(ContractData::den);
        reveal(has_tokens);
        assert(first.den().words =~= seq![] && all.den().words =~= seq![]);
        let fs = facts_of(more@);
        assert(fs.len() == 1 && fs[0] == xs@[0].den());
        assert(fs =~= seq![rows_fact(x.den(), some)]);
        let dd = d.den();
        let (k2, b2) = (
            contract_of(dd, q as nat, u as int),
            plan_unit(dd, q as nat, u as int).binding,
        );
        assert(b2.item_index == b.item_index.den());
        assert(k2.items == k.items.den());
        assert(all_live(more@, u as int) && facts_of(more@) == seq![rows_fact(x.den(), some)]);
    }
    Some(x)
}

} // verus!
