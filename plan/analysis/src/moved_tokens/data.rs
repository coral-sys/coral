//! The terms of `moved_tokens` as data: a read of one GPU's tokens said as the step's, and the fact
//! that its tokens are tokens of the step.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
#![allow(
    non_shorthand_field_patterns,
    reason = "Verus writes out the fields of a let-else pattern"
)]
#![allow(clippy::len_zero, reason = "Verus specifies Vec::len, not is_empty")]
#[cfg(verus_keep_ghost)]
use super::*;
use crate::table_words::copy_linear;
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::terms::{affine_eq, affines_eq, linear_eq, linears_eq};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Two terms and a fact
/// The term `c` plus the terms `ts`.
pub fn linear_data(c: i64, ts: Vec<(i64, VarData)>) -> (r: LinearData)
    ensures
        r.constant == c && r.terms@ == ts@ && r.stride_terms@.len() == 0,
{
    LinearData { constant: c, terms: ts, stride_terms: Vec::new() }
}

/// `k + p`.
pub fn parameter_plus_data(p: ParamIx, k: i64) -> (r: LinearData)
    ensures
        r.den() == parameter_plus(ParamId(p.0 as nat), k as int),
{
    let r = linear_data(k, vec![(1, VarData::Param(p))]);
    proof {
        assert(r.den().terms =~= seq![(1int, Var::Param(ParamId(p.0 as nat)))]);
        assert(r.den().stride_terms =~= seq![]);
    }
    r
}

/// Two `AllHold` facts denote one fact.
pub fn check_same_fact(a: &AssertData, b: &AssertData) -> (r: bool)
    ensures
        r ==> a.den() == b.den(),
{
    proof {
        reveal(AssertData::den);
    }
    match (a, b) {
        (
            AssertData::AllHold { rank: r1, bounds: b1, guards: g1, conclusion: c1 },
            AssertData::AllHold { rank: r2, bounds: b2, guards: g2, conclusion: c2 },
        ) => *r1 == *r2 && linears_eq(b1, b2) && affines_eq(g1, g2) && affine_eq(c1, c2),
        _ => false,
    }
}

// ---------------------------------------------------------------- The moved terms, as data
/// How often `l` counts the token; `None` where it counts it by blocks or strides.
pub fn find_token_factor(l: &LinearData) -> (r: Option<i64>)
    ensures
        r matches Some(f) ==> counts_plainly(l.den()) && f == token_factor(
            l.den().terms,
            l.den().terms.len(),
        ),
{
    let mut f: i64 = 0;
    proof {
        reveal_with_fuel(token_factor, 1);
    }
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            f == token_factor(l.den().terms, i as nat),
            forall|k: int|
                0 <= k < i ==> !((#[trigger] l.den().terms[k]).1 is ItemDiv) && !(
                l.den().terms[k].1 is ItemMod),
        decreases l.terms@.len() - i,
    {
        assert(l.den().terms[i as int] == (
            l.terms@[i as int].0 as int,
            l.terms@[i as int].1.den(),
        ));
        proof {
            reveal_with_fuel(token_factor, 2);
        }
        match &l.terms[i].1 {
            VarData::ItemDiv(_) => return None,
            VarData::ItemMod(_) => return None,
            VarData::Dim(d) => if *d == 0 {
                assert(l.den().terms[i as int].1 == Var::Dim(DimId(0)));
                f = f.checked_add(l.terms[i].0)?;
            },
            VarData::Param(_) => {},
        }
        assert(token_factor(l.den().terms, (i + 1) as nat) == f);
        i += 1;
    }
    let mut j: usize = 0;
    while j < l.stride_terms.len()
        invariant
            j <= l.stride_terms@.len(),
            forall|k: int| 0 <= k < j ==> (#[trigger] l.den().stride_terms[k]).0 != DimId(0),
        decreases l.stride_terms@.len() - j,
    {
        if l.stride_terms[j].0 == 0 {
            return None;
        }
        j += 1;
    }
    proof {
        reveal(counts_plainly);
    }
    Some(f)
}

/// `moved_linear` as data.
pub fn move_linear(l: &LinearData, c: i64) -> (r: Option<LinearData>)
    ensures
        r matches Some(x) ==> counts_plainly(l.den()) && x.den() == moved_linear(l.den(), c as int),
{
    let f = find_token_factor(l)?;
    let k = l.constant.checked_sub(c.checked_mul(f)?)?;
    let y = copy_linear(l);
    Some(LinearData { constant: k, terms: y.terms, stride_terms: y.stride_terms })
}

/// `moved_affine` as data.
pub fn move_affine(a: &AffineData, c: i64) -> (r: Option<AffineData>)
    ensures
        r matches Some(x) ==> affine_counts_plainly(a.den()) && x.den() == moved_affine(
            a.den(),
            c as int,
        ),
{
    let linear = move_linear(&a.linear, c)?;
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len() && words@.len() == i,
            forall|k: int|
                0 <= k < i ==> counts_plainly((#[trigger] a.den().words[k]).1.index) && (
                    words@[k].0 as int,
                    words@[k].1.den(),
                ) == moved_word(a.den().words[k], c as int),
        decreases a.words@.len() - i,
    {
        let w = &a.words[i].1;
        let index = move_linear(&w.index, c)?;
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
        reveal(affine_counts_plainly);
        assert(r.den().words =~= moved_affine(a.den(), c as int).words);
    }
    Some(r)
}

/// `moved_affine` of each.
pub fn move_affines(s: &Vec<AffineData>, c: i64) -> (r: Option<Vec<AffineData>>)
    ensures
        r matches Some(x) ==> affines_den(x@) == Seq::new(
            s@.len(),
            |k: int| moved_affine(affines_den(s@)[k], c as int),
        ) && forall|k: int|
            0 <= k < s@.len() ==> affine_counts_plainly(#[trigger] affines_den(s@)[k]),
{
    let mut r: Vec<AffineData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len() && r@.len() == i,
            forall|k: int|
                0 <= k < i ==> affine_counts_plainly(#[trigger] affines_den(s@)[k]) && r@[k].den()
                    == moved_affine(affines_den(s@)[k], c as int),
        decreases s@.len() - i,
    {
        let x = move_affine(&s[i], c)?;
        r.push(x);
        assert(affines_den(s@)[i as int] == s@[i as int].den());
        i += 1;
    }
    proof {
        assert(affines_den(r@) =~= Seq::new(
            s@.len(),
            |k: int| moved_affine(affines_den(s@)[k], c as int),
        ));
    }
    Some(r)
}

/// `moved_cell` of each.
pub fn move_cells(s: &Vec<CellData>, c: i64) -> (r: Option<Vec<CellData>>)
    ensures
        r matches Some(x) ==> cells_den(x@) == Seq::new(
            s@.len(),
            |k: int| moved_cell(cells_den(s@)[k], c as int),
        ) && forall|k: int|
            0 <= k < s@.len() ==> affine_counts_plainly((#[trigger] cells_den(s@)[k]).offset),
{
    let mut r: Vec<CellData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len() && r@.len() == i,
            forall|k: int|
                0 <= k < i ==> affine_counts_plainly((#[trigger] cells_den(s@)[k]).offset)
                    && r@[k].den() == moved_cell(cells_den(s@)[k], c as int),
        decreases s@.len() - i,
    {
        let offset = move_affine(&s[i].offset, c)?;
        r.push(CellData { buffer: s[i].buffer, offset, width: s[i].width });
        assert(cells_den(s@)[i as int] == s@[i as int].den());
        i += 1;
    }
    proof {
        assert(cells_den(r@) =~= Seq::new(
            s@.len(),
            |k: int| moved_cell(cells_den(s@)[k], c as int),
        ));
    }
    Some(r)
}

/// The pin with its guards moved. No rule of a value reads it.
pub fn move_pin(p: &Option<PinData>, c: i64) -> (r: Option<Option<PinData>>) {
    match p {
        None => Some(None),
        Some(p) => {
            let guards = move_affines(&p.guards, c)?;
            Some(Some(PinData { guards, count: copy_linear(&p.count) }))
        },
    }
}

/// `v`'s bounds with the step's tokens for the card's.
pub fn step_bounds(b: &Vec<LinearData>, own: ParamIx, step: ParamIx) -> (r: Option<Vec<LinearData>>)
    ensures
        r matches Some(x) ==> b@.len() > 0 && linears_den(b@)[0] == parameter_plus(
            ParamId(own.0 as nat),
            0,
        ) && linears_den(x@) == linears_den(b@).update(0, parameter_plus(ParamId(step.0 as nat), 0))
            && forall|k: int| 1 <= k < b@.len() ==> counts_no_token(#[trigger] linears_den(b@)[k]),
{
    if b.len() == 0 || !linear_eq(&b[0], &parameter_plus_data(own, 0)) {
        return None;
    }
    assert(linears_den(b@)[0] == b@[0].den());
    let mut r: Vec<LinearData> = Vec::new();
    r.push(parameter_plus_data(step, 0));
    let mut i: usize = 1;
    while i < b.len()
        invariant
            1 <= i <= b@.len() && r@.len() == i,
            r@[0].den() == parameter_plus(ParamId(step.0 as nat), 0),
            forall|k: int|
                1 <= k < i ==> counts_no_token(#[trigger] linears_den(b@)[k]) && r@[k].den()
                    == linears_den(b@)[k],
        decreases b@.len() - i,
    {
        if find_token_factor(&b[i])? != 0 {
            return None;
        }
        r.push(copy_linear(&b[i]));
        assert(linears_den(b@)[i as int] == b@[i as int].den());
        i += 1;
    }
    proof {
        assert(linears_den(r@) =~= linears_den(b@).update(
            0,
            parameter_plus(ParamId(step.0 as nat), 0),
        ));
    }
    Some(r)
}

/// Which tokens of the step a unit has, as data (`CardTokens`).
#[derive(Clone, Copy)]
pub struct CardTokensData {
    /// The first token.
    pub c: i64,
    /// The parameter that says how many the unit has.
    pub own: ParamIx,
    /// The parameter that says how many the step has.
    pub step: ParamIx,
}

impl CardTokensData {
    /// The core's words for it.
    // verus-lint: allow(no-new-open-spec): den is the meaning of the data
    pub open spec fn den(self) -> CardTokens {
        CardTokens {
            c: self.c as int,
            own: ParamId(self.own.0 as nat),
            step: ParamId(self.step.0 as nat),
        }
    }
}

/// `said_as_step` as data: the read `(v, t)`, with the guards `gs`, over the step's tokens.
pub fn say_as_step(v: &ViewData, t: &TargetData, gs: &Vec<AffineData>, x: CardTokensData) -> (r:
    Option<(ViewData, TargetData)>)
    ensures
        r matches Some((v2, t2)) ==> said_as_step(
            (v.den(), t.den()),
            affines_den(gs@),
            (v2.den(), t2.den()),
            x.den(),
        ),
{
    if x.c < 0 || v.rank == 0 || v.bounds.len() as u64 != v.rank || gs.len() != v.guards.len() {
        return None;
    }
    let v2 = ViewData {
        rank: v.rank,
        bounds: step_bounds(&v.bounds, x.own, x.step)?,
        guards: move_affines(gs, x.c)?,
        cells: move_cells(&v.cells, x.c)?,
        write_units: move_cells(&v.write_units, x.c)?,
        codec: v.codec,
        lane: move_linear(&v.lane, x.c)?,
    };
    let t2 = TargetData {
        node: NodeIdData { base: NodeIx(t.node.base.0), sub: t.node.sub },
        group: move_affine(&t.group, x.c)?,
        index: move_affine(&t.index, x.c)?,
        element: move_affine(&t.element, x.c)?,
        pin: move_pin(&t.pin, x.c)?,
    };
    proof {
        reveal(said_as_step);
        reveal(ViewData::den);
    }
    Some((v2, t2))
}

/// `rows_fact` as data.
pub fn rows_fact_data(x: CardTokensData, some: bool) -> (r: AssertData)
    requires
        x.c >= 0,
    ensures
        r.den() == rows_fact(x.den(), some),
{
    let mut guards: Vec<AffineData> = Vec::new();
    if some {
        guards.push(AffineData { linear: parameter_plus_data(x.own, -1), words: Vec::new() });
    }
    let conclusion = AffineData {
        linear: linear_data(-x.c, vec![(1, VarData::Param(x.step)), (-1, VarData::Param(x.own))]),
        words: Vec::new(),
    };
    let r = AssertData::AllHold { rank: 0, bounds: Vec::new(), guards, conclusion };
    proof {
        reveal(rows_fact);
        reveal(AssertData::den);
        let y = x.den();
        assert(conclusion.den().linear.terms =~= seq![
            (1int, Var::Param(y.step)),
            (-1int, Var::Param(y.own)),
        ]);
        assert(conclusion.den().linear.stride_terms =~= seq![]);
        assert(conclusion.den().words =~= seq![]);
        assert(linears_den(Seq::<LinearData>::empty()) =~= seq![]);
        if some {
            assert(guards@[0].den().words =~= seq![]);
            assert(affines_den(guards@) =~= seq![
                Affine { linear: parameter_plus(y.own, -1), words: seq![] },
            ]);
        } else {
            assert(affines_den(guards@) =~= seq![]);
        }
    }
    r
}

/// `fact_as_step` as data. `None`: the fact is not about each token of the card.
pub fn say_fact(f: &AssertData, x: CardTokensData) -> (r: Option<AssertData>)
    ensures
        r matches Some(f2) ==> fact_as_step(f.den(), f2.den(), x.den()),
{
    let AssertData::AllHold { rank, bounds, guards, conclusion } = f else {
        return None;
    };
    if x.c < 0 || *rank == 0 || bounds.len() as u64 != *rank {
        return None;
    }
    let f2 = AssertData::AllHold {
        rank: *rank,
        bounds: step_bounds(bounds, x.own, x.step)?,
        guards: move_affines(guards, x.c)?,
        conclusion: move_affine(conclusion, x.c)?,
    };
    proof {
        reveal(fact_as_step);
        reveal(AssertData::den);
    }
    Some(f2)
}

} // verus!
