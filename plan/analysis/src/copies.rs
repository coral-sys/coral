//! Copies of the plan's terms and facts, each with the meaning of its original.
#![allow(
    clippy::ptr_arg,
    reason = "the plan data holds a Vec, and its view is what the statements read"
)]
use crate::table_words::copy_linear;
use coral_plan_ir::data::*;
use vstd::prelude::*;
use vstd::view::View as _;

verus! {

/// A copy of the terms.
pub fn copy_linears(s: &Vec<LinearData>) -> (r: Vec<LinearData>)
    ensures
        linears_den(r@) == linears_den(s@),
{
    let mut r: Vec<LinearData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        r.push(copy_linear(&s[i]));
        i += 1;
    }
    proof {
        assert(linears_den(r@) =~= linears_den(s@));
    }
    r
}

/// A copy of the affine term (its index words included).
pub fn copy_affine(a: &AffineData) -> (r: AffineData)
    ensures
        r.den() == a.den(),
{
    let mut words: Vec<(i64, WordData)> = Vec::new();
    let mut i: usize = 0;
    while i < a.words.len()
        invariant
            i <= a.words@.len(),
            words@.len() == i,
            forall|k: int|
                0 <= k < i ==> (#[trigger] words@[k]).0 == a.words@[k].0 && words@[k].1.den()
                    == a.words@[k].1.den(),
        decreases a.words@.len() - i,
    {
        let w = &a.words[i].1;
        words.push(
            (
                a.words[i].0,
                WordData { buffer: w.buffer, index: copy_linear(&w.index), kind: w.kind },
            ),
        );
        i += 1;
    }
    let r = AffineData { linear: copy_linear(&a.linear), words };
    proof {
        assert(r.den().words =~= a.den().words);
    }
    r
}

/// A copy of the affine terms.
pub fn copy_affines(s: &Vec<AffineData>) -> (r: Vec<AffineData>)
    ensures
        affines_den(r@) == affines_den(s@),
        r@.len() == s@.len(),
        forall|k: int| 0 <= k < s@.len() ==> (#[trigger] r@[k]).den() == s@[k].den(),
{
    let mut r: Vec<AffineData> = Vec::new();
    let mut i: usize = 0;
    while i < s.len()
        invariant
            i <= s@.len(),
            r@.len() == i,
            forall|k: int| 0 <= k < i ==> (#[trigger] r@[k]).den() == s@[k].den(),
        decreases s@.len() - i,
    {
        r.push(copy_affine(&s[i]));
        i += 1;
    }
    proof {
        assert(affines_den(r@) =~= affines_den(s@));
    }
    r
}

fn copy_family(f: &FamilyData) -> (r: FamilyData)
    ensures
        r.den() == f.den(),
{
    FamilyData {
        rank: f.rank,
        bounds: copy_linears(&f.bounds),
        guards: copy_affines(&f.guards),
        value: copy_affine(&f.value),
    }
}

/// A copy of an integer fact; none of a `Stores`.
pub fn copy_fact(a: &AssertData) -> (r: Option<AssertData>)
    ensures
        r matches Some(b) ==> b.den() == a.den(),
{
    proof {
        reveal(AssertData::den);
    }
    match a {
        AssertData::Stores { .. } => None,
        AssertData::AllHold { rank, bounds, guards, conclusion } => Some(
            AssertData::AllHold {
                rank: *rank,
                bounds: copy_linears(bounds),
                guards: copy_affines(guards),
                conclusion: copy_affine(conclusion),
            },
        ),
        AssertData::Distinct { rank, bounds, guards, value } => Some(
            AssertData::Distinct {
                rank: *rank,
                bounds: copy_linears(bounds),
                guards: copy_affines(guards),
                value: copy_affine(value),
            },
        ),
        AssertData::Apart { left, right } => Some(
            AssertData::Apart { left: copy_family(left), right: copy_family(right) },
        ),
    }
}

} // verus!
