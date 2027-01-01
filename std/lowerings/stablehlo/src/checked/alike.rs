//! **Whether a compiled file of this module has a run** ([`check_runs`]) that keeps what the module
//! means: each step is asked for what [`crate::proofs::fitting`] needs of it.
//!
//! The check of a text asks it of the text's own lines ([`crate::checked::unit::text`]), so what is
//! believed of a file and its lines is said of runs that are there. No start asks it.
use crate::builder::{finished::NotedModule, same_element};
use crate::ir::{Element, Instruction, Module, Operation, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::text::types_made;
#[cfg(verus_keep_ghost)]
use crate::proofs::{a_run::has_runs, fitting::*, module::specs};
use vstd::prelude::*;

verus! {

/// The elements of these types.
pub(crate) open spec fn elements_of(xs: Seq<Ty>) -> Seq<Element> {
    xs.map_values(|t: Ty| t.element)
}

/// The operands' element types, in order; none where one names no value, or where one is the chip's
/// own number and the step does not convert.
fn operands_of(s: &Instruction, kinds: &[Element], own: &[bool]) -> (r: Option<Vec<Element>>)
    requires
        own@.len() == kinds@.len(),
    ensures
        r matches Some(xs) ==> {
            &&& xs@.len() == s.operands@.len()
            &&& forall|j: int|
                0 <= j < s.operands@.len() ==> (#[trigger] s.operands@[j]).0 < kinds@.len()
                    && xs@[j] == kinds@[s.operands@[j].0 as int] && (s.op is Convert
                    || !own@[s.operands@[j].0 as int])
        },
{
    let converts = matches!(s.op, Operation::Convert);
    let mut xs: Vec<Element> = Vec::new();
    let mut j: usize = 0;
    while j < s.operands.len()
        invariant
            j <= s.operands@.len() && xs@.len() == j && own@.len() == kinds@.len(),
            converts == (s.op is Convert),
            forall|h: int|
                0 <= h < j ==> (#[trigger] s.operands@[h]).0 < kinds@.len() && xs@[h]
                    == kinds@[s.operands@[h].0 as int] && (s.op is Convert
                    || !own@[s.operands@[h].0 as int]),
        decreases s.operands@.len() - j,
    {
        let v = s.operands[j].0 as usize;
        if v >= kinds.len() || (own[v] && !converts) {
            return None;
        }
        xs.push(kinds[v]);
        j += 1;
    }
    Some(xs)
}

/// Whether result `k`, of type `to` and so of elements `e`, is as `is_alike` asks of a step that
/// reads values of the types `ts`.
fn check_alike(
    op: &Operation,
    xs: &[Element],
    k: usize,
    e: Element,
    Ghost(ts): Ghost<Seq<Ty>>,
    Ghost(to): Ghost<Ty>,
) -> (r: bool)
    requires
        elements_of(ts) == xs@ && to.element == e,
    ensures
        r ==> is_alike(*op, ts, k as int, to),
{
    proof {
        assert(ts.len() == xs@.len());
        assert forall|j: int| 0 <= j < ts.len() implies (#[trigger] ts[j]).element == xs@[j] by {
            assert(elements_of(ts)[j] == ts[j].element);
        }
    }
    let (n, float) = (xs.len(), crate::ir::is_float(e));
    let first = n > 0 && same_element(xs[0], e);
    match op {
        Operation::Constant(_) | Operation::Iota { .. } | Operation::ChipIndex => true,
        Operation::Luck => float,
        Operation::RankKey { .. } => n > 1,
        Operation::Front { .. } => true,
        Operation::Convert
        | Operation::BitcastConvert
        | Operation::Compare(_)
        | Operation::IsNone => n > 0,
        Operation::Unary(_)
        | Operation::Clamp { .. }
        | Operation::Reshape
        | Operation::Barrier
        | Operation::Transpose { .. }
        | Operation::BroadcastInDim { .. }
        | Operation::Slice { .. }
        | Operation::Reduce { .. }
        | Operation::AllReduce { .. }
        | Operation::AllGather(_)
        | Operation::AllToAll { .. } => first,
        Operation::Binary(_) => first && n > 1 && same_element(xs[1], e),
        Operation::DotGeneral { .. } => n > 1,
        Operation::TakeRows | Operation::TakeAlong => first && n > 1,
        Operation::Select => n > 2 && same_element(xs[1], e) && same_element(xs[2], e),
        Operation::PutRows | Operation::PutRowsAllDiffer => first && n > 2 && same_element(
            xs[2],
            e,
        ),
        Operation::Concatenate { .. } => all_are(xs, e),
        Operation::SortDescending => k < n && same_element(xs[k], e),
        Operation::Call { .. } => float || same_element(e, type_left(xs, k, Ghost(ts))),
    }
}

/// The type of the integers that a pinned kernel leaves as its result `k`.
fn type_left(xs: &[Element], k: usize, Ghost(ts): Ghost<Seq<Ty>>) -> (r: Element)
    requires
        elements_of(ts) == xs@,
    ensures
        r == left_as(ts, k as int),
{
    assert(ts.len() == xs@.len());
    if xs.len() == 12 && k == 0 {
        assert(elements_of(ts)[3] == ts[3].element);
        xs[3]
    } else if xs.len() == 12 && k == 1 {
        assert(elements_of(ts)[4] == ts[4].element);
        xs[4]
    } else {
        Element::U16
    }
}

/// Whether all are.
fn all_are(xs: &[Element], e: Element) -> (r: bool)
    ensures
        r ==> forall|j: int| 0 <= j < xs@.len() ==> #[trigger] xs@[j] == e,
{
    let mut j: usize = 0;
    while j < xs.len()
        invariant
            j <= xs@.len(),
            forall|h: int| 0 <= h < j ==> #[trigger] xs@[h] == e,
        decreases xs@.len() - j,
    {
        if !same_element(xs[j], e) {
            return false;
        }
        j += 1;
    }
    true
}

/// Whether one step is, whose operands are of these elements; and its results join the lists.
fn check_step(
    s: &Instruction,
    kinds: &mut Vec<Element>,
    own: &mut Vec<bool>,
    Ghost(before): Ghost<Seq<Ty>>,
) -> (r: bool)
    requires
        old(own)@.len() == old(kinds)@.len() && elements_of(before) == old(kinds)@,
    ensures
        r ==> {
            &&& step_alike(before, old(own)@, *s)
            &&& final(kinds)@ == elements_of(before + specs(s.results@))
            &&& final(own)@ == old(own)@ + Seq::new(s.results@.len(), |k: int| s.op is ChipIndex)
        },
{
    let Some(xs) = operands_of(s, kinds.as_slice(), own.as_slice()) else {
        return false;
    };
    let chip = matches!(s.op, Operation::ChipIndex);
    let ghost ts = Seq::new(s.operands@.len(), |j: int| before[s.operands@[j].0 as int]);
    proof {
        assert(elements_of(ts) =~= xs@) by {
            assert forall|j: int| 0 <= j < ts.len() implies ts[j].element == #[trigger] xs@[j] by {
                let v = s.operands@[j].0 as int;
                assert(v < kinds@.len() && elements_of(before)[v] == before[v].element);
            }
        }
    }
    let mut k: usize = 0;
    while k < s.results.len()
        invariant
            k <= s.results@.len() && chip == (s.op is ChipIndex) && elements_of(ts) == xs@,
            elements_of(before) == old(kinds)@,
            kinds@ == elements_of(before + specs(s.results@.take(k as int))),
            own@ == old(own)@ + Seq::new(k as nat, |h: int| s.op is ChipIndex),
            forall|h: int| 0 <= h < k ==> is_alike(s.op, ts, h, (#[trigger] s.results@[h]).spec()),
        decreases s.results@.len() - k,
    {
        let e = s.results[k].element;
        if !check_alike(&s.op, xs.as_slice(), k, e, Ghost(ts), Ghost(s.results@[k as int].spec())) {
            return false;
        }
        let ghost (was, had) = (kinds@, own@);
        kinds.push(e);
        own.push(chip);
        proof {
            assert(is_alike(s.op, ts, k as int, s.results@[k as int].spec()));
            assert(kinds@ =~= elements_of(before + specs(s.results@.take(k + 1))));
            assert(own@ =~= old(own)@ + Seq::new((k + 1) as nat, |h: int| s.op is ChipIndex));
        }
        k += 1;
    }
    proof {
        assert(s.results@.take(k as int) =~= s.results@);
    }
    true
}

/// **Whether a file of this module has runs** (`has_runs`): each step is of the types that it
/// gives, and neither a step but a conversion nor a result has the chip's own number.
pub fn check_runs(made: &NotedModule) -> (r: bool)
    ensures
        r ==> has_runs(made.it()) && made.it().right(),
{
    // Whoever has the types has it that the module is a finished one.
    let _ = made.types();
    are_alike(made.module())
}

/// The same of any module, also of one whose abbreviations are written out.
pub(crate) fn are_alike(m: &Module) -> (r: bool)
    ensures
        r ==> has_runs(*m),
{
    let mut kinds: Vec<Element> = Vec::new();
    let mut own: Vec<bool> = Vec::new();
    let ghost inputs = specs(m.inputs@);
    let mut i: usize = 0;
    while i < m.inputs.len()
        invariant
            i <= m.inputs@.len() && inputs == specs(m.inputs@),
            kinds@ == elements_of(inputs.take(i as int)),
            own@ == Seq::new(i as nat, |h: int| false),
        decreases m.inputs@.len() - i,
    {
        kinds.push(m.inputs[i].element);
        own.push(false);
        i += 1;
        proof {
            assert(kinds@ =~= elements_of(inputs.take(i as int)));
            assert(own@ =~= Seq::new(i as nat, |h: int| false));
        }
    }
    let mut s: usize = 0;
    proof {
        assert(inputs.take(i as int) =~= inputs);
        assert(m.steps@.take(0) =~= Seq::<Instruction>::empty());
        assert(own@ =~= chips_own(inputs.len(), m.steps@.take(0)));
    }
    while s < m.steps.len()
        invariant
            s <= m.steps@.len() && inputs == specs(m.inputs@) && own@.len() == kinds@.len(),
            kinds@ == elements_of(types_made(inputs, m.steps@.take(s as int))),
            own@ == chips_own(inputs.len(), m.steps@.take(s as int)),
            all_alike(inputs, m.steps@.take(s as int)),
        decreases m.steps@.len() - s,
    {
        let ghost (front, next) = (m.steps@.take(s as int), m.steps@.take(s + 1));
        if !check_step(&m.steps[s], &mut kinds, &mut own, Ghost(types_made(inputs, front))) {
            return false;
        }
        proof {
            assert(next.drop_last() =~= front && next.last() == m.steps@[s as int]);
        }
        s += 1;
    }
    proof {
        assert(m.steps@.take(s as int) =~= m.steps@);
    }
    let mut o: usize = 0;
    while o < m.outputs.len()
        invariant
            o <= m.outputs@.len() && own@.len() == kinds@.len(),
            forall|h: int|
                0 <= h < o ==> (#[trigger] m.outputs@[h]).0 < own@.len()
                    && !own@[m.outputs@[h].0 as int],
        decreases m.outputs@.len() - o,
    {
        let v = m.outputs[o].0 as usize;
        if v >= own.len() || own[v] {
            return false;
        }
        o += 1;
    }
    proof {
        crate::proofs::a_run::lemma_has_runs(*m);
    }
    true
}

} // verus!
