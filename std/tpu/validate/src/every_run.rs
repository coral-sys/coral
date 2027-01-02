//! **The same in every run**, however it rounds and with lost numbers too: what is made by moves,
//! by whole numbers of whole ones, and by comparing these.
//!
//! Each run has an `exact_twin`, which rounds nothing. A value that no line between it and the
//! arguments works out as a float is the same in a run and in its twin, at every point
//! ([`steady_values`]).
use crate::apart::operands::read_by;
use crate::never_lost::takes_one_of;
#[cfg(verus_keep_ghost)]
use crate::never_lost::{lemma_larger_is_steady, takes_one};
#[cfg(verus_keep_ghost)]
use crate::points::*;
use crate::rules::is_a_float;
use coral_tpu_program::lines::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::number_laws::lemma_bits_by_functions;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::steps::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_program::value::*;
use coral_tpu_program::order::is_ordered;
use coral_tpu_words::shapes::Element;
use crate::never_lost::is_held;
#[cfg(verus_keep_ghost)]
pub use crate::apart::keeps::exact_twin;
#[cfg(verus_keep_ghost)]
pub use crate::apart::keeps::is_steady;
use vstd::prelude::*;

verus! {

/// The line gives a whole number; or it hands a float on; or it writes one down that the type has
/// just so; or it casts to a wider type; or it takes the larger or the smaller of floats that no
/// run loses.
spec fn rounds_nothing(t: ProgramText, v: int) -> bool {
    let (line, e) = (t.values@[v].line, t.values@[v].element);
    &&& !(line is Part)
    &&& match line {
        _ if !is_float(e) => true,
        Line::Constant(n) => forall|f: Functions| holds(e, #[trigger] constant_by(f, n, e)),
        Line::Convert(x) => widens(t.values@[x as int].element, e) && is_float(
            t.values@[x as int].element,
        ),
        Line::Iota { .. } | Line::ChipIndex | Line::IsFinite(_) => false,
        Line::Binary(..) | Line::Reduce { .. } => takes_one(t, v),
        _ => !names_all(line),
    }
}

/// What a line is given is the same, if its operands are.
proof fn lemma_given_twin(t: ProgramText, s: RunInputs, v: int)
    requires
        ordered(t) && 0 <= v < t.values@.len() && !(t.values@[v].line is Part),
        forall|k: int|
            0 <= k < operands(t.values@[v].line).len() ==> is_steady(
                t,
                #[trigger] operands(t.values@[v].line)[k] as int,
            ),
    ensures
        given_to(t.values@, t.kernels@, s, v) == given_to(t.values@, t.kernels@, exact_twin(s), v),
{
    let o = exact_twin(s);
    let (f, g) = (given_to(t.values@, t.kernels@, s, v), given_to(t.values@, t.kernels@, o, v));
    reveal(ordered);
    reveal(line_of);
    assert(reads_back(t.values@, v));
    assert forall|k: int, c: int, i: Seq<int>| #[trigger] f(k, c, i) == g(k, c, i) by {
        let xs = operands(t.values@[v].line);
        if 0 <= k < xs.len() {
            lemma_given(t.values@, t.kernels@, s, v, k, c, i);
            lemma_given(t.values@, t.kernels@, o, v, k, c, i);
            let p = seq![c] + i;
            assert(p.skip(1) =~= i);
            reveal(is_steady);
            assert(val(t, s, xs[k] as int, p) == val(t, o, xs[k] as int, p));
        } else {
            reveal_with_fuel(given_to, 2);
            reveal_with_fuel(read, 2);
            assert(f(k, c, i) == read(t.values@, t.kernels@, s, v, k, c, i));
            assert(g(k, c, i) == read(t.values@, t.kernels@, o, v, k, c, i));
        }
    }
    assert(f =~= g);
}

/// What a line says hangs on the functions, and not on how the run rounds.
proof fn lemma_says_twin(t: ProgramText, s: RunInputs, v: int, p: Seq<int>)
    requires
        0 <= v < t.values@.len(),
        given_to(t.values@, t.kernels@, s, v) == given_to(t.values@, t.kernels@, exact_twin(s), v),
    ensures
        says(t, s, v, p) == says(t, exact_twin(s), v, p),
{
    let o = exact_twin(s);
    reveal(exact_twin);
    reveal(says);
    reveal(made);
    reveal(one);
    reveal(logarithm);
    let (c, i) = (p[0], p.skip(1));
    let xs = kinds_read(t.values@, v);
    let x = given_to(t.values@, t.kernels@, s, v)(0, c, i);
    lemma_bits_by_functions(s.meaning, o.meaning, x, xs[0].element, t.values@[v].element);
    reveal(kind_of);
}

/// **One line of operands that are steady.**
proof fn lemma_one_steady(t: ProgramText, v: int)
    requires
        ordered(t) && 0 <= v < t.values@.len() && rounds_nothing(t, v),
        forall|k: int|
            0 <= k < operands(t.values@[v].line).len() ==> is_steady(
                t,
                #[trigger] operands(t.values@[v].line)[k] as int,
            ),
    ensures
        is_steady(t, v),
{
    if takes_one(t, v) {
        lemma_larger_is_steady(t, v);
        return;
    }
    reveal(is_steady);
    assert forall|s: RunInputs, p: Seq<int>| #[trigger]
        val(t, s, v, p) == val(t, exact_twin(s), v, p) by {
        let (o, c, i) = (exact_twin(s), p[0], p.skip(1));
        let (line, e) = (t.values@[v].line, t.values@[v].element);
        lemma_given_twin(t, s, v);
        lemma_says_twin(t, s, v, p);
        lemma_value(t.values@, t.kernels@, s, v, c, i);
        lemma_value(t.values@, t.kernels@, o, v, c, i);
        reveal(says);
        reveal(line_of);
        reveal(kind_of);
        reveal(of_line);
        reveal(exact_twin);
        reveal(said);
        reveal(is_of_type);
        reveal(as_float);
        if is_float(e) {
            reveal(names_all);
            reveal(works_out);
            reveal(is_just_so);
            reveal(entering);
            if let Line::Constant(n) = line {
                reveal(made);
                reveal(holds);
                assert(holds(e, constant_by(s.meaning.of, n, e)));
            }
            if let Line::Convert(x) = line {
                reveal(made);
                reveal(operands);
                reveal(kinds_read);
                reveal(ordered);
                assert(reads_back(t.values@, v));
                lemma_before(t, v);
                lemma_given(t.values@, t.kernels@, s, v, 0, c, i);
                lemma_of_its_type(t.values@, t.kernels@, s, x as int, c, i);
                reveal(converted);
            }
        }
    }
}

fn is_wider(from: Element, to: Element) -> (r: bool)
    ensures
        r ==> widens(from, to),
{
    proof {
        reveal(widens);
    }
    match (from, to) {
        (Element::F8E4M3Fn, _)
        | (Element::Bf16, Element::Bf16 | Element::F32)
        | (Element::F16, Element::F16 | Element::F32)
        | (Element::F32, Element::F32) => true,
        _ => false,
    }
}

/// Whether the line of value `v` rounds nothing.
fn keeps_its_numbers(t: &ProgramText, v: usize) -> (r: bool)
    requires
        ordered(*t) && v < t.values@.len(),
    ensures
        r ==> rounds_nothing(*t, v as int),
{
    let e = t.values[v].element;
    proof {
        lemma_before(*t, v as int);
        reveal(names_all);
    }
    match &t.values[v].line {
        Line::Part { .. } => false,
        _ if !is_a_float(e) => true,
        Line::Constant(n) => is_held(*n, e),
        Line::Convert(x) => is_a_float(t.values[*x].element) && is_wider(t.values[*x].element, e),
        Line::Argument(_)
        | Line::Barrier(_)
        | Line::Reshape(_)
        | Line::Transpose { .. }
        | Line::Broadcast { .. }
        | Line::Slice { .. }
        | Line::Concatenate { .. }
        | Line::AllGather { .. }
        | Line::AllToAll { .. }
        | Line::TakeRows { .. }
        | Line::TakeAlong { .. }
        | Line::PutRows { .. }
        | Line::Sort { .. }
        | Line::Select(..) => true,
        Line::Binary(..) | Line::Reduce { .. } => takes_one_of(t, v),
        _ => false,
    }
}

/// **What is asked of a text once**: that it is in order, and which of its
/// values are the same in every run, and by which of them a line takes rows.
pub struct TextFacts {
    /// Of each value whether it is the same in every run.
    pub steady: Vec<bool>,
    /// Of each value whether a line takes its rows by it: no other one is such a list.
    pub lists: Vec<bool>,
}

/// The facts are this text's.
#[verifier::opaque]
pub open(crate) spec fn are_facts_of(f: TextFacts, t: ProgramText) -> bool {
    &&& ordered(t) && f.steady@.len() == t.values@.len()
    &&& forall|v: int| 0 <= v < f.steady@.len() && #[trigger] f.steady@[v] ==> is_steady(t, v)
    &&& are_its_lists(t, f.lists@)
}

/// Each value by which a line takes rows is marked.
#[verifier::opaque]
pub open spec fn are_its_lists(t: ProgramText, lists: Seq<bool>) -> bool {
    lists.len() == t.values@.len() && forall|v: int, u: int| #[trigger]
        is_a_place_list(t, v, u) && 0 <= u < lists.len() ==> lists[u]
}

/// **The facts of a text.** None for one that is not in order.
pub fn text_facts(t: &ProgramText) -> (r: Option<TextFacts>)
    ensures
        r matches Some(f) ==> are_facts_of(f, *t),
{
    let steady = steady_values(t)?;
    let lists = place_lists(t);
    proof {
        reveal(are_facts_of);
    }
    Some(TextFacts { steady, lists })
}

/// Every line was asked, so every such list is marked.
proof fn lemma_all_marked(t: ProgramText, lists: Seq<bool>)
    requires
        lists.len() == t.values@.len(),
        forall|w: int, u: int|
            0 <= w < t.values@.len() && #[trigger] is_a_place_list(t, w, u) && 0 <= u < lists.len()
                ==> lists[u],
    ensures
        are_its_lists(t, lists),
{
    reveal(are_its_lists);
    reveal(is_a_place_list);
}

/// Which values are lists by which rows are taken.
fn place_lists(t: &ProgramText) -> (r: Vec<bool>)
    ensures
        are_its_lists(*t, r@),
{
    let mut lists: Vec<bool> = vec![false; t.values.len()];
    let mut v = 0;
    while v < t.values.len()
        invariant
            v <= t.values@.len() && lists@.len() == t.values@.len(),
            forall|w: int, u: int|
                0 <= w < v && #[trigger] is_a_place_list(*t, w, u) && 0 <= u < lists@.len()
                    ==> lists@[u],
        decreases t.values@.len() - v,
    {
        proof {
            reveal(is_a_place_list);
        }
        if let Line::TakeRows { at, .. } = &t.values[v].line {
            if *at < lists.len() {
                lists.set(*at, true);
            }
        }
        v += 1;
    }
    proof {
        lemma_all_marked(*t, lists@);
    }
    lists
}

/// **Which values are the same in every run**, one answer for each.
pub fn steady_values(t: &ProgramText) -> (r: Option<Vec<bool>>)
    ensures
        r matches Some(all) ==> all@.len() == t.values@.len() && ordered(*t) && forall|v: int|
            0 <= v < all@.len() && #[trigger] all@[v] ==> is_steady(*t, v),
{
    if !is_ordered(t) {
        return None;
    }
    let mut all: Vec<bool> = Vec::new();
    while all.len() < t.values.len()
        invariant
            all@.len() <= t.values@.len() && ordered(*t),
            forall|v: int| 0 <= v < all@.len() && #[trigger] all@[v] ==> is_steady(*t, v),
        decreases t.values@.len() - all@.len(),
    {
        let v = all.len();
        let mut yes = keeps_its_numbers(t, v);
        let xs = read_by(&t.values[v].line);
        let mut k: usize = 0;
        while k < xs.len() && yes
            invariant
                k <= xs@.len() && xs@ == operands(t.values@[v as int].line),
                all@.len() == v,
                forall|u: int| 0 <= u < all@.len() && #[trigger] all@[u] ==> is_steady(*t, u),
                yes ==> rounds_nothing(*t, v as int),
                yes ==> forall|j: int| 0 <= j < k ==> is_steady(*t, #[trigger] xs@[j] as int),
            decreases xs@.len() - k,
        {
            yes = xs[k] < all.len() && all[xs[k]];
            k += 1;
        }
        proof {
            if yes {
                lemma_one_steady(*t, v as int);
            }
        }
        all.push(yes);
    }
    Some(all)
}

/// A take finds its rows by the numbers of value `u`.
#[verifier::opaque]
pub open spec fn is_a_place_list(t: ProgramText, v: int, u: int) -> bool {
    &&& 0 <= v < t.values@.len()
    &&& t.values@[v].line matches Line::TakeRows { x, at } && at == u
}

} // verus!
