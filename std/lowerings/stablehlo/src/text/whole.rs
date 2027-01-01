//! **A module as the characters behind its head, in checked code** (`Module::characters`): a line a
//! step, with the names and the types of the values so far carried along.
#![allow(
    clippy::single_char_add_str,
    reason = "the statement adds it as a text, `+ \"(\"@`, and the proof says it in the same words"
)]
use super::lists::*;
use super::numbers::{decimal_of_place, put_decimal};
use super::operation::*;
use crate::builder::{all_copied, copied};
use crate::ir::{Element, Fold, Module, Operation, Type, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::{Instruction, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
#[cfg(verus_keep_ghost)]
use crate::proofs::text::{cut::*, lines::types_at};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::string::{is_ascii, is_ascii_spec_bytes};

verus! {

/// The types and the names of the values that `of` names; `None` if there is one that is not there.
fn read_of(of: &[Val], types: &[Type], names: &[String]) -> (r: Option<(Vec<Type>, Vec<String>)>)
    requires
        types@.len() == names@.len(),
    ensures
        r matches Some((xs, given)) ==> {
            &&& specs(xs@) == picked(specs(types@), of@)
            &&& views(given@) == picked(views(names@), of@)
            &&& forall|j: int| 0 <= j < of@.len() ==> (#[trigger] of@[j]).0 < types@.len()
        },
{
    let mut xs: Vec<Type> = Vec::new();
    let mut given: Vec<String> = Vec::new();
    let mut j: usize = 0;
    while j < of.len()
        invariant
            j <= of@.len(),
            types@.len() == names@.len(),
            xs@.len() == j && given@.len() == j,
            forall|i: int| 0 <= i < j ==> (#[trigger] of@[i]).0 < types@.len(),
            forall|i: int|
                0 <= i < j ==> (#[trigger] xs@[i]).spec() == types@[of@[i].0 as int].spec(),
            forall|i: int| 0 <= i < j ==> (#[trigger] given@[i])@ == names@[of@[i].0 as int]@,
        decreases of@.len() - j,
    {
        let v = of[j].0 as usize;
        if v >= types.len() {
            return None;
        }
        xs.push(copied(&types[v]));
        given.push(again(names[v].as_str()));
        j += 1;
    }
    proof {
        assert(specs(xs@) =~= picked(specs(types@), of@));
        assert(views(given@) =~= picked(views(names@), of@));
    }
    Some((xs, given))
}

/// Adds a reduction's first line, of the number that it starts from.
fn put_start(out: &mut String, n: &str, f: crate::ir::Fold, e: crate::ir::Element)
    ensures
        final(out)@ == old(out)@ + ("  %i"@ + n@ + " = \"stablehlo.constant\"() <{value = dense<"@
            + neutral_text(f, e) + "> : "@ + one_text(e) + "}> : () -> "@ + one_text(e) + "\n"@),
{
    proof {
        reveal(neutral_text);
    }
    let ghost was = out@;
    out.push_str("  %i");
    out.push_str(n);
    out.push_str(" = \"stablehlo.constant\"() <{value = dense<");
    out.push_str(neutral(f, e));
    out.push_str("> : ");
    put_one(out, e);
    out.push_str("}> : () -> ");
    put_one(out, e);
    out.push_str("\n");
    proof {
        lemma_added_6(
            was,
            "  %i"@,
            n@,
            " = \"stablehlo.constant\"() <{value = dense<"@,
            neutral_text(f, e),
            "> : "@,
            one_text(e),
        );
        let front = "  %i"@ + n@ + " = \"stablehlo.constant\"() <{value = dense<"@ + neutral_text(
            f,
            e,
        ) + "> : "@ + one_text(e);
        lemma_added_4(was, front, "}> : () -> "@, one_text(e), "\n"@);
    }
}

/// What a line has beside its number: the operation, what it reads and the types of all.
struct LineOf {
    /// The operation.
    op: LineStrings,
    /// The names of what it reads.
    reads: Vec<String>,
    /// Their types.
    takes: Vec<String>,
}

/// How many results, where it is not one.
spec fn many_said(many: nat) -> Seq<char> {
    if many == 1 {
        ""@
    } else {
        ":"@ + decimal(many)
    }
}

/// The attributes with their signs, if there are any.
spec fn attributes_said(s: Seq<char>) -> Seq<char> {
    if s.len() == 0 {
        ""@
    } else {
        " <{"@ + s + "}>"@
    }
}

/// The region, if there is one.
spec fn region_said(s: Seq<char>) -> Seq<char> {
    if s.len() == 0 {
        ""@
    } else {
        " "@ + s
    }
}

/// The types of the results.
spec fn results_said(to: Seq<Ty>) -> Seq<char> {
    if to.len() == 1 {
        type_text(to[0])
    } else {
        "("@ + types_text(to) + ")"@
    }
}

/// Adds how many results.
fn put_many(out: &mut String, many: usize)
    ensures
        final(out)@ == old(out)@ + many_said(many as nat),
{
    let ghost was = out@;
    proof {
        lemma_nothing_behind(was);
        lemma_joined(was, ":"@, decimal(many as nat));
    }
    if many != 1 {
        out.push_str(":");
        put_decimal(out, many as u64);
    }
}

/// Adds the attributes, if there are any.
fn put_attributes(out: &mut String, s: &str)
    ensures
        final(out)@ == old(out)@ + attributes_said(s@),
{
    let ghost was = out@;
    proof {
        lemma_nothing_behind(was);
        lemma_added_3(was, " <{"@, s@, "}>"@);
    }
    if !s.is_empty() {
        out.push_str(" <{");
        out.push_str(s);
        out.push_str("}>");
    }
}

/// Adds the region, if there is one.
fn put_region(out: &mut String, s: &str)
    ensures
        final(out)@ == old(out)@ + region_said(s@),
{
    let ghost was = out@;
    proof {
        lemma_nothing_behind(was);
        lemma_joined(was, " "@, s@);
    }
    if !s.is_empty() {
        out.push_str(" ");
        out.push_str(s);
    }
}

/// Adds the types of the results.
fn put_results(out: &mut String, to: &[Type])
    ensures
        final(out)@ == old(out)@ + results_said(specs(to@)),
{
    let ghost was = out@;
    proof {
        assert(specs(to@).len() == to@.len());
        lemma_added_3(was, "("@, types_text(specs(to@)), ")"@);
    }
    if to.len() == 1 {
        put_type(out, &to[0]);
        proof {
            assert(specs(to@)[0] == to@[0].spec());
        }
    } else {
        out.push_str("(");
        put_types(out, to);
        out.push_str(")");
    }
}

/// Adds the line of step `n`, part by part.
fn put_line(out: &mut String, n: &str, line: &LineOf, to: &[Type])
    ensures
        final(out)@ == old(out)@ + "  %v"@ + n@ + many_said(to@.len()) + " = \""@ + line.op.name@
            + "\"("@ + listed(views(line.reads@)) + ")"@ + attributes_said(line.op.attributes@)
            + region_said(line.op.region@) + " : ("@ + listed(views(line.takes@)) + ") -> "@
            + results_said(specs(to@)) + "\n"@,
{
    out.push_str("  %v");
    out.push_str(n);
    put_many(out, to.len());
    out.push_str(" = \"");
    out.push_str(line.op.name.as_str());
    out.push_str("\"(");
    put_listed(out, line.reads.as_slice());
    out.push_str(")");
    put_attributes(out, line.op.attributes.as_str());
    put_region(out, line.op.region.as_str());
    out.push_str(" : (");
    put_listed(out, line.takes.as_slice());
    out.push_str(") -> ");
    put_results(out, to);
    out.push_str("\n");
}

/// The line's parts are the step's text, `first` in front.
proof fn lemma_step_said(
    was: Seq<char>,
    first: Seq<char>,
    m: Module,
    at: int,
    n: Seq<char>,
    line: LineOf,
)
    requires
        0 <= at < m.steps@.len() && n == decimal(at as nat),
        ({
            let s = m.steps@[at];
            let xs = picked(types_at(m, at), s.operands@);
            let given = picked(names_made(m.inputs@.len(), m.steps@.take(at)), s.operands@);
            let texts = xs.map_values(|t: Ty| type_text(t));
            let (e, own) = (xs[0].element, "%i"@ + n);
            &&& line.op.is(operation_text(m, s.op, xs, specs(s.results@)[0]))
            &&& if s.op is Reduce {
                &&& views(line.reads@) == given.push(own)
                &&& views(line.takes@) == texts.push(one_text(e))
                &&& first == "  %i"@ + n + " = \"stablehlo.constant\"() <{value = dense<"@
                    + neutral_text(s.op->fold, e) + "> : "@ + one_text(e) + "}> : () -> "@
                    + one_text(e) + "\n"@
            } else {
                views(line.reads@) == given && views(line.takes@) == texts && first == ""@
            }
        }),
    ensures
        ({
            let to = specs(m.steps@[at].results@);
            was + first + "  %v"@ + n + many_said(to.len()) + " = \""@ + line.op.name@ + "\"("@
                + listed(views(line.reads@)) + ")"@ + attributes_said(line.op.attributes@)
                + region_said(line.op.region@) + " : ("@ + listed(views(line.takes@)) + ") -> "@
                + results_said(to) + "\n"@ == was + step_text(m, at)
        }),
{
    reveal(neutral_text);
    reveal(names_made);
    reveal(step_text);
    let to = specs(m.steps@[at].results@);
    lemma_added_6(was, first, "  %v"@, n, many_said(to.len()), " = \""@, line.op.name@);
    let front = first + "  %v"@ + n + many_said(to.len()) + " = \""@ + line.op.name@;
    lemma_added_6(
        was,
        front,
        "\"("@,
        listed(views(line.reads@)),
        ")"@,
        attributes_said(line.op.attributes@),
        region_said(line.op.region@),
    );
    let front = front + "\"("@ + listed(views(line.reads@)) + ")"@ + attributes_said(
        line.op.attributes@,
    ) + region_said(line.op.region@);
    lemma_added_6(
        was,
        front,
        " : ("@,
        listed(views(line.takes@)),
        ") -> "@,
        results_said(to),
        "\n"@,
    );
}

/// A reduction's first line, that of the number that it starts from.
spec fn first_line(n: Seq<char>, f: Fold, e: Element) -> Seq<char> {
    "  %i"@ + n + " = \"stablehlo.constant\"() <{value = dense<"@ + neutral_text(f, e) + "> : "@
        + one_text(e) + "}> : () -> "@ + one_text(e) + "\n"@
}

/// Adds that line, and what the reduction reads of it.
fn put_first(
    out: &mut String,
    n: &str,
    fold: Fold,
    e: Element,
    reads: &mut Vec<String>,
    takes: &mut Vec<String>,
)
    ensures
        final(out)@ == old(out)@ + first_line(n@, fold, e),
        views(final(reads)@) == views(old(reads)@).push("%i"@ + n@),
        views(final(takes)@) == views(old(takes)@).push(one_text(e)),
{
    let ghost (called, texts) = (views(reads@), views(takes@));
    put_start(out, n, fold, e);
    let mut own = String::new();
    own.push_str("%i");
    own.push_str(n);
    let mut one = String::new();
    put_one(&mut one, e);
    proof {
        assert(own@ =~= "%i"@ + n@);
        assert(one@ =~= one_text(e));
    }
    reads.push(own);
    takes.push(one);
    proof {
        assert(views(reads@) =~= called.push("%i"@ + n@));
        assert(views(takes@) =~= texts.push(one_text(e)));
    }
}

/// A step whose operation has its form can be written.
proof fn lemma_form_writes(m: Module, i: int, xs: Seq<Ty>)
    requires
        0 <= i < m.steps@.len(),
        xs == picked(types_at(m, i), m.steps@[i].operands@),
        forall|j: int|
            0 <= j < m.steps@[i].operands@.len() ==> (#[trigger] m.steps@[i].operands@[j]).0
                < types_at(m, i).len(),
        has_form(m, m.steps@[i].op, xs, specs(m.steps@[i].results@)),
    ensures
        step_writes(m, i),
{
    reveal(step_writes);
    let s = m.steps@[i];
    assert(specs(s.results@).len() == s.results@.len());
    if s.results@.len() > 0 {
        assert(specs(s.results@)[0] == s.results@[0].spec());
    }
}

/// Adds the text of step `at`; `false` if it has none, and then what was added means nothing.
fn put_step(out: &mut String, m: &Module, at: usize, types: &[Type], names: &[String]) -> (r: bool)
    requires
        at < m.steps@.len(),
        types@.len() == names@.len(),
        specs(types@) == types_at(*m, at as int) && views(names@) == names_made(
            m.inputs@.len(),
            m.steps@.take(at as int),
        ),
    ensures
        r ==> step_writes(*m, at as int) && final(out)@ == old(out)@ + step_text(*m, at as int),
{
    proof {
        reveal(names_made);
    }
    let ghost was = out@;
    let step = &m.steps[at];
    let (xs, given) = match read_of(step.operands.as_slice(), types, names) {
        Some(read) => read,
        None => return false,
    };
    let op = match operation_strings(m, &step.op, xs.as_slice(), step.results.as_slice()) {
        Some(op) => op,
        None => return false,
    };
    let ghost (s, i) = (specs(xs@), at as int);
    let n = decimal_of_place(at);
    let mut takes = type_strings(xs.as_slice());
    let mut reads = given;
    let ghost (texts, called) = (views(takes@), views(reads@));
    let ghost mut first = ""@;
    proof {
        lemma_nothing_behind(was);
        assert(s.len() == xs@.len());
    }
    if let Operation::Reduce { fold, dims: _ } = &step.op {
        put_first(out, n.as_str(), *fold, xs[0].element, &mut reads, &mut takes);
        proof {
            first = first_line(n@, *fold, xs[0].element);
            assert(s[0].element == xs[0].element);
        }
    }
    let line = LineOf { op, reads, takes };
    proof {
        assert(out@ == was + first);
        lemma_step_said(was, first, *m, i, n@, line);
        assert(specs(step.results@).len() == step.results@.len());
    }
    put_line(out, n.as_str(), &line, step.results.as_slice());
    proof {
        assert(specs(types@).len() == types@.len());
        lemma_form_writes(*m, i, s);
    }
    true
}

/// The name of result `k` of the `many` of step `at`.
spec fn name_given(at: nat, many: nat, k: int) -> Seq<char> {
    if many == 1 {
        "%v"@ + decimal(at)
    } else {
        "%v"@ + decimal(at) + "#"@ + decimal(k as nat)
    }
}

/// Adds the names of the results of step `at`.
fn name_results(names: &mut Vec<String>, at: usize, many: usize)
    ensures
        views(final(names)@) == views(old(names)@) + Seq::new(
            many as nat,
            |k: int| name_given(at as nat, many as nat, k),
        ),
        final(names)@.len() == old(names)@.len() + many,
{
    let ghost was = names@;
    let ghost new = Seq::new(many as nat, |k: int| name_given(at as nat, many as nat, k));
    let n = decimal_of_place(at);
    let mut k: usize = 0;
    while k < many
        invariant
            k <= many,
            n@ == decimal(at as nat),
            new.len() == many,
            forall|j: int|
                0 <= j < many ==> #[trigger] new[j] == name_given(at as nat, many as nat, j),
            names@.len() == was.len() + k,
            forall|j: int| 0 <= j < was.len() ==> (#[trigger] names@[j])@ == was[j]@,
            forall|j: int| 0 <= j < k ==> (#[trigger] names@[was.len() + j])@ == new[j],
        decreases many - k,
    {
        let mut own = String::new();
        own.push_str("%v");
        own.push_str(n.as_str());
        if many != 1 {
            own.push_str("#");
            put_decimal(&mut own, k as u64);
        }
        proof {
            assert(own@ =~= new[k as int]);
        }
        let ghost before = names@;
        names.push(own);
        proof {
            assert forall|j: int| 0 <= j < k + 1 implies (#[trigger] names@[was.len() + j])@
                == new[j] by {
                if j < k {
                    assert(names@[was.len() + j] == before[was.len() + j]);
                }
            }
        }
        k += 1;
    }
    proof {
        let all = views(was) + new;
        assert forall|j: int| 0 <= j < all.len() implies views(names@)[j] == all[j] by {
            if j >= was.len() {
                assert(names@[was.len() + (j - was.len())]@ == new[j - was.len()]);
            }
        }
        assert(new =~= Seq::new(many as nat, |k: int| name_given(at as nat, many as nat, k)));
        assert(views(names@) =~= all);
    }
}

/// The names of the inputs.
fn input_names(many: usize) -> (r: Vec<String>)
    ensures
        views(r@) == Seq::new(many as nat, |i: int| "%arg"@ + decimal(i as nat)),
        r@.len() == many,
{
    let ghost all = Seq::new(many as nat, |i: int| "%arg"@ + decimal(i as nat));
    let mut out: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < many
        invariant
            i <= many,
            out@.len() == i,
            all == Seq::new(many as nat, |i: int| "%arg"@ + decimal(i as nat)),
            forall|j: int| 0 <= j < i ==> (#[trigger] out@[j])@ == all[j],
        decreases many - i,
    {
        let mut own = String::new();
        own.push_str("%arg");
        put_decimal(&mut own, i as u64);
        proof {
            assert(own@ =~= all[i as int]);
        }
        out.push(own);
        i += 1;
    }
    proof {
        assert(views(out@) =~= all);
    }
    out
}

/// The first result that is written over argument `i`.
fn over(in_place: &[Option<usize>], i: usize) -> (r: Option<usize>)
    ensures
        r matches Some(o) ==> o < in_place@.len() && in_place@[o as int] == Some(i) && forall|
            q: int,
        |
            0 <= q < o ==> #[trigger] in_place@[q] != Some(i),
        r is None ==> forall|q: int|
            0 <= q < in_place@.len() ==> #[trigger] in_place@[q] != Some(i),
{
    let mut o: usize = 0;
    while o < in_place.len()
        invariant
            o <= in_place@.len(),
            forall|q: int| 0 <= q < o ==> #[trigger] in_place@[q] != Some(i),
        decreases in_place@.len() - o,
    {
        if let Some(t) = in_place[o] {
            if t == i {
                return Some(o);
            }
        }
        o += 1;
    }
    None
}

/// The result `o` is the first from `k` on that is written over the argument.
proof fn lemma_first_over(in_place: Seq<Option<usize>>, i: usize, o: nat, k: nat)
    requires
        k <= o < in_place.len() && in_place[o as int] == Some(i),
        forall|q: int| 0 <= q < o ==> #[trigger] in_place[q] != Some(i),
    ensures
        first_over(in_place, i, k) == Some(o),
    decreases o - k,
{
    if k < o {
        assert(in_place[k as int] != Some(i));
        lemma_first_over(in_place, i, o, (k + 1) as nat);
    }
}

/// None is written over it.
proof fn lemma_none_over(in_place: Seq<Option<usize>>, i: usize, k: nat)
    requires
        forall|q: int| 0 <= q < in_place.len() ==> #[trigger] in_place[q] != Some(i),
    ensures
        first_over(in_place, i, k) is None,
    decreases in_place.len() - k,
{
    if k < in_place.len() {
        assert(in_place[k as int] != Some(i));
        lemma_none_over(in_place, i, (k + 1) as nat);
    }
}

/// Argument `i` of `@main`.
fn argument(m: &Module, i: usize) -> (r: String)
    requires
        i < m.inputs@.len(),
    ensures
        r@ == argument_text(*m, i as int),
{
    let mut out = String::new();
    out.push_str("%arg");
    put_decimal(&mut out, i as u64);
    out.push_str(": ");
    put_type(&mut out, &m.inputs[i]);
    let ghost front = "%arg"@ + decimal(i as nat) + ": "@ + type_text(m.inputs@[i as int].spec());
    proof {
        reveal_strlit("");
        assert(out@ =~= front);
    }
    let first = over(m.in_place.as_slice(), i);
    proof {
        if first is None {
            lemma_none_over(m.in_place@, i, 0);
            assert(out@ =~= front + ""@);
        }
    }
    if let Some(o) = first {
        out.push_str(" {tf.aliasing_output = ");
        put_decimal(&mut out, o as u64);
        out.push_str(" : i32}");
        proof {
            lemma_first_over(m.in_place@, i, o as nat, 0);
            assert(out@ =~= front + (" {tf.aliasing_output = "@ + decimal(o as nat) + " : i32}"@));
        }
    }
    out
}

/// The arguments of `@main`.
fn arguments(m: &Module) -> (r: Vec<String>)
    ensures
        views(r@) == Seq::new(m.inputs@.len(), |i: int| argument_text(*m, i)),
{
    let mut out: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < m.inputs.len()
        invariant
            i <= m.inputs@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] out@[j])@ == argument_text(*m, j),
        decreases m.inputs@.len() - i,
    {
        out.push(argument(m, i));
        i += 1;
    }
    proof {
        assert(views(out@) =~= Seq::new(m.inputs@.len(), |i: int| argument_text(*m, i)));
    }
    out
}

/// The name is a word.
#[allow(clippy::manual_range_contains, reason = "the bounds as `in_name` has them")]
fn is_word_name(s: &str) -> (r: bool)
    ensures
        r ==> forall|j: int| 0 <= j < s@.len() ==> in_name(#[trigger] s@[j]),
{
    if !s.is_ascii() {
        return false;
    }
    let bytes = s.as_bytes();
    proof {
        is_ascii_spec_bytes(s);
    }
    let mut j: usize = 0;
    while j < bytes.len()
        invariant
            j <= bytes@.len(),
            bytes@ =~= Seq::new(s@.len(), |i: int| s@[i] as u8),
            is_ascii(s),
            forall|i: int| 0 <= i < j ==> in_name(#[trigger] s@[i]),
        decreases bytes@.len() - j,
    {
        let b = bytes[j];
        if !(b >= 97 && b <= 122 || b >= 65 && b <= 90 || b >= 48 && b <= 57 || b == 95) {
            return false;
        }
        proof {
            assert(bytes@[j as int] == s@[j as int] as u8);
            assert(s@[j as int] as u32 == b as u32);
        }
        j += 1;
    }
    true
}

/// Each kernel's name is a word.
fn names_are_words(m: &Module) -> (r: bool)
    ensures
        r ==> forall|k: int, j: int|
            #![trigger m.calls@[k].name@[j]]
            0 <= k < m.calls@.len() && 0 <= j < m.calls@[k].name@.len() ==> in_name(
                m.calls@[k].name@[j],
            ),
{
    let mut k: usize = 0;
    while k < m.calls.len()
        invariant
            k <= m.calls@.len(),
            forall|i: int, j: int|
                #![trigger m.calls@[i].name@[j]]
                0 <= i < k && 0 <= j < m.calls@[i].name@.len() ==> in_name(m.calls@[i].name@[j]),
        decreases m.calls@.len() - k,
    {
        if !is_word_name(m.calls[k].name.as_str()) {
            return false;
        }
        k += 1;
    }
    true
}

/// The lines of the steps, and the types and the names of all values.
struct Lines {
    /// The lines.
    text: String,
    /// The types.
    types: Vec<Type>,
    /// The names.
    names: Vec<String>,
}

/// The types and the names of the values once step `i` has made its own.
proof fn lemma_next_values(m: Module, i: int)
    requires
        0 <= i < m.steps@.len(),
    ensures
        types_at(m, i + 1) == types_at(m, i) + specs(m.steps@[i].results@),
        ({
            let (k, many) = (m.inputs@.len(), m.steps@[i].results@.len());
            names_made(k, m.steps@.take(i + 1)) == names_made(k, m.steps@.take(i)) + Seq::new(
                many,
                |j: int| name_given(i as nat, many, j),
            )
        }),
{
    reveal(names_made);
    let (k, many) = (m.inputs@.len(), m.steps@[i].results@.len());
    let now = m.steps@.take(i + 1);
    assert(now.drop_last() =~= m.steps@.take(i));
    assert(now.last() == m.steps@[i]);
    assert(names_made(k, now) =~= names_made(k, m.steps@.take(i)) + Seq::new(
        many,
        |j: int| name_given(i as nat, many, j),
    ));
}

/// Adds step `at`: its text, and the types and the names of what it gives.
fn next_step(
    text: &mut String,
    m: &Module,
    at: usize,
    types: &mut Vec<Type>,
    names: &mut Vec<String>,
) -> (r: bool)
    requires
        at < m.steps@.len(),
        old(types)@.len() == old(names)@.len(),
        specs(old(types)@) == types_at(*m, at as int),
        views(old(names)@) == names_made(m.inputs@.len(), m.steps@.take(at as int)),
    ensures
        r ==> {
            &&& step_writes(*m, at as int)
            &&& final(text)@ == old(text)@ + step_text(*m, at as int)
            &&& final(types)@.len() == final(names)@.len()
            &&& specs(final(types)@) == types_at(*m, at + 1)
            &&& views(final(names)@) == names_made(m.inputs@.len(), m.steps@.take(at + 1))
        },
{
    proof {
        reveal(names_made);
    }
    if !put_step(text, m, at, types.as_slice(), names.as_slice()) {
        return false;
    }
    let step = &m.steps[at];
    let ghost before = types@;
    name_results(names, at, step.results.len());
    let mut results = all_copied(&step.results);
    let ghost new = results@;
    types.append(&mut results);
    proof {
        assert(specs(types@) =~= specs(before) + specs(new));
        assert(specs(new).len() == new.len());
        assert(specs(step.results@).len() == step.results@.len());
        lemma_next_values(*m, at as int);
        assert(views(names@) =~= names_made(m.inputs@.len(), m.steps@.take(at + 1)));
    }
    true
}

/// All steps' lines; `None` if one has none.
fn lines(m: &Module) -> (r: Option<Lines>)
    ensures
        r matches Some(all) ==> {
            &&& all.text@ == steps_text(*m, m.steps@.len() as int)
            &&& specs(all.types@) == types_made(specs(m.inputs@), m.steps@)
            &&& views(all.names@) == names_made(m.inputs@.len(), m.steps@)
            &&& all.types@.len() == all.names@.len()
            &&& forall|at: int| 0 <= at < m.steps@.len() ==> #[trigger] step_writes(*m, at)
        },
{
    proof {
        reveal(names_made);
    }
    let mut text = String::new();
    let mut types: Vec<Type> = all_copied(&m.inputs);
    let mut names = input_names(m.inputs.len());
    let mut at: usize = 0;
    proof {
        reveal_strlit("");
        assert(m.steps@.take(0) =~= Seq::<Instruction>::empty());
        assert(specs(types@) =~= specs(m.inputs@));
        assert(specs(types@).len() == types@.len() && specs(m.inputs@).len() == m.inputs@.len());
        assert(text@ =~= steps_text(*m, 0));
    }
    while at < m.steps.len()
        invariant
            at <= m.steps@.len(),
            text@ == steps_text(*m, at as int),
            types@.len() == names@.len(),
            specs(types@) == types_at(*m, at as int),
            views(names@) == names_made(m.inputs@.len(), m.steps@.take(at as int)),
            forall|j: int| 0 <= j < at ==> #[trigger] step_writes(*m, j),
        decreases m.steps@.len() - at,
    {
        if !next_step(&mut text, m, at, &mut types, &mut names) {
            return None;
        }
        at += 1;
    }
    proof {
        assert(m.steps@.take(at as int) =~= m.steps@);
    }
    Some(Lines { text, types, names })
}

/// Adds the kernels' bodies, a new line behind each.
fn put_kernels(out: &mut String, m: &Module)
    ensures
        final(out)@ == old(out)@ + kernels_text(*m, m.calls@.len() as int),
{
    let ghost was = out@;
    let mut k: usize = 0;
    proof {
        reveal_strlit("");
        assert(out@ =~= was + kernels_text(*m, 0));
    }
    while k < m.calls.len()
        invariant
            k <= m.calls@.len(),
            out@ == was + kernels_text(*m, k as int),
        decreases m.calls@.len() - k,
    {
        out.push_str(m.calls[k].text.as_str());
        out.push_str("\n");
        proof {
            assert(out@ =~= was + kernels_text(*m, k + 1));
        }
        k += 1;
    }
}

impl Module {
    /// **The characters behind the head**; `None` for a module that no text says. What
    /// [`crate::builder::ModuleBuilder::finish`] returns has them, once its steps that stand for
    /// several lines are written out.
    pub(super) fn characters(&self) -> (r: Option<String>)
        ensures
            r matches Some(s) ==> writes(*self) && s@ == body_text(*self),
    {
        if self.chips > u32::MAX as u64 || !names_are_words(self) {
            return None;
        }
        let all = lines(self)?;
        let (given, called) = read_of(
            self.outputs.as_slice(),
            all.types.as_slice(),
            all.names.as_slice(),
        )?;
        let takes = arguments(self);
        let mut out = String::new();
        out.push_str(
            "module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = ",
        );
        put_decimal(&mut out, self.chips);
        out.push_str(" : i32} {\nfunc.func public @main(");
        put_listed(&mut out, takes.as_slice());
        out.push_str(") -> (");
        put_types(&mut out, given.as_slice());
        out.push_str(") {\n");
        out.push_str(all.text.as_str());
        out.push_str("  \"func.return\"(");
        put_listed(&mut out, called.as_slice());
        out.push_str(") : (");
        put_types(&mut out, given.as_slice());
        out.push_str(") -> ()\n}\n");
        put_kernels(&mut out, self);
        out.push_str("}\n");
        proof {
            assert(out@ =~= body_text(*self));
            assert(writes(*self)) by {
                reveal(writes);
                assert(all.types@.len() == specs(all.types@).len());
            }
        }
        Some(out)
    }

    /// **The module's text**: its head and its characters, as `text_of` has them; `None` for a
    /// module that no text says.
    #[must_use]
    #[allow(
        clippy::redundant_as_str,
        reason = "Verus has a specification of as_bytes for a str, and none for a String"
    )]
    pub fn written(&self) -> (r: Option<Vec<u8>>)
        ensures
            r matches Some(t) ==> writes(*self) && t@ == text_of(*self),
    {
        let s = self.characters()?;
        proof {
            reveal(writes);
            reveal(text_of);
        }
        Some(self.behind_head(s.as_str().as_bytes()))
    }
}

} // verus!
