//! **Lists and types as characters, in checked code.**
#![allow(
    clippy::single_char_add_str,
    reason = "the statement adds it as a text, `+ \"(\"@`, and the proof says it in the same words"
)]
use super::numbers::put_decimal;
use crate::ir::{Element, Type};
#[cfg(verus_keep_ghost)]
use crate::ir::Ty;
#[cfg(verus_keep_ghost)]
use crate::meaning::text::*;
#[cfg(verus_keep_ghost)]
use crate::proofs::module::specs;
use vstd::prelude::*;

verus! {

/// Things as what is said of them is about: of texts their characters.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub(crate) open spec fn views<T: View>(items: Seq<T>) -> Seq<T::V> {
    items.map_values(|s: T| s@)
}

/// The same characters once more.
pub(super) fn again(s: &str) -> (r: String)
    ensures
        r@ == s@,
{
    let mut out = String::new();
    out.push_str(s);
    proof {
        assert(out@ =~= s@);
    }
    out
}

/// Adds the texts with a comma and a space between them.
pub(super) fn put_listed(out: &mut String, items: &[String])
    ensures
        final(out)@ == old(out)@ + listed(views(items@)),
{
    let ghost was = out@;
    let ghost all = views(items@);
    let mut i: usize = 0;
    proof {
        reveal_strlit("");
        assert(all.take(0).len() == 0);
        assert(out@ =~= was + listed(all.take(0)));
    }
    while i < items.len()
        invariant
            i <= items@.len(),
            all == views(items@),
            out@ == was + listed(all.take(i as int)),
        decreases items@.len() - i,
    {
        let ghost before = listed(all.take(i as int));
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(items[i].as_str());
        proof {
            let now = all.take(i + 1);
            assert(now.drop_last() =~= all.take(i as int));
            assert(now.last() == items@[i as int]@);
            if i == 0 {
                reveal_strlit("");
                assert(before =~= Seq::<char>::empty());
                assert(now[0] == items@[0]@);
                assert(out@ =~= was + listed(now));
            } else {
                assert(out@ =~= was + (before + ", "@ + items@[i as int]@));
            }
        }
        i += 1;
    }
    proof {
        assert(all.take(i as int) =~= all);
    }
}

/// `n` in digits.
pub(super) fn decimal_string(n: u64) -> (r: String)
    ensures
        r@ == decimal(n as nat),
{
    let mut out = String::new();
    put_decimal(&mut out, n);
    proof {
        assert(out@ =~= decimal(n as nat));
    }
    out
}

/// The numbers, for what is said of them.
// verus-lint: allow(no-new-open-spec): the words of a promise, which a reader has to see
pub(crate) open spec fn whole_ones(ns: Seq<u64>) -> Seq<nat> {
    ns.map_values(|n: u64| n as nat)
}

/// Adds numbers in a list.
pub(super) fn put_numbers(out: &mut String, ns: &[u64])
    ensures
        final(out)@ == old(out)@ + numbers(whole_ones(ns@)),
{
    let ghost all = whole_ones(ns@).map_values(|n: nat| decimal(n));
    let mut items: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < ns.len()
        invariant
            i <= ns@.len(),
            items@.len() == i,
            all.len() == ns@.len(),
            all == whole_ones(ns@).map_values(|n: nat| decimal(n)),
            forall|j: int| 0 <= j < i ==> (#[trigger] items@[j])@ == all[j],
        decreases ns@.len() - i,
    {
        items.push(decimal_string(ns[i]));
        i += 1;
    }
    proof {
        assert(views(items@) =~= all);
    }
    put_listed(out, items.as_slice());
}

/// Adds numbers as an attribute.
pub(super) fn put_array(out: &mut String, ns: &[u64])
    ensures
        final(out)@ == old(out)@ + number_array(whole_ones(ns@)),
{
    let ghost was = out@;
    if ns.is_empty() {
        out.push_str("array<i64>");
    } else {
        out.push_str("array<i64: ");
        put_numbers(out, ns);
        out.push_str(">");
        proof {
            assert(out@ =~= was + number_array(whole_ones(ns@)));
        }
    }
}

/// Dimensions as numbers.
pub(super) fn dimensions(dims: &[usize]) -> (r: Vec<u64>)
    ensures
        whole_ones(r@) == dims_of(dims@),
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: usize = 0;
    while i < dims.len()
        invariant
            i <= dims@.len(),
            out@.len() == i,
            forall|j: int| 0 <= j < i ==> (#[trigger] out@[j]) == dims@[j],
        decreases dims@.len() - i,
    {
        out.push(dims[i] as u64);
        i += 1;
    }
    proof {
        assert(whole_ones(out@) =~= dims_of(dims@));
    }
    out
}

/// The numbers from `a` up to, not including, `b`.
pub(super) fn between(a: u64, b: u64) -> (r: Vec<u64>)
    ensures
        whole_ones(r@) == from_to(a as nat, b as int),
{
    let mut out: Vec<u64> = Vec::new();
    let mut i: u64 = a;
    while i < b
        invariant
            a <= i,
            a <= b ==> i <= b,
            a > b ==> i == a,
            out@.len() == i - a,
            forall|j: int| 0 <= j < out@.len() ==> (#[trigger] out@[j]) == a + j,
        decreases b - i,
    {
        out.push(i);
        i += 1;
    }
    proof {
        assert(whole_ones(out@) =~= from_to(a as nat, b as int));
    }
    out
}

/// `n` times the number 1.
pub(super) fn ones(n: usize) -> (r: Vec<u64>)
    ensures
        whole_ones(r@) == Seq::new(n as nat, |i: int| 1nat),
{
    let mut out: Vec<u64> = Vec::new();
    while out.len() < n
        invariant
            out@.len() <= n,
            forall|j: int| 0 <= j < out@.len() ==> (#[trigger] out@[j]) == 1,
        decreases n - out@.len(),
    {
        out.push(1);
    }
    proof {
        assert(whole_ones(out@) =~= Seq::new(n as nat, |i: int| 1nat));
    }
    out
}

// ---------------------------------------------------------------- Types
/// The word for an element type.
pub(crate) fn element_word(e: Element) -> (r: &'static str)
    ensures
        r@ == element_text(e),
{
    proof {
        reveal(element_text);
    }
    match e {
        Element::Bool => "i1",
        Element::I8 => "i8",
        Element::I32 => "i32",
        Element::I64 => "i64",
        Element::U8 => "ui8",
        Element::U16 => "ui16",
        Element::U32 => "ui32",
        Element::Bf16 => "bf16",
        Element::F16 => "f16",
        Element::F32 => "f32",
        Element::F8E4M3Fn => "f8E4M3FN",
    }
}

/// Adds a type.
pub(super) fn put_type(out: &mut String, t: &Type)
    ensures
        final(out)@ == old(out)@ + type_text(t.spec()),
{
    let ghost was = out@;
    let ghost s = t.shape@;
    out.push_str("tensor<");
    let ghost front = out@;
    let mut d: usize = 0;
    proof {
        reveal_strlit("");
        assert(out@ =~= front + lengths_text(s.take(0)));
    }
    while d < t.shape.len()
        invariant
            d <= s.len(),
            s == t.shape@,
            out@ == front + lengths_text(s.take(d as int)),
        decreases s.len() - d,
    {
        put_decimal(out, t.shape[d]);
        out.push_str("x");
        proof {
            assert(s.take(d + 1).drop_last() =~= s.take(d as int));
            assert(out@ =~= front + lengths_text(s.take(d + 1)));
        }
        d += 1;
    }
    proof {
        assert(s.take(d as int) =~= s);
    }
    out.push_str(element_word(t.element));
    out.push_str(">");
    proof {
        assert(out@ =~= was + type_text(t.spec()));
    }
}

/// A type.
pub(super) fn type_string(t: &Type) -> (r: String)
    ensures
        r@ == type_text(t.spec()),
{
    let mut out = String::new();
    put_type(&mut out, t);
    proof {
        assert(out@ =~= type_text(t.spec()));
    }
    out
}

/// Adds the type of one number.
pub(super) fn put_one(out: &mut String, e: Element)
    ensures
        final(out)@ == old(out)@ + one_text(e),
{
    let ghost was = out@;
    out.push_str("tensor<");
    out.push_str(element_word(e));
    out.push_str(">");
    proof {
        assert(out@ =~= was + one_text(e));
    }
}

/// Types, each a text.
pub(super) fn type_strings(ts: &[Type]) -> (r: Vec<String>)
    ensures
        views(r@) == specs(ts@).map_values(|t: Ty| type_text(t)),
{
    let ghost all = specs(ts@).map_values(|t: Ty| type_text(t));
    let mut out: Vec<String> = Vec::new();
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            out@.len() == i,
            all.len() == ts@.len(),
            all == specs(ts@).map_values(|t: Ty| type_text(t)),
            forall|j: int| 0 <= j < i ==> (#[trigger] out@[j])@ == all[j],
        decreases ts@.len() - i,
    {
        out.push(type_string(&ts[i]));
        i += 1;
    }
    proof {
        assert(views(out@) =~= all);
    }
    out
}

/// Adds types in a list.
pub(super) fn put_types(out: &mut String, ts: &[Type])
    ensures
        final(out)@ == old(out)@ + types_text(specs(ts@)),
{
    let items = type_strings(ts);
    put_listed(out, items.as_slice());
}

} // verus!
