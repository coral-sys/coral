//! **The laws of a client leaf that hold for all its rows, in use or not** ([`class_laws`]). A row
//! that no step of the record has is 0. So a fact that asks something of *every* row that the leaf
//! has room for is a law wherever 0 is one of the numbers that it allows.
use super::super::record_writer::LeafWriteSpec;
use super::laws::{IndexedLaw, IndexSum};
use super::leaf_laws::{leaf_place, items_param, ElemBound, LeafPlan};
use super::word_laws::{least, line_of, most, WordBound};
#[cfg(verus_keep_ghost)]
use super::{
    laws::{law_holds, sum_value},
    leaf::{items_used, leaf_word},
    leaf_laws::{
        lemma_leaf_place, lemma_leaf_value, lemma_items_param, place_is, items_param_said,
        values_known, LeafGiven,
    },
    word_laws::{keeps, lemma_word_law, word_keeps},
};
#[cfg(verus_keep_ghost)]
use crate::batch::Batch;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::{
    div_mod::lemma_fundamental_div_mod,
    mul::{lemma_mul_basics, lemma_mul_inequality, lemma_mul_is_commutative},
};
use vstd::prelude::*;

verus! {

/// Row `r` of the leaf ends inside its span.
// verus-lint: allow(no-new-open-spec): one comparison
pub open spec fn ends_inside(s: LeafWriteSpec, r: int) -> bool {
    s.span_start + r * s.row_stride + s.elem_count * s.elem_stride <= s.span_end
}

/// Each word of row `r` is 0.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn leaf_empty(b: Seq<u8>, s: LeafWriteSpec, r: int) -> bool {
    forall|j: int| 0 <= j < s.elem_count ==> #[trigger] leaf_word(b, s, r, j) == 0
}

/// **Every row of the leaf after those in use is 0**, up to the end of its span. The writer gives
/// it.
// verus-lint: allow(bytes): the block's bytes, which a writer fills
#[verifier::opaque]
pub open spec fn leaf_rest(b: Seq<u8>, s: LeafWriteSpec, batch: Batch) -> bool {
    forall|r: int| items_used(s, batch) <= r && ends_inside(s, r) ==> #[trigger] leaf_empty(b, s, r)
}

/// `l` is true of every block that a record may leave.
#[verifier::opaque]
pub open spec fn class_law(k: LeafPlan, x: ElemBound, l: IndexedLaw) -> bool {
    forall|b: Seq<u8>, params: Seq<i64>, g: LeafGiven| #[trigger]
        values_known(k, x, b, params, g) && leaf_rest(b, *k.s, g.batch) ==> law_holds(b, params, l)
}

/// How many rows the leaf has room for.
fn items_with_room(s: &LeafWriteSpec) -> (r: Option<u32>)
    ensures
        r matches Some(n) ==> forall|r: int| 0 <= r < n ==> #[trigger] ends_inside(*s, r),
{
    let bytes = s.span_end.checked_sub(s.span_start)?;
    let item_bytes = s.elem_count.checked_mul(s.elem_stride)?;
    if s.row_stride == 0 || bytes < item_bytes {
        return None;
    }
    let more = (bytes - item_bytes) / s.row_stride;
    if more >= u32::MAX as usize {
        return None;
    }
    proof {
        let (stride, last) = (s.row_stride as int, more as int);
        lemma_fundamental_div_mod(bytes - item_bytes, stride);
        lemma_mul_is_commutative(last, stride);
        assert forall|r: int| 0 <= r < more + 1 implies #[trigger] ends_inside(*s, r) by {
            lemma_mul_inequality(r, last, stride);
        }
    }
    Some(more as u32 + 1)
}

/// The law that all rows that the leaf has room for keep the bound `side`, which 0 and every number
/// of the range keep.
fn over_all(k: &LeafPlan, x: ElemBound, side: WordBound, n: u32) -> (r: Option<IndexedLaw>)
    requires
        items_param_said(*k) < k.params && (k.feed is None || k.s.picked_only),
        side.sum.d == 0 && side.sum.by is None,
        forall|params: Seq<i64>, v: int|
            x.lo <= v <= x.hi || v == 0 ==> #[trigger] keeps(params, side, v),
        forall|r: int| 0 <= r < n ==> #[trigger] ends_inside(*k.s, r),
    ensures
        r matches Some(l) ==> class_law(*k, x, l),
{
    let p = leaf_place(k.s, x.elem)?;
    let l = IndexedLaw { count: IndexSum { c: n as i64, d: 0, by: None }, line: line_of(p, side) };
    proof {
        reveal(class_law);
        assert(x.elem < k.s.elem_count) by {
            reveal(place_is);
        }
        assert forall|b: Seq<u8>, params: Seq<i64>, g: LeafGiven| #[trigger]
            values_known(*k, x, b, params, g) && leaf_rest(b, *k.s, g.batch) implies law_holds(
            b,
            params,
            l,
        ) by {
            lemma_items_param(*k, x, b, params, g);
            lemma_mul_basics(0);
            assert forall|d: int|
                0 <= d < sum_value(l.count, params, 0) implies #[trigger] word_keeps(
                b,
                params,
                (p, side),
                d,
            ) by {
                assert(ends_inside(*k.s, d));
                lemma_leaf_place(b, params, p, *k.s, x.elem, d);
                if d < items_used(*k.s, g.batch) {
                    lemma_leaf_value(*k, x, b, params, g, d);
                } else {
                    assert(leaf_empty(b, *k.s, d)) by {
                        reveal(leaf_rest);
                    }
                    reveal(leaf_empty);
                }
            }
            lemma_word_law(b, params, l, (p, side));
        }
    }
    Some(l)
}

/// **The laws of element `x.elem` over every row that the leaf has room for**: not above the range
/// if 0 is not above it, and not below the range if 0 is not below it. None for a leaf that the GPU
/// may feed.
pub fn class_laws(k: &LeafPlan, x: ElemBound) -> (r: Vec<IndexedLaw>)
    ensures
        forall|i: int| 0 <= i < r@.len() ==> #[trigger] class_law(*k, x, r@[i]),
{
    let mut laws: Vec<IndexedLaw> = Vec::new();
    if items_param(k) >= k.params as u64 || (k.feed.is_some() && !k.s.picked_only) {
        return laws;
    }
    let Some(n) = items_with_room(k.s) else { return laws };
    if x.hi >= 0 {
        if let Some(l) = over_all(k, x, most(x.hi), n) {
            laws.push(l);
        }
    }
    if x.lo <= 0 {
        if let Some(low) = least(x.lo) {
            if let Some(l) = over_all(k, x, low, n) {
                laws.push(l);
            }
        }
    }
    laws
}

} // verus!
