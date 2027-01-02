//! **What an operator that only moves elements does to an index**, on linear forms.
//!
//! Each function takes the index of an element of the result and gives the index of the operand's
//! element that it is, for all places at once, as the functions of `value` define it: `reshaped`,
//! `transposed`, `stretched` and so on. The places that a product and a reduction read are here
//! too.
#[cfg(verus_keep_ghost)]
use super::{values, within, WordValues};
use super::{
    constant, copied, divided, is_below, is_inside, times_plus, DigitNeed, IndexForm, KnownRanges,
};
#[cfg(verus_keep_ghost)]
use crate::value::{
    clamped, free_below, in_product, in_reduction, moved, part_of, reshaped, stretched, transposed,
};
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, unflat};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::lemma_mul_is_commutative;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Moves
/// `c` is the place in flat order of the first `d` numbers of the index.
#[verifier::opaque]
spec fn flat_so_far(s: Seq<u64>, index: Seq<IndexForm>, d: int, c: IndexForm) -> bool {
    forall|words: WordValues, at: Seq<int>| #[trigger]
        c.value(words, at) == flat(s.subrange(0, d), values(index, words, at).subrange(0, d))
}

proof fn lemma_flat_start(s: Seq<u64>, index: Seq<IndexForm>, c: IndexForm)
    requires
        forall|words: WordValues, at: Seq<int>| #[trigger] c.value(words, at) == 0,
    ensures
        flat_so_far(s, index, 0, c),
{
    reveal(flat);
    reveal(flat_so_far);
}

proof fn lemma_flat_more(
    s: Seq<u64>,
    index: Seq<IndexForm>,
    d: int,
    (c, next): (IndexForm, IndexForm),
)
    requires
        0 <= d < s.len() == index.len() && flat_so_far(s, index, d, c),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            next.value(words, at) == s[d] * c.value(words, at) + index[d].value(words, at),
    ensures
        flat_so_far(s, index, d + 1, next),
{
    reveal(flat);
    reveal(flat_so_far);
    reveal(values);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        next.value(words, at) == flat(
            s.subrange(0, d + 1),
            values(index, words, at).subrange(0, d + 1),
        ) by {
        let all = values(index, words, at);
        let (p, i) = (s.subrange(0, d + 1), all.subrange(0, d + 1));
        assert(p.drop_last() =~= s.subrange(0, d));
        assert(i.drop_last() =~= all.subrange(0, d));
        lemma_mul_is_commutative(c.value(words, at), s[d] as int);
    }
}

proof fn lemma_flat_end(s: Seq<u64>, index: Seq<IndexForm>, c: IndexForm)
    requires
        s.len() == index.len() && flat_so_far(s, index, s.len() as int, c),
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger]
            c.value(words, at) == flat(s, values(index, words, at)),
{
    reveal(flat_so_far);
    reveal(values);
    assert(s.subrange(0, s.len() as int) =~= s);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        c.value(words, at) == flat(s, values(index, words, at)) by {
        let all = values(index, words, at);
        assert(all.subrange(0, s.len() as int) =~= all);
    }
}

/// The place of an index in flat order, as one form; none if a number of it passes 64 bits.
pub fn flat_place(s: &[u64], index: &[IndexForm]) -> (r: Option<IndexForm>)
    requires
        s.len() == index.len(),
    ensures
        r matches Some(c) ==> forall|words: WordValues, at: Seq<int>| #[trigger]
            c.value(words, at) == flat(s@, values(index@, words, at)),
{
    let (mut c, mut d) = (constant(0), 0usize);
    proof {
        lemma_flat_start(s@, index@, c);
    }
    while d < s.len()
        invariant
            d <= s.len() && s.len() == index.len() && flat_so_far(s@, index@, d as int, c),
        decreases s.len() - d,
    {
        if s[d] > i64::MAX as u64 {
            return None;
        }
        let next = times_plus(&c, s[d] as i64, &index[d])?;
        proof {
            lemma_flat_more(s@, index@, d as int, (c, next));
        }
        c = next;
        d += 1;
    }
    proof {
        lemma_flat_end(s@, index@, c);
    }
    Some(c)
}

/// `out` is the index, in the first `d` dimensions, at `place` in flat order.
#[verifier::opaque]
spec fn unflat_front(
    s: Seq<u64>,
    d: int,
    place: IndexForm,
    ranges: KnownRanges,
    out: Seq<IndexForm>,
) -> bool {
    out.len() == d && forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) ==> values(out, words, at) == unflat(
            s.subrange(0, d),
            place.value(words, at),
        )
}

proof fn lemma_unflat_start(s: Seq<u64>, place: IndexForm, ranges: KnownRanges, out: Seq<IndexForm>)
    requires
        out.len() == 0,
    ensures
        unflat_front(s, 0, place, ranges, out),
{
    reveal(unflat);
    reveal(unflat_front);
    reveal(values);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) implies values(out, words, at) == unflat(
        s.subrange(0, 0),
        place.value(words, at),
    ) by {
        assert(values(out, words, at) =~= Seq::<int>::empty());
    }
}

/// The last number is the rest by the last length, and the front is the index at the quotient.
proof fn lemma_unflat_more(
    s: Seq<u64>,
    d: int,
    (place, q, r): (IndexForm, IndexForm, IndexForm),
    ranges: KnownRanges,
    front: Seq<IndexForm>,
)
    requires
        0 < d <= s.len() && unflat_front(s, d - 1, q, ranges, front),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            within(ranges, words, at) ==> q.value(words, at) == place.value(words, at) / (s[d
                - 1] as int) && r.value(words, at) == place.value(words, at) % (s[d - 1] as int),
    ensures
        unflat_front(s, d, place, ranges, front.push(r)),
{
    reveal(unflat);
    reveal(unflat_front);
    reveal(values);
    let (part, out) = (s.subrange(0, d), front.push(r));
    assert(part.drop_last() =~= s.subrange(0, d - 1));
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) implies values(out, words, at) == unflat(
        part,
        place.value(words, at),
    ) by {
        assert(values(front, words, at) == unflat(part.drop_last(), q.value(words, at)));
        assert(values(out, words, at) =~= values(front, words, at).push(r.value(words, at)));
    }
}

/// The index, in the first `d` dimensions, at `place` in flat order.
fn index_in_front(s: &[u64], d: usize, place: IndexForm, ranges: &KnownRanges) -> (r: Result<
    Vec<IndexForm>,
    DigitNeed,
>)
    requires
        d <= s.len(),
    ensures
        r matches Ok(out) ==> unflat_front(s@, d as int, place, *ranges, out@),
    decreases d,
{
    if d == 0 {
        let out: Vec<IndexForm> = Vec::new();
        proof {
            lemma_unflat_start(s@, place, *ranges, out@);
        }
        return Ok(out);
    }
    let (q, r) = divided(&place, s[d - 1], ranges)?;
    let ghost forms = (place, q, r);
    let mut out = index_in_front(s, d - 1, q, ranges)?;
    proof {
        lemma_unflat_more(s@, d as int, forms, *ranges, out@);
    }
    out.push(r);
    Ok(out)
}

/// The index, in an array of shape `s`, at a place in flat order.
pub fn index_at(s: &[u64], place: &IndexForm, ranges: &KnownRanges) -> (r: Result<
    Vec<IndexForm>,
    DigitNeed,
>)
    ensures
        r matches Ok(out) ==> out.len() == s.len() && forall|words: WordValues, at: Seq<int>|
         #[trigger]
            within(*ranges, words, at) ==> values(out@, words, at) == unflat(
                s@,
                place.value(words, at),
            ),
{
    reveal(unflat_front);
    let out = index_in_front(s, s.len(), copied(place), ranges)?;
    assert(s@.subrange(0, s.len() as int) =~= s@);
    Ok(out)
}

/// **Reshape**: the operand's index, of shape `from`, for the result's, of shape `to`.
pub fn through_reshape(from: &[u64], to: &[u64], index: &[IndexForm], ranges: &KnownRanges) -> (r:
    Result<Vec<IndexForm>, DigitNeed>)
    requires
        to.len() == index.len(),
    ensures
        r matches Ok(out) ==> out.len() == from.len() && forall|words: WordValues, at: Seq<int>|
         #[trigger]
            within(*ranges, words, at) ==> values(out@, words, at) == reshaped(
                from@,
                to@,
                values(index@, words, at),
            ),
{
    proof {
        reveal(reshaped);
    }
    match flat_place(to, index) {
        Some(place) => index_at(from, &place, ranges),
        None => Err(DigitNeed::Refused),
    }
}

/// **Transpose**: dimension `p` of the result is dimension `perm[p]` of the operand.
pub fn through_transpose(perm: &[u64], index: &[IndexForm]) -> (r: Option<Vec<IndexForm>>)
    ensures
        r matches Some(out) ==> out.len() == perm.len() && forall|words: WordValues, at: Seq<int>|
         #[trigger]
            values(out@, words, at) == transposed(perm@, values(index@, words, at)),
{
    reveal(values);
    proof {
        reveal(transposed);
    }
    let mut out: Vec<IndexForm> = Vec::new();
    while out.len() < perm.len()
        invariant
            out.len() <= perm.len(),
            forall|d: int|
                0 <= d < out.len() ==> 0 <= #[trigger] perm@.index_of(d as u64) < index.len(),
            forall|d: int, words: WordValues, at: Seq<int>|
                0 <= d < out.len() ==> #[trigger] out@[d].value(words, at) == index@[perm@.index_of(
                    d as u64,
                )].value(words, at),
        decreases perm.len() - out.len(),
    {
        let d = out.len();
        let p = found_in(perm, d as u64)??;
        if p >= index.len() {
            return None;
        }
        out.push(copied(&index[p]));
    }
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            values(out@, words, at) == transposed(perm@, values(index@, words, at)) by {
            assert(values(out@, words, at) =~= transposed(perm@, values(index@, words, at)));
        }
    }
    Some(out)
}

/// **Broadcast**: dimension `p` of the operand, of shape `from`, is dimension `to[p]` of the
/// result; of a dimension of size 1 it is always element 0.
pub fn through_broadcast(from: &[u64], to: &[u64], index: &[IndexForm]) -> (r: Option<
    Vec<IndexForm>,
>)
    requires
        from.len() == to.len(),
    ensures
        r matches Some(out) ==> out.len() == from.len() && forall|words: WordValues, at: Seq<int>|
         #[trigger]
            values(out@, words, at) == stretched(from@, to@, values(index@, words, at)),
{
    reveal(values);
    proof {
        reveal(stretched);
    }
    let mut out: Vec<IndexForm> = Vec::new();
    while out.len() < from.len()
        invariant
            out.len() <= from.len() && from.len() == to.len(),
            forall|j: int| 0 <= j < out.len() ==> #[trigger] to@[j] < index.len(),
            forall|j: int, words: WordValues, at: Seq<int>|
                0 <= j < out.len() ==> #[trigger] out@[j].value(words, at) == if from@[j] == 1 {
                    0
                } else {
                    index@[to@[j] as int].value(words, at)
                },
        decreases from.len() - out.len(),
    {
        let p = out.len();
        let d = to[p];
        if d >= index.len() as u64 {
            return None;
        }
        let one = if from[p] == 1 {
            constant(0)
        } else {
            copied(&index[d as usize])
        };
        out.push(one);
    }
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            values(out@, words, at) == stretched(from@, to@, values(index@, words, at)) by {
            assert(values(out@, words, at) =~= stretched(from@, to@, values(index@, words, at)));
        }
    }
    Some(out)
}

/// **Slice**: each number with its start added.
pub fn through_slice(starts: &[u64], index: &[IndexForm]) -> (r: Option<Vec<IndexForm>>)
    requires
        index.len() == starts.len(),
    ensures
        r matches Some(out) ==> out.len() == starts.len() && forall|words: WordValues, at: Seq<int>|
         #[trigger]
            values(out@, words, at) == moved(starts@, values(index@, words, at)),
{
    reveal(values);
    proof {
        reveal(moved);
    }
    let mut out: Vec<IndexForm> = Vec::new();
    while out.len() < starts.len()
        invariant
            out.len() <= starts.len() && index.len() == starts.len(),
            forall|j: int, words: WordValues, at: Seq<int>|
                0 <= j < out.len() ==> #[trigger] out@[j].value(words, at) == index@[j].value(
                    words,
                    at,
                ) + starts@[j],
        decreases starts.len() - out.len(),
    {
        let d = out.len();
        if starts[d] > i64::MAX as u64 {
            return None;
        }
        let one = times_plus(&constant(starts[d] as i64), 1, &index[d])?;
        out.push(one);
    }
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            values(out@, words, at) == moved(starts@, values(index@, words, at)) by {
            assert(values(out@, words, at) =~= moved(starts@, values(index@, words, at)));
        }
    }
    Some(out)
}

/// The same index again.
pub fn copied_index(index: &[IndexForm]) -> (r: Vec<IndexForm>)
    ensures
        r.len() == index.len(),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            values(r@, words, at) == values(index@, words, at),
{
    reveal(values);
    let mut out: Vec<IndexForm> = Vec::new();
    while out.len() < index.len()
        invariant
            out.len() <= index.len(),
            forall|j: int, words: WordValues, at: Seq<int>|
                0 <= j < out.len() ==> #[trigger] out@[j].value(words, at) == index@[j].value(
                    words,
                    at,
                ),
        decreases index.len() - out.len(),
    {
        out.push(copied(&index[out.len()]));
    }
    proof {
        assert forall|words: WordValues, at: Seq<int>| #[trigger]
            values(out@, words, at) == values(index@, words, at) by {
            assert(values(out@, words, at) =~= values(index@, words, at));
        }
    }
    out
}

proof fn lemma_with_number(index: Seq<IndexForm>, d: int, p: IndexForm)
    requires
        0 <= d < index.len(),
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger]
            values(index.update(d, p), words, at) == values(index, words, at).update(
                d,
                p.value(words, at),
            ),
{
    reveal(values);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        values(index.update(d, p), words, at) == values(index, words, at).update(
            d,
            p.value(words, at),
        ) by {
        assert(values(index.update(d, p), words, at) =~= values(index, words, at).update(
            d,
            p.value(words, at),
        ));
    }
}

/// The index with another number at `d`.
fn with_number(index: &[IndexForm], d: usize, p: IndexForm) -> (r: Vec<IndexForm>)
    requires
        d < index.len(),
    ensures
        r.len() == index.len(),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            values(r@, words, at) == values(index@, words, at).update(d as int, p.value(words, at)),
{
    let mut out = copied_index(index);
    proof {
        lemma_with_number(out@, d as int, p);
    }
    out.set(d, p);
    out
}

/// The lengths as whole numbers.
#[verifier::opaque]
pub open spec fn lengths(sizes: Seq<u64>) -> Seq<int> {
    Seq::new(sizes.len(), |k: int| sizes[k] as int)
}

/// Place `x` is in none of the first `p` parts, and `rest` is where it is from there on.
#[verifier::opaque]
spec fn behind_parts(
    sizes: Seq<int>,
    x: IndexForm,
    ranges: KnownRanges,
    p: int,
    rest: IndexForm,
) -> bool {
    forall|words: WordValues, at: Seq<int>| #[trigger]
        within(ranges, words, at) ==> {
            let (all, left) = (
                part_of(sizes, x.value(words, at)),
                part_of(sizes.skip(p), rest.value(words, at)),
            );
            all.0 == p + left.0 && all.1 == left.1
        }
}

proof fn lemma_parts_start(sizes: Seq<int>, x: IndexForm, ranges: KnownRanges, rest: IndexForm)
    requires
        forall|words: WordValues, at: Seq<int>| #[trigger]
            rest.value(words, at) == x.value(words, at),
    ensures
        behind_parts(sizes, x, ranges, 0, rest),
{
    reveal(behind_parts);
    assert(sizes.skip(0) =~= sizes);
}

proof fn lemma_part_found(
    sizes: Seq<int>,
    x: IndexForm,
    ranges: KnownRanges,
    p: int,
    rest: IndexForm,
)
    requires
        behind_parts(sizes, x, ranges, p, rest) && 0 <= p < sizes.len(),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            within(ranges, words, at) ==> rest.value(words, at) < sizes[p],
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger]
            within(ranges, words, at) ==> part_of(sizes, x.value(words, at)) == (
                p,
                rest.value(words, at),
            ),
{
    reveal(behind_parts);
    reveal(part_of);
    assert(sizes.skip(p)[0] == sizes[p]);
}

proof fn lemma_part_passed(
    sizes: Seq<int>,
    x: IndexForm,
    ranges: KnownRanges,
    p: int,
    (rest, next): (IndexForm, IndexForm),
)
    requires
        behind_parts(sizes, x, ranges, p, rest) && 0 <= p < sizes.len(),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            within(ranges, words, at) ==> rest.value(words, at) >= sizes[p],
        forall|words: WordValues, at: Seq<int>| #[trigger]
            next.value(words, at) == rest.value(words, at) - sizes[p],
    ensures
        behind_parts(sizes, x, ranges, p + 1, next),
{
    reveal(behind_parts);
    reveal(part_of);
    let now = sizes.skip(p);
    assert(now[0] == sizes[p] && now.drop_first() =~= sizes.skip(p + 1));
    assert forall|words: WordValues, at: Seq<int>| #[trigger] within(ranges, words, at) implies ({
        let (all, left) = (
            part_of(sizes, x.value(words, at)),
            part_of(sizes.skip(p + 1), next.value(words, at)),
        );
        all.0 == p + 1 + left.0 && all.1 == left.1
    }) by {
        assert(next.value(words, at) == rest.value(words, at) - sizes[p]);
    }
}

/// **Concatenate**: which operand the element is in, and its index there. `sizes` are the operands'
/// lengths along `dim`.
pub fn through_concatenate(
    sizes: &[u64],
    dim: usize,
    index: &[IndexForm],
    ranges: &KnownRanges,
) -> (r: Result<(usize, Vec<IndexForm>), DigitNeed>)
    requires
        dim < index.len(),
    ensures
        r matches Ok(out) ==> out.0 < sizes.len() && out.1.len() == index.len() && forall|
            words: WordValues,
            at: Seq<int>,
        | #[trigger]
            within(*ranges, words, at) ==> {
                let all = values(index@, words, at);
                let there = part_of(lengths(sizes@), all[dim as int]);
                there.0 == out.0 && values(out.1@, words, at) == all.update(dim as int, there.1)
            },
{
    let (mut rest, mut p) = (copied(&index[dim]), 0usize);
    let ghost (x, lens) = (index@[dim as int], lengths(sizes@));
    proof {
        lemma_parts_start(lens, x, *ranges, rest);
    }
    while p < sizes.len()
        invariant
            p <= sizes.len() && dim < index.len() && x == index@[dim as int],
            lens == lengths(sizes@) && behind_parts(lens, x, *ranges, p as int, rest),
        decreases sizes.len() - p,
    {
        reveal(lengths);
        reveal(values);
        let n = sizes[p];
        if is_below(&rest, n, ranges)? {
            proof {
                lemma_part_found(lens, x, *ranges, p as int, rest);
            }
            return Ok((p, with_number(index, dim, rest)));
        }
        if n > i64::MAX as u64 {
            return Err(DigitNeed::Refused);
        }
        let Some(next) = times_plus(&rest, 1, &constant(-(n as i64))) else {
            return Err(DigitNeed::Refused);
        };
        proof {
            lemma_part_passed(lens, x, *ranges, p as int, (rest, next));
        }
        rest = next;
        p += 1;
    }
    Err(DigitNeed::Refused)
}

/// **All gather**: the chip that the element comes from, and its index there. `own` is the length
/// of each chip's operand along `dim`.
pub fn through_gather(own: u64, dim: usize, index: &[IndexForm], ranges: &KnownRanges) -> (r:
    Result<(IndexForm, Vec<IndexForm>), DigitNeed>)
    requires
        dim < index.len(),
    ensures
        r matches Ok(out) ==> own > 0 && out.1.len() == index.len() && forall|
            words: WordValues,
            at: Seq<int>,
        | #[trigger]
            within(*ranges, words, at) ==> {
                let (d, i) = (dim as int, values(index@, words, at));
                &&& out.0.value(words, at) == i[d] / own as int
                &&& values(out.1@, words, at) == i.update(d, i[d] % own as int)
            },
{
    reveal(values);
    let (chip, left) = divided(&index[dim], own, ranges)?;
    let out = with_number(index, dim, left);
    Ok((chip, out))
}

/// Along `split` the exchange adds the chip's number times `piece`.
proof fn lemma_exchanged(
    first: Seq<IndexForm>,
    split: int,
    (chip, piece): (IndexForm, u64),
    more: IndexForm,
)
    requires
        0 <= split < first.len(),
        forall|words: WordValues, at: Seq<int>| #[trigger]
            more.value(words, at) == piece * chip.value(words, at) + first[split].value(words, at),
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger]
            more.value(words, at) == values(first, words, at)[split] + chip.value(words, at)
                * piece as int,
{
    reveal(values);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        more.value(words, at) == values(first, words, at)[split] + chip.value(words, at)
            * piece as int by {
        lemma_mul_is_commutative(piece as int, chip.value(words, at));
    }
}

/// **All to all**: the chip that the element comes from, and its index there, on chip `chip`. Along
/// `concat` the result has one part of length `own` from each chip. Along `split` each chip's
/// operand has one part of length `piece` for each chip.
pub fn through_exchange(
    (concat, own): (usize, u64),
    (split, piece): (usize, u64),
    (chip, index): (&IndexForm, &[IndexForm]),
    ranges: &KnownRanges,
) -> (r: Result<(IndexForm, Vec<IndexForm>), DigitNeed>)
    requires
        concat < index.len() && split < index.len(),
    ensures
        r matches Ok(out) ==> own > 0 && out.1.len() == index.len() && forall|
            words: WordValues,
            at: Seq<int>,
        | #[trigger]
            within(*ranges, words, at) ==> {
                let (a, b, i) = (concat as int, split as int, values(index@, words, at));
                let j = i.update(a, i[a] % own as int);
                &&& out.0.value(words, at) == i[a] / own as int
                &&& values(out.1@, words, at) == j.update(
                    b,
                    j[b] + chip.value(words, at) * piece as int,
                )
            },
{
    reveal(values);
    let (from, left) = divided(&index[concat], own, ranges)?;
    if piece > i64::MAX as u64 {
        return Err(DigitNeed::Refused);
    }
    let first = with_number(index, concat, left);
    let Some(more) = times_plus(chip, piece as i64, &first[split]) else {
        return Err(DigitNeed::Refused);
    };
    let out = with_number(&first, split, more);
    proof {
        lemma_exchanged(first@, split as int, (*chip, piece), more);
    }
    Ok((from, out))
}

// ---------------------------------------------------------------- Products, sums and takes
/// Where `d` stands in the list, if at all; there is no answer if it stands there twice.
fn found_in(list: &[u64], d: u64) -> (r: Option<Option<usize>>)
    ensures
        r matches Some(Some(p)) ==> p < list.len() && list@.contains(d) && list@.index_of(d) == p,
        r matches Some(None) ==> !list@.contains(d),
{
    let (mut found, mut j): (Option<usize>, usize) = (None, 0);
    while j < list.len()
        invariant
            j <= list.len(),
            found matches Some(p) ==> p < j && list@[p as int] == d,
            forall|i: int| 0 <= i < j && #[trigger] list@[i] == d ==> found == Some(i as usize),
        decreases list.len() - j,
    {
        if list[j] == d {
            if found.is_some() {
                return None;
            }
            found = Some(j);
        }
        j += 1;
    }
    proof {
        if let Some(p) = found {
            assert(list@[p as int] == d);
            let i = list@.index_of(d);
            assert(0 <= i < list@.len() && list@[i] == d);
        }
    }
    Some(found)
}

/// Which form dimension `d` of an operand of a product has, as `in_product` says: one of the
/// result's index or of the summed dimensions'. None if there is no such number in the two.
#[verifier::opaque]
spec fn form_read(
    (batch, sum): (Seq<u64>, Seq<u64>),
    first: int,
    (index, bound): (Seq<IndexForm>, Seq<IndexForm>),
    d: nat,
) -> Option<IndexForm> {
    let (list, k) = if batch.contains(d as u64) {
        (index, batch.index_of(d as u64))
    } else if sum.contains(d as u64) {
        (bound, sum.index_of(d as u64))
    } else {
        (index, first + free_below(batch + sum, d))
    };
    if 0 <= k < list.len() {
        Some(list[k])
    } else {
        None
    }
}

/// `out` has the first numbers of the operand's index.
#[verifier::opaque]
spec fn product_front(
    axes: nat,
    (batch, sum): (Seq<u64>, Seq<u64>),
    first: int,
    (index, bound): (Seq<IndexForm>, Seq<IndexForm>),
    out: Seq<IndexForm>,
) -> bool {
    forall|j: int, words: WordValues, at: Seq<int>|
        0 <= j < out.len() ==> #[trigger] out[j].value(words, at) == in_product(
            axes,
            (batch, sum),
            first,
            values(index, words, at),
            values(bound, words, at),
        )[j]
}

proof fn lemma_product_start(
    axes: nat,
    (batch, sum): (Seq<u64>, Seq<u64>),
    first: int,
    (index, bound): (Seq<IndexForm>, Seq<IndexForm>),
    out: Seq<IndexForm>,
)
    requires
        out.len() == 0,
    ensures
        product_front(axes, (batch, sum), first, (index, bound), out),
{
    reveal(product_front);
}

proof fn lemma_product_more(
    axes: nat,
    (batch, sum): (Seq<u64>, Seq<u64>),
    first: int,
    (index, bound): (Seq<IndexForm>, Seq<IndexForm>),
    (out, one): (Seq<IndexForm>, IndexForm),
)
    requires
        product_front(axes, (batch, sum), first, (index, bound), out) && out.len() < axes,
        form_read((batch, sum), first, (index, bound), out.len()) matches Some(from) && forall|
            words: WordValues,
            at: Seq<int>,
        | #[trigger]
            one.value(words, at) == from.value(words, at),
    ensures
        product_front(axes, (batch, sum), first, (index, bound), out.push(one)),
{
    reveal(form_read);
    reveal(in_product);
    reveal(product_front);
    reveal(values);
}

proof fn lemma_product_end(
    axes: nat,
    (batch, sum): (Seq<u64>, Seq<u64>),
    first: int,
    (index, bound): (Seq<IndexForm>, Seq<IndexForm>),
    out: Seq<IndexForm>,
)
    requires
        product_front(axes, (batch, sum), first, (index, bound), out) && out.len() == axes,
    ensures
        forall|words: WordValues, at: Seq<int>| #[trigger]
            values(out, words, at) == in_product(
                axes,
                (batch, sum),
                first,
                values(index, words, at),
                values(bound, words, at),
            ),
{
    reveal(in_product);
    reveal(product_front);
    reveal(values);
    assert forall|words: WordValues, at: Seq<int>| #[trigger]
        values(out, words, at) == in_product(
            axes,
            (batch, sum),
            first,
            values(index, words, at),
            values(bound, words, at),
        ) by {
        assert(values(out, words, at) =~= in_product(
            axes,
            (batch, sum),
            first,
            values(index, words, at),
            values(bound, words, at),
        ));
    }
}

/// Dimension `d` is free if it is in neither list.
proof fn lemma_free_more(batch: Seq<u64>, sum: Seq<u64>, d: nat)
    ensures
        free_below(batch + sum, d + 1) == free_below(batch + sum, d) + if batch.contains(d as u64)
            || sum.contains(d as u64) {
            0nat
        } else {
            1
        },
{
    reveal(free_below);
    let (all, x) = (batch + sum, d as u64);
    if batch.contains(x) {
        assert(all[batch.index_of(x)] == x);
    }
    if sum.contains(x) {
        assert(all[batch.len() + sum.index_of(x)] == x);
    }
    if all.contains(x) {
        let p = all.index_of(x);
        if p < batch.len() {
            assert(batch[p] == x);
        } else {
            assert(sum[p - batch.len()] == x);
        }
    }
}

/// **The index in an operand of `axes` dimensions of a product**, as `in_product` has it. `bound`
/// are the places in the summed dimensions, in the order of `sum`. None if a dimension is named
/// twice, or if one of the two indices is too short.
pub fn through_product(
    axes: usize,
    (batch, sum): (&[u64], &[u64]),
    first: usize,
    index: &[IndexForm],
    bound: &[IndexForm],
) -> (r: Option<Vec<IndexForm>>)
    ensures
        r matches Some(out) ==> out.len() == axes && forall|words: WordValues, at: Seq<int>|
         #[trigger]
            values(out@, words, at) == in_product(
                axes as nat,
                (batch@, sum@),
                first as int,
                values(index@, words, at),
                values(bound@, words, at),
            ),
{
    proof {
        reveal(free_below);
    }
    let (mut out, mut free): (Vec<IndexForm>, usize) = (Vec::new(), 0);
    let ghost (lists, from) = ((batch@, sum@), (index@, bound@));
    proof {
        lemma_product_start(axes as nat, lists, first as int, from, out@);
    }
    while out.len() < axes
        invariant
            out.len() <= axes && free <= out.len(),
            lists == (batch@, sum@) && from == (index@, bound@),
            free == free_below(batch@ + sum@, out.len() as nat),
            product_front(axes as nat, lists, first as int, from, out@),
        decreases axes - out.len(),
    {
        reveal(form_read);
        let d = out.len();
        let (in_batch, in_sum) = (found_in(batch, d as u64)?, found_in(sum, d as u64)?);
        let one = if let Some(p) = in_batch {
            if p >= index.len() {
                return None;
            }
            copied(&index[p])
        } else if let Some(p) = in_sum {
            if p >= bound.len() {
                return None;
            }
            copied(&bound[p])
        } else {
            let p = first.checked_add(free)?;
            if p >= index.len() {
                return None;
            }
            copied(&index[p])
        };
        proof {
            lemma_free_more(batch@, sum@, d as nat);
            lemma_product_more(axes as nat, lists, first as int, from, (out@, one));
        }
        if in_batch.is_none() && in_sum.is_none() {
            free += 1;
        }
        out.push(one);
    }
    proof {
        lemma_product_end(axes as nat, lists, first as int, from, out@);
    }
    Some(out)
}

/// **The index in the operand of a reduction** over `dims`, which are at `bound`.
pub fn through_reduction(axes: usize, dims: &[u64], index: &[IndexForm], bound: &[IndexForm]) -> (r:
    Option<Vec<IndexForm>>)
    ensures
        r matches Some(out) ==> out.len() == axes && forall|words: WordValues, at: Seq<int>|
         #[trigger]
            values(out@, words, at) == in_reduction(
                axes as nat,
                dims@,
                values(index@, words, at),
                values(bound@, words, at),
            ),
{
    proof {
        reveal(in_reduction);
    }
    let none: Vec<u64> = Vec::new();
    let out = through_product(axes, (&none, dims), 0, index, bound)?;
    assert(none@ =~= Seq::<u64>::empty());
    Some(out)
}

/// **A take of whole rows**: the index of the operand is the row `at`, then the result's index from
/// number `skip` on. None unless `at` is known to be one of the operand's `rows`.
pub fn through_take(
    rows: u64,
    at: &IndexForm,
    skip: usize,
    index: &[IndexForm],
    ranges: &KnownRanges,
) -> (r: Option<Vec<IndexForm>>)
    requires
        skip <= index.len(),
    ensures
        r matches Some(out) ==> out.len() == 1 + index.len() - skip && forall|
            words: WordValues,
            d: Seq<int>,
        | #[trigger]
            within(*ranges, words, d) ==> values(out@, words, d) == seq![
                clamped(at.value(words, d), rows as int),
            ] + values(index@, words, d).skip(skip as int),
{
    reveal(values);
    proof {
        reveal(clamped);
    }
    if !is_inside(at, rows, ranges) {
        return None;
    }
    let mut out: Vec<IndexForm> = Vec::new();
    out.push(copied(at));
    let mut j = skip;
    while j < index.len()
        invariant
            skip <= j <= index.len() && out.len() == 1 + j - skip,
            forall|words: WordValues, d: Seq<int>| #[trigger]
                out@[0].value(words, d) == at.value(words, d),
            forall|i: int, words: WordValues, d: Seq<int>|
                1 <= i < out.len() ==> #[trigger] out@[i].value(words, d) == index@[skip + i
                    - 1].value(words, d),
        decreases index.len() - j,
    {
        out.push(copied(&index[j]));
        j += 1;
    }
    proof {
        assert forall|words: WordValues, d: Seq<int>| #[trigger]
            within(*ranges, words, d) implies values(out@, words, d) == seq![
            clamped(at.value(words, d), rows as int),
        ] + values(index@, words, d).skip(skip as int) by {
            assert(0 <= at.value(words, d) < rows);
            assert(out@[0].value(words, d) == at.value(words, d));
            assert(values(out@, words, d) =~= seq![clamped(at.value(words, d), rows as int)]
                + values(index@, words, d).skip(skip as int));
        }
    }
    Some(out)
}

} // verus!
