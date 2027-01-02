//! **A buffer that lies on each chip as on the one device** ([`is_plain`]): byte `k` of what comes
//! from a chip is byte `k` of the buffer. So one chip's array can be read as the whole buffer.
#[cfg(verus_keep_ghost)]
use super::buffer::*;
#[cfg(verus_keep_ghost)]
use super::cell::*;
#[cfg(verus_keep_ghost)]
use super::part::*;
#[cfg(verus_keep_ghost)]
use super::places::*;
use super::running::check_buffer;
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, volume};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_fundamental_div_mod;
use vstd::prelude::*;

verus! {

/// The digits stand in the array in their own order.
spec fn rising(l: StretchLayout) -> bool {
    forall|g: int, h: int, i: int, j: int| #[trigger]
        stands(l, g, i) && #[trigger] stands(l, h, j) && g < h ==> i < j
}

/// The first `m` digits, without the chips', are the first `n` dimensions.
spec fn up_to(l: StretchLayout, m: int, n: int) -> bool {
    &&& 0 <= m <= l.digits@.len() && 0 <= n <= l.array@.len()
    &&& forall|g: int, i: int| #[trigger] stands(l, g, i) ==> (g < n <==> i < m)
}

/// Then a place has one number in both, and both have as many cells.
proof fn lemma_up_to(l: StretchLayout, c: int, y: Seq<int>, m: int, n: int)
    requires
        fits(l),
        rising(l),
        l.digits@[l.chip as int] == 1,
        0 <= c < CHIPS,
        inside(shape(l), y),
        up_to(l, m, n),
    ensures
        volume(l.digits@.take(m)) == volume(shape(l).take(n)),
        flat(l.digits@.take(m), digits_at(l, c, y).take(m)) == flat(shape(l).take(n), y.take(n)),
    decreases m + n,
{
    let (s, d, t) = (l.digits@, digits_at(l, c, y), shape(l));
    lemma_inside(t, y);
    lemma_volume_last(s.take(m));
    lemma_volume_last(t.take(n));
    lemma_flat_last(s.take(m), d.take(m));
    lemma_flat_last(t.take(n), y.take(n));
    if 0 < m {
        assert(s.take(m).drop_last() =~= s.take(m - 1));
        assert(d.take(m).drop_last() =~= d.take(m - 1));
    }
    if 0 < n {
        assert(t.take(n).drop_last() =~= t.take(n - 1));
        assert(y.take(n).drop_last() =~= y.take(n - 1));
        assert(0 <= y[n - 1] < t[n - 1]);
    }
    if 0 < n && l.array@[n - 1] is None {
        lemma_up_to(l, c, y, m, n - 1);
    } else if 0 < m && is_chip(l, m - 1) {
        assert forall|g: int, i: int| #[trigger] stands(l, g, i) implies (g < n <==> i < m - 1) by {
            reveal(fits);
        }
        lemma_share(l, c);
        lemma_up_to(l, c, y, m - 1, n);
    } else if 0 < m {
        reveal(fits);
        let k = m - 1;
        assert(placed(l, k));
        let g = choose|g: int| stands(l, g, k);
        assert(stands(l, g, k));
        assert(l.array@[n - 1] is Some);
        let i = l.array@[n - 1]->Some_0 as int;
        assert(stands(l, n - 1, i));
        assert(g == n - 1 && i == m - 1);
        lemma_digit(l, c, y, n - 1, m - 1);
        lemma_up_to(l, c, y, m - 1, n - 1);
    } else if 0 < n {
        let i = l.array@[n - 1]->Some_0 as int;
        assert(stands(l, n - 1, i));
    }
}

/// **Such a layout changes nothing**: each chip has the bytes as they are.
proof fn lemma_plain(l: StretchLayout, c: int, bytes: Seq<u8>)
    requires
        fits(l),
        rising(l),
        l.digits@[l.chip as int] == 1,
        0 <= c < CHIPS,
        bytes.len() == buffer_bytes(l),
    ensures
        part(l, c, bytes) == bytes,
{
    let (s, t, w) = (l.digits@, shape(l), wide(l));
    lemma_shape_some(l);
    lemma_array_some(l);
    assert(s.take(s.len() as int) =~= s && t.take(t.len() as int) =~= t);
    assert(up_to(l, s.len() as int, t.len() as int)) by {
        reveal(fits);
    }
    let zero = unflat(t, 0);
    lemma_volume_some(t);
    lemma_unflat(t, 0);
    lemma_up_to(l, c, zero, s.len() as int, t.len() as int);
    assert(cells(l) == volume(t));
    reveal(part);
    assert forall|b: int| 0 <= b < bytes.len() implies #[trigger] part(l, c, bytes)[b]
        == bytes[b] by {
        lemma_byte(l, c, b);
        let y = unflat(t, b / w);
        lemma_unflat(t, b / w);
        lemma_inside(t, y);
        lemma_up_to(l, c, y, s.len() as int, t.len() as int);
        assert(digits_at(l, c, y).take(s.len() as int) =~= digits_at(l, c, y));
        assert(y.take(t.len() as int) =~= y);
        reveal(cell_at);
        assert(cell_at(l, c, y) == b / w);
    }
    assert(part(l, c, bytes) =~= bytes);
}

/// Whether the digits rise.
fn is_rising(l: &StretchLayout) -> (r: bool)
    ensures
        r ==> rising(*l),
{
    let many = l.array.len();
    let mut last: Option<usize> = None;
    let mut n: usize = 0;
    while n < many
        invariant
            many == l.array@.len(),
            n <= many,
            forall|g: int, i: int| #[trigger]
                stands(*l, g, i) && g < n ==> (last matches Some(x) && i <= x),
            forall|g: int, h: int, i: int, j: int| #[trigger]
                stands(*l, g, i) && #[trigger] stands(*l, h, j) && g < h < n ==> i < j,
        decreases many - n,
    {
        if let Some(i) = l.array[n] {
            if let Some(before) = last {
                if i <= before {
                    return false;
                }
            }
            last = Some(i);
        }
        n += 1;
    }
    true
}

/// On each chip it lies as on the one device: what comes from a chip is the buffer.
#[verifier::opaque]
pub open spec fn is_plain_layout(b: BufferLayout) -> bool {
    forall|c: int, whole: Seq<u8>|
        0 <= c < CHIPS && whole.len() == all_bytes(b) ==> #[trigger] part_in(b, 0, c, whole)
            == whole
}

/// One stretch in one block, whole on each chip and with its dimensions in the order of its digits.
proof fn lemma_is_plain(b: BufferLayout)
    requires
        all_fit(b) && b.blocks == 1 && b.stretches@.len() == 1,
        rising(b.stretches@[0]),
        b.stretches@[0].digits@[b.stretches@[0].chip as int] == 1,
    ensures
        is_plain_layout(b),
        forall|c: int, whole: Seq<u8>|
            0 <= c < CHIPS && whole.len() == all_bytes(b) ==> #[trigger] part_in(b, 0, c, whole)
                == whole,
{
    lemma_each(b, 0);
    assert forall|c: int, whole: Seq<u8>|
        0 <= c < CHIPS && whole.len() == all_bytes(b) implies #[trigger] part_in(b, 0, c, whole)
        == whole by {
        lemma_one_block(b, 0, whole);
        assert(begins(b, 0) == 0 && begins(b, 1) == all_bytes(b));
        assert(whole.subrange(0, whole.len() as int) =~= whole);
        lemma_plain(b.stretches@[0], c, whole);
    }
    reveal(is_plain_layout);
}

/// **Whether the buffer lies on each chip as on the one device**: one block of one stretch, whole
/// on each chip, its dimensions in the order of its digits.
pub fn is_plain(b: &BufferLayout) -> (r: bool)
    ensures
        r ==> all_fit(*b) && b.stretches@.len() == 1 && is_plain_layout(*b),
        r ==> forall|c: int, whole: Seq<u8>|
            0 <= c < CHIPS && whole.len() == all_bytes(*b) ==> #[trigger] part_in(*b, 0, c, whole)
                == whole,
{
    if b.blocks != 1 || b.stretches.len() != 1 || check_buffer(b).is_none() {
        return false;
    }
    let l = &b.stretches[0];
    proof {
        lemma_each(*b, 0);
        lemma_group(*l);
    }
    if l.digits[l.chip] != 1 || !is_rising(l) {
        return false;
    }
    proof {
        lemma_is_plain(*b);
    }
    true
}

} // verus!
