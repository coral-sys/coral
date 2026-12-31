//! **No two columns of a block share a byte**, looked at once at verified startup, pair by pair, by
//! their numbers ([`columns_apart`]). Two lie apart when one ends before the other begins, or when
//! they go in step and each word of the one lies between two of the other, as the elements of one
//! row do.
use crate::column::Column;
#[cfg(verus_keep_ghost)]
use crate::column::apart;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::word_width;
use coral_spec::model::value::WordKindData;
use vstd::prelude::*;

verus! {

/// The columns lie in a block of `len` bytes, each two of them apart.
#[verifier::opaque]
pub open spec fn laid_out(cs: Seq<Column>, len: int) -> bool {
    &&& forall|i: int| 0 <= i < cs.len() ==> (#[trigger] cs[i]).wf(len)
    &&& forall|i: int, k: int|
        0 <= i < cs.len() && 0 <= k < cs.len() && i != k ==> apart(
            #[trigger] cs[i],
            #[trigger] cs[k],
        )
}

/// The bytes of a word.
pub(crate) fn width_of(k: WordKindData) -> (w: usize)
    ensures
        w == word_width(k.den()),
{
    match k {
        WordKindData::U8 => 1,
        WordKindData::U32 | WordKindData::I32 => 4,
        WordKindData::U64 | WordKindData::I64 => 8,
    }
}

/// The byte after the last word of `c`, if `c` lies in a block of `len` bytes.
fn end_of(c: &Column, len: usize) -> (r: Option<usize>)
    ensures
        r matches Some(end) ==> c.wf(len as int) && end <= len && (c.n > 0 ==> end == c.first(
            c.n - 1,
        ) + c.width()) && (c.n == 0 ==> end == 0),
{
    let w = width_of(c.kind);
    if w > c.step {
        return None;
    }
    if c.n == 0 {
        return Some(0);
    }
    let end = (c.n - 1).checked_mul(c.step)?.checked_add(c.at)?.checked_add(w)?;
    if end <= len {
        Some(end)
    } else {
        None
    }
}

/// `c` ends before `d` begins.
proof fn lemma_before(c: Column, d: Column)
    requires
        c.n > 0 ==> c.first(c.n - 1) + c.width() <= d.at,
        c.width() <= c.step,
    ensures
        apart(c, d) && apart(d, c),
{
    reveal(apart);
    assert forall|i: int, k: int, j: int| !(#[trigger] c.has(i, j) && #[trigger] d.has(k, j)) by {
        if c.has(i, j) && d.has(k, j) {
            vstd::arithmetic::mul::lemma_mul_inequality(i, c.n - 1, c.step as int);
            vstd::arithmetic::mul::lemma_mul_nonnegative(k, d.step as int);
        }
    }
}

/// `c` and `d` go in step, and `d`'s words begin `d.at - c.at` bytes after `c`'s, within one step.
proof fn lemma_in_step(c: Column, d: Column)
    requires
        c.step == d.step && c.width() <= d.at - c.at && d.at - c.at + d.width() <= c.step,
    ensures
        apart(c, d) && apart(d, c),
{
    reveal(apart);
    let step = c.step as int;
    assert forall|i: int, k: int, j: int| !(#[trigger] c.has(i, j) && #[trigger] d.has(k, j)) by {
        if c.has(i, j) && d.has(k, j) {
            if i < k {
                vstd::arithmetic::mul::lemma_mul_inequality(i + 1, k, step);
                vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(step, i, 1);
            } else if k < i {
                vstd::arithmetic::mul::lemma_mul_inequality(k + 1, i, step);
                vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(step, k, 1);
            }
        }
    }
}

/// Whether `c` and `d`, which end at `c_end` and `d_end`, share no byte.
fn are_apart(c: &Column, d: &Column, ends: (usize, usize)) -> (r: bool)
    requires
        c.n > 0 ==> ends.0 == c.first(c.n - 1) + c.width(),
        d.n > 0 ==> ends.1 == d.first(d.n - 1) + d.width(),
        c.width() <= c.step && d.width() <= d.step,
    ensures
        r ==> apart(*c, *d) && apart(*d, *c),
{
    if c.n == 0 || ends.0 <= d.at {
        proof {
            if c.n == 0 {
                reveal(apart);
            } else {
                lemma_before(*c, *d);
            }
        }
        return true;
    }
    if d.n == 0 || ends.1 <= c.at {
        proof {
            if d.n == 0 {
                reveal(apart);
            } else {
                lemma_before(*d, *c);
            }
        }
        return true;
    }
    let (wc, wd) = (width_of(c.kind), width_of(d.kind));
    if c.step != d.step {
        return false;
    }
    if c.at <= d.at {
        if wc <= d.at - c.at && d.at - c.at <= c.step - wd {
            proof {
                lemma_in_step(*c, *d);
            }
            return true;
        }
    } else if wd <= c.at - d.at && c.at - d.at <= c.step - wc {
        proof {
            lemma_in_step(*d, *c);
        }
        return true;
    }
    false
}

/// **Whether the columns lie in a block of `len` bytes, each two apart.** Once a plan, at verified
/// startup.
pub fn columns_apart(cs: &[Column], len: usize) -> (r: bool)
    ensures
        r ==> laid_out(cs@, len as int),
{
    proof {
        reveal(laid_out);
    }
    let mut ends: Vec<usize> = Vec::new();
    let mut i: usize = 0;
    while i < cs.len()
        invariant
            i <= cs@.len() && ends@.len() == i,
            forall|x: int|
                0 <= x < i ==> (#[trigger] cs@[x]).wf(len as int) && (cs@[x].n > 0 ==> ends@[x]
                    == cs@[x].first(cs@[x].n - 1) + cs@[x].width()),
            forall|x: int, y: int|
                0 <= x < i && 0 <= y < i && x != y ==> apart(#[trigger] cs@[x], #[trigger] cs@[y]),
        decreases cs@.len() - i,
    {
        let Some(end) = end_of(&cs[i], len) else {
            return false;
        };
        let mut k: usize = 0;
        while k < i
            invariant
                k <= i && i < cs@.len() && ends@.len() == i && cs@[i as int].wf(len as int),
                cs@[i as int].n > 0 ==> end == cs@[i as int].first(cs@[i as int].n - 1)
                    + cs@[i as int].width(),
                forall|x: int|
                    0 <= x < i ==> (#[trigger] cs@[x]).wf(len as int) && (cs@[x].n > 0 ==> ends@[x]
                        == cs@[x].first(cs@[x].n - 1) + cs@[x].width()),
                forall|x: int|
                    0 <= x < k ==> apart(#[trigger] cs@[x], cs@[i as int]) && apart(
                        cs@[i as int],
                        cs@[x],
                    ),
            decreases i - k,
        {
            if !are_apart(&cs[k], &cs[i], (ends[k], end)) {
                return false;
            }
            k += 1;
        }
        ends.push(end);
        i += 1;
    }
    true
}

} // verus!
