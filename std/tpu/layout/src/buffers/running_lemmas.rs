//! **The proofs of the functions in [`running`](super::running)**, each called from there.
#[cfg(verus_keep_ghost)]
use super::buffer::*;
#[cfg(verus_keep_ghost)]
use super::cell::*;
#[cfg(verus_keep_ghost)]
use super::part::*;
#[cfg(verus_keep_ghost)]
use super::places::*;
#[cfg(verus_keep_ghost)]
use super::products::*;
#[cfg(verus_keep_ghost)]
use super::*;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, volume};
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{lemma_fundamental_div_mod, lemma_fundamental_div_mod_converse};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::set_lib::{lemma_int_range, set_int_range};

verus! {

// ---- Numbers of places
/// The number of elements of the first `d` dimensions, from that of one fewer.
pub(super) proof fn lemma_volume_in(s: Seq<u64>, d: int)
    requires
        0 <= d <= s.len(),
    ensures
        d == 0 ==> volume(s.take(d)) == 1,
        0 < d ==> volume(s.take(d)) == volume(s.take(d - 1)) * s[d - 1],
        0 < d && all_some(s) && u64::MAX < volume(s.take(d - 1)) ==> u64::MAX < volume(s.take(d)),
{
    lemma_volume_last(s.take(d));
    if 0 < d {
        assert(s.take(d).drop_last() =~= s.take(d - 1));
        if all_some(s) && u64::MAX < volume(s.take(d - 1)) {
            lemma_signs(volume(s.take(d - 1)), s[d - 1] as int);
        }
    }
}

/// The number of a place in the first `d` dimensions, from that in one fewer.
pub(super) proof fn lemma_number_in(s: Seq<u64>, d: int, i: Seq<int>)
    requires
        0 < d <= s.len(),
        inside(s, i),
        volume(s.take(d)) <= u64::MAX,
        all_some(s),
    ensures
        flat(s.take(d), i.take(d)) == flat(s.take(d - 1), i.take(d - 1)) * s[d - 1] + i[d - 1],
        flat(s.take(d), i.take(d)) < volume(s.take(d)),
        0 <= flat(s.take(d - 1), i.take(d - 1)) * s[d - 1],
        volume(s.take(d - 1)) <= u64::MAX,
{
    let (t, j) = (s.take(d), i.take(d));
    lemma_inside(s, i);
    lemma_inside(t, j);
    assert(inside(t, j)) by {
        assert forall|k: int| 0 <= k < j.len() implies 0 <= #[trigger] j[k] < t[k] by {
            assert(j[k] == i[k]);
        }
    }
    lemma_flat(t, j);
    lemma_flat_last(t, j);
    lemma_volume_last(t);
    let (u, h) = (t.drop_last(), j.drop_last());
    assert(u =~= s.take(d - 1));
    assert(h =~= i.take(d - 1));
    lemma_inside(u, h);
    assert(inside(u, h)) by {
        assert forall|k: int| 0 <= k < h.len() implies 0 <= #[trigger] h[k] < u[k] by {
            assert(h[k] == i[k]);
        }
    }
    lemma_flat(u, h);
    assert(all_some(u)) by {
        assert forall|k: int| 0 <= k < u.len() implies 0 < #[trigger] u[k] by {
            assert(u[k] == s[k]);
        }
    }
    lemma_volume_some(u);
    assert(0 < s[d - 1]);
    lemma_signs(volume(u), s[d - 1] as int);
    lemma_signs(flat(u, h), s[d - 1] as int);
}

// ---- Cells
/// The digits that were put together one by one are those of the cell.
pub(super) proof fn lemma_cell_of(l: StretchLayout, c: int, y: Seq<int>, d: Seq<u64>)
    requires
        fits(l),
        0 <= c < CHIPS,
        inside(shape(l), y),
        d.len() == l.digits@.len(),
        forall|i: int| 0 <= i < d.len() && is_chip(l, i) ==> #[trigger] d[i] == share(l, c),
        forall|g: int, i: int| #[trigger] stands(l, g, i) ==> d[i] == digits_at(l, c, y)[i],
    ensures
        all_some(l.digits@),
        inside(l.digits@, ints(d)),
        l.digits@.take(d.len() as int) == l.digits@,
        ints(d).take(d.len() as int) == ints(d),
        flat(l.digits@, ints(d)) == cell_at(l, c, y),
{
    reveal(fits);
    reveal(cell_at);
    let want = digits_at(l, c, y);
    assert forall|i: int| 0 <= i < d.len() implies ints(d)[i] == want[i] by {
        assert(placed(l, i));
        if !is_chip(l, i) {
            let g = choose|g: int| stands(l, g, i);
            assert(stands(l, g, i));
        }
    }
    assert(ints(d) =~= want);
    lemma_digits_inside(l, c, y);
    assert(l.digits@.take(d.len() as int) =~= l.digits@);
    assert(ints(d).take(d.len() as int) =~= ints(d));
}

// ---- Runs of neighbours
/// **Neighbours of the last dimension are neighbours in the buffer.**
proof fn lemma_run(l: StretchLayout, c: int, h: int, j: int)
    requires
        fits(l),
        runs_on(l),
        0 <= h,
        0 <= j < l.digits@.last(),
    ensures
        cell_at(l, c, unflat(shape(l), h * l.digits@.last() + j)) == cell_at(
            l,
            c,
            unflat(shape(l), h * l.digits@.last()),
        ) + j,
{
    lemma_unflat_last(shape(l), h * l.digits@.last() + j);
    lemma_unflat_last(shape(l), h * l.digits@.last());
    reveal(cell_at);
    let (s, t, m) = (l.digits@, shape(l), l.digits@.last() as int);
    let (g, i) = (l.array@.len() - 1, s.len() - 1);
    assert(t.last() == s.last());
    lemma_turned(h, m);
    lemma_fundamental_div_mod_converse(h * m + j, m, h, j);
    lemma_fundamental_div_mod_converse(h * m, m, h, 0);
    let front = unflat(t.drop_last(), h);
    lemma_unflat_len(t.drop_last(), h);
    let (y, z) = (unflat(t, h * m + j), unflat(t, h * m));
    assert(y == front.push(j) && z == front.push(0));
    let (d, e) = (digits_at(l, c, y), digits_at(l, c, z));
    assert(stands(l, g, i));
    lemma_digit(l, c, y, g, i);
    lemma_digit(l, c, z, g, i);
    assert(d =~= e.update(i, j)) by {
        assert forall|k: int| 0 <= k < d.len() && k != i implies d[k] == e[k] by {
            reveal(fits);
            assert(placed(l, k));
            if !is_chip(l, k) {
                let f = choose|f: int| stands(l, f, k);
                assert(stands(l, f, k));
                lemma_digit(l, c, y, f, k);
                lemma_digit(l, c, z, f, k);
                assert(f != g);
                assert(y[f] == front[f] && z[f] == front[f]);
            }
        }
    }
    lemma_flat_update(s, e, i, j);
    assert((j - 0) * 1 == j);
}

/// How many neighbours go at once, and that they are neighbours.
pub(super) open(super) spec fn run_of(l: StretchLayout) -> int {
    if runs_on(l) {
        l.digits@.last() as int
    } else {
        1
    }
}

/// Byte `b` of run `h`.
proof fn lemma_run_byte(l: StretchLayout, c: int, h: int, b: int)
    requires
        fits(l),
        0 <= c < CHIPS,
        0 <= h,
        0 <= b < wide(l) * run_of(l),
        h * run_of(l) + run_of(l) <= volume(shape(l)),
    ensures
        byte_at(l, c, wide(l) * (h * run_of(l)) + b) == wide(l) * cell_at(
            l,
            c,
            unflat(shape(l), h * run_of(l)),
        ) + b,
{
    lemma_width(l.element);
    let (w, m, k) = (wide(l), run_of(l), h * run_of(l));
    assert(0 < w);
    lemma_fundamental_div_mod(b, w);
    let (j, r) = (b / w, b % w);
    lemma_digit_below(j, m, r, w);
    lemma_times_sum(w, k, j);
    lemma_fundamental_div_mod_converse(w * k + b, w, k + j, r);
    if runs_on(l) {
        lemma_run(l, c, h, j);
    } else {
        assert(j == 0);
    }
    lemma_times_sum(w, cell_at(l, c, unflat(shape(l), k)), j);
}

/// A run has a cell, and the array is made of whole runs.
pub(super) proof fn lemma_run_length(l: StretchLayout)
    requires
        fits(l),
    ensures
        1 <= run_of(l) <= volume(shape(l)),
        (volume(shape(l)) / run_of(l)) * run_of(l) == volume(shape(l)),
{
    let (s, run) = (shape(l), run_of(l));
    lemma_volume_last(s);
    lemma_shape_some(l);
    lemma_volume_some(s);
    if runs_on(l) {
        let g = l.array@.len() - 1;
        assert(stands(l, g, l.digits@.len() - 1));
        assert(0 < s[g] && s.last() == run);
        let front = s.drop_last();
        assert(all_some(front)) by {
            assert forall|d: int| 0 <= d < front.len() implies 0 < #[trigger] front[d] by {
                assert(front[d] == s[d]);
            }
        }
        lemma_volume_some(front);
        lemma_signs(volume(front), run);
        lemma_turned(volume(front), run);
        lemma_fundamental_div_mod_converse(volume(s), run, volume(front), 0);
    }
}

/// Where run `h` of chip `c` begins, in its array and in the buffer: the whole run is in both.
pub(super) proof fn lemma_run_there(l: StretchLayout, c: int, h: int)
    requires
        fits(l),
        0 <= c < CHIPS,
        0 <= h,
        1 <= run_of(l),
        h * run_of(l) + run_of(l) <= volume(shape(l)),
    ensures
        ({
            let (w, k, run) = (wide(l), h * run_of(l), run_of(l));
            let cell = cell_at(l, c, unflat(shape(l), k));
            &&& 0 <= k < volume(shape(l)) && all_some(shape(l)) && 1 <= w <= 8
            &&& inside(shape(l), unflat(shape(l), k))
            &&& 0 <= cell < cells(l) <= buffer_bytes(l)
            &&& 0 <= w * cell && w * cell + w * run <= buffer_bytes(l)
            &&& w * k + w * run <= array_bytes(l)
        }),
{
    let (w, k, run, v) = (wide(l), h * run_of(l), run_of(l), volume(shape(l)));
    lemma_shape_some(l);
    lemma_width(l.element);
    lemma_signs(h, run);
    lemma_unflat(shape(l), k);
    lemma_back(l, c, unflat(shape(l), k));
    let cell = cell_at(l, c, unflat(shape(l), k));
    lemma_signs(w, cells(l));
    lemma_signs(w, cell);
    lemma_signs(w, k);
    lemma_signs(w, run);
    lemma_times_sum(w, k, run);
    lemma_grows(k + run, v, w);
    let b = w * run - 1;
    lemma_byte(l, c, w * k + b);
    lemma_run_byte(l, c, h, b);
}

/// The bytes so far are the part's.
pub(super) open(super) spec fn begun(
    l: StretchLayout,
    c: int,
    bytes: Seq<u8>,
    out: Seq<u8>,
) -> bool {
    forall|b: int| 0 <= b < out.len() ==> #[trigger] out[b] == bytes[byte_at(l, c, b)]
}

/// With run `h` behind the runs before it, the bytes so far are the part's.
pub(super) proof fn lemma_add_run(l: StretchLayout, c: int, bytes: Seq<u8>, was: Seq<u8>, h: int)
    requires
        fits(l),
        0 <= c < CHIPS,
        0 <= h,
        1 <= run_of(l),
        h * run_of(l) + run_of(l) <= volume(shape(l)),
        bytes.len() == buffer_bytes(l),
        was.len() == wide(l) * (h * run_of(l)),
        begun(l, c, bytes, was),
    ensures
        ({
            let first = wide(l) * cell_at(l, c, unflat(shape(l), h * run_of(l)));
            let out = was + bytes.subrange(first, first + wide(l) * run_of(l));
            &&& out.len() == wide(l) * (h * run_of(l)) + wide(l) * run_of(l)
            &&& begun(l, c, bytes, out)
        }),
{
    lemma_run_there(l, c, h);
    lemma_signs(wide(l), run_of(l));
    let first = wide(l) * cell_at(l, c, unflat(shape(l), h * run_of(l)));
    let piece = bytes.subrange(first, first + wide(l) * run_of(l));
    let out = was + piece;
    assert forall|b: int| 0 <= b < out.len() implies #[trigger] out[b] == bytes[byte_at(
        l,
        c,
        b,
    )] by {
        if b < was.len() {
            assert(out[b] == was[b]);
        } else {
            let j = b - was.len();
            lemma_run_byte(l, c, h, j);
            assert(out[b] == piece[j]);
        }
    }
}

/// From one run to the next, in cells and in bytes.
pub(super) proof fn lemma_next_run(h: int, steps: int, run: int, w: int)
    requires
        h < steps,
        0 <= run,
    ensures
        h * run + run <= steps * run,
        w * ((h + 1) * run) == w * (h * run) + w * run,
{
    lemma_grows(h + 1, steps, run);
    lemma_times_sum(run, h, 1);
    lemma_times_sum(w, h * run, run);
}

/// A chip's array has no more elements than the buffer, and no fewer bytes than elements.
pub(super) proof fn lemma_no_more(l: StretchLayout)
    requires
        fits(l),
    ensures
        0 < volume(shape(l)) <= cells(l),
        volume(shape(l)) <= wide(l) * volume(shape(l)) <= wide(l) * cells(l),
        all_some(shape(l)),
{
    lemma_width(l.element);
    let (t, v, n) = (shape(l), volume(shape(l)), cells(l));
    lemma_shape_some(l);
    lemma_volume_some(t);
    lemma_buffer_some(l);
    lemma_factor(wide(l), n);
    let f = |k: int| cell_at(l, 0, unflat(t, k));
    let (from, to) = (set_int_range(0, v), set_int_range(0, n));
    lemma_int_range(0, v);
    lemma_int_range(0, n);
    assert forall|k: int| #[trigger] from.contains(k) implies to.contains(f(k)) by {
        lemma_unflat(t, k);
        lemma_back(l, 0, unflat(t, k));
    }
    assert forall|j: int, k: int| from.contains(j) && from.contains(k) && f(j) == f(k) implies j
        == k by {
        lemma_unflat(t, j);
        lemma_unflat(t, k);
        lemma_back(l, 0, unflat(t, j));
        lemma_back(l, 0, unflat(t, k));
    }
    lemma_injective(from, to, f);
    lemma_signs(wide(l), v);
    lemma_grows(v, n, wide(l));
}

/// An injective map into a finite set.
proof fn lemma_injective(from: Set<int>, to: Set<int>, f: spec_fn(int) -> int)
    requires
        from.finite() && to.finite(),
        forall|k: int| #[trigger] from.contains(k) ==> to.contains(f(k)),
        forall|j: int, k: int| from.contains(j) && from.contains(k) && f(j) == f(k) ==> j == k,
    ensures
        from.len() <= to.len(),
    decreases from.len(),
{
    if from.len() > 0 {
        let k = from.choose();
        let (a, b) = (from.remove(k), to.remove(f(k)));
        assert forall|j: int| #[trigger] a.contains(j) implies b.contains(f(j)) by {
            assert(from.contains(j));
            if f(j) == f(k) {
                assert(j == k);
            }
        }
        lemma_injective(a, b, f);
    }
}

// ---- Blocks
/// What stretch `k` has in each block, and its cells, are no more than the buffer's bytes.
pub(super) proof fn lemma_each_of(b: BufferLayout, k: int)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
    ensures
        all_some(b.stretches@[k].digits@),
        cells(b.stretches@[k]) <= all_bytes(b),
        0 <= begins(b, k),
        begins(b, k + 1) == begins(b, k) + bytes_each(b.stretches@[k], b.blocks as int),
        0 < bytes_each(b.stretches@[k], b.blocks as int),
        begins(b, k + 1) <= block_bytes(b) <= all_bytes(b),
{
    let l = b.stretches@[k];
    let (n, each, whole) = (b.blocks as int, cells(l) / (b.blocks as int), block_bytes(b));
    let w = wide(l);
    lemma_width(l.element);
    lemma_each(b, k);
    lemma_begins(b, 0, k);
    lemma_begins(b, k, b.stretches@.len() as int);
    reveal(fits);
    lemma_signs(w, each);
    lemma_signs(n, whole);
    lemma_grows(each, w * each, n);
    lemma_grows(w * each, whole, n);
}

/// With what stretch `k` has in block `q` behind what it has in the blocks before, the bytes so far
/// are the stretch's.
pub(super) proof fn lemma_gather(b: BufferLayout, k: int, q: int, bytes: Seq<u8>, was: Seq<u8>)
    requires
        all_fit(b),
        0 <= k < b.stretches@.len(),
        0 <= q < b.blocks,
        bytes.len() == all_bytes(b),
        was.len() == q * bytes_each(b.stretches@[k], b.blocks as int),
        forall|m: int| 0 <= m < was.len() ==> #[trigger] was[m] == bytes[byte_in(b, k, m)],
    ensures
        ({
            let each = bytes_each(b.stretches@[k], b.blocks as int);
            let first = q * block_bytes(b) + begins(b, k);
            let out = was + bytes.subrange(first, first + each);
            &&& 0 <= q * block_bytes(b) <= first && first + each <= bytes.len()
            &&& out.len() == (q + 1) * each
            &&& forall|m: int| 0 <= m < out.len() ==> #[trigger] out[m] == bytes[byte_in(b, k, m)]
        }),
{
    let each = bytes_each(b.stretches@[k], b.blocks as int);
    let first = q * block_bytes(b) + begins(b, k);
    lemma_each_of(b, k);
    lemma_at(b, k, q, each - 1);
    lemma_signs(q, block_bytes(b));
    lemma_times_sum(each, q, 1);
    let run = bytes.subrange(first, first + each);
    let out = was + run;
    assert forall|m: int| 0 <= m < out.len() implies #[trigger] out[m] == bytes[byte_in(
        b,
        k,
        m,
    )] by {
        if m < was.len() {
            assert(out[m] == was[m]);
        } else {
            lemma_at(b, k, q, m - was.len());
            assert(out[m] == run[m - was.len()]);
        }
    }
}

} // verus!
