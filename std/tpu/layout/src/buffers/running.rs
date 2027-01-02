//! **The functions that run**: whether a layout is right, the lengths of a chip's array, and the
//! bytes of a part ([`part_of`]), by runs of neighbouring cells.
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
use super::running_lemmas::*;
use super::*;
use coral_tpu_words::shapes::Element;
#[cfg(verus_keep_ghost)]
use coral_tpu_words::shapes::{flat, inside, unflat, volume, width};
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// Whether both are the same digit, or both none.
pub(crate) fn same_digit(a: Option<usize>, b: Option<usize>) -> (r: bool)
    ensures
        r == (a == b),
{
    match (a, b) {
        (Some(x), Some(y)) => x == y,
        (None, None) => true,
        _ => false,
    }
}

/// The bytes of one element.
pub fn width_of(e: Element) -> (r: usize)
    ensures
        r == width(e),
        1 <= r <= 8,
{
    reveal(width);
    match e {
        Element::Bool | Element::I8 | Element::U8 | Element::F8E4M3Fn => 1,
        Element::U16 | Element::Bf16 | Element::F16 => 2,
        Element::I32 | Element::U32 | Element::F32 => 4,
        Element::I64 => 8,
    }
}

/// The number of elements of the first `d` dimensions. `None`: more than a number holds.
fn volume_in(s: &[u64], d: usize) -> (r: Option<u64>)
    requires
        d <= s@.len(),
    ensures
        r matches Some(n) ==> n == volume(s@.take(d as int)),
        r is None && all_some(s@) ==> u64::MAX < volume(s@.take(d as int)),
    decreases d,
{
    proof {
        lemma_volume_in(s@, d as int);
    }
    if d == 0 {
        return Some(1);
    }
    match volume_in(s, d - 1) {
        Some(front) => front.checked_mul(s[d - 1]),
        None => None,
    }
}

/// The number of elements of a shape. `None`: more than a number holds.
pub fn volume_of(s: &[u64]) -> (r: Option<u64>)
    ensures
        r matches Some(n) ==> n == volume(s@),
        r is None && all_some(s@) ==> u64::MAX < volume(s@),
{
    assert(s@.take(s@.len() as int) =~= s@);
    volume_in(s, s.len())
}

/// The bytes of a chip's array of a stretch. `None`: more than can be counted.
pub fn array_bytes_of(l: &StretchLayout) -> (r: Option<usize>)
    requires
        fits(*l),
    ensures
        r matches Some(n) ==> n == array_bytes(*l),
{
    let dims = shape_of(l);
    match volume_of(dims.as_slice()) {
        Some(n) if n <= usize::MAX as u64 => width_of(l.element).checked_mul(n as usize),
        _ => None,
    }
}

/// The place with number `n` among the first `d` dimensions.
fn place_in(s: &[u64], d: usize, n: u64) -> (r: Vec<u64>)
    requires
        d <= s@.len(),
        all_some(s@),
    ensures
        ints(r@) == unflat(s@.take(d as int), n as int),
    decreases d,
{
    proof {
        lemma_unflat_last(s@.take(d as int), n as int);
    }
    if d == 0 {
        let r = Vec::new();
        assert(ints(r@) =~= unflat(s@.take(0), n as int));
        return r;
    }
    assert(0 < s@[d - 1]);
    let mut r = place_in(s, d - 1, n / s[d - 1]);
    let ghost front = r@;
    r.push(n % s[d - 1]);
    proof {
        assert(s@.take(d as int).drop_last() =~= s@.take(d - 1));
        assert(ints(r@) =~= ints(front).push((n % s@[d - 1]) as int));
    }
    r
}

/// The number of the place that `i` has in the first `d` dimensions.
fn number_in(s: &[u64], d: usize, i: &[u64]) -> (r: u64)
    requires
        d <= s@.len() == i@.len(),
        inside(s@, ints(i@)),
        volume(s@.take(d as int)) <= u64::MAX,
        all_some(s@),
    ensures
        r == flat(s@.take(d as int), ints(i@).take(d as int)),
    decreases d,
{
    if d == 0 {
        proof {
            lemma_flat_last(s@.take(0), ints(i@).take(0));
        }
        return 0;
    }
    proof {
        lemma_number_in(s@, d as int, ints(i@));
        lemma_inside(s@, ints(i@));
    }
    let front = number_in(s, d - 1, i);
    assert(ints(i@)[d - 1] == i@[d - 1]);
    front * s[d - 1] + i[d - 1]
}

/// The lengths of a chip's array.
pub fn shape_of(l: &StretchLayout) -> (r: Vec<u64>)
    requires
        fits(*l),
    ensures
        r@ == shape(*l),
{
    let mut r: Vec<u64> = Vec::with_capacity(l.array.len());
    while r.len() < l.array.len()
        invariant
            fits(*l),
            r@.len() <= l.array@.len(),
            forall|g: int| 0 <= g < r@.len() ==> #[trigger] r@[g] == shape(*l)[g],
        decreases l.array@.len() - r@.len(),
    {
        let g = r.len();
        let length = match l.array[g] {
            Some(i) => {
                proof {
                    assert(stands(*l, g as int, i as int));
                    reveal(fits);
                }
                l.digits[i]
            },
            None => 1,
        };
        r.push(length);
    }
    assert(r@ =~= shape(*l));
    r
}

/// **Whether the layout of a stretch is right.**
pub fn check_stretch(l: &StretchLayout) -> (r: bool)
    ensures
        r ==> fits(*l),
{
    let many = l.digits.len();
    let _dimensions = l.array.len();
    let mut d: usize = 0;
    while d < many
        invariant
            many == l.digits@.len(),
            d <= many,
            forall|i: int| 0 <= i < d ==> 0 < #[trigger] l.digits@[i],
        decreases many - d,
    {
        if l.digits[d] == 0 {
            return false;
        }
        d += 1;
    }
    if l.chip >= many {
        return false;
    }
    let rest = CHIPS as u64 % l.digits[l.chip];
    if rest != 0 {
        return false;
    }
    // Where each digit stands, as far as it was met.

    let mut met: Vec<Option<usize>> = Vec::with_capacity(many);
    while met.len() < many
        invariant
            met@.len() <= many,
            forall|i: int| 0 <= i < met@.len() ==> #[trigger] met@[i] is None,
        decreases many - met@.len(),
    {
        met.push(None);
    }
    let mut g: usize = 0;
    while g < l.array.len()
        invariant
            many == l.digits@.len() == met@.len(),
            g <= l.array@.len(),
            forall|h: int, i: int| #[trigger]
                stands(*l, h, i) && h < g ==> i < many && !is_chip(*l, i) && met@[i] == Some(
                    h as usize,
                ),
            forall|i: int|
                0 <= i < many ==> (#[trigger] met@[i] matches Some(h) ==> h < g && stands(
                    *l,
                    h as int,
                    i,
                )),
        decreases l.array@.len() - g,
    {
        if let Some(i) = l.array[g] {
            if i >= many || l.chip == i || met[i].is_some() {
                return false;
            }
            met.set(i, Some(g));
            assert(stands(*l, g as int, i as int));
        }
        g += 1;
    }
    let mut d: usize = 0;
    while d < many
        invariant
            many == l.digits@.len() == met@.len(),
            d <= many,
            forall|i: int|
                0 <= i < many ==> (#[trigger] met@[i] matches Some(h) ==> stands(*l, h as int, i)),
            forall|h: int, i: int| #[trigger]
                stands(*l, h, i) ==> i < many && !is_chip(*l, i) && met@[i] == Some(h as usize),
            forall|i: int| 0 <= i < d ==> #[trigger] placed(*l, i),
        decreases many - d,
    {
        match met[d] {
            Some(_h) => {
                assert(stands(*l, _h as int, d as int));
            },
            None => {
                if l.chip != d {
                    return false;
                }
                assert(is_chip(*l, d as int));
            },
        }
        assert(placed(*l, d as int));
        d += 1;
    }
    proof {
        reveal(fits);
        assert(l.array@.len() == _dimensions);
        assert forall|h: int, k: int, i: int| #[trigger]
            stands(*l, h, i) && #[trigger] stands(*l, k, i) implies h == k by {
            assert(met@[i] == Some(h as usize) && met@[i] == Some(k as usize));
        }
    }
    true
}

/// **The cell that chip `c` has at place `y`.**
pub fn cell_of(l: &StretchLayout, c: usize, y: &[u64]) -> (r: u64)
    requires
        fits(*l),
        c < CHIPS,
        inside(shape(*l), ints(y@)),
        cells(*l) <= u64::MAX,
    ensures
        r == cell_at(*l, c as int, ints(y@)),
{
    proof {
        lemma_inside(shape(*l), ints(y@));
        lemma_group(*l);
    }
    let many = l.digits.len();
    let p = c as u64 / (CHIPS as u64 / l.digits[l.chip]);
    let ghost want = digits_at(*l, c as int, ints(y@));
    let mut d: Vec<u64> = Vec::with_capacity(many);
    while d.len() < many
        invariant
            many == l.digits@.len(),
            d@.len() <= many,
            forall|i: int| 0 <= i < d@.len() ==> #[trigger] d@[i] == p,
        decreases many - d@.len(),
    {
        d.push(p);
    }
    let mut g: usize = 0;
    while g < l.array.len()
        invariant
            fits(*l),
            many == l.digits@.len() == d@.len(),
            g <= l.array@.len() == y@.len(),
            want == digits_at(*l, c as int, ints(y@)),
            forall|i: int| 0 <= i < many && is_chip(*l, i) ==> #[trigger] d@[i] == p,
            forall|h: int, i: int| #[trigger] stands(*l, h, i) && h < g ==> d@[i] == want[i],
        decreases l.array@.len() - g,
    {
        if let Some(i) = l.array[g] {
            proof {
                assert(stands(*l, g as int, i as int));
                lemma_digit(*l, c as int, ints(y@), g as int, i as int);
                reveal(fits);
            }
            d.set(i, y[g]);
        }
        g += 1;
    }
    proof {
        lemma_cell_of(*l, c as int, ints(y@), d@);
    }
    number_in(l.digits.as_slice(), many, d.as_slice())
}

/// Where run `h` of chip `c` begins in the buffer.
fn run_begins(l: &StretchLayout, s: &[u64], c: usize, run: usize, h: usize) -> (r: usize)
    requires
        fits(*l),
        c < CHIPS,
        s@ == shape(*l),
        run == run_of(*l) && 1 <= run,
        h * run + run <= volume(shape(*l)) <= cells(*l),
        buffer_bytes(*l) <= usize::MAX,
    ensures
        r == wide(*l) * cell_at(*l, c as int, unflat(shape(*l), h * run)),
        r + wide(*l) * run <= buffer_bytes(*l),
        wide(*l) * (h * run) + wide(*l) * run <= array_bytes(*l),
{
    let w = width_of(l.element);
    proof {
        lemma_run_there(*l, c as int, h as int);
        assert(s@.take(s@.len() as int) =~= s@);
    }
    let y = place_in(s, s.len(), (h * run) as u64);
    let cell = cell_of(l, c, y.as_slice()) as usize;
    w * cell
}

/// Puts run `h` behind the runs before it.
fn add_run(
    l: &StretchLayout,
    s: &[u64],
    c: usize,
    run: usize,
    h: usize,
    bytes: &[u8],
    out: &mut Vec<u8>,
)
    requires
        fits(*l),
        c < CHIPS,
        s@ == shape(*l),
        run == run_of(*l) && 1 <= run,
        h * run + run <= volume(shape(*l)) <= cells(*l),
        bytes@.len() == buffer_bytes(*l),
        old(out)@.len() == wide(*l) * (h * run),
        begun(*l, c as int, bytes@, old(out)@),
    ensures
        final(out)@.len() == wide(*l) * (h * run) + wide(*l) * run,
        begun(*l, c as int, bytes@, final(out)@),
{
    let _length = bytes.len();
    let w = width_of(l.element);
    let first = run_begins(l, s, c, run, h);
    let ghost was = out@;
    proof {
        lemma_signs(w as int, run as int);
        lemma_run_there(*l, c as int, h as int);
        lemma_add_run(*l, c as int, bytes@, was, h as int);
    }
    let piece = slice_subrange(bytes, first, first + w * run);
    out.extend_from_slice(piece);
    assert(out@ =~= was + bytes@.subrange(first as int, first + w * run));
}

/// How many neighbours go at once.
fn run_length(l: &StretchLayout) -> (r: usize)
    requires
        fits(*l),
        volume(shape(*l)) <= usize::MAX,
    ensures
        r == run_of(*l),
        1 <= r <= volume(shape(*l)),
        (volume(shape(*l)) / (r as int)) * r == volume(shape(*l)),
{
    proof {
        lemma_run_length(*l);
    }
    let (g, i) = (l.array.len(), l.digits.len());
    if g > 0 && i > 0 && same_digit(l.array[g - 1], Some(i - 1)) {
        assert(stands(*l, g - 1, i - 1));
        l.digits[i - 1] as usize
    } else {
        assert(!runs_on(*l));
        1
    }
}

/// **The bytes of chip `c`'s array** of a stretch, out of all of the stretch's. Neighbours go
/// together.
pub fn part_of(l: &StretchLayout, c: usize, bytes: &[u8]) -> (r: Vec<u8>)
    requires
        fits(*l),
        c < CHIPS,
        bytes@.len() == buffer_bytes(*l),
    ensures
        r@ == part(*l, c as int, bytes@),
{
    let _length = bytes.len();
    let w = width_of(l.element);
    let s = shape_of(l);
    let ghost v = volume(shape(*l));
    proof {
        lemma_no_more(*l);
    }
    let Some(many) = volume_of(s.as_slice()) else {
        assert(false);
        return Vec::new();
    };
    let many = many as usize;
    let run = run_length(l);
    let steps = many / run;
    let mut out: Vec<u8> = Vec::with_capacity(w * many);
    let mut h: usize = 0;
    proof {
        lemma_nothing(0, run as int);
        lemma_nothing(w as int, 0 * run);
    }
    while h < steps
        invariant
            fits(*l),
            c < CHIPS,
            w == wide(*l),
            s@ == shape(*l),
            run == run_of(*l) && 1 <= run,
            bytes@.len() == buffer_bytes(*l),
            v == volume(shape(*l)) && v <= cells(*l),
            h <= steps,
            steps * run == v,
            out@.len() == w * (h * run),
            begun(*l, c as int, bytes@, out@),
        decreases steps - h,
    {
        proof {
            lemma_next_run(h as int, steps as int, run as int, w as int);
        }
        add_run(l, s.as_slice(), c, run, h, bytes, &mut out);
        h += 1;
    }
    proof {
        reveal(part);
        assert(out@ =~= part(*l, c as int, bytes@));
    }
    out
}

/// The bytes that stretch `k` has in each block. `None`: more than a number holds.
fn each_of(b: &BufferLayout, k: usize) -> (r: Option<usize>)
    requires
        all_fit(*b),
        k < b.stretches@.len(),
    ensures
        r matches Some(n) ==> n == bytes_each(b.stretches@[k as int], b.blocks as int),
        r is None ==> usize::MAX < all_bytes(*b),
{
    let l = &b.stretches[k];
    let w = width_of(l.element);
    proof {
        lemma_each_of(*b, k as int);
    }
    let Some(all) = volume_of(l.digits.as_slice()) else {
        return None;
    };
    match (w as u64).checked_mul(all / b.blocks) {
        Some(n) if n <= usize::MAX as u64 => Some(n as usize),
        _ => None,
    }
}

/// The byte of a block where stretch `k` begins; with the number of stretches, the bytes of a
/// block. `None`: more than a number holds.
pub fn begin_of(b: &BufferLayout, k: usize) -> (r: Option<usize>)
    requires
        all_fit(*b),
        k <= b.stretches@.len(),
    ensures
        r matches Some(n) ==> n == begins(*b, k as int),
        r is None ==> usize::MAX < all_bytes(*b),
    decreases k,
{
    if k == 0 {
        return Some(0);
    }
    proof {
        lemma_each_of(*b, k - 1);
    }
    match (begin_of(b, k - 1), each_of(b, k - 1)) {
        (Some(x), Some(n)) => x.checked_add(n),
        _ => None,
    }
}

/// **Whether the layout of each stretch of a buffer is right**, and then how many bytes the buffer
/// has.
pub fn check_buffer(b: &BufferLayout) -> (r: Option<usize>)
    ensures
        r matches Some(n) ==> all_fit(*b) && n == all_bytes(*b),
{
    if b.blocks == 0 || b.blocks > usize::MAX as u64 || b.stretches.is_empty() {
        return None;
    }
    let mut k: usize = 0;
    while k < b.stretches.len()
        invariant
            0 < b.blocks,
            0 < b.stretches@.len(),
            k <= b.stretches@.len(),
            forall|j: int|
                0 <= j < k ==> fits(#[trigger] b.stretches@[j]) && cells(b.stretches@[j]) % (
                b.blocks as int) == 0,
        decreases b.stretches@.len() - k,
    {
        if !check_stretch(&b.stretches[k]) {
            return None;
        }
        match volume_of(b.stretches[k].digits.as_slice()) {
            Some(n) => {
                let rest = n % b.blocks;
                if rest != 0 {
                    return None;
                }
            },
            None => {
                return None;
            },
        }
        k += 1;
    }
    proof {
        reveal(all_fit);
    }
    let whole = begin_of(b, b.stretches.len())?;
    proof {
        lemma_turned(whole as int, b.blocks as int);
    }
    whole.checked_mul(b.blocks as usize)
}

/// What is right for a buffer of so many bytes has as many.
pub proof fn lemma_as_long(b: BufferLayout, bytes: int)
    requires
        as_long_as(b, bytes),
    ensures
        all_fit(b) && all_bytes(b) == bytes,
{
}

/// **Whether it is right for a buffer of so many bytes.**
pub fn is_as_long(b: &BufferLayout, bytes: u64) -> (r: bool)
    ensures
        r ==> as_long_as(*b, bytes as int),
{
    match check_buffer(b) {
        Some(n) => n as u64 == bytes,
        None => false,
    }
}

/// The bytes of stretch `k` from all blocks, one behind the other.
fn gathered(
    b: &BufferLayout,
    Ghost(k): Ghost<int>,
    (from, each, whole): (usize, usize, usize),
    bytes: &[u8],
) -> (r: Vec<u8>)
    requires
        all_fit(*b),
        0 <= k < b.stretches@.len(),
        from == begins(*b, k),
        each == bytes_each(b.stretches@[k], b.blocks as int),
        whole == block_bytes(*b),
        bytes@.len() == all_bytes(*b),
    ensures
        r@ == stretch(*b, k, bytes@),
{
    let _length = bytes.len();
    let blocks = b.blocks;
    let mut out: Vec<u8> = Vec::new();
    let mut q: u64 = 0;
    proof {
        lemma_each(*b, k);
        lemma_begins(*b, k, b.stretches@.len() as int);
        assert(0 * each == 0);
    }
    while q < blocks
        invariant
            all_fit(*b),
            0 <= k < b.stretches@.len(),
            blocks == b.blocks,
            from == begins(*b, k),
            each == bytes_each(b.stretches@[k], b.blocks as int) && 0 < each,
            whole == block_bytes(*b) && from + each <= whole,
            bytes@.len() == all_bytes(*b) == _length,
            q <= blocks,
            out@.len() == q * each,
            forall|m: int| 0 <= m < out@.len() ==> #[trigger] out@[m] == bytes@[byte_in(*b, k, m)],
        decreases blocks - q,
    {
        let ghost was = out@;
        proof {
            lemma_gather(*b, k, q as int, bytes@, was);
            lemma_signs(q as int, whole as int);
        }
        let first = q as usize * whole + from;
        out.extend_from_slice(slice_subrange(bytes, first, first + each));
        assert(out@ =~= was + bytes@.subrange(first as int, first + each));
        q += 1;
    }
    proof {
        lemma_stretch(*b, k, bytes@);
        assert(out@ =~= stretch(*b, k, bytes@));
    }
    out
}

/// **The bytes of chip `c`'s array of stretch `k`**, out of all bytes of the buffer.
pub fn part_in_of(b: &BufferLayout, k: usize, c: usize, bytes: &[u8]) -> (r: Vec<u8>)
    requires
        all_fit(*b),
        k < b.stretches@.len(),
        c < CHIPS,
        bytes@.len() == all_bytes(*b),
    ensures
        r@ == part_in(*b, k as int, c as int, bytes@),
{
    let _length = bytes.len();
    let l = &b.stretches[k];
    proof {
        lemma_stretch(*b, k as int, bytes@);
        lemma_each(*b, k as int);
    }
    let (from, each, whole) = match (
        begin_of(b, k),
        each_of(b, k),
        begin_of(b, b.stretches.len()),
    ) {
        (Some(from), Some(each), Some(whole)) => (from, each, whole),
        _ => {
            assert(false);
            return Vec::new();
        },
    };
    if b.blocks == 1 {
        proof {
            lemma_one_block(*b, k as int, bytes@);
        }
        return part_of(l, c, slice_subrange(bytes, from, from + each));
    }
    part_of(l, c, gathered(b, Ghost(k as int), (from, each, whole), bytes).as_slice())
}

/// **Whether a layout is right**: the layout of each buffer fits, and no buffer stands twice.
pub fn is_right(t: &Layout) -> (r: bool)
    ensures
        r ==> layout_right(*t),
{
    let mut k: usize = 0;
    while k < t.lasting.len()
        invariant
            k <= t.lasting@.len(),
            forall|j: int| 0 <= j < k ==> all_fit((#[trigger] t.lasting@[j]).buffer_layout),
            forall|i: int, j: int|
                0 <= i < j < k ==> (#[trigger] t.lasting@[i]).name != (
                #[trigger] t.lasting@[j]).name,
        decreases t.lasting@.len() - k,
    {
        if check_buffer(&t.lasting[k].buffer_layout).is_none() {
            return false;
        }
        let mut j: usize = 0;
        while j < k
            invariant
                j <= k < t.lasting@.len(),
                forall|i: int|
                    0 <= i < j ==> (#[trigger] t.lasting@[i]).name != t.lasting@[k as int].name,
            decreases k - j,
        {
            if t.lasting[j].name == t.lasting[k].name {
                return false;
            }
            j += 1;
        }
        k += 1;
    }
    proof {
        reveal(layout_right);
        assert forall|i: int, j: int, b: int| #[trigger]
            is_entry(*t, i, b) && #[trigger] is_entry(*t, j, b) implies i == j by {
            let _ = (t.lasting@[i], t.lasting@[j]);
        }
    }
    true
}

fn piece_at(b: &BlockLayout, k: usize) -> (r: (u64, u64))
    requires
        k < pieces(*b),
    ensures
        (r.0 as int, r.1 as int) == piece_of(*b, k as int),
{
    if k < b.tables.len() {
        (b.tables[k].at, b.tables[k].bytes)
    } else {
        (b.words[k - b.tables.len()].at, 4)
    }
}

/// **Whether a block is right**: each table and each word inside it, no two over one another, and
/// each table with the bytes of its elements.
pub fn is_block(b: &BlockLayout) -> (r: bool)
    ensures
        r ==> block_right(*b),
{
    let mut t: usize = 0;
    while t < b.tables.len()
        invariant
            t <= b.tables@.len(),
            forall|i: int| 0 <= i < t ==> has_its_bytes(#[trigger] b.tables@[i]),
        decreases b.tables@.len() - t,
    {
        let Some(many) = volume_of(b.tables[t].shape.as_slice()) else {
            return false;
        };
        let Some(bytes) = (width_of(b.tables[t].element) as u64).checked_mul(many) else {
            return false;
        };
        if bytes != b.tables[t].bytes {
            return false;
        }
        t += 1;
    }
    let Some(many) = b.tables.len().checked_add(b.words.len()) else {
        return false;
    };
    let mut k: usize = 0;
    while k < many
        invariant
            many == pieces(*b),
            k <= many,
            forall|i: int|
                0 <= i < k ==> (#[trigger] piece_of(*b, i)).0 + piece_of(*b, i).1 <= b.bytes,
            forall|i: int, j: int|
                0 <= i < j < k ==> apart(#[trigger] piece_of(*b, i), #[trigger] piece_of(*b, j)),
        decreases many - k,
    {
        let (at, size) = piece_at(b, k);
        if at > b.bytes || size > b.bytes - at {
            return false;
        }
        let mut j: usize = 0;
        while j < k
            invariant
                many == pieces(*b),
                j <= k < many,
                (at as int, size as int) == piece_of(*b, k as int),
                at + size <= b.bytes,
                forall|i: int|
                    0 <= i < k ==> (#[trigger] piece_of(*b, i)).0 + piece_of(*b, i).1 <= b.bytes,
                forall|i: int|
                    0 <= i < j ==> apart(#[trigger] piece_of(*b, i), piece_of(*b, k as int)),
            decreases k - j,
        {
            let (other, its) = piece_at(b, j);
            assert(piece_of(*b, j as int).0 + piece_of(*b, j as int).1 <= b.bytes);
            if other + its > at && at + size > other {
                return false;
            }
            j += 1;
        }
        k += 1;
    }
    proof {
        reveal(block_right);
    }
    true
}

} // verus!
