//! **Eight messages hashed side by side** ([`sha256_of_eight`]). Each step of the hash is taken for
//! all eight, a word of each in one array, so that the compiler makes one instruction for eight of
//! them where the processor has registers of 256 bits. No instruction is named here: the code is
//! the ordinary one, eight times, and is proved like it.
use super::*;

verus! {

/// One word of each message.
type Lanes = [u32; 8];

/// The hash value's eight words, each of all eight messages.
#[derive(Clone, Copy)]
struct WordLanes {
    /// Word 0.
    a: Lanes,
    /// Word 1.
    b: Lanes,
    /// Word 2.
    c: Lanes,
    /// Word 3.
    d: Lanes,
    /// Word 4.
    e: Lanes,
    /// Word 5.
    f: Lanes,
    /// Word 6.
    g: Lanes,
    /// Word 7.
    h: Lanes,
}

/// The words of message `l`.
spec fn lane(v: WordLanes, l: int) -> Words {
    Words { a: v.a[l], b: v.b[l], c: v.c[l], d: v.d[l], e: v.e[l], f: v.f[l], g: v.g[l], h: v.h[l] }
}

/// `lane`, computed.
#[inline(always)]
fn take_lane(v: &WordLanes, l: usize) -> (r: Words)
    requires
        l < 8,
    ensures
        r == lane(*v, l as int),
{
    Words { a: v.a[l], b: v.b[l], c: v.c[l], d: v.d[l], e: v.e[l], f: v.f[l], g: v.g[l], h: v.h[l] }
}

/// One round of each message.
#[inline(always)]
fn round_lanes(v: WordLanes, k: u32, w: &Lanes) -> (r: WordLanes)
    ensures
        forall|l: int| 0 <= l < 8 ==> #[trigger] lane(r, l) == round(lane(v, l), k, w[l]),
{
    hide(add);
    hide(big0);
    hide(big1);
    hide(ch);
    hide(maj);
    let (mut a, mut e) = ([0u32;8], [0u32;8]);
    let mut l: usize = 0;
    while l < 8
        invariant
            l <= 8,
            forall|q: int|
                #![trigger a[q]]
                #![trigger e[q]]
                0 <= q < l ==> a[q] == round(lane(v, q), k, w[q]).a && e[q] == round(
                    lane(v, q),
                    k,
                    w[q],
                ).e,
        decreases 8 - l,
    {
        let x = compute_round(take_lane(&v, l), k, w[l]);
        a[l] = x.a;
        e[l] = x.e;
        l += 1;
    }
    let r = WordLanes { a, b: v.a, c: v.b, d: v.c, e, f: v.e, g: v.f, h: v.g };
    assert forall|l: int| 0 <= l < 8 implies #[trigger] lane(r, l) == round(
        lane(v, l),
        k,
        w[l],
    ) by {
        assert(a[l] == round(lane(v, l), k, w[l]).a);
    }
    r
}

/// Row `t` of `w` has schedule word `t` of the block at `i` of each message.
spec fn row_is(w: Lanes, d: [&[u8]; 8], i: int, t: nat) -> bool {
    forall|l: int| 0 <= l < 8 ==> #[trigger] w[l] == schedule(d[l]@, i, t)
}

/// Every message has the whole block at `i`.
spec fn have(d: [&[u8]; 8], i: int) -> bool {
    forall|l: int| 0 <= l < 8 ==> 0 <= i && i + 64 <= (#[trigger] d[l])@.len()
}

/// The first 16 rows of the schedule: the blocks themselves.
#[inline(always)]
fn first_rows(d: &[&[u8]; 8], i: usize) -> (w: [Lanes; 64])
    requires
        have(*d, i as int),
    ensures
        forall|t: int| 0 <= t < 16 ==> row_is(#[trigger] w[t], *d, i as int, t as nat),
{
    hide(add);
    hide(be32);
    let mut w = [[0u32;8];64];
    let mut t: usize = 0;
    while t < 16
        invariant
            t <= 16,
            have(*d, i as int),
            forall|q: int| 0 <= q < t ==> row_is(#[trigger] w[q], *d, i as int, q as nat),
        decreases 16 - t,
    {
        let mut row = [0u32;8];
        let mut l: usize = 0;
        while l < 8
            invariant
                l <= 8,
                t < 16,
                have(*d, i as int),
                forall|q: int|
                    0 <= q < l ==> #[trigger] row[q] == schedule(d[q]@, i as int, t as nat),
            decreases 8 - l,
        {
            let one = d[l];
            assert(i + 64 <= one@.len() && one@.len() == one.len());
            row[l] = read_be32(one, i + 4 * t);
            l += 1;
        }
        w[t] = row;
        t += 1;
    }
    w
}

/// Row `t >= 16` from the rows before it.
#[inline(always)]
fn next_row(w: &[Lanes; 64], t: usize, d: Ghost<[&[u8]; 8]>, i: Ghost<int>) -> (r: Lanes)
    requires
        16 <= t < 64,
        forall|q: int| 0 <= q < t ==> row_is(#[trigger] w[q], d@, i@, q as nat),
    ensures
        row_is(r, d@, i@, t as nat),
{
    hide(add);
    let (x2, x7, x15, x16) = (w[t - 2], w[t - 7], w[t - 15], w[t - 16]);
    let mut r = [0u32;8];
    let mut l: usize = 0;
    while l < 8
        invariant
            l <= 8,
            16 <= t < 64,
            row_is(x2, d@, i@, (t - 2) as nat),
            row_is(x7, d@, i@, (t - 7) as nat),
            row_is(x15, d@, i@, (t - 15) as nat),
            row_is(x16, d@, i@, (t - 16) as nat),
            forall|q: int| 0 <= q < l ==> #[trigger] r[q] == schedule(d@[q]@, i@, t as nat),
        decreases 8 - l,
    {
        let s1 = compute_rotr(x2[l], 17) ^ compute_rotr(x2[l], 19) ^ (x2[l] >> 10);
        let s0 = compute_rotr(x15[l], 7) ^ compute_rotr(x15[l], 18) ^ (x15[l] >> 3);
        r[l] = compute_add(compute_add(compute_add(s1, x7[l]), s0), x16[l]);
        l += 1;
    }
    r
}

/// The schedule of the block at `i` of each message.
#[inline(always)]
fn schedule_lanes(d: &[&[u8]; 8], i: usize) -> (w: [Lanes; 64])
    requires
        have(*d, i as int),
    ensures
        forall|t: int| 0 <= t < 64 ==> row_is(#[trigger] w[t], *d, i as int, t as nat),
{
    hide(row_is);
    let mut w = first_rows(d, i);
    let mut t: usize = 16;
    while t < 64
        invariant
            16 <= t <= 64,
            forall|q: int| 0 <= q < t ==> row_is(#[trigger] w[q], *d, i as int, q as nat),
        decreases 64 - t,
    {
        let row = next_row(&w, t, Ghost(*d), Ghost(i as int));
        w[t] = row;
        t += 1;
    }
    w
}

/// The hash of each message after its block at `i`.
#[inline(always)]
fn hash_blocks(v: WordLanes, d: &[&[u8]; 8], i: usize) -> (r: WordLanes)
    requires
        have(*d, i as int),
    ensures
        forall|l: int|
            0 <= l < 8 ==> #[trigger] lane(r, l) == block_hash(lane(v, l), d[l]@, i as int),
{
    hide(schedule);
    hide(round);
    let w = schedule_lanes(d, i);
    let k = K;
    let mut x = v;
    let mut t: usize = 0;
    while t < 64
        invariant
            t <= 64,
            k == K,
            forall|t: int| 0 <= t < 64 ==> row_is(#[trigger] w[t], *d, i as int, t as nat),
            forall|l: int|
                0 <= l < 8 ==> #[trigger] lane(x, l) == rounds(
                    lane(v, l),
                    d[l]@,
                    i as int,
                    t as nat,
                ),
        decreases 64 - t,
    {
        let ghost was = x;
        assert(row_is(w[t as int], *d, i as int, t as nat));
        x = round_lanes(x, k[t], &w[t]);
        t += 1;
        assert forall|l: int| 0 <= l < 8 implies #[trigger] lane(x, l) == rounds(
            lane(v, l),
            d[l]@,
            i as int,
            t as nat,
        ) by {
            assert(lane(was, l) == rounds(lane(v, l), d[l]@, i as int, (t - 1) as nat));
            assert(w[t - 1][l] == schedule(d[l]@, i as int, (t - 1) as nat));
        }
    }
    add_lanes(x, v)
}

/// The sum of the words of each message.
#[inline(always)]
fn add_lanes(x: WordLanes, v: WordLanes) -> (r: WordLanes)
    ensures
        forall|l: int| 0 <= l < 8 ==> #[trigger] lane(r, l) == add_words(lane(x, l), lane(v, l)),
{
    WordLanes {
        a: add_rows(&x.a, &v.a),
        b: add_rows(&x.b, &v.b),
        c: add_rows(&x.c, &v.c),
        d: add_rows(&x.d, &v.d),
        e: add_rows(&x.e, &v.e),
        f: add_rows(&x.f, &v.f),
        g: add_rows(&x.g, &v.g),
        h: add_rows(&x.h, &v.h),
    }
}

/// Word by word addition of one row.
#[inline(always)]
fn add_rows(x: &Lanes, v: &Lanes) -> (r: Lanes)
    ensures
        forall|l: int| 0 <= l < 8 ==> #[trigger] r[l] == add(x[l], v[l]),
{
    hide(add);
    let mut r = [0u32;8];
    let mut l: usize = 0;
    while l < 8
        invariant
            l <= 8,
            forall|q: int| 0 <= q < l ==> #[trigger] r[q] == add(x[q], v[q]),
        decreases 8 - l,
    {
        r[l] = compute_add(x[l], v[l]);
        l += 1;
    }
    r
}

/// The hash value of the first `n` blocks of each message.
fn hash_whole_blocks(d: &[&[u8]; 8], n: usize) -> (r: WordLanes)
    requires
        forall|l: int| 0 <= l < 8 ==> 64 * n <= (#[trigger] d[l])@.len(),
    ensures
        forall|l: int| 0 <= l < 8 ==> #[trigger] lane(r, l) == blocks_hash(d[l]@, n as nat),
{
    hide(block_hash);
    let mut v = WordLanes {
        a: [H0.a;8],
        b: [H0.b;8],
        c: [H0.c;8],
        d: [H0.d;8],
        e: [H0.e;8],
        f: [H0.f;8],
        g: [H0.g;8],
        h: [H0.h;8],
    };
    let ghost most = d[0].len();
    assert(64 * n <= d[0]@.len() && d[0]@.len() == most);
    let mut k: usize = 0;
    while k < n
        invariant
            k <= n,
            64 * n <= most,
            forall|l: int| 0 <= l < 8 ==> 64 * n <= (#[trigger] d[l])@.len(),
            forall|l: int| 0 <= l < 8 ==> #[trigger] lane(v, l) == blocks_hash(d[l]@, k as nat),
        decreases n - k,
    {
        assert forall|l: int| 0 <= l < 8 implies 0 <= 64 * k && 64 * k + 64 <= (
        #[trigger] d[l])@.len() by {}
        let ghost was = v;
        v = hash_blocks(v, d, 64 * k);
        k += 1;
        assert forall|l: int| 0 <= l < 8 implies #[trigger] lane(v, l) == blocks_hash(
            d[l]@,
            k as nat,
        ) by {
            assert(lane(was, l) == blocks_hash(d[l]@, (k - 1) as nat));
        }
    }
    v
}

/// The digest of the message `m`, whose first `n` blocks have the hash value `hash`.
fn finish_lane(hash: Words, m: &[u8], n: usize) -> (r: [u8; 32])
    requires
        64 * n <= m@.len(),
        hash == blocks_hash(m@, n as nat),
    ensures
        r@ == spec_sha256(m@),
{
    hide(blocks_hash);
    let ghost first = m@.take(64 * n as int);
    proof {
        lemma_blocks_prefix(m@, first, n as nat);
    }
    let len = m.len();
    let at = 64 * n;
    let state = State { hash, tail: [0;64], held: 0, len: at as u64 };
    let so_far = Sha256 { state, message: Ghost(first), blocks: Ghost(n as nat) };
    let r = so_far.update(vstd::slice::slice_subrange(m, at, len));
    assert(r.message() =~= m@);
    r.finish()
}

/// The length of the shortest of eight messages.
fn shortest(d: &[&[u8]; 8]) -> (n: usize)
    ensures
        forall|l: int| 0 <= l < 8 ==> n <= (#[trigger] d[l])@.len(),
{
    let mut n = d[0].len();
    let mut l: usize = 1;
    while l < 8
        invariant
            1 <= l <= 8,
            forall|q: int| 0 <= q < l ==> n <= (#[trigger] d[q])@.len(),
        decreases 8 - l,
    {
        let one = d[l];
        if one.len() < n {
            n = one.len();
        }
        l += 1;
    }
    n
}

/// **The SHA-256 of each of eight messages.** They are hashed side by side as far as the shortest
/// goes, and each alone behind it: so messages of one length gain most.
pub fn sha256_of_eight(d: &[&[u8]; 8]) -> (r: [[u8; 32]; 8])
    ensures
        forall|l: int| 0 <= l < 8 ==> (#[trigger] r[l])@ == spec_sha256(d[l]@),
{
    let n = shortest(d) / 64;
    let v = hash_whole_blocks(d, n);
    let mut r = [[0u8;32];8];
    let mut l: usize = 0;
    while l < 8
        invariant
            l <= 8,
            forall|l: int| 0 <= l < 8 ==> 64 * n <= (#[trigger] d[l])@.len(),
            forall|l: int| 0 <= l < 8 ==> #[trigger] lane(v, l) == blocks_hash(d[l]@, n as nat),
            forall|q: int| 0 <= q < l ==> (#[trigger] r[q])@ == spec_sha256(d[q]@),
        decreases 8 - l,
    {
        r[l] = finish_lane(take_lane(&v, l), d[l], n);
        l += 1;
    }
    r
}

} // verus!
#[cfg(test)]
mod tests {
    use super::sha256_of_eight;
    use crate::digest::sha256;

    /// Eight messages of one length, for each length around a block's end and the padding's: each
    /// has the digest that it has alone.
    #[test]
    fn each_of_eight_has_its_own_digest() {
        let all: Vec<u8> = (0..8 * 300u32).map(|i| (i * 7 + i / 251) as u8).collect();
        for n in [0, 1, 55, 56, 63, 64, 65, 119, 120, 128, 300] {
            let d: [&[u8]; 8] = std::array::from_fn(|l| &all[300 * l..300 * l + n]);
            assert_eq!(sha256_of_eight(&d), d.map(sha256), "{n}");
        }
        let d: [&[u8]; 8] = std::array::from_fn(|l| &all[300 * l..300 * l + 299 - 37 * l]);
        assert_eq!(sha256_of_eight(&d), d.map(sha256), "of eight lengths");
    }
}
