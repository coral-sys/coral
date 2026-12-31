//! The code of SHA-256 and its proof: each function gives what the parent module's definition says.
//! Nothing here is trusted: Verus checks every function, and rule `uncounted-is-verified` refuses
//! one that it would not see.
use super::*;

mod lanes;

pub use lanes::sha256_of_eight;

verus! {

/// `add`, computed.
#[inline(always)]
fn compute_add(x: u32, y: u32) -> (r: u32)
    ensures
        r == add(x, y),
{
    x.wrapping_add(y)
}

/// `rotr`, computed.
#[inline(always)]
#[allow(clippy::manual_rotate, reason = "Verus has no specification for `rotate_right`; the compiler emits one rotate")]
fn compute_rotr(x: u32, n: u32) -> (r: u32)
    requires
        0 < n < 32,
    ensures
        r == rotr(x, n),
{
    (x >> n) | (x << (32 - n))
}

/// `round`, computed.
#[inline(always)]
fn compute_round(v: Words, k: u32, w: u32) -> (r: Words)
    ensures
        r == round(v, k, w),
{
    hide(add);
    let s1 = compute_rotr(v.e, 6) ^ compute_rotr(v.e, 11) ^ compute_rotr(v.e, 25);
    let c = (v.e & v.f) ^ (!v.e & v.g);
    let t1 = compute_add(compute_add(compute_add(compute_add(v.h, s1), c), k), w);
    let s0 = compute_rotr(v.a, 2) ^ compute_rotr(v.a, 13) ^ compute_rotr(v.a, 22);
    let m = (v.a & v.b) ^ (v.a & v.c) ^ (v.b & v.c);
    let t2 = compute_add(s0, m);
    Words {
        a: compute_add(t1, t2),
        b: v.a,
        c: v.b,
        d: v.c,
        e: compute_add(v.d, t1),
        f: v.e,
        g: v.f,
        h: v.g,
    }
}

/// `be32`, computed.
#[inline(always)]
fn read_be32(s: &[u8], i: usize) -> (r: u32)
    requires
        i + 4 <= s.len(),
    ensures
        r == be32(s@, i as int),
{
    ((s[i] as u32) << 24) | ((s[i + 1] as u32) << 16) | ((s[i + 2] as u32) << 8) | (s[i + 3] as u32)
}

/// Schedule word `t >= 16` from the words before it.
#[inline(always)]
fn next_word(w: &[u32; 64], t: usize, s: Ghost<Seq<u8>>, i: Ghost<int>) -> (r: u32)
    requires
        16 <= t < 64,
        forall|q: int| 0 <= q < t ==> #[trigger] w[q] == schedule(s@, i@, q as nat),
    ensures
        r == schedule(s@, i@, t as nat),
{
    hide(add);
    let (x2, x7, x15, x16) = (w[t - 2], w[t - 7], w[t - 15], w[t - 16]);
    let s1 = compute_rotr(x2, 17) ^ compute_rotr(x2, 19) ^ (x2 >> 10);
    let s0 = compute_rotr(x15, 7) ^ compute_rotr(x15, 18) ^ (x15 >> 3);
    compute_add(compute_add(compute_add(s1, x7), s0), x16)
}

/// The first 16 schedule words of the block at `i`: the block itself.
#[inline(always)]
fn first_words(s: &[u8], i: usize) -> (w: [u32; 64])
    requires
        i + 64 <= s.len(),
    ensures
        forall|t: int| 0 <= t < 16 ==> #[trigger] w[t] == schedule(s@, i as int, t as nat),
{
    hide(add);
    hide(be32);
    let mut w = [0u32;64];
    let mut t: usize = 0;
    while t < 16
        invariant
            t <= 16,
            i + 64 <= s.len(),
            forall|q: int| 0 <= q < t ==> #[trigger] w[q] == schedule(s@, i as int, q as nat),
        decreases 16 - t,
    {
        w[t] = read_be32(s, i + 4 * t);
        t += 1;
    }
    w
}

/// The message schedule of the block at `i`, computed.
#[inline(always)]
fn build_schedule(s: &[u8], i: usize) -> (w: [u32; 64])
    requires
        i + 64 <= s.len(),
    ensures
        forall|t: int| 0 <= t < 64 ==> #[trigger] w[t] == schedule(s@, i as int, t as nat),
{
    hide(schedule);
    let mut w = first_words(s, i);
    let mut t: usize = 16;
    while t < 64
        invariant
            16 <= t <= 64,
            forall|q: int| 0 <= q < t ==> #[trigger] w[q] == schedule(s@, i as int, q as nat),
        decreases 64 - t,
    {
        w[t] = next_word(&w, t, Ghost(s@), Ghost(i as int));
        t += 1;
    }
    w
}

/// The 64 rounds, computed.
#[inline(always)]
fn compute_rounds(v: Words, w: &[u32; 64], s: Ghost<Seq<u8>>, i: Ghost<int>) -> (r: Words)
    requires
        forall|q: int| 0 <= q < 64 ==> #[trigger] w[q] == schedule(s@, i@, q as nat),
    ensures
        r == rounds(v, s@, i@, 64),
{
    hide(schedule);
    let k = K;
    let mut x = v;
    let mut t: usize = 0;
    while t < 64
        invariant
            t <= 64,
            k == K,
            forall|q: int| 0 <= q < 64 ==> #[trigger] w[q] == schedule(s@, i@, q as nat),
            x == rounds(v, s@, i@, t as nat),
        decreases 64 - t,
    {
        x = compute_round(x, k[t], w[t]);
        t += 1;
    }
    x
}

/// `add_words`, computed.
#[inline(always)]
fn compute_add_words(x: Words, v: Words) -> (r: Words)
    ensures
        r == add_words(x, v),
{
    hide(add);
    Words {
        a: compute_add(x.a, v.a),
        b: compute_add(x.b, v.b),
        c: compute_add(x.c, v.c),
        d: compute_add(x.d, v.d),
        e: compute_add(x.e, v.e),
        f: compute_add(x.f, v.f),
        g: compute_add(x.g, v.g),
        h: compute_add(x.h, v.h),
    }
}

/// `block_hash`, computed.
fn compute_block_hash(v: Words, s: &[u8], i: usize) -> (r: Words)
    requires
        i + 64 <= s.len(),
    ensures
        r == block_hash(v, s@, i as int),
{
    let w = build_schedule(s, i);
    compute_add_words(compute_rounds(v, &w, Ghost(s@), Ghost(i as int)), v)
}

/// A block's hash depends on its own 64 bytes only.
proof fn lemma_block_local(v: Words, s: Seq<u8>, i: int, t: Seq<u8>, j: int)
    requires
        0 <= i,
        i + 64 <= s.len(),
        0 <= j,
        j + 64 <= t.len(),
        forall|q: int| 0 <= q < 64 ==> #[trigger] s[i + q] == t[j + q],
    ensures
        block_hash(v, s, i) == block_hash(v, t, j),
{
    hide(add);
    hide(round);
    hide(schedule);
    assert forall|n: nat| n < 64 implies #[trigger] schedule(s, i, n) == schedule(t, j, n) by {
        lemma_schedule_local(s, i, t, j, n);
    }
    lemma_rounds_local(v, s, i, t, j, 64);
}

/// The schedule of a block depends on its own 64 bytes only.
proof fn lemma_schedule_local(s: Seq<u8>, i: int, t: Seq<u8>, j: int, n: nat)
    requires
        forall|q: int| 0 <= q < 64 ==> #[trigger] s[i + q] == t[j + q],
    ensures
        schedule(s, i, n) == schedule(t, j, n),
    decreases n,
{
    hide(add);
    if n < 16 {
        let q = 4 * n;
        assert(s[i + q] == t[j + q] && s[i + (q + 1)] == t[j + (q + 1)]);
        assert(s[i + (q + 2)] == t[j + (q + 2)] && s[i + (q + 3)] == t[j + (q + 3)]);
    } else {
        lemma_schedule_local(s, i, t, j, (n - 2) as nat);
        lemma_schedule_local(s, i, t, j, (n - 7) as nat);
        lemma_schedule_local(s, i, t, j, (n - 15) as nat);
        lemma_schedule_local(s, i, t, j, (n - 16) as nat);
    }
}

/// Equal schedules give equal rounds.
proof fn lemma_rounds_local(v: Words, s: Seq<u8>, i: int, t: Seq<u8>, j: int, n: nat)
    requires
        n <= 64,
        forall|k: nat| k < 64 ==> #[trigger] schedule(s, i, k) == schedule(t, j, k),
    ensures
        rounds(v, s, i, n) == rounds(v, t, j, n),
    decreases n,
{
    hide(round);
    hide(schedule);
    if n > 0 {
        lemma_rounds_local(v, s, i, t, j, (n - 1) as nat);
        assert(schedule(s, i, (n - 1) as nat) == schedule(t, j, (n - 1) as nat));
    }
}

/// Bytes after the first `n` blocks do not change their hash.
proof fn lemma_blocks_prefix(s: Seq<u8>, t: Seq<u8>, n: nat)
    requires
        64 * n <= s.len(),
        64 * n <= t.len(),
        forall|q: int| 0 <= q < 64 * n ==> #[trigger] s[q] == t[q],
    ensures
        blocks_hash(s, n) == blocks_hash(t, n),
    decreases n,
{
    hide(block_hash);
    if n > 0 {
        lemma_blocks_prefix(s, t, (n - 1) as nat);
        let i = 64 * (n - 1);
        lemma_block_local(blocks_hash(s, (n - 1) as nat), s, i, t, i);
    }
}

/// The state holds message `m`: the hash of its first `n` blocks, the `held` bytes after them, and
/// its length modulo 2^64.
spec fn holds(st: State, m: Seq<u8>, n: nat) -> bool {
    &&& m.len() == 64 * n + st.held
    &&& st.held < 64
    &&& st.len == m.len() % 0x1_0000_0000_0000_0000
    &&& st.hash == blocks_hash(m, n)
    &&& tail_is(st.tail, st.held as int, m, 64 * n as int)
}

/// The first `held` bytes of `tail` are those of `m` from `at`.
spec fn tail_is(tail: [u8; 64], held: int, m: Seq<u8>, at: int) -> bool {
    forall|q: int| 0 <= q < held ==> #[trigger] tail[q] == m[at + q]
}

/// The machine state of a computation.
struct State {
    /// The hash of the message's whole blocks.
    hash: Words,
    /// The bytes after the last whole block, in the first `held` places.
    tail: [u8; 64],
    held: usize,
    /// The message's length, modulo 2^64.
    len: u64,
}

/// **A SHA-256 computation in progress**: the message so far is `message`.
pub struct Sha256 {
    state: State,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the invariant reads it"))]
    message: Ghost<Seq<u8>>,
    #[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "ghost: only the invariant reads it"))]
    blocks: Ghost<nat>,
}

impl Sha256 {
    /// The message so far.
    pub closed spec fn message(&self) -> Seq<u8> {
        self.message@
    }

    /// The state is that of the message.
    #[verifier::type_invariant]
    spec fn inv(&self) -> bool {
        holds(self.state, self.message@, self.blocks@)
    }

    /// The empty message.
    pub fn start() -> (r: Self)
        ensures
            r.message() == Seq::<u8>::empty(),
    {
        let state = State { hash: H0, tail: [0;64], held: 0, len: 0 };
        Sha256 { state, message: Ghost(Seq::empty()), blocks: Ghost(0) }
    }

    /// The message with `bytes` after it.
    pub fn update(self, bytes: &[u8]) -> (r: Self)
        ensures
            r.message() == self.message() + bytes@,
    {
        proof {
            use_type_invariant(&self);
        }
        let (state, blocks) = absorb(self.state, bytes, self.message, self.blocks);
        Sha256 { state, message: Ghost(self.message@ + bytes@), blocks }
    }

    /// The message with its padding: a whole number of blocks.
    fn padded(self) -> (r: Self)
        ensures
            r.message() == self.message() + padding(self.message().len()),
            r.message().len() % 64 == 0,
    {
        let ghost m = self.message@;
        proof {
            use_type_invariant(&self);
        }
        let (ones, bits) = build_padding(&self.state, Ghost(m), self.blocks);
        let r = self.update(ones.as_slice()).update(bits.as_slice());
        proof {
            lemma_padded(m, r.message(), ones@, bits@);
        }
        r
    }

    /// The message's digest.
    pub fn finish(self) -> (d: [u8; 32])
        ensures
            d@ == spec_sha256(self.message()),
    {
        hide(holds);
        hide(blocks_hash);
        hide(padding);
        hide(hash_bytes);
        let p = self.padded();
        proof {
            use_type_invariant(&p);
            lemma_whole(p.state, p.message@, p.blocks@);
        }
        digest_bytes(p.state.hash)
    }
}

/// The padding's zeros, from the bytes after the last whole block.
proof fn lemma_zeros(m: Seq<u8>, n: nat, held: int)
    requires
        m.len() == 64 * n + held,
        0 <= held < 64,
    ensures
        zero_count(m.len()) == if held < 56 {
            55 - held
        } else {
            119 - held
        },
        (m.len() + 9 + zero_count(m.len())) % 64 == 0,
{
    assert(m.len() % 64 == held);
}

/// `zero_count`, computed, from the bytes after the message's last whole block.
fn count_zeros(held: usize, m: Ghost<Seq<u8>>, n: Ghost<nat>) -> (r: usize)
    requires
        m@.len() == 64 * n@ + held,
        held < 64,
    ensures
        r == zero_count(m@.len()),
        r < 64,
        (m@.len() + 9 + r) % 64 == 0,
{
    proof {
        lemma_zeros(m@, n@, held as int);
    }
    if held < 56 {
        55 - held
    } else {
        119 - held
    }
}

/// The padding of message `m`, computed: its one bit and zeros, and its length.
fn build_padding(st: &State, m: Ghost<Seq<u8>>, n: Ghost<nat>) -> (r: (Vec<u8>, [u8; 8]))
    requires
        holds(*st, m@, n@),
    ensures
        r.0@ == seq![0x80u8] + zeros(zero_count(m@.len())),
        r.1@ == length_bytes(m@.len()),
        r.1@.len() == 8,
        (m@.len() + 9 + zero_count(m@.len())) % 64 == 0,
{
    let count = count_zeros(st.held, m, n);
    (one_and_zeros(count), write_length_bytes(st.len, Ghost(m@.len())))
}

/// A one bit, then zeros: the byte `0x80` and `n` zero bytes.
fn one_and_zeros(n: usize) -> (r: Vec<u8>)
    requires
        n < 64,
    ensures
        r@ == seq![0x80u8] + zeros(n as nat),
{
    let mut r = vec![0u8; n + 1];
    r[0] = 0x80;
    assert(r@ =~= seq![0x80u8] + zeros(n as nat));
    r
}

/// A message, its one bit and zeros, and its length are the padded message, a whole number of
/// blocks.
proof fn lemma_padded(m: Seq<u8>, all: Seq<u8>, ones: Seq<u8>, bits: Seq<u8>)
    requires
        all == m + ones + bits,
        ones == seq![0x80u8] + zeros(zero_count(m.len())),
        bits == length_bytes(m.len()),
        bits.len() == 8,
        (m.len() + 9 + zero_count(m.len())) % 64 == 0,
    ensures
        all == m + padding(m.len()),
        all.len() % 64 == 0,
{
    hide(length_bytes);
    hide(zero_count);
    assert(all.len() == m.len() + 9 + zero_count(m.len()));
    assert(m + ones + bits =~= m + (ones + bits));
}

/// The state of a message of whole blocks holds the hash of all of them.
proof fn lemma_whole(st: State, m: Seq<u8>, n: nat)
    requires
        holds(st, m, n),
        m.len() % 64 == 0,
    ensures
        st.hash == blocks_hash(m, (m.len() / 64) as nat),
{
    hide(blocks_hash);
    assert(st.held == 0 && m.len() / 64 == n);
}

/// `length_bytes`, computed.
fn write_length_bytes(len: u64, m: Ghost<nat>) -> (r: [u8; 8])
    requires
        len == m@ % 0x1_0000_0000_0000_0000,
    ensures
        r@ == length_bytes(m@),
        r@.len() == 8,
{
    hide(word_bytes);
    let bits = len.wrapping_mul(8);
    proof {
        vstd::arithmetic::div_mod::lemma_mul_mod_noop_right(8, m@ as int, 0x1_0000_0000_0000_0000);
    }
    let hi = write_word_bytes((bits / 0x1_0000_0000) as u32);
    let lo = write_word_bytes((bits % 0x1_0000_0000) as u32);
    let r = [hi[0], hi[1], hi[2], hi[3], lo[0], lo[1], lo[2], lo[3]];
    assert(r@ =~= hi@ + lo@);
    r
}

/// `word_bytes`, computed.
fn write_word_bytes(x: u32) -> (r: [u8; 4])
    ensures
        r@ == word_bytes(x),
{
    let r = [(x >> 24) as u8, (x >> 16) as u8, (x >> 8) as u8, x as u8];
    assert(r@ =~= word_bytes(x));
    r
}

/// Copies `bytes` from `at` on into `tail` from `held` on, until either ends: the new tail, its
/// length and the place in `bytes`.
fn fill(
    tail: [u8; 64],
    held: usize,
    bytes: &[u8],
    at: usize,
    m: Ghost<Seq<u8>>,
    from: Ghost<int>,
) -> (r: ([u8; 64], usize, usize))
    requires
        held <= 64,
        at <= bytes.len(),
        0 <= from@,
        from@ + held - at + bytes.len() == m@.len(),
        forall|q: int| at <= q < bytes.len() ==> #[trigger] bytes[q] == m@[from@ + held - at + q],
        tail_is(tail, held as int, m@, from@),
    ensures
        held <= r.1 <= 64,
        r.2 <= bytes.len(),
        r.1 - held == r.2 - at,
        r.1 == 64 || r.2 == bytes.len(),
        tail_is(r.0, r.1 as int, m@, from@),
{
    let (mut t, mut h, mut a) = (tail, held, at);
    while h < 64 && a < bytes.len()
        invariant
            held <= h <= 64,
            at <= a <= bytes.len(),
            h - held == a - at,
            forall|q: int|
                at <= q < bytes.len() ==> #[trigger] bytes[q] == m@[from@ + held - at + q],
            tail_is(t, h as int, m@, from@),
        decreases 64 - h,
    {
        t[h] = bytes[a];
        h += 1;
        a += 1;
    }
    (t, h, a)
}

/// Hashes the whole blocks of `bytes` from `at` on in place: the hash and the place after them.
fn whole_blocks(hash: Words, bytes: &[u8], at: usize, m: Ghost<Seq<u8>>, n: Ghost<nat>) -> (r: (
    Words,
    usize,
    Ghost<nat>,
))
    requires
        at <= bytes.len(),
        64 * n@ - at + bytes.len() == m@.len(),
        forall|q: int| at <= q < bytes.len() ==> #[trigger] bytes[q] == m@[64 * n@ - at + q],
        hash == blocks_hash(m@, n@),
    ensures
        at <= r.1 <= bytes.len(),
        bytes.len() - r.1 < 64,
        r.1 - at == 64 * (r.2@ - n@),
        r.0 == blocks_hash(m@, r.2@),
{
    hide(block_hash);
    let (mut h, mut a) = (hash, at);
    let ghost mut k = n@;
    while bytes.len() - a >= 64
        invariant
            at <= a <= bytes.len(),
            a - at == 64 * (k - n@),
            k >= n@,
            64 * n@ - at + bytes.len() == m@.len(),
            forall|q: int| at <= q < bytes.len() ==> #[trigger] bytes[q] == m@[64 * n@ - at + q],
            h == blocks_hash(m@, k),
        decreases bytes.len() - a,
    {
        proof {
            assert forall|q: int| 0 <= q < 64 implies #[trigger] bytes@[a + q] == m@[64 * k
                + q] by {
                assert(bytes[a + q] == m@[64 * n@ - at + (a + q)]);
            }
            lemma_block_local(h, bytes@, a as int, m@, 64 * k as int);
        }
        h = compute_block_hash(h, bytes, a);
        proof {
            k = k + 1;
        }
        a += 64;
    }
    (h, a, Ghost(k))
}

/// The state of `m` read as a state of a longer message `all`: the same blocks, the same bytes
/// after them.
proof fn lemma_longer(st: State, m: Seq<u8>, bytes: Seq<u8>, n: nat)
    requires
        holds(st, m, n),
    ensures
        ({
            let all = m + bytes;
            &&& all.len() == 64 * n + st.held + bytes.len()
            &&& st.hash == blocks_hash(all, n)
            &&& tail_is(st.tail, st.held as int, all, 64 * n as int)
            &&& forall|q: int|
                0 <= q < bytes.len() ==> #[trigger] bytes[q] == all[64 * n + st.held + q]
        }),
{
    hide(blocks_hash);
    lemma_blocks_prefix(m, m + bytes, n);
}

/// The state with `bytes` after the message `m` of `n` whole blocks. Whole blocks are hashed where
/// they lie; only a block that starts in the old bytes is copied.
fn absorb(st: State, bytes: &[u8], m: Ghost<Seq<u8>>, n: Ghost<nat>) -> (r: (State, Ghost<nat>))
    requires
        holds(st, m@, n@),
    ensures
        holds(r.0, m@ + bytes@, r.1@),
{
    hide(blocks_hash);
    let ghost all = m@ + bytes@;
    let len = st.len.wrapping_add(bytes.len() as u64);
    proof {
        lemma_longer(st, m@, bytes@, n@);
        lemma_length(m@, bytes@, len);
    }
    absorb_all(st, len, bytes, Ghost(all), n)
}

/// The length of the longer message, modulo 2^64.
proof fn lemma_length(m: Seq<u8>, bytes: Seq<u8>, len: u64)
    requires
        bytes.len() <= u64::MAX,
        len == (m.len() % 0x1_0000_0000_0000_0000 + bytes.len()) % 0x1_0000_0000_0000_0000,
    ensures
        len == (m + bytes).len() % 0x1_0000_0000_0000_0000,
{
    vstd::arithmetic::div_mod::lemma_add_mod_noop(
        m.len() as int,
        bytes.len() as int,
        0x1_0000_0000_0000_0000,
    );
}

/// `absorb` over the whole message `all`, whose length modulo 2^64 is `len`.
fn absorb_all(st: State, len: u64, bytes: &[u8], all: Ghost<Seq<u8>>, n: Ghost<nat>) -> (r: (
    State,
    Ghost<nat>,
))
    requires
        st.held < 64,
        all@.len() == 64 * n@ + st.held + bytes.len(),
        st.hash == blocks_hash(all@, n@),
        tail_is(st.tail, st.held as int, all@, 64 * n@ as int),
        forall|q: int| 0 <= q < bytes.len() ==> #[trigger] bytes@[q] == all@[64 * n@ + st.held + q],
        len == all@.len() % 0x1_0000_0000_0000_0000,
    ensures
        holds(r.0, all@, r.1@),
{
    hide(blocks_hash);
    if st.held == 0 {
        return absorb_blocks(st.hash, st.tail, len, bytes, 0, all, n);
    }
    let (tail, held, at) = fill(st.tail, st.held, bytes, 0, all, Ghost(64 * n@ as int));
    if held < 64 {
        return (State { hash: st.hash, tail, held, len }, n);
    }
    let hash = tail_block(st.hash, &tail, all, n);
    absorb_blocks(hash, tail, len, bytes, at, all, Ghost(n@ + 1))
}

/// Hashes the full `tail`, which is block `n` of `m`.
fn tail_block(hash: Words, tail: &[u8; 64], m: Ghost<Seq<u8>>, n: Ghost<nat>) -> (r: Words)
    requires
        hash == blocks_hash(m@, n@),
        tail_is(*tail, 64, m@, 64 * n@ as int),
        64 * n@ + 64 <= m@.len(),
    ensures
        r == blocks_hash(m@, n@ + 1),
{
    hide(block_hash);
    proof {
        assert forall|q: int| 0 <= q < 64 implies #[trigger] tail@[0 + q] == m@[64 * n@ + q] by {
            assert(tail[q] == m@[64 * n@ + q]);
        }
        lemma_block_local(hash, tail@, 0, m@, 64 * n@ as int);
        lemma_blocks_step(m@, n@);
    }
    compute_block_hash(hash, tail.as_slice(), 0)
}

/// The state of message `m`, whose first `n` blocks are hashed and whose rest is `bytes` from `at`
/// on.
fn absorb_blocks(
    hash: Words,
    tail: [u8; 64],
    len: u64,
    bytes: &[u8],
    at: usize,
    m: Ghost<Seq<u8>>,
    n: Ghost<nat>,
) -> (r: (State, Ghost<nat>))
    requires
        at <= bytes.len(),
        64 * n@ - at + bytes.len() == m@.len(),
        forall|q: int| at <= q < bytes.len() ==> #[trigger] bytes[q] == m@[64 * n@ - at + q],
        hash == blocks_hash(m@, n@),
        len == m@.len() % 0x1_0000_0000_0000_0000,
    ensures
        holds(r.0, m@, r.1@),
{
    hide(blocks_hash);
    let (hash, a, k) = whole_blocks(hash, bytes, at, m, n);
    let (tail, held, _end) = fill(tail, 0, bytes, a, m, Ghost(64 * k@ as int));
    (State { hash, tail, held, len }, k)
}

/// One block more.
proof fn lemma_blocks_step(s: Seq<u8>, n: nat)
    ensures
        blocks_hash(s, n + 1) == block_hash(blocks_hash(s, n), s, 64 * n as int),
{
    hide(block_hash);
}

/// `hash_bytes`, computed.
fn digest_bytes(v: Words) -> (d: [u8; 32])
    ensures
        d@ == hash_bytes(v),
{
    hide(word_bytes);
    let (a, b, c, d) = (
        write_word_bytes(v.a),
        write_word_bytes(v.b),
        write_word_bytes(v.c),
        write_word_bytes(v.d),
    );
    let (e, f, g, h) = (
        write_word_bytes(v.e),
        write_word_bytes(v.f),
        write_word_bytes(v.g),
        write_word_bytes(v.h),
    );
    let r = [
        a[0],
        a[1],
        a[2],
        a[3],
        b[0],
        b[1],
        b[2],
        b[3],
        c[0],
        c[1],
        c[2],
        c[3],
        d[0],
        d[1],
        d[2],
        d[3],
        e[0],
        e[1],
        e[2],
        e[3],
        f[0],
        f[1],
        f[2],
        f[3],
        g[0],
        g[1],
        g[2],
        g[3],
        h[0],
        h[1],
        h[2],
        h[3],
    ];
    assert(r@ =~= a@ + b@ + c@ + d@ + e@ + f@ + g@ + h@);
    r
}

/// **The SHA-256 digest of `bytes`.**
pub fn sha256(bytes: &[u8]) -> (d: [u8; 32])
    ensures
        d@ == spec_sha256(bytes@),
{
    let h = Sha256::start().update(bytes);
    assert(Seq::<u8>::empty() + bytes@ =~= bytes@);
    h.finish()
}

} // verus!
