//! **SHA-256** (FIPS 180-4), the digest every pinned byte is checked with: `spec_sha256` defines it
//! as a function of the message's bytes, and [`sha256`] is proved to compute it. The definition
//! cites the standard's section or equation at each step, and NIST's published examples test it.
//! What stays trusted is this definition and that no two of the files Coral pins share a digest.
//! The code and its proof are in `digest/compute.rs`, which Verus checks against the definition.
//!
//! The files of a checkpoint are pinned by their pieces: `spec_file_digest`, at the end of the
//! definitions, says how.
//!
//! [`Sha256`] takes a message in pieces, so a file read into several buffers is hashed where its
//! bytes already lie.
use vstd::prelude::*;

mod compute;

pub use compute::{sha256, sha256_of_eight, Sha256};

verus! {

/// Whether this crate was compiled for processors with registers of 256 bits (AVX2), as the server
/// that is handed out is: such a program must not run on another processor, and says so at its
/// start.
#[cfg(target_feature = "avx2")]
pub fn built_for_avx2() -> bool {
    true
}

/// Whether this crate was compiled for processors with AVX2: it was not, so it runs on every x86-64
/// processor.
#[cfg(not(target_feature = "avx2"))]
pub fn built_for_avx2() -> bool {
    false
}

/// The round constants (section 4.2.2).
const K: [u32; 64] = [
    0x428a2f98,
    0x71374491,
    0xb5c0fbcf,
    0xe9b5dba5,
    0x3956c25b,
    0x59f111f1,
    0x923f82a4,
    0xab1c5ed5,
    0xd807aa98,
    0x12835b01,
    0x243185be,
    0x550c7dc3,
    0x72be5d74,
    0x80deb1fe,
    0x9bdc06a7,
    0xc19bf174,
    0xe49b69c1,
    0xefbe4786,
    0x0fc19dc6,
    0x240ca1cc,
    0x2de92c6f,
    0x4a7484aa,
    0x5cb0a9dc,
    0x76f988da,
    0x983e5152,
    0xa831c66d,
    0xb00327c8,
    0xbf597fc7,
    0xc6e00bf3,
    0xd5a79147,
    0x06ca6351,
    0x14292967,
    0x27b70a85,
    0x2e1b2138,
    0x4d2c6dfc,
    0x53380d13,
    0x650a7354,
    0x766a0abb,
    0x81c2c92e,
    0x92722c85,
    0xa2bfe8a1,
    0xa81a664b,
    0xc24b8b70,
    0xc76c51a3,
    0xd192e819,
    0xd6990624,
    0xf40e3585,
    0x106aa070,
    0x19a4c116,
    0x1e376c08,
    0x2748774c,
    0x34b0bcb5,
    0x391c0cb3,
    0x4ed8aa4a,
    0x5b9cca4f,
    0x682e6ff3,
    0x748f82ee,
    0x78a5636f,
    0x84c87814,
    0x8cc70208,
    0x90befffa,
    0xa4506ceb,
    0xbef9a3f7,
    0xc67178f2,
];

/// The hash value's eight words: `a` to `h` of the standard.
#[derive(Clone, Copy)]
struct Words {
    /// Word 0.
    a: u32,
    /// Word 1.
    b: u32,
    /// Word 2.
    c: u32,
    /// Word 3.
    d: u32,
    /// Word 4.
    e: u32,
    /// Word 5.
    f: u32,
    /// Word 6.
    g: u32,
    /// Word 7.
    h: u32,
}

/// The initial hash value (section 5.3.3).
const H0: Words = Words {
    a: 0x6a09e667,
    b: 0xbb67ae85,
    c: 0x3c6ef372,
    d: 0xa54ff53a,
    e: 0x510e527f,
    f: 0x9b05688c,
    g: 0x1f83d9ab,
    h: 0x5be0cd19,
};

/// Addition modulo 2^32 (section 3.2).
spec fn add(x: u32, y: u32) -> u32 {
    ((x + y) % 0x1_0000_0000) as u32
}

/// Rotation right by `n` bits (section 3.2).
spec fn rotr(x: u32, n: u32) -> u32 {
    (x >> n) | (x << ((32 - n) as u32))
}

/// `Ch` (equation 4.2).
spec fn ch(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (!x & z)
}

/// `Maj` (equation 4.3).
spec fn maj(x: u32, y: u32, z: u32) -> u32 {
    (x & y) ^ (x & z) ^ (y & z)
}

/// Capital sigma 0 (equation 4.4).
spec fn big0(x: u32) -> u32 {
    rotr(x, 2) ^ rotr(x, 13) ^ rotr(x, 22)
}

/// Capital sigma 1 (equation 4.5).
spec fn big1(x: u32) -> u32 {
    rotr(x, 6) ^ rotr(x, 11) ^ rotr(x, 25)
}

/// Small sigma 0 (equation 4.6).
spec fn small0(x: u32) -> u32 {
    rotr(x, 7) ^ rotr(x, 18) ^ (x >> 3)
}

/// Small sigma 1 (equation 4.7).
spec fn small1(x: u32) -> u32 {
    rotr(x, 17) ^ rotr(x, 19) ^ (x >> 10)
}

/// Four bytes from `i` as one big-endian word (section 3.1).
spec fn be32(s: Seq<u8>, i: int) -> u32 {
    ((s[i] as u32) << 24) | ((s[i + 1] as u32) << 16) | ((s[i + 2] as u32) << 8) | (s[i + 3] as u32)
}

/// Word `t` of the message schedule of the 64-byte block at `i` (section 6.2.2, step 1).
spec fn schedule(s: Seq<u8>, i: int, t: nat) -> u32
    decreases t,
{
    if t < 16 {
        be32(s, i + 4 * t)
    } else {
        add(
            add(
                add(small1(schedule(s, i, (t - 2) as nat)), schedule(s, i, (t - 7) as nat)),
                small0(schedule(s, i, (t - 15) as nat)),
            ),
            schedule(s, i, (t - 16) as nat),
        )
    }
}

/// One round with constant `k` and schedule word `w` (section 6.2.2, step 3).
spec fn round(v: Words, k: u32, w: u32) -> Words {
    let t1 = add(add(add(add(v.h, big1(v.e)), ch(v.e, v.f, v.g)), k), w);
    let t2 = add(big0(v.a), maj(v.a, v.b, v.c));
    Words { a: add(t1, t2), b: v.a, c: v.b, d: v.c, e: add(v.d, t1), f: v.e, g: v.f, h: v.g }
}

/// The working words after `t` rounds on the block at `i` (section 6.2.2, steps 2 and 3).
spec fn rounds(v: Words, s: Seq<u8>, i: int, t: nat) -> Words
    decreases t,
{
    if t == 0 {
        v
    } else {
        round(rounds(v, s, i, (t - 1) as nat), K[t - 1], schedule(s, i, (t - 1) as nat))
    }
}

/// Word by word addition.
spec fn add_words(x: Words, v: Words) -> Words {
    Words {
        a: add(x.a, v.a),
        b: add(x.b, v.b),
        c: add(x.c, v.c),
        d: add(x.d, v.d),
        e: add(x.e, v.e),
        f: add(x.f, v.f),
        g: add(x.g, v.g),
        h: add(x.h, v.h),
    }
}

/// The hash value after the block at `i` (section 6.2.2, step 4).
spec fn block_hash(v: Words, s: Seq<u8>, i: int) -> Words {
    add_words(rounds(v, s, i, 64), v)
}

/// The hash value after the first `n` blocks of `s`.
spec fn blocks_hash(s: Seq<u8>, n: nat) -> Words
    decreases n,
{
    if n == 0 {
        H0
    } else {
        block_hash(blocks_hash(s, (n - 1) as nat), s, 64 * (n - 1))
    }
}

/// A word's four bytes, big endian.
spec fn word_bytes(x: u32) -> Seq<u8> {
    seq![(x >> 24) as u8, (x >> 16) as u8, (x >> 8) as u8, x as u8]
}

/// The zero bytes in the padding of a message of `len` bytes: up to 8 bytes before a block's end.
spec fn zero_count(len: nat) -> nat {
    if len % 64 < 56 {
        (55 - len % 64) as nat
    } else {
        (119 - len % 64) as nat
    }
}

/// `n` zero bytes.
spec fn zeros(n: nat) -> Seq<u8> {
    Seq::new(n, |k: int| 0u8)
}

/// The length in bits, as a 64-bit big-endian number. The standard defines the digest of messages
/// of fewer than 2^64 bits (section 6.2). No message in memory reaches that limit; past it, the bit
/// count is taken modulo 2^64.
spec fn length_bytes(len: nat) -> Seq<u8> {
    let bits = (8 * len) % 0x1_0000_0000_0000_0000;
    word_bytes((bits / 0x1_0000_0000) as u32) + word_bytes((bits % 0x1_0000_0000) as u32)
}

/// The padding of a message of `len` bytes (section 5.1.1): a one bit, zeros, then the length in
/// bits.
spec fn padding(len: nat) -> Seq<u8> {
    seq![0x80u8] + zeros(zero_count(len)) + length_bytes(len)
}

/// The hash value's 32 bytes.
spec fn hash_bytes(v: Words) -> Seq<u8> {
    word_bytes(v.a) + word_bytes(v.b) + word_bytes(v.c) + word_bytes(v.d) + word_bytes(v.e)
        + word_bytes(v.f) + word_bytes(v.g) + word_bytes(v.h)
}

/// **The SHA-256 digest of the message `m`** (section 6.2): the hash value after the padded
/// message's blocks.
pub closed spec fn spec_sha256(m: Seq<u8>) -> Seq<u8> {
    let p = m + padding(m.len());
    hash_bytes(blocks_hash(p, (p.len() / 64) as nat))
}

/// The length of a piece of a file: 16 MiB.
pub const PIECE: usize = 0x100_0000;

/// How many pieces a file of `len` bytes has: the last one is what is left.
pub open spec fn piece_count(len: nat) -> nat {
    ((len + PIECE - 1) / PIECE as int) as nat
}

/// Piece `k` of the file `m`.
pub open spec fn piece(m: Seq<u8>, k: int) -> Seq<u8> {
    let end = (k + 1) * PIECE;
    m.subrange(
        k * PIECE,
        if end <= m.len() {
            end
        } else {
            m.len() as int
        },
    )
}

/// The digests of the first `n` pieces of `m`, one behind the other.
pub open spec fn piece_digests(m: Seq<u8>, n: nat) -> Seq<u8>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        piece_digests(m, (n - 1) as nat) + spec_sha256(piece(m, n - 1))
    }
}

/// **The digest that a checkpoint's file `m` is pinned by**: the SHA-256 of the list of its pieces'
/// SHA-256s. Two files with one digest are one file, unless SHA-256 has a collision: their lists
/// are equal, so they have as many pieces, and each piece the same digest. The code that computes
/// it is `checkpoint/pieces.rs` in coral-runtime-plugin, which Verus checks against this.
#[verifier::opaque]
pub open spec fn spec_file_digest(m: Seq<u8>) -> Seq<u8> {
    spec_sha256(piece_digests(m, piece_count(m.len())))
}

} // verus!
#[cfg(test)]
mod tests {
    use super::{sha256, Sha256};

    fn hex(d: [u8; 32]) -> String {
        d.iter().map(|b| format!("{b:02x}")).collect()
    }

    /// NIST's one-block and two-block examples, to which FIPS 180-4 refers (appendix A.2), and a
    /// million `a`s (FIPS 180-2, appendix B.3). Also the empty message, and the two-block message
    /// of the SHA-512 example (FIPS 180-2, appendix C.2) with its SHA-256 digest.
    #[test]
    fn known_answers() {
        let cases: [(&[u8], &str); 4] = [
            (b"", "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"),
            (b"abc", "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"),
            (
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq",
                "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1",
            ),
            (
                b"abcdefghbcdefghicdefghijdefghijkefghijklfghijklmghijklmnhijklmnoijklmnopjklmnopqklmnopqrlmnopqrsmnopqrstnopqrstu",
                "cf5b16a778af8380036ce59e7b0492370b249b11e8f07a51afac45037afee9d1",
            ),
        ];
        for (m, d) in cases {
            assert_eq!(hex(sha256(m)), d);
        }
        assert_eq!(
            hex(sha256(&vec![b'a'; 1_000_000])),
            "cdc76e5c9914fb9281a1c7e284d73e67f1809a48a497200e046d39ccc7112cd0"
        );
    }

    /// The lengths where the padding changes shape: 55 and 119 bytes leave room for the length word
    /// alone, one more byte starts another block. Digests of that many `a`s, from an independent
    /// implementation. A padding one byte longer or shorter fails here.
    #[test]
    fn known_answers_at_the_padding_edges() {
        for (n, d) in [
            (
                55,
                "9f4390f8d30c2dd92ec9f095b65e2b9ae9b0a925a5258e241c9f1e910f734318",
            ),
            (
                56,
                "b35439a4ac6f0948b6d6f9e3c6af0f5f590ce20f1bde7090ef7970686ec6738a",
            ),
            (
                63,
                "7d3e74a05d7db15bce4ad9ec0658ea98e3f06eeecf16b4c6fff2da457ddc2f34",
            ),
            (
                64,
                "ffe054fe7ae0cb6dc65c3af9b61d5209f439851db43d0ba5997337df154668eb",
            ),
            (
                119,
                "31eba51c313a5c08226adf18d4a359cfdfd8d2e816b13f4af952f7ea6584dcfb",
            ),
            (
                120,
                "2f3d335432c70b580af0e8e1b3674a7c020d683aa5f73aaaedfdc55af904c21c",
            ),
        ] {
            assert_eq!(hex(sha256(&vec![b'a'; n])), d, "{n}");
        }
    }

    /// Any cut into pieces gives the digest of the whole.
    #[test]
    fn pieces_hash_as_the_whole() {
        let m: Vec<u8> = (0..300u32).map(|i| (i * 7 + 3) as u8).collect();
        for n in [0, 1, 55, 56, 57, 63, 64, 65, 119, 120, 127, 128, 129, 300] {
            let whole = sha256(&m[..n]);
            for step in [1, 3, 63, 64, 65, 130] {
                let mut h = Sha256::start();
                for piece in m[..n].chunks(step) {
                    h = h.update(piece);
                }
                assert_eq!(h.finish(), whole, "{n} by {step}");
            }
        }
    }
}
