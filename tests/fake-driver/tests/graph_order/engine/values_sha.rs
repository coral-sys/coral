//! **SHA-256 for the many bytes of a unit's calls**, by the processor's own instructions where it
//! has them, several times as quick as the plain code. A GPU waits while a call is hashed. It is
//! the same digest as [`coral_tcb::digest`], which is proved, does the work on any other processor,
//! and is what the test holds this against. No file that Coral pins goes through here.
use coral_tcb::digest;
#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// The 64 numbers of FIPS 180-4, 4.2.2.
const K: [u32; 64] = [
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
];

/// The blocks of `s`, whose length is a multiple of 64, into the state `v` (its words a to h in
/// this order).
#[cfg(target_arch = "x86_64")]
///
/// # Safety
/// The processor has these instructions.
#[target_feature(enable = "sha,sse2,ssse3,sse4.1")]
unsafe fn blocks(v: &mut [u32; 8], s: &[u8]) {
    let swap = _mm_set_epi64x(0x0c0d_0e0f_0809_0a0b, 0x0405_0607_0001_0203);
    // SAFETY: each place that is read has 16 bytes: half a state, a quarter of a block, four numbers of K.
    let load = |p: *const u32| unsafe { _mm_loadu_si128(p.cast()) };
    let (abcd, efgh) = (
        _mm_shuffle_epi32::<0xB1>(load(v.as_ptr())),
        _mm_shuffle_epi32::<0x1B>(load(v[4..].as_ptr())),
    );
    let (mut abef, mut cdgh) = (
        _mm_alignr_epi8::<8>(abcd, efgh),
        _mm_blend_epi16::<0xF0>(efgh, abcd),
    );
    for b in s.chunks_exact(64) {
        let (had0, had1) = (abef, cdgh);
        let mut w = [_mm_setzero_si128(); 4];
        for (i, x) in w.iter_mut().enumerate() {
            *x = _mm_shuffle_epi8(load(b[16 * i..].as_ptr().cast()), swap);
        }
        for i in 0..16 {
            if i >= 4 {
                let near = _mm_alignr_epi8::<4>(w[3], w[2]);
                let next = _mm_sha256msg2_epu32(
                    _mm_add_epi32(_mm_sha256msg1_epu32(w[0], w[1]), near),
                    w[3],
                );
                w = [w[1], w[2], w[3], next];
            }
            let x = _mm_add_epi32(w[i.min(3)], load(K[4 * i..].as_ptr()));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, x);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32::<0x0E>(x));
        }
        (abef, cdgh) = (_mm_add_epi32(abef, had0), _mm_add_epi32(cdgh, had1));
    }
    let (feba, dchg) = (
        _mm_shuffle_epi32::<0x1B>(abef),
        _mm_shuffle_epi32::<0xB1>(cdgh),
    );
    // SAFETY: each half of the state has 16 bytes.
    unsafe {
        _mm_storeu_si128(v.as_mut_ptr().cast(), _mm_blend_epi16::<0xF0>(feba, dchg));
        _mm_storeu_si128(v[4..].as_mut_ptr().cast(), _mm_alignr_epi8::<8>(dchg, feba));
    }
}

/// The first state, FIPS 180-4, 5.3.3.
const FIRST: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

/// Whether this processor has them.
fn has() -> bool {
    #[cfg(target_arch = "x86_64")]
    let has = is_x86_feature_detected!("sha")
        && is_x86_feature_detected!("ssse3")
        && is_x86_feature_detected!("sse4.1");
    #[cfg(not(target_arch = "x86_64"))]
    let has = false;
    has
}

/// The state after the blocks of `s`, whose length is a multiple of 64.
fn after(v: &mut [u32; 8], s: &[u8]) {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: only [`Sha256::start`] makes one that comes here, and only where `has` saw the processor's instructions.
    unsafe {
        blocks(v, s);
    }
    #[cfg(not(target_arch = "x86_64"))]
    let _ = (v, s);
}

/// A digest that has begun.
pub enum Sha256 {
    Own {
        state: [u32; 8],
        rest: Vec<u8>,
        bytes: u64,
    },
    Plain(digest::Sha256),
}

impl Sha256 {
    pub fn start() -> Sha256 {
        if has() {
            Sha256::Own {
                state: FIRST,
                rest: vec![],
                bytes: 0,
            }
        } else {
            Sha256::Plain(digest::Sha256::start())
        }
    }

    /// The bytes `x` more.
    pub fn update(self, x: &[u8]) -> Sha256 {
        match self {
            Sha256::Plain(d) => Sha256::Plain(d.update(x)),
            Sha256::Own {
                mut state,
                mut rest,
                bytes,
            } => {
                let bytes = bytes + x.len() as u64;
                // `rest` has less than a block.
                let (first, x) = x.split_at(if rest.is_empty() {
                    0
                } else {
                    (64 - rest.len()).min(x.len())
                });
                rest.extend_from_slice(first);
                if rest.len() == 64 {
                    after(&mut state, &rest);
                    rest.clear();
                }
                let (whole, last) = x.split_at(x.len() - x.len() % 64);
                after(&mut state, whole);
                rest.extend_from_slice(last);
                Sha256::Own { state, rest, bytes }
            }
        }
    }

    pub fn finish(self) -> [u8; 32] {
        match self {
            Sha256::Plain(d) => d.finish(),
            Sha256::Own {
                mut state,
                mut rest,
                bytes,
            } => {
                rest.push(0x80);
                let zeros = (120 - rest.len() % 64) % 64;
                rest.resize(rest.len() + zeros, 0);
                rest.extend_from_slice(&(bytes * 8).to_be_bytes());
                after(&mut state, &rest);
                let mut out = [0; 32];
                out.chunks_exact_mut(4)
                    .zip(state)
                    .for_each(|(o, x)| o.copy_from_slice(&x.to_be_bytes()));
                out
            }
        }
    }
}
