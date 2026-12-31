//! **The code digest**: [`decode_sha256`] decodes a manifest's `code-sha256` span, exactly 64
//! lowercase hex digits, to the 32 bytes it writes, so a backend passes the manifest's digest
//! through unchanged and no backend keeps its own decoder.
use vstd::prelude::*;

use crate::ManifestSpan;

verus! {

/// The number of hex digits of a SHA-256 digest.
pub const SHA256_HEX_DIGITS: usize = 64;

/// The number of bytes of a SHA-256 digest.
pub const SHA256_BYTES: usize = 32;

/// A lowercase hex digit (`0-9`, `a-f`).
pub open spec fn spec_lower_hex(c: u8) -> bool {
    (48 <= c && c <= 57) || (97 <= c && c <= 102)
}

/// The value of a lowercase hex digit.
pub open spec fn spec_hex_value(c: u8) -> int {
    if c <= 57 {
        c - 48
    } else {
        c - 87
    }
}

/// The span is in bounds and holds exactly 64 lowercase hex digits.
pub closed spec fn spec_sha256_hex(b: Seq<u8>, s: ManifestSpan) -> bool {
    &&& s.start <= s.end <= b.len()
    &&& s.end - s.start == SHA256_HEX_DIGITS
    &&& forall|i: int| s.start <= i < s.end ==> spec_lower_hex(#[trigger] b[i])
}

/// Byte `k` of the digest the span writes: the hex pair at digits `2k` and `2k + 1`, high digit
/// first.
pub open spec fn spec_sha256_byte(b: Seq<u8>, s: ManifestSpan, k: int) -> u8 {
    (spec_hex_value(b[s.start + 2 * k]) * 16 + spec_hex_value(b[s.start + 2 * k + 1])) as u8
}

/// **The digest the span writes**, if it is exactly 64 lowercase hex digits.
pub open spec fn spec_decode_sha256(b: Seq<u8>, s: ManifestSpan) -> Option<Seq<u8>> {
    if spec_sha256_hex(b, s) {
        Some(Seq::new(SHA256_BYTES as nat, |k: int| spec_sha256_byte(b, s, k)))
    } else {
        None
    }
}

#[allow(clippy::manual_range_contains, reason = "Verus verifies the comparison form")]
fn lower_hex(c: u8) -> (r: bool)
    ensures
        r == spec_lower_hex(c),
{
    (48 <= c && c <= 57) || (97 <= c && c <= 102)
}

fn hex_value(c: u8) -> (r: u8)
    requires
        spec_lower_hex(c),
    ensures
        r == spec_hex_value(c),
        r <= 15,
{
    if c <= 57 {
        c - 48
    } else {
        c - 87
    }
}

/// **Decodes a `code-sha256` span** of `bytes` to its 32 bytes, exactly as `spec_decode_sha256`
/// says: `None` unless the span is in bounds and holds exactly 64 lowercase hex digits.
pub fn decode_sha256(bytes: &[u8], span: ManifestSpan) -> (r: Option<[u8; 32]>)
    ensures
        match r {
            Some(d) => spec_decode_sha256(bytes@, span) == Some(d@),
            None => spec_decode_sha256(bytes@, span) is None,
        },
{
    if span.start > span.end || span.end > bytes.len() || span.end - span.start
        != SHA256_HEX_DIGITS {
        return None;
    }
    let mut i = span.start;
    while i < span.end
        invariant
            span.start <= i <= span.end <= bytes@.len(),
            forall|j: int| span.start <= j < i ==> spec_lower_hex(#[trigger] bytes@[j]),
        decreases span.end - i,
    {
        let ok = lower_hex(bytes[i]);
        if !ok {
            return None;
        }
        i += 1;
    }
    let mut out = [0u8;32];
    let mut k: usize = 0;
    while k < SHA256_BYTES
        invariant
            spec_sha256_hex(bytes@, span),
            k <= SHA256_BYTES,
            forall|j: int| 0 <= j < k ==> out@[j] == spec_sha256_byte(bytes@, span, j),
        decreases SHA256_BYTES - k,
    {
        let hi = hex_value(bytes[span.start + 2 * k]);
        let lo = hex_value(bytes[span.start + 2 * k + 1]);
        out[k] = hi * 16 + lo;
        k += 1;
    }
    proof {
        assert(out@ =~= Seq::new(SHA256_BYTES as nat, |j: int| spec_sha256_byte(bytes@, span, j)));
    }
    Some(out)
}

} // verus!
