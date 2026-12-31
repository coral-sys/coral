//! **The header's grammar**, as a deterministic reading over positions.
//!
//! A file starts with an 8-byte little-endian length `n`, then `n` bytes of JSON header, then the
//! data. The grammar covers only a compact form of the header, the one that the reference
//! `safetensors` library writes when no string has a character to escape or one outside ASCII: no
//! whitespace, keys in the order `dtype`, `shape`, `data_offsets`, strings of printable ASCII
//! without `"` or `\`, decimals without leading zeros that fit 64 bits, an optional `__metadata__`
//! object first, with one pair of strings or more, then spaces up to `n` bytes. The tensors are
//! listed in data order: the first starts at 0 and each starts where the one before ends
//! (`in_data_order`). A file whose header is written in another way is refused, even if it is valid
//! safetensors.
//!
//! Each reader takes the bytes `s` and a position and returns what it read with the position after
//! it, or `None`. Readers of lists carry fuel, at first the input length. That is enough, because
//! an item takes at least one byte.
#[cfg(verus_keep_ghost)]
use crate::json::{byte_at, lit_at, read_dec, read_str};
use vstd::prelude::*;

#[cfg(verus_keep_ghost)]
use coral_runtime_plugin::plugin::checkpoint::GhostTensorEntry;
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;
#[cfg(verus_keep_ghost)]
use crate::safetensors::order::by_name;

verus! {

/// The opening of the metadata object, `"__metadata__":{`.
pub const META_OPEN: [u8; 16] = [
    '"' as u8,
    '_' as u8,
    '_' as u8,
    'm' as u8,
    'e' as u8,
    't' as u8,
    'a' as u8,
    'd' as u8,
    'a' as u8,
    't' as u8,
    'a' as u8,
    '_' as u8,
    '_' as u8,
    '"' as u8,
    ':' as u8,
    '{' as u8,
];

/// The metadata object's key, `__metadata__`, which no tensor may have as its name.
pub const META_NAME: [u8; 12] = [
    '_' as u8,
    '_' as u8,
    'm' as u8,
    'e' as u8,
    't' as u8,
    'a' as u8,
    'd' as u8,
    'a' as u8,
    't' as u8,
    'a' as u8,
    '_' as u8,
    '_' as u8,
];

/// Between a tensor's name and its dtype, `:{"dtype":`.
pub const TO_DTYPE: [u8; 10] = [
    ':' as u8,
    '{' as u8,
    '"' as u8,
    'd' as u8,
    't' as u8,
    'y' as u8,
    'p' as u8,
    'e' as u8,
    '"' as u8,
    ':' as u8,
];

/// Between a dtype and its shape, `,"shape":[`.
pub const TO_SHAPE: [u8; 10] = [
    ',' as u8,
    '"' as u8,
    's' as u8,
    'h' as u8,
    'a' as u8,
    'p' as u8,
    'e' as u8,
    '"' as u8,
    ':' as u8,
    '[' as u8,
];

/// Between a shape and its data range, `],"data_offsets":[`.
pub const TO_RANGE: [u8; 18] = [
    ']' as u8,
    ',' as u8,
    '"' as u8,
    'd' as u8,
    'a' as u8,
    't' as u8,
    'a' as u8,
    '_' as u8,
    'o' as u8,
    'f' as u8,
    'f' as u8,
    's' as u8,
    'e' as u8,
    't' as u8,
    's' as u8,
    '"' as u8,
    ':' as u8,
    '[' as u8,
];

/// After a data range, `]}`.
pub const ENTRY_END: [u8; 2] = [']' as u8, '}' as u8];

/// The dtype text `BF16`: bfloat16, 2 bytes.
pub const BF16: [u8; 4] = ['B' as u8, 'F' as u8, '1' as u8, '6' as u8];

/// The dtype text `F8_E4M3`: the 8-bit float with 4 exponent bits and no infinity, 1 byte.
pub const F8_E4M3: [u8; 7] = [
    'F' as u8,
    '8' as u8,
    '_' as u8,
    'E' as u8,
    '4' as u8,
    'M' as u8,
    '3' as u8,
];

/// The dtype text `F32`: the 32-bit IEEE float, 4 bytes.
pub const F32: [u8; 3] = ['F' as u8, '3' as u8, '2' as u8];

/// The dtype text `F8_E8M0`: a power of two in 8 bits, the scale of a block of codes, 1 byte.
pub const F8_E8M0: [u8; 7] = [
    'F' as u8,
    '8' as u8,
    '_' as u8,
    'E' as u8,
    '8' as u8,
    'M' as u8,
    '0' as u8,
];

/// The dtype text `I8`: one byte. A file with FP4 codes stores two of them in each byte under this
/// text.
pub const I8: [u8; 2] = ['I' as u8, '8' as u8];

/// The dtype text `I64`: the 64-bit signed integer, 8 bytes.
pub const I64: [u8; 3] = ['I' as u8, '6' as u8, '4' as u8];

/// The dtype text `I32`: the 32-bit signed integer, 4 bytes.
pub const I32: [u8; 3] = ['I' as u8, '3' as u8, '2' as u8];

/// Bytes per element of a dtype text, or `None` for a dtype that this format does not read. Several
/// dtypes have the same width, so a width does not say how the bytes are read. A model's row gives
/// the text beside its codec, and the loader takes only a tensor with that text (`find_tensor`).
pub(super) open spec fn elem_bytes_of(dtype: Seq<u8>) -> Option<nat> {
    if dtype == BF16@ {
        Some(2)
    } else if dtype == F8_E4M3@ {
        Some(1)
    } else if dtype == F32@ {
        Some(4)
    } else if dtype == F8_E8M0@ {
        Some(1)
    } else if dtype == I8@ {
        Some(1)
    } else if dtype == I64@ {
        Some(8)
    } else if dtype == I32@ {
        Some(4)
    } else {
        None
    }
}

/// `xs` before the items of `r`, keeping `r`'s position.
pub(super) open spec fn prepend<T>(xs: Seq<T>, r: Option<(Seq<T>, nat)>) -> Option<(Seq<T>, nat)> {
    match r {
        Some((ys, j)) => Some((xs + ys, j)),
        None => None,
    }
}

/// Comma-separated decimals from `i`.
pub(super) open spec fn read_dims(s: Seq<u8>, i: nat, fuel: nat) -> Option<(Seq<nat>, nat)>
    decreases fuel,
{
    if fuel == 0 {
        None
    } else {
        match read_dec(s, i) {
            Some((d, j)) => if byte_at(s, j, ',') {
                prepend(seq![d], read_dims(s, j + 1, (fuel - 1) as nat))
            } else {
                Some((seq![d], j))
            },
            None => None,
        }
    }
}

/// A shape's dimensions from `i` (just after `[`): none when the data range follows at once.
pub(super) open spec fn read_shape(s: Seq<u8>, i: nat, fuel: nat) -> Option<(Seq<nat>, nat)> {
    if lit_at(s, i, TO_RANGE@) {
        Some((Seq::empty(), i))
    } else {
        read_dims(s, i, fuel)
    }
}

/// A tensor's name, dtype and shape at `i` (`"name":{"dtype":"..","shape":[..`), and the position
/// after the shape.
pub(super) open spec fn read_named(s: Seq<u8>, i: nat, fuel: nat) -> Option<
    (Seq<u8>, Seq<u8>, Seq<nat>, nat),
> {
    match read_str(s, i) {
        Some((name, a)) => if !lit_at(s, a, TO_DTYPE@) {
            None
        } else {
            match read_str(s, a + TO_DTYPE@.len()) {
                Some((dtype, b)) => if !lit_at(s, b, TO_SHAPE@) {
                    None
                } else {
                    match read_shape(s, b + TO_SHAPE@.len(), fuel) {
                        Some((shape, c)) => Some((name, dtype, shape, c)),
                        None => None,
                    }
                },
                None => None,
            }
        },
        None => None,
    }
}

/// A tensor's data range at `c` (`],"data_offsets":[lo,hi]}`): `lo`, `hi` and the position after
/// it.
pub(super) open spec fn read_range(s: Seq<u8>, c: nat) -> Option<(nat, nat, nat)> {
    if !lit_at(s, c, TO_RANGE@) {
        None
    } else {
        match read_dec(s, c + TO_RANGE@.len()) {
            Some((lo, d)) => if !byte_at(s, d, ',') {
                None
            } else {
                match read_dec(s, d + 1) {
                    Some((hi, e)) => if lit_at(s, e, ENTRY_END@) {
                        Some((lo, hi, e + ENTRY_END@.len()))
                    } else {
                        None
                    },
                    None => None,
                }
            },
            None => None,
        }
    }
}

/// The tensor's range has exactly the bytes that its shape and element width need.
pub(super) open spec fn sized(t: GhostTensorEntry) -> bool {
    t.lo <= t.hi && t.hi - t.lo == numel(t.shape) * t.elem_bytes
}

/// One tensor at `i`: `"name":{"dtype":"..","shape":[..],"data_offsets":[lo,hi]}`, of a known
/// dtype, with a range of the size that its shape needs, and not named `__metadata__`. Opaque:
/// readers of lists see it only through its exec mirror's result.
#[verifier::opaque]
pub(super) open spec fn read_entry(s: Seq<u8>, i: nat, fuel: nat) -> Option<
    (GhostTensorEntry, nat),
> {
    match read_named(s, i, fuel) {
        Some((name, dtype, shape, c)) => match (elem_bytes_of(dtype), read_range(s, c)) {
            (Some(elem_bytes), Some((lo, hi, e))) => {
                let t = GhostTensorEntry { name, dtype, elem_bytes, shape, lo, hi };
                if name != META_NAME@ && sized(t) {
                    Some((t, e))
                } else {
                    None
                }
            },
            _ => None,
        },
        None => None,
    }
}

/// Comma-separated tensors from `i`.
pub(super) open spec fn read_entries(s: Seq<u8>, i: nat, fuel: nat) -> Option<
    (Seq<GhostTensorEntry>, nat),
>
    decreases fuel,
{
    if fuel == 0 {
        None
    } else {
        match read_entry(s, i, fuel) {
            Some((t, j)) => if byte_at(s, j, ',') {
                prepend(seq![t], read_entries(s, j + 1, (fuel - 1) as nat))
            } else {
                Some((seq![t], j))
            },
            None => None,
        }
    }
}

/// Comma-separated metadata pairs `"key":"value"` from `i`: the position after them.
pub(super) open spec fn read_pairs(s: Seq<u8>, i: nat, fuel: nat) -> Option<nat>
    decreases fuel,
{
    if fuel == 0 {
        None
    } else {
        match read_str(s, i) {
            Some((_k, a)) => if !byte_at(s, a, ':') {
                None
            } else {
                match read_str(s, a + 1) {
                    Some((_v, b)) => if byte_at(s, b, ',') {
                        read_pairs(s, b + 1, (fuel - 1) as nat)
                    } else {
                        Some(b)
                    },
                    None => None,
                }
            },
            None => None,
        }
    }
}

/// The optional metadata object after the opening brace (position 9): the position after it, and
/// whether a list of tensors can follow. One must follow a comma after the object, one may follow
/// when there was no object, and none may follow an object without a comma.
pub(super) open spec fn after_meta(s: Seq<u8>) -> Option<(nat, bool)> {
    if lit_at(s, 9, META_OPEN@) {
        match read_pairs(s, 9 + META_OPEN@.len(), s.len()) {
            Some(j) => if !byte_at(s, j, '}') {
                None
            } else if byte_at(s, j + 1, ',') {
                Some((j + 2, true))
            } else {
                Some((j + 1, false))
            },
            None => None,
        }
    } else {
        Some((9nat, true))
    }
}

/// The tensors listed after the header's opening brace, and the position after the closing brace.
/// Opaque: the reader of the whole header sees it only through its exec mirror's result.
#[verifier::opaque]
pub(super) open spec fn read_body(s: Seq<u8>) -> Option<(Seq<GhostTensorEntry>, nat)> {
    match after_meta(s) {
        Some((k, more)) => if byte_at(s, k, '}') {
            if more && k > 9 {
                None
            } else {
                Some((Seq::empty(), k + 1))
            }
        } else if more {
            match read_entries(s, k, s.len()) {
                Some((ts, e)) => if byte_at(s, e, '}') {
                    Some((ts, e + 1))
                } else {
                    None
                },
                None => None,
            }
        } else {
            None
        },
        None => None,
    }
}

/// **The header length**: the first 8 bytes of `s`, little endian.
pub(super) open spec fn head_len(s: Seq<u8>) -> nat {
    le32(s, 0) + 0x1_0000_0000 * le32(s, 4)
}

/// Four bytes of `s` from `i`, little endian.
pub(super) open spec fn le32(s: Seq<u8>, i: int) -> nat {
    s[i] as nat + 0x100 * (s[i + 1] as nat) + 0x1_0000 * (s[i + 2] as nat) + 0x100_0000 * (s[i
        + 3] as nat)
}

/// Bytes `e..` of `s` are spaces.
pub(super) open spec fn spaces_from(s: Seq<u8>, e: nat) -> bool {
    forall|q: int| e <= q < s.len() ==> s[q] == ' ' as u8
}

/// **The tensors fill `data_len` bytes in the order listed**: the first starts at 0, each starts
/// where the one before ends, and the last ends at `data_len`.
pub(super) open spec fn in_data_order(ts: Seq<GhostTensorEntry>, data_len: nat) -> bool {
    &&& forall|i: int| 0 <= i < ts.len() ==> ts[i].lo == #[trigger] end_before(ts, i)
    &&& end_before(ts, ts.len() as int) == data_len
}

/// Where the tensor before position `i` ends: 0 for the first.
pub(super) open spec fn end_before(ts: Seq<GhostTensorEntry>, i: int) -> nat {
    if i <= 0 {
        0
    } else {
        ts[i - 1].hi
    }
}

/// The tensors as the header lists them, if `s` is a header.
pub(super) open spec fn listed(s: Seq<u8>) -> Option<Seq<GhostTensorEntry>> {
    if s.len() >= 9 && s.len() == 8 + head_len(s) && s[8] == '{' as u8 {
        match read_body(s) {
            Some((ts, e)) => if spaces_from(s, e) {
                Some(ts)
            } else {
                None
            },
            None => None,
        }
    } else {
        None
    }
}

/// **The tensors of a file** of `file_len` bytes whose header (length included) is `header`, in
/// name order. `None` when `header` is not a header, the tensors do not fill the data in the order
/// listed, or two share a name.
pub(super) open spec fn index_of(header: Seq<u8>, file_len: nat) -> Option<Seq<GhostTensorEntry>> {
    match listed(header) {
        Some(ts) => if header.len() <= file_len && in_data_order(
            ts,
            (file_len - header.len()) as nat,
        ) {
            by_name(ts)
        } else {
            None
        },
        None => None,
    }
}

} // verus!
