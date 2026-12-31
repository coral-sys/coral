//! The exec readers of the header's tensors. Each returns exactly what its mirror in `grammar`
//! reads.
use super::grammar::{
    BF16, ENTRY_END, F32, F8_E4M3, F8_E8M0, I32, I64, I8, META_NAME, META_OPEN, TO_DTYPE, TO_RANGE,
    TO_SHAPE,
};
use crate::json::{is_byte_at, is_literal_at, parse_decimal, parse_string};
use coral_collections::same::same;
use super::numel::checked_numel;
use coral_runtime_plugin::plugin::checkpoint::TensorEntry;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    super::grammar::{
        after_meta, elem_bytes_of, prepend, read_body, read_dims, read_entries, read_entry,
        read_named, read_pairs, read_range, read_shape, sized,
    },
    crate::json::{byte_at, lit_at, read_dec, read_str},
    coral_runtime_plugin::plugin::checkpoint::{entry_views, nats, GhostTensorEntry},
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;

verus! {

/// Putting one more item and then the items read so far before `r` is putting the longer list
/// before `r`.
proof fn lemma_prepend<T>(xs: Seq<T>, x: T, r: Option<(Seq<T>, nat)>)
    ensures
        prepend(xs, prepend(seq![x], r)) == prepend(xs.push(x), r),
{
    if let Some((ys, j)) = r {
        assert(xs + (seq![x] + ys) =~= xs.push(x) + ys);
    }
}

/// One more item of `read_dims`: the items read so far followed by the rest from `pos` are the
/// items with this one followed by the rest after it.
proof fn lemma_dims_next(s: Seq<u8>, pos: nat, f: nat, acc: Seq<u64>, x: u64, j: nat)
    requires
        f > 0,
        read_dec(s, pos) == Some((x as nat, j)),
    ensures
        prepend(nats(acc), read_dims(s, pos, f)) == if byte_at(s, j, ',') {
            prepend(nats(acc.push(x)), read_dims(s, j + 1, (f - 1) as nat))
        } else {
            Some((nats(acc.push(x)), j))
        },
{
    assert(nats(acc.push(x)) =~= nats(acc).push(x as nat));
    lemma_prepend(nats(acc), x as nat, read_dims(s, j + 1, (f - 1) as nat));
    assert(nats(acc) + seq![x as nat] =~= nats(acc.push(x)));
}

/// One more item of `read_entries`: the items read so far followed by the rest from `pos` are the
/// items with this one followed by the rest after it.
proof fn lemma_entries_next(
    s: Seq<u8>,
    pos: nat,
    f: nat,
    acc: Seq<TensorEntry>,
    x: TensorEntry,
    j: nat,
)
    requires
        f > 0,
        read_entry(s, pos, f) == Some((x@, j)),
    ensures
        prepend(entry_views(acc), read_entries(s, pos, f)) == if byte_at(s, j, ',') {
            prepend(entry_views(acc.push(x)), read_entries(s, j + 1, (f - 1) as nat))
        } else {
            Some((entry_views(acc.push(x)), j))
        },
{
    assert(entry_views(acc.push(x)) =~= entry_views(acc).push(x@));
    lemma_prepend(entry_views(acc), x@, read_entries(s, j + 1, (f - 1) as nat));
    assert(entry_views(acc) + seq![x@] =~= entry_views(acc.push(x)));
}

/// One step of `read_pairs`.
proof fn lemma_pairs_step(s: Seq<u8>, pos: nat, f: nat)
    requires
        f > 0,
    ensures
        read_pairs(s, pos, f) == match read_str(s, pos) {
            Some((_k, a)) => if !byte_at(s, a, ':') {
                None
            } else {
                match read_str(s, a + 1) {
                    Some((_v, b)) => if byte_at(s, b, ',') {
                        read_pairs(s, b + 1, (f - 1) as nat)
                    } else {
                        Some(b)
                    },
                    None => None,
                }
            },
            None => None,
        },
{
}

/// `read_dims`, exec.
fn parse_dims(s: &[u8], i: usize, fuel: usize) -> (r: Option<(Vec<u64>, usize)>)
    ensures
        match r {
            Some((v, j)) => read_dims(s@, i as nat, fuel as nat) == Some((nats(v@), j as nat)) && j
                <= s.len(),
            None => read_dims(s@, i as nat, fuel as nat) is None,
        },
{
    hide(read_dims);
    let mut acc: Vec<u64> = Vec::new();
    let mut pos = i;
    let mut f = fuel;
    assert(nats(acc@) =~= Seq::<nat>::empty());
    proof {
        lemma_prepend_none(read_dims(s@, i as nat, fuel as nat));
    }
    while f > 0
        invariant
            read_dims(s@, i as nat, fuel as nat) == prepend(
                nats(acc@),
                read_dims(s@, pos as nat, f as nat),
            ),
        decreases f,
    {
        let (x, j) = match parse_decimal(s, pos) {
            Some(p) => p,
            None => {
                proof {
                    reveal_with_fuel(read_dims, 1);
                }
                return None;
            },
        };
        proof {
            lemma_dims_next(s@, pos as nat, f as nat, acc@, x, j as nat);
        }
        acc.push(x);
        if !is_byte_at(s, j, ',') {
            return Some((acc, j));
        }
        pos = j + 1;
        f -= 1;
    }
    proof {
        reveal_with_fuel(read_dims, 1);
    }
    None
}

/// Putting nothing before `r` leaves it as it is.
proof fn lemma_prepend_none<T>(r: Option<(Seq<T>, nat)>)
    ensures
        prepend(Seq::empty(), r) == r,
{
    if let Some((ys, j)) = r {
        assert(Seq::<T>::empty() + ys =~= ys);
    }
}

/// `read_shape`, exec.
fn parse_shape(s: &[u8], i: usize, fuel: usize) -> (r: Option<(Vec<u64>, usize)>)
    ensures
        match r {
            Some((v, c)) => read_shape(s@, i as nat, fuel as nat) == Some((nats(v@), c as nat)) && c
                <= s.len(),
            None => read_shape(s@, i as nat, fuel as nat) is None,
        },
{
    let l = TO_RANGE;
    if is_literal_at(s, i, &l) {
        assert(nats(Seq::<u64>::empty()) =~= Seq::<nat>::empty());
        Some((Vec::new(), i))
    } else {
        parse_dims(s, i, fuel)
    }
}

/// `read_named`, exec.
#[allow(clippy::type_complexity, reason = "the tuple is the named return value its ensures clause destructures")]
fn parse_name_dtype_shape(s: &[u8], i: usize, fuel: usize) -> (r: Option<
    (Vec<u8>, Vec<u8>, Vec<u64>, usize),
>)
    ensures
        match r {
            Some((name, dtype, shape, c)) => read_named(s@, i as nat, fuel as nat) == Some(
                (name@, dtype@, nats(shape@), c as nat),
            ) && c <= s.len(),
            None => read_named(s@, i as nat, fuel as nat) is None,
        },
{
    hide(read_shape);
    let (name, a) = parse_string(s, i)?;
    let ld = TO_DTYPE;
    if !is_literal_at(s, a, &ld) {
        return None;
    }
    let (dtype, b) = parse_string(s, a + ld.len())?;
    let ls = TO_SHAPE;
    if !is_literal_at(s, b, &ls) {
        return None;
    }
    let (shape, c) = parse_shape(s, b + ls.len(), fuel)?;
    Some((name, dtype, shape, c))
}

/// `read_range`, exec.
fn parse_data_range(s: &[u8], c: usize) -> (r: Option<(u64, u64, usize)>)
    ensures
        match r {
            Some((lo, hi, e)) => read_range(s@, c as nat) == Some((lo as nat, hi as nat, e as nat))
                && e <= s.len(),
            None => read_range(s@, c as nat) is None,
        },
{
    let l = TO_RANGE;
    if !is_literal_at(s, c, &l) {
        return None;
    }
    let (lo, d) = parse_decimal(s, c + l.len())?;
    if !is_byte_at(s, d, ',') {
        return None;
    }
    let (hi, e) = parse_decimal(s, d + 1)?;
    let le = ENTRY_END;
    if !is_literal_at(s, e, &le) {
        return None;
    }
    Some((lo, hi, e + le.len()))
}

/// `elem_bytes_of`, exec.
fn parse_element_bytes(dtype: &[u8]) -> (r: Option<u64>)
    ensures
        match r {
            Some(w) => elem_bytes_of(dtype@) == Some(w as nat) && w > 0,
            None => elem_bytes_of(dtype@) is None,
        },
{
    let (bf16, f8, f32) = (BF16, F8_E4M3, F32);
    let (power, i8, i64, i32) = (F8_E8M0, I8, I64, I32);
    if same(dtype, &bf16) {
        Some(2)
    } else if same(dtype, &f8) {
        Some(1)
    } else if same(dtype, &f32) {
        Some(4)
    } else if same(dtype, &power) || same(dtype, &i8) {
        Some(1)
    } else if same(dtype, &i64) {
        Some(8)
    } else if same(dtype, &i32) {
        Some(4)
    } else {
        None
    }
}

/// `sized`, exec.
fn check_range_fits_shape(t: &TensorEntry) -> (r: bool)
    requires
        t.elem_bytes > 0,
    ensures
        r == sized(t@),
{
    if t.lo > t.hi {
        return false;
    }
    let ghost n = numel(nats(t.shape@));
    let ghost w = t.elem_bytes as nat;
    match checked_numel(t.shape.as_slice()) {
        Some(m) => match m.checked_mul(t.elem_bytes) {
            Some(b) => t.hi - t.lo == b,
            None => false,
        },
        None => {
            proof {
                vstd::arithmetic::mul::lemma_mul_inequality(1, w as int, n as int);
            }
            false
        },
    }
}

/// `read_entry`, exec.
fn parse_entry(s: &[u8], i: usize, fuel: usize) -> (r: Option<(TensorEntry, usize)>)
    ensures
        match r {
            Some((t, j)) => read_entry(s@, i as nat, fuel as nat) == Some((t@, j as nat)) && j
                <= s.len(),
            None => read_entry(s@, i as nat, fuel as nat) is None,
        },
{
    hide(read_named);
    hide(read_range);
    hide(elem_bytes_of);
    hide(sized);
    reveal(read_entry);
    let (name, dtype, shape, c) = parse_name_dtype_shape(s, i, fuel)?;
    let elem_bytes = parse_element_bytes(dtype.as_slice())?;
    let (lo, hi, e) = parse_data_range(s, c)?;
    let meta = META_NAME;
    let is_meta = same(name.as_slice(), &meta);
    let t = TensorEntry { name, dtype, elem_bytes, shape, lo, hi };
    if is_meta || !check_range_fits_shape(&t) {
        return None;
    }
    Some((t, e))
}

/// `read_entries`, exec.
fn parse_entries(s: &[u8], i: usize, fuel: usize) -> (r: Option<(Vec<TensorEntry>, usize)>)
    ensures
        match r {
            Some((v, j)) => read_entries(s@, i as nat, fuel as nat) == Some(
                (entry_views(v@), j as nat),
            ) && j <= s.len(),
            None => read_entries(s@, i as nat, fuel as nat) is None,
        },
{
    hide(read_entries);
    let mut acc: Vec<TensorEntry> = Vec::new();
    let mut pos = i;
    let mut f = fuel;
    assert(entry_views(acc@) =~= Seq::<GhostTensorEntry>::empty());
    proof {
        lemma_prepend_none(read_entries(s@, i as nat, fuel as nat));
    }
    while f > 0
        invariant
            read_entries(s@, i as nat, fuel as nat) == prepend(
                entry_views(acc@),
                read_entries(s@, pos as nat, f as nat),
            ),
        decreases f,
    {
        let (x, j) = match parse_entry(s, pos, f) {
            Some(p) => p,
            None => {
                proof {
                    reveal_with_fuel(read_entries, 1);
                }
                return None;
            },
        };
        proof {
            lemma_entries_next(s@, pos as nat, f as nat, acc@, x, j as nat);
        }
        acc.push(x);
        if !is_byte_at(s, j, ',') {
            return Some((acc, j));
        }
        pos = j + 1;
        f -= 1;
    }
    proof {
        reveal_with_fuel(read_entries, 1);
    }
    None
}

/// `read_pairs`, exec.
fn skip_metadata_pairs(s: &[u8], i: usize, fuel: usize) -> (r: Option<usize>)
    ensures
        match r {
            Some(j) => read_pairs(s@, i as nat, fuel as nat) == Some(j as nat) && j <= s.len(),
            None => read_pairs(s@, i as nat, fuel as nat) is None,
        },
{
    hide(read_pairs);
    let mut pos = i;
    let mut f = fuel;
    while f > 0
        invariant
            read_pairs(s@, i as nat, fuel as nat) == read_pairs(s@, pos as nat, f as nat),
        decreases f,
    {
        proof {
            lemma_pairs_step(s@, pos as nat, f as nat);
        }
        let a = match parse_string(s, pos) {
            Some((_k, a)) => a,
            None => return None,
        };
        if !is_byte_at(s, a, ':') {
            return None;
        }
        let b = match parse_string(s, a + 1) {
            Some((_v, b)) => b,
            None => return None,
        };
        if is_byte_at(s, b, ',') {
            pos = b + 1;
            f -= 1;
        } else {
            return Some(b);
        }
    }
    proof {
        reveal_with_fuel(read_pairs, 1);
    }
    None
}

/// `after_meta`, exec.
fn skip_metadata(s: &[u8]) -> (r: Option<(usize, bool)>)
    ensures
        match r {
            Some((k, more)) => after_meta(s@) == Some((k as nat, more)) && (k == 9 || k <= s.len()),
            None => after_meta(s@) is None,
        },
{
    hide(read_pairs);
    let mo = META_OPEN;
    if is_literal_at(s, 9, &mo) {
        let j = skip_metadata_pairs(s, 9 + mo.len(), s.len())?;
        if !is_byte_at(s, j, '}') {
            None
        } else if is_byte_at(s, j + 1, ',') {
            Some((j + 2, true))
        } else {
            Some((j + 1, false))
        }
    } else {
        Some((9, true))
    }
}

/// `read_body`, exec.
pub(super) fn parse_header_body(s: &[u8]) -> (r: Option<(Vec<TensorEntry>, usize)>)
    ensures
        match r {
            Some((ts, e)) => read_body(s@) == Some((entry_views(ts@), e as nat)) && e <= s.len(),
            None => read_body(s@) is None,
        },
{
    hide(after_meta);
    hide(read_entries);
    reveal(read_body);
    let (k, more) = skip_metadata(s)?;
    if is_byte_at(s, k, '}') {
        if more && k > 9 {
            return None;
        }
        assert(entry_views(Seq::<TensorEntry>::empty()) =~= Seq::<GhostTensorEntry>::empty());
        Some((Vec::new(), k + 1))
    } else if more {
        let (ts, e) = parse_entries(s, k, s.len())?;
        if !is_byte_at(s, e, '}') {
            return None;
        }
        Some((ts, e + 1))
    } else {
        None
    }
}

} // verus!
