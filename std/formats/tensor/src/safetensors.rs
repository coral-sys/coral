//! **Safetensors**, read from header bytes with proved code: [`Safetensors`] opens exactly the
//! files of the grammar `grammar::index_of`, and what it lists partitions the file's data.
//!
//! - `grammar`: the header as a function of its bytes: the definition, all of it but the byte order
//!   of names, which is [`name_order`](coral_runtime_plugin::plugin::checkpoint::name_order)'s.
//! - `entries`: its exec readers. Each returns exactly what its mirror in `grammar` reads, so a
//!   refusal is the grammar's refusal.
//! - `order`, `sort`: the listing by name.
//! - `layout`: tensors listed in data order without gaps partition the data.
use coral_runtime_plugin::plugin::checkpoint::{CheckpointFormat, FormatError, TensorEntry};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use {
    coral_runtime_plugin::plugin::checkpoint::{entries_partition, entry_views, GhostTensorEntry},
    grammar::{head_len, index_of, le32, listed, read_body, spaces_from},
    layout::{lemma_body_sized, lemma_partition},
};

mod entries;
mod grammar;
mod layout;
mod numel;
mod order;
mod sort;
#[cfg(test)]
mod tests;

verus! {

/// The safetensors format, with the dtypes that `grammar::elem_bytes_of` lists.
pub struct Safetensors;

impl CheckpointFormat for Safetensors {
    closed spec fn index_of(header: Seq<u8>, file_len: nat) -> Option<Seq<GhostTensorEntry>> {
        index_of(header, file_len)
    }

    fn prefix_len() -> usize {
        8
    }

    fn header_len(prefix: &[u8]) -> Option<u64> {
        if prefix.len() < 8 {
            None
        } else {
            parse_header_len(prefix).checked_add(8)
        }
    }

    fn open(header: &[u8], file_len: u64) -> (r: Result<Vec<TensorEntry>, FormatError>) {
        let ts = match parse_header(header) {
            Some(ts) => ts,
            None => return Err(FormatError::Header),
        };
        if header.len() as u64 > file_len {
            return Err(FormatError::Layout);
        }
        let data_len = file_len - header.len() as u64;
        if !layout::check_data_order(ts.as_slice(), data_len) {
            return Err(FormatError::Layout);
        }
        let ghost v = entry_views(ts@);
        match sort::sort_by_name(ts) {
            Some(s) => {
                proof {
                    lemma_partition(v, entry_views(s@), data_len as nat);
                }
                Ok(s)
            },
            None => Err(FormatError::DuplicateName),
        }
    }
}

/// [`listed`], exec; and every tensor is sized.
fn parse_header(s: &[u8]) -> (r: Option<Vec<TensorEntry>>)
    ensures
        match r {
            Some(ts) => listed(s@) == Some(entry_views(ts@)) && layout::all_sized(entry_views(ts@)),
            None => listed(s@) is None,
        },
{
    hide(head_len);
    if s.len() < 9 || s.len() as u64 - 8 != parse_header_len(s) || s[8] != '{' as u8 {
        return None;
    }
    let (ts, e) = entries::parse_header_body(s)?;
    if !check_trailing_spaces(s, e) {
        return None;
    }
    proof {
        lemma_body_sized(s@);
    }
    Some(ts)
}

/// [`head_len`], exec.
fn parse_header_len(s: &[u8]) -> (r: u64)
    requires
        s.len() >= 8,
    ensures
        r as nat == head_len(s@),
{
    let lo = s[0] as u64 + 0x100 * (s[1] as u64) + 0x1_0000 * (s[2] as u64) + 0x100_0000 * (
    s[3] as u64);
    let hi = s[4] as u64 + 0x100 * (s[5] as u64) + 0x1_0000 * (s[6] as u64) + 0x100_0000 * (
    s[7] as u64);
    assert(lo as nat == le32(s@, 0) && hi as nat == le32(s@, 4));
    lo + 0x1_0000_0000 * hi
}

/// [`spaces_from`], exec.
fn check_trailing_spaces(s: &[u8], e: usize) -> (r: bool)
    requires
        e <= s.len(),
    ensures
        r == spaces_from(s@, e as nat),
{
    let mut q = e;
    while q < s.len()
        invariant
            e <= q <= s.len(),
            forall|m: int| e <= m < q ==> s@[m] == ' ' as u8,
        decreases s.len() - q,
    {
        if s[q] != ' ' as u8 {
            return false;
        }
        q += 1;
    }
    true
}

} // verus!
