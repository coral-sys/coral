//! **Tensors in data order partition the data**: a list that starts at byte 0, continues without
//! gaps and ends at the data's end (`in_data_order`) gives every byte to one tensor, and listing it
//! by name keeps that.
use vstd::prelude::*;

use coral_runtime_plugin::plugin::checkpoint::TensorEntry;
#[cfg(verus_keep_ghost)]
use {
    super::grammar::{end_before, in_data_order, read_body, read_entries, read_entry, sized},
    super::order::{lemma_distinct, sorted_perm},
    coral_runtime_plugin::plugin::checkpoint::{
        entries_partition, entry_views, held, GhostTensorEntry,
    },
};
#[cfg(verus_keep_ghost)]
use coral_spec::model::value::numel;

verus! {

/// Every tensor's range has exactly the bytes that its shape and element width need, and that width
/// is not 0.
pub(super) open spec fn all_sized(ts: Seq<GhostTensorEntry>) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> sized(#[trigger] ts[i]) && ts[i].elem_bytes > 0
}

/// A tensor that the grammar reads is sized.
proof fn lemma_entry_sized(s: Seq<u8>, i: nat, fuel: nat)
    ensures
        read_entry(s, i, fuel) matches Some((t, _j)) ==> sized(t) && t.elem_bytes > 0,
{
    hide(sized);
    hide(super::grammar::read_named);
    hide(super::grammar::read_range);
    reveal(read_entry);
}

/// The grammar lists only sized tensors.
proof fn lemma_entries_sized(s: Seq<u8>, i: nat, fuel: nat)
    ensures
        read_entries(s, i, fuel) matches Some((ts, _j)) ==> all_sized(ts),
    decreases fuel,
{
    if fuel > 0 {
        lemma_entry_sized(s, i, fuel);
        if let Some((t, j)) = read_entry(s, i, fuel) {
            lemma_entries_sized(s, j + 1, (fuel - 1) as nat);
        }
    }
}

/// The grammar's body lists only sized tensors.
pub(super) proof fn lemma_body_sized(s: Seq<u8>)
    ensures
        read_body(s) matches Some((ts, _e)) ==> all_sized(ts),
{
    reveal(read_body);
    if let Some((k, _more)) = super::grammar::after_meta(s) {
        lemma_entries_sized(s, k, s.len());
    }
}

/// `in_data_order`, exec.
pub(super) fn check_data_order(ts: &[TensorEntry], data_len: u64) -> (r: bool)
    ensures
        r == in_data_order(entry_views(ts@), data_len as nat),
{
    let ghost v = entry_views(ts@);
    let mut at: u64 = 0;
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts.len(),
            v == entry_views(ts@),
            at as nat == end_before(v, i as int),
            forall|k: int| 0 <= k < i ==> v[k].lo == #[trigger] end_before(v, k),
        decreases ts.len() - i,
    {
        assert(v[i as int] == ts@[i as int]@);
        if ts[i].lo != at {
            return false;
        }
        at = ts[i].hi;
        i += 1;
    }
    at == data_len
}

/// Ends never decrease along the list.
proof fn lemma_ends_increase(ts: Seq<GhostTensorEntry>, data_len: nat, i: int, j: int)
    requires
        all_sized(ts),
        in_data_order(ts, data_len),
        0 <= i <= j <= ts.len(),
    ensures
        end_before(ts, i) <= end_before(ts, j),
    decreases j - i,
{
    if i < j {
        lemma_ends_increase(ts, data_len, i, j - 1);
        assert(sized(ts[j - 1]));
        assert(ts[j - 1].lo == end_before(ts, j - 1));
    }
}

/// The tensor that holds byte `b`, among the first `n`.
proof fn lemma_holder(ts: Seq<GhostTensorEntry>, data_len: nat, n: int, b: nat) -> (i: int)
    requires
        all_sized(ts),
        in_data_order(ts, data_len),
        0 <= n <= ts.len(),
        b < end_before(ts, n),
    ensures
        0 <= i < n,
        ts[i].lo <= b < ts[i].hi,
    decreases n,
{
    assert(ts[n - 1].lo == end_before(ts, n - 1));
    if b < ts[n - 1].lo {
        lemma_holder(ts, data_len, n - 1, b)
    } else {
        n - 1
    }
}

/// Where tensor `s[i]` of a listing by name stands in the data order.
proof fn lemma_place(
    ts: Seq<GhostTensorEntry>,
    s: Seq<GhostTensorEntry>,
    data_len: nat,
    i: int,
) -> (p: int)
    requires
        all_sized(ts),
        in_data_order(ts, data_len),
        sorted_perm(ts, s),
        0 <= i < s.len(),
    ensures
        0 <= p < ts.len(),
        ts[p] == s[i],
        s[i].lo == end_before(ts, p),
        s[i].hi == end_before(ts, p + 1),
        s[i].hi <= data_len,
        sized(s[i]),
        s[i].elem_bytes > 0,
{
    assert(ts.contains(s[i]));
    let p = ts.index_of(s[i]);
    assert(sized(ts[p]));
    lemma_ends_increase(ts, data_len, p + 1, ts.len() as int);
    p
}

/// Two tensors of a listing by name never overlap.
proof fn lemma_apart(
    ts: Seq<GhostTensorEntry>,
    s: Seq<GhostTensorEntry>,
    data_len: nat,
    i: int,
    j: int,
)
    requires
        all_sized(ts),
        in_data_order(ts, data_len),
        sorted_perm(ts, s),
        0 <= i < s.len(),
        0 <= j < s.len(),
        i != j,
        s[i].name != s[j].name,
    ensures
        s[i].hi <= s[j].lo || s[j].hi <= s[i].lo,
{
    hide(all_sized);
    hide(in_data_order);
    hide(sorted_perm);
    let p = lemma_place(ts, s, data_len, i);
    let q = lemma_place(ts, s, data_len, j);
    if p < q {
        lemma_ends_increase(ts, data_len, p + 1, q);
    } else {
        lemma_ends_increase(ts, data_len, q + 1, p);
    }
}

/// Every byte of the data belongs to a tensor of a listing by name.
proof fn lemma_held(ts: Seq<GhostTensorEntry>, s: Seq<GhostTensorEntry>, data_len: nat, b: nat)
    requires
        all_sized(ts),
        in_data_order(ts, data_len),
        sorted_perm(ts, s),
        b < data_len,
    ensures
        held(s, b),
{
    let p = lemma_holder(ts, data_len, ts.len() as int, b);
    assert(s.contains(ts[p]));
    let i = s.index_of(ts[p]);
    assert(s[i].lo <= b < s[i].hi);
    reveal(held);
}

/// The names of a listing by name are distinct.
proof fn lemma_names(ts: Seq<GhostTensorEntry>, s: Seq<GhostTensorEntry>)
    requires
        sorted_perm(ts, s),
    ensures
        forall|i: int, j: int|
            0 <= i < j < s.len() ==> (#[trigger] s[i]).name != (#[trigger] s[j]).name,
{
    lemma_distinct(s);
}

/// **Listed by name, the tensors partition the data.**
pub(super) proof fn lemma_partition(
    ts: Seq<GhostTensorEntry>,
    s: Seq<GhostTensorEntry>,
    data_len: nat,
)
    requires
        all_sized(ts),
        in_data_order(ts, data_len),
        sorted_perm(ts, s),
    ensures
        entries_partition(s, data_len),
{
    hide(all_sized);
    hide(in_data_order);
    hide(sorted_perm);
    reveal(entries_partition);
    lemma_names(ts, s);
    assert forall|i: int| 0 <= i < s.len() implies {
        &&& (#[trigger] s[i]).lo <= s[i].hi <= data_len
        &&& s[i].hi - s[i].lo == numel(s[i].shape) * s[i].elem_bytes
        &&& s[i].elem_bytes > 0
    } by {
        let _p = lemma_place(ts, s, data_len, i);
    }
    assert forall|i: int, j: int| 0 <= i < j < s.len() implies {
        &&& (#[trigger] s[i]).name != (#[trigger] s[j]).name
        &&& s[i].hi <= s[j].lo || s[j].hi <= s[i].lo
    } by {
        lemma_apart(ts, s, data_len, i, j);
    }
    assert forall|b: nat| b < data_len implies #[trigger] held(s, b) by {
        lemma_held(ts, s, data_len, b);
    }
}

} // verus!
