//! **The numbering of the host cache slots** ([`HostCacheSlotOrder`]): on each GPU kind by kind,
//! within a kind place by place, within a place piece by piece. Verified startup lists the slots in
//! this order, and a copy finds its own by it (`HostCacheSlotOrder::index`).
//!
//! A piece is the home of the store's buffer and the bytes of one unit there
//! (`host_cache::build_host_cache_kinds`). A kind has different pieces on each GPU, and may have
//! none on some.
use super::host_cache::HostCacheKind;
use crate::session::homes::AllocationRange;
use coral_collections::ragged::Ragged;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// `p`, repeated `n` times.
pub(in crate::session::path) open spec fn repeated(p: Seq<(usize, u64)>, n: nat) -> Seq<
    (usize, u64),
>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        repeated(p, (n - 1) as nat) + p
    }
}

/// The places of each kind, and its pieces on each GPU.
pub struct HostCacheSlotOrder {
    /// How many places each kind has.
    pub(super) places: Vec<u32>,
    /// The pieces of each kind, by GPU: the home of the store's buffer, and the bytes of a unit.
    pub(super) pieces: Vec<Ragged<(usize, u64)>>,
    /// How many copies may be in flight at once in each direction. 0: the host cache has no place.
    pub(super) most: u32,
}

impl HostCacheSlotOrder {
    /// The number of kinds.
    pub closed spec fn kinds(&self) -> nat {
        self.places@.len()
    }

    /// The number of places of kind `k`.
    pub closed spec fn spec_place_count(&self, k: int) -> nat {
        self.places@[k] as nat
    }

    /// The pieces of kind `k` on GPU `d`.
    pub closed spec fn spec_pieces(&self, k: int, d: int) -> Seq<(usize, u64)> {
        self.pieces@[k]@[d]
    }

    /// The pieces of the first `k` kinds on GPU `d`, in the order of their slots.
    pub(in crate::session::path) open spec fn pieces_before_kind(&self, d: int, k: nat) -> Seq<
        (usize, u64),
    >
        decreases k,
    {
        if k == 0 {
            Seq::empty()
        } else {
            self.pieces_before_kind(d, (k - 1) as nat) + repeated(
                self.spec_pieces(k - 1, d),
                self.spec_place_count(k - 1),
            )
        }
    }

    /// **The number of the slot** for piece `piece` of place `place` of kind `kind` on GPU `d`.
    pub closed spec fn index(&self, kind: int, place: int, piece: int, d: int) -> int {
        self.pieces_before_kind(d, kind as nat).len() + place * self.spec_pieces(kind, d).len()
            + piece
    }

    /// Piece `piece` of place `place` of kind `kind` exists on GPU `d`.
    pub closed spec fn there(&self, kind: int, place: int, piece: int, d: int) -> bool {
        0 <= kind < self.kinds() && 0 <= place < self.spec_place_count(kind) && 0 <= piece
            < self.spec_pieces(kind, d).len()
    }

    /// Computes `index`. `None`: there is no such piece.
    pub fn find_slot_index(&self, kind: usize, place: u32, piece: usize, d: usize) -> (r: Option<
        usize,
    >)
        ensures
            r matches Some(i) ==> self.there(kind as int, place as int, piece as int, d as int) && i
                == self.index(kind as int, place as int, piece as int, d as int),
    {
        if kind >= self.places.len() || kind >= self.pieces.len() || place >= self.places[kind] {
            return None;
        }
        let mut start: usize = 0;
        let mut k: usize = 0;
        while k < kind
            invariant
                k <= kind < self.places@.len() && kind < self.pieces@.len(),
                start == self.pieces_before_kind(d as int, k as nat).len(),
            decreases kind - k,
        {
            if d >= self.pieces[k].rows() {
                return None;
            }
            proof {
                lemma_repeated_len(
                    self.spec_pieces(k as int, d as int),
                    self.spec_place_count(k as int),
                );
            }
            start =
            start.checked_add((self.places[k] as usize).checked_mul(self.pieces[k].row(d).len())?)?;
            k += 1;
        }
        if d >= self.pieces[kind].rows() {
            return None;
        }
        let n = self.pieces[kind].row(d).len();
        if piece >= n {
            return None;
        }
        start.checked_add((place as usize).checked_mul(n)?.checked_add(piece)?)
    }

    /// The number of kinds.
    pub(super) fn count_kinds(&self) -> (n: usize)
        ensures
            n == self.kinds(),
    {
        self.places.len()
    }

    /// The number of places of kind `k`.
    pub(super) fn place_count(&self, k: usize) -> (n: u32)
        requires
            k < self.kinds(),
        ensures
            n == self.spec_place_count(k as int),
    {
        self.places[k]
    }

    /// The pieces of kind `k` on GPU `d`.
    pub(super) fn pieces_on_gpu(&self, k: usize, d: usize) -> (r: &[(usize, u64)])
        requires
            k < self.kinds() && self.has_gpu(d as int),
        ensures
            r@ == self.spec_pieces(k as int, d as int),
    {
        proof {
            reveal(HostCacheSlotOrder::has_gpu);
        }
        self.pieces[k].row(d)
    }

    /// Every kind has a list of pieces for GPU `d`.
    #[verifier::opaque]
    pub closed spec fn has_gpu(&self, d: int) -> bool {
        self.pieces@.len() == self.places@.len() && forall|k: int|
            0 <= k < self.pieces@.len() ==> 0 <= d < (#[trigger] self.pieces@[k])@.len()
    }
}

/// The length of a repeated list.
proof fn lemma_repeated_len(p: Seq<(usize, u64)>, n: nat)
    ensures
        repeated(p, n).len() == n * p.len(),
    decreases n,
{
    if n > 0 {
        lemma_repeated_len(p, (n - 1) as nat);
        vstd::arithmetic::mul::lemma_mul_is_distributive_add_other_way(p.len() as int, n - 1, 1);
    } else {
        vstd::arithmetic::mul::lemma_mul_basics(p.len() as int);
    }
}

/// The pieces in `k` whose home is on GPU `gpu`.
fn select_gpu_pieces(k: &[(usize, u64)], list: &[AllocationRange], gpu: u64) -> (r: Vec<
    (usize, u64),
>) {
    let mut r: Vec<(usize, u64)> = Vec::new();
    let mut i: usize = 0;
    while i < k.len()
        decreases k@.len() - i,
    {
        let x = k[i];
        if x.0 < list.len() && list[x.0].device == gpu {
            r.push(x);
        }
        i += 1;
    }
    r
}

/// **The slot order for the kinds `ks`** on the GPUs `gpus`, whose homes are in `list`.
pub(super) fn order_of(ks: &[HostCacheKind], list: &[AllocationRange], gpus: &[(u64, u64)]) -> (r:
    HostCacheSlotOrder)
    ensures
        forall|d: int| 0 <= d < gpus@.len() ==> #[trigger] r.has_gpu(d),
{
    let most = if ks.is_empty() {
        0
    } else {
        ks[0].most()
    };
    let mut r = HostCacheSlotOrder {
        places: Vec::with_capacity(ks.len()),
        pieces: Vec::with_capacity(ks.len()),
        most,
    };
    while r.places.len() < ks.len()
        invariant
            r.places@.len() <= ks@.len() && r.pieces@.len() == r.places@.len(),
            forall|k: int|
                0 <= k < r.pieces@.len() ==> (#[trigger] r.pieces@[k])@.len() == gpus@.len(),
        decreases ks@.len() - r.places@.len(),
    {
        let k = &ks[r.places.len()];
        let mut of: Ragged<(usize, u64)> = Ragged::with_capacity(gpus.len(), 0);
        while of.rows() < gpus.len()
            invariant
                of@.len() <= gpus@.len(),
            decreases gpus@.len() - of@.len(),
        {
            let x = select_gpu_pieces(k.pieces(), list, gpus[of.rows()].0);
            of.append_row(x);
        }
        r.places.push(k.places());
        r.pieces.push(of);
    }
    proof {
        assert forall|d: int| 0 <= d < gpus@.len() implies #[trigger] r.has_gpu(d) by {
            reveal(HostCacheSlotOrder::has_gpu);
        }
    }
    r
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    /// **Each piece of each place has its own number on its GPU, and the numbers run from 0 without
    /// a gap.** A piece that does not exist has none.
    #[test]
    fn each_piece_of_each_place_has_its_number() {
        let pieces = |n: usize| (0..n).map(|home| (home, 8)).collect::<Vec<_>>();
        let o = HostCacheSlotOrder {
            places: vec![3, 2],
            pieces: vec![
                Ragged::from_rows(&[&pieces(2), &pieces(1)]),
                Ragged::from_rows(&[&pieces(0), &pieces(4)]),
            ],
            most: 1,
        };
        let all = |d: usize| -> Vec<usize> {
            let of =
                |k: usize| (0..9).flat_map(move |place| (0..9).map(move |piece| (k, place, piece)));
            (0..3)
                .flat_map(of)
                .filter_map(|(k, place, piece)| o.find_slot_index(k, place, piece, d))
                .collect()
        };
        assert_eq!((all(0), all(1)), ((0..6).collect(), (0..11).collect()));
        assert_eq!(
            (
                o.find_slot_index(0, 2, 1, 0),
                o.find_slot_index(1, 0, 0, 1),
                all(2)
            ),
            (Some(5), Some(3), vec![])
        );
    }
}
