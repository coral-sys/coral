//! **The places in the host's memory for kept pages and states, allocated when the session opens**
//! ([`HostCacheRequest`]): after the steps' own slots, from the same arena, since a handle gives no
//! memory later. Which buffers hold a piece of a page or of a state, and how long a piece is, is
//! read from the plans ([`build_host_cache_kinds`]). There is one kind of place for each store of
//! pages, in the stores' order, then one for the kept states, if the model keeps any. What a
//! network that proposes tokens keeps in a page stays on the GPU: no fact speaks of it, and no pass
//! reads it once the page came back.
//!
//! There are none unless the startup asks for them: then nothing is asked of the arena, and the
//! path has an empty list.
//!
//! `host_cache_slots_made` makes the slots, in the order of `host_cache_slot_order`.
use super::host_cache_slot_order::HostCacheSlotOrder;
use crate::session::path::host_cache_slot_table::SLOT_NOT_FREE;
use super::refusal::PathRefused;
use coral_collections::ragged::Ragged;
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::kept_state_check::state_fact_x;
use coral_plan_dataflow::kept_states::{about_state_x, words_of_plan_x};
use coral_plan_dataflow::kept_cache_writes::PagedCacheLayoutData;
use crate::session::path::PathParts;
use coral_runtime_table_checks::session_library::SessionLibrary;
use coral_runtime_plugin::plugin::backend::{Backend, HostKernel};
use coral_runtime_plugin::plugin::checkpoint::CheckpointFormat;
use coral_runtime_plugin::plugin::StepRule;
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// **How many places in the host cache the startup asks for**: a number of pages for each store of
/// pages, and a number of states.
#[derive(Debug)]
pub struct HostCacheRequest {
    /// The number of pages for each store, in the order of the session's stores. A store without an
    /// entry gets none, which startup refuses (`check_kind_places`).
    pub pages: Vec<u32>,
    /// Which of these stores are read through a window, in the same order. A store without an entry
    /// keeps whole token sequences.
    pub windows: Vec<bool>,
    /// The number of states.
    pub recurrent_states: u32,
    /// The most pages that may be in flight at once in each direction.
    pub max_pages_each_way: u32,
}

/// One kind of place in the host cache: the homes that hold a piece of a unit, each with the
/// piece's length in bytes, and how many places there are.
pub struct HostCacheKind {
    pieces: Vec<(usize, u64)>,
    places: u32,
    /// How many copies may be in flight at once in each direction.
    most: u32,
}

/// The piece that cache `c` has in a unit, in plan `q`: the home of its buffer, and its length in
/// bytes.
fn piece_of(d: &DeploymentData, of: &Ragged<usize>, q: usize, c: &PagedCacheLayoutData) -> (r:
    Result<(usize, u64), PathRefused>)
    requires
        q < d.plans@.len() && of@.len() == d.plans@.len(),
{
    let f = &d.plans[q].frame;
    let b = c.layout.pool.0;
    if b >= f.buffers.len() as u64 {
        return Err(PathRefused::CacheUnit { plan: q, buffer: b });
    }
    let x = &f.buffers[b as usize];
    let row = of.row(q);
    if x.first != 0 || x.alloc >= row.len() as u64 || c.layout.page_bytes <= 0 {
        return Err(PathRefused::CacheUnit { plan: q, buffer: b });
    }
    Ok((row[x.alloc as usize], c.layout.page_bytes as u64))
}

/// Adds the piece to the kind, once: a layer's keys and values may lie in one page of one buffer.
/// `false`: the kind has a piece of the same home with another length.
fn add(k: &mut HostCacheKind, piece: (usize, u64)) -> (r: bool)
    ensures
        final(k).places == old(k).places && final(k).most == old(k).most,
{
    let mut i: usize = 0;
    while i < k.pieces.len()
        invariant
            *k == *old(k),
        decreases k.pieces@.len() - i,
    {
        let x = k.pieces[i];
        if x.0 == piece.0 {
            return x.1 == piece.1;
        }
        i += 1;
    }
    k.pieces.push(piece);
    true
}

/// **How many copies the path has room for**, if `copies` pages may be in flight at once in each
/// direction and there are `stores` stores of pages. There are up to `copies` restores, each a
/// record. An offload takes pages of every store, so there are up to `copies` pages of each store,
/// each in at most one record, and one state. A caller that keeps to the limit for each direction
/// never finds the path full.
pub(super) fn copies_room(copies: u32, stores: usize) -> (r: usize)
    ensures
        r == usize::MAX || r >= copies * stores + copies + 1,
{
    match (copies as usize).checked_mul(stores) {
        Some(out) => out.saturating_add(copies as usize).saturating_add(1),
        None => usize::MAX,
    }
}

/// The number of places that the startup asks for store `k`. 0 if it has no entry for it.
fn places_of(pages: &[u32], k: usize) -> u32 {
    if k < pages.len() {
        pages[k]
    } else {
        0
    }
}

/// The kinds for the stores of pages, each with the pieces of its caches.
fn page_kinds(
    d: &DeploymentData,
    of: &Ragged<usize>,
    pools: &[(PagedCacheLayoutData, u32)],
    store_of: &[usize],
    stores: usize,
    ask: &HostCacheRequest,
) -> (r: Result<Vec<HostCacheKind>, PathRefused>)
    requires
        0 < d.plans@.len() && of@.len() == d.plans@.len(),
{
    let mut ks: Vec<HostCacheKind> = Vec::with_capacity(stores);
    while ks.len() < stores
        decreases stores - ks@.len(),
    {
        let places = places_of(ask.pages.as_slice(), ks.len());
        ks.push(HostCacheKind { pieces: Vec::new(), places, most: ask.max_pages_each_way });
    }
    let mut c: usize = 0;
    while c < pools.len()
        invariant
            0 < d.plans@.len() && of@.len() == d.plans@.len(),
        decreases pools@.len() - c,
    {
        if c >= store_of.len() || store_of[c] >= ks.len() {
            return Err(PathRefused::Stores);
        }
        let s = store_of[c];
        let x = piece_of(d, of, 0, &pools[c].0)?;
        let mut k = ks.remove(s);
        let fits = add(&mut k, x);
        ks.insert(s, k);
        if !fits {
            return Err(PathRefused::CacheUnit { plan: 0, buffer: pools[c].0.layout.pool.0 });
        }
        c += 1;
    }
    Ok(ks)
}

/// Adds the pieces of the states that plan `q` reads. Returns whether it reads one.
fn plan_states(d: &DeploymentData, of: &Ragged<usize>, q: usize, k: &mut HostCacheKind) -> (r:
    Result<bool, PathRefused>)
    requires
        q < d.plans@.len() && of@.len() == d.plans@.len(),
{
    let t = words_of_plan_x(d, q);
    let es = &d.plans[q].entry;
    let mut any = false;
    let mut x: usize = 0;
    while x < es.len()
        invariant
            q < d.plans@.len() && of@.len() == d.plans@.len(),
        decreases es@.len() - x,
    {
        if about_state_x(&es[x], false) {
            any = true;
            // Every such fact has this form: `states_kept` checked it when the plans were read. A
            // fact without it is refused here too.
            let c = match &t {
                Some(t) => state_fact_x(&es[x], t, None),
                None => None,
            };
            let c = match c {
                Some(c) => c,
                None => return Err(PathRefused::Stores),
            };
            let p = piece_of(d, of, q, &c)?;
            if !add(k, p) {
                return Err(PathRefused::CacheUnit { plan: q, buffer: c.layout.pool.0 });
            }
        }
        x += 1;
    }
    Ok(any)
}

/// **What the places in the host cache consist of**, read from the plans' own facts: one kind for
/// each store of pages, with the piece of every cache of that store on every GPU. If any plan reads
/// a state, one more kind follows, with the piece of every state. `pools`: the caches of the plans.
/// `stores`: for each of them its store, and the number of stores.
///
/// This does not check that each copy of the plans finds its piece.
/// `offload_layout::find_offload_plans` does, and refuses a deployment for which the pieces do not
/// suffice.
///
/// # Errors
///
/// A cache has no store; a buffer does not start a home, or has units of two lengths; a fact about
/// a state does not have the required form; a kind has no place; or there are more slots than
/// numbers for them.
pub fn build_host_cache_kinds(
    d: &DeploymentData,
    of: &Ragged<usize>,
    pools: &[(PagedCacheLayoutData, u32)],
    stores: (&[usize], usize),
    ask: &HostCacheRequest,
) -> (r: Result<Vec<HostCacheKind>, PathRefused>)
    requires
        0 < d.plans@.len() && of@.len() == d.plans@.len(),
    ensures
        r matches Ok(ks) ==> forall|k: int|
            0 <= k < ks@.len() ==> (#[trigger] ks@[k]).spec_places() > 0,
{
    let mut ks = page_kinds(d, of, pools, stores.0, stores.1, ask)?;
    let mut recurrent_states = HostCacheKind {
        pieces: Vec::new(),
        places: ask.recurrent_states,
        most: ask.max_pages_each_way,
    };
    let mut any = false;
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            of@.len() == d.plans@.len(),
        decreases d.plans@.len() - q,
    {
        any = plan_states(d, of, q, &mut recurrent_states)? || any;
        q += 1;
    }
    if any {
        ks.push(recurrent_states);
    }
    check_kind_places(ks.as_slice())?;
    Ok(ks)
}

/// Appends to `lens` how many bytes each piece of `kinds` pins with all its places. A product that
/// overflows becomes the largest number, which no host has.
pub(super) fn append_pinned_lengths(kinds: &[HostCacheKind], lens: &mut Vec<u64>) {
    let mut k: usize = 0;
    while k < kinds.len()
        decreases kinds@.len() - k,
    {
        let mut i: usize = 0;
        while i < kinds[k].pieces.len()
            invariant
                k < kinds@.len(),
            decreases kinds@[k as int].pieces@.len() - i,
        {
            #[allow(clippy::manual_saturating_arithmetic, reason = "Verus knows no saturating_mul")]
            let all = kinds[k].pieces[i].1.checked_mul(kinds[k].places as u64).unwrap_or(u64::MAX);
            lens.push(all);
            i += 1;
        }
        k += 1;
    }
}

/// Checks that each kind has a place, and that every slot can have a number. Otherwise no copy of
/// that kind could ever run, and only a request that waits for one would show it.
fn check_kind_places(kinds: &[HostCacheKind]) -> (r: Result<(), PathRefused>)
    ensures
        r is Ok ==> forall|k: int|
            0 <= k < kinds@.len() ==> (#[trigger] kinds@[k]).spec_places() > 0,
{
    let mut all: u64 = 0;
    let mut k: usize = 0;
    while k < kinds.len()
        invariant
            forall|j: int|
                0 <= j < k && j < kinds@.len() ==> (#[trigger] kinds@[j]).spec_places() > 0,
        decreases kinds@.len() - k,
    {
        let x = &kinds[k];
        all =
        match (x.places as u64).checked_mul(x.pieces.len() as u64) {
            Some(n) => all.saturating_add(n),
            None => u64::MAX,
        };
        if x.places == 0 || all >= SLOT_NOT_FREE as u64 {
            return Err(PathRefused::HostCachePlaces { kind: k, places: x.places });
        }
        k += 1;
    }
    Ok(())
}

impl HostCacheKind {
    /// How many places it has.
    pub closed spec fn spec_places(&self) -> u32 {
        self.places
    }

    /// Its pieces: for each, the home on the GPU and the length in bytes.
    pub(super) fn pieces(&self) -> &[(usize, u64)] {
        self.pieces.as_slice()
    }

    /// How many places it has.
    pub(super) fn places(&self) -> (r: u32)
        ensures
            r == self.spec_places(),
    {
        self.places
    }

    /// How many copies may be in flight at once in each direction.
    pub(super) fn most(&self) -> u32 {
        self.most
    }
}

impl<
    'a,
    L: SessionLibrary,
    R: StepRule<L::Ops>,
    F: CheckpointFormat,
    B: Backend,
    K: HostKernel<B>,
> PathParts<'a, L, R, F, B, K> {
    /// How many copies may be in flight at once in each direction; the caller submits no more.
    /// `copies_room` computes from it how many the path has room for. 0: there are no places in the
    /// host cache.
    pub fn max_copies_each_way(&self) -> u32 {
        self.host_cache_slot_order.most
    }

    /// Which slot holds which piece of which place ([`HostCacheSlotOrder::find_slot_index`]).
    pub closed spec fn spec_host_cache_slot_order(&self) -> HostCacheSlotOrder {
        self.host_cache_slot_order
    }

    /// Borrows `spec_host_cache_slot_order`.
    pub fn host_cache_slot_order(&self) -> (r: &HostCacheSlotOrder)
        ensures
            *r == self.spec_host_cache_slot_order(),
    {
        &self.host_cache_slot_order
    }

    /// The number of places in the host cache of each kind: the stores of pages in their order,
    /// then the states, if the model keeps any. Empty: the startup asked for none.
    pub fn host_cache_kinds(&self) -> Vec<u32> {
        self.host_cache_slot_order.places.clone()
    }
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;

    fn kind(places: u32, pieces: usize) -> HostCacheKind {
        HostCacheKind {
            pieces: (0..pieces).map(|home| (home, 8)).collect(),
            places,
            most: 1,
        }
    }

    /// **A kind without a place, and slots without a number, are refused with the number of the
    /// kind**: no copy of it could ever run. Beside each refused case stands one with one place
    /// more or less that is accepted.
    #[test]
    fn places_that_no_copy_could_use_are_refused() {
        let said = |kinds: &[HostCacheKind]| match check_kind_places(kinds) {
            Ok(()) => None,
            Err(PathRefused::HostCachePlaces { kind, places }) => Some((kind, places)),
            Err(_) => Some((usize::MAX, 0)),
        };
        assert_eq!((said(&[]), said(&[kind(9, 10), kind(1, 60)])), (None, None));
        assert_eq!(
            (said(&[kind(0, 10)]), said(&[kind(9, 10), kind(0, 60)])),
            (Some((0, 0)), Some((1, 0)))
        );
        // Together one less than the largest number, which means "no place".
        let half = u32::MAX / 2;
        assert_eq!(said(&[kind(half, 1), kind(half, 1)]), None);
        assert_eq!(
            said(&[kind(half, 1), kind(half + 1, 1)]),
            Some((1, half + 1))
        );
    }

    /// A home that two values share is one piece. With two lengths it is refused, as for a state
    /// with two lengths.
    #[test]
    fn a_home_is_one_piece_of_one_length() {
        let mut k = kind(1, 0);
        assert!(add(&mut k, (3, 8)) && add(&mut k, (4, 16)) && add(&mut k, (3, 8)));
        assert_eq!(k.pieces, [(3, 8), (4, 16)]);
        assert!(!add(&mut k, (3, 16)));
    }

    /// **`copies` pages of each store can be offloaded while as many are restored**, and one state
    /// besides. With room for only one store, the records of the second store would find the path
    /// full, and the session would end.
    #[test]
    fn the_path_has_room_for_copies_of_each_store() {
        assert_eq!(
            [copies_room(4, 1), copies_room(4, 2), copies_room(0, 2)],
            [9, 13, 1]
        );
        assert_eq!(copies_room(u32::MAX, usize::MAX), usize::MAX);
    }

    /// Each store gets the number of places that the startup asks for it, and a store without an
    /// entry gets none.
    #[test]
    fn a_store_gets_its_own_number_of_places() {
        assert_eq!(
            [0, 1, 2].map(|k| places_of(&[38_000, 2_048], k)),
            [38_000, 2_048, 0]
        );
    }

    /// How much the places pin is known before the first is pinned: one number for each piece with
    /// all its places.
    #[test]
    fn all_places_of_a_piece_are_one_number() {
        let mut lens = vec![7];
        append_pinned_lengths(
            &[
                kind(5, 2),
                HostCacheKind {
                    pieces: vec![(3, u64::MAX)],
                    places: 2,
                    most: 1,
                },
            ],
            &mut lens,
        );
        assert_eq!(lens, [7, 40, 40, u64::MAX]);
    }
}
