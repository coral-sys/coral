//! **The pages that each record of the session names, and which of them it writes**
//! (`concurrent_copies::PagesNamed`), read off what the session keeps already (`CopiesKept`): the
//! records and what each is, the pages that the batched requests of each took, and the history of
//! the library's own stores. It is a definition and not a list of its own, so nothing has to fill
//! it and nothing can get out of step with it.
//!
//! - **A step** names the pages in which a position of one of its batched requests lies, and writes
//!   those in which a new position does (`Taken`). Of the library's own stores it names the units
//!   that its history says it read or left.
//! - **A copy out** names each page and state that an entry fact of its plan is about, by the
//!   record's own numbers (`copies_page_of`, `copies_state_of`), and writes none on the GPU.
//! - **A copy back** names and writes the pages that its plan says by those numbers (`says_page`),
//!   and the units that it left; not the pages that its request had already.
//! - **A pass of a proposer**, a network that proposes tokens, took no pages for requests, so it
//!   names no page, and its plan neither reads nor stores one (`names_no_page`, `keeps_apart`). The
//!   cached positions that the proposer keeps for itself lie in a buffer that no entry fact reads,
//!   so in none of these stores.
//!
//! A page is identified by its store's number in the cells and its unit there; a unit of the
//! library's own store `g` by `-1 - g`, so the two never collide.
#[cfg(verus_keep_ghost)]
use {
    super::restored_by_record::{left_there, took},
    super::copies_written::{said_of, CopySaid, CopiesKept},
    coral_runtime_execution::session::{
        concurrent_copies::{PageAt, PagesNamed},
        names::SubmittedAs,
    },
    coral_runtime_table_checks::{store_driver::SaidWords, store_served::word_unit},
    coral_runtime_session_tables::{cells::CellStep, origins::StoreCell},
    coral_plan_ir::data::AssertData,
    coral_plan_dataflow::{
        page_copies::{page_by_params, copies_page_of, says_page, CopyAt},
        recurrent_state_copies::{state_by_params, copies_state_of},
        kept_unit_kind::UnitFacts,
        kept_state_room::unit_bytes,
        kept_states::about_state,
        kept_cache_writes::cached_position_bytes,
    },
    coral_spec::execution::memory::{Addr, Args, BufferId, DeviceId, ParamId},
};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`

verus! {

/// The number that stands for the library's own store `g` where a unit is named.
pub(crate) open spec fn own_store(g: int) -> int {
    -1 - g
}

/// Record `k` copies, out or back.
pub(crate) open spec fn is_copying(z: CopiesKept, k: int) -> bool {
    0 <= k < z.kinds.len() && z.kinds[k] is Copies
}

/// A position of one of record `k`'s batched requests lies in page `u`, of a store of pages; with
/// `new`, the position of one of its new steps.
pub(crate) open spec fn row_lies(z: CopiesKept, k: int, u: PageAt, new: bool) -> bool {
    0 <= u.0 && exists|s: int, x: int, cell: int|
        0 <= s < took(z, k).requests.len() && 0 <= x < took(z, k).requests[s].chain.len()
            && #[trigger] took(z, k).lies(s, x, StoreCell { store: u.0, unit: u.1, cell }) && (new
            ==> took(z, k).is_new_step(s, x))
}

/// Record `k` left something in unit `u` of one of the library's own stores; without `left`, or
/// read something there, or told its kernels to (`named_to_read`).
pub(crate) open spec fn own_unit(z: CopiesKept, k: int, u: PageAt, left: bool) -> bool {
    ||| exists|g: int, p: CellStep|
        0 <= g < z.histories.len() && u == (own_store(g), p.0.unit) && (#[trigger] left_there(
            z,
            k,
            g,
        ).leaves(p) || !left && left_there(z, k, g).reads(p))
    ||| !left && named_to_read(z, k, u)
}

/// **A batched request of record `k` gives unit `u` as the one that it reads**, whether it has a
/// state there or not: its kernels may load the unit all the same. A request that has no state yet
/// gives the unit that its request slot holds, and the history says nothing of that. Unit 0 is
/// nobody's. A record that copies names its unit by its plan's numbers.
pub(crate) open spec fn named_to_read(z: CopiesKept, k: int, u: PageAt) -> bool {
    !is_copying(z, k) && 0 <= k < z.words.len() && 0 < u.1 && exists|g: int, b: int|
        0 <= g && u.0 == own_store(g) && #[trigger] said_from(z.words, k, g, b) == Some(u.1)
}

/// The unit that store `g` said batched request `b` of record `k` reads. `None`: it said nothing of
/// such a batched request.
pub(crate) open spec fn said_from(words: SaidWords, k: int, g: int, b: int) -> Option<int> {
    match words.get(k, g) {
        Some(s) => if 0 <= b < s.reads.len() {
            Some(s.reads[b].from as int)
        } else {
            None
        },
        None => None,
    }
}

/// Record `k`, a copy, takes page or state `u` out: an entry fact of its plan is about it, and that
/// fact is on the plan's list (`copy_fits`).
pub(crate) open spec fn takes_out(z: CopiesKept, k: int, u: PageAt) -> bool {
    says_out(z, said_of(z.records[k]), u)
}

/// A record that says `s` of itself takes `u` out.
pub(crate) open spec fn says_out(z: CopiesKept, s: CopySaid, u: PageAt) -> bool {
    let es = z.raw.plans@[s.plan].entry@;
    ||| exists|y: int, of: (int, int), i: int, at: CopyAt|
        0 <= y < es.len() && page_by_params(es[y]) && 0 <= i < z.caches.len() && i < z.of.len() && 0
            <= z.of[i] < z.chain.len() && #[trigger] copies_page_of(
            z.raw,
            (s.plan, y),
            of,
            z.caches[i],
            at,
        ) && u == (z.chain[z.of[i]].0, s.ints[ParamId(at.device_unit as nat)])
    ||| exists|y: int, of: (int, int), f: UnitFacts, at: CopyAt|
        0 <= y < es.len() && state_by_params(es[y]) && #[trigger] copies_state_of(
            z.raw,
            (s.plan, y),
            of,
            f,
            at,
        ) && 0 <= (z.store_about)(es[y]) && u == (
            own_store((z.store_about)(es[y])),
            s.ints[ParamId(at.device_unit as nat)],
        )
}

/// Record `k`, a copy, brings page `u` back.
pub(crate) open spec fn restores_page(z: CopiesKept, k: int, u: PageAt) -> bool {
    let s = said_of(z.records[k]);
    exists|a: AssertData, i: int, b: CopyAt|
        0 <= i < z.caches.len() && #[trigger] says_page(z.raw, s.plan, a, z.caches[i], b) && u == (
            z.chain[z.of[i]].0,
            s.ints[ParamId(b.device_unit as nat)],
        )
}

/// The pages that record `k` names. For the batched request of a copy, only its new places count:
/// it lists the request's whole text up to the page that comes, and the copy touches nothing of the
/// rest, where another request's step may still write.
pub(crate) open spec fn named_by(z: CopiesKept, k: int) -> ISet<PageAt> {
    ISet::new(
        |u: PageAt|
            row_lies(z, k, u, is_copying(z, k)) || own_unit(z, k, u, false) || is_copying(z, k) && (
            takes_out(z, k, u) || restores_page(z, k, u)),
    )
}

/// The pages that record `k` writes.
pub(crate) open spec fn written_by(z: CopiesKept, k: int) -> ISet<PageAt> {
    ISet::new(
        |u: PageAt|
            row_lies(z, k, u, true) || own_unit(z, k, u, true) || is_copying(z, k) && restores_page(
                z,
                k,
                u,
            ),
    )
}

/// The bytes of page `u` on a GPU: the cached positions of each cache of its store, under the
/// pools' places `args`, which never move. For a unit of the library's own stores, `own` gives
/// them.
pub(crate) open spec fn page_bytes(
    z: CopiesKept,
    args: Args,
    own: spec_fn(DeviceId, PageAt) -> ISet<Addr>,
    dev: DeviceId,
    u: PageAt,
) -> ISet<Addr> {
    if u.0 < 0 {
        own(dev, u)
    } else {
        ISet::new(
            |x: Addr|
                x.device == dev && exists|i: int, v: int|
                    0 <= i < z.caches.len() && z.chain[z.of[i]].0 == u.0 && 0 <= u.1
                        < z.chain[z.of[i]].1 && z.caches[i].rows_per_page > 0 && 0 <= v && v
                        / z.caches[i].rows_per_page == u.1 && #[trigger] cached_position_bytes(
                        args,
                        z.caches[i],
                        v,
                    ).contains(x),
        )
    }
}

/// Entry fact `x.1` of plan `x.0` reads a state of the library's own store `g`, in the unit that a
/// word of the record gives.
pub(crate) open spec fn state_of(z: CopiesKept, x: (int, int), g: int) -> bool {
    0 <= x.0 < z.raw.plans@.len() && 0 <= x.1 < z.raw.plans@[x.0].entry@.len() && about_state(
        z.raw.plans@[x.0].entry@[x.1],
        false,
    ) && (z.store_about)(z.raw.plans@[x.0].entry@[x.1]) == g
}

/// Byte `x` is in unit `v` of the buffer that the fact reads: any of the unit's bytes, since a copy
/// moves them all.
pub(crate) open spec fn unit_has(args: Args, a: AssertData, v: int, x: Addr) -> bool {
    unit_bytes(args, BufferId(a->Stores_view.cells@[0].buffer.0 as nat), word_unit(a), v).contains(
        x,
    )
}

/// **The bytes of a unit of the library's own stores**: that unit in the buffer of each state that
/// a plan reads there, whole. Unit 0 is nobody's: a batched request without a state names it, and
/// its call may load it, but nobody leaves a state there and no copy moves it. So nothing is
/// required of its bytes, and it has none here.
pub(crate) open spec fn own_bytes(z: CopiesKept, args: Args) -> spec_fn(DeviceId, PageAt) -> ISet<
    Addr,
> {
    |dev: DeviceId, u: PageAt|
        ISet::new(
            |x: Addr|
                x.device == dev && exists|g: int, y: (int, int)|
                    0 <= g < z.units.len() && u.0 == own_store(g) && 0 < u.1 < z.units[g]
                        && #[trigger] state_of(z, y, g) && unit_has(
                        args,
                        z.raw.plans@[y.0].entry@[y.1],
                        u.1,
                        x,
                    ),
        )
}

/// **What the records of the session name**, one entry for each listed record.
pub(crate) open spec fn pages_named(
    z: CopiesKept,
    args: Args,
    own: spec_fn(DeviceId, PageAt) -> ISet<Addr>,
) -> PagesNamed {
    PagesNamed {
        pages: Seq::new(z.kinds.len(), |k: int| named_by(z, k)),
        written: Seq::new(z.kinds.len(), |k: int| written_by(z, k)),
        copies: ISet::new(|k: int| is_copying(z, k)),
        bytes: |dev: DeviceId, u: PageAt| page_bytes(z, args, own, dev, u),
    }
}

/// **A record that writes a page names it.**
proof fn lemma_written_named(z: CopiesKept, k: int)
    ensures
        written_by(z, k).subset_of(named_by(z, k)),
{
    assert forall|u: PageAt| written_by(z, k).contains(u) implies named_by(z, k).contains(u) by {
        if row_lies(z, k, u, true) {
            let (s, x, cell) = choose|s: int, x: int, cell: int|
                0 <= s < took(z, k).requests.len() && 0 <= x < took(z, k).requests[s].chain.len()
                    && #[trigger] took(z, k).lies(s, x, StoreCell { store: u.0, unit: u.1, cell })
                    && took(z, k).is_new_step(s, x);
            assert(took(z, k).lies(s, x, StoreCell { store: u.0, unit: u.1, cell }));
        } else if own_unit(z, k, u, true) {
            let (g, p) = choose|g: int, p: CellStep|
                0 <= g < z.histories.len() && u == (own_store(g), p.0.unit)
                    && #[trigger] left_there(z, k, g).leaves(p);
            assert(left_there(z, k, g).leaves(p));
        }
    }
}

} // verus!
