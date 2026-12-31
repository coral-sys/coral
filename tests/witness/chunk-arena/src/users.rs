//! **Four kinds of state in one arena at the same time**, as whoever writes a model would use them.
//! Nothing in here knows of chunks; where it had to, the store's interface would be at fault.
//!
//! 1. [`PagedCache`]: sequences that grow page by page, and a prefix cache that shares their pages
//!    and lets go of them
//! 2. [`PerRequest`]: the convolution state of a request, 48 KiB, so that many lie across the
//!    border of two chunks
//! 3. [`PerRequest`] again: a ring of the last tokens of a request
//! 4. [`PerRequest`] again: values of any size, a request at a time
#[cfg(verus_keep_ghost)]
use coral_memory_chunk_arena::arena::bytes_of;
use coral_memory_chunk_arena::arena::{ChunkArena, LeaseRefused};
use coral_memory_chunk_arena::backing::MemoryBacking;
use coral_memory_chunk_arena::store::{Arrays, HeldItem, NextUse, MemoryShare, ItemStore, StoreRefused};
use vstd::prelude::*;

verus! {

/// The arena goes on: what a caller of several stores has to know of a call.
// verus-lint: allow(no-new-open-spec): the arena, its regions and the clock
pub open spec fn goes_on<B: MemoryBacking>(a: ChunkArena<B>, was: ChunkArena<B>) -> bool {
    a.inv() && a.id() == was.id() && a.regions() == was.regions() && a.launched() == was.launched()
        && a.done() == was.done()
}

/// The arena goes on, with a region more or without.
// verus-lint: allow(no-new-open-spec): what opening a store leaves
pub open spec fn opened<B: MemoryBacking>(a: ChunkArena<B>, was: ChunkArena<B>) -> bool {
    a.inv() && a.id() == was.id() && a.regions() >= was.regions() && a.launched() == was.launched()
        && a.done() == was.done()
}

/// One sequence: its pages, the first one first.
pub struct Sequence {
    pages: Vec<HeldItem>,
}

/// Pages of a cache. Sequences take pages one by one; the prefix cache holds some of them too.
pub struct PagedCache {
    pages: ItemStore<Arrays>,
    sequences: Vec<Sequence>,
    /// What the prefix cache has, the oldest first.
    cached: Vec<HeldItem>,
}

/// All of `v` are held of this store and arena.
// verus-lint: allow(no-new-open-spec): the one sentence that a list of holds needs
pub open spec fn all_of<B: MemoryBacking>(
    v: Seq<HeldItem>,
    s: ItemStore<Arrays>,
    arena: ChunkArena<B>,
) -> bool {
    forall|i: int| 0 <= i < v.len() ==> (#[trigger] v[i]).of(s, arena)
}

impl PagedCache {
    /// What is true between two calls.
    pub closed spec fn ready<B: MemoryBacking>(self, arena: ChunkArena<B>) -> bool {
        &&& self.pages.ready(arena) && all_of(self.cached@, self.pages, arena)
        &&& forall|s: int|
            0 <= s < self.sequences@.len() ==> all_of(
                (#[trigger] self.sequences@[s]).pages@,
                self.pages,
                arena,
            )
    }

    /// `pages` pages at the most, for `sequences` sequences, each page with `piece` bytes in each
    /// of `arrays` arrays.
    pub fn open<B: MemoryBacking>(
        arena: &mut ChunkArena<B>,
        layout: Arrays,
        sequences: usize,
    ) -> (r: Option<Self>)
        requires
            old(arena).inv(),
        ensures
            opened(*final(arena), *old(arena)),
            r matches Some(c) ==> c.ready(*final(arena)) && c.sequences() == sequences,
    {
        let pages = match ItemStore::open(arena, layout, MemoryShare::any()) {
            Ok(pages) => pages,
            Err(_) => return None,
        };
        let mut list: Vec<Sequence> = Vec::new();
        while list.len() < sequences
            invariant
                list@.len() <= sequences,
                forall|s: int| 0 <= s < list@.len() ==> (#[trigger] list@[s]).pages@.len() == 0,
            decreases sequences - list@.len(),
        {
            list.push(Sequence { pages: Vec::new() });
        }
        Some(PagedCache { pages, sequences: list, cached: Vec::new() })
    }

    /// How many sequences there may be.
    pub closed spec fn sequences(self) -> nat {
        self.sequences@.len()
    }

    /// Sequence `s` gets one more page.
    pub fn grow<B: MemoryBacking>(
        &mut self,
        arena: &mut ChunkArena<B>,
        s: usize,
        page_bytes: u64,
    ) -> (r: Result<u32, StoreRefused>)
        requires
            old(arena).inv() && old(self).ready(*old(arena)) && s < old(self).sequences(),
        ensures
            goes_on(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).sequences() == old(self).sequences(),
    {
        let page = self.pages.take(arena, page_bytes)?;
        let number = page.number();
        self.sequences[s].pages.push(page);
        Ok(number)
    }

    /// The prefix cache holds the last page of sequence `s` as well.
    pub fn insert<B: MemoryBacking>(&mut self, arena: &mut ChunkArena<B>, s: usize) -> (r: Result<
        (),
        StoreRefused,
    >)
        requires
            old(arena).inv() && old(self).ready(*old(arena)) && s < old(self).sequences(),
        ensures
            goes_on(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).sequences() == old(self).sequences(),
    {
        let n = self.sequences[s].pages.len();
        if n == 0 {
            return Err(StoreRefused::NoItem);
        }
        let page = self.pages.share(arena, &self.sequences[s].pages[n - 1])?;
        self.cached.push(page);
        Ok(())
    }

    /// The prefix cache lets go of one page. `false`: it has none.
    pub fn evict<B: MemoryBacking>(&mut self, arena: &mut ChunkArena<B>) -> (r: bool)
        requires
            old(arena).inv() && old(self).ready(*old(arena)),
        ensures
            goes_on(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).sequences() == old(self).sequences(),
    {
        let Some(page) = self.cached.pop() else { return false };
        self.pages.release(arena, page);
        true
    }

    /// Sequence `s` is over.
    pub fn end<B: MemoryBacking>(&mut self, arena: &mut ChunkArena<B>, s: usize)
        requires
            old(arena).inv() && old(self).ready(*old(arena)) && s < old(self).sequences(),
        ensures
            goes_on(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && final(self).sequences() == old(self).sequences(),
    {
        let ghost was = *arena;
        while !self.sequences[s].pages.is_empty()
            invariant
                goes_on(*arena, was) && self.ready(*arena) && s < self.sequences@.len()
                    && self.sequences@.len() == old(self).sequences@.len(),
            decreases self.sequences@[s as int].pages@.len(),
        {
            if let Some(page) = self.sequences[s].pages.pop() {
                self.pages.release(arena, page);
            }
        }
    }
}

/// One value a request, of one size or of any up to the largest: a recurrent or convolution state,
/// a ring of the last tokens, a picture's features.
pub struct PerRequest {
    values: ItemStore<Arrays>,
    held: Vec<Option<HeldItem>>,
}

impl PerRequest {
    /// What is true between two calls.
    pub closed spec fn ready<B: MemoryBacking>(self, arena: ChunkArena<B>) -> bool {
        self.values.ready(arena) && forall|r: int|
            0 <= r < self.held@.len() ==> ((#[trigger] self.held@[r]) matches Some(h) ==> h.of(
                self.values,
                arena,
            ))
    }

    /// Values as `layout` says, for `requests` requests.
    pub fn open<B: MemoryBacking>(arena: &mut ChunkArena<B>, layout: Arrays, requests: usize) -> (r:
        Option<Self>)
        requires
            old(arena).inv(),
        ensures
            opened(*final(arena), *old(arena)),
            r matches Some(c) ==> c.ready(*final(arena)),
    {
        let values = match ItemStore::open(arena, layout, MemoryShare::any()) {
            Ok(values) => values,
            Err(_) => return None,
        };
        let mut held: Vec<Option<HeldItem>> = Vec::new();
        while held.len() < requests
            invariant
                held@.len() <= requests,
                forall|r: int| 0 <= r < held@.len() ==> (#[trigger] held@[r]) is None,
            decreases requests - held@.len(),
        {
            held.push(None);
        }
        Some(PerRequest { values, held })
    }

    /// Request `r` has a value.
    pub closed spec fn has(self, r: int) -> bool {
        0 <= r < self.held@.len() && self.held@[r] is Some
    }

    /// Request `r` gets a value of `bytes` bytes. One that it had goes back.
    pub fn begin<B: MemoryBacking>(
        &mut self,
        arena: &mut ChunkArena<B>,
        r: usize,
        bytes: u64,
    ) -> (ok: Result<u32, StoreRefused>)
        requires
            old(arena).inv() && old(self).ready(*old(arena)),
        ensures
            goes_on(*final(arena), *old(arena)) && final(self).ready(*final(arena)),
            ok is Ok ==> final(self).has(r as int),
    {
        self.end(arena, r);
        if r >= self.held.len() {
            return Err(StoreRefused::NoItem);
        }
        let h = self.values.take(arena, bytes)?;
        let n = h.number();
        self.held.set(r, Some(h));
        Ok(n)
    }

    /// Request `r` is over.
    pub fn end<B: MemoryBacking>(&mut self, arena: &mut ChunkArena<B>, r: usize)
        requires
            old(arena).inv() && old(self).ready(*old(arena)),
        ensures
            goes_on(*final(arena), *old(arena)) && final(self).ready(*final(arena))
                && !final(self).has(r as int),
    {
        if r < self.held.len() {
            self.held.push(None);
            if let Some(h) = self.held.swap_remove(r) {
                self.values.release(arena, h);
            }
        }
    }

    /// Launch `launch_id` goes out on queue `queue` and uses the value of request `r`. `Ok`: the
    /// addresses where it stores zeros first. `Err`: nothing went out, for that launch has to be
    /// over before.
    pub fn use_value<B: MemoryBacking>(
        &self,
        arena: &mut ChunkArena<B>,
        r: usize,
        launch_id: u64,
        queue: u32,
    ) -> (ok: Result<Vec<(u64, u64)>, u64>)
        requires
            old(arena).inv() && self.ready(*old(arena)) && self.has(r as int) && launch_id > old(
                arena,
            ).launched(),
        ensures
            final(arena).inv() && final(arena).id() == old(arena).id() && final(arena).regions()
                == old(arena).regions() && final(arena).done() == old(arena).done(),
            final(arena).launched() == if ok is Ok {
                launch_id as nat
            } else {
                old(arena).launched()
            },
            self.ready(*final(arena)),
    {
        let Some(h) = &self.held[r] else { return Err(0) };
        let first = match h.next(arena, queue) {
            NextUse::Go => Vec::new(),
            NextUse::Fill { ranges } => ranges,
            NextUse::Wait { launch_id } => return Err(launch_id),
        };
        h.launch(arena, launch_id, queue, Ghost(bytes_of(first@)));
        Ok(first)
    }
}

/// The four kinds of state of one model, in one arena.
pub struct FourKinds {
    /// The cache of the attention layers.
    pub cache: PagedCache,
    /// The convolution states.
    pub slabs: PerRequest,
    /// The rings of the sliding window.
    pub windows: PerRequest,
    /// The features of pictures.
    pub pictures: PerRequest,
}

impl FourKinds {
    /// What is true between two calls.
    // verus-lint: allow(no-new-open-spec): the four, each with its own word
    pub open spec fn ready<B: MemoryBacking>(self, arena: ChunkArena<B>) -> bool {
        self.cache.ready(arena) && self.slabs.ready(arena) && self.windows.ready(arena)
            && self.pictures.ready(arena)
    }

    /// All four, for `requests` requests: pages of `page_bytes` in each of two layers, convolution
    /// states of 48 KiB, rings of `window_bytes`, pictures of up to `picture_bytes`.
    pub fn open<B: MemoryBacking>(
        arena: &mut ChunkArena<B>,
        requests: u32,
        page_bytes: u64,
        window_bytes: u64,
        picture_bytes: u64,
    ) -> (r: Option<Self>)
        requires
            old(arena).inv(),
        ensures
            opened(*final(arena), *old(arena)),
            r matches Some(f) ==> f.ready(*final(arena)) && f.cache.sequences() == requests,
    {
        let cache = PagedCache::open(
            arena,
            Arrays::pages(2, page_bytes, 4096)?,
            requests as usize,
        )?;
        let slabs = PerRequest::open(arena, Arrays::items(48 << 10, requests)?, requests as usize)?;
        let windows = PerRequest::open(
            arena,
            Arrays::items(window_bytes, requests)?,
            requests as usize,
        )?;
        let pictures = PerRequest::open(
            arena,
            Arrays::items(picture_bytes, requests)?,
            requests as usize,
        )?;
        Some(FourKinds { cache, slabs, windows, pictures })
    }

    /// Request `r` brings a picture of `bytes` bytes. Where no memory is left the prefix cache lets
    /// go of a page, and the memory comes over once the launches in flight are over: the caller
    /// asks again then.
    pub fn picture<B: MemoryBacking>(
        &mut self,
        arena: &mut ChunkArena<B>,
        r: usize,
        bytes: u64,
    ) -> (ok: Result<u32, StoreRefused>)
        requires
            old(arena).inv() && old(self).ready(*old(arena)),
        ensures
            goes_on(*final(arena), *old(arena)) && final(self).ready(*final(arena)),
    {
        let ok = self.pictures.begin(arena, r, bytes);
        if let Err(StoreRefused::Memory(LeaseRefused::NoChunk | LeaseRefused::Promised)) = ok {
            self.cache.evict(arena);
        }
        ok
    }
}

} // verus!
