//! The host addresses of one CPU handle's staging slots. The handle's host bytes are cut into
//! blocks, each of one host row and a whole number of 256-byte units, laid out one after another. A
//! block is either given (a slot has it) or free, and a free block is on exactly one free list, the
//! one of its row and size. A slot takes the free block given back last, else a new block at the
//! end, and gives its block back when it is freed.
//!
//! A block never changes its row and is never split or joined: the trait's
//! `apart_from_other_devices` asks that a range given on one row, even one freed since, never comes
//! back on another, so every range ever given must stay inside one block of its row. A free block
//! serves its own size only: a slot of another size takes a new block, and is refused once the span
//! is used up, free blocks or not. The engine's slots repeat a plan's few sizes. Only addresses are
//! reused, never bytes: each slot's bytes are its own (`CpuSlot`).
use super::SLOT_ALIGN;
use coral_runtime_plugin::plugin::backend::DevRange;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::{Addr, DeviceId};
use vstd::prelude::*;

verus! {

/// One block: its host row, first byte and size in units of `SLOT_ALIGN` bytes. `given` is the
/// length of the slot that has it (`None`: free), `next` the free block below it on its list, `at`
/// its list and its height there.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the place is read by specifications only"))]
#[derive(Clone, Copy)]
struct Block {
    host: u64,
    base: u64,
    units: u64,
    given: Option<u64>,
    next: Option<usize>,
    at: Ghost<(int, int)>,
}

/// The free blocks of one host row and size: the last one given back, and all of them, that one
/// last.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the stack is read by specifications only"))]
struct FreeList {
    host: u64,
    units: u64,
    top: Option<usize>,
    stack: Ghost<Seq<int>>,
}

/// The blocks of one handle, in address order, and its free lists. New blocks start at `next` and
/// end by `limit`.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "the first address is read by specifications only"))]
pub struct HostBlocks {
    first: Ghost<nat>,
    next: u64,
    limit: u64,
    blocks: Vec<Block>,
    lists: Vec<FreeList>,
}

/// The first address after a block.
spec fn end_of(b: Block) -> int {
    b.base + b.units * 256
}

/// The units a slot of `len` bytes takes. A slot of no bytes takes one, so every block has a first
/// byte of its own.
spec fn units_of(len: nat) -> nat {
    if len == 0 {
        1
    } else {
        (len + 255) / 256
    }
}

/// `units_of`, computed.
fn units_for(len: u64) -> (u: u64)
    ensures
        u == units_of(len as nat),
        len <= u * 256,
        1 <= u <= 0x100_0000_0000_0000,
{
    if len == 0 {
        1
    } else {
        (len - 1) / SLOT_ALIGN + 1
    }
}

/// Block `b` holds byte `a`: a slot has the block, and `a` is one of the slot's bytes.
spec fn block_holds(b: Block, a: Addr) -> bool {
    b.given matches Some(l) && a.device == DeviceId(b.host as nat) && b.base <= a.offset < b.base
        + l
}

/// Range `r` lies in block `b`, on its row.
spec fn block_has(b: Block, r: DevRange) -> bool {
    r.device() == DeviceId(b.host as nat) && b.base <= r.base() && r.base() + r.len() <= end_of(b)
}

/// Range `r` is the slot that has block `b`.
spec fn block_gave(b: Block, r: DevRange) -> bool {
    b.given matches Some(l) && r.device() == DeviceId(b.host as nat) && b.base == r.base() && l
        == r.len()
}

/// Block `b` is free and takes a slot of `len` bytes on row `d`.
spec fn block_free(b: Block, d: DeviceId, len: nat) -> bool {
    b.given is None && DeviceId(b.host as nat) == d && b.units == units_of(len)
}

/// The blocks lie in `[first, next)` in address order and share no address, whatever their rows; a
/// slot fits its block.
spec fn laid_out(bs: Seq<Block>, first: int, next: int) -> bool {
    &&& forall|i: int|
        0 <= i < bs.len() ==> first <= (#[trigger] bs[i]).base && bs[i].units >= 1 && end_of(bs[i])
            <= next && (bs[i].given matches Some(l) ==> l <= bs[i].units * 256 && bs[i].units
            == units_of(l as nat))
    &&& forall|i: int, j: int|
        0 <= i < j < bs.len() ==> end_of(#[trigger] bs[i]) <= (#[trigger] bs[j]).base
}

/// Entry `m` of list `k` names a free block of the list's row and size whose place is this entry.
spec fn entry_ok(bs: Seq<Block>, ls: Seq<FreeList>, k: int, m: int) -> bool {
    let i = ls[k].stack@[m];
    &&& 0 <= i < bs.len()
    &&& bs[i].given is None
    &&& bs[i].host == ls[k].host
    &&& bs[i].units == ls[k].units
    &&& bs[i].at@ == (k, m)
}

/// The block of entry `m` of list `k` names the block of the entry below it.
spec fn link_ok(bs: Seq<Block>, ls: Seq<FreeList>, k: int, m: int) -> bool {
    match bs[ls[k].stack@[m]].next {
        Some(p) => m > 0 && ls[k].stack@[m - 1] == p,
        None => m == 0,
    }
}

/// List `l`'s top is its last entry.
spec fn top_ok(l: FreeList) -> bool {
    match l.top {
        Some(p) => l.stack@.len() > 0 && l.stack@.last() == p,
        None => l.stack@.len() == 0,
    }
}

/// The free lists hold exactly the free blocks, each once: an entry names a free block whose place
/// is that entry, and a free block's place names the block.
spec fn listed(bs: Seq<Block>, ls: Seq<FreeList>) -> bool {
    &&& forall|k: int, m: int|
        0 <= k < ls.len() && 0 <= m < ls[k].stack@.len() ==> entry_ok(bs, ls, k, m)
            && #[trigger] ls[k].stack@[m] >= 0
    &&& forall|k: int, m: int|
        0 <= k < ls.len() && 0 <= m < ls[k].stack@.len() ==> #[trigger] link_ok(bs, ls, k, m)
    &&& forall|k: int| 0 <= k < ls.len() ==> top_ok(#[trigger] ls[k])
    &&& forall|i: int|
        0 <= i < bs.len() && (#[trigger] bs[i]).given is None ==> 0 <= bs[i].at@.0 < ls.len() && 0
            <= bs[i].at@.1 < ls[bs[i].at@.0].stack@.len() && ls[bs[i].at@.0].stack@[bs[i].at@.1]
            == i
}

impl HostBlocks {
    /// The invariant: the blocks share no address, and the free lists hold exactly the free ones,
    /// each once.
    pub closed spec fn wf(&self) -> bool {
        &&& self.first@ <= self.next <= self.limit
        &&& laid_out(self.blocks@, self.first@ as int, self.next as int)
        &&& listed(self.blocks@, self.lists@)
    }

    /// The addresses its blocks stay in: from the first up to the limit.
    pub closed spec fn span(&self) -> (nat, nat) {
        (self.first@, self.limit as nat)
    }

    /// The address the next new block may start at: it moves only when a slot takes a new block.
    pub closed spec fn next(&self) -> nat {
        self.next as nat
    }

    /// Byte `a` is a byte of a slot that has a block.
    pub closed spec fn holds(&self, a: Addr) -> bool {
        exists|i: int| 0 <= i < self.blocks@.len() && block_holds(#[trigger] self.blocks@[i], a)
    }

    /// Range `r` lies in one block, given or free, on its row.
    pub closed spec fn has(&self, r: DevRange) -> bool {
        exists|i: int| 0 <= i < self.blocks@.len() && block_has(#[trigger] self.blocks@[i], r)
    }

    /// Range `r` is a slot that has a block.
    pub closed spec fn gave(&self, r: DevRange) -> bool {
        exists|i: int| 0 <= i < self.blocks@.len() && block_gave(#[trigger] self.blocks@[i], r)
    }

    /// Some free block takes a slot of `len` bytes on row `d`.
    pub closed spec fn free_for(&self, d: DeviceId, len: nat) -> bool {
        exists|i: int| 0 <= i < self.blocks@.len() && block_free(#[trigger] self.blocks@[i], d, len)
    }

    /// No blocks yet, in the `size` bytes from `first`.
    pub fn new(first: u64, size: u64) -> (h: HostBlocks)
        requires
            first <= u64::MAX - size,
        ensures
            h.wf(),
            h.span() == (first as nat, (first + size) as nat),
    {
        HostBlocks {
            first: Ghost(first as nat),
            next: first,
            limit: first + size,
            blocks: Vec::new(),
            lists: Vec::new(),
        }
    }

    /// The addresses of a new slot of `len` bytes on row `host`: a free block's if one fits, else a
    /// new block's; `None` if neither is left.
    pub fn take(&mut self, host: u64, len: u64) -> (r: Option<DevRange>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).span() == old(self).span(),
            r is None ==> *final(self) == *old(self),
            r matches Some(d) ==> {
                &&& d.device() == DeviceId(host as nat)
                &&& d.len() == len
                &&& final(self).gave(d)
                &&& final(self).has(d)
                &&& forall|a: Addr| #[trigger]
                    final(self).holds(a) == (old(self).holds(a) || d.addrs().contains(a))
                &&& forall|a: Addr| #[trigger]
                    old(self).holds(a) ==> !(d.base() <= a.offset < d.base() + d.len())
                &&& forall|e: DevRange| old(self).has(e) ==> #[trigger] final(self).has(e)
                &&& forall|e: DevRange| #[trigger]
                    old(self).has(e) && e.device() != d.device() ==> e.base() + e.len() <= d.base()
                        || d.base() + d.len() <= e.base()
            },
            old(self).free_for(DeviceId(host as nat), len as nat) ==> r is Some
                && final(self).next() == old(self).next(),
    {
        let units = units_for(len);
        let mut k: usize = 0;
        while k < self.lists.len()
            invariant
                k <= self.lists@.len(),
                self.wf(),
                *self == *old(self),
                units == units_of(len as nat),
                len <= units * 256,
                forall|j: int|
                    0 <= j < k ==> !((#[trigger] self.lists@[j]).host == host
                        && self.lists@[j].units == units && self.lists@[j].top is Some),
            decreases self.lists@.len() - k,
        {
            if self.lists[k].host == host && self.lists[k].units == units {
                if let Some(i) = self.lists[k].top {
                    return Some(self.take_top(k, i, len));
                }
            }
            k += 1;
        }
        proof {
            if self.free_for(DeviceId(host as nat), len as nat) {
                lemma_free_is_listed(self.blocks@, self.lists@, host, len as nat);
            }
        }
        self.take_new(host, len, units)
    }

    /// Give a slot of `len` bytes the block `i` on top of list `k`.
    fn take_top(&mut self, k: usize, i: usize, len: u64) -> (d: DevRange)
        requires
            old(self).wf(),
            k < old(self).lists@.len(),
            old(self).lists@[k as int].top == Some(i),
            len <= old(self).lists@[k as int].units * 256,
            old(self).lists@[k as int].units == units_of(len as nat),
        ensures
            final(self).wf(),
            final(self).span() == old(self).span(),
            final(self).next() == old(self).next(),
            d.device() == DeviceId(old(self).lists@[k as int].host as nat),
            d.len() == len,
            final(self).gave(d),
            final(self).has(d),
            forall|a: Addr| #[trigger]
                final(self).holds(a) == (old(self).holds(a) || d.addrs().contains(a)),
            forall|a: Addr| #[trigger]
                old(self).holds(a) ==> !(d.base() <= a.offset < d.base() + d.len()),
            forall|e: DevRange| old(self).has(e) ==> #[trigger] final(self).has(e),
            forall|e: DevRange| #[trigger]
                old(self).has(e) && e.device() != d.device() ==> e.base() + e.len() <= d.base()
                    || d.base() + d.len() <= e.base(),
    {
        let ghost bs = self.blocks@;
        let ghost ls = self.lists@;
        let ghost m = ls[k as int].stack@.len() - 1;
        proof {
            assert(top_ok(ls[k as int]));
            assert(ls[k as int].stack@[m] == i);
            assert(entry_ok(bs, ls, k as int, m));
            assert(link_ok(bs, ls, k as int, m));
        }
        let b = self.blocks[i];
        let l = FreeList {
            host: b.host,
            units: b.units,
            top: b.next,
            stack: Ghost(ls[k as int].stack@.drop_last()),
        };
        self.lists.set(k, l);
        self.blocks.set(i, Block { given: Some(len), next: None, ..b });
        let d = DevRange::new(b.host, b.base, len);
        proof {
            assert(listed(self.blocks@, self.lists@)) by {
                lemma_popped(bs, ls, self.blocks@, self.lists@, k as int, i as int);
            }
            lemma_given(bs, self.blocks@, i as int, d, self.first@ as int, self.next as int);
        }
        d
    }

    /// Give a slot of `len` bytes on row `host` a new block of `units` units, if one is left.
    fn take_new(&mut self, host: u64, len: u64, units: u64) -> (r: Option<DevRange>)
        requires
            old(self).wf(),
            1 <= units,
            len <= units * 256,
            units == units_of(len as nat),
        ensures
            final(self).wf(),
            final(self).span() == old(self).span(),
            r is None ==> *final(self) == *old(self),
            r matches Some(d) ==> {
                &&& d.device() == DeviceId(host as nat)
                &&& d.len() == len
                &&& final(self).gave(d)
                &&& final(self).has(d)
                &&& forall|a: Addr| #[trigger]
                    final(self).holds(a) == (old(self).holds(a) || d.addrs().contains(a))
                &&& forall|a: Addr| #[trigger]
                    old(self).holds(a) ==> !(d.base() <= a.offset < d.base() + d.len())
                &&& forall|e: DevRange| old(self).has(e) ==> #[trigger] final(self).has(e)
                &&& forall|e: DevRange| #[trigger]
                    old(self).has(e) && e.device() != d.device() ==> e.base() + e.len() <= d.base()
                        || d.base() + d.len() <= e.base()
            },
    {
        let rem = self.next % SLOT_ALIGN;
        let pad = if rem == 0 {
            0
        } else {
            SLOT_ALIGN - rem
        };
        let room = self.limit - self.next;
        if pad > room || units > (room - pad) / SLOT_ALIGN {
            return None;
        }
        let base = self.next + pad;
        let ghost bs = self.blocks@;
        let ghost ls = self.lists@;
        self.next = base + units * SLOT_ALIGN;
        self.blocks.push(
            Block { host, base, units, given: Some(len), next: None, at: Ghost((0, 0)) },
        );
        let d = DevRange::new(host, base, len);
        proof {
            let n = bs.len() as int;
            lemma_grown(bs, self.blocks@, ls);
            lemma_given(bs, self.blocks@, n, d, self.first@ as int, self.next as int);
        }
        Some(d)
    }

    /// The block that starts at `base`, if there is one, by binary search.
    fn block_at(&self, base: u64) -> (r: Option<usize>)
        requires
            self.wf(),
        ensures
            r matches Some(i) ==> i < self.blocks@.len() && self.blocks@[i as int].base == base,
            r is None ==> forall|j: int|
                0 <= j < self.blocks@.len() ==> (#[trigger] self.blocks@[j]).base != base,
    {
        let mut lo: usize = 0;
        let mut hi: usize = self.blocks.len();
        while lo < hi
            invariant
                lo <= hi <= self.blocks@.len(),
                self.wf(),
                forall|j: int| 0 <= j < lo ==> (#[trigger] self.blocks@[j]).base < base,
                forall|j: int|
                    hi <= j < self.blocks@.len() ==> (#[trigger] self.blocks@[j]).base > base,
            decreases hi - lo,
        {
            let mid = lo + (hi - lo) / 2;
            let b = self.blocks[mid].base;
            if b == base {
                return Some(mid);
            }
            if b < base {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        None
    }

    /// The free list of row `host` and size `units`, made empty if there is none.
    fn list_of(&mut self, host: u64, units: u64) -> (k: usize)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).first == old(self).first && final(self).next == old(self).next
                && final(self).limit == old(self).limit,
            final(self).blocks@ == old(self).blocks@,
            k < final(self).lists@.len(),
            final(self).lists@[k as int].host == host && final(self).lists@[k as int].units
                == units,
    {
        let mut k: usize = 0;
        while k < self.lists.len()
            invariant
                k <= self.lists@.len(),
                self.wf(),
                *self == *old(self),
            decreases self.lists@.len() - k,
        {
            if self.lists[k].host == host && self.lists[k].units == units {
                return k;
            }
            k += 1;
        }
        let ghost bs = self.blocks@;
        let ghost ls = self.lists@;
        self.lists.push(FreeList { host, units, top: None, stack: Ghost(Seq::empty()) });
        proof {
            let l1 = self.lists@;
            assert forall|x: int| 0 <= x < ls.len() implies l1[x] == ls[x] by {}
            assert forall|x: int, m: int|
                0 <= x < l1.len() && 0 <= m < l1[x].stack@.len() implies entry_ok(bs, l1, x, m)
                && #[trigger] l1[x].stack@[m] >= 0 by {
                assert(entry_ok(bs, ls, x, m) && ls[x].stack@[m] >= 0);
            }
            assert forall|x: int, m: int|
                0 <= x < l1.len() && 0 <= m < l1[x].stack@.len() implies #[trigger] link_ok(
                bs,
                l1,
                x,
                m,
            ) by {
                assert(link_ok(bs, ls, x, m));
            }
        }
        k
    }

    /// Slot `r` gives its block back: the next slot of its row and size takes it. A range that is
    /// no slot's changes nothing. The caller owns the slot, so no submitted work still uses its
    /// bytes: an upload's or a readback's ticket holds its slot until the work is done. So only
    /// `free_slot` calls this, never a `Drop`: a slot lost with a failed call stays given.
    /// `free_slot` skips a slot of another handle, which could have the same row, address and
    /// length as one of this handle's.
    pub fn give_back(&mut self, r: &DevRange)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            final(self).span() == old(self).span(),
            final(self).next() == old(self).next(),
            forall|a: Addr| #[trigger]
                old(self).holds(a) && !r.addrs().contains(a) ==> final(self).holds(a),
            forall|a: Addr| #[trigger] final(self).holds(a) ==> old(self).holds(a),
            forall|e: DevRange| old(self).has(e) ==> #[trigger] final(self).has(e),
            old(self).gave(*r) ==> final(self).free_for(r.device(), r.len()) && forall|a: Addr|
             #[trigger]
                final(self).holds(a) ==> !r.addrs().contains(a),
    {
        let (host, base, len) = (r.device_id(), r.base_addr(), r.length());
        let i = match self.block_at(base) {
            Some(i) => i,
            None => return,
        };
        let b = self.blocks[i];
        let is_slot = match b.given {
            Some(l) => l == len && b.host == host,
            None => false,
        };
        let ghost bs = self.blocks@;
        if !is_slot {
            proof {
                if self.gave(*r) {
                    lemma_slot_by_base(bs, self.first@ as int, self.next as int, i as int, *r);
                }
            }
            return;
        }
        let k = self.list_of(b.host, b.units);
        let ghost ls = self.lists@;
        let top = self.lists[k].top;
        let ghost m = ls[k as int].stack@.len() as int;
        self.lists.set(
            k,
            FreeList {
                host: b.host,
                units: b.units,
                top: Some(i),
                stack: Ghost(ls[k as int].stack@.push(i as int)),
            },
        );
        self.blocks.set(i, Block { given: None, next: top, at: Ghost((k as int, m)), ..b });
        proof {
            assert(listed(self.blocks@, self.lists@)) by {
                lemma_pushed(bs, ls, self.blocks@, self.lists@, k as int, i as int);
            }
            lemma_freed(bs, self.blocks@, i as int, *r, self.first@ as int, self.next as int);
        }
    }
}

/// A new block at the end, given to a slot, is on no list, so the lists stay exact.
proof fn lemma_grown(bs: Seq<Block>, b1: Seq<Block>, ls: Seq<FreeList>)
    requires
        listed(bs, ls),
        b1.len() == bs.len() + 1,
        forall|j: int| 0 <= j < bs.len() ==> b1[j] == bs[j],
        b1[bs.len() as int].given is Some,
    ensures
        listed(b1, ls),
{
    assert forall|x: int, m: int| 0 <= x < ls.len() && 0 <= m < ls[x].stack@.len() implies entry_ok(
        b1,
        ls,
        x,
        m,
    ) && #[trigger] ls[x].stack@[m] >= 0 by {
        assert(entry_ok(bs, ls, x, m));
    }
    assert forall|x: int, m: int|
        0 <= x < ls.len() && 0 <= m < ls[x].stack@.len() implies #[trigger] link_ok(
        b1,
        ls,
        x,
        m,
    ) by {
        assert(entry_ok(bs, ls, x, m) && ls[x].stack@[m] >= 0);
        assert(link_ok(bs, ls, x, m));
    }
}

/// A free block that takes a slot of `len` bytes on row `host` is on a list of that row and size,
/// which has a top.
proof fn lemma_free_is_listed(bs: Seq<Block>, ls: Seq<FreeList>, host: u64, len: nat)
    requires
        listed(bs, ls),
        exists|i: int|
            0 <= i < bs.len() && block_free(#[trigger] bs[i], DeviceId(host as nat), len),
    ensures
        exists|k: int|
            0 <= k < ls.len() && (#[trigger] ls[k]).host == host && ls[k].units == units_of(len)
                && ls[k].top is Some,
{
    let i = choose|i: int|
        0 <= i < bs.len() && block_free(#[trigger] bs[i], DeviceId(host as nat), len);
    let at = bs[i].at@;
    assert(ls[at.0].stack@[at.1] == i);
    assert(entry_ok(bs, ls, at.0, at.1));
    assert(top_ok(ls[at.0]));
}

/// The block that starts where slot `r` does is the slot's.
proof fn lemma_slot_by_base(bs: Seq<Block>, first: int, next: int, i: int, r: DevRange)
    requires
        laid_out(bs, first, next),
        0 <= i < bs.len(),
        bs[i].base == r.base(),
        exists|j: int| 0 <= j < bs.len() && block_gave(#[trigger] bs[j], r),
    ensures
        block_gave(bs[i], r),
{
    let j = choose|j: int| 0 <= j < bs.len() && block_gave(#[trigger] bs[j], r);
    if j != i {
        lemma_two_apart(bs, first, next, i, j);
    }
}

/// Taking the top entry off list `k` and giving its block `i` away keeps the lists exact.
proof fn lemma_popped(
    bs: Seq<Block>,
    ls: Seq<FreeList>,
    b1: Seq<Block>,
    l1: Seq<FreeList>,
    k: int,
    i: int,
)
    requires
        listed(bs, ls),
        0 <= k < ls.len(),
        0 <= i < bs.len(),
        ls[k].top == Some(i as usize),
        i <= usize::MAX,
        l1.len() == ls.len() && b1.len() == bs.len(),
        forall|x: int| 0 <= x < ls.len() && x != k ==> l1[x] == ls[x],
        forall|j: int| 0 <= j < bs.len() && j != i ==> b1[j] == bs[j],
        l1[k].host == ls[k].host && l1[k].units == ls[k].units && l1[k].top == bs[i].next
            && l1[k].stack@ == ls[k].stack@.drop_last(),
        b1[i].given is Some,
    ensures
        listed(b1, l1),
{
    let top = ls[k].stack@.len() - 1;
    assert(top_ok(ls[k]));
    assert(ls[k].stack@[top] == i);
    assert(entry_ok(bs, ls, k, top) && link_ok(bs, ls, k, top));
    assert forall|x: int, m: int| 0 <= x < l1.len() && 0 <= m < l1[x].stack@.len() implies entry_ok(
        b1,
        l1,
        x,
        m,
    ) && #[trigger] l1[x].stack@[m] >= 0 && l1[x].stack@[m] != i by {
        assert(l1[x].stack@[m] == ls[x].stack@[m]);
        assert(entry_ok(bs, ls, x, m) && ls[x].stack@[m] >= 0);
    }
    assert forall|x: int, m: int|
        0 <= x < l1.len() && 0 <= m < l1[x].stack@.len() implies #[trigger] link_ok(
        b1,
        l1,
        x,
        m,
    ) by {
        assert(l1[x].stack@[m] == ls[x].stack@[m] && l1[x].stack@[m] != i && l1[x].stack@[m] >= 0);
        assert(entry_ok(bs, ls, x, m));
        assert(link_ok(bs, ls, x, m));
    }
    assert forall|x: int| 0 <= x < l1.len() implies top_ok(#[trigger] l1[x]) by {
        assert(top_ok(ls[x]));
    }
    assert forall|j: int| 0 <= j < b1.len() && (#[trigger] b1[j]).given is None implies 0
        <= b1[j].at@.0 < l1.len() && 0 <= b1[j].at@.1 < l1[b1[j].at@.0].stack@.len()
        && l1[b1[j].at@.0].stack@[b1[j].at@.1] == j by {
        assert(b1[j] == bs[j]);
    }
}

/// Putting the given block `i` on top of list `k` of its row and size keeps the lists exact.
proof fn lemma_pushed(
    bs: Seq<Block>,
    ls: Seq<FreeList>,
    b1: Seq<Block>,
    l1: Seq<FreeList>,
    k: int,
    i: int,
)
    requires
        listed(bs, ls),
        0 <= k < ls.len(),
        0 <= i < bs.len(),
        i <= usize::MAX,
        bs[i].given is Some,
        l1.len() == ls.len() && b1.len() == bs.len(),
        forall|x: int| 0 <= x < ls.len() && x != k ==> l1[x] == ls[x],
        forall|j: int| 0 <= j < bs.len() && j != i ==> b1[j] == bs[j],
        l1[k].host == ls[k].host && l1[k].units == ls[k].units && l1[k].top == Some(i as usize)
            && l1[k].stack@ == ls[k].stack@.push(i),
        b1[i].host == ls[k].host && b1[i].units == ls[k].units && b1[i].given is None && b1[i].next
            == ls[k].top,
        b1[i].at@ == (k, ls[k].stack@.len() as int),
    ensures
        listed(b1, l1),
{
    let n = ls[k].stack@.len() as int;
    assert(top_ok(ls[k]));
    assert forall|x: int, m: int| 0 <= x < l1.len() && 0 <= m < l1[x].stack@.len() implies entry_ok(
        b1,
        l1,
        x,
        m,
    ) && #[trigger] l1[x].stack@[m] >= 0 by {
        if x != k || m < n {
            assert(l1[x].stack@[m] == ls[x].stack@[m]);
            assert(entry_ok(bs, ls, x, m) && ls[x].stack@[m] >= 0);
        }
    }
    assert forall|x: int, m: int|
        0 <= x < l1.len() && 0 <= m < l1[x].stack@.len() implies #[trigger] link_ok(
        b1,
        l1,
        x,
        m,
    ) by {
        if x != k || m < n {
            assert(l1[x].stack@[m] == ls[x].stack@[m]);
            assert(entry_ok(bs, ls, x, m) && ls[x].stack@[m] >= 0);
            assert(link_ok(bs, ls, x, m));
        }
    }
    assert forall|x: int| 0 <= x < l1.len() implies top_ok(#[trigger] l1[x]) by {
        assert(top_ok(ls[x]));
    }
    assert forall|j: int| 0 <= j < b1.len() && (#[trigger] b1[j]).given is None implies 0
        <= b1[j].at@.0 < l1.len() && 0 <= b1[j].at@.1 < l1[b1[j].at@.0].stack@.len()
        && l1[b1[j].at@.0].stack@[b1[j].at@.1] == j by {
        if j != i {
            assert(b1[j] == bs[j]);
        }
    }
}

/// Block `i` of `b1` is given to slot `d` and was free or absent in `bs`: the held bytes grow by
/// the slot's, which no slot held, and every range that lay in a block still does, apart from the
/// slot if on another row.
proof fn lemma_given(bs: Seq<Block>, b1: Seq<Block>, i: int, d: DevRange, first: int, next: int)
    requires
        0 <= i < b1.len(),
        bs.len() <= b1.len() <= bs.len() + 1,
        i < bs.len() || i == bs.len(),
        b1.len() == bs.len() + 1 ==> i == bs.len(),
        forall|j: int| 0 <= j < bs.len() && j != i ==> b1[j] == bs[j],
        i < bs.len() ==> bs[i].given is None && bs[i].host == b1[i].host && bs[i].base == b1[i].base
            && bs[i].units == b1[i].units,
        laid_out(b1, first, next),
        block_gave(b1[i], d),
    ensures
        forall|a: Addr, j: int|
            0 <= j < b1.len() && #[trigger] block_holds(b1[j], a) ==> d.addrs().contains(a) || j
                < bs.len() && block_holds(bs[j], a),
        forall|a: Addr, j: int|
            0 <= j < bs.len() && #[trigger] block_holds(bs[j], a) ==> block_holds(b1[j], a),
        forall|a: Addr| #[trigger] d.addrs().contains(a) ==> block_holds(b1[i], a),
        forall|a: Addr, j: int|
            0 <= j < bs.len() && #[trigger] block_holds(bs[j], a) ==> !(d.base() <= a.offset
                < d.base() + d.len()),
        block_has(b1[i], d),
        forall|e: DevRange, j: int|
            0 <= j < bs.len() && #[trigger] block_has(bs[j], e) ==> block_has(b1[j], e),
        forall|e: DevRange, j: int|
            0 <= j < bs.len() && #[trigger] block_has(bs[j], e) && e.device() != d.device()
                ==> e.base() + e.len() <= d.base() || d.base() + d.len() <= e.base(),
{
    assert(b1[i].given->0 <= b1[i].units * 256);
    assert forall|a: Addr, j: int| 0 <= j < bs.len() && #[trigger] block_holds(bs[j], a) implies !(
    d.base() <= a.offset < d.base() + d.len()) by {
        assert(j != i && b1[j] == bs[j]);
        assert(b1[j].given->0 <= b1[j].units * 256);
        lemma_two_apart(b1, first, next, i, j);
    }
    assert forall|e: DevRange, j: int|
        0 <= j < bs.len() && #[trigger] block_has(bs[j], e) && e.device()
            != d.device() implies e.base() + e.len() <= d.base() || d.base() + d.len()
        <= e.base() by {
        assert(j != i);
        lemma_two_apart(b1, first, next, i, j);
    }
}

/// Two blocks share no address.
proof fn lemma_two_apart(bs: Seq<Block>, first: int, next: int, i: int, j: int)
    requires
        laid_out(bs, first, next),
        0 <= i < bs.len(),
        0 <= j < bs.len(),
        i != j,
    ensures
        end_of(bs[i]) <= bs[j].base || end_of(bs[j]) <= bs[i].base,
{
    if i < j {
        assert(end_of(bs[i]) <= bs[j].base);
    } else {
        assert(end_of(bs[j]) <= bs[i].base);
    }
}

/// Block `i` of `bs`, slot `r`'s, is free in `b1`: only the slot's bytes stop being held, and all
/// of them do.
proof fn lemma_freed(bs: Seq<Block>, b1: Seq<Block>, i: int, r: DevRange, first: int, next: int)
    requires
        0 <= i < bs.len(),
        b1.len() == bs.len(),
        forall|j: int| 0 <= j < bs.len() && j != i ==> b1[j] == bs[j],
        b1[i].given is None && bs[i].host == b1[i].host && bs[i].base == b1[i].base && bs[i].units
            == b1[i].units,
        laid_out(bs, first, next),
        block_gave(bs[i], r),
    ensures
        forall|a: Addr, j: int|
            0 <= j < bs.len() && #[trigger] block_holds(bs[j], a) && !r.addrs().contains(a)
                ==> block_holds(b1[j], a),
        forall|a: Addr, j: int|
            0 <= j < bs.len() && #[trigger] block_holds(b1[j], a) ==> block_holds(bs[j], a)
                && !r.addrs().contains(a),
        forall|e: DevRange, j: int|
            0 <= j < bs.len() && #[trigger] block_has(bs[j], e) ==> block_has(b1[j], e),
{
    assert forall|a: Addr, j: int|
        0 <= j < bs.len() && #[trigger] block_holds(b1[j], a) implies block_holds(bs[j], a)
        && !r.addrs().contains(a) by {
        assert(j != i);
        assert(bs[j].given->0 <= bs[j].units * 256 && bs[i].given->0 <= bs[i].units * 256);
        lemma_two_apart(bs, first, next, i, j);
    }
}

} // verus!
