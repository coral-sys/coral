//! The simulator's memory: blocks of bytes, each at an address that is a multiple of 256, with at
//! least one address that no block has between any two. So a pointer that runs past its block never
//! reaches another one: it is inside none.
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::lemma_mod_multiples_basic;
use vstd::prelude::*;
use vstd::slice::{slice_subrange, slice_to_vec};

verus! {

/// The most bytes that one block has.
pub const LARGEST: u64 = 0x100_0000;

/// No block starts above this page. A page is 256 addresses.
const LAST_PAGE: u64 = 0x100_0000_0000;

/// One block: the page it starts at, and its bytes.
struct Block {
    page: u64,
    bytes: Vec<u8>,
}

/// The memory: its blocks, in the order they were given, and the first page that is free.
pub struct Memory {
    blocks: Vec<Block>,
    next: u64,
}

/// The addresses `[a, a + n)` are all in block `i` of `s`, a list of first addresses and bytes.
pub open spec fn inside(s: Seq<(int, Seq<u8>)>, i: int, a: int, n: int) -> bool {
    0 <= i < s.len() && s[i].0 <= a && a + n <= s[i].0 + s[i].1.len()
}

/// The addresses `[a, a + n)` meet no block of `s`, and an address lies between them and each.
pub open spec fn apart(s: Seq<(int, Seq<u8>)>, a: int, n: int) -> bool {
    forall|i: int| 0 <= i < s.len() ==> (#[trigger] s[i]).0 + s[i].1.len() < a || a + n < s[i].0
}

/// The bytes `was` once `b` is stored from place `off` on: no other byte changes.
pub open spec fn stored(was: Seq<u8>, off: int, b: Seq<u8>) -> Seq<u8> {
    Seq::new(
        was.len(),
        |k: int|
            if off <= k < off + b.len() {
                b[k - off]
            } else {
                was[k]
            },
    )
}

/// `n` zeros.
pub open spec fn zeros(n: nat) -> Seq<u8> {
    Seq::new(n, |k: int| 0u8)
}

impl Memory {
    /// Every block ends below the first free page. The fields are private and each function here
    /// keeps it, so it holds of every memory.
    pub closed spec fn wf(&self) -> bool {
        &&& self.next <= 2 * LAST_PAGE
        &&& forall|i: int|
            0 <= i < self.blocks@.len() ==> (#[trigger] self.blocks@[i]).page * 256
                + self.blocks@[i].bytes@.len() < self.next * 256
    }

    /// The blocks: the first address and the bytes of each.
    pub closed spec fn view(&self) -> Seq<(int, Seq<u8>)> {
        Seq::new(self.blocks@.len(), |i: int| (self.blocks@[i].page * 256, self.blocks@[i].bytes@))
    }

    /// No block yet. No block is ever at address 0.
    pub fn empty() -> (m: Memory)
        ensures
            m.wf(),
            m@.len() == 0,
    {
        Memory { blocks: Vec::new(), next: 16 }
    }

    /// One more block, of `n` zeros: the address of its first byte. `None`: `n` is above
    /// [`LARGEST`], or the addresses are used up. Then nothing changed.
    pub fn alloc(&mut self, n: u64) -> (r: Option<u64>)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            r is None ==> final(self)@ == old(self)@,
            r matches Some(a) ==> a as int % 256 == 0 && apart(old(self)@, a as int, n as int)
                && final(self)@ == old(self)@.push((a as int, zeros(n as nat))),
    {
        if n > LARGEST || self.next > LAST_PAGE {
            return None;
        }
        let page = self.next;
        let len = n as usize;
        let mut bytes: Vec<u8> = Vec::new();
        while bytes.len() < len
            invariant
                bytes@.len() <= len,
                bytes@ =~= zeros(bytes@.len()),
            decreases len - bytes@.len(),
        {
            bytes.push(0);
        }
        self.blocks.push(Block { page, bytes });
        self.next = page + n / 256 + 1;
        proof {
            lemma_mod_multiples_basic(page as int, 256);
            let was = old(self);
            assert forall|i: int| 0 <= i < self.blocks@.len() implies (
            #[trigger] self.blocks@[i]).page * 256 + self.blocks@[i].bytes@.len() < self.next
                * 256 by {
                if i < was.blocks@.len() {
                    assert(self.blocks@[i] == was.blocks@[i]);
                }
            }
            assert(self@ =~= was@.push((page * 256, zeros(n as nat))));
            assert forall|i: int| 0 <= i < was@.len() implies (#[trigger] was@[i]).0
                + was@[i].1.len() < page * 256 by {
                assert(was.blocks@[i].page * 256 + was.blocks@[i].bytes@.len() < was.next * 256);
            }
        }
        Some(page * 256)
    }

    /// The block that `[a, a + n)` is inside.
    fn find(&self, a: u64, n: usize) -> (r: Option<usize>)
        requires
            self.wf(),
        ensures
            r matches Some(i) ==> inside(self@, i as int, a as int, n as int),
            r is None ==> forall|i: int| !#[trigger] inside(self@, i, a as int, n as int),
    {
        let mut i: usize = 0;
        while i < self.blocks.len()
            invariant
                i <= self.blocks@.len(),
                self.wf(),
                forall|j: int| j < i ==> !#[trigger] inside(self@, j, a as int, n as int),
            decreases self.blocks@.len() - i,
        {
            proof {
                assert(self.blocks@[i as int].page * 256 + self.blocks@[i as int].bytes@.len()
                    < self.next * 256);
                assert(self@[i as int] == (
                    self.blocks@[i as int].page * 256,
                    self.blocks@[i as int].bytes@,
                ));
            }
            let first = self.blocks[i].page * 256;
            let len = self.blocks[i].bytes.len() as u64;
            if a >= first && a - first <= len && n as u64 <= len - (a - first) {
                return Some(i);
            }
            i += 1;
        }
        None
    }

    /// Whether one block holds `[a, a + n)`.
    pub fn has(&self, a: u64, n: usize) -> (r: bool)
        requires
            self.wf(),
        ensures
            r == (exists|i: int| #[trigger] inside(self@, i, a as int, n as int)),
    {
        self.find(a, n).is_some()
    }

    /// The `n` bytes from address `a` on. `None`: no block holds them all.
    pub fn read(&self, a: u64, n: usize) -> (r: Option<Vec<u8>>)
        requires
            self.wf(),
        ensures
            r is None ==> forall|i: int| !#[trigger] inside(self@, i, a as int, n as int),
            r matches Some(v) ==> exists|i: int| #[trigger]
                inside(self@, i, a as int, n as int) && v@ == self@[i].1.subrange(
                    a - self@[i].0,
                    a - self@[i].0 + n,
                ),
    {
        let i = self.find(a, n)?;
        proof {
            assert(self@[i as int] == (
                self.blocks@[i as int].page * 256,
                self.blocks@[i as int].bytes@,
            ));
            assert(self.blocks@[i as int].page * 256 + self.blocks@[i as int].bytes@.len()
                < self.next * 256);
        }
        // A block's length is a `usize`, so each place in it is one.
        let len = self.blocks[i].bytes.len();
        assert(a - self.blocks@[i as int].page * 256 + n <= len);
        let off = (a - self.blocks[i].page * 256) as usize;
        let part = slice_subrange(self.blocks[i].bytes.as_slice(), off, off + n);
        let v = slice_to_vec(part);
        assert(inside(self@, i as int, a as int, n as int));
        Some(v)
    }

    /// Stores `b` from address `a` on. `false`: no block holds all of it, and nothing changed.
    #[allow(clippy::manual_range_contains, reason = "Verus states the bounds as comparisons")]
    pub fn write(&mut self, a: u64, b: &[u8]) -> (r: bool)
        requires
            old(self).wf(),
        ensures
            final(self).wf(),
            !r ==> final(self)@ == old(self)@ && forall|i: int|
                !#[trigger] inside(old(self)@, i, a as int, b@.len() as int),
            r ==> exists|i: int| #[trigger]
                inside(old(self)@, i, a as int, b@.len() as int) && final(self)@ == old(
                    self,
                )@.update(i, (old(self)@[i].0, stored(old(self)@[i].1, a - old(self)@[i].0, b@))),
    {
        let i = match self.find(a, b.len()) {
            Some(i) => i,
            None => return false,
        };
        proof {
            assert(self@[i as int] == (
                self.blocks@[i as int].page * 256,
                self.blocks@[i as int].bytes@,
            ));
            assert(self.blocks@[i as int].page * 256 + self.blocks@[i as int].bytes@.len()
                < self.next * 256);
        }
        let page = self.blocks[i].page;
        let off = (a - page * 256) as usize;
        let len = self.blocks[i].bytes.len();
        let end = off + b.len();
        let ghost want = stored(self.blocks@[i as int].bytes@, off as int, b@);
        let mut bytes: Vec<u8> = Vec::new();
        let mut k: usize = 0;
        while k < len
            invariant
                *self == *old(self),
                i < self.blocks@.len(),
                len == self.blocks@[i as int].bytes@.len(),
                end == off + b@.len(),
                k <= len,
                want == stored(self.blocks@[i as int].bytes@, off as int, b@),
                bytes@.len() == k,
                forall|j: int| 0 <= j < k ==> #[trigger] bytes@[j] == want[j],
            decreases len - k,
        {
            if off <= k && k < end {
                bytes.push(b[k - off]);
            } else {
                bytes.push(self.blocks[i].bytes[k]);
            }
            k += 1;
        }
        let ghost now = bytes@;
        self.blocks.set(i, Block { page, bytes });
        proof {
            let was = old(self);
            assert(now =~= want);
            assert(inside(was@, i as int, a as int, b@.len() as int));
            assert forall|j: int| 0 <= j < self.blocks@.len() implies (
            #[trigger] self.blocks@[j]).page * 256 + self.blocks@[j].bytes@.len() < self.next
                * 256 by {
                assert(was.blocks@[j].page * 256 + was.blocks@[j].bytes@.len() < was.next * 256);
            }
            assert(self@ =~= was@.update(
                i as int,
                (was@[i as int].0, stored(was@[i as int].1, a - was@[i as int].0, b@)),
            ));
        }
        true
    }
}

} // verus!
