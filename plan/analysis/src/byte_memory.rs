//! Known bytes at device addresses ([`ByteMemory`]): what a caller filled or read back, as the
//! memory an event starts from. [`ByteMemory::put`] adds bytes no region has yet;
//! [`ByteMemory::replace`] also overwrites. coral-tester-facts' `ints_ok` and the affine evaluator
//! read index words from it, so no caller supplies a reader of its own.
//!
//! `mem()` knows the given bytes only; the device's memory has more. A fact `ints_ok` proves of
//! `mem()` holds of the device's memory by coral-tester-facts'
//! `known_bytes::lemma_ints_hold_extend`, given one premise no proof here can supply: **the bytes
//! in a `ByteMemory` are the device's bytes at those addresses**, as uploaded or as read back. On a
//! GPU that rests on the vendor's copies (assumptions `hip-vendor` and `cuda-vendor` of
//! `trust/assumptions`); that the filler passes the bytes it copied is the filler's to ensure.
use crate::args::DeviceAddr;
use coral_spec::model::value::WordKindData;
#[cfg(verus_keep_ghost)]
use coral_spec::optimization::rewrite::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;
use vstd::view::View as _;
use coral_plan_ir::data::kind_width;
// the trait behind `@`, which `execution::memory::View` hides

verus! {

/// Bytes from one address on.
#[derive(Debug, PartialEq, Eq)]
pub struct Region {
    /// The first byte's address.
    pub at: DeviceAddr,
    /// The bytes.
    pub bytes: Vec<u8>,
}

/// Known bytes. Where two regions overlap, the later one counts.
#[derive(Debug, PartialEq, Eq)]
pub struct ByteMemory {
    regions: Vec<Region>,
}

/// Region `r` has the byte at `x`.
spec fn covers(r: Region, x: Addr) -> bool {
    x.device.0 == r.at.device && r.at.offset <= x.offset < r.at.offset + r.bytes@.len()
}

/// The byte at `x` in the last of the first `n` regions that has it.
spec fn byte_in(rs: Seq<Region>, x: Addr, n: nat) -> Option<u8>
    decreases n,
{
    if n == 0 {
        None
    } else if covers(rs[n - 1], x) {
        Some(rs[n - 1].bytes@[x.offset - rs[n - 1].at.offset])
    } else {
        byte_in(rs, x, (n - 1) as nat)
    }
}

/// The bytes of `byte_in` depend on the first `n` regions only.
proof fn lemma_byte_in_prefix(rs: Seq<Region>, r: Region, x: Addr, n: nat)
    requires
        n <= rs.len(),
    ensures
        byte_in(rs.push(r), x, n) == byte_in(rs, x, n),
    decreases n,
{
    if n > 0 {
        lemma_byte_in_prefix(rs, r, x, (n - 1) as nat);
    }
}

/// No region has the byte: it is not known.
proof fn lemma_byte_in_none(rs: Seq<Region>, x: Addr, n: nat)
    requires
        n <= rs.len(),
        forall|i: int| 0 <= i < n ==> !(#[trigger] covers(rs[i], x)),
    ensures
        byte_in(rs, x, n) is None,
    decreases n,
{
    if n > 0 {
        assert(!covers(rs[n - 1], x));
        lemma_byte_in_none(rs, x, (n - 1) as nat);
    }
}

impl ByteMemory {
    /// The known bytes; every other byte is uninitialized.
    pub closed spec fn mem(&self) -> Mem {
        let rs = self.regions@;
        Mem {
            bytes: IMap::new(
                |x: Addr| byte_in(rs, x, rs.len()) is Some,
                |x: Addr| byte_in(rs, x, rs.len())->Some_0,
            ),
        }
    }

    /// No byte is known.
    pub fn empty() -> (r: ByteMemory)
        ensures
            r.mem().bytes == IMap::<Addr, u8>::empty(),
    {
        let r = ByteMemory { regions: Vec::new() };
        assert(r.mem().bytes =~= IMap::<Addr, u8>::empty());
        r
    }

    /// The bytes from `at` on become `bytes`; every other byte keeps what it was.
    pub fn replace(&mut self, at: DeviceAddr, bytes: Vec<u8>)
        ensures
            forall|x: Addr|
                #![trigger final(self).mem().bytes.contains_key(x)]
                #![trigger final(self).mem().bytes[x]]
                if x.device.0 == at.device && at.offset <= x.offset < at.offset + bytes@.len() {
                    final(self).mem().bytes.contains_key(x) && final(self).mem().bytes[x]
                        == bytes@[x.offset - at.offset]
                } else {
                    final(self).mem().bytes.contains_key(x) == old(self).mem().bytes.contains_key(x)
                        && (old(self).mem().bytes.contains_key(x) ==> final(self).mem().bytes[x]
                        == old(self).mem().bytes[x])
                },
    {
        let r = Region { at, bytes };
        let ghost rs = self.regions@;
        self.regions.push(r);
        proof {
            assert forall|x: Addr| byte_in(rs.push(r), x, rs.len()) == byte_in(rs, x, rs.len()) by {
                lemma_byte_in_prefix(rs, r, x, rs.len());
            }
        }
    }

    /// Adds bytes from `at` on. `false`, and nothing changes: one of them is known already, or
    /// their end leaves `u64`.
    pub fn put(&mut self, at: DeviceAddr, bytes: Vec<u8>) -> (ok: bool)
        ensures
            !ok ==> *final(self) == *old(self),
            ok ==> forall|x: Addr|
                #![trigger final(self).mem().bytes.contains_key(x)]
                #![trigger final(self).mem().bytes[x]]
                if x.device.0 == at.device && at.offset <= x.offset < at.offset + bytes@.len() {
                    !old(self).mem().bytes.contains_key(x) && final(self).mem().bytes.contains_key(
                        x,
                    ) && final(self).mem().bytes[x] == bytes@[x.offset - at.offset]
                } else {
                    final(self).mem().bytes.contains_key(x) == old(self).mem().bytes.contains_key(x)
                        && (old(self).mem().bytes.contains_key(x) ==> final(self).mem().bytes[x]
                        == old(self).mem().bytes[x])
                },
    {
        let len = bytes.len() as u64;
        if at.offset > u64::MAX - len {
            return false;
        }
        let mut n: usize = 0;
        while n < self.regions.len()
            invariant
                n <= self.regions@.len(),
                len == bytes@.len(),
                self.regions@ == old(self).regions@,
                *self == *old(self),
                forall|i: int, x: Addr|
                    0 <= i < n && x.device.0 == at.device && at.offset <= x.offset < at.offset + len
                        ==> !(#[trigger] covers(self.regions@[i], x)),
            decreases self.regions@.len() - n,
        {
            let r = &self.regions[n];
            let apart = r.at.device != at.device || (if r.at.offset >= at.offset {
                r.at.offset - at.offset >= len
            } else {
                at.offset - r.at.offset >= r.bytes.len() as u64
            });
            if !apart {
                return false;
            }
            n += 1;
        }
        proof {
            assert forall|x: Addr|
                x.device.0 == at.device && at.offset <= x.offset < at.offset + len implies byte_in(
                self.regions@,
                x,
                self.regions@.len(),
            ) is None by {
                lemma_byte_in_none(self.regions@, x, self.regions@.len());
            }
        }
        self.replace(at, bytes);
        true
    }

    /// The byte at an address, if it is known.
    pub fn byte(&self, at: DeviceAddr) -> (r: Option<u8>)
        ensures
            r is Some <==> self.mem().bytes.contains_key(at.den()),
            r matches Some(b) ==> self.mem().bytes[at.den()] == b,
    {
        let mut n: usize = self.regions.len();
        while n > 0
            invariant
                n <= self.regions@.len(),
                byte_in(self.regions@, at.den(), n as nat) == byte_in(
                    self.regions@,
                    at.den(),
                    self.regions@.len(),
                ),
            decreases n,
        {
            let r = &self.regions[n - 1];
            if r.at.device == at.device && r.at.offset <= at.offset {
                let k = at.offset - r.at.offset;
                if k < r.bytes.len() as u64 {
                    assert(covers(self.regions@[n - 1], at.den()));
                    return Some(r.bytes[k as usize]);
                }
            }
            assert(!covers(self.regions@[n - 1], at.den()));
            n -= 1;
        }
        None
    }

    /// Where the `w` bytes at `at` lie in one region: they are `regions[r.0].bytes` from `r.1` on,
    /// and no later region has one of them. `None`: the newest region that touches them does not
    /// have them all, or no region does.
    fn whole(&self, at: DeviceAddr, w: u64) -> (r: Option<(usize, usize)>)
        ensures
            r matches Some((n, k)) ==> n < self.regions@.len() && k + w
                <= self.regions@[n as int].bytes@.len() && forall|i: int|
                0 <= i < w ==> byte_in(
                    self.regions@,
                    #[trigger] addr_plus(at.den(), i),
                    self.regions@.len(),
                ) == Some(self.regions@[n as int].bytes@[k + i]),
    {
        let mut n: usize = self.regions.len();
        while n > 0
            invariant
                n <= self.regions@.len(),
                forall|i: int|
                    0 <= i < w ==> byte_in(
                        self.regions@,
                        #[trigger] addr_plus(at.den(), i),
                        n as nat,
                    ) == byte_in(self.regions@, addr_plus(at.den(), i), self.regions@.len()),
            decreases n,
        {
            let r = &self.regions[n - 1];
            if r.at.device == at.device {
                let len = r.bytes.len() as u64;
                if r.at.offset <= at.offset {
                    let k = at.offset - r.at.offset;
                    if k < len {
                        return if w <= len - k {
                            Some((n - 1, k as usize))
                        } else {
                            None
                        };
                    }
                } else if r.at.offset - at.offset < w {
                    return None;
                }
            }
            n -= 1;
        }
        None
    }

    /// The integer of kind `kind` at `at`. `None`: a byte of it is not known, or the value leaves
    /// `i64`. A word that lies in one region is decoded in place; any other is put together from
    /// its bytes.
    pub fn word(&self, at: DeviceAddr, kind: WordKindData) -> (v: Option<i64>)
        ensures
            v matches Some(n) ==> read_bytes(
                self.mem(),
                at.den(),
                word_width(kind.den()),
            ) matches Some(bs) && n as int == decode_word(kind.den(), bs),
    {
        let w = kind_width(&kind);
        if at.offset > u64::MAX - w {
            return None;
        }
        if let Some((n, k)) = self.whole(at, w) {
            let b = self.regions[n].bytes.as_slice();
            proof {
                lemma_read(self.mem(), at.den(), b@.subrange(k as int, k + w));
            }
            return decode(kind, b, k);
        }
        let mut b: Vec<u8> = Vec::new();
        let mut k: u64 = 0;
        while k < w
            invariant
                k <= w <= 8,
                at.offset + w <= u64::MAX,
                b@.len() == k,
                forall|i: int|
                    #![trigger b@[i]]
                    #![trigger addr_plus(at.den(), i)]
                    0 <= i < k ==> self.mem().bytes.contains_key(addr_plus(at.den(), i))
                        && self.mem().bytes[addr_plus(at.den(), i)] == b@[i],
            decreases w - k,
        {
            let x = DeviceAddr { device: at.device, offset: at.offset + k };
            assert(x.den() == addr_plus(at.den(), k as int));
            match self.byte(x) {
                Some(y) => b.push(y),
                None => return None,
            }
            k += 1;
        }
        proof {
            lemma_read(self.mem(), at.den(), b@);
            assert(b@.subrange(0, w as int) =~= b@);
        }
        decode(kind, b.as_slice(), 0)
    }
}

/// `read_bytes` gives the bytes `bs` when the memory has each of them.
proof fn lemma_read(m: Mem, at: Addr, bs: Seq<u8>)
    requires
        forall|i: int|
            0 <= i < bs.len() ==> m.bytes.contains_key(#[trigger] addr_plus(at, i))
                && m.bytes[addr_plus(at, i)] == bs[i],
    ensures
        read_bytes(m, at, bs.len()) == Some(bs),
{
    reveal(read_bytes);
    assert(Seq::new(bs.len(), |i: int| m.bytes[addr_plus(at, i)]) =~= bs);
}

/// The integer of kind `kind` that the bytes of `b` from `k` on encode. `None`: it leaves `i64`.
fn decode(kind: WordKindData, b: &[u8], k: usize) -> (v: Option<i64>)
    requires
        k + word_width(kind.den()) <= b@.len(),
    ensures
        v matches Some(n) ==> n as int == decode_word(
            kind.den(),
            b@.subrange(k as int, k + word_width(kind.den())),
        ),
{
    proof {
        reveal(decode_word);
    }
    match kind {
        WordKindData::U8 => Some(b[k] as i64),
        WordKindData::U32 => Some(low_u32(b, k) as i64),
        WordKindData::I32 => {
            let v = low_u32(b, k) as i64;
            Some(
                if v >= 2147483648 {
                    v - 4294967296
                } else {
                    v
                },
            )
        },
        WordKindData::U64 | WordKindData::I64 => {
            assert(k + 8 <= b.len());
            let (lo, hi) = (low_u32(b, k) as i64, low_u32(b, k + 4) as i64);
            let ghost s = b@.subrange(k as int, k + 8);
            assert(s.subrange(0, 4) =~= b@.subrange(k as int, k + 4) && s.subrange(4, 8)
                =~= b@.subrange(k + 4, k + 8));
            if hi < 2147483648 {
                Some(lo + 4294967296 * hi)
            } else if let WordKindData::I64 = kind {
                Some(lo + 4294967296 * (hi - 4294967296))
            } else {
                None
            }
        },
    }
}

/// The little-endian integer of the four bytes from `i` on.
fn low_u32(b: &[u8], i: usize) -> (r: u64)
    requires
        i + 4 <= b@.len(),
    ensures
        r as int == le_u32(b@.subrange(i as int, i + 4)),
        r < 4294967296,
{
    b[i] as u64 + 256 * b[i + 1] as u64 + 65536 * b[i + 2] as u64 + 16777216 * b[i + 3] as u64
}

} // verus!
