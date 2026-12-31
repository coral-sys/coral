//! **The arguments of one launch**, as a driver takes them: what is pushed is what a kernel gets,
//! in its order. A list is a sequence of arguments ([`KernelArgs`]), each with its bytes and its
//! kind; a push appends one, or refuses and changes nothing.
//!
//! How they lie: one heap block of 64 words, one for each argument, so the table that a driver
//! reads can point into it. A number stands in the low bytes of its word. A struct stands beside
//! it, in units of 128 bytes that begin at multiples of 128 ([`Blob`]). Building that table is the
//! runtime's, in plain code, from [`KernelArgs::words`] and [`KernelArgs::blobs`].
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// Most arguments one launch takes.
pub const MAX_KERNEL_ARGS: usize = 64;

/// The bytes of a unit of a struct's storage, and what it is aligned to: what a `CUtensorMap` in it
/// asks for.
const UNIT: usize = 128;

/// What an argument was pushed as.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PushedAs {
    /// A device address.
    Address,
    /// A number of 8 bytes, a null among them.
    Word,
    /// A number of fewer bytes.
    Short,
    /// A struct, passed by value.
    Struct,
}

/// One argument of a launch.
pub ghost struct Arg {
    /// What it was pushed as.
    pub kind: PushedAs,
    /// Its bytes, as the kernel gets them.
    pub bytes: Seq<u8>,
}

/// The `n` low bytes of `v`, the lowest first.
pub closed spec fn low_bytes(v: u64, n: int) -> Seq<u8> {
    Seq::new(n as nat, |i: int| (v >> ((8 * i) as u64)) as u8)
}

/// The argument that a number of `width` bytes is.
pub closed spec fn number(v: u64, width: u8) -> Arg {
    Arg {
        kind: if width == 8 {
            PushedAs::Word
        } else {
            PushedAs::Short
        },
        bytes: low_bytes(v, width as int),
    }
}

/// The argument that a device address is.
pub closed spec fn address(v: u64) -> Arg {
    Arg { kind: PushedAs::Address, bytes: low_bytes(v, 8) }
}

/// The bytes of `args`, one argument behind the other.
pub closed spec fn joined(args: Seq<Arg>) -> Seq<u8>
    decreases args.len(),
{
    if args.len() == 0 {
        Seq::empty()
    } else {
        joined(args.drop_last()) + args.last().bytes
    }
}

/// Bit `i` of `m`.
pub closed spec fn bit(m: u64, i: int) -> bool {
    0 <= i < 64 && (m >> (i as u64)) & 1 == 1
}

/// Zero has no bit.
proof fn lemma_no_bit()
    ensures
        forall|i: int| !#[trigger] bit(0u64, i),
{
    assert forall|i: int| !#[trigger] bit(0u64, i) by {
        let k = i as u64;
        if 0 <= i < 64 {
            assert((0u64 >> k) & 1 == 0) by (bit_vector)
                requires
                    k < 64,
            ;
        }
    }
}

/// `m` with bit `at` set, where `on`.
fn with_bit(m: u64, at: usize, on: bool) -> (r: u64)
    requires
        at < 64,
    ensures
        forall|i: int| #[trigger] bit(r, i) == (bit(m, i) || (on && i == at)),
{
    if !on {
        return m;
    }
    let a = at as u64;
    let r = m | (1u64 << a);
    proof {
        assert forall|i: int| #[trigger] bit(r, i) == (bit(m, i) || i == at) by {
            if 0 <= i < 64 {
                let k = i as u64;
                assert(((m | (1u64 << a)) >> k) & 1 == 1 <==> ((m >> k) & 1 == 1 || k == a))
                    by (bit_vector)
                    requires
                        k < 64,
                        a < 64,
                ;
            }
        }
    }
    r
}

/// 128 bytes that begin at a multiple of 128.
#[repr(C, align(128))]
#[derive(Clone, Copy)]
pub struct Aligned128 {
    bytes: [u8; 128],
}

/// `units` begin with `bytes`: byte `j` is byte `j % 128` of unit `j / 128`.
pub closed spec fn lie_in(bytes: Seq<u8>, units: Seq<Aligned128>) -> bool {
    &&& bytes.len() <= units.len() * 128
    &&& forall|j: int|
        0 <= j < bytes.len() ==> units[j / 128].bytes@[j % 128] == #[trigger] bytes[j]
}

/// `bytes`, copied into units.
fn laid_out(bytes: &[u8]) -> (units: Vec<Aligned128>)
    ensures
        lie_in(bytes@, units@),
{
    let n = bytes.len();
    let mut units: Vec<Aligned128> = Vec::with_capacity(n / UNIT + 1);
    let mut at: usize = 0;
    while at < n
        invariant
            n == bytes@.len(),
            at <= n,
            at == n || at == units@.len() * 128,
            at <= units@.len() * 128,
            forall|j: int| 0 <= j < at ==> units@[j / 128].bytes@[j % 128] == #[trigger] bytes@[j],
        decreases n - at,
    {
        let m = if n - at < UNIT {
            n - at
        } else {
            UNIT
        };
        let part = slice_subrange(bytes, at, at + m);
        let mut unit = Aligned128 { bytes: [0;128] };
        let mut j: usize = 0;
        while j < m
            invariant
                j <= m <= 128,
                m == part@.len(),
                forall|k: int| 0 <= k < j ==> #[trigger] unit.bytes@[k] == part@[k],
            decreases m - j,
        {
            unit.bytes[j] = part[j];
            j += 1;
        }
        let ghost was = units@;
        units.push(unit);
        proof {
            assert forall|j: int| 0 <= j < at + m implies units@[j / 128].bytes@[j % 128]
                == #[trigger] bytes@[j] by {
                if j < at {
                    assert(units@[j / 128] == was[j / 128]);
                } else {
                    assert(j / 128 == was.len() && j % 128 == j - at);
                    assert(part@[j - at] == bytes@[j]);
                }
            }
        }
        at += m;
    }
    units
}

/// **A struct among a launch's arguments**: its place, its bytes, and the same bytes in units of
/// 128 that begin at multiples of 128, so that a field that asks for 64 or 128 is aligned there as
/// it is on the GPU.
pub struct Blob {
    slot: usize,
    bytes: Vec<u8>,
    units: Vec<Aligned128>,
}

impl Blob {
    /// Its place among the arguments.
    pub closed spec fn at(self) -> int {
        self.slot as int
    }

    /// Its bytes.
    pub closed spec fn data(self) -> Seq<u8> {
        self.bytes@
    }

    /// The same.
    pub fn slot(&self) -> (r: usize)
        ensures
            r == self.at(),
    {
        self.slot
    }

    /// The same.
    pub fn bytes(&self) -> (r: &[u8])
        ensures
            r@ == self.data(),
    {
        self.bytes.as_slice()
    }

    /// Its bytes as the table points at them.
    pub fn units(&self) -> (r: &[Aligned128])
        ensures
            self.is_laid() ==> lie_in(self.data(), r@),
    {
        self.units.as_slice()
    }

    /// Its units have its bytes.
    pub closed spec fn is_laid(self) -> bool {
        lie_in(self.bytes@, self.units@)
    }
}

/// `blobs` are the structs among `args`: in their order, each with its bytes, and none left out.
#[verifier::opaque]
pub closed spec fn structs_of(args: Seq<Arg>, blobs: Seq<Blob>) -> bool {
    &&& forall|k: int|
        0 <= k < blobs.len() ==> {
            let b = #[trigger] blobs[k];
            &&& b.is_laid() && 0 <= b.at() < args.len()
            &&& args[b.at()] == Arg { kind: PushedAs::Struct, bytes: b.data() }
        }
    &&& forall|j: int, k: int|
        0 <= j < k < blobs.len() ==> (#[trigger] blobs[j]).at() < (#[trigger] blobs[k]).at()
    &&& forall|i: int|
        0 <= i < args.len() && (#[trigger] args[i]).kind is Struct ==> exists|k: int|
            0 <= k < blobs.len() && (#[trigger] blobs[k]).at() == i
}

/// What the arguments stand in.
struct Slots {
    /// Word `i`: argument `i` where it is a number or an address.
    words: [u64; 64],
    /// The bytes of argument `i`.
    sizes: [u32; 64],
    len: usize,
    /// Bit `i`: argument `i` is an address.
    addresses: u64,
    /// Bit `i`: argument `i` is a number of 8 bytes or an address.
    wide: u64,
    blobs: Vec<Blob>,
    args: Ghost<Seq<Arg>>,
}

impl Slots {
    /// Argument `i` stands as it was pushed.
    spec fn stands(self, i: int) -> bool {
        let a = self.args@[i];
        &&& a.bytes.len() == self.sizes@[i]
        &&& bit(self.addresses, i) == (a.kind is Address)
        &&& bit(self.wide, i) == (a.kind is Address || a.kind is Word)
        &&& !(a.kind is Struct) ==> 1 <= a.bytes.len() <= 8 && a.bytes == low_bytes(
            self.words@[i],
            a.bytes.len() as int,
        )
    }

    spec fn wf(self) -> bool {
        &&& self.args@.len() == self.len <= 64
        &&& forall|i: int| 0 <= i < self.len ==> #[trigger] self.stands(i)
        &&& forall|i: int|
            self.len <= i ==> !#[trigger] bit(self.addresses, i) && !bit(self.wide, i)
        &&& structs_of(self.args@, self.blobs@)
    }

    fn new() -> (s: Box<Slots>)
        ensures
            s.wf() && s.args@ == Seq::<Arg>::empty(),
    {
        proof {
            lemma_no_bit();
            reveal(structs_of);
        }
        Box::new(
            Slots {
                words: [0;64],
                sizes: [0;64],
                len: 0,
                addresses: 0,
                wide: 0,
                blobs: Vec::new(),
                args: Ghost(Seq::empty()),
            },
        )
    }

    /// Takes all arguments out.
    fn empty(&mut self)
        ensures
            final(self).wf() && final(self).args@ == Seq::<Arg>::empty(),
    {
        self.blobs.clear();
        self.len = 0;
        self.addresses = 0;
        self.wide = 0;
        self.args = Ghost(Seq::empty());
        proof {
            lemma_no_bit();
            reveal(structs_of);
        }
    }

    /// Appends the argument `a`, which `word` holds where it is no struct.
    fn push(&mut self, word: u64, size: u32, address: bool, wide: bool, a: Ghost<Arg>)
        requires
            old(self).len < 64,
            old(self).args@.len() == old(self).len,
            forall|i: int| 0 <= i < old(self).len ==> #[trigger] old(self).stands(i),
            forall|i: int|
                old(self).len <= i ==> !#[trigger] bit(old(self).addresses, i) && !bit(
                    old(self).wide,
                    i,
                ),
            structs_of(old(self).args@.push(a@), old(self).blobs@),
            a@.bytes.len() == size,
            address == (a@.kind is Address) && wide == (a@.kind is Address || a@.kind is Word),
            !(a@.kind is Struct) ==> 1 <= size <= 8 && a@.bytes == low_bytes(word, size as int),
        ensures
            final(self).wf() && final(self).args@ == old(self).args@.push(a@),
    {
        let at = self.len;
        self.words[at] = word;
        self.sizes[at] = size;
        self.addresses = with_bit(self.addresses, at, address);
        self.wide = with_bit(self.wide, at, wide);
        self.args = Ghost(self.args@.push(a@));
        self.len = at + 1;
        proof {
            assert forall|i: int| 0 <= i < self.len implies #[trigger] self.stands(i) by {
                if i < at {
                    assert(old(self).stands(i));
                    assert(self.args@[i] == old(self).args@[i]);
                    assert(self.words@[i] == old(self).words@[i]);
                    assert(self.sizes@[i] == old(self).sizes@[i]);
                    assert(bit(self.addresses, i) == bit(old(self).addresses, i));
                    assert(bit(self.wide, i) == bit(old(self).wide, i));
                } else {
                    assert(self.args@[i] == a@);
                    assert(self.words@[i] == word && self.sizes@[i] == size);
                    assert(!bit(old(self).addresses, i));
                    assert(bit(self.addresses, i) == address && bit(self.wide, i) == wide);
                }
            }
            assert forall|i: int| self.len <= i implies !#[trigger] bit(self.addresses, i) && !bit(
                self.wide,
                i,
            ) by {
                assert(!bit(old(self).addresses, i));
            }
        }
    }
}

/// What stands in the words does not hang on the structs.
proof fn lemma_stands_beside(was: Slots, now: Slots)
    requires
        was.wf(),
        now == (Slots { blobs: now.blobs, ..was }),
    ensures
        forall|i: int| 0 <= i < now.len ==> #[trigger] now.stands(i),
{
    assert forall|i: int| 0 <= i < now.len implies #[trigger] now.stands(i) by {
        assert(was.stands(i));
    }
}

/// The two marks say of each argument what it is, and nothing of a place without one.
proof fn lemma_marks(s: Slots)
    requires
        s.wf(),
    ensures
        forall|i: int|
            #![trigger bit(s.addresses, i)]
            #![trigger bit(s.wide, i)]
            {
                let there = 0 <= i < s.len;
                &&& bit(s.addresses, i) == (there && s.args@[i].kind is Address)
                &&& bit(s.wide, i) == (there && (s.args@[i].kind is Address
                    || s.args@[i].kind is Word))
            },
{
    assert forall|i: int|
        #![trigger bit(s.addresses, i)]
        #![trigger bit(s.wide, i)]
        {
            let there = 0 <= i < s.len;
            &&& bit(s.addresses, i) == (there && s.args@[i].kind is Address)
            &&& bit(s.wide, i) == (there && (s.args@[i].kind is Address || s.args@[i].kind is Word))
        } by {
        if 0 <= i < s.len {
            assert(s.stands(i));
        } else if s.len <= i {
            assert(!bit(s.addresses, i));
        }
    }
}

/// A push of what is no struct leaves the structs as they were.
proof fn lemma_no_struct_more(args: Seq<Arg>, blobs: Seq<Blob>, a: Arg)
    requires
        structs_of(args, blobs),
        !(a.kind is Struct),
    ensures
        structs_of(args.push(a), blobs),
{
    reveal(structs_of);
    let now = args.push(a);
    assert forall|i: int| 0 <= i < now.len() && (#[trigger] now[i]).kind is Struct implies exists|
        k: int,
    |
        0 <= k < blobs.len() && (#[trigger] blobs[k]).at() == i by {
        assert(i < args.len());
        assert(args[i] == now[i]);
    }
}

/// A struct behind the others.
proof fn lemma_struct_more(args: Seq<Arg>, blobs: Seq<Blob>, b: Blob)
    requires
        structs_of(args, blobs),
        b.is_laid() && b.at() == args.len(),
    ensures
        structs_of(args.push(Arg { kind: PushedAs::Struct, bytes: b.data() }), blobs.push(b)),
{
    reveal(structs_of);
    let now = args.push(Arg { kind: PushedAs::Struct, bytes: b.data() });
    let all = blobs.push(b);
    assert(all[blobs.len() as int] == b);
    assert forall|i: int| 0 <= i < now.len() && (#[trigger] now[i]).kind is Struct implies exists|
        k: int,
    |
        0 <= k < all.len() && (#[trigger] all[k]).at() == i by {
        if i < args.len() {
            assert(args[i] == now[i]);
            let k = choose|k: int| 0 <= k < blobs.len() && (#[trigger] blobs[k]).at() == i;
            assert(all[k] == blobs[k]);
        }
    }
}

/// **The arguments of one launch**, in their order.
pub struct KernelArgs {
    /// None: no argument yet, and no memory.
    slots: Option<Box<Slots>>,
}

impl KernelArgs {
    #[verifier::type_invariant]
    spec fn wf(&self) -> bool {
        self.slots matches Some(s) ==> s.wf()
    }

    /// The arguments.
    pub closed spec fn args(&self) -> Seq<Arg> {
        match self.slots {
            None => Seq::empty(),
            Some(s) => s.args@,
        }
    }

    /// No arguments.
    #[allow(clippy::new_without_default, reason = "a type with an invariant has no Default for Verus")]
    pub fn new() -> (r: KernelArgs)
        ensures
            r.args() == Seq::<Arg>::empty(),
    {
        KernelArgs { slots: None }
    }

    /// What the arguments stand in, taken out for a change.
    fn out(&mut self) -> (s: Box<Slots>)
        ensures
            s.wf() && s.args@ == old(self).args(),
    {
        proof {
            use_type_invariant(&*self);
        }
        match self.slots.take() {
            None => Slots::new(),
            Some(s) => s,
        }
    }

    /// Appends the number or address `a` that `word` holds, where there is room.
    fn put(&mut self, word: u64, size: u32, address: bool, wide: bool, a: Ghost<Arg>) -> (r: bool)
        requires
            !(a@.kind is Struct),
            a@.bytes.len() == size && 1 <= size <= 8 && a@.bytes == low_bytes(word, size as int),
            address == (a@.kind is Address) && wide == (a@.kind is Address || a@.kind is Word),
        ensures
            r == (old(self).args().len() < 64),
            final(self).args() == if r {
                old(self).args().push(a@)
            } else {
                old(self).args()
            },
    {
        let mut s = self.out();
        let room = s.len < MAX_KERNEL_ARGS;
        if room {
            proof {
                lemma_no_struct_more(s.args@, s.blobs@, a@);
            }
            s.push(word, size, address, wide, a);
        }
        self.slots = Some(s);
        room
    }

    /// **Appends a device address.** Refused, changing nothing, behind the last of 64. Like every
    /// argument, it is not checked here: what it means is the kernel's contract. Its kind only says
    /// that graph read-back may read it as an address.
    #[must_use]
    pub fn add_address(&mut self, addr: u64) -> (r: bool)
        ensures
            r == (old(self).args().len() < 64),
            final(self).args() == if r {
                old(self).args().push(address(addr))
            } else {
                old(self).args()
            },
    {
        self.put(addr, 8, true, true, Ghost(address(addr)))
    }

    /// **Appends a number of `width` bytes**, the low ones of `value`; the driver copies no other.
    /// Refused, changing nothing, for a width that is not 1 to 8, and behind the last of 64.
    #[must_use]
    pub fn add_number(&mut self, value: u64, width: u8) -> (r: bool)
        ensures
            r == (old(self).args().len() < 64 && 1 <= width <= 8),
            final(self).args() == if r {
                old(self).args().push(number(value, width))
            } else {
                old(self).args()
            },
    {
        if width == 0 || width > 8 {
            return false;
        }
        self.put(value, width as u32, false, width == 8, Ghost(number(value, width)))
    }

    /// **Appends a struct, passed by value**: its bytes are copied. Refused, changing nothing,
    /// where it has none or 4 GiB of them, and behind the last of 64. What the addresses in it
    /// reach is not checked here: the plan verifier has them, a struct's fields among them.
    #[allow(clippy::cast_possible_truncation, reason = "the length was asked to fit first")]
    #[must_use]
    pub fn add_struct(&mut self, bytes: &[u8]) -> (r: bool)
        ensures
            r == (old(self).args().len() < 64 && 1 <= bytes@.len() <= u32::MAX),
            final(self).args() == if r {
                old(self).args().push(Arg { kind: PushedAs::Struct, bytes: bytes@ })
            } else {
                old(self).args()
            },
    {
        let n = bytes.len();
        if n == 0 || n > u32::MAX as usize {
            return false;
        }
        let mut s = self.out();
        let room = s.len < MAX_KERNEL_ARGS;
        if room {
            let mut own: Vec<u8> = Vec::with_capacity(n);
            add_bytes(&mut own, bytes);
            let b = Blob { slot: s.len, bytes: own, units: laid_out(bytes) };
            let ghost a = Arg { kind: PushedAs::Struct, bytes: bytes@ };
            proof {
                lemma_struct_more(s.args@, s.blobs@, b);
            }
            let ghost was = *s;
            s.blobs.push(b);
            proof {
                lemma_stands_beside(was, *s);
            }
            s.push(0, n as u32, false, false, Ghost(a));
        }
        self.slots = Some(s);
        room
    }

    /// **No arguments again**, in the memory that it has.
    pub fn clear(&mut self)
        ensures
            final(self).args() == Seq::<Arg>::empty(),
    {
        if self.slots.is_some() {
            let mut s = self.out();
            s.empty();
            self.slots = Some(s);
        }
    }

    /// How many there are.
    pub fn len(&self) -> (n: usize)
        ensures
            n == self.args().len() <= 64,
    {
        proof {
            use_type_invariant(self);
        }
        match &self.slots {
            None => 0,
            Some(s) => s.len,
        }
    }

    /// Whether there is none.
    pub fn is_empty(&self) -> (r: bool)
        ensures
            r == (self.args().len() == 0),
    {
        self.len() == 0
    }

    /// **The bytes of each argument**, in their order.
    pub fn sizes(&self) -> (r: &[u32])
        ensures
            r@.len() == self.args().len(),
            forall|i: int| 0 <= i < r@.len() ==> #[trigger] r@[i] == self.args()[i].bytes.len(),
            forall|i: int|
                0 <= i < r@.len() && !(self.args()[i].kind is Struct) ==> 1 <= #[trigger] r@[i]
                    <= 8,
    {
        proof {
            use_type_invariant(self);
        }
        match &self.slots {
            None => &[],
            Some(s) => {
                proof {
                    assert forall|i: int| 0 <= i < s.len implies #[trigger] s.sizes@[i]
                        == s.args@[i].bytes.len() && (!(s.args@[i].kind is Struct) ==> 1
                        <= s.sizes@[i] <= 8) by {
                        assert(s.stands(i));
                    }
                }
                slice_subrange(s.sizes.as_slice(), 0, s.len)
            },
        }
    }

    /// **Which are addresses, and which are addresses or numbers of 8 bytes**: bit `i` says it of
    /// argument `i`.
    pub fn masks(&self) -> (r: (u64, u64))
        ensures
            forall|i: int|
                #![trigger bit(r.0, i)]
                #![trigger bit(r.1, i)]
                {
                    let there = 0 <= i < self.args().len();
                    &&& bit(r.0, i) == (there && self.args()[i].kind is Address)
                    &&& bit(r.1, i) == (there && (self.args()[i].kind is Address
                        || self.args()[i].kind is Word))
                },
    {
        proof {
            use_type_invariant(self);
        }
        match &self.slots {
            None => {
                proof {
                    lemma_no_bit();
                }
                (0, 0)
            },
            Some(s) => {
                proof {
                    lemma_marks(**s);
                }
                (s.addresses, s.wide)
            },
        }
    }

    /// **The word of each argument**: the low bytes of word `i` are argument `i`, unless that is a
    /// struct.
    pub fn words(&self) -> (r: &[u64])
        ensures
            r@.len() == self.args().len(),
            forall|i: int|
                0 <= i < r@.len() && !(self.args()[i].kind is Struct) ==> self.args()[i].bytes
                    == low_bytes(#[trigger] r@[i], self.args()[i].bytes.len() as int),
    {
        proof {
            use_type_invariant(self);
        }
        match &self.slots {
            None => &[],
            Some(s) => {
                proof {
                    assert forall|i: int|
                        0 <= i < s.len && !(s.args@[i].kind is Struct) implies s.args@[i].bytes
                        == low_bytes(#[trigger] s.words@[i], s.args@[i].bytes.len() as int) by {
                        assert(s.stands(i));
                    }
                }
                slice_subrange(s.words.as_slice(), 0, s.len)
            },
        }
    }

    /// **The structs among them** (`structs_of`).
    pub fn blobs(&self) -> (r: &[Blob])
        ensures
            structs_of(self.args(), r@),
    {
        proof {
            use_type_invariant(self);
        }
        proof {
            reveal(structs_of);
        }
        match &self.slots {
            None => &[],
            Some(s) => s.blobs.as_slice(),
        }
    }

    /// **All their bytes**, one argument behind the other: what a graph node of this launch has as
    /// its parameters.
    pub fn param_bytes(&self) -> (out: Vec<u8>)
        ensures
            out@ == joined(self.args()),
    {
        let (words, sizes, blobs) = (self.words(), self.sizes(), self.blobs());
        let ghost args = self.args();
        let n = self.len();
        let mut out: Vec<u8> = Vec::with_capacity(8 * n);
        let (mut i, mut k): (usize, usize) = (0, 0);
        proof {
            assert(args.subrange(0, 0) =~= Seq::empty());
            reveal(structs_of);
        }
        while i < n
            invariant
                args == self.args(),
                n == args.len() == words@.len() == sizes@.len(),
                i <= n && k <= blobs@.len(),
                structs_of(args, blobs@),
                forall|j: int| 0 <= j < n ==> #[trigger] sizes@[j] == args[j].bytes.len(),
                forall|j: int|
                    0 <= j < n && !(args[j].kind is Struct) ==> 1 <= #[trigger] sizes@[j] <= 8,
                forall|j: int|
                    0 <= j < n && !(args[j].kind is Struct) ==> args[j].bytes == low_bytes(
                        #[trigger] words@[j],
                        args[j].bytes.len() as int,
                    ),
                k < blobs@.len() ==> blobs@[k as int].at() >= i,
                k > 0 ==> blobs@[k - 1].at() < i,
                out@ == joined(args.subrange(0, i as int)),
            decreases n - i,
        {
            proof {
                lemma_next(args, blobs@, i as int, k as int);
                lemma_joined_more(args, i as int);
            }
            if k < blobs.len() && blobs[k].slot() == i {
                add_bytes(&mut out, blobs[k].bytes());
                k += 1;
            } else {
                add_low(&mut out, words[i], sizes[i]);
            }
            i += 1;
        }
        assert(args.subrange(0, n as int) =~= args);
        out
    }
}

/// The next argument of a list whose first `k` structs stand before `i` and the others not: it is
/// struct `k` where that stands at `i`, else it is no struct. The structs behind it stand behind
/// `i`.
proof fn lemma_next(args: Seq<Arg>, blobs: Seq<Blob>, i: int, k: int)
    requires
        structs_of(args, blobs),
        0 <= i < args.len() && 0 <= k <= blobs.len(),
        k < blobs.len() ==> blobs[k].at() >= i,
        k > 0 ==> blobs[k - 1].at() < i,
    ensures
        k < blobs.len() && blobs[k].at() == i ==> {
            &&& args[i].bytes == blobs[k].data()
            &&& k + 1 < blobs.len() ==> blobs[k + 1].at() > i
        },
        !(k < blobs.len() && blobs[k].at() == i) ==> {
            &&& !(args[i].kind is Struct)
            &&& k < blobs.len() ==> blobs[k].at() > i
        },
{
    reveal(structs_of);
    if args[i].kind is Struct {
        let j = choose|j: int| 0 <= j < blobs.len() && (#[trigger] blobs[j]).at() == i;
        if j < k {
            assert(blobs[j].at() <= blobs[k - 1].at());
        }
        assert(k <= j);
        assert(blobs[k].at() <= blobs[j].at());
    }
}

/// One argument more behind the first `i`.
proof fn lemma_joined_more(args: Seq<Arg>, i: int)
    requires
        0 <= i < args.len(),
    ensures
        joined(args.subrange(0, i + 1)) == joined(args.subrange(0, i)) + args[i].bytes,
{
    let next = args.subrange(0, i + 1);
    assert(next.drop_last() =~= args.subrange(0, i));
    assert(next.last() == args[i]);
}

/// `more` behind `out`.
fn add_bytes(out: &mut Vec<u8>, more: &[u8])
    ensures
        final(out)@ == old(out)@ + more@,
{
    let ghost was = out@;
    out.extend_from_slice(more);
    proof {
        assert forall|b: int| was.len() <= b < out@.len() implies out@[b] == more@[b
            - was.len()] by {
            assert(cloned::<u8>(more@[b - was.len()], out@[b]));
        }
        assert(out@ =~= was + more@);
    }
}

/// The `size` low bytes of `word` behind `out`.
#[allow(clippy::cast_possible_truncation, reason = "the low byte is what is asked for")]
fn add_low(out: &mut Vec<u8>, word: u64, size: u32)
    requires
        size <= 8,
    ensures
        final(out)@ == old(out)@ + low_bytes(word, size as int),
{
    let mut j: u32 = 0;
    while j < size
        invariant
            j <= size <= 8,
            out@ == old(out)@ + low_bytes(word, j as int),
        decreases size - j,
    {
        out.push((word >> ((8 * j) as u64)) as u8);
        j += 1;
        assert(out@ =~= old(out)@ + low_bytes(word, j as int));
    }
    assert(out@ =~= old(out)@ + low_bytes(word, size as int));
}

} // verus!
