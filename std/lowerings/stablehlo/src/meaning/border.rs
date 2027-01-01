//! **What a program takes and leaves, as bytes**: the arrays under a launch's pointers as the
//! values that the program starts from (`world`), and what is believed of one run of it (`ran`).
//!
//! An array lies in its range row by row, from the range's first byte on. A chip has the whole of
//! it or an equal part of it along one dimension, and the parts of a cut lie on the chips as in
//! [`crate::layout::Cut`].
#![cfg_attr(
    verus_keep_ghost,
    allow(
        missing_docs,
        reason = "Verus adds undocumented accessors for the data of each variant"
    )
)]
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
use crate::ir::{Element, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::num::HloNum;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::{HloIndex, HloValue};
use crate::meaning::{HloMeaning, KernelResults};
#[cfg(verus_keep_ghost)]
use crate::meaning::num::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::ops::*;
#[cfg(verus_keep_ghost)]
use crate::meaning::{RunStart, RunsOwn};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
use coral_spec::model::eval::{CodecEnv, CodecId};
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::Scalar;
use vstd::prelude::*;

verus! {

/// On which chips an array lies.
pub ghost enum ChipPlace {
    /// On this one alone.
    On(int),
    /// All of it on every chip.
    Everywhere,
    /// A part of it on every chip: `parts` equal ones along `axis`.
    Parts(int, int),
}

/// An array as a whole, and where it lies.
pub ghost struct Array {
    /// The type of the whole.
    pub ty: Ty,
    /// The chips that have it.
    pub place: ChipPlace,
}

/// An argument of the program: the array that begins where pointer `slot` of the launch points.
pub ghost struct ProgramTaken {
    /// The array.
    pub array: Array,
    /// The launch's argument slot.
    pub slot: int,
}

/// Where a result lies.
pub ghost enum ResultPlace {
    /// Where this argument lay.
    InPlace(int),
    /// From this slot's pointer on.
    Fresh(int),
}

/// A result of the program.
pub ghost struct ProgramGiven {
    /// The array.
    pub array: Array,
    /// Where it lies.
    pub into: ResultPlace,
}

/// **A program, as far as its meaning goes**: what it takes, what each output is as a function of
/// that, and where the outputs lie. `Builder::finish` says it of a module (`Module::program`).
pub ghost struct Program {
    /// How many chips run it.
    pub chips: nat,
    /// The arguments, on all chips.
    pub takes: Seq<ProgramTaken>,
    /// Each output of the text; on each chip the arrays of `gives` that lie on it, in order.
    pub outputs: Seq<HloMeaning>,
    /// The results, on all chips.
    pub gives: Seq<ProgramGiven>,
}

/// How bytes are read: the plan's codecs, which of them an element type is, and what the pinned
/// kernels compute.
pub ghost struct ByteReading {
    /// The codecs of the contract.
    pub codecs: CodecEnv,
    /// The codec that a float type is; the library's formats have one each.
    pub codec: spec_fn(Element) -> CodecId,
    /// The pinned kernels (`RunStart::kernels`).
    pub kernels: KernelResults,
}

// ---------------------------------------------------------------- One element
/// Bytes as a number, the lowest first.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn little_endian(bytes: Seq<u8>) -> int
    decreases bytes.len(),
{
    if bytes.len() == 0 {
        0
    } else {
        bytes[0] + 256 * little_endian(bytes.drop_first())
    }
}

/// `n` bytes of the number `p`, the lowest first.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn bytes_of(p: int, n: nat) -> Seq<u8>
    decreases n,
{
    if n == 0 {
        Seq::empty()
    } else {
        seq![(p % 256) as u8] + bytes_of(p / 256, (n - 1) as nat)
    }
}

/// The number that bytes are in float format `e`; not known of a NaN or an infinity.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn float_of(rd: ByteReading, e: Element, bytes: Seq<u8>) -> HloNum {
    match (rd.codecs.decode)((rd.codec)(e), 0, seq![bytes]) {
        Scalar::Finite(r) => HloNum::Real(r),
        Scalar::NonFinite => HloNum::Unknown,
    }
}

/// The element of type `e` that has these bytes.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn element_of(rd: ByteReading, e: Element, bytes: Seq<u8>) -> HloNum {
    if float_format(e) {
        float_of(rd, e, bytes)
    } else {
        of_pattern(e, little_endian(bytes))
    }
}

/// **Bytes that hold what is known of an element**: an integer to the bit, a real number by what
/// they decode to, minus infinity by what is no number, and any bytes where nothing is known or
/// only an order is.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn holds_element(rd: ByteReading, e: Element, n: HloNum, bytes: Seq<u8>) -> bool {
    match n {
        HloNum::Int(_) => element_of(rd, e, bytes) == n,
        HloNum::Held(f, r) => float_of(rd, f, bytes) == HloNum::Real(r),
        HloNum::Real(_) => float_of(rd, e, bytes) == n,
        HloNum::Low => (rd.codecs.decode)((rd.codec)(e), 0, seq![bytes]) is NonFinite,
        HloNum::Ranked(..) | HloNum::Unknown => true,
    }
}

// ---------------------------------------------------------------- Arrays on chips
/// Chip `c` has the array or a part of it.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn lies_on(a: Array, c: int) -> bool {
    match a.place {
        ChipPlace::On(k) => k == c,
        _ => true,
    }
}

/// The type of what one chip has of the array.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn own_type(a: Array) -> Ty {
    match a.place {
        ChipPlace::Parts(axis, parts) => Ty {
            element: a.ty.element,
            shape: a.ty.shape.update(axis, (a.ty.shape[axis] as int / parts) as u64),
        },
        _ => a.ty,
    }
}

/// The index in the whole of what chip `c` has at `i`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn whole_index(a: Array, chips: int, c: int, i: HloIndex) -> HloIndex {
    match a.place {
        ChipPlace::Parts(axis, parts) => i.update(
            axis,
            i[axis] + (c * parts / chips) * own_type(a).shape[axis],
        ),
        _ => i,
    }
}

/// Which of `arrays` lie on chip `c`, in order.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn those_on(arrays: Seq<Array>, c: int) -> Seq<int>
    decreases arrays.len(),
{
    if arrays.len() == 0 {
        Seq::empty()
    } else {
        let before = those_on(arrays.drop_last(), c);
        if lies_on(arrays.last(), c) {
            before.push(arrays.len() - 1)
        } else {
            before
        }
    }
}

/// The arguments' arrays.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn taken_arrays(p: Program) -> Seq<Array> {
    p.takes.map_values(|t: ProgramTaken| t.array)
}

/// The results' arrays.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn given_arrays(p: Program) -> Seq<Array> {
    p.gives.map_values(|g: ProgramGiven| g.array)
}

// ---------------------------------------------------------------- Arrays in memory
/// Where pointer `pointer` of launch `l` points; `None` for a pointer that is no pointer or has no
/// value.
#[verifier::opaque]
pub open spec fn pointed(l: Launch, args: Args, m: Mem, pointer: int) -> Option<Addr> {
    if 0 <= pointer < l.slots.len() {
        match l.slots[pointer] {
            ArgSlot::Ptr { buffer, offset: o } => match eval_affine(m, args, Seq::empty(), o) {
                Some(o) => if args.base.contains_key(buffer) {
                    Some(addr_plus(args.base[buffer], o))
                } else {
                    None
                },
                None => None,
            },
            _ => None,
        }
    } else {
        None
    }
}

/// The first byte of argument `t`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn taken_at(p: Program, l: Launch, args: Args, m: Mem, t: int) -> Option<Addr> {
    pointed(l, args, m, p.takes[t].slot)
}

/// The first byte of result `g`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn given_at(p: Program, l: Launch, args: Args, m: Mem, g: int) -> Option<Addr> {
    match p.gives[g].into {
        ResultPlace::InPlace(t) => taken_at(p, l, args, m, t),
        ResultPlace::Fresh(slot) => pointed(l, args, m, slot),
    }
}

/// The bytes of an array that begins at `a`.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn array_bytes(a: Addr, ty: Ty) -> ISet<Addr> {
    byte_range(a, (volume(ty.shape) * width(ty.element)) as nat)
}

/// The bytes of the element at place `x` of an array that begins at `a`; `None` if one is not
/// initialized.
// verus-lint: allow(no-new-open-spec): the meaning of a program, which every operator's proof unfolds
pub open spec fn element_bytes(m: Mem, a: Addr, e: Element, x: int) -> Option<Seq<u8>> {
    read_bytes(m, addr_plus(a, x * width(e)), width(e))
}

/// The bytes that the results lie over.
#[verifier::opaque]
pub open spec fn given_bytes(p: Program, l: Launch, args: Args, m: Mem) -> ISet<Addr> {
    ISet::new(
        |x: Addr|
            exists|g: int|
                0 <= g < p.gives.len() && (#[trigger] given_at(p, l, args, m, g)) is Some
                    && array_bytes(given_at(p, l, args, m, g)->0, p.gives[g].array.ty).contains(x),
    )
}

/// **Chip `c` has an element at its own index `i`** of what it holds in this shape: there is such a
/// chip, and the index has a coordinate for each dimension and lies in each. Of any other index
/// nothing is known in what a program starts from, and it is asked here index by index: one that is
/// out in one dimension can flatten onto an element that the array has.
// verus-lint: allow(no-new-open-spec): the words of a trusted statement, which a reader has to see
pub open spec fn has_place(chips: nat, shape: Seq<u64>, c: int, i: HloIndex) -> bool {
    0 <= c < chips && inside(shape, i)
}

/// **What the program starts from when it is launched at memory `m`**: on each chip the arrays that
/// lie on it, and nothing where a chip has no element (`has_place`).
#[verifier::opaque]
pub open spec fn world(
    p: Program,
    rd: ByteReading,
    l: Launch,
    args: Args,
    m: Mem,
    exact: bool,
    own: RunsOwn,
) -> RunStart {
    let arrays = taken_arrays(p);
    RunStart {
        chips: p.chips,
        inputs: Seq::new(
            those_on(arrays, 0).len(),
            |v: int|
                |c: int, i: HloIndex|
                    {
                        let t = those_on(arrays, c)[v];
                        let a = arrays[t];
                        let x = flat(a.ty.shape, whole_index(a, p.chips as int, c, i));
                        if has_place(p.chips, own_type(a).shape, c, i) {
                            match element_bytes(m, taken_at(p, l, args, m, t)->0, a.ty.element, x) {
                                Some(b) => element_of(rd, a.ty.element, b),
                                None => HloNum::Unknown,
                            }
                        } else {
                            HloNum::Unknown
                        }
                    },
        ),
        exact,
        decode: |e: Element, n: int| float_of(rd, e, bytes_of(n, width(e))),
        kernels: rd.kernels,
        own,
    }
}

/// Some chip `c` that has the element at place `x` of result `g` left it so: as its output `v` at
/// its index `i`.
#[verifier::opaque]
pub open spec fn left_by(
    p: Program,
    w: RunStart,
    rd: ByteReading,
    g: int,
    x: int,
    bytes: Seq<u8>,
    by: (int, int, HloIndex),
) -> bool {
    let (c, v, i) = by;
    let a = p.gives[g].array;
    &&& 0 <= c < p.chips && lies_on(a, c)
    &&& 0 <= v < p.outputs.len() && v < those_on(given_arrays(p), c).len()
    &&& those_on(given_arrays(p), c)[v] == g
    &&& inside(own_type(a).shape, i)
    &&& flat(a.ty.shape, whole_index(a, p.chips as int, c, i)) == x
    &&& holds_element(rd, a.ty.element, (p.outputs[v](w).at)(c, i), bytes)
}

/// **What is believed of one run**, in one of the two readings, where the run has `own` of its
/// own (`RunStart::own`): nothing but the results' arrays changed,
/// and each element of them is what some chip that has it computed. *Some* chip: where several have
/// a copy, the program must be right whichever of them is asked, so a program whose copies differ
/// is wrong here and not excused.
#[verifier::opaque]
pub open spec fn ran_by(
    p: Program,
    rd: ByteReading,
    l: Launch,
    args: Args,
    m: (Mem, Mem),
    exact: bool,
    own: RunsOwn,
) -> bool {
    let (m0, m1) = m;
    let w = world(p, rd, l, args, m0, exact, own);
    &&& same_outside(m0, m1, given_bytes(p, l, args, m0))
    &&& forall|g: int, x: int|
        #![trigger element_bytes(m1, given_at(p, l, args, m0, g)->0, p.gives[g].array.ty.element, x)]
        0 <= g < p.gives.len() && 0 <= x < volume(p.gives[g].array.ty.shape) ==> {
            let bytes = element_bytes(
                m1,
                given_at(p, l, args, m0, g)->0,
                p.gives[g].array.ty.element,
                x,
            );
            bytes is Some && exists|by: (int, int, HloIndex)| #[trigger]
                left_by(p, w, rd, g, x, bytes->0, by)
        }
}

/// **What is believed of a run**: it is so for something that the run has of its own, which is what
/// a chip may choose (`is_own`). Another run may have something else: so what is proved of a run
/// holds whatever it is.
#[verifier::opaque]
pub open spec fn ran(
    p: Program,
    rd: ByteReading,
    l: Launch,
    args: Args,
    m0: Mem,
    m1: Mem,
    exact: bool,
) -> bool {
    exists|own: RunsOwn| is_own(own) && #[trigger] ran_by(p, rd, l, args, (m0, m1), exact, own)
}

} // verus!
