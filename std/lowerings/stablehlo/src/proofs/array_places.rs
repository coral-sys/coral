//! **Where the numbers of a value stand in the array that they came from** (`numbers_of`). An
//! operand is an input that was given another shape, and of which a part was taken; the emitter
//! does this in several ways, and each way is a chain of three steps, with one lemma a step. What a
//! chain says at its end is a place for each index, and no meaning of an operation is left in it.
use crate::ir::Element;
#[cfg(verus_keep_ghost)]
use crate::ir::{float_format, Ty};
#[cfg(verus_keep_ghost)]
use crate::meaning::HloMeaning;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, means, num::*, ops::*, unit::*, RunStart};
#[cfg(verus_keep_ghost)]
use crate::proofs::{compose::*, module::input, store::lemma_patterns};
#[cfg(verus_keep_ghost)]
use coral_math::index::{lemma_digits, lemma_split_digits};
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::{ArgSlot, Launch};
use coral_spec::execution::memory::BufferId;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::div_mod::{
    lemma_div_pos_is_pos, lemma_fundamental_div_mod, lemma_multiply_divide_lt,
};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- Indices of any shape
/// An index has a place among the elements, and the place has that index.
pub proof fn lemma_place_of(shape: Seq<u64>, i: HloIndex)
    requires
        inside(shape, i),
    ensures
        0 <= flat(shape, i) < volume(shape),
        unflat(shape, flat(shape, i)) == i,
    decreases shape.len(),
{
    reveal(inside);
    if shape.len() == 0 {
        assert(unflat(shape, 0) =~= i);
    } else {
        let (s, j, n, x) = (shape.drop_last(), i.drop_last(), shape.last(), i.last());
        assert(0 <= i[i.len() - 1] < n);
        assert(inside(s, j)) by {
            assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < s[d] by {
                assert(j[d] == i[d]);
            }
        }
        lemma_place_of(s, j);
        lemma_digits(flat(s, j) as nat, volume(s) as nat, x as nat, n as nat);
        lemma_split_digits(flat(s, j) as nat, x as nat, n as nat);
        assert(unflat(shape, flat(shape, i)) =~= i);
    }
}

/// A place among the elements has an index, and the index has that place.
pub proof fn lemma_index_of(shape: Seq<u64>, k: int)
    requires
        0 <= k < volume(shape),
    ensures
        inside(shape, unflat(shape, k)),
        flat(shape, unflat(shape, k)) == k,
    decreases shape.len(),
{
    reveal(inside);
    if shape.len() > 0 {
        let (s, n) = (shape.drop_last(), shape.last() as int);
        assert(n > 0) by {
            if n == 0 {
                assert(volume(s) * n == 0) by {
                    vstd::arithmetic::mul::lemma_mul_basics(volume(s));
                }
            }
        }
        lemma_fundamental_div_mod(k, n);
        lemma_div_pos_is_pos(k, n);
        vstd::arithmetic::mul::lemma_mul_is_commutative(volume(s), n);
        lemma_multiply_divide_lt(k, n, volume(s));
        lemma_index_of(s, k / n);
        let i = unflat(shape, k);
        let j = unflat(s, k / n);
        assert(i.drop_last() =~= j);
        assert forall|d: int| 0 <= d < i.len() implies 0 <= #[trigger] i[d] < shape[d] by {
            if d < j.len() {
                assert(i[d] == j[d] && s[d] == shape[d]);
            }
        }
        vstd::arithmetic::mul::lemma_mul_is_commutative(k / n, n);
    }
}

// ---------------------------------------------------------------- A value of an array's numbers
/// An array of a launch: where it begins, and the type of its numbers. Several arrays may lie in
/// one buffer, one behind the other, as the tables of a step do.
pub ghost struct ArrayIn {
    /// The buffer that it lies in.
    pub buffer: BufferId,
    /// Its first byte, counted from the buffer's.
    pub start: int,
    /// The type of the numbers.
    pub element: Element,
}

impl ArrayIn {
    /// The address of its first byte.
    // verus-lint: allow(no-new-open-spec): one address, which each step's proof names
    pub open spec fn begins(self, args: Args) -> Addr {
        addr_plus(args.base[self.buffer], self.start)
    }
}

/// **Pointer `pointer` of the launch is to the array's first byte**, by its terms alone: a byte of
/// the buffer that is the same in every launch.
#[verifier::opaque]
pub open spec fn points_to(l: Launch, pointer: int, a: ArrayIn) -> bool {
    0 <= pointer < l.slots.len() && match l.slots[pointer] {
        ArgSlot::Ptr { buffer, offset: o } => {
            &&& buffer == a.buffer && o.words.len() == 0
            &&& o.linear.terms.len() == 0 && o.linear.stride_terms.len() == 0
            &&& o.linear.constant == a.start
        },
        _ => false,
    }
}

/// Such a pointer points there, in each launch whose arrays have places.
pub proof fn lemma_points_to(l: Launch, pointer: int, a: ArrayIn, args: Args, m: Mem)
    requires
        points_to(l, pointer, a),
        pointed(l, args, m, pointer) is Some,
    ensures
        args.base.contains_key(a.buffer),
        pointed(l, args, m, pointer) == Some(a.begins(args)),
{
    reveal(points_to);
    reveal(pointed);
    reveal_with_fuel(sum_terms, 1);
    reveal_with_fuel(sum_strides, 1);
    reveal_with_fuel(sum_words, 1);
}

/// **Which numbers a value has on a chip**: at index `i` of its `shape` stands the array's number
/// `place(i)`.
pub ghost struct PlacedNumbers {
    /// The array.
    pub array: ArrayIn,
    /// The chip.
    pub chip: int,
    /// The value's shape.
    pub shape: Seq<u64>,
    /// The place of each index in the array.
    pub place: spec_fn(Seq<int>) -> int,
}

/// Number `n` of the array, as memory has it before the launch; not known if a byte is missing.
// verus-lint: allow(no-new-open-spec): one number, which each step's proof names
pub open spec fn number_in(a: ArrayIn, u: Lowered, r: ProgramLaunch, n: int) -> HloNum {
    match element_bytes(r.m0, a.begins(r.args), a.element, n) {
        Some(b) => element_of(u.rd, a.element, b),
        None => HloNum::Unknown,
    }
}

/// **Value `x`, of shape `shape`, is numbers of the array `a`** on chip `c`, in each run: what
/// stands at index `i` is the array's number `place(i)`.
#[verifier::opaque]
pub open spec fn numbers_of(
    x: HloMeaning,
    u: Lowered,
    a: ArrayIn,
    c: int,
    shape: Seq<u64>,
    place: spec_fn(HloIndex) -> int,
) -> bool {
    forall|r: ProgramLaunch|
        #![trigger u.start(r)]
        u.happened(r) ==> x(u.start(r)).ty == (Ty { element: a.element, shape }) && forall|
            i: HloIndex,
        | #[trigger]
            inside(shape, i) ==> (x(u.start(r)).at)(c, i) == number_in(a, u, r, place(i))
}

/// **An argument that lies whole on chip `c`** is its array's numbers, in the row-major order. `t`:
/// which of the program's arguments is input `v` there. Its pointer is to the array's first byte.
pub proof fn lemma_whole_input(u: Lowered, a: ArrayIn, c: int, v: int, t: int)
    requires
        0 <= v < those_on(taken_arrays(u.p), 0).len(),
        0 <= t < u.p.takes.len(),
        0 <= c < u.p.chips && those_on(taken_arrays(u.p), c)[v] == t,
        !(u.p.takes[t].array.place is Parts),
        u.p.takes[t].array.ty.element == a.element,
        points_to(launch_of(u.k), u.p.takes[t].slot, a),
    ensures
        numbers_of(
            input(v, u.p.takes[t].array.ty),
            u,
            a,
            c,
            u.p.takes[t].array.ty.shape,
            |i: HloIndex| 0 + flat(u.p.takes[t].array.ty.shape, i),
        ),
{
    reveal(numbers_of);
    let l = launch_of(u.k);
    let ty = u.p.takes[t].array.ty;
    let place = |i: HloIndex| 0 + flat(ty.shape, i);
    assert forall|r: ProgramLaunch| #![trigger u.start(r)] u.happened(r) implies input(v, ty)(
        u.start(r),
    ).ty == ty && forall|i: HloIndex| #[trigger]
        inside(ty.shape, i) ==> (input(v, ty)(u.start(r)).at)(c, i) == number_in(
            a,
            u,
            r,
            place(i),
        ) by {
        assert(taken_at(u.p, l, r.args, r.m0, t) is Some) by {
            reveal(Lowered::happened);
            reveal(placed);
        }
        lemma_points_to(l, u.p.takes[t].slot, a, r.args, r.m0);
        reveal(world);
    }
}

/// **Another shape** has the numbers in the same order.
pub proof fn lemma_reshaped(
    x: HloMeaning,
    u: Lowered,
    a: ArrayIn,
    c: int,
    from: Seq<u64>,
    first: int,
    to: Seq<u64>,
)
    requires
        numbers_of(x, u, a, c, from, |i: HloIndex| first + flat(from, i)),
        volume(from) == volume(to),
    ensures
        numbers_of(
            means::reshape(x, Ty { element: a.element, shape: to }),
            u,
            a,
            c,
            to,
            |i: HloIndex| first + flat(to, i),
        ),
{
    reveal(numbers_of);
    let ty = Ty { element: a.element, shape: to };
    let place = |i: HloIndex| first + flat(from, i);
    assert forall|r: ProgramLaunch| #![trigger u.start(r)] u.happened(r) implies means::reshape(
        x,
        ty,
    )(u.start(r)).ty == ty && forall|i: HloIndex| #[trigger]
        inside(to, i) ==> (means::reshape(x, ty)(u.start(r)).at)(c, i) == number_in(
            a,
            u,
            r,
            first + flat(to, i),
        ) by {
        let w = u.start(r);
        assert(w.exact) by {
            reveal(world);
        }
        assert forall|i: HloIndex| #[trigger] inside(to, i) implies (means::reshape(x, ty)(w).at)(
            c,
            i,
        ) == number_in(a, u, r, first + flat(to, i)) by {
            lemma_place_of(to, i);
            let j = unflat(from, flat(to, i));
            lemma_index_of(from, flat(to, i));
            assert(inside(from, j));
            assert((x(w).at)(c, j) == number_in(a, u, r, place(j)));
        }
    }
}

/// **A part of a value**: the places of the indices from `from` on.
pub proof fn lemma_part(x: HloMeaning, u: Lowered, n: PlacedNumbers, from: Seq<u64>, to: Seq<u64>)
    requires
        numbers_of(x, u, n.array, n.chip, n.shape, n.place),
        from.len() == n.shape.len() && to.len() == n.shape.len(),
        forall|d: int| 0 <= d < n.shape.len() ==> #[trigger] from[d] + to[d] <= n.shape[d],
    ensures
        numbers_of(
            means::slice(from, x, Ty { element: n.array.element, shape: to }),
            u,
            n.array,
            n.chip,
            to,
            |i: HloIndex| (n.place)(Seq::new(i.len(), |d: int| i[d] + from[d])),
        ),
{
    let (a, c, shape, place) = (n.array, n.chip, n.shape, n.place);
    reveal(numbers_of);
    let ty = Ty { element: a.element, shape: to };
    let out = means::slice(from, x, ty);
    assert forall|r: ProgramLaunch| #![trigger u.start(r)] u.happened(r) implies out(u.start(r)).ty
        == ty && forall|i: HloIndex| #[trigger]
        inside(to, i) ==> (out(u.start(r)).at)(c, i) == number_in(
            a,
            u,
            r,
            place(Seq::new(i.len(), |d: int| i[d] + from[d])),
        ) by {
        let w = u.start(r);
        assert(w.exact) by {
            reveal(world);
        }
        assert forall|i: HloIndex| #[trigger] inside(to, i) implies (out(w).at)(c, i) == number_in(
            a,
            u,
            r,
            place(Seq::new(i.len(), |d: int| i[d] + from[d])),
        ) by {
            let j = Seq::new(i.len(), |d: int| i[d] + from[d]);
            assert(inside(shape, j)) by {
                reveal(inside);
                assert forall|d: int| 0 <= d < j.len() implies 0 <= #[trigger] j[d] < shape[d] by {
                    assert(0 <= i[d] < to[d] && from[d] + to[d] <= shape[d]);
                }
            }
            assert((x(w).at)(c, j) == number_in(a, u, r, place(j)));
        }
    }
}

// ---------------------------------------------------------------- Bits that are floats
/// The bytes of a number that bytes are.
pub(crate) proof fn lemma_bytes_back(b: Seq<u8>)
    ensures
        0 <= little_endian(b),
        bytes_of(little_endian(b), b.len()) == b,
    decreases b.len(),
{
    if b.len() == 0 {
        assert(bytes_of(0, 0) =~= b);
    } else {
        let rest = b.drop_first();
        lemma_bytes_back(rest);
        let p = little_endian(b);
        assert(p % 256 == b[0] && p / 256 == little_endian(rest));
        assert(bytes_of(p, b.len()) =~= b);
    }
}

/// One number of an array that is kept as integers, read as the float that its bits are.
pub(crate) proof fn lemma_as_float(u: Lowered, r: ProgramLaunch, a: ArrayIn, to: Element, n: int)
    requires
        a.element is U8 || a.element is U16 || a.element is U32,
        float_format(to) && width(to) == width(a.element),
    ensures
        rebitten(u.start(r).decode, number_in(a, u, r, n), a.element, to) == number_in(
            ArrayIn { buffer: a.buffer, start: a.start, element: to },
            u,
            r,
            n,
        ),
{
    assert(u.start(r).decode == |e: Element, k: int| float_of(u.rd, e, bytes_of(k, width(e)))) by {
        reveal(world);
    }
    reveal(rebitten);
    if let Some(b) = element_bytes(r.m0, a.begins(r.args), a.element, n) {
        assert(b.len() == width(a.element));
        lemma_bytes_back(b);
        lemma_patterns(a.element, b);
        let p = little_endian(b);
        assert(0 <= p <= range(a.element).1 && range(a.element).0 == 0);
        assert(element_of(u.rd, a.element, b) == HloNum::Int(p));
        assert(number_in(a, u, r, n) == HloNum::Int(p));
        assert(pattern(a.element, p) == p) by {
            vstd::arithmetic::div_mod::lemma_small_mod(p as nat, patterns(a.element) as nat);
        }
    }
}

/// **An array that is kept as integers, read as the floats that its bits are**: the numbers are
/// those of the same bytes.
pub proof fn lemma_as_floats(
    x: HloMeaning,
    u: Lowered,
    a: ArrayIn,
    c: int,
    shape: Seq<u64>,
    place: spec_fn(HloIndex) -> int,
    to: Element,
)
    requires
        numbers_of(x, u, a, c, shape, place),
        a.element is U8 || a.element is U16 || a.element is U32,
        float_format(to) && width(to) == width(a.element),
    ensures
        numbers_of(
            means::bits_as(x, Ty { element: to, shape }),
            u,
            ArrayIn { buffer: a.buffer, start: a.start, element: to },
            c,
            shape,
            place,
        ),
{
    reveal(numbers_of);
    let ty = Ty { element: to, shape };
    let out = means::bits_as(x, ty);
    let after = ArrayIn { buffer: a.buffer, start: a.start, element: to };
    assert forall|r: ProgramLaunch| #![trigger u.start(r)] u.happened(r) implies out(u.start(r)).ty
        == ty && forall|i: HloIndex| #[trigger]
        inside(shape, i) ==> (out(u.start(r)).at)(c, i) == number_in(after, u, r, place(i)) by {
        let w = u.start(r);
        assert(w.exact) by {
            reveal(world);
        }
        assert forall|i: HloIndex| #[trigger] inside(shape, i) implies (out(w).at)(c, i)
            == number_in(after, u, r, place(i)) by {
            assert((x(w).at)(c, i) == number_in(a, u, r, place(i)));
            lemma_as_float(u, r, a, to, place(i));
        }
    }
}

} // verus!
