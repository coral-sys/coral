//! **A launch's arguments, from the plan's slots to the bindings' slots.** A launch's arguments are
//! one list of slots in the kernel's declared order (the plan's `LaunchData.args`): a pointer, a
//! scalar of a stated width, or a null. The caller resolves each pointer to its device address (the
//! buffer's base plus the slot's offset) and evaluates each scalar; [`launch_words`] then gives one
//! word per parameter and checks each against the kernel manifest's parameter size, so a swapped,
//! missing or mis-sized slot is refused before the launch. That is proved (`words_are`).
//! `pack/bind.rs` pushes the words for the bindings, each with its bytes and in its order, which is
//! proved too. The result, [`PackedArgs`], is the only argument a device launch takes; the launch
//! refuses it for a kernel whose registered sizes differ, and `coral-driver-ffi` again refuses a
//! slot whose size is not the kernel's (`Registry::may_launch`).
//!
//! A slot says its kind because a pointer and a 64-bit number have the same bytes. `pack/bind.rs`
//! marks the pointers for the bindings and refuses none for its kind: that a plan passes a null
//! where the kernel leaves a pointer unused is checked before a GPU opens
//! (`crate::backend::marks`). In a struct, [`launch_words`] refuses a pointer for a number and a
//! number for a pointer.
//!
//! A kernel that takes structs or tensor maps by value has a list of them ([`ByValue`]).
//! [`launch_words`] then packs each struct from the arguments that are its fields, by two proved
//! functions ([`field_values`], [`struct_bytes`]), and has the driver encode each tensor map from
//! the pointer that stands for it. What the kernel does with the ranges behind such a pointer is
//! its contract's to say, as for a pointer that is a parameter. A capture compares all of the
//! struct's bytes.
#![allow(
    missing_docs,
    reason = "Verus generates undocumented accessors for variants that carry data"
)]
#![allow(
    clippy::len_zero,
    clippy::manual_range_contains,
    reason = "Verus has no specification for the method"
)]
use crate::layout::fields::{field_values, struct_bytes, FieldRefused, FieldValue};
#[cfg(verus_keep_ghost)]
use crate::layout::fields::{fields_are, struct_is};
use crate::layout::{check_by_value, check_struct, ByValue, MapAt};
use coral_driver_ffi::VendorError;
use vstd::prelude::*;

pub use crate::layout::fields::Slot;

mod bind;
mod bound;
pub mod tensormap;
#[cfg(test)]
mod tests;

pub(crate) use bound::bind;
pub use bound::{encodes_none, kernel_args, launch_args, Encode, PackedArgs};

/// Why a launch's arguments were refused, with the driver's own refusals.
pub type ArgumentPackingRefusal = PackingRefusal<VendorError>;

verus! {

/// Why a launch's arguments were refused. `slot` is the argument's index, which is also the
/// parameter's when no parameter before it is a struct.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PackingRefusal<E> {
    /// The launch gives another number of arguments than the kernel takes.
    Count {
        /// The arguments given.
        given: usize,
        /// The arguments that the kernel takes. For a kernel with parameters by value that got too
        /// few, one more than were given, however many are missing.
        declared: usize,
    },
    /// The argument's size is not that of its parameter or field (a pointer or null is 8 bytes, a
    /// scalar its width), or the table of the struct that starts at this argument has another size
    /// than the parameter.
    Size {
        /// The argument's index.
        slot: usize,
    },
    /// A number for a struct's pointer, or a pointer for its number.
    Kind {
        /// The argument's index.
        slot: usize,
    },
    /// A scalar's value does not fit its width or its field.
    Value {
        /// The argument's index.
        slot: usize,
    },
    /// A parameter passed by value has a table whose bytes are not each in exactly one run, or the
    /// kernel has no such parameter.
    ByValue {
        /// The parameter.
        param: u32,
    },
    /// A parameter passed by value has another number of tensor maps than its table has runs for
    /// them, so nothing says what one of them is made of.
    Maps {
        /// The parameter.
        param: u32,
    },
    /// A tensor map cannot be asked for: its argument is not a pointer, one of its sizes is not a
    /// number of this launch, or the driver may not be asked to encode it.
    Map {
        /// The argument's index.
        slot: usize,
    },
    /// The driver refused a tensor map, or this device encodes none.
    Encode {
        /// The argument's index.
        slot: usize,
        /// The driver's refusal.
        err: E,
    },
    /// The bindings refused the slot (too many slots).
    Bindings {
        /// The argument's index; for a parameter passed by value, the parameter's.
        slot: usize,
        /// The bindings' refusal.
        err: E,
    },
}

/// What a launch passes for one parameter.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Passed {
    /// An argument of the launch, as it was given.
    Plain(Slot),
    /// The bytes of a parameter passed by value.
    Struct(Vec<u8>),
}

/// What a launch passes to a kernel, one word for each parameter (`words_of`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum PassedWords {
    /// Each parameter is the argument at its place, as it was given: the kernel takes nothing by
    /// value, and no list is made.
    AsGiven,
    /// These.
    Each(Vec<Passed>),
}

/// The words that `w` stands for at a launch with the arguments `slots`.
pub closed spec fn words_of(w: PassedWords, slots: Seq<Slot>) -> Seq<Passed> {
    match w {
        PassedWords::AsGiven => slots.map_values(|s: Slot| Passed::Plain(s)),
        PassedWords::Each(words) => words@,
    }
}

/// One word of [`PassedWords`], borrowed.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PassedRef<'a> {
    /// [`Passed::Plain`].
    Plain(Slot),
    /// [`Passed::Struct`].
    Struct(&'a Vec<u8>),
}

impl PassedWords {
    /// **Word `i` at a launch with the arguments `slots`**; none behind the last one.
    pub fn at<'a>(&'a self, slots: &[Slot], i: usize) -> (r: Option<PassedRef<'a>>)
        ensures
            r is Some <==> i < words_of(*self, slots@).len(),
            r matches Some(PassedRef::Plain(s)) ==> words_of(*self, slots@)[i as int]
                == Passed::Plain(s),
            r matches Some(PassedRef::Struct(b)) ==> words_of(*self, slots@)[i as int]
                == Passed::Struct(*b),
    {
        match self {
            PassedWords::AsGiven => if i < slots.len() {
                Some(PassedRef::Plain(slots[i]))
            } else {
                None
            },
            PassedWords::Each(words) => if i < words.len() {
                match &words[i] {
                    Passed::Plain(s) => Some(PassedRef::Plain(*s)),
                    Passed::Struct(bytes) => Some(PassedRef::Struct(bytes)),
                }
            } else {
                None
            },
        }
    }
}

/// `s` can be a parameter of `size` bytes: a pointer or a null of 8, or a number of its own width
/// that has no bit above it.
spec fn plain_fits(s: Slot, size: int) -> bool {
    match s {
        Slot::Ptr(_) | Slot::Null => size == 8,
        Slot::Scalar { value, width } => 1 <= width <= 8 && width == size && (width < 8 ==> value
            >> ((8 * width) as u64) == 0),
    }
}

/// The tensor maps among `values`, in order.
spec fn maps_among(values: Seq<FieldValue>) -> Seq<MapAt>
    decreases values.len(),
{
    if values.len() == 0 {
        Seq::empty()
    } else {
        let before = maps_among(values.drop_last());
        match values.last() {
            FieldValue::Map(m) => before.push(m),
            FieldValue::Bytes(_) => before,
        }
    }
}

/// `encoded` is what `encode` gave for each tensor map of `values`, in order.
#[verifier::prophetic]
spec fn encoded_by<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    values: Seq<FieldValue>,
    encoded: Seq<[u8; 128]>,
    encode: F,
) -> bool {
    let maps = maps_among(values);
    &&& encoded.len() == maps.len()
    &&& forall|i: int|
        0 <= i < maps.len() ==> encode.ensures((&#[trigger] maps[i],), Ok(encoded[i]))
}

/// **`bytes` is parameter `b`, made from the arguments `slots[from..to]`**: each field from its own
/// argument, each tensor map as `encode` gave it for the map that the argument makes.
#[verifier::prophetic]
spec fn struct_from<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    slots: Seq<Slot>,
    from: int,
    to: int,
    b: ByValue,
    bytes: Seq<u8>,
    encode: F,
) -> bool {
    exists|values: Seq<FieldValue>, encoded: Seq<[u8; 128]>|
        #![trigger fields_are(slots, from, b, values), encoded_by(values, encoded, encode)]
        fields_are(slots, from, b, values) && encoded_by(values, encoded, encode) && struct_is(
            slots,
            from,
            b,
            encoded,
            bytes,
        ) && to == from + values.len()
}

/// Parameter `p` is word `w`, made from the arguments from `at[p]` up to `at[p + 1]`: one argument
/// for a parameter of its own, or those of the parameter's entry in `by_value`.
#[verifier::prophetic]
spec fn word_is<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    slots: Seq<Slot>,
    sizes: Seq<usize>,
    by_value: Seq<ByValue>,
    at: Seq<int>,
    p: int,
    w: Passed,
    encode: F,
) -> bool {
    match w {
        Passed::Plain(s) => {
            &&& 0 <= at[p] < slots.len() && at[p + 1] == at[p] + 1
            &&& s == slots[at[p]] && plain_fits(s, sizes[p] as int)
        },
        Passed::Struct(bytes) => {
            &&& bytes@.len() == sizes[p]
            &&& exists|k: int|
                0 <= k < by_value.len() && (#[trigger] by_value[k]).param == p && struct_from(
                    slots,
                    at[p],
                    at[p + 1],
                    by_value[k],
                    bytes@,
                    encode,
                )
        },
    }
}

/// The first `n` words are those of the first `n` parameters, whose arguments are the first
/// `at[n]`.
#[verifier::prophetic]
spec fn words_to<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    slots: Seq<Slot>,
    sizes: Seq<usize>,
    by_value: Seq<ByValue>,
    at: Seq<int>,
    words: Seq<Passed>,
    encode: F,
) -> bool {
    &&& at.len() == words.len() + 1 && at[0] == 0
    &&& forall|p: int|
        0 <= p < words.len() ==> word_is(slots, sizes, by_value, at, p, #[trigger] words[p], encode)
}

/// **`words` are what a launch with the arguments `slots` passes to a kernel of parameter sizes
/// `sizes`** that takes `by_value` by value: one word per parameter, of its size; the arguments are
/// used in order, each once and all of them; and every entry of `by_value` is a parameter that is
/// passed as a struct.
#[verifier::prophetic]
pub closed spec fn words_are<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    slots: Seq<Slot>,
    sizes: Seq<usize>,
    by_value: Seq<ByValue>,
    words: Seq<Passed>,
    encode: F,
) -> bool {
    &&& words.len() == sizes.len()
    &&& exists|at: Seq<int>| #[trigger]
        words_to(slots, sizes, by_value, at, words, encode) && at[words.len() as int] == slots.len()
    &&& forall|k: int|
        0 <= k < by_value.len() ==> (#[trigger] by_value[k]).param < words.len()
            && words[by_value[k].param as int] is Struct
}

/// Whether argument `slot`, `s`, can be a parameter of `size` bytes.
fn check_plain<E>(slot: usize, s: &Slot, size: usize) -> (r: Result<(), PackingRefusal<E>>)
    ensures
        r is Ok ==> plain_fits(*s, size as int),
{
    match *s {
        Slot::Ptr(_) | Slot::Null => if size != 8 {
            return Err(PackingRefusal::Size { slot });
        },
        Slot::Scalar { value, width } => {
            if width < 1 || width > 8 || width as usize != size {
                return Err(PackingRefusal::Size { slot });
            }
            if width < 8 && value >> ((8 * width as u32) as u64) != 0 {
                return Err(PackingRefusal::Value { slot });
            }
        },
    }
    Ok(())
}

/// Whether each argument can be the parameter at its place.
fn check_given<E>(slots: &[Slot], sizes: &[usize]) -> (r: Result<(), PackingRefusal<E>>)
    ensures
        r is Ok ==> slots@.len() == sizes@.len() && forall|i: int|
            0 <= i < slots@.len() ==> plain_fits(#[trigger] slots@[i], sizes@[i] as int),
{
    if slots.len() != sizes.len() {
        return Err(PackingRefusal::Count { given: slots.len(), declared: sizes.len() });
    }
    let mut i: usize = 0;
    while i < slots.len()
        invariant
            i <= slots@.len() && slots@.len() == sizes@.len(),
            forall|j: int| 0 <= j < i ==> plain_fits(#[trigger] slots@[j], sizes@[j] as int),
        decreases slots@.len() - i,
    {
        check_plain::<E>(i, &slots[i], sizes[i])?;
        i += 1;
    }
    Ok(())
}

/// Arguments that can each be the parameter at their place are the words of a kernel that takes
/// nothing by value.
proof fn lemma_as_given<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    slots: Seq<Slot>,
    sizes: Seq<usize>,
    by_value: Seq<ByValue>,
    encode: F,
)
    requires
        by_value.len() == 0 && slots.len() == sizes.len(),
        forall|i: int| 0 <= i < slots.len() ==> plain_fits(#[trigger] slots[i], sizes[i] as int),
    ensures
        words_are(slots, sizes, by_value, words_of(PassedWords::AsGiven, slots), encode),
{
    let words = words_of(PassedWords::AsGiven, slots);
    let at = Seq::new(slots.len() + 1, |i: int| i);
    assert forall|p: int| 0 <= p < words.len() implies word_is(
        slots,
        sizes,
        by_value,
        at,
        p,
        #[trigger] words[p],
        encode,
    ) by {
        assert(words[p] == Passed::Plain(slots[p]));
        assert(plain_fits(slots[p], sizes[p] as int));
    }
    assert(words_to(slots, sizes, by_value, at, words, encode));
}

/// The driver's bytes of each tensor map of `values`, whose arguments start at `from`.
fn encode_maps<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    values: &[FieldValue],
    from: usize,
    encode: &F,
) -> (r: Result<Vec<[u8; 128]>, PackingRefusal<E>>)
    requires
        forall|m: &MapAt| encode.requires((m,)),
        from + values@.len() <= usize::MAX,
    ensures
        r matches Ok(x) ==> encoded_by(values@, x@, *encode),
{
    let mut out: Vec<[u8; 128]> = Vec::new();
    let mut i: usize = 0;
    assert(values@.take(0) =~= Seq::<FieldValue>::empty());
    while i < values.len()
        invariant
            i <= values@.len() && from + values@.len() <= usize::MAX,
            forall|m: &MapAt| encode.requires((m,)),
            encoded_by(values@.take(i as int), out@, *encode),
        decreases values@.len() - i,
    {
        let ghost was = values@.take(i as int);
        assert(values@.take(i + 1).drop_last() =~= was && values@.take(i + 1).last()
            == values@[i as int]);
        if let FieldValue::Map(m) = &values[i] {
            match encode(m) {
                Ok(x) => out.push(x),
                Err(err) => return Err(PackingRefusal::Encode { slot: from + i, err }),
            }
        }
        i += 1;
    }
    assert(values@.take(i as int) =~= values@);
    Ok(out)
}

/// The bytes of parameter `b`, of `size` bytes, from the arguments from `from` on, and the index
/// after its last argument.
fn struct_word<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    slots: &[Slot],
    from: usize,
    b: &ByValue,
    size: usize,
    encode: &F,
) -> (r: Result<(Vec<u8>, usize), PackingRefusal<E>>)
    requires
        forall|m: &MapAt| encode.requires((m,)),
        from <= slots@.len() < usize::MAX,
    ensures
        r matches Ok(x) ==> x.0@.len() == size && from <= x.1 <= slots@.len() && struct_from(
            slots@,
            from as int,
            x.1 as int,
            *b,
            x.0@,
            *encode,
        ),
{
    let param = b.param;
    if b.fields.bytes as usize != size {
        return Err(PackingRefusal::Size { slot: from });
    }
    if !check_by_value(b) {
        return Err(
            if check_struct(&b.fields) {
                PackingRefusal::Maps { param }
            } else {
                PackingRefusal::ByValue { param }
            },
        );
    }
    let (values, to) = match field_values(slots, from, b) {
        Ok(x) => x,
        Err(r) => return Err(
            match r {
                FieldRefused::Count => PackingRefusal::Count {
                    given: slots.len(),
                    declared: slots.len() + 1,
                },
                FieldRefused::Size { slot } => PackingRefusal::Size { slot },
                FieldRefused::Kind { slot } => PackingRefusal::Kind { slot },
                FieldRefused::Value { slot } => PackingRefusal::Value { slot },
                FieldRefused::Map { slot } => PackingRefusal::Map { slot },
            },
        ),
    };
    proof {
        crate::layout::fields::lemma_fields_within(slots@, from as int, *b, values@);
    }
    let encoded = encode_maps(values.as_slice(), from, encode)?;
    let Some(bytes) = struct_bytes(b, values.as_slice(), encoded.as_slice()) else {
        return Err(PackingRefusal::ByValue { param });
    };
    proof {
        crate::layout::fields::lemma_struct_size(slots@, from as int, *b, encoded@, bytes@);
    }
    Ok((bytes, to))
}

/// **What a launch passes to a kernel**, one word per parameter in order (`words_are`): each
/// parameter of `by_value` from the next arguments, one for each of its fields and tensor maps in
/// the order of their bytes; each other parameter from one argument. `encode` gives the driver's
/// bytes of a tensor map.
///
/// # Errors
/// Another number of arguments than the kernel takes, a size that differs, a number wider than its
/// width or its field, a table that does not cover its struct, a pointer for a number or a number
/// for a pointer in a struct, and a tensor map that nothing describes, that the driver may not be
/// asked for, or that it refuses.
pub fn launch_words<E, F: Fn(&MapAt) -> Result<[u8; 128], E>>(
    slots: &[Slot],
    sizes: &[usize],
    by_value: &[ByValue],
    encode: &F,
) -> (r: Result<PassedWords, PackingRefusal<E>>)
    requires
        forall|m: &MapAt| encode.requires((m,)),
    ensures
        r matches Ok(x) ==> words_are(slots@, sizes@, by_value@, words_of(x, slots@), *encode),
{
    let given = slots.len();
    if given == usize::MAX {
        return Err(PackingRefusal::Count { given, declared: sizes.len() });
    }
    if by_value.len() == 0 {
        check_given::<E>(slots, sizes)?;
        proof {
            lemma_as_given(slots@, sizes@, by_value@, *encode);
        }
        return Ok(PassedWords::AsGiven);
    }
    let mut out: Vec<Passed> = Vec::with_capacity(sizes.len());
    let (mut next, mut listed): (usize, usize) = (0, 0);
    let ghost mut at: Seq<int> = seq![0int];
    while out.len() < sizes.len()
        invariant
            forall|m: &MapAt| encode.requires((m,)),
            given == slots@.len() < usize::MAX && next <= slots@.len(),
            out@.len() <= sizes@.len() && listed <= by_value@.len(),
            words_to(slots@, sizes@, by_value@, at, out@, *encode),
            at[out@.len() as int] == next,
            forall|k: int|
                0 <= k < listed ==> (#[trigger] by_value@[k]).param < out@.len()
                    && out@[by_value@[k].param as int] is Struct,
        decreases sizes@.len() - out@.len(),
    {
        let p = out.len();
        let ghost (was, before) = (out@, at);
        if listed < by_value.len() && by_value[listed].param as usize == p {
            let (bytes, to) = struct_word(slots, next, &by_value[listed], sizes[p], encode)?;
            out.push(Passed::Struct(bytes));
            next = to;
            listed += 1;
        } else {
            if next >= given {
                return Err(PackingRefusal::Count { given, declared: next + 1 });
            }
            check_plain::<E>(next, &slots[next], sizes[p])?;
            out.push(Passed::Plain(slots[next]));
            next += 1;
        }
        proof {
            at = at.push(next as int);
            assert forall|q: int| 0 <= q < out@.len() implies word_is(
                slots@,
                sizes@,
                by_value@,
                at,
                q,
                #[trigger] out@[q],
                *encode,
            ) by {
                if q < was.len() {
                    assert(out@[q] == was[q] && at[q] == before[q] && at[q + 1] == before[q + 1]);
                    assert(word_is(slots@, sizes@, by_value@, before, q, was[q], *encode));
                }
            }
        }
    }
    if listed < by_value.len() {
        return Err(PackingRefusal::ByValue { param: by_value[listed].param });
    }
    if next != given {
        return Err(PackingRefusal::Count { given, declared: next });
    }
    Ok(PassedWords::Each(out))
}

} // verus!
