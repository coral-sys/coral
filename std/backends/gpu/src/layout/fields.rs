//! **From a launch's arguments to a struct's bytes.** A struct's arguments are consecutive.
//! [`field_values`] gives the k-th of them to the struct's k-th run that takes an argument, and
//! [`struct_bytes`] puts each value's bytes where its run lies. Between the two the caller has the
//! driver encode the tensor maps ([`crate::pack::launch_args`]).
use crate::layout::{map_at, number_bytes, pack_struct, sizes_of, takes_one, ByValue, Holds, MapAt};
#[cfg(verus_keep_ghost)]
use crate::layout::{
    byte_at, encodable, end_of, fits, in_span, lemma_taken_grows, low_bytes, maps_in, named,
    packed, packed_to, steps_at, struct_ok, taken, takes, ByteRun, Map,
};
use vstd::prelude::*;

verus! {

/// One resolved launch argument. A launch lists them in the kernel's declared order.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Slot {
    /// A device address (a buffer's base plus the slot's offset): 8 bytes.
    Ptr(u64),
    /// A value of `width` bytes (1 to 8), little-endian; `value` has no bit set at or above
    /// `8 * width`.
    Scalar {
        /// The value.
        value: u64,
        /// Its width in bytes.
        width: u8,
    },
    /// A null pointer, or a pointer slot that the kernel leaves unused: passed as 0.
    Null,
}

/// The value of a run that takes an argument.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FieldValue {
    /// The bytes of a pointer, a number or a flag.
    Bytes(Vec<u8>),
    /// A tensor map, which the driver encodes.
    Map(MapAt),
}

/// Why a struct's arguments cannot fill its fields; `slot` is the argument's index in the launch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FieldRefused {
    /// The launch has no such argument.
    Count,
    /// The argument's width is not the field's.
    Size {
        /// The argument's index.
        slot: usize,
    },
    /// A number for a pointer's field, or a pointer for a number's.
    Kind {
        /// The argument's index.
        slot: usize,
    },
    /// The number does not fit its field.
    Value {
        /// The argument's index.
        slot: usize,
    },
    /// A tensor map cannot be made: its argument is no pointer, the parameter does not describe the
    /// map, one of its sizes has no value at this launch, or the driver may not be asked to encode
    /// it. When the struct's sizes cannot be computed at all, `slot` is the struct's first
    /// argument.
    Map {
        /// The argument's index.
        slot: usize,
    },
}

/// The value that `s` passes: an address, a number, or 0 for a null.
///
/// A null may also fill a number's field of 8 bytes, on purpose: a null pointer and the number 0
/// have the same bytes.
pub closed spec fn number_of(s: Slot) -> u64 {
    match s {
        Slot::Ptr(addr) => addr,
        Slot::Null => 0,
        Slot::Scalar { value, .. } => value,
    }
}

/// The width of `s` in bytes.
pub closed spec fn width_of(s: Slot) -> int {
    match s {
        Slot::Scalar { width, .. } => width as int,
        _ => 8,
    }
}

/// `s` may fill a field of `bytes` bytes: it has the field's width, or it is a 4-byte number for a
/// narrower field, since a plan has no narrower number.
pub closed spec fn may_fill(s: Slot, bytes: int) -> bool {
    width_of(s) == bytes || (width_of(s) == 4 && bytes < 4)
}

/// The value of `s` as a size of a tensor map: a scalar of 1 to 8 bytes whose sign bit is clear,
/// since a negative number is no size. `None` for any other argument.
pub closed spec fn size_number(s: Slot) -> Option<u64> {
    match s {
        Slot::Scalar { value, width } => if 1 <= width <= 8 && value >> ((8 * width - 1) as u64)
            == 0 {
            Some(value)
        } else {
            None
        },
        _ => None,
    }
}

/// [`size_number`] of each argument.
pub closed spec fn numbers(slots: Seq<Slot>) -> Seq<Option<u64>> {
    slots.map_values(|s: Slot| size_number(s))
}

/// How many of the first `n` runs take an argument.
pub closed spec fn args_in(spans: Seq<ByteRun>, n: int) -> nat
    decreases n,
{
    if n <= 0 {
        0
    } else {
        args_in(spans, n - 1) + if takes(spans[n - 1].run) {
            1nat
        } else {
            0nat
        }
    }
}

/// `m` is map `d` at one launch: made from address `addr` with the launch's `sizes`, and one that
/// the driver may be asked to encode.
pub closed spec fn map_is(m: MapAt, d: Map, sizes: Seq<u64>, addr: u64) -> bool {
    &&& encodable(m) && m.addr == addr
    &&& named(m.dims@, d.dims@, sizes) && named(m.strides@, d.strides@, sizes) && named(
        m.tile@,
        d.tile@,
        sizes,
    )
    &&& m.elem == d.elem && m.swizzle == d.swizzle && m.l2 == d.l2 && m.fill == d.fill
}

/// **`v` is the value of run `i` of `b` when it is given argument `s`.** A pointer's field takes
/// only a pointer or a null, a number's field never takes a pointer, and an address that the
/// backend supplies is never null.
pub closed spec fn field_is(b: ByValue, i: int, s: Slot, sizes: Seq<u64>, v: FieldValue) -> bool {
    let r = b.fields.spans@[i];
    match r.run {
        Holds::Pointer { .. } => {
            &&& (s is Ptr || s is Null) && may_fill(s, r.bytes as int)
            &&& v matches FieldValue::Bytes(x) && x@ == low_bytes(number_of(s), r.bytes as int)
        },
        Holds::Owned { .. } => {
            &&& s is Ptr && r.bytes == 8
            &&& v matches FieldValue::Bytes(x) && x@ == low_bytes(number_of(s), 8)
        },
        Holds::Number => {
            &&& (s is Scalar || s is Null) && may_fill(s, r.bytes as int) && fits(
                number_of(s),
                r.bytes as int,
            )
            &&& v matches FieldValue::Bytes(x) && x@ == low_bytes(number_of(s), r.bytes as int)
        },
        Holds::Flag => {
            &&& s is Scalar && may_fill(s, 1) && number_of(s) <= 1
            &&& v matches FieldValue::Bytes(x) && x@ == low_bytes(number_of(s), 1)
        },
        Holds::Map => {
            &&& s is Ptr
            &&& v matches FieldValue::Map(m) && map_is(
                m,
                b.maps@[maps_in(b.fields.spans@, i) as int],
                sizes,
                number_of(s),
            )
        },
        Holds::Pad | Holds::Unread => true,
    }
}

/// **The k-th run of `b` that takes an argument gets argument `from + k`**, and `out[k]` is its
/// value.
pub closed spec fn fields_are(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    out: Seq<FieldValue>,
) -> bool {
    let spans = b.fields.spans@;
    let sizes = steps_at(b.steps@, numbers(slots), b.steps@.len() as int);
    &&& out.len() == args_in(spans, spans.len() as int) && from + out.len() <= slots.len()
        && sizes is Some
    &&& forall|i: int|
        0 <= i < spans.len() && takes((#[trigger] spans[i]).run) ==> field_is(
            b,
            i,
            slots[from + args_in(spans, i)],
            sizes->0,
            out[args_in(spans, i) as int],
        )
}

/// Byte `k` of run `i` of `b`, whose arguments start at `from`: the argument's own byte for an
/// address, a number or a flag, the driver's for a tensor map, and 0 for any other run.
pub closed spec fn run_byte(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    encoded: Seq<[u8; 128]>,
    i: int,
    k: int,
) -> u8 {
    let spans = b.fields.spans@;
    match spans[i].run {
        Holds::Number | Holds::Pointer { .. } | Holds::Owned { .. } | Holds::Flag => low_bytes(
            number_of(slots[from + args_in(spans, i)]),
            spans[i].bytes as int,
        )[k],
        Holds::Map => encoded[maps_in(spans, i) as int]@[k],
        Holds::Pad | Holds::Unread => 0,
    }
}

/// **`out` is the struct `b`**, whose arguments start at `from`: it has the struct's size, and each
/// byte of each run is [`run_byte`].
pub closed spec fn struct_is(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    encoded: Seq<[u8; 128]>,
    out: Seq<u8>,
) -> bool {
    let spans = b.fields.spans@;
    &&& out.len() == b.fields.bytes
    &&& forall|i: int, k: int|
        #![trigger spans[i], out[spans[i].at + k]]
        0 <= i < spans.len() && 0 <= k < spans[i].bytes ==> out[spans[i].at + k] == run_byte(
            slots,
            from,
            b,
            encoded,
            i,
            k,
        )
}

/// When run `i`, which takes an argument, is among the first `n`, `args_in` and `taken` at `n`
/// count it and its bytes.
proof fn lemma_args_in(spans: Seq<ByteRun>, i: int, n: int)
    requires
        0 <= i < n,
        takes(spans[i].run),
    ensures
        args_in(spans, i) < args_in(spans, n),
        0 <= taken(spans, i) && taken(spans, i) + spans[i].bytes <= taken(spans, n),
    decreases n,
{
    if i < n - 1 {
        lemma_args_in(spans, i, n - 1);
    } else {
        lemma_taken_grows(spans, i, i);
    }
}

/// Of the first `n` runs of `b`, each that takes an argument has its own value in `out`.
#[verifier::opaque]
spec fn values_to(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    sizes: Seq<u64>,
    out: Seq<FieldValue>,
    n: int,
) -> bool {
    let spans = b.fields.spans@;
    forall|k: int|
        0 <= k < n && takes((#[trigger] spans[k]).run) ==> field_is(
            b,
            k,
            slots[from + args_in(spans, k)],
            sizes,
            out[args_in(spans, k) as int],
        )
}

/// `values_to` holds of 0 runs and no values.
proof fn lemma_no_value(slots: Seq<Slot>, from: int, b: ByValue, sizes: Seq<u64>)
    ensures
        values_to(slots, from, b, sizes, Seq::empty(), 0),
{
    reveal(values_to);
}

/// `values_to` of all runs is `fields_are`.
proof fn lemma_values_are(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    sizes: Seq<u64>,
    out: Seq<FieldValue>,
)
    requires
        values_to(slots, from, b, sizes, out, b.fields.spans@.len() as int),
        out.len() == args_in(b.fields.spans@, b.fields.spans@.len() as int) && from + out.len()
            <= slots.len(),
        steps_at(b.steps@, numbers(slots), b.steps@.len() as int) == Some(sizes),
    ensures
        fields_are(slots, from, b, out),
{
    hide(field_is);
    reveal(values_to);
}

/// Handling run `i` extends `values_to` from `i` runs to `i + 1`.
proof fn lemma_value_step(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    sizes: Seq<u64>,
    before: Seq<FieldValue>,
    out: Seq<FieldValue>,
    i: int,
)
    requires
        0 <= i < b.fields.spans@.len() && before.len() == args_in(b.fields.spans@, i),
        values_to(slots, from, b, sizes, before, i),
        takes(b.fields.spans@[i].run) ==> out.drop_last() == before && out.len() == before.len() + 1
            && field_is(b, i, slots[from + before.len()], sizes, out.last()),
        !takes(b.fields.spans@[i].run) ==> out == before,
    ensures
        values_to(slots, from, b, sizes, out, i + 1),
{
    hide(field_is);
    reveal(values_to);
    let spans = b.fields.spans@;
    assert forall|k: int| 0 <= k < i + 1 && takes((#[trigger] spans[k]).run) implies field_is(
        b,
        k,
        slots[from + args_in(spans, k)],
        sizes,
        out[args_in(spans, k) as int],
    ) by {
        if k < i {
            lemma_args_in(spans, k, i);
            assert(out[args_in(spans, k) as int] == before[args_in(spans, k) as int]);
        }
    }
}

/// Executable form of `numbers`.
fn numbers_of(slots: &[Slot]) -> (r: Vec<Option<u64>>)
    ensures
        r@ == numbers(slots@),
{
    let mut out: Vec<Option<u64>> = Vec::new();
    let mut i: usize = 0;
    while i < slots.len()
        invariant
            i <= slots@.len() && out@.len() == i,
            forall|k: int| 0 <= k < i ==> #[trigger] out@[k] == size_number(slots@[k]),
        decreases slots@.len() - i,
    {
        let number = match slots[i] {
            Slot::Scalar { value, width } => if 1 <= width && width <= 8 && value >> (8
                * width as u64 - 1) == 0 {
                Some(value)
            } else {
                None
            },
            _ => None,
        };
        out.push(number);
        i += 1;
    }
    assert(out@ =~= numbers(slots@));
    out
}

/// The value of run `i` of `b`, which takes an argument, from argument `s`, at index `slot` of the
/// launch. `maps` is the number of maps in the runs before it.
fn field_value(b: &ByValue, i: usize, maps: usize, s: Slot, slot: usize, sizes: &[u64]) -> (r:
    Result<FieldValue, FieldRefused>)
    requires
        i < b.fields.spans@.len() && maps == maps_in(b.fields.spans@, i as int),
    ensures
        r matches Ok(v) ==> field_is(*b, i as int, s, sizes@, v),
{
    let run = b.fields.spans[i];
    let (value, width) = match s {
        Slot::Ptr(addr) => (addr, 8u32),
        Slot::Null => (0u64, 8u32),
        Slot::Scalar { value, width } => (value, width as u32),
    };
    let bytes = match run.run {
        Holds::Map => {
            if !matches!(s, Slot::Ptr(_)) || maps >= b.maps.len() {
                return Err(FieldRefused::Map { slot });
            }
            return match map_at(&b.maps[maps], sizes, value) {
                Some(m) => Ok(FieldValue::Map(m)),
                None => Err(FieldRefused::Map { slot }),
            };
        },
        Holds::Flag => {
            if !matches!(s, Slot::Scalar { .. }) {
                return Err(FieldRefused::Size { slot });
            }
            if value > 1 {
                return Err(FieldRefused::Value { slot });
            }
            1
        },
        _ => run.bytes,
    };
    if width != bytes && (width != 4 || bytes >= 4) {
        return Err(FieldRefused::Size { slot });
    }
    let kind_fits = match run.run {
        Holds::Pointer { .. } => !matches!(s, Slot::Scalar { .. }),
        Holds::Owned { .. } => matches!(s, Slot::Ptr(_)),
        _ => !matches!(s, Slot::Ptr(_)),
    };
    if !kind_fits {
        return Err(FieldRefused::Kind { slot });
    }
    match number_bytes(value, bytes) {
        Some(x) => Ok(FieldValue::Bytes(x)),
        None => Err(FieldRefused::Value { slot }),
    }
}

/// **The values of the fields and tensor maps of `b`**, one for each run that takes an argument, in
/// the order of their bytes. They are taken from the launch's arguments from index `from` on. Also
/// returns the index after the last argument taken.
///
/// # Errors
/// An argument is missing, has another width or kind than its field, does not fit it, or makes no
/// tensor map.
pub fn field_values(slots: &[Slot], from: usize, b: &ByValue) -> (r: Result<
    (Vec<FieldValue>, usize),
    FieldRefused,
>)
    ensures
        r matches Ok(x) ==> fields_are(slots@, from as int, *b, x.0@) && x.1 == from + x.0@.len(),
{
    let known = numbers_of(slots);
    let Some(sizes) = sizes_of(b.steps.as_slice(), known.as_slice()) else {
        return Err(FieldRefused::Map { slot: from });
    };
    if from > slots.len() {
        return Err(FieldRefused::Count);
    }
    let ghost spans = b.fields.spans@;
    let mut out: Vec<FieldValue> = Vec::new();
    let mut maps: usize = 0;
    let mut next: usize = from;
    let mut i: usize = 0;
    proof {
        assert(out@ =~= Seq::empty());
        lemma_no_value(slots@, from as int, *b, sizes@);
    }
    while i < b.fields.spans.len()
        invariant
            spans == b.fields.spans@ && i <= spans.len(),
            out@.len() == args_in(spans, i as int) && next == from + out@.len() && next
                <= slots@.len(),
            maps == maps_in(spans, i as int) && maps <= i,
            values_to(slots@, from as int, *b, sizes@, out@, i as int),
        decreases spans.len() - i,
    {
        let run = b.fields.spans[i].run;
        if takes_one(run) {
            if next >= slots.len() {
                return Err(FieldRefused::Count);
            }
            let v = field_value(b, i, maps, slots[next], next, sizes.as_slice())?;
            let ghost before = out@;
            out.push(v);
            next += 1;
            proof {
                assert(out@.drop_last() =~= before);
                lemma_value_step(slots@, from as int, *b, sizes@, before, out@, i as int);
            }
        } else {
            proof {
                lemma_value_step(slots@, from as int, *b, sizes@, out@, out@, i as int);
            }
        }
        if matches!(run, Holds::Map) {
            maps += 1;
        }
        i += 1;
    }
    proof {
        lemma_values_are(slots@, from as int, *b, sizes@, out@);
    }
    Ok((out, next))
}

/// Byte `k` of value `v`; if `v` is a map, its encoding is `encoded[m]`.
spec fn value_byte(v: FieldValue, encoded: Seq<[u8; 128]>, m: int, k: int) -> u8 {
    match v {
        FieldValue::Bytes(x) => x@[k],
        FieldValue::Map(_) => encoded[m]@[k],
    }
}

/// Appends the bytes `more` to `out`.
fn append(out: &mut Vec<u8>, more: &[u8])
    ensures
        final(out)@ == old(out)@ + more@,
{
    let ghost start = out@;
    let mut k: usize = 0;
    assert(out@ =~= start + more@.subrange(0, 0));
    while k < more.len()
        invariant
            k <= more@.len() && out@ == start + more@.subrange(0, k as int),
        decreases more@.len() - k,
    {
        out.push(more[k]);
        k += 1;
        assert(out@ =~= start + more@.subrange(0, k as int));
    }
    assert(more@.subrange(0, k as int) =~= more@);
}

/// **The bytes of struct `b`** from its values and from the driver's encodings of its tensor maps,
/// in the order of the maps. With the values that [`field_values`] gives, each run holds the bytes
/// of its own argument. `None` when `struct_ok` does not hold of the struct's table, or when a
/// value or an encoding is missing or has another number of bytes than its run.
pub fn struct_bytes(b: &ByValue, values: &[FieldValue], encoded: &[[u8; 128]]) -> (r: Option<
    Vec<u8>,
>)
    ensures
        r matches Some(out) ==> forall|slots: Seq<Slot>, from: int| #[trigger]
            fields_are(slots, from, *b, values@) ==> struct_is(slots, from, *b, encoded@, out@),
{
    let ghost spans = b.fields.spans@;
    let mut args: Vec<u8> = Vec::new();
    let mut maps: usize = 0;
    let mut next: usize = 0;
    let mut i: usize = 0;
    while i < b.fields.spans.len()
        invariant
            spans == b.fields.spans@ && i <= spans.len(),
            args@.len() == taken(spans, i as int) && next == args_in(spans, i as int) && next <= i,
            maps == maps_in(spans, i as int) && maps <= i,
            forall|j: int, k: int|
                #![trigger spans[j], args@[taken(spans, j) + k]]
                0 <= j < i && takes(spans[j].run) && 0 <= k < spans[j].bytes ==> args@[taken(
                    spans,
                    j,
                ) + k] == value_byte(
                    values@[args_in(spans, j) as int],
                    encoded@,
                    maps_in(spans, j) as int,
                    k,
                ),
        decreases spans.len() - i,
    {
        let run = b.fields.spans[i];
        if takes_one(run.run) {
            if next >= values.len() {
                return None;
            }
            let more: &[u8] = match &values[next] {
                FieldValue::Bytes(x) => x.as_slice(),
                FieldValue::Map(_) => {
                    if maps >= encoded.len() {
                        return None;
                    }
                    encoded[maps].as_slice()
                },
            };
            if more.len() != run.bytes as usize {
                return None;
            }
            let ghost before = args@;
            append(&mut args, more);
            next += 1;
            proof {
                assert forall|j: int, k: int|
                    #![trigger spans[j], args@[taken(spans, j) + k]]
                    0 <= j < i + 1 && takes(spans[j].run) && 0 <= k
                        < spans[j].bytes implies args@[taken(spans, j) + k] == value_byte(
                    values@[args_in(spans, j) as int],
                    encoded@,
                    maps_in(spans, j) as int,
                    k,
                ) by {
                    if j < i {
                        lemma_args_in(spans, j, i as int);
                        assert(args@[taken(spans, j) + k] == before[taken(spans, j) + k]);
                    }
                }
            }
        }
        if matches!(run.run, Holds::Map) {
            maps += 1;
        }
        i += 1;
    }
    let out = pack_struct(&b.fields, args.as_slice())?;
    proof {
        assert forall|slots: Seq<Slot>, from: int| #[trigger]
            fields_are(slots, from, *b, values@) implies struct_is(
            slots,
            from,
            *b,
            encoded@,
            out@,
        ) by {
            assert forall|i: int, k: int|
                #![trigger spans[i], out@[spans[i].at + k]]
                0 <= i < spans.len() && 0 <= k < spans[i].bytes implies out@[spans[i].at + k]
                == run_byte(slots, from, *b, encoded@, i, k) by {
                lemma_run_packed(*b, args@, out@, i, k);
            }
        }
    }
    Some(out)
}

/// Byte `k` of run `i` in the packed struct is the run's own byte of `args`, or 0.
proof fn lemma_run_packed(b: ByValue, args: Seq<u8>, out: Seq<u8>, i: int, k: int)
    requires
        struct_ok(b.fields) && packed(b.fields, args, out),
        0 <= i < b.fields.spans@.len() && 0 <= k < b.fields.spans@[i].bytes,
    ensures
        ({
            let r = b.fields.spans@[i];
            out[r.at + k] == if takes(r.run) {
                args[taken(b.fields.spans@, i) + k]
            } else {
                0u8
            }
        }),
{
    reveal(packed_to);
    let r = b.fields.spans@[i];
    assert(in_span(r, r.at + k) && end_of(r) == r.at + r.bytes);
    assert(out[r.at + k] == byte_at(b.fields.spans@, args, i, r.at + k));
}

/// The values of a struct are of arguments that the launch has.
pub(crate) proof fn lemma_fields_within(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    values: Seq<FieldValue>,
)
    requires
        fields_are(slots, from, b, values),
    ensures
        from + values.len() <= slots.len(),
{
}

/// A struct has its table's size.
pub(crate) proof fn lemma_struct_size(
    slots: Seq<Slot>,
    from: int,
    b: ByValue,
    encoded: Seq<[u8; 128]>,
    out: Seq<u8>,
)
    requires
        struct_is(slots, from, b, encoded, out),
    ensures
        out.len() == b.fields.bytes,
{
}

} // verus!
