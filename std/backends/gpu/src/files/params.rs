//! **What a manifest's `param` lines and its struct tables say of each parameter**: that one
//! argument fills it, and of what kind, or which rows it has. A flag (`bool`) has one row of one
//! byte, and a tensor map (`tmap`) one row of 128. A struct (`b<bytes>`) has the rows of its table,
//! `<entry>.fields`.
#![allow(
    clippy::len_zero,
    clippy::vec_init_then_push,
    reason = "Verus has no specification for a slice's is_empty, nor for vec! of one value"
)]
use super::{bytes_of, says, ManifestFault};
#[cfg(verus_keep_ghost)]
use super::{float_word, ptr_word, range32_word, seen, word};
use crate::layout::args::ParamSays;
#[cfg(verus_keep_ghost)]
use crate::layout::args::boxes::boxes_in_rows;
use crate::layout::lines::table_of;
#[cfg(verus_keep_ghost)]
use crate::layout::lines::table_says;
#[cfg(verus_keep_ghost)]
use crate::layout::struct_ok;
use crate::layout::{check_struct, ByteRun, Holds, StructBytes};
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};
use coral_kernel_manifest::{AbiLine, ManifestSpan, ParamLine};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

verus! {

/// The kind `bool`.
pub(super) open spec fn bool_word() -> Seq<u8> {
    seq![98u8, 111, 111, 108]
}

/// The bytes and the kind of a parameter that one argument fills and whose kind word is `w`: a
/// pointer, with the hint if `near`, an unused slot (`null`), an integer or a float. `None` for any
/// other word: a parameter passed by value (a flag, a tensor map or a struct).
pub(super) open spec fn kind_said(w: Seq<u8>, near: bool) -> Option<(u64, ArgumentKind)> {
    if w == ptr_word() {
        Some((8, ArgumentKind::Pointer { near }))
    } else if w == seq![110u8, 117, 108, 108] {
        Some((8, ArgumentKind::Unused))
    } else if w == seq![105u8, 54, 52] || w == seq![117u8, 54, 52] {
        Some((8, ArgumentKind::Number { width: 8 }))
    } else if w == seq![105u8, 51, 50] || w == seq![117u8, 51, 50] || w == float_word() {
        Some((4, ArgumentKind::Number { width: 4 }))
    } else {
        None
    }
}

/// What holds of every `param` line `p` and its `abi` line `a`. The only hint is `range32`, on a
/// pointer. The number divides 256; it is 1 for a float, whose bits are no number to divide, and
/// for a flag, which would otherwise always be 0. A parameter that one argument fills has the bytes
/// of its kind.
spec fn line_said(b: Seq<u8>, p: ParamLine, a: AbiLine) -> bool {
    &&& p.hint matches Some(h) ==> word(b, h) == range32_word() && word(b, p.kind) == ptr_word()
    &&& p.divisibility > 0 && 256int % (p.divisibility as int) == 0 && (word(b, p.kind)
        == float_word() || word(b, p.kind) == bool_word() ==> p.divisibility == 1)
    &&& kind_said(word(b, p.kind), p.hint is Some) matches Some((bytes, _)) ==> a.size == bytes
}

/// No two parameters have the same name, so a line that names a parameter means one.
spec fn names_apart(b: Seq<u8>, params: Seq<ParamLine>) -> bool {
    forall|p: int, q: int|
        0 <= p < q < params.len() ==> #[trigger] word(b, params[p].name) != #[trigger] word(
            b,
            params[q].name,
        )
}

/// There is an `abi` line for each `param` line, `line_said` holds of every such pair, and no two
/// parameters have the same name.
#[verifier::opaque]
pub(super) closed spec fn all_lines_said(
    b: Seq<u8>,
    params: Seq<ParamLine>,
    abis: Seq<AbiLine>,
) -> bool {
    &&& params.len() == abis.len() && forall|i: int|
        0 <= i < params.len() ==> line_said(b, #[trigger] params[i], abis[i])
    &&& names_apart(b, params)
}

/// The one run of a flag.
spec fn flag_row() -> ByteRun {
    ByteRun { at: 0, bytes: 1, run: Holds::Flag }
}

/// The kind `tmap`.
spec fn tmap_word() -> Seq<u8> {
    seq![116u8, 109, 97, 112]
}

/// The one run of a tensor map that is a parameter.
spec fn side_log_owner() -> ByteRun {
    ByteRun { at: 0, bytes: 128, run: Holds::Map }
}

/// The runs `rows` are a parameter of `size` bytes: they cover it, each byte once, and each lies
/// where such a value may (`struct_ok`).
spec fn whole(rows: Seq<ByteRun>, size: u64) -> bool {
    exists|s: StructBytes| #[trigger] struct_ok(s) && s.bytes == size && s.spans@ == rows
}

/// `r` is what lines `p` and `a` of manifest `b` and the table `table` say of the parameter: the
/// kind and the number of the one argument that fills it; the one row of a flag; the one row of a
/// tensor map, whose number is 16; or a struct's rows from the table. Rows cover the parameter's
/// bytes, each once.
spec fn param_said(
    b: Seq<u8>,
    p: ParamLine,
    a: AbiLine,
    table: Option<Seq<u8>>,
    r: ParamSays,
) -> bool {
    match kind_said(word(b, p.kind), p.hint is Some) {
        Some((_, kind)) => r == ParamSays::One(
            ArgumentRequirement { kind, multiple_of: p.divisibility },
        ),
        None => r matches ParamSays::Rows(x) && whole(x@, a.size) && if word(b, p.kind)
            == bool_word() {
            x@ == seq![flag_row()]
        } else if word(b, p.kind) == tmap_word() {
            p.divisibility == 16 && x@ == seq![side_log_owner()]
        } else {
            table matches Some(t) && table_says(t, word(b, p.name)) == Some(x@)
        },
    }
}

/// `says` is what is said of each parameter of the lines `params` and `abis`.
#[verifier::opaque]
pub(super) closed spec fn all_params_said(
    b: Seq<u8>,
    params: Seq<ParamLine>,
    abis: Seq<AbiLine>,
    table: Option<Seq<u8>>,
    says: Seq<ParamSays>,
) -> bool {
    says.len() == params.len() && says.len() == abis.len() && forall|i: int|
        0 <= i < says.len() ==> param_said(b, #[trigger] params[i], abis[i], table, says[i])
}

/// No parameter that one argument fills is a box: a tensor map is described by a run.
pub(super) proof fn lemma_no_box(
    b: Seq<u8>,
    params: Seq<ParamLine>,
    abis: Seq<AbiLine>,
    table: Option<Seq<u8>>,
    says: Seq<ParamSays>,
)
    requires
        all_params_said(b, params, abis, table, says),
    ensures
        boxes_in_rows(says),
{
    reveal(all_params_said);
    reveal(boxes_in_rows);
    assert forall|i: int| 0 <= i < says.len() implies (#[trigger] says[i] matches ParamSays::One(k)
        ==> !(k.kind is Box)) by {
        assert(param_said(b, params[i], abis[i], table, says[i]));
    }
}

/// Executable form of `kind_said`.
pub(super) fn parse_param_kind(b: &[u8], k: ManifestSpan, near: bool) -> (r: Option<
    (u64, ArgumentKind),
>)
    requires
        k.start <= k.end <= b@.len(),
    ensures
        r == kind_said(word(b@, k), near),
{
    let (ptr, null, i64s, u64s) = (
        [112u8, 116, 114],
        [110u8, 117, 108, 108],
        [105u8, 54, 52],
        [117u8, 54, 52],
    );
    let (i32s, u32s, f32s) = ([105u8, 51, 50], [117u8, 51, 50], [102u8, 51, 50]);
    assert(ptr@ =~= ptr_word() && null@ =~= seq![110u8, 117, 108, 108] && i64s@ =~= seq![
        105u8,
        54,
        52,
    ] && u64s@ =~= seq![117u8, 54, 52]);
    assert(i32s@ =~= seq![105u8, 51, 50] && u32s@ =~= seq![117u8, 51, 50] && f32s@
        =~= float_word());
    if says(b, k, ptr.as_slice()) {
        Some((8, ArgumentKind::Pointer { near }))
    } else if says(b, k, null.as_slice()) {
        Some((8, ArgumentKind::Unused))
    } else if says(b, k, i64s.as_slice()) || says(b, k, u64s.as_slice()) {
        Some((8, ArgumentKind::Number { width: 8 }))
    } else if says(b, k, i32s.as_slice()) || says(b, k, u32s.as_slice()) || says(
        b,
        k,
        f32s.as_slice(),
    ) {
        Some((4, ArgumentKind::Number { width: 4 }))
    } else {
        None
    }
}

/// **What the lines `p` and `a` of parameter `i` ask of the one argument that fills it**; `None`
/// for a parameter passed by value, which has rows. Refused:
///
/// - a hint that is not `range32` or not on a pointer;
/// - by the parameter's place, a number that does not divide 256, since the start of a buffer is
///   known to be a multiple of 256 and of nothing more, and a number over 1 on a float or a flag;
/// - a size that is not the kind's, so that two lines that slipped against each other are refused.
fn parse_scalar_param(b: &[u8], p: &ParamLine, a: &AbiLine, i: usize) -> (r: Result<
    Option<ArgumentRequirement>,
    ManifestFault,
>)
    ensures
        r matches Ok(x) ==> p.kind.start <= p.kind.end <= b@.len() && line_said(b@, *p, *a) && x
            == match kind_said(word(b@, p.kind), p.hint is Some) {
            Some((_, kind)) => Some(ArgumentRequirement { kind, multiple_of: p.divisibility }),
            None => None,
        },
{
    let (ptr, range32) = ([112u8, 116, 114], [114u8, 97, 110, 103, 101, 51, 50]);
    let (f32s, bools) = ([102u8, 51, 50], [98u8, 111, 111, 108]);
    assert(ptr@ =~= ptr_word() && range32@ =~= range32_word() && f32s@ =~= float_word() && bools@
        =~= bool_word());
    if p.kind.start > p.kind.end || p.kind.end > b.len() {
        return Err(ManifestFault::NotAManifest);
    }
    let said = parse_param_kind(b, p.kind, p.hint.is_some());
    if let Some((bytes, _)) = said {
        if a.size != bytes {
            return Err(ManifestFault::Slots);
        }
    }
    if let Some(h) = p.hint {
        if !says(b, p.kind, ptr.as_slice()) || !says(b, h, range32.as_slice()) {
            return Err(ManifestFault::Hint);
        }
    }
    let n = p.divisibility;
    if n == 0 || 256 % n != 0 {
        return Err(ManifestFault::Multiple(i));
    }
    if n != 1 && (says(b, p.kind, f32s.as_slice()) || says(b, p.kind, bools.as_slice())) {
        return Err(ManifestFault::Multiple(i));
    }
    match said {
        Some((_, kind)) => Ok(Some(ArgumentRequirement { kind, multiple_of: n })),
        None => Ok(None),
    }
}

/// Whether the runs `rows` are a parameter of `size` bytes, each byte once (`whole`).
fn is_whole(rows: &[ByteRun], size: u64) -> (r: bool)
    ensures
        r ==> whole(rows@, size),
{
    if size > 0xffff_ffff {
        return false;
    }
    let s = StructBytes { bytes: size as u32, spans: slice_to_vec(rows) };
    check_struct(&s)
}

/// The rows of parameter `i`, which is passed by value; `None` for a struct where no table is
/// given. Refused, by the parameter's place: a struct whose table has a malformed line, or whose
/// runs do not cover its bytes, each once; a flag of another size than one byte; a tensor map of
/// another size than 128 bytes, or whose number is not 16.
fn parse_by_value_param(b: &[u8], p: &ParamLine, a: &AbiLine, table: Option<&[u8]>, i: usize) -> (r:
    Result<Option<Vec<ByteRun>>, ManifestFault>)
    requires
        p.kind.start <= p.kind.end <= b@.len(),
        kind_said(word(b@, p.kind), p.hint is Some) is None,
    ensures
        r matches Ok(Some(x)) ==> param_said(b@, *p, *a, seen(table), ParamSays::Rows(x)),
{
    let (bools, tmaps) = ([98u8, 111, 111, 108], [116u8, 109, 97, 112]);
    assert(bools@ =~= bool_word() && tmaps@ =~= tmap_word());
    let Some(name) = bytes_of(b, p.name) else {
        return Err(ManifestFault::NotAManifest);
    };
    let rows = if says(b, p.kind, bools.as_slice()) {
        let mut one: Vec<ByteRun> = Vec::new();
        one.push(ByteRun { at: 0, bytes: 1, run: Holds::Flag });
        assert(one@ =~= seq![flag_row()]);
        one
    } else if says(b, p.kind, tmaps.as_slice()) {
        if p.divisibility != 16 {
            return Err(ManifestFault::Multiple(i));
        }
        let mut one: Vec<ByteRun> = Vec::new();
        one.push(ByteRun { at: 0, bytes: 128, run: Holds::Map });
        assert(one@ =~= seq![side_log_owner()]);
        one
    } else {
        let Some(t) = table else {
            return Ok(None);
        };
        let Some(x) = table_of(t, name.as_slice()) else {
            return Err(ManifestFault::Table(i));
        };
        x
    };
    if !is_whole(rows.as_slice(), a.size) {
        return Err(ManifestFault::Table(i));
    }
    Ok(Some(rows))
}

/// Whether some parameter is a struct, which has a table: its kind word is neither a flag's nor a
/// tensor map's nor that of a parameter that one argument fills.
pub(super) fn asks_table(b: &[u8], params: &[ParamLine]) -> bool {
    let (bools, tmaps) = ([98u8, 111, 111, 108], [116u8, 109, 97, 112]);
    let mut i: usize = 0;
    while i < params.len()
        decreases params@.len() - i,
    {
        let k = params[i].kind;
        if k.start <= k.end && k.end <= b.len() && parse_param_kind(b, k, false).is_none() && !says(
            b,
            k,
            bools.as_slice(),
        ) && !says(b, k, tmaps.as_slice()) {
            return true;
        }
        i += 1;
    }
    false
}

/// The first parameter whose name an earlier one has, or whose name does not lie in the manifest.
/// `None`: no two names are the same.
fn named_twice(b: &[u8], params: &[ParamLine]) -> (r: Option<usize>)
    ensures
        r is None ==> names_apart(b@, params@),
{
    let mut q: usize = 0;
    while q < params.len()
        invariant
            q <= params@.len(),
            forall|k: int|
                0 <= k < q ==> (#[trigger] params@[k]).name.start <= params@[k].name.end
                    <= b@.len(),
            forall|p: int, k: int|
                0 <= p < k < q ==> #[trigger] word(b@, params@[p].name) != #[trigger] word(
                    b@,
                    params@[k].name,
                ),
        decreases params@.len() - q,
    {
        let Some(name) = bytes_of(b, params[q].name) else {
            return Some(q);
        };
        assert(name@ == word(b@, params@[q as int].name));
        let mut p: usize = 0;
        while p < q
            invariant
                p <= q < params@.len() && name@ == word(b@, params@[q as int].name),
                forall|k: int|
                    0 <= k < q ==> (#[trigger] params@[k]).name.start <= params@[k].name.end
                        <= b@.len(),
                forall|k: int| 0 <= k < p ==> #[trigger] word(b@, params@[k].name) != name@,
            decreases q - p,
        {
            if says(b, params[p].name, name.as_slice()) {
                return Some(q);
            }
            p += 1;
        }
        q += 1;
    }
    None
}

/// **What is said of each parameter**, and the first one of which nothing is said: a struct where
/// no table is given. Every line is checked, whether or not there is such a struct. Refused: lists
/// of `param` and `abi` lines of different lengths, two parameters with the same name, and what
/// `parse_scalar_param` and `parse_by_value_param` refuse.
pub(super) fn says_of_params(
    b: &[u8],
    params: &[ParamLine],
    abis: &[AbiLine],
    table: Option<&[u8]>,
) -> (r: Result<(Vec<ParamSays>, Option<usize>), ManifestFault>)
    ensures
        r is Ok ==> params@.len() == abis@.len(),
        r matches Ok(x) ==> all_lines_said(b@, params@, abis@) && (x.1 is None ==> x.0@.len()
            == params@.len() && all_params_said(b@, params@, abis@, seen(table), x.0@)),
{
    if params.len() != abis.len() {
        return Err(ManifestFault::Slots);
    }
    let mut out: Vec<ParamSays> = Vec::new();
    let mut unread: Option<usize> = None;
    let mut i: usize = 0;
    while i < params.len()
        invariant
            i <= params@.len() && params@.len() == abis@.len(),
            forall|j: int| 0 <= j < i ==> line_said(b@, #[trigger] params@[j], abis@[j]),
            unread is None ==> out@.len() == i && forall|j: int|
                0 <= j < i ==> param_said(
                    b@,
                    #[trigger] params@[j],
                    abis@[j],
                    seen(table),
                    out@[j],
                ),
        decreases params@.len() - i,
    {
        let (p, a) = (&params[i], &abis[i]);
        match parse_scalar_param(b, p, a, i)? {
            Some(k) => out.push(ParamSays::One(k)),
            None => match parse_by_value_param(b, p, a, table, i)? {
                Some(rows) => out.push(ParamSays::Rows(rows)),
                None => {
                    if unread.is_none() {
                        unread = Some(i);
                    }
                },
            },
        }
        i += 1;
    }
    if let Some(p) = named_twice(b, params) {
        return Err(ManifestFault::Name(p));
    }
    proof {
        reveal(all_lines_said);
        reveal(all_params_said);
    }
    Ok((out, unread))
}

} // verus!
