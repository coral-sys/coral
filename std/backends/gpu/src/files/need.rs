//! **What a launch needs of a kernel's shared memory, by its manifest**: the one line
//! `family shared-need <fixed> [<item> <parameter>]`. It gives a fixed number of bytes and, if it
//! names an integer parameter, so many more for each unit of that parameter.
//! `coral_plan_devices::shared_need` asks it of a plan.
#![allow(
    clippy::question_mark,
    clippy::len_zero,
    reason = "Verus has no specification for `?` on an Option, nor for a slice's is_empty"
)]
#[cfg(verus_keep_ghost)]
use super::params::{bool_word, kind_said};
use super::params::parse_param_kind;
#[cfg(verus_keep_ghost)]
use super::word;
use super::{says, ManifestFault};
use crate::lt::lines::fields;
#[cfg(verus_keep_ghost)]
use crate::lt::lines::spec_fields;
use coral_plan_devices::shared_need::SharedMemoryNeed;
use coral_kernel_manifest::{family_spans, number, ManifestSpan, ParamLine, ParsedManifest};
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::{spec_number, ParsedManifestView};
use vstd::prelude::*;
use vstd::slice::slice_subrange;

verus! {

/// The first word of a line that says what a launch needs of its shared memory.
spec fn need_word() -> Seq<u8> {
    seq![115u8, 104, 97, 114, 101, 100, 45, 110, 101, 101, 100]
}

/// The bytes of `b` in `[f.0, f.1)`.
spec fn bytes_at(b: Seq<u8>, f: (int, int)) -> Seq<u8> {
    b.subrange(f.0, f.1)
}

/// The `family` line `l` starts with `shared-need`.
spec fn is_need(b: Seq<u8>, l: ManifestSpan) -> bool {
    let f = spec_fields(b, l.start as int, l.end as int);
    f.len() > 0 && bytes_at(b, f[0]) == need_word()
}

/// One argument fills the parameter of line `p`: it is a pointer, a number, an unused slot or a
/// flag.
spec fn one_argument(b: Seq<u8>, p: ParamLine) -> bool {
    kind_said(word(b, p.kind), false) is Some || word(b, p.kind) == bool_word()
}

/// `l` is a `shared-need` line, and `n` is what it says of a kernel with `shared` bytes, over the
/// parameters `params`: `shared-need <fixed>`, or `shared-need <fixed> <item> <parameter>`, which
/// names a parameter. That parameter has the same index among the arguments of a launch, since each
/// parameter before it is one argument.
spec fn need_is(
    b: Seq<u8>,
    params: Seq<ParamLine>,
    shared: u32,
    l: ManifestSpan,
    n: SharedMemoryNeed,
) -> bool {
    let f = spec_fields(b, l.start as int, l.end as int);
    &&& is_need(b, l) && n.registered_bytes == shared && f.len() >= 2 && spec_number(
        b,
        f[1].0,
        f[1].1,
        0xffff_ffff,
    ) == Some(n.fixed_bytes as u64)
    &&& match n.argument {
        None => f.len() == 2 && n.bytes_per_argument_unit == 0,
        Some(p) => f.len() == 4 && spec_number(b, f[2].0, f[2].1, 0xffff_ffff) == Some(
            n.bytes_per_argument_unit as u64,
        ) && p < params.len() && word(b, params[p as int].name) == bytes_at(b, f[3]) && forall|
            i: int,
        |
            0 <= i < p ==> one_argument(b, #[trigger] params[i]),
    }
}

/// `need` is what the one `shared-need` line of manifest `m` says; `None`: it has no such line.
#[verifier::opaque]
pub(super) closed spec fn need_said(
    b: Seq<u8>,
    m: ParsedManifestView,
    shared: u32,
    need: Option<SharedMemoryNeed>,
) -> bool {
    match need {
        None => forall|j: int| 0 <= j < m.family.len() ==> !is_need(b, #[trigger] m.family[j]),
        Some(n) => exists|j: int|
            0 <= j < m.family.len() && need_is(b, m.params, shared, #[trigger] m.family[j], n),
    }
}

/// The index of the integer parameter that the bytes `[s, e)` name; `None` too when a struct stands
/// before it.
fn named_integer(b: &[u8], params: &[ParamLine], s: usize, e: usize) -> (r: Option<usize>)
    requires
        s <= e <= b@.len(),
    ensures
        r matches Some(p) ==> p < params@.len() && word(b@, params@[p as int].name) == b@.subrange(
            s as int,
            e as int,
        ) && forall|i: int| 0 <= i < p ==> one_argument(b@, #[trigger] params@[i]),
{
    let name = slice_subrange(b, s, e);
    let (i64s, u64s, i32s, u32s) = (
        [105u8, 54, 52],
        [117u8, 54, 52],
        [105u8, 51, 50],
        [117u8, 51, 50],
    );
    let bools = [98u8, 111, 111, 108];
    assert(bools@ =~= bool_word());
    let mut i: usize = 0;
    while i < params.len()
        invariant
            i <= params@.len(),
            name@ == b@.subrange(s as int, e as int) && bools@ == bool_word(),
            forall|j: int| 0 <= j < i ==> one_argument(b@, #[trigger] params@[j]),
        decreases params@.len() - i,
    {
        let k = params[i].kind;
        let whole = says(b, k, i64s.as_slice()) || says(b, k, u64s.as_slice()) || says(
            b,
            k,
            i32s.as_slice(),
        ) || says(b, k, u32s.as_slice());
        if says(b, params[i].name, name) {
            return if whole {
                Some(i)
            } else {
                None
            };
        }
        if k.start > k.end || k.end > b.len() || (parse_param_kind(b, k, false).is_none() && !says(
            b,
            k,
            bools.as_slice(),
        )) {
            return None;
        }
        i += 1;
    }
    None
}

/// What the `shared-need` line `l`, of fields `f`, says; `None` when it has another form.
fn need_of_line(
    b: &[u8],
    params: &[ParamLine],
    shared: u32,
    f: &[(usize, usize)],
    Ghost(l): Ghost<ManifestSpan>,
) -> (r: Option<SharedMemoryNeed>)
    requires
        l.start <= l.end <= b@.len() && is_need(b@, l),
        f@.len() == spec_fields(b@, l.start as int, l.end as int).len(),
        forall|i: int|
            0 <= i < f@.len() ==> (#[trigger] f@[i]).0 <= f@[i].1 <= b@.len() && spec_fields(
                b@,
                l.start as int,
                l.end as int,
            )[i] == (f@[i].0 as int, f@[i].1 as int),
    ensures
        r matches Some(n) ==> need_is(b@, params@, shared, l, n),
{
    if f.len() != 2 && f.len() != 4 {
        return None;
    }
    let Some(fixed) = number(b, f[1].0, f[1].1, 0xffff_ffff) else {
        return None;
    };
    if f.len() == 2 {
        return Some(
            SharedMemoryNeed {
                registered_bytes: shared,
                fixed_bytes: fixed as u32,
                bytes_per_argument_unit: 0,
                argument: None,
            },
        );
    }
    let (Some(item), Some(p)) = (
        number(b, f[2].0, f[2].1, 0xffff_ffff),
        named_integer(b, params, f[3].0, f[3].1),
    ) else {
        return None;
    };
    Some(
        SharedMemoryNeed {
            registered_bytes: shared,
            fixed_bytes: fixed as u32,
            bytes_per_argument_unit: item as u32,
            argument: Some(p),
        },
    )
}

/// What the manifest `m` says that a launch needs of the kernel's `shared` bytes.
pub(super) fn need_of(b: &[u8], m: &ParsedManifest, shared: u32) -> (r: Result<
    Option<SharedMemoryNeed>,
    ManifestFault,
>)
    ensures
        r matches Ok(x) ==> need_said(b@, m@, shared, x),
{
    let Some(lines) = family_spans(m, b) else {
        return Err(ManifestFault::NotAManifest);
    };
    let first = [115u8, 104, 97, 114, 101, 100, 45, 110, 101, 101, 100];
    assert(first@ =~= need_word());
    let mut need: Option<SharedMemoryNeed> = None;
    // The index of the line that `need` comes from.
    let ghost mut at: int = 0;
    let mut j: usize = 0;
    while j < lines.len()
        invariant
            j <= lines@.len() == m.family@.len(),
            first@ == need_word(),
            forall|i: int|
                0 <= i < lines@.len() ==> #[trigger] lines@[i] == (
                    m.family@[i].start,
                    m.family@[i].end,
                ),
            forall|i: int|
                0 <= i < lines@.len() ==> #[trigger] lines@[i].0 <= lines@[i].1 <= b@.len(),
            need is None ==> forall|i: int| 0 <= i < j ==> !is_need(b@, #[trigger] m.family@[i]),
            need matches Some(n) ==> 0 <= at < j && need_is(
                b@,
                m.params@,
                shared,
                m.family@[at],
                n,
            ),
        decreases lines@.len() - j,
    {
        let l = m.family[j];
        assert(lines@[j as int].0 <= lines@[j as int].1);
        let f = fields(b, l.start, l.end);
        if f.len() > 0 && says(b, ManifestSpan { start: f[0].0, end: f[0].1 }, first.as_slice()) {
            if need.is_some() {
                return Err(ManifestFault::Need);
            }
            need =
            match need_of_line(b, m.params.as_slice(), shared, f.as_slice(), Ghost(l)) {
                Some(n) => Some(n),
                None => return Err(ManifestFault::Need),
            };
            proof {
                at = j as int;
            }
        }
        j += 1;
    }
    proof {
        reveal(need_said);
        let v = m@;
        assert(v.family == m.family@ && v.params == m.params@);
        if let Some(n) = need {
            assert(need_is(b@, v.params, shared, v.family[at], n));
        } else {
            assert forall|i: int| 0 <= i < v.family.len() implies !is_need(
                b@,
                #[trigger] v.family[i],
            ) by {
                assert(!is_need(b@, m.family@[i]));
            }
        }
    }
    Ok(need)
}

} // verus!
