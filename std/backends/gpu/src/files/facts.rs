//! **What a manifest says of how its kernel is launched, beside the grid and the block**: the shape
//! of a cluster of blocks (`cluster <x> <y> <z>`), and whether a launch may start before the work
//! ahead of it has ended (`pdl wait-first [trigger-after-wait]`; `pdl wait-first-after <name>` says
//! that it may not). A kernel without the first line is launched with no cluster, one without the
//! second may only start after that work.
#[cfg(verus_keep_ghost)]
use super::word;
use super::{says, ManifestFault};
use crate::lt::lines::fields;
#[cfg(verus_keep_ghost)]
use crate::lt::lines::spec_fields;
use coral_kernel_manifest::{number, ManifestSpan};
#[cfg(verus_keep_ghost)]
use coral_kernel_manifest::spec_number;
use vstd::prelude::*;

verus! {

/// **An early start**: the kernel's launch may start before the work ahead of it on its stream has
/// ended, since the kernel waits for that work before it touches memory (`wait-first`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EarlyStart {
    /// Whether the kernel lets the launch behind it start early, and only after its own wait
    /// (`trigger-after-wait`).
    pub triggers_after_wait: bool,
}

/// The most blocks of a cluster along one side.
pub const MOST_CLUSTER: u64 = 8;

/// The word `wait-first`.
spec fn wait_first() -> Seq<u8> {
    seq![119u8, 97, 105, 116, 45, 102, 105, 114, 115, 116]
}

/// The words `wait-first trigger-after-wait`.
spec fn wait_then_trigger() -> Seq<u8> {
    seq![
        119u8,
        97,
        105,
        116,
        45,
        102,
        105,
        114,
        115,
        116,
        32,
        116,
        114,
        105,
        103,
        103,
        101,
        114,
        45,
        97,
        102,
        116,
        101,
        114,
        45,
        119,
        97,
        105,
        116,
    ]
}

/// The word `wait-first-after`.
spec fn wait_first_after() -> Seq<u8> {
    seq![119u8, 97, 105, 116, 45, 102, 105, 114, 115, 116, 45, 97, 102, 116, 101, 114]
}

/// The line at `s` is `wait-first-after <name>`: the kernel reads what `name` points to before it
/// waits, so no launch of it may start early.
spec fn waits_after(b: Seq<u8>, s: ManifestSpan) -> bool {
    let f = spec_fields(b, s.start as int, s.end as int);
    f.len() == 2 && b.subrange(f[0].0, f[0].1) == wait_first_after() && f[1].0 < f[1].1
}

/// Side `i` of the cluster that the words `f` give; `None` when it is no number from 1 to 8.
spec fn side(b: Seq<u8>, f: Seq<(int, int)>, i: int) -> Option<u64> {
    match spec_number(b, f[i].0, f[i].1, MOST_CLUSTER) {
        Some(n) => if n > 0 {
            Some(n)
        } else {
            None
        },
        None => None,
    }
}

/// **The cluster that the line at `s` gives**: three numbers from 1 to 8. Without a line it is one
/// block. `None` for a line of another form.
pub(super) closed spec fn cluster_said(b: Seq<u8>, s: Option<ManifestSpan>) -> Option<Seq<u32>> {
    match s {
        None => Some(seq![1u32, 1, 1]),
        Some(s) => {
            let f = spec_fields(b, s.start as int, s.end as int);
            if f.len() != 3 {
                None
            } else {
                match (side(b, f, 0), side(b, f, 1), side(b, f, 2)) {
                    (Some(x), Some(y), Some(z)) => Some(seq![x as u32, y as u32, z as u32]),
                    _ => None,
                }
            }
        },
    }
}

/// **`k` is the early start that the line at `s` gives**, in one of its two forms. It is `None`
/// when there is no line, or when the line says that the kernel reads before it waits.
pub(super) closed spec fn pdl_said(
    b: Seq<u8>,
    s: Option<ManifestSpan>,
    k: Option<EarlyStart>,
) -> bool {
    match s {
        None => k is None,
        Some(s) => match k {
            Some(p) => word(b, s) == if p.triggers_after_wait {
                wait_then_trigger()
            } else {
                wait_first()
            },
            None => waits_after(b, s),
        },
    }
}

/// [`side`], computed for the word at `at`.
fn parse_cluster_side(b: &[u8], at: (usize, usize)) -> (r: Option<u32>)
    requires
        at.0 <= at.1 <= b@.len(),
    ensures
        r == match spec_number(b@, at.0 as int, at.1 as int, MOST_CLUSTER) {
            Some(n) => if n > 0 {
                Some(n as u32)
            } else {
                None
            },
            None => None,
        },
{
    match number(b, at.0, at.1, MOST_CLUSTER) {
        Some(n) => if n > 0 {
            Some(n as u32)
        } else {
            None
        },
        None => None,
    }
}

/// The cluster of the line at `s`.
///
/// # Errors
/// A line of another form.
fn cluster_of(b: &[u8], s: Option<ManifestSpan>) -> (r: Result<[u32; 3], ManifestFault>)
    ensures
        r matches Ok(x) ==> cluster_said(b@, s) == Some(x@),
{
    let Some(s) = s else {
        let one = [1u32, 1, 1];
        assert(one@ =~= seq![1u32, 1, 1]);
        return Ok(one);
    };
    if s.start > s.end || s.end > b.len() {
        return Err(ManifestFault::Cluster);
    }
    let f = fields(b, s.start, s.end);
    if f.len() != 3 {
        return Err(ManifestFault::Cluster);
    }
    match (parse_cluster_side(b, f[0]), parse_cluster_side(b, f[1]), parse_cluster_side(b, f[2])) {
        (Some(x), Some(y), Some(z)) => {
            let shape = [x, y, z];
            assert(shape@ =~= seq![x, y, z]);
            Ok(shape)
        },
        _ => Err(ManifestFault::Cluster),
    }
}

/// Whether the line at `s` is of the form `waits_after`.
fn is_wait_first_after(b: &[u8], s: ManifestSpan) -> (r: bool)
    ensures
        r ==> waits_after(b@, s),
{
    if s.start > s.end || s.end > b.len() {
        return false;
    }
    let after = [119u8, 97, 105, 116, 45, 102, 105, 114, 115, 116, 45, 97, 102, 116, 101, 114];
    assert(after@ =~= wait_first_after());
    let f = fields(b, s.start, s.end);
    f.len() == 2 && says(b, ManifestSpan { start: f[0].0, end: f[0].1 }, after.as_slice()) && f[1].0
        < f[1].1
}

/// The early start of the line at `s`; `None` for `wait-first-after <name>`, whose kernel may only
/// be launched behind the work ahead of it.
///
/// # Errors
/// A line of any other form.
fn pdl_of(b: &[u8], s: Option<ManifestSpan>) -> (r: Result<Option<EarlyStart>, ManifestFault>)
    ensures
        r matches Ok(x) ==> pdl_said(b@, s, x),
{
    let Some(s) = s else {
        return Ok(None);
    };
    let first = [119u8, 97, 105, 116, 45, 102, 105, 114, 115, 116];
    let both = [
        119u8,
        97,
        105,
        116,
        45,
        102,
        105,
        114,
        115,
        116,
        32,
        116,
        114,
        105,
        103,
        103,
        101,
        114,
        45,
        97,
        102,
        116,
        101,
        114,
        45,
        119,
        97,
        105,
        116,
    ];
    assert(first@ =~= wait_first() && both@ =~= wait_then_trigger());
    if says(b, s, first.as_slice()) {
        Ok(Some(EarlyStart { triggers_after_wait: false }))
    } else if says(b, s, both.as_slice()) {
        Ok(Some(EarlyStart { triggers_after_wait: true }))
    } else if is_wait_first_after(b, s) {
        Ok(None)
    } else {
        Err(ManifestFault::Pdl)
    }
}

/// **The cluster and the early start that manifest `b` gives**, from its two lines.
///
/// # Errors
/// [`ManifestFault::Cluster`] and [`ManifestFault::Pdl`]: a line that is there and has none of
/// these forms.
pub(super) fn facts_of(b: &[u8], cluster: Option<ManifestSpan>, pdl: Option<ManifestSpan>) -> (r:
    Result<([u32; 3], Option<EarlyStart>), ManifestFault>)
    ensures
        r matches Ok(x) ==> cluster_said(b@, cluster) == Some(x.0@) && pdl_said(b@, pdl, x.1),
{
    Ok((cluster_of(b, cluster)?, pdl_of(b, pdl)?))
}

} // verus!
