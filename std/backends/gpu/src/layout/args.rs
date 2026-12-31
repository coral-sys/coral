//! **From a kernel's parameters to the arguments of its launch.** Most parameters take one
//! argument. A flag, a tensor map and a struct passed by value are described by runs of bytes
//! ([`ByteRun`]): each run that takes an argument takes one, and the run alone determines what is
//! required of it (`ask_of`). [`args_of`] lists the requirement on every argument, in the launch's
//! order, and the parameters passed by value, for the packing ([`crate::pack::launch_args`]).
use crate::layout::{takes_one, ByValue, ByteRun, Holds, StructBytes};
#[cfg(verus_keep_ghost)]
use crate::layout::{
    layout_view, lemma_layout_view_empty, lemma_layout_view_push, takes, ByValueView, MapView,
};
use coral_plan_devices::slot_asks::{ArgumentRequirement, ArgumentKind};
use vstd::prelude::*;
use vstd::slice::slice_to_vec;

pub mod boxes;

verus! {

/// What a kernel's manifest and struct table say of one parameter.
pub enum ParamSays {
    /// One argument fills it, and this is required of that argument.
    One(ArgumentRequirement),
    /// It is passed by value: its runs.
    Rows(Vec<ByteRun>),
}

/// **What is required of the argument that fills run `s`.** It depends on the run alone, so
/// whatever covers the runs, as the launch digest does, covers this too.
///
/// A number of 1 or 2 bytes comes as a number of 4 bytes whose value fits, since a plan has no
/// narrower one; for a flag the value is 0 or 1. The argument of a tensor map is the pointer that
/// it is made from: the map's box starts there ([`boxes`]), at a multiple of 16 as the driver
/// requires. A run that takes no argument requires nothing, and neither does an address that the
/// backend supplies, which no plan passes.
pub closed spec fn ask_of(s: ByteRun) -> ArgumentRequirement {
    match s.run {
        Holds::Pointer { near, multiple } => ArgumentRequirement {
            kind: ArgumentKind::Pointer { near },
            multiple_of: multiple,
        },
        Holds::Number => ArgumentRequirement {
            kind: if s.bytes == 8 {
                ArgumentKind::Number { width: 8 }
            } else if s.bytes == 4 {
                ArgumentKind::Number { width: 4 }
            } else if s.bytes == 2 {
                ArgumentKind::Bounded { width: 4, lo: 0, hi: 0xffff }
            } else {
                ArgumentKind::Bounded { width: 4, lo: 0, hi: 255 }
            },
            multiple_of: 1,
        },
        Holds::Flag => ArgumentRequirement {
            kind: ArgumentKind::Bounded { width: 4, lo: 0, hi: 1 },
            multiple_of: 1,
        },
        Holds::Map => ArgumentRequirement { kind: ArgumentKind::Box, multiple_of: 16 },
        Holds::Pad | Holds::Unread | Holds::Owned { .. } => ArgumentRequirement {
            kind: ArgumentKind::Unused,
            multiple_of: 1,
        },
    }
}

/// Executable form of `ask_of`.
fn slot_requirement(s: ByteRun) -> (r: ArgumentRequirement)
    ensures
        r == ask_of(s),
{
    let kind = match s.run {
        Holds::Pointer { near, multiple } => return ArgumentRequirement {
            kind: ArgumentKind::Pointer { near },
            multiple_of: multiple,
        },
        Holds::Number => match s.bytes {
            8 => ArgumentKind::Number { width: 8 },
            4 => ArgumentKind::Number { width: 4 },
            2 => ArgumentKind::Bounded { width: 4, lo: 0, hi: 0xffff },
            _ => ArgumentKind::Bounded { width: 4, lo: 0, hi: 255 },
        },
        Holds::Flag => ArgumentKind::Bounded { width: 4, lo: 0, hi: 1 },
        Holds::Map => return ArgumentRequirement { kind: ArgumentKind::Box, multiple_of: 16 },
        Holds::Pad | Holds::Unread | Holds::Owned { .. } => ArgumentKind::Unused,
    };
    ArgumentRequirement { kind, multiple_of: 1 }
}

/// What is required of the plan's arguments for the first `n` of the runs `rows`: one entry for
/// each run that takes an argument, except the addresses that the backend supplies.
pub closed spec fn rows_ask(rows: Seq<ByteRun>, n: int) -> Seq<ArgumentRequirement>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else if takes(rows[n - 1].run) && !(rows[n - 1].run is Owned) {
        rows_ask(rows, n - 1).push(ask_of(rows[n - 1]))
    } else {
        rows_ask(rows, n - 1)
    }
}

/// **What is required of the arguments of the first `n` parameters**: for a parameter that is one
/// argument, what its own line requires; for one with runs, what `rows_ask` lists for them.
pub closed spec fn args_ask(says: Seq<ParamSays>, n: int) -> Seq<ArgumentRequirement>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        args_ask(says, n - 1) + match says[n - 1] {
            ParamSays::Rows(r) => rows_ask(r@, r@.len() as int),
            ParamSays::One(k) => seq![k],
        }
    }
}

/// **The parameters passed by value among the first `n`**: each one that has runs, with its size
/// and its runs, and without tensor maps, which `crate::layout::maps` adds.
pub closed spec fn by_value_to(says: Seq<ParamSays>, sizes: Seq<usize>, n: int) -> Seq<ByValueView>
    decreases n,
{
    if n <= 0 {
        Seq::empty()
    } else {
        match says[n - 1] {
            ParamSays::Rows(r) => by_value_to(says, sizes, n - 1).push(
                ByValueView {
                    param: (n - 1) as u32,
                    bytes: sizes[n - 1] as u32,
                    spans: r@,
                    steps: Seq::empty(),
                    maps: Seq::<MapView>::empty(),
                },
            ),
            ParamSays::One(_) => by_value_to(says, sizes, n - 1),
        }
    }
}

/// How many arguments of the plan the first `n` runs of `r` take.
pub(crate) fn runs_before(r: &[ByteRun], n: usize) -> (k: usize)
    requires
        n <= r@.len(),
    ensures
        k == rows_ask(r@, n as int).len() && k <= n,
{
    let mut k: usize = 0;
    let mut i: usize = 0;
    while i < n
        invariant
            i <= n <= r@.len() && k <= i && k == rows_ask(r@, i as int).len(),
        decreases n - i,
    {
        if takes_one(r[i].run) && !matches!(r[i].run, Holds::Owned { .. }) {
            k += 1;
        }
        i += 1;
    }
    k
}

/// How many arguments of the plan the parameters before `p` take; `None` if the count overflows
/// `usize`.
pub(crate) fn args_before(says: &[ParamSays], p: usize) -> (r: Option<usize>)
    requires
        p <= says@.len(),
    ensures
        r matches Some(k) ==> k == args_ask(says@, p as int).len(),
{
    let mut k: usize = 0;
    let mut i: usize = 0;
    while i < p
        invariant
            i <= p <= says@.len() && k == args_ask(says@, i as int).len(),
        decreases p - i,
    {
        let more = match &says[i] {
            ParamSays::Rows(r) => runs_before(r.as_slice(), r.len()),
            ParamSays::One(_) => 1,
        };
        k = k.checked_add(more)?;
        i += 1;
    }
    Some(k)
}

/// The requirements on a launch's arguments, and the parameters passed by value.
pub struct ArgList {
    /// What is required of each argument.
    pub slots: Vec<ArgumentRequirement>,
    /// The parameters passed by value.
    pub by_value: Vec<ByValue>,
}

/// Appends what the runs `r` require (`rows_ask`).
fn add_rows(slots: &mut Vec<ArgumentRequirement>, r: &[ByteRun])
    ensures
        final(slots)@ == old(slots)@ + rows_ask(r@, r@.len() as int),
{
    let ghost before = slots@;
    let mut i: usize = 0;
    assert(before + rows_ask(r@, 0) =~= before);
    while i < r.len()
        invariant
            i <= r@.len(),
            slots@ == before + rows_ask(r@, i as int),
        decreases r@.len() - i,
    {
        let x = r[i];
        let one = takes_one(x.run) && !matches!(x.run, Holds::Owned { .. });
        if one {
            let ask = slot_requirement(x);
            slots.push(ask);
            assert(before + rows_ask(r@, i + 1) =~= (before + rows_ask(r@, i as int)).push(ask));
        }
        i += 1;
    }
}

/// **The arguments of a kernel** whose parameters are described by `says` and have `sizes` bytes.
/// `None` when the size or the index of a parameter passed by value does not fit in 32 bits.
pub fn args_of(says: &[ParamSays], sizes: &[usize]) -> (r: Option<ArgList>)
    requires
        says@.len() == sizes@.len(),
    ensures
        r matches Some(x) ==> {
            &&& x.slots@ == args_ask(says@, says@.len() as int)
            &&& layout_view(x.by_value@) == by_value_to(says@, sizes@, says@.len() as int)
        },
{
    let mut out = ArgList { slots: Vec::new(), by_value: Vec::new() };
    let mut i: usize = 0;
    proof {
        lemma_layout_view_empty();
        assert(out.by_value@ =~= Seq::empty() && out.slots@ =~= Seq::empty());
    }
    while i < says.len()
        invariant
            i <= says@.len() && says@.len() == sizes@.len(),
            out.slots@ == args_ask(says@, i as int),
            layout_view(out.by_value@) == by_value_to(says@, sizes@, i as int),
        decreases says@.len() - i,
    {
        let ghost before = out.by_value@;
        match &says[i] {
            ParamSays::Rows(r) => {
                if i > 0xffff_ffff || sizes[i] > 0xffff_ffff {
                    return None;
                }
                add_rows(&mut out.slots, r.as_slice());
                let spans = slice_to_vec(r.as_slice());
                let b = ByValue {
                    param: i as u32,
                    fields: StructBytes { bytes: sizes[i] as u32, spans },
                    steps: Vec::new(),
                    maps: Vec::new(),
                };
                proof {
                    lemma_layout_view_push(before, b);
                }
                out.by_value.push(b);
            },
            ParamSays::One(k) => {
                let ghost asked = args_ask(says@, i as int);
                out.slots.push(*k);
                assert(args_ask(says@, i + 1) =~= asked.push(*k));
            },
        }
        i += 1;
    }
    Some(out)
}

} // verus!
