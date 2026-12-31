//! What a requirement in a kernel's contract means, proved with only the SDK and Verus. The
//! contract that asks it is in `contract/`, which is plain Rust.
#![forbid(unsafe_code)]

#[cfg(verus_keep_ghost)]
use coral::author::kernel::builders::num::IntoNum;
use coral::author::kernel::builders::{le, Builder, Cond, LiveCount};
#[cfg(verus_keep_ghost)]
use coral::spec::memory::{Args, Mem, Point};
use vstd::prelude::*;

verus! {

/// A launch has at least `least` live rows. The contract in `contract/` asks this of every launch.
pub fn at_least(least: usize, rows: LiveCount, _builder: &mut Builder) -> (required: Cond)
    ensures
        required.ok() ==> forall|m: Mem, args: Args, pt: Point| #[trigger]
            required.holds(m, args, pt) == (rows.val(m, args, pt) matches Some(n) && least <= n),
{
    le(least, rows)
}

} // verus!
