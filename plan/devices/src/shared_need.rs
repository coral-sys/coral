//! Shared memory that a launch needs: a kernel is registered with a number of bytes for each block
//! (a manifest's `shared`), and what it uses of them may grow with an argument
//! (`family shared-need <fixed> [<item> <parameter>]`). Past its bytes it writes over the block
//! beside it, with no fault and often with right results, so no run shows it. The rule is said of
//! every value that the parameters of the plan take (`need_met`). What a kernel needs is its
//! manifest's word.
#![allow(
    clippy::redundant_static_lifetimes,
    reason = "Verus needs the named lifetime on a const"
)]
use coral_plan_ir::data::*;
use coral_plan_analysis::ranges::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use vstd::arithmetic::mul::{lemma_mul_inequality, lemma_mul_is_commutative};
use vstd::prelude::*;
#[cfg(verus_keep_ghost)]
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// The launch needs more bytes than the kernel is registered with (`bytes`: how many it needs at
/// most).
pub const CAUSE_SHARED: &'static str = "a launch needs more shared memory than its kernel is given";

/// The argument that the need grows with is no number, is read from memory, or has no bound.
pub const CAUSE_SHARED_UNKNOWN: &'static str =
    "the shared memory that a launch needs cannot be counted";

/// The argument that the need grows with may be below 0, which a kernel that takes it as unsigned
/// reads as a huge number.
pub const CAUSE_SHARED_NEGATIVE: &'static str =
    "the shared memory that a launch needs grows with an argument that may be below 0";

/// What one launch of a kernel needs of the shared memory that it is registered with:
/// `fixed + item * argument` bytes of `gives`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SharedMemoryNeed {
    /// The bytes that a block is given.
    pub registered_bytes: u32,
    /// The bytes that every launch needs.
    pub fixed_bytes: u32,
    /// The bytes for each of the argument's units; 0 without one.
    pub bytes_per_argument_unit: u32,
    /// The argument's slot; `None` where every launch needs the same.
    pub argument: Option<usize>,
}

// ---------------------------------------------------------------- Statement
/// `l` has a value, 0 or more, and `fixed + item * l` is at most `gives`, whatever values in their
/// ranges the frame's parameters take.
#[verifier::opaque]
pub open spec fn always_within(f: FrameData, l: Linear, n: SharedMemoryNeed) -> bool {
    forall|args: Args| #[trigger]
        params_in(args, f.params@) ==> (eval_linear(args, Seq::empty(), l) matches Some(v) && 0 <= v
            && n.fixed_bytes + n.bytes_per_argument_unit * v <= n.registered_bytes)
}

/// A launch that passes `args` needs no more than `n.registered_bytes` bytes.
#[verifier::opaque]
pub open spec fn need_met(f: FrameData, n: SharedMemoryNeed, args: Seq<ArgData>) -> bool {
    match n.argument {
        None => n.fixed_bytes <= n.registered_bytes,
        Some(s) => s < args.len() && (args[s as int] matches ArgData::Scalar { value, .. }
            && value.words@.len() == 0 && always_within(f, value.linear.den(), n)),
    }
}

// ---------------------------------------------------------------- The check
/// Why the launch needs more than it is given, and how many bytes where that is why.
pub(crate) fn check_shared_need_met(f: &FrameData, n: &SharedMemoryNeed, args: &[ArgData]) -> (r:
    Result<(), (&'static str, Option<i64>)>)
    ensures
        r is Ok ==> need_met(*f, *n, args@),
{
    proof {
        reveal(need_met);
    }
    let Some(s) = n.argument else {
        if n.fixed_bytes > n.registered_bytes {
            return Err((CAUSE_SHARED, Some(n.fixed_bytes as i64)));
        }
        return Ok(());
    };
    if s >= args.len() {
        return Err((CAUSE_SHARED_UNKNOWN, None));
    }
    let value = match &args[s] {
        ArgData::Scalar { value, .. } => value,
        _ => return Err((CAUSE_SHARED_UNKNOWN, None)),
    };
    if !value.words.is_empty() {
        return Err((CAUSE_SHARED_UNKNOWN, None));
    }
    let none: Vec<Ivl> = Vec::new();
    let Some((least, most)) = linear_range(&value.linear, &f.params, &none) else {
        return Err((CAUSE_SHARED_UNKNOWN, None));
    };
    if least < 0 {
        return Err((CAUSE_SHARED_NEGATIVE, None));
    }
    proof {
        lemma_mul_inequality(most as int, 0x7fff_ffff_ffff_ffff, n.bytes_per_argument_unit as int);
        lemma_mul_inequality(-0x8000_0000_0000_0000, most as int, n.bytes_per_argument_unit as int);
        lemma_mul_is_commutative(most as int, n.bytes_per_argument_unit as int);
    }
    let need: i128 = n.fixed_bytes as i128 + n.bytes_per_argument_unit as i128 * most as i128;
    if need > n.registered_bytes as i128 {
        let reported = if need <= 0x7fff_ffff_ffff_ffff {
            Some(need as i64)
        } else {
            None
        };
        return Err((CAUSE_SHARED, reported));
    }
    proof {
        reveal(always_within);
        let l = value.linear.den();
        assert forall|args: Args| #[trigger] params_in(args, f.params@) implies (eval_linear(
            args,
            Seq::empty(),
            l,
        ) matches Some(v) && 0 <= v && n.fixed_bytes + n.bytes_per_argument_unit * v
            <= n.registered_bytes) by {
            assert(in_ranges(args, Seq::<int>::empty(), f.params@, none@)) by {
                reveal(in_ranges);
            }
            let v = eval_linear(args, Seq::empty(), l)->Some_0;
            lemma_mul_inequality(v, most as int, n.bytes_per_argument_unit as int);
            lemma_mul_is_commutative(v, n.bytes_per_argument_unit as int);
            lemma_mul_is_commutative(most as int, n.bytes_per_argument_unit as int);
        }
    }
    Ok(())
}

} // verus!
