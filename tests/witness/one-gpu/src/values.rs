//! **The plan's terms at a point, and the bytes of a buffer**: general lemmas, about this
//! deployment's forms. Nothing here names the deployment or the run: a proof that can reach their
//! constants pays for each of them. What a view holds of several items is `rows`. One text for the
//! token example and the one with a draft token.
#[cfg(verus_keep_ghost)]
use {
    super::deploy::*, coral_runtime_table_checks::staged_facts::byte_in,
    coral_spec::execution::kernel_contract::*, coral_spec::model::eval::*,
    coral_spec::execution::memory::*,
};
#[cfg(verus_keep_ghost)]
pub use super::{formats::formats_are, rows::lemma_value_cell};
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The plan's terms at a point
/// A constant is its number, at every point.
pub proof fn lemma_num(args: Args, pt: Point, c: int)
    ensures
        eval_linear(args, pt, num(c)) == Some(c),
{
}

/// One term: a constant and a multiple of a variable whose value is known.
pub proof fn lemma_term(args: Args, pt: Point, c: int, a: int, v: Var, x: int)
    requires
        var_val(args, pt, v) == Some(x),
    ensures
        eval_linear(args, pt, term(c, a, v)) == Some(c + a * x),
{
    reveal_with_fuel(sum_terms, 3);
}

/// Two terms, of two variables whose values are known.
pub proof fn lemma_terms(
    args: Args,
    pt: Point,
    c: int,
    a0: int,
    v0: Var,
    x0: int,
    a1: int,
    v1: Var,
    x1: int,
)
    requires
        var_val(args, pt, v0) == Some(x0) && var_val(args, pt, v1) == Some(x1),
    ensures
        eval_linear(args, pt, terms(c, a0, v0, a1, v1)) == Some(c + a0 * x0 + a1 * x1),
{
    reveal_with_fuel(sum_terms, 4);
}

/// A term that reads no word of memory is its linear part.
pub proof fn lemma_plain(m: Mem, args: Args, pt: Point, l: Linear)
    ensures
        eval_affine(m, args, pt, plain(l)) == eval_linear(args, pt, l),
{
}

// ---------------------------------------------------------------- What a view holds
/// Buffer `b` holds the bytes `bs` from its first byte on.
// verus-lint: allow(bytes): a slot's bytes, as the core memory model holds them
#[verifier::opaque]
pub open spec fn bytes_there(m: Mem, args: Args, b: nat, bs: Seq<u8>) -> bool {
    args.base.contains_key(BufferId(b)) && forall|o: int|
        0 <= o < bs.len() ==> byte_in(m, addr_plus(args.base[BufferId(b)], o), #[trigger] bs[o])
}

/// A port of one member, as every one of this deployment.
pub open spec fn port_plain(p: Port) -> bool {
    p.members == plain(num(1)) && p.zero.len() == 0 && p.mirror is None && p.pin == no_pin()
}

} // verus!
