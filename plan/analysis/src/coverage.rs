//! What a term over a view's coordinates reads: a term that reads the first ones alone has one
//! value at all points that agree in them (`lemma_linear_prefix`). And the plain view (`plain`):
//! three coordinates, no guard, and the unit's item count and the member count as its first two
//! bounds. The points of a view in blocks are those of a plain one, each split (`blocks`).
use coral_spec::execution::kernel_contract::*;
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_plan_ir::data::*;
use coral_plan_ir::terms::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

/// `v` is plain over the item count `items` and the member count `members` (module doc).
#[verifier::opaque]
pub open spec fn plain(v: View, items: Affine, members: Affine) -> bool {
    &&& v.rank == 3 && v.bounds.len() == 3 && v.guards.len() == 0
    &&& items.words.len() == 0 && members.words.len() == 0
    &&& v.bounds[0] == items.linear && v.bounds[1] == members.linear
    &&& linear_dims_below(v.bounds[0], 0) && linear_dims_below(v.bounds[1], 1) && linear_dims_below(
        v.bounds[2],
        2,
    )
}

// ---------------------------------------------------------------- A term reads only its dimensions
proof fn lemma_terms_prefix(args: Args, p: Point, q: Point, l: Linear, r: nat, n: nat)
    requires
        linear_dims_below(l, r),
        r <= p.len() && r <= q.len(),
        forall|d: int| 0 <= d < r ==> p[d] == #[trigger] q[d],
        n <= l.terms.len(),
    ensures
        sum_terms(args, p, l.terms, n) == sum_terms(args, q, l.terms, n),
    decreases n,
{
    reveal_with_fuel(sum_terms, 2);
    reveal(var_val);
    reveal(linear_dims_below);
    if n > 0 {
        lemma_terms_prefix(args, p, q, l, r, (n - 1) as nat);
        match l.terms[n - 1].1 {
            Var::Dim(d) => {
                assert(p[d.0 as int] == q[d.0 as int]);
            },
            Var::Param(_) => {},
            Var::ItemDiv(_) | Var::ItemMod(_) => {
                assert(p[0] == q[0]);
            },
        }
    }
}

proof fn lemma_strides_prefix(args: Args, p: Point, q: Point, l: Linear, r: nat, n: nat)
    requires
        linear_dims_below(l, r),
        r <= p.len() && r <= q.len(),
        forall|d: int| 0 <= d < r ==> p[d] == #[trigger] q[d],
        n <= l.stride_terms.len(),
    ensures
        sum_strides(args, p, l.stride_terms, n) == sum_strides(args, q, l.stride_terms, n),
    decreases n,
{
    reveal_with_fuel(sum_strides, 2);
    reveal(var_val);
    reveal(linear_dims_below);
    if n > 0 {
        lemma_strides_prefix(args, p, q, l, r, (n - 1) as nat);
        let d = l.stride_terms[n - 1].0;
        assert(p[d.0 as int] == q[d.0 as int]);
    }
}

/// Points that agree on the dimensions a term reads give it one value.
pub proof fn lemma_linear_prefix(args: Args, p: Point, q: Point, l: Linear, r: nat)
    requires
        linear_dims_below(l, r),
        r <= p.len() && r <= q.len(),
        forall|d: int| 0 <= d < r ==> p[d] == #[trigger] q[d],
    ensures
        eval_linear(args, p, l) == eval_linear(args, q, l),
{
    lemma_terms_prefix(args, p, q, l, r, l.terms.len());
    lemma_strides_prefix(args, p, q, l, r, l.stride_terms.len());
}

} // verus!
