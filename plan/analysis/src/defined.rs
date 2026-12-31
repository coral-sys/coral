//! When a term has a value at every point, by names alone: each coordinate that it reads is one of
//! the box, each parameter one of the frame (`linear_known`). A cell that loads no index word then
//! has an address wherever its buffer has a base (`cell_known`). A term that loads a word needs a
//! fact that the word is written; that is `evaluates`' to ask.
use coral_spec::execution::memory::*;
use coral_spec::execution::memory::View;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`, which `execution::memory::View` hides

verus! {

// ---------------------------------------------------------------- Statements
/// Every coordinate `l` reads is below `r`, every parameter below `np`.
#[verifier::opaque]
pub open spec fn linear_known(l: Linear, r: nat, np: nat) -> bool {
    &&& forall|t: int|
        0 <= t < l.terms.len() ==> match (#[trigger] l.terms[t]).1 {
            Var::Dim(d) => d.0 < r,
            Var::Param(p) => p.0 < np,
            Var::ItemDiv(md) | Var::ItemMod(md) => 0 < r && md > 0,
        }
    &&& forall|t: int|
        0 <= t < l.stride_terms.len() ==> (#[trigger] l.stride_terms[t]).0.0 < r
            && l.stride_terms[t].1.0 < np
}

/// `c` loads no index word, and names only those coordinates, parameters and buffers.
// verus-lint: allow(no-new-open-spec): two field tests and one opaque part; the address lemmas read them
pub open spec fn cell_known(c: Cell, r: nat, np: nat, nb: nat) -> bool {
    c.offset.words.len() == 0 && linear_known(c.offset.linear, r, np) && c.buffer.0 < nb
}

/// The first `nb` buffers have a base.
#[verifier::opaque]
pub open spec fn bases_in(args: Args, nb: nat) -> bool {
    forall|b: BufferId| b.0 < nb ==> #[trigger] args.base.contains_key(b)
}

/// The first `np` parameters have a value.
#[verifier::opaque]
pub open spec fn ints_in(args: Args, np: nat) -> bool {
    forall|p: ParamId| p.0 < np ==> #[trigger] args.ints.contains_key(p)
}

// ---------------------------------------------------------------- Proofs
proof fn lemma_terms_known(args: Args, pt: Point, l: Linear, np: nat, n: nat)
    requires
        linear_known(l, pt.len(), np),
        ints_in(args, np),
        n <= l.terms.len(),
    ensures
        sum_terms(args, pt, l.terms, n) is Some,
    decreases n,
{
    reveal(ints_in);
    reveal(linear_known);
    reveal_with_fuel(sum_terms, 2);
    reveal(var_val);
    if n > 0 {
        lemma_terms_known(args, pt, l, np, (n - 1) as nat);
        let v = l.terms[n - 1].1;
        assert(var_val(args, pt, v) is Some);
    }
}

proof fn lemma_strides_known(args: Args, pt: Point, l: Linear, np: nat, n: nat)
    requires
        linear_known(l, pt.len(), np),
        ints_in(args, np),
        n <= l.stride_terms.len(),
    ensures
        sum_strides(args, pt, l.stride_terms, n) is Some,
    decreases n,
{
    reveal(ints_in);
    reveal(linear_known);
    reveal_with_fuel(sum_strides, 2);
    reveal(var_val);
    if n > 0 {
        lemma_strides_known(args, pt, l, np, (n - 1) as nat);
        let s = l.stride_terms[n - 1];
        assert(s.0.0 < pt.len() && args.ints.contains_key(s.1));
    }
}

/// A term over known names evaluates.
pub proof fn lemma_linear_known(args: Args, pt: Point, l: Linear, np: nat)
    requires
        linear_known(l, pt.len(), np),
        ints_in(args, np),
    ensures
        eval_linear(args, pt, l) is Some,
{
    lemma_terms_known(args, pt, l, np, l.terms.len());
    lemma_strides_known(args, pt, l, np, l.stride_terms.len());
}

// ---------------------------------------------------------------- Executable
/// `linear_known`, computed.
pub fn check_linear_known(l: &LinearData, r: u64, np: u64) -> (ok: bool)
    ensures
        ok == linear_known(l.den(), r as nat, np as nat),
{
    proof {
        reveal(linear_known);
    }
    let ghost d = l.den();
    let mut i: usize = 0;
    while i < l.terms.len()
        invariant
            i <= l.terms@.len(),
            d == l.den(),
            d.terms.len() == l.terms@.len(),
            forall|t: int|
                0 <= t < i ==> match (#[trigger] d.terms[t]).1 {
                    Var::Dim(x) => x.0 < r,
                    Var::Param(p) => p.0 < np,
                    Var::ItemDiv(md) | Var::ItemMod(md) => 0 < r && md > 0,
                },
        decreases l.terms@.len() - i,
    {
        proof {
            reveal(linear_known);
        }
        assert(d.terms[i as int] == (l.terms@[i as int].0 as int, l.terms@[i as int].1.den()));
        let ok = match l.terms[i].1 {
            VarData::Dim(x) => x < r,
            VarData::Param(p) => p.0 < np,
            VarData::ItemDiv(m) | VarData::ItemMod(m) => 0 < r && m > 0,
        };
        if !ok {
            return false;
        }
        i += 1;
    }
    let mut j: usize = 0;
    while j < l.stride_terms.len()
        invariant
            j <= l.stride_terms@.len(),
            d == l.den(),
            d.stride_terms.len() == l.stride_terms@.len(),
            forall|t: int|
                0 <= t < d.terms.len() ==> match (#[trigger] d.terms[t]).1 {
                    Var::Dim(x) => x.0 < r,
                    Var::Param(p) => p.0 < np,
                    Var::ItemDiv(md) | Var::ItemMod(md) => 0 < r && md > 0,
                },
            forall|t: int|
                0 <= t < j ==> (#[trigger] d.stride_terms[t]).0.0 < r && d.stride_terms[t].1.0 < np,
        decreases l.stride_terms@.len() - j,
    {
        proof {
            reveal(linear_known);
        }
        let (x, p) = l.stride_terms[j];
        assert(d.stride_terms[j as int] == (DimId(x as nat), ParamId(p as nat)));
        if x >= r || p >= np {
            return false;
        }
        j += 1;
    }
    true
}

} // verus!
