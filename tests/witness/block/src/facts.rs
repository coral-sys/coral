//! **Integer facts that read no memory**: `c + k * p >= 0` for one parameter `p`. The round states
//! such facts: they bound each parameter that its contract names. They hold at the plan's arguments
//! at any memory, and no event can make one false. About any contract: nothing here names the
//! deployment or the run.
#[cfg(verus_keep_ghost)]
use {
    crate::plans::{lin, param_bound, plain},
    coral_spec::execution::plan_verifier::*,
    coral_spec::execution::kernel_contract::*,
    coral_spec::model::eval::*,
    coral_spec::execution::memory::*,
};
use vstd::prelude::*;

verus! {

/// `a` speaks of parameters alone: no point, no guard, no word of memory.
pub open spec fn plain_fact(a: MemAssert) -> bool {
    a matches MemAssert::AllHold { rank, bounds, guards, conclusion } && rank == 0 && bounds.len()
        == 0 && guards.len() == 0 && conclusion.words.len() == 0
}

pub open spec fn plain_facts(fs: Seq<MemAssert>) -> bool {
    forall|i: int| 0 <= i < fs.len() ==> plain_fact(#[trigger] fs[i])
}

/// Each of `fs` holds. Opaque: `lemma_ints_from`.
#[verifier::opaque]
pub open spec fn int_facts_hold(fs: Seq<MemAssert>, m: Mem, args: Args) -> bool {
    forall|k: int| 0 <= k < fs.len() ==> int_fact_holds(m, args, #[trigger] fs[k])
}

/// As a contract asks it.
pub proof fn lemma_ints_from(fs: Seq<MemAssert>, m: Mem, args: Args)
    requires
        plain_facts(fs) && int_facts_hold(fs, m, args),
    ensures
        ints_hold(fs, m, args),
{
    reveal(int_facts_hold);
    assert forall|k: int| 0 <= k < fs.len() implies !(fs[k] is Stores) && holds(
        no_codecs(),
        m,
        args,
        IMap::empty(),
        #[trigger] fs[k],
        IMap::empty(),
    ) by {
        assert(plain_fact(fs[k]) && int_fact_holds(m, args, fs[k]));
    }
}

/// Such facts read no byte.
pub proof fn lemma_no_bytes(m: Mem, args: Args, fs: Seq<MemAssert>)
    requires
        plain_facts(fs),
    ensures
        asserts_footprint(m, args, fs) =~= ISet::<Addr>::empty(),
{
    assert forall|x: Addr| !asserts_footprint(m, args, fs).contains(x) by {
        if asserts_footprint(m, args, fs).contains(x) {
            let k = choose|k: int|
                0 <= k < fs.len() && #[trigger] footprint(m, args, fs[k]).contains(x);
            assert(plain_fact(fs[k]));
        }
    }
}

/// And no word of any buffer.
pub proof fn lemma_no_loads(fs: Seq<MemAssert>, b: BufferId)
    requires
        plain_facts(fs),
    ensures
        forall|k: int| 0 <= k < fs.len() ==> !fact_loads(#[trigger] fs[k], b),
{
    assert forall|k: int| 0 <= k < fs.len() implies !fact_loads(#[trigger] fs[k], b) by {
        assert(plain_fact(fs[k]));
    }
}

/// `c + k * p >= 0` holds wherever the number is not negative, at any memory.
pub proof fn lemma_bound_holds(m: Mem, args: Args, c: int, k: int, p: nat)
    requires
        args.ints.contains_key(ParamId(p)) && c + k * args.ints[ParamId(p)] >= 0,
    ensures
        int_fact_holds(m, args, param_bound(c, k, p)),
{
    let l = param_bound(c, k, p)->AllHold_conclusion;
    assert forall|pt: Point| eval_affine(m, args, pt, l) == Some(c + k * args.ints[ParamId(p)]) by {
        reveal_with_fuel(sum_terms, 2);
        reveal_with_fuel(sum_strides, 1);
        reveal_with_fuel(sum_words, 1);
        assert(l.linear.terms[0] == (k, Var::Param(ParamId(p))));
    }
}

} // verus!
