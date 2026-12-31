//! **Neighbouring records agree on everything that an integer entry fact mentions**
//! (`neighbour_args_agree`, a premise of the core's proof that integer facts carry over from one
//! record to the next).
//!
//! The plans give one half: every parameter that an integer entry fact names is fixed, with one
//! value in the frames of all plans (`entry_params_fixed` of the core, which the plan verifier
//! checks). The engine gives the other half: every buffer that such a fact reads is placed once, at
//! startup, and the arguments of every record give it that address (`persistent_kept`, which
//! `kept_args.rs` proves from the session's homes). The premise follows from both halves and from
//! the fact that each record's arguments fit the frame of its plan.
#[cfg(verus_keep_ghost)]
use coral_spec::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::memory::*;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::run::*;
#[cfg(verus_keep_ghost)]
use coral_theorems::execution::run::*;
use vstd::prelude::*;

verus! {

// ---------------------------------------------------------------- The engine's half
/// Every record runs a plan of the deployment, with arguments that fit its frame.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn records_fit(d: Deployment, r: Run) -> bool {
    forall|k: int|
        0 <= k < r.invocations.len() ==> (#[trigger] r.invocations[k]).plan < d.plans.len()
            && args_ok(d, r.invocations[k].plan, r.invocations[k].args)
}

/// **The persistent buffers have the session's addresses**: every buffer that an integer entry fact
/// of any plan reads has an address in `base` (the placement made at startup), and the arguments of
/// every record give each buffer of `base` that address.
// verus-lint: allow(no-new-open-spec): opaque: a proof reveals it where it needs it
#[verifier::opaque]
pub open spec fn persistent_kept(d: Deployment, r: Run, base: IMap<BufferId, Addr>) -> bool {
    &&& forall|q: int, x: int, b: BufferId|
        0 <= q < d.plans.len() && 0 <= x < d.plans[q].entry.len() && !(
        d.plans[q].entry[x] is Stores) && #[trigger] assert_uses_buffer(d.plans[q].entry[x], b)
            ==> base.contains_key(b)
    &&& forall|k: int, b: BufferId|
        0 <= k < r.invocations.len() && #[trigger] base.contains_key(b) ==> (
        #[trigger] r.invocations[k]).args.base.contains_key(b) && r.invocations[k].args.base[b]
            == base[b]
}

// ---------------------------------------------------------------- The premise
/// Two records whose arguments fit their plans agree on a fixed parameter.
pub proof fn lemma_fixed_agrees(
    d: Deployment,
    q0: nat,
    q1: nat,
    args0: Args,
    args1: Args,
    p: ParamId,
)
    requires
        param_fixed(d, p),
        args_ok(d, q0, args0),
        args_ok(d, q1, args1),
    ensures
        args0.ints.contains_key(p) && args1.ints.contains_key(p) && args0.ints[p] == args1.ints[p],
{
    reveal(param_fixed);
    let (f0, f1) = (d.plans[q0 as int].frame, d.plans[q1 as int].frame);
    assert(f0.params.contains_key(p) && f1.params.contains_key(p));
    assert(d.plans[q0 as int] == d.plans[q0 as int]);
    assert(d.plans[q1 as int] == d.plans[q1 as int]);
}

/// **`neighbour_args_agree` follows from the plans' half and the engine's half.**
pub proof fn lemma_neighbour_args_agree(d: Deployment, r: Run, base: IMap<BufferId, Addr>)
    requires
        entry_params_fixed(d),
        records_fit(d, r),
        persistent_kept(d, r, base),
    ensures
        neighbour_args_agree(d, r),
{
    reveal(neighbour_args_agree);
    reveal(entry_params_fixed);
    reveal(records_fit);
    reveal(persistent_kept);
    assert forall|k: int, x: int|
        0 < k < r.invocations.len() && 0 <= x < entry_of(d, r, k).len() && !((#[trigger] entry_of(
            d,
            r,
            k,
        )[x]) is Stores) implies args_agree_for(
        entry_of(d, r, k)[x],
        r.invocations[k - 1].args,
        r.invocations[k].args,
    ) by {
        let q = r.invocations[k].plan as int;
        let a = entry_of(d, r, k)[x];
        assert(r.invocations[k - 1].plan < d.plans.len() && args_ok(
            d,
            r.invocations[k - 1].plan,
            r.invocations[k - 1].args,
        ));
        assert(r.invocations[k].plan < d.plans.len() && args_ok(
            d,
            r.invocations[k].plan,
            r.invocations[k].args,
        ));
        assert(a == d.plans[q].entry[x]);
        assert forall|p: ParamId| #[trigger] assert_uses_param(a, p) implies r.invocations[k
            - 1].args.ints.contains_key(p) == r.invocations[k].args.ints.contains_key(p) && (
        r.invocations[k - 1].args.ints.contains_key(p) ==> r.invocations[k - 1].args.ints[p]
            == r.invocations[k].args.ints[p]) by {
            assert(param_fixed(d, p));
            lemma_fixed_agrees(
                d,
                r.invocations[k - 1].plan,
                r.invocations[k].plan,
                r.invocations[k - 1].args,
                r.invocations[k].args,
                p,
            );
        }
        assert forall|b: BufferId| #[trigger] assert_uses_buffer(a, b) implies r.invocations[k
            - 1].args.base.contains_key(b) == r.invocations[k].args.base.contains_key(b) && (
        r.invocations[k - 1].args.base.contains_key(b) ==> r.invocations[k - 1].args.base[b]
            == r.invocations[k].args.base[b]) by {
            assert(base.contains_key(b));
            assert(r.invocations[k - 1] == r.invocations[k - 1] && r.invocations[k]
                == r.invocations[k]);
        }
    }
}

} // verus!
