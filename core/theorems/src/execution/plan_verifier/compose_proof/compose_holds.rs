//! An assertion that holds under one valuation holds under every larger one.
#![allow(unused_imports)]
use crate::execution::plan_verifier::*;
use coral_spec::execution::plan_verifier::*;
use coral_spec::execution::kernel_contract::*;
#[cfg(verus_keep_ghost)]
use coral_spec::model::eval::*;
use crate::execution::memory::*;
use coral_spec::execution::memory::*;
use vstd::prelude::*;

verus! {

/// `holds` reads the valuation only at the ids its targets name, so a larger valuation keeps it
/// (the step's valuation only grows from unit to unit).
pub proof fn lemma_holds_env_mono(
    cx: CodecEnv,
    m: Mem,
    args: Args,
    names: Names,
    a: MemAssert,
    env1: Env,
    env2: Env,
)
    requires
        holds(cx, m, args, names, a, env1),
        env1.submap_of(env2),
    ensures
        holds(cx, m, args, names, a, env2),
{
    match a {
        MemAssert::Stores { view, target } => {
            assert forall|pt: Point| #[trigger]
                in_box(args, pt, view.rank, view.bounds) implies guards_defined(
                m,
                args,
                pt,
                view.guards,
            ) && (guards_hold(m, args, pt, view.guards) ==> stores_at(
                cx,
                m,
                args,
                names,
                view,
                target,
                env2,
                pt,
            )) by {
                if guards_hold(m, args, pt, view.guards) {
                    assert(stores_at(cx, m, args, names, view, target, env1, pt));
                    match target_id(m, args, names, target, pt) {
                        Some((id, e)) => {
                            assert(env1.contains_key(id));
                            assert(env2.contains_key(id) && env2[id] == env1[id]);
                        },
                        None => {},
                    }
                }
            }
        },
        _ => {},
    }
}

} // verus!
