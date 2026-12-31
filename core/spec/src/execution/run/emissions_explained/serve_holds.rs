//! What `theorem_serve` concludes, by name (`serve_holds`): one valuation explains the run and
//! names every emission's value, and an emission equals its value there if its dependency cone
//! holds no value of an item that faulted and none of an item that missed (`run_taint`: both, and
//! not the faults alone).
#[cfg(verus_keep_ghost)]
use crate::execution::plan_verifier::*;
#[cfg(verus_keep_ghost)]
use crate::model::eval::*;
#[cfg(verus_keep_ghost)]
use crate::execution::run::*;
use vstd::prelude::*;
verus! {

/// `theorem_serve`'s conclusion, named: one valuation explains the run and names the value of every
/// emission, and every clean emission equals that valuation's value. Clean of faults and of misses:
/// of an emission that was computed from an item that faulted or missed it is said only that the
/// valuation names it. The valuation is of the graph that the server runs, by acceptable results;
/// in exact arithmetic that graph has the reference's values.
#[verifier::opaque]
pub open spec fn serve_holds(sem: Sem, d: Deployment, r: Run) -> bool {
    let said = {
        exists|env: Env|
            {
                let clean_values = forall|k: int|
                    #![trigger r.emitted[k]]
                    0 <= k < r.emitted.len() ==> {
                        &&& env.contains_key(r.emitted[k].value)
                        &&& clean(
                            evaluation_context_of(sem, d, r),
                            run_taint(sem, d, r),
                            r.emitted[k].value,
                        ) ==> env[r.emitted[k].value] == Outcome::Ok(r.emitted[k].out)
                    };
                &&& #[trigger] explains(evaluation_context_of(sem, d, r), run_taint(sem, d, r), env)
                &&& clean_values
            }
    };
    said
}

} // verus!
