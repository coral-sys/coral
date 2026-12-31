//! `Rule::Capture`: `PlanData::captured = Some(fixed)` asks for a plan's launches to be captured
//! and replayed for every batch of its class, and lists the only parameters that their words, grids
//! and blocks may read; they read no memory word. A launch that reads none may go into a graph. One
//! that reads a listed parameter is in no graph: the session launches it by itself between them,
//! with each record's own number. A live count (the rows `N`, the requests `S`) left out of `fixed`
//! is refused, so a builder that forgets one fails closed.
//!
//! A term keeps the rule when it loads no word, every linear term is a listed parameter, and it has
//! no stride term (a stride term multiplies a dimension by a parameter, so it reads the dimension).
//! A dimension or an item variable is refused too: a launch term is evaluated once per launch, not
//! per point. That no launch term loads a memory word in any plan is the core's
//! `launch_terms_static`, checked under Rule::Devices. A field of a struct passed by value is an
//! argument like any other, so a live count in one is seen. One pass over each captured plan's
//! launches; each variable is looked up in `fixed`.
//!
//! A unit whose contract index is dangling is skipped here: `verify_plan` runs `check_input_bounds`
//! first, which refuses it.
//!
//! The rule's other half is the engine's obligation: a graph holds only launches whose calls are
//! the same at every parameter that the plan admits, and every buffer base that they name is the
//! one at capture. Nothing in the plan data can check that, so a moved buffer is not covered here.
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use crate::device_table::values;
use coral_plan_ir::ids::{ContractIx, ParamIx, UnitIx};
use coral_plan_ir::refusal::*;
use vstd::prelude::*;
use vstd::view::View as _; // the trait behind `@`

verus! {

// ---------------------------------------------------------------- The rule
/// Parameter `p` is listed in `fixed`.
pub closed spec fn listed(fixed: Seq<ParamIx>, p: u64) -> bool {
    exists|i: int| 0 <= i < fixed.len() && (#[trigger] fixed[i]).0 == p
}

/// The variable is a listed parameter.
pub closed spec fn var_fixed(fixed: Seq<ParamIx>, v: VarData) -> bool {
    match v {
        VarData::Param(p) => listed(fixed, p.0),
        _ => false,
    }
}

/// **A launch term reads only listed parameters and no memory word.**
pub closed spec fn term_fixed(fixed: Seq<ParamIx>, a: AffineData) -> bool {
    &&& a.words@.len() == 0
    &&& forall|t: int|
        0 <= t < a.linear.terms@.len() ==> var_fixed(fixed, (#[trigger] a.linear.terms@[t]).1)
    &&& a.linear.stride_terms@.len() == 0
}

pub closed spec fn terms_fixed(fixed: Seq<ParamIx>, ts: Seq<AffineData>) -> bool {
    forall|i: int| 0 <= i < ts.len() ==> term_fixed(fixed, #[trigger] ts[i])
}

/// An argument slot's terms: a pointer's offset, a scalar's value. A null slot carries none.
pub closed spec fn arg_fixed(fixed: Seq<ParamIx>, a: ArgData) -> bool {
    match a {
        ArgData::Ptr { offset, .. } => term_fixed(fixed, offset),
        ArgData::Scalar { value, .. } => term_fixed(fixed, value),
        ArgData::Null => true,
    }
}

/// A launch's grid, block and arguments read only listed parameters.
pub closed spec fn launch_fixed(fixed: Seq<ParamIx>, l: LaunchData) -> bool {
    &&& terms_fixed(fixed, l.grid@)
    &&& terms_fixed(fixed, l.block@)
    &&& forall|i: int| 0 <= i < l.args@.len() ==> arg_fixed(fixed, #[trigger] l.args@[i])
}

/// Every launch of contract `k`.
pub closed spec fn contract_fixed(fixed: Seq<ParamIx>, k: ContractData) -> bool {
    forall|e: int, l: int|
        0 <= e < k.events@.len() && 0 <= l < k.events@[e].launches@.len() ==> launch_fixed(
            fixed,
            #[trigger] k.events@[e].launches@[l],
        )
}

/// **Every captured plan's launches read only its listed parameters.**
pub closed spec fn captured_ok(d: DeploymentData) -> bool {
    forall|q: int, u: int|
        0 <= q < d.plans@.len() && d.plans@[q].captured is Some && 0 <= u < d.plans@[q].units@.len()
            && (#[trigger] d.plans@[q].units@[u]).contract.0 < d.contracts@.len()
            ==> contract_fixed(
            d.plans@[q].captured->Some_0@,
            d.contracts@[d.plans@[q].units@[u].contract.0 as int],
        )
}

// ---------------------------------------------------------------- Causes
/// A launch term of a captured plan loads a memory word (`values` = event, launch).
pub fn reads_memory() -> &'static str {
    "a captured plan's launch term loads a memory word"
}

/// A launch term of a captured plan reads a parameter the plan does not list (`values` = event,
/// launch).
pub fn reads_unlisted() -> &'static str {
    "a captured plan's launch term reads a parameter it does not list as fixed"
}

/// A launch term of a captured plan reads a dimension or an item variable, a stride term included
/// (`values` = event, launch).
pub fn reads_variable() -> &'static str {
    "a captured plan's launch term reads a dimension or item variable"
}

// ---------------------------------------------------------------- The check
fn check_param_listed(fixed: &[ParamIx], p: u64, steps: &mut u64) -> (r: bool)
    ensures
        r == listed(fixed@, p),
{
    let mut i: usize = 0;
    while i < fixed.len()
        invariant
            i <= fixed@.len(),
            forall|j: int| 0 <= j < i ==> (#[trigger] fixed@[j]).0 != p,
        decreases fixed@.len() - i,
    {
        *steps = steps.saturating_add(1);
        if fixed[i].0 == p {
            return true;
        }
        i += 1;
    }
    false
}

/// `Err(cause)` names the first way the term breaks the rule.
fn check_term_fixed(fixed: &[ParamIx], a: &AffineData, steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> term_fixed(fixed@, *a),
{
    if !a.words.is_empty() {
        return Err(reads_memory());
    }
    let ts = &a.linear.terms;
    let mut t: usize = 0;
    while t < ts.len()
        invariant
            *ts == a.linear.terms,
            t <= ts@.len(),
            forall|x: int| 0 <= x < t ==> var_fixed(fixed@, (#[trigger] ts@[x]).1),
        decreases ts@.len() - t,
    {
        match &ts[t].1 {
            VarData::Param(p) => {
                if !check_param_listed(fixed, p.0, steps) {
                    return Err(reads_unlisted());
                }
            },
            _ => {
                return Err(reads_variable());
            },
        }
        t += 1;
    }
    // A stride term multiplies a dimension by a parameter: it reads the dimension, whatever the
    // parameter.
    if !a.linear.stride_terms.is_empty() {
        return Err(reads_variable());
    }
    Ok(())
}

fn check_terms_fixed(fixed: &[ParamIx], ts: &[AffineData], steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> terms_fixed(fixed@, ts@),
{
    let mut i: usize = 0;
    while i < ts.len()
        invariant
            i <= ts@.len(),
            forall|x: int| 0 <= x < i ==> term_fixed(fixed@, #[trigger] ts@[x]),
        decreases ts@.len() - i,
    {
        check_term_fixed(fixed, &ts[i], steps)?;
        i += 1;
    }
    Ok(())
}

fn check_launch_fixed(fixed: &[ParamIx], l: &LaunchData, steps: &mut u64) -> (r: Result<
    (),
    &'static str,
>)
    ensures
        r is Ok ==> launch_fixed(fixed@, *l),
{
    check_terms_fixed(fixed, &l.grid, steps)?;
    check_terms_fixed(fixed, &l.block, steps)?;
    let mut i: usize = 0;
    while i < l.args.len()
        invariant
            i <= l.args@.len(),
            forall|x: int| 0 <= x < i ==> arg_fixed(fixed@, #[trigger] l.args@[x]),
        decreases l.args@.len() - i,
    {
        match &l.args[i] {
            ArgData::Ptr { offset, .. } => check_term_fixed(fixed, offset, steps)?,
            ArgData::Scalar { value, .. } => check_term_fixed(fixed, value, steps)?,
            ArgData::Null => {},
        }
        i += 1;
    }
    Ok(())
}

/// `Err((cause, event, launch))` names the first launch of `k` that breaks the rule.
fn check_contract_params_fixed(fixed: &[ParamIx], k: &ContractData, steps: &mut u64) -> (r: Result<
    (),
    (&'static str, u64, u64),
>)
    ensures
        r is Ok ==> contract_fixed(fixed@, *k),
{
    let mut e: usize = 0;
    while e < k.events.len()
        invariant
            e <= k.events@.len(),
            forall|x: int, l: int|
                0 <= x < e && 0 <= l < k.events@[x].launches@.len() ==> launch_fixed(
                    fixed@,
                    #[trigger] k.events@[x].launches@[l],
                ),
        decreases k.events@.len() - e,
    {
        let ls = &k.events[e].launches;
        let mut l: usize = 0;
        while l < ls.len()
            invariant
                e < k.events@.len(),
                *ls == k.events@[e as int].launches,
                l <= ls@.len(),
                forall|x: int, y: int|
                    0 <= x < e && 0 <= y < k.events@[x].launches@.len() ==> launch_fixed(
                        fixed@,
                        #[trigger] k.events@[x].launches@[y],
                    ),
                forall|y: int| 0 <= y < l ==> launch_fixed(fixed@, #[trigger] ls@[y]),
            decreases ls@.len() - l,
        {
            *steps = steps.saturating_add(1);
            if let Err(cause) = check_launch_fixed(fixed, &ls[l], steps) {
                return Err((cause, e as u64, l as u64));
            }
            l += 1;
        }
        e += 1;
    }
    Ok(())
}

/// **The capture check** (`Rule::Capture`): `Ok` means every captured plan's launches read only its
/// listed parameters.
pub fn check_capture(d: &DeploymentData, steps: &mut u64) -> (r: Result<(), Refusal>)
    ensures
        r is Ok ==> captured_ok(*d),
{
    let mut q: usize = 0;
    while q < d.plans.len()
        invariant
            q <= d.plans@.len(),
            forall|x: int, u: int|
                0 <= x < q && d.plans@[x].captured is Some && 0 <= u < d.plans@[x].units@.len() && (
                #[trigger] d.plans@[x].units@[u]).contract.0 < d.contracts@.len()
                    ==> contract_fixed(
                    d.plans@[x].captured->Some_0@,
                    d.contracts@[d.plans@[x].units@[u].contract.0 as int],
                ),
        decreases d.plans@.len() - q,
    {
        let p = &d.plans[q];
        if let Some(fixed) = &p.captured {
            let mut u: usize = 0;
            while u < p.units.len()
                invariant
                    q < d.plans@.len(),
                    *p == d.plans@[q as int],
                    p.captured == Some(*fixed),
                    u <= p.units@.len(),
                    forall|x: int, w: int|
                        0 <= x < q && d.plans@[x].captured is Some && 0 <= w
                            < d.plans@[x].units@.len() && (
                        #[trigger] d.plans@[x].units@[w]).contract.0 < d.contracts@.len()
                            ==> contract_fixed(
                            d.plans@[x].captured->Some_0@,
                            d.contracts@[d.plans@[x].units@[w].contract.0 as int],
                        ),
                    forall|w: int|
                        0 <= w < u && (#[trigger] p.units@[w]).contract.0 < d.contracts@.len()
                            ==> contract_fixed(fixed@, d.contracts@[p.units@[w].contract.0 as int]),
                decreases p.units@.len() - u,
            {
                let c = p.units[u].contract.0;
                if c < d.contracts.len() as u64 {
                    if let Err((cause, e, l)) = check_contract_params_fixed(
                        fixed,
                        &d.contracts[c as usize],
                        steps,
                    ) {
                        let values = values(&[e, l]);
                        return Err(
                            Refusal::Failed {
                                rule: Rule::Capture,
                                cause,
                                site: Site {
                                    plan: Some(q as u64),
                                    unit: Some(UnitIx(u as u64)),
                                    contract: Some(ContractIx(c)),
                                    ..Site::none()
                                },
                                values,
                            },
                        );
                    }
                }
                u += 1;
            }
        }
        q += 1;
    }
    Ok(())
}

} // verus!
#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_ir::ids::*;
    use coral_spec::model::value::WordKindData;

    fn lin(c: i64, terms: Vec<(i64, VarData)>) -> LinearData {
        LinearData {
            constant: c,
            terms,
            stride_terms: vec![],
        }
    }

    fn term(terms: Vec<(i64, VarData)>) -> AffineData {
        AffineData {
            linear: lin(0, terms),
            words: vec![],
        }
    }

    fn param(p: u64) -> VarData {
        VarData::Param(ParamIx(p))
    }

    /// One plan with `captured`, one unit, one contract with one launch of `grid` and `args`.
    fn deployment(
        captured: Option<Vec<ParamIx>>,
        grid: Vec<AffineData>,
        args: Vec<ArgData>,
    ) -> DeploymentData {
        let launch = LaunchData {
            kernel: 0,
            rank: 0,
            device: 0,
            digest: vec![],
            grid,
            block: vec![],
            peer: None,
            args,
            comm: None,
        };
        let k = ContractData {
            events: vec![EventData {
                launches: vec![launch],
                preds: vec![],
                reads: vec![],
                writes: vec![],
                int_pre: vec![],
                int_post: vec![],
            }],
            items: term(vec![]),
            inputs: vec![],
            body: vec![],
            outputs: vec![],
        };
        let unit = UnitData {
            contract: ContractIx(0),
            binding: BindingData {
                body_nodes: vec![],
                item_group: term(vec![]),
                item_index: term(vec![]),
                inputs: vec![],
                outputs: vec![],
            },
            stream: StreamIx(0),
            waits: vec![],
            int_srcs: vec![],
        };
        let p = PlanData {
            units: vec![unit],
            streams: 1,
            entry: vec![],
            exit: vec![],
            exit_srcs: vec![],
            captured,
            hints: vec![],
            frame: FrameData {
                params: vec![],
                allocs: vec![],
                buffers: vec![],
            },
        };
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: GraphData {
                nodes: vec![],
                kinds: vec![],
                laws: vec![],
                parts: vec![],
                stages: vec![],
                lens: vec![],
                padding: PaddingSpecData {
                    pad: None,
                    padded: vec![],
                },
            },
            cert: vec![],
            contracts: vec![k],
            plans: vec![p],
        }
    }

    fn failed(cause: &'static str) -> Result<(), Refusal> {
        let site = Site {
            plan: Some(0),
            unit: Some(UnitIx(0)),
            contract: Some(ContractIx(0)),
            ..Site::none()
        };
        Err(Refusal::Failed {
            rule: Rule::Capture,
            cause,
            site,
            values: vec![0, 0],
        })
    }

    #[test]
    fn a_captured_plan_reads_only_fixed_parameters() {
        let fixed = || Some(vec![ParamIx(1), ParamIx(2)]);
        // The grid reads parameter 1, the scalar parameter 2: both listed.
        let scalar = ArgData::Scalar {
            value: term(vec![(1, param(2))]),
            width: 4,
        };
        assert_eq!(
            check_capture(
                &deployment(fixed(), vec![term(vec![(1, param(1))])], vec![scalar]),
                &mut 0
            ),
            Ok(())
        );
        // Not captured: the live count may be read.
        assert_eq!(
            check_capture(
                &deployment(None, vec![term(vec![(1, param(0))])], vec![]),
                &mut 0
            ),
            Ok(())
        );
        // Negative controls: the grid reads the unlisted live count (parameter 0); a pointer offset
        // reads it; a block or scalar loads a memory word; a dimension in a launch term.
        assert_eq!(
            check_capture(
                &deployment(fixed(), vec![term(vec![(1, param(0))])], vec![]),
                &mut 0
            ),
            failed(reads_unlisted())
        );
        let ptr = ArgData::Ptr {
            buffer: BufferIx(0),
            offset: term(vec![(2, param(0))]),
        };
        assert_eq!(
            check_capture(&deployment(fixed(), vec![], vec![ptr]), &mut 0),
            failed(reads_unlisted())
        );
        let word = WordData {
            buffer: BufferIx(0),
            index: lin(0, vec![]),
            kind: WordKindData::I32,
        };
        let loads = ArgData::Scalar {
            value: AffineData {
                linear: lin(0, vec![]),
                words: vec![(1, word)],
            },
            width: 4,
        };
        assert_eq!(
            check_capture(&deployment(fixed(), vec![], vec![loads]), &mut 0),
            failed(reads_memory())
        );
        assert_eq!(
            check_capture(
                &deployment(fixed(), vec![term(vec![(1, VarData::Dim(0))])], vec![]),
                &mut 0
            ),
            failed(reads_variable())
        );
        // Outside a captured plan, a term that loads a word is not this rule's: Rule::Devices
        // refuses it (`launch_terms_static`, in check_args).
        let wterm = || AffineData {
            linear: lin(0, vec![]),
            words: vec![(
                1,
                WordData {
                    buffer: BufferIx(0),
                    index: lin(0, vec![]),
                    kind: WordKindData::I32,
                },
            )],
        };
        assert_eq!(
            check_capture(&deployment(None, vec![wterm()], vec![]), &mut 0),
            Ok(())
        );
        // A null slot is fine.
        assert_eq!(
            check_capture(&deployment(fixed(), vec![], vec![ArgData::Null]), &mut 0),
            Ok(())
        );
        // A stride term reads a dimension, even when its parameter is listed (parameter 1).
        let stride = AffineData {
            linear: LinearData {
                constant: 0,
                terms: vec![],
                stride_terms: vec![(0, 1)],
            },
            words: vec![],
        };
        assert_eq!(
            check_capture(&deployment(fixed(), vec![stride], vec![]), &mut 0),
            failed(reads_variable())
        );
    }
}
