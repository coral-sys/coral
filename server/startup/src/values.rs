//! **The plans that compute and read an auxiliary input of a request**, as the scheduler needs to
//! know them ([`value_plans`]). Everything is read off the plans that the session opens, so no
//! number is written twice.
use crate::uses::sizes_with_input;
use coral_plan_schema::data::{AffineWire, AssertWire, DeploymentWire, PlanWire, VarWire};
use coral_plan_schema::planned::{PlanPurpose, PlanUses};
use coral_server_worker::wire::AuxiliaryInputKind;
use coral_server_worker::AuxInputPlans;

/// The key group of the values of kind 0. Kind `k` has the group `VALUE_GROUP - k`. It equals
/// `VALUE_GROUP` of coral-plan-units, by which startup checks each fact.
const VALUE_GROUP: i64 = -5;

/// What the scheduler needs to know of the values that `plans` compute. They are all of one kind,
/// and each stands for `tokens_per_value` tokens of a prompt.
///
/// # Errors
/// - No plan computes a value, or more than one does.
/// - No plan for batch steps reads a value, or those that do read several kinds.
/// - The unit that a value goes to is not given by one parameter of the plan that counts from 0.
pub fn value_plans(
    d: &DeploymentWire,
    uses: &PlanUses,
    tokens_per_value: u32,
) -> Result<AuxInputPlans, String> {
    value_plans_of(uses, &d.plans, tokens_per_value)
}

fn value_plans_of(
    uses: &PlanUses,
    plans: &[PlanWire],
    tokens_per_value: u32,
) -> Result<AuxInputPlans, String> {
    let makers: Vec<_> = uses
        .plans
        .iter()
        .zip(plans)
        .enumerate()
        .filter(|(_, (u, _))| u.purpose == PlanPurpose::MakesAuxiliaryInput)
        .collect();
    let &[(at, (_, maker))] = &makers[..] else {
        return Err(format!(
            "{} plans compute the value of an auxiliary input of a request: one has to",
            makers.len()
        ));
    };
    let units = units(maker)
        .ok_or("the plan that computes a value does not say by a number of its batch which unit it goes to")?;
    let reader_plan_sizes = sizes_with_input(uses);
    let read = || {
        reader_plan_sizes
            .iter()
            .zip(plans)
            .filter(|(u, _)| u.is_some())
            .map(|(_, p)| aux_input_kinds(p))
    };
    let kind = match read().next().as_deref() {
        Some(&[kind]) if read().all(|k| k == [kind]) => kind,
        _ => return Err(
            "the plans of batches that read a value do not all read one and the same kind of it"
                .into(),
        ),
    };
    let plan = u32::try_from(at).map_err(|_| "too many plans")?;
    Ok(AuxInputPlans {
        plan,
        kind: AuxiliaryInputKind(kind),
        units,
        tokens_per_value,
        reader_plan_sizes,
    })
}

/// How many units the value may go to: the range of the one plan parameter by which all exit facts
/// of `maker` find the place of what they leave. `None`: they go by no parameter or by several, or
/// it does not begin at 0.
fn units(maker: &PlanWire) -> Option<u32> {
    let near = maker.exit.iter().filter_map(|a| match a {
        AssertWire::Stores { view, .. } => match (
            &view.cells[..],
            view.cells.first()?.offset.linear.terms.last(),
        ) {
            ([_], Some((_, VarWire::Param(p)))) => Some(p.0),
            _ => None,
        },
        _ => None,
    });
    let near: Vec<u64> = near.collect();
    let one = *near.first().filter(|p| near.iter().all(|q| q == *p))?;
    match maker.frame.params.get(usize::try_from(one).ok()?)? {
        (0, last) => u32::try_from(*last).ok()?.checked_add(1),
        _ => None,
    }
}

/// The kinds of the values that the plan reads, each once.
fn aux_input_kinds(p: &PlanWire) -> Vec<u32> {
    let number = |a: &AffineWire| {
        let l = &a.linear;
        (a.words.is_empty() && l.terms.is_empty() && l.stride_terms.is_empty())
            .then_some(l.constant)
    };
    let mut all: Vec<u32> = p
        .entry
        .iter()
        .filter_map(|a| {
            if let AssertWire::Stores { target, .. } = a {
                number(&target.group)
            } else {
                None
            }
        })
        .filter_map(|g| u32::try_from(VALUE_GROUP.checked_sub(g)?).ok())
        .collect();
    all.sort_unstable();
    all.dedup();
    all
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::{CellWire, FrameWire, LinearWire, NodeIdWire, TargetWire, ViewWire};
    use coral_plan_schema::ids::{BufferIxWire, NodeIxWire, ParamIxWire};
    use coral_plan_schema::planned::{PlanUse, StepLimits};
    use coral_server_worker::wire::PlanLimits;

    fn number(constant: i64) -> AffineWire {
        AffineWire {
            linear: LinearWire {
                constant,
                terms: vec![],
                stride_terms: vec![],
            },
            words: vec![],
        }
    }

    /// A fact about one value of group `group`, whose place ends in `last`.
    fn fact(group: i64, last: VarWire) -> AssertWire {
        let mut offset = number(0);
        offset.linear.terms = vec![(4, VarWire::Dim(1)), (64, last)];
        let cell = CellWire {
            buffer: BufferIxWire(0),
            offset,
            width: 4,
        };
        let view = ViewWire {
            rank: 2,
            bounds: vec![],
            guards: vec![],
            cells: vec![cell],
            write_units: vec![],
            codec: 0,
            lane: number(0).linear,
        };
        let node = NodeIdWire {
            base: NodeIxWire(0),
            sub: 0,
        };
        AssertWire::Stores {
            view,
            target: TargetWire {
                node,
                group: number(group),
                index: number(0),
                element: number(0),
                pin: None,
            },
        }
    }

    fn plan(
        purpose: PlanPurpose,
        facts: [Vec<AssertWire>; 2],
        params: Vec<(i64, i64)>,
    ) -> (PlanUse, PlanWire) {
        let [entry, exit] = facts;
        let frame = FrameWire {
            params,
            allocs: vec![],
            buffers: vec![],
        };
        let (units, exit_srcs, hints) = (vec![], vec![], vec![]);
        (
            PlanUse {
                purpose,
                buffers: vec![],
            },
            PlanWire {
                units,
                streams: 1,
                entry,
                exit,
                exit_srcs,
                frame,
                captured: None,
                hints,
            },
        )
    }

    /// Four plans: the load, batch steps over tokens, one that computes a value into one of `units`
    /// units, and batch steps that read one.
    fn all(units: i64, group: i64) -> Vec<(PlanUse, PlanWire)> {
        let near = || VarWire::Param(ParamIxWire(1));
        let of = |more| StepLimits {
            requests: 4,
            steps: 32,
            takes_silent_steps: more,
            proposed_tokens: 0,
            takes_prompts: more,
            takes_answers: true,
        };
        vec![
            plan(PlanPurpose::BetweenSteps, [vec![], vec![]], vec![]),
            plan(
                PlanPurpose::Steps(of(false)),
                [vec![fact(-1, near())], vec![]],
                vec![(1, 32)],
            ),
            // Two facts, one for each of two cards.
            plan(
                PlanPurpose::MakesAuxiliaryInput,
                [vec![], vec![fact(-2, near()), fact(-2, near())]],
                vec![(1, 1), (0, units - 1)],
            ),
            plan(
                PlanPurpose::StepsWithAuxiliaryInput(of(true)),
                [
                    vec![
                        fact(-1, near()),
                        fact(group, VarWire::Dim(0)),
                        fact(group, VarWire::Dim(0)),
                    ],
                    vec![],
                ],
                vec![(1, 32)],
            ),
        ]
    }

    fn told(plans: Vec<(PlanUse, PlanWire)>) -> Result<AuxInputPlans, String> {
        let (plans, wire): (Vec<_>, Vec<_>) = plans.into_iter().unzip();
        let uses = PlanUses {
            load_plan: 0,
            plans,
            stores: vec![],
            store_of: vec![],
            proposing: None,
        };
        value_plans_of(&uses, &wire, 8)
    }

    #[test]
    fn the_turn_is_told_what_the_plans_say() {
        let of = PlanLimits {
            max_requests: 4,
            max_steps: 32,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        };
        for units in [1, 2, 16] {
            let says = AuxInputPlans {
                plan: 2,
                kind: AuxiliaryInputKind(0),
                units: units as u32,
                tokens_per_value: 8,
                reader_plan_sizes: vec![None, None, None, Some(of)],
            };
            assert_eq!(told(all(units, -5)), Ok(says));
        }
        assert_eq!(told(all(2, -7)).map(|v| v.kind), Ok(AuxiliaryInputKind(2)));
    }

    /// None of these sets of plans can serve a value, and the refusal says why.
    #[test]
    fn plans_that_serve_no_value_are_refused() {
        let says = |change: fn(&mut Vec<(PlanUse, PlanWire)>)| {
            let mut plans = all(2, -5);
            change(&mut plans);
            told(plans).expect_err("a refusal")
        };
        assert!(says(|p| drop(p.remove(2))).starts_with("0 plans compute"));
        assert!(says(|p| p.push(p[2].clone())).starts_with("2 plans compute"));
        assert!(says(|p| p[2].1.exit.clear()).contains("which unit"));
        // Two cards that go by different parameters, then a parameter that does not begin at 0.
        assert!(
            says(|p| p[2].1.exit[1] = fact(-2, VarWire::Param(ParamIxWire(0))))
                .contains("which unit")
        );
        assert!(says(|p| p[2].1.frame.params[1] = (1, 2)).contains("which unit"));
        assert!(says(|p| drop(p.remove(3))).contains("one and the same kind"));
        assert!(says(|p| p[3].1.entry.truncate(1)).contains("one and the same kind"));
        assert!(
            says(|p| p[3].1.entry[1] = fact(-6, VarWire::Dim(0))).contains("one and the same kind")
        );
    }
}
