//! Which kind of record each plan is for, and that it fits it
//! (`coral_runtime_execution::session::names::plan_takes`), over every plan there is. Then one
//! planted plan a clause: a real plan with one change is refused at the changed unit, by the
//! clause's own name.
use super::names_kind::{blocks, llama_8b_deployment};
use coral_runtime_table_checks::frame_names::kind::runs_last_step;
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_table_checks::staged_facts::record_states::StoreCopies;
use coral_runtime_execution::session::names::pieces_read_by_tables::{
    check_pieces, PieceCause, PieceRefused,
};
use coral_runtime_execution::session::names::plan_takes::{open_kind, KindFault, KindRefused};
use coral_runtime_table_checks::frame_names::kind::InvocationKind;
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_planner_lm::plan::run_lengths;
use coral_plan_ir::data::{
    AffineData, AssertData, BindingData, ContractData, DeploymentData, LinearData, PinData,
    UnitData, VarData, WordData,
};
use coral_spec::model::value::WordKindData;
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::ids::{BufferIx, ParamIx};
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::check_key_forms;
use coral_test_plans::tiny::{embed, paged::build_paged};

/// What the keys of `d`'s plans count with.
fn parts(d: &DeploymentData) -> KeyParts {
    let (ns, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plan's own graph");
    check_key_forms(d, &ns, &t, &mut 0)
        .expect("known keys")
        .parts
}

/// The kind of plan `q`, as a session opens it.
fn kind(
    d: &DeploymentData,
    n: &KeyParts,
    q: usize,
    load: usize,
) -> Result<InvocationKind, KindRefused> {
    open_kind(
        d,
        n,
        q,
        load,
        runs_last_step(&d.plans[q]).expect("one names map"),
    )
}

fn paged() -> DeploymentData {
    build_paged().expect("plans").deployment
}

#[test]
fn every_plan_fits_the_records_it_is_for() {
    use InvocationKind::{Load, RunsStep, TakesInput, Tokens, Update};
    let small = embed::deployment().expect("plans").data;
    // The token models' plans: the token rows' first, then the load plan, then the table's updates
    // where there is one, one for each length of a run of its 32 rows.
    let runs = run_lengths(32).len();
    let mut seen = 0;
    for (d, updates) in [
        (llama_8b_deployment(false).expect("one GPU"), runs),
        (llama_8b_deployment(true).expect("two GPUs"), runs),
        (paged(), runs),
        (small, 0),
    ] {
        let (n, load) = (parts(&d), d.plans.len() - 1 - updates);
        for q in 0..d.plans.len() {
            let want = [Tokens, Load, Update][usize::from(q >= load) + usize::from(q > load)];
            assert_eq!(kind(&d, &n, q, load), Ok(want), "plan {q}");
            seen += 1;
        }
    }
    assert_eq!(seen, 72 + 3 * runs);
    let d = blocks().expect("plans");
    let n = parts(&d);
    for (q, want) in [
        (INPUT_PLAN, TakesInput),
        (ROUND_PLAN, RunsStep),
        (LOAD_PLAN, Load),
    ] {
        assert_eq!(kind(&d, &n, q, LOAD_PLAN), Ok(want), "plan {q}");
    }
}

fn number(c: i64) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: c,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

fn variable(v: VarData) -> AffineData {
    AffineData {
        linear: LinearData {
            constant: 0,
            terms: vec![(1, v)],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// Plan `q` of `d`, with the number of the load plan and whether its records are of one request.
struct KeyedPlan {
    d: DeploymentData,
    q: usize,
    load: usize,
    one_request: bool,
}

/// The first unit of the plan for which `f` holds, changed by `change`, is refused there for `why`.
/// Before, the plan fits.
fn refused(
    of: KeyedPlan,
    why: KindFault,
    f: impl Fn(&ContractData, &BindingData) -> bool,
    change: impl Fn(&mut ContractData, &mut BindingData),
) {
    let KeyedPlan {
        mut d,
        q,
        load,
        one_request,
    } = of;
    let n = parts(&d);
    assert!(open_kind(&d, &n, q, load, one_request).is_ok());
    let unit = d.plans[q]
        .units
        .iter()
        .position(|x| f(&d.contracts[x.contract.0 as usize], &x.binding))
        .expect("such a unit");
    let x = &mut d.plans[q].units[unit];
    change(&mut d.contracts[x.contract.0 as usize], &mut x.binding);
    assert_eq!(
        open_kind(&d, &n, q, load, one_request),
        Err(KindRefused { unit, why })
    );
}

fn block(q: usize) -> KeyedPlan {
    KeyedPlan {
        d: blocks().expect("plans"),
        q,
        load: LOAD_PLAN,
        one_request: q != LOAD_PLAN,
    }
}

/// Plan `q` of the tiny paged plans: 0 to 2 are for token rows, 3 loads and those from 4 on update
/// the table.
fn tiny(q: usize) -> KeyedPlan {
    KeyedPlan {
        d: paged(),
        q,
        load: 3,
        one_request: false,
    }
}

fn computes(k: &ContractData, _: &BindingData) -> bool {
    !k.body.is_empty()
}

fn any(_: &ContractData, _: &BindingData) -> bool {
    true
}

const ROWS: VarData = VarData::Param(ParamIx(1));

#[test]
fn an_item_without_a_step_is_refused() {
    refused(block(LOAD_PLAN), KindFault::LoadItem, any, |_, b| {
        b.item_group = number(-2)
    });
    refused(tiny(4), KindFault::UpdateItem, any, |k, _| {
        k.items = variable(ROWS)
    });
    // The unit with the first position as its key, once a token row and with the row as its index:
    // a form that the verifier knows.
    refused(
        tiny(0),
        KindFault::PositionItem,
        |k, b| k.inputs.is_empty() && b.item_group.linear.constant == 0,
        |k, b| {
            k.items = variable(ROWS);
            b.item_index = variable(VarData::Dim(0));
        },
    );
    refused(block(INPUT_PLAN), KindFault::StepItem, any, |_, b| {
        b.item_group = number(-2)
    });
    // The round's rows are parameter 0. Items counted by the input's words are not its one step.
    refused(
        block(ROUND_PLAN),
        KindFault::PickedItem,
        computes,
        |k, _| k.items = variable(ROWS),
    );
    // Items counted by a parameter that the plan does not have: no record gives the count a value.
    refused(tiny(0), KindFault::CountUnknown, computes, |k, _| {
        k.items = variable(VarData::Param(ParamIx(99)))
    });
    // Computed at the load step, in a plan whose records do not run it.
    let at_load = |_: &mut ContractData, b: &mut BindingData| {
        b.item_group = number(-1);
        b.item_index = number(0);
    };
    refused(tiny(0), KindFault::LoadComputed, computes, at_load);
    refused(
        block(ROUND_PLAN),
        KindFault::LoadComputed,
        computes,
        at_load,
    );
}

#[test]
fn a_port_without_a_step_is_refused() {
    let reads = |k: &ContractData, b: &BindingData| computes(k, b) && !b.inputs.is_empty();
    // A token row's record has a name for a kept output (-4). Under a rule without a feed edge
    // verified startup refuses it elsewhere (`feed_places.rs`).
    refused(tiny(0), KindFault::ReadsEarlierSteps, reads, |_, b| {
        b.inputs[0].group = number(0)
    });
    // The step before a row has a name there, but the port counts it by one number for all rows,
    // though a request's first step has none.
    refused(tiny(0), KindFault::ReadsUnflagged, reads, |_, b| {
        b.inputs[0].group = number(-3)
    });
    // An output that an earlier record left on the GPU has no name in a record of one step.
    refused(
        block(ROUND_PLAN),
        KindFault::ReadsEarlierSteps,
        reads,
        |_, b| b.inputs[0].group = number(-4),
    );
    // The load step has no steps before it, so no position has a name there.
    refused(
        block(LOAD_PLAN),
        KindFault::ReadsEarlierSteps,
        |_, b| !b.inputs.is_empty(),
        |_, b| b.inputs[0].group = number(0),
    );
    refused(block(ROUND_PLAN), KindFault::ReadsChain, reads, |_, b| {
        b.inputs[0].group = variable(VarData::Dim(3))
    });
}

/// The step before a request's whole piece, at a pinned request. A record of token rows names it,
/// so the plan fits its kind, and verified startup then asks for the tables that the port reads:
/// these plans have no store. A record of one step runs no piece.
#[test]
fn a_port_with_the_step_before_a_piece_is_for_token_rows() {
    let reads = |k: &ContractData, b: &BindingData| computes(k, b) && !b.inputs.is_empty();
    let piece = |b: &mut BindingData| {
        b.inputs[0].group = number(-3);
        b.inputs[0].pin = Some(PinData {
            guards: vec![],
            count: number(1).linear,
        });
    };
    refused(block(ROUND_PLAN), KindFault::ReadsPiece, reads, |_, b| {
        piece(b)
    });
    let KeyedPlan {
        mut d,
        q,
        load,
        one_request,
    } = tiny(0);
    let n = parts(&d);
    let links = token_links_exec(&d.policy.decode[0].attributes);
    assert_eq!(
        check_pieces(&d, q, &links, &[], &StoreCopies::new()),
        Ok(()),
        "no such port"
    );
    let units = &mut d.plans[q].units;
    let unit = units
        .iter()
        .position(|x| reads(&d.contracts[x.contract.0 as usize], &x.binding))
        .expect("such a unit");
    piece(&mut units[unit].binding);
    assert_eq!(
        open_kind(&d, &n, q, load, one_request),
        Ok(InvocationKind::Tokens)
    );
    assert_eq!(
        check_pieces(&d, q, &links, &[], &StoreCopies::new()),
        Err(PieceRefused {
            unit,
            port: 0,
            why: PieceCause::Table
        })
    );
}

/// An auxiliary input of a request: a record of token rows names the units that hold one, so its
/// plan is taken; a record of one request's input or step names none.
#[test]
fn a_port_with_an_aux_input_is_for_token_rows() {
    let reads = |k: &ContractData, b: &BindingData| computes(k, b) && !b.inputs.is_empty();
    for kind in [0, 3] {
        refused(block(ROUND_PLAN), KindFault::ReadsValue, reads, |_, b| {
            b.inputs[0].group = number(-5 - kind)
        });
    }
    // A plan that takes an input in may compute nothing: whatever its first port is.
    refused(
        block(INPUT_PLAN),
        KindFault::ReadsValue,
        |_, b| !b.inputs.is_empty(),
        |_, b| b.inputs[0].group = number(-5),
    );
    let KeyedPlan {
        mut d,
        q,
        load,
        one_request,
    } = tiny(0);
    let n = parts(&d);
    let unit = d.plans[q]
        .units
        .iter()
        .position(|x| reads(&d.contracts[x.contract.0 as usize], &x.binding));
    d.plans[q].units[unit.expect("such a unit")].binding.inputs[0].group = number(-5);
    assert_eq!(
        open_kind(&d, &n, q, load, one_request),
        Ok(InvocationKind::Tokens)
    );
}

/// A port that reads the step one back as often as a flag of the row says: the plan verifier knows
/// the form, and a record of one step has no flag for it. In a record of token rows it has a name
/// for each row, and the plan is taken.
#[test]
fn a_port_with_a_form_that_no_record_gives_is_refused() {
    let word = |kind: WordKindData| {
        let index = LinearData {
            constant: 40,
            terms: vec![(1, VarData::Dim(0))],
            stride_terms: vec![],
        };
        (
            1,
            WordData {
                buffer: BufferIx(0),
                index,
                kind,
            },
        )
    };
    let back = |b: &BindingData| b.inputs.iter().position(|t| t.group.linear.constant == -3);
    for kind in [WordKindData::I32, WordKindData::U8] {
        refused(
            block(ROUND_PLAN),
            KindFault::ReadsFlagged,
            |k, b| computes(k, b) && back(b).is_some(),
            |k, b| {
                let p = back(b).expect("a port one step back");
                k.inputs[p].members = AffineData {
                    words: vec![word(kind)],
                    ..number(0)
                };
            },
        );
        let KeyedPlan { mut d, q, load, .. } = tiny(0);
        let n = parts(&d);
        let reads = |x: &&mut UnitData| {
            computes(&d.contracts[x.contract.0 as usize], &x.binding)
                && !x.binding.inputs.is_empty()
        };
        let x = d.plans[q]
            .units
            .iter_mut()
            .find(reads)
            .expect("such a unit");
        x.binding.inputs[0].group = number(-3);
        d.contracts[x.contract.0 as usize].inputs[0].members = AffineData {
            words: vec![word(kind)],
            ..number(0)
        };
        assert_eq!(
            open_kind(&d, &n, q, load, false),
            Ok(InvocationKind::Tokens)
        );
    }
}

#[test]
fn a_plan_of_two_rows_that_takes_an_input_is_refused() {
    let KeyedPlan { mut d, q, load, .. } = block(INPUT_PLAN);
    let n = parts(&d);
    d.plans[q].frame.params[n.token_count_param as usize] = (1, 2);
    assert_eq!(
        open_kind(&d, &n, q, load, true),
        Err(KindRefused {
            unit: 0,
            why: KindFault::InputRows
        })
    );
}

#[test]
fn a_unit_of_no_listed_contract_is_refused() {
    let KeyedPlan { mut d, q, load, .. } = tiny(0);
    let n = parts(&d);
    d.plans[q].units[1].contract.0 = d.contracts.len() as u64;
    assert_eq!(
        open_kind(&d, &n, q, load, false),
        Err(KindRefused {
            unit: 1,
            why: KindFault::Contract
        })
    );
}

/// Two plans for one request's records whose keys do not say so: a round that never names the round
/// before, and an input plan that computes. `runs_last_step` takes both for token rows' plans.
/// Neither is opened as one: each names a position by the constant group 0, for which a record of
/// token rows has no name.
#[test]
fn a_one_request_plan_that_looks_like_token_rows_is_refused() {
    let opened = |d: &DeploymentData, q: usize| {
        let one_request = runs_last_step(&d.plans[q]).expect("a known kind");
        assert!(!one_request, "plan {q}: its keys say one request");
        open_kind(
            d,
            &parts(&blocks().expect("plans")),
            q,
            LOAD_PLAN,
            one_request,
        )
        .map_err(|e| e.why)
    };
    let KeyedPlan { mut d, .. } = block(ROUND_PLAN);
    assert_eq!(runs_last_step(&d.plans[ROUND_PLAN]), Some(true));
    let p = &mut d.plans[ROUND_PLAN];
    let facts = p
        .entry
        .iter_mut()
        .chain(&mut p.exit)
        .filter_map(|a| match a {
            AssertData::Stores { target, .. } => Some(target),
            _ => None,
        });
    let ports = p
        .units
        .iter_mut()
        .flat_map(|u| u.binding.inputs.iter_mut().chain(&mut u.binding.outputs));
    for t in ports
        .chain(facts)
        .filter(|t| t.group.linear.terms.is_empty() && t.group.linear.constant == -3)
    {
        t.group = number(0);
    }
    assert_eq!(opened(&d, ROUND_PLAN), Err(KindFault::ReadsEarlierSteps));

    let KeyedPlan { mut d, .. } = block(INPUT_PLAN);
    assert_eq!(runs_last_step(&d.plans[INPUT_PLAN]), Some(true));
    // The round's first unit that computes and reads nothing of the round before, once a row of the
    // input.
    let alone = |u: &&UnitData| {
        let b = &u.binding;
        !b.body_nodes.is_empty() && b.inputs.iter().all(|t| t.group.linear.constant != -3)
    };
    let mut unit = d.plans[ROUND_PLAN]
        .units
        .iter()
        .find(alone)
        .expect("one")
        .clone();
    unit.binding.item_group = number(0);
    d.plans[INPUT_PLAN].units.push(unit);
    assert_eq!(opened(&d, INPUT_PLAN), Err(KindFault::PositionItem));
}
