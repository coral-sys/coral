//! Where every plan hands its outputs to the host, as a session looks it up when it opens
//! (`open_output`), on every deployment that is served or tested: each plan of token rows or of one
//! step has such a place, and a plan whose exit fact is taken away has none. Every exit fact that
//! states outputs states them whole (`check_outputs`): one with shorter rows, or with a row too few
//! where no pick table counts them, is refused by name.
use super::names_kind::{blocks, llama_8b_deployment};
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::names::plan_takes::open_kind;
use coral_runtime_execution::session::opened_plans::outputs::{check_outputs, open_output};
use coral_runtime_execution::session::opened_plans::OpenRefusal;
use coral_runtime_table_checks::frame_names::kind::{runs_last_step, InvocationKind};
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_block_diffusion_plugins::{BlockLibrary, Rounds};
use coral_planner_block_diffusion::plan::{INPUT_PLAN, LOAD_PLAN, ROUND_PLAN};
use coral_planner_lm::plan::run_lengths;
use coral_plan_ir::data::{AssertData, DeploymentData, LinearData, VarData};
use coral_graph_rewrites::derived::derive_expansions;
use coral_plan_ir::ids::ParamIx;
use coral_plan_units::key_forms::KeyParts;
use coral_plan_units::key_plans::check_key_forms;
use coral_plan_ir::plugin::decode::DecodeSpec;
use coral_plan_ir::plugin::Library;
use coral_plan_ir::plugin::links::Links;
use coral_test_plans::block;
use coral_test_plans::tiny::{embed, paged::build_paged};

fn token_links(d: &DeploymentData) -> Links {
    token_links_exec(&d.policy.decode[0].attributes)
}

fn block_links(d: &DeploymentData) -> Links {
    <Rounds as DecodeSpec<<BlockLibrary as Library>::Ops>>::links_exec(
        &d.policy.decode[0].attributes,
    )
}

/// What the keys count with.
fn parts(d: &DeploymentData) -> KeyParts {
    let (ns, t) =
        derive_expansions(&d.reference_graph, &d.cert, &mut 0).expect("the plans' own graph");
    check_key_forms(d, &ns, &t, &mut 0)
        .expect("known keys")
        .parts
}

/// The kind of each plan's records; `load` is the load plan.
fn kinds(d: &DeploymentData, n: &KeyParts, load: usize) -> Vec<InvocationKind> {
    let kind = |q| {
        open_kind(
            d,
            n,
            q,
            load,
            runs_last_step(&d.plans[q]).expect("one names map"),
        )
        .expect("a kind")
    };
    (0..d.plans.len()).map(kind).collect()
}

/// The plans of `d` whose records are of a kind in `give` are the ones with a place, and the place
/// is gone with its exit fact. No plan is refused as it is. Each with a place is refused once its
/// rows are an element short or long, and, where no pick table counts the rows, once it states one
/// row or is counted by a parameter that the plan lacks. Returns how many have a place, and how
/// many of them have no pick table.
fn all_open(
    name: &str,
    mut d: DeploymentData,
    l: &Links,
    load: usize,
    give: &[InvocationKind],
) -> (usize, usize) {
    let (mut n, mut every) = (0, 0);
    let keys = parts(&d);
    for (q, k) in kinds(&d, &keys, load).into_iter().enumerate() {
        let places = open_places(&d, q, &mut 0).expect("the block's places");
        assert_eq!(
            check_outputs(&d, l, q, k, &places.picks, keys.token_count_param),
            Ok(()),
            "{name}: plan {q}, {k:?}"
        );
        let x = open_output(&d, l, q, k);
        assert_eq!(x.is_some(), give.contains(&k), "{name}: plan {q}, {k:?}");
        let Some(f) = x else { continue };
        let fact = f.exit as usize;
        let changed = |d: &mut DeploymentData, bound: usize, to: LinearData| {
            let AssertData::Stores { view, .. } = &mut d.plans[q].exit[fact] else {
                panic!("a stored value")
            };
            let was = std::mem::replace(&mut view.bounds[bound], to);
            let r = check_outputs(d, l, q, k, &places.picks, keys.token_count_param);
            let AssertData::Stores { view, .. } = &mut d.plans[q].exit[fact] else {
                panic!("a stored value")
            };
            view.bounds[bound] = was;
            r
        };
        let number = |constant| LinearData {
            constant,
            terms: vec![],
            stride_terms: vec![],
        };
        for by in [-1, 1] {
            assert_eq!(
                changed(&mut d, 2, number(f.n as i64 + by)),
                Err(OpenRefusal::OutputLength { plan: q, fact }),
                "{name}"
            );
        }
        let counted = give.contains(&k) && places.picks.is_none();
        let want = if counted {
            Err(OpenRefusal::OutputRows { plan: q, fact })
        } else {
            Ok(())
        };
        assert_eq!(
            changed(&mut d, 0, number(1)),
            want,
            "{name}: plan {q}, {k:?}"
        );
        // Every fact of the output is counted by a parameter that the plan does not have, and the
        // keys count with it too.
        let none = d.plans[q].frame.params.len() as u64;
        let mut first = None;
        for (x, a) in d.plans[q].exit.iter_mut().enumerate() {
            let AssertData::Stores { view, target } = a else {
                continue;
            };
            if target.node.base == l.output && target.group.linear.constant == -2 {
                view.bounds[0] = LinearData {
                    terms: vec![(1, VarData::Param(ParamIx(none)))],
                    ..number(0)
                };
                first = first.or(Some(x));
            }
        }
        let fact = first.expect("the fact of its place");
        let want = if counted {
            Err(OpenRefusal::OutputRows { plan: q, fact })
        } else {
            Ok(())
        };
        assert_eq!(
            check_outputs(&d, l, q, k, &places.picks, none),
            want,
            "{name}: plan {q}, {k:?}"
        );
        every += usize::from(counted);
        d.plans[q].exit.remove(f.exit as usize);
        assert_eq!(open_output(&d, l, q, k), None, "{name}: plan {q}, {k:?}");
        n += 1;
    }
    (n, every)
}

#[test]
fn every_plan_that_gives_outputs_hands_them_to_the_host() {
    let small = embed::deployment().expect("plans").data;
    // An update plan for each length of a run of the block table's 32 rows.
    let runs = run_lengths(32).len();
    let counts = [
        (
            "8B on one GPU",
            llama_8b_deployment(false).expect("one GPU"),
            runs,
        ),
        (
            "8B on two GPUs",
            llama_8b_deployment(true).expect("two GPUs"),
            runs,
        ),
        ("tiny paged", build_paged().expect("plans").deployment, runs),
        ("tiny", small, 0),
    ]
    .map(|(name, d, updates)| {
        let (l, load) = (token_links(&d), d.plans.len() - 1 - updates);
        all_open(name, d, &l, load, &[InvocationKind::Tokens])
    });
    assert_eq!(counts, [(31, 8), (33, 8), (3, 2), (1, 1)]);
    let bare = block::without_layers("cpu", vec![0; 32])
        .expect("the smallest plans")
        .1;
    for (name, d) in [
        ("block", blocks().expect("plans")),
        ("block without layers", bare),
    ] {
        let l = block_links(&d);
        assert_eq!(
            all_open(name, d, &l, LOAD_PLAN, &[InvocationKind::RunsStep]),
            (1, 1),
            "{name}"
        );
    }
}

/// The round's plan hands over the rule's output node and no other; the plan that takes an input in
/// hands nothing over.
#[test]
fn a_plan_hands_over_the_rules_output_and_no_other_node() {
    let d = blocks().expect("plans");
    let mut l = block_links(&d);
    assert_eq!(
        open_output(&d, &l, INPUT_PLAN, InvocationKind::TakesInput),
        None
    );
    assert!(open_output(&d, &l, ROUND_PLAN, InvocationKind::RunsStep).is_some());
    l.output = l.input_node;
    assert_eq!(
        open_output(&d, &l, ROUND_PLAN, InvocationKind::RunsStep),
        None
    );
}
