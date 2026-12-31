//! **A plan outside the optional corollary is served as every other.** The corollary says a
//! session's answers by the model alone, and only for plans that split, copy and join
//! (`CheckedExecution::splits_plainly`). Here a node of the model is replaced by a law of its own,
//! which no such plan has: the start takes it, the session has the release claim
//! (`CheckedExecution::serves`, of every session on no condition), its clients hear the right
//! tokens, and it is told by name why it is outside: that is no error of the engine. So nobody has
//! to add a new way to compute a model to the list of splits in order to serve it.
//!
//! The law is the smallest that is exact: the node written as itself. **A test run, not verified**:
//! that it is exact is read here.
use crate::cpu_session::{with_session, Small, Store, REQUEST_SLOTS};
use crate::cut::cut_values;
use crate::reference::greedy;
use coral_graph_ir::data::{
    InputData, LawUseData, NodeData, NodeIdData, OpKindData, PartUseData, PickData, RewriteData,
    RegisteredSpec,
};
use coral_plan_ir::data::DeploymentData;
use coral_graph_ir::ids::NodeIx;
use coral_graph_ir::list;
use coral_plan_ir::plain_splits::{AskedForm, OutsideCorollary};
use coral_graph_ir::plugin::law::LawSpec;
use coral_graph_ir::plugin::list::{Cons, Named};
use coral_graph_ir::plugin::op::OpList;
use coral_plan_ir::plugin::Plugins;
use coral_plan_verifier::model_wire::model_of;
use coral_test_plans::libraries::{LmCodecs, LmHeld, LmKept, LmLaws, LmOperators, LmRule};
use coral_test_plans::made_up::Kernels;
use coral_test_plans::tiny::paged::{build_paged, state_ranges, PAGES, PAGE_ROWS};
use coral_test_plans::tiny::{model, weights, StoredTensor, CLIENTS};

/// The law that writes a node as itself.
struct Itself;

impl Named for Itself {
    fn id_exec() -> &'static str {
        "test/itself"
    }
}

fn same_input(a: &InputData, b: &InputData) -> bool {
    (a.source.base, a.source.sub, a.edge, a.lo, a.hi)
        == (b.source.base, b.source.sub, b.edge, b.lo, b.hi)
        && matches!((&a.pick, &b.pick), (PickData::Each, PickData::Each))
}

impl<O: OpList> LawSpec<O> for Itself {
    fn check_part(_: &[RegisteredSpec], _: &[u64], _: &PartUseData) -> Result<(), &'static str> {
        Err("itself: this law splits nothing")
    }

    fn check_rewrite(
        _: &[RegisteredSpec],
        _: &[u64],
        u: &LawUseData,
        node: &NodeData,
    ) -> Result<(), &'static str> {
        let same = |n: &NodeData| {
            n.op == node.op
                && n.inputs.len() == node.inputs.len()
                && n.inputs
                    .iter()
                    .zip(&node.inputs)
                    .all(|(a, b)| same_input(a, b))
        };
        match u.nodes.as_slice() {
            [(at, n)] if at.base.0 == u.node && at.sub == 0 && u.lens.is_empty() && same(n) => {
                Ok(())
            }
            _ => Err("itself: the row is not the node as it stands"),
        }
    }
}

/// The served library, with the law beside its own.
type WithItself =
    Plugins<LmOperators, Cons<Itself, LmLaws<LmHeld>>, LmCodecs, list![LmRule], LmKept, Kernels>;

/// The first node of `d` that an operator computes, each of whose inputs is of the same step.
fn computed(d: &DeploymentData) -> usize {
    let g = &d.reference_graph;
    let now = |n: &NodeData| {
        n.inputs
            .iter()
            .all(|i| i.lo == 0 && i.hi == Some(1) && matches!(i.pick, PickData::Each))
    };
    let of = |n: &NodeData| {
        matches!(g.kinds[n.op as usize], OpKindData::Continuous) && !n.inputs.is_empty() && now(n)
    };
    g.nodes
        .iter()
        .position(of)
        .expect("a node that an operator computes")
}

/// `d` with node `at` replaced by the law.
fn by_itself(d: &mut DeploymentData, at: usize) {
    let node = d.reference_graph.nodes[at].clone();
    let whole = NodeIdData {
        base: NodeIx(at as u64),
        sub: 0,
    };
    d.reference_graph.laws = vec![LawUseData {
        law: 0,
        node: at as u64,
        nodes: vec![(whole, node)],
        lens: vec![],
    }];
    d.policy.laws = vec![RegisteredSpec {
        id: "test/itself".into(),
        attributes: vec![],
    }];
    d.cert[at] = RewriteData::ProvedLaw { law: 0, added: 0 };
}

/// What a session of the tiny model answers about its splits, after it served one client. `lawful`:
/// with the law at one node, whose number comes back.
fn served(lawful: bool) -> (Option<usize>, Result<(), OutsideCorollary>) {
    let stored: Vec<StoredTensor> = weights().expect("weights");
    let whole = |name: &str| {
        stored
            .iter()
            .find(|w| w.name == name)
            .map(|w| w.values.clone())
    };
    let numbers = |name: &str| cut_values(whole, name, 2);
    let mut plans = build_paged().expect("plans");
    state_ranges(&mut plans.deployment);
    let at = lawful.then(|| computed(&plans.deployment));
    if let Some(at) = at {
        by_itself(&mut plans.deployment, at);
    }
    let small = Small {
        plans,
        model: model_of(model().expect("a model").data),
        weights: &numbers,
        apart: &[],
        page_rows: PAGE_ROWS,
        stores: Store::one(PAGES, (32, 16)),
        request_slots: REQUEST_SLOTS,
    };
    let mut told = None;
    with_session::<WithItself, LmRule, _, _>(small, |mut live| {
        let mut one = [live.admit(CLIENTS[0].prompt, 8)];
        live.whole(&mut one, 64).unwrap_or_else(|e| panic!("{e}"));
        assert_eq!(
            one[0].heard(),
            (greedy(CLIENTS[0].prompt, 8, &|_| ()), true),
            "the client hears the tokens of the separate program"
        );
        live.session().serves();
        told = Some(live.session().splits_plainly(&AskedForm {
            most: 8,
            sums: &["coral/add"],
            stands_for: &[],
        }));
        live.close();
    });
    (at, told.expect("the session answered"))
}

/// **A law of its own: started, served, and outside the corollary by name.** The same model without
/// it is inside.
#[test]
fn a_plan_with_a_law_of_its_own_is_served_and_named_outside_the_corollary() {
    assert_eq!(served(false), (None, Ok(())));
    let (at, told) = served(true);
    assert_eq!(
        told,
        Err(OutsideCorollary::OwnLaw {
            node: at.expect("the node with the law")
        })
    );
}
