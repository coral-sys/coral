//! **Llama's drafter is cut over two cards by the model's own lines**: each card holds half of each
//! of its products' weights, as of the model's.
use coral_llama31_mi210::drafter::{with_drafter, BOTH, MI210_DRAFTER};
use coral_model_llama31::speculative::read_with_drafter;
use coral_model_llama31::Llama31;
use coral_model_llama31::tp2::HALVES;
use coral_planner_lm::plan::halves::{loaded_stands_alone, survey_with_drafter, with_parts_for};
use coral_planner_lm::plan::DrafterSpec;
use coral_plan_schema::graph::Kind;
use coral_plan_schema::config::{reference_of, ModelError};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::model::ModelWire;
use coral_plan_schema::token_step::{
    ops, Proposer, ProposerPart, TokenFamily, TokenModel, PROPOSER_ANGLES, ROPE_TABLE,
};
use coral_test_plans::config;
use coral_test_plans::llama::{placement, EIGHT_B, EIGHT_B_EAGLE3};
use std::collections::BTreeSet;

#[test]
fn each_card_has_half_of_each_product_of_the_drafter() {
    let mut source = config(EIGHT_B_EAGLE3).expect("a config");
    let read = read_with_drafter(&mut source, 2_048).expect("the model and its drafter");
    let (model, drafter) = read.joined().expect("the model and its drafter");
    let one = with_parts_for(model.clone(), &drafter, &HALVES, 1).expect("one card");
    assert_eq!(one.graph.loaded, []);
    let two = with_parts_for(model.clone(), &drafter, &HALVES, 2).expect("two cards");
    loaded_stands_alone(&two.reference.data, &[]).expect("no step of the model reads a part");

    // What the load step makes for the drafter alone: two halves of a weight, each half of its
    // numbers.
    let parts = &two.graph.nodes[model.graph.nodes.len()..];
    assert_eq!(parts.len(), two.graph.loaded.len());
    let mut cut: Vec<u64> = parts.iter().map(|p| p.inputs[0].0 .0).collect();
    assert!(parts
        .iter()
        .all(|p| 2 * p.len == two.graph.nodes[p.inputs[0].0 .0 as usize].len));
    cut.sort_unstable();
    let halves = cut
        .chunks(2)
        .map(|two| (two[0], two[1]))
        .collect::<Vec<_>>();
    assert!(halves.iter().all(|(a, b)| a == b), "{halves:?}");

    // They are the weights of its products: the second input of each.
    let of = |part: &coral_plan_schema::token_step::ProposerPart| -> Vec<u64> {
        let products = part
            .graph
            .nodes
            .iter()
            .filter(|n| part.graph.ops[n.op].id == ops::MATMUL);
        let held = |leaf| {
            part.weights
                .iter()
                .find(|(own, _)| *own == leaf)
                .expect("a weight")
                .1
                 .0
        };
        products.map(|n| held(n.inputs[1].0)).collect()
    };
    let mut products: Vec<u64> = drafter.parts.iter().flat_map(of).collect();
    products.sort_unstable();
    products.dedup();
    assert_eq!(products.len(), 8, "q, k, v, o, gate, up, down and the head");
    assert_eq!(halves.iter().map(|h| h.0).collect::<Vec<_>>(), products);
    assert!(products
        .iter()
        .all(|n| two.graph.ops[two.graph.nodes[*n as usize].op].kind == Kind::Weight));
}

/// **What a server takes is the pair with each card's parts**, by its own reader too: the model's
/// rule with room for five draft tokens, both tables, and no key that nobody reads.
#[test]
fn a_server_takes_the_pair() {
    let source = config(EIGHT_B_EAGLE3).expect("a config");
    let (model, _) = BOTH.both(&source).expect("the model and its drafter");
    let read = reference_of(&BOTH, &mut source.clone()).expect("the reference");
    assert_eq!(
        (&read.data.graph, &read.data.weights),
        (&model.reference.data.graph, &model.reference.data.weights)
    );
    let alone = Llama31
        .read(config(EIGHT_B).expect("a config"))
        .expect("the model");
    let words = |m: &TokenModel| m.reference.data.decode[0].attributes.clone();
    assert_eq!(words(&model), [&words(&alone)[..], &[6]].concat());

    let short = EIGHT_B_EAGLE3.replacen(
        "\"max_position_embeddings\":131072",
        "\"max_position_embeddings\":64",
        1,
    );
    let tables = BOTH
        .tables(config(&short).expect("a config"))
        .expect("tables");
    assert_eq!(
        tables.iter().map(|t| t.name).collect::<Vec<_>>(),
        [ROPE_TABLE, PROPOSER_ANGLES]
    );

    let more = config(&EIGHT_B_EAGLE3.replacen('{', "{\"other\":1,", 1)).expect("a config");
    assert_eq!(
        BOTH.read(more).map(|_| ()),
        Err(ModelError::Unread(vec!["other".into()]))
    );
}

/// **What the load step makes for the drafter, no step reads and none gives out.** Planted in the
/// reference: an edge from the node that gives the word, such a node among those that a step gives
/// out, among a step's own, made by another operator, and made of what is no weight. Each is
/// refused by its node.
#[test]
fn a_step_that_reads_what_is_loaded_for_the_drafter_is_refused() {
    let mut source = config(EIGHT_B_EAGLE3).expect("a config");
    let read = read_with_drafter(&mut source, 2_048).expect("the model and its drafter");
    let (model, drafter) = read.joined().expect("the model and its drafter");
    let made = model.graph.nodes.len();
    let two = with_parts_for(model, &drafter, &HALVES, 2).expect("two cards");
    let data = &two.reference.data;
    assert_eq!(loaded_stands_alone(data, &[]), Ok(()));
    let word = data.graph.stages[0].outputs[0] as usize;
    let refused = |plant: &dyn Fn(&mut ModelWire)| {
        let mut wrong = data.clone();
        plant(&mut wrong);
        loaded_stands_alone(&wrong, &[]).expect_err("the planted fault was not seen")
    };
    let edge = |d: &mut ModelWire| {
        let mut i = d.graph.nodes[word].inputs[0].clone();
        i.source.base.0 = made as u64;
        d.graph.nodes[word].inputs.push(i);
    };
    let reads = format!(
        "node {word} reads node {made}, which the load step makes for the network beside the model"
    );
    assert_eq!(refused(&edge), reads);
    let of = |what: &str| format!("node {made} of the load step {what}");
    assert_eq!(
        refused(&|d| d.graph.stages[0].outputs.push(made as u64)),
        of("is given out")
    );
    assert_eq!(
        refused(&|d| d.graph.stages[0].nodes.push(made as u64)),
        of("stands in a step too")
    );
    let id = &data.ops[data.graph.nodes[word].op as usize].id;
    let other = |d: &mut ModelWire| d.graph.nodes[made].op = d.graph.nodes[word].op;
    assert_eq!(
        refused(&other),
        of(&format!("is {id}, which cuts no weight"))
    );
    let of_a_word = |d: &mut ModelWire| d.graph.nodes[made].inputs[0].source.base.0 = word as u64;
    assert_eq!(
        refused(&of_a_word),
        of(&format!("reads node {word}, which is no weight"))
    );
}

/// Planted: **a drafter that goes on from what a card does not have whole** is refused, since no
/// check of values looks at a pass: a weight as long as the model's row, which no step computes,
/// and a row that the first card alone makes. And a list without the kernel that picks the draft
/// token leaves that step without one. Control: the drafter as it is, with the target's own
/// kernels.
#[test]
fn a_drafter_that_goes_on_from_a_part_of_a_row_is_refused() {
    let source = config(EIGHT_B_EAGLE3).expect("a config");
    let (model, network) = BOTH.both(&source).expect("the model and its drafter");
    let why = |network: &Proposer, kernels: &KernelCatalogWire| {
        let answer = with_drafter(&source, kernels, |on, kept, own| {
            let planted = DrafterSpec { network, ..own };
            survey_with_drafter(&model, on, kernels, &placement(2), kept, planted)
                .map_err(|e| format!("{e:?}"))
        });
        answer.map(|all| {
            let refused = all
                .iter()
                .flat_map(|(_, survey)| survey)
                .filter_map(|(_, answer)| answer.as_ref().err());
            refused.map(|e| format!("{e:?}")).collect::<BTreeSet<_>>()
        })
    };
    let kernels = (MI210_DRAFTER.catalog)();
    assert_eq!(why(&network, &kernels), Ok(BTreeSet::new()));
    let len = model.graph.nodes[network.start_node.0 as usize].len;
    let weight = (0..model.graph.nodes.len()).find(|n| {
        model.graph.kind(NodeIxWire(*n as u64)) == Kind::Weight && model.graph.nodes[*n].len == len
    });
    let from_a_weight = Proposer {
        start_node: NodeIxWire(weight.expect("a weight as long as a row") as u64),
        ..network.clone()
    };
    let said = why(&from_a_weight, &kernels).expect_err("a row that no step computes");
    assert!(said.contains("not computed whole on each card"), "{said}");
    let [every, one] = &network.parts[..] else {
        panic!("{} parts", network.parts.len())
    };
    let hands = ProposerPart {
        output_node: one.pick.expect("it picks").proposed_token,
        ..one.clone()
    };
    let takes = ProposerPart {
        input_node: one.position,
        position: None,
        ..one.clone()
    };
    // Four passes run, and the last part is the usual one.
    let first_alone = Proposer {
        parts: vec![every.clone(), hands, takes, one.clone()],
        start_node: network.start_node,
    };
    let said = why(&first_alone, &kernels).expect_err("a row of the first card alone");
    assert!(
        said.contains("the first card alone makes the row"),
        "{said}"
    );
    let mut fewer = kernels.clone();
    fewer
        .entries
        .retain(|e| e.covers.ops.iter().all(|o| o.op != ops::FIRST_LARGEST));
    assert!(
        fewer.entries.len() < kernels.entries.len(),
        "nothing was planted"
    );
    let lacks = why(&network, &fewer).expect("each step has its kernel or says that it lacks one");
    let picks = format!("op: \"{}\"", ops::FIRST_LARGEST);
    assert!(lacks.iter().any(|e| e.contains(&picks)), "{lacks:?}");
}
