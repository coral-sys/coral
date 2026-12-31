//! **What each card computes of a picture, where two make its rows together**: read off the walk
//! that the plan builder takes over the published sizes, no kernel asked.
use coral_model_gemma3::vision::{Vision, VisionConfig, BY_PATCHES};
use coral_test_plans::libraries::LmLibrary;
use coral_model_gemma3::pictures::HALVES_WITH_PICTURES;
use coral_plan_ir::plugin::library::Library;
use coral_graph_verifier::certificate::check_admissible;
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::graph::Reach;
use coral_plan_schema::kernel::PartNeedWire;
use coral_planner_lm::plan::halves::{split_but, ByRows};
use coral_planner_lm::plan::WalkStep;
use coral_planner_lm::walk::Item;
use coral_test_plans::config;
use coral_test_plans::gemma3_27b::{PAGES, TWENTY_SEVEN_B};
use coral_test_plans::picture_plan::{model, plans, with_layers, LeafNamed, TextBeside};
use coral_test_plans::read::checked;

/// The cards exchange the patches, the norm in front of each attention and the last norm, and
/// nothing else. A card's own steps are halves from the first product to the last norm, but for the
/// keys and the values.
#[test]
fn the_cards_exchange_the_patches_and_a_norm_a_layer() -> Result<(), String> {
    let sizes = VisionConfig::read(&mut config(TWENTY_SEVEN_B)?).map_err(|e| format!("{e:?}"))?;
    let (mut g, v) = Vision::alone(sizes)?;
    let (first, cut) = (v.before_the_patches(), v.by_patches());
    let own = g.computed().into_iter().collect();
    let rows = ByRows {
        lines: &BY_PATCHES,
        first: &first,
        cut: &cut,
    };
    let steps = split_but(&mut g, &[], &own, Some(&rows), 2)?.steps(&g)?;

    let joint: Vec<_> = steps.iter().filter(|s| s.joint).map(|s| s.item).collect();
    let norms = v
        .layers
        .iter()
        .map(|l| l.norm_attn)
        .chain([v.norm_out])
        .map(Item::Compute);
    assert_eq!(
        joint,
        [Item::Gather(v.patches)]
            .into_iter()
            .chain(norms)
            .collect::<Vec<_>>()
    );
    // The numbers that go from card to card: all of the patches once, and of every norm each card's
    // half.
    let sent: u64 = steps.iter().filter(|s| s.joint).map(|s| s.len).sum();
    assert_eq!(
        sent,
        v.config.pixels() + 28 * v.config.patches() * v.config.hidden
    );

    let whole = |s: &&WalkStep| !s.joint && matches!(s.part, PartNeedWire::Copy { .. });
    let mut on_each: Vec<_> = steps
        .iter()
        .filter(whole)
        .filter(|s| s.rank == 1)
        .map(|s| s.item.node())
        .collect();
    on_each.sort_unstable();
    let keys = v
        .layers
        .iter()
        .flat_map(|l| &l.qkv[1..])
        .flat_map(|b| [b.product, b.bias, b.sum]);
    let tail = [v.blocks, v.pooled, v.normed, v.projection, v.rows];
    let mut want: Vec<_> = keys.chain(tail).collect();
    want.sort_unstable();
    assert_eq!(on_each, want);
    Ok(())
}

/// **The laws and the rewritten graph take the split**, the text's halves and the encoder's patches
/// in one table: asked of the graph alone, before there is a plan or a kernel.
#[test]
fn the_laws_take_the_encoder_by_patches() -> Result<(), String> {
    let m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let mut graph = m.text.graph.clone();
    let own = graph
        .computed()
        .into_iter()
        .filter(|n| *n > m.vision.picture)
        .collect();
    let (first, cut) = (m.vision.before_the_patches(), m.vision.by_patches());
    let rows = ByRows {
        lines: &BY_PATCHES,
        first: &first,
        cut: &cut,
    };
    let split = split_but(&mut graph, &HALVES_WITH_PICTURES, &own, Some(&rows), 2)?;
    assert!(cut.iter().all(|n| split.nodes.iter().any(|(m, _)| m == n)));
    let layout = split.layout(&m.text, &graph, &|_| None)?;
    let d = DeploymentWire {
        policy: layout.policy,
        devices: vec![],
        reference_graph: layout.reference_graph,
        cert: layout.cert,
        contracts: vec![],
        plans: vec![],
    };
    let mut d = checked(&d);
    <LmLibrary>::check(&d).map_err(|e| format!("the laws: {e:?}"))?;
    check_admissible(&d.reference_graph, &d.cert, &mut 0)
        .map_err(|e| format!("the graph: {e:?}"))?;
    // A part that computes one row too few is refused by its law.
    let q = &m.text.graph.nodes[m.vision.layers[0].norm_attn.0 as usize];
    let row = d
        .reference_graph
        .parts
        .iter()
        .find(|p| p.op == q.op as u64)
        .ok_or("no split of the norm")?
        .ops[1];
    d.policy.ops[row as usize].attributes[0] -= 1;
    assert!(<LmLibrary>::check(&d).is_err());
    Ok(())
}

/// **A model that takes pictures and reads the last tokens on the device is refused by name**: each
/// plan beside the text's would count those tokens by its own class alone. The model as it is reads
/// none.
#[test]
fn a_model_that_feeds_its_tokens_takes_no_picture() -> Result<(), String> {
    let mut m = model(
        &with_layers(2, 2)?,
        TextBeside::ReadsPictures,
        LeafNamed::Named,
    )?;
    let (rows, picture) = (m.vision.rows, m.vision.picture);
    assert!(m.text.graph.fed().is_empty());
    m.text.graph.nodes[rows.0 as usize]
        .inputs
        .push((picture, Reach::Fed));
    let why = plans(&m, PAGES).err().ok_or("it has plans")?;
    assert!(
        why.contains("steps read the last tokens on the device"),
        "{why}"
    );
    Ok(())
}
