//! Llama 3.1 8B over two devices: the model graph, the parts table and the certificate the plan
//! builder writes, judged by the graph verifier's certificate check
//! (`certificate::check_admissible`).
use coral_model_llama31::tp2::HALVES;
use coral_model_llama31::{Config, Model};
use coral_planner_lm::plan::halves::split;
use coral_graph_verifier::certificate::check_admissible;
use coral_plan_schema::graph::Kind;
use coral_plan_schema::data::{DeploymentWire, NodeIdWire, RewriteWire, UseWire};
use coral_plan_schema::ids::NodeIxWire;
use coral_graph_ir::refusal::GraphRefusal;
use coral_test_plans::config;
use coral_test_plans::read::{checked, nothing};

/// The published settings of Llama 3.1 8B that Coral reads (`std/models/configs/README.md`).
const LLAMA31_8B_CONFIG: &str = include_str!("../../../std/models/configs/llama31_8b.config.json");

#[test]
fn the_two_device_certificate_is_admissible() -> Result<(), String> {
    let c = Config::read(&mut config(LLAMA31_8B_CONFIG)?).map_err(|e| format!("{e:?}"))?;
    let m = Model::new(c)?;
    let mut g = m.graph.clone();
    let s = split(&mut g, &HALVES, 2)?;
    let mut gd = m.graph_data().map_err(|e| format!("{e:?}"))?;
    gd.kinds = g.kinds();
    let cert = s.cert(gd.nodes.len());
    gd.parts = s.parts;
    let mut steps = 0u64;
    let d = checked(&DeploymentWire {
        reference_graph: gd,
        cert,
        ..nothing()
    });
    let r = check_admissible(&d.reference_graph, &d.cert, &mut steps);
    assert_eq!(r, Ok(()), "refused: {r:?}");
    Ok(())
}

/// Every computed node that is neither split nor the sampler, copied for both devices. An addition
/// is kept twice on each: the sum the next norm reads and the stored one. `edges`: also say which
/// copy each input of the model's graph reads, which the core asks beside the entries of the
/// consumers' own copies and parts.
fn copied(edges: bool) -> Result<Result<(), GraphRefusal>, String> {
    let c = Config::read(&mut config(LLAMA31_8B_CONFIG)?).map_err(|e| format!("{e:?}"))?;
    let m = Model::new(c)?;
    let mut g = m.graph.clone();
    let s = split(&mut g, &HALVES, 2)?;
    let mut gd = m.graph_data().map_err(|e| format!("{e:?}"))?;
    gd.kinds = g.kinds();
    let mut cert = s.cert(gd.nodes.len());
    gd.parts = s.parts;
    let id = |n: usize| g.ops[g.nodes[n].op].id.as_str();
    let split_node = |n: usize| s.nodes.iter().any(|(x, _)| x.0 as usize == n);
    let whole = |n: usize| {
        let ix = NodeIxWire(n as u64);
        !matches!(g.kind(ix), Kind::Weight | Kind::ClientInput) && ix != m.sample && !split_node(n)
    };
    let kept = |n: usize| if id(n) == "coral/add" { 2 } else { 1 };
    let mut n_copied = 0;
    for n in (0..g.nodes.len()).filter(|&n| whole(n)) {
        let mut uses = vec![];
        for (r, node) in g.nodes.iter().enumerate() {
            for i in (0..node.inputs.len()).filter(|&i| node.inputs[i].0 .0 as usize == n) {
                // The norm reads the first copy kept on its device, every other reader the last.
                let local = if id(r) == "coral/rms-norm" {
                    0
                } else {
                    kept(n) - 1
                };
                let mut put = |sub: u64, rank: u64| {
                    let consumer = NodeIdWire {
                        base: NodeIxWire(r as u64),
                        sub,
                    };
                    uses.push(UseWire {
                        consumer,
                        input: i as u64,
                        copy: rank * kept(n) + local,
                    });
                };
                if edges {
                    put(0, 0);
                }
                let per_rank = if whole(r) { kept(r) } else { 1 };
                for rank in 0..2 {
                    for j in 0..per_rank {
                        put(rank * per_rank + j + 1, rank);
                    }
                }
            }
        }
        cert[n] = RewriteWire::Replicate {
            copies: 2 * kept(n),
            uses,
        };
        n_copied += 1;
    }
    assert_eq!(n_copied, 133);
    let d = checked(&DeploymentWire {
        reference_graph: gd,
        cert,
        ..nothing()
    });
    Ok(check_admissible(&d.reference_graph, &d.cert, &mut 0))
}

#[test]
fn the_certificate_with_every_other_node_copied_is_admissible() -> Result<(), String> {
    assert_eq!(copied(true)?, Ok(()));
    Ok(())
}

#[test]
fn copies_without_the_graph_edges_are_refused() -> Result<(), String> {
    let Err(GraphRefusal::Failed { cause, .. }) = copied(false)? else {
        return Err("a copied node with no copy named for an input passes".into());
    };
    assert_eq!(cause, "input reads a copied node and names no copy");
    Ok(())
}
