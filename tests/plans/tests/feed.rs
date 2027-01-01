//! Whole plans whose steps may take their token from the step before on the device
//! (`TokenModel::fed`): the tiny model on the CPU's kernels, and Llama 3.1 8B cut to two layers on
//! one and two MI210s, every class, through all of `verify_plan`; and the published sizes of the
//! other models (`feed/models.rs`). No served model has the edge. That each kernel is declared is
//! `verify_deployment`'s check, which is not asked here.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]
#[path = "support/names.rs"]
mod names;
#[path = "support/numbers.rs"]
mod numbers;

use coral_cpu_kernels as cpu;
use coral_decode_rules::token::rule::token_links_exec;
use coral_runtime_execution::session::homes::kept::check_kept_allocation_ranges;
use coral_plan_analysis::event_tiles::list_events;
use coral_plan_ir::each_part::Sequential;
use coral_runtime_table_checks::frame_names::kind::runs_last_step;
use coral_runtime_table_checks::staged_facts::block_table::BlockTable;
use coral_runtime_table_checks::staged_facts::record_check::InvocationPlaces;
use coral_runtime_table_checks::staged_facts::record_open::open_places;
use coral_runtime_table_checks::staged_facts::table_open::open_table;
use coral_test_plans::llama::catalog;
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::tp2::HALVES;
use coral_model_llama31::{Config, Model};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::halves::split;
use coral_planner_lm::plan::{build, PlanLayout, PlanRole, Plans, Target, LAST_PICKS, PARAMS};
use coral_planner_lm::walk::Item;
use coral_op_dense::feed_token::FEED_FILLER;
use coral_op_dense::sample::MAX_VOCAB;
use coral_graph_ir::data::RewriteData;
use coral_plan_ir::data::{
    ArgData, AssertData, ContractData, DeploymentData, DeviceKindData, OperandData,
};
use coral_plan_ir::ids::{ContractIx, PlanIx};
use coral_plan_devices::contract_bytes::key_bytes;
use coral_plan_dataflow::kept_picks::{plan_keeps_outputs, CAUSE_PICKS_LEFT};
use coral_plan_dataflow::values_src::CAUSE_NO_SOURCE;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::links::{check_links, Links};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_ir::word_join::{check_join_apart, JoinFault, JoinRefusal};
use coral_plan_units::unit;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::data::{LinearWire, PolicyWire};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};
use coral_plan_schema::kernel::{BufferRoleWire, BuiltWire, KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::place::{place, Placed};
use coral_plan_schema::token_step::TokenModel;
use coral_plan_dataflow::kept_whole::check_load_states;
use coral_test_plans::config;
use coral_test_plans::homes::{homes_named, pools_checked, shared_allocation_ranges};
use coral_test_plans::llama::{self, EIGHT_B};
use coral_test_plans::read::checked;
use coral_test_plans::tiny::paged::{CLASSES, PAGES, PAGE_ROWS};
use coral_runtime_requests::{tensor, IntKind, TensorCodecWire, TensorDataWire};

#[path = "feed/models.rs"]
mod models;
#[path = "feed/told.rs"]
mod told;
#[path = "feed/writer.rs"]
mod writer;

/// The most requests a record holds.
const SLOTS: u64 = 32;

/// Where a model's plans run.
struct DeviceSetup {
    kernels: KernelCatalogWire,
    kind: (&'static str, &'static str),
    gpus: u64,
    classes: Vec<BatchBucketWire>,
    slots: u64,
    /// The bytes of the kept picks on a GPU.
    kept: u64,
}

/// One MI210 or two, with the served kernels, whose steps give up to six tokens a request.
fn mi210(gpus: u64) -> DeviceSetup {
    let kernels = catalog();
    let classes = kernels
        .classes_on(gpus)
        .expect("a list for so many GPUs")
        .to_vec();
    DeviceSetup {
        kernels,
        kind: ("hip:gfx90a:64", "hip:gfx90a"),
        gpus,
        classes,
        slots: SLOTS,
        kept: 6 * SLOTS * 8,
    }
}

/// The CPU's kernels, on which the tiny model runs.
fn on_cpu() -> DeviceSetup {
    DeviceSetup {
        kernels: cpu::catalog(),
        kind: (cpu::TARGET, cpu::TARGET),
        gpus: 1,
        classes: CLASSES.to_vec(),
        slots: SLOTS,
        kept: SLOTS * 8,
    }
}

/// The published configuration with other values for some of its keys.
fn text(changed: &[(&str, &str)]) -> Result<String, String> {
    changed
        .iter()
        .try_fold(EIGHT_B.to_string(), |text, (key, value)| {
            let at = text.find(&format!("\"{key}\"")).ok_or("no such key")?;
            let from = at + text[at..].find(':').ok_or("no value")? + 1;
            let to = from + text[from..].find([',', '}']).ok_or("no end")?;
            Ok(format!("{}{value}{}", &text[..from], &text[to..]))
        })
}

/// A Llama as the plans take it, and the nodes that its rule names.
struct Llama {
    /// Its graph as its crate builds it, without the edge.
    own: Model,
    /// The model as a server takes it.
    taken: TokenModel,
}

impl Llama {
    fn words(&self) -> &[u64] {
        &self.taken.reference.data.decode[0].attributes
    }

    /// The token leaf, and the sampled token.
    fn ends(&self) -> [u64; 2] {
        [self.words()[3], self.words()[8]]
    }

    /// The node that takes the token, and the embedding, which reads it.
    fn join(&self) -> Option<[u64; 2]> {
        (self.words()[13] == 1).then(|| [self.words()[15], self.own.embed.0 + 1])
    }
}

/// Llama 3.1 8B with two layers.
fn cut(feed: bool) -> Result<Llama, String> {
    model(&text(&[("num_hidden_layers", "2")])?, feed)
}

/// A model small enough for the CPU's kernels.
fn tiny() -> Result<Llama, String> {
    let sizes = [
        ("hidden_size", "16"),
        ("intermediate_size", "24"),
        ("num_attention_heads", "2"),
        ("num_key_value_heads", "1"),
        ("num_hidden_layers", "2"),
        ("vocab_size", "32"),
        ("torch_dtype", "\"float32\""),
    ];
    model(&text(&sizes)?, true)
}

fn model(text: &str, feed: bool) -> Result<Llama, String> {
    let own = Model::new(Config::read(&mut config(text)?).map_err(|e| format!("{e:?}"))?)?;
    let taken = own.token_model(own.reference().map_err(|e| format!("{e:?}"))?);
    Ok(Llama {
        own,
        taken: if feed { taken.fed()? } else { taken },
    })
}

/// The plans of `m`, after `change` to what the walk gives.
fn built(
    m: &Llama,
    on: &DeviceSetup,
    change: impl Fn(&mut PlanLayout<'_>),
) -> Result<Plans, String> {
    let reference = m.taken.reference.clone();
    let cpu = on.kind.0 == cpu::TARGET;
    let pages = if cpu { PAGES } else { 8193 } as i64;
    let target = Target {
        device_kind: on.kind.0.into(),
        backend: on.kind.1.into(),
        ranks: (1..=on.gpus).collect(),
        classes: on.classes.clone(),
        pool: llama::pool(&m.own, if cpu { PAGE_ROWS } else { 16 }, on.gpus),
        pages: vec![(pages, pages)],
        slots: on.slots,
        width: std::num::NonZeroU64::MIN,
        silent_steps: false,
        copy_digest: vec![0xc0; 32],
        host_copy_digest: vec![0xc1; 32],
        host_read_digest: vec![0xc2; 32],
        host_slice_digest: vec![6; 32],
    };
    let layer = |n: NodeIxWire| m.taken.region_of[n.0 as usize];
    let mut graph = m.taken.graph.clone();
    let (data, codecs) = (reference.data, reference.codecs);
    let split = split(&mut graph, &HALVES, on.gpus)?;
    let steps = split.steps(&graph)?;
    let mut g1 = data.graph;
    g1.kinds = graph.kinds();
    let cert = split.cert(g1.nodes.len());
    let policy = PolicyWire {
        ops: graph.registered_specs(),
        codecs,
        decode: data.decode,
        laws: vec![],
        parts: split.laws,
    };
    g1.parts = split.parts;
    let mut layout = PlanLayout {
        own_rows: coral_planner_lm::plan::OwnRows::default(),
        whole_arrays: false,
        order: vec![],
        graph: &graph,
        reference_graph: g1,
        policy,
        leaves: data.leaves,
        steps,
        cert,
        layer_of: &layer,
        weight_file_formats: std::collections::BTreeMap::new(),
        laid: vec![],
    };
    change(&mut layout);
    build(layout, &on.kernels, &target).map_err(|e| format!("{e:?}"))
}

/// The model and its plans, as the plan verifier reads them.
fn verified(m: &Llama, on: &DeviceSetup) -> Result<(ModelData, DeploymentData, Plans), String> {
    let plans = built(m, on, |_| {})?;
    let read = checked(&plans.deployment);
    let model = model_of(m.taken.reference.data.clone());
    assert_eq!(verify_plan::<LmLibrary>(&model, &read).err(), None);
    Ok((model, read, plans))
}

/// The port of the step before in unit `u` of plan `q`.
fn feed_port(d: &DeploymentData, q: usize, u: usize) -> Option<usize> {
    d.plans[q].units[u].binding.inputs.iter().position(|t| {
        let g = &t.group;
        g.words.is_empty() && g.linear.terms.is_empty() && g.linear.constant == -4
    })
}

/// Every unit with such a port, as plan, unit and port.
fn feed_ports(d: &DeploymentData) -> Vec<(usize, usize, usize)> {
    let units = d
        .plans
        .iter()
        .enumerate()
        .flat_map(|(q, p)| (0..p.units.len()).map(move |u| (q, u)));
    units
        .filter_map(|(q, u)| feed_port(d, q, u).map(|p| (q, u, p)))
        .collect()
}

/// The parts of the plans that early feeding adds: the parameter, the one joining unit a GPU and
/// class, and the buffer, which every plan numbers alike and which has room for every slot.
fn has_the_feed(d: &DeploymentData, plans: &Plans, on: &DeviceSetup) {
    let mut kept: Vec<Vec<(u64, u64)>> = vec![];
    for (p, out) in d.plans.iter().zip(&plans.plans) {
        // After it a parameter for each store of pages past the first.
        let prev = p.frame.params.get(PARAMS.len()).copied();
        let serving = matches!(out.role, PlanRole::Serving(_));
        assert_eq!(
            (p.frame.params.len(), prev),
            (
                PARAMS.len() + plans.stores.len(),
                Some((0, if serving { SLOTS as i64 } else { 0 }))
            ),
            "{:?}",
            out.role
        );
        let picks = |h: &Home| *h == Home::Shared(LAST_PICKS.into());
        let mut buffers = vec![];
        for (rank, _, b) in out.homes.iter().filter(|(_, h, _)| picks(h)) {
            let at = &p.frame.buffers[b.0 as usize];
            let tiles = &p.frame.allocs[at.alloc as usize].tiles;
            assert_eq!(
                (at.first, at.count as usize, tiles.len()),
                (0, 1, 1),
                "storage of its own"
            );
            assert_eq!(tiles[0].constant as u64, on.kept);
            buffers.push((*rank, b.0));
        }
        kept.push(buffers);
    }
    assert_eq!(
        kept[0].iter().map(|(r, _)| *r).collect::<Vec<_>>(),
        (0..on.gpus).collect::<Vec<_>>()
    );
    assert!(kept.iter().all(|b| *b == kept[0]), "{kept:?}");
    assert_eq!(feed_ports(d).len(), on.classes.len() * on.gpus as usize);
}

/// What a session checks when it opens, of all that the plans alone decide and `verify_plan` does
/// not see: the places of a record's tokens in each serving plan, the plans that update the block
/// table (`table`: its rows and words a row), what the load plan leaves, and one home for each kept
/// allocation and for the pool's pages. The rows' tables of each serving plan are given back.
fn opens(
    d: &DeploymentData,
    plans: &Plans,
    table: (usize, usize),
    pages: u32,
) -> Result<Vec<InvocationPlaces>, String> {
    let of = |f: fn(&PlanRole) -> bool| -> Vec<usize> {
        plans
            .plans
            .iter()
            .enumerate()
            .filter(|(_, o)| f(&o.role))
            .map(|(q, _)| q)
            .collect()
    };
    let load = of(|r| matches!(r, PlanRole::Load))[0];
    assert_eq!(check_load_states(d, load, &mut 0).err(), None);
    let words = BlockTable::open(pages, table.0, table.1).ok_or("no table")?;
    let updates = of(|r| matches!(r, PlanRole::Update { .. }));
    assert_eq!(
        open_table(
            d,
            Some((&updates, &words)),
            load,
            &list_events(d, &Sequential, &mut 0).map_err(|e| format!("{e:?}"))?,
            &mut 0
        )
        .err(),
        None
    );
    let homes = shared_allocation_ranges(d);
    assert_eq!(
        check_kept_allocation_ranges(d, &homes, homes_named(&homes)),
        Ok(())
    );
    assert_eq!(names::ranges_at_open(d).err(), None);
    assert_eq!(pools_checked(d, pages).1, Ok(()));
    let serving = of(|r| matches!(r, PlanRole::Serving(_)));
    serving
        .iter()
        .map(|q| open_places(d, *q, &mut 0).map_err(|e| format!("plan {q}: {e:?}")))
        .collect()
}

/// The slots stand first in the rows' block, and the join's two tables after every other table.
#[test]
fn a_session_finds_the_words_of_a_record() -> Result<(), String> {
    let cases = [
        (tiny()?, on_cpu(), (32, 16), PAGES as u32),
        (cut(true)?, mi210(1), (32, 8192), 8193),
    ];
    for (m, on, table, pages) in cases {
        let (_, d, plans) = verified(&m, &on)?;
        for (places, out) in opens(&d, &plans, table, pages)?.iter().zip(&plans.plans) {
            assert_eq!(
                places.cells.first().map(|c| c.at.slots.at),
                Some(0),
                "{:?}",
                out.role
            );
            let tables: Vec<&str> = out
                .staged
                .iter()
                .filter_map(|(_, h, _, _)| {
                    if let Home::Shared(role) = h {
                        Some(role.as_str())
                    } else {
                        None
                    }
                })
                .collect();
            assert_eq!(
                (tables[0], &tables[tables.len() - 2..]),
                ("slots", &["has", "src"][..]),
                "{:?}",
                out.role
            );
        }
    }
    Ok(())
}

#[test]
fn the_tiny_plans_are_accepted() -> Result<(), String> {
    let on = on_cpu();
    let (_, d, plans) = verified(&tiny()?, &on)?;
    has_the_feed(&d, &plans, &on);
    Ok(())
}

#[test]
fn the_llama_plans_on_one_gpu_are_accepted() -> Result<(), String> {
    let on = mi210(1);
    let (_, d, plans) = verified(&cut(true)?, &on)?;
    has_the_feed(&d, &plans, &on);
    opens(&d, &plans, (32, 8192), 8193)?;
    Ok(())
}

/// The rule's links, as the plan verifier reads them from its row.
fn links(d: &DeploymentData) -> Links {
    token_links_exec(&d.policy.decode[0].attributes)
}

/// Where the units stand that compute node `n`: plan and unit.
fn computing(d: &DeploymentData, n: u64) -> Vec<(usize, usize)> {
    let units = d
        .plans
        .iter()
        .enumerate()
        .flat_map(|(q, p)| (0..p.units.len()).map(move |u| (q, u)));
    units
        .filter(|(q, u)| {
            d.plans[*q].units[*u]
                .binding
                .body_nodes
                .iter()
                .any(|x| x.base.0 == n)
        })
        .collect()
}

/// **The join stands apart in every plan**, so that a token read on the GPU and the same token put
/// into the leaf by the host are one run: the two checks of a rule with a feed edge take the tiny
/// plans and those of Llama on one GPU and on two, where one unit a class and GPU computes the
/// join.
#[test]
fn the_join_stands_apart_in_every_plan() -> Result<(), String> {
    for (m, on) in [
        (tiny()?, on_cpu()),
        (cut(true)?, mi210(1)),
        (cut(true)?, mi210(2)),
    ] {
        let (_, d, _) = verified(&m, &on)?;
        assert_eq!(check_links(&d.reference_graph, &links(&d)), Ok(()));
        assert_eq!(check_join_apart(&d, &links(&d)), Ok(()));
        assert_eq!(
            computing(&d, m.join().ok_or("no join")?[0]).len(),
            on.gpus as usize * on.classes.len()
        );
    }
    Ok(())
}

/// Controls on Llama's plans, each with its cause: the embedding reads the leaf itself, in the
/// graph or in one unit; a node beside the join in one unit reads the leaf; a unit names more body
/// nodes than its contract has; the certificate splits the join. What a joining unit reads and
/// stores beside that is no matter of this check, so the plan verifier is asked too: it refuses a
/// unit that reads another node than the join does, one that stores the join under another node's
/// name, and three that store under the join's name what is not the join: another node's value, or
/// one of the join's operands.
#[test]
fn a_join_that_does_not_stand_apart_is_refused() -> Result<(), String> {
    let mut on = mi210(1);
    on.classes.truncate(3);
    let m = cut(true)?;
    let (model, d, _) = verified(&m, &on)?;
    let l = links(&d);
    let ([leaf, _], [join, embed]) = (m.ends(), m.join().ok_or("no join")?);
    let ((q, u), (r, v)) = (
        computing(&d, embed)[0],
        *computing(&d, join).last().ok_or("no join")?,
    );

    let mut other = d.clone();
    other.reference_graph.nodes[embed as usize].inputs[0]
        .source
        .base
        .0 = leaf;
    let why =
        "a node reads the input leaf and not the output over the feed edge, or the other way round";
    assert_eq!(check_links(&other.reference_graph, &l), Err(why));

    let refused = |why: JoinRefusal, change: &dyn Fn(&mut DeploymentData)| {
        let mut other = d.clone();
        change(&mut other);
        assert_eq!(check_join_apart(&other, &l), Err(why));
    };
    let at = |plan, unit, why| JoinRefusal::Unit { plan, unit, why };
    refused(at(q, u, JoinFault::LeafWithoutJoin { port: 0 }), &|d| {
        d.plans[q].units[u].binding.inputs[0].node.base.0 = leaf;
    });
    let one_more = |d: &mut DeploymentData| {
        let more = d.plans[q].units[u].binding.body_nodes[0].clone();
        d.plans[r].units[v].binding.body_nodes.push(more);
    };
    refused(at(r, v, JoinFault::BodyUnnamed), &one_more);
    // The leaf is what the join reads first, and the lookup's first operand is the token.
    refused(at(r, v, JoinFault::ReadsBesideJoin { node: 1 }), &|d| {
        one_more(d);
        let of = |d: &DeploymentData, q: usize, u: usize| {
            d.contracts[d.plans[q].units[u].contract.0 as usize].clone()
        };
        let (mut both, lookup) = (of(d, r, v), of(d, q, u));
        both.body.push(lookup.body[0].clone());
        d.plans[r].units[v].contract = ContractIx(d.contracts.len() as u64);
        d.contracts.push(both);
    });
    refused(JoinRefusal::JoinSplit, &|d| {
        d.cert
            .resize(d.reference_graph.nodes.len(), RewriteData::Identity);
        d.cert[join as usize] = RewriteData::ProvedLaw { law: 0, added: 1 };
    });

    let by_the_verifier = |why: &str, apart, change: &dyn Fn(&mut DeploymentData)| {
        let mut other = d.clone();
        change(&mut other);
        assert_eq!(check_join_apart(&other, &l), apart);
        let said = verify_plan::<LmLibrary>(&model, &other).err();
        let Some(Refusal::Failed {
            rule: Rule::Bindings,
            cause,
            site,
            ..
        }) = said
        else {
            panic!("{said:?}")
        };
        let at = (site.plan, site.unit.map(|x| x.0));
        assert_eq!((cause, at), (why, (Some(r as u64), Some(v as u64))));
    };
    by_the_verifier(unit::GRAPH, Ok(()), &|d| {
        d.plans[r].units[v].binding.inputs[0].node.base.0 = embed;
    });
    by_the_verifier(unit::SHAPE, Ok(()), &|d| {
        d.plans[r].units[v].binding.outputs[0].node.base.0 = embed;
    });
    let no_join = at(r, v, JoinFault::LeafWithoutJoin { port: 0 });
    by_the_verifier(unit::SHAPE, Err(no_join), &|d| {
        d.plans[r].units[v].binding.body_nodes[0].base.0 = embed;
    });
    for operand in [0, 1] {
        by_the_verifier(unit::SHAPE, Ok(()), &|d| {
            let mut copies = d.contracts[d.plans[r].units[v].contract.0 as usize].clone();
            copies.outputs[0].source = OperandData::Input(operand);
            d.plans[r].units[v].contract = ContractIx(d.contracts.len() as u64);
            d.contracts.push(copies);
        });
    }
    Ok(())
}

/// **What each plan does with the sampled token**: every serving plan computes it, leaves it for
/// the next record on every GPU, and hands it to the host; and its records are of token rows, never
/// of one request alone, also in a class of one request. The other plans do none of it. A new sort
/// of plan that samples and does not leave its picks is told here, before `verify_plan` refuses it
/// at a server's start.
fn samples_and_leaves(d: &DeploymentData, plans: &Plans, on: &DeviceSetup) {
    let sampled = |a: &&AssertData| matches!(a, AssertData::Stores { target, .. } if target.group.linear.constant == -2);
    let buffer = |a: &AssertData| match a {
        AssertData::Stores { view, .. } => view.cells[0].buffer.0,
        _ => panic!("a stored value"),
    };
    for (q, (p, out)) in d.plans.iter().zip(&plans.plans).enumerate() {
        let of =
            |b: u64| p.frame.allocs[p.frame.buffers[b as usize].alloc as usize].device as usize;
        let picks = |b: u64| {
            out.homes
                .iter()
                .any(|(_, h, x)| *h == Home::Shared(LAST_PICKS.into()) && x.0 == b)
        };
        let left: Vec<u64> = p.exit.iter().filter(sampled).map(buffer).collect();
        let kept = left.iter().filter(|b| picks(**b)).count();
        let to_host = left
            .iter()
            .filter(|b| matches!(d.devices[of(**b)].kind, DeviceKindData::Host))
            .count();
        let serves = matches!(out.role, PlanRole::Serving(_));
        let does = (
            plan_keeps_outputs(d, q, &mut 0),
            kept,
            to_host,
            runs_last_step(p),
        );
        let want = if serves {
            (true, on.gpus as usize, 1, Some(false))
        } else {
            (false, 0, 0, Some(false))
        };
        assert_eq!(does, want, "plan {q}, {:?}", out.role);
    }
}

#[test]
fn every_plan_that_samples_leaves_its_picks_and_hands_them_out() -> Result<(), String> {
    for (m, on) in [
        (tiny()?, on_cpu()),
        (cut(true)?, mi210(1)),
        (cut(true)?, mi210(2)),
    ] {
        let (_, d, plans) = verified(&m, &on)?;
        samples_and_leaves(&d, &plans, &on);
    }
    Ok(())
}

/// A server may hold more requests than one record has. The last picks are then as many as the
/// largest class has requests, not as many as there are slots.
#[test]
fn the_last_picks_are_at_most_the_requests_of_a_record() -> Result<(), String> {
    let mut on = DeviceSetup {
        slots: 256,
        ..mi210(1)
    };
    on.classes.retain(|c| c.requests <= 4 && c.tokens <= 64);
    let most = on
        .classes
        .iter()
        .map(|c| c.requests)
        .max()
        .ok_or("a class")?;
    let (_, d, plans) = verified(&cut(true)?, &on)?;
    let serving = d
        .plans
        .iter()
        .zip(&plans.plans)
        .filter(|(_, o)| matches!(o.role, PlanRole::Serving(_)));
    for (p, _) in serving {
        assert_eq!(
            p.frame.params[PARAMS.len() - 1..],
            [(256, 256), (0, most as i64)]
        );
    }
    Ok(())
}

/// On two GPUs one gather brings the sampled token to both, and each joins from its own copy.
#[test]
fn the_llama_plans_on_two_gpus_are_accepted() -> Result<(), String> {
    let on = mi210(2);
    let (_, d, plans) = verified(&cut(true)?, &on)?;
    has_the_feed(&d, &plans, &on);
    opens(&d, &plans, (32, 8192), 8193)?;
    Ok(())
}

/// The joining kernel's contract is one and the same whichever GPU sampled: it keeps its key bytes
/// when the picks it reads start at the second GPU's part, 256 bytes on. Control: a start that is
/// no whole tile gives other bytes.
#[test]
fn the_join_has_one_key_wherever_its_part_starts() -> Result<(), String> {
    let mut on = mi210(1);
    on.classes.truncate(3);
    let (_, read, plans) = verified(&cut(true)?, &on)?;
    let (q, u, p) = feed_ports(&read)[0];
    let unit = &plans.deployment.plans[q].units[u];
    let contract = &plans.deployment.contracts[unit.contract.0 as usize];
    let picks = contract.inputs[p].view.cells[0].buffer;
    let key = |at: i64| {
        let frame = (0..plans.deployment.plans[q].frame.buffers.len() as u64).map(BufferIxWire);
        let role = |buffer| BufferRoleWire {
            buffer,
            role: String::new(),
            bytes: None,
            scratch: false,
            rank: None,
            persistent: false,
        };
        let start = |b| LinearWire {
            constant: if b == picks { at } else { 0 },
            terms: vec![],
            stride_terms: vec![],
        };
        let places: Vec<Placed> = frame
            .clone()
            .map(|buffer| Placed {
                buffer,
                offset: start(buffer),
            })
            .collect();
        let built = BuiltWire {
            origin: None,
            contract: contract.clone(),
            run_first: None,
            binding: unit.binding.clone(),
            buffers: frame.map(role).collect(),
        };
        let (moved, _) = place(built, &places).map_err(|e| format!("{e:?}"))?;
        assert_eq!(moved == *contract, at == 0);
        let mut d = plans.deployment.clone();
        d.contracts[unit.contract.0 as usize] = moved;
        let d = checked(&d);
        let k = &d.contracts[unit.contract.0 as usize];
        key_bytes(&d, PlanIx(q as u64), k).ok_or(format!("no key at {at}"))
    };
    assert!(key(256)? == key(0)?, "the second GPU's part");
    assert!(key(128)? != key(0)?, "half a tile on");
    Ok(())
}

/// Control: the two-GPU plans without the gather, which never send the token. The second GPU's join
/// reads picks that no record left there, and `verify_plan` says so by name.
#[test]
fn two_gpus_that_leave_the_copy_out_are_refused() -> Result<(), String> {
    let m = cut(true)?;
    let without = |l: &mut PlanLayout<'_>| {
        l.steps
            .retain(|s| !(s.joint && s.item == Item::Gather(NodeIxWire(m.ends()[1]))))
    };
    let plans = built(&m, &mi210(2), without)?;
    let model = model_of(m.taken.reference.data.clone());
    let d = checked(&plans.deployment);
    // Each plan takes the second GPU's picks from its entry, and none leaves them there.
    for (p, out) in d
        .plans
        .iter()
        .zip(&plans.plans)
        .filter(|(_, out)| matches!(out.role, PlanRole::Serving(_)))
    {
        let mine = |(r, h, _): &&(u64, Home, _)| *r == 1 && *h == Home::Shared(LAST_PICKS.into());
        let (_, _, b) = out.homes.iter().find(mine).ok_or("no buffer")?;
        let on = |a: &&AssertData| matches!(a, AssertData::Stores { view, .. } if view.cells[0].buffer.0 == b.0);
        assert_eq!(
            (
                p.entry.iter().filter(on).count(),
                p.exit.iter().filter(on).count()
            ),
            (1, 0)
        );
    }
    let refusal = verify_plan::<LmLibrary>(&model, &d).err();
    assert!(
        matches!(refusal, Some(Refusal::Failed { cause, .. }) if cause == CAUSE_PICKS_LEFT),
        "{refusal:?}"
    );
    Ok(())
}

/// Control: a gather that takes the token from the GPU that never sampled, and gives it as that
/// GPU's part. Nothing else changes, its place and what it waits for included: its own port has no
/// source.
#[test]
fn a_gather_from_the_gpu_that_never_sampled_is_refused() -> Result<(), String> {
    let mut on = mi210(2);
    on.classes.retain(|c| c.requests == 4 || c.tokens == 64);
    let (model, mut d, _) = verified(&cut(true)?, &on)?;
    let gathers = |k: &ContractData| {
        k.events.len() == 1 && k.events[0].launches.len() == 2 && k.body.is_empty()
    };
    let u = d.plans[0]
        .units
        .iter()
        .rposition(|u| gathers(&d.contracts[u.contract.0 as usize]))
        .ok_or("no gather")?;
    let k = &mut d.contracts[d.plans[0].units[u].contract.0 as usize];
    let sent = [0, 1].map(|q: usize| k.events[0].reads[q].cells[0].buffer.0);
    assert_eq!(
        k.inputs[0].view.cells[0].buffer.0, sent[0],
        "as built, the first GPU's word"
    );
    k.inputs[0].view.cells[0].buffer.0 = sent[1];
    for v in k.outputs.iter_mut().map(|o| &mut o.view) {
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|c| c.offset.linear.constant += (SLOTS * 8) as i64);
    }
    let refusal = verify_plan::<LmLibrary>(&model, &d).err();
    let no_source = matches!(&refusal, Some(Refusal::Failed { rule: Rule::ReachingDefs, cause, site, .. })
        if *cause == CAUSE_NO_SOURCE && site.unit.as_ref().map(|x| x.0) == Some(u as u64));
    assert!(no_source, "{refusal:?}");
    Ok(())
}

/// What `verify_plan` says of the plans of `m` after `change` to the first joining unit's contract
/// and binding.
fn after(
    on: &DeviceSetup,
    change: impl Fn(&mut ContractData, &mut coral_plan_ir::data::BindingData, usize),
) -> Result<Option<Refusal>, String> {
    let (model, mut d, _) = verified(&cut(true)?, on)?;
    let (q, u, p) = feed_ports(&d)[0];
    let k = d.plans[q].units[u].contract.0 as usize;
    change(&mut d.contracts[k], &mut d.plans[q].units[u].binding, p);
    Ok(verify_plan::<LmLibrary>(&model, &d).err())
}

/// Controls: the words `has` and `src` of the joining port, each read at the other's place or one
/// place on. The table's place is the plan's own word, so the count and the first guard must read
/// the same one, and the name and the cell too.
#[test]
fn a_port_that_reads_the_wrong_word_is_refused() -> Result<(), String> {
    let mut on = mi210(1);
    on.classes.retain(|c| c.requests == 4 || c.tokens == 64);
    let word = |a: &coral_plan_ir::data::AffineData| a.words[0].1.index.constant;
    for entry in [true, false] {
        for one_on in [true, false] {
            let refusal = after(&on, |k, b, p| {
                let (src, has) = (word(&b.inputs[p].index), word(&k.inputs[p].members));
                assert_ne!(src, has);
                let (at, other) = if entry {
                    (&mut b.inputs[p].index, has)
                } else {
                    (&mut k.inputs[p].members, src)
                };
                at.words[0].1.index.constant = if one_on {
                    at.words[0].1.index.constant + 1
                } else {
                    other
                };
            })?;
            println!("entry {entry} one_on {one_on}: {refusal:?}");
            assert!(
                matches!(refusal, Some(Refusal::Failed { .. })),
                "entry {entry}, one on {one_on}: {refusal:?}"
            );
        }
    }
    Ok(())
}

/// Control: the count and the first guard of the joining port read one wrong word, so they agree
/// with each other. The kernel's facts still speak of `has`, and the port asks them that its count
/// is 0 or 1.
#[test]
fn a_count_and_a_guard_that_agree_on_a_wrong_word_are_refused() -> Result<(), String> {
    let mut on = mi210(1);
    on.classes.retain(|c| c.requests == 4 || c.tokens == 64);
    for one_on in [true, false] {
        let refusal = after(&on, |k, b, p| {
            let src = b.inputs[p].index.words[0].1.index.constant;
            let port = &mut k.inputs[p];
            let has = port.members.words[0].1.index.constant;
            let wrong = if one_on { has + 1 } else { src };
            port.members.words[0].1.index.constant = wrong;
            assert_eq!(port.view.guards[0].words[0].1.index.constant, has);
            port.view.guards[0].words[0].1.index.constant = wrong;
        })?;
        assert!(
            matches!(
                refusal,
                Some(Refusal::Failed {
                    rule: Rule::Bindings,
                    ..
                })
            ),
            "one on {one_on}: {refusal:?}"
        );
    }
    Ok(())
}

/// Controls: a joining port that may read another entry than the one it names. One of its two
/// guards on `src` is missing, or its cell is the entry that `has` names while its name is `src`'s:
/// both words are written, so only the disagreement is wrong.
#[test]
fn a_port_that_may_read_another_entry_is_refused() -> Result<(), String> {
    let mut on = mi210(1);
    on.classes.truncate(3);
    type Break = fn(&mut ContractData, usize);
    let cases: [(&str, Break); 3] = [
        ("no guard src <= prev - 1", |k, p| {
            drop(k.inputs[p].view.guards.remove(2))
        }),
        ("no guard src >= 0", |k, p| {
            drop(k.inputs[p].view.guards.remove(1))
        }),
        ("another word for the cell than for the name", |k, p| {
            let has = k.inputs[p].members.words[0].1.index.constant;
            k.inputs[p].view.cells[0].offset.words[0].1.index.constant = has;
        }),
    ];
    for (what, change) in cases {
        let refusal = after(&on, |k, _, p| change(k, p))?;
        println!("{what}: {refusal:?}");
        assert!(
            matches!(
                refusal,
                Some(Refusal::Failed {
                    rule: Rule::ReachingDefs,
                    ..
                })
            ),
            "{what}: {refusal:?}"
        );
    }
    Ok(())
}

/// Control: the record says it finds the kept picks one entry further than the join reads them.
#[test]
fn a_kept_fact_about_other_cells_is_refused() -> Result<(), String> {
    let mut on = mi210(1);
    on.classes.truncate(3);
    let (model, mut d, _) = verified(&cut(true)?, &on)?;
    let picks = |a: &&mut AssertData| matches!(a, AssertData::Stores { target, .. } if target.group.linear.constant == -4);
    let Some(AssertData::Stores { view, .. }) = d.plans[0].entry.iter_mut().find(picks) else {
        return Err("no fact".into());
    };
    view.cells[0].offset.linear.constant += 8;
    let refusal = verify_plan::<LmLibrary>(&model, &d).err();
    println!("{refusal:?}");
    assert!(
        matches!(
            refusal,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                ..
            })
        ),
        "{refusal:?}"
    );
    Ok(())
}

/// Control: a join that says nothing of the words it writes. The embedding's entry facts then have
/// no source: the upload does not state them, since the words are not the host's.
#[test]
fn a_join_that_does_not_bound_its_words_is_refused() -> Result<(), String> {
    let mut on = mi210(1);
    on.classes.truncate(3);
    let refusal = after(&on, |k, _, _| k.events[0].int_post.clear())?;
    println!("{refusal:?}");
    assert!(
        matches!(
            refusal,
            Some(Refusal::Failed {
                rule: Rule::ReachingDefs,
                ..
            })
        ),
        "{refusal:?}"
    );
    Ok(())
}

/// The filler is one number in the format of a request's rows and in the leaf's, and no token of
/// any vocabulary. Control: four bytes of ones, which are two numbers.
#[test]
fn the_filler_is_one_number_in_both_formats_and_no_token() {
    let read = |kind, bytes: [u8; 4]| {
        let t = TensorDataWire {
            codec: TensorCodecWire::Int(kind),
            shape: vec![1],
            bytes: bytes.to_vec(),
        };
        tensor::words(&t).map(|w| w.collect::<Vec<i128>>())
    };
    let bytes = FEED_FILLER.to_le_bytes();
    assert_eq!(bytes, [0xff, 0xff, 0xff, 0x7f]);
    assert_eq!(
        read(IntKind::U32, bytes),
        Some(vec![i128::from(FEED_FILLER)])
    );
    assert_eq!(read(IntKind::I32, bytes), read(IntKind::U32, bytes));
    assert!(u64::from(FEED_FILLER) >= MAX_VOCAB);
    assert_ne!(read(IntKind::I32, [0xff; 4]), read(IntKind::U32, [0xff; 4]));
}

/// Without the edge a plan has none of it: no joining node, no feed edge in the rule, no parameter
/// and no kept buffer.
#[test]
fn a_model_without_the_edge_has_none_of_it() -> Result<(), String> {
    for on in [mi210(1), mi210(2)] {
        let m = cut(false)?;
        assert!(m.join().is_none() && m.taken.graph.fed().is_empty());
        assert_eq!(m.words()[13..16], [0, 0, 0]);
        let (_, d, plans) = verified(&m, &on)?;
        assert!(d.plans.iter().all(|p| p.frame.params.len() == PARAMS.len()));
        assert!(feed_ports(&d).is_empty());
        let named = |h: &Home| *h == Home::Shared(LAST_PICKS.into());
        assert!(!plans
            .plans
            .iter()
            .any(|p| p.homes.iter().any(|(_, h, _)| named(h))));
        let kept = |a: &AssertData| matches!(a, AssertData::Stores { target, .. } if target.group.linear.constant == -4);
        assert!(!d
            .plans
            .iter()
            .any(|p| p.entry.iter().chain(&p.exit).any(kept)));
    }
    Ok(())
}

/// No launch of a serving plan reads a parameter or a table's word in an argument, so each can be
/// packed when the session opens, and a whole step is captured as graphs. `prev` above all goes to
/// no kernel.
#[test]
fn no_launch_takes_a_number_of_the_record() -> Result<(), String> {
    let on = mi210(1);
    let (_, d, plans) = verified(&cut(true)?, &on)?;
    let (mut launches, mut joins, mut classes) = (0, 0, 0);
    for (q, (p, out)) in d.plans.iter().zip(&plans.plans).enumerate() {
        let PlanRole::Serving(c) = out.role else {
            continue;
        };
        classes += 1;
        for (u, unit) in p.units.iter().enumerate() {
            joins += usize::from(feed_port(&d, q, u).is_some());
            for l in d.contracts[unit.contract.0 as usize]
                .events
                .iter()
                .flat_map(|e| &e.launches)
            {
                if matches!(d.devices[l.device as usize].kind, DeviceKindData::Host) {
                    continue;
                }
                launches += 1;
                for (i, a) in l.args.iter().enumerate() {
                    let x = match a {
                        ArgData::Ptr { offset: x, .. } | ArgData::Scalar { value: x, .. } => x,
                        _ => continue,
                    };
                    let fixed = x.linear.terms.is_empty()
                        && x.linear.stride_terms.is_empty()
                        && x.words.is_empty();
                    assert!(
                        fixed,
                        "class {}x{}, unit {u}, argument {i}",
                        c.requests, c.tokens
                    );
                }
            }
        }
    }
    assert_eq!((classes, joins), (on.classes.len(), on.classes.len()));
    assert!(launches > classes);
    Ok(())
}
