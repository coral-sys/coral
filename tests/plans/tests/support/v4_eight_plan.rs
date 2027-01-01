//! DeepSeek-V4's step of 32 rows over eight chips that are one device, with one layer of each kind:
//! its plans by a list of contracts, and what the plan verifier says of them.
use crate::v4_eight_stand_ins::{behind_the_choices, V4MeshLibrary};
use coral_cpu_kernels::build::stored::{with, ChipRows, Stored};
use coral_deepseek4_h100::MODEL as OF_THE_H100;
use coral_deepseek4_tpu::whole_for_a_choice;
use coral_kernel_tpu::pools::v4::{CompressorRows, RAW_4, RAW_INDEX};
use coral_model_deepseek4::cards::lines_of_chips;
use coral_model_deepseek4::graph::DeepSeek4;
use coral_plan_ir::refusal::Refusal;
use coral_plan_schema::data::{AssertWire, TargetWire};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire, PartNeedWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::select::SelectError;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_plan;
use coral_planner_lm::plan::halves::{plans_on_gpus, uncovered, Parallelism};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::config;
use coral_test_plans::read::checked;
use coral_test_plans::v4_slice::{as_stored, cut, one_card, SliceForm};

/// The chips of the device.
pub const CHIPS: u64 = 8;
/// The tokens of the longest text, its prompt and its answer together.
pub const LONGEST: u64 = 40_960;
/// The model as eight chips read it, for texts of which an index chooses the entries.
pub const MODEL: DeepSeek4 = DeepSeek4 {
    longest: Some(LONGEST),
    max_request_tokens: Some(LONGEST),
    chips: Some(CHIPS as usize),
    ..OF_THE_H100
};
/// The step: 32 requests, a row each.
pub const STEP: BatchBucketWire = BatchBucketWire {
    requests: 32,
    tokens: 32,
};

/// The same with prompts: 1,024 rows, of which each request has some.
#[allow(dead_code, reason = "not every test asks for it")]
pub const LONG: BatchBucketWire = BatchBucketWire {
    requests: 32,
    tokens: 1_024,
};

/// The model with one layer of each kind.
pub fn model() -> TokenModel {
    read(&cut(SliceForm::AsStored).expect("the published file"))
}

/// The model of a published configuration. A row's word is the host's, or that which the step
/// before left on the chips.
pub fn read(text: &str) -> TokenModel {
    let read = MODEL.read(config(text).expect("JSON"));
    let fed = read.unwrap_or_else(|e| panic!("{e:?}")).fed();
    fed.unwrap_or_else(|e| panic!("{e}"))
}

/// Eight chips that are one device, with the pages of the three stores.
pub fn placement() -> Placement {
    Placement {
        devices: vec![1; CHIPS as usize],
        pages: vec![7_200, 104, 104],
        ..one_card()
    }
}

/// The plans on `at` by the contracts of `entries`.
pub fn plans_of(m: &TokenModel, at: &Placement, entries: &KernelCatalogWire) -> Plans {
    let whole = whole_for_a_choice(&m.graph);
    let lines = lines_of_chips();
    let on = Parallelism::of(&[CHIPS as usize], &lines)
        .on_whole_arrays()
        .on_one_device(&whole, &[]);
    // As the chips' own contracts will: the host has the counts of closed blocks.
    // Codes and turned numbers lie in two arrays, and the raw rows of the two compressors of blocks
    // of 4 in one: a chip's share of the attention's values and gates, then that of the index's.
    let raw = |r: CompressorRows| [r.WIDTH, 4 * r.AT, 4 * r.ROW].map(|n| n as u64).into();
    let rows = ChipRows {
        coded: 512,
        raw: [RAW_4, RAW_INDEX].map(raw).to_vec(),
    };
    let stored = Stored {
        host_counts: true,
        chips: Some(rows),
        longest: LONGEST,
        ..as_stored(m).expect("formats")
    };
    with(Some(stored), || {
        // Every need without a contract at once, and not the first alone.
        let lacking = uncovered(m, &on, entries, at).unwrap_or_else(|e| panic!("no walk: {e:?}"));
        for (_, why) in &lacking {
            match why {
                // What chip 0 lacks the others lack too.
                SelectError::Uncovered(u) if other_chip(u.part) => {}
                SelectError::Uncovered(u) => println!(
                    "LACKS {} {} {:?}, {:?} {:?}, {:?}",
                    u.node.0, u.op, u.words, u.mode, u.steps, u.part
                ),
                other => println!("LACKS {other:?}"),
            }
        }
        assert!(
            lacking.is_empty(),
            "{} needs without a contract",
            lacking.len()
        );
        let made = plans_on_gpus(m, &on, entries, at);
        let mut made = made.unwrap_or_else(|e| panic!("the plan builder: {e:?}"));
        behind_the_choices(&mut made, &m.graph);
        made
    })
}

/// Whether `part` is that of a chip but the first.
fn other_chip(part: PartNeedWire) -> bool {
    match part {
        PartNeedWire::Copy { rank: chip, .. } | PartNeedWire::Split { index: chip, .. } => chip > 0,
        _ => false,
    }
}

/// What the plan verifier says against `p`, if anything.
pub fn refused(m: &TokenModel, p: &Plans) -> Option<Refusal> {
    let of = model_of(m.reference.data.clone());
    let said = verify_plan::<V4MeshLibrary>(&of, &checked(&p.deployment)).err()?;
    around(m, p, &said);
    Some(said)
}

/// Prints the units around the one that a refusal names: what each makes, stores and reads.
pub fn around(m: &TokenModel, p: &Plans, said: &Refusal) {
    let Refusal::Failed {
        site, values, rule, ..
    } = said
    else {
        return;
    };
    let Some(plan) = site.plan else { return };
    // Where the rule on stored values names no unit, its number is that of an exit fact, and the
    // writer stands first among its numbers.
    let of = &p.deployment.plans[plan as usize];
    if let (None, Some(at)) = (site.unit, site.port.map(|n| n as usize)) {
        println!(
            "AROUND exit fact {at} of {}: {:?}",
            of.exit.len(),
            of.exit.get(at)
        );
        println!("AROUND its source {:?}", of.exit_srcs.get(at));
        if let Some(AssertWire::Stores { view, target }) = of.exit.get(at) {
            let node = m.graph.nodes.get(target.node.base.0 as usize);
            let op = node.map(|n| &m.graph.ops[n.op]);
            let in_it = |b: BufferIxWire| {
                let homes = p.plans[plan as usize].homes.iter();
                let homes: Vec<_> = homes.filter(|h| h.2 == b).map(|h| (h.0, &h.1)).collect();
                format!("{b:?} {homes:?}")
            };
            let cells: Vec<_> = view.cells.iter().map(|c| in_it(c.buffer)).collect();
            println!("AROUND it says {op:?}, {:?}, in {cells:?}", target.node);
        }
        return;
    }
    let Some(unit) = site.unit.map(|u| u.0) else {
        return;
    };
    let units = &p.deployment.plans[plan as usize].units;
    // The port that is refused, and which units write its buffer or make its value.
    if let Some(port) = site.port.map(|n| n as usize) {
        let u = &units[unit as usize];
        let k = &p.deployment.contracts[u.contract.0 as usize];
        let (view, of) = (&k.inputs[port], &u.binding.inputs[port]);
        println!("AROUND the port {view:?}, of {of:?}");
        for (i, w) in units.iter().enumerate() {
            let made = w
                .binding
                .outputs
                .iter()
                .zip(&p.deployment.contracts[w.contract.0 as usize].outputs);
            for (t, o) in made.filter(|(t, _)| t.node == of.node) {
                println!("AROUND unit {i} stores it: {t:?} at {:?}", o.view);
            }
        }
    }
    // Of a unit whose names or views are at fault, the output that the values name: how the
    // contract finds its place, and by what the plan names it.
    if let (true, Some(o)) = (site.port.is_none(), values.first()) {
        let u = &units[unit as usize];
        let k = &p.deployment.contracts[u.contract.0 as usize];
        let at = usize::try_from(*o).unwrap_or(usize::MAX);
        if let Some((o, t)) = k.outputs.get(at).zip(u.binding.outputs.get(at)) {
            println!("AROUND {rule:?}, output {at}: live {:?}", o.live);
            println!("AROUND its pin {:?}", o.pin);
            println!("AROUND its bounds {:?}", o.view.bounds);
            println!("AROUND its guards {:?}", o.view.guards);
            println!("AROUND its name {t:?}");
            for fact in &k.events[0].int_pre {
                println!("AROUND a fact {fact:?}");
            }
        }
    }
    let at = unit as usize;
    for (i, u) in units
        .iter()
        .enumerate()
        .skip(at.saturating_sub(12))
        .take(24)
    {
        let k = &p.deployment.contracts[u.contract.0 as usize];
        let name = |t: &TargetWire| {
            let base = t.node.base.0 as usize;
            let op = m
                .graph
                .nodes
                .get(base)
                .map(|n| m.graph.ops[n.op].id.as_str());
            format!(
                "{} {base}.{} at {:?}",
                op.unwrap_or("?"),
                t.node.sub,
                t.index.linear
            )
        };
        let made: Vec<_> = u
            .binding
            .body_nodes
            .iter()
            .map(|n| (n.base.0, n.sub))
            .collect();
        println!(
            "AROUND {i}: makes {made:?}, stores {:?}, reads {:?}, ranks {:?}",
            u.binding.outputs.iter().map(name).collect::<Vec<_>>(),
            u.binding.inputs.iter().map(name).collect::<Vec<_>>(),
            k.events
                .iter()
                .flat_map(|e| &e.launches)
                .map(|l| l.rank)
                .collect::<Vec<_>>()
        );
    }
}

/// Prints how much each serving plan holds, and gives the most units that one has.
pub fn told(name: &str, p: &Plans) -> usize {
    let serving = p.deployment.plans.iter().zip(&p.plans);
    let mut most = 0;
    for (plan, _) in serving.filter(|(_, o)| matches!(o.role, PlanRole::Serving(_))) {
        let of =
            |u: &coral_plan_schema::data::UnitWire| &p.deployment.contracts[u.contract.0 as usize];
        let sum = |f: fn(&coral_plan_schema::data::ContractWire) -> usize| -> usize {
            plan.units.iter().map(|u| f(of(u))).sum()
        };
        println!(
            "PLAN {name}: {} units, {} operators, {} ports, {} of them copies, {} outputs, {} facts asked",
            plan.units.len(),
            sum(|k| k.body.len()),
            sum(|k| k.inputs.len()),
            sum(|k| k.inputs.iter().filter(|i| i.mirror.is_some()).count()),
            sum(|k| k.outputs.len()),
            sum(|k| k.events.iter().map(|e| e.int_pre.len()).sum()),
        );
        most = most.max(plan.units.len());
    }
    most
}
