//! **Faults in DeepSeek-V2-Lite's plans where one launch of our own chooses and orders the experts,
//! and one makes the latent ready**: the plan check refuses each by its rule. No GPU is opened and
//! nothing is launched, so nothing here says that the kernels calculate right.
//!
//! Each argument of each launch, changed one at a time, is asked in `std/kernels/h100/tests`, and
//! the contracts' own facts by their `faults.txt`.
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::refusal::Rule;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire};
use coral_test_plans::deepseek::{reference_at, LITE};
use coral_test_plans::deepseek_h100::{plans_in_halves, PAGES};
use coral_test_plans::libraries::H100LmLibrary;
use coral_test_plans::planted::{
    does_not_wait, each_is_refused, each_unit_runs, launched, leave_out, startup_asks_for,
    units_with,
};
use coral_test_plans::read::ReadPlans;

/// Our kernels.
const ORDER: &str = "chosen_order_e64_k6_s2";
/// The latent's two launches: up to 512 rows the one that reads the row of the joined product,
/// above it the one that reads two products.
const APART: &str = "ds_latent_in_apart";
const LATENT: &str = "ds_latent_in";
/// All layers, and those with experts.
const LAYERS: usize = 27;
const ROUTED: usize = LAYERS - 1;

const UNORDERED: &str =
    "two events of one kernel touch one tile, one of them writing it, and neither lists the other";

/// The plans of three steps with the order and the latent out of one product: the smallest, one in
/// the middle, and the largest of the order; and of one with the latent out of two.
fn plans() -> Result<(ModelData, ReadPlans), String> {
    let model = model_of(reference_at(coral_test_plans::config(LITE)?)?.data);
    let mut catalog = (H100_DEEPSEEK.catalog)();
    let sizes = [(2, 2), (32, 32), (32, 96), (32, 1_024)]
        .map(|(requests, tokens)| BatchBucketWire { requests, tokens });
    catalog.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: sizes.to_vec(),
    }];
    Ok((model, plans_in_halves(&catalog, PAGES)?))
}

/// The first two units of plan `q` that launch `entry`, of the `count` that it has, and the
/// contract of the first.
fn two(
    d: &DeploymentData,
    q: usize,
    entry: &str,
    count: usize,
) -> Result<(usize, usize, usize), String> {
    let units = units_with(d, q, entry);
    assert_eq!(units.len(), count, "plan {q}: {entry}, once a layer");
    let [(first, c), (second, _), ..] = units[..] else {
        return Err("fewer than two layers".into());
    };
    Ok((first, second, c))
}

/// Has the first two layers' units change their inputs, weights among them.
fn change_inputs(d: &mut DeploymentData, first: usize, second: usize) {
    let units = &mut d.plans[0].units;
    let of = units[first].binding.inputs.clone();
    units[first].binding.inputs = std::mem::replace(&mut units[second].binding.inputs, of);
}

/// **A launch left out, one that does not wait, ranges of the choices and of the lists that nobody
/// says, a choice that the unit does not store, a contract made for fewer rows, and one layer's
/// experts on another layer's place.**
#[test]
fn each_fault_in_the_order_is_refused_by_its_rule() -> Result<(), String> {
    let (model, plans) = plans()?;
    let d = &plans.deployment;
    let mut wrong = vec![];
    for q in 0..3 {
        let (first, second, c) = two(d, q, ORDER, ROUTED)?;
        let order = launched(d, c, ORDER).ok_or("the order is not launched")?;
        assert_eq!((order, d.contracts[c].events.len()), (0, 4));
        // Every other step has a contract of other sizes. What shows it first is another check at
        // each size.
        const LEAVES: &str = "an access may leave the buffer it names";
        const RANGES: &str = "the fact's post source int_post is not this fact";
        let (other, another) = [
            (1, (Rule::Contract, LEAVES)),
            (0, (Rule::ReachingDefs, RANGES)),
            (0, (Rule::Contract, LEAVES)),
        ][q];
        let other = two(d, other, ORDER, ROUTED)?.2;
        let told = each_is_refused::<H100LmLibrary>(
            &model,
            &plans,
            q,
            &[
                (
                    "order is left out",
                    &|d| leave_out(d, c, order),
                    Rule::Devices,
                    "",
                ),
                (
                    "the first product does not wait for order",
                    &|d| does_not_wait(d, c, order + 1, order),
                    Rule::Conflicts,
                    UNORDERED,
                ),
                (
                    "nobody says the ranges of the lists",
                    &|d| d.contracts[c].events[order].int_post.clear(),
                    Rule::ReachingDefs,
                    "the fact's post source int_post is not this fact",
                ),
                (
                    "the unit does not store the choice that it makes",
                    &|d| no_output(d, c, 0),
                    Rule::Bindings,
                    "a body node makes a choice that no output of the contract stores",
                ),
                (
                    "the experts of another step",
                    &|d| each_unit_runs(d, c, other),
                    another.0,
                    another.1,
                ),
                (
                    "two layers change their inputs, weights among them",
                    &|d| change_inputs(d, first, second),
                    Rule::Bindings,
                    "a body node is not a computed node",
                ),
            ],
        );
        wrong.extend(told.err());
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

/// **The latent's launch: two layers that change their weights or their place in the store, a slot
/// whose range nobody gives, a store that begins a number too late, and a key said to be written
/// where the launch does not say so.**
#[test]
fn each_fault_in_the_latents_launch_is_refused_by_its_rule() -> Result<(), String> {
    let (model, plans) = plans()?;
    let d = &plans.deployment;
    let mut wrong = vec![];
    for q in 0..4 {
        let entry = if q < 3 { APART } else { LATENT };
        let (first, second, c) = two(d, q, entry, LAYERS)?;
        assert_eq!(d.contracts[c].events.len(), 1);
        println!(
            "plan {q}: {} outputs, {} written views",
            d.contracts[c].outputs.len(),
            d.contracts[c].events[0].writes.len()
        );
        let told = each_is_refused::<H100LmLibrary>(
            &model,
            &plans,
            q,
            &[
                (
                    "two layers change their inputs, weights among them",
                    &|d| change_inputs(d, first, second),
                    Rule::Bindings,
                    "a body node is not a computed node",
                ),
                (
                    "two layers change their place in the store",
                    &|d| {
                        let units = &mut d.plans[0].units;
                        let of = units[first].binding.outputs.clone();
                        units[first].binding.outputs =
                            std::mem::replace(&mut units[second].binding.outputs, of);
                    },
                    Rule::Bindings,
                    "names or views do not have the contract's form",
                ),
                (
                    "nobody gives the range of the slots",
                    &|d| d.plans[0].units[first].int_srcs[0].srcs.clear(),
                    Rule::ReachingDefs,
                    "",
                ),
                (
                    "output 0 begins a number too late",
                    &|d| later(d, c, 0),
                    Rule::Bindings,
                    "",
                ),
                (
                    "output 1 begins a number too late",
                    &|d| later(d, c, 1),
                    Rule::Bindings,
                    "",
                ),
                (
                    "output 2 begins a number too late",
                    &|d| later(d, c, 2),
                    Rule::Bindings,
                    "",
                ),
                (
                    "the launch says of nothing that it writes it",
                    &|d| d.contracts[c].events[0].writes.clear(),
                    Rule::Devices,
                    "an output stores to a buffer no event writes",
                ),
            ],
        );
        wrong.extend(told.err());
    }
    if wrong.is_empty() {
        Ok(())
    } else {
        Err(wrong.join("\n"))
    }
}

/// **A start without the file of one of our kernels is refused.**
#[test]
fn startup_asks_for_each_of_our_files() -> Result<(), String> {
    startup_asks_for(&plans()?.1.deployment, &[ORDER, APART, LATENT])
}

/// Has output `k` of contract `c` begin one number of 16 bits behind its place.
fn later(d: &mut DeploymentData, c: usize, k: usize) {
    for cell in &mut d.contracts[c].outputs[k].view.cells {
        cell.offset.linear.constant += 2;
    }
}

/// Takes output `k` from contract `c` and from each unit that runs it.
fn no_output(d: &mut DeploymentData, c: usize, k: usize) {
    d.contracts[c].outputs.remove(k);
    let units = d.plans.iter_mut().flat_map(|p| &mut p.units);
    for unit in units.filter(|u| u.contract.0 as usize == c) {
        unit.binding.outputs.remove(k);
    }
}
