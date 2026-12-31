//! **The encoder's plan on two devices**, launch by launch on the CPU's kernels with a memory for
//! each device, from the plan's data alone ([`Machine`]): both cards leave the rows that the
//! published code computes, in the unit that the record names, when each computes the whole picture
//! and when each computes half of the patches. The plan check is not asked here: the CPU's text
//! kernels do not name the copies of two cards. `gemma3_picture_plan` asks it of the plans at the
//! published sizes. No session, no engine, and nothing of the kernels that the cards have.
use crate::support::{floats, Machine};
use coral_plan_ir::data::{AffineData, ArgData, AssertData, DeploymentData, LaunchData, VarData};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::authors::siglip::made_up_picture;
use coral_test_plans::picture_cpu::{plans_on_each, stored, with_nodes, PICTURE};
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::copy::HOST_SLICE_DIGEST;

/// What a control does to what each card sends.
type Sent = fn(&mut Vec<Vec<u8>>);

/// How far a number may be from the published one, as a share of the largest: both compute in 32
/// bits.
const NEAR: f64 = 1e-4;
/// The unit that the records name: not the first, which a launch without a number would write too.
const UNIT: i64 = 3;

/// The patches of a picture.
const PATCHES: i32 = 64;

/// What an allocation of a plan holds, the same words in every plan.
fn memory_of(plans: &ReadPlans, plan: usize, alloc: usize) -> String {
    let buffers = &plans.deployment.plans[plan].frame.buffers;
    let held = plans.plans[plan]
        .homes
        .iter()
        .find(|(_, _, b)| buffers[b.0 as usize].alloc == alloc as u64);
    held.map_or(format!("nothing {plan} {alloc}"), |(_, home, _)| {
        format!("{home:?}")
    })
}

/// The value of `a` where the coordinates of a fact are `dims` and the record's numbers `params`.
fn evaluate(a: &AffineData, dims: &[i64], params: &[i64]) -> i64 {
    assert!(
        a.words.is_empty() && a.linear.stride_terms.is_empty(),
        "a place that a table names"
    );
    let of = |v: &VarData| match v {
        VarData::Dim(d) => dims[*d as usize],
        VarData::Param(p) => params[p.0 as usize],
        _ => panic!("a place by a share of an item"),
    };
    a.linear.constant + a.linear.terms.iter().map(|(k, v)| k * of(v)).sum::<i64>()
}

/// The devices with the weights loaded, and the encoder's plan.
struct Cards<'a> {
    plans: &'a ReadPlans,
    machine: Machine<'a>,
    encoder: usize,
    /// The cards of the plan.
    devices: Vec<u64>,
}

impl<'a> Cards<'a> {
    fn new(plans: &'a ReadPlans) -> Cards<'a> {
        let of = |is: fn(&PlanRole) -> bool| {
            plans
                .plans
                .iter()
                .position(|p| is(&p.role))
                .expect("a plan of this role")
        };
        let (load, encoder) = (
            of(|r| matches!(r, PlanRole::Load)),
            of(|r| matches!(r, PlanRole::Value(_))),
        );
        // The encoder's plan has all numbers that another has, and after them the unit's.
        let mut params: Vec<i64> = plans.deployment.plans[encoder]
            .frame
            .params
            .iter()
            .map(|(_, most)| *most)
            .collect();
        *params.last_mut().expect("a number for the unit") = UNIT;
        let mut machine = Machine::new(&plans.deployment, params, |p, a| memory_of(plans, p, a));
        let m = with_nodes().expect("a model").text;
        let numbers = stored(&m).expect("weights");
        for w in &m.reference.data.weights {
            let bytes: Vec<u8> = w
                .tensors
                .iter()
                .flat_map(|t| floats(&numbers[&t.name]))
                .collect();
            let images = plans.plans[load]
                .homes
                .iter()
                .filter(|(_, h, _)| *h == Home::WholeWeight(w.node.0, 0));
            for (_, _, b) in images {
                machine.write(load, *b, &bytes);
            }
        }
        machine.run(load);
        let mut devices: Vec<u64> = plans.deployment.plans[encoder]
            .frame
            .allocs
            .iter()
            .map(|a| a.device)
            .collect();
        devices.sort_unstable();
        devices.dedup();
        // The host is the first.
        devices.retain(|d| *d > 0);
        Cards {
            plans,
            machine,
            encoder,
            devices,
        }
    }

    /// Computes the rows of picture `seed` and gives what each card has of them in the unit.
    fn rows(&mut self, seed: u64) -> Vec<Vec<f32>> {
        let picture = made_up_picture(seed, PICTURE.iter().product());
        let (plan, said) = (
            &self.plans.deployment.plans[self.encoder],
            &self.plans.plans[self.encoder],
        );
        assert!(!said.staged.is_empty(), "the host writes no picture");
        for (_, home, b, offset) in &said.staged {
            let bytes = match home {
                Home::Value(..) => picture.clone(),
                // The one picture's first patch, and how many it has.
                Home::Shared(table) if table == "first" => 0i32.to_le_bytes().to_vec(),
                Home::Shared(table) if table == "many" => PATCHES.to_le_bytes().to_vec(),
                other => panic!("nobody says what the host writes into {other:?}"),
            };
            self.machine.write_at(self.encoder, *b, *offset, &bytes);
        }
        self.machine.run(self.encoder);
        let (unit, params) = (
            plan.frame.params.len() as u64 - 1,
            self.machine.params.clone(),
        );
        let (mut cards, mut on) = (vec![], vec![]);
        for fact in &plan.exit {
            let AssertData::Stores { view, .. } = fact else {
                continue;
            };
            let [cell] = &view.cells[..] else { continue };
            // The facts about the unit that the record names: the rows that it leaves.
            if !cell
                .offset
                .linear
                .terms
                .iter()
                .any(|(_, v)| matches!(v, VarData::Param(p) if p.0 == unit))
            {
                continue;
            }
            let bounds: Vec<i64> = view.bounds.iter().map(|b| b.constant).collect();
            let alloc = plan.frame.buffers[cell.buffer.0 as usize].alloc;
            on.push(plan.frame.allocs[alloc as usize].device);
            assert!(
                cell.width == 4
                    && view.guards.is_empty()
                    && view.bounds.iter().all(|b| b.terms.is_empty())
            );
            let row = (0..bounds.iter().product()).map(|i: i64| {
                let mut left = i;
                let mut dims = vec![0; bounds.len()];
                for (d, n) in dims.iter_mut().zip(&bounds).rev() {
                    (*d, left) = (left % n, left / n);
                }
                let first = evaluate(&cell.offset, &dims, &params);
                assert!(first % 4 == 0);
                self.machine
                    .floats_at(self.encoder, cell.buffer, first as usize / 4, 1)[0]
            });
            cards.push(row.collect());
        }
        on.sort_unstable();
        assert_eq!(on, self.devices, "the cards that keep the rows");
        cards
    }
}

/// How far each card's rows of the published code's two pictures are from the published ones, as a
/// share of the largest number.
fn off(plans: &ReadPlans, sent: Sent) -> Vec<Vec<f64>> {
    let file: serde_json::Value = serde_json::from_str(include_str!(
        "../../../hardware/bench/reference/tiny_gemma3_picture.json"
    ))
    .expect("JSON");
    let mut cards = Cards::new(plans);
    cards.machine.sent = sent;
    let of = |case: &serde_json::Value| {
        let rows = case["rows"]
            .as_array()
            .expect("rows")
            .iter()
            .flat_map(|r| r.as_array().expect("a row"));
        let published: Vec<f64> = rows.map(|x| x.as_f64().expect("a number")).collect();
        let largest = published.iter().fold(0.0, |m: f64, x| m.max(x.abs()));
        let each = cards
            .rows(case["seed"].as_u64().expect("a seed"))
            .into_iter()
            .map(|rows| {
                assert_eq!(rows.len(), published.len());
                assert!(
                    rows.iter().all(|x| x.is_finite()),
                    "a number that is not finite"
                );
                rows.iter()
                    .zip(&published)
                    .map(|(a, b)| (f64::from(*a) - b).abs())
                    .fold(0.0, f64::max)
                    / largest
            });
        each.collect()
    };
    file["cases"]
        .as_array()
        .expect("cases")
        .iter()
        .map(of)
        .collect()
}

/// One card, two of which each computes the whole picture, and two that share the patches.
const WAYS: [(&[u64], bool); 3] = [(&[1], false), (&[1, 2], false), (&[1, 2], true)];

fn plans((devices, halves): (&[u64], bool)) -> ReadPlans {
    ReadPlans::from(plans_on_each(&with_nodes().expect("a model"), devices, halves).expect("plans"))
}

/// **Every card has the published rows** of both pictures.
fn published(way: (&[u64], bool)) {
    let off = off(&plans(way), |_| ());
    println!("{way:?}: {off:?} of the largest number away from the published code");
    assert!(
        off.len() == 2 && off.iter().all(|cards| cards.len() == way.0.len()),
        "{off:?}"
    );
    assert!(off.iter().flatten().all(|x| *x < NEAR), "{off:?}");
}

#[test]
fn one_card_leaves_the_published_rows() {
    published(WAYS[0]);
}

#[test]
fn each_of_two_whole_encoders_leaves_the_published_rows() {
    published(WAYS[1]);
}

#[test]
fn two_halves_leave_the_published_rows_on_both_cards() {
    published(WAYS[2]);
}

/// The plans of two halves with the one launch changed that `change` finds.
fn with_one(change: fn(&mut LaunchData) -> bool) -> ReadPlans {
    let mut plans = plans(WAYS[2]);
    let DeploymentData { contracts, .. } = &mut plans.deployment;
    let all = contracts
        .iter_mut()
        .flat_map(|c| &mut c.events)
        .flat_map(|e| &mut e.launches);
    assert_eq!(
        all.map(change).filter(|found| *found).count(),
        1,
        "one launch is of the second card's half"
    );
    plans
}

/// Half of a norm's rows, in bytes: what a card sends of them.
const HALF: usize = 4 * 32 * 15;

/// **A fault between the cards is seen on both**: the halves of a norm stand in each other's place,
/// one card's rows do not come, or the second card reads the first one's patches, or adds the first
/// one's positions.
#[test]
fn a_fault_between_the_cards_is_seen() {
    let exchanged: Sent = |sent| {
        if sent[0].len() == HALF {
            sent.swap(0, 1);
        }
    };
    let left_out: Sent = |sent| {
        if sent[0].len() == HALF {
            sent[1].fill(0);
        }
    };
    let nothing: Sent = |_| ();
    let right = plans(WAYS[2]);
    // The first number of the second card's half: 32 patches of 12 numbers further on, and 32 rows
    // of 15 positions.
    let others_patches = with_one(|l| match l.args.first_mut() {
        Some(ArgData::Ptr { offset, .. })
            if l.device == 2 && offset.linear.constant == 4 * 32 * 12 =>
        {
            offset.linear.constant = 0;
            true
        }
        _ => false,
    });
    let others_places = with_one(|l| match l.args.get_mut(4) {
        Some(ArgData::Scalar { value, .. })
            if l.digest == HOST_SLICE_DIGEST && value.linear.constant == 32 * 15 =>
        {
            value.linear.constant = 0;
            true
        }
        _ => false,
    });
    for (name, plans, sent) in [
        ("exchanged", &right, exchanged),
        ("left out", &right, left_out),
        ("the other's patches", &others_patches, nothing),
        ("the other's places", &others_places, nothing),
    ] {
        let off = off(plans, sent);
        println!("PLANTED {name}: {off:?}");
        assert!(
            off.iter().flatten().all(|x| *x > 100.0 * NEAR),
            "{name}: {off:?}"
        );
    }
}
