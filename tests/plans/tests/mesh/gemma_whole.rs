//! **Gemma's step as one program** (a trial: nothing of it is proved, and it does not land): the
//! plans of the published model on the mesh's own contracts, merged whole. Asked: where the merge
//! stops, and that the port and the count of each attention that goes on are those that
//! [`crate::window_cells`] has laid out member by member, word for word.
use crate::gemma_on_mesh::{model, plans};
use crate::plans::ClonePlans;
use crate::window_cells::cut;
use coral_gemma3_tpu::STEP_SIZES;
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::merge::{merge, Merged, Merging};
use coral_planner_lm::plan::{PlanRole, Plans};
use std::collections::{BTreeMap, BTreeSet};

pub(crate) fn merged(plans: Plans) -> Merged {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    merge(plans, &|_| Merging::WholeStep, &one).unwrap_or_else(|e| panic!("{e:?}"))
}

/// `p` with the numbers that its buffers have in the merged plan.
fn renamed(p: &PortWire, to: &[Option<BufferIxWire>]) -> PortWire {
    let mut p = p.clone();
    let word = |w: &mut WordWire| w.buffer = to[w.buffer.0 as usize].expect("a buffer that stays");
    let term = |a: &mut AffineWire| a.words.iter_mut().for_each(|(_, w)| word(w));
    term(&mut p.members);
    p.zero.iter_mut().for_each(term);
    p.pin.iter_mut().flat_map(|x| &mut x.guards).for_each(term);
    p.view.guards.iter_mut().for_each(term);
    let cells = p.view.cells.iter_mut().chain(&mut p.view.write_units);
    for c in cells {
        c.buffer = to[c.buffer.0 as usize].expect("a pool that stays");
        term(&mut c.offset);
    }
    p
}

/// Whether `c` is one launch of a program on the devices.
fn on_chips(d: &DeploymentWire, c: &ContractWire) -> bool {
    let mut launches = c.events.iter().flat_map(|e| &e.launches);
    launches.any(|l| {
        let kind = &d.devices[l.device as usize].kind;
        l.peer.is_none() && matches!(kind, DeviceKindWire::Device { .. })
    })
}

fn as_laid(laid: &[(PortWire, AffineWire)], port: &PortWire, count: &AffineWire) -> bool {
    laid.iter().any(|(p, n)| p == port && n == count)
}

const NO_LOW: &str = "an operand without `low`";
const LOW_BEFORE: &str = "an operand with the `low` of the row before";

/// `count`, that of an operand through a window, told wrong in two ways.
fn lies(count: &AffineWire) -> [(&'static str, AffineWire); 2] {
    let (mut without, mut before) = (count.clone(), count.clone());
    without.words.pop().expect("the word `low`");
    before
        .words
        .last_mut()
        .expect("the word `low`")
        .1
        .index
        .constant -= 1;
    [(NO_LOW, without), (LOW_BEFORE, before)]
}

#[test]
fn a_step_of_gemma_is_one_program() {
    let plans = plans(&model());
    let old = plans.clone_plans();
    let m = merged(plans);
    let mut wrong = vec![];
    let mut caught: BTreeMap<&str, u64> = BTreeMap::new();
    for (q, told) in m.plans.plans.iter().enumerate() {
        let PlanRole::Serving(size) = &told.role else {
            continue;
        };
        let (was, now) = (&old.deployment.plans[q], &m.plans.deployment.plans[q]);
        let how = &m.how[q];
        println!(
            "GEMMA {} rows: {} units, now {}",
            size.tokens,
            was.units.len(),
            now.units.len()
        );
        for (u, why) in &how.cuts {
            let c = &old.deployment.contracts[was.units[*u].contract.0 as usize];
            let ids: BTreeSet<_> = c.body.iter().map(|b| b.op).collect();
            println!("GEMMA   stops at unit {u}: {why:?}, operators {ids:?}");
        }
        // Each port that was cut, by its value and its pool.
        let mut cuts: BTreeMap<(String, u64), Vec<(PortWire, AffineWire)>> = BTreeMap::new();
        for unit in &was.units {
            let c = &old.deployment.contracts[unit.contract.0 as usize];
            for (p, t) in c.inputs.iter().zip(&unit.binding.inputs) {
                if p.pin.is_some() {
                    let p = renamed(p, &how.buffers);
                    let at = (format!("{:?}", t.node), p.view.cells[0].buffer.0);
                    let laid = cut(&p, size.tokens as i64).unwrap_or_else(|e| panic!("{e}"));
                    cuts.entry(at).or_default().push(laid);
                }
            }
        }
        // The rest are the host's: tables brought, words read.
        let programs = now.units.iter().filter(|u| {
            let c = &m.plans.deployment.contracts[u.contract.0 as usize];
            on_chips(&m.plans.deployment, c)
        });
        let programs = programs.count();
        println!("GEMMA   programs on the chips: {programs}");
        // Where not every row gives a word, the words come from the picked rows, which are items
        // of their own.
        assert_eq!(programs, if size.tokens == size.requests { 1 } else { 2 });
        let (mut whole, mut window) = (0, 0);
        for unit in &now.units {
            let c = &m.plans.deployment.contracts[unit.contract.0 as usize];
            for a in c.body.iter().flat_map(|b| &b.args) {
                let OperandWire::Extended { init, count, .. } = a else {
                    continue;
                };
                let i = *init as usize;
                let (port, t) = (&c.inputs[i], &unit.binding.inputs[i]);
                let at = (format!("{:?}", t.node), port.view.cells[0].buffer.0);
                let laid = &cuts[&at];
                if !as_laid(laid, port, count) {
                    wrong.push(at.clone());
                }
                if port.members.words.len() == 4 {
                    window += 1;
                    // The two lies about a window, each in this very operand.
                    for (lie, told) in lies(count) {
                        assert!(!as_laid(laid, port, &told), "{at:?}: {lie}");
                        *caught.entry(lie).or_insert(0) += 1;
                    }
                } else {
                    whole += 1;
                }
            }
        }
        println!("GEMMA   go on: {whole} of the whole text, {window} through a window");
        // Eight ranks, keys and values: 10 layers see the whole text and 52 the window.
        assert_eq!((whole, window), (160, 832));
        println!("GEMMA   not as laid out: {}", wrong.len());
    }
    assert!(wrong.is_empty(), "{wrong:?}");
    println!("GEMMA lies seen: {caught:?}");
    let all = 832 * STEP_SIZES.len() as u64;
    assert_eq!(caught, [(NO_LOW, all), (LOW_BEFORE, all)].into());
}
