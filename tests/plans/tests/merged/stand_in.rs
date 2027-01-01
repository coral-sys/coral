//! **A program for each merged unit on the CPU backend** ([`program`]): it does what the launches
//! of its parts did, one after the other, with what left the plan in memory of its own. One kernel
//! stands for all of them, and the last argument of a launch says which.
use coral_simulated_driver::device::{ArgKind, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_plan_devices::declared::{is_joined, other_ports};
use coral_plan_ir::data::ContractData;
use coral_plan_schema::data::{
    AffineWire, ArgWire, BindingWire, ContractWire, DeploymentWire, LaunchWire, LinearWire,
};
use coral_plan_schema::contract_form::as_one_launch;
use coral_plan_schema::kernel::{BufferRoleWire, BuiltWire};
use coral_plan_schema::place::{place, Placed};
use coral_plan_verifier::from_wire::contract_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::Refusal;
use coral_test_plans::made_up::refusal;
use coral_test_plans::read::checked;
use coral_test_plans::tiny::model;
use coral_test_plans::tiny::paged::{state_ranges, Linked};
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::merge::{merge, HowFar, Merged, Merging, NotMerged};
use coral_planner_lm::plan::Plans;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, OnceLock, PoisonError};

/// The digest of the launch that runs a program.
pub(crate) const PROGRAM: [u8; 32] = [0x54; 32];

/// A launch of a kernel inside a program: its digest, its grid and block, and its arguments, a
/// pointer as the old plan's buffer and the byte there.
#[derive(Clone)]
struct Inner {
    digest: [u8; 32],
    grid: [u32; 3],
    block: [u32; 3],
    args: Vec<Result<KernelArg, (u64, u64)>>,
}

/// What one merged unit does.
#[derive(Clone)]
struct Program {
    launches: Vec<Inner>,
    /// For each pointer of the call: the old number of its buffer, and the byte there.
    given: Vec<(u64, u64)>,
    /// The buffers that left the plan, with their bytes.
    inside: Vec<(u64, u64)>,
}

/// The programs of this process, by number.
static ALL: Mutex<Vec<Program>> = Mutex::new(Vec::new());
static KERNELS: OnceLock<KernelTable> = OnceLock::new();

/// Runs the program that the last argument names. It gets no buffer that the call does not name,
/// and its own memory is full of floats that are no numbers, so what it reads before it was made
/// shows.
pub(crate) fn program(
    _grid: [u32; 3],
    _block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let (number, pointers) = args.split_last().ok_or(OutOfRange)?;
    let its = {
        let all = ALL.lock().unwrap_or_else(PoisonError::into_inner);
        all.get(number.word as usize).ok_or(OutOfRange)?.clone()
    };
    let pointers = pointers.iter().filter(|a| a.kind == ArgKind::Ptr);
    if pointers.clone().count() != its.given.len() {
        return Err(OutOfRange);
    }
    let mut at: BTreeMap<u64, u64> = BTreeMap::new();
    for ((buffer, offset), a) in its.given.iter().zip(pointers) {
        at.insert(*buffer, a.word - offset);
    }
    for (buffer, bytes) in &its.inside {
        let own = mem.alloc(*bytes as usize).ok_or(OutOfRange)?;
        mem.write(own, &vec![0xff; *bytes as usize])?;
        at.insert(*buffer, own);
    }
    let kernels = KERNELS.get_or_init(crate::cpu_open::table);
    for l in &its.launches {
        let slot = |a: &Result<KernelArg, (u64, u64)>| match a {
            Ok(number) => Ok(*number),
            Err((buffer, offset)) => Ok(KernelArg {
                kind: ArgKind::Ptr,
                word: at.get(buffer).ok_or(OutOfRange)? + offset,
                width: 8,
            }),
        };
        let slots = l.args.iter().map(slot).collect::<Result<Vec<_>, _>>()?;
        kernels.get(&l.digest).ok_or(OutOfRange)?(l.grid, l.block, &slots, mem)?;
    }
    Ok(())
}

/// A term of the CPU's plans that reads nothing.
fn number(a: &AffineWire) -> u64 {
    assert!(a.words.is_empty() && a.linear.terms.is_empty(), "{a:?}");
    a.linear.constant.try_into().expect("a count")
}

fn three(all: &[AffineWire]) -> [u32; 3] {
    let all: Vec<u32> = all.iter().map(|a| number(a) as u32).collect();
    all.try_into().expect("three sizes")
}

fn is_konst(a: &AffineWire) -> bool {
    a.words.is_empty() && a.linear.terms.is_empty() && a.linear.stride_terms.is_empty()
}

fn konst(constant: i64) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![],
    }
}

/// The launches `all` as one call of [`program`], which is not given the buffers `inside`.
fn as_one(all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>) -> LaunchWire {
    LaunchWire {
        digest: PROGRAM.to_vec(),
        ..as_one_launch(all, inside).expect("a launch")
    }
}

/// What the plan verifier refuses of the small Llama's plans `d`.
pub(crate) fn refused(d: &DeploymentWire) -> Option<Refusal> {
    let mut d = checked(d);
    state_ranges(&mut d);
    let model = model_of(model().expect("a model").data);
    refusal::<Linked>(&model, &d).expect("made-up kernels")
}

/// `plans` merged, one layer a unit.
pub(crate) fn merged(plans: Plans) -> Merged {
    merged_as(plans, Merging::ONE_LAYER)
}

/// `plans` merged as far as `far` says.
pub(crate) fn merged_as(plans: Plans, far: Merging) -> Merged {
    merged_by(plans, &|_| far)
}

/// `plans` merged, each as far as `far` says of it.
pub(crate) fn merged_by(plans: Plans, far: HowFar<'_>) -> Merged {
    merge(plans, far, &as_one).expect("every contract names buffers of its plan")
}

/// `m`, made of the plans `old`, as this process runs it: a program is put in for each merged unit,
/// and its launch says which.
pub(crate) fn runs(old: &DeploymentWire, mut m: Merged) -> Merged {
    let new = &mut m.plans.deployment;
    for (p, plan) in old.plans.iter().enumerate() {
        let bytes = |b: u64| {
            let of = &plan.frame.buffers[b as usize];
            let tiles = &plan.frame.allocs[of.alloc as usize].tiles;
            let its = &tiles[of.first as usize..(of.first + of.count) as usize];
            // The sizes of a step's own buffers read no parameter.
            its.iter().map(|t| t.constant as u64).sum::<u64>()
        };
        let mut parts: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for (old, now) in m.how[p].now_in.iter().enumerate() {
            parts.entry(*now).or_default().push(old);
        }
        for (u, run) in parts.into_iter().filter(|(_, r)| r.len() > 1) {
            let mut inside = BTreeMap::new();
            let mut launches = vec![];
            let units = run.iter().map(|u| &plan.units[*u]);
            let of = units.map(|u| &old.contracts[u.contract.0 as usize]);
            for l in of.flat_map(|c| &c.events).flat_map(|e| &e.launches) {
                let mut args = vec![];
                for a in &l.args {
                    args.push(match a {
                        ArgWire::Ptr { buffer, offset } => {
                            if m.how[p].buffers[buffer.0 as usize].is_none() {
                                inside.insert(buffer.0, bytes(buffer.0));
                            }
                            Err((buffer.0, number(offset)))
                        }
                        ArgWire::Scalar { value, width } => {
                            assert!(is_konst(value), "a number that changes with the step");
                            let n = value.linear.constant;
                            let kind = [ArgKind::Scalar, ArgKind::Negative][usize::from(n < 0)];
                            Ok(KernelArg {
                                kind,
                                word: n as u64,
                                width: *width as u8,
                            })
                        }
                        ArgWire::Null => panic!("no kernel of the CPU has an empty slot"),
                    });
                }
                launches.push(Inner {
                    digest: l.digest.as_slice().try_into().expect("a digest"),
                    grid: three(&l.grid),
                    block: three(&l.block),
                    args,
                });
            }
            let was = |now: BufferIxWire| {
                let at = m.how[p].buffers.iter().position(|b| *b == Some(now));
                at.expect("a buffer of the old plan") as u64
            };
            let contract = new.plans[p].units[u].contract.0 as usize;
            let call = &mut new.contracts[contract].events[0].launches[0];
            let given = |a: &ArgWire| match a {
                ArgWire::Ptr { buffer, offset } => Some((was(*buffer), number(offset))),
                _ => None,
            };
            let given = call.args.iter().filter_map(given).collect();
            let mut all = ALL.lock().unwrap_or_else(PoisonError::into_inner);
            all.push(Program {
                launches,
                given,
                inside: inside.into_iter().collect(),
            });
            call.args.push(ArgWire::Scalar {
                value: konst(all.len() as i64 - 1),
                width: 8,
            });
        }
    }
    m
}

/// A merged unit's contract with its parts' contracts, by the buffers of the merged plan and behind
/// them those that left it, and how many buffers the plan has.
pub(crate) struct Join {
    /// Its plan and its place in it.
    pub(crate) at: (usize, usize),
    pub(crate) contract: ContractWire,
    pub(crate) parts: Vec<ContractWire>,
    pub(crate) buffers: u64,
}

/// Every merged unit of `m`, which was made of the plans `old`.
pub(crate) fn joins(old: &DeploymentWire, m: &Merged) -> Vec<Join> {
    let new = &m.plans.deployment;
    let mut all = vec![];
    for (p, ((plan, now), how)) in old.plans.iter().zip(&new.plans).zip(&m.how).enumerate() {
        let buffers = now.frame.buffers.len() as u64;
        let mut left = buffers;
        let places: Vec<BufferIxWire> = how
            .buffers
            .iter()
            .map(|b| {
                b.unwrap_or_else(|| {
                    left += 1;
                    BufferIxWire(left - 1)
                })
            })
            .collect();
        for (at, unit) in now.units.iter().enumerate() {
            let of = how.now_in.iter().zip(&plan.units);
            let parts: Vec<ContractWire> = of
                .filter(|(r, _)| **r == at)
                .map(|(_, u)| placed(&old.contracts[u.contract.0 as usize], &places))
                .collect();
            if parts.len() > 1 {
                all.push(Join {
                    at: (p, at),
                    contract: new.contracts[unit.contract.0 as usize].clone(),
                    parts,
                    buffers,
                });
            }
        }
    }
    all
}

/// `k` with buffer `i` at `places[i]`.
fn placed(k: &ContractWire, places: &[BufferIxWire]) -> ContractWire {
    let role = |buffer| BufferRoleWire {
        buffer,
        role: String::new(),
        bytes: None,
        scratch: false,
        rank: None,
        persistent: false,
    };
    let built = BuiltWire {
        contract: k.clone(),
        run_first: None,
        binding: BindingWire {
            body_nodes: vec![],
            item_group: konst(0),
            item_index: konst(0),
            inputs: vec![],
            outputs: vec![],
        },
        buffers: (0..places.len() as u64)
            .map(|b| role(BufferIxWire(b)))
            .collect(),
        origin: None,
    };
    let there: Vec<Placed> = places.iter().map(|b| Placed::whole(*b)).collect();
    place(built, &there).expect("a place for each buffer").0
}

/// What the check of `coral-plan-devices` says to `contract` as the join of the parts of `j`.
pub(crate) fn is_join(j: &Join, contract: &ContractWire) -> Result<(), (usize, &'static str)> {
    let parts: Vec<ContractData> = j.parts.iter().cloned().map(contract_of).collect();
    is_joined(
        &parts.iter().collect(),
        j.buffers,
        &contract_of(contract.clone()),
    )
}

/// The cause for which `contract` is no join of the parts of `j`.
fn why(j: &Join, contract: &ContractWire) -> Option<&'static str> {
    is_join(j, contract).err().map(|(_, cause)| cause)
}

/// Of the units `all` that are not the join of their parts: at which part, of how many, and why.
/// Each cause with how many units have it.
pub(crate) fn not_joins(all: &[Join]) -> BTreeMap<(usize, usize, &'static str), usize> {
    let mut not = BTreeMap::new();
    for j in all {
        if let Err((at, cause)) = is_join(j, &j.contract) {
            *not.entry((at, j.parts.len(), cause)).or_insert(0) += 1;
        }
    }
    not
}

/// **Every merged unit is the join of its parts**, and is none with a port less, a port more, or a
/// port that points into another buffer of the plan.
pub(crate) fn all_are_joins(name: &str, old: &DeploymentWire, m: &Merged) {
    let all = joins(old, m);
    let not = not_joins(&all);
    println!(
        "JOINS {name}: {} units, not the join of their parts: {not:?}",
        all.len()
    );
    assert!(!all.is_empty() && not.is_empty(), "{name}: {not:?}");
    for j in &all {
        let last = j.contract.inputs.len() - 1;
        let mut less = j.contract.clone();
        less.inputs.remove(last);
        assert_eq!(
            why(j, &less),
            Some(other_ports()),
            "{name}, {:?}: a port less",
            j.at
        );
        let mut more = j.contract.clone();
        more.inputs.push(more.inputs[0].clone());
        assert_eq!(
            why(j, &more),
            Some(other_ports()),
            "{name}, {:?}: a port more",
            j.at
        );
        for p in 0..=last {
            let mut other = j.contract.clone();
            let b = &mut other.inputs[p].view.cells[0].buffer;
            *b = BufferIxWire((b.0 + 1) % j.buffers);
            assert_eq!(
                why(j, &other),
                Some(other_ports()),
                "{name}: port {p} into another buffer"
            );
        }
    }
}

/// How many units each serving plan of `old` has and how many it has now, and what still cuts it:
/// of the reads of what the step has just stored, how many are an attention's, which only an
/// operand of the unit's own rows could take in.
pub(crate) fn told(name: &str, old: &DeploymentWire, m: &Merged) -> Vec<(usize, usize)> {
    let mut all = vec![];
    for (p, plan) in old.plans.iter().enumerate() {
        if !matches!(
            m.plans.plans[p].role,
            coral_planner_lm::plan::PlanRole::Serving(_)
        ) {
            continue;
        }
        let mut why: BTreeMap<&str, usize> = BTreeMap::new();
        for (at, cut) in &m.how[p].cuts {
            let k = &old.contracts[plan.units[*at].contract.0 as usize];
            let pinned = |b| {
                let mut ports = k.inputs.iter();
                ports.any(|q| q.pin.is_some() && q.view.cells.iter().any(|c| c.buffer == b))
            };
            *why.entry(match cut {
                NotMerged::ReadsStored(b) if pinned(*b) => "attends to what was stored",
                NotMerged::ReadsStored(_) => "reads what was stored",
                NotMerged::NotExtended(..) => "attends in another form",
                NotMerged::NotOneProgram => "no program",
                NotMerged::StoredTwice(_) => "stores where another did",
                NotMerged::StoresNumber(_) => "stores a number gone by",
                NotMerged::OtherDevice => "other device",
                NotMerged::OtherItems => "other items",
                NotMerged::AsksFact => "asks for a fact",
                NotMerged::Extended => "has an extended operand",
            })
            .or_insert(0) += 1;
        }
        let (before, now) = (plan.units.len(), m.plans.deployment.plans[p].units.len());
        println!(
            "MERGED {name}, {:?}: {before} units, now {now}; {} buffers, now {}; cuts {why:?}",
            m.plans.plans[p].role,
            plan.frame.buffers.len(),
            m.plans.deployment.plans[p].frame.buffers.len(),
        );
        all.push((before, now));
    }
    all
}
