//! **Faults planted in a model's cut over eight chips that are one device, and what a start says of
//! each**: what the tests of the models share (`wrong_slices.rs` for Llama,
//! `wrong_slices_deepseek.rs` for DeepSeek-V2-Lite).
//!
//! Three checks judge the plans at a start, one behind the other, and none of them sees every
//! fault. Each case names the reason for which it has to be refused, and a refusal for another one
//! is a failure: the plan verifier's rules (`verify_plan`), then the mesh's own declarations of its
//! kernels (the second half of `verify_deployment`), then the host's own kernels as a session opens
//! (`host_units`), which alone hold the words of a host's launch to its slice.
//!
//! Not every fault gives a wrong word: some take a number from another rank that has the same one
//! (a norm, a residual). They are faults of the place, and the plan has to name the right one.
//!
//! A fault is made as a planner would make it that means to deceive: the hints are of the faulty
//! plan, and a changed unit claims to be the kernel that it was.
use crate::plans::ClonePlans;
use coral_simulated_backend::backend::CpuBackend;
use coral_runtime_runner::host_units::{host_units, HostRefusal};
use coral_kernel_tpu::programs::{
    digest_for, question, question_of, PartOfUnit, PROGRAM_DIGESTS, V5E, V6E,
};
use coral_kernel_tpu_declarations::{ChipKind, TpuKernels, V5e, V6e};
use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::kernels::{DeclaredKernel, KernelDeclarations, PartAsked};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, UnitIxWire};
use coral_plan_schema::origin::{JoinOriginWire, UnitPartWire};
use coral_plan_schema::pieces::pieces;
use coral_plan_schema::token_step::{ops, TokenModel};
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::model_wire::model_of;
use coral_plan_verifier::verify::verify_deployment;
use coral_planner_lm::merge::{in_programs, Merging};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::halves::{CONCAT, SLICE};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_tcb::digest::sha256;
use coral_test_plans::libraries::{host_kernel, LmCodecs, LmLibrary, LmOperators};
use coral_test_plans::read::checked;
use std::collections::BTreeSet;
use std::marker::PhantomData;
use std::sync::{Mutex, OnceLock, PoisonError};
/// The rank whose part is wrong, and the one whose part it gets.
pub const RANK: u64 = 2;
pub const OTHER: u64 = 3;

/// The honest plans of a model, a unit an operator, and with their units merged.
pub struct Honest {
    pub model: TokenModel,
    data: ModelData,
    pub plans: Plans,
    pub merged: Plans,
    /// The numbers of a row between two layers.
    hidden: u64,
    /// The weights whose product is cut by its outputs, and another one of the same words by its
    /// inputs: a certificate that cuts one of them the other way names a cut that has a law.
    cut_both_ways: &'static [&'static str],
    /// How the units of each plan are merged.
    merging: Merged,
    /// What a start says of the merged plans.
    said: OnceLock<Said>,
    tally: Mutex<Tally>,
}

impl Honest {
    pub fn new(
        model: TokenModel,
        plans: Plans,
        hidden: u64,
        cut_both_ways: &'static [&'static str],
        merging: Merged,
    ) -> Self {
        let merged = joined_by(plans.clone_plans(), merging, |asked| {
            let mut all = HONEST.lock().unwrap_or_else(PoisonError::into_inner);
            all.insert((merging.0, asked.to_string()));
        });
        Honest {
            merging,
            data: model_of(model.reference.data.clone()),
            merged,
            plans,
            model,
            hidden,
            cut_both_ways,
            said: OnceLock::new(),
            tally: Mutex::default(),
        }
    }

    /// Asked once for all tests.
    fn said(&self) -> &Said {
        self.said.get_or_init(|| {
            let said = judged(self, &self.merged);
            eprintln!("WRONG honest plans: {said:?}");
            said
        })
    }
}

/// What the tests of this run have asked so far.
#[derive(Clone, Copy, Default)]
pub struct Tally {
    faults: usize,
    pub harmless: usize,
    /// Faults that change no launch: no word would be another.
    launches_as_before: usize,
    /// Faults that change a launch and take a number from another rank that has the same one: no
    /// word would be another.
    pub equal_number: usize,
}

/// For which chips merged units have their programs, and how far the units of each plan are merged.
pub type Merged = (&'static str, fn(&PlanRole) -> Merging);

/// `p` with its units merged. Each merged unit has the program that the mesh's table has for it. A
/// wrong plan may have one without a program: its digest is that of the question, which no program
/// has.
pub fn joined(p: Plans, merging: Merged) -> Plans {
    joined_by(p, merging, |_| ())
}

/// The same; `lacks` gets each question for which the table has no program.
fn joined_by(p: Plans, (chips, far): Merged, lacks: impl Fn(&str)) -> Plans {
    let program = |join: &JoinOriginWire, buffers| {
        let asked = question_of(join, buffers)?;
        Some(digest_for(chips, &asked).unwrap_or_else(|| {
            lacks(&asked);
            sha256(asked.as_bytes())
        }))
    };
    in_programs(p, &far, &program).unwrap_or_else(|e| panic!("{e:?}"))
}

/// What honest plans ask the mesh's table for and it does not have, with the word of their chips: a
/// target whose programs are not in the table yet.
static HONEST: Mutex<BTreeSet<(&str, String)>> = Mutex::new(BTreeSet::new());

/// The mesh's kernels, with a made-up program for each question of [`HONEST`]: that of [`joined`].
/// So the honest plans of a target without programs are taken and a fault in them is seen for its
/// own reason. A unit that no honest plan has gets no program here either.
struct Kernels<K>(PhantomData<K>);

impl<K: ChipKind> KernelDeclarations for Kernels<K> {
    fn target() -> &'static str {
        K::target()
    }

    fn declared(name: &str, row: u64, args: &[i64]) -> Option<DeclaredKernel> {
        TpuKernels::<K>::declared(name, row, args)
    }

    fn program(parts: &[PartAsked], inner: &[bool]) -> Option<Vec<u8>> {
        TpuKernels::<K>::program(parts, inner).or_else(|| {
            let parts = parts.iter().map(|p| PartOfUnit {
                name: &p.name,
                variant: p.row,
                sizes: &p.args,
                wires: &p.wires,
                params: &p.params,
            });
            let parts: Vec<PartOfUnit<'_>> = parts.collect();
            let asked = question(&parts, inner);
            let digest = sha256(asked.as_bytes()).to_vec();
            let all = HONEST.lock().unwrap_or_else(PoisonError::into_inner);
            all.contains(&(K::target(), asked)).then_some(digest)
        })
    }
}

/// Who refused, and in what words.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Said {
    Accepted,
    Plan(Refusal),
    Declared(Refusal),
    Host(HostRefusal),
}

impl Said {
    /// The rule and its words.
    pub fn cause(&self) -> String {
        match self {
            Said::Accepted => "ACCEPTED".into(),
            Said::Plan(Refusal::Failed { rule, cause, .. })
            | Said::Declared(Refusal::Failed { rule, cause, .. }) => format!("{rule:?}: {cause}"),
            Said::Plan(r) | Said::Declared(r) => format!("{r:?}"),
            Said::Host(HostRefusal::OtherContract { .. }) => "host: OtherContract".into(),
            Said::Host(HostRefusal::OtherMeaning { .. }) => "host: OtherMeaning".into(),
            Said::Host(r) => format!("host: {r:?}"),
        }
    }

    /// The plan and the unit that it names.
    fn place(&self, h: &Honest) -> Option<(usize, Option<usize>)> {
        match self {
            Said::Plan(Refusal::Failed { site, .. })
            | Said::Declared(Refusal::Failed { site, .. }) => {
                Some((site.plan? as usize, site.unit.map(|u| u.0 as usize)))
            }
            Said::Host(
                HostRefusal::OtherContract { unit }
                | HostRefusal::OtherMeaning { unit }
                | HostRefusal::NoHostKernel { unit },
            ) => Some((load(&h.plans), Some(*unit))),
            _ => None,
        }
    }
}

/// The host's units of each of the plans `of`, as a session opens them.
pub fn hosts(d: &DeploymentData, of: impl Iterator<Item = usize>) -> Option<HostRefusal> {
    let mut asked = 0;
    for q in of {
        for (h, device) in (0..).zip(&d.devices) {
            if matches!(device.kind, coral_plan_ir::data::DeviceKindData::Host) {
                let k = host_kernel();
                let units = host_units::<LmOperators, LmCodecs, CpuBackend, _, _>(&k, d, q, h);
                match units {
                    Ok(units) => asked += units.own().len(),
                    Err(e) => return Some(e),
                }
            }
        }
    }
    assert!(asked > 0, "no host unit was asked");
    None
}

/// What a start says of `p`, whose units are merged: the plan verifier, the declarations, the
/// host's kernels.
pub fn judged(h: &Honest, p: &Plans) -> Said {
    judged_for(h.merging.0, &h.data, p)
}

/// The same of the honest merged plans, asked of a start whose model is `other`.
pub fn judged_under(h: &Honest, other: &TokenModel) -> Said {
    assert_ne!(
        other.reference.data, h.model.reference.data,
        "the same model"
    );
    judged_for(
        h.merging.0,
        &model_of(other.reference.data.clone()),
        &h.merged,
    )
}

fn judged_for(chips: &str, model: &ModelData, p: &Plans) -> Said {
    let d = checked(&p.deployment);
    let origins = origins_of(p.origins.clone());
    let said = match chips {
        V5E => verify_deployment::<LmLibrary<Kernels<V5e>>>(model, &d, &origins).err(),
        V6E => verify_deployment::<LmLibrary<Kernels<V6e>>>(model, &d, &origins).err(),
        other => panic!("no such chips: {other}"),
    };
    match said {
        Some(
            r @ Refusal::Failed {
                rule: Rule::KernelDeclared,
                ..
            },
        ) => Said::Declared(r),
        Some(r) => Said::Plan(r),
        None => hosts(&d, 0..d.plans.len()).map_or(Said::Accepted, Said::Host),
    }
}

/// The graph's node of the weight that the files name `name`.
pub fn node(h: &Honest, name: &str) -> u64 {
    let all = &h.model.reference.data.weights;
    let of = all.iter().find(|w| w.tensors[0].name == name);
    of.unwrap_or_else(|| panic!("no weight {name}")).node.0
}

pub fn load(p: &Plans) -> usize {
    let role = |o: &coral_planner_lm::plan::PlanOut| matches!(o.role, PlanRole::Load);
    p.plans.iter().position(role).expect("a load plan")
}

/// The serving plans, one a step size.
pub fn serving(p: &Plans) -> Vec<usize> {
    let serves = |q: &usize| matches!(p.plans[*q].role, PlanRole::Serving(_));
    (0..p.plans.len()).filter(serves).collect()
}

pub fn contract(p: &Plans, q: usize, u: usize) -> &ContractWire {
    let d = &p.deployment;
    &d.contracts[d.plans[q].units[u].contract.0 as usize]
}

/// The contract of unit `u`, for this unit alone. It says that it comes from where the old one
/// does.
pub fn own(p: &mut Plans, q: usize, u: usize) -> &mut ContractWire {
    let c = contract(p, q, u).clone();
    let d = &mut p.deployment;
    let was = std::mem::replace(
        &mut d.plans[q].units[u].contract,
        ContractIxWire(d.contracts.len() as u64),
    );
    p.origins.push(p.origins[was.0 as usize].clone());
    d.contracts.push(c);
    d.contracts.last_mut().expect("one")
}

/// `c` with what it reads in other buffers: its ports and its reads. What it writes stays, and so
/// does its launch.
pub fn reads_renamed(c: &mut ContractWire, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    let ports = c.inputs.iter_mut().map(|p| &mut p.view);
    let views = c.events.iter_mut().flat_map(|e| &mut e.reads).chain(ports);
    for cell in views.flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units)) {
        cell.buffer = to(cell.buffer);
    }
}

/// `c` with its arrays in other buffers: what it reads and writes, and the pointers of its
/// launches. For buffers of weights and slots alone, whose bytes no word is read of.
pub fn renamed(c: &mut ContractWire, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    let of_events = c
        .events
        .iter_mut()
        .flat_map(|e| e.reads.iter_mut().chain(&mut e.writes));
    let ports = c.inputs.iter_mut().map(|p| &mut p.view);
    let views = of_events
        .chain(ports)
        .chain(c.outputs.iter_mut().map(|o| &mut o.view));
    for cell in views.flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units)) {
        cell.buffer = to(cell.buffer);
    }
    let launches = c.events.iter_mut().flat_map(|e| &mut e.launches);
    for a in launches.flat_map(|l| &mut l.args) {
        if let ArgWire::Ptr { buffer, .. } = a {
            *buffer = to(*buffer);
        }
    }
}

/// A rank's part of a weight in the load plan: the part's number, its slot in host memory, its
/// buffer on the device, and the units that fill the one and the other.
#[derive(Clone, Copy, Debug)]
pub struct Part {
    pub sub: u64,
    pub slot: BufferIxWire,
    pub chip: BufferIxWire,
    pub fill: usize,
    pub upload: usize,
}

pub fn part(h: &Honest, p: &Plans, name: &str, rank: u64) -> Part {
    let (q, n) = (load(p), node(h, name));
    let homes = &p.plans[q].homes;
    let (sub, chip) = homes
        .iter()
        .find_map(|(r, h, b)| match h {
            Home::Value(m, sub) if (*r, *m) == (rank, n) => Some((*sub, *b)),
            _ => None,
        })
        .unwrap_or_else(|| panic!("rank {rank} has nothing of {name}"));
    let of_slot = Home::Slot(Box::new(Home::Value(n, sub)));
    let slot = homes
        .iter()
        .find(|(r, h, _)| *r == rank && *h == of_slot)
        .expect("a slot")
        .2;
    let writes = |b: BufferIxWire| {
        let mut all = (0..p.deployment.plans[q].units.len()).filter(|u| {
            let views = contract(p, q, *u).events.iter().flat_map(|e| &e.writes);
            views.flat_map(|v| &v.cells).any(|c| c.buffer == b)
        });
        let u = all.next().expect("a unit that writes it");
        assert_eq!(all.next(), None, "two units write buffer {}", b.0);
        u
    };
    Part {
        sub,
        slot,
        chip,
        fill: writes(slot),
        upload: writes(chip),
    }
}

/// The rank whose buffer of the weight `name` a fault takes: [`RANK`], or the first one where all
/// ranks have one buffer of it.
pub fn holder(h: &Honest, p: &Plans, name: &str) -> u64 {
    let n = node(h, name);
    let mut homes = p.plans[load(p)].homes.iter();
    let own = homes.any(|(r, h, _)| *r == RANK && matches!(h, Home::Value(m, _) if *m == n));
    if own {
        RANK
    } else {
        0
    }
}

/// The host's buffer of the whole weight.
pub fn whole(h: &Honest, p: &Plans, name: &str) -> BufferIxWire {
    let homes = &p.plans[load(p)].homes;
    let of = homes
        .iter()
        .find(|(_, home, _)| *home == Home::WholeWeight(node(h, name), 0));
    of.expect("a whole weight").2
}

pub fn swap(a: BufferIxWire, b: BufferIxWire) -> impl Fn(BufferIxWire) -> BufferIxWire {
    move |x| match x {
        x if x == a => b,
        x if x == b => a,
        x => x,
    }
}

pub fn instead(a: BufferIxWire, b: BufferIxWire) -> impl Fn(BufferIxWire) -> BufferIxWire {
    move |x| if x == a { b } else { x }
}

/// The words of the slice that operator `op` is: rows, columns, first, count.
pub fn slice_words(p: &Plans, op: u64) -> [u64; 4] {
    let row = &p.deployment.policy.ops[op as usize];
    assert_eq!(row.id, SLICE);
    row.attributes[..].try_into().expect("four words")
}

/// The numbers of one row of the cut: of outputs a whole row of the matrix, of inputs one column.
pub fn a_row(h: &Honest, p: &Plans, op: u64) -> u64 {
    let [rows, columns, ..] = slice_words(p, op);
    if rows == 1 {
        assert_eq!(columns % h.hidden, 0);
        h.hidden
    } else {
        1
    }
}

/// An operator of its own: the slice `op` begun one row later.
pub fn shifted(h: &Honest, p: &mut Plans, op: u64) -> u64 {
    let by = a_row(h, p, op);
    let d = &mut p.deployment;
    let mut row = d.policy.ops[op as usize].clone();
    row.attributes[2] += by;
    d.policy.ops.push(row);
    let kind = d.reference_graph.kinds[op as usize].clone();
    d.reference_graph.kinds.push(kind);
    d.policy.ops.len() as u64 - 1
}

pub fn say_first(l: &mut LaunchWire, first: u64) {
    let ArgWire::Scalar { value, .. } = &mut l.args[4] else {
        panic!("the third number of a slice's launch")
    };
    value.linear.constant = first as i64;
}

/// The host unit that fills `to` cuts `op` out of the weight, in its launch and in its contract.
pub fn cuts(p: &mut Plans, to: Part, op: u64) {
    let first = slice_words(p, op)[2];
    let q = load(p);
    let c = own(p, q, to.fill);
    say_first(&mut c.events[0].launches[0], first);
    c.body[0].op = op;
}

/// The upload of `a` reads the slot of `b`, whose unit it waits for. The load plan's place.
pub fn from_the_slot_of(p: &mut Plans, a: Part, b: Part) -> usize {
    let q = load(p);
    assert!(b.fill < a.upload, "it cannot wait for a later unit");
    renamed(own(p, q, a.upload), &instead(a.slot, b.slot));
    p.deployment.plans[q].units[a.upload]
        .waits
        .push(UnitIxWire(b.fill as u64));
    q
}

/// Where the fault stands: the plan and the unit.
pub type At = (usize, usize);

/// The binding of the load plan's unit `u`.
pub fn binding(p: &mut Plans, u: usize) -> &mut BindingWire {
    let q = load(p);
    &mut p.deployment.plans[q].units[u].binding
}

/// The exit fact of the load plan about what lies in `chip`.
pub fn exit_of(p: &mut Plans, chip: BufferIxWire) -> &mut TargetWire {
    let q = load(p);
    let mut of = p.deployment.plans[q].exit.iter_mut();
    of.find_map(|a| match a {
        AssertWire::Stores { view, target } if view.cells[0].buffer == chip => Some(target),
        _ => None,
    })
    .expect("a fact about it")
}

/// The first unit of serving plan `q` that reads a value of `node` on `rank`, and the buffer that
/// it reads there.
pub fn reader(p: &Plans, q: usize, node: u64, rank: u64) -> (usize, BufferIxWire) {
    let homes = &p.plans[q].homes;
    let lies = |b: BufferIxWire| {
        homes
            .iter()
            .any(|(r, h, x)| *r == rank && *x == b && matches!(h, Home::Value(n, _) if *n == node))
    };
    (0..p.deployment.plans[q].units.len())
        .find_map(|u| {
            let ports = contract(p, q, u).inputs.iter();
            let b = ports.map(|i| i.view.cells[0].buffer).find(|b| lies(*b))?;
            Some((u, b))
        })
        .expect("a reader")
}

/// The node that computes the product with weight `name`.
pub fn product(h: &Honest, p: &Plans, name: &str) -> usize {
    let (g, w) = (&p.deployment.reference_graph, node(h, name));
    let reads = |n: &NodeWire| {
        n.inputs.iter().any(|i| i.source.base.0 == w)
            && p.deployment.policy.ops[n.op as usize].id == ops::MATMUL
    };
    g.nodes.iter().position(reads).expect("a product")
}

/// The reasons for which a case has to be refused.
pub const OTHER_NODE: &str = "Bindings: a body node is not a computed node of the derived graph with the contract's op and inputs";
pub const NOT_THERE: &str =
    "ReachingDefs: no entry fact or earlier output stores the read verbatim";
/// What the port reads is what its own unit makes: at the place that it names no plan and no entry
/// has left it.
pub const OWN_STATE: &str =
    "ReachingDefs: a unit at or after the reader computes the node the input port reads";
pub const NOT_LEFT: &str = "ReachingDefs: a plan writes into an allocation that keeps a value of an entry fact, and no exit fact of it states the value";
pub const OTHER_ARGUMENT: &str = "Contract: a launch argument points into a buffer that its event neither reads nor writes nor states a fact about";
pub const OTHER_SLICE: &str = "host: OtherMeaning";
pub const OTHER_KERNEL: &str =
    "KernelDeclared: a contract is not what the target declares for its kernel";
/// The token of a row is chosen, and no output says it.
pub const CHOICE_UNSAID: &str =
    "Bindings: a body node makes a choice that no output of the contract stores";
/// A name, a variant or sizes for which the target has no kernel.
pub const NO_KERNEL: &str = "KernelDeclared: the target declares no such kernel, row or size";
pub const ONE_BUFFER: &str = "KernelDeclared: two buffers of one kernel call lie on each other";
pub const READS_INSIDE: &str = "KernelDeclared: a merged unit reads a buffer that its plan has not";
pub const OTHER_LAUNCH: &str =
    "KernelDeclared: the launch of a merged unit is not that of its parts, or has other arguments";
pub const NO_PROGRAM: &str =
    "KernelDeclared: a merged unit runs no program that the target has for its parts";
pub const NOT_PASSED: &str =
    "Contract: an event touches a buffer that no launch on its device is passed";
/// The rows of this step are written to one rank's pages, and the read names another's.
pub const OTHER_PAGES: &str =
    "ReachingDefs: a new-row piece's read, source or carried facts are not the served forms";
/// Rows from before the step, which the step finds in another buffer than its start names.
pub const OTHER_BUFFER: &str =
    "ReachingDefs: a slice cell is not at its source cell's address under the substitution (another buffer";
/// A unit asks a fact of a table that the plan has of another one.
pub const OTHER_FACT: &str = "ReachingDefs: the fact's post source int_post is not this fact";
/// The read names pages where another head's, or another rank's, rows are written.
pub const READS_OTHER_PAGES: &str =
    "ReachingDefs: a value read through an index word (paged or picked)";
/// The rows that a head picks by their numbers are left by no earlier unit.
pub const NOT_PICKED: &str = READS_OTHER_PAGES;
pub const NO_COVER: &str =
    "Admissible: split's parts are not one ascending interval each that cover the extent";
/// A choice, or another operation whose result can jump, is computed once.
pub const NO_COPIES: &str = "Admissible: copied node's operation is not continuous";
pub const NO_SUCH_CUT: &str = "Admissible: parts table has no entry for the split";
/// The slice is one of a rank's runs of a row of several values too, whose law is asked first.
pub const NO_LAW_OF_RUNS: &str = "partition-sections: an input's slices are not each part's run of every section or of the heads";
pub const NO_LAW: &str = "partition: an input's slices are not the parts' runs";

pub struct Case {
    pub group: &'static str,
    pub what: String,
    /// Part of the refusal's words.
    pub why: &'static str,
    /// Planted in the merged plans by hand. Else in the plans with a unit an operator, and the
    /// planner's own merge goes over them behind it: contract, parts and wiring tell one lie.
    pub merged: bool,
    /// Whether the hints stay the honest ones: for a fault behind which the planner finds none, so
    /// that the missing hint would be refused and not the fault.
    pub old_hints: bool,
    /// It breaks no rule of the plan and changes no result: only the program is missing. Counted by
    /// itself.
    pub harmless: bool,
    /// A number is taken from another rank that has the same one, so every word stays right though
    /// a launch takes it from the wrong place. The harmless ones are of this kind too.
    pub equal_number: bool,
    pub plant: Box<dyn Fn(&mut Plans) -> At + Send + Sync>,
}

pub fn case(
    (group, why): (&'static str, &'static str),
    what: impl Into<String>,
    plant: impl Fn(&mut Plans) -> At + Send + Sync + 'static,
) -> Case {
    Case {
        group,
        why,
        merged: false,
        old_hints: false,
        harmless: false,
        equal_number: false,
        what: what.into(),
        plant: Box::new(plant),
    }
}

/// (a) and (b), of a weight that is cut.
pub fn of_a_cut_weight(h: &'static Honest, name: &'static str) -> Vec<Case> {
    let two = move |p: &Plans| (part(h, p, name, RANK), part(h, p, name, OTHER));
    vec![
        case(("a1", OTHER_NODE),
            format!("{name}: the next rank's slice is cut for this one"),
            move |p| {
                let (a, b) = two(p);
                cuts(p, a, b.sub - 1);
                (load(p), a.fill)
            },
        ),
        case(("a2", OTHER_NODE),
            format!("{name}: the slice one row further is cut"),
            move |p| {
                let (a, _) = two(p);
                let op = shifted(h, p, a.sub - 1);
                cuts(p, a, op);
                (load(p), a.fill)
            },
        ),
        case(("a3", NOT_THERE),
            format!("{name}: the next rank's slice, and its unit says so"),
            move |p| {
                let (a, b) = two(p);
                cuts(p, a, b.sub - 1);
                let bind = binding(p, a.fill);
                bind.body_nodes[0].sub = b.sub;
                bind.outputs[0].node.sub = b.sub;
                (load(p), a.fill)
            },
        ),
        case(("a4", NOT_LEFT), format!("{name}: a rank gets the slot of the one before it, and the whole load plan says so"), move |p| {
            let (b, a) = two(p);
            let q = from_the_slot_of(p, a, b);
            let bind = binding(p, a.upload);
            bind.inputs[0].node.sub = b.sub;
            bind.outputs[0].node.sub = b.sub;
            exit_of(p, a.chip).node.sub = b.sub;
            (q, a.upload)
        }),
        case(("a5", NOT_THERE), format!("{name}: a rank gets the slot of the one before it"), move |p| {
            let (b, a) = two(p);
            (from_the_slot_of(p, a, b), a.upload)
        }),
        case(("a6", OTHER_ARGUMENT),
            format!("{name}: the upload's launch alone reads the next rank's slot"),
            move |p| {
                let ((a, b), q) = (two(p), load(p));
                let c = own(p, q, a.upload);
                let ArgWire::Ptr { buffer, .. } = &mut c.events[0].launches[0].args[0] else {
                    panic!("a copy's source")
                };
                assert_eq!(*buffer, a.slot);
                *buffer = b.slot;
                (q, a.upload)
            },
        ),
        case(("a7", OTHER_SLICE),
            format!("{name}: the launch alone cuts the next rank's slice"),
            move |p| {
                let ((a, b), q) = (two(p), load(p));
                let first = slice_words(p, b.sub - 1)[2];
                say_first(&mut own(p, q, a.fill).events[0].launches[0], first);
                (q, a.fill)
            },
        ),
        case(("a8", OTHER_SLICE),
            format!("{name}: the launch alone cuts one row further"),
            move |p| {
                let ((a, _), q) = (two(p), load(p));
                let first = slice_words(p, a.sub - 1)[2] + a_row(h, p, a.sub - 1);
                say_first(&mut own(p, q, a.fill).events[0].launches[0], first);
                (q, a.fill)
            },
        ),
        case(("b1", OTHER_NODE),
            format!("{name}: two ranks' slices are cut for each other"),
            move |p| {
                let (a, b) = two(p);
                cuts(p, a, b.sub - 1);
                cuts(p, b, a.sub - 1);
                (load(p), a.fill)
            },
        ),
        case(("b2", NOT_THERE),
            format!("{name}: two ranks' slots go to each other's buffer"),
            move |p| {
                let ((a, b), q) = (two(p), load(p));
                renamed(own(p, q, a.upload), &swap(a.chip, b.chip));
                renamed(own(p, q, b.upload), &swap(a.chip, b.chip));
                (q, a.upload)
            },
        ),
        case(("b3", NOT_LEFT),
            format!("{name}: the same, and the load plan says so at its end"),
            move |p| {
                let ((a, b), q) = (two(p), load(p));
                renamed(own(p, q, a.upload), &swap(a.chip, b.chip));
                renamed(own(p, q, b.upload), &swap(a.chip, b.chip));
                exit_of(p, a.chip).node.sub = b.sub;
                exit_of(p, b.chip).node.sub = a.sub;
                (q, a.upload)
            },
        ),
    ]
}

/// (c), of a weight that each rank has a copy of, or that all have in one buffer: `from` is another
/// of as many numbers.
pub fn of_a_copied_weight(h: &'static Honest, name: &'static str, from: &'static str) -> Vec<Case> {
    let filled = move |p: &mut Plans| {
        let (a, q) = (part(h, p, name, holder(h, p, name)), load(p));
        let (own_file, other) = (whole(h, p, name), whole(h, p, from));
        renamed(own(p, q, a.fill), &instead(own_file, other));
        (q, a)
    };
    vec![
        case(
            ("c1", NOT_THERE),
            format!("{name}: one rank's copy is of {from}"),
            move |p| {
                let (q, a) = filled(p);
                (q, a.fill)
            },
        ),
        case(
            ("c2", NOT_LEFT),
            format!("{name}: one rank's copy is of {from}, and the whole load plan says so"),
            move |p| {
                let (q, a) = filled(p);
                let other = node(h, from);
                for u in [a.fill, a.upload] {
                    let b = binding(p, u);
                    b.inputs[0].node.base.0 = other;
                    b.outputs[0].node.base.0 = other;
                }
                exit_of(p, a.chip).node.base.0 = other;
                (q, a.upload)
            },
        ),
        case(
            ("c3", OTHER_ARGUMENT),
            format!("{name}: the launch alone copies {from}"),
            move |p| {
                let (a, q) = (part(h, p, name, holder(h, p, name)), load(p));
                let other = whole(h, p, from);
                let c = own(p, q, a.fill);
                let ArgWire::Ptr { buffer, .. } = &mut c.events[0].launches[0].args[0] else {
                    panic!("a copy's source")
                };
                *buffer = other;
                (q, a.fill)
            },
        ),
    ]
}

/// (d): the load is right, and a unit reads another rank's buffer. Its kernel is said to lie there
/// too.
pub fn reads_the_next(
    h: &'static Honest,
    name: &'static str,
    step: usize,
    why: &'static str,
) -> Case {
    case(
        ("d", why),
        format!("{name}: a unit of serving plan {step} reads the next rank's buffer"),
        move |p| {
            let (q, n) = (serving(p)[step], node(h, name));
            let (u, a) = reader(p, q, n, RANK);
            let (_, b) = reader(p, q, n, OTHER);
            assert_ne!(a, b);
            let to = instead(a, b);
            renamed(own(p, q, u), &to);
            let origin = p.origins.last_mut().expect("the unit's own");
            let places = &mut origin.as_mut().expect("a kernel").places;
            places.iter_mut().for_each(|x| x.buffer = to(x.buffer));
            (q, u)
        },
    )
}

/// The same, and the unit says whose part it reads.
pub fn names_the_next(h: &'static Honest, name: &'static str) -> Case {
    case(
        ("d2", OTHER_NODE),
        format!("{name}: a unit reads the next rank's buffer, and says so"),
        move |p| {
            let (q, n) = (serving(p)[0], node(h, name));
            let ((u, a), (_, b)) = (reader(p, q, n, RANK), reader(p, q, n, OTHER));
            let (own_sub, sub) = (part(h, p, name, RANK).sub, part(h, p, name, OTHER).sub);
            renamed(own(p, q, u), &instead(a, b));
            let inputs = &mut p.deployment.plans[q].units[u].binding.inputs;
            let of = inputs
                .iter_mut()
                .find(|t| (t.node.base.0, t.node.sub) == (n, own_sub));
            of.expect("the weight").node.sub = sub;
            (q, u)
        },
    )
}

/// The node of `c` that joins eight parts which the unit made.
pub fn join_of(c: &ContractWire) -> usize {
    let is = |b: &BodyNodeWire| {
        b.args.len() == 8 && b.args.iter().all(|a| matches!(a, OperandWire::Body(_)))
    };
    c.body
        .iter()
        .position(is)
        .expect("a join behind eight products")
}

/// (e), of the unit that makes the eight products with `name` and joins them.
pub fn of_a_join(h: &'static Honest, name: &'static str, step: usize) -> Vec<Case> {
    let (i, j) = (RANK as usize, OTHER as usize);
    let two = move |p: &Plans| {
        let (q, n) = (serving(p)[step], node(h, name));
        let ((u, a), (_, b)) = (reader(p, q, n, RANK), reader(p, q, n, OTHER));
        (q, u, a, b)
    };
    let of = format!("{name}, serving plan {step}");
    vec![
        case(
            ("e1", OTHER_NODE),
            format!("{of}: two arguments of the join exchanged"),
            move |p| {
                let (q, u, ..) = two(p);
                let c = own(p, q, u);
                let at = join_of(c);
                c.body[at].args.swap(i, j);
                (q, u)
            },
        ),
        case(
            ("e2", OTHER_NODE),
            format!("{of}: one part is an argument of the join twice"),
            move |p| {
                let (q, u, ..) = two(p);
                let c = own(p, q, u);
                let at = join_of(c);
                c.body[at].args[j] = c.body[at].args[i].clone();
                (q, u)
            },
        ),
        case(
            ("e3", OTHER_NODE),
            format!("{of}: two products named in each other's place"),
            move |p| {
                let (q, u, ..) = two(p);
                let c = contract(p, q, u);
                let part = |r: usize| match c.body[join_of(c)].args[r] {
                    OperandWire::Body(n) => n as usize,
                    _ => panic!("a part"),
                };
                let (one, two) = (part(i), part(j));
                p.deployment.plans[q].units[u]
                    .binding
                    .body_nodes
                    .swap(one, two);
                (q, u)
            },
        ),
        case(
            ("e4", NOT_THERE),
            format!("{of}: two ranks' weights are read from each other's buffer"),
            move |p| {
                let (q, u, a, b) = two(p);
                renamed(own(p, q, u), &swap(a, b));
                (q, u)
            },
        ),
        case(
            ("e5", OTHER_KERNEL),
            format!("{of}: the launch alone exchanges two weights"),
            move |p| {
                let (q, u, a, b) = two(p);
                let l = &mut own(p, q, u).events[0].launches[0];
                let at = |x| {
                    let of =
                        |arg: &ArgWire| matches!(arg, ArgWire::Ptr { buffer, .. } if *buffer == x);
                    l.args.iter().position(of).expect("an argument")
                };
                let (a, b) = (at(a), at(b));
                l.args.swap(a, b);
                (q, u)
            },
        ),
    ]
}

/// (f): the certificate, or the rows that say what a cut is, against the plans, of the product with
/// `name`.
pub fn of_the_certificate(h: &'static Honest, name: &'static str) -> Vec<Case> {
    let parts = move |p: &mut Plans, change: &dyn Fn(&mut Vec<IntervalsWire>)| {
        let n = product(h, p, name);
        let RewriteWire::Partition { parts, .. } = &mut p.deployment.cert[n] else {
            panic!("the product with {name} is not cut")
        };
        assert_eq!(parts.len(), 8);
        change(parts);
        let reads = reader(p, serving(p)[0], node(h, name), RANK).0;
        (serving(p)[0], reads)
    };
    let (i, j) = (RANK as usize, OTHER as usize);
    /// The place of the row that cuts the product, and of its weight among the inputs.
    fn row(h: &Honest, p: &Plans, name: &str) -> (usize, usize) {
        let d = &p.deployment;
        let op = part(h, p, name, RANK).sub - 1;
        let of = d.reference_graph.nodes[product(h, p, name)].op;
        let all = d.reference_graph.parts.iter().enumerate();
        all.filter(|(_, r)| r.op == of)
            .find_map(|(at, r)| {
                let has =
                    |l: &Option<OpListWire>| l.as_ref().is_some_and(|l| l.ops[RANK as usize] == op);
                Some((at, r.in_slices.iter().position(has)?))
            })
            .expect("a row")
    }
    let to = move |p: &Plans| (load(p), part(h, p, name, RANK).fill);
    // The same product is cut by its inputs in `o`, so there the certificate names a cut that has a
    // law, and the units differ from it.
    let other_way = if h.cut_both_ways.contains(&name) {
        OTHER_NODE
    } else {
        NO_SUCH_CUT
    };
    vec![
        case(
            ("f1", NO_COVER),
            format!("{name}: two parts of the certificate exchanged"),
            move |p| parts(p, &|all| all.swap(i, j)),
        ),
        case(
            ("f2", NO_COVER),
            format!("{name}: one part of the certificate twice"),
            move |p| parts(p, &|all| all[j] = all[i].clone()),
        ),
        case(
            ("f3", NO_COVER),
            format!("{name}: seven parts in the certificate"),
            move |p| {
                parts(p, &|all| {
                    all.pop();
                })
            },
        ),
        case(
            ("f4", other_way),
            format!("{name}: the certificate cuts it the other way"),
            move |p| {
                let n = product(h, p, name);
                let RewriteWire::Partition { axis, .. } = &mut p.deployment.cert[n] else {
                    panic!("not cut")
                };
                *axis = match axis {
                    AxisWire::Output => AxisWire::Reduction,
                    _ => AxisWire::Output,
                };
                to(p)
            },
        ),
        case(
            ("f5", OTHER_NODE),
            format!("{name}: the certificate does not cut it"),
            move |p| {
                let n = product(h, p, name);
                p.deployment.cert[n] = RewriteWire::Identity;
                to(p)
            },
        ),
        case(
            ("f6", NO_LAW),
            format!("{name}: the cut's row names two slices in each other's place"),
            move |p| {
                let (at, input) = row(h, p, name);
                let rows = &mut p.deployment.reference_graph.parts[at];
                rows.in_slices[input]
                    .as_mut()
                    .expect("slices")
                    .ops
                    .swap(i, j);
                to(p)
            },
        ),
        case(
            ("f7", NO_LAW),
            format!("{name}: a slice's row is one row further, and all that load it"),
            move |p| {
                let (op, by) = (part(h, p, name, RANK).sub - 1, 0);
                let by = by + a_row(h, p, op);
                p.deployment.policy.ops[op as usize].attributes[2] += by;
                let q = load(p);
                let first = slice_words(p, op)[2];
                let mut changed = 0;
                for u in 0..p.deployment.plans[q].units.len() {
                    if matches!(&contract(p, q, u).body[..], [b] if b.op == op) {
                        say_first(&mut own(p, q, u).events[0].launches[0], first);
                        changed += 1;
                    }
                }
                assert!(changed > 0);
                to(p)
            },
        ),
    ]
}

/// The operators and the rank of a unit.
pub fn unit(p: &Plans, (q, u): At) -> String {
    let c = contract(p, q, u);
    let l = &c.events[0].launches[0];
    let of = |b: &BodyNodeWire| p.deployment.policy.ops[b.op as usize].id.clone();
    let body: Vec<_> = c.body.iter().map(of).collect();
    format!(
        "{:?} unit {u} (rank {}, {}{body:?})",
        p.plans[q].role,
        l.rank,
        if l.peer.is_some() {
            "copy to the device "
        } else {
            ""
        }
    )
}

/// Whether two deployments say the same: each unit's contract and origin, wherever they lie in the
/// tables, and all the rest.
pub fn alike(a: &Plans, b: &Plans) -> bool {
    let rest = |p: &Plans| {
        let mut d = p.clone_plans().deployment;
        d.contracts.clear();
        for u in d.plans.iter_mut().flat_map(|q| &mut q.units) {
            u.contract = ContractIxWire(0);
        }
        d
    };
    let of = |p: &Plans| -> Vec<usize> {
        let units = p.deployment.plans.iter().flat_map(|q| &q.units);
        units.map(|u| u.contract.0 as usize).collect()
    };
    let (x, y) = (of(a), of(b));
    let same = |(x, y): (&usize, &usize)| {
        a.deployment.contracts[*x] == b.deployment.contracts[*y] && a.origins[*x] == b.origins[*y]
    };
    rest(a) == rest(b) && x.iter().zip(&y).all(same)
}

/// One test of this file at a time asks its cases: a thread keeps the memory that its copies of the
/// plans had, and the eight threads of ten tests kept over 24 GB.
static TURN: Mutex<()> = Mutex::new(());

/// A unit's launches, and the units that it waits for.
pub type Launched<'a> = (Vec<&'a LaunchWire>, &'a Vec<UnitIxWire>);

/// All that a session does of `p`: each plan's memory, and each unit's launches and the units that
/// it waits for.
pub fn launched(p: &Plans) -> Vec<(&FrameWire, Vec<Launched<'_>>)> {
    let of_unit = |u| {
        let u: &UnitWire = u;
        let events = &p.deployment.contracts[u.contract.0 as usize].events;
        (events.iter().flat_map(|e| &e.launches).collect(), &u.waits)
    };
    let of_plan = |q| {
        let q: &PlanWire = q;
        (&q.frame, q.units.iter().map(of_unit).collect())
    };
    p.deployment.plans.iter().map(of_plan).collect()
}

/// Plants each case by itself, eight at a time, and says what came of it, and whether every launch
/// is as in the honest plans: then the fault stands only in what the checks read, and no word would
/// be another.
pub fn told(h: &Honest, cases: &[Case]) -> Vec<(Said, bool)> {
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let next = std::sync::atomic::AtomicUsize::new(0);
    let mut all: Vec<(usize, (Said, bool))> = std::thread::scope(|s| {
        let hand = || {
            let mut mine = vec![];
            loop {
                let n = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                let Some(c) = cases.get(n) else { return mine };
                let honest = if c.merged { &h.merged } else { &h.plans };
                let mut p = honest.clone_plans();
                let at = (c.plant)(&mut p);
                assert!(!alike(&p, honest), "{}: planted nothing", c.what);
                let as_before = launched(&p) == launched(honest);
                // The planner's hints are of the faulty plan too: a stale one would be refused, and
                // not the fault.
                let d = &mut p.deployment;
                if !c.old_hints {
                    d.plans[at.0].hints = pieces(&d.plans[at.0], &d.contracts);
                }
                let planted = unit(&p, at);
                if !c.merged {
                    p = joined(p, h.merging);
                }
                let said = judged(h, &p);
                let found = said.place(h).map_or("no unit".into(), |(q, u)| match u {
                    Some(u) => unit(&p, (q, u)),
                    None => format!("{:?}, no unit", p.plans[q].role),
                });
                eprintln!(
                    "WRONG {} | {} | planted in {} | {} | at {found} | {said:?}",
                    c.group,
                    c.what,
                    planted,
                    said.cause()
                );
                mine.push((n, (said, as_before)));
            }
        };
        let hands: Vec<_> = (0..8).map(|_| s.spawn(hand)).collect();
        hands
            .into_iter()
            .flat_map(|h| h.join().expect("a hand"))
            .collect()
    });
    all.sort_by_key(|(n, _)| *n);
    all.into_iter().map(|(_, said)| said).collect()
}

/// Each case is refused, and for its reason.
pub fn all_refused(h: &Honest, cases: &[Case]) {
    assert_eq!(*h.said(), Said::Accepted);
    let (said, as_before): (Vec<Said>, Vec<bool>) = told(h, cases).into_iter().unzip();
    let missed: Vec<_> = said
        .into_iter()
        .zip(cases)
        .filter(|(said, c)| *said == Said::Accepted || !said.cause().contains(c.why))
        .map(|(said, c)| {
            format!(
                "{} {}: {}, and not {}",
                c.group,
                c.what,
                said.cause(),
                c.why
            )
        })
        .collect();
    assert!(missed.is_empty(), "{missed:#?}");
    assert!(!cases.is_empty(), "nothing was asked");
    let count = |of: &dyn Fn(&Case, bool) -> bool| {
        let all = cases.iter().zip(&as_before);
        all.filter(|(c, same)| of(c, **same)).count()
    };
    let mut all = h.tally.lock().expect("no test failed in between");
    all.faults += count(&|c, _| !c.harmless);
    all.harmless += count(&|c, _| c.harmless);
    all.launches_as_before += count(&|c, same| !c.harmless && same);
    all.equal_number += count(&|c, same| !c.harmless && !same && c.equal_number);
    let Tally {
        faults,
        harmless,
        launches_as_before,
        equal_number,
    } = *all;
    eprintln!("WRONG so far {faults} of {faults} faults refused, each for its own reason; {harmless} exchanges that change no result, refused by the missing program alone");
    eprintln!("WRONG so far, of the {faults} faults: {launches_as_before} leave every launch as it was, {equal_number} take a number from another rank that has the same one, {} would give a launch other numbers", faults - launches_as_before - equal_number);
}

/// A fault in the merged plans, by hand.
pub fn by_hand(
    of: (&'static str, &'static str),
    what: &'static str,
    plant: impl Fn(&mut Plans, usize, usize) + Send + Sync + 'static,
) -> Case {
    let mut c = case(of, what, move |p| {
        let q = serving(p)[0];
        let u = in_the_middle(p, q);
        plant(p, q, u);
        (q, u)
    });
    c.merged = true;
    c
}

/// The parts of a merged unit.
pub fn parts(p: &mut Plans, q: usize, u: usize) -> &mut Vec<UnitPartWire> {
    let c = p.deployment.plans[q].units[u].contract.0 as usize;
    let join = p.origins[c].as_mut().and_then(|o| o.join.as_mut());
    &mut join.expect("a merged unit").parts
}

/// A merged unit from the middle of a step: from one layer's attention to the next one's store.
pub fn in_the_middle(p: &Plans, q: usize) -> usize {
    let has = |u: &usize| {
        let c = p.deployment.plans[q].units[*u].contract.0 as usize;
        let join = p.origins[c].as_ref().and_then(|o| o.join.as_ref());
        join.is_some_and(|j| j.parts.len() > 10)
    };
    let all: Vec<_> = (0..p.deployment.plans[q].units.len()).filter(has).collect();
    all[all.len() / 2]
}

/// The nodes of ranks [`RANK`] and [`OTHER`] of an operator `op` in the unit that takes a value of
/// each rank from inside. The first sum of a layer takes one that all ranks have together, so for a
/// sum it is the second.
pub fn two_nodes(p: &Plans, (q, u): At, op: &str) -> (usize, usize) {
    let c = contract(p, q, u);
    let is = |n: &usize| {
        let b = &c.body[*n];
        let mut args = b.args.iter().map(|a| matches!(a, OperandWire::Body(_)));
        let inside = if op == ops::ADD {
            b.args.len() == 2 && args.all(|x| x)
        } else {
            args.any(|x| x)
        };
        inside && p.deployment.policy.ops[b.op as usize].id == op
    };
    let all: Vec<_> = (0..c.body.len()).filter(is).take(8).collect();
    assert_eq!(all.len(), 8, "{op}: a node a rank");
    (all[RANK as usize], all[OTHER as usize])
}

/// A node of one rank takes what the next rank computed inside the unit.
pub fn hands_on(op: &'static str) -> Case {
    let c = by_hand(("i", OTHER_NODE), op, move |p, q, u| {
        let (one, two) = two_nodes(p, (q, u), op);
        let c = own(p, q, u);
        let from = c.body[two].args.clone();
        for (a, b) in c.body[one].args.iter_mut().zip(from) {
            if matches!(b, OperandWire::Body(_)) {
                *a = b;
            }
        }
    });
    // Of the norm and of the sum every rank has the same numbers; of the gate each has its own
    // part.
    Case {
        equal_number: op != ops::GATED_SILU,
        ..c
    }
}

/// (j): the joined declaration of a merged unit against its parts, whatever kernels they are of.
pub fn of_a_joined_unit() -> Vec<Case> {
    vec![
        by_hand(("j", READS_INSIDE), "a part is left out", |p, q, u| {
            parts(p, q, u).remove(3);
        }),
        by_hand(
            ("j", OTHER_LAUNCH),
            "the last part is left out",
            |p, q, u| {
                parts(p, q, u).pop();
            },
        ),
        by_hand(
            ("j", OTHER_LAUNCH),
            "the launch names a pointer once more",
            |p, q, u| {
                let args = &mut own(p, q, u).events[0].launches[0].args;
                args.push(args[0].clone());
            },
        ),
        by_hand(
            ("j", NOT_PASSED),
            "the launch leaves a pointer out that it has once",
            |p, q, u| {
                let args = &mut own(p, q, u).events[0].launches[0].args;
                // Several tables of a step lie in one buffer, so it is the buffer that counts.
                let of = |a: &ArgWire| match a {
                    ArgWire::Ptr { buffer, .. } => Some(*buffer),
                    _ => None,
                };
                let once = |i: &usize| args.iter().filter(|a| of(a) == of(&args[*i])).count() == 1;
                let at = (0..args.len()).find(once).expect("one");
                args.remove(at);
            },
        ),
        by_hand(
            ("j", NO_PROGRAM),
            "the launch is of another merged unit's program",
            |p, q, u| {
                // A step may have one merged unit alone, so it is one of the table.
                let l = &mut own(p, q, u).events[0].launches[0];
                let hex = |d: &[u8]| d.iter().map(|b| format!("{b:02x}")).collect::<String>();
                let mine = hex(&l.digest);
                let other = PROGRAM_DIGESTS.iter().find(|(_, d)| *d != mine);
                let other = other.expect("another program").1;
                let byte = |i| u8::from_str_radix(&other[i..i + 2], 16).expect("hex");
                l.digest = (0..other.len()).step_by(2).map(byte).collect();
            },
        ),
    ]
}

/// The words that `c` reads of a table, where its views and its facts say so, in other buffers.
/// [`renamed`] leaves them: a lie about a table is whole with both.
pub fn words_renamed(c: &mut ContractWire, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    each_word(c, &mut |w| w.buffer = to(w.buffer));
}

/// Each word of a table that `c` reads, in its views and its facts.
pub fn each_word(c: &mut ContractWire, change: &mut dyn FnMut(&mut WordWire)) {
    let mut views: Vec<&mut ViewWire> = vec![];
    let mut all = vec![&mut c.items];
    views.extend(c.inputs.iter_mut().map(|i| &mut i.view));
    views.extend(c.outputs.iter_mut().map(|o| &mut o.view));
    for e in &mut c.events {
        views.extend(e.reads.iter_mut().chain(&mut e.writes));
        for a in e.int_pre.iter_mut().chain(&mut e.int_post) {
            match a {
                AssertWire::Stores { view, .. } => views.push(view),
                AssertWire::AllHold {
                    guards,
                    conclusion: last,
                    ..
                }
                | AssertWire::Distinct {
                    guards,
                    value: last,
                    ..
                } => all.extend(guards.iter_mut().chain([last])),
                AssertWire::Apart { .. } => {}
            }
        }
    }
    for v in views {
        all.extend(&mut v.guards);
        let cells = v.cells.iter_mut().chain(&mut v.write_units);
        all.extend(cells.map(|c| &mut c.offset));
    }
    let words = all.into_iter().flat_map(|a| &mut a.words);
    words.for_each(|(_, w)| change(w));
}

/// The buffer of `rank` for a region of the model: a head's pages, or the states of a layer.
pub fn kept(p: &Plans, q: usize, region: u64, rank: u64) -> BufferIxWire {
    let mut homes = p.plans[q].homes.iter();
    let of = homes.find(|(r, h, _)| *r == rank && *h == Home::Pool(region));
    of.unwrap_or_else(|| panic!("rank {rank} has nothing of region {region}"))
        .2
}

/// The units of plan `q` that compute the operator `id` and touch `buffer`.
pub fn units(p: &Plans, q: usize, id: &str, buffer: BufferIxWire) -> Vec<usize> {
    let is = |u: &usize| {
        let c = contract(p, q, *u);
        let views = c
            .events
            .iter()
            .flat_map(|e| e.reads.iter().chain(&e.writes));
        c.body
            .iter()
            .any(|b| p.deployment.policy.ops[b.op as usize].id == id)
            && views.flat_map(|v| &v.cells).any(|c| c.buffer == buffer)
    };
    (0..p.deployment.plans[q].units.len()).filter(is).collect()
}

/// The units of plan `q` that write `buffer`.
pub fn writers(p: &Plans, q: usize, buffer: BufferIxWire) -> Vec<usize> {
    let is = |u: &usize| {
        let mut views = contract(p, q, *u).events.iter().flat_map(|e| &e.writes);
        views.any(|v| v.cells.iter().any(|c| c.buffer == buffer))
    };
    (0..p.deployment.plans[q].units.len()).filter(is).collect()
}

/// Unit `u` with its buffers renamed, in the contract, the launch and the places of its kernel.
pub fn moved(p: &mut Plans, q: usize, u: usize, to: &dyn Fn(BufferIxWire) -> BufferIxWire) {
    renamed(own(p, q, u), to);
    let c = p.deployment.contracts.last_mut().expect("the unit's own");
    words_renamed(c, to);
    let origin = p.origins.last_mut().expect("the unit's own");
    let places = &mut origin.as_mut().expect("a kernel").places;
    places.iter_mut().for_each(|x| x.buffer = to(x.buffer));
}

/// The honest hints stay where the planner finds none for the faulty plan.
pub fn with_old_hints(c: Case) -> Case {
    Case {
        old_hints: true,
        ..c
    }
}

/// (t), (e): what the ranks make in one unit of a step and what it joins: a node of rank [`RANK`]
/// of the operator `id`, and that of [`OTHER`], take each other's arguments.
pub fn crosswise(id: &'static str, what: &'static str) -> Case {
    case(("t", OTHER_NODE), what, move |p| {
        let q = serving(p)[0];
        let is = |p: &Plans, b: &BodyNodeWire| p.deployment.policy.ops[b.op as usize].id == id;
        let units = 0..p.deployment.plans[q].units.len();
        let has: Vec<_> = units
            .filter(|u| contract(p, q, *u).body.iter().filter(|b| is(p, b)).count() >= 8)
            .collect();
        let u = has[has.len() / 2];
        let mut all: Vec<_> = (0..contract(p, q, u).body.len()).collect();
        all.retain(|n| is(p, &contract(p, q, u).body[*n]));
        let each = all.len() / 8;
        let (a, b) = (all[RANK as usize * each], all[OTHER as usize * each]);
        let c = own(p, q, u);
        let (x, y) = (c.body[a].args.clone(), c.body[b].args.clone());
        assert_ne!(x, y, "{id}: the two ranks have the same arguments");
        (c.body[a].args, c.body[b].args) = (y, x);
        (q, u)
    })
}

/// How the certificate has the ranks compute a value.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Made {
    /// Each its part.
    Parts,
    /// Each all of it.
    Copies,
    /// One value, given to all: made once, or joined of the ranks' parts of a sum.
    Once,
}

/// Of each operator the values that every rank has in a buffer of its own and that a later unit
/// reads: one from the middle of the step.
pub fn kept_by_all(p: &Plans) -> Vec<(u64, String, Made)> {
    let q = serving(p)[0];
    let g = &p.deployment.reference_graph;
    let mut by: std::collections::BTreeMap<(String, u8), Vec<(u64, Made)>> = Default::default();
    for (n, node) in g.nodes.iter().enumerate() {
        let id = p.deployment.policy.ops[node.op as usize].id.clone();
        let homes = &p.plans[q].homes;
        let on = |r| {
            homes
                .iter()
                .any(|(s, h, _)| *s == r && matches!(h, Home::Value(m, _) if *m == n as u64))
        };
        if node.inputs.is_empty() || !(0..8).all(on) || !is_read(p, q, n as u64) {
            continue;
        }
        let made = match p.deployment.cert[n] {
            RewriteWire::Partition {
                axis: AxisWire::Output,
                ..
            } => Made::Parts,
            // Each rank has its part of a sum, and what lies in a buffer is the sum, given to all.
            RewriteWire::Partition { .. } => Made::Once,
            RewriteWire::Replicate { .. } => Made::Copies,
            _ => Made::Once,
        };
        by.entry((id, made as u8))
            .or_default()
            .push((n as u64, made));
    }
    let middle = |((id, _), all): ((String, u8), Vec<(u64, Made)>)| {
        let (n, made) = all[all.len() / 2];
        (n, id, made)
    };
    by.into_iter().map(middle).collect()
}

/// Whether a unit of plan `q` reads rank [`RANK`]'s value of `n` and another one the next rank's.
fn is_read(p: &Plans, q: usize, n: u64) -> bool {
    let of = |rank| {
        let homes = p.plans[q].homes.iter();
        homes
            .filter(move |(r, h, _)| *r == rank && matches!(h, Home::Value(m, _) if *m == n))
            .map(|h| h.2)
            .collect::<Vec<_>>()
    };
    let (one, two) = (of(RANK), of(OTHER));
    let reads = |all: &[BufferIxWire]| {
        (0..p.deployment.plans[q].units.len()).any(|u| {
            contract(p, q, u)
                .inputs
                .iter()
                .any(|i| all.contains(&i.view.cells[0].buffer))
        })
    };
    reads(&one) && reads(&two)
}

/// (v): a unit takes the next rank's buffer of a value.
pub fn takes_the_next(n: u64, id: &str, made: Made) -> Case {
    let why = if made == Made::Once {
        ONE_BUFFER
    } else {
        NOT_THERE
    };
    let what = format!("node {n} ({id}, {made:?}): a rank takes it from the next rank's buffer");
    Case {
        equal_number: made != Made::Parts,
        ..case(("v", why), what, move |p| {
            let q = serving(p)[0];
            let ((u, a), (_, b)) = (reader(p, q, n, RANK), reader(p, q, n, OTHER));
            moved(p, q, u, &instead(a, b));
            (q, u)
        })
    }
}

/// The joins of a serving step: of each kernel, in a unit from the middle of the step, the nodes
/// that take one value from each of eight ranks, or from the two attentions of a chip.
pub fn joins(p: &Plans) -> Vec<(String, usize, usize)> {
    let q = serving(p)[0];
    let mut units: std::collections::BTreeMap<&str, Vec<usize>> = Default::default();
    for (u, unit) in p.deployment.plans[q].units.iter().enumerate() {
        if let Some(o) = &p.origins[unit.contract.0 as usize] {
            units.entry(&o.name).or_default().push(u);
        }
    }
    let mut out = vec![];
    for (name, all) in units {
        let u = all[all.len() / 2];
        let body = &contract(p, q, u).body;
        let mut seen = vec![];
        for (n, b) in body.iter().enumerate() {
            let inside = b.args.iter().all(|a| matches!(a, OperandWire::Body(_)));
            let of_two = b.args.len() == 2 && p.deployment.policy.ops[b.op as usize].id == CONCAT;
            // Of the eight chips' joins of two the first is enough.
            if inside && (b.args.len() == 8 || of_two && !seen.contains(&b.op)) {
                seen.push(b.op);
                out.push((name.to_string(), u, n));
            }
        }
    }
    out
}

/// (n): a join takes two of its parts in each other's place, or one twice and another never.
pub fn of_the_join(name: &str, u: usize, n: usize, twice: bool) -> Case {
    let how = if twice {
        "one part twice"
    } else {
        "two parts exchanged"
    };
    case(
        ("n", OTHER_NODE),
        format!("{name}, the join at {n}: {how}"),
        move |p| {
            let q = serving(p)[0];
            let args = &mut own(p, q, u).body[n].args;
            let (a, b) = if args.len() == 8 {
                (RANK as usize, OTHER as usize)
            } else {
                (0, 1)
            };
            assert_ne!(args[a], args[b]);
            if twice {
                args[b] = args[a].clone();
            } else {
                args.swap(a, b);
            }
            (q, u)
        },
    )
}
