//! **Merges neighbouring units of a plan into one**, for a device where each launch is a call of
//! one compiled program and a call costs the host more than most operators cost the device
//! (`docs/designs/compiled-steps.md`). A pass over finished plans: plain data in, plain data out.
//! Untrusted: the plan verifier judges what comes out, as it judges any plan.
//!
//! A merged unit has one contract, one event and one launch. Its body is the bodies of its parts,
//! one after the other. What a part reads of its own item that an earlier part made, it takes from
//! the body, and no longer from memory. A value that nothing outside the unit reads is stored
//! nowhere: its output and its buffer leave the plan. Where a unit may hold several layers
//! ([`Merging`]), an attention takes the rows of its request that the unit makes from the body too,
//! behind those that the pages had before the step.
//!
//! The pass takes unit after unit into the current one, in the plan's order, until one may not go
//! in ([`NotMerged`]). The units of a stream keep their order, so with one stream a unit ends
//! there. Whether a unit may go in depends on the units before it in the same one alone, and a
//! longer unit has every cut of a shorter one, so this gives the fewest units.
//!
//! **Several ranks on one device** each have a stream. A unit that may not go in ends its rank's
//! stretch alone: the other ranks' units go on, as far as they need nothing of what waits. So one
//! unit takes the same stretch of all ranks, and the joins between them. Every unit of such a
//! device then goes on one stream, in the new order.
//!
//! How several launches become one is not said here: whoever calls [`merge`] hands that over
//! ([`JoinLaunches`]).
mod buffers;
mod join;
mod own_rows;

use crate::plan::frame::Home;
use crate::plan::{PlanOut, PlanRole, Plans};
use buffers::{each_buffer_of_fact, named, plan_frame, stored_in, Lies, Storage};
use coral_plan_schema::data::{
    AssertWire, BodyNodeWire, ContractWire, DeploymentWire, DeviceKindWire, FrameWire, LaunchWire,
    NodeIdWire, OpKindWire, OperandWire, OutputWire, PlanWire, SrcWire, UnitWire,
};
use coral_plan_schema::ids::{BufferIxWire, ContractIxWire, StreamIxWire, UnitIxWire};
use coral_plan_schema::origin::{DeclarationOriginWire, JoinOriginWire, UnitPartWire};
use coral_plan_schema::contract_form::{as_one_launch, with_digest};
use coral_plan_schema::pieces::pieces;
use coral_plan_schema::place::PlaceError;
use join::Joined;
use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroU32;

/// Gives one launch for the launches of the units that become one, in their order: a call of one
/// program, which is not given the buffers in the second argument, since these are inside it. Its
/// digest is the program's, which is known once the merged contract is, so it may be empty until
/// then.
pub type JoinLaunches<'a> = &'a dyn Fn(&[LaunchWire], &BTreeSet<BufferIxWire>) -> LaunchWire;

/// **How far the units of a plan are merged**: a setting of the target's planner, which may have
/// one for each step size ([`merge`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Merging {
    /// Not at all.
    Off,
    /// A unit that stores the keys and values of so many layers in pages, and ends where the next
    /// one attends to the last of them. With one layer it goes from the attention of a layer to the
    /// store of the next; with more, the attentions between take the rows that the unit makes from
    /// its body (`OperandWire::Extended`). A layer that stores no pages counts for none.
    Layers(NonZeroU32),
    /// A whole step: every attention does so.
    WholeStep,
}

impl Merging {
    /// One layer a unit: every attention reads the pages alone.
    pub const ONE_LAYER: Merging = Merging::Layers(NonZeroU32::MIN);

    /// Whether a unit that has gone on past the stores of `layers` layers may go on past one more.
    fn goes_past(self, layers: usize) -> bool {
        match self {
            Merging::Off => false,
            Merging::Layers(n) => layers + 1 < n.get() as usize,
            Merging::WholeStep => true,
        }
    }
}

/// How far the units of each plan are merged, by what the plan is for.
pub type HowFar<'a> = &'a dyn Fn(&PlanRole) -> Merging;

/// **A step of answers is one program**, a [`HowFar`]: a serving plan with as many rows as requests
/// gives each request one token, and is merged whole. Every other plan has a unit a layer: the
/// steps that take prompts, and those that load or copy.
#[must_use]
pub fn answers_whole(role: &PlanRole) -> Merging {
    match role {
        PlanRole::Serving(b) if b.tokens == b.requests => Merging::WholeStep,
        _ => Merging::ONE_LAYER,
    }
}

/// Why a read of rows that the unit has stored cannot become an operand of the unit's own rows
/// ([`Merging`]).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotExtended {
    /// The unit's items are not the rows of the step, each once and in order.
    Items,
    /// No pin says whose row an item is, by the first row of each request.
    NoPin,
    /// Its members are not positions of the item's request up to its own: each one from the first
    /// or from a window's first on, or the last ones of the blocks closed so far. A group of rows
    /// that see each other is none of these.
    Members,
    /// It reads through a window, the step may have more rows than the window has positions, and
    /// the part has no fact that names the word for how many members there were before the step.
    PastWindow,
    /// It reads by blocks, and the part has no fact that names the word for how many of them were
    /// closed before the step.
    NoCount,
    /// The unit did not compute what is stored there, each row by its own item, or stored it under
    /// another name.
    Store,
    /// It is a copy of another port's value. A whole step has nodes that do not rest on that value,
    /// which no contract may.
    Mirror,
}

/// Why a unit could not be taken into the one before it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum NotMerged {
    /// One of the two is no program: a copy between host and device, the host's own work, a
    /// collective between devices, or a kernel of several launches.
    NotOneProgram,
    /// They run on two devices.
    OtherDevice,
    /// They have two lists of items, as the rows of a step and those of them that give an output. A
    /// contract has one list.
    OtherItems,
    /// It reads this buffer, which a unit before it has just stored, and reads more there than the
    /// value of its own item: the keys and values of other rows, or a table. A contract reads its
    /// ports and tables as memory was before the unit, so it would miss what the unit stored.
    ReadsStored(BufferIxWire),
    /// The same where the unit might go on past the store, of a read that cannot go on with the
    /// unit's own rows, and why.
    NotExtended(BufferIxWire, NotExtended),
    /// It stores into this buffer, and a unit before it has just done so too, though not a byte of
    /// it need be the same: the rule of a merged unit's contract goes by whole buffers (`may_join`,
    /// `plan/devices/src/declared/joined.rs`). What lies in one region of a page, as the codes and
    /// the scales of a row, is for one kernel to store.
    StoredTwice(BufferIxWire),
    /// It stores into this buffer, and a unit before it goes by a whole number there, asks for a
    /// fact about one or leaves one. A merged unit reads its numbers as memory was before it, and a
    /// fact that it leaves would be of a number that is no longer there.
    StoresNumber(BufferIxWire),
    /// It asks for a fact about whole numbers that a unit before it leaves in other words. A
    /// contract asks for its facts before it runs; one that a part leaves word for word is not
    /// asked for any more.
    AsksFact,
    /// The kernel of one of the two has an operand of the unit's own rows itself
    /// (`OperandWire::Extended`). Such a unit stays as it is: no rule here says what its port shows
    /// once another unit's outputs are inside.
    Extended,
}

/// Plans with their neighbouring units merged, and how they came about.
pub struct Merged {
    /// The plans. The origin of a merged contract is its parts, each with its own; none if a part
    /// has none. No launch of one has a digest but what [`JoinLaunches`] gave it.
    pub plans: Plans,
    /// How each plan came about, in plan order.
    pub how: Vec<PlanMerged>,
}

/// How one plan came about from the old one.
pub struct PlanMerged {
    /// For each unit of the old plan the unit of the new one that it is in. Those of one new unit
    /// went in in their order.
    pub now_in: Vec<usize>,
    /// The first of the old plan's units in each new one but the first, and why it did not go into
    /// the one before.
    pub cuts: Vec<(usize, NotMerged)>,
    /// The number that each of the old buffers has now. `None`: it left the plan.
    pub buffers: Vec<Option<BufferIxWire>>,
}

/// **`plans` with neighbouring units merged**, each as `far` as said, their launches by `join`. A
/// plan of which nothing can be merged stays as it is, but for the numbers of its contracts.
///
/// # Errors
/// A contract of the plans names a buffer that its plan has not.
pub fn merge(plans: Plans, far: HowFar<'_>, join: JoinLaunches<'_>) -> Result<Merged, PlaceError> {
    let lasting = lasting(&plans.plans);
    let Plans {
        deployment,
        origins,
        plans: mut told,
        ..
    } = plans;
    let DeploymentWire {
        contracts: old,
        plans: old_plans,
        ..
    } = &deployment;
    let programs = old
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
        .map(|l| l.kernel + 1);
    let mut out = Gathered {
        old,
        origins: &origins,
        contracts: vec![],
        new_origins: vec![],
        next_program: programs.max().unwrap_or(0),
        join,
    };
    let (mut merged, mut how) = (vec![], vec![]);
    for (plan, told) in old_plans.iter().zip(&mut told) {
        let lies = Lies::of(plan, old);
        let (runs, cuts) = runs(plan, &deployment, &lies, far(&told.role));
        let one = one_plan(plan, &runs, lasting, &deployment, lies, &mut out)?;
        let mut now_in = vec![0; plan.units.len()];
        for (r, run) in runs.iter().enumerate() {
            run.units.iter().for_each(|u| now_in[*u] = r);
        }
        told_anew(told, &one.numbers, plan, old, &runs);
        merged.push(one.plan);
        how.push(PlanMerged {
            now_in,
            cuts,
            buffers: one.numbers,
        });
    }
    let (contracts, new_origins) = (out.contracts, out.new_origins);
    let deployment = DeploymentWire {
        contracts,
        plans: merged,
        ..deployment
    };
    Ok(Merged {
        plans: Plans {
            deployment,
            origins: new_origins,
            plans: told,
            ..plans
        },
        how,
    })
}

/// Why there are no plans of programs.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum NoPrograms {
    /// A contract was not placed.
    Place(PlaceError),
    /// The target has no program for the merged unit `unit` of plan `plan`, which takes in so many
    /// units.
    Unknown {
        /// The plan.
        plan: usize,
        /// The unit, by its number in the merged plan.
        unit: usize,
        /// How many units it takes in.
        parts: usize,
    },
}

/// **`plans` with neighbouring units merged, each merged unit with the code of its program.**
/// `far` says how far; `digest_of` gives the digest for the parts of a unit in a plan with so many
/// buffers.
///
/// # Errors
/// A unit without a program.
pub fn in_programs(
    plans: Plans,
    far: HowFar<'_>,
    digest_of: &dyn Fn(&JoinOriginWire, u64) -> Option<[u8; 32]>,
) -> Result<Plans, NoPrograms> {
    let one = |all: &[LaunchWire], inside: &BTreeSet<BufferIxWire>| {
        as_one_launch(all, inside).unwrap_or_else(|| all[0].clone())
    };
    let mut now = merge(plans, far, &one).map_err(NoPrograms::Place)?.plans;
    let (d, origins) = (&mut now.deployment, &now.origins);
    for (p, plan) in d.plans.iter().enumerate() {
        let buffers = plan.frame.buffers.len() as u64;
        for (u, unit) in plan.units.iter().enumerate() {
            let at = unit.contract.0 as usize;
            let k = &mut d.contracts[at];
            let launches = || k.events.iter().flat_map(|e| &e.launches);
            if launches().any(|l| !l.digest.is_empty()) || launches().next().is_none() {
                continue;
            }
            let join = origins[at].as_ref().and_then(|o| o.join.as_ref());
            let digest = join.and_then(|j| digest_of(j, buffers));
            let Some(digest) = digest else {
                return Err(NoPrograms::Unknown {
                    plan: p,
                    unit: u,
                    parts: join.map_or(0, |j| j.parts.len()),
                });
            };
            with_digest(k, &digest);
        }
    }
    Ok(now)
}

/// Units that become one.
struct Run {
    /// Which units of the plan, in order. At least one.
    units: Vec<usize>,
    /// What they are together, if they are programs.
    joined: Option<Joined>,
}

/// The contracts of the new plans, as they are made.
struct Gathered<'a> {
    old: &'a [ContractWire],
    origins: &'a [Option<DeclarationOriginWire>],
    contracts: Vec<ContractWire>,
    new_origins: Vec<Option<DeclarationOriginWire>>,
    /// The kernel number of the next merged unit: behind those of all kernels.
    next_program: u64,
    join: JoinLaunches<'a>,
}

impl Gathered<'_> {
    fn push(
        &mut self,
        contract: ContractWire,
        origin: Option<DeclarationOriginWire>,
    ) -> ContractIxWire {
        self.contracts.push(contract);
        self.new_origins.push(origin);
        ContractIxWire(self.contracts.len() as u64 - 1)
    }

    /// The origin of contract `at` of the old plans, with its buffers' new numbers.
    fn origin(&self, at: ContractIxWire, storage: &Storage) -> Option<DeclarationOriginWire> {
        let mut origin = self.origins.get(at.0 as usize).cloned().flatten()?;
        for place in &mut origin.places {
            storage.number(&mut place.buffer);
        }
        Some(origin)
    }
}

impl Gathered<'_> {
    /// The origin of the units `units` of `plan` as one: each part with its contract and its
    /// origin, by the buffers of `before`. `None` if a part has none.
    fn join_origin(
        &self,
        plan: &PlanWire,
        units: &[usize],
        (storage, was): &(Storage, FrameWire),
    ) -> Result<Option<DeclarationOriginWire>, PlaceError> {
        let mut parts = vec![];
        for unit in units.iter().map(|u| &plan.units[*u]) {
            let Some(origin) = self.origin(unit.contract, storage) else {
                return Ok(None);
            };
            let contract = self.old[unit.contract.0 as usize].clone();
            let (contract, _) = storage.placed(contract, unit.binding.clone())?;
            parts.push(UnitPartWire { contract, origin });
        }
        Ok(Some(DeclarationOriginWire {
            name: String::new(),
            variant: 0,
            sizes: vec![],
            places: vec![],
            params: vec![],
            ops: vec![],
            codecs: vec![],
            rank_devices: vec![],
            states_values: true,
            join: Some(JoinOriginWire {
                was: was.clone(),
                parts,
            }),
        }))
    }
}

/// How many of the first buffers outlive a step: those that hold the same in every plan. Every plan
/// numbers them first and alike ([`crate::plan::frame::Frame::with_tables`]). With one plan alone
/// nobody can tell, and all of them count.
fn lasting(told: &[PlanOut]) -> u64 {
    let held = |p: &PlanOut| -> BTreeMap<u64, BTreeSet<(u64, Home)>> {
        let mut all: BTreeMap<u64, BTreeSet<_>> = BTreeMap::new();
        for (rank, home, b) in &p.homes {
            all.entry(b.0).or_default().insert((*rank, home.clone()));
        }
        all
    };
    let all: Vec<_> = told.iter().map(held).collect();
    let Some((first, rest)) = all.split_first() else {
        return 0;
    };
    let same = |b: &u64| {
        first.contains_key(b) && !rest.is_empty() && rest.iter().all(|p| p.get(b) == first.get(b))
    };
    if rest.is_empty() {
        return u64::MAX;
    }
    (0..).take_while(same).count() as u64
}

/// What a unit needs in front of it.
struct Needs {
    stream: u64,
    /// The units that it waits for or takes facts from.
    units: BTreeSet<usize>,
    /// The buffers that it names, and those of them that it writes.
    named: BTreeSet<BufferIxWire>,
    writes: BTreeSet<BufferIxWire>,
}

impl Needs {
    fn of(unit: &UnitWire, k: &ContractWire) -> Needs {
        let facts = unit.int_srcs.iter().flat_map(|e| &e.srcs);
        let facts = facts.filter_map(|s| match s {
            SrcWire::Post { unit, .. } => Some(*unit as usize),
            _ => None,
        });
        let writes = k.events.iter().flat_map(|e| &e.writes);
        Needs {
            stream: unit.stream.0,
            units: unit
                .waits
                .iter()
                .map(|w| w.0 as usize)
                .chain(facts)
                .collect(),
            named: named(k, &unit.binding),
            writes: writes.flat_map(stored_in).collect(),
        }
    }
}

/// The units that were passed over: what comes after them may not need them.
#[derive(Default)]
struct Waiting {
    streams: BTreeSet<u64>,
    units: BTreeSet<usize>,
    named: BTreeSet<BufferIxWire>,
    writes: BTreeSet<BufferIxWire>,
}

impl Waiting {
    fn add(&mut self, at: usize, n: &Needs) {
        self.streams.insert(n.stream);
        self.units.insert(at);
        self.named.extend(&n.named);
        self.writes.extend(&n.writes);
    }

    /// A unit that needs `n` may run before all that wait here.
    fn lets_past(&self, n: &Needs, lies: &Lies<'_>) -> bool {
        !self.streams.contains(&n.stream)
            && self.units.is_disjoint(&n.units)
            && lies.first_of(&n.writes, &self.named).is_none()
            && lies.first_of(&n.named, &self.writes).is_none()
    }
}

/// The runs of units of `plan` that become one unit each, in order, and the cuts between them. No
/// cuts are told of a plan whose units nobody wants merged.
fn runs(
    plan: &PlanWire,
    d: &DeploymentWire,
    lies: &Lies<'_>,
    far: Merging,
) -> (Vec<Run>, Vec<(usize, NotMerged)>) {
    if far == Merging::Off {
        let alone = |u| Run {
            units: vec![u],
            joined: None,
        };
        return ((0..plan.units.len()).map(alone).collect(), vec![]);
    }
    let on_device = |device: u64| {
        matches!(
            d.devices.get(device as usize).map(|x| &x.kind),
            Some(DeviceKindWire::Device { .. })
        )
    };
    let contract = |u: usize| &d.contracts[plan.units[u].contract.0 as usize];
    let units = || plan.units.iter().enumerate();
    let mut alone: Vec<Option<Joined>> = units()
        .map(|(at, u)| Joined::alone(at, u, contract(at)).filter(|j| on_device(j.device())))
        .collect();
    let needs: Vec<Needs> = units().map(|(at, u)| Needs::of(u, contract(at))).collect();
    let streams = needs
        .iter()
        .map(|n| n.stream)
        .collect::<BTreeSet<_>>()
        .len();
    let mut why = vec![NotMerged::NotOneProgram; plan.units.len()];
    let mut left: Vec<usize> = (0..plan.units.len()).collect();
    let (mut runs, mut cuts): (Vec<Run>, Vec<_>) = (vec![], vec![]);
    while let Some(first) = left.first().copied() {
        // A copy or the host's work that may go now goes first, so that no rank's units wait for
        // another rank's upload.
        let mut waiting = Waiting::default();
        let mut head = first;
        for u in &left {
            if waiting.streams.len() == streams {
                break;
            }
            if alone[*u].is_none() && waiting.lets_past(&needs[*u], lies) {
                head = *u;
                break;
            }
            waiting.add(*u, &needs[*u]);
        }
        if !runs.is_empty() {
            cuts.push((head, why[head]));
        }
        let mut run = Run {
            units: vec![head],
            joined: alone[head].take(),
        };
        left.retain(|u| *u != head);
        if let Some(joined) = &mut run.joined {
            let mut waiting = Waiting::default();
            left.retain(|u| {
                let goes = waiting.streams.len() < streams && waiting.lets_past(&needs[*u], lies);
                if goes {
                    let taken = match &alone[*u] {
                        Some(_) => joined.take(*u, &plan.units[*u], contract(*u), lies, far),
                        None => Err(NotMerged::NotOneProgram),
                    };
                    match taken {
                        Ok(()) => {
                            run.units.push(*u);
                            return false;
                        }
                        Err(cut) => why[*u] = cut,
                    }
                }
                waiting.add(*u, &needs[*u]);
                true
            });
        }
        runs.push(run);
    }
    (runs, cuts)
}

/// One plan after the pass.
struct One {
    plan: PlanWire,
    numbers: Vec<Option<BufferIxWire>>,
}

/// The buffers that one run alone names and that nothing outlives the step in: what stays inside
/// its program. A buffer stays that holds a choice (an operator of discrete results), since a
/// contract has to store each choice.
fn inside(
    plan: &PlanWire,
    runs: &[Run],
    lasting: u64,
    d: &DeploymentWire,
) -> Vec<BTreeSet<BufferIxWire>> {
    // The run that names each buffer; `None`: the plan's facts or two runs do.
    let mut of: BTreeMap<BufferIxWire, Option<usize>> = BTreeMap::new();
    for fact in plan.entry.iter().chain(&plan.exit) {
        each_buffer_of_fact(&mut fact.clone(), &mut |b| {
            of.insert(*b, None);
        });
    }
    for (r, run) in runs.iter().enumerate() {
        for u in run.units.iter().map(|u| &plan.units[*u]) {
            for b in named(&d.contracts[u.contract.0 as usize], &u.binding) {
                let had = of.entry(b).or_insert(Some(r));
                if *had != Some(r) {
                    *had = None;
                }
            }
        }
    }
    let kept: Vec<BTreeSet<BufferIxWire>> = runs
        .iter()
        .map(|run| {
            let joined = run.joined.as_ref();
            joined.map_or_else(BTreeSet::new, |j| j.choices(&|op| discrete(d, op)))
        })
        .collect();
    let mut all: Vec<BTreeSet<BufferIxWire>> = runs.iter().map(|_| BTreeSet::new()).collect();
    for (b, run) in of {
        let Some(r) = run.filter(|r| b.0 >= lasting && runs[*r].units.len() > 1) else {
            continue;
        };
        let joined = runs[r].joined.as_ref();
        if joined.is_some_and(|j| j.stores(b)) && !kept[r].contains(&b) {
            all[r].insert(b);
        }
    }
    all
}

/// Whether an operator gives a choice.
fn discrete(d: &DeploymentWire, op: u64) -> bool {
    let kind = d.reference_graph.kinds.get(op as usize);
    matches!(kind, Some(OpKindWire::Discrete))
}

/// The run that alone reads each node from memory; `None`: two do, or the plan's facts at its end
/// name it.
fn readers<'a>(plan: &'a PlanWire, runs: &[Run]) -> BTreeMap<&'a NodeIdWire, Option<usize>> {
    let mut all: BTreeMap<_, Option<usize>> = BTreeMap::new();
    for fact in &plan.exit {
        if let AssertWire::Stores { target, .. } = fact {
            all.insert(&target.node, None);
        }
    }
    for (r, run) in runs.iter().enumerate() {
        let units = run.units.iter().map(|u| &plan.units[*u]);
        for t in units.flat_map(|u| &u.binding.inputs) {
            let had = all.entry(&t.node).or_insert(Some(r));
            if *had != Some(r) {
                *had = None;
            }
        }
    }
    all
}

fn one_plan(
    plan: &PlanWire,
    runs: &[Run],
    lasting: u64,
    d: &DeploymentWire,
    lies: Lies<'_>,
    out: &mut Gathered<'_>,
) -> Result<One, PlaceError> {
    let changes = runs.iter().any(|r| r.units.len() > 1);
    let inside = inside(plan, runs, lasting, d);
    let readers = readers(plan, runs);
    let gone: BTreeSet<BufferIxWire> = inside.iter().flatten().copied().collect();
    let storage = if changes {
        Storage::of(plan, lies, &gone)
    } else {
        Storage::as_it_is(plan)
    };
    let before = storage.before(plan);
    // Every unit of one device goes on one stream if some run has parts of several.
    let mixed = runs.iter().any(|r| {
        let mut streams = r.units.iter().map(|u| plan.units[*u].stream);
        let first = streams.next();
        streams.any(|s| Some(s) != first)
    });
    let streams = Streams::of(plan, &d.contracts, mixed);
    let mut now_at = vec![0; plan.units.len()];
    let mut posts: BTreeMap<(u64, u64, u64), u64> = BTreeMap::new();
    let mut had: BTreeMap<u64, ContractIxWire> = BTreeMap::new();
    let mut units: Vec<UnitWire> = vec![];
    for (r, run) in runs.iter().enumerate() {
        run.units.iter().for_each(|u| now_at[*u] = r);
        let first = &plan.units[run.units[0]];
        let mut unit = match &run.joined {
            Some(joined) if run.units.len() > 1 => {
                let shown = |body: &[BodyNodeWire], o: &OutputWire, node: &NodeIdWire| {
                    let choice = matches!(o.source, OperandWire::Body(b) if discrete(d, body[b as usize].op));
                    choice || readers.get(node).is_some_and(|by| *by != Some(r))
                };
                let (contract, binding, srcs) =
                    joined.finish(&inside[r], &shown, &mut posts, out.join);
                let (mut contract, binding) = storage.placed(contract, binding)?;
                for launch in contract.events.iter_mut().flat_map(|e| &mut e.launches) {
                    launch.kernel = out.next_program;
                }
                out.next_program += 1;
                let of_parts = out.join_origin(plan, &run.units, &before)?;
                UnitWire {
                    contract: out.push(contract, of_parts),
                    binding,
                    stream: first.stream,
                    waits: vec![],
                    int_srcs: vec![srcs],
                }
            }
            _ => {
                let contract = out.old[first.contract.0 as usize].clone();
                let (contract, binding) = storage.placed(contract, first.binding.clone())?;
                let at = had.entry(first.contract.0).or_insert_with(|| {
                    let origin = out.origin(first.contract, &storage);
                    out.push(contract, origin)
                });
                UnitWire {
                    contract: *at,
                    binding,
                    ..first.clone()
                }
            }
        };
        unit.stream = streams.of_unit(run.units[0]);
        let waits = run.units.iter().flat_map(|u| &plan.units[*u].waits);
        let waits: BTreeSet<usize> = waits.map(|w| now_at[w.0 as usize]).collect();
        let others = waits.into_iter().filter(|w| *w != r);
        // What stands before it on its own stream is over by then.
        unit.waits = others
            .filter(|w| !mixed || units[*w].stream != unit.stream)
            .map(|w| UnitIxWire(w as u64))
            .collect();
        units.push(unit);
    }
    let moved = |src: &mut SrcWire| {
        if let SrcWire::Post { unit, event, index } = src {
            let run = now_at[*unit as usize];
            if runs[run].units.len() > 1 {
                if let Some(now) = posts.get(&(*unit, *event, *index)) {
                    (*event, *index) = (0, *now);
                }
            }
            *unit = run as u64;
        }
    };
    units
        .iter_mut()
        .flat_map(|u| &mut u.int_srcs)
        .flat_map(|e| &mut e.srcs)
        .for_each(moved);
    let mut new = PlanWire {
        units,
        frame: plan_frame(plan, &storage),
        hints: vec![],
        ..plan.clone()
    };
    new.exit_srcs.iter_mut().for_each(moved);
    for fact in new.entry.iter_mut().chain(&mut new.exit) {
        each_buffer_of_fact(fact, &mut |b| storage.number(b));
    }
    new.hints = if changes {
        pieces(&new, &out.contracts)
    } else {
        plan.hints.clone()
    };
    Ok(One {
        plan: new,
        numbers: storage.numbers,
    })
}

/// The stream of each unit.
struct Streams(Vec<StreamIxWire>);

impl Streams {
    fn of(plan: &PlanWire, contracts: &[ContractWire], one_a_device: bool) -> Streams {
        let mut of_device: BTreeMap<u64, StreamIxWire> = BTreeMap::new();
        let stream = |u: &UnitWire| {
            let mut launches = contracts[u.contract.0 as usize]
                .events
                .iter()
                .flat_map(|e| &e.launches);
            match launches.next() {
                Some(l) if one_a_device => *of_device.entry(l.device).or_insert(u.stream),
                _ => u.stream,
            }
        };
        Streams(plan.units.iter().map(stream).collect())
    }

    fn of_unit(&self, at: usize) -> StreamIxWire {
        self.0[at]
    }
}

/// What the builder says of a plan, with the plan's new numbers.
fn told_anew(
    told: &mut PlanOut,
    numbers: &[Option<BufferIxWire>],
    plan: &PlanWire,
    contracts: &[ContractWire],
    runs: &[Run],
) {
    let now = |b: BufferIxWire| numbers.get(b.0 as usize).copied().flatten();
    let homes = std::mem::take(&mut told.homes);
    told.homes = homes
        .into_iter()
        .filter_map(|(r, h, b)| Some((r, h, now(b)?)))
        .collect();
    let staged = std::mem::take(&mut told.staged);
    told.staged = staged
        .into_iter()
        .filter_map(|(r, h, b, at)| Some((r, h, now(b)?, at)))
        .collect();
    // The entries of the kernels' units, in the units' order: one for each launch that is no copy
    // and no work of the host.
    let kernel = |u: &UnitWire| {
        let k = &contracts[u.contract.0 as usize];
        let mut launches = k.events.iter().flat_map(|e| &e.launches);
        launches
            .next()
            .is_some_and(|l| l.peer.is_none() && !l.grid.is_empty())
    };
    let of: Vec<Vec<usize>> = runs
        .iter()
        .map(|r| {
            r.units
                .iter()
                .copied()
                .filter(|u| kernel(&plan.units[*u]))
                .collect()
        })
        .collect();
    if of.iter().map(Vec::len).sum::<usize>() != told.kernels.len() {
        return;
    }
    let mut entries = std::mem::take(&mut told.kernels).into_iter();
    told.kernels = of
        .iter()
        .filter(|r| !r.is_empty())
        .map(|r| entries.by_ref().take(r.len()).collect::<Vec<_>>().join("+"))
        .collect();
}
