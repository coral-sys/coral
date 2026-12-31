//! **Launches that are wrong in one thing** ([`wrong_launches`]), made from what a card's builds
//! say of their own parameters: for a test that asks what refuses them. Nobody lists the faults:
//! each argument of one launch of each build on each rank is changed, one at a time.
use coral_plan_ir::data::{AffineData, ArgData, DeploymentData, LaunchData};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::terms::affine_eq;
use coral_plan_schema::binary::Binary;
use std::collections::{BTreeMap, BTreeSet};

/// A build of a card: its entry, its parameters' names in their order, and the digest that a launch
/// names it by.
pub struct Build {
    /// Its entry.
    pub entry: &'static str,
    /// The names of its parameters; a launch gives an argument for each.
    pub params: Vec<&'static str>,
    /// The digest of its launches.
    pub digest: Vec<u8>,
}

/// The builds of `all`, with the digests that `digests` has for them in hex. One without a digest
/// is launched by nobody.
#[must_use]
pub fn builds(all: &[&'static Binary], digests: &[(&str, &str)]) -> Vec<Build> {
    let digests: BTreeMap<&str, &str> = digests.iter().copied().collect();
    let bytes = |hex: &str| {
        (0..hex.len() / 2)
            .filter_map(|i| u8::from_str_radix(&hex[2 * i..2 * i + 2], 16).ok())
            .collect()
    };
    let one = |b: &&'static Binary| {
        let digest = bytes(digests.get(b.entry)?);
        Some(Build {
            entry: b.entry,
            params: b.params.iter().map(|p| p.name).collect(),
            digest,
        })
    };
    all.iter().filter_map(one).collect()
}

/// What is wrong.
#[derive(Clone, Debug)]
enum Change {
    /// Two pointers stand in each other's place.
    Exchanged(usize, usize),
    /// A pointer goes so many bytes further.
    Further(usize, i64),
    /// A pointer goes into the buffer that another unit's launch of this build has there: another
    /// layer's pool, weight or row.
    OfAnotherUnit(usize, BufferIx),
    /// A number is one more.
    OneMore(usize),
    /// A pointer is none.
    NoPointer(usize),
    /// The grid has one block more.
    Grid,
    /// Another build that takes as many arguments.
    Build(Vec<u8>),
    /// It runs on this device, another rank's card.
    Device(u64),
    /// It is this rank's, another one's part of the work.
    Rank(u64),
    /// Its collective goes over the next communicator.
    Communicator,
}

/// A launch that is wrong in one thing.
#[derive(Clone, Debug)]
pub struct Wrong {
    /// The build, its parameter and the change, in words.
    pub name: String,
    /// The entry of its build.
    pub entry: &'static str,
    /// A plan that runs it.
    pub plan: usize,
    /// The contract whose launch it is.
    pub contract: usize,
    event: usize,
    launch: usize,
    change: Change,
}

impl Wrong {
    /// `d` with this launch in place of the right one.
    pub fn put(&self, d: &mut DeploymentData) {
        let l = &mut d.contracts[self.contract].events[self.event].launches[self.launch];
        match &self.change {
            Change::Exchanged(i, j) => l.args.swap(*i, *j),
            Change::Further(i, by) => {
                if let ArgData::Ptr { offset, .. } = &mut l.args[*i] {
                    offset.linear.constant += by;
                }
            }
            Change::OfAnotherUnit(i, of) => {
                if let ArgData::Ptr { buffer, .. } = &mut l.args[*i] {
                    *buffer = *of;
                }
            }
            Change::OneMore(i) => {
                if let ArgData::Scalar { value, .. } = &mut l.args[*i] {
                    value.linear.constant += 1;
                }
            }
            Change::NoPointer(i) => l.args[*i] = ArgData::Null,
            Change::Grid => l.grid[0].linear.constant += 1,
            Change::Build(digest) => l.digest.clone_from(digest),
            Change::Device(device) => l.device = *device,
            Change::Rank(rank) => l.rank = *rank,
            Change::Communicator => l.comm = l.comm.map(|c| c + 1),
        }
    }
}

/// Where a pointer goes.
fn place(a: &ArgData) -> Option<(BufferIx, &AffineData)> {
    match a {
        ArgData::Ptr { buffer, offset } => Some((*buffer, offset)),
        ArgData::Scalar { .. } | ArgData::Null => None,
    }
}

/// **Each launch of `d` that is wrong in one thing**, for the builds of `builds`: one launch of
/// each build on each rank, the first that a plan of `d` runs. An exchange of two pointers to one
/// place changes nothing and is none.
#[must_use]
pub fn wrong_launches(d: &DeploymentData, builds: &[Build]) -> Vec<Wrong> {
    let by_digest: BTreeMap<&[u8], &Build> = builds.iter().map(|b| (&b.digest[..], b)).collect();
    let mut runs: BTreeMap<usize, usize> = BTreeMap::new();
    for (q, plan) in d.plans.iter().enumerate() {
        plan.units
            .iter()
            .for_each(|u| _ = runs.entry(u.contract.0 as usize).or_insert(q));
    }
    let mut launches: Vec<(usize, usize, usize, &LaunchData, &Build)> = vec![];
    for &c in runs.keys() {
        for (e, event) in d.contracts[c].events.iter().enumerate() {
            let known = |(n, l): (usize, &'_ LaunchData)| Some((n, *by_digest.get(&l.digest[..])?));
            let found: Vec<(usize, &Build)> = event
                .launches
                .iter()
                .enumerate()
                .filter_map(known)
                .collect();
            launches.extend(
                found
                    .into_iter()
                    .map(|(n, b)| (c, e, n, &event.launches[n], b)),
            );
        }
    }
    let mut out = vec![];
    let mut seen = BTreeSet::new();
    for &(contract, event, launch, l, b) in &launches {
        if !seen.insert((b.entry, l.rank)) || l.args.len() != b.params.len() {
            continue;
        }
        let on = if l.rank == 0 {
            String::new()
        } else {
            format!(" on rank {}", l.rank)
        };
        let mut add = |what: String, change| {
            let plan = runs[&contract];
            out.push(Wrong {
                plan,
                name: format!("{}{on} {what}", b.entry),
                entry: b.entry,
                contract,
                event,
                launch,
                change,
            });
        };
        for (i, a) in l.args.iter().enumerate() {
            let name = b.params[i];
            let Some(at) = place(a) else {
                if matches!(a, ArgData::Scalar { .. }) {
                    add(format!("{name} + 1"), Change::OneMore(i));
                }
                continue;
            };
            for (j, other) in l.args.iter().enumerate().skip(i + 1) {
                if place(other).is_some_and(|(b, x)| b != at.0 || !affine_eq(x, at.1)) {
                    add(
                        format!("{name} and {} exchanged", b.params[j]),
                        Change::Exchanged(i, j),
                    );
                }
            }
            for by in [2, 256] {
                add(format!("{name} {by} bytes further"), Change::Further(i, by));
            }
            add(format!("{name} is no pointer"), Change::NoPointer(i));
            let elsewhere = launches
                .iter()
                .filter(|(.., x)| x.entry == b.entry)
                .filter_map(|(.., l, _)| place(&l.args[i]));
            if let Some((buffer, _)) = elsewhere.into_iter().find(|(buffer, _)| *buffer != at.0) {
                add(
                    format!("{name} of another unit"),
                    Change::OfAnotherUnit(i, buffer),
                );
            }
        }
        if !l.grid.is_empty() {
            add("grid + 1".into(), Change::Grid);
        }
        if let Some(other) = builds
            .iter()
            .find(|x| x.digest != b.digest && x.params.len() == b.params.len())
        {
            add(
                format!("the code of {}", other.entry),
                Change::Build(other.digest.clone()),
            );
        }
        if let Some((.., x, _)) = launches
            .iter()
            .find(|(.., x, _)| x.device != l.device && x.rank != l.rank)
        {
            add(
                format!("runs on the card of rank {}", x.rank),
                Change::Device(x.device),
            );
            add(format!("runs as rank {}", x.rank), Change::Rank(x.rank));
        }
        if l.comm.is_some() {
            add("another communicator".into(), Change::Communicator);
        }
    }
    out
}
