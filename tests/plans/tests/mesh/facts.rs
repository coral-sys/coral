//! **Eleven facts that the proof of the compiled backend takes of a plan cut by ranks**, asked of
//! every unit of the target's plans for Llama 3.1 8B in eight ranks on one device: all step sizes,
//! load and updates. Each fact says how many of how many hold, and names the first unit where it
//! does not. The programs are those of `coral_kernel_tpu::binaries`, `ranks` and `v6e`. Nothing
//! here reads a program's text or says what it computes.
use crate::Of;
use crate::plans::{ClonePlans, PLANS, RANKS};
use coral_kernel_tpu::binaries::{ranks, v6e};
use coral_kernel_tpu::declared::table_digest_of;
use coral_llama31_tpu::Form;
use coral_plan_schema::binary::{Binary, BinaryParam, BinaryParamKind};
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{PlanRole, Plans};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::{LazyLock, Mutex, PoisonError};

/// How often a fact held, of how often it was asked, and the first unit where it did not.
#[derive(Default, Clone)]
struct Tally {
    good: usize,
    all: usize,
    first: Option<String>,
}

/// The facts, by name.
#[derive(Default)]
pub struct Asked {
    facts: BTreeMap<&'static str, Tally>,
    notes: Vec<String>,
}

impl Asked {
    fn ask(&mut self, fact: &'static str, ok: bool, unit: impl FnOnce() -> String) {
        let t = self.facts.entry(fact).or_default();
        t.all += 1;
        if ok {
            t.good += 1;
        } else if t.first.is_none() {
            t.first = Some(unit());
        }
    }

    fn holds(&self, fact: &str) -> bool {
        let t = &self.facts[fact];
        assert!(t.all > 0, "{fact} was asked of nothing");
        t.good == t.all
    }

    /// Every fact holds, N of N.
    pub fn holds_all(&self) {
        let fails: Vec<_> = self.facts.keys().filter(|f| !self.holds(f)).collect();
        assert!(fails.is_empty(), "{fails:?}");
    }

    fn tell(&self, what: &str) {
        for (fact, t) in &self.facts {
            let first = t
                .first
                .as_ref()
                .map_or(String::new(), |f| format!("; first: {f}"));
            eprintln!("FACT {what} | {fact}: {} of {}{first}", t.good, t.all);
        }
        for n in &self.notes {
            eprintln!("NOTE {what} | {n}");
        }
    }
}

pub const ONE_DEVICE: &str = "01 one device that is no host, and every launch on it or on a host";
pub const ONE_LAUNCH: &str = "02 an event has one launch";
pub const ONE_EVENT: &str = "02b a unit has one event";
pub const POINTERS: &str =
    "03 a program takes addresses alone, each an array's first byte or a place in an upload block";
pub const GRID: &str = "03b grid and block are 1";
pub const ONE_RESULT: &str =
    "04 a result lies in a buffer of one rank, that of its name, and is one argument";
pub const OWN_RANK: &str = "05 what a program takes for a chip lies on that chip, whoever wrote it";
pub const HOSTS_ALONE: &str =
    "05b what a program has whole on all ranks, or several ranks take, only the host wrote";
pub const WHOLE_PORT: &str = "06 a port that no word places reads its whole array";
pub const PART_STORED: &str = "06b a part of a cut node is a node by name, and a result or taken by a later node of the same unit";
pub const OWN_VALUES: &str =
    "06d a node takes the values of one chip, but for a join, whose argument r is chip r's";
pub const OWN_RESULT: &str = "06e a result holds what its own chip made, a joined value, or the token that chip 0 sends to all";
pub const NO_SLICE: &str = "06c no operator takes a slice of what a program wrote";
pub const ONE_ARRAY: &str =
    "07 a place has one array for every program (the page table apart): element and shape, all numbers of a row in one dimension";
pub const LENGTH: &str =
    "07c an array is as long as its buffer (upload blocks and the page table apart)";
pub const TABLE: &str = "07e of the page table, which the host alone writes, a program has the first rows, as many as its step has requests, of one element type and length in every program";
pub const COPY_WHOLE: &str =
    "07d a copy writes a device's buffer whole, or one that only copies write";
pub const IN_PLACE: &str =
    "08 a pool or the picks for the next step, given back in place, have their range, and no other argument shares a byte";
pub const FRESH: &str = "09 a new result shares no byte with an argument or another result";
pub const ALONE: &str = "09b the storage of a new result is no other buffer's of the plan";
pub const EVERY_BYTE: &str =
    "10 the write views of a new result name every byte, at the fewest live rows too";
pub const WIDTH: &str =
    "11 what a program copies, what comes back in place and a table of floats are whole numbers of one width in every program";
pub const NAME: &str = "11b what anybody copies has one element type in every program";

/// An array as a program has it.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub struct Array {
    /// The type of its elements.
    pub element: &'static str,
    /// Its sides.
    pub shape: Vec<u64>,
}

impl Array {
    fn width(&self) -> u64 {
        match self.element {
            "bf16" | "ui16" => 2,
            "i32" | "u32" => 4,
            "i64" => 8,
            other => panic!("no width of {other}"),
        }
    }

    fn bytes(&self) -> u64 {
        self.shape.iter().product::<u64>() * self.width()
    }
}

/// The rank of an argument, which its name ends in, and the name without it.
fn slot_of(name: &str) -> (&str, Option<u64>) {
    let base = name.trim_end_matches(|c: char| c.is_ascii_digit());
    (base, name[base.len()..].parse().ok())
}

/// The element type at a program's border of an argument that the lists have in `format`, by the
/// rule that the texts are made by: a weight of a product or a norm is of floats, and everything
/// else in bf16 goes over the border as whole numbers, for a chip may change a float that it only
/// moves. So are the tables that `coral/lookup` and `coral/repeat-slice` take rows of, bit for bit.
/// **This is the rule, not what a text says**: that is asked where the texts are made.
fn at_border(format: &'static str, name: &str) -> &'static str {
    match format {
        "bf16" if name != "w" => "ui16",
        format => format,
    }
}

/// The arrays of a program's arguments, as the lists of `coral-kernel-tpu` say them, but that a row
/// has all its numbers in one dimension, the numbers of its heads too: a program cuts it into heads
/// inside. `None`: no program of Llama's.
fn arrays(b: &Binary) -> Option<Vec<Array>> {
    let n = |name: &str| b.consts.iter().find(|c| c.0 == name).map(|c| c.1 as u64);
    let entry = b.entry.strip_prefix("all8_").unwrap_or(b.entry);
    let is = |stem: &str| entry.starts_with(stem);
    let shape = |name: &str| -> Option<Vec<u64>> {
        let (name, r) = (slot_of(name).0, n("ROWS")?);
        let heads = |of: &str| Some(vec![r, n(of)? * n("HEAD")?]);
        Some(if is("feed_once_") {
            match name {
                "leaf" | "has" | "src" | "tok" => vec![r],
                "last" => vec![n("KEPT")?],
                _ => return None,
            }
        } else if is("embed_") {
            match name {
                "tok" => vec![r],
                "table" => vec![n("VOCAB")?, n("WIDTH")?],
                "out" => vec![r, n("WIDTH")?],
                _ => return None,
            }
        } else if is("angles_") {
            match name {
                "pos" => vec![r],
                "table" => vec![n("TABLE_ROWS")?, 2 * n("HALF")?],
                "cos" | "sin" => vec![r, 2 * n("HALF")?],
                _ => return None,
            }
        } else if is("norm_w") || is("add_") || is("gate_") || is("sum8_") || is("beside8_") {
            match name {
                "w" => vec![n("WIDTH")?],
                "y" if is("beside8_") => vec![r, 8 * n("WIDTH")?],
                "x" | "y" | "a" | "b" | "gate" | "up" => vec![r, n("WIDTH")?],
                _ => return None,
            }
        } else if is("heads_sampled") || is("picked_heads_sampled") {
            // The head and the choice in one: a token a row, on each rank.
            match name {
                "pick_rows" | "pos" | "out" => vec![r],
                "words" => vec![r, 7],
                "x" => vec![n("OF_ROWS").unwrap_or(r), n("K")?],
                "w" => vec![n("N")?, n("K")?],
                "k" => vec![r, n("K")?],
                _ => return None,
            }
        } else if is("heads_once_")
            || is("picked_heads_once_")
            || is("heads_greedy_")
            || is("picked_heads_greedy_")
        {
            // The same, and the picks stay for the next step: a place for each request there may
            // be.
            match name {
                "pick_rows" | "pos" => vec![r],
                "out" => vec![Of::REQUESTS],
                "words" => vec![r, 7],
                "x" => vec![n("OF_ROWS").unwrap_or(r), n("K")?],
                "w" => vec![n("N")?, n("K")?],
                "k" => vec![r, n("K")?],
                _ => return None,
            }
        } else if is("product") || is("picked_products_") {
            match name {
                "pick_rows" => vec![r],
                "x" => vec![n("OF_ROWS").unwrap_or(r), n("K")?],
                "w" => vec![n("N")?, n("K")?],
                "k" => vec![r, n("K")?],
                "y" if entry.contains("products_beside_") => vec![r, 8 * n("N")?],
                "y" => vec![r, n("N")?],
                _ => return None,
            }
        } else if is("turn_h") {
            match name {
                "x" | "y" => heads("HEADS")?,
                "cos" | "sin" => vec![r, n("HEAD")?],
                _ => return None,
            }
        } else if is("keep_") || is("attend_") {
            match name {
                "k" | "v" => heads("KV_HEADS")?,
                "q" | "out" => heads("HEADS")?,
                "pool" => vec![n("PAGES")?, n("PAGE")?, 2, n("KV_HEADS")?, n("HEAD")?],
                "slots" => vec![r],
                "table" => vec![n("REQUESTS")?, n("TABLE_ROW")?],
                "lens" => vec![n("REQUESTS")?],
                "starts" => vec![n("REQUESTS")? + 1],
                _ => return None,
            }
        } else if is("take_") {
            match name {
                "pick_rows" => vec![r],
                "x" => vec![n("OF_ROWS")?, n("WIDTH")?],
                "out" => vec![r, n("WIDTH")?],
                _ => return None,
            }
        } else if is("sample_") {
            match name {
                "logits" => vec![r, n("VOCAB")?],
                "words" => vec![r, 7],
                "pos" | "out" => vec![r],
                _ => return None,
            }
        } else {
            return None;
        })
    };
    let array = |p: &BinaryParam| {
        let BinaryParamKind::PtrTo(f) = p.kind else {
            return None;
        };
        Some(Array {
            element: at_border(f.name(), slot_of(p.name).0),
            shape: shape(p.name)?,
        })
    };
    b.params.iter().map(array).collect()
}

/// What a program says of an argument: its own name, the argument's, and the array.
pub type Said = (&'static str, &'static str, Array);

/// A program that a plan may launch.
pub struct Known {
    /// Its name.
    pub entry: &'static str,
    /// Its arguments, each with its name, the array, and in a program over all ranks the rank.
    pub args: Vec<(&'static str, Array, Option<u64>)>,
    /// What the parts of a merged program say of each argument; empty for one operator's.
    parts: Vec<Vec<Said>>,
}

/// The rank of an argument that two parts of a merged program give to two ranks: no chip has it.
const TWO_RANKS: Option<u64> = Some(u64::MAX);

/// The programs of merged units, by their digests, as [`learn`] read them.
static MERGED: Mutex<BTreeMap<Vec<u8>, &'static Known>> = Mutex::new(BTreeMap::new());

/// Reads off the parts of each merged unit of `p` what its program takes.
pub fn learn(p: &Plans) {
    let mut all = MERGED.lock().unwrap_or_else(PoisonError::into_inner);
    for (c, o) in p.deployment.contracts.iter().zip(&p.origins) {
        let Some(join) = o.as_ref().and_then(|o| o.join.as_ref()) else {
            continue;
        };
        let l = &c.events[0].launches[0];
        let mut says: Vec<Vec<(Said, Option<u64>)>> = vec![vec![]; l.args.len()];
        for part in &join.parts {
            let own = &part.contract.events[0].launches[0];
            let known = PROGRAMS
                .get(&own.digest[..])
                .expect("a part is a program of the mesh");
            for (a, (name, array, rank)) in own.args.iter().zip(&known.args) {
                for (at, _) in l.args.iter().enumerate().filter(|(_, x)| *x == a) {
                    says[at].push(((known.entry, *name, array.clone()), *rank));
                }
            }
        }
        let args = says.iter().map(|said| {
            let ((_, name, array), rank) = said.first().expect("an argument of some part");
            let one = said.iter().all(|s| s.1 == *rank);
            (*name, array.clone(), if one { *rank } else { TWO_RANKS })
        });
        let name = format!(
            "merged of {} parts from {}",
            join.parts.len(),
            join.parts[0].origin.name
        );
        let known = Known {
            entry: name.leak(),
            args: args.collect(),
            parts: says
                .iter()
                .map(|s| s.iter().map(|x| x.0.clone()).collect())
                .collect(),
        };
        all.entry(l.digest.clone())
            .or_insert_with(|| Box::leak(Box::new(known)));
    }
}

static PROGRAMS: LazyLock<BTreeMap<[u8; 32], Known>> = LazyLock::new(|| {
    let known = |b: &'static Binary| {
        let all = arrays(b).unwrap_or_else(|| panic!("{}: no arrays are known", b.entry));
        let named = b.params.iter().map(|p| p.name).zip(all);
        let known = Known {
            entry: b.entry,
            args: named.map(|(name, a)| (name, a, slot_of(name).1)).collect(),
            parts: vec![],
        };
        (table_digest_of(b.entry).expect("its digest"), known)
    };
    [ranks::ALL, v6e::ALL]
        .into_iter()
        .flatten()
        .flat_map(|l| l.iter().copied())
        .map(known)
        .collect()
});

/// The program that `l` launches.
pub fn program(l: &LaunchWire) -> Option<&'static Known> {
    let merged = || {
        MERGED
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .get(&l.digest)
            .copied()
    };
    PROGRAMS.get(&l.digest[..]).or_else(merged)
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum Runs {
    Program,
    Copy,
    Host,
}

fn is_chip(d: &DeploymentWire, device: u64) -> bool {
    matches!(
        d.devices[device as usize].kind,
        DeviceKindWire::Device { .. }
    )
}

pub fn runs(d: &DeploymentWire, l: &LaunchWire) -> Runs {
    match (l.peer, is_chip(d, l.device)) {
        (Some(_), _) => Runs::Copy,
        (None, true) => Runs::Program,
        (None, false) => Runs::Host,
    }
}

/// `l` at the parameters `params`: its constant, and what it moves by each coordinate. `None`: it
/// reads the item otherwise.
fn at(l: &LinearWire, params: &[i64]) -> Option<(i64, BTreeMap<u64, i64>)> {
    let (mut constant, mut by) = (l.constant, BTreeMap::new());
    for (n, v) in &l.terms {
        match v {
            VarWire::Param(p) => constant += n * params[p.0 as usize],
            VarWire::Dim(d) => *by.entry(*d).or_insert(0) += n,
            VarWire::ItemDiv(_) | VarWire::ItemMod(_) => return None,
        }
    }
    for (dim, p) in &l.stride_terms {
        *by.entry(*dim).or_insert(0) += params[*p as usize];
    }
    Some((constant, by))
}

/// The bytes of `b` that `cells` name at the points of `v`, as runs without a hole. `None`: a word
/// or a guard says which, or they have holes.
pub fn bytes_of(
    v: &ViewWire,
    cells: &[CellWire],
    b: BufferIxWire,
    params: &[i64],
) -> Option<Vec<(i64, i64)>> {
    if !v.guards.is_empty() {
        return None;
    }
    let mut bounds = vec![];
    for x in &v.bounds {
        let (most, by) = at(x, params)?;
        if !by.is_empty() {
            return None;
        }
        bounds.push(most);
    }
    if bounds.iter().any(|x| *x <= 0) {
        return Some(vec![]);
    }
    let mut all = vec![];
    for c in cells.iter().filter(|c| c.buffer == b) {
        if !c.offset.words.is_empty() {
            return None;
        }
        let (from, by) = at(&c.offset.linear, params)?;
        let mut steps: Vec<(i64, i64)> = by
            .into_iter()
            .map(|(d, n)| (n, bounds[d as usize]))
            .filter(|(n, most)| *n != 0 && *most > 1)
            .collect();
        steps.sort_unstable();
        let mut span = c.width as i64;
        for (n, most) in steps {
            if n < 0 || n > span {
                return None;
            }
            span += n * (most - 1);
        }
        all.push((from, from + span));
    }
    Some(all)
}

/// Whether `all` has each byte from `from` to `to`.
fn has_all(mut all: Vec<(i64, i64)>, from: u64, to: u64) -> bool {
    all.sort_unstable();
    let mut reached = from as i64;
    for (a, b) in all {
        if a <= reached {
            reached = reached.max(b);
        }
    }
    reached >= to as i64
}

/// A buffer in all plans: what outlives a step has one number in all of them.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
enum Key {
    Lasting(BufferIxWire),
    Of(usize, BufferIxWire),
}

/// A plan with what is asked of its buffers.
pub struct Read<'a> {
    d: &'a DeploymentWire,
    at: usize,
    pub plan: &'a PlanWire,
    role: &'a PlanRole,
    homes: BTreeMap<BufferIxWire, Vec<(u64, Home)>>,
    fewest: Vec<i64>,
    most: Vec<i64>,
}

impl<'a> Read<'a> {
    pub fn of(p: &'a Plans, at: usize) -> Read<'a> {
        let plan = &p.deployment.plans[at];
        let mut homes: BTreeMap<BufferIxWire, Vec<(u64, Home)>> = BTreeMap::new();
        for (rank, home, b) in &p.plans[at].homes {
            homes.entry(*b).or_default().push((*rank, home.clone()));
        }
        Read {
            d: &p.deployment,
            at,
            plan,
            role: &p.plans[at].role,
            homes,
            fewest: plan.frame.params.iter().map(|p| p.0).collect(),
            most: plan.frame.params.iter().map(|p| p.1).collect(),
        }
    }

    pub fn contract(&self, unit: usize) -> &'a ContractWire {
        &self.d.contracts[self.plan.units[unit].contract.0 as usize]
    }

    /// Where a buffer lies: its allocation, its first byte there, and its bytes, at the most of
    /// each count.
    pub fn storage(&self, b: BufferIxWire) -> Bytes {
        storage(&self.plan.frame, b)
    }

    fn ranks(&self, b: BufferIxWire) -> BTreeSet<u64> {
        self.homes
            .get(&b)
            .into_iter()
            .flatten()
            .map(|h| h.0)
            .collect()
    }

    pub fn home(&self, b: BufferIxWire) -> String {
        let of = self.homes.get(&b).and_then(|h| h.first());
        of.map_or(format!("buffer {} without a home", b.0), |(rank, h)| {
            format!("{h:?} on rank {rank}")
        })
    }

    fn in_block(&self, b: BufferIxWire) -> bool {
        let its = self.homes.get(&b).into_iter().flatten();
        its.into_iter().any(|h| matches!(h.1, Home::Block(..)))
    }

    fn in_pool(&self, b: BufferIxWire) -> bool {
        let its = self.homes.get(&b).into_iter().flatten();
        its.into_iter().any(|h| matches!(h.1, Home::Pool(_)))
    }

    /// Whether `b` has the picks for the next step, or is the array beside them on another chip. A
    /// step writes the rows of its own picks there, and no plan asks for the others.
    fn is_kept(&self, b: BufferIxWire) -> bool {
        let its = self.homes.get(&b).into_iter().flatten();
        its.into_iter().any(|h| match &h.1 {
            Home::Shared(n) => n == "last_picks" || n.starts_with("beside"),
            _ => false,
        })
    }

    /// Whether `b` has the picks themselves.
    fn is_picks(&self, b: BufferIxWire) -> bool {
        let its = self.homes.get(&b).into_iter().flatten();
        its.into_iter()
            .any(|h| matches!(&h.1, Home::Shared(n) if n == "last_picks"))
    }

    /// Whether a device has `b`.
    pub fn on_chip(&self, b: BufferIxWire) -> bool {
        let of = &self.plan.frame.buffers[b.0 as usize];
        is_chip(self.d, self.plan.frame.allocs[of.alloc as usize].device)
    }

    fn unit(&self, unit: usize, l: &LaunchWire) -> String {
        let name = match (runs(self.d, l), program(l)) {
            (Runs::Program, Some(b)) => b.entry.to_string(),
            (Runs::Program, None) => format!(
                "a merged program of {} operators",
                self.contract(unit).body.len()
            ),
            (other, _) => format!("{other:?}"),
        };
        format!(
            "plan {} {:?} unit {unit}, {name}, launch rank {}",
            self.at, self.role, l.rank
        )
    }
}

/// The buffers that an event writes.
pub fn written(e: &EventWire) -> BTreeSet<BufferIxWire> {
    let cells = |v: &ViewWire| {
        v.write_units
            .iter()
            .chain(&v.cells)
            .map(|c| c.buffer)
            .collect::<Vec<_>>()
    };
    e.writes.iter().flat_map(cells).collect()
}

/// The buffers that an event reads.
fn read(e: &EventWire) -> BTreeSet<BufferIxWire> {
    e.reads
        .iter()
        .flat_map(|v| &v.cells)
        .map(|c| c.buffer)
        .collect()
}

/// The fixed place of an argument.
pub fn place(a: &ArgWire) -> Option<(BufferIxWire, u64)> {
    match a {
        ArgWire::Ptr { buffer, offset } => {
            let l = &offset.linear;
            let fixed = offset.words.is_empty() && l.terms.is_empty() && l.stride_terms.is_empty();
            let from = u64::try_from(l.constant).ok().filter(|_| fixed)?;
            Some((*buffer, from))
        }
        ArgWire::Scalar { .. } | ArgWire::Null => None,
    }
}

/// The storage of `b` in `frame`: its allocation, the byte there and how many, at the largest
/// numbers of a step.
pub fn storage(frame: &FrameWire, b: BufferIxWire) -> Bytes {
    let most: Vec<i64> = frame.params.iter().map(|p| p.1).collect();
    let of = &frame.buffers[b.0 as usize];
    let tiles = &frame.allocs[of.alloc as usize].tiles;
    let size = |t: &LinearWire| at(t, &most).expect("a size").0 as u64;
    let first = of.first as usize;
    let before = tiles[..first].iter().map(size).sum();
    let own = tiles[first..first + of.count as usize]
        .iter()
        .map(size)
        .sum();
    (of.alloc, before, own)
}

/// What a program says of a place: its name, the argument's, and the array.
pub type Shown = BTreeMap<(BufferIxWire, u64), Vec<(&'static str, &'static str, Array)>>;

/// What the programs of each plan say of the places that they are given.
pub fn shown(p: &Plans) -> Vec<Shown> {
    let d = &p.deployment;
    let of = |plan: usize| {
        let mut all = Shown::new();
        let r = Read::of(p, plan);
        for u in 0..r.plan.units.len() {
            for l in r.contract(u).events.iter().flat_map(|e| &e.launches) {
                if runs(d, l) != Runs::Program {
                    continue;
                }
                let b = program(l).expect("a program whose arrays are known");
                assert_eq!(l.args.len(), b.args.len(), "{}", b.entry);
                for (n, (a, (param, array, _))) in l.args.iter().zip(&b.args).enumerate() {
                    let Some(at) = place(a) else { continue };
                    let its = all.entry(at).or_default();
                    let one = || vec![(b.entry, *param, array.clone())];
                    for said in b.parts.get(n).cloned().unwrap_or_else(one) {
                        if !its.contains(&said) {
                            its.push(said);
                        }
                    }
                }
            }
        }
        all
    };
    (0..d.plans.len()).map(of).collect()
}

fn is_one(a: &AffineWire) -> bool {
    let l = &a.linear;
    a.words.is_empty() && l.terms.is_empty() && l.stride_terms.is_empty() && l.constant == 1
}

/// A range of storage: the allocation, its first byte there, and its bytes.
pub type Bytes = (u64, u64, u64);

/// Whether two ranges of storage have a byte in common.
fn meet(a: Bytes, b: Bytes) -> bool {
    a.0 == b.0 && a.1 < b.1 + b.2 && b.1 < a.1 + a.2
}

/// Asks every fact of every unit of `p`, whose programs say `shown` of their places.
fn ask(p: &Plans, shown: &[Shown]) -> Asked {
    let d = &p.deployment;
    let mut out = Asked::default();
    let plans: Vec<Read<'_>> = (0..d.plans.len()).map(|at| Read::of(p, at)).collect();
    let lasting: BTreeSet<(u64, Home, BufferIxWire)> = p
        .plans
        .iter()
        .filter(|o| matches!(o.role, PlanRole::Load))
        .flat_map(|o| o.homes.iter().cloned())
        .collect();
    let key = |r: &Read<'_>, b: BufferIxWire| {
        let its = r.homes.get(&b).into_iter().flatten();
        let lasts = its.into_iter().any(|(rank, h)| {
            matches!(h, Home::Pool(_)) || lasting.contains(&(*rank, h.clone(), b))
        });
        if lasts {
            Key::Lasting(b)
        } else {
            Key::Of(r.at, b)
        }
    };
    // Who writes a buffer, over all plans, and what is copied.
    let mut writers: BTreeMap<Key, BTreeSet<Runs>> = BTreeMap::new();
    let mut copied: BTreeSet<Key> = BTreeSet::new();
    // What a program copies: rows that it picks, and a pool with what it stores there.
    let mut by_program: BTreeSet<Key> = BTreeSet::new();
    let chips: Vec<u64> = (0..d.devices.len() as u64)
        .filter(|n| is_chip(d, *n))
        .collect();
    for r in &plans {
        for u in 0..r.plan.units.len() {
            let c = r.contract(u);
            for e in &c.events {
                let how: BTreeSet<Runs> = e.launches.iter().map(|l| runs(d, l)).collect();
                for b in written(e) {
                    writers.entry(key(r, b)).or_default().extend(&how);
                }
                if how.contains(&Runs::Copy) {
                    let its = written(e).into_iter().chain(read(e));
                    copied.extend(its.filter(|b| r.on_chip(*b)).map(|b| key(r, b)));
                }
                if how.contains(&Runs::Program) {
                    let pools = written(e).into_iter().filter(|b| r.in_pool(*b));
                    copied.extend(pools.map(|b| key(r, b)));
                }
            }
            for o in &c.outputs {
                if let OperandWire::Input(i) = o.source {
                    let from = &c.inputs[i as usize].view.cells;
                    let its = from.iter().chain(&o.view.cells).map(|c| c.buffer);
                    let its: Vec<Key> = its.filter(|b| r.on_chip(*b)).map(|b| key(r, b)).collect();
                    if c.events
                        .iter()
                        .flat_map(|e| &e.launches)
                        .any(|l| runs(d, l) == Runs::Program)
                    {
                        by_program.extend(&its);
                    }
                    copied.extend(its);
                }
            }
        }
    }
    let mut readers: BTreeMap<Key, (BTreeSet<u64>, String)> = BTreeMap::new();
    let (mut apart, mut by_words, mut slices) = (0, BTreeMap::new(), BTreeMap::new());
    for r in &plans {
        // The buffers of each allocation, for what shares storage.
        let mut lie: BTreeMap<u64, Vec<(BufferIxWire, Bytes)>> = BTreeMap::new();
        for b in (0..r.plan.frame.buffers.len() as u64).map(BufferIxWire) {
            let at = r.storage(b);
            lie.entry(at.0).or_default().push((b, at));
        }
        for u in 0..r.plan.units.len() {
            let (c, binding) = (r.contract(u), &r.plan.units[u].binding);
            let name = |l: &LaunchWire| r.unit(u, l);
            let first = c.events.iter().flat_map(|e| &e.launches).next();
            out.ask(ONE_EVENT, c.events.len() == 1, || {
                format!(
                    "{}: {} events",
                    first.map_or(String::new(), name),
                    c.events.len()
                )
            });
            for e in &c.events {
                out.ask(ONE_LAUNCH, e.launches.len() == 1, || {
                    format!(
                        "{}: {} launches",
                        e.launches.first().map_or(String::new(), name),
                        e.launches.len()
                    )
                });
                for l in &e.launches {
                    let on = |n: u64| !is_chip(d, n) || chips == [n];
                    out.ask(ONE_DEVICE, on(l.device) && l.peer.is_none_or(on), || {
                        format!("{}: device {} of the chips {chips:?}", name(l), l.device)
                    });
                    if runs(d, l) != Runs::Program {
                        for b in written(e).into_iter().filter(|b| r.on_chip(*b)) {
                            let all: Option<Vec<_>> = e
                                .writes
                                .iter()
                                .filter(|v| v.write_units.iter().any(|c| c.buffer == b))
                                .map(|v| bytes_of(v, &v.write_units, b, &r.most))
                                .collect();
                            let ok = all.is_some_and(|a| has_all(a.concat(), 0, r.storage(b).2));
                            let by = &writers[&key(r, b)];
                            let ours = !by.contains(&Runs::Program);
                            out.ask(COPY_WHOLE, ok || ours, || {
                                format!("{}: {}", name(l), r.home(b))
                            });
                        }
                        continue;
                    }
                    let places: Vec<Option<(BufferIxWire, u64)>> =
                        l.args.iter().map(place).collect();
                    let first_byte = |p: &Option<(BufferIxWire, u64)>| {
                        p.is_some_and(|(b, from)| from == 0 || r.in_block(b))
                    };
                    apart += places.iter().flatten().filter(|p| p.1 > 0).count();
                    out.ask(POINTERS, places.iter().all(first_byte), || {
                        let at = places.iter().position(|p| !first_byte(p)).expect("one");
                        format!("{}: argument {at} is {:?}", name(l), l.args[at])
                    });
                    out.ask(GRID, l.grid.iter().chain(&l.block).all(is_one), || {
                        format!("{}: grid {:?}", name(l), l.grid)
                    });
                    let results = written(e);
                    let ranks: BTreeSet<u64> = results.iter().flat_map(|b| r.ranks(*b)).collect();
                    let places: Vec<(BufferIxWire, u64)> = places.into_iter().flatten().collect();
                    // An argument that is no address is told above; then the places are no more
                    // those of the names.
                    let named = places.len() == l.args.len();
                    let range = |(b, from): (BufferIxWire, u64)| {
                        let (alloc, at, bytes) = r.storage(b);
                        let own = shown[r.at].get(&(b, from)).and_then(|s| s.first());
                        (alloc, at + from, own.map_or(bytes - from, |s| s.2.bytes()))
                    };
                    for b in &results {
                        let named = places.iter().filter(|p| p.0 == *b).count();
                        // In a program over all ranks a result has the rank that its name says.
                        let at = places.iter().position(|p| p.0 == *b);
                        let said = program(l).zip(at).and_then(|(k, n)| k.args.get(n)?.2);
                        let mine = said.is_none_or(|q| r.ranks(*b).contains(&q));
                        out.ask(
                            ONE_RESULT,
                            r.ranks(*b).len() == 1 && named == 1 && mine,
                            || format!("{}: {} is {named} arguments", name(l), r.home(*b)),
                        );
                        let own = (*b, 0);
                        let others = || places.iter().filter(|p| p.0 != *b);
                        let met = || others().find(|p| meet(range(own), range(**p)));
                        if r.in_pool(*b) || r.is_kept(*b) {
                            let same = places.contains(&own) && range(own).2 == r.storage(*b).2;
                            out.ask(IN_PLACE, same && met().is_none(), || {
                                format!(
                                    "{}: {}, meets {:?}",
                                    name(l),
                                    r.home(*b),
                                    met().map(|p| r.home(p.0))
                                )
                            });
                            continue;
                        }
                        out.ask(FRESH, met().is_none() && !read(e).contains(b), || {
                            format!(
                                "{}: {}, meets {:?}",
                                name(l),
                                r.home(*b),
                                met().map(|p| r.home(p.0))
                            )
                        });
                        let mine = r.storage(*b);
                        let other = lie[&mine.0]
                            .iter()
                            .find(|(o, at)| o != b && meet(mine, *at));
                        out.ask(ALONE, other.is_none(), || {
                            format!(
                                "{}: {} and {}",
                                name(l),
                                r.home(*b),
                                r.home(other.expect("one").0)
                            )
                        });
                        let every = [&r.fewest, &r.most].map(|params| {
                            let all: Option<Vec<_>> = e
                                .writes
                                .iter()
                                .filter(|v| v.write_units.iter().any(|c| c.buffer == *b))
                                .map(|v| bytes_of(v, &v.write_units, *b, params))
                                .collect();
                            all.is_some_and(|a| has_all(a.concat(), 0, mine.2))
                        });
                        out.ask(EVERY_BYTE, every == [true; 2], || {
                            format!(
                                "{}: {}, at the fewest and the most rows {every:?}",
                                name(l),
                                r.home(*b)
                            )
                        });
                    }
                    let taken = places.iter().enumerate();
                    for (n, (b, _)) in taken.filter(|(_, p)| !results.contains(&p.0)) {
                        let k = key(r, *b);
                        let by = writers.get(&k).cloned().unwrap_or_default();
                        // In a program over all ranks an argument has the rank that its name says;
                        // without one it is whole on all of them.
                        let known = program(l).filter(|_| named);
                        let said = known.and_then(|known| known.args.get(n)?.2);
                        let over_all = known
                            .is_some_and(|k| k.entry.starts_with("all8_") || !k.parts.is_empty());
                        if over_all && said.is_none() {
                            out.ask(HOSTS_ALONE, !by.contains(&Runs::Program), || {
                                format!("{}: takes {}, written by {by:?}", name(l), r.home(*b))
                            });
                        }
                        let own = r.ranks(*b).iter().any(|x| match said {
                            Some(q) => *x == q,
                            None => ranks.contains(x),
                        });
                        // An argument of one chip lies there, whoever wrote it: a weight of another
                        // chip gives wrong words and nothing else.
                        let excused = said.is_none() && !by.contains(&Runs::Program);
                        out.ask(OWN_RANK, own || excused, || {
                            format!(
                                "{}: takes {} for ranks {ranks:?}, written by {by:?}",
                                name(l),
                                r.home(*b)
                            )
                        });
                        if ranks.len() == 1 {
                            let of = readers
                                .entry(k)
                                .or_insert_with(|| (BTreeSet::new(), r.home(*b)));
                            of.0.extend(&ranks);
                        }
                    }
                    for (n, port) in c.inputs.iter().enumerate() {
                        let Some(b) = port.view.cells.first().map(|c| c.buffer) else {
                            continue;
                        };
                        let given = places.iter().filter(|p| p.0 == b);
                        match bytes_of(&port.view, &port.view.cells, b, &r.most) {
                            Some(its) => {
                                let ok = given.clone().any(|p| {
                                    let to = p.1 + range(*p).2;
                                    has_all(its.clone(), p.1, to)
                                });
                                out.ask(WHOLE_PORT, ok, || {
                                    format!("{}: port {n}, {}", name(l), r.home(b))
                                });
                            }
                            None if port.view.guards.is_empty()
                                && port.view.cells.iter().all(|c| c.offset.words.is_empty()) =>
                            {
                                out.ask(WHOLE_PORT, false, || {
                                    format!("{}: port {n} has holes, {}", name(l), r.home(b))
                                });
                            }
                            None => {
                                let of = program(l).map_or("a merged program", |b| b.entry);
                                *by_words.entry(of).or_insert(0) += 1;
                            }
                        }
                    }
                    let rank_of = |b: BufferIxWire| {
                        let at = places.iter().position(|p| p.0 == b)?;
                        program(l).filter(|_| named)?.args.get(at)?.2
                    };
                    let chips = chips_of_nodes(d, c, &rank_of);
                    for (n, chip) in chips.iter().enumerate() {
                        out.ask(OWN_VALUES, chip.is_ok(), || {
                            format!("{}: node {n}, {}", name(l), chip.as_ref().expect_err("why"))
                        });
                    }
                    for (n, o) in c.outputs.iter().enumerate() {
                        let its = o.view.cells.first().and_then(|x| rank_of(x.buffer));
                        let made = match &o.source {
                            OperandWire::Input(p) => c.inputs[*p as usize]
                                .view
                                .cells
                                .first()
                                .and_then(|x| rank_of(x.buffer))
                                .map(Chip::One),
                            OperandWire::Body(b) => chips[*b as usize]
                                .as_ref()
                                .ok()
                                .copied()
                                .filter(|c| *c != Chip::Any),
                            OperandWire::Carry { .. } | OperandWire::Extended { .. } => None,
                        };
                        let ok = match made {
                            Some(Chip::One(q)) => its == Some(q),
                            _ => true,
                        };
                        out.ask(OWN_RESULT, ok, || {
                            format!("{}: result {n} on rank {its:?}, made by {made:?}", name(l))
                        });
                    }
                    for (n, (node, body)) in binding.body_nodes.iter().zip(&c.body).enumerate() {
                        let cut =
                            matches!(d.cert[node.base.0 as usize], RewriteWire::Partition { .. });
                        if cut && node.sub > 0 {
                            let me = OperandWire::Body(n as u64);
                            let stored = c.outputs.iter().any(|o| o.source == me);
                            let joined = c.body[n + 1..].iter().any(|b| b.args.contains(&me));
                            out.ask(PART_STORED, stored || joined, || {
                                format!("{}: part {} of node {}", name(l), node.sub, node.base.0)
                            });
                        }
                        let op = &d.policy.ops[body.op as usize].id;
                        let taken = op.contains("slice") && {
                            let of = ports_under(c, n);
                            let mut all = of.iter().flat_map(|p| &c.inputs[*p].view.cells);
                            all.any(|x| {
                                writers
                                    .get(&key(r, x.buffer))
                                    .is_some_and(|by| by.contains(&Runs::Program))
                            })
                        };
                        out.ask(NO_SLICE, !taken, || format!("{}: {op}", name(l)));
                        if op.contains("slice") {
                            *slices.entry(op.clone()).or_insert(0) += 1;
                        }
                    }
                }
            }
        }
    }
    out.notes.push(format!(
        "03: {apart} arguments lie behind the first byte of an upload block"
    ));
    out.notes.push(format!(
        "06: ports whose bytes a word names, by program: {by_words:?}"
    ));
    out.notes
        .push(format!("06c: operators that take a slice: {slices:?}"));
    several(&mut out, &readers, &writers);
    one_array(&mut out, &plans, shown, &key, &copied, &by_program);
    out
}

/// Whose a value inside a program is.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Chip {
    /// One chip's own.
    One(u64),
    /// Every chip's: joined from all of them, of what the host wrote for all, or a row's token.
    Any,
}

/// For each node of a program over all ranks the chip whose value it makes, or what it takes from
/// two.
fn chips_of_nodes(
    d: &DeploymentWire,
    c: &ContractWire,
    rank_of: &dyn Fn(BufferIxWire) -> Option<u64>,
) -> Vec<Result<Chip, String>> {
    let mut all: Vec<Result<Chip, String>> = vec![];
    for n in &c.body {
        let of_port = |p: u64| {
            let rank = c.inputs[p as usize]
                .view
                .cells
                .first()
                .and_then(|x| rank_of(x.buffer));
            rank.map_or(Chip::Any, Chip::One)
        };
        let of = |a: &OperandWire| match a {
            OperandWire::Input(p) => vec![of_port(*p)],
            OperandWire::Body(b) => vec![all[*b as usize].clone().unwrap_or(Chip::Any)],
            OperandWire::Carry { init, body, .. } | OperandWire::Extended { init, body, .. } => {
                vec![
                    of_port(*init),
                    all[*body as usize].clone().unwrap_or(Chip::Any),
                ]
            }
        };
        let taken: Vec<Chip> = n.args.iter().flat_map(of).collect();
        let own: BTreeSet<u64> = taken
            .iter()
            .filter_map(|c| match c {
                Chip::One(q) => Some(*q),
                Chip::Any => None,
            })
            .collect();
        let op = &d.policy.ops[n.op as usize].id;
        let joins = (op == "coral/add" || op == "coral/concat") && taken.len() == RANKS;
        let in_order = || taken.iter().zip(0..).all(|(c, r)| *c == Chip::One(r));
        if op == "coral/feed-word" {
            // Its program gives the token to every chip, and the picks are chip 0's.
            all.push(match own.iter().all(|q| *q == 0) {
                true => Ok(Chip::Any),
                false => Err(format!("{op} of {taken:?}")),
            });
            continue;
        }
        all.push(match own.len() {
            0 => Ok(Chip::Any),
            1 => Ok(Chip::One(own.into_iter().next().expect("one"))),
            _ if joins && in_order() => Ok(Chip::Any),
            _ => Err(format!("{op} of {taken:?}")),
        });
    }
    all
}

/// The ports that node `node` of the body rests on, through the nodes that it reads.
fn ports_under(c: &ContractWire, node: usize) -> BTreeSet<usize> {
    let (mut found, mut left, mut seen) = (BTreeSet::new(), vec![node], BTreeSet::new());
    while let Some(n) = left.pop() {
        if !seen.insert(n) {
            continue;
        }
        for a in &c.body[n].args {
            match a {
                OperandWire::Input(p) => drop(found.insert(*p as usize)),
                OperandWire::Body(b) => left.push(*b as usize),
                OperandWire::Carry { init, body, .. }
                | OperandWire::Extended { init, body, .. } => {
                    found.insert(*init as usize);
                    left.push(*body as usize);
                }
            }
        }
    }
    found
}

/// Which buffers several ranks read, each kind once, and who writes it.
fn several(
    out: &mut Asked,
    readers: &BTreeMap<Key, (BTreeSet<u64>, String)>,
    writers: &BTreeMap<Key, BTreeSet<Runs>>,
) {
    let mut kinds: BTreeMap<(String, String), usize> = BTreeMap::new();
    for (k, (ranks, home)) in readers.iter().filter(|(_, r)| r.0.len() > 1) {
        let by = writers.get(k).cloned().unwrap_or_default();
        out.ask(HOSTS_ALONE, !by.contains(&Runs::Program), || {
            format!("{home}: read by ranks {ranks:?}, written by {by:?}")
        });
        *kinds
            .entry((
                home.clone(),
                format!("read by ranks {ranks:?}, written by {by:?}"),
            ))
            .or_insert(0) += 1;
    }
    out.notes.push(format!(
        "05: {} kinds of buffers that several ranks read",
        kinds.len()
    ));
    for ((home, how), n) in kinds {
        out.notes.push(format!("05: {home}: {how} ({n} buffers)"));
    }
}

/// Whether the argument `param` of `program` is the page table.
fn is_page_table(program: &str, param: &str) -> bool {
    param == "table" && program.trim_start_matches("all8_").starts_with("attend_")
}

/// The facts of an array over all programs: one shape and element (07), one width (11).
fn one_array(
    out: &mut Asked,
    plans: &[Read<'_>],
    shown: &[Shown],
    key: &dyn Fn(&Read<'_>, BufferIxWire) -> Key,
    copied: &BTreeSet<Key>,
    by_program: &BTreeSet<Key>,
) {
    type Said = BTreeSet<(&'static str, &'static str, Array)>;
    let mut all: BTreeMap<(Key, u64), (Said, String)> = BTreeMap::new();
    for (r, shown) in plans.iter().zip(shown) {
        for ((b, from), said) in shown {
            let its = all.entry((key(r, *b), *from)).or_insert_with(|| {
                (
                    Said::new(),
                    format!("plan {} {:?}, {}", r.at, r.role, r.home(*b)),
                )
            });
            its.0.extend(said.iter().cloned());
            if !r.in_block(*b) {
                for (program, param, array) in said {
                    let bytes = r.storage(*b).2;
                    if is_page_table(program, param) {
                        let PlanRole::Serving(step) = r.role else {
                            panic!("{program} in a plan that serves no step")
                        };
                        let of_step = array.shape[0] == step.requests && array.bytes() <= bytes;
                        out.ask(TABLE, of_step && *from == 0, || {
                            format!("{program}: {array:?} in {bytes} bytes, {step:?}")
                        });
                        continue;
                    }
                    out.ask(LENGTH, array.bytes() == bytes && *from == 0, || {
                        format!(
                            "{program}, {param}: {array:?} in {bytes} bytes of {}",
                            r.home(*b)
                        )
                    });
                }
            }
        }
    }
    let mut pairs: BTreeMap<String, usize> = BTreeMap::new();
    let mut elements: BTreeMap<Vec<&str>, usize> = BTreeMap::new();
    let mut named: BTreeSet<String> = BTreeSet::new();
    for ((k, _), (said, home)) in &all {
        let every: Vec<_> = said.iter().collect();
        // Each step's programs have other rows of the page table, and the check of the backend asks
        // of such bytes the number format alone (`mean_the_same`, compiled-fit).
        let (fact, same) = if every.iter().all(|s| is_page_table(s.0, s.1)) {
            let of = |a: &Array| (a.element, a.shape[1..].to_vec());
            (TABLE, every.iter().all(|s| of(&s.2) == of(&every[0].2)))
        } else {
            (ONE_ARRAY, every.iter().all(|s| s.2 == every[0].2))
        };
        out.ask(fact, same, || format!("{home}: {every:?}"));
        for (at, a) in every.iter().enumerate() {
            for b in every[at + 1..].iter().filter(|b| b.2 != a.2) {
                let show = |s: &(&str, &str, Array)| {
                    format!("{} {} {}{:?}", s.0, s.1, s.2.element, s.2.shape)
                };
                *pairs
                    .entry(format!("{} | {}", show(a), show(b)))
                    .or_insert(0) += 1;
            }
        }
        let is_table = said.iter().any(|s| {
            let of = s.0.strip_prefix("all8_").unwrap_or(s.0);
            slot_of(s.1).0 == "table" && (of.starts_with("embed_") || of.starts_with("angles_"))
        });
        if by_program.contains(k) || is_table {
            named.extend(said.iter().map(|s| format!("{} {}", s.0, slot_of(s.1).0)));
            let widths: BTreeSet<u64> = said.iter().map(|s| s.2.width()).collect();
            let whole = said.iter().all(|s| s.2.element != "bf16");
            out.ask(WIDTH, widths.len() == 1 && whole, || {
                format!("{home}: {said:?}")
            });
        }
        if copied.contains(k) {
            let names: BTreeSet<&str> = said.iter().map(|s| s.2.element).collect();
            out.ask(NAME, names.len() == 1, || format!("{home}: {names:?}"));
            *elements.entry(names.into_iter().collect()).or_insert(0) += 1;
        }
    }
    out.notes.push(format!(
        "07: {} pairs of arguments see one place in two shapes",
        pairs.len()
    ));
    for (pair, places) in pairs {
        out.notes.push(format!("07: {pair} ({places} places)"));
    }
    out.notes.push(format!(
        "11: arguments that have to be whole numbers in every text: {named:?}"
    ));
    out.notes.push(format!(
        "11: elements of what is copied or in place, by the rule: {elements:?}"
    ));
}

pub fn told(what: &str, p: &Plans, shown: &[Shown]) -> Asked {
    let units: Vec<_> = p.deployment.plans.iter().map(|p| p.units.len()).collect();
    let roles: Vec<_> = p.plans.iter().map(|o| format!("{:?}", o.role)).collect();
    eprintln!("PLANS {what}: units {units:?} of {roles:?}");
    let asked = ask(p, shown);
    asked.tell(what);
    asked
}

/// **The eleven facts of the plans, N of N.**
#[test]
fn the_facts_hold_of_the_plans() {
    told("8 ranks", &PLANS, &shown(&PLANS)).holds_all();
}

/// The bytes of each kept array, the picks and those beside them, that plan `at` writes; an error
/// if a word or a guard names them.
fn writes_of_the_kept(
    p: &Plans,
    at: usize,
) -> Result<BTreeMap<BufferIxWire, Vec<(i64, i64)>>, String> {
    let r = Read::of(p, at);
    let mut all: BTreeMap<BufferIxWire, Vec<(i64, i64)>> = BTreeMap::new();
    let events = (0..r.plan.units.len()).flat_map(|u| &r.contract(u).events);
    for v in events.flat_map(|e| &e.writes) {
        let into: BTreeSet<BufferIxWire> = v.write_units.iter().map(|c| c.buffer).collect();
        for b in into.into_iter().filter(|b| r.is_kept(*b)) {
            let bytes = bytes_of(v, &v.write_units, b, &r.most);
            let bytes = bytes.ok_or_else(|| format!("{}: not plain", r.home(b)))?;
            all.entry(b).or_default().extend(bytes);
        }
    }
    Ok(all)
}

/// Whether plan `at` writes the first `requests` numbers of the picks, whole, and nothing behind
/// them, though they have a place for every request of the server. The seven arrays beside them are
/// nobody's number, and a step says that it writes all of each.
fn writes_its_own_picks_alone(p: &Plans, at: usize, requests: u64) -> Result<(), String> {
    let r = Read::of(p, at);
    let all = writes_of_the_kept(p, at)?;
    if all.len() != RANKS {
        return Err(format!("{} arrays are written", all.len()));
    }
    for (b, bytes) in all {
        if r.storage(b).2 != 8 * Of::REQUESTS {
            return Err(format!("{}: another length", r.home(b)));
        }
        let (what, own) = if r.is_picks(b) {
            ("the picks", requests)
        } else {
            ("an array beside the picks", Of::REQUESTS)
        };
        if bytes != [(0, 8 * own as i64)] {
            return Err(format!("{what}, {}: writes the bytes {bytes:?}", r.home(b)));
        }
    }
    Ok(())
}

/// **A step writes the picks of as many requests as it takes at the most, the first of the one kept
/// array, and no others**: so a step for few requests leaves the picks of all behind them as they
/// were. That the program gives them back in their place the test of the programs' data says
/// (`sizes`). Planted at each size with fewer: the contract writes one pick more.
#[test]
fn a_step_writes_the_first_picks_and_no_others() {
    if !Of::FED {
        return;
    }
    let (mut asked, mut fewer) = (0, 0);
    for (at, plan) in PLANS.plans.iter().enumerate() {
        let PlanRole::Serving(size) = plan.role else {
            continue;
        };
        let said = writes_its_own_picks_alone(&PLANS, at, size.requests);
        assert_eq!(said, Ok(()), "{size:?}");
        asked += 1;
        if size.requests == Of::REQUESTS {
            continue;
        }
        let mut p = PLANS.clone_plans();
        let homes = &p.plans[at].homes;
        let is = |h: &Home| matches!(h, Home::Shared(n) if n == "last_picks");
        let picks = homes.iter().find(|h| is(&h.1)).expect("the picks").2;
        let units = p.deployment.plans[at].units.iter().map(|u| u.contract.0);
        for c in units.collect::<BTreeSet<_>>() {
            let events = p.deployment.contracts[c as usize].events.iter_mut();
            for v in events.flat_map(|e| &mut e.writes) {
                if v.write_units.iter().any(|x| x.buffer == picks) {
                    v.bounds[0].constant += 1;
                }
            }
        }
        let why = writes_its_own_picks_alone(&p, at, size.requests).expect_err("one more");
        let more = format!("writes the bytes [(0, {})]", 8 * (size.requests + 1));
        assert!(
            why.starts_with("the picks, ") && why.contains(&more),
            "{size:?}: {why}"
        );
        fewer += 1;
    }
    println!("PICKS {asked} steps write their own picks alone, {fewer} of them fewer than are kept; {fewer} of {fewer} planted faults seen");
    assert!(asked == Of::STEPS.len() && fewer > 0);
}

/// The first launch in plan `at` of a program whose name begins with one of `stems`, over all ranks
/// or with a result on rank `rank`: plan, contract.
fn launch_of(p: &Plans, at: usize, stems: &[&str], rank: u64) -> (usize, usize) {
    let r = Read::of(p, at);
    for (u, unit) in r.plan.units.iter().enumerate() {
        let e = &r.contract(u).events[0];
        let is = |l: &LaunchWire| {
            let stem = program(l).map(|b| b.entry.strip_prefix("all8_").unwrap_or(b.entry));
            runs(r.d, l) == Runs::Program
                && stem.is_some_and(|b| stems.iter().any(|s| b.starts_with(s)))
        };
        let on = || written(e).iter().any(|b| r.ranks(*b).contains(&rank));
        if e.launches.first().is_some_and(is) && on() {
            return (at, unit.contract.0 as usize);
        }
    }
    panic!("no launch of {stems:?} on rank {rank} in plan {at}");
}

/// The place of the argument `name` in a contract's launch: that of rank `rank`, if the program is
/// over all ranks.
fn slot(p: &Plans, contract: usize, name: &str, rank: u64) -> usize {
    let l = &p.deployment.contracts[contract].events[0].launches[0];
    let known = program(l).expect("a program");
    let is =
        |a: &(&str, Array, Option<u64>)| slot_of(a.0).0 == name && a.2.is_none_or(|r| r == rank);
    known.args.iter().position(is).expect("an argument")
}

/// The buffer of that argument.
fn argument(p: &Plans, contract: usize, name: &str, rank: u64) -> BufferIxWire {
    let l = &p.deployment.contracts[contract].events[0].launches[0];
    place(&l.args[slot(p, contract, name, rank)])
        .expect("a place")
        .0
}

/// Makes the first upload of plan `at` write into `result`.
pub fn upload_into(p: &mut Plans, at: usize, result: BufferIxWire) {
    let copy = {
        let r = Read::of(p, at);
        let is = |u: &usize| {
            let e = &r.contract(*u).events[0];
            runs(r.d, &e.launches[0]) == Runs::Copy && written(e).iter().all(|b| r.on_chip(*b))
        };
        let u = (0..r.plan.units.len()).find(is).expect("an upload");
        r.plan.units[u].contract.0 as usize
    };
    let v = &mut p.deployment.contracts[copy].events[0].writes[0];
    let cells = v.cells.iter_mut().chain(&mut v.write_units);
    cells.for_each(|c| c.buffer = result);
}

/// A fact, and a fault for it in the plan of that number.
pub type Fault = (&'static str, fn(&mut Plans, usize));

/// One planted fault for each fact, which has to see it.
const FAULTS: &[Fault] = &[
    (ONE_DEVICE, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        let d = &mut p.deployment;
        let chip = d.devices[1].clone();
        d.devices.push(chip);
        d.contracts[c].events[0].launches[0].device = d.devices.len() as u64 - 1;
    }),
    (ONE_LAUNCH, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        let all = &mut p.deployment.contracts[c].events[0].launches;
        all.push(all[0].clone());
    }),
    (ONE_EVENT, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        let all = &mut p.deployment.contracts[c].events;
        all.push(all[0].clone());
    }),
    (GRID, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        p.deployment.contracts[c].events[0].launches[0].grid[0]
            .linear
            .constant = 2;
    }),
    (ALONE, |p, at| {
        // A result where an earlier program has its own: no launch names both.
        let ((at, norm), (other, embed)) = (
            launch_of(p, at, &["norm_"], 1),
            launch_of(p, at, &["embed_"], 1),
        );
        assert_eq!(at, other);
        let (y, out) = (argument(p, norm, "y", 1), argument(p, embed, "out", 1));
        let all = &mut p.deployment.plans[at].frame.buffers;
        all[out.0 as usize] = all[y.0 as usize].clone();
    }),
    (POINTERS, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        p.deployment.contracts[c].events[0].launches[0].args[0] = ArgWire::Null;
    }),
    (ONE_RESULT, |p, at| {
        let (_, c) = launch_of(p, at, &["sum8_", "products_summed_"], 0);
        let (six, seven) = (slot(p, c, "y", 6), slot(p, c, "y", 7));
        // The trial's own join says its ranks by the names too.
        let args = &mut p.deployment.contracts[c].events[0].launches[0].args;
        args[seven] = args[six].clone();
    }),
    (ONE_RESULT, |p, at| {
        // Two ranks' results exchanged: each is still one argument.
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        let (one, two) = (slot(p, c, "y", 0), slot(p, c, "y", 1));
        p.deployment.contracts[c].events[0].launches[0]
            .args
            .swap(one, two);
    }),
    (OWN_RANK, |p, at| {
        let ((_, one), (_, two)) = (
            launch_of(p, at, &["gate_"], 0),
            launch_of(p, at, &["gate_"], 1),
        );
        let (from, to) = (slot(p, one, "gate", 0), slot(p, two, "gate", 1));
        let of = p.deployment.contracts[one].events[0].launches[0].args[from].clone();
        p.deployment.contracts[two].events[0].launches[0].args[to] = of;
    }),
    // Rank 1 is given rank 0's weight, which only the host wrote.
    (OWN_RANK, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        let (from, to) = (slot(p, c, "w", 0), slot(p, c, "w", 1));
        let args = &mut p.deployment.contracts[c].events[0].launches[0].args;
        args[to] = args[from].clone();
    }),
    (HOSTS_ALONE, |p, at| {
        // The first rank's norm as the positions of all.
        let (_, norm) = launch_of(p, at, &["norm_"], 0);
        let from = slot(p, norm, "y", 0);
        let of = p.deployment.contracts[norm].events[0].launches[0].args[from].clone();
        let (_, turned) = launch_of(p, at, &["angles_"], 1);
        let to = slot(p, turned, "pos", 1);
        p.deployment.contracts[turned].events[0].launches[0].args[to] = of;
    }),
    (WHOLE_PORT, |p, at| {
        let (_, c) = launch_of(p, at, &["product_k4096_n512"], 1);
        let x = argument(p, c, "x", 1);
        let mut ports = p.deployment.contracts[c].inputs.iter_mut();
        let port = ports.find(|q| q.view.cells[0].buffer == x).expect("a port");
        port.view.bounds[2].constant /= 2;
    }),
    (PART_STORED, |p, at| {
        let (_, c) = launch_of(p, at, &["product_k4096_n512"], 1);
        p.deployment.contracts[c].outputs[0].source = OperandWire::Input(0);
    }),
    (OWN_VALUES, |p, at| {
        // Rank 1's row times rank 2's weight.
        let (_, c) = launch_of(p, at, &["product_k4096_n512"], 1);
        let c = &mut p.deployment.contracts[c].body;
        c[1].args[1] = c[2].args[1].clone();
    }),
    (OWN_RESULT, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        p.deployment.contracts[c].outputs[1].source = OperandWire::Body(2);
    }),
    (NO_SLICE, |p, at| {
        let slice = p
            .deployment
            .policy
            .ops
            .iter()
            .position(|o| o.id.contains("slice"));
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        p.deployment.contracts[c].body[0].op = slice.expect("an operator that slices") as u64;
    }),
    (COPY_WHOLE, |p, at| {
        let (at, c) = launch_of(p, at, &["norm_"], 1);
        let result = argument(p, c, "y", 1);
        upload_into(p, at, result);
    }),
    (ONE_ARRAY, |p, at| {
        let (_, c) = launch_of(p, at, &["turn_h4_"], 1);
        let entry = program(&p.deployment.contracts[c].events[0].launches[0])
            .expect("a turn")
            .entry;
        let other = table_digest_of(&entry.replace("_h4_", "_h1_")).expect("a program");
        p.deployment.contracts[c].events[0].launches[0].digest = other.to_vec();
    }),
    (IN_PLACE, |p, at| {
        let (at, c) = launch_of(p, at, &["keep_"], 1);
        let (k, pool) = (argument(p, c, "k", 1), argument(p, c, "pool", 1));
        let all = &mut p.deployment.plans[at].frame.buffers;
        all[k.0 as usize] = all[pool.0 as usize].clone();
    }),
    (FRESH, |p, at| {
        let (at, c) = launch_of(p, at, &["norm_"], 1);
        let (x, y) = (argument(p, c, "x", 1), argument(p, c, "y", 1));
        let all = &mut p.deployment.plans[at].frame.buffers;
        all[y.0 as usize] = all[x.0 as usize].clone();
    }),
    (EVERY_BYTE, |p, at| {
        let (_, c) = launch_of(p, at, &["norm_"], 1);
        p.deployment.contracts[c].events[0].writes[0].bounds[0].constant -= 1;
    }),
    (NAME, |p, at| {
        // The first operator of a step reads whole numbers of 32 bits: the tokens, or where each
        // one is.
        let (first, name) = match Of::FED {
            true => ("feed_once_", "src"),
            false => ("embed_", "tok"),
        };
        let ((_, first), (_, pos)) = (
            launch_of(p, at, &[first], 1),
            launch_of(p, at, &["angles_"], 1),
        );
        let (from, to) = (slot(p, pos, "pos", 1), slot(p, first, name, 1));
        let of = p.deployment.contracts[pos].events[0].launches[0].args[from].clone();
        p.deployment.contracts[first].events[0].launches[0].args[to] = of;
    }),
];

/// Those of the picks that stay for the next step, for a target that has them.
const OF_THE_PICKS: &[Fault] = &[
    // Chip 1's picks are taken for the tokens of all.
    (OWN_VALUES, |p, at| {
        let (_, c) = launch_of(p, at, &["feed_once_"], 1);
        let (one, two) = (argument(p, c, "last", 0), argument(p, c, "last", 1));
        let ports = p.deployment.contracts[c].inputs.iter_mut();
        for cell in ports.flat_map(|p| &mut p.view.cells) {
            if cell.buffer == one {
                cell.buffer = two;
            }
        }
    }),
    // The picks for the next step lie where the sampler's words do.
    (IN_PLACE, |p, at| {
        let (_, c) = launch_of(p, at, &["heads_once_", "picked_heads_once_"], 0);
        let (x, out) = (argument(p, c, "x", 0), argument(p, c, "out", 0));
        let all = &mut p.deployment.plans[at].frame.buffers;
        all[x.0 as usize] = all[out.0 as usize].clone();
    }),
];

/// What is wrong in what a program says of an array: the fact that has to see it, the program, the
/// argument, and the change.
pub type Wrong = (&'static str, &'static str, &'static str, fn(&mut Array));

/// Fewer rows than the buffer has; heads apart, for the device compares shapes; and a table of
/// floats. Of the page table half the rows of the step's requests.
const WRONG: &[Wrong] = &[
    (LENGTH, "norm_", "y", |a| a.shape[0] /= 2),
    (TABLE, "attend_", "table", |a| a.shape[0] /= 2),
    (TABLE, "attend_", "table", |a| a.element = "u32"),
    (ONE_ARRAY, "turn_h4_", "x", |a| {
        a.shape = vec![a.shape[0], 4, a.shape[1] / 4]
    }),
    (WIDTH, "embed_", "table", |a| a.element = "bf16"),
];

/// Every fault of [`FAULTS`] is seen by its fact.
#[test]
fn a_planted_fault_is_seen_by_its_fact() {
    let picks = if Of::FED { OF_THE_PICKS } else { &[] };
    each_is_seen(&PLANS, &[FAULTS, picks].concat(), WRONG, (&[], &[]));
}

/// One case of [`each_is_seen`]: a fault in a plan, or in what its programs say of an array.
enum Planted<'a> {
    InPlan(&'a Fault),
    InArray(&'a Wrong),
}

/// Every fault of `faults` and of `wrong` in `clean`, planted in the plan of each step size, is
/// seen by its fact, and no fact goes without one. `between` are faults between two programs of a
/// step: they are planted where a step has two, and counted where it has one.
pub fn each_is_seen(
    clean: &Plans,
    faults: &[Fault],
    wrong: &[Wrong],
    between: (&[Fault], &[Wrong]),
) {
    let before = ask(clean, &shown(clean));
    let steps: Vec<usize> = (0..clean.plans.len())
        .filter(|at| matches!(clean.plans[*at].role, PlanRole::Serving(_)))
        .collect();
    let share = |t: &Tally| t.all - t.good;
    let in_plan = |fact: &'static str, at: usize, plant: fn(&mut Plans, usize)| {
        let mut p = clean.clone_plans();
        plant(&mut p, at);
        assert!(
            p.deployment != clean.deployment,
            "{fact}, plan {at}: nothing is planted"
        );
        let after = ask(&p, &shown(&p));
        let (was, is) = (&before.facts[fact], &after.facts[fact]);
        eprintln!(
            "PLANT {fact}, plan {at}: fails {} before, {} with the fault; first: {:?}",
            share(was),
            share(is),
            is.first
        );
        (share(is) <= share(was)).then_some((fact, at))
    };
    let in_array = |(fact, stem, name, change): &Wrong, at: usize| {
        let mut other = shown(clean);
        let takes = |s: &&mut Said| s.0.contains(stem) && slot_of(s.1).0 == *name;
        let one = other[at].values_mut().flatten().find(takes);
        change(&mut one.expect("an argument").2);
        let seen = &ask(clean, &other).facts[fact];
        eprintln!(
            "PLANT {fact}, plan {at}, {stem} {name}: {} of {}; first: {:?}",
            seen.good, seen.all, seen.first
        );
        (seen.good == seen.all).then_some((*fact, at))
    };
    let several = |at: &usize| {
        let units = &clean.deployment.plans[*at].units;
        let programs = units.iter().filter(|u| {
            let c = &clean.deployment.contracts[u.contract.0 as usize];
            let mut launches = c.events.iter().flat_map(|e| &e.launches);
            launches.any(|l| runs(&clean.deployment, l) == Runs::Program)
        });
        programs.count() > 1
    };
    let two: Vec<usize> = steps.iter().copied().filter(several).collect();
    let mut cases: Vec<(Planted<'_>, usize)> = vec![];
    for ((faults, wrong), steps) in [((faults, wrong), &steps), (between, &two)] {
        for at in steps {
            cases.extend(faults.iter().map(|f| (Planted::InPlan(f), *at)));
            cases.extend(wrong.iter().map(|w| (Planted::InArray(w), *at)));
        }
    }
    let later = between.0.len() + between.1.len();
    if later > 0 {
        eprintln!(
            "BETWEEN two programs of a step: {later} faults, asked in {} step sizes; {} have one program and none to plant them in",
            two.len(),
            steps.len() - two.len()
        );
        assert!(!two.is_empty(), "no step has two programs");
    }
    let next = std::sync::atomic::AtomicUsize::new(0);
    let hand = || {
        let mut unseen = vec![];
        while let Some((what, at)) =
            cases.get(next.fetch_add(1, std::sync::atomic::Ordering::Relaxed))
        {
            unseen.extend(match what {
                Planted::InPlan((fact, plant)) => in_plan(fact, *at, *plant),
                Planted::InArray(wrong) => in_array(wrong, *at),
            });
        }
        unseen
    };
    let unseen: Vec<_> = std::thread::scope(|s| {
        let hands: Vec<_> = (0..8).map(|_| s.spawn(hand)).collect();
        hands
            .into_iter()
            .flat_map(|h| h.join().expect("a hand"))
            .collect()
    });
    eprintln!(
        "PLANTED {} faults in each of {} step sizes: {} of {} seen",
        faults.len() + wrong.len(),
        steps.len(),
        cases.len() - unseen.len(),
        cases.len()
    );
    assert_eq!(unseen, vec![]);
    // No fact goes without a fault.
    let planted: BTreeSet<&str> = [faults, between.0]
        .concat()
        .iter()
        .map(|f| f.0)
        .chain([wrong, between.1].concat().iter().map(|w| w.0))
        .collect();
    let all: BTreeSet<&str> = before.facts.keys().copied().collect();
    assert_eq!(planted, all);
}
