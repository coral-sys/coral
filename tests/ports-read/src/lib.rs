//! **Each cell that a port of a declared kernel shows lies in a read that its contract states**,
//! for the kernels of any library: a card of this repository or one from outside, with no list of
//! targets. The plan verifier compares inputs with the stated reads by buffer alone (the trusted
//! page `kernel-contracts`, "What nobody compares"); this is the test that keeps that gap from
//! growing, and the one that the author of an outside library runs on it ([`ports_read`]).
//!
//! A cell is inside by the proved check that a masked cell is read
//! (`coral_plan_devices::declared::check_masked_read`, with the port's cell in the place of the
//! masked one), by the proved check of an output where the facts of the contract give it, by
//! arithmetic that proposes a point of the read and checks it ([`reckon`]), or by the facts of a
//! contract on a list ([`lists`]).
use coral_plan_devices::declared::check_masked_read;
use coral_plan_devices::outputs::check_outputs_written_in;
use coral_plan_ir::data::{
    AffineData, ContractData, EventData, OperandData, OutputData, PortData, VarData, ViewData,
};
use coral_plan_ir::plugin::kernels::DeclaredKernel;
use reckon::Fact;
use std::collections::{BTreeMap, BTreeSet};

pub mod each_point;
pub mod lists;
pub mod reckon;

/// The cells of `p`, each alone, at the points where a member of an item is: the conditions of the
/// view, those of the pinned coordinate, and that the member is below the item's number of them.
pub fn cells(p: &PortData) -> Vec<ViewData> {
    let mut v = p.view.clone();
    if let Some(pin) = &p.pin {
        v.guards.extend(pin.guards.iter().cloned());
    }
    let mut member: AffineData = p.members.clone();
    member.linear.constant -= 1;
    member.linear.terms.push((-1, VarData::Dim(1)));
    v.guards.push(member);
    let one = |c: &_| {
        let mut v = v.clone();
        v.cells = vec![std::clone::Clone::clone(c)];
        v
    };
    p.view.cells.iter().map(one).collect()
}

/// The contract that stores `v` and writes what `x` reads: the check that an output lies in the
/// writes says of it whether the cells of `v` lie in the reads of `x`, for every argument in range
/// and every memory in which the facts hold that `x` asks.
pub fn stored(x: &DeclaredKernel, v: &ViewData) -> ContractData {
    let written = |r: &ViewData| {
        let mut w = r.clone();
        w.write_units = w.cells.clone();
        w
    };
    let event = |e: &EventData| EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes: e.reads.iter().map(written).collect(),
        int_pre: e.int_pre.clone(),
        int_post: vec![],
    };
    let out = OutputData {
        view: v.clone(),
        source: OperandData::Input(0),
        live: vec![],
        pin: None,
    };
    ContractData {
        events: x.contract.events.iter().map(event).collect(),
        items: x.contract.items.clone(),
        inputs: vec![],
        body: vec![],
        outputs: vec![out],
    }
}

/// What is said of a cell of a port.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug)]
pub enum CellKind {
    /// Inside, by the proved check of a masked cell.
    AsMasked,
    /// Inside, by the proved check of an output.
    AsOutput,
    /// Inside, by arithmetic ([`reckon`]).
    Reckoned,
    /// Inside, by arithmetic and the facts of the contract on a list ([`lists`]).
    ByFacts,
    /// It shows more than is read, and what the operator counts of it is inside, by such facts.
    NotAllCount,
    /// No event states a read of its buffer, also where a fact gives its numbers from others that
    /// are read.
    NoRead,
    /// Of none of the above: not decided.
    Open,
}

/// The reads of the buffer of `v` that the events state, a cell each.
pub fn reads_of(x: &DeclaredKernel, v: &ViewData) -> Vec<ViewData> {
    let mut own = vec![];
    for r in x.contract.events.iter().flat_map(|e| &e.reads) {
        for c in r.cells.iter().filter(|c| c.buffer.0 == v.cells[0].buffer.0) {
            let mut one = r.clone();
            one.cells = vec![c.clone()];
            own.push(one);
        }
    }
    own
}

/// What is said of cell view `v` of a port of `x`: inside by which check, in no read of its buffer,
/// or open. `x`'s masked cells are left as `v` alone.
pub fn kind_of(x: &mut DeclaredKernel, v: ViewData) -> CellKind {
    let c = stored(x, &v);
    let own = reads_of(x, &v);
    x.masked = vec![v];
    if x.params.iter().any(|(least, most)| least > most) {
        // No argument is in range, so a check over all of them says yes to anything.
        CellKind::Open
    } else if own.is_empty() {
        CellKind::NoRead
    } else if check_masked_read(x) {
        CellKind::AsMasked
    } else if check_outputs_written_in(&x.params, &c) {
        CellKind::AsOutput
    } else if own
        .iter()
        .any(|r| reckon::lies_in(&x.params, &x.masked[0], r))
    {
        CellKind::Reckoned
    } else {
        CellKind::Open
    }
}

/// The facts that the events of `x` ask or leave.
pub fn facts_of(x: &DeclaredKernel) -> Vec<Fact> {
    let events = x.contract.events.iter();
    let all = events.flat_map(|e| e.int_pre.iter().chain(&e.int_post));
    all.filter_map(Fact::of).collect()
}

/// [`kind_of`], and for a cell that stays open what the facts say that `kernel` reads by a list.
pub fn kind_by_facts(
    x: &mut DeclaredKernel,
    v: ViewData,
    (kernel, names): (&str, &[&str]),
    facts: &[Fact],
) -> CellKind {
    let kind = kind_of(x, v.clone());
    if kind != CellKind::Open {
        return kind;
    }
    let buffer = names[v.cells[0].buffer.0 as usize];
    let Some(listed) = lists::way(kernel, buffer, names, x, &v, facts) else {
        return CellKind::Open;
    };
    let blocks = listed.blocks.as_ref();
    if blocks.is_some_and(|b| b.not_shown(&x.params, facts).is_some()) {
        return CellKind::Open;
    }
    let reads = reads_of(x, &v);
    let inside =
        |r: &ViewData| reckon::not_shown_by(&x.params, &v, r, facts, &listed.way).is_none();
    match (reads.iter().any(inside), listed.not_all_count) {
        (false, _) => CellKind::Open,
        (true, false) => CellKind::ByFacts,
        (true, true) => CellKind::NotAllCount,
    }
}

/// Whether a start asks this cell already (`declared::rows_shown`): it goes by the item in steps,
/// and some event reads its buffer in steps of the same size. Of such a cell it asks the number of
/// rows and nothing else.
pub fn rows_are_asked(x: &DeclaredKernel, v: &ViewData) -> bool {
    let c = &v.cells[0];
    let by_item = |t: &&(i64, VarData)| matches!(t.1, VarData::Dim(0) | VarData::ItemDiv(1..));
    let steps: Vec<i64> = (c.offset.linear.terms.iter().filter(by_item))
        .map(|t| t.0)
        .collect();
    let reads = x.contract.events.iter().flat_map(|e| &e.reads);
    let cells = reads
        .flat_map(|r| &r.cells)
        .filter(|r| r.buffer.0 == c.buffer.0);
    let mut terms = cells.flat_map(|r| &r.offset.linear.terms);
    terms.any(|t| matches!(t.1, VarData::Dim(_)) && steps.contains(&t.0))
}

/// The reads of `x` in the buffer of `v`, and `v`, in short: what is left to look at.
pub fn form(x: &DeclaredKernel, v: &ViewData) -> String {
    let sum = |a: &AffineData| {
        let t: Vec<_> = a
            .linear
            .terms
            .iter()
            .map(|(n, v)| (*n, v.clone()))
            .collect();
        let w: Vec<_> = (a.words.iter())
            .map(|(n, w)| (*n, w.buffer.0, w.index.constant, w.index.terms.clone()))
            .collect();
        format!("{}+{:?}+{:?}", a.linear.constant, Said(t), Said(w))
    };
    let of = |v: &ViewData| {
        let bounds: Vec<_> = (v.bounds.iter())
            .map(|b| (b.constant, Said(b.terms.clone())))
            .collect();
        let guards: Vec<_> = v.guards.iter().map(sum).collect();
        let c = &v.cells[0];
        format!(
            "{}x{} over {bounds:?} if {guards:?}",
            sum(&c.offset),
            c.width
        )
    };
    let b = v.cells[0].buffer.0;
    let reads = x.contract.events.iter().flat_map(|e| &e.reads);
    let own: Vec<_> = reads
        .filter(|r| r.cells.iter().any(|c| c.buffer.0 == b))
        .collect();
    let own: Vec<_> = own.into_iter().map(of).collect();
    format!("PORT {} READS {own:?}", of(v))
}

/// Coordinates as `d0`, parameters as `p0`.
struct Said<T>(T);

impl std::fmt::Debug for Said<Vec<(i64, VarData)>> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (n, v) in &self.0 {
            match v {
                VarData::Dim(d) => write!(f, "{n}d{d} ")?,
                VarData::Param(p) => write!(f, "{n}p{} ", p.0)?,
                VarData::ItemDiv(m) => write!(f, "{n}t/{m} ")?,
                VarData::ItemMod(m) => write!(f, "{n}t%{m} ")?,
            }
        }
        Ok(())
    }
}

impl std::fmt::Debug for Said<Vec<(i64, u64, i64, Vec<(i64, VarData)>)>> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        for (n, b, at, by) in &self.0 {
            write!(f, "{n}b{b}[{at}+{:?}] ", Said(by.clone()))?;
        }
        Ok(())
    }
}

/// A kernel as a library declares it at one name, row and sizes, with the names of its buffers by
/// their numbers.
pub struct KernelAnswer {
    /// The declaration.
    pub kernel: DeclaredKernel,
    /// The name of each buffer, by its number.
    pub buffers: Vec<String>,
}

/// What a library declares for a name, a row and sizes; `None` where it declares nothing. An error
/// is an answer that is no kernel.
pub type Declares<'a> =
    &'a (dyn Fn(&str, u64, &[i64]) -> Option<Result<KernelAnswer, NoKernel>> + Sync);

/// Why an answer is no kernel.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum NoKernel {
    /// A parameter, this one, has no range at these sizes. A start makes no kernel of it either, so
    /// it is counted and is no answer.
    NoRange(String),
    /// Something else. It is a fault.
    Other(String),
}

/// One kernel of a library and the questions to ask of it: each a name (its own, or one of the
/// launches that run once a step), a row and sizes.
pub struct KernelAsks {
    /// The kernel's name, by which [`Report`] names it.
    pub name: String,
    /// How many rows it has, from 0 on: [`Report::rows`] says something of each.
    pub rows: u64,
    /// The rows that no plan may run, each with the reason.
    pub barred: Vec<(u64, String)>,
    /// Each question.
    pub asks: Vec<PortsAsk>,
}

/// One question of a kernel: a name (its own, or one of the launches that run once a step), a row
/// and sizes.
#[derive(Clone)]
pub struct PortsAsk {
    /// The name asked.
    pub name: String,
    /// The row asked.
    pub row: u64,
    /// The sizes asked.
    pub sizes: Vec<i64>,
}

/// What is said of a row of a kernel. Each row that [`KernelAsks::rows`] counts has one of these.
#[derive(Clone, PartialEq, Eq, Debug)]
pub enum RowSaid {
    /// It had an answer, and each cell of each was inside.
    Inside,
    /// It had an answer, and a cell of one was not inside, or one was no kernel for a reason that
    /// is a fault.
    Refused,
    /// It had no answer, and no plan may run it, for this reason.
    Barred(String),
    /// It had no answer at any size asked. Nothing is known of it, so it counts as a fault.
    Unknown,
}

/// What [`ports_read`] found.
#[derive(Default)]
pub struct Report {
    /// Cells by kind.
    pub by: BTreeMap<CellKind, usize>,
    /// What is said of each row of each kernel.
    pub rows: BTreeMap<(String, u64), RowSaid>,
    /// Kernels of which no row is counted, and rows that answer though their kernel does not count
    /// them.
    pub uncounted: BTreeSet<String>,
    /// Contracts asked, and those whose every cell is inside.
    pub contracts: usize,
    /// Those of [`Report::contracts`] whose every cell is inside.
    pub whole: usize,
    /// How many answers were no kernel because a parameter has no range there, and the first of
    /// them. None is a fault: a row that has no other answer is unknown.
    pub no_range: (usize, String),
    /// Answers that were no kernel for another reason.
    pub broken: BTreeSet<String>,
    /// Of each row that had an answer, whether every cell was inside at every size asked.
    pub answered: BTreeMap<(String, u64), bool>,
    /// The rows that answered under their kernel's own name. One that answers only under the name
    /// of its launches that run once a step is unknown.
    pub by_own_name: BTreeSet<(String, u64)>,
    /// Cells that `rows_shown` asks already.
    pub before: usize,
    /// Reckoned cells by kernel and buffer.
    pub sums: BTreeMap<String, usize>,
    /// What is left by kind, kernel and buffer: how many cells, and the first.
    pub left: BTreeMap<(CellKind, String, String), (usize, String)>,
}

impl Report {
    /// Both in one.
    fn join(mut self, other: Report) -> Report {
        other
            .by
            .into_iter()
            .for_each(|(k, n)| *self.by.entry(k).or_default() += n);
        (self.contracts, self.whole, self.before) = (
            self.contracts + other.contracts,
            self.whole + other.whole,
            self.before + other.before,
        );
        self.by_own_name.extend(other.by_own_name);
        for (k, all) in other.answered {
            *self.answered.entry(k).or_insert(true) &= all;
        }
        other
            .sums
            .into_iter()
            .for_each(|(k, n)| *self.sums.entry(k).or_default() += n);
        self.no_range.0 += other.no_range.0;
        if self.no_range.1.is_empty() {
            self.no_range.1 = other.no_range.1;
        }
        self.broken.extend(other.broken);
        for (k, (n, first)) in other.left {
            let of = self.left.entry(k).or_default();
            of.0 += n;
            if of.1.is_empty() {
                of.1 = first;
            }
        }
        self
    }

    /// Says of each row that `kernels` counts what is known of it.
    fn account(&mut self, kernels: &[KernelAsks]) {
        for k in kernels {
            if k.rows == 0 {
                self.uncounted
                    .insert(format!("{}: no row is counted", k.name));
            }
            for row in 0..k.rows {
                let at = (k.name.clone(), row);
                let barred = k.barred.iter().find(|(r, _)| *r == row);
                let said = match (self.answered.get(&at), barred) {
                    (Some(true), _) if self.by_own_name.contains(&at) => RowSaid::Inside,
                    (Some(false), _) => RowSaid::Refused,
                    (_, Some((_, why))) => RowSaid::Barred(why.clone()),
                    (_, None) => RowSaid::Unknown,
                };
                self.rows.insert(at, said);
            }
        }
        for (name, row) in self.answered.keys() {
            if !self.rows.contains_key(&(name.clone(), *row)) {
                let why = format!("{name} row {row}: it answers, and no list counts it");
                self.uncounted.insert(why);
            }
        }
    }

    /// How many rows are inside, refused, barred and unknown. Together they are all rows.
    pub fn counts(&self) -> [usize; 4] {
        let mut all = [0; 4];
        for said in self.rows.values() {
            all[match said {
                RowSaid::Inside => 0,
                RowSaid::Refused => 1,
                RowSaid::Barred(_) => 2,
                RowSaid::Unknown => 3,
            }] += 1;
        }
        all
    }

    /// Each fault: an answer in [`Report::broken`], a row without an answer that nothing bars, a
    /// row that no list counts, and each buffer of a kernel with a cell in no stated read, with how
    /// many cells, and the first: row, sizes, port, and the cell beside the reads of its buffer.
    pub fn refused(&self) -> Vec<String> {
        let unknown = self.rows.iter().filter(|(_, s)| **s == RowSaid::Unknown);
        let unknown = unknown.map(|((name, row), _)| {
            format!("{name} row {row}: UNKNOWN, it had no answer at any size asked")
        });
        let left = self.left.iter().map(|((how, name, buffer), (n, first))| {
            format!("{name} {buffer}: {n} cells {how:?}, first {first}")
        });
        left.chain(unknown)
            .chain(self.broken.iter().cloned())
            .chain(self.uncounted.iter().cloned())
            .collect()
    }

    /// What was found, in lines that begin with `ROWS`, `PORTS`, `RECKONED` and `LEFT`, and the
    /// target.
    pub fn print(&self, target: &str) {
        let [inside, refused, barred, unknown] = self.counts();
        println!(
            "ROWS {target}: {} rows = {inside} asked and inside + {refused} refused + {barred} barred + {unknown} unknown",
            self.rows.len()
        );
        for ((name, row), said) in &self.rows {
            if let RowSaid::Barred(why) = said {
                println!("ROWS {target}: {name} row {row} is barred: {why}");
            }
        }
        println!(
            "PORTS {target}: {} of {} contracts have every cell inside, cells {:?}; of {} cells rows_shown asked {} for the number of rows",
            self.whole,
            self.contracts,
            self.by,
            self.by.values().sum::<usize>(),
            self.before
        );
        let (none, first) = &self.no_range;
        println!(
            "PORTS {target}: {none} answers more are no kernel, as a parameter has no range there, the first {first}"
        );
        println!("RECKONED {target}: {:?}", self.sums);
        for ((how, name, buffer), (n, first)) in &self.left {
            println!("LEFT {target} {how:?} {name} {buffer}: {n}, first {first}");
        }
    }
}

/// The cells of the ports of kernel `kernel` at the questions `asks`.
fn of_kernel(kernel: &str, asks: &[PortsAsk], declared: Declares<'_>) -> Report {
    let mut t = Report::default();
    for PortsAsk {
        name,
        row,
        sizes: size,
    } in asks
    {
        let Some(said) = declared(name, *row, size) else {
            continue;
        };
        let at = (kernel.to_string(), *row);
        let KernelAnswer {
            kernel: mut x,
            buffers,
        } = match said {
            Ok(answer) => answer,
            Err(NoKernel::NoRange(of)) => {
                let first = format!("{name} row {row} at {size:?}, parameter {of}");
                t.no_range = (1, first);
                continue;
            }
            Err(NoKernel::Other(why)) => {
                let what = format!("{name} row {row} at {size:?}: no kernel, {why}");
                t.broken.insert(what);
                t.answered.insert(at, false);
                continue;
            }
        };
        let names: Vec<&str> = buffers.iter().map(String::as_str).collect();
        t.contracts += 1;
        let mut all = true;
        let inputs: Vec<_> = x.contract.inputs.iter().map(cells).collect();
        let facts = facts_of(&x);
        for (at, port) in inputs.into_iter().enumerate() {
            for v in port {
                let b = names
                    .get(v.cells[0].buffer.0 as usize)
                    .copied()
                    .unwrap_or("?");
                let stem = b.trim_end_matches(|c: char| c.is_ascii_digit()).to_string();
                t.before += usize::from(rows_are_asked(&x, &v));
                let said = form(&x, &v);
                let how = kind_by_facts(&mut x, v, (kernel, &names), &facts);
                *t.by.entry(how).or_default() += 1;
                if how == CellKind::Reckoned {
                    *t.sums.entry(format!("{name} {stem}")).or_default() += 1;
                }
                if how > CellKind::NotAllCount {
                    all = false;
                    let of = t.left.entry((how, kernel.to_string(), stem)).or_default();
                    of.0 += 1;
                    if of.1.is_empty() {
                        of.1 = format!("row {row} {size:?} port {at}: {said}");
                    }
                }
            }
        }
        t.whole += usize::from(all);
        if name == kernel {
            t.by_own_name.insert(at.clone());
        }
        *t.answered.entry(at).or_insert(true) &= all;
    }
    t
}

/// **Each cell of each port of each kernel of a library, against the reads that its contract
/// states**, each question apart, on as many threads as the machine has. Any library: `declared`
/// answers for it, and `kernels` says what to ask.
pub fn ports_read(kernels: &[KernelAsks], declared: Declares<'_>) -> Report {
    let all: Vec<(&str, &PortsAsk)> = (kernels.iter())
        .flat_map(|k| k.asks.iter().map(move |a| (k.name.as_str(), a)))
        .collect();
    let next = std::sync::atomic::AtomicUsize::new(0);
    let threads = std::thread::available_parallelism().map_or(8, |n| n.get());
    let work = || {
        let mut found = Report::default();
        loop {
            let i = next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            let Some((kernel, ask)) = all.get(i) else {
                return found;
            };
            found = found.join(of_kernel(kernel, std::slice::from_ref(*ask), declared));
        }
    };
    let mut found = std::thread::scope(|s| {
        let hands: Vec<_> = (0..threads).map(|_| s.spawn(work)).collect();
        hands
            .into_iter()
            .map(|h| {
                h.join()
                    .unwrap_or_else(|_| panic!("a thread of the search"))
            })
            .fold(Report::default(), Report::join)
    });
    found.account(kernels);
    found
}
