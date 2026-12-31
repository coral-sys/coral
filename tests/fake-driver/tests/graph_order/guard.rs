//! **The check that a captured graph's calls are the plan's launches**, one by one.
use coral_planner_lm::plan::frame::Home;
use coral_plan_ir::data::DeploymentData;
use coral_plan_dataflow::kept_stated::same_buffer_x;
use coral_plan_dataflow::proposals::proposes_x;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::data::{
    AffineWire, ArgWire, AssertWire, DeploymentWire, EventWire, LaunchWire, VarWire, ViewWire,
};
use coral_plan_schema::ids::BufferIxWire;
use std::collections::BTreeSet;

/// The launches of plan `q` on a GPU, in order.
fn launches(d: &DeploymentWire, q: usize) -> impl Iterator<Item = &LaunchWire> {
    let of = d.plans[q]
        .units
        .iter()
        .filter_map(|u| d.contracts.get(usize::try_from(u.contract.0).ok()?));
    of.flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
        .filter(|l| l.device >= 1)
}

/// Those that run code on the GPU of row `row`: no copy (it names the other side), and not the
/// host's own read (no grid, no argument).
pub fn kernels(d: &DeploymentWire, q: usize, row: u64) -> impl Iterator<Item = &LaunchWire> {
    launches(d, q).filter(move |l| runs_on(l, row))
}

/// How many graphs plan `q` has on the GPU of row `row`, if it is captured whole: one for each
/// stretch of its launches there that nothing of the host's, such as a copy to or from it, stands
/// between, as the engine cuts them. A launch on another of the `gpus`, by their rows, cuts
/// nothing: the engine puts each GPU's launches together.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn graphs_due(d: &DeploymentWire, q: usize, row: u64, gpus: std::ops::Range<u64>) -> usize {
    let of = d.plans[q]
        .units
        .iter()
        .filter_map(|u| d.contracts.get(usize::try_from(u.contract.0).ok()?));
    let (mut due, mut open) = (0, false);
    for l in of.flat_map(|c| &c.events).flat_map(|e| &e.launches) {
        let launch = gpus.contains(&l.device) && l.peer.is_none_or(|p| gpus.contains(&p));
        due += usize::from(launch && l.device == row && !open);
        open = launch && (open || l.device == row);
    }
    due
}

/// Whether a step of `due` graphs may launch `graphs`: as many, or one more whose first ends with a
/// collective (`at_a_sum`).
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn cut_as_due(graphs: usize, due: usize, at_a_sum: bool) -> bool {
    due > 0 && (graphs == due || (graphs == due + 1 && at_a_sum))
}

/// For each of [`kernels`] the buffers that its event writes, by the plan's contract.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn writes(d: &DeploymentWire, q: usize, row: u64) -> Vec<BTreeSet<u64>> {
    let of = d.plans[q]
        .units
        .iter()
        .filter_map(|u| d.contracts.get(usize::try_from(u.contract.0).ok()?));
    let each = |e: &EventWire| {
        let buffers: BTreeSet<u64> = e
            .writes
            .iter()
            .flat_map(|v| &v.cells)
            .map(|c| c.buffer.0)
            .collect();
        vec![buffers; e.launches.iter().filter(|l| runs_on(l, row)).count()]
    };
    of.flat_map(|c| &c.events).flat_map(each).collect()
}

/// The buffers on the GPU of row `row` that plan `q` writes by its contracts, whatever writes them:
/// a launch there, a copy, or a sum between GPUs, which [`writes`] leaves out.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn written(d: &DeploymentWire, q: usize, row: u64) -> BTreeSet<u64> {
    let (plan, small) = (&d.plans[q], |x: u64| usize::try_from(x).ok());
    let here = |b: &u64| {
        let alloc = small(*b)
            .and_then(|b| plan.frame.buffers.get(b))
            .and_then(|b| small(b.alloc));
        alloc
            .and_then(|a| plan.frame.allocs.get(a))
            .is_some_and(|a| a.device == row)
    };
    let of = plan
        .units
        .iter()
        .filter_map(|u| d.contracts.get(small(u.contract.0)?));
    let cells = of
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.writes)
        .flat_map(|v| v.cells.iter().chain(&v.write_units));
    cells.map(|c| c.buffer.0).filter(here).collect()
}

/// **The kernels' units of plan `q` on the GPU of row `row` that touch a store of pages and are not
/// told where its rows lie**, each with what it lacks. One that reads kept rows is given a store's
/// block table, of those named `tables`, and the table of first rows, which says from where on they
/// are the request's own. One that only writes them is given a block table or the list `slots`, in
/// which the host has the place of each row. `homes` are the plan's names for the buffers of that
/// GPU, whose rank is `rank`.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn without_places(
    d: &DeploymentWire,
    q: usize,
    (row, rank): (u64, u64),
    homes: &[(u64, Home, BufferIxWire)],
    tables: &[&str],
) -> Vec<String> {
    let mut lacks = vec![];
    for (at, unit) in d.plans[q].units.iter().enumerate() {
        let Some(of) = usize::try_from(unit.contract.0)
            .ok()
            .and_then(|k| d.contracts.get(k))
        else {
            continue;
        };
        let launches = || {
            of.events
                .iter()
                .flat_map(|e| &e.launches)
                .filter(|l| runs_on(l, row))
        };
        let given = |is: &dyn Fn(&str) -> bool| {
            let named = |b: u64| {
                homes.iter().any(|x| {
                    x.0 == rank && x.2 .0 == b && matches!(&x.1, Home::Shared(name) if is(name))
                })
            };
            launches()
                .flat_map(|l| &l.args)
                .any(|a| matches!(a, ArgWire::Ptr { buffer, .. } if named(buffer.0)))
        };
        let touches = |views: &dyn Fn(&EventWire) -> &[ViewWire]| {
            let mut cells = of
                .events
                .iter()
                .flat_map(views)
                .flat_map(|v| v.cells.iter().chain(&v.write_units));
            launches().next().is_some()
                && cells.any(|c| pool_of_buffer(homes, rank, c.buffer.0).is_some())
        };
        // A table that each pass has for itself: its name says the store behind a point, if that is
        // not store 0, and then the pass.
        let of_a_pass = |name: &str| {
            given(&|n: &str| {
                let table = n.split_once(", pass ").map_or(n, |(of_all, _)| of_all);
                let of_store = |store: &str| store.parse::<u64>().is_ok();
                match table.rsplit_once('.') {
                    Some((role, store)) if of_store(store) => role == name,
                    _ => table == name,
                }
            })
        };
        let (table, slots) = (given(&|n: &str| tables.contains(&n)), of_a_pass("slots"));
        if touches(&|e| &e.reads) && !table {
            lacks.push(format!(
                "unit {at} reads kept rows and is given no block table"
            ));
        } else if touches(&|e| &e.reads) && !of_a_pass("first_row") {
            lacks.push(format!(
                "unit {at} reads kept rows and is given no first rows"
            ));
        } else if touches(&|e| &e.writes) && !table && !slots {
            lacks.push(format!("unit {at} writes kept rows and is given neither a block table nor the rows' places"));
        }
    }
    lacks
}

/// What [`from_nowhere`] finds.
#[derive(Debug, Default, PartialEq, Eq)]
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub struct Nobodys {
    /// The buffers that an event only reads.
    pub read: BTreeSet<u64>,
    /// Those that an event reads and writes.
    pub changed: BTreeSet<u64>,
    /// Those that the GPU sends and that no GPU takes.
    pub sent: BTreeSet<u64>,
}

/// **The buffers that plan `q` reads on the GPU of row `row` and that nobody has made by then**:
/// what `there` has and what the plan's events before the read write does not cover them from their
/// first byte to their end. What such a buffer holds was left by another record, so a graph and its
/// launches would agree about it by chance. `at` has the place of a buffer. A buffer counts as made
/// as soon as somebody writes some of it.
///
/// An event that reads and writes such a buffer does not make it: what it leaves is no better than
/// what it found. Whoever then reads the buffer is named in `read`, and the buffer itself in
/// `changed`. That is right for an error word alone (`Flag!`), in which a kernel sets a bit;
/// whoever asks has to know it by its name.
///
/// What a GPU sends by a call that takes only another GPU's part is in `sent`: such a contract has
/// a port in that one's buffer and none in this one's (`scratch![send[1..WORLD]]`).
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn from_nowhere(
    d: &DeploymentWire,
    q: usize,
    row: u64,
    there: &[(u64, u64)],
    at: impl Fn(u64) -> Option<(u64, u64)>,
) -> Nobodys {
    let (plan, small) = (&d.plans[q], |x: u64| usize::try_from(x).ok());
    let here = |b: &u64| {
        let alloc = small(*b)
            .and_then(|b| plan.frame.buffers.get(b))
            .and_then(|b| small(b.alloc));
        alloc
            .and_then(|a| plan.frame.allocs.get(a))
            .is_some_and(|a| a.device == row)
    };
    let mut made: Vec<(u64, u64)> = there.to_vec();
    let covered = |made: &[(u64, u64)], (lo, hi): (u64, u64)| {
        let mut parts: Vec<_> = made.iter().filter(|m| m.0 < hi && m.1 > lo).collect();
        parts.sort_unstable();
        parts.into_iter().fold(
            lo,
            |up_to, m| if m.0 <= up_to { up_to.max(m.1) } else { up_to },
        ) >= hi
    };
    let mut out = Nobodys::default();
    let units = plan
        .units
        .iter()
        .filter_map(|u| d.contracts.get(small(u.contract.0)?));
    for (contract, event) in units.flat_map(|c| c.events.iter().map(move |e| (c, e))) {
        let collective = event.launches.iter().any(|l| l.comm.is_some());
        // A plan of a drafter's passes runs contracts that say no value and so have no ports. The
        // one with them stands in the list too, run by no unit, with the same events.
        let whole = if contract.inputs.is_empty() && collective {
            d.contracts
                .iter()
                .find(|c| !c.inputs.is_empty() && c.events == contract.events)
                .unwrap_or(contract)
        } else {
            contract
        };
        let is_port = |b: &u64| {
            whole
                .inputs
                .iter()
                .flat_map(|p| &p.view.cells)
                .any(|c| c.buffer.0 == *b)
        };
        // A call of several GPUs that takes a value of the plan from what some GPU sends.
        let joint = collective
            && event
                .reads
                .iter()
                .flat_map(|v| &v.cells)
                .any(|c| is_port(&c.buffer.0));
        let of = |views: &[ViewWire]| -> Vec<u64> {
            let cells = views
                .iter()
                .flat_map(|v| v.cells.iter().chain(&v.write_units));
            cells.map(|c| c.buffer.0).filter(here).collect()
        };
        let nobodys = |b: &u64| at(*b).is_some_and(|span| span.0 < span.1 && !covered(&made, span));
        let writes = of(&event.writes);
        let mut changed = vec![];
        for b in of(&event.reads).into_iter().filter(nobodys) {
            match (joint && !is_port(&b), writes.contains(&b)) {
                // What it receives into is made by the call.
                (true, true) => {}
                (true, false) => {
                    out.sent.insert(b);
                }
                (false, true) => changed.push(b),
                (false, false) => {
                    out.read.insert(b);
                }
            }
        }
        made.extend(
            writes
                .into_iter()
                .filter(|b| !changed.contains(b))
                .filter_map(&at),
        );
        out.changed.extend(changed);
    }
    out
}

/// The region of the pool that buffer `b` is on the GPU of rank `rank`, by the names `homes` of a
/// plan's buffers. **A buffer may have several names, and any of them says it**, not the first
/// alone.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn pool_of_buffer(homes: &[(u64, Home, BufferIxWire)], rank: u64, b: u64) -> Option<usize> {
    homes
        .iter()
        .filter(|x| x.0 == rank && x.2 .0 == b)
        .find_map(|x| match x.1 {
            Home::Pool(region) => usize::try_from(region).ok(),
            _ => None,
        })
}

/// **The regions of the pool that last from step to step on the GPU of rank `rank`**: those in an
/// allocation that some plan's entry fact names there, as the engine keeps them (`kept_allocs`).
/// Any other is a step's own memory, though the plans call it a region of the pool: it lies at
/// another place in each plan, and what other plans make for themselves lies over it.
///
/// A plan of a drafter's passes states no value, so it does not say what it reads. The engine keeps
/// for it each buffer that every plan has alike: so the drafter's own store lasts. Which plan is
/// one, and whether two have a buffer alike, the engine's own functions say. `d` is the deployment
/// of `p`.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn kept_regions(d: &DeploymentData, p: &Plans, rank: u64) -> BTreeSet<usize> {
    let of = |(q, out): (usize, &coral_planner_lm::plan::PlanOut)| {
        let plan = &p.deployment.plans[q];
        let alloc = |b: u64| {
            usize::try_from(b)
                .ok()
                .and_then(|b| plan.frame.buffers.get(b))
                .map(|b| b.alloc)
        };
        let views = plan.entry.iter().filter_map(|a| {
            if let AssertWire::Stores { view, .. } = a {
                Some(view)
            } else {
                None
            }
        });
        let named: BTreeSet<_> = views
            .flat_map(|v| &v.cells)
            .filter_map(|c| alloc(c.buffer.0))
            .collect();
        let here = out
            .homes
            .iter()
            .filter(|x| x.0 == rank && alloc(x.2 .0).is_some_and(|a| named.contains(&a)));
        let every = |x: &&(u64, Home, BufferIxWire)| {
            (0..d.plans.len()).all(|other| same_buffer_x(d, q, other, x.2 .0))
        };
        let passes = proposes_x(d, q, &mut 0);
        let shared = out
            .homes
            .iter()
            .filter(|x| passes && x.0 == rank)
            .filter(every);
        here.chain(shared)
            .filter_map(|x| pool_of_buffer(&out.homes, rank, x.2 .0))
            .collect::<Vec<_>>()
    };
    p.plans.iter().enumerate().flat_map(of).collect()
}

/// For each of [`kernels`] whether its event writes 16-bit floats and nothing else, by the plan's
/// contract. A wrong kernel that is put before such a launch, or in a plan without one, is given
/// wrong numbers for its rows and no wrong places.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn floats(d: &DeploymentWire, q: usize, row: u64) -> Vec<bool> {
    let of = d.plans[q]
        .units
        .iter()
        .filter_map(|u| d.contracts.get(usize::try_from(u.contract.0).ok()?));
    let is = |codec: u64| {
        usize::try_from(codec)
            .ok()
            .and_then(|c| d.policy.codecs.get(c))
            .is_some_and(|c| c.id == "coral/bf16")
    };
    let each = |e: &EventWire| {
        let floats = !e.writes.is_empty() && e.writes.iter().all(|v| is(v.codec));
        vec![floats; e.launches.iter().filter(|l| runs_on(l, row)).count()]
    };
    of.flat_map(|c| &c.events).flat_map(each).collect()
}

/// Whether `l` is one of [`kernels`].
fn runs_on(l: &LaunchWire, row: u64) -> bool {
    l.device == row && l.peer.is_none() && !(l.grid.is_empty() && l.args.is_empty())
}

/// One call of a captured graph.
#[derive(Clone, Debug)]
pub struct Asked {
    /// The launch digest of what it runs, by the backend's own table.
    pub code: Vec<u8>,
    /// Whether it is a BLASLt product.
    pub product: bool,
    /// Whether it is this GPU's half of a collective.
    pub collective: bool,
    /// Its arguments in slot order, each with its bytes: of a kernel its parameters, of a product
    /// the weight, x, the result, the rows, the workspace and its length; of a collective what it
    /// sends, where it receives and the count.
    pub args: Vec<(u64, u64)>,
    /// A kernel's grid.
    pub grid: [u32; 3],
}

/// The number that `a` is in every record: a constant, and parameters of the frame that have one
/// value. `None`: a record decides it.
pub fn fixed(a: &AffineWire, params: &[(i64, i64)]) -> Option<i64> {
    if !a.words.is_empty() || !a.linear.stride_terms.is_empty() {
        return None;
    }
    a.linear
        .terms
        .iter()
        .try_fold(a.linear.constant, |sum, (k, v)| match v {
            VarWire::Param(p) => {
                let (lo, hi) = params.get(usize::try_from(p.0).ok()?)?;
                (lo == hi).then_some(())?;
                sum.checked_add(k.checked_mul(*lo)?)
            }
            _ => None,
        })
}

/// **Whether `calls`, all calls of one step's graph in order, are the launches of plan `q` on the
/// GPU of row `row`**: as many, the same code, the same grid, and each argument slot in its place:
/// a pointer at its buffer's address (`at`, by buffer number) plus the plan's offset, a number with
/// its value and width, a null slot as 0. A collective in place names its buffer once, and sends
/// and receives there. A slot that the plan leaves to the record is refused: a captured call has
/// one value for good. Says how many of each were held together.
pub fn is_plan(
    p: &Plans,
    q: usize,
    row: u64,
    calls: &[Asked],
    at: impl Fn(u64) -> Option<u64>,
) -> Result<String, String> {
    is_plan_with(p, q, row, calls, &p.deployment.plans[q].frame.params, at)
}

/// The same for a record that sets the plan's numbers itself, launch by launch: `params` has each
/// of them, from its value to its value.
pub fn is_plan_with(
    p: &Plans,
    q: usize,
    row: u64,
    calls: &[Asked],
    params: &[(i64, i64)],
    at: impl Fn(u64) -> Option<u64>,
) -> Result<String, String> {
    let want: Vec<&LaunchWire> = kernels(&p.deployment, q, row).collect();
    if want.is_empty() || want.len() != calls.len() {
        return Err(format!(
            "GUARD: the graph has {} calls, the plan {} launches",
            calls.len(),
            want.len()
        ));
    }
    let hex = |d: &[u8]| -> String { d.iter().map(|b| format!("{b:02x}")).collect() };
    let (mut ptrs, mut numbers, mut nulls, mut products, mut collectives) = (0, 0, 0, 0, 0);
    for (i, (l, c)) in want.iter().zip(calls).enumerate() {
        let no = |why: String| Err(format!("GUARD: call {i} of plan {q}, row {row}: {why}"));
        if l.digest != c.code {
            return no(format!(
                "it runs {}, the plan's code is {}",
                hex(&c.code),
                hex(&l.digest)
            ));
        }
        let grid: Vec<Option<i64>> = l.grid.iter().map(|g| fixed(g, params)).collect();
        if c.collective != l.comm.is_some() {
            return no("a collective on one side only".into());
        }
        if !c.product && !c.collective && grid != c.grid.map(|g| Some(i64::from(g))) {
            return no(format!("grid {:?}, the plan {grid:?}", c.grid));
        }
        let mut args: Vec<&ArgWire> = l.args.iter().collect();
        if c.collective && args.len() == 2 {
            args.insert(0, args[0]);
        }
        if args.len() != c.args.len() {
            return no(format!(
                "{} arguments, the plan {}",
                c.args.len(),
                args.len()
            ));
        }
        for (s, (a, (got, bytes))) in args.into_iter().zip(&c.args).enumerate() {
            let (want, width, seen) = match a {
                ArgWire::Ptr { buffer, offset } => {
                    let from = at(buffer.0).zip(fixed(offset, params));
                    (
                        from.and_then(|(b, o)| b.checked_add_signed(o)),
                        8,
                        &mut ptrs,
                    )
                }
                ArgWire::Scalar { value, width } => {
                    let bits = if *width == 4 {
                        u64::from(u32::MAX)
                    } else {
                        u64::MAX
                    };
                    (
                        fixed(value, params).map(|v| v.cast_unsigned() & bits),
                        *width,
                        &mut numbers,
                    )
                }
                ArgWire::Null => (Some(0), 8, &mut nulls),
            };
            // A product's numbers are the library's own, of 8 bytes: they have the plan's value.
            if want != Some(*got) || (!c.product && width != *bytes) {
                return no(format!("argument {s} is {got:#x} of {bytes} bytes, the plan {want:x?} of {width}: {a:?}"));
            }
            *seen += 1;
        }
        products += usize::from(c.product);
        collectives += usize::from(c.collective);
    }
    Ok(format!(
        "{} calls are the plan's launches, {products} of them products and {collectives} collectives: code, grid and every argument in its place, {ptrs} pointers, {numbers} numbers, {nulls} null",
        calls.len()
    ))
}

/// Which calls of plan `q`'s graph on the GPU of row `row` each unit makes, in order: the unit, its
/// first call, and one past its last.
#[allow(
    dead_code,
    reason = "tests/graph_guard.rs takes this file in for the check alone"
)]
pub fn calls_of(d: &DeploymentWire, q: usize, row: u64) -> Vec<(usize, usize, usize)> {
    let (mut out, mut at) = (vec![], 0);
    for (u, unit) in d.plans[q].units.iter().enumerate() {
        let Some(c) = usize::try_from(unit.contract.0)
            .ok()
            .and_then(|k| d.contracts.get(k))
        else {
            continue;
        };
        let n = c
            .events
            .iter()
            .flat_map(|e| &e.launches)
            .filter(|l| runs_on(l, row))
            .count();
        if n > 0 {
            out.push((u, at, at + n));
            at += n;
        }
    }
    out
}
