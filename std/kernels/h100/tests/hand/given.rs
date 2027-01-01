//! What a contract gives, as lines and formulas that a test writes by hand.
#![allow(dead_code, reason = "each test file uses some of it")]
use coral_plan_schema::binary::{Binary, BinaryCall};
use coral_plan_schema::data::*;
use VarWire::Dim;

/// What a contract gives at one number of rows.
#[derive(Clone)]
pub struct Given {
    pub contract: ContractWire,
    /// The GPUs that it runs on.
    pub ranks: u64,
    /// The build of each event, whose launches are the same on every GPU.
    pub builds: Vec<&'static Binary>,
    /// Each operation: its name and its words.
    pub ops: Vec<(&'static str, Vec<Option<u64>>)>,
    /// Each buffer's number and name; of several GPUs `x@1` is the second one's `x`.
    pub buffers: Vec<(u64, &'static str)>,
}

/// The contract of row `$nth` at `$rows` rows, or why it has none; `$more` are its sizes behind
/// those. Each contract has a row type of its own, so what a row gives is read off here.
macro_rules! given {
    ($contract:ident, $nth:expr, $rows:expr $(, $more:expr)*) => {
        $contract::variant($nth, ROWS, $rows $(, $more)*).and_then(|row| {
            let buffers = row.buffers()?;
            let ranks = buffers.iter().filter_map(|b| b.3).max().map_or(1, |last| last + 1);
            Ok($crate::given::Given {
                contract: row.contract()?,
                ranks,
                builds: {
                    let names = row.entries()?;
                    let build = |name: &&str| {
                        $contract::LAUNCHES
                            .iter()
                            .copied()
                            .flatten()
                            .copied()
                            .find(|b| b.entry == *name)
                            .ok_or("no build")
                    };
                    // A launch stands there once for each GPU.
                    let builds = names.iter().step_by(ranks as usize).map(build).collect::<Result<Vec<_>, _>>()?;
                    builds.into_iter().flat_map(|b| $crate::given::events(b, ranks)).collect()
                },
                ops: row.ops()?.into_iter().map(|o| (o.1, o.2)).collect(),
                buffers: buffers.iter().map(|b| (b.0 .0, $crate::given::named(b.1, b.3))).collect(),
            })
        })
    };
}
pub(crate) use given;

/// The build of a launch once for each event: a call of all GPUs is one, any other launch one on
/// each.
pub fn events(build: &'static Binary, ranks: u64) -> impl Iterator<Item = &'static Binary> {
    let joint = matches!(build.call, BinaryCall::Collective(_));
    (0..if joint { 1 } else { ranks }).map(move |_| build)
}

/// A buffer's name, with the GPU behind it where there are several.
pub fn named(role: &'static str, rank: Option<u64>) -> &'static str {
    rank.map_or(role, |q| format!("{role}@{q}").leak())
}

/// A number without a live count and without a word of memory.
fn fixed(a: &AffineWire) -> i64 {
    assert!(
        a.linear.terms.is_empty() && a.linear.stride_terms.is_empty() && a.words.is_empty(),
        "{a:?}"
    );
    a.linear.constant
}

impl Given {
    pub fn buffer(&self, name: &str) -> u64 {
        self.buffers
            .iter()
            .find(|b| b.1 == name)
            .unwrap_or_else(|| panic!("no buffer {name}: {:?}", self.buffers))
            .0
    }

    pub fn name(&self, buffer: u64) -> &'static str {
        self.buffers
            .iter()
            .find(|b| b.0 == buffer)
            .expect("a buffer of the contract")
            .1
    }

    /// Every event in a line: its build, its blocks, the events before it, and each slot with what
    /// is passed there, a buffer by its name and the byte in it, or a number. Slots that get NULL
    /// or 0 are left out. Where there are several GPUs, the number of each one stands before what
    /// it passes.
    pub fn launches(&self) -> Vec<String> {
        assert_eq!(self.contract.events.len(), self.builds.len());
        let line = |(event, build): (&EventWire, &&'static Binary)| {
            let passed = |arg: &ArgWire| match arg {
                ArgWire::Ptr { buffer, offset } => match fixed(offset) {
                    0 => Some(self.name(buffer.0).to_string()),
                    at => Some(format!("{}+{at}", self.name(buffer.0))),
                },
                ArgWire::Scalar { value, .. } => Some(fixed(value))
                    .filter(|n| *n != 0)
                    .map(|n| n.to_string()),
                ArgWire::Null => None,
            };
            let joint = matches!(build.call, BinaryCall::Collective(_));
            assert_eq!(
                event.launches.len() as u64,
                if joint { self.ranks } else { 1 }
            );
            let grid = event.launches[0].grid.iter().map(fixed).collect::<Vec<_>>();
            let one = |launch: &LaunchWire| {
                assert_eq!(build.params.len(), launch.args.len());
                assert_eq!(
                    launch.block.iter().map(fixed).collect::<Vec<_>>(),
                    build.block.map(|n| n as i64)
                );
                assert_eq!(launch.grid.iter().map(fixed).collect::<Vec<_>>(), grid);
                assert_eq!(launch.comm.is_some(), joint);
                let slots = build.params.iter().zip(&launch.args);
                let slots: Vec<_> = slots
                    .filter_map(|(p, a)| Some(format!("{}={}", p.name, passed(a)?)))
                    .collect();
                let rank = if self.ranks > 1 {
                    format!("{}: ", launch.rank)
                } else {
                    String::new()
                };
                rank + &slots.join(" ")
            };
            let launches = event
                .launches
                .iter()
                .map(one)
                .collect::<Vec<_>>()
                .join(" / ");
            format!(
                "{} {grid:?} after {:?}: {launches}",
                build.entry, event.preds
            )
        };
        self.contract
            .events
            .iter()
            .zip(&self.builds)
            .map(line)
            .collect()
    }

    /// `of` as a formula over the buffers.
    pub fn formula(&self, of: &OperandWire) -> String {
        // A piece of a buffer that begins after others has its first byte behind the name.
        let cell = |c: &CellWire| match c.offset.linear.constant {
            0 => self.name(c.buffer.0).to_string(),
            first => format!("{}+{first}", self.name(c.buffer.0)),
        };
        // A code and the scale of its block are one number.
        let at = |view: &ViewWire| view.cells.iter().map(cell).collect::<Vec<_>>().join(" * ");
        match of {
            OperandWire::Input(n) => at(&self.contract.inputs[*n as usize].view),
            OperandWire::Body(n) => {
                let node = &self.contract.body[*n as usize];
                let (name, words) = &self.ops[node.op as usize];
                let words: Vec<_> = words
                    .iter()
                    .map(|w| w.map_or("any".into(), |w| w.to_string()))
                    .collect();
                let args: Vec<_> = node.args.iter().map(|a| self.formula(a)).collect();
                format!("{name}[{}]({})", words.join(" "), args.join(", "))
            }
            OperandWire::Carry { .. } | OperandWire::Extended { .. } => panic!("{of:?}"),
        }
    }

    /// What each output becomes, by the outputs' names.
    pub fn values(&self) -> Vec<String> {
        let name = |o: &OutputWire| self.name(o.view.cells[0].buffer.0);
        let mut all: Vec<_> = self
            .contract
            .outputs
            .iter()
            .map(|o| format!("{} = {}", name(o), self.formula(&o.source)))
            .collect();
        all.sort();
        all
    }

    /// The facts that event `n` asks for.
    pub fn asks(&self, n: usize) -> Vec<String> {
        sorted(&self.contract.events[n].int_pre)
    }

    /// The buffers that event `n` reads and those that it writes.
    pub fn touches(&self, n: usize) -> [Vec<&'static str>; 2] {
        let event = &self.contract.events[n];
        [&event.reads, &event.writes].map(|views| {
            let mut all: Vec<_> = views
                .iter()
                .flat_map(|v| v.cells.iter().map(|c| self.name(c.buffer.0)))
                .collect();
            all.sort_unstable();
            all.dedup();
            all
        })
    }

    /// Of buffer `name` as event `n` reads it, or writes it: the first byte, the end, and how many
    /// bytes the cells of the views are.
    pub fn bytes(&self, n: usize, written: bool, name: &str) -> [i64; 3] {
        let event = &self.contract.events[n];
        let views = if written { &event.writes } else { &event.reads };
        let mut found = [i64::MAX, 0, 0];
        for v in views {
            let last: Vec<i64> = v.bounds.iter().map(|b| b.constant - 1).collect();
            for c in v.cells.iter().filter(|c| self.name(c.buffer.0) == name) {
                let width = c.width as i64;
                found[0] = found[0].min(offset(&c.offset, &vec![0; last.len()]));
                found[1] = found[1].max(offset(&c.offset, &last) + width);
                found[2] += last.iter().map(|l| l + 1).product::<i64>() * width;
            }
        }
        found
    }
}

/// The calls that ask something of the words that they send. A call starts on one GPU before it is
/// in the trace, so the plan verifier refuses such a contract (`joints_plain` in the crate
/// `plan-devices`).
pub fn asked_of_moved_words(of: &Given) -> Vec<usize> {
    let asks = |e: &EventWire| {
        let sent: Vec<_> = e
            .reads
            .iter()
            .flat_map(|v| &v.cells)
            .map(|c| c.buffer)
            .collect();
        e.int_pre.iter().any(|f| match f {
            AssertWire::AllHold {
                guards, conclusion, ..
            } => guards
                .iter()
                .chain([conclusion])
                .flat_map(|a| &a.words)
                .any(|(_, w)| sent.contains(&w.buffer)),
            _ => panic!("no such fact stands in this contract: {f:?}"),
        })
    };
    let events = of.contract.events.iter().enumerate();
    events
        .filter(|(_, e)| e.launches.len() > 1 && asks(e))
        .map(|(n, _)| n)
        .collect()
}

/// A list of facts has no order.
pub fn sorted(facts: &[AssertWire]) -> Vec<String> {
    let mut all: Vec<_> = facts.iter().map(|f| format!("{f:?}")).collect();
    all.sort();
    all
}

/// `a` at the coordinates `at`; it names no live count and no word of memory.
pub fn offset(a: &AffineWire, at: &[i64]) -> i64 {
    assert!(
        a.linear.stride_terms.is_empty() && a.words.is_empty(),
        "{a:?}"
    );
    let term = |(by, v): &(i64, VarWire)| match v {
        Dim(d) => by * at[*d as usize],
        other => panic!("{other:?} in the place of a weight"),
    };
    a.linear.constant + a.linear.terms.iter().map(term).sum::<i64>()
}

/// The one point of a view in blocks that shows element `element` of item 0: after (item, member,
/// element) come pairs (block, place), each a split of an earlier coordinate. The guards say which,
/// and the point found is held to all of them.
pub fn blocked_point(view: &ViewWire, element: i64) -> Vec<i64> {
    let mut at = vec![0, 0, element];
    while at.len() < view.rank as usize {
        let block = at.len() as u64;
        let of = |g: &AffineWire| {
            let dims: Vec<u64> = g
                .linear
                .terms
                .iter()
                .filter_map(|t| if let Dim(d) = t.1 { Some(d) } else { None })
                .collect();
            dims.contains(&block)
                .then(|| dims.iter().copied().find(|d| *d < block))
                .flatten()
        };
        let split = at[view
            .guards
            .iter()
            .find_map(of)
            .expect("a guard that splits a coordinate") as usize];
        let size = view.bounds[at.len() + 1].constant;
        at.extend([split / size, split % size]);
    }
    assert!(
        view.guards.iter().all(|g| offset(g, &at) >= 0),
        "{at:?} is no point of {view:?}"
    );
    assert!(
        (1..at.len()).all(|d| at[d] < view.bounds[d].constant),
        "{at:?} is no point of {view:?}"
    );
    at
}

/// **Which scale belongs to which code**: the one port of `weight`, 257 matrices of `outputs` by
/// `inputs` codes in all, shows each code with the scale of its own block of 128 by 128, a number
/// of four bytes in `scales`. By hand: the matrices lie one behind the other, and so do their
/// tables of scales. Asked on both sides of a block's edge, at the first and the last code, and
/// where the last matrix begins.
pub fn has_its_own_scales(of: &Given, [weight, scales]: [&str; 2], [outputs, inputs]: [i64; 2]) {
    let views = of.contract.inputs.iter().map(|p| &p.view);
    let found: Vec<_> = views
        .filter(|v| of.name(v.cells[0].buffer.0) == weight)
        .collect();
    let [view] = found[..] else {
        panic!("{} ports of {weight}", found.len())
    };
    let [code, scale] = &view.cells[..] else {
        panic!("a code and its scale: {} cells", view.cells.len())
    };
    assert_eq!(of.name(scale.buffer.0), scales);
    let last = outputs / 257 * 256;
    let rows = [0, 127, 128, last - 1, last, last + 128, outputs - 1];
    for (o, i) in rows
        .into_iter()
        .flat_map(|o| [0, 127, 128, inputs - 1].map(|i| (o, i)))
    {
        let at = blocked_point(view, o * inputs + i);
        assert_eq!(
            offset(&code.offset, &at),
            o * inputs + i,
            "{weight}: the code of row {o}, {i}"
        );
        let block = o / 128 * (inputs / 128) + i / 128;
        assert_eq!(
            offset(&scale.offset, &at),
            4 * block,
            "{weight}: the scale of row {o}, {i}"
        );
    }
}
