//! **An attention with a window, inside the step that stores the rows it reads**: the port keeps
//! the members from before the step, the operand goes on with the step's own rows
//! (`OperandWire::Extended`), and each member is held against what the port of today reads behind
//! the store, one by one. No pass merges such a layer yet: [`cut`] is the statement, as plain data.
//!
//! With `len[r]` the length of request `r` behind the step, `T[r]` its first row in it and `low[t]`
//! the first position that row `t` reads:
//! - the port has `len[r] - T[r + 1] + T[r] - low[t]` members, member `j` at position `low[t] + j`;
//! - the operand has `len[r] - T[r + 1] - low[t] + t + 1` in all, as the port of today.
//!
//! Without a window the word `low[t]` is absent, and [`cut`] is the form of the whole text: one
//! rule for both. A step of more rows than the window has is refused by name
//! ([`STEP_PAST_WINDOW`]), since the port of a row would have fewer members than none.
//!
//! The ports, the stores and the facts are those of real plans, and the tables are those of
//! requests that go on for several steps, give their old pages back and take each other's. **Not
//! shown**: that a checker takes such a contract, or that a program does what it says.
use coral_cpu_kernels::{sliding_window_catalog, TARGET};
use coral_model_gemma3::graph::Gemma3Window;
use coral_plan_schema::data::*;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::kernel::{BatchBucketListWire, BatchBucketWire};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenFamily as _;
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_planner_lm::plan::{PlanRole, Plans};
use coral_test_plans::authors::gemma3::CONFIG;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use coral_test_plans::tiny::paged::state_ranges;
use coral_test_plans::tiny::plan::DEVICE;
use coral_test_plans::{config, gemma3_27b};
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::sync::atomic::{AtomicUsize, Ordering};

/// The coordinates of a page port: item, member, number, request, entry of the page table, place in
/// the page.
const ITEM: VarWire = VarWire::Dim(0);
const MEMBER: VarWire = VarWire::Dim(1);
const REQUEST: VarWire = VarWire::Dim(3);
const ENTRY: VarWire = VarWire::Dim(4);

/// Refused: a step has more rows than the window of a layer.
const STEP_PAST_WINDOW: &str = "a step of more rows than the window of an attention in it";

// ---------------------------------------------------------------- The statement
fn sum(constant: i64, terms: &[(i64, VarWire)], words: Vec<(i64, WordWire)>) -> AffineWire {
    AffineWire {
        linear: LinearWire {
            constant,
            terms: terms.to_vec(),
            stride_terms: vec![],
        },
        words,
    }
}

/// **The port with the members from before the step, and the count of the operand that goes on from
/// it.** `rows`: the most rows that the step can have.
pub(crate) fn cut(p: &PortWire, rows: i64) -> Result<(PortWire, AffineWire), &'static str> {
    let pin = p.pin.as_ref().ok_or("no pin")?;
    let [(-1, first)] = &pin.guards[0].words[..] else {
        return Err("a pin of another form");
    };
    let count = p.members.clone();
    let words = &count.words;
    let mut end = first.clone();
    end.index.constant += 1;
    let of_end = words.len() >= 2 && words[0].0 == 1 && words[1] == (-1, end);
    let to_own = count == sum(1, &[(1, ITEM)], words.clone());
    let from_low = words.len() == 2 || words.len() == 3 && words[2].0 == -1;
    if !(of_end && to_own && from_low) {
        return Err("another count");
    }
    if words.len() == 3 && rows > p.view.bounds[1].constant {
        return Err(STEP_PAST_WINDOW);
    }
    let ends = sum(0, &[(1, ITEM), (-1, MEMBER)], words.clone());
    let mut old = p.clone();
    let mut guards = old.view.guards.iter_mut().filter(|g| **g == ends);
    let (Some(guard), None) = (guards.next(), guards.next()) else {
        return Err("no one guard ends the members");
    };
    let mut before = words.clone();
    // Behind the length and the end of the request's rows, as `key_forms::before_record_port` has
    // it, and `low[t]` last, as `values_in_window::old_length_cut_by_member` does.
    before.insert(2, (1, first.clone()));
    *guard = sum(-1, &[(-1, MEMBER)], before.clone());
    old.members = sum(0, &[], before);
    Ok((old, count))
}

// ---------------------------------------------------------------- Terms and facts
/// Some words of a buffer: from which one on, how many, and what they hold; behind the listed ones
/// each holds the last number.
#[derive(Clone)]
struct Table {
    buffer: BufferIxWire,
    width: u64,
    from: i64,
    len: i64,
    holds: Vec<i64>,
    rest: i64,
}

#[derive(Clone)]
struct Memory {
    tables: Vec<Table>,
    params: Vec<i64>,
}

impl Memory {
    fn word(&self, w: &WordWire, i: i64) -> Option<i64> {
        let its = |t: &&Table| {
            t.buffer == w.buffer
                && t.width == w.kind.width()
                && (t.from..t.from + t.len).contains(&i)
        };
        let t = self.tables.iter().find(its)?;
        Some(*t.holds.get((i - t.from) as usize).unwrap_or(&t.rest))
    }

    fn linear(&self, l: &LinearWire, at: &[i64]) -> i64 {
        assert!(l.stride_terms.is_empty());
        let of = |(k, v): &(i64, VarWire)| match v {
            VarWire::Dim(d) => k * at[*d as usize],
            VarWire::Param(p) => k * self.params[p.0 as usize],
            _ => panic!("a term of another kind: {l:?}"),
        };
        l.constant + l.terms.iter().map(of).sum::<i64>()
    }

    /// `None`: it names a word of no table here.
    fn term(&self, a: &AffineWire, at: &[i64]) -> Option<i64> {
        let mut n = self.linear(&a.linear, at);
        for (k, w) in &a.words {
            n += k * self.word(w, self.linear(&w.index, at))?;
        }
        Some(n)
    }

    /// Calls `f` at each point of the box where all guards hold.
    fn each(
        &self,
        bounds: &[LinearWire],
        guards: &[AffineWire],
        f: &mut dyn FnMut(&[i64]) -> Option<()>,
    ) -> Option<()> {
        self.from(bounds, guards, &mut vec![], f)
    }

    /// The most that guard `g` can be at the points that begin with `at`. `None` as
    /// [`Memory::term`], and `Some(None)` where a word of it waits for a further coordinate.
    fn most(&self, g: &AffineWire, bounds: &[LinearWire], at: &[i64]) -> Option<Option<i64>> {
        let known = |l: &LinearWire| {
            let mut all = l.terms.iter();
            all.all(|(_, v)| !matches!(v, VarWire::Dim(d) if *d as usize >= at.len()))
        };
        if !g.words.iter().all(|(_, w)| known(&w.index)) {
            return Some(None);
        }
        // The best corner of the coordinates that are still free.
        let mut best = at.to_vec();
        for (d, b) in bounds.iter().enumerate().skip(at.len()) {
            assert!(known(b), "a bound by a coordinate");
            let up = times(&g.linear, &VarWire::Dim(d as u64)) > 0;
            best.push(if up { self.linear(b, at) - 1 } else { 0 });
        }
        self.term(g, &best).map(Some)
    }

    fn from(
        &self,
        bounds: &[LinearWire],
        guards: &[AffineWire],
        at: &mut Vec<i64>,
        f: &mut dyn FnMut(&[i64]) -> Option<()>,
    ) -> Option<()> {
        for g in guards {
            if self.most(g, bounds, at)?.is_some_and(|x| x < 0) {
                return Some(());
            }
        }
        let Some(b) = bounds.get(at.len()) else {
            return f(at);
        };
        for x in 0..self.linear(b, at) {
            at.push(x);
            self.from(bounds, guards, at, f)?;
            at.pop();
        }
        Some(())
    }

    /// Whether the fact holds. `None`: it speaks of a word of no table here.
    fn holds(&self, fact: &AssertWire) -> Option<bool> {
        let mut ok = true;
        match fact {
            AssertWire::Stores { .. } => return None,
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => self.each(bounds, guards, &mut |at| {
                ok &= self.term(conclusion, at)? >= 0;
                Some(())
            })?,
            AssertWire::Distinct {
                bounds,
                guards,
                value,
                ..
            } => {
                let mut seen = BTreeSet::new();
                self.each(bounds, guards, &mut |at| {
                    ok &= seen.insert(self.term(value, at)?);
                    Some(())
                })?;
            }
            AssertWire::Apart { left, right } => {
                let mut seen = BTreeSet::new();
                self.each(&left.bounds, &left.guards, &mut |at| {
                    seen.insert(self.term(&left.value, at)?);
                    Some(())
                })?;
                self.each(&right.bounds, &right.guards, &mut |at| {
                    ok &= !seen.contains(&self.term(&right.value, at)?);
                    Some(())
                })?;
            }
        }
        Some(ok)
    }
}

// ---------------------------------------------------------------- A read of a plan
/// An attention's port over a pool of pages, the store of the same rows in the same step, and what
/// the two launches ask.
#[derive(Clone)]
struct Read {
    today: PortWire,
    store: OutputWire,
    /// The facts of the store, then those of the attention.
    facts: Vec<AssertWire>,
    params: Vec<(i64, i64)>,
    step: BatchBucketWire,
}

/// The first word of each table that the port and the store name.
struct Names {
    starts: WordWire,
    lens: WordWire,
    low: Option<WordWire>,
    first: Option<WordWire>,
    listed: Option<WordWire>,
    pages: WordWire,
    slots: WordWire,
    /// Positions a page, and entries of the page table a request.
    page: i64,
    entries: i64,
}

/// The guard `position - page * entry - place >= 0` of the view.
fn split(v: &ViewWire) -> &AffineWire {
    let has = |g: &&AffineWire| {
        g.linear.terms.contains(&(1, MEMBER)) && g.linear.terms.iter().any(|(_, v)| *v == ENTRY)
    };
    v.guards.iter().find(has).expect("a split guard")
}

fn times(l: &LinearWire, x: &VarWire) -> i64 {
    l.terms.iter().filter(|(_, v)| v == x).map(|(k, _)| k).sum()
}

impl Read {
    fn names(&self) -> Names {
        let (p, v) = (&self.today, &self.today.view);
        let low = p.members.words.get(2).map(|(_, w)| w.clone());
        let mut others = split(v)
            .words
            .iter()
            .filter(|(_, w)| Some(w) != low.as_ref());
        let first = others.next().map(|(_, w)| w.clone());
        let on_list = v.guards.iter().find(|g| {
            times(&g.linear, &ENTRY) < 0 && times(&g.linear, &MEMBER) == 0 && g.words.len() == 1
        });
        let pages = v.cells[0].offset.words[0].1.clone();
        Names {
            starts: p.pin.as_ref().expect("a pin").guards[0].words[0].1.clone(),
            lens: p.members.words[0].1.clone(),
            low,
            first,
            listed: on_list.map(|g| g.words[0].1.clone()),
            entries: times(&pages.index, &REQUEST),
            pages,
            slots: self.store.live[0].words[0].1.clone(),
            page: -times(&split(v).linear, &ENTRY),
        }
    }

    fn window(&self) -> Option<i64> {
        let slid = self.today.members.words.len() == 3;
        slid.then_some(self.today.view.bounds[1].constant)
    }

    /// The most rows of the step: the range of the parameter that counts them.
    fn most_rows(&self) -> i64 {
        self.params[self.param(0)].1
    }

    /// The parameter that bounds coordinate `d` of the port.
    fn param(&self, d: usize) -> usize {
        match &self.today.view.bounds[d].terms[..] {
            [(1, VarWire::Param(p))] => p.0 as usize,
            other => panic!("a bound of another form: {other:?}"),
        }
    }

    /// The most rows of one request, where a fact says `T[r + 1] - T[r] <= most`: a build for steps
    /// of a row a request asks it.
    fn most_of_one(&self) -> i64 {
        let first = self.names().starts;
        let of = |c: &AffineWire, k: i64, more: i64| {
            let mut all = c.words.iter();
            all.any(|(n, w)| {
                *n == k
                    && w.buffer == first.buffer
                    && w.index.constant == first.index.constant + more
                    && w.index.terms == [(1, ITEM)]
            })
        };
        let said = self.facts.iter().filter_map(|f| match f {
            AssertWire::AllHold {
                rank: 1,
                guards,
                conclusion: c,
                ..
            } if guards.is_empty() && c.words.len() == 2 && of(c, -1, 1) && of(c, 1, 0) => {
                Some(c.linear.constant)
            }
            _ => None,
        });
        said.min().unwrap_or(i64::MAX)
    }

    /// The most rows of the step, where the launches ask it as a fact: `most - n >= 0`.
    fn rows_asked(&self) -> Option<i64> {
        let n = VarWire::Param(ParamIxWire(self.param(0) as u64));
        let said = self.facts.iter().filter_map(|f| match f {
            AssertWire::AllHold {
                guards,
                conclusion: c,
                ..
            } if guards.is_empty() && c.words.is_empty() && c.linear.terms == [(-1, n.clone())] => {
                Some(c.linear.constant)
            }
            _ => None,
        });
        said.min()
    }

    /// It without the pool's number, which is all that the reads of two layers differ in.
    fn form(&self) -> String {
        let pool = self.today.view.cells[0].buffer;
        let mut r = self.clone();
        let of = [&mut r.today.view, &mut r.store.view];
        for c in of
            .into_iter()
            .flat_map(|v| v.cells.iter_mut().chain(&mut v.write_units))
        {
            assert_eq!(c.buffer, pool);
            c.buffer = BufferIxWire(u64::MAX);
        }
        r.store.source = OperandWire::Body(0);
        format!("{:?} {:?} {:?} {:?}", r.today, r.store, r.facts, r.step)
    }
}

/// Every read of a pool of pages in the serving steps of `plans`, each form once, and how many
/// reads there are.
fn reads(plans: &Plans) -> (Vec<Read>, usize) {
    let d = &plans.deployment;
    let (mut all, mut n) = (BTreeMap::new(), 0);
    for (plan, told) in d.plans.iter().zip(&plans.plans) {
        let PlanRole::Serving(step) = told.role else {
            continue;
        };
        let units = || {
            plan.units
                .iter()
                .map(|u| (u, &d.contracts[u.contract.0 as usize]))
        };
        let asks = |k: &ContractWire| -> Vec<AssertWire> {
            k.events.iter().flat_map(|e| e.int_pre.clone()).collect()
        };
        for (u, k) in units() {
            for (today, t) in k.inputs.iter().zip(&u.binding.inputs) {
                if today.pin.is_none() || today.view.rank != 6 {
                    continue;
                }
                let pool = today.view.cells[0].buffer;
                let stored = units().find_map(|(s, of)| {
                    let mut outs = of.outputs.iter().zip(&s.binding.outputs);
                    let own = |(o, x): &(&OutputWire, &TargetWire)| {
                        x.node == t.node && o.view.cells[0].buffer == pool
                    };
                    outs.find(own).map(|(o, _)| (o.clone(), asks(of)))
                });
                let (store, mut facts) = stored.expect("the store of the rows");
                facts.extend(asks(k));
                n += 1;
                let read = Read {
                    today: today.clone(),
                    store,
                    facts,
                    params: plan.frame.params.clone(),
                    step,
                };
                all.entry(read.form()).or_insert(read);
            }
        }
    }
    (all.into_values().collect(), n)
}

// ---------------------------------------------------------------- Requests that go on
/// A row of the pool: its request, its position, and the step that stored it, 0 for one from
/// before.
type Row = (usize, i64, usize);

struct Chat {
    len: i64,
    /// Pages that it has given back, and those that it lists behind them.
    first: i64,
    pages: Vec<i64>,
    /// The step that made each position, by what stands there last.
    made: Vec<usize>,
}

/// What a step does to a request: which one, how many rows, and how many of them stay (the others
/// are rejected drafts).
type Turn = (usize, i64, i64);

struct World {
    page: i64,
    window: Option<i64>,
    chats: Vec<Chat>,
    free: Vec<i64>,
}

/// The tables of one step.
#[derive(Clone)]
struct Step {
    turns: Vec<Turn>,
    starts: Vec<i64>,
    lens: Vec<i64>,
    low: Vec<i64>,
    first: Vec<i64>,
    table: Vec<Vec<i64>>,
    slots: Vec<i64>,
    /// The batched request and the position of each row.
    rows: Vec<(usize, i64)>,
}

/// The requests of the layout, for the window `w` with pages of `page` rows: how long each is
/// before the first step.
fn lengths(w: i64, page: i64) -> [i64; 7] {
    // The first row of the long step of request 2 reads from two positions before a page's end.
    let far = (1..).map(|k| page * k + w - 6).find(|n| *n >= 2 * w);
    let over = (1..).map(|k| page * k - 1).find(|n| *n > w);
    [
        1,                  // shorter than the window
        w - 1,              // just at it
        far.expect("one"),  // far past it: old pages have left
        w - 2,              // crosses the window's edge inside a step
        over.expect("one"), // past it, and its next row begins a page
        0,                  // new, one row
        0,                  // new, beside the long step
    ]
}

/// The steps, for steps of up to `most` rows of a request.
fn turns(most: i64) -> Vec<Vec<Turn>> {
    let one = |c| (c, 1, 1);
    vec![
        (0..6).map(one).collect(),
        // Two drafts of request 5 are rejected.
        vec![(3, most - 5, most - 5), (2, 2, 2), (5, 3, 1)],
        vec![(2, most - 2, most - 2), (6, 2, 2)],
        (0..7).map(one).collect(),
    ]
}

/// The same work in steps of `size`, with up to `most` rows of a request in one.
fn fitted(all: Vec<Vec<Turn>>, size: BatchBucketWire, most: i64) -> Vec<Vec<Turn>> {
    let (requests, rows) = (size.requests as usize, size.tokens as i64);
    let mut out: Vec<Vec<Turn>> = vec![];
    for step in all {
        let mut now: Vec<Turn> = vec![];
        for (c, mut n, mut kept) in step {
            while n > 0 {
                let used: i64 = now.iter().map(|t| t.1).sum();
                if now.len() == requests || used == rows || now.iter().any(|t| t.0 == c) {
                    out.push(std::mem::take(&mut now));
                    continue;
                }
                let k = n.min(rows - used).min(most);
                now.push((c, k, kept.min(k)));
                // Rows behind a rejected one are not run.
                (n, kept) = if kept < k { (0, 0) } else { (n - k, kept - k) };
            }
        }
        out.push(now);
    }
    out
}

impl World {
    /// The first position that the row at position `x` reads.
    fn lowest(&self, x: i64) -> i64 {
        self.window.map_or(0, |w| (x + 1 - w).max(0))
    }

    fn new(page: i64, window: Option<i64>, lengths: &[i64], pages: i64) -> World {
        let mut w = World {
            page,
            window,
            chats: vec![],
            // Page 0 is what a table names where nothing is listed.
            free: (1..pages).rev().collect(),
        };
        for n in lengths {
            let first = w.lowest(*n) / page;
            let listed = (n + page - 1) / page - first;
            let pages = (0..listed).map(|_| w.free.pop().expect("a page")).collect();
            w.chats.push(Chat {
                len: *n,
                first,
                pages,
                made: vec![0; *n as usize],
            });
        }
        w
    }

    /// Gives back what no row of the step reads, takes pages for the new rows, and writes the
    /// tables. A page that was given back is the first that is taken again.
    fn step(&mut self, turns: &[Turn], number: usize) -> Step {
        let page = self.page;
        for (c, ..) in turns {
            let first = self.lowest(self.chats[*c].len) / page;
            let chat = &mut self.chats[*c];
            let gone = chat.pages.drain(..(first - chat.first) as usize);
            self.free.extend(gone);
            chat.first = first;
        }
        let mut s = Step {
            turns: turns.to_vec(),
            starts: vec![0],
            lens: vec![],
            low: vec![],
            first: vec![],
            table: vec![],
            slots: vec![],
            rows: vec![],
        };
        for (r, (c, n, _)) in turns.iter().enumerate() {
            let old = self.chats[*c].len;
            for x in old..old + n {
                s.low.push(self.lowest(x));
                s.rows.push((r, x));
            }
            let chat = &mut self.chats[*c];
            while (chat.first + chat.pages.len() as i64) * page < old + n {
                chat.pages.push(self.free.pop().expect("a free page"));
            }
            s.starts.push(s.starts[r] + n);
            s.lens.push(old + n);
            s.first.push(chat.first);
            s.table.push(chat.pages.clone());
            chat.made.resize(old as usize, 0);
            chat.made.extend((0..*n).map(|_| number));
        }
        s.place_rows(page);
        s
    }

    fn after(&mut self, s: &Step) {
        for (c, n, kept) in &s.turns {
            let chat = &mut self.chats[*c];
            chat.len = chat.made.len() as i64 - n + kept;
        }
    }
}

impl Step {
    /// Each row is stored where the table has its position.
    fn place_rows(&mut self, page: i64) {
        let place = |(r, x): &(usize, i64)| {
            page * self.table[*r][(x / page - self.first[*r]) as usize] + x % page
        };
        self.slots = self.rows.iter().map(place).collect();
    }

    /// Memory with these tables under the names `n`.
    fn memory(&self, read: &Read, n: &Names) -> Memory {
        let size = read.step;
        let (requests, rows) = (size.requests as i64, size.tokens as i64);
        let live = self.rows.len() as i64;
        let mut params: Vec<i64> = read.params.iter().map(|p| p.1).collect();
        params[read.param(0)] = live;
        params[read.param(3)] = self.lens.len() as i64;
        let table = |w: &WordWire, len, holds: Vec<i64>, rest| Table {
            buffer: w.buffer,
            width: w.kind.width(),
            from: w.index.constant,
            len,
            holds,
            rest,
        };
        let mut entries = vec![];
        for row in &self.table {
            assert!(
                row.len() as i64 <= n.entries,
                "a request has more pages than its row"
            );
            entries.extend(row);
            entries.resize(entries.len() + n.entries as usize - row.len(), 0);
        }
        let mut tables = vec![
            table(&n.starts, requests + 1, self.starts.clone(), live),
            table(&n.lens, requests, self.lens.clone(), 0),
            table(&n.pages, 1 << 20, entries, 0),
            table(&n.slots, rows, self.slots.clone(), -1),
        ];
        let listed = self
            .lens
            .iter()
            .zip(&self.first)
            .map(|(l, f)| l - n.page * f);
        for (w, len, holds) in [
            (&n.low, rows, self.low.clone()),
            (&n.first, requests, self.first.clone()),
            (&n.listed, requests, listed.collect()),
        ] {
            tables.extend(w.as_ref().map(|w| table(w, len, holds, 0)));
        }
        Memory { tables, params }
    }
}

// ---------------------------------------------------------------- The two readings
/// Why a layout is wrong, in fixed words, and where.
type Wrong = (&'static str, String);

const TODAY: &str = "the port of today reads another row";
const ANOTHER: &str = "a member is another row";
const BELOW_NOTHING: &str = "the port has fewer members than none";
const SHOWS_MORE: &str = "the port shows a member that it does not count";
const NO_ROW: &str = "the operand takes from no row of the step up to its own";
const NOT_COUNTED: &str = "the operand has another number of members";
const LISTED: &str = "fact: a page that a row reads is listed";
const APART: &str = "fact: no row is stored where a request has one that is listed";
const OTHER_FACT: &str = "fact: another";

/// What was compared.
#[derive(Default, Debug, Clone, Copy)]
struct Seen {
    steps: usize,
    rows: usize,
    from_port: usize,
    from_step: usize,
    facts: usize,
    /// Facts about words that no table here has.
    other_facts: usize,
    /// Requests whose window leaves position 0 between two rows of one step.
    at_the_edge: usize,
    /// Pages that the first row of a request reads and its last row does not.
    left_inside: usize,
    /// Rows that begin a page, and pages of them that another request gave back.
    new_pages: usize,
    taken_again: usize,
}

/// The byte that the view shows for member `j` of row `i` of request `r`, number `e`.
fn shown(m: &Memory, v: &ViewWire, (i, j, e, r): (i64, i64, i64, i64)) -> Option<i64> {
    let mut at = [i, j, e, r, 0, 0];
    let g = split(v);
    let (page, from) = (-times(&g.linear, &ENTRY), m.term(g, &at)?);
    if from < 0 {
        return None;
    }
    (at[4], at[5]) = (from / page, from % page);
    let inside = (0..6).all(|d| (0..m.linear(&v.bounds[d], &at)).contains(&at[d]));
    let there = inside
        && v.guards
            .iter()
            .all(|g| m.term(g, &at).is_some_and(|x| x >= 0));
    there.then(|| m.term(&v.cells[0].offset, &at)).flatten()
}

/// The byte at which row `i` stores its number `e`.
fn stored(m: &Memory, v: &ViewWire, i: i64, e: i64, page: i64, slot: i64) -> i64 {
    let at = [i, 0, e, slot.div_euclid(page), slot.rem_euclid(page)];
    assert!(v
        .guards
        .iter()
        .all(|g| m.term(g, &at).expect("a word") >= 0));
    m.term(&v.cells[0].offset, &at).expect("a word")
}

/// What is planted.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Plant {
    Nothing,
    OneLate,
    OneEarly,
    LowOfTheRowBefore,
    FirstLeftOut,
    PagesOfTheNext,
    CountOfTheWholeText,
    /// The pages that a request's last row reads no more are given back before the step.
    LeftTooEarly,
    /// Another request stores into such a page, which its owner still lists.
    StoredIntoALeavingPage,
}

/// The wrong cut port, if the fault is one of the port and changes it.
fn planted(cut: &PortWire, n: &Names, plant: Plant) -> PortWire {
    let mut p = cut.clone();
    let more = match plant {
        Plant::OneLate => 1,
        Plant::OneEarly => -1,
        _ => 0,
    };
    p.members.linear.constant += more;
    let before = cut.members.words.clone();
    for g in p.view.guards.iter_mut().filter(|g| g.words == before) {
        g.linear.constant += more;
    }
    let without = |a: &mut AffineWire, w: &Option<WordWire>| {
        a.words.retain(|(_, x)| Some(x) != w.as_ref());
    };
    match plant {
        Plant::FirstLeftOut => {
            p.view.guards.iter_mut().for_each(|g| without(g, &n.first));
        }
        Plant::PagesOfTheNext => {
            p.view.cells[0].offset.words[0].1.index.constant += n.entries;
        }
        Plant::CountOfTheWholeText => {
            without(&mut p.members, &n.low);
            for g in p.view.guards.iter_mut().filter(|g| g.words == before) {
                without(g, &n.low);
            }
        }
        _ => {}
    }
    p
}

/// Plants a fault of the tables; `None` where the step has no place for it.
fn planted_step(w: &World, s: &Step, plant: Plant) -> Option<Step> {
    let page = w.page;
    let mut s = s.clone();
    // A request, not the only one, whose last row reads nothing of a page that its first row reads.
    let last = |r: usize| s.low[s.starts[r + 1] as usize - 1] / page;
    let leaves = (0..s.lens.len()).find(|r| last(*r) > s.first[*r])?;
    match plant {
        Plant::LeftTooEarly => {
            let first = last(leaves);
            s.table[leaves].drain(..(first - s.first[leaves]) as usize);
            s.first[leaves] = first;
        }
        Plant::StoredIntoALeavingPage => {
            // One with a row that begins a page.
            let begins = |i: &usize| s.rows[*i].0 != leaves && s.rows[*i].1 % page == 0;
            let (r, x) = s.rows[(0..s.rows.len()).find(begins)?];
            // The last of the pages that leave: it has rows that the first row reads.
            let gone = s.table[leaves][(last(leaves) - s.first[leaves] - 1) as usize];
            s.table[r][(x / page - s.first[r]) as usize] = gone;
        }
        _ => return None,
    }
    s.place_rows(page);
    Some(s)
}

/// How the layout is asked.
#[derive(Clone, Copy)]
struct Ask {
    plant: Plant,
    /// Whether the facts of the two launches are asked first.
    facts: bool,
    /// Whether a port with fewer members than none counts as one with none.
    raised: bool,
}

const RIGHT: Ask = Ask {
    plant: Plant::Nothing,
    facts: true,
    raised: false,
};

/// Which fact it is, by the words that it speaks of.
fn fact_name(f: &AssertWire, n: &Names) -> &'static str {
    match f {
        AssertWire::Apart { .. } => APART,
        AssertWire::AllHold { conclusion, .. } => {
            let of = |w: &Option<WordWire>, k| {
                conclusion.words.iter().any(|(c, x)| {
                    let same =
                        |w: &WordWire| (w.buffer, w.index.constant) == (x.buffer, x.index.constant);
                    *c == k && w.as_ref().is_some_and(same)
                })
            };
            if conclusion.words.len() == 2 && of(&n.low, 1) && of(&n.first, -n.page) {
                LISTED
            } else {
                OTHER_FACT
            }
        }
        _ => OTHER_FACT,
    }
}

/// **Both readings of every row of the steps `all`.** `cut_port` and `count` are the operand's.
fn both(
    read: &Read,
    (cut_port, count): (&PortWire, &AffineWire),
    all: &[Vec<Turn>],
    lengths: &[i64],
    ask: Ask,
) -> Result<Seen, Wrong> {
    let n = read.names();
    let pages = read.params[match &read.store.view.bounds[3].terms[..] {
        [(1, VarWire::Param(p))] => p.0 as usize,
        other => panic!("a bound of another form: {other:?}"),
    }];
    let mut w = World::new(n.page, read.window(), lengths, pages.1.min(1 << 14));
    let port = planted(cut_port, &n, ask.plant);
    let wide = read.today.view.bounds[2].constant;
    // The first and the last number of a row.
    let numbers = [0, wide - 1];
    let mut pool: HashMap<i64, (Row, i64)> = HashMap::new();
    let (mut seen, mut had_pages) = (Seen::default(), HashMap::new());
    let mut planted_in = usize::from(!matches!(
        ask.plant,
        Plant::LeftTooEarly | Plant::StoredIntoALeavingPage
    ));
    for (k, turns) in all.iter().enumerate() {
        let number = k + 1;
        let lists: Vec<(usize, Vec<i64>)> = w
            .chats
            .iter()
            .map(|c| c.pages.clone())
            .enumerate()
            .collect();
        for (c, p) in lists {
            p.into_iter().for_each(|p| {
                had_pages.insert(p, c);
            });
        }
        let right = w.step(turns, number);
        let step = match planted_step(&w, &right, ask.plant) {
            Some(s) => {
                planted_in += 1;
                s
            }
            None => right.clone(),
        };
        let m = step.memory(read, &n);
        // What was there before the first step, at the places of the right tables.
        if k == 0 {
            for (c, chat) in w.chats.iter().enumerate() {
                let before = if turns.iter().any(|t| t.0 == c) {
                    chat.len
                } else {
                    chat.made.len() as i64
                };
                for x in chat.first * n.page..before {
                    let p = chat.pages[(x / n.page - chat.first) as usize];
                    for e in numbers {
                        let at = cell(read, &n, (p, x % n.page), e);
                        pool.insert(at, ((c, x, 0), e));
                    }
                }
            }
        }
        if ask.facts {
            for f in &read.facts {
                match m.holds(f) {
                    Some(true) => seen.facts += 1,
                    Some(false) => return Err((fact_name(f, &n), format!("step {number}: {f:?}"))),
                    None => seen.other_facts += 1,
                }
            }
        }
        let entry = pool.clone();
        for (i, (r, x)) in step.rows.iter().enumerate() {
            let row = (step.turns[*r].0, *x, number);
            for e in numbers {
                let at = stored(&m, &read.store.view, i as i64, e, n.page, step.slots[i]);
                pool.insert(at, (row, e));
            }
            if x % n.page == 0 {
                seen.new_pages += 1;
                let of = had_pages.get(&(step.slots[i] / n.page));
                seen.taken_again += usize::from(of.is_some_and(|c| *c != row.0));
            }
        }
        // The merged operand may be told other tables.
        let mut told = m.clone();
        if ask.plant == Plant::LowOfTheRowBefore {
            let low = n.low.as_ref().expect("a window");
            let its = |t: &&mut Table| t.buffer == low.buffer && t.from == low.index.constant;
            let t = told.tables.iter_mut().find(its).expect("the table");
            let first = t.holds[0];
            t.holds.insert(0, first);
            t.holds.pop();
        }
        for (r, (c, rows, _)) in step.turns.iter().enumerate() {
            let (a, b) = (step.starts[r], step.starts[r + 1]);
            let low = |t: i64| right.low[t as usize];
            seen.at_the_edge += usize::from(low(a) == 0 && low(b - 1) > 0 && *rows > 1);
            seen.left_inside += (low(b - 1) / n.page - low(a) / n.page) as usize;
            for i in a..b {
                let x = step.rows[i as usize].1;
                let chat = &w.chats[*c];
                let whole = |x: i64| (*c, x, chat.made[x as usize]);
                let chain: Vec<Row> = (right.low[i as usize]..=x).map(whole).collect();
                one_row(&Row1 {
                    read,
                    port: &port,
                    count,
                    m: &m,
                    told: &told,
                    entry: &entry,
                    pool: &pool,
                    step: &step,
                    numbers,
                    raised: ask.raised,
                    number,
                    at: (i, r as i64),
                    chain: &chain,
                })
                .map(|(port, own)| {
                    seen.rows += 1;
                    seen.from_port += port;
                    seen.from_step += own;
                })?;
            }
        }
        seen.steps += 1;
        w.after(&step);
    }
    assert!(
        planted_in > 0,
        "{:?}: no step has a place for it",
        ask.plant
    );
    Ok(seen)
}

/// The byte of number `e` at row `i` of page `p`, by the cell of the port.
fn cell(read: &Read, n: &Names, (p, i): (i64, i64), e: i64) -> i64 {
    let m = Memory {
        tables: vec![Table {
            buffer: n.pages.buffer,
            width: n.pages.kind.width(),
            from: n.pages.index.constant,
            len: 1,
            holds: vec![p],
            rest: 0,
        }],
        params: read.params.iter().map(|p| p.1).collect(),
    };
    let at = [0, 0, e, 0, 0, i];
    m.term(&read.today.view.cells[0].offset, &at)
        .expect("the page")
}

/// All that the two readings of one row need.
struct Row1<'a> {
    read: &'a Read,
    port: &'a PortWire,
    count: &'a AffineWire,
    m: &'a Memory,
    told: &'a Memory,
    entry: &'a HashMap<i64, (Row, i64)>,
    pool: &'a HashMap<i64, (Row, i64)>,
    step: &'a Step,
    numbers: [i64; 2],
    raised: bool,
    number: usize,
    /// The row and its batched request.
    at: (i64, i64),
    /// The rows that the graph gives it.
    chain: &'a [Row],
}

/// How many members came from the port and how many from the step.
fn one_row(x: &Row1<'_>) -> Result<(usize, usize), Wrong> {
    let (i, r) = x.at;
    let place = format!("step {}, row {i} of batched request {r}", x.number);
    let pt = [i, 0, 0, r];
    let of = |m: &Memory, v: &ViewWire, from: &HashMap<i64, (Row, i64)>, j| -> Option<Row> {
        let rows = x.numbers.map(|e| {
            let (row, n) = shown(m, v, (i, j, e, r)).and_then(|at| from.get(&at))?;
            (*n == e).then_some(*row)
        });
        rows[0].filter(|a| rows[1] == Some(*a))
    };
    let today = &x.read.today;
    let all = x.m.term(&today.members, &pt).expect("a count");
    let good = all == x.chain.len() as i64
        && (0..all).all(|j| of(x.m, &today.view, x.pool, j) == Some(x.chain[j as usize]));
    if !good {
        return Err((TODAY, place));
    }
    let mut had = x.told.term(&x.port.members, &pt).expect("a count");
    let n = x.told.term(x.count, &pt).expect("a count");
    if had < 0 && x.raised {
        had = 0;
    }
    if had < 0 {
        return Err((BELOW_NOTHING, format!("{place}: {had}")));
    }
    for j in 0..had {
        let got = of(x.told, &x.port.view, x.entry, j);
        let want = x.chain.get(j as usize);
        if got.as_ref() != want {
            return Err((
                ANOTHER,
                format!("{place}: member {j} is {got:?}, not {want:?}"),
            ));
        }
    }
    let after = (had..n).find(|j| shown(x.told, &x.port.view, (i, *j, 0, r)).is_some());
    if let Some(j) = after {
        return Err((SHOWS_MORE, format!("{place}: member {j}")));
    }
    for j in had..n {
        // `extended_item` of the core.
        let u = i + 1 - n + j;
        if !(0..=i).contains(&u) {
            return Err((NO_ROW, format!("{place}: member {j} is of row {u}")));
        }
        let (q, at) = x.step.rows[u as usize];
        let got = (x.step.turns[q].0, at, x.number);
        let want = x.chain.get(j as usize);
        if Some(&got) != want {
            return Err((
                ANOTHER,
                format!("{place}: member {j} is {got:?}, not {want:?}"),
            ));
        }
    }
    if n != x.chain.len() as i64 {
        return Err((NOT_COUNTED, format!("{place}: {n} of {}", x.chain.len())));
    }
    Ok((had as usize, (n - had) as usize))
}

// ---------------------------------------------------------------- The plans
/// The plans of the small Gemma with a window of `window` positions, in pages of `page`: a unit an
/// operator, for steps of these sizes.
pub(crate) fn small(window: i64, page: u64, sizes: &[BatchBucketWire]) -> ReadPlans {
    let was = "\"sliding_window\":3,";
    assert_eq!(CONFIG.matches(was).count(), 1);
    let text = CONFIG.replace(was, &format!("\"sliding_window\":{window},"));
    let model = Gemma3Window
        .read(config(&text).expect("a config"))
        .expect("a model");
    let mut kernels = sliding_window_catalog();
    kernels.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: sizes.to_vec(),
    }];
    for e in &mut kernels.entries {
        e.covers.buckets = sizes.to_vec();
    }
    let at = Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices: vec![DEVICE],
        rows_per_page: page,
        pages: vec![97, 61],
        slots: 32,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    };
    let plans = plans_on_gpus(&model, &Parallelism::ONE, &kernels, &at);
    let mut plans: ReadPlans = plans.unwrap_or_else(|e| panic!("{e:?}")).into();
    state_ranges(&mut plans.deployment);
    plans
}

pub(crate) fn size(requests: u64, tokens: u64) -> BatchBucketWire {
    BatchBucketWire { requests, tokens }
}

const PLANTS: &[(Plant, &[&str])] = &[
    (Plant::OneLate, &[ANOTHER]),
    (Plant::OneEarly, &[NO_ROW, ANOTHER]),
    (Plant::PagesOfTheNext, &[ANOTHER]),
    (Plant::LowOfTheRowBefore, &[ANOTHER, BELOW_NOTHING]),
    (Plant::FirstLeftOut, &[ANOTHER]),
    (Plant::CountOfTheWholeText, &[ANOTHER, NO_ROW]),
    (Plant::LeftTooEarly, &[LISTED]),
    (Plant::StoredIntoALeavingPage, &[APART]),
];

/// The faults that a read without a window can have.
const OF_ALL: usize = 3;

/// What came of one read.
#[derive(Default)]
struct Came {
    refused: usize,
    right: usize,
    asked: usize,
    found: usize,
}

/// `read` member by member, if the window takes its step; and each fault planted in a step of seven
/// requests. `w`: the window of the plans.
fn laid_one(name: &str, read: &Read, w: i64) -> Came {
    let (rows, window) = (read.most_rows(), read.window());
    let mut came = Came::default();
    let (port, count) = match cut(&read.today, rows) {
        Ok(x) => x,
        Err(why) => {
            assert_eq!(why, STEP_PAST_WINDOW, "{name}, {:?}", read.step);
            assert!(window.is_some_and(|w| rows > w));
            came.refused = 1;
            return came;
        }
    };
    assert!(window.is_none_or(|w| rows <= w));
    // The reads that keep every page have the same requests.
    let (lens, most) = (lengths(w, read.names().page), rows.min(w));
    let one = read.most_of_one();
    let steps = fitted(turns(most.max(6)), read.step, one);
    let ask = |ask| both(read, (&port, &count), &steps, &lens, ask);
    let seen = ask(RIGHT).unwrap_or_else(|(why, at)| panic!("{name}: {why}: {at}"));
    println!(
        "LAID {name}, {:?}, window {window:?}, rows asked as a fact {:?}: {seen:?}",
        read.step,
        read.rows_asked()
    );
    assert!(seen.facts > 0 && seen.from_port > 0 && seen.from_step >= seen.rows);
    came.right = 1;
    if read.step.requests < 7 || rows.min(one) < 8 {
        return came;
    }
    if window.is_some() {
        let all = [
            seen.at_the_edge,
            seen.left_inside,
            seen.new_pages,
            seen.taken_again,
        ];
        assert!(all.iter().all(|n| *n > 0), "{name}: {seen:?}");
    }
    let its = if window.is_some() {
        PLANTS
    } else {
        &PLANTS[..OF_ALL]
    };
    for (plant, want) in its {
        came.asked += 1;
        let got = ask(Ask {
            plant: *plant,
            ..RIGHT
        });
        let (why, at) = got.expect_err("a planted fault passed");
        println!(
            "FAULT {name}, {:?}, window {window:?}, {plant:?}: {why}: {at:.160}",
            read.step
        );
        assert!(want.contains(&why), "{plant:?}: {why}: {at}");
        came.found += 1;
        // Without the facts the store in place reads another row: they are what refuses it.
        if [LISTED, APART].contains(&why) {
            let got = ask(Ask {
                plant: *plant,
                facts: false,
                raised: false,
            });
            assert_eq!(got.expect_err("nothing is wrong").0, TODAY, "{plant:?}");
        }
    }
    came
}

/// **Each read of `plans`, by [`laid_one`].** Gives how many reads there are and how many forms of
/// them were refused by name.
pub(crate) fn laid(name: &str, plans: &Plans) -> (usize, usize) {
    let (reads, n) = reads(plans);
    let mut all = reads.iter().filter_map(Read::window);
    let w = all.next().expect("a read with a window");
    let next = AtomicUsize::new(0);
    let work = || {
        let mut sum = Came::default();
        while let Some(read) = reads.get(next.fetch_add(1, Ordering::Relaxed)) {
            let c = laid_one(name, read, w);
            sum.refused += c.refused;
            sum.right += c.right;
            sum.asked += c.asked;
            sum.found += c.found;
        }
        sum
    };
    let mut sum = Came::default();
    std::thread::scope(|s| {
        let all: Vec<_> = (0..4).map(|_| s.spawn(work)).collect();
        for c in all.into_iter().map(|t| t.join().expect("a layout")) {
            sum.refused += c.refused;
            sum.right += c.right;
            sum.asked += c.asked;
            sum.found += c.found;
        }
    });
    println!(
        "TOLD {name}: {n} reads in {} forms: {} laid out right, {} refused by name; faults found {} of {}",
        reads.len(),
        sum.right,
        sum.refused,
        sum.found,
        sum.asked
    );
    assert_eq!(sum.right + sum.refused, reads.len());
    (n, sum.refused)
}

/// Windows of 8 and 16 positions over pages of 4 and 16, steps of one row, a row a request and as
/// many rows as the window.
#[test]
fn small_windows_member_by_member() {
    for (window, page) in [(8, 4), (16, 4), (8, 16), (16, 16)] {
        let sizes = [size(8, window as u64), size(1, 1), size(1, window as u64)];
        let plans = small(window, page, &sizes).built;
        let name = format!("small Gemma, window {window}, pages of {page}");
        let (n, refused) = laid(&name, &plans);
        assert!(n > 0 && refused == 0, "{name}");
    }
}

/// **A step of more rows than the window is refused by name.** Without that refusal a row deep in
/// such a step has a port with fewer members than none; and the operand itself is right even there,
/// if such a port counts as one with none.
#[test]
fn a_step_longer_than_the_window() {
    let plans = small(8, 4, &[size(8, 16), size(1, 1)]).built;
    let (n, refused) = laid("small Gemma, 16 rows over a window of 8", &plans);
    assert!(n > 0 && refused > 0);
    past_the_window(&plans, 16);
}

/// Every read with a window in the steps of `rows` rows, cut without the refusal.
fn past_the_window(plans: &Plans, rows: i64) {
    let (reads, _) = reads(plans);
    let of = |r: &&Read| r.most_rows() == rows && r.window().is_some();
    let its: Vec<&Read> = reads.iter().filter(of).collect();
    assert!(!its.is_empty(), "no step of {rows} rows");
    let one = |read: &Read| {
        let w = read.window().expect("one");
        assert_eq!(cut(&read.today, rows).err(), Some(STEP_PAST_WINDOW));
        let (port, count) = cut(&read.today, w).expect("the form alone");
        let steps = fitted(turns(rows), read.step, read.most_of_one());
        let lens = lengths(w, read.names().page);
        let ask = |raised| {
            let ask = Ask { raised, ..RIGHT };
            both(read, (&port, &count), &steps, &lens, ask)
        };
        let (why, at) = ask(false).expect_err("a count below nothing passed");
        println!("FAULT {rows} rows over a window of {w}: {why}: {at}");
        assert_eq!(why, BELOW_NOTHING);
        let seen = ask(true).unwrap_or_else(|(why, at)| panic!("{why}: {at}"));
        println!("LAID {rows} rows over a window of {w}, none for fewer than none: {seen:?}");
    };
    std::thread::scope(|s| {
        for read in its {
            s.spawn(move || one(read));
        }
    });
}

/// **The published Gemma 3 27B on two GPUs**: 52 layers with a window of 1,024 and 10 without.
/// Steps of more than 1,024 rows are refused by name, one of 2,048 among them.
#[test]
fn published_sizes_on_two_gpus() {
    let plans = &gemma3_27b::whole().expect("plans").built;
    let (n, refused) = laid("Gemma 3 27B, two GPUs", plans);
    assert!(n > 0 && refused > 0);
    past_the_window(plans, 2048);
}
