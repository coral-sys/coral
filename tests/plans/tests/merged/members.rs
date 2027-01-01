//! **What each attention of a merged step hands a row, member by member**, against what the port of
//! the plan before the merge reads behind the store ([`compared`]). Two steps of three requests are
//! laid out in the pages: request 0 has two drafts in the first step, both rejected, and new rows
//! at their positions in the second; the rows of request 2 cross into a new page. A count of ports
//! or operands sees none of the faults that this finds.
use coral_plan_schema::data::*;
use coral_plan_schema::ids::BufferIxWire;
use coral_planner_lm::merge::Merged;
use std::collections::BTreeMap;

/// What word `i` of the table that a term names holds.
type Words<'a> = &'a dyn Fn(&WordWire, i64) -> i64;

fn linear_at(l: &LinearWire, at: &[i64]) -> i64 {
    let of = |(k, v): &(i64, VarWire)| match v {
        VarWire::Dim(d) => k * at[*d as usize],
        VarWire::Param(_) | VarWire::ItemDiv(_) | VarWire::ItemMod(_) => {
            panic!("a term of another kind: {l:?}")
        }
    };
    assert!(l.stride_terms.is_empty());
    l.constant + l.terms.iter().map(of).sum::<i64>()
}

fn term_at(a: &AffineWire, at: &[i64], words: Words<'_>) -> i64 {
    let own = a.words.iter();
    let own = own.map(|(k, w)| k * words(w, linear_at(&w.index, at)));
    linear_at(&a.linear, at) + own.sum::<i64>()
}

/// Whether the view shows the point, and the byte of its cell.
fn shows(v: &ViewWire, at: &[i64], words: Words<'_>) -> (bool, i64) {
    let there = v.guards.iter().all(|g| term_at(g, at, words) >= 0);
    (there, term_at(&v.cells[0].offset, at, words))
}

/// The tables of one step.
struct Step {
    /// The length of each request, the step's own rows among them.
    lens: [i64; 3],
    /// The first row of each request, and the end of the last one's.
    starts: [i64; 4],
}

impl Step {
    /// The request of row `i`, and its position there.
    fn place(&self, i: i64) -> (i64, i64) {
        let mut all = (0..3usize).filter(|r| (self.starts[*r]..self.starts[r + 1]).contains(&i));
        let r = all.next().expect("a request");
        (r as i64, self.lens[r] - self.starts[r + 1] + i)
    }
}

/// The tables that a port and a store name, by their first words.
struct Tables {
    starts: WordWire,
    lens: WordWire,
    pages: WordWire,
    /// The entries of the page table a request.
    entries: i64,
    slots: Option<WordWire>,
}

impl Tables {
    /// Those of page port `p`, whose count of members up to a row's own is `count`, and of the
    /// store `o`.
    fn of(p: &PortWire, count: &AffineWire, o: Option<&OutputWire>) -> Tables {
        let pin = p.pin.as_ref().expect("a pin");
        let pages = p.view.cells[0].offset.words[0].1.clone();
        let entries = pages.index.terms.iter().map(|(k, _)| *k).max();
        let slot = |o: &OutputWire| {
            let mut all = o.view.guards.iter().flat_map(|g| &g.words);
            all.next().expect("a slot").1.clone()
        };
        Tables {
            starts: pin.guards[0].words[0].1.clone(),
            lens: count.words[0].1.clone(),
            entries: entries.expect("a table of several entries"),
            pages,
            slots: o.map(slot),
        }
    }

    /// Word `i` of the table of `w`, in step `x` with pages of `rows` rows.
    fn word(&self, x: &Step, rows: i64, w: &WordWire, i: i64) -> i64 {
        let within = |of: &WordWire, n: i64| {
            let i = i - of.index.constant;
            (w.buffer == of.buffer && w.kind == of.kind && (0..n).contains(&i)).then_some(i)
        };
        if let Some(r) = within(&self.starts, 4) {
            return x.starts[r as usize];
        }
        if let Some(r) = within(&self.lens, 3) {
            return x.lens[r as usize];
        }
        if let Some(t) = self.slots.as_ref().and_then(|s| within(s, x.starts[3])) {
            let (r, j) = x.place(t);
            return rows * page(r, j / rows) + j % rows;
        }
        let k = within(&self.pages, 3 * self.entries);
        let k = k.unwrap_or_else(|| panic!("a word of no table: {w:?} at {i}"));
        page(k / self.entries, k % self.entries)
    }
}

/// The page that entry `p` of request `r` names.
fn page(r: i64, p: i64) -> i64 {
    1 + 12 * r + p
}

/// A kept row: its request, its position, and the step that made it, 0 for one that was there. A
/// row that takes the place of a rejected draft is another.
type Row = (i64, i64, i64);

/// One attention of the merged step: its port and count, and the store of what its body node gives.
struct Merges<'a> {
    port: &'a PortWire,
    count: &'a AffineWire,
    store: &'a OutputWire,
}

/// Both readings of every row of two steps; how many rows of them had a member in a page that the
/// step itself began.
fn both_readings(m: &Merges<'_>, today: &PortWire) -> Result<usize, String> {
    let (p, count) = (m.port, m.count);
    let now = Tables::of(p, count, Some(m.store));
    let was = Tables::of(today, &today.members, None);
    let rows = linear_at(&p.view.bounds[5], &[]);
    // Request 2 ends 6 rows short of a whole page.
    let had = [6, 3, rows * (6 + rows - 1).div_euclid(rows) - 6];
    let steps = [
        Step {
            lens: [9, 4, had[2] + 16],
            starts: [0, 3, 4, 20],
        },
        Step {
            lens: [10, 5, had[2] + 18],
            starts: [0, 3, 4, 6],
        },
    ];
    // The first position that each step makes, by request.
    let news = [had, [7, 4, had[2] + 16]];
    let made = |s: usize, r: i64, j: i64| -> i64 {
        let r = r as usize;
        i64::from(j >= news[0][r]).max(if s == 1 && j >= news[1][r] { 2 } else { 0 })
    };
    let mut pool: BTreeMap<i64, Row> = BTreeMap::new();
    let mut crossed = 0;
    for (s, x) in steps.iter().enumerate() {
        let words = |w: &WordWire, i: i64| now.word(x, rows, w, i);
        let before = |w: &WordWire, i: i64| was.word(x, rows, w, i);
        let point = |i: i64, r: i64, j: i64| [i, j, 0, r, j / rows, j % rows];
        if s == 0 {
            for (r, n) in (0..3).zip(had) {
                for j in 0..n {
                    let at = shows(&today.view, &point(x.starts[r as usize], r, j), &before).1;
                    pool.insert(at, (r, j, 0));
                }
            }
        }
        let entry = pool.clone();
        for i in 0..x.starts[3] {
            let (r, j) = x.place(i);
            let places = (0..40).flat_map(|g| (0..rows).map(move |h| [i, 0, 0, g, h]));
            let places = places.map(|at| shows(&m.store.view, &at, &words));
            let to: Vec<i64> = places.filter(|(there, _)| *there).map(|p| p.1).collect();
            let [to] = to[..] else {
                return Err(format!("row {i} is stored in {} places", to.len()));
            };
            pool.insert(to, (r, j, s as i64 + 1));
        }
        for i in 0..x.starts[3] {
            let (r, j) = x.place(i);
            let guards = &p.pin.as_ref().expect("a pin").guards;
            let of = |r: &i64| {
                let mut all = guards.iter();
                all.all(|g| term_at(g, &[i, 0, 0, *r], &words) >= 0)
            };
            let of: Vec<i64> = (0..3).filter(of).collect();
            if of != [r] {
                return Err(format!("step {s}: row {i} is of the requests {of:?}"));
            }
            let read = |v: &ViewWire, words: Words<'_>, pool: &BTreeMap<i64, Row>, j: i64| {
                let (there, cell) = shows(v, &point(i, r, j), words);
                there.then(|| pool.get(&cell).copied()).flatten()
            };
            let chain: Vec<_> = (0..=j).map(|j| Some((r, j, made(s, r, j)))).collect();
            let n = term_at(&today.members, &[i, 0, 0, r], &before);
            let old: Vec<_> = (0..n)
                .map(|j| read(&today.view, &before, &pool, j))
                .collect();
            if old != chain {
                return Err(format!("step {s}, row {i}: today it reads {old:?}"));
            }
            // The port at the unit's entry, and then the values of the rows up to this one.
            let from_port = term_at(&p.members, &[i, 0, 0, r], &words);
            let all = term_at(count, &[i, 0, 0, r], &words);
            if (from_port..all).any(|j| shows(&p.view, &point(i, r, j), &words).0) {
                return Err(format!(
                    "step {s}, row {i}: the port shows more than it has"
                ));
            }
            let mut merged: Vec<_> = (0..from_port)
                .map(|j| read(&p.view, &words, &entry, j))
                .collect();
            for j in from_port..all {
                let from = i + 1 - all + j;
                if !(0..=i).contains(&from) {
                    return Err(format!("step {s}, row {i} takes from row {from}"));
                }
                let (r, j) = x.place(from);
                merged.push(Some((r, j, s as i64 + 1)));
            }
            if merged != chain {
                let j = (0..)
                    .find(|j| merged.get(*j) != chain.get(*j))
                    .expect("one");
                return Err(format!(
                    "step {s}, row {i} of request {r}: member {j} is {:?}, not {:?}",
                    merged.get(j),
                    chain.get(j)
                ));
            }
            crossed += usize::from(j >= rows * (had[r as usize].div_euclid(rows) + 1));
        }
    }
    Ok(crossed)
}

/// **Each operand of plan `plan` that goes on with the unit's own rows, held against the port that
/// it was**: how many there are.
///
/// # Errors
/// The first member that is another, and whose.
pub(crate) fn compared(old: &DeploymentWire, m: &Merged, plan: usize) -> Result<usize, String> {
    let (new, how) = (&m.plans.deployment, &m.how[plan]);
    let was = &old.plans[plan];
    let mut n = 0;
    for (u, unit) in new.plans[plan].units.iter().enumerate() {
        let k = &new.contracts[unit.contract.0 as usize];
        for a in k.body.iter().flat_map(|b| &b.args) {
            let OperandWire::Extended {
                init, body, count, ..
            } = a
            else {
                continue;
            };
            let (port, t) = (
                &k.inputs[*init as usize],
                &unit.binding.inputs[*init as usize],
            );
            let pool = port.view.cells[0].buffer;
            let stores = k.outputs.iter().zip(&unit.binding.outputs);
            let mut stores = stores.filter(|(o, x)| {
                o.source == OperandWire::Body(*body)
                    && x.node == t.node
                    && o.view.cells[0].buffer == pool
            });
            let store = stores.next().ok_or("no store of these rows")?.0;
            let same = |b: BufferIxWire| how.buffers[b.0 as usize] == Some(pool);
            let parts = was.units.iter().zip(&how.now_in).filter(|(_, r)| **r == u);
            let ports = parts.flat_map(|(old_unit, _)| {
                let k = &old.contracts[old_unit.contract.0 as usize];
                k.inputs.iter().zip(&old_unit.binding.inputs)
            });
            let mut ports: Vec<&PortWire> = ports
                .filter(|(q, x)| {
                    x.node == t.node && q.pin.is_some() && same(q.view.cells[0].buffer)
                })
                .map(|(q, _)| q)
                .collect();
            ports.dedup();
            let [today] = ports[..] else {
                return Err(format!("{} ports read these rows", ports.len()));
            };
            let crossed = both_readings(&Merges { port, count, store }, today)?;
            if crossed == 0 {
                return Err("no row began a page".to_string());
            }
            n += 1;
        }
    }
    Ok(n)
}

/// **The two facts on which a store in place rests, each asked** in what the merged unit `k` asks
/// for: the slot of a new row is the place that the page port has for its position, in both
/// directions, and no such slot is the place of a row that a request had before the step. The parts
/// that store ask for them; no other part reads the slots.
///
/// # Errors
/// Which one is missing.
pub(crate) fn store_facts(k: &ContractWire) -> Result<(), String> {
    let pages: Vec<_> = k.body.iter().flat_map(|b| &b.args).collect();
    let extended = pages.iter().find_map(|a| match a {
        OperandWire::Extended {
            init, body, count, ..
        } => Some((*init, *body, count)),
        _ => None,
    });
    let (init, body, count) = extended.ok_or("no attention goes on with the unit's own rows")?;
    let port = &k.inputs[init as usize];
    let store = k.outputs.iter().find(|o| {
        o.source == OperandWire::Body(body) && o.view.cells[0].buffer == port.view.cells[0].buffer
    });
    let t = Tables::of(port, count, Some(store.ok_or("no store of these rows")?));
    let slots = t.slots.as_ref().ok_or("no slots")?.buffer;
    let of = |a: &AffineWire, b: BufferIxWire| {
        let mut words = a.words.iter().filter(|(_, w)| w.buffer == b);
        words.next().map(|(k, _)| k.signum())
    };
    let asked = &k.events[0].int_pre;
    let old_rows = |a: &&AssertWire| {
        let AssertWire::Apart { left, right } = a else {
            return false;
        };
        let had = |g: &AffineWire| g.words.len() == 3 && of(g, t.lens.buffer) == Some(1);
        of(&left.value, slots) == Some(1)
            && of(&right.value, t.pages.buffer) == Some(1)
            && right.guards.iter().any(had)
    };
    let n = asked.iter().filter(old_rows).count();
    if n == 0 {
        return Err("that a new row is stored apart from the old ones".to_string());
    }
    for sign in [1, -1] {
        let place = |a: &&AssertWire| {
            matches!(a, AssertWire::AllHold { rank: 4, conclusion, .. }
                if of(conclusion, slots) == Some(sign) && of(conclusion, t.pages.buffer) == Some(-sign))
        };
        let n = asked.iter().filter(place).count();
        if n == 0 {
            return Err(format!("that a slot is its position's place, sign {sign}"));
        }
    }
    Ok(())
}
