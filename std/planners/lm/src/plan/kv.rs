//! The facts about values kept in pages (keys and values) at a plan's two ends, entry and exit. A
//! paged read has coordinates (row `t`, position `j`, element `e`, request `s`, page `p`, row in
//! page `r`). Two guards pin `t` to a row of request `s` (`t - T[s] >= 0` and
//! `T[s+1] - 1 - t >= 0`), and a third lets `t` see the positions of its causal window
//! (`len[s] - T[s+1] + t - j >= 0`). The facts at the ends name no row: they are about the same
//! cells over (j, e, s, p, r), with one guard on the position in place of those three. A read that
//! leaves out the positions before a window has a fourth guard, `low`, which grows with the
//! position and falls with the row. The facts then have a second one.
//!
//! - At entry, the positions before this execution's rows of each request:
//!   `len[s] - T[s+1] + T[s] - 1 - j >= 0`, the window guard less the first pin less one. They hold
//!   the values of earlier executions. The lowest position is the first row's: `low` plus the first
//!   pin.
//! - At exit, every position of each request: `len[s] - 1 - j >= 0`, the window guard plus the
//!   second pin. This execution's rows come from its own stores, the rest from the entry. The
//!   lowest position is that of the row after the last: `low` less the second pin less one.
//!
//! A read whose old pages have been given back names its member `j` as position `low[t] + j`, with
//! one word `low` for each row (`by_position`). Its facts are over the position itself, so they
//! load no word of a row. `first[s]`, the first page that the request still lists, stays in the two
//! page guards and bounds the positions from below.
//!
//! A read of closed blocks of `k` positions has a member for each block, and counts them by one
//! word for each row, `closed[t] - 1 - j >= 0` (`by_places`). A fact of its contract ties that word
//! to the row's position, so its facts load no word of a row either: at entry the blocks that end
//! before this execution's rows, `len[s] - T[s+1] + T[s] - k - k j >= 0`, and at exit those that
//! end within the request, `len[s] - k - k j >= 0`.
//!
//! A read of the positions before the execution's rows has that guard in place of the one on the
//! window, `len[s] - T[s+1] + T[s] - 1 - j >= 0`, and its entry fact is the read's own. A plan that
//! keeps nothing there has no fact at exit: a fact there is about every position of each request,
//! and its rows have no such value.
//!
//! This module also gives the order of a step's tables in the upload block (`order_step_tables`).
use super::frame::Home;
use super::visit;
use coral_plan_schema::pieces::by_position;
use coral_plan_schema::data::{
    AffineWire, AssertWire, CellWire, LinearWire, TargetWire, VarWire, ViewWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;
use coral_plan_schema::planned::fact_buffers as names;
use std::cmp::Reverse;

/// The entry and exit facts about the kept value that a paged read through `view` and `target`
/// names, or `None` when the read is not of that form. `pre` are the facts that the reading
/// contract states at its start. `keeps`: the plan also stores the value of its own rows. One that
/// does not leaves what it found, and [`left_as_found`] gives its exit fact.
pub(crate) fn pool_facts(
    view: &ViewWire,
    target: &TargetWire,
    pre: &[AssertWire],
    keeps: bool,
) -> Option<(AssertWire, Option<AssertWire>)> {
    if target.index.words.is_empty() {
        return match by_places(view, target, pre) {
            Some(view) => facts_of(&view, target, keeps),
            None => facts_of(view, target, keeps),
        };
    }
    let (view, target) = by_position(view, target, pre)?;
    facts_of(&view, &target, keeps)
}

/// The facts of [`pool_facts`] about one value of a plan's frame: its rank, node and sub, what the
/// plan finds at its entry, and what it leaves at its exit, if it says so.
pub(crate) type PoolFact = ((u64, u64, u64), AssertWire, Option<AssertWire>);

/// The facts of [`pool_facts`] about one value, in terms of what the buffers hold and not of a
/// frame's numbers for them, for a plan that keeps the value and reads none of it: it finds what
/// earlier plan invocations kept, and has to leave it to the next one.
#[derive(Clone, Debug)]
pub(crate) struct PassedOn {
    /// The rank, node and sub.
    pub(crate) key: (u64, u64, u64),
    /// What a plan invocation finds.
    pub(crate) entry: AssertWire,
    /// What one that keeps its own rows leaves.
    pub(crate) exit: AssertWire,
    /// The buffers that the two name, each with its home on that rank.
    pub(crate) homes: Vec<(BufferIxWire, Home)>,
}

impl PassedOn {
    /// The facts `entry` and `exit` about the value `key`, in a frame whose buffers hold what
    /// `home` says.
    pub(crate) fn of(
        key: (u64, u64, u64),
        (entry, exit): (AssertWire, AssertWire),
        home: &dyn Fn(BufferIxWire) -> Option<Home>,
    ) -> PassedOn {
        let mut named = names(&entry);
        named.extend(names(&exit));
        named.sort_by_key(|b| b.0);
        named.dedup();
        let homes = named.into_iter().filter_map(|b| Some((b, home(b)?)));
        PassedOn {
            key,
            homes: homes.collect(),
            entry,
            exit,
        }
    }
}

/// What a plan that does not keep a row of a value leaves of it: all that it found by `entry`. Its
/// entry counts that by the lengths and starts, which speak of its own rows too, so nothing would
/// count it when those are done. The exit fact counts it by `table`, a buffer and the byte in it
/// where the table begins, with the length of each request before the plan invocation; the second
/// fact says for each request that this is no more than what the entry counts. `None` for another
/// form of `entry`.
pub(crate) fn left_as_found(
    entry: &AssertWire,
    (buffer, at): (BufferIxWire, u64),
) -> Option<(AssertWire, AssertWire)> {
    let AssertWire::Stores { view, target } = entry.clone() else {
        return None;
    };
    let count = view.guards.first()?.clone();
    let (_, first) = count.words.first()?;
    let [(1, VarWire::Dim(request))] = first.index.terms[..] else {
        return None;
    };
    let before = |dim| WordWire {
        buffer,
        index: LinearWire {
            constant: (at / first.kind.width()) as i64,
            terms: vec![(1, VarWire::Dim(dim))],
            stride_terms: vec![],
        },
        kind: first.kind,
    };
    let of_each = |(c, w): &(i64, WordWire)| {
        let index = moved(&w.index, request, 0);
        (*c, WordWire { index, ..w.clone() })
    };
    let mut words: Vec<_> = count.words.iter().map(of_each).collect();
    words.push((-1, before(0)));
    let no_more = AssertWire::AllHold {
        rank: 1,
        bounds: vec![view.bounds.get(request as usize)?.clone()],
        guards: vec![],
        conclusion: AffineWire {
            linear: LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            },
            words,
        },
    };
    let mut left = view;
    left.guards[0].words = vec![(1, before(request))];
    Some((AssertWire::Stores { view: left, target }, no_more))
}

/// `a` with each buffer at the place that `to` gives: another number, and so many bytes further on.
/// `None`: a buffer has none, or a word would not lie at a whole word.
pub(crate) fn placed_at(
    a: &AssertWire,
    to: &dyn Fn(BufferIxWire) -> Option<(BufferIxWire, u64)>,
) -> Option<AssertWire> {
    let AssertWire::Stores { mut view, target } = a.clone() else {
        return None;
    };
    let words = |a: &mut AffineWire| {
        a.words.iter_mut().try_for_each(|(_, w)| {
            let (buffer, at) = to(w.buffer)?;
            let width = w.kind.width();
            w.index.constant += i64::try_from(at / width).ok()?;
            w.buffer = buffer;
            (at % width == 0).then_some(())
        })
    };
    view.guards.iter_mut().try_for_each(words)?;
    for c in &mut view.cells {
        words(&mut c.offset)?;
        let (buffer, at) = to(c.buffer)?;
        c.offset.linear.constant += i64::try_from(at).ok()?;
        c.buffer = buffer;
    }
    Some(AssertWire::Stores { view, target })
}

/// The coefficient of coordinate `d`.
fn coef(a: &AffineWire, d: u64) -> i64 {
    a.linear
        .terms
        .iter()
        .filter(|(_, v)| matches!(v, VarWire::Dim(x) if *x == d))
        .map(|(k, _)| *k)
        .sum()
}

/// `l` with coordinate `to` in the place of `from`.
fn moved(l: &LinearWire, from: u64, to: u64) -> LinearWire {
    let at = |v: &VarWire| match v {
        VarWire::Dim(d) if *d == from => VarWire::Dim(to),
        other => var(other),
    };
    LinearWire {
        terms: l.terms.iter().map(|(c, v)| (*c, at(v))).collect(),
        ..l.clone()
    }
}

/// The view of a read of closed blocks, with its guard on the block written in positions. Member
/// `j` is the block of `k` positions that ends at position `k j + k - 1`, as the read's name says,
/// and the guard is `closed[t] - 1 - j >= 0`. The new guard is `k` times that one plus a fact of
/// `pre`: `k closed[t]` is at most the number of positions up to and with row `t`'s own, over the
/// rows and the requests that hold them. `closed` cancels in the sum. `None` for another form.
fn by_places(view: &ViewWire, target: &TargetWire, pre: &[AssertWire]) -> Option<ViewWire> {
    let k = coef(&target.index, 1);
    let of_row = |w: &WordWire| matches!(w.index.terms[..], [(1, VarWire::Dim(0))]);
    let at = view.guards.iter().position(|g| {
        coef(g, 0) == 0 && coef(g, 1) == -1 && matches!(&g.words[..], [(1, w)] if of_row(w))
    })?;
    let count = word_text(&view.guards[at].words[0].1);
    // The fact's coordinates are the row and the request, which the read has as its first and its
    // fourth.
    let request = |l: &LinearWire| moved(l, 1, 3);
    let own = pre.iter().find_map(|fact| match fact {
        AssertWire::AllHold {
            rank: 2,
            conclusion,
            ..
        } if coef(conclusion, 0) == 1
            && conclusion
                .words
                .iter()
                .any(|(c, w)| *c == -k && word_text(w) == count) =>
        {
            let words = conclusion.words.iter().map(|(c, w)| {
                (
                    *c,
                    WordWire {
                        index: request(&w.index),
                        ..w.clone()
                    },
                )
            });
            Some(AffineWire {
                linear: request(&conclusion.linear),
                words: words.collect(),
            })
        }
        _ => None,
    })?;
    let mut out = view.clone();
    out.guards[at] = sum(&[(1, &own), (k, &view.guards[at])], 0);
    Some(out)
}

/// [`pool_facts`] of a read whose coordinate 1 is the position, or the block that ends at one.
fn facts_of(
    view: &ViewWire,
    target: &TargetWire,
    keeps: bool,
) -> Option<(AssertWire, Option<AssertWire>)> {
    if view.rank < 2 || view.bounds.is_empty() {
        return None;
    }
    let rowed: Vec<usize> = (0..view.guards.len())
        .filter(|&g| coef(&view.guards[g], 0) != 0)
        .collect();
    let find = |t: i64, j: i64| {
        rowed
            .iter()
            .copied()
            .find(|&g| coef(&view.guards[g], 0) == t && coef(&view.guards[g], 1) == j)
    };
    let k = coef(&target.index, 1);
    let (pin0, pin1, window) = (find(1, 0)?, find(-1, 0)?, find(1, -k));
    let low = find(-1, 1);
    if rowed.len() != 2 + usize::from(window.is_some()) + usize::from(low.is_some()) {
        return None;
    }
    let [pin0_guard, pin1_guard] = [pin0, pin1].map(|g| &view.guards[g]);
    // Without a window that ends at the row: the guard that ends the read before the execution's
    // rows.
    let older = match window {
        Some(_) => None,
        None => Some((0..view.guards.len()).find(|&g| {
            let of = &view.guards[g];
            !rowed.contains(&g) && coef(of, 1) == -k && of.words.len() == 3
        })?),
    };
    let (entry_guard, exit_guard) = match (window, older) {
        (Some(w), _) => {
            let upto = &view.guards[w];
            (
                sum(&[(1, upto), (-1, pin0_guard)], -1),
                sum(&[(1, upto), (1, pin1_guard)], 0),
            )
        }
        (None, g) => {
            let before = &view.guards[g?];
            (
                before.clone(),
                sum(&[(1, before), (1, pin0_guard), (1, pin1_guard)], 1),
            )
        }
    };
    let first = |pin: usize, k: i64, constant: i64| {
        low.map(|g| sum(&[(1, &view.guards[g]), (k, &view.guards[pin])], constant))
    };
    let fact = |guard: AffineWire, first: Option<AffineWire>| -> Option<AssertWire> {
        let mut guards = vec![];
        for g in std::iter::once(&guard).chain(&first) {
            if coef(g, 0) != 0 {
                return None;
            }
            guards.push(lower_affine(g)?);
        }
        for (g, a) in view.guards.iter().enumerate() {
            if !rowed.contains(&g) && older != Some(g) {
                guards.push(lower_affine(a)?);
            }
        }
        let v = ViewWire {
            rank: view.rank - 1,
            bounds: view.bounds[1..]
                .iter()
                .map(lower_linear)
                .collect::<Option<Vec<_>>>()?,
            guards,
            cells: view
                .cells
                .iter()
                .map(lower_cell)
                .collect::<Option<Vec<_>>>()?,
            write_units: vec![],
            codec: view.codec,
            lane: lower_linear(&view.lane)?,
        };
        let t = TargetWire {
            node: coral_plan_schema::data::NodeIdWire {
                base: target.node.base,
                sub: target.node.sub,
            },
            group: lower_affine(&target.group)?,
            index: lower_affine(&target.index)?,
            element: lower_affine(&target.element)?,
            pin: None,
        };
        Some(AssertWire::Stores { view: v, target: t })
    };
    Some((
        fact(entry_guard, first(pin0, 1, 0))?,
        match older {
            Some(_) if !keeps => None,
            _ => Some(fact(exit_guard, first(pin1, -1, -1))?),
        },
    ))
}

/// `constant + sum of k * a` over the given terms, like terms and like words merged.
fn sum(parts: &[(i64, &AffineWire)], constant: i64) -> AffineWire {
    let mut terms: Vec<(i64, VarWire)> = vec![];
    let mut words: Vec<(i64, WordWire)> = vec![];
    let mut c = constant;
    for (k, a) in parts {
        c += k * a.linear.constant;
        for (m, v) in &a.linear.terms {
            let v = var(v);
            match terms.iter_mut().find(|(_, x)| same_var(x, &v)) {
                Some(t) => t.0 += k * m,
                None => terms.push((k * m, v)),
            }
        }
        for (m, w) in &a.words {
            let key = word_text(w);
            match words.iter_mut().find(|(_, x)| word_text(x) == key) {
                Some(t) => t.0 += k * m,
                None => words.push((
                    k * m,
                    WordWire {
                        buffer: w.buffer,
                        index: w.index.clone(),
                        kind: w.kind,
                    },
                )),
            }
        }
    }
    terms.retain(|(k, _)| *k != 0);
    words.retain(|(k, _)| *k != 0);
    AffineWire {
        linear: LinearWire {
            constant: c,
            terms,
            stride_terms: vec![],
        },
        words,
    }
}

fn var(v: &VarWire) -> VarWire {
    match v {
        VarWire::Dim(d) => VarWire::Dim(*d),
        VarWire::Param(p) => VarWire::Param(*p),
        VarWire::ItemDiv(d) => VarWire::ItemDiv(*d),
        VarWire::ItemMod(d) => VarWire::ItemMod(*d),
    }
}

fn same_var(a: &VarWire, b: &VarWire) -> bool {
    match (a, b) {
        (VarWire::Dim(x), VarWire::Dim(y))
        | (VarWire::ItemDiv(x), VarWire::ItemDiv(y))
        | (VarWire::ItemMod(x), VarWire::ItemMod(y)) => x == y,
        (VarWire::Param(x), VarWire::Param(y)) => x == y,
        _ => false,
    }
}

fn word_text(w: &WordWire) -> String {
    let probe = AffineWire {
        linear: LinearWire {
            constant: 0,
            terms: vec![],
            stride_terms: vec![],
        },
        words: vec![(
            1,
            WordWire {
                buffer: w.buffer,
                index: w.index.clone(),
                kind: w.kind,
            },
        )],
    };
    visit::affine_text(&probe)
}

/// `l` with coordinate 0 dropped and every later coordinate one lower; `None` when it reads
/// coordinate 0 or has stride terms.
fn lower_linear(l: &LinearWire) -> Option<LinearWire> {
    if !l.stride_terms.is_empty() {
        return None;
    }
    let mut terms = vec![];
    for (k, v) in &l.terms {
        terms.push((
            *k,
            match v {
                VarWire::Dim(0) => return None,
                VarWire::Dim(d) => VarWire::Dim(d - 1),
                other => var(other),
            },
        ));
    }
    Some(LinearWire {
        constant: l.constant,
        terms,
        stride_terms: vec![],
    })
}

fn lower_affine(a: &AffineWire) -> Option<AffineWire> {
    let mut words = vec![];
    for (k, w) in &a.words {
        words.push((
            *k,
            WordWire {
                buffer: w.buffer,
                index: lower_linear(&w.index)?,
                kind: w.kind,
            },
        ));
    }
    Some(AffineWire {
        linear: lower_linear(&a.linear)?,
        words,
    })
}

fn lower_cell(c: &CellWire) -> Option<CellWire> {
    Some(CellWire {
        buffer: c.buffer,
        offset: lower_affine(&c.offset)?,
        width: c.width,
    })
}

/// The tables of the upload block that one unit reads, in the order in which its contract names
/// them, and the store that the unit works on.
#[derive(Clone)]
pub(super) struct ReadTogether {
    pub(super) store: u64,
    pub(super) tables: Vec<BufferIxWire>,
}

/// A step's tables in the order that they have in the upload block. `units` are the units of one
/// rank in the plan's order.
///
/// 1. The pool rows that a cache write names in `facts`: a session finds the pool rows of a step's
///    new tokens at the first byte of the block, whichever kernel comes first in the plan.
/// 2. The other tables of store 0, the first store of pages. Tables of the block share one buffer,
///    so the contract of a kernel that reads several of them depends on the distances between them.
///    No table of a recurrent state stands in between.
/// 3. The tables of each other store, by its number: a further store of pages, or the rows of the
///    states that recurrent layers keep.
///
/// Within 2 and 3 a table has its place from the unit that reads the most tables together with it,
/// the first such unit in the plan if several read as many. The tables stand in the order of those
/// units, and those of one unit in the unit's own order. So a kernel that reads one table of a
/// cache write or of an attention earlier in the plan does not pull it away from the others. A
/// kernel does if it reads that table and, in all, at least as many tables as they do.
pub(super) fn order_step_tables(units: &[ReadTogether], facts: &[AssertWire]) -> Vec<BufferIxWire> {
    let pool_rows: Vec<BufferIxWire> = facts.iter().filter_map(rows_of_cache_write).collect();
    let place = |b: &BufferIxWire| {
        let readers = units.iter().enumerate().filter_map(|(unit, of)| {
            let at = of.tables.iter().position(|x| x == b)?;
            Some((Reverse(of.tables.len()), unit, at, of.store))
        });
        readers.min().map(|(_, unit, at, store)| (store, unit, at))
    };
    let mut tables: Vec<BufferIxWire> = units.iter().flat_map(|of| &of.tables).copied().collect();
    tables.sort_by_cached_key(|b| (!pool_rows.contains(b), place(b)));
    tables.dedup();
    tables
}

/// The table of pool rows that a cache write goes to, if `a` is the fact of one. That fact sets
/// those rows apart from the rows in use, and its first family has one guard, the row itself, since
/// a token without a row names a negative one. Any other fact that sets two lists apart, such as
/// the rows that a recurrent step reads and writes its states in, names no pool row.
fn rows_of_cache_write(a: &AssertWire) -> Option<BufferIxWire> {
    match a {
        AssertWire::Apart { left, .. } if left.guards == [left.value.clone()] => {
            left.value.words.first().map(|(_, w)| w.buffer)
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use coral_plan_schema::data::{NodeIdWire, PinWire, WordKindWire};
    use coral_plan_schema::ids::NodeIxWire;

    /// The two facts, where there is one at exit.
    fn both(
        view: &ViewWire,
        target: &TargetWire,
        pre: &[AssertWire],
        keeps: bool,
    ) -> Option<(AssertWire, AssertWire)> {
        let (entry, exit) = pool_facts(view, target, pre, keeps)?;
        Some((entry, exit?))
    }

    fn lin(c: i64, t: &[(i64, u64)]) -> LinearWire {
        LinearWire {
            constant: c,
            terms: t.iter().map(|(k, d)| (*k, VarWire::Dim(*d))).collect(),
            stride_terms: vec![],
        }
    }

    fn word(b: u64, c: i64, t: &[(i64, u64)]) -> WordWire {
        WordWire {
            buffer: BufferIxWire(b),
            index: lin(c, t),
            kind: WordKindWire::I32,
        }
    }

    /// The read of the keys of an attention on the MI210: starts in buffer 1, lengths in buffer 2,
    /// the page table in buffer 3.
    fn port() -> (ViewWire, TargetWire) {
        let pin0 = AffineWire {
            linear: lin(0, &[(1, 0)]),
            words: vec![(-1, word(1, 0, &[(1, 3)]))],
        };
        let pin1 = AffineWire {
            linear: lin(-1, &[(-1, 0)]),
            words: vec![(1, word(1, 1, &[(1, 3)]))],
        };
        let window = AffineWire {
            linear: lin(0, &[(1, 0), (-1, 1)]),
            words: vec![(1, word(2, 0, &[(1, 3)])), (-1, word(1, 1, &[(1, 3)]))],
        };
        let page0 = AffineWire {
            linear: lin(0, &[(1, 1), (-16, 4), (-1, 5)]),
            words: vec![],
        };
        let page1 = AffineWire {
            linear: lin(0, &[(-1, 1), (16, 4), (1, 5)]),
            words: vec![],
        };
        let cell = CellWire {
            buffer: BufferIxWire(9),
            offset: AffineWire {
                linear: lin(0, &[(1024, 5), (2, 2)]),
                words: vec![(4096, word(3, 0, &[(8192, 3), (1, 4)]))],
            },
            width: 2,
        };
        let view = ViewWire {
            rank: 6,
            bounds: vec![
                lin(8, &[]),
                lin(131_072, &[]),
                lin(512, &[]),
                lin(4, &[]),
                lin(8192, &[]),
                lin(16, &[]),
            ],
            guards: vec![pin0.clone(), pin1.clone(), window, page0, page1],
            cells: vec![cell],
            write_units: vec![],
            codec: 0,
            lane: lin(0, &[]),
        };
        let target = TargetWire {
            node: NodeIdWire {
                base: NodeIxWire(40),
                sub: 0,
            },
            group: AffineWire {
                linear: lin(0, &[(1, 3)]),
                words: vec![],
            },
            index: AffineWire {
                linear: lin(0, &[(1, 1)]),
                words: vec![],
            },
            element: AffineWire {
                linear: lin(0, &[(1, 2)]),
                words: vec![],
            },
            pin: Some(PinWire {
                guards: vec![pin0, pin1],
                count: lin(4, &[]),
            }),
        };
        (view, target)
    }

    #[test]
    fn the_ends_name_the_same_cells_without_the_row() {
        let (view, target) = port();
        let Some((entry, exit)) = both(&view, &target, &[], true) else {
            panic!("the paged read has facts")
        };
        for (fact, constant, words) in [(&entry, -1, 3), (&exit, -1, 1)] {
            let AssertWire::Stores { view: v, target: t } = fact else {
                panic!("a Stores fact")
            };
            assert_eq!((v.rank, v.bounds.len(), v.guards.len()), (5, 5, 3));
            // The position guard: no row term, -j, and len[s] less this execution's rows at entry
            // (three words), len[s] alone at exit.
            let g = &v.guards[0];
            assert_eq!(g.linear.constant, constant);
            assert_eq!(g.linear.terms.len(), 1);
            assert!(matches!(g.linear.terms[0], (-1, VarWire::Dim(0))));
            assert_eq!(g.words.len(), words);
            // The cell's page word reads (request, page), which are coordinates (2, 3) without the
            // row.
            assert!(matches!(
                v.cells[0].offset.words[0].1.index.terms[..],
                [(8192, VarWire::Dim(2)), (1, VarWire::Dim(3))]
            ));
            assert!(t.pin.is_none() && matches!(t.group.linear.terms[..], [(1, VarWire::Dim(2))]));
        }
        // A read with no row pin has no such facts.
        let (mut flat, target) = port();
        flat.guards.clear();
        assert!(both(&flat, &target, &[], true).is_none());
    }

    /// **Blocks of 4 positions.** The read has a member for each closed block, by one word for each
    /// row. At entry stand the blocks that end before the execution's rows, and at exit those that
    /// end within the request. Without the fact that ties the word to the row's position there are
    /// no facts, nor with one for blocks of another size.
    #[test]
    fn closed_blocks_are_kept_by_the_places_that_end_them() {
        let (mut view, mut target) = port();
        let closed = || word(4, 0, &[(1, 0)]);
        view.guards[2] = AffineWire {
            linear: lin(-1, &[(-1, 1)]),
            words: vec![(1, closed())],
        };
        target.index.linear = lin(3, &[(4, 1)]);
        let tied = |k: i64| AssertWire::AllHold {
            rank: 2,
            bounds: vec![lin(8, &[]), lin(4, &[])],
            guards: vec![],
            conclusion: AffineWire {
                linear: lin(1, &[(1, 0)]),
                words: vec![
                    (1, word(2, 0, &[(1, 1)])),
                    (-1, word(1, 1, &[(1, 1)])),
                    (-k, closed()),
                ],
            },
        };
        let Some((entry, exit)) = both(&view, &target, &[tied(4)], true) else {
            panic!("the read has facts")
        };
        for (new, len, before, after) in [
            (2, 10, vec![0, 1], vec![0, 1]),
            (2, 12, vec![0, 1], vec![0, 1, 2]),
            (5, 5, vec![], vec![0]),
            (1, 8, vec![0], vec![0, 1]),
        ] {
            assert_eq!(
                (places(&entry, new, len), places(&exit, new, len)),
                (before, after),
                "{new} rows of {len}"
            );
        }
        assert!(
            both(&view, &target, &[], true).is_none()
                && both(&view, &target, &[tied(8)], true).is_none()
        );
    }

    /// [`port`]'s read with the positions before a window of `window` left out. The row's own
    /// position counts in the window.
    fn windowed(window: i64) -> (ViewWire, TargetWire) {
        let (mut view, target) = port();
        view.guards.push(AffineWire {
            linear: lin(window - 1, &[(-1, 0), (1, 1)]),
            words: vec![(-1, word(2, 0, &[(1, 3)])), (1, word(1, 1, &[(1, 3)]))],
        });
        (view, target)
    }

    /// The positions that a fact states of request 0, of which this execution has rows 0 to
    /// `new - 1` and whose length with them is `len`.
    fn places(fact: &AssertWire, new: i64, len: i64) -> Vec<i64> {
        let AssertWire::Stores { view, .. } = fact else {
            panic!("a Stores fact")
        };
        // The guards on the position alone: those without the page's coordinates.
        let of_place = |g: &&AffineWire| {
            !g.linear
                .terms
                .iter()
                .any(|(_, v)| matches!(v, VarWire::Dim(3 | 4)))
        };
        let holds = |g: &AffineWire, j: i64| {
            let terms = g.linear.terms.iter().map(|(k, v)| {
                if matches!(v, VarWire::Dim(0)) {
                    k * j
                } else {
                    panic!("{v:?}")
                }
            });
            // Buffer 1 has the starts, 0 and then `new`; buffer 2 the lengths.
            let words = g.words.iter().map(|(k, w)| {
                k * match (w.buffer.0, w.index.constant) {
                    (1, at) => at * new,
                    (2, 0) => len,
                    other => panic!("{other:?}"),
                }
            });
            g.linear.constant + terms.sum::<i64>() + words.sum::<i64>() >= 0
        };
        (0..64)
            .filter(|j| view.guards.iter().filter(of_place).all(|g| holds(g, *j)))
            .collect()
    }

    /// **A window of 3.** A request of 10 positions, 2 of them this execution's rows (8 and 9). At
    /// entry stand the older positions that the first row reads, 6 and 7. At exit stand the
    /// positions that a row at position 10 reads beside its own, 8 and 9.
    #[test]
    fn a_window_states_the_places_that_the_next_row_reads() {
        let (view, target) = windowed(3);
        let (entry, exit) = both(&view, &target, &[], true).expect("the read has facts");
        assert_eq!(
            (places(&entry, 2, 10), places(&exit, 2, 10)),
            (vec![6, 7], vec![8, 9])
        );
        // One row, as in decoding.
        assert_eq!(
            (places(&entry, 1, 10), places(&exit, 1, 10)),
            (vec![7, 8], vec![8, 9])
        );
        // At the start of a request nothing is before position 0.
        assert_eq!(
            (places(&entry, 2, 2), places(&exit, 2, 2)),
            (vec![], vec![0, 1])
        );
        // Without a window every position stands.
        let (view, target) = port();
        let (entry, exit) = both(&view, &target, &[], true).expect("the read has facts");
        assert_eq!(
            (places(&entry, 2, 10), places(&exit, 2, 10)),
            ((0..8).collect(), (0..10).collect())
        );
    }

    /// **A read of the positions before the execution's rows.** A request of 10 positions, one of
    /// them this execution's. A plan that keeps no value for its row leaves the older positions,
    /// which a table of its own counts; one that keeps it states every position. With two rows of
    /// the request the older rows are the same.
    #[test]
    fn a_plan_that_reads_the_older_positions_alone_states_nothing_at_exit() {
        let (mut view, target) = port();
        view.guards[2] = AffineWire {
            linear: lin(-1, &[(-1, 1)]),
            words: vec![
                (1, word(2, 0, &[(1, 3)])),
                (-1, word(1, 1, &[(1, 3)])),
                (1, word(1, 0, &[(1, 3)])),
            ],
        };
        for (new, len) in [(1, 10), (2, 10), (1, 1)] {
            let older: Vec<i64> = (0..len - new).collect();
            let (entry, exit) = pool_facts(&view, &target, &[], false).expect("the read has facts");
            assert!(exit.is_none() && places(&entry, new, len) == older);
            let (same, whole) = both(&view, &target, &[], true).expect("the read has facts");
            assert!(entry == same && places(&whole, new, len) == (0..len).collect::<Vec<_>>());
        }
        // Table 9 begins at byte 32 of its buffer.
        let (entry, _) = pool_facts(&view, &target, &[], false).expect("the read has facts");
        let (left, fact) =
            left_as_found(&entry, (BufferIxWire(9), 32)).expect("it counts by words");
        let AssertWire::Stores { view: left, .. } = left else {
            panic!("a Stores fact")
        };
        let count = AffineWire {
            linear: lin(-1, &[(-1, 0)]),
            words: vec![(1, word(9, 8, &[(1, 2)]))],
        };
        assert_eq!(left.guards[0], count, "table[s] - 1 - j");
        let mut words: Vec<_> = view.guards[2].words.clone();
        words
            .iter_mut()
            .for_each(|(_, w)| w.index = moved(&w.index, 3, 0));
        words.push((-1, word(9, 8, &[(1, 0)])));
        let AssertWire::AllHold { conclusion, .. } = fact else {
            panic!("a fact of each request")
        };
        assert_eq!(conclusion.words, words, "the same sum less the table");
    }

    /// The facts of one plan in the frame of another: each buffer has the number and the place that
    /// its home has there, and a buffer without a home there is refused.
    #[test]
    fn facts_are_passed_on_by_what_the_buffers_hold() {
        let (view, target) = port();
        let facts = both(&view, &target, &[], true).expect("the read has facts");
        let home = |b: BufferIxWire| Some(Home::Shared(format!("of {}", b.0)));
        let of = PassedOn::of((0, 40, 0), facts, &home);
        assert_eq!(
            of.homes.len(),
            4,
            "the starts, the lengths, the table and the pages"
        );
        let to = |b: BufferIxWire| Some((BufferIxWire(b.0 + 20), if b.0 == 2 { 256 } else { 0 }));
        let there = placed_at(&of.entry, &to).expect("each has a place");
        let words = |a: &AssertWire| {
            let AssertWire::Stores { view, .. } = a else {
                panic!("a Stores fact")
            };
            view.guards[0]
                .words
                .iter()
                .map(|(_, w)| (w.buffer.0, w.index.constant))
                .collect::<Vec<_>>()
        };
        let moved: Vec<_> = words(&of.entry)
            .into_iter()
            .map(|(b, at)| (b + 20, at + if b == 2 { 64 } else { 0 }))
            .collect();
        assert_eq!(words(&there), moved);
        assert!(placed_at(&of.entry, &|b| (b.0 != 3).then_some((b, 0))).is_none());
        assert!(
            placed_at(&of.entry, &|b| Some((b, 2))).is_none(),
            "half a word"
        );
    }

    /// Planted: the lower end left out of the exit's fact, or one position off, states other
    /// positions. A read with a fourth guard of another form, or with a second lower end, has no
    /// facts.
    #[test]
    fn a_wrong_lower_end_is_seen_and_another_fourth_guard_has_no_facts() {
        let (view, target) = windowed(3);
        let (_, exit) = both(&view, &target, &[], true).expect("the read has facts");
        let changed = |change: &dyn Fn(&mut Vec<AffineWire>)| {
            let AssertWire::Stores { mut view, target } = exit.clone() else {
                panic!("a Stores fact")
            };
            change(&mut view.guards);
            places(&AssertWire::Stores { view, target }, 2, 10)
        };
        assert_eq!(changed(&|_| {}), [8, 9]);
        assert_eq!(changed(&|g| drop(g.remove(1))), (0..10).collect::<Vec<_>>());
        assert_eq!(changed(&|g| g[1].linear.constant += 1), [7, 8, 9]);
        assert_eq!(changed(&|g| g[1].linear.constant -= 1), [9]);
        for other in [
            lin(0, &[(1, 0), (1, 1)]),
            lin(0, &[(-1, 0), (2, 1)]),
            lin(0, &[(-2, 0), (1, 1)]),
            lin(5, &[(-1, 0)]),
        ] {
            let (mut view, target) = port();
            view.guards.push(AffineWire {
                linear: other.clone(),
                words: vec![],
            });
            assert!(both(&view, &target, &[], true).is_none(), "{other:?}");
        }
        let (mut twice, target) = windowed(3);
        twice.guards.push(twice.guards[5].clone());
        assert!(both(&twice, &target, &[], true).is_none());
    }

    /// [`port`]'s read with old pages given back: a window of 40 in pages of 16, `low` in buffer 4
    /// and `first` in buffer 5. Also the fact on the longest request.
    fn slid() -> (ViewWire, TargetWire, Vec<AssertWire>) {
        let (mut view, mut target) = port();
        let (low, first) = (|| word(4, 0, &[(1, 0)]), || word(5, 0, &[(1, 3)]));
        view.bounds[1] = lin(40, &[]);
        view.guards[2].words.push((-1, low()));
        view.guards[3].words = vec![(1, low()), (-16, first())];
        view.guards[4].words = vec![(-1, low()), (16, first())];
        target.index.words = vec![(1, low())];
        let conclusion = AffineWire {
            linear: lin(4096, &[]),
            words: vec![(-1, word(2, 0, &[(1, 0)]))],
        };
        let longest = AssertWire::AllHold {
            rank: 1,
            bounds: vec![lin(4, &[])],
            guards: vec![],
            conclusion,
        };
        (view, target, vec![longest])
    }

    /// The positions that a fact of [`slid`] states of request 0, each with its table entry. This
    /// execution has the request's rows 0 to `new - 1`, its length with them is `len`, and it lists
    /// its pages from `first` on.
    fn listed(fact: &AssertWire, new: i64, len: i64, first: i64) -> Vec<(i64, i64)> {
        let AssertWire::Stores { view, target } = fact else {
            panic!("a Stores fact")
        };
        assert!(
            target.index.words.is_empty()
                && matches!(target.index.linear.terms[..], [(1, VarWire::Dim(0))])
        );
        assert_eq!(view.bounds[0], lin(4096, &[]));
        let holds = |g: &AffineWire, pt: &[i64; 5]| {
            let terms = g.linear.terms.iter().map(|(k, v)| match v {
                VarWire::Dim(d) => k * pt[*d as usize],
                _ => panic!("{v:?}"),
            });
            let words = g.words.iter().map(|(k, w)| {
                k * match (w.buffer.0, w.index.constant) {
                    (1, at) => at * new,
                    (2, 0) => len,
                    (5, 0) => first,
                    other => panic!("{other:?}"),
                }
            });
            g.linear.constant + terms.sum::<i64>() + words.sum::<i64>() >= 0
        };
        let all = (0..200i64)
            .flat_map(|x| (0..8i64).flat_map(move |p| (0..16i64).map(move |r| [x, 0, 0, p, r])));
        all.filter(|pt| view.guards.iter().all(|g| holds(g, pt)))
            .map(|pt| (pt[0], pt[3]))
            .collect()
    }

    /// **A request of 100 positions that gave its first 3 pages back**, 2 of the positions this
    /// execution's. Its facts state the positions from 48 on, page 3 at table entry 0, each
    /// position once: those before the execution's rows at entry, all at exit.
    #[test]
    fn a_read_whose_old_pages_have_left_states_the_listed_places() {
        let (view, target, pre) = slid();
        let (entry, exit) = both(&view, &target, &pre, true).expect("the read has facts");
        let places = |to: i64, first: i64| {
            (16 * first..to)
                .map(|x| (x, x / 16 - first))
                .collect::<Vec<_>>()
        };
        assert_eq!(
            (listed(&entry, 2, 100, 3), listed(&exit, 2, 100, 3)),
            (places(98, 3), places(100, 3))
        );
        // With no page given back.
        assert_eq!(
            (listed(&entry, 2, 20, 0), listed(&exit, 2, 20, 0)),
            (places(18, 0), places(20, 0))
        );
    }

    /// [`slid`]'s read up to the end of each row's group, `high` in buffer 6, as a contract states
    /// it. The contract's facts are that `last(t, s) < high[t]`, that no row reads more than 40
    /// positions and that the group ends within the request's length.
    fn grouped() -> (ViewWire, TargetWire, Vec<AssertWire>) {
        let (mut view, target, mut pre) = slid();
        let (low, high) = (|| word(4, 0, &[(1, 0)]), || word(6, 0, &[(1, 0)]));
        let (len, next) = (|| word(2, 0, &[(1, 1)]), word(1, 1, &[(1, 1)]));
        view.guards[2] = AffineWire {
            linear: lin(-1, &[(-1, 1)]),
            words: vec![(1, high()), (-1, low())],
        };
        let fact =
            |rank: u64, linear: LinearWire, words: Vec<(i64, WordWire)>| AssertWire::AllHold {
                rank,
                bounds: (0..rank).map(|_| lin(4, &[])).collect(),
                guards: vec![],
                conclusion: AffineWire { linear, words },
            };
        pre.extend([
            fact(1, lin(40, &[]), vec![(-1, high()), (1, low())]),
            fact(
                2,
                lin(-1, &[(-1, 0)]),
                vec![(1, high()), (-1, len()), (1, next)],
            ),
            fact(2, lin(0, &[]), vec![(1, len()), (-1, high())]),
        ]);
        (view, target, pre)
    }

    /// **What an execution finds and leaves in the pages does not depend on how far a row reads**:
    /// a read of whole groups has the facts of the read through a window. Planted: without the fact
    /// that ties the group's end to the row, or with one on another table, it has none.
    #[test]
    fn a_read_of_whole_groups_has_the_facts_of_the_read_behind_a_window() {
        let ((slid, name, longest), (view, target, pre)) = (slid(), grouped());
        let facts = both(&view, &target, &pre, true);
        assert!(facts.is_some() && facts == both(&slid, &name, &longest, true));
        let without: Vec<_> = pre
            .iter()
            .enumerate()
            .filter(|(i, _)| *i != 2)
            .map(|(_, a)| a.clone())
            .collect();
        assert!(both(&view, &target, &without, true).is_none());
        let mut other = pre;
        if let AssertWire::AllHold { conclusion, .. } = &mut other[2] {
            conclusion.words[0].1.buffer = BufferIxWire(7);
        }
        assert!(both(&view, &target, &other, true).is_none());
    }

    /// Planted: without the fact on the longest request, or with one on another table, there is no
    /// box. A guard that counts `low` with another factor than the member's, a name that does, and
    /// a cell or an element that uses either of them each make another form of read.
    #[test]
    fn a_read_of_another_shifted_form_has_no_facts() {
        type Edit = fn(&mut ViewWire, &mut TargetWire, &mut Vec<AssertWire>);
        let edits: [Edit; 8] = [
            |_, _, pre| pre.clear(),
            |_, _, pre| {
                if let AssertWire::AllHold { conclusion, .. } = &mut pre[0] {
                    conclusion.words[0].1.buffer = BufferIxWire(6);
                }
            },
            |v, _, _| v.guards[2].words.truncate(2),
            |v, _, _| v.guards[3].words[0].0 = 2,
            |_, t, _| t.index.words[0].0 = 2,
            |_, t, _| t.index.words[0].1 = word(5, 0, &[(1, 3)]),
            |v, _, _| v.cells[0].offset.linear.terms.push((2, VarWire::Dim(1))),
            |_, t, _| t.element.words.push((1, word(4, 0, &[(1, 0)]))),
        ];
        for (i, edit) in edits.into_iter().enumerate() {
            let (mut view, mut target, mut pre) = slid();
            edit(&mut view, &mut target, &mut pre);
            assert!(both(&view, &target, &pre, true).is_none(), "edit {i}");
        }
    }
}
