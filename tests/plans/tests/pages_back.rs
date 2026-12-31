//! **Of which sessions that brought pages back from the host's memory can there be a run at all?**
//! A pretend session over the copies of Llama's served plans on one MI210, as a start has them (42
//! plans, 4 of them copy): two requests write pages, pages go out, their places on the GPU are
//! given on, and pages come back. A plan's copies are read off its contracts, at the record's own
//! numbers.
//!
//! The session's log says which bytes were sent back. A run has to have left just these in the
//! slot, so the units that wrote the page have to have written them. No precision of a kernel is
//! claimed, so a unit may have written any numbers: a run is there if each written row of a piece
//! is asked for one value, and that is a number ([`Session::run`]). The values that this gives are
//! then written, copied and sent once more, and each page that came back has to be the one that was
//! sent.
//!
//! **What this cannot see:** another request's page that comes back once and never again. A run in
//! which the units wrote those numbers meets every premise
//! ([`another_requests_page_that_comes_back_once_has_a_run`]). That the slot is the one which the
//! request's own copy filled is a rule on the logs, which the session keeps; that the driver sent
//! what the slot held is a trusted premise (`kept_slots_truthful`). No GPU runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::data::{LinearWire, VarWire, ViewWire};
use coral_planner_lm::plan::frame::Home;
use coral_planner_lm::plan::{MoveParams, PlanRole, Plans, TransferDirection};
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the target and its plans alone")]
mod as_started;

/// A row of a piece of a page that somebody wrote: the record, the GPU's buffer and the row.
type Written = (usize, u64, usize);

/// The bytes of a row, by a name. `None`: they are no numbers.
type Bytes = Option<u64>;

/// What a record of the session did.
enum Did {
    /// The units of a step wrote these rows of page `at` of the GPU, each its own piece.
    Wrote { at: i64, rows: Range<usize> },
    /// Plan `plan` copied the GPU's pages `from` to the host's places `to`.
    Out {
        plan: usize,
        from: Vec<i64>,
        to: Vec<u64>,
    },
    /// The host's place `from` came back to page `to`, and `sent` says what each row of each piece
    /// of it was, by the GPU's buffer.
    Back {
        from: u64,
        to: i64,
        sent: BTreeMap<u64, Vec<Bytes>>,
    },
}

/// One copy of a record: a piece of a page of the GPU, by its buffer and its page there, and the
/// piece of a host's place, by the place and the region.
#[derive(Clone, Copy)]
struct Copied {
    device: (u64, i64),
    host: (u64, u64),
}

struct Session<'a> {
    plans: &'a Plans,
    /// How many rows a page has.
    rows: usize,
    did: Vec<Did>,
}

/// The value of `l` at the parameters `p` and the coordinate 0.
fn at_first(l: &LinearWire, p: &[i64]) -> i64 {
    let of = |v: &VarWire| match v {
        VarWire::Param(x) => p[x.0 as usize],
        VarWire::Dim(_) => 0,
        _ => panic!("a term of another kind"),
    };
    assert!(l.stride_terms.is_empty());
    l.constant + l.terms.iter().map(|(k, v)| k * of(v)).sum::<i64>()
}

/// The buffer of a block, its first byte and its length.
fn block(v: &ViewWire, p: &[i64]) -> (u64, i64, i64) {
    let [c] = &v.cells[..] else {
        panic!("a block of several cells")
    };
    assert!(c.width == 1 && c.offset.words.is_empty());
    (
        c.buffer.0,
        at_first(&c.offset.linear, p),
        at_first(&v.bounds[0], p),
    )
}

/// The plans that copy pages this way: each one's number, its parameters and how many pages it
/// takes.
fn that_copy(plans: &Plans, way: TransferDirection) -> Vec<(usize, MoveParams, u64)> {
    let of = |(q, o): (usize, &coral_planner_lm::plan::PlanOut)| match &o.role {
        PlanRole::MovesPages {
            direction,
            params,
            pages,
            ..
        } if *direction == way => Some((q, *params, *pages)),
        _ => None,
    };
    plans.plans.iter().enumerate().filter_map(of).collect()
}

impl Session<'_> {
    /// The copies of a record of plan `q` between the GPU's pages `near` and the host's places
    /// `far`, as its contracts say them.
    fn copies(&self, q: usize, near: &[i64], far: &[u64]) -> Vec<Copied> {
        let (plan, out) = (&self.plans.deployment.plans[q], &self.plans.plans[q]);
        let PlanRole::MovesPages {
            params, direction, ..
        } = &out.role
        else {
            panic!("plan {q} copies no page")
        };
        let mut p: Vec<i64> = plan.frame.params.iter().map(|r| r.0).collect();
        for (i, page) in near.iter().enumerate() {
            p[params.device_unit.0 as usize + i] = *page;
        }
        let kept = |b: u64| {
            let of = |(_, home, x): &(u64, Home, _)| match home {
                Home::HostCache { page, region }
                    if *x == coral_plan_schema::ids::BufferIxWire(b) =>
                {
                    Some((far[*page as usize], *region))
                }
                _ => None,
            };
            out.homes.iter().find_map(of).expect("a host's place")
        };
        plan.units
            .iter()
            .map(|u| {
                let e = &self.plans.deployment.contracts[u.contract.0 as usize].events[0];
                let (from, to) = (block(&e.reads[0], &p), block(&e.writes[0], &p));
                assert_eq!(from.2, to.2, "as many bytes");
                let (g, h) = match direction {
                    TransferDirection::Offload => (from, to),
                    TransferDirection::Restore => (to, from),
                };
                assert!(g.1 % g.2 == 0 && h.1 == 0, "whole pieces");
                Copied {
                    device: (g.0, g.1 / g.2),
                    host: kept(h.0),
                }
            })
            .collect()
    }

    /// The buffers of the GPU that a page has a piece in.
    fn pieces(&self) -> Vec<u64> {
        let (q, ..) = that_copy(self.plans, TransferDirection::Restore)[0];
        self.copies(q, &[0], &[0])
            .iter()
            .map(|c| c.device.0)
            .collect()
    }

    /// The host's place `from` comes back to page `to`, each row as `sent` says.
    fn back(&self, from: u64, to: i64, sent: impl Fn(u64, usize) -> Bytes) -> Did {
        let of = |b: u64| (b, (0..self.rows).map(|r| sent(b, r)).collect());
        Did::Back {
            from,
            to,
            sent: self.pieces().into_iter().map(of).collect(),
        }
    }

    /// Goes through the records in order. `gives` says what a written row holds, and `came` hears
    /// of each row that came back: what stands in its slot, and what was sent. A row that nobody
    /// wrote yet has no bytes; the copy that takes it out writes some, so it is that copy's.
    fn walk<T: Copy>(&self, gives: impl Fn(Written) -> T, mut came: impl FnMut(T, Bytes)) {
        let back = that_copy(self.plans, TransferDirection::Restore)[0].0;
        let mut gpu: BTreeMap<(u64, i64), Vec<Option<T>>> = BTreeMap::new();
        let mut host: BTreeMap<(u64, u64), Vec<T>> = BTreeMap::new();
        for (k, did) in self.did.iter().enumerate() {
            match did {
                Did::Wrote { at, rows } => {
                    for b in self.pieces() {
                        let page = gpu.entry((b, *at)).or_insert(vec![None; self.rows]);
                        for r in rows.clone() {
                            page[r] = Some(gives((k, b, r)));
                        }
                    }
                }
                Did::Out { plan, from, to } => {
                    for c in self.copies(*plan, from, to) {
                        let page = gpu.entry(c.device).or_insert(vec![None; self.rows]);
                        let there = page
                            .iter()
                            .enumerate()
                            .map(|(r, x)| x.unwrap_or_else(|| gives((k, c.device.0, r))));
                        host.insert(c.host, there.collect());
                    }
                }
                Did::Back { from, to, sent } => {
                    for c in self.copies(back, &[*to], &[*from]) {
                        let slot = &host[&c.host];
                        for (held, was) in slot.iter().zip(&sent[&c.device.0]) {
                            came(*held, *was);
                        }
                        gpu.insert(c.device, slot.iter().map(|x| Some(*x)).collect());
                    }
                }
            }
        }
    }

    /// **What each written row has to be**, for the pages to come back as they were sent: how many
    /// of them are asked for. The error is the first row that no run can have: a unit that computes
    /// writes numbers alone, and nobody writes two values.
    fn run(&self) -> Result<usize, &'static str> {
        let mut asked: BTreeMap<Written, BTreeSet<Bytes>> = BTreeMap::new();
        self.walk(
            |w| w,
            |w, sent| {
                asked.entry(w).or_default().insert(sent);
            },
        );
        let mut given = BTreeMap::new();
        for (w, all) in &asked {
            let one = all.first().copied().flatten();
            if all.contains(&None) && matches!(self.did[w.0], Did::Wrote { .. }) {
                return Err("no numbers");
            }
            if all.len() != 1 {
                return Err("two values for one row");
            }
            given.insert(*w, one);
        }
        // The run itself: a row that nobody asked for is 0.
        let mut right = true;
        self.walk(
            |w| given.get(&w).copied().unwrap_or(Some(0)),
            |held, sent| right &= held == sent,
        );
        assert!(right, "the run does not leave what was sent");
        Ok(given.len())
    }
}

/// The value that the unit wrote as row `r` of piece `b` of page 0 of request `who`, on the GPU of
/// the session.
fn value(who: u64, b: u64, r: usize) -> Bytes {
    Some(1 + who * 1_000_000 + b * 1_000 + r as u64)
}

/// The plans, the plan that takes `n` pages out, and a session of nothing yet.
fn with_session<T>(n: u64, body: impl FnOnce(Session<'_>, usize, usize) -> T) -> T {
    let (t, text) = as_started::TARGETS[0];
    let text = as_started::quick(text).expect("its text");
    let made = as_started::started(t, &text).expect("the plans");
    let outs = that_copy(&made.plans, TransferDirection::Offload);
    let taking = |k: u64| outs.iter().find(|o| o.2 == k).expect("a plan out").0;
    assert_eq!(made.plans.plans.len(), 42);
    let first = &made.plans.deployment.plans[taking(1)].units[0];
    let items = &made.plans.deployment.contracts[first.contract.0 as usize].items;
    assert!(items.linear.terms.is_empty() && items.words.is_empty());
    let s = Session {
        plans: &made.plans,
        rows: usize::try_from(items.linear.constant).expect("the rows of a page"),
        did: vec![],
    };
    let pieces: BTreeSet<_> = s.pieces().into_iter().collect();
    assert_eq!(pieces.len(), 32, "a piece for each layer");
    assert!(s.rows > 1);
    body(s, taking(n), taking(1))
}

/// Request 1's pages go out by the plan for `n` pages, request 2 gets their places on the GPU, and
/// page 0 comes back to another place; it goes out once more from there, to a new place of the
/// host, and comes back again. `sent` says what each of the two times brought, for row `r` of piece
/// `b`. The answer is as many rows as a page has, by pages.
fn there_and_back(
    n: u64,
    sent: impl Fn(usize, u64, usize) -> Bytes,
) -> Result<usize, &'static str> {
    with_session(n, |mut s, many, one| {
        let near: Vec<i64> = (0..n as i64).collect();
        let whole = 0..s.rows;
        let wrote = |at: &i64| Did::Wrote {
            at: *at,
            rows: whole.clone(),
        };
        s.did.extend(near.iter().map(wrote));
        s.did.push(Did::Out {
            plan: many,
            from: near.clone(),
            to: (0..n).collect(),
        });
        s.did.extend(near.iter().map(wrote));
        s.did.push(s.back(0, 40, |b, r| sent(0, b, r)));
        s.did.push(Did::Out {
            plan: one,
            from: vec![40],
            to: vec![50],
        });
        s.did.push(wrote(&40));
        s.did.push(s.back(50, 41, |b, r| sent(1, b, r)));
        s.run().map(|k| k / s.rows)
    })
}

/// Request 2 writes the whole page 0 of the GPU, if `older`; it goes out, and comes back as `first`
/// says. Then request 1 gets the place, writes the first half of its rows, and the page goes out
/// half full and comes back as `second` says.
fn half_full(
    older: bool,
    first: impl Fn(u64, usize) -> Bytes,
    second: impl Fn(u64, usize) -> Bytes,
) -> Result<usize, &'static str> {
    with_session(1, |mut s, _, one| {
        let out = |to| Did::Out {
            plan: one,
            from: vec![0],
            to: vec![to],
        };
        if older {
            s.did.push(Did::Wrote {
                at: 0,
                rows: 0..s.rows,
            });
            s.did.push(out(0));
            s.did.push(s.back(0, 40, first));
        }
        s.did.push(Did::Wrote {
            at: 0,
            rows: 0..s.rows / 2,
        });
        s.did.push(out(1));
        s.did.push(s.back(1, 41, second));
        s.run()
    })
}

/// **A page that goes out and comes back twice as it was has a run**: with each plan that takes
/// pages out, and though its places were given to another request between.
#[test]
fn a_page_that_comes_back_as_it_was_has_a_run() {
    for n in [1, 8, 32] {
        assert_eq!(
            there_and_back(n, |_, b, r| value(1, b, r)),
            Ok(32),
            "{n} pages"
        );
    }
}

/// **Planted: the second time another request's page comes back.** One written row would have to be
/// two values.
#[test]
fn another_requests_page_the_second_time_has_no_run() {
    let sent = |time: usize, b, r| value(if time == 0 { 1 } else { 2 }, b, r);
    assert_eq!(there_and_back(8, sent), Err("two values for one row"));
}

/// **Planted: one row of one piece of 32 is another request's**, the second time. That is enough.
#[test]
fn one_row_of_another_request_has_no_run() {
    let last = |b: u64, r: usize| b.is_multiple_of(32) && r == 1;
    let sent = |time: usize, b, r| value(if time == 1 && last(b, r) { 2 } else { 1 }, b, r);
    assert_eq!(there_and_back(8, sent), Err("two values for one row"));
}

/// **Planted: a row comes back that is no number.** No kernel of the run may have written it.
#[test]
fn a_page_that_is_no_number_has_no_run() {
    let sent = |_, b: u64, r| {
        if b.is_multiple_of(32) {
            None
        } else {
            value(1, b, r)
        }
    };
    assert_eq!(there_and_back(8, sent), Err("no numbers"));
}

/// **Not refused, and it cannot be**: another request's page comes back each time, so nothing in
/// the session says that it is not this one's. The units may have written these numbers.
#[test]
fn another_requests_page_that_comes_back_once_has_a_run() {
    assert_eq!(there_and_back(8, |_, b, r| value(2, b, r)), Ok(32));
}

/// **A page that goes out half full, over memory that nobody wrote yet, has a run whatever its
/// other rows bring back**, numbers or not: the copy that took it out may have written them.
#[test]
fn a_half_full_page_on_fresh_memory_has_a_run() {
    let rows = with_session(1, |s, _, _| s.rows);
    let half = |r: usize| r < rows / 2;
    let sent = |b, r| if half(r) { value(1, b, r) } else { None };
    assert!(half_full(false, |_, _| None, sent).is_ok());
}

/// **A half full page over an older request's page brings that one's rows back**, and has a run:
/// these rows are asked of the units that wrote the older page.
#[test]
fn a_half_full_page_over_an_older_one_has_a_run() {
    let rows = with_session(1, |s, _, _| s.rows);
    let sent = |b, r| value(if r < rows / 2 { 1 } else { 2 }, b, r);
    // Each row of the older page, and half as many of the new one.
    let asked = 32 * (rows + rows / 2);
    assert_eq!(half_full(true, |b, r| value(2, b, r), sent), Ok(asked));
}

/// **Planted: past its own rows a half full page brings back something else than the older page had
/// brought.** The rows are of no value of its request, and still the session has no run. So a
/// condition on the values of the page's own request is too little.
#[test]
fn a_half_full_page_with_other_rows_behind_it_has_no_run() {
    let sent = |b, r| value(1, b, r);
    let older = |b, r| value(2, b, r);
    assert_eq!(half_full(true, older, sent), Err("two values for one row"));
}
