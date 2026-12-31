//! Point-by-point sourcing of the kept values (`rule`) on the paged plans run on the simulated
//! device. The records' names are the session's (`frame_names`): `(-2, t)` token row t, `(s, j)`
//! position j of batched request s's request, `(-1, 0)` the load step.
use crate::token_engine::{Engine, Part};
use crate::rule::{self, Names, Seen, Step};
use crate::support::Ran;
use coral_planner_lm::plan::frame::{Home, Side};
use coral_planner_lm::plan::visit::affine_text;
use coral_planner_lm::plan::PlanRole;
use coral_plan_analysis::args::DeviceAddr;
use coral_plan_ir::data::{AffineData, AssertData, LinearData};
use coral_test_plans::tiny::paged::build_paged;
use coral_test_plans::tiny::PROMPTS;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::plain::Plain;
use std::sync::LazyLock;

/// The plan's facts on one side whose cells lie in the kept-value pool, by number.
fn pool_facts(plans: &ReadPlans, plan: usize, exit: bool) -> Vec<usize> {
    let pool: Vec<u64> = plans.plans[plan]
        .homes
        .iter()
        .filter(|(_, h, _)| matches!(h, Home::Pool(_)))
        .map(|(_, _, b)| b.0)
        .collect();
    let p = &plans.deployment.plans[plan];
    let facts = if exit { &p.exit } else { &p.entry };
    (0..facts.len())
        .filter(|i| matches!(&facts[*i], AssertData::Stores { view, .. } if view.cells.iter().any(|c| pool.contains(&c.buffer.0))))
        .collect()
}

/// A request as the session keeps it: its pages and the step at each of its positions.
#[derive(Clone)]
struct Req {
    pages: Vec<i32>,
    chain: Vec<Step>,
}

/// The engine and the session's names for each run it made.
struct Session<'a> {
    e: Engine<'a>,
    names: Vec<Names>,
    next: Step,
}

impl<'a> Session<'a> {
    fn new(plans: &'a ReadPlans, apart: bool) -> Session<'a> {
        // The load is the first run kept; it names the load step only.
        Session {
            e: Engine::kept(plans, apart),
            names: vec![Names::from([((-1, 0), 0)])],
            next: 1,
        }
    }

    /// One serving record (the class of 32 rows): each batch entry is a request and the tokens it
    /// takes in; none is an idle place. The record's steps are numbered on from the last record's,
    /// row by row.
    fn record(&mut self, reqs: &mut [Req], rows: &[(usize, &[u32])]) -> Vec<u32> {
        let mut names = Names::from([((-1, 0), 0)]);
        let mut starts = vec![];
        let mut t = 0;
        for (s, (r, tokens)) in rows.iter().enumerate() {
            starts.push(reqs[*r].chain.len());
            for _ in tokens.iter() {
                reqs[*r].chain.push(self.next);
                names.insert((-2, t), self.next);
                (self.next, t) = (self.next + 1, t + 1);
            }
            for (j, step) in reqs[*r].chain.iter().enumerate() {
                names.insert((s as i64, j as i64), *step);
            }
        }
        let parts: Vec<Part<'_>> = rows
            .iter()
            .zip(&starts)
            .map(|((r, tokens), start)| Part {
                pages: &reqs[*r].pages,
                start: *start,
                tokens,
            })
            .collect();
        let out = self.e.record(0, &parts);
        // The table update is a record of its own, before this one; it names the load step only.
        self.names.push(Names::from([((-1, 0), 0)]));
        self.names.push(names);
        out
    }
}

/// The requests of the run, by number.
const A: usize = 0;
const B: usize = 1;
const C: usize = 2;
const D: usize = 3;
const E: usize = 4;
/// No request: an unused place, staged with length 0 and no rows.
const U: usize = 5;

/// Rank 0's buffer of `home` in plan `q`: buffer ids are the plan's own, so a test names a buffer
/// by what it holds.
fn buffer_of(plans: &ReadPlans, q: usize, home: Home) -> usize {
    plans.plans[q]
        .homes
        .iter()
        .find(|(r, h, _)| *r == 0 && *h == home)
        .map(|(_, _, b)| b.0 as usize)
        .expect("the buffer")
}

/// One run of records that has, on the paged plans, each way in which a kept value can come to a
/// record: the first record; a request that is paused for some records, one that keeps its place
/// with its real length while it is paused, and an unused place (length 0, no rows); requests that
/// last ran in different records; requests that change their batch entries, so their table entries
/// move; a prefix read from a finished request's pages; a page given back and handed on; a shorter
/// request in a longer one's row; a request dropped and computed again. Returns the engine's runs
/// (the load first), the names of each, the requests, and the serving runs' indices.
fn the_run(plans: &ReadPlans) -> (Vec<Ran>, Vec<Names>, Vec<Req>, Vec<usize>) {
    the_run_on(plans, true)
}

/// `the_run`, the devices' memory numbered apart or from one base.
fn the_run_on(plans: &ReadPlans, apart: bool) -> (Vec<Ran>, Vec<Names>, Vec<Req>, Vec<usize>) {
    let mut s = Session::new(plans, apart);
    let req = |pages: &[i32]| Req {
        pages: pages.to_vec(),
        chain: vec![],
    };
    let mut reqs = vec![
        req(&[3, 16]),
        req(&[7, 2, 11]),
        req(&[20, 21]),
        req(&[3, 30]),
        req(&[16, 31, 32]),
        req(&[]),
    ];
    let (a, b) = (PROMPTS[0].prompt, PROMPTS[1].prompt);
    let mut serving = vec![];
    let mut rec = |s: &mut Session<'_>, reqs: &mut Vec<Req>, rows: &[(usize, &[u32])]| {
        let out = s.record(reqs, rows);
        serving.push(s.names.len() - 1);
        out
    };
    let t1 = rec(&mut s, &mut reqs, &[(A, a)]);
    let t2 = rec(&mut s, &mut reqs, &[(A, &t1[..1]), (B, &b[..3])]);
    let t3 = rec(&mut s, &mut reqs, &[(B, &b[3..])]);
    let t4 = rec(
        &mut s,
        &mut reqs,
        &[(A, &t2[..1]), (C, &[5, 7, 19]), (B, &[]), (U, &[])],
    );
    let t5 = rec(
        &mut s,
        &mut reqs,
        &[(C, &t4[1..2]), (B, &t3[..1]), (A, &t4[..1])],
    );
    // A ends; D's first four places are A's page 3, and its chain there A's steps.
    reqs[D].chain = reqs[A].chain[..4].to_vec();
    let t6 = rec(&mut s, &mut reqs, &[(D, &[1, 5]), (B, &t5[1..2])]);
    // A's page 16 goes to E.
    let t7 = rec(
        &mut s,
        &mut reqs,
        &[(E, &[12, 26, 27, 8, 17, 8]), (D, &t6[..1]), (B, &t6[1..2])],
    );
    // B leaves; C, shorter, takes its row.
    let t8 = rec(
        &mut s,
        &mut reqs,
        &[(E, &t7[..1]), (D, &t7[1..2]), (C, &t5[..1])],
    );
    // C is dropped and computed again: new steps for all its places.
    reqs[C].chain.clear();
    let again = [5, 7, 19, t4[1], t5[0]];
    let t9 = rec(&mut s, &mut reqs, &[(C, &again), (E, &t8[..1])]);
    rec(&mut s, &mut reqs, &[(C, &t9[..1]), (E, &t9[1..2])]);
    let ran = std::mem::take(&mut s.e.device.ran);
    (ran, s.names, reqs, serving)
}

/// `the_run` on the paged plans, with what the rule reads of each of its runs: made once a process.
/// No test changes it.
struct Base {
    plans: ReadPlans,
    ran: Vec<Ran>,
    names: Vec<Names>,
    reqs: Vec<Req>,
    serving: Vec<usize>,
    seen: Vec<Seen>,
}

fn base() -> &'static Base {
    static BASE: LazyLock<Base> = LazyLock::new(|| {
        let plans = build_paged().expect("plans");
        let (ran, names, reqs, serving) = the_run(&plans);
        assert_eq!(ran.len(), names.len(), "a name map for every run");
        let seen = ran
            .iter()
            .zip(&names)
            .map(|(r, n)| seen(&plans, r, n))
            .collect();
        Base {
            plans,
            ran,
            names,
            reqs,
            serving,
            seen,
        }
    });
    &BASE
}

/// `rule::seen` over the pool's facts.
fn seen(plans: &ReadPlans, r: &Ran, names: &Names) -> Seen {
    rule::seen(
        &plans.deployment,
        &|p, exit| pool_facts(plans, p, exit),
        r,
        names,
    )
}

/// The points without a source when `change` is made to run `r` and its names. The rule reads that
/// run again after the change; the other runs are [`base`]'s, as they were.
fn unsourced_with(r: usize, change: impl FnOnce(&mut Ran, &mut Names)) -> Vec<String> {
    let b = base();
    let (mut ran, mut names) = (b.ran[r].clone(), b.names[r].clone());
    change(&mut ran, &mut names);
    let changed = seen(&b.plans, &ran, &names);
    let mut runs: Vec<&Seen> = b.seen.iter().collect();
    runs[r] = &changed;
    rule::unsourced(&runs, 5)
}

#[test]
fn every_kept_value_has_its_source() {
    assert_eq!(
        rule::unsourced(&base().seen.iter().collect::<Vec<_>>(), 20),
        Vec::<String>::new()
    );
}

/// The piece of a run's memory that holds byte `at` of `device`, and that byte's place in it.
fn byte_at(pieces: &mut [(u64, u64, Vec<u8>)], device: u64, at: u64) -> (&mut Vec<u8>, usize) {
    let piece = pieces
        .iter_mut()
        .find(|(d, start, bytes)| *d == device && *start <= at && at < start + bytes.len() as u64);
    let (_, start, bytes) = piece.expect("a piece holds the byte");
    (bytes, (at - *start) as usize)
}

/// A cell of A that a record between A's last record and the next one rewrites: A's points there
/// have no source.
#[test]
fn a_cell_overwritten_between_has_no_source() {
    let b = base();
    // A's place 0 (page 3, row 0, element 0, the first kept value) in the third serving record,
    // during which A is paused.
    let found = unsourced_with(b.serving[2], |ran, _| {
        let pool = buffer_of(&b.plans, ran.plan, Home::Pool(0));
        let frame = &b.plans.deployment.plans[ran.plan].frame;
        // The layer's region is one tile, so many bytes for each page.
        let page_bytes =
            frame.allocs[frame.buffers[pool].alloc as usize].tiles[0].terms[0].0 as u64;
        let DeviceAddr { device, offset } = ran.args.base[pool];
        let (bytes, i) = byte_at(&mut ran.exit, device, offset + page_bytes * 3);
        bytes[i] ^= 0xff;
    });
    assert!(!found.is_empty());
}

/// A's names one place off in the fifth serving record.
#[test]
fn a_name_one_place_off_has_no_source() {
    let b = base();
    let found = unsourced_with(b.serving[4], |_, n| {
        for j in 0..b.reqs[A].chain.len() - 1 {
            n.insert((2, j as i64), b.reqs[A].chain[j + 1]);
        }
    });
    assert!(!found.is_empty());
}

/// B's row named with C's steps in the fifth serving record: the right cells, another request's
/// steps.
#[test]
fn another_requests_steps_have_no_source() {
    let b = base();
    let found = unsourced_with(b.serving[4], |_, n| {
        for (j, step) in b.reqs[C].chain.iter().enumerate().take(4) {
            n.insert((1, j as i64), *step);
        }
    });
    assert!(!found.is_empty());
}

/// E's first places, in A's old page 16, named with A's steps there in the eighth serving record:
/// refused, the bytes changed when E took the page.
#[test]
fn a_page_handed_on_keeps_no_old_name() {
    let b = base();
    let old_a = [b.reqs[A].chain[4], b.reqs[A].chain[5]];
    let found = unsourced_with(b.serving[7], |_, n| {
        for (j, step) in old_a.iter().enumerate() {
            n.insert((0, j as i64), *step);
        }
    });
    assert!(!found.is_empty());
}

/// C, computed again in the ninth serving record, named with its old steps in the tenth: refused.
#[test]
fn a_request_computed_again_keeps_no_old_steps() {
    let b = base();
    // C's old steps: its names in the eighth serving record, row 2.
    let old: Vec<(i64, Step)> = b.names[b.serving[7]]
        .iter()
        .filter(|((g, _), _)| *g == 2)
        .map(|((_, j), s)| (*j, *s))
        .collect();
    let found = unsourced_with(b.serving[9], |_, n| {
        for (j, step) in old {
            n.insert((0, j), step);
        }
    });
    assert!(!found.is_empty());
}

fn linear_text(l: &LinearData) -> String {
    affine_text(
        &AffineData {
            linear: l.clone(),
            words: vec![],
        }
        .plain(),
    )
}

/// Prints the serving plans' facts that read the pool: what the checker evaluates.
#[test]
fn dump_pool_facts() {
    let plans = &base().plans;
    for (p, out) in plans.plans.iter().enumerate() {
        let PlanRole::Serving(_) = out.role else {
            continue;
        };
        for exit in [false, true] {
            let data = &plans.deployment.plans[p];
            for i in pool_facts(plans, p, exit) {
                let AssertData::Stores { view, target } =
                    (if exit { &data.exit } else { &data.entry })[i].clone()
                else {
                    continue;
                };
                println!(
                    "plan {p} exit {exit} fact {i}: rank {} codec {} lane {}",
                    view.rank,
                    view.codec,
                    linear_text(&view.lane)
                );
                println!(
                    "  bounds {:?}",
                    view.bounds.iter().map(linear_text).collect::<Vec<_>>()
                );
                println!(
                    "  guards {:?}",
                    view.guards
                        .iter()
                        .map(|a| affine_text(&a.plain()))
                        .collect::<Vec<_>>()
                );
                for c in &view.cells {
                    println!(
                        "  cell buffer {} width {} offset {}",
                        c.buffer.0,
                        c.width,
                        affine_text(&c.offset.plain())
                    );
                }
                println!(
                    "  target node {:?} group {} index {} element {}",
                    (target.node.base.0, target.node.sub),
                    affine_text(&target.group.plain()),
                    affine_text(&target.index.plain()),
                    affine_text(&target.element.plain())
                );
            }
        }
        break;
    }
}

/// The guard of the eighth serving record reading the length of the request that held row 2 before
/// (B, 11 places) in place of C's own: what an entry fact over a table copied from the last record
/// would see. C's row then selects places C never stored: refused.
#[test]
fn a_guard_on_the_last_records_length_is_refused() {
    let b = base();
    let found = unsourced_with(b.serving[7], |ran, _| {
        let DeviceAddr { device, offset } =
            ran.args.base[buffer_of(&b.plans, ran.plan, Home::Block(false, Side::Inbox))];
        let (bytes, i) = byte_at(&mut ran.entry, device, offset + 4 * (128 + 2));
        let words: Vec<i32> = (0..4)
            .map(|s| {
                i32::from_le_bytes(
                    bytes[i - 8 + 4 * s..i - 4 + 4 * s]
                        .try_into()
                        .expect("4 bytes"),
                )
            })
            .collect();
        println!("lens of rows 0 to 3 before: {words:?}");
        bytes[i..i + 4].copy_from_slice(&11i32.to_le_bytes());
    });
    assert!(!found.is_empty());
    println!("{found:#?}");
}

/// The unused place of the fourth serving record (row 3) staged with a stale length, 5, in place of
/// 0: it selects places of no request, which have no name. Refused.
#[test]
fn an_unused_place_with_a_stale_length_is_refused() {
    let b = base();
    let found = unsourced_with(b.serving[3], |ran, _| {
        let DeviceAddr { device, offset } =
            ran.args.base[buffer_of(&b.plans, ran.plan, Home::Block(false, Side::Inbox))];
        let (bytes, i) = byte_at(&mut ran.entry, device, offset + 4 * (128 + 3));
        assert_eq!(
            bytes[i..i + 4],
            0i32.to_le_bytes(),
            "an unused place is staged with length 0"
        );
        bytes[i..i + 4].copy_from_slice(&5i32.to_le_bytes());
    });
    assert!(!found.is_empty());
}

/// No pool entry fact's name loads a word of a buffer its plan writes: a name is read at the
/// record's entry, so a word the plan rewrites would be the last record's.
#[test]
fn no_entry_name_loads_a_word_the_plan_writes() {
    let plans = &base().plans;
    for (p, out) in plans.plans.iter().enumerate() {
        let PlanRole::Serving(_) = out.role else {
            continue;
        };
        let plan = &plans.deployment.plans[p];
        let written: Vec<u64> = plan
            .units
            .iter()
            .flat_map(|u| &plans.deployment.contracts[u.contract.0 as usize].events)
            .flat_map(|e| &e.writes)
            .flat_map(|w| &w.write_units)
            .map(|c| c.buffer.0)
            .collect();
        for i in pool_facts(plans, p, false) {
            let AssertData::Stores { target: t, .. } = &plan.entry[i] else {
                continue;
            };
            for a in [&t.group, &t.index, &t.element] {
                for (_, w) in &a.words {
                    assert!(
                        !written.contains(&w.buffer.0),
                        "plan {p} entry fact {i}: its name loads buffer {}",
                        w.buffer.0
                    );
                }
            }
        }
    }
}

/// A page that moves with no copy: A's first table entry in the fifth serving record points to page
/// 40, which nobody wrote. A's names are right, its places' addresses are not the ones its values
/// were stored at. Refused.
#[test]
fn a_page_moved_without_a_copy_is_refused() {
    let b = base();
    let found = unsourced_with(b.serving[4], |ran, _| {
        // A is row 2; its table entries start at word 16 * 2 of buffer 0.
        let DeviceAddr { device, offset } =
            ran.args.base[buffer_of(&b.plans, ran.plan, Home::Shared("table".into()))];
        let (bytes, i) = byte_at(&mut ran.entry, device, offset + 4 * (16 * 2));
        assert_eq!(
            bytes[i..i + 4],
            3i32.to_le_bytes(),
            "A's first page is page 3"
        );
        bytes[i..i + 4].copy_from_slice(&40i32.to_le_bytes());
    });
    assert!(!found.is_empty());
}

/// Premise `buffers_aligned_in_allocations`, alignment half, on the run: every device buffer of
/// every record starts at a multiple of 256.
#[test]
fn premise_device_buffers_are_256_aligned() {
    let b = base();
    assert_eq!(
        rule::unaligned(&b.plans.deployment, &b.ran),
        Vec::<String>::new()
    );
}

/// Each record's integer entry facts hold at its entry memory.
#[test]
fn premise_entry_int_facts_hold() {
    let b = base();
    assert_eq!(
        rule::entry_ints_failing(&b.plans.deployment, &b.ran),
        Vec::<String>::new()
    );
}

/// Premise `int_carry_ok` on the run (the load included): every integer entry fact of a record is,
/// word for word, an exit fact of an earlier record whose arguments agree on what it reads, its
/// words untouched in between.
#[test]
fn premise_int_facts_are_carried() {
    let b = base();
    assert_eq!(
        rule::int_uncarried(&b.plans.deployment, &b.ran, 20),
        Vec::<String>::new()
    );
}

/// Control for `int_carry_ok`: the fifth serving record's buffers placed 256 bytes further on than
/// in the records before: the carried integer facts read their words elsewhere, the arguments no
/// longer agree, and no earlier record has them.
#[test]
fn an_int_fact_read_with_other_arguments_is_not_carried() {
    let b = base();
    let mut ran = b.ran.clone();
    for at in &mut ran[b.serving[4]].args.base {
        at.offset += 256;
    }
    assert!(!rule::int_uncarried(&b.plans.deployment, &ran, 5).is_empty());
}

/// Premise `buffers_aligned_in_allocations`, in-one-allocation half: every device buffer of every
/// record lies in one piece the simulated backend gave.
#[test]
fn premise_device_buffers_lie_in_given_memory() {
    let b = base();
    assert_eq!(
        rule::outside_given(&b.plans.deployment, &b.ran),
        Vec::<String>::new()
    );
}

/// Premise `addresses_apart`: with each device's memory numbered from its own range, no two buffers
/// on different devices share an address number.
#[test]
fn premise_addresses_apart() {
    let b = base();
    assert_eq!(
        rule::addresses_shared(&b.plans.deployment, &b.ran, 10),
        Vec::<String>::new()
    );
}

/// Control: the same run with every device's memory numbered from one base (the simulator's
/// default): shared addresses.
#[test]
fn devices_numbered_from_one_base_share_addresses() {
    let plans = &base().plans;
    let (ran, _, _, _) = the_run_on(plans, false);
    assert!(!rule::addresses_shared(&plans.deployment, &ran, 1).is_empty());
}
