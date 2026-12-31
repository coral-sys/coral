//! The paged plans on the simulated device: records of several requests, and requests that share a
//! page.
use coral_plan_ir::data::{AssertData, ContractData, DeploymentData, PlanData, UnitData};
use coral_plan_schema::data::{AssertWire, DeploymentWire, ProofHintWire, PlanWire};
use coral_plan_schema::pieces::{pieces, unsourced};
use coral_test_plans::tiny::copy::COPY_DIGEST;
use crate::records::TokenRows;
use coral_test_plans::tiny::paged::{build_paged, CLASSES};
use coral_test_plans::tiny::{weights, CLIENTS, PROMPTS};
use coral_test_plans::read::ReadPlans;
use std::collections::BTreeSet;

use crate::token_engine::{Engine, Part};

impl<'a> Engine<'a> {
    pub(crate) fn new(plans: &'a ReadPlans) -> Engine<'a> {
        Engine::with(plans, &weights().expect("weights"), false, true)
    }

    /// The engine with every run kept from the load on (`Machine::keep`); devices' memory numbered
    /// apart or not.
    pub(crate) fn kept(plans: &'a ReadPlans, apart: bool) -> Engine<'a> {
        Engine::with(plans, &weights().expect("weights"), true, apart)
    }

    /// Continues every request, given by its pages, its places so far and its next token, up to `n`
    /// tokens each.
    fn decode(&mut self, mut requests: Vec<(&[i32], usize, u32)>, n: usize) -> Vec<Vec<u32>> {
        // The smallest class that holds them.
        let plan = if requests.len() <= 4 { 1 } else { 2 };
        let mut out: Vec<Vec<u32>> = requests.iter().map(|r| vec![r.2]).collect();
        while out[0].len() < n {
            let next: Vec<[u32; 1]> = requests.iter().map(|r| [r.2]).collect();
            let parts: Vec<Part<'_>> = requests
                .iter()
                .zip(&next)
                .map(|(r, t)| Part {
                    pages: r.0,
                    start: r.1,
                    tokens: t,
                })
                .collect();
            for ((r, t), o) in requests
                .iter_mut()
                .zip(self.record(plan, &parts))
                .zip(&mut out)
            {
                (r.1, r.2) = (r.1 + 1, t);
                o.push(t);
            }
        }
        out
    }
}

/// Every buffer of the device starts at a multiple of 256 bytes inside its allocation.
#[test]
fn every_device_buffer_is_aligned() {
    let d = build_paged().expect("plans").deployment;
    assert_eq!(
        coral_plan_devices::aligned::check_aligned(&d, &mut 0),
        Ok(())
    );
}

/// Every value a unit reads at a known address was stored there before.
#[test]
fn every_read_has_its_source() {
    let d = build_paged().expect("plans").built.deployment;
    for (i, p) in d.plans.iter().enumerate() {
        assert_eq!(unsourced(p, &d.contracts), [], "plan {i}");
    }
}

/// The kept keys and values that plan `p` reads through its page table: how many reads there are,
/// and how many of them the hints give two pieces, the rows of earlier records and this record's.
fn kept_reads(d: &DeploymentWire, p: &PlanWire) -> (usize, usize) {
    let hints = pieces(p, &d.contracts);
    let split = |unit: Option<u64>, at: usize| {
        hints.iter().any(
            |ProofHintWire::Pieces {
                 unit: u,
                 port,
                 pieces,
                 ..
             }| { u.map(|u| u.0) == unit && *port == at as u64 && pieces.len() == 2 },
        )
    };
    let mut reads = vec![];
    for (u, unit) in p.units.iter().enumerate() {
        let ports = d.contracts[unit.contract.0 as usize]
            .inputs
            .iter()
            .enumerate();
        reads.extend(
            ports
                .filter(|(_, q)| q.pin.is_some())
                .map(|(at, _)| split(Some(u as u64), at)),
        );
    }
    for (at, fact) in p.exit.iter().enumerate() {
        if let AssertWire::Stores { view, .. } = fact {
            if view.guards.iter().any(|g| !g.words.is_empty()) {
                reads.push(split(None, at));
            }
        }
    }
    (reads.len(), reads.iter().filter(|r| **r).count())
}

/// Every read of the kept keys and values has its two sources: attention's two ports in both
/// layers, and the four facts at the plan's end. Without the fact that says whose row a slot is,
/// none has.
#[test]
fn every_kept_read_has_two_sources() {
    let mut d = build_paged().expect("plans").built.deployment;
    for p in &d.plans[..CLASSES.len()] {
        assert_eq!(kept_reads(&d, p), (8, 8));
    }
    for k in &mut d.contracts {
        for e in &mut k.events {
            // It is the only fact over four coordinates.
            e.int_post
                .retain(|f| !matches!(f, AssertWire::AllHold { rank: 4, .. }));
        }
    }
    assert_eq!(kept_reads(&d, &d.plans[0]), (8, 0));
}

/// The buffers with an index word that an entry fact about a stored value loads, and that a unit of
/// the plan writes: at entry such a buffer still holds the numbers of the record before.
fn stale_words(d: &DeploymentData, p: &PlanData) -> BTreeSet<u64> {
    let mut loaded = BTreeSet::new();
    for fact in &p.entry {
        let AssertData::Stores { view, .. } = fact else {
            continue;
        };
        let terms = view
            .guards
            .iter()
            .chain(view.cells.iter().map(|c| &c.offset));
        loaded.extend(terms.flat_map(|t| &t.words).map(|(_, w)| w.buffer.0));
    }
    let events = p
        .units
        .iter()
        .flat_map(|u| &d.contracts[u.contract.0 as usize].events);
    let written = events
        .flat_map(|e| &e.writes)
        .flat_map(|v| &v.cells)
        .map(|c| c.buffer.0)
        .collect();
    loaded.intersection(&written).copied().collect()
}

/// What a plan says of the keys and values at its start, it says with this record's lengths and
/// rows, which lie in the inbox.
#[test]
fn entry_facts_load_no_word_that_the_plan_overwrites() {
    let mut d = build_paged().expect("plans").deployment;
    for (i, p) in d.plans.iter().enumerate() {
        assert_eq!(stale_words(&d, p), BTreeSet::new(), "plan {i}");
    }
    // The same facts over the device's tables, which the first copy of the record overwrites.
    let device = |k: &ContractData| k.events[0].writes[0].cells[0].buffer;
    let on_device = |u: &&UnitData| {
        let l = &d.contracts[u.contract.0 as usize].events[0].launches[0];
        l.digest == COPY_DIGEST
    };
    let upload = d.plans[0]
        .units
        .iter()
        .find(on_device)
        .expect("a copy to the device");
    let table = device(&d.contracts[upload.contract.0 as usize]);
    let mut changed = 0;
    for fact in &mut d.plans[0].entry {
        let AssertData::Stores { view, .. } = fact else {
            continue;
        };
        for (_, w) in view.guards.iter_mut().flat_map(|g| &mut g.words) {
            w.buffer = table;
            changed += 1;
        }
    }
    assert!(
        changed > 0,
        "the facts about the earlier keys and values name lengths"
    );
    assert_eq!(stale_words(&d, &d.plans[0]), BTreeSet::from([table.0]));
}

#[test]
fn two_requests_in_one_record_give_their_tokens() {
    let plans = build_paged().expect("plans");
    let mut e = Engine::new(&plans);
    let [a, b] = &PROMPTS;
    let (pages_a, pages_b) = ([3, 16, 5, 1, 9], [7, 2, 11, 4, 13]);
    // The first record holds the whole first prompt and 3 tokens of the second.
    let first = e.record(
        0,
        &[
            Part {
                pages: &pages_a,
                start: 0,
                tokens: a.prompt,
            },
            Part {
                pages: &pages_b,
                start: 0,
                tokens: &b.prompt[..3],
            },
        ],
    );
    let second = e.record(
        0,
        &[Part {
            pages: &pages_b,
            start: 3,
            tokens: &b.prompt[3..],
        }],
    );
    let out = e.decode(vec![(&pages_b, 8, second[0]), (&pages_a, 5, first[0])], 12);
    assert_eq!((&out[1][..], &out[0][..]), (&a.tokens[..], &b.tokens[..]));
}

/// A request that takes no step in a record keeps its place among the record's requests: here the
/// middle one of three. The plan for 32 requests takes such a record; the one for 4 gives an output
/// for every row, so its record is refused.
#[test]
fn a_request_without_rows_changes_no_token() {
    let plans = build_paged().expect("plans");
    let mut e = Engine::new(&plans);
    let [a, b] = &PROMPTS;
    let (pages_a, pages_b, pages_idle) = ([3, 16, 5, 1, 9], [7, 2, 11, 4, 13], [20, 21]);
    let mut next = [
        (
            5,
            e.record(
                0,
                &[Part {
                    pages: &pages_a,
                    start: 0,
                    tokens: a.prompt,
                }],
            )[0],
        ),
        (8, 0),
    ];
    next[1].1 = e.record(
        0,
        &[Part {
            pages: &pages_b,
            start: 0,
            tokens: b.prompt,
        }],
    )[0];
    for i in 1..12 {
        let [(at_a, token_a), (at_b, token_b)] = next;
        assert_eq!((token_a, token_b), (a.tokens[i - 1], b.tokens[i - 1]));
        let parts = [
            Part {
                pages: &pages_a,
                start: at_a,
                tokens: &[token_a],
            },
            Part {
                pages: &pages_idle,
                start: 6,
                tokens: &[],
            },
            Part {
                pages: &pages_b,
                start: at_b,
                tokens: &[token_b],
            },
        ];
        let out = e.record(0, &parts);
        assert_eq!(out.len(), 2);
        next = [(at_a + 1, out[0]), (at_b + 1, out[1])];
    }
    assert_eq!((next[0].1, next[1].1), (a.tokens[11], b.tokens[11]));
    let idle = TokenRows {
        pages: &[20, 21],
        old: 6,
        tokens: &[],
    };
    let decode = TokenRows {
        pages: &[3, 16],
        old: 5,
        tokens: &[1],
    };
    let refused = e.blocks.inboxes(1, &[decode, idle], &[0; 7]).err();
    assert_eq!(
        refused.as_deref(),
        Some("plan 1: Unmet(NoOutput { batch_index: 1 })")
    );
}

/// A request in the last of the 32 rows takes its prompt in while no other row does.
#[test]
fn every_row_can_take_a_prompt() {
    let plans = build_paged().expect("plans");
    let mut e = Engine::new(&plans);
    let (p, pages) = (&PROMPTS[1], [7, 2, 11, 4, 13]);
    let mut parts: Vec<Part<'_>> = (0..31)
        .map(|_| Part {
            pages: &[],
            start: 0,
            tokens: &[],
        })
        .collect();
    parts.push(Part {
        pages: &pages,
        start: 0,
        tokens: p.prompt,
    });
    assert_eq!(e.record(0, &parts), p.tokens[..1]);
}

#[test]
fn a_record_of_32_requests_gives_each_its_tokens() {
    let plans = build_paged().expect("plans");
    let mut e = Engine::new(&plans);
    let pages: Vec<Vec<i32>> = (0..32)
        .map(|r| (0..5).map(|p| 5 * r + p + 1).collect())
        .collect();
    let of = |r: usize| &PROMPTS[r % 2];
    let mut requests = vec![];
    for (r, pages) in pages.iter().enumerate() {
        let first = e.record(
            0,
            &[Part {
                pages,
                start: 0,
                tokens: of(r).prompt,
            }],
        );
        requests.push((&pages[..], of(r).prompt.len(), first[0]));
    }
    for (r, out) in e.decode(requests, 12).iter().enumerate() {
        assert_eq!(out[..], of(r).tokens, "request {r}");
    }
}

/// The prompts of a server test, each taken in by records of up to 8 tokens, then all decoded
/// together. The sixth reads the two whole pages it has in common with the fifth.
#[test]
fn eight_clients_give_their_tokens() {
    let plans = build_paged().expect("plans");
    let mut e = Engine::new(&plans);
    let mut pages: Vec<Vec<i32>> = (0..8)
        .map(|c| (0..14).map(|p| 14 * c + p + 1).collect())
        .collect();
    pages[5][0] = pages[4][0];
    pages[5][1] = pages[4][1];
    let mut requests = vec![];
    for (c, client) in CLIENTS.iter().enumerate() {
        let (mut start, mut next) = (if c == 5 { 8 } else { 0 }, 0);
        assert!(c != 5 || client.prompt[..8] == CLIENTS[4].prompt[..8]);
        while start < client.prompt.len() {
            let end = client.prompt.len().min(start + 8);
            next = e.record(
                0,
                &[Part {
                    pages: &pages[c],
                    start,
                    tokens: &client.prompt[start..end],
                }],
            )[0];
            start = end;
        }
        requests.push((&pages[c][..], start, next));
    }
    for (c, out) in e.decode(requests, 12).iter().enumerate() {
        assert_eq!(out[..], CLIENTS[c].tokens, "client {c}");
    }
}

/// The second prompt twice; the second request reads the first one's page of the places 0 to 3 and
/// computes only the rest.
fn shared(first_page: i32) -> (Vec<Vec<u32>>, [u32; 12]) {
    let plans = build_paged().expect("plans");
    let mut e = Engine::new(&plans);
    let p = &PROMPTS[1];
    let (one, two) = ([7, 2, 11, 4, 13], [first_page, 6, 8, 10, 12]);
    let a = e.record(
        0,
        &[Part {
            pages: &one,
            start: 0,
            tokens: p.prompt,
        }],
    );
    let b = e.record(
        0,
        &[Part {
            pages: &two,
            start: 4,
            tokens: &p.prompt[4..],
        }],
    );
    (
        e.decode(vec![(&one, 8, a[0]), (&two, 8, b[0])], 12),
        p.tokens,
    )
}

#[test]
fn a_shared_page_gives_the_same_tokens() {
    let (out, want) = shared(7);
    assert_eq!((&out[0][..], &out[1][..]), (&want[..], &want[..]));
}

#[test]
fn a_wrong_page_gives_other_tokens() {
    let (out, want) = shared(15);
    assert_eq!(out[0], want);
    assert_ne!(out[1], want);
}
