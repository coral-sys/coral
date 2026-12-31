//! **What the counts say about the first request in line**: what it lacks at each batch that is
//! sent while it has no request slot, and how much room there was.
use super::*;

/// Sends `prompts` at once to a pool of `pages`, and serves them all. Returns what the first in
/// line lacked, each with the number of batches, and the counts at the end.
fn lacked(pages: usize, prompts: &[u32]) -> (Vec<(String, u64)>, BTreeMap<&'static str, u64>) {
    let mut h = Made {
        longest: 400,
        ..Made::new(pages)
    };
    let mut scheduler = h.scheduler();
    let clients = Clients::default();
    let prompts: Vec<Vec<u32>> = (1..)
        .zip(prompts)
        .map(|(i, n)| tokens(1_000 * i, *n))
        .collect();
    let who: Vec<u64> = prompts.iter().map(|p| h.ask(p.clone(), 20)).collect();
    let mut new: Vec<_> = who.iter().map(|q| root(*q)).collect();
    for _ in 0..2_000 {
        scheduler
            .schedule(&mut h, &clients, std::mem::take(&mut new), &[])
            .expect("the session goes on");
        let now = |name| {
            scheduler
                .events
                .counts()
                .list()
                .iter()
                .find(|c| c.name == name)
                .expect("a count")
                .value
        };
        let (empty, free) = (now("pages_empty_now"), now("pages_without_a_request_now"));
        assert!(
            empty <= pages as u64 && free <= pages as u64,
            "{empty} empty and {free} without a request, of {pages}"
        );
        if h.asked.values().all(|a| a.ended.is_some()) {
            break;
        }
    }
    for (q, p) in who.iter().zip(&prompts) {
        assert_eq!(
            (h.asked[q].ended, &h.asked[q].heard),
            (Some(EndWire::Done), &story(p, 20)),
            "request {q}"
        );
    }
    let all = scheduler.events.counts().list();
    let why = all
        .iter()
        .filter(|c| c.name == "head_of_line_blocked" && c.value > 0);
    let why: Vec<_> = why
        .map(|c| (c.why.clone().unwrap_or_default(), c.value))
        .collect();
    let all: BTreeMap<_, _> = all
        .iter()
        .filter(|c| c.why.is_none())
        .map(|c| (c.name, c.value))
        .collect();
    // At most one for each batch: an iteration that sent none counts nothing.
    assert!(
        why.iter().map(|w| w.1).sum::<u64>() <= all["records_sent"],
        "{why:?} in {all:?}"
    );
    (why, all)
}

/// With two more requests than request slots, the first in line lacks a slot at each batch until
/// one is free. With two long texts in a pool that holds one and a half, the second one lacks
/// pages. With room for all, nobody lacks anything.
#[test]
fn the_counts_say_what_the_first_in_line_lacks() {
    let (none, all) = lacked(400, &[30, 30, 30]);
    assert!(none.is_empty(), "{none:?}");
    assert!(all["pages_without_a_request_now"] > 0, "{all:?}");
    let (slots, _) = lacked(400, &[30; 6]);
    assert!(
        matches!(&slots[..], [(why, n)] if why == "ARequestSlot" && *n > 10),
        "{slots:?}"
    );
    let (pages, _) = lacked(330_usize.div_ceil(PAGE) * 3 / 2, &[300, 300]);
    assert!(
        matches!(&pages[..], [(why, n)] if why == "Pages" && *n > 10),
        "{pages:?}"
    );
}
