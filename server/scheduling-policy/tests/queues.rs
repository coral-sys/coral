//! [`pack_batch_mixed`] chooses the batches that a real server on one MI210 ran, for the queues
//! that it had then (`queues.txt`).
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_server_scheduling_policy::active_requests::{
    pack_batch, pack_batch_mixed, MixRoom, RequestAsk,
};
use coral_server_scheduling_policy::{Knobs, Mix};
use coral_runtime_requests::PlanLimits;

/// A rule that a server has run: the one of the trace of 32 requests at once.
const MEASURED: Mix = Mix {
    most: 768,
    from: 28,
    saves: 64,
    least: 256,
};

/// That server's plans on one MI210.
fn plans() -> Vec<Option<PlanLimits>> {
    let p = |requests, steps, picks| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: picks,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let ones = [1, 2, 4, 8, 12, 16, 24, 32].map(|n| p(n, n, false));
    let beside = [64, 128, 256, 384, 512, 768, 1024, 1536, 2048].map(|s| p(32, s, true));
    let alone = [384, 512, 768, 1024, 1536, 2048].map(|s| p(1, s, true));
    ones.into_iter().chain(beside).chain(alone).collect()
}

const K: Knobs = Knobs {
    chunk: 2048,
    page: 16,
    grain: 16,
    steps_per_batch: 1,
    pages_at_once: 8,
    token_from_host: true,
    token_from_gpu: false,
    depth: 1,
    places: 131_072,
    pages: 42_112,
    window: None,
};

/// Reads the part of a line after its plan: the requests, and the steps that each of them got. Each
/// prompt continues at a page's start, as it did on that server.
fn requests(line: &str) -> (Vec<RequestAsk<'static>>, Vec<u32>) {
    let (mut requests, mut took) = (vec![], vec![]);
    for word in line.split(' ') {
        let number = |s: &str| s.parse::<u32>().expect("a number");
        if let Some((left, take)) = word.split_once(':') {
            requests.push(RequestAsk {
                runs: true,
                at: 0,
                len: number(left),
                stop: 0,
                groups: &[],
                draft_tokens: 0,
            });
            took.push(number(take));
        } else {
            for _ in 0..number(word) {
                requests.push(RequestAsk {
                    runs: true,
                    at: 16,
                    len: 16,
                    stop: 0,
                    groups: &[],
                    draft_tokens: 0,
                });
                took.push(1);
            }
        }
    }
    (requests, took)
}

#[test]
fn the_mix_of_active_requests_is_the_servers() {
    let (plans, mut takes, mut room) = (plans(), vec![], MixRoom::default());
    let (mut batches, mut cut) = (0, 0);
    for line in include_str!("queues.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
    {
        let mut parts = line.splitn(3, ' ');
        let mut next = || parts.next().expect("three parts");
        let (times, plan, (requests, took)) = (
            next().parse::<u32>().expect("a count"),
            next(),
            requests(next()),
        );
        let size = |p: Option<u32>| {
            let p = plans[p.expect("a plan") as usize].expect("its sizes");
            format!("{}x{}", p.max_requests, p.max_steps)
        };
        let whole = pack_batch(
            requests.len(),
            |i| requests[i],
            &plans,
            K,
            u32::MAX,
            &mut takes,
        );
        cut += times * u32::from(size(whole) != plan || takes != took);
        let got = pack_batch_mixed(
            requests.len(),
            |i| requests[i],
            (&plans, K, MEASURED),
            &mut takes,
            &mut room,
        );
        assert_eq!((size(got).as_str(), &takes), (plan, &took), "{line}");
        batches += times;
    }
    // Without the rule many of these batches would be different, so the queues do test it.
    assert_eq!((batches, cut), (1_841, 622));
}
