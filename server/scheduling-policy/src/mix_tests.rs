//! Fewer prompt tokens beside running requests ([`mixed`]): what the rule changes, what it leaves
//! alone, and that the queue still goes on.
use super::*;

/// A rule that a server has run: the one of the trace of 32 requests at once.
pub(crate) const MEASURED: Mix = Mix {
    most: 768,
    from: 28,
    saves: 64,
    least: 256,
};

/// The served classes of one GPU.
fn served() -> Vec<Option<PlanLimits>> {
    let class = |requests, steps| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: requests != steps,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let ones = [1, 2, 4, 8, 12, 16, 24, 32].map(|n| class(n, n));
    let more = [64, 128, 256, 384, 512, 768, 1024, 1536, 2048].map(|s| class(32, s));
    ones.into_iter().chain(more).collect()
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
    pages: 1 << 20,
    window: None,
};

/// The rule that these cases are written for.
const SMALL: Mix = Mix {
    most: 512,
    from: 28,
    saves: 32,
    least: 256,
};

/// `runs` running requests, then prompts of these lengths.
fn queue(runs: u32, prompts: &[u32]) -> Vec<Req> {
    let run = |i: u32| Req {
        started: true,
        ..Req::new(u64::from(i), 100, 100).at(i)
    };
    let prompt = |(i, len): (u32, &u32)| Req::new(u64::from(runs + i), *len, 0).at(runs + i);
    (0..runs)
        .map(run)
        .chain((0..).zip(prompts).map(prompt))
        .collect()
}

/// Running requests, prompt tokens and class of what `m` picks, and of what `pick` does.
fn both(q: &[Req], m: Mix) -> [(usize, u32, u64); 2] {
    let of = |c: Choice| {
        let tokens = c
            .parts
            .iter()
            .filter(|p| p.input.is_some())
            .map(|p| p.steps)
            .sum();
        (
            c.parts.iter().filter(|p| p.input.is_none()).count(),
            tokens,
            c.bucket.max_steps,
        )
    };
    [mixed(q, &served(), K, m), pick(q, &served(), K)].map(|c| of(c.unwrap()))
}

#[test]
fn many_running_requests_cap_the_batch_and_few_do_not() {
    let cap = Mix {
        saves: u32::MAX,
        ..SMALL
    };
    // The cap of 512 steps leaves 484 beside 28 running requests, cut to 480 at a page's end.
    assert_eq!(
        both(&queue(28, &[5000]), cap),
        [(28, 480, 512), (28, 2016, 2048)]
    );
    assert_eq!(both(&queue(27, &[5000]), cap), [(27, 2016, 2048); 2]);
    // The first prompt goes in first; the second one gets what is left.
    let two = mixed(&queue(28, &[300, 5000]), &served(), K, cap).unwrap();
    let tokens: Vec<_> = two.parts[28..]
        .iter()
        .map(|p| (p.id, p.input, p.steps))
        .collect();
    assert_eq!(tokens, [(28, Some(0), 300), (29, Some(0), 176)]);
}

#[test]
fn a_class_that_would_be_half_empty_is_left_for_two_that_are_full() {
    let cut = Mix {
        from: u32::MAX,
        ..SMALL
    };
    // 1,100 tokens beside 20: 1,536 steps, then 24; or 384 and 768, both full.
    assert_eq!(
        both(&queue(20, &[1100]), cut),
        [(20, 352, 384), (20, 1100, 1536)]
    );
    // 1,000 tokens fill their class: nothing to gain.
    assert_eq!(both(&queue(20, &[1000]), cut), [(20, 1000, 1024); 2]);
    // 300 beside 20 could go in 256 steps and then 128, instead of 384 and then 24. That saves only
    // 24 steps, so nothing is cut.
    assert_eq!(both(&queue(20, &[300]), cut), [(20, 300, 384); 2]);
    // Never below `least`.
    assert_eq!(both(&queue(20, &[130]), cut), [(20, 130, 256); 2]);
    assert_eq!(
        both(
            &queue(20, &[130]),
            Mix {
                saves: 1,
                least: 64,
                ..cut
            }
        )[0]
        .2,
        64
    );
}

/// **With more tokens waiting than two batches hold, no batch is cut to save steps.** Whatever
/// this batch leaves, the next one is full, so a cut would only delay everybody.
#[test]
fn a_long_queue_is_not_served_in_small_batches() {
    let cut = Mix {
        from: u32::MAX,
        ..SMALL
    };
    for (runs, prompts) in [
        (4, &[5000, 5000][..]),
        (20, &[4100]),
        (28, &[3000, 3000, 3000]),
    ] {
        let q = queue(runs, prompts);
        assert_eq!(
            mixed(&q, &served(), K, cut),
            pick(&q, &served(), K),
            "{runs} beside {prompts:?}"
        );
    }
    // With the cap: batches of the cap's size, not of the least.
    let cap = MEASURED;
    assert_eq!(
        both(&queue(28, &[3000, 3000, 3000]), cap),
        [(28, 736, 768), (28, 2016, 2048)]
    );
}

#[test]
fn nothing_changes_without_running_requests_or_without_a_prompt() {
    for q in [queue(0, &[5000]), queue(0, &[1100, 700]), queue(30, &[])] {
        assert_eq!(mixed(&q, &served(), K, MEASURED), pick(&q, &served(), K));
    }
    assert_eq!(mixed(&[], &served(), K, MEASURED), None);
    // A cap that leaves no room for a page of a prompt is not applied.
    let tight = Mix {
        most: 40,
        from: 30,
        saves: u32::MAX,
        least: 64,
    };
    assert_eq!(both(&queue(30, &[5000]), tight), [(30, 2016, 2048); 2]);
}
