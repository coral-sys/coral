use super::*;
use crate::{ArrivalOrder, CachedTokens, GUARD};

/// The numbers of Llama over eight v6e chips, by which these tests were written.
const OWN: ShortPromptsFirst = ShortPromptsFirst {
    short: UnreadTokens(1_024),
    limit: Duration::from_millis(2_000),
    few_writers: 4,
    rows_beside: 1_024,
    greedy_twins: true,
};

/// The prompt tokens of the largest step, and how long such a step takes here.
const STEP: u32 = 2_048;
const TAKES: Duration = Duration::from_millis(100);

/// When a prompt of `long` tokens that comes at the start gets its first token, beside short
/// ones that alone fill every step.
fn first_token(policy: &ShortPromptsFirst, long: u32) -> Duration {
    let prompt = |tokens, arrival| WaitingPrompt {
        unread_tokens: UnreadTokens(tokens),
        cached_tokens: CachedTokens(0),
        waited: Duration::ZERO,
        resumes_answer: false,
        had_slot: false,
        begun: false,
        arrival: ArrivalOrder(arrival),
    };
    let mut line = vec![prompt(long, 0)];
    let (mut came, mut now) = (0, Duration::ZERO);
    loop {
        // Five of 512 tokens for each step, and a step holds four.
        for _ in 0..5 {
            came += 1;
            line.push(prompt(512, came));
        }
        let moment = Moment {
            waiting_prompts: line.len(),
            ..Moment::default()
        };
        assert!(policy.reorders(&moment));
        policy.order(&moment, &mut line);
        let mut left = STEP;
        for p in &mut line {
            let take = p.unread_tokens.0.min(left);
            p.unread_tokens.0 -= take;
            left -= take;
            p.waited += TAKES;
        }
        now += TAKES;
        let read = line
            .iter()
            .any(|p| p.arrival.0 == 0 && p.unread_tokens.0 == 0);
        line.retain(|p| p.unread_tokens.0 > 0);
        if read {
            return now;
        }
        assert!(now < 2 * GUARD, "it is never read");
    }
}

/// **A long prompt beside short ones without an end waits for the limit and its own steps**,
/// and one step for the one that was being filled. Planted: without the target's limit, by the
/// guard that every policy has, it waits longer than that.
#[test]
fn a_long_prompt_waits_for_the_limit_at_the_most() {
    let without = ShortPromptsFirst {
        limit: GUARD,
        ..OWN
    };
    for long in [4_096_u32, 30_000, 131_071] {
        let own = TAKES * long.div_ceil(STEP);
        let bound = OWN.limit + own + TAKES;
        let waited = first_token(&OWN, long);
        assert!(waited <= bound, "{long} tokens: {waited:?}, over {bound:?}");
        assert!(waited > own, "short ones went before it");
        let guarded = first_token(&without, long);
        assert!(
            guarded > bound,
            "{long} tokens without the limit: {guarded:?}"
        );
    }
}

/// Short ones go before a long one that came sooner, and each kind goes by arrival. Who has
/// waited for the limit goes before them, and so does one in the middle of its answer.
#[test]
fn short_ones_go_first_and_who_waited_before_them() {
    let of = |arrival, tokens, waited| WaitingPrompt {
        unread_tokens: UnreadTokens(tokens),
        cached_tokens: CachedTokens(0),
        waited,
        resumes_answer: arrival == 6,
        had_slot: false,
        begun: false,
        arrival: ArrivalOrder(arrival),
    };
    let mut line = [
        of(1, 9_000, OWN.limit),
        of(2, 5_000, OWN.limit - TAKES),
        of(3, OWN.short.0, Duration::ZERO),
        of(4, OWN.short.0 + 1, Duration::ZERO),
        of(5, 1, Duration::ZERO),
        of(6, 8_000, Duration::ZERO),
    ];
    line.reverse();
    OWN.order(&Moment::default(), &mut line);
    assert_eq!(line.map(|p| p.arrival.0), [1, 6, 3, 5, 2, 4]);
}

/// **Without a short prompt all go by arrival.**
#[test]
fn no_short_prompt_is_the_order_of_arrival() {
    let of = |arrival, tokens| WaitingPrompt {
        unread_tokens: UnreadTokens(tokens),
        cached_tokens: CachedTokens(0),
        waited: Duration::ZERO,
        resumes_answer: false,
        had_slot: false,
        begun: false,
        arrival: ArrivalOrder(arrival),
    };
    let first = |p: ShortPromptsFirst| {
        let mut line = [of(2, 10), of(1, 9_000)];
        p.order(&Moment::default(), &mut line);
        line[0].arrival.0
    };
    let none_short = ShortPromptsFirst {
        short: UnreadTokens(0),
        ..OWN
    };
    assert_eq!([OWN, none_short].map(first), [2, 1]);
}

/// **At four writers a step that reads may be the largest, at five it has 1,024 rows.**
#[test]
fn five_writers_wait_for_no_large_step() {
    let of = |writing| OWN.most_beside_answers(writing);
    assert_eq!([0, 1, 4].map(of), [None; 3]);
    assert_eq!([5, 32, 256].map(of), [Some(1_024); 3]);
}

/// Without the rule a step that reads has any size beside any number of writers.
#[test]
fn a_large_step_beside_everybody_is_a_number_away() {
    let any_size = ShortPromptsFirst {
        few_writers: usize::MAX,
        ..OWN
    };
    assert_eq!(any_size.most_beside_answers(256), None);
}

/// A prompt may be cut behind each of its tokens, so it fills whatever rows a step has left.
#[test]
fn a_prompt_is_cut_behind_any_token() {
    let cut = OWN.cuts_prompts_at().map(NonZeroU32::get);
    assert_eq!(cut, Some(1));
}
