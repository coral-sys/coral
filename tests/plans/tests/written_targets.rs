//! **Every target's own plans are asked**: each application of `engines`, served or not. The
//! questions stand in a program a model (`written_llama.rs` and those beside it, `written_v4.rs`):
//! whether each plan that serves a record opens for its writer's theorem
//! (`written::block::open_written`), whether its block has a column for every word, and what a
//! start asks more. Here the list of targets is held against the sources and against those
//! programs, so a target that is not asked is a fault. `written_served` asks single models, and
//! what of a list or a window is their own. No GPU runs.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
#[path = "../support/as_started.rs"]
#[allow(dead_code, reason = "the list of targets alone")]
mod as_started;

use as_started::TARGETS;
use coral_decode_rules::token::rule::token_links_exec;
use coral_gemma3_mi210::MI210_GEMMA3_PICTURES;
use coral_server_scheduling_policy::Knobs;
use coral_plan_schema::token_step::vocab_of;
use coral_server_startup::policy::{
    ArrivalOrder, Dealing, Moment, NextStep, PlanLimits, RequestAsk, SchedulingPolicy,
    UnreadTokens, WaitingPrompt, CachedTokens,
};
use coral_server_startup::Application;
use coral_test_plans::config;
use coral_spec::model::value::{TensorCodec, WordKindData};
use std::collections::BTreeSet;
use std::path::Path;
use std::time::Duration;

/// The programs that ask the targets of a model each, with their rows of `asked!`. DeepSeek-V4's is
/// `written_v4.rs`.
const PROGRAMS: [&str; 5] = [
    include_str!("written_llama.rs"),
    include_str!("written_gemma3.rs"),
    include_str!("written_deepseek.rs"),
    include_str!("written_qwen36.rs"),
    include_str!("written_qwen36_fp8.rs"),
];

/// The rows of `asked!` in the program `text`: each target by its name, and a number of GPUs. A
/// program without them, or a row that is not one line, is an error.
fn rows_of(text: &str) -> Result<Vec<(String, usize)>, String> {
    let rows = text
        .split_once("asked! {\n")
        .and_then(|(_, t)| t.split_once("\n}"))
        .ok_or("a program without rows")?
        .0;
    let one = |l: &str| {
        let (name, gpus) = l.split_once(": \"")?.1.split_once("\", ")?;
        Some((name.to_string(), gpus.split_once(',')?.0.parse().ok()?))
    };
    let rows = rows.lines().filter(|l| l.trim() != "TARGETS;");
    rows.map(|l| one(l).ok_or_else(|| format!("no target and number of GPUs in `{l}`")))
        .collect()
}

/// Each target with its policy.
fn policies() -> impl Iterator<Item = (&'static Application, Box<dyn SchedulingPolicy>)> {
    TARGETS.iter().map(|(t, _)| (*t, (t.policy)()))
}

/// One of the prompts that wait, by its place in the order of arrival.
fn waits(number: u64, unread_tokens: u32, secs: u64) -> WaitingPrompt {
    let (unread_tokens, arrival) = (UnreadTokens(unread_tokens), ArrivalOrder(number));
    WaitingPrompt {
        unread_tokens,
        cached_tokens: CachedTokens(0),
        waited: Duration::from_secs(secs),
        resumes_answer: false,
        had_slot: false,
        begun: false,
        arrival,
    }
}

/// Whether the answers' turn that holds at `from` is over within a second, and stays so to its end,
/// while the time goes on for the answers and for him who waits.
fn turn_ends(policy: &dyn SchedulingPolicy, from: Moment) -> bool {
    let at = |ms: u64| Moment {
        answers: from.answers + Duration::from_millis(ms),
        longest_wait: from.longest_wait + Duration::from_millis(ms),
        ..from
    };
    let alone: Vec<bool> = (0..=100)
        .map(|i| policy.answers_alone(&at(10 * i)))
        .collect();
    let over = alone.iter().position(|a| !a);
    over.is_some_and(|i| alone[i..].iter().all(|a| !a))
}

/// **What each target's policy owes, asked of the policy itself**: nobody waits for ever, for who
/// waited an hour goes before all and nobody passes it, whatever number waits; who was preempted in
/// the middle of an answer too; the order loses nobody; and the answers' turn comes to an end.
#[test]
fn every_policy_lets_nobody_wait_for_ever() {
    for (target, policy) in policies() {
        assert!(
            !policy.describe().is_empty(),
            "{}: it says nothing at the start",
            target.name
        );
        let old = waits(40, 30_000, 3_600);
        let preempted = WaitingPrompt {
            resumes_answer: true,
            had_slot: true,
            ..waits(41, 30_000, 0)
        };
        for waiting_prompts in [1, 8, 32, 200] {
            let now = Moment {
                waiting_prompts,
                writing: waiting_prompts,
                ..Moment::default()
            };
            for first in [old, preempted] {
                assert!(
                    policy.goes_before_all(&first, &now),
                    "{}: {first:?}",
                    target.name
                );
                assert!(
                    !policy.may_be_passed(&first, &now),
                    "{}: {first:?}, {waiting_prompts} wait",
                    target.name
                );
                let mut line: Vec<_> = (0..32)
                    .map(|i| waits(100 + i, 1 + 700 * ((i * 7) % 32) as u32, i % 5))
                    .collect();
                line.insert(20, first);
                let mut numbers: Vec<_> = line.iter().map(|p| p.arrival).collect();
                if policy.reorders(&now) {
                    policy.slot_order(&now, &mut line);
                    assert_eq!(line[0], first, "{}: {waiting_prompts} wait", target.name);
                }
                let mut after: Vec<_> = line.iter().map(|p| p.arrival).collect();
                numbers.sort_unstable();
                after.sort_unstable();
                assert_eq!(after, numbers, "{}: the order lost somebody", target.name);
            }
            let read = Duration::from_millis(500);
            let over = Moment {
                read,
                answers: 2 * read,
                ..now
            };
            assert!(
                !policy.answers_alone(&over),
                "{}: the answers' turn has no end",
                target.name
            );
        }
        for (writing, waiting_prompts, unread_tokens) in [
            (24, 1, 3_000),
            (24, 8, 3_000),
            (32, 32, 22_400),
            (1, 1, 700),
        ] {
            // Nobody waited while the answers ran, and a prompt comes just now.
            let comes = Moment {
                waiting_prompts,
                writing,
                unread_tokens,
                read: Duration::from_millis(500),
                read_tokens: 4_000,
                answers: Duration::from_millis(1_000),
                ..Moment::default()
            };
            if !["h100-deepseek-v2", "h100-deepseek-v2-drafter"].contains(&target.name) {
                // Their turn of answers counts from the coming of the prompt, so a newcomer waits
                // up to 50 ms where others are read at once. Its end is asked below.
                assert!(!policy.answers_alone(&comes), "{}: {comes:?}", target.name);
            }
            let ends = turn_ends(policy.as_ref(), comes)
                && turn_ends(
                    policy.as_ref(),
                    Moment {
                        answers: Duration::ZERO,
                        ..comes
                    },
                );
            assert!(
                ends,
                "{}: the answers' turn has no end for {comes:?}",
                target.name
            );
            let no_clock = Moment {
                read: Duration::ZERO,
                answers: Duration::ZERO,
                ..comes
            };
            assert!(
                !policy.answers_alone(&no_clock),
                "{}: without a clock nothing would end it",
                target.name
            );
        }
    }
}

/// The targets whose answers sit out every second step while more than so many prompts wait:
/// DeepSeek-V4's on four H100s, by their own policy. The first token of who waits comes sooner by
/// it, and who writes pays with his pace, never with two steps in a row.
const SIT_OUT: ([&str; 2], usize) = (["h100-deepseek4", "h100-deepseek4-drafts"], 4);

/// **And no step holds more than its plan, somebody goes on in each, and none who writes stands
/// still**: 400 steps of 1 to 32 requests a target, by its own policy as it learns the times of its
/// steps, over sizes that every number of answers finds a place in. Who writes on a target of
/// [`SIT_OUT`] has his token at the latest in the step behind the next, and in each while no more
/// prompts wait than it names.
#[test]
fn every_policy_deals_no_step_over_its_plan() {
    let size = |requests, steps| {
        Some(PlanLimits {
            max_requests: requests,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let plans = [
        size(8, 8),
        size(32, 32),
        size(32, 256),
        size(32, 512),
        size(32, 1_024),
        size(32, 2_048),
    ];
    let knobs = Knobs {
        chunk: 2_048,
        page: 16,
        grain: 1,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 1 << 19,
        pages: 1 << 19,
        window: None,
    };
    for (target, mut policy) in policies() {
        let may_sit_out = SIT_OUT.0.contains(&target.name);
        let (mut sat_out, mut sat_out_before) = (0, false);
        let (mut draw, mut beside) = (7u64, 0);
        let mut pick = |n: u64| {
            draw = draw
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            (draw >> 33) % n
        };
        for step in 0..400 {
            let asks: Vec<(u32, u32)> = (0..=pick(32))
                .map(|_| {
                    if pick(3) == 0 {
                        (pick(30_000) as u32, 30_000)
                    } else {
                        (900, 900)
                    }
                })
                .collect();
            let request = |i: usize| {
                asks.get(i)
                    .map_or(RequestAsk::default(), |(at, len)| RequestAsk {
                        runs: true,
                        at: *at,
                        len: *len,
                        ..RequestAsk::default()
                    })
            };
            let dealing = Dealing {
                most_beside_answers: policy.most_beside_answers(),
                long_prompts: policy.long_prompts(),
                ..knobs.into()
            };
            let mut dealt = vec![];
            let next = NextStep {
                requests: asks.len(),
                request: &request,
                plans: &plans,
                dealing,
            };
            let plan = policy
                .deal(&next, &mut dealt)
                .unwrap_or_else(|| panic!("{}, step {step}: no plan", target.name));
            let of = plans[plan as usize].as_ref().expect("a size");
            let (rows, went) = (
                dealt.iter().sum::<u32>(),
                dealt.iter().filter(|n| **n > 0).count() as u64,
            );
            assert!(
                rows > 0 && u64::from(rows) <= of.max_steps && went <= of.max_requests,
                "{}, step {step}: {dealt:?}",
                target.name
            );
            let prompts = asks.iter().filter(|(at, len)| at < len).count();
            let sits_out = may_sit_out && prompts > SIT_OUT.1 && !sat_out_before;
            for ((at, len), n) in asks.iter().zip(&dealt) {
                assert!(
                    *n == 1 || at < len || *n == 0 && sits_out,
                    "{}, step {step}: one who writes got {n}",
                    target.name
                );
            }
            sat_out_before = asks
                .iter()
                .zip(&dealt)
                .any(|((at, len), n)| at >= len && *n == 0);
            sat_out += usize::from(sat_out_before);
            let writes = asks.iter().filter(|(at, len)| at >= len).count();
            beside += usize::from(writes > 0 && rows as usize > writes);
            policy.observe_step_time(of, 2_000 + 150 * of.max_steps, 9_000);
        }
        assert_eq!(
            sat_out > 0,
            may_sit_out,
            "{}: {sat_out} steps left the answers out",
            target.name
        );
        assert!(
            beside > 100,
            "{}: only {beside} steps had both kinds",
            target.name
        );
    }
}

/// **One target alone takes pictures**: the server of every other one refuses a chat with a picture
/// (`a_chat_with_a_picture_is_answered` and `unserved_options_are_refused_by_name` of
/// coral-frontend-openai have both servers). What its frontend sends is what the engine's own
/// reader of the rule takes: the input's name, a picture's shape and bytes, and the words of its
/// places.
#[test]
fn one_target_alone_takes_pictures() -> Result<(), String> {
    let has: Vec<_> = TARGETS
        .iter()
        .filter_map(|t| Some((t.0, t.1, t.0.pictures?)))
        .collect();
    let names: Vec<&str> = has.iter().map(|t| t.0.name).collect();
    assert_eq!(names, [MI210_GEMMA3_PICTURES.name]);
    for (target, text, of) in has {
        let model = target
            .model
            .reference(&mut config(text)?)
            .map_err(|e| format!("{e:?}"))?;
        let words = &model.data.decode[0].attributes;
        let form = of(words).ok_or("its rule names no picture")?;
        let aux_kinds = token_links_exec(words).aux_input_kinds;
        let [kind] = &aux_kinds[..] else {
            return Err(format!("{} kinds of value", aux_kinds.len()));
        };
        let places = kind.places.as_ref().ok_or("a picture without places")?;
        assert_eq!(kind.name, form.input);
        assert_eq!(
            kind.shape,
            [3, form.size.rows as u64, form.size.columns as u64]
        );
        assert!(matches!(kind.codec, TensorCodec::Int(WordKindData::U8)));
        assert_eq!(
            (Some(places.first), places.rows),
            (
                vocab_of(words).map(u64::from),
                form.tokens_per_picture as u64
            )
        );
    }
    Ok(())
}

/// The names of the targets that the sources of `engines` declare: each `pub const X: Application`,
/// with its name on the same line or the next.
fn declared() -> Result<BTreeSet<String>, String> {
    let mut out = BTreeSet::new();
    let entries = |p: &Path| -> Result<Vec<_>, String> {
        let all = std::fs::read_dir(p).map_err(|e| format!("{}: {e}", p.display()))?;
        all.map(|f| f.map(|f| f.path()).map_err(|e| e.to_string()))
            .collect()
    };
    for model in entries(Path::new(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/../../engines"
    )))? {
        // A page may stand beside the folders.
        for card in entries(&model)?.into_iter().filter(|p| p.is_dir()) {
            for file in entries(&card.join("src"))?
                .into_iter()
                .filter(|f| f.extension().is_some_and(|e| e == "rs"))
            {
                out.extend(names_in(
                    &std::fs::read_to_string(&file)
                        .map_err(|e| format!("{}: {e}", file.display()))?,
                )?);
            }
        }
    }
    Ok(out)
}

/// The names of the targets that `source` declares, wherever its lines break.
fn names_in(source: &str) -> Result<Vec<String>, String> {
    let text = source.split_whitespace().collect::<Vec<_>>().join(" ");
    let parts: Vec<&str> = text.split(": Application = ").collect();
    let public = |before: &str| {
        let mut words = before.rsplit(' ').skip(1);
        words
            .next()
            .is_some_and(|w| ["const", "static"].contains(&w))
            && words.next() == Some("pub")
    };
    let name = |w: &[&str]| {
        let name = w[1]
            .strip_prefix("Application { name: \"")
            .and_then(|t| t.split_once("\","));
        let of = || {
            format!(
                "no name behind `{}: Application`",
                w[0].rsplit(' ').next().unwrap_or_default()
            )
        };
        name.map(|(name, _)| name.to_string()).ok_or_else(of)
    };
    parts
        .windows(2)
        .filter(|w| public(w[0]))
        .map(name)
        .collect()
}

/// **Every target is asked.** What `coral serve` lists is among the declared ones. Planted: a
/// target more in a source, and one without a name after it.
#[test]
fn every_target_is_asked() -> Result<(), String> {
    let mut here = BTreeSet::new();
    for (name, _) in PROGRAMS
        .iter()
        .map(|text| rows_of(text))
        .collect::<Result<Vec<_>, _>>()?
        .concat()
    {
        here.insert(name);
    }
    // DeepSeek-V4's two are asked in a file of their own, by the names that its tests give.
    // The name may stand on the line below the call.
    let after_call = include_str!("written_v4.rs").split(">(").skip(1);
    let there = after_call.filter_map(|s| s.trim_start().strip_prefix('"')?.split_once('"'));
    let there: BTreeSet<String> = there.map(|(name, _)| name.to_string()).collect();
    assert!(here.is_disjoint(&there), "one is asked twice");
    let here = &here | &there;
    assert_eq!(
        declared()?,
        here,
        "engines on the left, the rows of the programs on the right: a new target needs one"
    );
    for served in coral_cli::SERVED {
        assert!(
            here.contains(served.name()),
            "{} is served and not asked",
            served.name()
        );
    }
    let named: BTreeSet<String> = TARGETS.iter().map(|(t, _)| t.name.to_string()).collect();
    assert_eq!(named, here, "the list of `as_started` on the left");
    let more = "pub const MORE: Application = Application {\n    name: \"more\",\n";
    assert_eq!(names_in(more)?, ["more"]);
    let short = "pub const MORE: Application = Application { name: \"more\", ..H100 };\n";
    assert_eq!(names_in(short)?, ["more"]);
    let broken = "pub const MORE: Application =\n    Application { name: \"more\", ..H100 };\npub const\n    LAST: Application = Application {\n    name:\n        \"last\",\n";
    assert_eq!(names_in(broken)?, ["more", "last"]);
    assert_eq!(
        names_in("const OWN: Application = Application { name: \"own\", ..H100 };\n")?,
        Vec::<String>::new()
    );
    assert!(names_in("pub const MORE: Application = Application { ..H100 };\n").is_err());
    assert!(names_in("pub const MORE: Application = Application {\n    ..H100\n").is_err());
    assert_eq!(
        rows_of("asked! {\n    TARGETS;\n    a: \"one\", 2, X;\n}\n")?,
        [("one".to_string(), 2)]
    );
    assert!(
        rows_of("asked! {\n    TARGETS;\n    a: \"one\",\n    2, X;\n}\n").is_err(),
        "a row over two lines"
    );
    Ok(())
}
