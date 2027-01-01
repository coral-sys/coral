//! What a step of the run costs its host, by hand: `cargo test --release -p
//! coral-runtime-session-tables --lib -- --ignored --nocapture what_a_step_of_the_run_costs`.
#![allow(clippy::unwrap_used, reason = "a trial that cannot set up fails")]
use super::*;
use coral_collections::ragged::Ragged;
use coral_spec::model::value::{TensorCodec, WordKindData};
use std::hint::black_box;
use std::time::Instant;

fn schema() -> StepSchema {
    StepSchema {
        rule: RuleStages {
            stage: 0,
            input_stage: 2,
            first_stage: 3,
            input_first: true,
            fed: true,
            across: 0,
            within: 0,
            feed: None,
        },
        edges: vec![StepEdge {
            id: 0,
            chains: true,
            kept: false,
        }],
        input: 0,
        chain: 0,
        windows: Vec::new(),
        load_edge: 9,
        load_stage: 1,
        input_form: StepInputForm {
            codec: TensorCodec::Int(WordKindData::U32),
            shape: Vec::new(),
            width: 4,
        },
        values: Vec::new(),
        numbers: crate::lineage::keys::ledger_for_kinds(&[], 0),
    }
}

/// A run with `users` requests, each with its prompt of one token taken in, and the steps that took
/// them in.
fn today(users: usize) -> (Lineage, Vec<StepHandle>) {
    let mut s = Lineage::open(schema(), 1);
    let at = (0..users)
        .map(|q| {
            let r = s
                .register(
                    ReqId(q as u64),
                    vec![7, 0, 0, 0],
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                    Ghost::assume_new(),
                )
                .ok()
                .unwrap();
            let l = StepsToLink {
                parents: &[(0, &[&r])],
                take: LinkInputs::Input {
                    root: &r,
                    lo: 0,
                    hi: 1,
                },
                marks: &[],
            };
            s.link(&l).pop().unwrap()
        })
        .collect();
    (s, at)
}

/// 2,000 steps of one token for each request, with 4 MB of other memory walked before each step.
/// Returns the nanoseconds of steps 500 to 2,000, linking and dropping together.
fn times(s: &mut Lineage, mut at: Vec<StepHandle>) -> Vec<u64> {
    let users = at.len();
    let far = vec![1u8; 4 << 20];
    let (mut k, mut took) = (0u64, Vec::new());
    for step in 0..2_000u32 {
        k += far.iter().step_by(64).map(|x| u64::from(*x)).sum::<u64>();
        let token_id = step.to_le_bytes();
        let take = || LinkInputs::Fed {
            token_count: 1,
            token_id: FedToken::Known(&token_id),
        };
        let t0 = Instant::now();
        let mut o: Ragged<StepHandle> = Ragged::with_capacity(users, users);
        for t in &at {
            s.link_into(
                &StepsToLink {
                    parents: &[(0, &[t])],
                    take: take(),
                    marks: &[],
                },
                &mut o,
            );
        }
        for (i, t) in at.iter_mut().enumerate() {
            let y = &o.row(i)[0];
            let y = StepHandle {
                session: y.session,
                slot: y.slot,
                generation: y.generation,
            };
            assert!(s.forget_live_step(std::mem::replace(t, y)).is_ok());
        }
        let ns = t0.elapsed().as_nanos() as u64;
        if step >= 500 {
            took.push(ns);
        }
    }
    black_box(k);
    took
}

#[test]
#[ignore = "a timing, run by name"]
fn what_a_step_of_the_run_costs() {
    for users in [1usize, 8, 32] {
        let mut t = Vec::new();
        for _ in 0..10 {
            let (mut s, at) = today(users);
            t.extend(times(&mut s, at));
        }
        t.sort_unstable();
        let m = t.iter().sum::<u64>() / t.len() as u64;
        println!(
            "RUN {users} users | ns a step: median {}, mean {m}, p99 {}",
            t[t.len() / 2],
            t[t.len() * 99 / 100]
        );
    }
}

/// The schema with an edge over which a step takes its token on the device.
fn fed_schema() -> StepSchema {
    let mut s = schema();
    s.rule.feed = Some(DeviceFeed {
        at: 1,
        filler: vec![0; 4],
    });
    s.edges.push(StepEdge {
        id: 2,
        chains: false,
        kept: false,
    });
    s
}

/// **What it costs that each request's step learns the token that it took on the device**, once a
/// step of all of them: 2,000 steps of `users` requests, each behind a prompt of `prompt` tokens.
/// Only the calls of [`Lineage::learn`] are timed.
fn learns(users: usize, prompt: usize) -> Vec<u64> {
    let mut s = Lineage::open(fed_schema(), 1);
    let input: Vec<u8> = (0..prompt as u32)
        .flat_map(|w| (w % 1000).to_le_bytes())
        .collect();
    let roots: Vec<StepHandle> = (0..users)
        .map(|q| {
            s.register(
                ReqId(q as u64),
                input.clone(),
                Ghost::assume_new(),
                Ghost::assume_new(),
                Ghost::assume_new(),
            )
            .ok()
            .unwrap()
        })
        .collect();
    let mut at: Vec<StepHandle> = roots
        .iter()
        .map(|r| {
            let l = StepsToLink {
                parents: &[(0, &[r]), (2, &[r])],
                take: LinkInputs::Input {
                    root: r,
                    lo: 0,
                    hi: prompt as u32,
                },
                marks: &[],
            };
            s.link(&l).pop().unwrap()
        })
        .collect();
    let far = vec![1u8; 4 << 20];
    let (mut k, mut took) = (0u64, Vec::new());
    for step in 0..2_000u32 {
        let next: Vec<StepHandle> = at
            .iter()
            .map(|t| {
                let n = s.step_number(t).unwrap();
                let l = StepsToLink {
                    parents: &[(0, &[t]), (2, &[t])],
                    take: LinkInputs::Fed {
                        token_count: 1,
                        token_id: FedToken::FromStep(n),
                    },
                    marks: &[],
                };
                s.link(&l).pop().unwrap()
            })
            .collect();
        s.outputs_read(Ghost::assume_new());
        k += far.iter().step_by(64).map(|x| u64::from(*x)).sum::<u64>();
        let token_id = (step % 1000).to_le_bytes();
        let t0 = Instant::now();
        for (t, before) in next.iter().zip(&at) {
            assert!(s.learn(t, before, &token_id).is_ok());
        }
        let ns = t0.elapsed().as_nanos() as u64;
        if step >= 500 {
            took.push(ns);
        }
        for old in std::mem::replace(&mut at, next) {
            assert!(s.forget_live_step(old).is_ok());
        }
    }
    black_box(k);
    took
}

#[test]
#[ignore = "a timing, run by name"]
fn what_learning_a_token_costs() {
    for (users, prompt) in [(32usize, 128usize), (256, 128), (256, 4096)] {
        let mut t = learns(users, prompt);
        t.sort_unstable();
        println!(
            "LEARN {users} users, prompt {prompt} | ns for all of a step: median {}, p99 {}",
            t[t.len() / 2],
            t[t.len() * 99 / 100]
        );
    }
}
