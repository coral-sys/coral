//! **A batch over groups of rows** (`RowListsWire`), through the scheduler: a prompt that would
//! need one group more than its plan has waits for the next batch, in whole or in part, and nobody
//! waits for ever.
use crate::batch_scheduler_tests::{ask, knobs, Run};
use crate::fake::{Asked, Fake};
use crate::{BatchScheduler, Clients};
use coral_runtime_requests::{PlanLimits, RowListsWire};
use coral_server_scheduling_policy::active_requests::groups_needed;
use coral_server_scheduling_policy::Knobs;

const GROUPS: RowListsWire = RowListsWire {
    groups: 6,
    rows: 256,
    small: 1,
    small_requests: 32,
};

/// Plans of 32 and of 1,024 rows for 32 requests, the second with `groups`, and these requests. A
/// piece of a prompt may end behind any token.
fn run(groups: Option<RowListsWire>, asked: &[Asked]) -> Run {
    let of = |steps| {
        Some(PlanLimits {
            max_requests: 32,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: 0,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let k = Knobs {
        chunk: 1_024,
        grain: 1,
        places: 1 << 16,
        ..knobs(1 << 16)
    };
    let t = BatchScheduler::new(vec![of(32), of(1_024)], k, 32).expect("the plans take prompts");
    let s = Fake::new(k.pages);
    s.lock().row_lists = vec![None, groups];
    asked.iter().for_each(|a| drop(s.put(*a)));
    Run {
        s,
        t,
        clients: Clients::default(),
        served: vec![],
    }
}

/// The rows of each request in each batch, and the groups that the batch needs.
fn batches(r: &Run) -> Vec<(Vec<u32>, u32)> {
    let world = r.s.lock();
    let rows = world
        .sent_batches
        .iter()
        .map(|b| b.iter().map(|x| x.tokens));
    rows.map(|b| {
        (
            b.clone().collect(),
            b.map(|n| groups_needed(&GROUPS, n)).sum(),
        )
    })
    .collect()
}

/// Eight prompts of 40 tokens fit into 1,024 rows. Six go, and two in the next batch, beside a row
/// for each answer that has begun.
#[test]
fn a_seventh_group_goes_with_the_next_batch() {
    let mut r = run(Some(GROUPS), &[ask(40, 3); 8]);
    r.finish();
    let all = batches(&r);
    println!("BATCHES {all:?}");
    assert_eq!(all[0], (vec![40; 6], 6));
    let mut second = all[1].0.clone();
    second.sort_unstable();
    assert_eq!((second, all[1].1), (vec![1, 1, 1, 1, 1, 1, 40, 40], 2));
}

/// A prompt that fills the step has its four groups and is not cut.
#[test]
fn a_prompt_of_a_whole_step_goes_in_at_once() {
    let mut r = run(Some(GROUPS), &[ask(1_024, 2)]);
    r.finish();
    assert_eq!(batches(&r)[0], (vec![1_024], 4));
}

/// The lengths of 64 prompts, from 1 to some 1,600 tokens.
fn many() -> Vec<Asked> {
    let len = |i: u32| 1 + (i * i * 37 + i * 101) % [30, 400, 1_600][i as usize % 3];
    (0..64).map(|i| ask(len(i), 1 + i % 7)).collect()
}

/// **64 requests in 32 slots, with pieces of every length**: no batch needs a seventh group, each
/// batch with a prompt reads some of the one that is first, and all have their answers.
#[test]
fn many_pieces_keep_to_the_groups_and_all_end() {
    let mut r = run(Some(GROUPS), &many());
    r.finish();
    assert_eq!(r.unserved(), 0);
    let all = batches(&r);
    let most = all.iter().map(|b| b.1).max();
    println!("MANY {} batches, at most {most:?} groups", all.len());
    assert_eq!(most, Some(6), "the load comes to the limit and not over it");
    assert!(all.iter().all(|b| b.0.iter().sum::<u32>() > 0));
}

/// Planted: the same requests with a scheduler that knows no groups, and with one that is told one
/// place too many. Each asks for more than the tables of such a step have places for, which the
/// session refuses (`table-checks`, `a_step_of_v4_with_a_seventh_group_is_refused`).
#[test]
fn a_scheduler_that_is_told_wrong_asks_for_more_groups() {
    let one_more = RowListsWire {
        groups: GROUPS.groups + 1,
        ..GROUPS
    };
    for told in [None, Some(one_more)] {
        let mut r = run(told, &many());
        r.finish();
        let all = batches(&r);
        let over = all.iter().filter(|b| b.1 > GROUPS.groups).count();
        let world = r.s.lock();
        let sent = world.sent_batches.iter().zip(&all);
        for (batch, (_, needs)) in sent.filter(|(_, b)| b.1 > GROUPS.groups) {
            let requests: Vec<_> = batch.iter().map(|x| (x.from, x.tokens)).collect();
            println!("PLANTED {needs} groups, (steps before, rows) of each request: {requests:?}");
        }
        println!(
            "PLANTED {over} of {} batches need over six groups",
            all.len()
        );
        assert!(over > 0, "{told:?}");
    }
}

/// Whether a session that says these lists of its plans of 32 and of 1,024 rows is taken as it is
/// opened, before any request.
fn opened(of: Vec<Option<RowListsWire>>, drafts: u64) -> Result<(), String> {
    let mut r = run(None, &[]);
    r.s.lock().row_lists = of;
    let plan = |steps, drafts| {
        Some(PlanLimits {
            max_requests: 32,
            max_steps: steps,
            takes_silent_steps: true,
            max_proposed_tokens: drafts,
            takes_prompts: true,
            takes_answers: true,
        })
    };
    let plans = vec![plan(32, 0), plan(1_024, drafts)];
    let t = BatchScheduler::new(plans, knobs(1 << 16), 32)?;
    t.opened(&mut r.s).map(drop)
}

/// **A session is refused as it is opened if nobody can go by its lists**, by the plan's number. A
/// session that says none, or fewer than it has plans, is taken.
#[test]
fn lists_that_nobody_can_go_by_are_refused_at_the_start() {
    assert_eq!(opened(vec![], 0), Ok(()));
    assert_eq!(opened(vec![None], 0), Ok(()));
    assert_eq!(opened(vec![None, Some(GROUPS)], 0), Ok(()));
    let few = RowListsWire {
        groups: 3,
        ..GROUPS
    };
    let why = opened(vec![None, Some(few)], 0).expect_err("768 of 1,024 rows");
    println!("FEW {why}");
    assert!(why.starts_with("plan 1: "), "{why}");
    let why = opened(vec![None, Some(GROUPS)], 3).expect_err("draft tokens");
    println!("DRAFTS {why}");
    assert!(why.contains("draft tokens"), "{why}");
}
