//! **A server whose model keeps a state and with a draft model of its own, on the CPU**
//! ([`coral_test_plans::tiny::carried_drafter`]). A rejected draft token must leave no trace in the
//! state: the request goes on from the one after its last right token. Each client hears the tokens
//! of a separate program, and each draft token is that program's, as [`crate::drafter_serves`] asks
//! of the model without a state.
//!
//! **A test run, not verified**: the declarations of its kernels are made up, and so is the kernel
//! that keeps the state.
use crate::carried::program::{catalog, table, OneTooFar};
use crate::drafter::{drafts_from, told_behind};
use crate::drafter_serves::{all, by_the_last_word, go_round, Arrival, Network, Small, LARGE};
use crate::reference::{greedy_after, rows_with_convolution, Row};
use crate::wide_rule::Wide;
use crate::written;
use coral_simulated_driver::device::KernelTable;
use coral_test_plans::libraries::LmCodecs;
use coral_planner_lm::plan::{BuildError, PlanOut, PlanRole, Plans};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::model::ModelWire;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::tiny::carried_drafter::{both, Both};
use coral_test_plans::tiny::drafter::PASSES;
use coral_test_plans::tiny::{StoredTensor, CLIENTS};
use std::collections::BTreeSet;
use std::num::NonZeroU64;

/// The tensors of the model without the convolution's, which stands after them.
const MODEL: usize = 22;

impl Small for Both {
    fn plans(&self, classes: &[BatchBucketWire], after: &[u64], width: NonZeroU64) -> Plans {
        Both::plans(self, &catalog(classes), after, width, None).expect("plans")
    }
    fn data(&self) -> ModelWire {
        self.model.reference.data.clone()
    }
    fn stored(&self) -> Vec<StoredTensor> {
        both().expect("the model").stored
    }
    fn table(&self) -> fn() -> KernelTable {
        table
    }
    fn tokens(&self, prompt: &[u32], n: usize) -> Vec<u32> {
        let all = numbers(&self.stored);
        greedy_after(&all[..MODEL], &all[MODEL], prompt, n)
            .into_iter()
            .map(|w| w.0)
            .collect()
    }
    fn sure(&self, all: &[Row], tokens: &[u32]) -> Vec<u32> {
        let hidden = rows_with_convolution(&all[..MODEL], &all[MODEL], &tokens[..tokens.len() - 1]);
        drafts_from(
            &all[..MODEL],
            &all[MODEL + 1..],
            told_behind(tokens),
            hidden,
        )
    }
}

fn numbers(stored: &[StoredTensor]) -> Vec<Row> {
    stored
        .iter()
        .map(|t| t.values.iter().map(|x| f64::from(*x)).collect())
        .collect()
}

fn model() -> Both {
    both().expect("the model and its network")
}

/// The class of prompts keeps the state after a request's last row, and the other one that after
/// each.
const CLASSES: &[(BatchBucketWire, u64, u64)] = &[
    (LARGE, 1, 0),
    (
        BatchBucketWire {
            requests: 4,
            tokens: 16,
        },
        PASSES,
        3,
    ),
];
/// The network as its numbers are, seldom right.
const SELDOM: Network = Network {
    change: |_| {},
    classes: CLASSES,
    full: 0,
};
/// One that goes by the last token alone, often right.
const OFTEN: Network = Network {
    change: often,
    classes: CLASSES,
    full: 0,
};
/// The numbers of its word norm, which were searched for.
const NORM: [i16; 16] = [
    6, -11, 33, -37, -48, -45, -7, -11, -25, 20, -17, 6, -41, 23, 2, 38,
];

/// **A region's mark, whether the plans say its values, is held against whose region it is**: the
/// network's region marked as said, or a region of the model or of its state marked as unsaid, is
/// refused by the region. Else a layer that no plan speaks of would pass for a network's piece, and
/// a chat would come back without it.
#[test]
fn a_region_with_the_wrong_mark_is_refused() {
    let sizes: Vec<_> = CLASSES.iter().map(|c| c.0).collect();
    let marked = |region: Option<usize>| {
        let mut m = model();
        region
            .into_iter()
            .for_each(|r| m.model.regions[r].has_stated_values ^= true);
        Both::plans(&m, &catalog(&sizes), &[1, 0], NonZeroU64::MIN, None).map(|p| p.unstated)
    };
    let regions = model().model.regions;
    let network = regions
        .iter()
        .position(|r| !r.has_stated_values)
        .expect("the network's region");
    assert_eq!(marked(None).ok(), Some(vec![network as u64]));
    for (region, r) in regions.iter().enumerate() {
        let said = BuildError::Stated {
            region: region as u64,
            stated: !r.has_stated_values,
        };
        assert_eq!(marked(Some(region)).err(), Some(said));
    }
}

/// **The start refuses a plan that takes prompts with no pass after it**: what the network keeps of
/// those words would stay unwritten, so nobody could draft from them.
#[test]
fn a_plan_for_prompts_without_a_pass_is_refused_at_the_start() {
    let (m, sizes) = (model(), CLASSES.iter().map(|c| c.0).collect::<Vec<_>>());
    let of = |after: [u64; 2]| {
        let mut p = Small::plans(&m, &sizes, &after, NonZeroU64::MIN);
        (p.plans[0].takes_prompts, p.plans[1].takes_prompts) = (true, false);
        coral_test_plans::start::drafter(&p).map(|d| d.is_some())
    };
    assert_eq!(of([1, PASSES]), Ok(true));
    let why = of([0, PASSES]).expect_err("no pass behind the plan for prompts");
    assert!(
        why.starts_with("plan 0, ")
            && why.contains("takes prompts, and no plan of one pass drafts behind it"),
        "{why}"
    );
    // A plan that is to draft there and has neither a pass nor a table is refused too.
    let mut p = Small::plans(&m, &sizes, &[1, PASSES], NonZeroU64::MIN);
    let one = |o: &&mut PlanOut| matches!(&o.role, PlanRole::Proposes { passes, .. } if passes.len() == 1);
    let drafting_plan = p
        .plans
        .iter_mut()
        .find(one)
        .expect("the plan behind the prompts");
    let PlanRole::Proposes { passes, .. } = &mut drafting_plan.role else {
        unreachable!("it proposes tokens")
    };
    passes.clear();
    drafting_plan.staged.clear();
    let why = coral_test_plans::start::drafter(&p).expect_err("no pass");
    assert!(why.ends_with("and has no pass"), "{why}");
}

/// **Both plans are written in place by the writer's theorem** (`written::block::open_written`):
/// the one for prompts, and the one whose requests keep a state behind each draft token.
#[test]
fn both_plans_are_written_in_place() -> Result<(), String> {
    let (m, sizes) = (model(), CLASSES.iter().map(|c| c.0).collect::<Vec<_>>());
    let p = ReadPlans::from(Small::plans(
        &m,
        &sizes,
        &[1, PASSES],
        NonZeroU64::new(1 + PASSES).ok_or("no step")?,
    ));
    let (opened, mut why) = written::all_by::<Wide, LmCodecs>(&p)?;
    why.extend(written::without_columns_by::<Wide, LmCodecs>(&p)?);
    assert!(why.is_empty(), "{} open:\n{}", opened.len(), why.join("\n"));
    assert_eq!(opened.len(), CLASSES.len());
    Ok(())
}

/// The network's tensors, so that it goes by the last token alone and is often right.
pub(crate) fn often(all: &mut [StoredTensor]) {
    by_the_last_word(all, &NORM);
}

/// One client alone, by prompts of 13, 5, 3 and 40 tokens.
#[test]
fn a_client_alone_hears_its_words_whatever_is_drafted() {
    for prompt in [3, 0, 2, 7] {
        for net in [&SELDOM, &OFTEN] {
            go_round(&model(), net, &all([(prompt, 0)]));
        }
    }
}

/// Side by side: right draft tokens are kept, wrong ones change no token.
#[test]
fn clients_side_by_side_hear_their_words_whatever_is_drafted() {
    let four = all([(0, 0), (2, 0), (3, 2), (7, 5)]);
    go_round(&model(), &SELDOM, &four);
    // Of several lengths: how many draft tokens a row has goes by where a page and the answer end.
    let kept = [20, 19, 18]
        .map(|tokens| go_round(&model(), &OFTEN, &four.map(|c| Arrival { tokens, ..c })));
    let stayed = |n: usize| kept.iter().map(|k| k[n]).sum::<usize>();
    assert!(
        (0..=3).all(|n| stayed(n) > 0),
        "how often none, one, two and three stayed: {kept:?}"
    );
}

/// Eight requests go through the class that keeps the last state alone, and through the other one
/// once four are left: a request goes on from a state that either has left.
#[test]
fn requests_go_from_one_class_to_the_other() {
    let eight = all([
        (0, 0),
        (2, 0),
        (3, 0),
        (7, 1),
        (0, 3),
        (2, 4),
        (3, 5),
        (7, 6),
    ]);
    for net in [&SELDOM, &OFTEN] {
        go_round(&model(), net, &eight);
    }
}

/// The separate program is sure of its words: each leads the next best by more than any rounding of
/// the kernels.
#[test]
fn each_token_of_the_separate_program_has_its_lead() {
    let all = numbers(&model().stored);
    let mut heard = BTreeSet::new();
    for prompt in [0, 2, 3, 7] {
        for (token, lead) in greedy_after(&all[..MODEL], &all[MODEL], CLIENTS[prompt].prompt, 20) {
            assert!(lead > 0.02, "prompt {prompt}: {token} leads by {lead}");
            heard.insert(token);
        }
    }
    assert!(heard.len() > 12, "{heard:?}");
}

/// Planted: the state after a row is the one after the next row, so a rejected draft token stays in
/// it. A client hears another token.
#[test]
#[should_panic(expected = "each client's words and its end")]
fn a_rejected_draft_that_stays_in_the_state_is_heard() {
    let _far = OneTooFar::plant();
    go_round(&model(), &OFTEN, &all([(0, 0), (2, 0), (3, 2), (7, 5)]));
}
