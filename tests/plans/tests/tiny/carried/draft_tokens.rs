//! How many draft tokens a row may have in a plan, and how many outputs of a request it has room
//! for: as many as the states allow that its facts say it keeps after a row. No plan may say more,
//! and its kernels have to hold them.
use super::*;
use coral_planner_lm::plan::halves::{plans_on_gpus_with_steps_kept, Parallelism};
use coral_planner_lm::plan::check_draft_tokens;
use coral_test_plans::start::sizes;
use coral_test_plans::tiny::paged::{build_for_rule, build_paged};

/// 4 requests with up to 4 rows each.
pub(super) const WIDE: BatchBucketWire = BatchBucketWire {
    requests: 4,
    tokens: 4 * kernel::KEPT,
};

/// The plans of the tiny model for `classes` with the rule [`KEEPS`], the state's kernel made by
/// `build`.
pub(super) fn wide(classes: &[BatchBucketWire], build: Build) -> Plans {
    let (m, _) = model(false).expect("a model");
    plans_on_gpus_with_steps_kept(
        &m,
        &Parallelism::ONE,
        &with(classes, build),
        &placement(),
        KEEPS,
    )
    .expect("plans")
}

/// **The outputs that a plan has room for go with the states that it keeps**: one a request where
/// the last state alone is kept, four where each is; and no kernel has to hold more. A prompt goes
/// in token by token here, so both classes have a table of picks.
#[test]
fn a_plan_has_as_many_outputs_a_request_as_it_may_have_steps_that_count() {
    let (m, _) = model(false).expect("a model");
    let m = TokenModel {
        prompt: PromptForm::OneToken,
        ..m
    };
    let most = |build: Build| {
        let p = plans_on_gpus_with_steps_kept(
            &m,
            &Parallelism::ONE,
            &with(&[WIDE], build),
            &placement(),
            KEEPS,
        )
        .expect("plans");
        assert!(p.plans[0].has_pick_table);
        p.deployment.plans[0].frame.params[3]
    };
    assert_eq!(
        (most(kernel::build), most(kernel::each_row)),
        ((0, 4), (0, 16))
    );
}

/// The CPU's kernels after the table of picks: each with the role of its first buffer that is
/// counted by the picks.
const AFTER_PICKS: [(&str, &str, Build); 3] = [
    ("coral.cpu/gather-rows-f32", "out", |n| {
        one_each(n, "coral.cpu/gather-rows-f32")
    }),
    ("coral.cpu/matmul-emitting-f32", "x", |n| {
        one_each(n, "coral.cpu/matmul-emitting-f32")
    }),
    ("coral.cpu/sample-emitting-f32", "logits", |n| {
        one_each(n, "coral.cpu/sample-emitting-f32")
    }),
];

/// Kernel `id` with room for one word a request, whatever the need says.
fn one_each(need: &NeedWire<'_>, id: &str) -> Result<BuiltWire, &'static str> {
    let all = kernels(&[WIDE]);
    let own = all
        .entries
        .iter()
        .find(|e| e.id == id)
        .ok_or("no such kernel")?;
    own.build.of(&NeedWire {
        max_picked_tokens: need.bucket.requests,
        ..need.clone()
    })
}

/// **Planted**: each kernel after the table in turn was captured for one word a request, in a plan
/// whose record may give four. The builder refuses it by its name, also where the kernel that reads
/// its result has room for all, so that the buffer between them is long enough. Where the last
/// state alone is kept, one word a request is all that a record gives, and the same kernel is
/// right.
#[test]
fn a_kernel_with_room_for_too_few_tokens_is_refused_by_name() {
    let (m, _) = model(false).expect("a model");
    let m = TokenModel {
        prompt: PromptForm::OneToken,
        ..m
    };
    let why = |build: Build, planted: Option<(&str, Build)>| {
        let mut all = with(&[WIDE], build);
        if let Some((id, small)) = planted {
            all.entries
                .iter_mut()
                .filter(|e| e.id == id)
                .for_each(|e| e.build = coral_plan_schema::kernel::KernelBuild::Whole(small));
        }
        plans_on_gpus_with_steps_kept(&m, &Parallelism::ONE, &all, &placement(), KEEPS).err()
    };
    assert_eq!(why(kernel::each_row, None), None);
    for (id, role, small) in AFTER_PICKS {
        assert_eq!(why(kernel::build, Some((id, small))), None, "{id}");
        let few = BuildError::KernelCapacityTooSmall {
            entry: id.to_string(),
            role: role.to_string(),
            holds: 4,
            most: 16,
        };
        assert_eq!(why(kernel::each_row, Some((id, small))), Some(few), "{id}");
    }
}

fn says(p: &Plans) -> Vec<u64> {
    p.plans
        .iter()
        .filter(|o| matches!(o.role, PlanRole::Serving(_)))
        .map(|o| o.draft_tokens)
        .collect()
}

/// The rule is the same in all of them, and the kernel's contract makes the difference: a state
/// after every row takes three draft tokens, and the one after the last row takes none.
#[test]
fn a_plan_takes_as_many_draft_tokens_as_it_keeps_states_for() {
    assert_eq!(says(&wide(&[WIDE], kernel::each_row)), [3]);
    assert_eq!(
        says(&wide(&[CLASSES[0], PIECES, WIDE], kernel::build)),
        [0; 3]
    );
    let paged = build_paged().expect("plans").built;
    assert!(
        says(&paged).iter().all(|n| *n == 0),
        "a rule of one step takes no draft token: {:?}",
        says(&paged)
    );
}

/// **Planted**: a plan that keeps the state after the last row alone says three. The start refuses
/// it, so no draft token is sent to it. A plan that serves no request says one.
#[test]
fn a_plan_that_says_more_draft_tokens_than_it_keeps_states_for_is_refused_at_the_start() {
    let mut p = wide(&[WIDE], kernel::build);
    assert!(sizes(&p).is_ok());
    p.plans[0].draft_tokens = 3;
    assert_eq!(
        sizes(&p).err(),
        Some(BuildError::DraftTokens {
            plan: 0,
            says: 3,
            most: 0
        })
    );
    let mut p = wide(&[WIDE], kernel::each_row);
    assert!(sizes(&p).is_ok());
    let load = p
        .plans
        .iter()
        .position(|o| o.role == PlanRole::Load)
        .expect("a load plan");
    p.plans[load].draft_tokens = 1;
    assert_eq!(
        sizes(&p).err(),
        Some(BuildError::DraftTokens {
            plan: load,
            says: 1,
            most: 0
        })
    );
}

/// **Planted**: a plan without a state that was built for one output a request says three draft
/// tokens. A row with three gives four outputs, and one request alone would still fit, so the start
/// says it and not the first record of several. Built for a rule of four steps the same class has
/// the room.
#[test]
fn a_plan_that_says_more_draft_tokens_than_it_has_outputs_for_is_refused_at_the_start() {
    let mut p = build_paged().expect("plans").built;
    assert!(sizes(&p).is_ok());
    p.plans[0].draft_tokens = 1;
    assert_eq!(
        sizes(&p).err(),
        Some(BuildError::DraftTokens {
            plan: 0,
            says: 1,
            most: 0
        })
    );
    let p = build_for_rule(2, KEEPS.width).expect("plans");
    assert_eq!(says(&p)[0], 3);
    assert!(sizes(&p).is_ok());
}

/// A plan that keeps four states says three. **Planted** in what it says of the third one: the fact
/// is gone, it speaks of the row behind, it finds the row by the next request's token, it leaves
/// some requests out, it is of another store. Then the first two are left, and with them one draft
/// token.
#[test]
fn a_state_that_the_facts_do_not_say_is_not_counted() {
    let (_, state) = model(false).expect("a model");
    let why = |plant: &dyn Fn(&mut Vec<AssertWire>, usize)| {
        let mut p = wide(&[WIDE], kernel::each_row);
        let exit = &mut p.deployment.plans[0].exit;
        let third = |a: &AssertWire| matches!(a, AssertWire::Stores { target, .. } if target.node.base == state && target.index.linear.constant == 2);
        let at = exit.iter().position(third).expect("the third state");
        plant(exit, at);
        check_draft_tokens(&p.deployment.plans, &p.plans).err()
    };
    assert_eq!(why(&|_, _| {}), None);
    let on = |change: fn(&mut ViewWire, &mut TargetWire)| {
        why(&|exit, at| {
            let AssertWire::Stores { view, target } = &mut exit[at] else {
                panic!("no value")
            };
            change(view, target);
        })
    };
    let left = Some(BuildError::DraftTokens {
        plan: 0,
        says: 3,
        most: 1,
    });
    assert_eq!(why(&|exit, at| drop(exit.remove(at))), left, "gone");
    assert_eq!(
        on(|_, t| t.index.linear.constant += 1),
        left,
        "the row behind"
    );
    assert_eq!(
        on(|_, t| t.index.words[0].1.index.constant += 1),
        left,
        "the next request"
    );
    assert_eq!(
        on(|v, _| v.guards[0].linear.constant -= 1),
        left,
        "fewer requests"
    );
    assert_eq!(on(|v, _| v.cells[0].buffer.0 += 1), left, "another store");
}

/// **The builder of this model's plans, with its state and its network, takes one card**: none and
/// two are refused by their number before the catalog is asked. Control: one goes on to the
/// catalog, which has no list.
#[test]
fn tokens_are_drafted_on_one_card_alone() {
    let both = coral_test_plans::tiny::carried_drafter::both().expect("a model with a network");
    let why = |n: u64| {
        let at = Placement {
            devices: (1..=n).collect(),
            ..placement()
        };
        both.plans_at(&KernelCatalogWire::default(), &[1], KEEPS.width, &at)
            .err()
    };
    for given in [0, 2] {
        assert_eq!(
            why(given),
            Some(BuildError::OtherCards {
                given: given as usize,
                serves: vec![1]
            })
        );
    }
    assert!(matches!(
        why(1),
        Some(BuildError::NoClasses { devices: 1, .. })
    ));
}
