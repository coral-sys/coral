//! **A kernel of Llama's attention is right wherever its rule says so**
//! (`coral_plan_schema::family`), also where the card takes another: with it alone at a step size,
//! the plan verifier takes the plan, and every fact that its contract asks of the step's words
//! follows from how a step is written (`written::block::open_written`). Of each kernel of the
//! attention that a server of Llama has, over one layer of the model.
//!
//! The control: the MI210's split pair counts a request for each row. In a plan for 32 requests
//! with 512 rows it would read the starts and lengths of 512, and the plan verifier refuses that.
use crate::written::opened;
use coral_kernel_h100::catalog::catalog_for;
use coral_kernel_h100::places as on_h100;
use coral_llama31_mi210::kernels::{ONE_GPU, TWO_GPUS};
use coral_test_plans::libraries::LmLibrary;
use coral_model_llama31::Llama31;
use coral_planner_lm::plan::PlanRole;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::family::{KernelChoice, KernelApplicability};
use coral_plan_schema::kernel::{
    BatchBucketListWire, KernelCatalogWire, KernelEntryWire, BatchBucketWire,
};
use coral_test_plans::h100::{cut, plans_of, IN_PARTS, PAGES};
use coral_test_plans::llama::{catalog as mi210, placement, plans_of_text};
use coral_test_plans::read::{self, ReadPlans};
use coral_test_plans::config;

/// The kernels that `coral serve h100` makes its plans from, at [`H100_SIZES`].
fn h100() -> KernelCatalogWire {
    catalog_for(
        1,
        KernelChoice {
            classes: &H100_SIZES,
            preferences: IN_PARTS,
        },
    )
}

/// The step sizes that they are asked at, more than the server has: a token of each request,
/// prompts of up to 32 requests, and prompts of one.
#[rustfmt::skip]
const H100_SIZES: [BatchBucketWire; 27] = [
    size(1, 1), size(2, 2), size(4, 4), size(8, 8), size(12, 12), size(16, 16), size(24, 24), size(32, 32),
    size(32, 64), size(32, 128), size(32, 256), size(32, 512), size(32, 640), size(32, 768), size(32, 944),
    size(32, 1280), size(32, 1536), size(32, 1872), size(32, 2048),
    size(1, 512), size(1, 640), size(1, 768), size(1, 944), size(1, 1280), size(1, 1536), size(1, 1872), size(1, 2048),
];

const fn size(requests: u64, rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests,
        tokens: rows,
    }
}

/// A kernel of a family on a card, and the step sizes that the family answers for.
struct FamilyOnCard {
    card: &'static str,
    gpus: u64,
    rules: KernelApplicability,
    sizes: Vec<BatchBucketWire>,
    entry: KernelEntryWire,
}

impl FamilyOnCard {
    /// Whether the family's rule says that it is right at the step size `at`.
    fn is_right(&self, at: BatchBucketWire) -> bool {
        self.sizes.contains(&at) && self.rules.is_supported(at)
    }

    /// Whether the card's server takes it at a step size with prompts, where no two kernels of one
    /// name are right.
    fn runs(&self, at: BatchBucketWire) -> bool {
        let list = if self.card == "h100" { h100() } else { mi210() };
        let its = |e: &KernelEntryWire| {
            (&e.id, &e.covers.parts) == (&self.entry.id, &self.entry.covers.parts)
        };
        self.is_right(at)
            && list
                .entries
                .iter()
                .any(|e| its(e) && e.covers.buckets.contains(&at))
    }
}

/// Every kernel of the attention that a server of Llama has, on the MI210 with one GPU and with two
/// and on one H100.
fn kernels() -> Result<Vec<FamilyOnCard>, String> {
    let mut all: Vec<FamilyOnCard> = ONE_GPU
        .alternatives()?
        .into_iter()
        .chain(TWO_GPUS.alternatives()?)
        .map(|k| FamilyOnCard {
            card: "mi210",
            gpus: k.gpus,
            rules: k.rules,
            sizes: k.sizes,
            entry: k.entry,
        })
        .collect();
    let entries = h100().entries;
    for rules in &on_h100::ONE_GPU_ATTENTION.kernels {
        let mut own = entries
            .iter()
            .filter(|e| e.id == format!("coral.h100/{}", rules.name));
        let (Some(entry), None) = (own.next(), own.next()) else {
            return Err(format!("{}: not one entry", rules.name));
        };
        let sizes = H100_SIZES.to_vec();
        all.push(FamilyOnCard {
            card: "h100",
            gpus: 1,
            rules: *rules,
            sizes,
            entry: entry.clone(),
        });
    }
    Ok(all)
}

/// The kernels that stand beside `k`, itself too: those of its card on as many GPUs.
fn beside<'a>(
    k: &'a FamilyOnCard,
    all: &'a [FamilyOnCard],
) -> impl Iterator<Item = &'a FamilyOnCard> {
    all.iter().filter(|x| (x.card, x.gpus) == (k.card, k.gpus))
}

/// The step sizes of the plans that `k` can stand in.
fn sizes(k: &FamilyOnCard, all: &[FamilyOnCard]) -> Vec<BatchBucketWire> {
    let mut out: Vec<BatchBucketWire> = vec![];
    for at in beside(k, all).flat_map(|x| &x.sizes) {
        if !out.contains(at) {
            out.push(*at);
        }
    }
    out
}

/// The plans of one layer at the step size `at`, with `k` as the only kernel of the attention
/// there. Beside a step in which every row gives a word stands one with prompts, on the kernel that
/// the card takes: only a plan that gathers its words tells verified startup which parameter counts
/// them, and every server has one.
fn with(k: &FamilyOnCard, all: &[FamilyOnCard], at: BatchBucketWire) -> Result<ReadPlans, String> {
    let mut list: KernelCatalogWire = if k.card == "h100" { h100() } else { mi210() };
    let prompts = sizes(k, all)
        .into_iter()
        .find(|s| at.requests == at.tokens && s.requests < s.tokens);
    list.batch_buckets = vec![BatchBucketListWire {
        devices: k.gpus,
        buckets: [at].into_iter().chain(prompts).collect(),
    }];
    // One contract can be there twice, at other sizes, and two can have one name.
    let is_one = |e: &KernelEntryWire| {
        beside(k, all).any(|x| (&x.entry.id, &x.entry.covers.parts) == (&e.id, &e.covers.parts))
    };
    let before = list.entries.len();
    list.entries.retain(|e| !is_one(e));
    let (gone, stood) = (before - list.entries.len(), beside(k, all).count());
    if gone != stood {
        return Err(format!("{gone} entries for {stood} kernels"));
    }
    let mut put = |of: &FamilyOnCard, at| {
        let mut entry = of.entry.clone();
        entry.covers.buckets = vec![at];
        list.entries.push(entry);
    };
    put(k, at);
    if let Some(s) = prompts {
        put(
            beside(k, all)
                .find(|x| x.runs(s))
                .ok_or("no kernel for the prompts")?,
            s,
        );
    }
    let text = cut(1)?;
    if k.card == "h100" {
        return plans_of(&text, &list, PAGES);
    }
    plans_of_text(&text, &list, &placement(k.gpus)).map(ReadPlans::from)
}

/// What is wrong with kernel `k` at the step size `at`, if anything: that there is no plan, the
/// plan verifier's refusal, or the fact of the step's words that nothing gives.
fn wrong(k: &FamilyOnCard, all: &[FamilyOnCard], at: BatchBucketWire) -> Option<String> {
    let asked = || {
        let p = with(k, all, at).map_err(|why| format!("no plan: {why}"))?;
        let model = read::model(&Llama31, config(&cut(1)?)?)?;
        verify_plan::<LmLibrary>(&model, &p.deployment)
            .map_err(|why| format!("the plan verifier: {why:?}"))?;
        let q = p
            .plans
            .iter()
            .position(|o| o.role == PlanRole::Serving(at))
            .ok_or("no plan of the size")?;
        let written = opened(&p.deployment, q)
            .map_err(|why| format!("no startup: {why}"))?
            .1;
        written
            .map(|_| ())
            .map_err(|why| format!("the step's words: {why:?}"))
    };
    asked().err()
}

/// Each `(kernel, size)` of `ask`, with what is wrong there. The sizes are asked side by side.
fn asked(
    ask: impl Fn(&FamilyOnCard, BatchBucketWire) -> bool,
) -> Result<Vec<(String, Option<String>)>, String> {
    let kernels = kernels()?;
    let mut all = vec![];
    for k in &kernels {
        all.extend(
            sizes(k, &kernels)
                .into_iter()
                .filter(|at| ask(k, *at))
                .map(|at| (k, at)),
        );
    }
    let at_once = std::thread::available_parallelism()
        .map_or(1, usize::from)
        .min(6);
    std::thread::scope(|s| {
        let part = |n: usize| all.iter().skip(n).step_by(at_once);
        let one = |(k, at): &(&FamilyOnCard, BatchBucketWire)| {
            let name = k.rules.name;
            let of = format!(
                "{} on {}: {name} at {} requests, {} rows",
                k.card, k.gpus, at.requests, at.tokens
            );
            (of, wrong(k, &kernels, *at))
        };
        let parts: Vec<_> = (0..at_once)
            .map(|n| s.spawn(move || part(n).map(one).collect::<Vec<_>>()))
            .collect();
        parts
            .into_iter()
            .map(|t| t.join().map_err(|_| "a plan's check panicked".to_string()))
            .collect::<Result<Vec<_>, _>>()
    })
    .map(|parts| parts.concat())
}

#[test]
fn each_kernel_is_right_where_its_rule_says_so() -> Result<(), String> {
    let all = asked(FamilyOnCard::is_right)?;
    let not_taken = asked_and_not_taken()?;
    println!(
        "{} plans, {not_taken} of them with a kernel that the card does not take there",
        all.len()
    );
    let wrong: Vec<String> = all
        .iter()
        .filter_map(|(of, why)| why.as_ref().map(|w| format!("{of}: {w}")))
        .collect();
    // Written out: a rule that says less than before is no silent change.
    assert_eq!((all.len(), not_taken), (445, 354));
    assert!(
        wrong.is_empty(),
        "{} of {} are wrong:\n{}",
        wrong.len(),
        all.len(),
        wrong.join("\n")
    );
    Ok(())
}

/// How many of them the card does not take, as it takes one at each step size: without one the test
/// would say nothing beside the served plans.
fn asked_and_not_taken() -> Result<usize, String> {
    let all = kernels()?;
    let asked: usize = all
        .iter()
        .map(|k| k.sizes.iter().filter(|at| k.is_right(**at)).count())
        .sum();
    let plans = |gpus, card| {
        all.iter()
            .find(|k| (k.gpus, k.card) == (gpus, card))
            .map_or(0, |k| sizes(k, &all).len())
    };
    Ok(asked - plans(1, "mi210") - plans(2, "mi210") - plans(1, "h100"))
}

#[test]
fn the_split_pair_is_not_right_where_a_request_has_several_rows() -> Result<(), String> {
    let all = asked(|k, at| {
        // Not the pair for several rows, whose rule says that it is right there.
        k.entry.id.contains("/vua_decode")
            && !k.rules.is_supported(at)
            && (at.requests, at.tokens) == (32, 512)
    })?;
    assert_eq!(all.len(), 5, "the pairs of one GPU and of two");
    for (of, why) in all {
        println!("{of}: {why:?}");
        let past = "the plan verifier: Failed { rule: Contract, cause: \"an access may leave the buffer it names\"";
        assert!(why.is_some_and(|w| w.starts_with(past)), "{of}");
    }
    Ok(())
}

/// A kernel of the other card in the place of one's own is no kernel for the step: the plan builder
/// finds none, whatever its rule says.
#[test]
fn the_other_cards_kernel_is_none_for_a_step() -> Result<(), String> {
    let at = BatchBucketWire {
        requests: 32,
        tokens: 512,
    };
    let mut all = h100();
    all.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: vec![at],
    }];
    let (own, other) = (
        "coral.h100/fa3_prepare_varlen_w2",
        "coral.mi210/uattn_bf16_qh32_kvh8_d128_p16_r32",
    );
    assert!(
        plans_of(&cut(1)?, &all, PAGES).is_ok(),
        "with its own there is a plan"
    );
    let place = all
        .entries
        .iter()
        .position(|e| e.id == own)
        .ok_or("no entry of the card's own")?;
    let mut mine = mi210()
        .entries
        .into_iter()
        .find(|e| e.id == other)
        .ok_or("no entry of the other card")?;
    mine.covers.buckets = vec![at];
    // The operation is the same one: only the card tells the two apart.
    assert_eq!(mine.covers.ops, all.entries[place].covers.ops);
    all.entries[place] = mine;
    let why = plans_of(&cut(1)?, &all, PAGES).err().unwrap_or_default();
    println!("{}", why.chars().take(300).collect::<String>());
    assert!(
        why.contains("Uncovered") && why.contains("coral/attention"),
        "{why}"
    );
    // It is the card that is refused: with that word alone changed, the same entry is taken for the
    // step.
    all.entries[place].covers.target = coral_kernel_h100::catalog::TARGET.to_string();
    let why = plans_of(&cut(1)?, &all, PAGES).err().unwrap_or_default();
    assert!(!why.contains("Uncovered"), "{why}");
    Ok(())
}
