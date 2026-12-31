//! DeepSeek-V2-Lite on one H100: its numbers, and starts that are refused by what is missing.
use super::*;
use coral_h100_starts::{is_refused_by_what_it_lacks, missing, model, root, start, Needed};
use coral_server_scheduling_policy::{check_limits, Knobs};
use coral_kernel_h100::catalog::by_vocab::vocab_102400;
use coral_model_deepseek2::graph::SHARED_HALVES;
use coral_model_deepseek2::DeepSeekModel;
use coral_plan_schema::family::KernelChoice;
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::PromptForm;
use coral_server_startup::Application;
use coral_server_worker::wire::PlanLimits;

/// The published settings of DeepSeek-V2-Lite that Coral reads (`std/models/configs/README.md`).
const LITE: &[u8] =
    include_bytes!("../../../../../std/models/configs/deepseek_v2_lite.config.json");
/// The pages of six requests of the model's whole context.
const SIX_WHOLE_REQUESTS: u64 = 61_440;
/// The target itself, except that it reports eight GPUs without looking.
const NO_GPU: Application = Application {
    card: finds_eight(CARD),
    ..H100_DEEPSEEK
};

/// **A start that is not for tests meets no stand-in**: it builds the plans and goes on to the
/// card's files, none of which is there. So does a start with one page less in the pool: there is
/// no list of approved plans, and only the contracts are checked.
#[test]
fn a_plain_start_gets_to_the_files_with_any_number_of_pages() -> std::io::Result<()> {
    let root = root("deepseek-plain");
    let files = format!(
        "coral serve h100-deepseek-v2: refused: {}/",
        root.join("none").display()
    );
    for more in [&[][..], &["--pages", "61439"]] {
        let said = start(&NO_GPU, &root, LITE, more)?;
        assert!(!said.contains("stand-in"), "{said}");
        assert!(
            said.lines().last().unwrap_or_default().starts_with(&files),
            "{said}"
        );
    }
    std::fs::remove_dir_all(&root)
}

/// The shared experts, which the target's plans cut into two halves.
fn shared_experts() -> Result<Vec<NodeIxWire>, String> {
    DeepSeekModel::shared_experts(
        read_config(LITE).map_err(|e| format!("byte {}: {}", e.at, e.what))?,
    )
}

#[test]
fn no_kernel_is_missing() -> Result<(), String> {
    let halves = shared_experts()?;
    assert_eq!(
        missing(&H100_DEEPSEEK, LITE, Some((&SHARED_HALVES, &halves)))?,
        []
    );
    Ok(())
}

/// Planted: without the head's products every class lacks one piece of work, a matrix product, and
/// a start stops at the first.
#[test]
fn a_kernel_that_goes_is_named_in_its_class() -> std::io::Result<()> {
    fn without_the_head() -> KernelCatalogWire {
        let mut catalog = (H100_DEEPSEEK.catalog)();
        catalog.entries.retain(|e| !e.id.contains("lt_dsv2_head"));
        catalog
    }
    const PLANTED: Application = Application {
        name: "h100-deepseek-planted",
        catalog: without_the_head,
        stand_ins: &["a row of this test"],
        ..NO_GPU
    };
    let halves = shared_experts().map_err(std::io::Error::other)?;
    let halves = Some((&SHARED_HALVES[..], &halves[..]));
    let missing = missing(&PLANTED, LITE, halves).map_err(std::io::Error::other)?;
    let what: Vec<_> = missing
        .iter()
        .map(|(class, _, what, _)| (*class, what.as_str()))
        .collect();
    assert_eq!(
        what,
        (0..24)
            .map(|class| (class, "coral/matmul"))
            .collect::<Vec<_>>(),
        "{missing:?}"
    );
    is_refused_by_what_it_lacks(&PLANTED, LITE, halves)
}

/// **A step size at which the card has no kernel is refused by that size**: planted, one of 640
/// rows between two that it has.
#[test]
fn a_size_without_a_kernel_is_refused_by_its_name() -> std::io::Result<()> {
    const BETWEEN: [BatchBucketWire; 2] = [
        BatchBucketWire {
            requests: 1,
            tokens: 1,
        },
        BatchBucketWire {
            requests: 32,
            tokens: 640,
        },
    ];
    const PLANTED: Application = Application {
        catalog: || {
            vocab_102400::catalog_for(vocab_102400::checked(KernelChoice {
                classes: &BETWEEN,
                preferences: &[],
            }))
        },
        ..NO_GPU
    };
    let root = root("deepseek-between");
    let said = start(&PLANTED, &root, LITE, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let last = said.lines().last().unwrap_or_default();
    for part in [
        "refused: plan builder: Select { class: 1, at: ",
        "Uncovered(",
        "tokens: 640",
    ] {
        assert!(last.contains(part), "no {part}: {last}");
    }
    Ok(())
}

/// **A checkpoint of Llama is refused by its kind.** Control:
/// `a_plain_start_gets_to_the_files_with_any_number_of_pages`, with the model's own. That Llama's
/// server refuses this model's checkpoint is tested in `engines/llama31/h100`.
#[test]
fn a_checkpoint_of_the_other_model_is_refused_by_its_kind() -> std::io::Result<()> {
    let root = root("deepseek-kinds");
    let said = start(&NO_GPU, &root, LLAMA, &[FLAG])?;
    let why = "describes a model of the kind `llama`, and `coral serve h100-deepseek-v2` serves DeepSeek-V2\n";
    assert!(
        said.ends_with(&format!(
            "coral serve h100-deepseek-v2: refused: config.json {why}"
        )),
        "{said}"
    );
    std::fs::remove_dir_all(&root)
}

/// A second GPU is refused.
#[test]
fn two_gpus_are_refused() -> std::io::Result<()> {
    let root = root("deepseek-limits");
    let said = start(&NO_GPU, &root, LITE, &["--gpus", "0,1", FLAG])?;
    let why = "--gpus 0,1: the H100 target serves on one GPU";
    assert!(
        said.ends_with(&format!("coral serve h100-deepseek-v2: refused: {why}\n")),
        "{said}"
    );
    std::fs::remove_dir_all(&root)
}

/// **The start counts its pages**, as many as its plans leave room for on the card: at the least
/// six requests of the model's whole context. Its plans run what those over 61,440 pages do, which
/// were compared on a card. Planted: the operator asks for one page more, and the plans' bytes
/// refuse it.
#[test]
fn the_start_counts_its_pages_and_one_more_does_not_fit() -> std::io::Result<()> {
    let root = root("deepseek-pages");
    let said = start(&NO_GPU, &root, LITE, &[FLAG])?;
    let counted = said
        .lines()
        .find_map(|l| l.split_once("nobody said a number of pages: "))
        .and_then(|(_, after)| after.split(' ').next()?.parse::<u64>().ok())
        .ok_or_else(|| std::io::Error::other(format!("no count: {said}")))?;
    println!("DeepSeek: {counted} pages");
    assert!(counted >= SIX_WHOLE_REQUESTS, "{said}");
    let more = (counted + 1).to_string();
    let said = start(&NO_GPU, &root, LITE, &["--pages", &more, FLAG])?;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.contains("refused: the plans need ")
            && last.contains(" bytes of device memory, over 83373"),
        "{last}"
    );
    // What the plans run is one for every number of pages, by the digest that a start says.
    let runs = |pages: &str| -> std::io::Result<String> {
        let said = start(&NO_GPU, &root, LITE, &["--pages", pages, FLAG])?;
        let set = said.lines().find(|l| l.contains("step set of 24 sizes"));
        Ok(set.unwrap_or_default().to_string())
    };
    let set = runs(&counted.to_string())?;
    assert!(set.contains("SHA-256 "), "{said}");
    assert_eq!(set, runs("61440")?);
    std::fs::remove_dir_all(&root)
}

/// **The target's classes take a prompt by pieces that end where a page does, beside 32 running
/// requests.** Planted: with only the classes that have one row for each request the scheduler
/// refuses the pieces, since none of these has a table of picks.
#[test]
fn its_classes_take_a_prompt_by_pieces() -> std::io::Result<()> {
    const ASKS: Application = Application {
        plans: |_, m, _, _, _| Err(format!("{:?}", m.prompt)),
        ..NO_GPU
    };
    let root = root("deepseek-words");
    let said = start(&ASKS, &root, LITE, &[FLAG])?;
    assert!(
        said.ends_with(&format!("refused: {:?}\n", PromptForm::Pieces)),
        "{said}"
    );
    let classes = (H100_DEEPSEEK.catalog)()
        .classes_on(1)
        .map(<[_]>::to_vec)
        .unwrap_or_default();
    let of_each: Vec<_> = classes.iter().map(|c| (c.requests, c.tokens)).collect();
    // A step of `n` rows with draft tokens is for up to `n - 1` requests, and from 48 rows on
    // for 32.
    let small = [
        (1, 1),
        (1, 2),
        (2, 2),
        (3, 3),
        (3, 4),
        (7, 8),
        (8, 8),
        (15, 16),
        (16, 16),
        (23, 24),
        (24, 24),
    ];
    let more = [(31, 32), (32, 32), (32, 48), (32, 64), (32, 96), (32, 128)];
    assert_eq!(
        of_each,
        [
            &small[..],
            &more,
            &[
                (32, 256),
                (32, 512),
                (32, 1_024),
                (32, 2_048),
                (32, 4_096),
                (32, 8_192),
                (32, 16_384)
            ]
        ]
        .concat()
    );
    let sizes: Vec<_> = classes
        .iter()
        .map(|c| {
            Some(PlanLimits {
                max_requests: c.requests,
                max_steps: c.tokens,
                takes_silent_steps: c.tokens > c.requests,
                max_proposed_tokens: 0,
                takes_prompts: true,
                takes_answers: true,
            })
        })
        .collect();
    let a_row_each: Vec<_> = sizes
        .iter()
        .filter(|s| s.is_some_and(|s| s.max_requests == s.max_steps))
        .copied()
        .collect();
    let pages = u32::try_from(SIX_WHOLE_REQUESTS).unwrap_or(0);
    let knobs = Knobs {
        chunk: 16_384,
        page: 16,
        grain: 16,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 163_840,
        pages,
        window: None,
    };
    assert_eq!(check_limits(&sizes, 32, knobs), Ok(()));
    let why = "no class takes 16 input steps in a batch of more than 0 requests";
    assert_eq!(check_limits(&a_row_each, 32, knobs), Err(why.to_string()));
    std::fs::remove_dir_all(&root)
}

/// **Beside the weights and the values of a step six requests of the model's whole context have
/// room, and half as much again.** Control: the most pages that the limit has room for fit, and one
/// more does not.
#[test]
fn the_pages_are_counted_from_the_sizes() -> Result<(), String> {
    let (m, world) = (model(&H100_DEEPSEEK, LITE)?, H100_DEEPSEEK.config.world);
    let need = Needed::of(&H100_DEEPSEEK, &m);
    println!(
        "DeepSeek: values of a step {}, room for {} pages",
        need.values,
        need.most()
    );
    assert_eq!(
        (need.weights, need.recurrent_states, need.page),
        (31_412_968_576, 0, 497_664)
    );
    assert_eq!(world.max_pages, None);
    assert_eq!(
        SIX_WHOLE_REQUESTS,
        6 * m.max_context_tokens / world.page_rows
    );
    assert!(SIX_WHOLE_REQUESTS * 3 / 2 <= need.most());
    assert!(need.fits(need.most()) && !need.fits(need.most() + 1));
    Ok(())
}
