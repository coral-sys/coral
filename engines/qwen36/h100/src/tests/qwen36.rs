//! Qwen3.6-35B-A3B on one H100: its settings, and starts that are refused for what is missing or
//! for what the target does not serve.
use super::*;
use coral_h100_starts::{is_refused_by_what_it_lacks, missing, model, root, start, Needed};
use coral_server_scheduling_policy::{pick, check_limits, Knobs, Req};
use coral_planner_lm::plan::{on_one_gpu, PlanOut, PlanRole};
use coral_qwen36_h100_kernels::bf16::catalog_for;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::PromptForm;
use coral_server_startup::{Application, BootConfig, Options, WorldConfig};
use coral_server_worker::wire::PlanLimits;

/// The published settings of Qwen3.6-35B-A3B that Coral reads (`std/models/configs/README.md`).
const PUBLISHED: &[u8] =
    include_bytes!("../../../../../std/models/configs/qwen36_35b_a3b.config.json");
/// The target itself, except that it reports eight GPUs without looking.
const NO_GPU: Application = Application {
    card: finds_eight(CARD),
    ..H100_QWEN36
};

/// **A start that is not for tests goes on to the card's files** and meets no stand-in, and so does
/// one with one page less in the pool.
#[test]
fn a_plain_start_gets_to_the_files_with_any_number_of_pages() -> std::io::Result<()> {
    let root = root("qwen36-plain");
    let none = root.join("none").display().to_string();
    for more in [&[][..], &["--pages", "4735"]] {
        let said = start(&NO_GPU, &root, PUBLISHED, more)?;
        let last = said.lines().last().unwrap_or_default();
        assert!(
            last.starts_with(&format!("coral serve h100-qwen36: refused: {none}/")),
            "{said}"
        );
        assert!(!said.contains("stand-in"), "{said}");
    }
    std::fs::remove_dir_all(&root)
}

#[test]
fn no_kernel_is_missing() -> Result<(), String> {
    assert_eq!(missing(&H100_QWEN36, PUBLISHED, None)?, []);
    Ok(())
}

/// Planted: without the head's products each of the seven classes lacks one piece of work, a matrix
/// product, and a start stops at the first. That product comes after the gather of the rows that
/// give a token, which the classes with one row per request do not have. So its position differs
/// between classes, and counting by the steps of all classes together would name another piece.
#[test]
fn a_kernel_that_goes_is_named_in_its_class() -> std::io::Result<()> {
    fn without_the_head() -> KernelCatalogWire {
        let mut catalog = (H100_QWEN36.catalog)();
        catalog.entries.retain(|e| !e.id.contains("lt_q36_head"));
        catalog
    }
    const PLANTED: Application = Application {
        name: "h100-planted",
        catalog: without_the_head,
        stand_ins: &["a row of this test"],
        ..NO_GPU
    };
    let missing = missing(&PLANTED, PUBLISHED, None).map_err(std::io::Error::other)?;
    let what: Vec<_> = missing
        .iter()
        .map(|(class, _, what, _)| (*class, what.as_str()))
        .collect();
    assert_eq!(
        what,
        [0, 1, 2, 3, 4, 5, 6].map(|class| (class, "coral/matmul")),
        "{missing:?}"
    );
    is_refused_by_what_it_lacks(&PLANTED, PUBLISHED, None)
}

/// **A step size for which the card has no kernel is refused by that size.** Planted: one of 1,024
/// rows, between the target's two for prompts.
#[test]
fn a_size_without_a_kernel_is_refused_by_its_name() -> std::io::Result<()> {
    const BETWEEN: [BatchBucketWire; 2] = [
        BatchBucketWire {
            requests: 1,
            tokens: 1,
        },
        BatchBucketWire {
            requests: 32,
            tokens: 1_024,
        },
    ];
    const PLANTED: Application = Application {
        catalog: || catalog_for(&BETWEEN),
        ..NO_GPU
    };
    let root = root("qwen36-between");
    let said = start(&PLANTED, &root, PUBLISHED, &[FLAG])?;
    std::fs::remove_dir_all(&root)?;
    let last = said.lines().last().unwrap_or_default();
    for part in [
        "refused: plan builder: Select { class: 1, at: ",
        "Uncovered(",
        "tokens: 1024",
    ] {
        assert!(last.contains(part), "no {part}: {last}");
    }
    Ok(())
}

/// For each serving plan, in the order of the classes, how many units compute the shared expert
/// together with the routed ones, and how many compute it alone.
fn folded_and_apart(catalog: &KernelCatalogWire) -> Result<Vec<(usize, usize)>, String> {
    let options = Options::default();
    let sizing = H100_QWEN36.sizing(PUBLISHED, &options, None)?;
    let (at, _) = sizing.placed()?;
    let plans = on_one_gpu(sizing.source, &sizing.model, catalog, &at)?;
    let count = |p: &PlanOut, name: &str| p.kernels.iter().filter(|k| k.contains(name)).count();
    let serving = plans
        .plans
        .iter()
        .filter(|p| matches!(p.role, PlanRole::Serving(_)));
    Ok(serving
        .map(|p| (count(p, "moe_pick9"), count(p, "lt_q36_shared_gu")))
        .collect())
}

/// **Each of the 40 layers computes the shared expert together with the routed ones in every
/// step.** Planted: without the kernel for both, as if a fault in its text had left it out of the
/// catalog, no plan of 32 rows is built.
#[test]
fn the_shared_expert_is_folded_in_every_step() -> Result<(), String> {
    let mut catalog = (H100_QWEN36.catalog)();
    assert_eq!(folded_and_apart(&catalog)?, [(40, 0); 7]);
    catalog.entries.retain(|e| !e.id.contains("moe_pick9"));
    assert!(
        folded_and_apart(&catalog).is_err(),
        "the experts apart have no entry at 32 rows"
    );
    Ok(())
}

/// **What the target does not serve is refused by name**: a second GPU, more pages than the target
/// allows, a checkpoint of Llama, and an FP8 checkpoint of the model itself. With the prefix cache
/// on or off the start gets past that option.
#[test]
fn what_it_does_not_serve_is_refused_by_name() -> std::io::Result<()> {
    let root = root("qwen36-refused");
    let fp8 = String::from_utf8_lossy(PUBLISHED).replacen(
        '{',
        r#"{"quantization_config": {"quant_method": "fp8"},"#,
        1,
    );
    for (config, more, why) in [
        (PUBLISHED, &["--gpus", "0,1"][..], "--gpus 0,1: the H100 target serves on one GPU"),
        (PUBLISHED, &["--pages", "4737"], "--pages 4737: 1 to 4736"),
        (LLAMA, &[], "config.json describes a model of the kind `llama`, and `coral serve h100-qwen36` serves Qwen3.6"),
        (
            fp8.as_bytes(),
            &[],
            "config.json: the weights are quantized (`fp8`), and `coral serve h100-qwen36` has no kernels for that",
        ),
    ] {
        let said = start(&NO_GPU, &root, config, &[more, &[FLAG]].concat())?;
        assert!(said.ends_with(&format!("coral serve h100-qwen36: refused: {why}\n")), "{why}: {said}");
    }
    for how in ["on", "off"] {
        let said = start(&NO_GPU, &root, PUBLISHED, &["--prefix-cache", how, FLAG])?;
        assert!(!said.contains("--prefix-cache"), "{said}");
    }
    std::fs::remove_dir_all(&root)
}

/// **The target's classes take a prompt by pieces that end where a page does, beside 32 running
/// requests**, and a piece fills the widest step. Planted: without the two
/// wide classes the scheduler refuses the pieces, since no class takes the 64 rows of a page.
/// **One running request takes the step of one row**, two take that of two, and so on: the smallest
/// that holds them. Planted: without the class of one row one request takes the step of two.
#[test]
fn its_classes_take_a_prompt_by_pieces() -> Result<(), String> {
    const DECODE_SIZES: [(u64, u64); 5] = [(1, 1), (2, 2), (4, 4), (8, 8), (32, 32)];
    let want = [&DECODE_SIZES[..], &[(32, 512), (32, 2_048)]].concat();
    takes_pieces(&H100_QWEN36, &want)
}

fn takes_pieces(target: &Application, want: &[(u64, u64)]) -> Result<(), String> {
    let (m, world) = (model(target, PUBLISHED)?, target.config.world);
    assert_eq!(
        (m.prompt, world.max_in_flight_batches),
        (PromptForm::Pieces, 1)
    );
    let classes = (target.catalog)()
        .classes_on(world.ranks as u64)
        .map(<[_]>::to_vec)
        .unwrap_or_default();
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
    let options = Options::default();
    let of_start = target.sizing(PUBLISHED, &options, None)?.placed()?.0;
    let pages = u32::try_from(of_start.pages[0]).unwrap_or(0);
    let of = |chunk, grain| Knobs {
        chunk,
        page: 64,
        grain,
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 262_144,
        pages,
        window: None,
    };
    let of_each: Vec<_> = classes.iter().map(|c| (c.requests, c.tokens)).collect();
    assert_eq!(of_each, want);
    assert_eq!(check_limits(&sizes, 32, of(2_048, 64)), Ok(()));
    let why = "no class takes 64 input steps in a batch of more than 0 requests";
    assert_eq!(
        check_limits(&sizes[..5], 32, of(2_048, 64)),
        Err(why.to_string())
    );

    let running = |n: u32| -> Vec<Req> {
        (0..n)
            .map(|row| {
                Req {
                    len: 5,
                    taken: 5,
                    ..Req::new(u64::from(row) + 1, 5, 0)
                }
                .at(row)
            })
            .collect()
    };
    let taken =
        |n, sizes: &[_]| pick(&running(n), sizes, of(2_048, 64)).map(|c| (c.plan, c.parts.len()));
    let of_running = [1, 2, 3, 8, 9, 32].map(|n| taken(n, &sizes));
    assert_eq!(
        of_running,
        [(0, 1), (1, 2), (2, 3), (3, 8), (4, 9), (4, 32)].map(Some)
    );
    assert_eq!(
        taken(1, &sizes[1..]),
        Some((0, 1)),
        "the step of two rows, now the first"
    );
    Ok(())
}

/// **The weights, the states and a page take the bytes that were counted by hand from the published
/// sizes**, and the pages hold one request of the whole context but not two. The next test shows
/// with the real plans that all of it fits beside the values of the widest step.
#[test]
fn the_pages_are_counted_from_the_sizes() -> Result<(), String> {
    let (m, world) = (model(&H100_QWEN36, PUBLISHED)?, H100_QWEN36.config.world);
    let need = Needed::of(&H100_QWEN36, &m);
    assert_eq!(
        (need.weights, need.recurrent_states, need.page),
        (69_354_775_808, 7_275_970_560, 1_310_720)
    );
    let (whole, pages) = (
        m.max_context_tokens / world.page_rows,
        world.max_pages.unwrap_or(0),
    );
    assert!(
        (whole..2 * whole).contains(&pages),
        "{whole} pages a request, {pages} in all"
    );
    Ok(())
}

/// **A start for tests builds the real plans, and they fit the card**: the model's 40 layers in all
/// seven classes over the H100's kernels, with all of the target's pages. The start is refused at
/// the first of the card's files, since none is there. Control: with 4,900 pages the plans still
/// fit, and with one more they are refused by the bytes that they need.
#[test]
fn a_start_for_tests_builds_plans_that_fit() -> std::io::Result<()> {
    const fn with(max_pages: u64) -> WorldConfig {
        WorldConfig {
            max_pages: Some(max_pages),
            ..H100_QWEN36.config.world
        }
    }
    const MOST: BootConfig = BootConfig {
        world: with(4_900),
        ..H100_QWEN36.config
    };
    const OVER: BootConfig = BootConfig {
        world: with(4_901),
        ..H100_QWEN36.config
    };
    let root = root("qwen36-plans");
    let none = root.join("none").display().to_string();
    for (config, pages, fits) in [
        (H100_QWEN36.config, 4_736, true),
        (MOST, 4_900, true),
        (OVER, 4_901, false),
    ] {
        let said = start(&Application { config, ..NO_GPU }, &root, PUBLISHED, &[FLAG])?;
        assert!(
            said.contains(&format!(" plans for 1 GPUs, {pages} pages of 64 rows\n")),
            "{said}"
        );
        assert!(
            !said.contains("dearest fact"),
            "a plan that serves evaluates no fact on a step: {said}"
        );
        let kept = coral_qwen36_defaults::RECURRENT_STATES - 2 - 32;
        assert!(
            said.contains(&format!(
                ": the prefix cache can keep {kept} recurrent states beside 32 requests, "
            )),
            "{said}"
        );
        let last = said.lines().last().unwrap_or_default();
        said.lines()
            .filter(|l| l.contains("device memory planned"))
            .for_each(|l| println!("Qwen3.6, {pages} pages: {l}"));
        let why = if fits {
            format!("refused: {none}/")
        } else {
            "refused: the plans need ".to_string()
        };
        assert!(last.contains(&why), "{pages}: {last}");
    }
    std::fs::remove_dir_all(&root)
}
