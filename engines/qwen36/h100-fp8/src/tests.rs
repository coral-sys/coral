//! Starts of `coral serve h100-qwen36-fp8` and of its form with draft tokens on a host without a
//! GPU, up to their real plans; and that the lists of files are this target's own.
use super::*;
use coral_qwen36_h100::H100_QWEN36;
use crate::policy::Fp8DraftsPolicy;
use coral_server_startup::policy::{
    ArrivalOrder, CachedTokens, Moment, SchedulingPolicy, UnreadTokens, WaitingPrompt,
};
use coral_server_startup::Listed;
use std::time::Duration;
use coral_model_qwen36::with_drafter::WithDrafter;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::token_step::{CheckpointTensor, Fp8WeightCopy, TokenFamily};

/// The flag of a build for tests. This crate's tests have it: `dev-dependencies` in Cargo.toml
/// turns its feature on.
const FLAG: &str = "--unverified-test-build";
/// The published configuration of the FP8 checkpoint.
const FP8: &[u8] = include_bytes!("../../../../std/models/configs/qwen36_35b_a3b_fp8.config.json");
/// The published configuration of the 16-bit checkpoint, which the BF16 target serves.
const BF16: &[u8] = include_bytes!("../../../../std/models/configs/qwen36_35b_a3b.config.json");
/// The target itself, except that it reports eight GPUs without looking and 1 TiB of host memory,
/// whatever this machine has.
const NO_LOOK: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 8, all: 8 }),
        host_memory: || Some(1 << 40),
        ..CARD
    },
    ..H100_QWEN36_FP8
};

/// What `coral serve` prints for the target, with a checkpoint of `config` and the arguments
/// `more`. The start must end in a refusal. None of the target's files is there.
fn start(name: &str, config: &[u8], more: &[&str]) -> std::io::Result<String> {
    start_of(&NO_LOOK, name, config, more)
}

/// The same for `target`, another form of the target.
fn start_of(
    target: &Application,
    name: &str,
    config: &[u8],
    more: &[&str],
) -> std::io::Result<String> {
    let root = std::env::temp_dir().join(format!(
        "coral-qwen36-h100-fp8-{name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("config.json"), config)?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("config.json", (CARD.root.file_digest)(config))]),
    )?;
    let [at, none] = [root.clone(), root.join("none")].map(|p| p.display().to_string());
    let mut words = vec!["serve", target.name, &at, "127.0.0.1:0"];
    for option in ["--kernels", "--objects", "--cuda", "--lt-root"] {
        words.extend([option, &none]);
    }
    words.extend(more);
    let args: Vec<String> = words.into_iter().map(str::to_string).collect();
    let mut out = vec![];
    let run = if more.contains(&FLAG) {
        coral_server_command::run
    } else {
        coral_server_command::run_without_flag
    };
    assert_eq!(
        run(&args, &[target], &mut out)?,
        coral_server_command::REFUSED
    );
    std::fs::remove_dir_all(&root)?;
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// **A start that is not for tests goes on to the card's files** and meets no stand-in. So does a
/// start with one page less in the pool: there is no list of approved plans, and only the contracts
/// are checked.
#[test]
fn a_plain_start_gets_to_the_files_with_any_number_of_pages() -> std::io::Result<()> {
    let less = (H100_QWEN36_FP8.config.world.max_pages.unwrap_or(0) - 1).to_string();
    for (name, more) in [
        ("plain", &[][..]),
        ("plain-less", &["--pages", less.as_str()]),
    ] {
        let said = start(name, FP8, more)?;
        let last = said.lines().last().unwrap_or_default();
        let files = format!("-{name}-{}/none/", std::process::id());
        assert!(
            last.starts_with("coral serve h100-qwen36-fp8: refused: ") && last.contains(&files),
            "{said}"
        );
        assert!(!said.contains("stand-in"), "{said}");
    }
    Ok(())
}

/// **What the target does not serve is refused by name**: a second GPU, and more pages than the
/// target allows. With the prefix cache on or off the start gets past that option.
#[test]
fn what_it_does_not_serve_is_refused_by_name() -> std::io::Result<()> {
    let most = H100_QWEN36_FP8.config.world.max_pages.unwrap_or(0);
    let (over, why_over) = (
        (most + 1).to_string(),
        format!("--pages {}: 1 to {most}", most + 1),
    );
    for (name, more, why) in [
        (
            "two",
            ["--gpus", "0,1"],
            "--gpus 0,1: the H100 target serves on one GPU",
        ),
        ("pages", ["--pages", over.as_str()], why_over.as_str()),
    ] {
        let said = start(name, FP8, &[&more[..], &[FLAG]].concat())?;
        assert!(
            said.ends_with(&format!("coral serve h100-qwen36-fp8: refused: {why}\n")),
            "{why}: {said}"
        );
    }
    for how in ["on", "off"] {
        let said = start(how, FP8, &["--prefix-cache", how, FLAG])?;
        assert!(!said.contains("--prefix-cache"), "{said}");
    }
    Ok(())
}

/// What a start prints once it has built its plans, with all of the target's pages.
fn built(t: &Application) -> String {
    format!(
        " plans for 1 GPUs, {} pages of 64 rows\n",
        t.config.world.max_pages.unwrap_or(0)
    )
}

/// **A start for tests builds the real plans from the target's own settings**, 40 layers on the FP8
/// weights with all of its pages, and they fit the card. It is refused at the card's files, since
/// none is there. That the plan verifier accepts these plans, and how many pages would fit, is
/// tested in `tests/plans/tests/qwen36_h100_fp8_plan`.
#[test]
fn a_start_for_tests_builds_its_plans() -> std::io::Result<()> {
    let said = start("plans", FP8, &[FLAG])?;
    assert!(said.contains(&built(&H100_QWEN36_FP8)), "{said}");
    said.lines()
        .filter(|l| l.contains("device memory planned"))
        .for_each(|l| println!("{l}"));
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve h100-qwen36-fp8: refused: ") && last.contains("/none"),
        "{last}"
    );
    Ok(())
}

/// **With slots in host memory a start also has the plans that copy**: 1, 8 and 32 pages out and
/// one back, and a state each way. So does the target with speculative decoding, whose drafter
/// keeps a part of each page that no plan of the model names.
#[test]
fn places_in_the_hosts_memory_bring_the_plans_that_copy() -> std::io::Result<()> {
    let plans =
        |target: Application, name: &str, more: &[&str]| -> std::io::Result<Option<usize>> {
            let said = start_of(&target, name, FP8, &[&[FLAG], more].concat())?;
            let line = |l: &str| {
                l.split_once(" plans for 1 GPUs")?
                    .0
                    .rsplit(' ')
                    .next()?
                    .parse()
                    .ok()
            };
            Ok(said.lines().find_map(line))
        };
    const FAR: [&str; 2] = ["--host-cache-pages", "512"];
    let (without, with) = (plans(NO_LOOK, "near", &[])?, plans(NO_LOOK, "far", &FAR)?);
    assert!(
        without.is_some_and(|n| with == Some(n + 6)),
        "{without:?} {with:?}"
    );
    const NONE: [&str; 2] = ["--host-cache-pages", "0"];
    let without = plans(NO_LOOK_SPECULATIVE, "near-g", &NONE)?;
    for (name, more) in [("far-g", &FAR[..]), ("own-g", &[])] {
        let with = plans(NO_LOOK_SPECULATIVE, name, more)?;
        assert!(
            without.is_some_and(|n| with == Some(n + 6)),
            "with speculative decoding, {name}: {without:?} {with:?}"
        );
    }
    Ok(())
}

/// The target with speculative decoding on a host with `BYTES` of free memory, all of it on the
/// GPU's memory node.
const fn on_a_host_of<const BYTES: u64>() -> Application {
    let nodes_memory = || {
        Some(coral_server_startup::NodesMemory {
            nodes: vec![0],
            bytes: BYTES,
        })
    };
    let card = Card {
        host_memory: || Some(BYTES),
        nodes_memory,
        ..NO_LOOK_SPECULATIVE.card
    };
    Application {
        card,
        ..H100_QWEN36_FP8_SPECULATIVE
    }
}

/// **A plain start with speculative decoding keeps idle chats in host memory as far as there is
/// room beside the load**: all 72,000 pages with their states, fewer, or none, and it says which.
/// `--host-cache-pages 0` turns this off. A number given by that option is taken as it is.
#[test]
fn a_plain_start_with_speculative_decoding_keeps_resting_chats_where_the_host_has_room(
) -> std::io::Result<()> {
    // Whether the start has slots in host memory, and what it says about having fewer or none.
    let says =
        |target: &Application, name: &str, more: &[&str]| -> std::io::Result<(bool, String)> {
            let said = start_of(target, name, FP8, &[&[FLAG], more].concat())?;
            let less = |l: &&str| {
                l.contains("offloaded requests") || l.contains("no request is offloaded")
            };
            let less = said.lines().find(less).unwrap_or_default().to_string();
            println!("{name}: {less}");
            Ok((
                said.contains("; one more is set apart for offload to the host cache"),
                less,
            ))
        };
    let all = says(&on_a_host_of::<400_000_000_000>(), "rest-all", &[])?;
    assert_eq!(all, (true, String::new()), "all of them");
    let (has, less) = says(&on_a_host_of::<180_000_000_000>(), "rest-fewer", &[])?;
    assert!(
        has && less.contains("pages of offloaded requests, and with more of it for 72000"),
        "{has} {less}"
    );
    let (has, less) = says(&on_a_host_of::<40_000_000_000>(), "rest-none", &[])?;
    assert!(
        !has && less.contains("no request is offloaded to the host cache"),
        "{has} {less}"
    );
    let off = says(
        &on_a_host_of::<400_000_000_000>(),
        "rest-off",
        &["--host-cache-pages", "0"],
    )?;
    assert_eq!(off, (false, String::new()), "turned off");
    let told = says(
        &on_a_host_of::<400_000_000_000>(),
        "rest-told",
        &["--host-cache-pages", "512"],
    )?;
    assert_eq!(told, (true, String::new()), "the start's own word");
    Ok(())
}

/// **A start prints the digest of its set of step sizes**, the same for any number of pages and
/// with slots in host memory, so that a run with a small pool and a timed run can be seen to have
/// the same steps. Control: a catalog without its last size has another digest.
#[test]
fn the_step_set_has_one_digest_for_every_number_of_pages() -> std::io::Result<()> {
    fn one_less() -> KernelCatalogWire {
        let mut c = catalog();
        let last = c.batch_buckets[0].buckets.pop();
        c.entries
            .iter_mut()
            .for_each(|e| e.covers.buckets.retain(|r| Some(*r) != last));
        c.entries.retain(|e| !e.covers.buckets.is_empty());
        c
    }
    let set = |target: &Application, name: &str, more: &[&str]| -> std::io::Result<String> {
        let said = start_of(target, name, FP8, &[&[FLAG], more].concat())?;
        let lines: Vec<_> = said
            .lines()
            .filter(|l| l.contains(": step set of "))
            .collect();
        assert_eq!(lines.len(), 1, "{said}");
        println!("{name}: {}", lines[0]);
        Ok(lines[0].to_string())
    };
    let whole = set(&NO_LOOK, "set", &[])?;
    let sizes = (H100_QWEN36_FP8.catalog)().batch_buckets[0].buckets.len();
    assert!(
        whole.starts_with(&format!("h100-qwen36-fp8: step set of {sizes} sizes 1x1 ")),
        "{whole}"
    );
    assert_eq!(
        set(
            &NO_LOOK,
            "set-guard",
            &["--pages", "3072", "--host-cache-pages", "18432"]
        )?,
        whole
    );
    let other = set(
        &Application {
            catalog: one_less,
            ..NO_LOOK
        },
        "set-less",
        &[],
    )?;
    assert_ne!(
        other.rsplit(' ').next(),
        whole.rsplit(' ').next(),
        "{other}"
    );
    Ok(())
}

/// **The 16-bit checkpoint of the same model is refused with a message.** Control:
/// `a_start_for_tests_builds_its_plans`, which differs only in the checkpoint.
#[test]
fn the_16_bit_checkpoint_is_refused() -> std::io::Result<()> {
    let said = start("bf16", BF16, &[FLAG])?;
    let why = "config.json: the weights are not quantized, and `coral serve h100-qwen36-fp8` has kernels for quantized ones alone";
    assert!(
        said.ends_with(&format!("coral serve h100-qwen36-fp8: refused: {why}\n")),
        "{said}"
    );
    Ok(())
}

/// **The lists are those of this target's own root, and the vendor's files are the card's.** The
/// groups have the names and the order of the H100's, since startup finds them by these. Control:
/// the H100's own lists are different.
#[test]
fn its_lists_are_its_own() {
    let dense = coral_server_device_h100::CARD;
    let names = |c: &Card| c.groups.iter().map(|g| g.name).collect::<Vec<_>>();
    assert_eq!(names(&CARD), names(&dense));
    let of = |c: &Card, name: &str| {
        c.groups
            .iter()
            .filter(|g| g.name == name)
            .map(|g| format!("{:?}", g.files))
            .collect::<Vec<_>>()
    };
    for (name, own) in [
        ("pick manifests", true),
        ("struct tables", true),
        ("CUDA runtime", false),
        ("cuBLASLt", false),
    ] {
        assert_eq!(of(&CARD, name) != of(&dense, name), own, "{name}");
    }
    assert_ne!(
        format!("{:?}", CARD.kernels.manifests),
        format!("{:?}", dense.kernels.manifests)
    );
}

/// **The classes are the BF16 target's and five more, from another catalog, and a prompt goes in by
/// pieces**, since the wide classes have more rows than requests.
#[test]
fn its_classes_are_more_than_those_of_the_bf16_target() {
    let classes = |t: &Application| {
        (t.catalog)()
            .classes_on(1)
            .map(<[_]>::to_vec)
            .unwrap_or_default()
    };
    let own = classes(&H100_QWEN36_FP8);
    assert!(classes(&H100_QWEN36).iter().all(|c| own.contains(c)));
    let of = |words: bool| {
        own.iter()
            .filter(|c| (c.tokens == c.requests) == words)
            .map(|c| c.tokens)
            .collect::<Vec<_>>()
    };
    assert_eq!(of(true), [1, 2, 4, 8, 16, 24, 32]);
    assert_eq!(of(false), [512, 2048, 4096, 6144, 8192]);
    assert!(
        own.iter().all(|c| c.requests == c.tokens.min(32)),
        "up to 32 requests, and in a step of tokens one for each row"
    );
    let ids = |t: &Application| {
        (t.catalog)()
            .entries
            .into_iter()
            .map(|e| e.id)
            .collect::<Vec<_>>()
    };
    assert_ne!(ids(&H100_QWEN36_FP8), ids(&H100_QWEN36));
}

/// The target with speculative decoding, except that it reports eight GPUs without looking and 1
/// TiB of host memory.
const NO_LOOK_SPECULATIVE: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 8, all: 8 }),
        host_memory: || Some(1 << 40),
        ..H100_QWEN36_FP8_SPECULATIVE.card
    },
    ..H100_QWEN36_FP8_SPECULATIVE
};

/// **With speculative decoding a start also goes on to the card's files** and meets no stand-in,
/// for tests or not. It refuses the 16-bit checkpoint.
#[test]
fn with_speculative_decoding_a_plain_start_gets_to_the_files() -> std::io::Result<()> {
    for (name, more) in [("mtp-plain", &[][..]), ("mtp-tests", &[FLAG])] {
        let said = start_of(&NO_LOOK_SPECULATIVE, name, FP8, more)?;
        let last = said.lines().last().unwrap_or_default();
        let files = format!("-{name}-{}/none/", std::process::id());
        assert!(
            last.starts_with("coral serve h100-qwen36-fp8-mtp: refused: ") && last.contains(&files),
            "{said}"
        );
        assert!(!said.contains("stand-in"), "{said}");
    }
    let said = start_of(&NO_LOOK_SPECULATIVE, "drafts-bf16", BF16, &[FLAG])?;
    let why = "refused: config.json: the weights are not quantized, and `coral serve h100-qwen36-fp8-mtp` has kernels for quantized ones alone\n";
    assert!(said.ends_with(why), "{said}");
    Ok(())
}

/// **Any number of draft tokens but the drafter's own, and the most that a step takes, is refused
/// by name**, with the number that there is, once the plans say it. That the target's own number is
/// accepted is tested in `coral-server-startup`.
#[test]
fn another_number_of_draft_tokens_is_refused() -> std::io::Result<()> {
    let said = start_of(
        &NO_LOOK_SPECULATIVE,
        "draft-five",
        FP8,
        &[FLAG, "--draft-tokens", "5"],
    )?;
    let why = "refused: --draft-tokens 5: this target's drafter proposes 3 draft tokens a request, and with those from its text a step takes 8\n";
    assert!(said.ends_with(why), "{said}");
    Ok(())
}

/// **With draft tokens a start for tests also builds the real plans**, the model's and its
/// drafter's, and finds which plan writes the drafter's tokens. It gets as far as the plain
/// target's start. That the plan verifier accepts these plans is tested in
/// `tests/plans/tests/qwen36_h100_fp8_mtp`.
#[test]
fn with_speculative_decoding_a_start_for_tests_builds_its_plans() -> std::io::Result<()> {
    let said = start_of(&NO_LOOK_SPECULATIVE, "drafts-plans", FP8, &[FLAG])?;
    assert!(
        said.contains(&built(&H100_QWEN36_FP8_SPECULATIVE)),
        "{said}"
    );
    // 241 states: number 0, which belongs to nobody, one for each of 32 requests, 32 that are set
    // aside for a record, one free for the next request, and one for copies to host memory. That
    // leaves 174.
    assert!(
        said.contains(": the prefix cache can keep 174 recurrent states beside 32 requests, "),
        "{said}"
    );
    said.lines()
        .filter(|l| l.contains("device memory planned"))
        .for_each(|l| println!("{l}"));
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve h100-qwen36-fp8-mtp: refused: ") && last.contains("/none"),
        "{last}"
    );
    Ok(())
}

/// The step sizes with draft tokens: seven for 1 to 32 requests with their draft tokens, one with
/// one token of each of 32 requests, and twelve for prompts.
#[test]
fn with_speculative_decoding_it_has_its_own_sizes() {
    let classes = (H100_QWEN36_FP8_SPECULATIVE.catalog)()
        .classes_on(1)
        .map(<[_]>::to_vec)
        .unwrap_or_default();
    assert_eq!(
        classes
            .iter()
            .map(|c| (c.requests, c.tokens))
            .collect::<Vec<_>>(),
        [
            (1, 4),
            (2, 8),
            (4, 16),
            (8, 32),
            (32, 32),
            (16, 64),
            (32, 64),
            (24, 96),
            (32, 96),
            (32, 128),
            (32, 512),
            (32, 768),
            (32, 1024),
            (32, 1280),
            (32, 2048),
            (32, 4096),
            (32, 6144),
            (32, 8192),
            (32, 12_288),
            (32, 16_384)
        ]
    );
}

/// **A step size at which the card has no kernel is refused by that size**: planted, one of 20,000
/// rows. The products, the experts and the norm would run at it, and the recurrent layers have no
/// text for so many.
#[test]
fn a_size_without_a_kernel_is_refused_by_its_name() -> std::io::Result<()> {
    const BEYOND: [BatchBucketWire; 2] = [size(1, 1), size(32, 20_000)];
    const PLANTED: Application = Application {
        catalog: || {
            fp8::catalog_for(KernelChoice {
                classes: &BEYOND,
                preferences: kernels::PREFERENCES,
            })
        },
        ..NO_LOOK
    };
    let said = start_of(&PLANTED, "beyond", FP8, &[FLAG])?;
    let last = said.lines().last().unwrap_or_default();
    for part in [
        "refused: plan builder: Select { class: 1, at: ",
        "Uncovered(",
        "tokens: 20000",
    ] {
        assert!(last.contains(part), "no {part}: {last}");
    }
    Ok(())
}

/// **`coral pin` can write every copy that the drafter asks for**, since the application names the
/// format. Control: the model with its drafter alone names none, and refuses to write the copy.
#[test]
fn the_drafters_copy_of_the_head_has_a_format() {
    let source = || read_config(FP8).expect("a configuration");
    let model = H100_QWEN36_FP8_SPECULATIVE.model;
    let copies = model.coded_copies(source()).expect("copies");
    let [copy] = &copies[..] else {
        panic!("{copies:?}")
    };
    let small = Fp8WeightCopy {
        source: CheckpointTensor {
            shape: vec![1, 2],
            ..copy.source.clone()
        },
        ..copy.clone()
    };
    assert_eq!(
        model
            .coded(&small, &[0x80, 0x3f, 0, 0x40])
            .map(|t| t[0].dtype),
        Ok("F8_E4M3")
    );
    let why = WithDrafter(Qwen36Fp8)
        .coded(&small, &[])
        .expect_err("a format");
    assert!(why.contains("names no format"), "{why}");
}

/// How many prompt tokens may ride along in a step of answers, where so many prompts wait, so many
/// answers are being written, and somebody has waited for so many ms.
fn rides(waiting_prompts: usize, writing: usize, ms: u64) -> u32 {
    let now = Moment {
        waiting_prompts,
        writing,
        longest_wait: Duration::from_millis(ms),
        read: Duration::from_millis(500),
        ..Moment::default()
    };
    Fp8DraftsPolicy.rides_along(&now)
}

/// **2,048 prompt tokens ride along while few wait and few write.** That one of 2,049 does not is
/// the scheduler's part (`a_prompt_of_one_token_more_does_not_ride`).
#[test]
fn a_short_prompt_rides_with_the_answers() {
    assert_eq!(
        [(1, 1), (1, 6), (5, 5), (5, 6)].map(|(wait, write)| rides(wait, write, 29_999)),
        [2_048; 4]
    );
}

#[test]
fn a_sixth_who_waits_stops_the_ride() {
    assert_eq!([5, 6, 40].map(|wait| rides(wait, 6, 0)), [2_048, 0, 0]);
}

#[test]
fn a_seventh_who_writes_stops_the_ride() {
    assert_eq!([6, 7, 32].map(|write| rides(5, write, 0)), [2_048, 0, 0]);
}

/// **Nobody rides past one who has waited for 30 s**, the limit from which he goes before all.
#[test]
fn who_has_waited_long_stops_the_ride() {
    assert_eq!(
        [29_999, 30_000, 300_000].map(|ms| rides(2, 2, ms)),
        [2_048, 0, 0]
    );
}

/// **A long prompt goes before all from 30 s on, and not before**, whatever number waits: then the
/// scheduler gives it the free pages first. Up to 7 that wait go by arrival, and of more the short
/// ones are read first until then. The scheduler's own test of its pages goes by these numbers
/// (`who_waited_long_gets_its_pages_in_the_order_of_fp8` of `coral-server-worker`).
#[test]
fn a_long_prompt_goes_before_all_from_its_limit_on() {
    let waits = |number: u64, unread: u32, ms: u64| WaitingPrompt {
        unread_tokens: UnreadTokens(unread),
        cached_tokens: CachedTokens(0),
        waited: Duration::from_millis(ms),
        resumes_answer: false,
        had_slot: false,
        begun: false,
        arrival: ArrivalOrder(number),
    };
    for waiting_prompts in [1, 7, 8, 40] {
        let now = Moment {
            waiting_prompts,
            ..Moment::default()
        };
        let many = waiting_prompts > 7;
        assert_eq!(Fp8DraftsPolicy.reorders(&now), many, "{waiting_prompts}");
        for (ms, before_all) in [(29_999, false), (30_000, true)] {
            let long = waits(1, 47_020, ms);
            assert_eq!(
                Fp8DraftsPolicy.goes_before_all(&long, &now),
                before_all,
                "{waiting_prompts} wait, {ms} ms"
            );
            let mut line = [long, waits(2, 500, 10), waits(3, 300, 5)];
            Fp8DraftsPolicy.order(&now, &mut line);
            assert_eq!(
                line.map(|p| p.arrival.0),
                if before_all { [1, 3, 2] } else { [3, 2, 1] },
                "{waiting_prompts} wait, {ms} ms"
            );
        }
    }
}
