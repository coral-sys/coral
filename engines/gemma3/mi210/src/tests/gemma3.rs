//! Starts of Gemma 3 on two GPUs, on a host without a GPU: each ends at a file that is not there,
//! or is refused for what is wrong.
use super::*;
use coral_server_scheduling_policy::{check_limits, Knobs, WindowPoolSizing, Window};
use coral_plan_schema::read_config::read_config;
use coral_server_worker::wire::PlanLimits;
use coral_server_startup::PictureSize;

/// The published settings of Gemma 3 27B that Coral reads (`std/models/configs/README.md`).
const GEMMA: &[u8] = include_bytes!("../../../../../std/models/configs/gemma3_27b.config.json");
/// The target itself, except that it reports two GPUs without looking and opens none.
const GEMMA_NO_GPU: Application = Application {
    card: NO_GPU,
    ..MI210_GEMMA3
};
const TWO: &[&str] = &["--gpus", "0,1"];

/// What `coral serve` prints for `target`, with the configuration `config` and the further
/// arguments `more`. The start must end in a refusal. None of the target's files is there.
fn start(
    target: &Application,
    root: &Path,
    config: &[u8],
    more: &[&str],
) -> Result<String, std::io::Error> {
    std::fs::write(root.join("config.json"), config)?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("config.json", (CARD.root.file_digest)(config))]),
    )?;
    let [at, none] = [root.to_path_buf(), root.join("none")].map(|p| p.display().to_string());
    let mut arguments = vec!["serve", target.name, &at, "127.0.0.1:0"];
    for option in ["--kernels", "--objects", "--rocm", "--lt-root"] {
        arguments.extend([option, &none]);
    }
    arguments.extend(more);
    let args: Vec<String> = arguments.into_iter().map(str::to_string).collect();
    let mut out = vec![];
    let run = if more.contains(&FLAG) {
        coral_server_command::run
    } else {
        coral_server_command::run_without_flag
    };
    assert_eq!(run(&args, &[target], &mut out)?, REFUSED);
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// **A start without the flag for tests gets to the first file, which is not there.** The published
/// model's plans are built from the MI210's kernels for its sizes and fit both cards, with as many
/// pages as the start counts. **The target shares equal beginnings, with its own number of spare
/// pages in the sliding-window store.**
#[test]
fn gemma_3_starts_up_to_the_files() -> Result<(), std::io::Error> {
    let root = dir("gemma3-starts")?;
    let said = start(&GEMMA_NO_GPU, &root, GEMMA, TWO)?;
    println!("{said}");
    assert!(
        !said.contains("not verified") && !said.contains("stand-in"),
        "{said}"
    );
    assert!(
        said.contains(" plans for 2 GPUs, 41646 pages of 16 rows\n"),
        "{said}"
    );
    assert!(said.contains(&format!("{ON}1024 pages")), "{said}");
    assert!(
        said.contains(
            "the size of a step with prompt tokens goes by the times of this server's steps\n"
        ),
        "{said}"
    );
    assert!(
        said.contains(
            "draft tokens a request from its own text, as many as are worth the longer step"
        ),
        "{said}"
    );
    assert!(
        !said.contains("dearest fact"),
        "a plan that serves evaluates no fact on a step: {said}"
    );
    comes_to_the_first_file(&said);
    std::fs::remove_dir_all(&root)
}

fn comes_to_the_first_file(said: &str) {
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve mi210-gemma3: refused: ")
            && last.contains("none/gfx90a/manifests: "),
        "{last}"
    );
}

/// With fewer pages, given by `--pages`, the plans are different ones, and the start gets as far.
/// Six layers show that.
#[test]
fn gemma_3_starts_with_fewer_pages_too() -> Result<(), std::io::Error> {
    let root = dir("gemma3-fewer-pages")?;
    let said = start(
        &GEMMA_NO_GPU,
        &root,
        &six_layers(),
        &[TWO, &["--pages", "31221"]].concat(),
    )?;
    assert!(
        said.contains(" plans for 2 GPUs, 31221 pages of 16 rows\n"),
        "{said}"
    );
    comes_to_the_first_file(&said);
    std::fs::remove_dir_all(&root)
}

/// What a start with the arguments `more` prints. It must get to the files, so its plans fit both
/// cards. Each start builds its plans, which takes time, so three tests that can run side by side
/// call this.
fn says_of_draft_tokens(name: &str, more: &[&str]) -> Result<String, std::io::Error> {
    let root = dir(name)?;
    let said = start(
        &GEMMA_NO_GPU,
        &root,
        &six_layers(),
        &[TWO, &[FLAG], more].concat(),
    )?;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve mi210-gemma3: refused: ") && last.contains("none/"),
        "{said}"
    );
    std::fs::remove_dir_all(&root)?;
    Ok(said)
}

/// **A start says how many draft tokens a request gets**: without an option, as many as are worth
/// the longer step.
#[test]
fn gemma_3_says_that_a_request_gets_as_many_draft_tokens_as_are_worth_it(
) -> Result<(), std::io::Error> {
    let said = says_of_draft_tokens("gemma3-drafts-worth", &[])?;
    assert!(
        said.contains(": up to 5 draft tokens a request from its own text, as many as are worth"),
        "{said}"
    );
    Ok(())
}

/// With `--draft-tokens 3,1` it says that number.
#[test]
fn gemma_3_says_how_many_draft_tokens_it_was_told() -> Result<(), std::io::Error> {
    let said = says_of_draft_tokens("gemma3-drafts-three", &["--draft-tokens", "3,1"])?;
    assert!(
        said.contains(
            ": 3 draft tokens a request from its own text, behind a match of its last 1 tokens"
        ),
        "{said}"
    );
    Ok(())
}

/// With `--draft-tokens 0,1` it says nothing about them.
#[test]
fn gemma_3_says_nothing_of_draft_tokens_where_it_tries_none() -> Result<(), std::io::Error> {
    let said = says_of_draft_tokens("gemma3-drafts-none", &["--draft-tokens", "0,1"])?;
    assert!(!said.contains("draft tokens a request"), "{said}");
    Ok(())
}

/// **The target refuses another model's checkpoint by its kind**, here Llama's, and says what it
/// serves. Control: `gemma_3_starts_up_to_the_files`, with Gemma's own.
#[test]
fn a_checkpoint_of_the_other_model_is_refused_by_its_kind() -> Result<(), std::io::Error> {
    let root = dir("gemma3-kinds")?;
    let said = start(&GEMMA_NO_GPU, &root, LLAMA, &[TWO, &[FLAG]].concat())?;
    let why =
        "describes a model of the kind `llama`, and `coral serve mi210-gemma3` serves Gemma 3\n";
    assert!(
        said.ends_with(&format!(
            "coral serve mi210-gemma3: refused: config.json {why}"
        )),
        "{said}"
    );
    std::fs::remove_dir_all(&root)
}

/// **The target serves on two GPUs only**, and refuses 0 pages.
#[test]
fn one_gpu_and_too_many_pages_are_refused() -> Result<(), std::io::Error> {
    let root = dir("gemma3-gpus")?;
    for (more, why) in [
        (&[][..], "--gpus 0: the MI210 target serves on 2 GPUs"),
        (
            &["--gpus", "1"],
            "--gpus 1: the MI210 target serves on 2 GPUs",
        ),
        (
            &["--gpus", "0,1", "--pages", "0"],
            "--pages 0: 1 to 2147483647",
        ),
    ] {
        let said = start(&GEMMA_NO_GPU, &root, GEMMA, more)?;
        assert!(
            said.ends_with(&format!("coral serve mi210-gemma3: refused: {why}\n")),
            "{said}"
        );
    }
    std::fs::remove_dir_all(&root)
}

/// **The scheduler accepts the catalog's classes**: there are as many request slots as the largest
/// class holds, 32, and a prompt can go in beside all of them. The longest request has the model's
/// whole context. A request one token longer than all pages of the store that keeps every step has
/// no room. Planted: with only one request in the classes that take a prompt the check fails, so a
/// start would end there, after the load.
#[test]
fn a_prompt_goes_in_beside_all_active_requests() {
    let classes = (MI210_GEMMA3.catalog)()
        .classes_on(2)
        .map(<[_]>::to_vec)
        .unwrap_or_default();
    let mut sizes: Vec<_> = classes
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
    let request_slots = sizes
        .iter()
        .flatten()
        .map(|s| s.max_requests)
        .max()
        .unwrap_or(0);
    let number = |n: u64| u32::try_from(n).unwrap_or(0);
    let world = MI210_GEMMA3.config.world;
    let load = WindowPoolSizing {
        request_slots: 32,
        places: 131_072,
        ahead: 1,
        batches: 1,
        steps: 2432,
        kept: world.window_kept_pages.unwrap_or(0),
    };
    let near = Window::sized(1024, number(world.page_rows), load);
    let k = Knobs {
        chunk: 2432,
        page: number(world.page_rows),
        grain: number(world.page_rows),
        steps_per_batch: 1,
        pages_at_once: 8,
        token_from_host: true,
        token_from_gpu: false,
        depth: 1,
        places: 131_072,
        pages: 38_984,
        window: Some(near),
    };
    assert_eq!(
        (request_slots, near.pages, check_limits(&sizes, 32, k)),
        (32, 3_800, Ok(())),
        "{classes:?}"
    );
    let longer = check_limits(
        &sizes,
        32,
        Knobs {
            places: 623_745,
            ..k
        },
    );
    assert!(longer.is_err_and(
        |e| e.contains("requests of 623745 positions, 38985 pages, and the pool has 38984")
    ));
    sizes
        .iter_mut()
        .flatten()
        .filter(|s| s.takes_silent_steps)
        .for_each(|s| s.max_requests = 1);
    let why = "no class takes 16 input steps in a batch of more than 1 requests";
    assert_eq!(check_limits(&sizes, 32, k), Err(why.to_string()));
}

/// The target's settings with `kept` spare pages in the sliding-window store, and with `pages` for
/// each GPU in the other store, or as many as the start counts.
const fn window(kept: Option<u32>, pages: Option<u64>) -> WorldConfig {
    WorldConfig {
        window_kept_pages: kept,
        max_pages: pages,
        ..MI210_GEMMA3.config.world
    }
}
const OWN: WorldConfig = window(MI210_GEMMA3.config.world.window_kept_pages, None);
/// Nobody chose a number of spare pages.
const UNSAID: WorldConfig = window(None, None);

/// What a start with the flag prints for Gemma's target run as `world` says, with the arguments
/// `more` and the files under `root`.
fn start_on(
    world: WorldConfig,
    root: &Path,
    config: &[u8],
    more: &[&str],
) -> Result<String, std::io::Error> {
    let target = Application {
        card: NO_GPU,
        config: BootConfig {
            world,
            ..MI210_GEMMA3.config
        },
        ..MI210_GEMMA3
    };
    start(&target, root, config, &[TWO, &[FLAG], more].concat())
}

/// The published settings with six of the 62 layers, five with a window and one over all
/// tokens: the same operators and the same tables of pages, with a tenth of the work.
fn six_layers() -> Vec<u8> {
    cut(
        GEMMA,
        "\"num_hidden_layers\": 62",
        "\"num_hidden_layers\": 6",
    )
}

/// `config` with `few` in the only place where it says `whole`.
fn cut(config: &[u8], whole: &str, few: &str) -> Vec<u8> {
    let text = String::from_utf8_lossy(config);
    assert_eq!(text.matches(whole).count(), 1, "{whole}");
    text.replace(whole, few).into_bytes()
}

/// The start with the arguments `more` says `cache` and gets past its plans to the files, which are
/// not there. A start of the whole model builds all its plans, so each case is a test of its own
/// and they run side by side.
fn starts_with_a_cache(
    name: &str,
    config: &[u8],
    more: &[&str],
    cache: &str,
) -> Result<(), std::io::Error> {
    let root = dir(name)?;
    let said = start_on(OWN, &root, config, more)?;
    println!("{said}");
    assert!(said.contains(cache), "{more:?}: {said}");
    assert!(
        said.lines()
            .last()
            .is_some_and(|l| l.contains("No such file or directory")),
        "{more:?}: {said}"
    );
    std::fs::remove_dir_all(&root)
}
const ON: &str = "prefix cache for sliding-window stores: on, ";

/// Without places in the host's memory the target keeps more spare pages in the sliding-window
/// store, and both stores of the whole model fit too.
#[test]
fn it_shares_by_more_pages_without_places_in_the_hosts_memory() -> Result<(), std::io::Error> {
    let more = ["--host-cache-pages", "0"];
    starts_with_a_cache(
        "gemma3-shares-alone",
        GEMMA,
        &more,
        &format!("{ON}1536 pages"),
    )
}

/// It also starts with a number from the option. Six layers are enough for what the options do.
#[test]
fn it_shares_by_the_number_of_pages_that_it_is_told() -> Result<(), std::io::Error> {
    let more = ["--window-kept-pages", "64"];
    starts_with_a_cache(
        "gemma3-shares-told",
        &six_layers(),
        &more,
        &format!("{ON}64 pages"),
    )
}

/// And it starts with the prefix cache turned off.
#[test]
fn it_starts_with_the_prefix_cache_off() -> Result<(), std::io::Error> {
    let more = ["--prefix-cache", "off"];
    starts_with_a_cache(
        "gemma3-shares-off",
        &six_layers(),
        &more,
        "prefix cache: off, ",
    )
}

/// **The sliding-window store has what the request slots need for as many records (submitted
/// batches) in flight as the start was given.** Three is the smallest number that needs one more
/// page for each request slot. It is more than was tried on the card.
///
/// Beside that the store sets pages apart for prompts: those of the longest step, 2,432 rows on
/// pages of 16, for each batch in flight and for the one that is made meanwhile. With one in flight
/// that is one step's, with three it is four's.
#[test]
fn three_batches_in_flight_take_a_page_more_a_request_slot() -> Result<(), std::io::Error> {
    let root = dir("gemma3-deep")?;
    let near = |said: String| -> Result<u64, std::io::Error> {
        let line = said
            .lines()
            .find(|l| l.contains("keeps the last 1024 steps"))
            .unwrap_or_default();
        let pages = line
            .split_once("of a request: ")
            .and_then(|(_, x)| x.split_once(" pages"))
            .map(|(n, _)| n.parse::<u64>());
        pages
            .and_then(Result::ok)
            .ok_or_else(|| std::io::Error::other(format!("no line of that store: {said}")))
    };
    let several = CARD.several.map(|s| MultiGpu {
        max_in_flight_batches: 3,
        ..s
    });
    let deep = Application {
        card: Card {
            several,
            several_beside_a_window: true,
            ..NO_GPU
        },
        ..MI210_GEMMA3
    };
    let six = six_layers();
    let few = near(start_on(OWN, &root, &six, &[])?)?;
    let more = near(start(
        &deep,
        &root,
        &six,
        &[TWO, &[FLAG, "--max-in-flight", "3"]].concat(),
    )?)?;
    let apart = 2_432 / MI210_GEMMA3.config.world.page_rows;
    assert_eq!(
        more,
        few + 32 + 3 * apart,
        "a page more for each of the 32 request slots, and the prompts' pages of three steps more"
    );
    std::fs::remove_dir_all(&root)
}

/// **Two batches in flight are refused by name**, since no run on this card had them beside a store
/// behind a window. Without the option the start has one.
#[test]
fn two_batches_in_flight_are_refused() -> Result<(), std::io::Error> {
    assert_eq!(MI210_GEMMA3.config.world.max_in_flight_batches, 1);
    let root = dir("gemma3-two-in-flight")?;
    let said = start_on(OWN, &root, &six_layers(), &["--max-in-flight", "2"])?;
    let why =
        "--max-in-flight 2: beside a store behind a window this card takes one batch in flight";
    assert!(said.contains(why), "{said}");
    std::fs::remove_dir_all(&root)
}

/// **Each of the two stores has slots in host memory, by the option or by the target's own
/// setting**: the start then has the plans that copy, for each store 1, 8 and 32 pages out and one
/// back, and gets to the files, which are not there. Refused before a plan is built: fewer slots
/// for the sliding-window store than one window has pages. Without a prefix cache the target's own
/// slots are none, and those of the option are refused.
#[test]
fn each_of_its_stores_has_places_in_the_hosts_memory() -> Result<(), std::io::Error> {
    let root = dir("gemma3-rests")?;
    let six = six_layers();
    let plans = |world, more: &[&str]| -> Result<Option<usize>, std::io::Error> {
        let said = start_on(world, &root, &six, more)?;
        assert!(
            said.lines()
                .last()
                .is_some_and(|l| l.contains("No such file or directory")),
            "{more:?}: {said}"
        );
        let line = |l: &str| {
            l.split_once(" plans for 2 GPUs")?
                .0
                .rsplit(' ')
                .next()?
                .parse()
                .ok()
        };
        Ok(said.lines().find_map(line))
    };
    let none = ["--host-cache-pages", "0"];
    let without = plans(OWN, &none)?
        .ok_or_else(|| std::io::Error::other("no line says how many plans there are"))?;
    assert_eq!(
        plans(OWN, &["--host-cache-pages", "100,64"])?,
        Some(without + 8),
        "the option's"
    );
    assert_eq!(plans(OWN, &[])?, Some(without + 8), "the target's own");
    assert_eq!(
        plans(OWN, &["--prefix-cache", "off"])?,
        Some(without),
        "nothing is offloaded without a cache"
    );
    for (more, why) in [
        (
            &["--host-cache-pages", "100,63"][..],
            "--host-cache-pages 100,63: 63 places for store 1, where one request's window has 64 pages",
        ),
        (
            &["--host-cache-pages", "100,64", "--prefix-cache", "off"],
            "--host-cache-pages 100,64: no conversation would be offloaded",
        ),
    ] {
        let said = start_on(OWN, &root, &six, more)?;
        assert!(said.lines().last().is_some_and(|l| l.contains(why)), "{more:?}: {said}");
    }
    std::fs::remove_dir_all(&root)
}

/// The card of the tests above, on a host whose GPUs' memory node has `BYTES` bytes.
const fn on_a_node_of<const BYTES: u64>() -> Application {
    let nodes_memory = || {
        Some(coral_server_startup::NodesMemory {
            nodes: vec![0],
            bytes: BYTES,
        })
    };
    Application {
        card: Card {
            nodes_memory,
            ..NO_GPU
        },
        ..MI210_GEMMA3
    }
}

/// **A plain start takes the target's own host-memory slots for idle chats, fewer where the host
/// has less room, or none, and says so.** It also takes none where Linux does not say what the host
/// has. The window's pages before the end of a chat's last prompt are offloaded only with such
/// slots. The GPUs keep 1,024 of the window's pages beside such slots, and 1,536 without them. A
/// number given by the option is never lowered: it is taken or refused. With six layers a page is a
/// tenth of the whole model's: all slots take 19 GB, and the fewest 7.
#[test]
fn a_plain_start_keeps_resting_chats_where_the_host_has_room_for_them() -> Result<(), std::io::Error>
{
    const UNTOLD: Application = Application {
        card: Card {
            host_memory: || None,
            ..NO_GPU
        },
        ..MI210_GEMMA3
    };
    let (root, six) = (dir("gemma3-plain")?, six_layers());
    let says = |target: &Application,
                more: &[&str]|
     -> Result<(bool, bool, bool, u32), std::io::Error> {
        let said = start(target, &root, &six, &[TWO, more].concat())?;
        println!("{said}");
        comes_to_the_first_file(&said);
        let has = |words: &str| said.contains(words);
        let fewer = has(
            ",4096 pages of offloaded requests, and with more of it for 122000,4096: --host-cache-pages",
        );
        let none = has("no request is offloaded to the host cache: it has no room for 36000,4096 pages beside the load,");
        let kept = [1024, 1536]
            .into_iter()
            .find(|n| has(&format!("sliding-window stores: on, {n} pages beside")));
        Ok((fewer, none, has(ENDS), kept.unwrap_or(0)))
    };
    const ENDS: &str = "an idle conversation can continue from the end of its last prompt too";
    let (all, fewer, none) = (
        (false, false, true, 1024),
        (true, false, true, 1024),
        (false, true, false, 1536),
    );
    assert_eq!(says(&GEMMA_NO_GPU, &[])?, all);
    assert_eq!(
        says(&on_a_node_of::<30_000_000_000>(), &[])?,
        all,
        "an eighth of the node stays free"
    );
    assert_eq!(
        says(&on_a_node_of::<20_000_000_000>(), &[])?,
        fewer,
        "all fit, and no eighth stays free"
    );
    assert_eq!(
        says(&on_a_node_of::<8_000_000_000>(), &[])?,
        none,
        "the fewest fit, and no eighth stays free"
    );
    assert_eq!(says(&UNTOLD, &[])?, none, "nobody knows");
    assert_eq!(
        says(&GEMMA_NO_GPU, &["--host-cache-pages", "0"])?,
        (false, false, false, 1536),
        "turned off"
    );
    let told = ["--host-cache-pages", "122000,4096"];
    assert_eq!(
        says(&on_a_node_of::<20_000_000_000>(), &told)?,
        all,
        "the start's own word"
    );
    std::fs::remove_dir_all(&root)
}

/// **The start counts the pages from the memory of a card**: on cards with 2 GB less it takes fewer
/// pages, by exactly as many as these bytes hold. A card without room for the longest request is
/// refused, and the start says what to do. This uses six layers, whose plans are built sooner. The
/// count for the whole model is tested in [`gemma_3_starts_up_to_the_files`], and the control, one
/// page more, in the next test.
#[test]
fn the_pages_are_counted_by_the_memory_of_a_card() -> Result<(), std::io::Error> {
    let (root, six) = (dir("gemma3-counted")?, six_layers());
    let on = |card_memory| {
        start(
            &Application {
                card: Card {
                    card_memory,
                    ..NO_GPU
                },
                ..MI210_GEMMA3
            },
            &root,
            &six,
            TWO,
        )
    };
    let counted = |said: String| -> Result<(u64, u64), std::io::Error> {
        let line = said
            .lines()
            .find(|l| l.contains("keeps every step of a request: "))
            .unwrap_or_default();
        let words: Vec<&str> = line.split(' ').collect();
        let before = |w: &str| {
            words[..words.iter().position(|x| *x == w)?]
                .last()?
                .parse::<u64>()
                .ok()
        };
        before("pages")
            .zip(before("bytes"))
            .ok_or_else(|| std::io::Error::other(format!("no line of that store: {said}")))
    };
    let (whole, bytes) = counted(on(|| None)?)?;
    let (fewer, less) = counted(on(|| Some(66_702_699_520))?)?;
    let page = bytes / whole;
    println!("{whole} pages of {page} bytes a GPU, and {fewer} with 2 GB less");
    assert_eq!((bytes % whole, whole % 2, fewer % 2), (0, 0, 0));
    assert!(
        (bytes - less).abs_diff(2_000_000_000) < 2 * page,
        "{whole} and {fewer} pages of {page} bytes"
    );
    let said = on(|| Some(3_702_699_520))?;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.contains(
            "refused: the 8192 pages of the longest request do not fit, and --pages says fewer: "
        ),
        "{last}"
    );
    std::fs::remove_dir_all(&root)
}

/// The controls of [`gemma_3_starts_up_to_the_files`]: one page more for each GPU does not
/// fit; and a target for which nobody chose a number of spare pages does not start until the
/// options settle its prefix cache.
#[test]
fn a_page_more_and_a_number_that_nobody_chose_are_refused() -> Result<(), std::io::Error> {
    const A_PAGE_MORE: WorldConfig =
        window(MI210_GEMMA3.config.world.window_kept_pages, Some(19_493));
    let root = dir("gemma3-unsaid")?;
    let said = start_on(A_PAGE_MORE, &root, GEMMA, &["--host-cache-pages", "0"])?;
    let last = said.lines().last().unwrap_or_default();
    println!("{last}");
    assert!(
        last.contains("refused: the plans need ")
            && last.contains(" bytes of device memory, over 65958"),
        "{last}"
    );
    for more in [&[][..], &["--prefix-cache", "on"]] {
        let said = start_on(UNSAID, &root, GEMMA, more)?;
        assert!(
            said.contains("its prefix cache is not on with that"),
            "{more:?}: {said}"
        );
    }
    std::fs::remove_dir_all(&root)
}

/// **Options can split the two stores differently**, with slots in host memory beside them: 512
/// spare pages in the sliding-window store leave room for 44,308 pages in the other. The next two
/// tests ask for two pages more.
#[test]
fn its_two_stores_are_split_by_options() -> Result<(), std::io::Error> {
    let root = dir("gemma3-split")?;
    let split = [
        "--window-kept-pages",
        "512",
        "--pages",
        "44308",
        "--host-cache-pages",
        "38000,2048",
    ];
    let said = start_on(OWN, &root, GEMMA, &split)?;
    println!("{said}");
    assert!(
        said.contains(" plans for 2 GPUs, 44308 pages of 16 rows\n")
            && said.contains(": on, 512 pages"),
        "{said}"
    );
    assert!(
        said.lines()
            .last()
            .is_some_and(|l| l.contains("No such file or directory")),
        "{said}"
    );
    std::fs::remove_dir_all(&root)
}

/// Checks that a start with the arguments `more` is refused because its plans are larger than the
/// cards.
fn does_not_fit(name: &str, more: &[&str]) -> Result<(), std::io::Error> {
    let root = dir(name)?;
    let said = start_on(OWN, &root, GEMMA, more)?;
    assert!(
        said.lines()
            .last()
            .is_some_and(|l| l.contains("refused: the plans need ")),
        "{more:?}: {said}"
    );
    std::fs::remove_dir_all(&root)
}

/// Beside 512 spare pages in the sliding-window store two pages more do not fit.
#[test]
fn two_pages_more_beside_another_split_do_not_fit() -> Result<(), std::io::Error> {
    does_not_fit(
        "gemma3-split-more",
        &["--window-kept-pages", "512", "--pages", "44310"],
    )
}

/// Two pages more than the start counts, beside the 1,536 that the window has without a host cache,
/// do not fit.
#[test]
fn two_pages_more_than_its_own_do_not_fit() -> Result<(), std::io::Error> {
    does_not_fit(
        "gemma3-own-more",
        &["--host-cache-pages", "0", "--pages", "38986"],
    )
}

/// The target with pictures, except that it reports two GPUs without looking and opens none.
const PICTURES_NO_GPU: Application = Application {
    card: NO_GPU,
    ..MI210_GEMMA3_PICTURES
};

/// **The target with pictures also gets to the files**, which are not there.
#[test]
fn gemma_3_with_pictures_starts_up_to_the_files() -> Result<(), std::io::Error> {
    let root = dir("gemma3-pictures")?;
    let said = start(&PICTURES_NO_GPU, &root, GEMMA, TWO)?;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.starts_with("coral serve mi210-gemma3-pictures: refused: "),
        "{said}"
    );
    let beside = "a step with prompt tokens while requests are decoding has at most 1024 tokens\n";
    assert!(said.contains(beside), "{said}");
    let together =
        "once 5 requests are waiting for image encoding, up to 3 images are encoded in a row";
    assert!(said.contains(together), "{said}");
    // The options that named another rule are gone, and a start that names one is refused by that
    // name.
    for gone in [
        "--prompt-mix",
        "--short-prompts-pass",
        "--rows-beside-writers",
    ] {
        let more = start(
            &PICTURES_NO_GPU,
            &root,
            GEMMA,
            &[TWO, &[gone, "0"]].concat(),
        )?;
        assert!(
            more.contains(&format!("refused: unknown option `{gone}`")),
            "{more}"
        );
    }
    assert!(
        last.contains("none/gfx90a/manifests: ") && said.contains(" pages of 16 rows\n"),
        "{said}"
    );
    std::fs::remove_dir_all(&root)
}

/// The target with pictures has room for 3,020 more pages on each GPU than it takes. This tests
/// that one page beyond those does not fit.
#[test]
fn more_pages_than_fit_with_pictures_are_refused() -> Result<(), std::io::Error> {
    let root = dir("gemma3-pictures-more")?;
    let world = PICTURES_NO_GPU.config.world;
    let world = WorldConfig {
        max_pages: world.max_pages.map(|n| n + 3_021),
        ..world
    };
    let more = Application {
        config: BootConfig {
            world,
            ..PICTURES_NO_GPU.config
        },
        ..PICTURES_NO_GPU
    };
    let said = start(&more, &root, GEMMA, TWO)?;
    let last = said.lines().last().unwrap_or_default();
    assert!(
        last.contains("refused: the plans need ")
            && last.contains(" bytes of device memory, over 65958"),
        "{last}"
    );
    std::fs::remove_dir_all(&root)
}

/// **Neither a text's plans nor a text's checkpoint take pictures.** Planted: the pictures of the
/// other target over the text's plans, whose rule names no picture, with six layers, which have the
/// same operators; and a checkpoint of a text model.
#[test]
fn pictures_over_the_plans_or_the_checkpoint_of_a_text_are_refused() -> Result<(), std::io::Error> {
    let root = dir("gemma3-pictures-of-a-text")?;
    let six = six_layers();
    let taken = Application {
        pictures: PICTURES_NO_GPU.pictures,
        ..GEMMA_NO_GPU
    };
    let said = start(&taken, &root, &six, TWO)?;
    let why =
        "refused: the mi210-gemma3 target takes pictures, and its plans' decode rule names none\n";
    assert!(said.ends_with(why), "{said}");
    let text = GEMMA.windows(8).filter(|w| w == b"\"gemma3\"").count();
    assert_eq!(text, 1, "the kind of the published model");
    let text = String::from_utf8_lossy(GEMMA).replace("\"gemma3\"", "\"gemma3_text\"");
    let said = start(&PICTURES_NO_GPU, &root, text.as_bytes(), TWO)?;
    assert!(said.contains("a model of the kind `gemma3_text`"), "{said}");
    std::fs::remove_dir_all(&root)
}

/// **The form of a picture comes from the decode rule**, except for the words around it. Planted:
/// places that do not begin right after the vocabulary, the rule of a text, and a rule with a
/// second kind of value.
#[test]
fn the_form_of_a_picture_comes_from_the_rule() {
    let of = MI210_GEMMA3_PICTURES.pictures.expect("it takes pictures");
    let model = MI210_GEMMA3_PICTURES
        .model
        .reference(&mut read_config(GEMMA).expect("a configuration"))
        .expect("a model");
    let words = &model.data.decode[0].attributes;
    let form = of(words).expect("a picture");
    assert_eq!(
        (form.tokens_per_picture, form.most, form.input),
        (256, 8, "value-0")
    );
    assert_eq!(
        form.size,
        PictureSize {
            rows: 896,
            columns: 896
        }
    );
    let mut elsewhere = words.clone();
    elsewhere[17 + 11] += 1;
    let twice = [&words[..], &words[17..]].concat();
    for wrong in [&elsewhere[..], &words[..17], &twice] {
        assert!(of(wrong).is_none());
    }
}
