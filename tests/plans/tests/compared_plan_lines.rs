//! **The line of each step plan of the MI210's servers that a card compares**, by the pages of a
//! plain start: `SERVER <name>`, then `PLAN <line>` for each, on the test's output.
//! `tools/hardware/compared-replays` takes its lists from here before a card is used, and the
//! program on the card has to name the same. The names and the pages are those of `runs.toml`
//! there; its own test holds the two together.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]

#[path = "../support/as_started.rs"]
#[allow(
    dead_code,
    reason = "the targets with their models; the rest is other tests'"
)]
mod as_started;
#[path = "support/planner_of_any.rs"]
#[allow(
    clippy::duplicate_mod,
    reason = "the module above has its own, and shows it to nobody"
)]
mod planner_of;

use coral_planner_lm::plan::Plans;
use coral_server_startup::{Application, Options};
use coral_test_plans::start::{started, step_sizes};

/// A server whose plans a card compares.
struct Server {
    /// Its name in `runs.toml`.
    name: &'static str,
    /// Its target.
    target: &'static str,
    /// How many GPUs it has.
    gpus: usize,
    /// The pages of the whole text and of the window, where a start is told them.
    pages: Option<(u64, Option<u32>)>,
}

const SERVERS: [Server; 5] = [
    Server {
        name: "llama-one",
        target: "mi210",
        gpus: 1,
        pages: None,
    },
    Server {
        name: "llama-two",
        target: "mi210",
        gpus: 2,
        pages: None,
    },
    Server {
        name: "gemma",
        target: "mi210-gemma3",
        gpus: 2,
        pages: Some((41_646, Some(1_024))),
    },
    Server {
        name: "gemma-pictures",
        target: "mi210-gemma3-pictures",
        gpus: 2,
        pages: Some((24_020, Some(1_024))),
    },
    Server {
        name: "drafter",
        target: "mi210-drafter",
        gpus: 2,
        pages: Some((24_000, None)),
    },
];

/// The plans of `target` over the model of `text`: as a start without an option has them, or with
/// so many `pages` of the whole text and of the window.
fn plans_of(
    target: &Application,
    text: &str,
    pages: Option<(u64, Option<u32>)>,
) -> Result<Plans, String> {
    let planner = planner_of::planner_of(target)?;
    let Some((pages, window)) = pages else {
        return Ok(started(target, planner, text)?.plans);
    };
    let mut told = *target;
    if window.is_some() {
        told.config.world.window_kept_pages = window;
    }
    let options = Options::default();
    let sizing = told.sizing(text.as_bytes(), &options, None)?;
    let at = sizing.placement(pages, false)?;
    planner(sizing.source, &sizing.model, &sizing.catalog, &at)
}

/// Each server has a line for each plan that runs a step, and no two have one hash.
#[test]
fn each_servers_lines_are_printed() {
    let on_card = as_started::on_card("mi210").expect("the targets");
    for Server {
        name,
        target,
        gpus,
        pages,
    } in SERVERS
    {
        let (target, config) = on_card
            .iter()
            .find(|(t, _)| t.name == target && t.config.world.devices == gpus)
            .expect("a target of that name and size");
        let plans = plans_of(target, config, pages).expect("plans");
        let sizes = step_sizes(&plans);
        let lines =
            coral_plan_schema::steps::lines(&plans.deployment, &sizes, coral_tcb::digest::sha256)
                .expect("lines");
        let hashes: std::collections::BTreeSet<_> = lines
            .iter()
            .filter_map(|l| l.line.split(' ').nth(3))
            .collect();
        assert!(!lines.is_empty() && hashes.len() == lines.len(), "{name}");
        println!("SERVER {name}");
        lines.iter().for_each(|l| println!("PLAN {}", l.line));
    }
}
