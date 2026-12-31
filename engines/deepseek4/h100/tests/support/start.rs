//! Starts V4's targets on a host without a GPU, up to the point where the card's files are read.
//! `src/tests.rs` does so with a few layers at each change, `tests/whole.rs` once a day with all
//! 43.
use super::{GPUS, H100_DEEPSEEK4, H100_DEEPSEEK4_DRAFTS, LINES};
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::kernel::{OpPatternWire};
use coral_plan_schema::read_config::read_config;
use coral_planner_lm::plan::halves::split;
use coral_planner_lm::plan::WalkStep;
use coral_planner_lm::walk::Item;
use coral_server_startup::{Application, Card, Listed};

/// The flag of a build for tests. This crate's tests have it: `dev-dependencies` in Cargo.toml
/// turns its feature on.
pub const FLAG: &str = "--unverified-test-build";
pub const PUBLISHED: &str =
    include_str!("../../../../../std/models/configs/deepseek_v4_flash.config.json");
/// The target itself, except that it reports eight GPUs without looking and 1 TiB of host memory,
/// whatever this machine has.
pub const NO_LOOK: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 8, all: 8 }),
        host_memory: || Some(1 << 40),
        ..H100_DEEPSEEK4.card
    },
    ..H100_DEEPSEEK4
};
/// The same for the target with the drafter.
pub const NO_LOOK_DRAFTS: Application = Application {
    card: Card {
        gpus: || Ok(Listed { own: 8, all: 8 }),
        host_memory: || Some(1 << 40),
        ..H100_DEEPSEEK4_DRAFTS.card
    },
    ..H100_DEEPSEEK4_DRAFTS
};
/// The number of layers of the published model.
const ALL: usize = 43;

/// The published configuration cut to its first `layers` layers, at least 5, with the drafter
/// behind them. The drafter starts from the last three layers, as it does from the last three of
/// all 43. Five layers include every kind of layer, and their last three are of the same kinds as
/// the last three of all 43.
pub fn first(layers: usize) -> String {
    let (head, rest) = PUBLISHED
        .split_once("\"compress_ratios\": [")
        .expect("the ratios");
    let (ratios, tail) = rest.split_once(']').expect("their end");
    let all: Vec<&str> = ratios.split(',').map(str::trim).collect();
    let few = [&all[..layers], &all[ALL..]].concat().join(", ");
    let mut text = format!("{head}\"compress_ratios\": [{few}]{tail}");
    let [a, b, c] = [layers - 3, layers - 2, layers - 1];
    let numbers = [
        (
            format!("\"num_hidden_layers\": {ALL}"),
            format!("\"num_hidden_layers\": {layers}"),
        ),
        (
            "\"dspark_target_layer_ids\": [40, 41, 42]".to_string(),
            format!("\"dspark_target_layer_ids\": [{a}, {b}, {c}]"),
        ),
    ];
    for (whole, less) in numbers {
        assert_eq!(text.matches(&whole).count(), 1, "{whole}");
        text = text.replace(&whole, &less);
    }
    text
}

/// The directories that a start is given: the kernel tree, the code objects and the vendor's files.
pub struct Given<'a> {
    pub kernels: &'a str,
    pub objects: &'a str,
    pub vendor: &'a str,
}

/// What a start of `target` prints, over a checkpoint that has only `config`. `given`: the card's
/// files; `None`: paths that do not exist. The start must end in a refusal.
pub fn start_of(
    target: &Application,
    name: &str,
    config: &str,
    given: Option<Given<'_>>,
    more: &[&str],
) -> std::io::Result<String> {
    let root = std::env::temp_dir().join(format!(
        "coral-deepseek-h100-v4-{name}-{}",
        std::process::id()
    ));
    std::fs::create_dir_all(&root)?;
    std::fs::write(root.join("config.json"), config)?;
    let pins = coral_server_command::pins_text([(
        "config.json",
        (target.card.root.file_digest)(config.as_bytes()),
    )]);
    std::fs::write(root.join(coral_server_command::PINS), pins)?;
    let [at, none] = [root.clone(), root.join("none")].map(|p| p.display().to_string());
    let Given {
        kernels,
        objects,
        vendor,
    } = given.unwrap_or(Given {
        kernels: &none,
        objects: &none,
        vendor: &none,
    });
    let (nccl, tuner) = (
        format!("{vendor}/libnccl.so.2"),
        format!("{vendor}/coral_tuner.so"),
    );
    let mut words = vec![
        "serve",
        target.name,
        &at,
        "127.0.0.1:0",
        "--kernels",
        kernels,
        "--objects",
        objects,
    ];
    words.extend([
        "--cuda",
        vendor,
        "--lt-root",
        vendor,
        "--nccl",
        &nccl,
        "--tuner",
        &tuner,
    ]);
    words.extend(more);
    let args: Vec<String> = words.into_iter().map(str::to_string).collect();
    let mut out = vec![];
    let run = if more.contains(&FLAG) {
        coral_server_command::run
    } else {
        coral_server_command::run_without_flag
    };
    let code = run(&args, &[target], &mut out)?;
    std::fs::remove_dir_all(&root)?;
    let said = String::from_utf8_lossy(&out).into_owned();
    if said.contains("plan builder: ") {
        println!(
            "{}",
            at_the_refusal(config, &said).unwrap_or_else(|why| format!("no steps to print: {why}"))
        );
    }
    assert_eq!(code, coral_server_command::REFUSED, "{said}");
    Ok(said)
}

/// **What was being planned when the plan builder refused a step**: up to 24 steps of that card
/// from the refused one on, each with its operator, the operator's words, its length and its part.
/// Then the three contracts that cover the most of these steps, each with the first operator that
/// it still wants. The match looks at words, lengths and what a step does, not at the part: the
/// builder asks with a part of its own.
fn at_the_refusal(config: &str, said: &str) -> Result<String, String> {
    let number = |after: &str| -> Option<u64> {
        said.split(after)
            .nth(1)?
            .split(|c: char| !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    };
    let node = number("node: (").ok_or("the refusal names no node")?;
    let rank = number("rank: ").or_else(|| number("index: ")).unwrap_or(0);
    let source = read_config(config.as_bytes()).map_err(|e| format!("{e:?}"))?;
    let mut graph = H100_DEEPSEEK4
        .model
        .read(source)
        .map_err(|e| format!("{e:?}"))?
        .graph;
    let steps = split(&mut graph, LINES, GPUS as u64)?.steps(&graph)?;
    let at = steps
        .iter()
        .position(|s| s.rank == rank && s.item.node().0 == node)
        .ok_or("no step of that node")?;
    let steps: Vec<&WalkStep> = steps[at..]
        .iter()
        .take_while(|s| s.rank == rank)
        .take(24)
        .collect();
    let row = |s: &WalkStep| &graph.ops[s.op as usize];
    let mut out = format!("AT THE REFUSAL, card {rank}, step {at} of the walk:\n");
    for s in &steps {
        out += &format!(
            "  {:?} {} {:?}, {} numbers, {:?}\n",
            s.item,
            row(s).id,
            row(s).attributes,
            s.len,
            s.part
        );
    }
    let fits = |(p, s): &(&OpPatternWire, &&WalkStep)| {
        let does = match s.item {
            Item::Compute(_) => p.mode == OpModeWire::Compute,
            Item::Store(_) => matches!(p.mode, OpModeWire::Store(_)),
            Item::Gather(_) => p.mode == OpModeWire::Gather,
        };
        let (rules, words) = (&p.words, &row(s).attributes);
        does && p.op == row(s).id
            && p.len.admits(s.len)
            && rules.len() == words.len()
            && rules.iter().zip(words).all(|(r, w)| r.admits(*w))
    };
    let taken = |ops: &[OpPatternWire]| ops.iter().zip(&steps).take_while(fits).count();
    let mut near: Vec<_> = (H100_DEEPSEEK4.catalog)()
        .entries
        .into_iter()
        .map(|e| (taken(&e.covers.ops), e))
        .collect();
    near.sort_by_key(|(n, _)| std::cmp::Reverse(*n));
    for (n, e) in near.iter().take(3) {
        let next = e
            .covers
            .ops
            .get(*n)
            .map(|p| format!("{:?} {} {:?}, {:?} numbers", p.mode, p.op, p.words, p.len));
        let next = next.unwrap_or("nothing: it takes them all".to_string());
        out += &format!(
            "NEAR {}: {n} of its {}; it wants next {next}\n",
            e.id,
            e.covers.ops.len()
        );
    }
    Ok(out)
}
