//! **Small models on an H100**, each a served target cut to what the fake driver can hold: Llama
//! 3.1 ([`llama`]), Qwen3.6-35B-A3B in bf16 and in FP8, and DeepSeek-V2-Lite. Each one's plans are
//! made by its target's own builder, and its files are stand-ins, as `stand_in` says. The small
//! Llama has small widths as well; the others have few layers at the published widths.
use crate::small::{cut_build, cut_catalog, matrices, planned, as_started, text_of, with_an_end};
use crate::stand_in::{line, manifests, read, StandIn, TableTexts, H100};
use coral_kernel_h100::declared::table_digest_of;
use coral_plan_schema::planned::PlannedDeployment;
use coral_device_h100::pins::{KERNELS, PICKS, STRUCTS};
use coral_plan_schema::data::{DeploymentWire, LaunchWire};
use coral_plan_schema::kernel::{BuiltWire, KernelCatalogWire, NeedWire};
use coral_plan_schema::model::WeightSourceWire;
use coral_server_startup::{Application, BootConfig, OwnHostCache, WorldConfig};
use coral_deepseek2_h100::drafter::H100_DEEPSEEK_DRAFTER;
use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_qwen36_h100::H100_QWEN36;
use coral_qwen36_h100_fp8::{H100_QWEN36_FP8, H100_QWEN36_FP8_SPECULATIVE};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;
use std::sync::LazyLock;

/// What a start of the H100 gives as `--kernels`, in the checkout this was built from.
const TREE: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../../std/kernels/h100");

/// The H100's catalog at the small widths.
pub fn catalog() -> KernelCatalogWire {
    fn build(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
        static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(H100.target.catalog);
        cut_build(&SERVED, need)
    }
    cut_catalog((H100.target.catalog)(), build)
}

/// The model's `config.json`, of one layer, or of as many as `CORAL_FAKE_LAYERS` says. The end of a
/// text is one of its own tokens.
///
/// # Errors
/// As [`text_of`], or the published one does not say that token once.
pub fn text() -> Result<String, String> {
    let layers = std::env::var("CORAL_FAKE_LAYERS")
        .ok()
        .and_then(|n| n.parse().ok());
    with_an_end(&text_of(layers.unwrap_or(1))?)
}

/// **A model of the H100's that the fake driver can hold**: a target, cut to what is small enough.
pub struct SmallServed {
    /// The target as it is served, with the small catalog.
    pub target: Application,
    /// The model's `config.json`.
    pub text: String,
    /// What it is opened from.
    pub small: Small,
}

/// The small Llama, as a target.
///
/// # Errors
/// As [`small`].
pub fn llama() -> Result<SmallServed, String> {
    Ok(SmallServed {
        target: Application {
            catalog,
            ..H100.target
        },
        text: text()?,
        small: small()?,
    })
}

/// **The small Llama with one kernel that was built for a cluster of two blocks**, which no served
/// kernel of Llama's is: its manifest says so, and the plans launch it as they did. If `whole`, it
/// is one whose launches have an even number of blocks along x at every size, and else one with a
/// launch of an odd number.
///
/// # Errors
/// As [`llama`], or the plans launch no such kernel.
pub fn llama_in_clusters(whole: bool) -> Result<SmallServed, String> {
    let mut of = llama()?;
    let planned = planned(&of.target, &of.text, &catalog())?;
    // What is left of the blocks along x over whole clusters, if it is one number at every size.
    let left = |l: &LaunchWire| {
        let x = l
            .grid
            .first()
            .filter(|x| x.words.is_empty() && x.linear.stride_terms.is_empty())?;
        x.linear
            .terms
            .iter()
            .all(|t| t.0 % 2 == 0)
            .then_some(x.linear.constant % 2)
    };
    let mut lefts: BTreeMap<Vec<u8>, Vec<Option<i64>>> = BTreeMap::new();
    for l in planned
        .plans
        .deployment
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches)
    {
        lefts.entry(l.digest.clone()).or_default().push(left(l));
    }
    let wanted = |of: &[Option<i64>]| match whole {
        true => of.iter().all(|x| *x == Some(0)),
        false => of.contains(&Some(1)),
    };
    let some: BTreeSet<Vec<u8>> = lefts
        .into_iter()
        .filter(|(_, of)| wanted(of))
        .map(|(d, _)| d)
        .collect();
    let name = of.small.made.built_for(&H100, &some, [2, 1, 1])?;
    eprintln!("{name}: built for a cluster of 2 x 1 x 1 blocks");
    Ok(of)
}

/// Qwen3.6-35B-A3B with the first four of its 40 layers, three recurrent and one that attends, at
/// the published widths. Its plans launch the served kernels' stand-ins. Its files are taken from
/// the kernel table by the plans' digests: the lists of what an H100 server opens do not have them
/// all.
///
/// # Errors
/// The published configuration is not as this reads it, or the plans were not built: why.
pub fn qwen36() -> Result<SmallServed, String> {
    four_layers(
        H100_QWEN36,
        include_str!("../../../std/models/configs/qwen36_35b_a3b.config.json"),
    )
}

/// The same four layers of the FP8 checkpoint, by that checkpoint's own target.
///
/// # Errors
/// As [`qwen36`].
pub fn qwen36_fp8() -> Result<SmallServed, String> {
    four_layers(
        H100_QWEN36_FP8,
        include_str!("../../../std/models/configs/qwen36_35b_a3b_fp8.config.json"),
    )
}

/// Three layers of [`qwen36`], two recurrent and one that attends, for a server: a start writes and
/// hashes every weight.
///
/// # Errors
/// As [`qwen36`].
pub fn qwen36_three_layers() -> Result<SmallServed, String> {
    let whole = include_str!("../../../std/models/configs/qwen36_35b_a3b.config.json");
    layers(
        H100_QWEN36,
        whole,
        3,
        r#""linear_attention","linear_attention","full_attention""#,
    )
}

/// Two layers of [`qwen36_fp8`], one recurrent and one that attends, for a server.
///
/// # Errors
/// As [`qwen36`].
pub fn qwen36_fp8_two_layers() -> Result<SmallServed, String> {
    two_layers(
        H100_QWEN36_FP8,
        include_str!("../../../std/models/configs/qwen36_35b_a3b_fp8.config.json"),
    )
}

/// The same two, and the checkpoint's own small network that proposes tokens behind them, by the
/// target with speculative decoding. That network is a third layer.
///
/// # Errors
/// As [`qwen36`].
pub fn qwen36_fp8_speculative() -> Result<SmallServed, String> {
    let config = BootConfig {
        world: WITHOUT_HOST_CACHE,
        ..H100_QWEN36_FP8_SPECULATIVE.config
    };
    let target = Application {
        config,
        ..H100_QWEN36_FP8_SPECULATIVE
    };
    two_layers(
        target,
        include_str!("../../../std/models/configs/qwen36_35b_a3b_fp8.config.json"),
    )
}

/// The small server with speculative decoding runs as its target does, but without the host cache,
/// which the target has without being asked. A test program that wants chats to rest in the host's
/// memory turns it on itself, so that each program asks one thing of them.
const WITHOUT_HOST_CACHE: WorldConfig = WorldConfig {
    host_cache_pages: OwnHostCache::NONE,
    ..H100_QWEN36_FP8_SPECULATIVE.config.world
};

/// The plans of `served`, as a start gets them from its target.
///
/// # Errors
/// The model or the plan builder refuses.
pub fn plans_of(served: &SmallServed) -> Result<PlannedDeployment, String> {
    let catalog = (served.target.catalog)();
    Ok(planned(&served.target, &served.text, &catalog)?.plans)
}

fn two_layers(target: Application, whole: &str) -> Result<SmallServed, String> {
    layers(target, whole, 2, r#""linear_attention","full_attention""#)
}

/// The four kinds of layer that the published configuration repeats ten times.
const KINDS: &str = r#""linear_attention","linear_attention","linear_attention","full_attention""#;

fn four_layers(target: Application, whole: &str) -> Result<SmallServed, String> {
    layers(target, whole, 4, KINDS)
}

/// `target` with the first `count` layers of the model in `whole`, of the kinds `kinds`.
fn layers(
    target: Application,
    whole: &str,
    count: u32,
    kinds: &str,
) -> Result<SmallServed, String> {
    let once = |text: &str, old: &str, new: &str| match text.matches(old).count() {
        1 => Ok(text.replace(old, new)),
        n => Err(format!("the published configuration says {old} {n} times")),
    };
    let text = once(
        whole,
        r#""num_hidden_layers":40"#,
        &format!(r#""num_hidden_layers":{count}"#),
    )?;
    // The last of them attends, and the configuration says at what interval one does.
    let text = once(
        &text,
        r#""full_attention_interval":4"#,
        &format!(r#""full_attention_interval":{count}"#),
    )?;
    let text = once(
        &text,
        &format!("[{}]", [KINDS; 10].join(",")),
        &format!("[{kinds}]"),
    )?;

    of_its_launches(target, text)
}

/// DeepSeek-V2-Lite with the first three of its 27 layers, one of them without experts, at the
/// published widths, as [`qwen36`].
///
/// # Errors
/// As [`qwen36`].
pub fn deepseek() -> Result<SmallServed, String> {
    of_its_launches(H100_DEEPSEEK, three_layers()?)
}

/// The same three layers with the trained draft head beside them, at its published widths.
///
/// # Errors
/// As [`qwen36`].
pub fn deepseek_head() -> Result<SmallServed, String> {
    let head = include_str!("../../../std/models/configs/eagle_deepseek_v2_lite.config.json");
    of_its_launches(
        H100_DEEPSEEK_DRAFTER,
        three_layers()?.replacen('{', &format!("{{\"drafter\": {head},"), 1),
    )
}

/// The configuration of DeepSeek-V2-Lite's first three layers.
fn three_layers() -> Result<String, String> {
    let whole = include_str!("../../../std/models/configs/deepseek_v2_lite.config.json");
    let layers = r#""num_hidden_layers":27"#;
    match whole.matches(layers).count() {
        1 => Ok(whole.replace(layers, r#""num_hidden_layers":3"#)),
        n => Err(format!(
            "the published configuration says {layers} {n} times"
        )),
    }
}

/// `target` with the model in `text`, and of the kernel table the files that its plans launch.
///
/// # Errors
/// The plans were not built, or a file of the table is not as this reads it: why.
pub fn of_its_launches(target: Application, text: String) -> Result<SmallServed, String> {
    of_its_launches_on(1, target, text)
}

/// [`of_its_launches`], of the plans for `gpus` GPUs.
///
/// # Errors
/// As [`of_its_launches`].
pub fn of_its_launches_on(
    gpus: usize,
    target: Application,
    text: String,
) -> Result<SmallServed, String> {
    let planned = as_started(gpus, &target, &text, &(target.catalog)())?;
    let made = files_of(&planned.plans.deployment, str::to_string)?;
    Ok(SmallServed {
        target,
        text,
        small: Small {
            made,
            weights: planned.reference.data.weights,
        },
    })
}

/// The stand-ins of what `plan` launches of the kernel table, each pick's text as `pick` changes
/// it. A collective has none: it keeps the launch digest of the pinned library.
///
/// # Errors
/// A file of the table is not as this reads it.
pub fn files_of(plan: &DeploymentWire, pick: impl Fn(&str) -> String) -> Result<StandIn, String> {
    let launches = plan
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches);
    // Two entries may have one launch digest and another block each, and the fake takes the first
    // that is registered: only those of a launch's own block go in.
    let of = |l: &LaunchWire| {
        (
            l.digest.clone(),
            l.block.iter().map(|b| b.linear.constant).product(),
        )
    };
    let launched: BTreeSet<(Vec<u8>, i64)> = launches.map(of).collect();
    let wanted = |text: &str| -> Result<bool, String> {
        let Some(digest) = table_digest_of(line(text, "entry")?) else {
            return Ok(false);
        };
        let block = line(text, "block").ok().and_then(|b| b.parse::<i64>().ok());
        Ok(launched
            .iter()
            .any(|l| l.0 == digest && block.is_none_or(|b| b == l.1)))
    };
    let tree = Path::new(TREE).join("kernels");
    let folder = |at: &Path| -> Result<Vec<(String, String)>, String> {
        let all = manifests(at)?
            .into_iter()
            .map(|(name, text)| Ok((wanted(&text)?, (name, text))));
        Ok(all
            .collect::<Result<Vec<_>, String>>()?
            .into_iter()
            .filter(|x| x.0)
            .map(|x| x.1)
            .collect())
    };
    let (mut kernels, mut struct_tables) = (vec![], vec![]);
    let mut sets: Vec<_> = std::fs::read_dir(&tree)
        .and_then(Iterator::collect::<Result<Vec<_>, _>>)
        .map_err(|e| format!("{}: {e}", tree.display()))?
        .into_iter()
        .map(|d| d.path())
        .filter(|d| {
            d.join("manifests").is_dir() && !d.ends_with("cublaslt") && !d.ends_with("nccl")
        })
        .collect();
    sets.sort();
    for set in &sets {
        for (name, text) in folder(&set.join("manifests"))? {
            struct_tables.extend(fields_of(set, &text)?);
            kernels.push((name, text));
        }
    }
    // A real server's list is not cut to what its model launches, so it has struct tables, and an
    // empty group of files is refused. So if no launched kernel takes a struct, one kernel that
    // does comes beside them.
    for set in &sets {
        if !struct_tables.is_empty() {
            break;
        }
        for (name, text) in manifests(&set.join("manifests"))? {
            if let Some(table) = fields_of(set, &text)? {
                struct_tables.push(table);
                kernels.push((name, text));
                break;
            }
        }
    }
    kernels.sort();
    struct_tables.sort();
    let table = TableTexts {
        kernels,
        struct_tables,
        picks: folder(&tree.join("cublaslt/manifests"))?,
        runtime: read(&tree.join("cuda/closure-files"))?,
        matrix_library: read(&tree.join("cublaslt/library-files"))?,
    };
    table.stand_ins(H100, pick)
}

/// The table of the struct that the kernel of the manifest `text` takes, in the set of kernels
/// `set`, if it takes one.
fn fields_of(set: &Path, text: &str) -> Result<Option<(String, String)>, String> {
    let name = format!("{}.fields", line(text, "entry")?);
    let at = set.join("structs").join(&name);
    at.exists().then(|| Ok((name, read(&at)?))).transpose()
}

/// What the small Llama on an H100 is opened from.
pub struct Small {
    /// The stand-ins of the files that its plans launch.
    pub made: StandIn,
    /// Its weights.
    pub weights: Vec<WeightSourceWire>,
}

/// The files that `list` names, each by its name and text, of the entries that `wanted` takes.
fn listed(list: &str, wanted: impl Fn(&str) -> bool) -> Result<Vec<(String, String)>, String> {
    let file = |line: &str| {
        let mut words = line.split(' ');
        let (entry, path) = words
            .next()
            .zip(words.next())
            .ok_or(format!("{line}: a line without a path"))?;
        let name = path.rsplit('/').next().unwrap_or(path).to_string();
        Ok(match wanted(entry) {
            true => Some((name, read(&Path::new(TREE).join(path))?)),
            false => None,
        })
    };
    list.lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| file(l).transpose())
        .collect()
}

/// **The small Llama on an H100.**
///
/// # Errors
/// The plans were not built: why. Or a listed file is not in the tree.
pub fn small() -> Result<Small, String> {
    let planned = planned(&H100.target, &text()?, &catalog())?;
    let launches = planned
        .plans
        .deployment
        .contracts
        .iter()
        .flat_map(|c| &c.events)
        .flat_map(|e| &e.launches);
    let digests: BTreeSet<Vec<u8>> = launches.map(|l| l.digest.clone()).collect();
    let wanted =
        |entry: &str| table_digest_of(entry).is_some_and(|d| digests.contains(d.as_slice()));

    let table = TableTexts {
        kernels: listed(KERNELS, wanted)?,
        struct_tables: listed(STRUCTS, wanted)?,
        picks: listed(PICKS, wanted)?,
        runtime: read(&Path::new(TREE).join("kernels/cuda/closure-files"))?,
        matrix_library: read(&Path::new(TREE).join("kernels/cublaslt/library-files"))?,
    };
    Ok(Small {
        made: table.stand_ins(H100, matrices)?,
        weights: planned.reference.data.weights,
    })
}
