//! What the tests of the H100's servers share, whichever model they serve: a start without a GPU,
//! what no kernel of the card covers, and the bytes that a model needs. For tests alone.
#![forbid(unsafe_code)]

use coral_planner_lm::plan::frame::{Pool, PoolRegion, PoolUnits};
use coral_planner_lm::plan::halves::{split, split_on_one};
use coral_planner_lm::plan::{survey, Target};
use coral_planner_lm::walk::Item;
use coral_plan_schema::experts::SLICE;
use coral_plan_schema::graph::Node;
use coral_plan_schema::halves::DeviceOpSplit;
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::model::WeightSourceWire;
use coral_plan_schema::read_config::read_config;
use coral_plan_schema::select::SelectError;
use coral_plan_schema::token_step::{elements, PromptForm, RegionWire, TokenModel};
use coral_server_startup::{Application, Card, Files, Listed};
use coral_plan_schema::open::NamedFile;
use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

/// The bytes of an entry of the block table.
const ENTRY: u64 = 8;
/// The word that starts a server for tests. A crate whose tests give it asks for
/// coral-server-command's feature `unverified-test-build` in its own `dev-dependencies`: this crate
/// turns it on for nobody.
pub const FLAG: &str = "--unverified-test-build";

/// `card`, but that it finds eight GPUs without looking, and has 1 TiB of host memory whatever this
/// machine has.
pub const fn finds_eight(card: Card) -> Card {
    Card {
        gpus: || Ok(Listed { own: 8, all: 8 }),
        host_memory: || Some(1 << 40),
        ..card
    }
}

/// The files of `from` in the tree, as the boot reads them; one made-up file for a list of an
/// installed library, which is not in the tree.
///
/// # Errors
/// A file that cannot be read.
pub fn in_the_tree(from: &Files) -> std::io::Result<Vec<NamedFile>> {
    let Files::CommittedList(list) = from else {
        return Ok(vec![NamedFile {
            name: "made-up".into(),
            bytes: vec![1],
        }]);
    };
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../std/kernels/h100");
    let paths = list
        .lines()
        .filter(|l| !l.starts_with('#'))
        .filter_map(|l| l.split(' ').nth(1));
    paths
        .map(|p| {
            Ok(NamedFile {
                name: p.rsplit('/').next().unwrap_or(p).into(),
                bytes: std::fs::read(root.join(p))?,
            })
        })
        .collect()
}

/// The model of `target` that `config` describes.
pub fn model(target: &Application, config: &[u8]) -> Result<TokenModel, String> {
    let source = read_config(config).map_err(|e| format!("byte {}: {}", e.at, e.what))?;
    target.model.read(source).map_err(|e| format!("{e:?}"))
}

/// What `coral serve` prints for `target`, `config` and the words `more`. It is refused, as each
/// start here is. No file of the target is there.
pub fn start(
    target: &Application,
    root: &Path,
    config: &[u8],
    more: &[&str],
) -> std::io::Result<String> {
    std::fs::create_dir_all(root)?;
    std::fs::write(root.join("config.json"), config)?;
    std::fs::write(
        root.join(coral_server_command::PINS),
        coral_server_command::pins_text([("config.json", (target.card.root.file_digest)(config))]),
    )?;
    let [at, none] = [root.to_path_buf(), root.join("none")].map(|p| p.display().to_string());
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
    Ok(String::from_utf8_lossy(&out).into_owned())
}

/// A directory of the test's own.
pub fn root(name: &str) -> PathBuf {
    std::env::temp_dir().join(format!("coral-h100-starts-{name}-{}", std::process::id()))
}

/// A piece of work without a kernel: the class, the place in its step, the work and its sizes.
pub type Missing = (usize, usize, String, Vec<u64>);

/// How a target's plans cut work in two: how each operator is halved, then the nodes that are.
/// `None`: it computes everything whole, as
/// [`Parallelism::ONE`](coral_planner_lm::plan::halves::Parallelism::ONE). The caller says which:
/// it knows its model.
pub type Halves<'a> = Option<(&'a [DeviceOpSplit], &'a [NodeIxWire])>;

/// The work, with its sizes, that no kernel of the target covers in a step of its class: the plan
/// builder's own answer at every step, past each missing one ([`survey`]), class by class and in
/// the order of a step. An operator's name alone is its computation; the write of its value into a
/// page and the gather of its emitting rows say so before the name.
pub fn missing(
    target: &Application,
    config: &[u8],
    halves: Halves<'_>,
) -> Result<Vec<Missing>, String> {
    let m = &model(target, config)?;
    let (catalog, fixed) = ((target.catalog)(), (target.card.root.constants)());
    let page = target.config.world.page_rows;
    let region = |r: &RegionWire| {
        let states = m.stores[r.store as usize].cells;
        let (cells, units) = states.map_or((page, PoolUnits::Pages(ParamIxWire(0))), |n| {
            (n, PoolUnits::Fixed(state_units(target)))
        });
        PoolRegion {
            store: r.store,
            cells_per_unit: cells,
            unit_bytes: cells * r.cell_bytes,
            units,
            steps_read: None,
            stated: r.has_stated_values,
        }
    };
    let at = Target {
        device_kind: fixed.device_kind,
        backend: fixed.backend,
        ranks: vec![fixed.first_gpu],
        classes: catalog.classes_on(1).map(<[_]>::to_vec).unwrap_or_default(),
        pool: Pool {
            regions: m.regions.iter().map(region).collect(),
            once: false,
        },
        pages: vec![(1, 1)],
        slots: fixed.max_requests,
        width: std::num::NonZeroU64::MIN,
        silent_steps: m.prompt == PromptForm::OneToken,
        copy_digest: fixed.copy_digest,
        host_copy_digest: fixed.host_copy_digest.to_vec(),
        host_read_digest: fixed.host_read_digest.to_vec(),
        host_slice_digest: fixed.host_slice_digest.to_vec(),
    };
    let layer_of = |n: NodeIxWire| m.region_of.get(n.0 as usize).copied().flatten();
    let mut graph = m.graph.clone();
    let split = match halves {
        None => split(&mut graph, &[], 1)?,
        Some((how, halved)) => split_on_one(&mut graph, how, halved)?,
    };
    let layout = split.layout(m, &graph, &layer_of)?;
    assert!(!at.classes.is_empty());
    let of_class = |class: usize| {
        // The survey numbers the steps of the class: without a table of picks every row emits, and
        // nothing is gathered.
        let picks = at.silent_steps || at.classes[class].tokens > at.classes[class].requests;
        let steps: Vec<_> = layout
            .steps
            .iter()
            .filter(|s| picks || s.joint || !matches!(s.item, Item::Gather(_)))
            .collect();
        survey(&layout, &catalog, &at, class)
            .into_iter()
            .filter_map(move |(at, answer)| match answer.err()? {
                SelectError::Uncovered(u) => {
                    let what = match steps[at].item {
                        Item::Compute(_) => u.op,
                        Item::Store(_) => format!("store of {}", u.op),
                        Item::Gather(_) => format!("gather of {}", u.op),
                    };
                    Some((class, at, what, u.words))
                }
                other => Some((class, at, format!("{other:?}"), vec![])),
            })
    };
    Ok((0..at.classes.len()).flat_map(of_class).collect())
}

/// The units of a store of states: as many as `target` says, or one for each request held and unit
/// 0, which is nobody's.
fn state_units(target: &Application) -> u64 {
    target
        .config
        .world
        .recurrent_states
        .unwrap_or(1 + (target.card.root.constants)().max_requests)
}

/// The bytes that a card needs for a model. A kernel's own scratch is not in them.
pub struct Needed {
    /// The weights: 4 bytes a number where the checkpoint has `F32`, and 2 for every other format.
    pub weights: u64,
    /// The recurrent states that its stores keep.
    pub recurrent_states: u64,
    /// One page of every layer that keeps its values in pages.
    pub page: u64,
    /// The block table.
    pub table: u64,
    /// Every value that a step of two rows makes, at 8 bytes a number and none in the place of
    /// another.
    pub values: u64,
    /// The most that the plans of a start may take.
    pub limit: u64,
}

impl Needed {
    /// What `target` needs for `m`.
    pub fn of(target: &Application, m: &TokenModel) -> Needed {
        let (page_rows, fixed) = (
            target.config.world.page_rows,
            (target.card.root.constants)(),
        );
        let wide = |dtype: &str| if dtype == "F32" { 4 } else { 2 };
        // A row may name several tensors, an expert each.
        let row = |w: &WeightSourceWire| {
            w.tensors.iter().map(|t| elements(&t.shape)).sum::<u64>() * wide(&w.dtype)
        };
        let leaves: BTreeSet<u64> = m.reference.data.weights.iter().map(|w| w.node.0).collect();
        // A half of a weight is no value of a step: the experts' kernels read it where it lies in
        // the weight.
        let half = |n: &Node| {
            m.graph.ops[n.op].id == SLICE
                && n.inputs.iter().all(|(from, _)| leaves.contains(&from.0))
        };
        let made = (0..)
            .zip(&m.graph.nodes)
            .filter(|(n, node)| !leaves.contains(n) && !half(node));
        let cells = |r: &RegionWire| m.stores[r.store as usize].cells;
        Needed {
            weights: m.reference.data.weights.iter().map(row).sum(),
            recurrent_states: state_units(target)
                * m.regions
                    .iter()
                    .filter_map(|r| Some(cells(r)? * r.cell_bytes))
                    .sum::<u64>(),
            page: page_rows
                * m.regions
                    .iter()
                    .filter(|r| cells(r).is_none())
                    .map(|r| r.cell_bytes)
                    .sum::<u64>(),
            table: fixed.max_requests * m.max_context_tokens.div_ceil(page_rows) * ENTRY,
            values: made.map(|(_, n)| 2 * n.len * 8).sum(),
            limit: fixed.max_plan_device_bytes,
        }
    }

    /// Whether the plans' limit has room for all of it with `pages` pages.
    pub fn fits(&self, pages: u64) -> bool {
        self.weights + self.recurrent_states + self.table + self.values + pages * self.page
            <= self.limit
    }

    /// The most pages that the limit has room for. One more does not fit, which each caller plants.
    pub fn most(&self) -> u64 {
        let rest = self.weights + self.recurrent_states + self.table + self.values;
        (self.limit - rest) / self.page
    }
}

/// **`target` is not served, and a start for tests says each piece that is missing**, then stops at
/// the first work of a step that has no kernel.
pub fn is_refused_by_what_it_lacks(
    target: &Application,
    config: &[u8],
    halves: Halves<'_>,
) -> std::io::Result<()> {
    let (root, name) = (root(&format!("{}-lacks", target.name)), target.name);
    let served = start(target, &root, config, &[])?;
    assert!(
        served.contains(&format!("({} stand-ins, ", target.stand_ins.len())),
        "{served}"
    );
    let for_tests = start(target, &root, config, &[FLAG])?;
    for row in target.stand_ins {
        assert!(
            for_tests.contains(&format!("stand-in: {row}\n")),
            "{row}: {for_tests}"
        );
    }
    let last = for_tests.lines().last().unwrap_or_default();
    assert!(
        last.starts_with(&format!("coral serve {name}: refused: ")),
        "{last}"
    );
    if let Some((class, at, what, _)) = missing(target, config, halves)
        .map_err(std::io::Error::other)?
        .first()
    {
        assert!(
            last.contains(&format!(
                "plan builder: Select {{ class: {class}, at: {at}, "
            )),
            "{what}: {last}"
        );
    }
    std::fs::remove_dir_all(&root)
}
