//! **The plans of every target that `coral serve` lists**, on each number of its GPUs, as a start
//! builds them ([`as_started`]): for the tests of the launched objects and of the vendors' grids.
//! Those that were withdrawn (`coral_cli::WITHDRAWN`) or are being built (`coral_cli::UNFINISHED`)
//! with them, so that nothing else is missing when they come back.
use coral_plan_ir::data::DeploymentData;
use coral_plan_verifier::from_wire::deployment_of;
use coral_planner_lm::plan::Plans;
use coral_server_startup::Application;
use std::collections::BTreeMap;
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

#[path = "as_started.rs"]
#[allow(
    dead_code,
    reason = "the model, which a startup is handed beside the plans"
)]
pub mod as_started;
use as_started::{on_card, quick, started, TARGETS};
use coral_plan_schema::model::ModelWire;

/// What a start hands verified startup, held by all who ask for it.
pub struct Once {
    #[allow(dead_code, reason = "the programs that open the plans ask it")]
    pub model: ModelWire,
    pub plans: Arc<Plans>,
}

/// One entry of [`TARGETS`], found by [`the`].
#[derive(Clone, Copy)]
pub struct SharedTarget(&'static Application);

/// [`started`], once a program for each target of the list and `config`: who asks later has what
/// the first one built, and who asks meanwhile waits for it. Nobody can change it for the others.
/// The plans of a changed copy of a target are asked of [`started`] itself.
pub fn started_once(SharedTarget(target): SharedTarget, config: &str) -> Result<Arc<Once>, String> {
    type Built = Arc<OnceLock<Result<Arc<Once>, String>>>;
    static ALL: Mutex<BTreeMap<(&'static str, usize, String), Built>> = Mutex::new(BTreeMap::new());
    let of = (target.name, target.config.world.devices, config.to_string());
    let one = ALL
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
        .entry(of)
        .or_default()
        .clone();
    one.get_or_init(|| {
        let of = started(target, config)?;
        Ok(Arc::new(Once {
            model: of.model,
            plans: Arc::new(of.plans),
        }))
    })
    .clone()
}

/// The entry of [`TARGETS`] with the name and the number of GPUs of `like`. By these two alone: a
/// test that changes a target, as `h100_lists` does with DeepSeek's step sizes, keeps the name, and
/// has to build the plans of its copy by [`started`], or it gets those of the target.
pub fn the(like: &Application) -> Result<SharedTarget, String> {
    for (t, _) in TARGETS {
        if (t.name, t.config.world.devices) == (like.name, like.config.world.devices) {
            return Ok(SharedTarget(t));
        }
    }
    Err(format!("{}: no such target", like.name))
}

/// The plans of one target on one number of GPUs.
pub struct ServedPlans {
    pub target: &'static Application,
    pub gpus: usize,
    /// What the plan builder wrote.
    pub built: Arc<Plans>,
    /// The same as the checked crates read it.
    pub deployment: DeploymentData,
}

/// The plans of one target, or why it has none.
pub type ServedOrWhy = Result<Arc<ServedPlans>, String>;

impl ServedPlans {
    fn of(target: &'static Application, built: Arc<Plans>) -> Self {
        ServedPlans {
            target,
            gpus: target.config.world.devices,
            deployment: deployment_of(built.deployment.clone()),
            built,
        }
    }

    /// The target and the number of GPUs, to name it by.
    pub fn name(&self) -> String {
        format!("{} on {} GPUs", self.target.name, self.gpus)
    }
}

/// What each listed or withdrawn target that `of` takes serves, built side by side and once a
/// program ([`built`]), with a configuration that a bar can build ([`on_card`]). Refused: a listed
/// one whose model's configuration [`TARGETS`] does not name.
pub fn served(of: impl Fn(&Application) -> bool) -> Result<Vec<Arc<ServedPlans>>, String> {
    built(&listed(of)?)
}

/// What [`served`] gives, one target after the other. A program that runs one test alone
/// ([`alone`]) builds [`AT_ONCE`] of them at a time and keeps none: nobody asks it again, and all
/// of them together hold over 14 GB. Any other keeps them for its next test.
#[allow(
    dead_code,
    reason = "one of the tests that share this file asks a few targets alone"
)]
pub fn each_served(
    of: impl Fn(&Application) -> bool,
) -> Result<Box<dyn Iterator<Item = ServedOrWhy>>, String> {
    let targets = listed(of)?;
    if !alone(std::env::args().skip(1)) {
        return Ok(Box::new(built(&targets)?.into_iter().map(Ok)));
    }
    let few: Vec<_> = targets.chunks(AT_ONCE).map(<[_]>::to_vec).collect();
    Ok(Box::new(few.into_iter().flat_map(|few| {
        side_by_side(&few, |target, config| {
            let plans = Arc::new(started(target, config)?.plans);
            Ok(Arc::new(ServedPlans::of(target, plans)))
        })
    })))
}

/// How many targets a program with one test builds side by side.
const AT_ONCE: usize = 3;

/// Whether these arguments of a test program name one test alone: `--exact NAME`, and nothing
/// that takes a word of its own.
pub fn alone(args: impl Iterator<Item = String>) -> bool {
    let (flags, names): (Vec<_>, Vec<_>) = args.partition(|a| a.starts_with("--"));
    names.len() == 1
        && flags.iter().any(|f| f == "--exact")
        && flags.iter().all(|f| !f.starts_with("--skip"))
}

/// The listed and withdrawn targets that `of` takes, each with the configuration that a bar can
/// build.
fn listed(
    of: impl Fn(&Application) -> bool,
) -> Result<Vec<(&'static Application, String)>, String> {
    let mut listed: Vec<(&'static Application, &str)> = vec![];
    let all = coral_cli::SERVED.iter().chain(coral_cli::WITHDRAWN);
    let all = all.chain(coral_cli::UNFINISHED);
    for name in all.map(|t| t.name()) {
        let before = listed.len();
        // One name may stand for several applications, each for its own number of GPUs.
        listed.extend(TARGETS.iter().filter(|(t, _)| t.name == name));
        if listed.len() == before {
            return Err(format!("{name}: no configuration of its model is named"));
        }
    }
    listed.retain(|(t, _)| of(t));
    listed
        .into_iter()
        .map(|(t, config)| Ok((t, quick(config)?)))
        .collect()
}

/// The same of the target `name` with all layers of its published model, whatever [`quick`] has in
/// their place. Refused: a name that no target has.
#[allow(
    dead_code,
    reason = "one of the tests that share this file asks a target with all its layers"
)]
pub fn whole(name: &str) -> Result<Vec<Arc<ServedPlans>>, String> {
    let all = TARGETS.iter().filter(|(t, _)| t.name == name);
    let all: Vec<_> = all.map(|(t, text)| (*t, text.to_string())).collect();
    if all.is_empty() {
        Err(format!("{name}: no such target"))
    } else {
        built(&all)
    }
}

/// The same for each target on an H100 whose name begins with `name`, listed or not, with the
/// configuration that a bar can build ([`on_card`]). Refused: a name that no target has.
#[allow(
    dead_code,
    reason = "one of the tests that share this file asks targets that are not listed"
)]
pub fn known(name: &str) -> Result<Vec<Arc<ServedPlans>>, String> {
    let mut all = on_card("h100")?;
    all.retain(|(t, _)| t.name.starts_with(name));
    if all.is_empty() {
        Err(format!("{name}: no such target"))
    } else {
        built(&all)
    }
}

/// The plans of `targets`, each with its model's configuration. **A target on one number of GPUs is
/// built once a program**: a test that asks for it later has what the first one built, and one that
/// asks meanwhile waits for it.
fn built(targets: &[(&'static Application, String)]) -> Result<Vec<Arc<ServedPlans>>, String> {
    type One = Arc<OnceLock<ServedOrWhy>>;
    static ALL: Mutex<BTreeMap<(&'static str, usize, String), One>> = Mutex::new(BTreeMap::new());
    side_by_side(targets, |target, config| {
        let of = (target.name, target.config.world.devices, config.to_string());
        let place = ALL
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .entry(of)
            .or_default()
            .clone();
        place
            .get_or_init(|| {
                let plans = started_once(the(target)?, config)?.plans.clone();
                Ok(Arc::new(ServedPlans::of(target, plans)))
            })
            .clone()
    })
    .into_iter()
    .collect()
}

/// `one` of each of `targets`, all at the same time, in their order.
fn side_by_side(
    targets: &[(&'static Application, String)],
    one: impl Fn(&'static Application, &str) -> ServedOrWhy + Sync,
) -> Vec<ServedOrWhy> {
    let one = &one;
    std::thread::scope(|s| {
        let all: Vec<_> = targets
            .iter()
            .map(|(t, config)| s.spawn(move || one(t, config)))
            .collect();
        all.into_iter()
            .map(|t| t.join().map_err(|_| "a target's plans panicked")?)
            .collect()
    })
}
