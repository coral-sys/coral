//! **The plans of every target that `coral serve` lists**, on each number of its GPUs, as a start
//! builds them ([`as_started`]): for the tests of the launched objects and of the vendors' grids.
//! Those that were withdrawn (`coral_cli::WITHDRAWN`) with them, so that nothing else is missing
//! when they come back.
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
    let of = (target.name, target.config.world.gpus, config.to_string());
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
        if (t.name, t.config.world.gpus) == (like.name, like.config.world.gpus) {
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

impl ServedPlans {
    /// The target and the number of GPUs, to name it by.
    pub fn name(&self) -> String {
        format!("{} on {} GPUs", self.target.name, self.gpus)
    }
}

/// What each listed or withdrawn target that `of` takes serves, built side by side and once a
/// program ([`built`]), with a configuration that a bar can build ([`on_card`]). Refused: a listed
/// one whose model's configuration [`TARGETS`] does not name.
pub fn served(of: impl Fn(&Application) -> bool) -> Result<Vec<Arc<ServedPlans>>, String> {
    let mut listed: Vec<(&'static Application, &str)> = vec![];
    let all = coral_cli::SERVED.iter().chain(coral_cli::WITHDRAWN);
    for name in all.map(|t| t.name()) {
        let before = listed.len();
        // One name may stand for several applications, each for its own number of GPUs.
        listed.extend(TARGETS.iter().filter(|(t, _)| t.name == name));
        if listed.len() == before {
            return Err(format!("{name}: no configuration of its model is named"));
        }
    }
    listed.retain(|(t, _)| of(t));
    built(
        &listed
            .into_iter()
            .map(|(t, config)| Ok((t, quick(config)?)))
            .collect::<Result<Vec<_>, String>>()?,
    )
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
    type One = Arc<OnceLock<Result<Arc<ServedPlans>, String>>>;
    static ALL: Mutex<BTreeMap<(&'static str, usize, String), One>> = Mutex::new(BTreeMap::new());
    std::thread::scope(|s| {
        let one = |target: &'static Application, config: &str| -> Result<ServedPlans, String> {
            let built = started_once(the(target)?, config)?.plans.clone();
            let deployment = deployment_of(built.deployment.clone());
            Ok(ServedPlans {
                target,
                gpus: target.config.world.gpus,
                built,
                deployment,
            })
        };
        let once = move |target: &'static Application, config: &str| {
            let of = (target.name, target.config.world.gpus, config.to_string());
            let place = ALL
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .entry(of)
                .or_default()
                .clone();
            place
                .get_or_init(|| one(target, config).map(Arc::new))
                .clone()
        };
        let all: Vec<_> = targets
            .iter()
            .map(|(t, config)| s.spawn(move || once(t, config)))
            .collect();
        all.into_iter()
            .map(|t| t.join().map_err(|_| "a target's plans panicked")?)
            .collect()
    })
}
