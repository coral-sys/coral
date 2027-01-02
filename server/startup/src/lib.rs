//! **The boot that every GPU target shares** (plain Rust, no proof): what `coral serve <target>`
//! runs over coral-server-command's boot order, but for what is the target's own. A target gives
//! one value, [`Application`]: what its vendor, its kernels and its serving root are, as data and a
//! few functions. This crate looks for the GPUs with it, builds the plans, checks their placement,
//! reads every file as bytes, hands all of it to the target's checked startup and serves the
//! session that comes back.
//!
//! It names no vendor, kernel table, root or target, and asks for the name of none: what differs is
//! a field. The value has no default, so a target that leaves a field out does not compile. The
//! checked startup holds the pins and does every check that counts, on the same bytes.
//!
//! What the author of a server for a card of their own imports. `tests/external/server` is a whole
//! one: it fills in an [`Application`] and hands it to `coral_server_command::run`.
//!
//! ```
//! use coral_server_startup::{Application, BootConfig, Card, CardKernels, DecodeRule, Files, Root, TargetGroup, WorldConfig};
//! ```
#![forbid(unsafe_code)]

mod boot;
mod config;
pub mod drafts;
pub mod files;
mod host;
mod draft_tokens;
mod lacking;
mod live;
mod picture_form;
mod placement;
mod points;
mod processor;
mod settings;
mod uses;
mod values;
mod web;
mod weights;
pub use boot::{states_kept, HostCacheFootprint, Setup, Sizing, Takes};
pub use config::{BootConfig, OwnHostCache, WorldConfig};
pub use drafts::Drafting;
pub use host::{free_host_memory, NodesMemory};
pub use draft_tokens::WithDraftTokens;
/// The words of a command line, which [`Application::sizing`] reads.
pub use coral_server_command::{Options, OutsidePlugin, PluginKind};
/// A decode rule of [`BootConfig::rules`].
pub use settings::token_settings;
pub use web::DecodeRule;
/// What a rule from outside makes of a request's settings (`DecodeRule::settings`).
pub use web::{ClientSettings, RefusedRequest, RuleSettings};
/// What [`Application::pictures`] says.
pub use web::{PictureForm, PicturesOf, PictureSize};
/// Coral's frontend over HTTP, for any engine that the serving loop runs.
pub use web::{openai_frontend, HttpFrontend, ListeningFrontend, ReadFile};
pub use live::{longest, longest_told, piece, request_slots, serve_requests, states_aside, Batching};
pub use picture_form::{picture_form, PictureTokens};
pub use placement::{check_placement, load_takes, LoadTakes, PlannedMemory, RING_BYTES};
pub use points::{check_points, points_allowed, points_of_plans, Dearest};
pub use uses::{check_uses, sizes, step_size};
pub use values::value_plans;
pub use weights::weight_file;

/// **What a target's own policy is made of**: the trait, what it is told, and the pieces that it
/// may put together.
pub mod policy {
    pub use coral_server_scheduling_policy::active_requests::{
        pack_batch, pack_batch_mixed, ByTimes, Dealing, LongPrompts, MixRoom, RequestAsk,
    };
    pub use coral_server_scheduling_policy::{
        as_long_as_reading, by_class_then_arrival, describe_most_cached_first, fewest_unread_first,
        most_cached_first, short_first, waited_long, ArrivalOrder, ByArrival, CachedTokens,
        InputsTogether, Knobs, Mix, Moment, NextStep, SchedulingPolicy, UnreadTokens,
        WaitingPrompt, GUARD,
    };
    pub use coral_server_worker::wire::PlanLimits;

    /// The times of this server's steps, by which a prompt's step is cut. `doubles_at`: so many
    /// tokens before them make its tokens take twice as long.
    pub fn by_times(doubles_at: u32) -> ByTimes {
        ByTimes::new(std::num::NonZeroU32::new(doubles_at))
    }
}
/// Makes a target's policy, one for each server.
pub type PolicyOf = fn() -> Box<dyn policy::SchedulingPolicy>;
/// How the copies to the host's memory begin, before a page was timed.
pub use coral_server_scheduling_policy::CopyPacing;
/// How often draft tokens from a request's own text were accepted on recorded sessions
/// ([`Measured::draft_prior`]).
pub use coral_server_scheduling_policy::AcceptancePrior;
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::{CopyPages, Placement, PlannedDeployment};
use coral_plan_schema::open::{OpenConfig, OpenRefusedWire, OpenedWith, SessionConfig, TargetConstants};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_server_worker::wire::FaultWire;
use coral_server_worker::{BatchExecutor, Listen, Stopped};
use coral_server_command::{GiveBack, HashOf, NotServed, OpenedServer, Say};

/// **What a target is**: a card, and what holds for one model on it. It implements
/// `coral_server_command::ServeTarget`, so a target is a constant of this type and nothing more.
/// Two targets on one card name the same [`Card`].
///
/// No field has a default. One that is left out does not compile:
/// ```compile_fail,E0063
/// use coral_server_startup::Application;
/// fn again(t: Application) -> Application {
///     let Application { name, card, model, catalog, plans, pictures, stand_ins, policy, measured, .. } = t;
///     Application { name, card, model, catalog, plans, pictures, stand_ins, policy, measured }
/// }
/// ```
/// With its `config` it does:
/// ```
/// use coral_server_startup::Application;
/// fn again(t: Application) -> Application {
///     let Application { name, card, model, catalog, plans, pictures, stand_ins, outside_plugins, config, policy, measured } = t;
///     Application { name, card, model, catalog, plans, pictures, stand_ins, outside_plugins, config, policy, measured }
/// }
/// ```
#[derive(Clone, Copy)]
pub struct Application {
    /// The name on the command line, which starts each line that the target prints.
    pub name: &'static str,
    /// The card.
    pub card: Card,
    /// The model.
    pub model: &'static dyn TokenFamily,
    /// The kernels that its plans may be built from, and the classes of steps, one plan each.
    pub catalog: fn() -> KernelCatalogWire,
    /// The model's plans on the card, from the kernels of the catalog, with what each is for. The
    /// planner is the target's choice, and this crate uses none. The reader is one of `config.json`
    /// that nobody has read yet.
    pub plans: PlansOf,
    /// **The switch for pictures**: how the model takes those of a chat, from the words of its
    /// decode rule. `None`: it takes none, and a chat with one is refused by name.
    pub pictures: Option<PicturesOf>,
    /// What stands between the target and being served, one line each: a stand-in, which is code of
    /// it that runs in place of a verified piece, or another thing that it lacks, such as a
    /// kernel's file or a comparison on its cards. A server that is there for a trial alone says so
    /// here. With one line, `coral serve` refuses the target.
    pub stand_ins: &'static [&'static str],
    /// Outside operator (`OpSpec`) and rewrite law (`LawSpec`) plugins from outside this
    /// repository that this target's plans bring in (`policy.ops`, `policy.laws`, and
    /// `policy.parts`). Empty for targets that use only this repository's built-in operators and
    /// laws. Outside codecs (`policy.codecs`) are not covered by this check.
    pub outside_plugins: &'static [OutsidePlugin<'static>],
    /// The number of GPUs that it serves on, how it runs there, and its decode rules. On one GPU it
    /// does not take the options of [`Card::several`].
    pub config: BootConfig,
    /// **What it decides of each step**: who is read next, how many tokens a step takes, and when
    /// answers go alone. A type of the target's own crate, or [`policy::ByArrival`].
    pub policy: PolicyOf,
    /// What was measured with the model on the card.
    pub measured: Measured,
}

/// The plans of a model on a card: a reader of its `config.json`, what was read of it, the kernels,
/// where the plans run, and how many pages the plans that copy to the host's memory and back take.
pub type PlansOf = fn(
    ConfigReader,
    &TokenModel,
    &KernelCatalogWire,
    &Placement,
    &CopyPages,
) -> Result<PlannedDeployment, String>;

/// **What a card is**, whatever model it serves.
#[derive(Clone, Copy)]
pub struct Card {
    /// What a sentence calls the device, without an article.
    pub device_noun: &'static str,
    /// The GPUs that the vendor's driver lists. Refused: none of the card's kind is there. It reads
    /// no file of the checkpoint or of an option.
    pub gpus: fn() -> Result<Listed, String>,
    /// The bytes of host memory that a start may still take: [`free_host_memory`] of a card that
    /// serves. `None`: not known, and the start does not compare what a load takes with it. A test
    /// of a start names a number, so that it does not end by what its machine has free.
    pub host_memory: fn() -> Option<u64>,
    /// What the memory nodes of the host have that the card's driver takes pinned memory from:
    /// those that this machine's cards are attached to, or the one that the process was started for
    /// ([`NodesMemory::of`]). `None`: not known, and the start does not compare what it pins with
    /// them.
    pub nodes_memory: fn() -> Option<NodesMemory>,
    /// The bytes of memory that each of this machine's cards has, as the driver tells them: those
    /// of the smallest. `None`: the driver is not asked, or does not tell, and it is a card as the
    /// root knows it ([`TargetConstants::device_memory_bytes`]). A test of a start names none, so
    /// that it does not end by the cards of its machine.
    pub card_memory: fn() -> Option<u64>,
    /// Where the kernels' files are.
    pub kernels: CardKernels,
    /// The further groups of files that startup takes, in its order. The option that a group's root
    /// needs is one of the target.
    pub groups: &'static [TargetGroup],
    /// What several of the cards need beside that. `None`: each serves alone, whatever numbers of
    /// GPUs a target gives.
    pub several: Option<MultiGpu>,
    /// Whether a probe saw on a card of this kind that a copy to the card reads what an earlier
    /// copy left in the host's memory (`event_probe` of tests/hardware/simt-capture). The core
    /// trusts it of every card. Where none did, a start that asks for places in the host's memory
    /// says so.
    pub host_copies_seen: bool,
    /// Its serving root.
    pub root: Root,
}

/// The GPUs that a driver lists.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Listed {
    /// Those that the target serves on.
    pub own: usize,
    /// Of every kind: the vendor numbers them all, so an ordinal is below this.
    pub all: usize,
}

/// The files of the kernel table.
#[derive(Clone, Copy, Debug)]
pub struct CardKernels {
    /// The kernels' manifests, `<entry>.manifest`.
    pub manifests: Files,
    /// Each entry and its launch digest in hex.
    pub digests: &'static [(&'static str, &'static str)],
    /// What a code object's name has after its entry.
    pub object_suffix: &'static str,
}

/// A group of files under the name that startup pins it by.
#[derive(Clone, Copy, Debug)]
pub struct TargetGroup {
    /// The group's name.
    pub name: &'static str,
    /// Its files.
    pub files: Files,
}

/// Which files. Every path but a root is under the directory that `--kernels` names.
#[derive(Clone, Copy, Debug)]
pub enum Files {
    /// Every `.manifest` of this directory, by name.
    Folder(&'static str),
    /// Those of this committed list, a line `<entry> <path> <SHA-256>` each, in its order and under
    /// their file names.
    CommittedList(&'static str),
    /// Those that a list on the disk names, a line `<path> <SHA-256>` each, in its order.
    Listed {
        /// The list.
        list: &'static str,
        /// The option that names the directory that the list's paths are under.
        root: &'static str,
    },
}

/// What only a start on several GPUs takes, and what it may do.
#[derive(Clone, Copy, Debug)]
pub struct MultiGpu {
    /// Their group.
    pub name: &'static str,
    /// The option of each file, and the name that startup pins it by.
    pub files: &'static [(&'static str, &'static str)],
    /// The most batches that may be on their way at once on several of the cards: the number that
    /// the target's checked root allows, read from the root's constant (`SEVERAL_DEPTH`), never
    /// written a second time. Startup refuses more: its check is proved, is the one that counts and
    /// says why (`several.rs` of coral-runtime-session). Here the number is for saying it early.
    pub max_in_flight_batches: u32,
    /// The device memory that the group's library makes for itself on each GPU of a group of so
    /// many, which no plan names. The start takes it off a GPU's limit.
    pub library_bytes: fn(gpus: u32) -> u64,
    /// The most bytes of the host's memory that opening that library takes for a moment, once a
    /// start, while the checkpoint's files are there and nothing is joined or pinned yet.
    pub opening_bytes: u64,
    /// Whether that library has room for what the plans ask of it on so many GPUs, and what the
    /// start says of it, if anything. Asked before a GPU is opened.
    pub check_library_capacity:
        fn(gpus: u32, plans: &DeploymentWire) -> Result<Option<String>, String>,
}

/// What holds because it was measured with this model on this card, and with no other.
#[derive(Clone, Copy, Debug)]
pub struct Measured {
    /// How many pages go to the host's memory or come back at once, and what one is taken to cost,
    /// until the server has timed a step and a page. It is the model's as well as the card's: a
    /// page has as many bytes as the model writes for its tokens.
    pub initial_copy_pacing: CopyPacing,
    /// How often draft tokens from a request's own text were accepted. With it a server whose rule
    /// judges draft tokens, and that has no drafter, tries as many as are worth it (with a drafter
    /// whose own acceptance is in it, behind the drafter's tokens) without `--draft-tokens`.
    /// `None`: nobody measured it, and the server tries none unless the start names a number.
    pub draft_prior: Option<&'static AcceptancePrior>,
    /// Launches of a step may run at one time on a card where the step has at most so many batch
    /// tokens: the largest step that was timed that way and was quicker. 0: every step's launches
    /// run one after the other. It changes no answer's meaning: whatever stands here, a graph that
    /// does not keep the plan's order is refused.
    pub side_by_side_tokens: u64,
}

/// How a root opens: the config, the session's settings, and who is told what it opened with.
pub type OpenRoot =
    fn(OpenConfig, SessionConfig, &mut dyn FnMut(OpenedWith)) -> Result<LoadedSession, NoSession>;

/// The functions of the target's serving root, a checked crate.
#[derive(Clone, Copy)]
pub struct Root {
    /// What a plan for the target names.
    pub constants: fn() -> TargetConstants,
    /// The pin of the vendor's runtime files: the SHA-256 of their list.
    pub runtime: fn() -> [u8; 32],
    /// The proved SHA-256.
    pub sha256: HashOf,
    /// The proved digest that a checkpoint's files are pinned by.
    pub file_digest: HashOf,
    /// Whether that code was compiled for processors with AVX2, so that it must not run on another.
    pub built_for_avx2: fn() -> bool,
    /// The library's words for operators that a law may bring into a plan beside the model's: how
    /// exact each one is, whatever its numbers are. The start prints every operator of the opened
    /// plans that no node of the model's graph computes, with its numbers, and of one without words
    /// here that nothing states its bound: a line that is missing hides nothing.
    pub operator_descriptions: &'static [(&'static str, &'static str)],
    /// Asks the process, before anything is opened or read, whether it may open so many GPUs: what
    /// its variables would do to the vendor's libraries. Refused: which one, by its name. Startup
    /// asks again.
    pub look_first: fn(u32) -> Result<(), String>,
    /// Opens the devices, tells what they opened with, and starts the session over them, which
    /// loads the weights.
    pub open: OpenRoot,
    /// How it starts on a driver that it was not tested on, for an operator who gives
    /// [`ALLOW_UNTESTED_DRIVER`]. `None`: the card's start holds the driver to no list, and does
    /// not know the option.
    pub untested_driver: Option<UntestedDriverStart>,
}

/// **The option by which an operator allows a driver that Coral was not tested on.** It takes no
/// value, stands on the command line alone, and holds for one start.
pub const ALLOW_UNTESTED_DRIVER: &str = "--allow-untested-driver";

/// What a start says of a driver that it was not tested on.
const OUTSIDE: &str = "untested driver, outside the tested guarantee";

/// **A start on a driver that is not on the card's list of tested builds.** No claim of the
/// guarantee is made for it. Every other check is that of [`Root::open`].
#[derive(Clone, Copy)]
pub struct UntestedDriverStart {
    /// The version of the machine's driver if it is not on the list, before anything is opened or
    /// read. Refused: a version that cannot be read, or one below what the vendor supports for our
    /// programs.
    pub unlisted: fn() -> Result<Option<String>, String>,
    /// [`Root::open`] on a target that takes such a driver too. It is the same root's, with the
    /// same pins.
    pub open: OpenRoot,
    /// The driver that this process opened, if it is not on the list.
    pub opened: fn() -> Option<UntestedDriver>,
}

/// A driver that is not on the card's list, as it was found and loaded.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UntestedDriver {
    /// Its version, in its own words.
    pub version: String,
    /// The path and the SHA-256 of each of its files.
    pub files: Vec<(String, [u8; 32])>,
    /// The names of libraries that it could load, that no tested build has and nobody checks.
    pub unchecked: Vec<String>,
}

impl UntestedDriver {
    /// The lines that tell an operator exactly which build it is.
    fn lines(&self, target: &str, noun: &str) -> Vec<String> {
        let head = format!(
            "{target}: {OUTSIDE}: the {noun} opened on driver {} with (SHA-256):",
            self.version
        );
        let files = self
            .files
            .iter()
            .map(|(path, d)| format!("  {path}: {}", coral_server_command::hex(d)));
        let unchecked = self.unchecked.iter().map(|name| {
            format!("{target}: this driver also names {name}, a library that Coral does not check. If the driver loads it at the start, the start is refused, after its code has run")
        });
        std::iter::once(head)
            .chain(files)
            .chain(unchecked)
            .collect()
    }
}

/// Why a target has no session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NoSession {
    /// Startup refused.
    Refused {
        /// What was refused.
        why: OpenRefusedWire,
        /// `Ok`: no GPU was open, or each that was came to rest.
        closed: Result<(), FaultWire>,
    },
    /// It opened, and its state was lost before it said with what.
    Stopped,
    /// It opened, and no session started.
    NotStarted {
        /// What was refused.
        why: OpenRefusedWire,
        /// How the close of the devices ended.
        closed: Result<(), FaultWire>,
    },
}

impl NoSession {
    /// Startup refused, and how the devices ended: the parts of a root's refusal.
    pub fn refused((why, closed): (OpenRefusedWire, Result<(), FaultWire>)) -> NoSession {
        NoSession::Refused { why, closed }
    }

    /// It opened, and no session started: the parts of a root's refusal, whatever a close gives.
    pub fn not_started<T>((why, closed): (OpenRefusedWire, Result<T, FaultWire>)) -> NoSession {
        let closed = closed.map(drop);
        NoSession::NotStarted { why, closed }
    }
}

/// What starts the loop over a session.
/// The number is that of the bytes in the host's memory that conversations rest in.
type Start =
    dyn FnOnce(Batching, u64, &mut ReadFile<'_>) -> Result<Box<dyn OpenedServer>, NotServed>;

/// A session whose weights are loaded, of whatever type the target's root has, and the memory of
/// the checkpoint's files, which it needs no more.
pub struct LoadedSession {
    start: Box<Start>,
    files: GiveBack,
    host_cache_bytes: u64,
    outside_plugins: Vec<(PluginKind, String)>,
}

impl LoadedSession {
    /// `session`: a root's running session. `late` is the root's answer whether a step of its
    /// devices is past the limit of a wait now, which `GET /health` tells.
    pub fn new<S: BatchExecutor + Send + 'static>(session: S, late: fn() -> bool) -> LoadedSession {
        LoadedSession {
            start: Box::new(move |how, host_cache_bytes, read| {
                live::serve_keeping(session, how, host_cache_bytes, late, read)
            }),
            files: Box::new(|| false),
            host_cache_bytes: 0,
            outside_plugins: Vec::new(),
        }
    }

    /// The same, whose opened plans use these outside operator or law plugin ids.
    pub(crate) fn with_outside_plugins(
        self,
        outside_plugins: Vec<(PluginKind, String)>,
    ) -> LoadedSession {
        LoadedSession {
            outside_plugins,
            ..self
        }
    }

    /// The same, whose host cache takes so many bytes of the host's memory: a server that stops
    /// says that they go back.
    pub(crate) fn with_host_cache(self, host_cache_bytes: u64) -> LoadedSession {
        LoadedSession {
            host_cache_bytes,
            ..self
        }
    }

    /// The same, with what gives back the memory of the checkpoint's `files`, one at a call: its
    /// server does it beside the first requests.
    pub fn holding(self, files: impl FnMut() -> bool + Send + 'static) -> LoadedSession {
        LoadedSession {
            files: Box::new(files),
            ..self
        }
    }

    /// The same once that memory is given back, for a server whose requests need it.
    pub fn without_files(self) -> LoadedSession {
        self.holding(|| false)
    }

    /// [`serve_requests`] on it, as `how` says.
    pub fn serve(
        self,
        how: Batching,
        read: &mut ReadFile<'_>,
    ) -> Result<Box<dyn OpenedServer>, NotServed> {
        Ok(Box::new(Holding {
            server: (self.start)(how, self.host_cache_bytes, read)?,
            files: self.files,
            outside_plugins: self.outside_plugins,
        }))
    }
}

/// A server, and the memory that its start is done with.
struct Holding {
    server: Box<dyn OpenedServer>,
    files: GiveBack,
    outside_plugins: Vec<(PluginKind, String)>,
}

impl OpenedServer for Holding {
    fn rules(&self) -> Vec<&str> {
        self.server.rules()
    }

    fn outside_plugins(&self) -> Vec<(PluginKind, &str)> {
        self.outside_plugins
            .iter()
            .map(|(kind, id)| (*kind, id.as_str()))
            .collect()
    }

    fn refuse(self: Box<Self>, why: String) -> NotServed {
        self.server.refuse(why)
    }

    fn spent(&mut self) -> GiveBack {
        std::mem::replace(&mut self.files, Box::new(|| false))
    }

    fn serve(self: Box<Self>, at: Listen, say: &mut Say<'_>) -> Result<Stopped, NotServed> {
        self.server.serve(at, say)
    }

    fn serve_telling(
        self: Box<Self>,
        at: Listen,
        say: &mut Say<'_>,
        stopped: &mut dyn FnMut(&Stopped, &mut Say<'_>),
    ) -> Result<Stopped, NotServed> {
        self.server.serve_telling(at, say, stopped)
    }
}
