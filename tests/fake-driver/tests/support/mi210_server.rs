//! **A server of a target for one or two MI210s on the fake GPU**: the shared boot over the target
//! itself, with stand-ins in the place of the cards and their files. So the boot order, the files
//! that it reads and the plans that it builds are the target's.
//!
//! **The root is its own source file**, compiled into this program (`crate::root`): its `open` and
//! every call of the session run here. A root names its target and takes no other, so here the name
//! `coral_device_mi210` is this program's stand-in: the MI210's own checks of its files, with the
//! stand-in files' pins, the fake GPUs and a fake RCCL ([`Mi210Target`]). What does not run is the
//! vendor's call that opens a GPU, with its look at the driver.
//!
//! The tokens that the fake GPU samples follow from the token that a row computed on
//! (`two_gpus/story.rs`), so a row that is given another request's token, or another place, is
//! heard.
use crate::{root, story, widths};
use coral_backend_hip::{HipBackend, HipGpu, HipOpener, HipPendingGroupJoin};
use coral_backend_gpu::backend::SimtComm;
use coral_backend_gpu::files::KernelFile;
use coral_driver_ffi::CoreSyms;
use coral_fake_driver::ckpt::checkpoint;
use coral_fake_driver::startup::{pinned_collectives, FakeCollectives};
use coral_fake_driver::pinned_once::pinned_once;
use coral_fake_driver::small::with_an_end;
use coral_fake_driver::stand_in::{OverStandIns, list, make_with, other_code, StandIn, KERNELS};
use coral_backend_gpu_init::Pins;
use coral_fake_driver::{fake_device_edited, register_kernels_on};
use coral_backend_gpu_init::target::on_fake::FakeTarget;
use coral_backend_gpu_init::target::CheckedDeviceFiles;
use coral_kernel_mi210::catalog::catalog_picture;
use coral_kernel_mi210::declared::table_digest_of;
use coral_model_gemma3::pictures::{WithPictures, HALVES_WITH_PICTURES};
use coral_model_gemma3::vision::BY_PATCHES;
use coral_planner_lm::plan::halves::{
    plans_on_gpus_with_aux_inputs, AuxInputKernels, ByRows, Parallelism,
};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::Plans;
use coral_plan_ir::data::{DeploymentData, LaunchData};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::TokenModel;
use coral_plan_schema::open::{NamedFile, OpenConfig, OpenedWith, SessionConfig};
use coral_server_command::{hex, run, ServeTarget, TableFile};
use coral_tcb::digest::sha256;
use coral_runtime_plugin::plugin::pinned::{pinned_files, PinnedFile};
use coral_runtime_plugin::plugin::target::{NamedDigest, NamedGroup, ServedTarget, TargetRefused};
use coral_server_startup::{
    policy::{short_first, ByArrival, Moment, SchedulingPolicy, UnreadTokens, WaitingPrompt},
    Application, BootConfig, Card, Listed, LoadedSession, NoSession, OwnHostCache, Root,
    WorldConfig,
};
use coral_gemma3_mi210::{MI210_GEMMA3, MI210_GEMMA3_PICTURES};
use coral_llama31_mi210::drafter::MI210_DRAFTER;
use coral_llama31_mi210::{MI210, MI210_TWO};
use coral_test_plans::config;
use real_mi210::Mi210Vendor;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

/// This program's own option, first on its line, and the models that it takes.
pub const MODEL: &str = "--model";
pub const GEMMA3: &str = "gemma3";
/// Gemma 3 with another policy than its target's: [`ShortFirst`], or by arrival.
#[allow(dead_code, reason = "some programs ask for it")]
pub const GEMMA3_IN_LINE: &str = "gemma3-in-line";
#[allow(dead_code, reason = "some programs ask for it")]
pub const GEMMA3_BY_ARRIVAL: &str = "gemma3-by-arrival";
pub const LLAMA: &str = "llama";
/// The same with one layer at the published widths, which the card has kernels for.
#[allow(dead_code, reason = "for the program that asks the card's own kernels")]
pub const LLAMA_WIDE: &str = "llama-wide";
/// The same with its trained draft head.
pub const LLAMA_HEAD: &str = "llama-head";
pub const PICTURES: &str = "gemma3-pictures";

/// While more than 12 wait those with at most 2,000 unread tokens go first: the long prompts of the
/// load that asks it have some 2,500. A short one goes in beside no longer one by a rule of its
/// own.
struct ShortFirst;

impl SchedulingPolicy for ShortFirst {
    fn describe(&self) -> Vec<String> {
        vec!["while more than 12 prompts wait to be read: the first that has at most 2000 new tokens is read first"
            .into()]
    }
    fn reorders(&self, now: &Moment) -> bool {
        now.waiting_prompts > 12
    }
    fn order(&self, now: &Moment, waiting: &mut [WaitingPrompt]) {
        short_first(waiting, UnreadTokens(2_000), |p| {
            self.goes_before_all(p, now)
        });
    }
}

/// The option after the model that breaks one thing of a start with pictures ([`FAULTS`]), so that
/// a test sees which step refuses it.
pub const PLANT: &str = "--plant";
/// What it takes: the checkpoint lacks the picture part's last weight, or the tokens that a picture
/// has in a text; the kernels lack one of the picture part's; one of the picture part's launches
/// has another kernel's code; the target pins another set of kernels than the tree has.
pub const FAULTS: [&str; 5] = [NO_WEIGHT, NO_WORDS, NO_KERNEL, OTHER_CODE, OTHER_PIN];
pub const NO_WEIGHT: &str = "weight";
pub const NO_WORDS: &str = "words";
pub const NO_KERNEL: &str = "kernel";
pub const OTHER_CODE: &str = "code";
pub const OTHER_PIN: &str = "pin";
static FAULT: OnceLock<String> = OnceLock::new();

fn planted(fault: &str) -> bool {
    FAULT.get().is_some_and(|f| f == fault)
}

/// The kernel of the picture part that [`NO_KERNEL`] and [`OTHER_CODE`] speak of: a bias added to
/// each row, which the text has not.
pub const BIAS: &str = "ind_b344cc49";

/// The words of a picture, each a token of its own, and a few of a text.
const TOKENIZER: &str = r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[
    {"id":10,"content":"<start_of_image>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":11,"content":"<image_soft_token>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true},
    {"id":12,"content":"<end_of_image>","single_word":false,"lstrip":false,"rstrip":false,"normalized":false,"special":true}],
    "normalizer":null,"pre_tokenizer":{"type":"WhitespaceSplit"},"post_processor":null,
    "decoder":{"type":"ByteLevel","add_prefix_space":false,"trim_offsets":false,"use_regex":false},
    "model":{"type":"WordLevel","vocab":{"what":1,"is":2,"this":3,"<unk>":4},"unk_token":"<unk>"}}"#;
/// A template that writes a chat's texts and a mark for each picture, as the published one does.
const TEMPLATE: &str = "{% for m in messages %}{% if m['content'] is string %}{{ m['content'] }}{% else %}{% for p in m['content'] %}\
    {% if p['type'] == 'image' %}<start_of_image>{% else %}{{ p['text'] }}{% endif %}{% endfor %}{% endif %}{% endfor %}";

/// The stand-ins that this process opens.
static MADE: OnceLock<StandIn> = OnceLock::new();

/// What a program puts in front of the driver's entry points of this start, and what it gives the
/// fake GPUs behind the sampler's own words.
pub static IN_FRONT: OnceLock<fn(&mut CoreSyms)> = OnceLock::new();
pub static BEHIND: OnceLock<fn()> = OnceLock::new();
/// The folder where the servers of one program find the tables that the first of them made
/// ([`made_once`]): the program that sets it takes it away.
pub static TABLES: OnceLock<PathBuf> = OnceLock::new();

type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>;
type Fake = FakeTarget<Mi210Vendor, Make, FakeCollectives>;

/// **The MI210 as the root names it, on the fake GPUs.** It is given the real pins, which no
/// stand-in file matches, and checks the files against theirs; the band table is the real pins'
/// own.
pub struct Mi210Target {
    real: Pins,
}

impl Mi210Target {
    /// As `coral_device_mi210::Mi210Target::pinned`.
    pub const fn pinned(pins: Pins) -> Self {
        Mi210Target { real: pins }
    }

    fn fake(&self) -> Result<Fake, TargetRefused> {
        let made = MADE.get().ok_or(TargetRefused::Device {
            why: "no stand-in was made".into(),
            held: None,
        })?;
        let target = real_mi210::Mi210Target::pinned(Pins {
            bands: self.real.bands,
            ..made.pins()
        });
        Ok(FakeTarget {
            target,
            device,
            collectives: pinned_collectives,
        })
    }
}

impl ServedTarget for Mi210Target {
    type B = HipBackend;
    type Comm = SimtComm;
    type Opener = HipOpener;
    type Join = HipPendingGroupJoin;
    type Files = CheckedDeviceFiles;

    fn check(
        &self,
        given: Vec<NamedGroup>,
        at: &[u32],
    ) -> Result<(CheckedDeviceFiles, Vec<NamedDigest>), TargetRefused> {
        for (group, mut pin) in [
            ("gfx90a", self.real.kernel_manifests),
            ("hipblaslt", self.real.pick_manifests),
        ] {
            pin[0] ^= u8::from(planted(OTHER_PIN));
            the_trees_manifests(group, &pin)?;
        }
        self.fake()?.check(given, at)
    }

    fn openers(
        &self,
        f: CheckedDeviceFiles,
        d: &DeploymentData,
        at: &[u32],
        secs: u32,
    ) -> Result<Vec<HipOpener>, TargetRefused> {
        self.fake()?.openers(f, d, at, secs)
    }

    fn has_code(b: &HipBackend, l: &LaunchData) -> bool {
        Fake::has_code(b, l)
    }
}

/// The start reads stand-ins, so without this it would pass where a start on cards is refused: the
/// manifests of the card's own kernels, as they are committed, are those that the target pins.
fn the_trees_manifests(group: &str, pin: &[u8; 32]) -> Result<(), TargetRefused> {
    let dir = Path::new(KERNELS).join(group).join("manifests");
    let refused = |why: String| TargetRefused::Files {
        group: format!("{group}/manifests"),
        why,
        held: None,
    };
    let not = |e: std::io::Error| refused(format!("{}: {e}", dir.display()));
    let mut files = vec![];
    for entry in std::fs::read_dir(&dir).map_err(not)? {
        let path = entry.map_err(not)?.path();
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy().into_owned())
            .unwrap_or_default();
        if name.ends_with(".manifest") {
            files.push((name, std::fs::read(&path).map_err(not)?));
        }
    }
    files.sort();
    let n = files.len();
    pinned_files(files, pin)
        .map(drop)
        .map_err(|_| refused(format!("the {n} in the tree are not the pinned ones")))
}

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<HipGpu, String> {
    register_kernels_on(ordinal, kernels);
    fake_device_edited(ordinal, matrix, |s| {
        if let Some(edit) = IN_FRONT.get() {
            edit(s);
        }
    })
}

/// Gives the launch of [`BIAS`] the code of another kernel.
fn bias_with_other_code(made: &StandIn, plan: &mut DeploymentWire) -> Result<(), String> {
    let served = table_digest_of(BIAS).ok_or("no such kernel")?;
    let digest = made
        .in_place_of(&served)
        .ok_or("no stand-in of the kernel")?;
    other_code(plan, Some(digest))
}

/// `config` names the stand-in files of this process in the place of the served ones, and its
/// contracts are declared by the kernels that the root names. What each root of a program does
/// before its own startup.
#[allow(
    clippy::result_large_err,
    reason = "the signature is the target's own (`OpenRoot`)"
)]
pub fn over_the_stand_ins(config: &mut OpenConfig) -> Result<(), NoSession> {
    let made = MADE.get().ok_or(NoSession::Stopped)?;
    made.rename(&mut config.plan);
    let right = crate::Mi210Kernels::declare(made, config);
    let done = right.and_then(|()| {
        if planted(OTHER_CODE) {
            bias_with_other_code(made, &mut config.plan)
        } else {
            Ok(())
        }
    });
    done.map_err(|why| {
        eprintln!("the server on fake MI210s: the kernels: {why}");
        NoSession::Stopped
    })
}

/// The fake GPUs' kernels get their bodies: after the startup and before the session.
pub fn give_the_kernels() {
    story::install();
    if let Some(more) = BEHIND.get() {
        more();
    }
}

/// The root's startup and session as the target's own `session.rs` takes them, over the files that
/// the boot read ([`over_the_stand_ins`]).
#[allow(
    clippy::result_large_err,
    reason = "the signature is the target's own (`OpenRoot`)"
)]
pub fn open(
    mut config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    over_the_stand_ins(&mut config)?;
    let mut opened = root::open(config).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::Refused { why, closed }
    })?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    give_the_kernels();
    let running = opened.running(session).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::NotStarted {
            why,
            closed: closed.map(|_closed| ()),
        }
    })?;
    Ok(LoadedSession::new(running, root::a_step_is_late).holding(move || files.give_back_one()))
}

/// The plans of the target with pictures, by the catalogs at the small widths: the words' that it
/// is given, and the places'. The picture part's own has the served widths.
fn picture_plans(
    mut config: ConfigReader,
    model: &TokenModel,
    words: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    let (makes, reads) = (catalog_picture(), widths::gemma_places_catalog());
    let classes = reads
        .classes_on(at.devices.len() as u64)
        .unwrap_or_default();
    let vision = WithPictures::read(&mut config)
        .map_err(|e| format!("the picture part: {e:?}"))?
        .vision;
    let (first, cut) = (vision.before_the_patches(), vision.by_patches());
    let rows = Some(ByRows {
        lines: &BY_PATCHES,
        first: &first,
        cut: &cut,
    });
    let b = AuxInputKernels {
        makes: (
            &makes,
            &[BatchBucketWire {
                requests: 1,
                tokens: 1,
            }],
        ),
        rows,
        reads: (&reads, classes),
    };
    plans_on_gpus_with_aux_inputs(
        model,
        &Parallelism::of(&[2], &HALVES_WITH_PICTURES),
        words,
        at,
        widths::SIX,
        &b,
    )
    .map_err(|e| format!("plan builder: {e:?}"))
}

/// A served target cut to a small model, as [`serve_small`] starts it.
pub struct Small {
    /// The target, with the catalog of its small widths and the root that opens it.
    pub target: Application,
    /// Those widths.
    pub by: widths::Cut,
    /// The model's `config.json`.
    pub text: String,
    /// The GPUs that it serves on, one or two.
    pub gpus: usize,
}

/// The target of Llama 3.1 on `gpus` GPUs, with `layers` layers.
///
/// # Errors
/// [`widths::config`]'s and [`with_an_end`]'s.
pub fn llama(layers: u64, gpus: usize) -> Result<Small, String> {
    let of = if gpus > 1 { MI210_TWO } else { MI210 };
    let card = Card {
        root: Root {
            open,
            ..of.card.root
        },
        ..of.card
    };
    let target = Application {
        catalog: widths::catalog,
        card,
        ..of
    };
    Ok(Small {
        target,
        by: widths::LLAMA,
        text: with_an_end(&widths::config(layers)?)?,
        gpus,
    })
}

/// The target of Llama 3.1 with its trained draft head on two GPUs: the fewest layers that such a
/// head reads three rows of.
///
/// # Errors
/// [`llama`]'s.
pub fn llama_with_head() -> Result<Small, String> {
    let model = llama(6, 2)?;
    let head = widths::head_config();
    let tokens = |n: u64| format!("\"vocab_size\":{n}");
    Ok(Small {
        target: Application {
            catalog: widths::head_catalog,
            card: model.target.card,
            ..MI210_DRAFTER
        },
        by: widths::LLAMA_WITH_HEAD,
        text: model
            .text
            .replacen('{', &format!("{{\"drafter\":{head},"), 1)
            .replace(&tokens(widths::LLAMA_VOCAB), &tokens(widths::HEAD_VOCAB)),
        ..model
    })
}

/// How the small Gemma runs: as the target, but with a set number of pages, for as many of its
/// small pages as fit into a card would be some hundred times more, and with no chats resting in
/// the host's memory. The target has that cache by default; here a program that asks something of
/// it turns it on itself.
const SMALL_WORLD: WorldConfig = WorldConfig {
    max_pages: Some(20_195),
    host_cache_pages: OwnHostCache::NONE,
    prompt_ends_offloaded: false,
    ..MI210_GEMMA3.config.world
};

/// The target of Gemma 3's text on two GPUs, with a layer behind the window and one that sees all.
///
/// # Errors
/// [`widths::gemma_config`]'s.
pub fn gemma() -> Result<Small, String> {
    let card = Card {
        root: Root {
            open,
            ..MI210_GEMMA3.card.root
        },
        ..MI210_GEMMA3.card
    };
    let config = BootConfig {
        world: SMALL_WORLD,
        ..MI210_GEMMA3.config
    };
    let target = Application {
        catalog: widths::gemma_catalog,
        plans: |source, m, kernels, at, copies| {
            widths::gemma_plans(source, m, kernels, at)?.planned(copies)
        },
        card,
        config,
        ..MI210_GEMMA3
    };
    Ok(Small {
        target,
        by: widths::GEMMA,
        text: widths::gemma_config()?,
        gpus: 2,
    })
}

/// The target of `model` on two GPUs.
fn small(model: &str) -> Result<Small, String> {
    match model {
        GEMMA3 => gemma(),
        GEMMA3_IN_LINE => {
            let of = gemma()?;
            Ok(Small {
                target: Application {
                    policy: || Box::new(ShortFirst),
                    ..of.target
                },
                ..of
            })
        }
        GEMMA3_BY_ARRIVAL => {
            let of = gemma()?;
            Ok(Small {
                target: Application {
                    policy: || Box::new(ByArrival),
                    ..of.target
                },
                ..of
            })
        }
        PICTURES => {
            // Over the card's common root, as the text. The target's own
            // (engines/gemma3/mi210-session) picks another age for the end of a prompt, and nothing
            // else: that this server does not show.
            let of = MI210_GEMMA3_PICTURES;
            let card = Card {
                root: Root {
                    open,
                    ..of.card.root
                },
                ..of.card
            };
            let target = Application {
                catalog: widths::gemma_words_catalog,
                plans: |source, m, kernels, at, copies| {
                    picture_plans(source, m, kernels, at)?.planned(copies)
                },
                card,
                ..of
            };
            Ok(Small {
                target,
                by: widths::GEMMA,
                text: widths::gemma_picture_config()?,
                gpus: 2,
            })
        }
        LLAMA => llama(2, 2),
        LLAMA_WIDE => {
            let of = llama(1, 2)?;
            Ok(Small {
                target: Application {
                    catalog: MI210_TWO.catalog,
                    ..of.target
                },
                by: widths::AS_SERVED,
                text: widths::one_layer(),
                ..of
            })
        }
        LLAMA_HEAD => llama_with_head(),
        other => Err(format!("{MODEL} {other}: {GEMMA3}, {PICTURES} or {LLAMA}")),
    }
}

/// The files that `make` gives for a start that `words` tell apart: those that another server of
/// this program made, or its own if there is no such folder ([`TABLES`]). Each start makes the same
/// ones, the cosines and sines of some million angles, for five seconds on a machine that is busy.
fn made_once(
    words: &[&str],
    make: impl FnOnce() -> Result<Vec<TableFile>, String>,
) -> Result<Vec<TableFile>, String> {
    let Some(dir) = TABLES.get() else {
        return make();
    };
    let dir = dir.join(hex(&sha256(words.join("\n").as_bytes())));
    let said = |e: std::io::Error| format!("the tables in {}: {e}", dir.display());
    std::fs::create_dir_all(&dir).map_err(said)?;
    // Held until this function ends: of two servers that start at once one makes them.
    let one = File::create(dir.join("lock")).map_err(said)?;
    one.lock().map_err(said)?;
    let whole = dir.join("whole");
    if whole.exists() {
        let mut files = Vec::new();
        for f in std::fs::read_dir(&whole).map_err(said)? {
            let f = f.map_err(said)?;
            let name = f.file_name().to_string_lossy().into_owned();
            let bytes = std::fs::read(f.path()).map_err(said)?;
            files.push(TableFile { name, bytes });
        }
        files.sort_by(|a, b| a.name.cmp(&b.name));
        return Ok(files);
    }
    let files = make()?;
    let new = dir.join("new");
    std::fs::create_dir_all(&new).map_err(said)?;
    for f in &files {
        std::fs::write(new.join(&f.name), &f.bytes).map_err(said)?;
    }
    std::fs::rename(&new, &whole).map_err(said)?;
    Ok(files)
}

/// Makes the inputs in the empty directory `dir`, runs `coral pin` and `coral serve` of the target
/// on its GPUs, from 0 on, and gives the exit code. `pictures`: its checkpoint has what a chat with
/// pictures is read by.
fn serve_in(dir: &Path, small: Small, pictures: bool, more: &[String]) -> Result<i32, String> {
    let Small {
        target,
        by,
        text,
        gpus,
    } = small;
    let stand_ins = &[
        "fake GPUs, and for two of them a fake RCCL, in the MI210s' place",
        <crate::Mi210Kernels as OverStandIns>::WHAT,
    ];
    let card = Card {
        gpus: || Ok(Listed { own: 2, all: 2 }),
        host_memory: || Some(1 << 40),
        nodes_memory: || None,
        card_memory: || None,
        ..target.card
    };
    let target = Application {
        stand_ins,
        card,
        ..target
    };
    let made = make_with(Path::new(KERNELS), 1, |m| widths::matrices(by, m))?;
    let one = |at: &str, bytes: &[u8]| {
        let path = dir.join(at);
        let not = |e: std::io::Error| format!("{}: {e}", path.display());
        std::fs::create_dir_all(path.parent().unwrap_or(dir)).map_err(not)?;
        std::fs::write(&path, bytes).map_err(not)
    };
    let set = |at: &str, files: &[NamedFile]| {
        files
            .iter()
            .try_for_each(|f| one(&format!("{at}/{}", f.name), &f.bytes))
    };
    set("kernels/gfx90a/manifests", &made.kernel_manifests)?;
    set("kernels/hipblaslt/manifests", &made.pick_manifests)?;
    set("objects", &made.objects)?;
    set("rocm", &made.runtime_files)?;
    set("hipblaslt", &made.matrix_files)?;
    set("several", &made.collective_files)?;
    one(
        "kernels/rocm/closure-files",
        list(&made.runtime_files).as_bytes(),
    )?;
    one(
        "kernels/hipblaslt/library-files",
        list(&made.matrix_files).as_bytes(),
    )?;
    one("checkpoint/config.json", text.as_bytes())?;
    let model = target
        .model
        .read(config(&text)?)
        .map_err(|e| format!("the model: {e:?}"))?;
    let at = dir.join("checkpoint");
    let mut weights = model.reference.data.weights;
    if planted(NO_WEIGHT) {
        let last = weights.pop().ok_or("a model without weights")?;
        println!(
            "planted: the checkpoint lacks {:?}",
            last.tensors.iter().map(|t| &t.name).collect::<Vec<_>>()
        );
    }
    let tables = checkpoint(&weights, &at, |dir| {
        made_once(&[target.name, &text], || target.tables(dir))
    })?;
    // `coral pin` makes these files too, but it does not run in every start.
    tables
        .iter()
        .try_for_each(|t| one(&format!("checkpoint/{}", t.name), &t.bytes))?;
    if pictures && !planted(NO_WORDS) {
        one("checkpoint/tokenizer.json", TOKENIZER.as_bytes())?;
        one("checkpoint/tokenizer_config.json", b"{}")?;
        one("checkpoint/chat_template.jinja", TEMPLATE.as_bytes())?;
    }
    if planted(NO_KERNEL) {
        let gone = dir.join(format!("kernels/gfx90a/manifests/{BIAS}.manifest"));
        std::fs::remove_file(&gone).map_err(|e| format!("{}: {e}", gone.display()))?;
    }
    MADE.set(made).map_err(|_| "one start a process")?;

    let path = |p: &str| {
        dir.join(p)
            .to_str()
            .map(str::to_string)
            .ok_or(format!("{}: not text", dir.display()))
    };
    let at = path("checkpoint")?;
    pinned_once(Path::new(&at), || {
        let mut listed = Vec::new();
        let pin = ["pin", target.name, &at].map(str::to_string);
        if run(&pin, &[&target], &mut listed).map_err(|e| e.to_string())?
            != coral_server_command::CLEAN
        {
            return Err(String::from_utf8_lossy(&listed).into_owned());
        }
        Ok(())
    })?;
    let mut args = [
        "serve",
        target.name,
        &at,
        "127.0.0.1:0",
        "--unverified-test-build",
    ]
    .map(str::to_string)
    .to_vec();
    let of_one = [
        ("--kernels", "kernels"),
        ("--objects", "objects"),
        ("--rocm", "rocm"),
        ("--lt-root", "hipblaslt"),
    ];
    let of_two = [
        ("--rccl", "several/librccl.so.1"),
        ("--tuner", "several/coral_tuner.so"),
    ];
    let of_two = if gpus > 1 { &of_two[..] } else { &[] };
    for (name, p) in of_one.iter().chain(of_two) {
        args.extend([name.to_string(), path(p)?]);
    }
    if gpus > 1 {
        args.extend(["--gpus", "0,1"].map(str::to_string));
    }
    args.extend_from_slice(more);
    run(&args, &[&target], &mut std::io::stdout()).map_err(|e| e.to_string())
}

/// The server's process: [`MODEL`] and its model, and `coral serve`'s own options after them. Gives
/// its exit code.
///
/// # Errors
/// The inputs were not made, or the pins were refused: why.
pub fn serve(words: &[String]) -> Result<i32, String> {
    let [name, model, more @ ..] = words else {
        return Err(format!("{MODEL} {GEMMA3}, {PICTURES} or {LLAMA}"));
    };
    // A start that is told how long a step takes has GPUs that take it.
    if let Some(us) = std::env::var("CORAL_HOST_STEP_US")
        .ok()
        .and_then(|us| us.parse().ok())
    {
        coral_ffi_fakes::host_time::begin(std::time::Duration::from_micros(us), || 0);
    }
    if name != MODEL {
        return Err(format!("{name}: {MODEL} comes first"));
    }
    let more = match more {
        [name, fault, more @ ..] if name == PLANT => {
            if !FAULTS.contains(&fault.as_str()) {
                return Err(format!("{PLANT} {fault}: one of {}", FAULTS.join(", ")));
            }
            FAULT.set(fault.clone()).map_err(|_| "one fault a start")?;
            more
        }
        more => more,
    };
    serve_small(small(model)?, model == PICTURES, more)
}

/// The server's process for one small target, with `coral serve`'s own options `more`. Gives its
/// exit code.
///
/// # Errors
/// As [`serve`].
pub fn serve_small(small: Small, pictures: bool, more: &[String]) -> Result<i32, String> {
    let dir = std::env::temp_dir().join(format!("coral-fake-serve-mi210-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    let code = serve_in(&dir, small, pictures, more);
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    code
}
