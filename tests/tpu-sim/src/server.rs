//! **A start of `coral serve` for the small model** ([`target`]): the served application and its
//! card with the small table, the simulated chips and the test's own root in the places of Llama's
//! table, the chips and the served root. The command, the start, the groups of files, the serving
//! loop and the frontend are those of the server.
use crate::chips::{SimulatedMesh, Programs};
use crate::root::{self, SmallChips};
use crate::small::SmallModel;
use crate::texts;
use coral_device_tpu::{constants_of, ChipKind, MeshPins};
use coral_device_tpu_vendor::{CompiledVendor, OpensDriver};
use coral_plan_schema::open::{FileGroup, OpenConfig, OpenedWith, SessionConfig, TargetConstants};
use coral_plan_schema::program::ProgramWire;
use coral_server_startup::{
    Application, BootConfig, Card, CardKernels, ChipMemory, Listed, LoadedSession, NoSession,
    OpenRoot, Root, WorldConfig,
};
use coral_runtime_plugin::plugin::pinned::{set_digest, PinnedFile};
use coral_tcb::digest::sha256;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

/// The flag of a start that says itself that nothing served is verified.
pub const FLAG: &str = "--unverified-test-build";

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The programs' names and digests, as a card's table has them.
fn digests<M: SmallModel>() -> &'static [(&'static str, &'static str)] {
    let hexed = |p: &texts::Emitted| (p.name, &*hex(&p.sha256).leak());
    let all: Vec<_> = texts::all_of::<M>().iter().map(hexed).collect();
    all.leak()
}

/// The data of the small model's program with the text `text`.
fn program_data<M: SmallModel>(text: &[u8; 32]) -> Option<ProgramWire> {
    let mut all = texts::all_of::<M>().iter();
    all.find(|p| p.sha256 == *text).map(|p| p.wire.clone())
}

/// The mesh's constants, with the requests that a table of `M` holds.
fn constants<M: SmallModel, V: OpensDriver + 'static>() -> TargetConstants {
    TargetConstants {
        max_requests: M::SLOTS,
        ..constants_of::<CompiledVendor<V>, SmallChips>()
    }
}

/// How many steps `M` may have under way.
pub fn steps_under_way<M: SmallModel>() -> u32 {
    let served = M::served().config.world.max_in_flight_batches;
    M::IN_FLIGHT.unwrap_or(served)
}

/// The small model `M` on the mesh that `V` opens, whose root is `open`.
#[must_use]
pub fn target<M: SmallModel, V: OpensDriver + 'static>(open: OpenRoot) -> Application {
    let served = M::served();
    let card = served.card;
    Application {
        name: M::NAME,
        card: Card {
            gpus: || Ok(Listed { own: 1, all: 1 }),
            // Whatever the machine of the test has.
            // The card counts 8 GB for the server itself, whatever the model: a host of this test
            // has them.
            host_memory: || Some(64 << 30),
            // The simulated chips are where two steps beside a window or beside states are tried
            // first.
            several_beside_a_window: true,
            several_beside_states: true,
            kernels: CardKernels {
                digests: digests::<M>(),
                ..card.kernels
            },
            chips: card.chips.map(|of| ChipMemory {
                program: program_data::<M>,
                ..of
            }),
            root: Root {
                constants: constants::<M, V>,
                open,
                ..card.root
            },
            ..card
        },
        model: M::family(),
        catalog: M::catalog,
        plans: |_, m, kernels, at, copies| {
            let plans = M::plans_at(m, kernels, at)?.planned(copies)?;
            Ok(M::said(plans))
        },
        stand_ins: &["the chips are simulated, and the model is a small one of a test's own"],
        config: BootConfig {
            world: WorldConfig {
                ranks: M::RANKS,
                max_pages: Some(M::PAGES),
                page_rows: M::PAGE_ROWS,
                recurrent_states: M::STATES,
                max_in_flight_batches: steps_under_way::<M>(),
                window_kept_pages: M::WINDOW.map(|w| w.1),
                ..served.config.world
            },
            ..served.config
        },
        policy: M::POLICY.unwrap_or(served.policy),
        ..served
    }
}

/// The pins of the manifests and of the library among `files`: what a reviewer writes into a root
/// that is to open these and no others.
#[must_use]
pub fn pins_of(files: &[FileGroup]) -> MeshPins {
    let of = |name: &str| {
        let group = files.iter().find(|g| g.name == name);
        let files = &group.expect("a group of the mesh").files;
        let hashed = |f: &coral_plan_schema::open::NamedFile| -> PinnedFile {
            (f.name.clone(), f.bytes.clone(), sha256(&f.bytes))
        };
        set_digest(&files.iter().map(hashed).collect::<Vec<_>>())
    };
    MeshPins {
        runtime: of("TPU runtime"),
        kernel_manifests: of("kernel manifests"),
    }
}

/// A folder with all that a start reads: the checkpoint, and the programs as `tools/tpubuild` lays
/// them out. It goes with the value.
pub struct Folder(PathBuf, &'static str);

impl Drop for Folder {
    fn drop(&mut self) {
        let _gone = std::fs::remove_dir_all(&self.0);
    }
}

impl Folder {
    /// A new one, of the name `name`, for chips with the programs `P`.
    #[must_use]
    pub fn new<M: SmallModel, P: Programs>(name: &str) -> Self {
        let at = std::env::temp_dir().join(format!("coral-tpu-sim-{name}-{}", std::process::id()));
        let _old = std::fs::remove_dir_all(&at);
        for folder in ["manifests", "objects", "programs", "model"] {
            std::fs::create_dir_all(at.join(folder)).expect("a folder");
        }
        let put = |file: &str, bytes: &[u8]| std::fs::write(at.join(file), bytes).expect("a file");
        let mut list = String::new();
        for p in texts::all_of::<M>() {
            let compiled = P::of(p).1;
            let digest = hex(&sha256(compiled.as_bytes()));
            put(
                &format!("manifests/{}.manifest", p.name),
                format!(
                    "{} {digest}\n{{\n \"mesh\": \"{}-8\",\n \"temporary_bytes\": 1,\n \"code_bytes\": 1,\n}}\n",
                    hex(&p.sha256),
                    SmallChips::chip()
                )
                .as_bytes(),
            );
            put(&format!("objects/{}.mlir", p.name), p.text.as_bytes());
            put(&format!("programs/{digest}.pjrt"), compiled.as_bytes());
            list += &format!("programs/{digest}.pjrt {digest}\n");
        }
        put("program-files", list.as_bytes());
        put("libtpu.so", b"no library: the chips are simulated");
        put("libtpu-files", b"libtpu.so 0\n");
        put("model/config.json", M::config().as_bytes());
        put("model/model.safetensors", &M::checkpoint());
        for (name, bytes) in M::files() {
            put(&format!("model/{name}"), &bytes);
        }
        Folder(at, M::NAME)
    }

    /// Where the model is.
    #[must_use]
    pub fn model(&self) -> PathBuf {
        self.0.join("model")
    }

    /// The words of the command line for a start from it.
    #[must_use]
    pub fn words(&self) -> Vec<String> {
        let path = |p: &Path| p.display().to_string();
        let model = path(&self.model());
        let mut all = vec!["serve", self.1, &model, "127.0.0.1:0"]
            .into_iter()
            .map(str::to_string)
            .collect::<Vec<_>>();
        for (option, folder) in [
            ("--kernels", self.0.clone()),
            ("--objects", self.0.join("objects")),
            ("--programs", self.0.clone()),
            ("--libtpu", self.0.clone()),
        ] {
            all.extend([option.to_string(), path(&folder)]);
        }
        all.push(FLAG.to_string());
        all
    }
}

/// Opens the test's root on chips with the programs `P`, with the pins of the files that it is
/// given, and starts the session, as the served card's own code does it.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
pub fn open<M: SmallModel, P: Programs>(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    let pins = pins_of(&config.files);
    let mut opened = root::open_for::<M, SimulatedMesh<P, M>>(config, pins).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::Refused { why, closed }
    })?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    let running = opened.running(session).map_err(|n| {
        let (why, closed) = n.into_parts();
        NoSession::NotStarted {
            why,
            closed: closed.map(|_closed| ()),
        }
    })?;
    Ok(LoadedSession::new(running, || false).holding(move || files.give_back_one()))
}

/// What the start handed over last. [`prepared`] has it to itself while it runs.
static TAKEN: Mutex<Option<(OpenConfig, SessionConfig)>> = Mutex::new(None);

#[allow(
    clippy::result_large_err,
    clippy::unnecessary_wraps,
    reason = "the form of a root's function"
)]
fn take(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    _: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    *TAKEN.lock().unwrap_or_else(PoisonError::into_inner) = Some((config, session));
    Err(NoSession::Stopped)
}

/// What the start of `coral serve` hands the root for the model `M` on chips with the programs `P`,
/// once `coral pin` has made the table of angles and the pins of the checkpoint.
pub fn prepared_for<M: SmallModel, P: Programs>(name: &str) -> (OpenConfig, SessionConfig) {
    static TURN: Mutex<()> = Mutex::new(());
    let _turn = TURN.lock().unwrap_or_else(PoisonError::into_inner);
    let folder = &Folder::new::<M, P>(name);
    let target = target::<M, SimulatedMesh<P, M>>(take);
    let mut out = vec![];
    pin(folder, &target);
    coral_server_command::run(&folder.words(), &[&target], &mut out).expect("lines in memory");
    let said = String::from_utf8_lossy(&out);
    let mut taken = TAKEN.lock().unwrap_or_else(PoisonError::into_inner);
    taken
        .take()
        .unwrap_or_else(|| panic!("the start did not get to the root:\n{said}"))
}

/// `coral pin` over the folder's checkpoint.
pub fn pin(folder: &Folder, target: &Application) {
    let words = ["pin", folder.1, &folder.model().display().to_string()].map(str::to_string);
    let mut out = vec![];
    let code = coral_server_command::run(&words, &[target], &mut out).expect("lines in memory");
    assert_eq!(code, 0, "{}", String::from_utf8_lossy(&out));
}
