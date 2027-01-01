//! **The served targets of Llama themselves, over chips that compute nothing** ([`target`]): the
//! applications `tpu` and `tpu-v6e` with their own names, plans, kernels, table of programs, policy
//! and limits, on a checkpoint of the published widths.
//!
//! Put in by this module: the chips ([`BlankChips`]), on which every number of a result is the word
//! that [`Gives`] names; the files of the programs, each a line that names the program in whose
//! place it stands, since the texts of `tpu` are frozen and not in this tree; the pins of those
//! files; and the numbers of the checkpoint, which are all 0. Its file is as long as a real one and
//! takes no room on a disk.
//!
//! **What a start over them shows: that the target starts and answers. It shows nothing of a
//! number.**
use crate::server::{pins_of, FLAG};
use coral_backend_compiled_driver::arrays::{
    ArrayType, ChipArguments, ChipArrays, CompiledProgram, Element, Execution, HoldsBytes,
    ProgramArgument, ProgramParameter, ProgramSignature, Waited,
};
use coral_backend_compiled_driver::driver::{KeepsCalls, ProgramDriver};
use coral_backend_compiled_driver::refusal::{CopyNotDone, DriverError, ExecuteError, Executed};
use coral_device_tpu::{ChipKind, MeshTarget, V5e, V6e};
use coral_device_tpu_vendor::{program_data, CompiledVendor, OpensDriver};
use coral_kernel_tpu::declared::KERNELS;
use coral_kernel_tpu::programs::{digest_for, question, PartOfUnit, DIGESTS};
use coral_llama31_tpu::{served_plans, tpu, tpu_v6e, Form, Tpu, TpuV6e};
use coral_made_up::{MadeUp, MadeUpAnswer, Question};
use coral_model_llama31::ROPE_TABLE;
use coral_plan_contract_builders::card::of_card;
use coral_plan_ir::plugin::kernels::PartAsked;
use coral_plan_kernel_declarations::kernel_of;
use coral_plan_program_head::with_head;
use coral_plan_schema::open::{OpenConfig, OpenedWith, SessionConfig};
use coral_plan_schema::program::ProgramWire;
use coral_plan_schema::read_config::read_config;
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_runtime_root_session::LmSession;
use coral_server_startup::{
    Application, Card, CardKernels, ChipMemory, Listed, LoadedSession, NoSession, Root,
};
use coral_tcb::digest::sha256;
use coral_tpu_sim_root::{ProgramAnswer, ProgramAsked, PutInKernels, PutInRoot};
use std::collections::BTreeMap;
use std::io::Write;
use std::marker::PhantomData;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Duration;

/// The published configuration.
const LLAMA: &str = include_str!("../../../std/models/configs/llama31_8b.config.json");

/// The layers of the published model.
const LAYERS: u64 = 32;

/// A served target of Llama.
pub trait Served: Form {
    /// The kind of its chips.
    type Chips: ChipKind;
    /// How many layers the checkpoint of its test has. The programs of `tpu` are each of one layer,
    /// and those of `tpu-v6e` of all 32.
    const LAYERS: u64;
    /// The target.
    fn application() -> Application;
}

impl Served for Tpu {
    type Chips = V5e;
    const LAYERS: u64 = 2;
    fn application() -> Application {
        tpu()
    }
}

impl Served for TpuV6e {
    type Chips = V6e;
    const LAYERS: u64 = LAYERS;
    fn application() -> Application {
        tpu_v6e()
    }
}

/// What every number of a result is, as the host reads it.
pub trait Gives: Send + Sync + 'static {
    /// The word of each row that is picked.
    const WORD: i64;
}

/// A word of the vocabulary.
pub struct OneWord;

impl Gives for OneWord {
    const WORD: i64 = 7;
}

/// Planted: what the sampler says of a row without numbers, which is no word.
pub struct NoWord;

impl Gives for NoWord {
    const WORD: i64 = -2;
}

fn hex(digest: &[u8]) -> String {
    digest.iter().map(|b| format!("{b:02x}")).collect()
}

/// The digest that `digits` say.
fn unhex(digits: &str) -> [u8; 32] {
    let mut out = [0; 32];
    for (at, byte) in out.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&digits[2 * at..2 * at + 2], 16).expect("a digest in hex");
    }
    out
}

/// The text that stands in the place of the one with the digest `of`. Its first lines are those
/// that the other has: what the program takes and gives, which the start reads.
fn text_for(of: &[u8; 32]) -> Vec<u8> {
    let rest = format!("in the place of the text {}\n", hex(of)).into_bytes();
    match program_data(of) {
        Some(own) => with_head(own.mesh, &own.takes, &own.gives, &rest),
        None => rest,
    }
}

/// Its digest.
fn in_place_of(of: &[u8; 32]) -> [u8; 32] {
    sha256(&text_for(of))
}

/// A program of the mesh's table, by the digests of two texts.
struct Program {
    /// Its own.
    own: [u8; 32],
    /// The one that stands in its place.
    put: [u8; 32],
}

/// Every program of the mesh's table, by its name.
fn programs() -> &'static BTreeMap<&'static str, Program> {
    static ALL: OnceLock<BTreeMap<&str, Program>> = OnceLock::new();
    ALL.get_or_init(|| {
        let of = |(name, digits): &(&'static str, &str)| {
            let own = unhex(digits);
            let put = in_place_of(&own);
            (*name, Program { own, put })
        };
        DIGESTS.iter().map(of).collect()
    })
}

/// The table of digests with those of the texts put in.
fn digests() -> &'static [(&'static str, &'static str)] {
    static ALL: OnceLock<Vec<(&str, &str)>> = OnceLock::new();
    ALL.get_or_init(|| {
        let all = programs().iter();
        all.map(|(name, p)| (*name, &*hex(&p.put).leak())).collect()
    })
}

/// The data of the program in whose place the text with the digest `put` stands: its own row.
fn data_of(put: &[u8; 32]) -> Option<ProgramWire> {
    static OWN: OnceLock<BTreeMap<[u8; 32], [u8; 32]>> = OnceLock::new();
    let own = OWN.get_or_init(|| programs().values().map(|p| (p.put, p.own)).collect());
    Some(ProgramWire {
        text_sha256: *put,
        ..program_data(own.get(put)?)?
    })
}

fn digest_of(name: &str) -> Option<[u8; 32]> {
    programs().get(name).map(|p| p.put)
}

/// A question of the start to the table of kernels, for chips of the kind `K`.
pub struct KernelAsked<K>(Question, PhantomData<K>);

impl<K> From<Question> for KernelAsked<K> {
    fn from(question: Question) -> Self {
        KernelAsked(question, PhantomData)
    }
}

impl<K: ChipKind> From<KernelAsked<K>> for MadeUpAnswer {
    fn from(KernelAsked(q, _): KernelAsked<K>) -> Self {
        let found = of_card(KERNELS, digest_of, &q.name, q.variant, &q.args);
        MadeUpAnswer {
            target: K::target(),
            kernel: found.and_then(kernel_of),
        }
    }
}

/// A question of the start to the table of merged units, for chips of the kind `K`.
pub struct UnitAsked<K>(ProgramAsked, PhantomData<K>);

impl<K> From<ProgramAsked> for UnitAsked<K> {
    fn from(asked: ProgramAsked) -> Self {
        UnitAsked(asked, PhantomData)
    }
}

impl<K: ChipKind> From<UnitAsked<K>> for ProgramAnswer {
    fn from(UnitAsked(unit, _): UnitAsked<K>) -> Self {
        fn of(p: &PartAsked) -> PartOfUnit<'_> {
            PartOfUnit {
                name: &p.name,
                variant: p.row,
                sizes: &p.args,
                wires: &p.wires,
                params: &p.params,
            }
        }
        let parts: Vec<_> = unit.parts.iter().map(of).collect();
        let own = digest_for(K::target(), &question(&parts, &unit.inner));
        ProgramAnswer {
            digest: own.map(|own| in_place_of(&own).to_vec()),
        }
    }
}

/// **The mesh's own kernels for chips of the kind `K`**, with the digests of the texts put in.
type Kernels<K> = PutInKernels<MadeUp<KernelAsked<K>>, UnitAsked<K>>;

/// What opens the chips of the target `F`, which give `G`.
pub struct OpensBlank<F, G>(PhantomData<(F, G)>);

impl<F: Served, G: Gives> OpensDriver for OpensBlank<F, G> {
    type Driver = BlankChips;

    fn wire_of(text: &[u8; 32]) -> Option<ProgramWire> {
        data_of(text)
    }

    fn open(_: PinnedFile) -> Result<BlankChips, String> {
        Ok(BlankChips {
            target: F::Chips::target(),
            word: G::WORD,
        })
    }
}

/// **Eight chips that compute nothing.** They keep of an array what it is and not what it holds,
/// and everything that is asked of them is over at once.
pub struct BlankChips {
    target: &'static str,
    word: i64,
}

/// How many there are.
const CHIPS: usize = 8;

/// An array on a chip.
pub struct BlankArray {
    chip: usize,
    of: ArrayType,
}

/// Something that is over.
pub struct Over;

impl HoldsBytes for BlankArray {}

impl KeepsCalls for BlankChips {}

/// Why `inputs` are not what `signature` takes, if they are not.
fn wrong(signature: &ProgramSignature, inputs: &[ChipArguments<'_, BlankArray>]) -> Option<String> {
    if inputs.len() != CHIPS {
        return Some(format!("arguments for {} chips", inputs.len()));
    }
    inputs.iter().enumerate().find_map(|(chip, own)| {
        let fits = |(given, takes): (&ProgramArgument<'_, BlankArray>, &ProgramParameter)| {
            let (array, donated) = match given {
                ProgramArgument::Donated(a) => (a, true),
                ProgramArgument::Borrowed(a) => (*a, false),
            };
            array.chip == chip && array.of == takes.of && donated == takes.donated
        };
        let whole = own.arguments.len() == signature.inputs.len()
            && own.arguments.iter().zip(&signature.inputs).all(fits);
        (!whole).then(|| format!("chip {chip} was given other arguments than the program takes"))
    })
}

impl ProgramDriver for BlankChips {
    type Program = ProgramSignature;
    type Array = BlankArray;
    type Event = Over;
    type Reading = ArrayType;

    fn chips(&self) -> usize {
        CHIPS
    }

    fn target(&self) -> String {
        self.target.into()
    }

    fn load(&mut self, compiled: &CompiledProgram) -> Result<ProgramSignature, DriverError> {
        if sha256(&compiled.bytes) != compiled.sha256 {
            return Err(DriverError::refused("another file than its maker wrote"));
        }
        Ok(compiled.signature.clone())
    }

    fn signature<'a>(&self, program: &'a ProgramSignature) -> &'a ProgramSignature {
        program
    }

    fn to_device(
        &mut self,
        chip: usize,
        bytes: Arc<Vec<u8>>,
        of: &ArrayType,
    ) -> Result<(BlankArray, Over), CopyNotDone> {
        if chip >= CHIPS || of.bytes() != Some(bytes.len() as u64) {
            let why = format!("{} bytes for chip {chip} are no {of:?}", bytes.len());
            return Err(CopyNotDone::Refused(DriverError::refused(why)));
        }
        let of = of.clone();
        Ok((BlankArray { chip, of }, Over))
    }

    fn execute(
        &mut self,
        program: &ProgramSignature,
        inputs: Vec<ChipArguments<'_, BlankArray>>,
    ) -> Executed<BlankArray, Over> {
        if let Some(why) = wrong(program, &inputs) {
            let given = |own: ChipArguments<'_, BlankArray>| ChipArrays {
                arrays: (own.arguments.into_iter())
                    .filter_map(|a| match a {
                        ProgramArgument::Donated(a) => Some(a),
                        ProgramArgument::Borrowed(_) => None,
                    })
                    .collect(),
            };
            return Err(ExecuteError::Refused {
                why: DriverError::refused(why),
                donated: inputs.into_iter().map(given).collect(),
            });
        }
        let on = |chip| ChipArrays {
            arrays: (program.outputs.iter().cloned())
                .map(|of| BlankArray { chip, of })
                .collect(),
        };
        Ok(Execution {
            outputs: (0..CHIPS).map(on).collect(),
            done: Over,
        })
    }

    fn ready(&mut self, _: &Over) -> Result<bool, DriverError> {
        Ok(true)
    }

    fn wait(&mut self, _: &Over, _: Duration) -> Result<Waited, DriverError> {
        Ok(Waited::Done)
    }

    fn read(&mut self, array: &BlankArray) -> Result<(ArrayType, Over), CopyNotDone> {
        Ok((array.of.clone(), Over))
    }

    fn bytes(&mut self, reading: ArrayType) -> Result<Vec<u8>, DriverError> {
        let long = (reading.bytes()).and_then(|n| usize::try_from(n).ok());
        let long = long.ok_or_else(|| DriverError::refused("an array without a length"))?;
        Ok(match reading.element {
            // The picks of a step, which are all that a server of these targets reads.
            Element::I64 => self.word.to_le_bytes().repeat(long / 8),
            _ => vec![0; long],
        })
    }

    fn free(&mut self, _: BlankArray) -> Result<(), DriverError> {
        Ok(())
    }

    fn unload(&mut self, _: ProgramSignature) -> Result<(), DriverError> {
        Ok(())
    }

    fn close(self) -> Result<(), DriverError> {
        Ok(())
    }
}

/// The root of the target's chips, with the pins of the files that it is given.
#[allow(
    clippy::result_large_err,
    reason = "a refusal is built once, at the start, and ends it"
)]
fn open<F: Served, G: Gives>(
    config: OpenConfig,
    session: SessionConfig,
    _: Option<u64>,
    on_opened: &mut dyn FnMut(OpenedWith),
) -> Result<LoadedSession, NoSession> {
    type Mesh<F, G> = MeshTarget<CompiledVendor<OpensBlank<F, G>>, <F as Served>::Chips>;
    let mesh = Mesh::<F, G>::pinned(pins_of(&config.files));
    let root = PutInRoot::<_, Kernels<F::Chips>>::on(mesh);
    let mut opened =
        LmSession::open(root, config).map_err(|n| NoSession::refused(n.into_parts()))?;
    on_opened(opened.opened_with().ok_or(NoSession::Stopped)?);
    let mut files = opened.checkpoint_memory();
    let running = opened
        .running(session)
        .map_err(|n| NoSession::not_started(n.into_parts()))?;
    Ok(LoadedSession::new(running, || false).holding(move || files.give_back_one()))
}

/// **The target `F` over chips that give `G`.** Everything that is not named here is the target's.
#[must_use]
pub fn target<F: Served, G: Gives>() -> Application {
    let served = F::application();
    let card = served.card;
    Application {
        card: Card {
            gpus: || Ok(Listed { own: 1, all: 1 }),
            // Whatever the machine of the test has: these chips hold nothing.
            host_memory: || Some(1 << 40),
            kernels: CardKernels {
                digests: digests(),
                ..card.kernels
            },
            chips: card.chips.map(|of| ChipMemory {
                program: data_of,
                ..of
            }),
            root: Root {
                open: open::<F, G>,
                ..card.root
            },
            ..card
        },
        // The target's own plans, where each launch of a program of the table names the text that
        // stands in its place: in the contracts of the units and in those of their parts.
        plans: |source, model, kernels, at, copies| {
            let mut plans = served_plans::<F>(source, model, kernels, at)?;
            let put: BTreeMap<_, _> = programs().values().map(|p| (p.own, p.put)).collect();
            let joins = plans.origins.iter_mut().flatten().flat_map(|o| &mut o.join);
            let parts = joins.flat_map(|j| &mut j.parts).map(|p| &mut p.contract);
            let all = plans.deployment.contracts.iter_mut().chain(parts);
            let events = all.flat_map(|c| &mut c.events);
            for launch in events.flat_map(|e| &mut e.launches) {
                let own = <[u8; 32]>::try_from(&launch.digest[..]).ok();
                if let Some(put) = own.and_then(|own| put.get(&own)) {
                    launch.digest = put.to_vec();
                }
            }
            plans.planned(copies)
        },
        stand_ins: &["the chips of this test compute nothing, and the programs' files are its own"],
        ..served
    }
}

/// A folder with all that a start of the target `F` reads. It goes with the value.
pub struct Files<F>(PathBuf, PhantomData<F>);

impl<F> Drop for Files<F> {
    fn drop(&mut self) {
        let _gone = std::fs::remove_dir_all(&self.0);
    }
}

impl<F: Served> Files<F> {
    /// A new one, of the name `name`.
    ///
    /// # Panics
    /// The disk refuses a file.
    #[must_use]
    pub fn new(name: &str) -> Self {
        let at = std::env::temp_dir().join(format!("coral-served-{name}-{}", std::process::id()));
        let _old = std::fs::remove_dir_all(&at);
        for folder in ["manifests", "objects", "programs", "model"] {
            std::fs::create_dir_all(at.join(folder)).expect("a folder");
        }
        let put = |file: &str, bytes: &[u8]| std::fs::write(at.join(file), bytes).expect("a file");
        let mut list = String::new();
        for (name, Program { own, put: text }) in programs() {
            let program = format!("in the place of the program {name}");
            let digest = hex(&sha256(program.as_bytes()));
            put(
                &format!("manifests/{name}.manifest"),
                format!(
                    "{} {digest}\n{{\n \"mesh\": \"{}-8\",\n \"temporary_bytes\": 1,\n \"code_bytes\": 1,\n}}\n",
                    hex(text),
                    F::Chips::chip()
                )
                .as_bytes(),
            );
            put(&format!("objects/{name}.mlir"), &text_for(own));
            put(&format!("programs/{digest}.pjrt"), program.as_bytes());
            list += &format!("programs/{digest}.pjrt {digest}\n");
        }
        put("program-files", list.as_bytes());
        put("libtpu.so", b"no library: the chips compute nothing");
        put("libtpu-files", b"libtpu.so 0\n");
        let all = format!("\"num_hidden_layers\":{LAYERS},");
        assert!(LLAMA.contains(&all), "the published configuration");
        let config = LLAMA.replace(&all, &format!("\"num_hidden_layers\":{},", F::LAYERS));
        put("model/config.json", config.as_bytes());
        checkpoint::<F>(&config, &at.join("model/model.safetensors"));
        Files(at, PhantomData)
    }

    /// The words of the command `coral pin` over its checkpoint.
    #[must_use]
    pub fn pin(&self) -> Vec<String> {
        let model = self.0.join("model").display().to_string();
        ["pin", F::NAME, &model].map(str::to_string).to_vec()
    }

    /// The words of the command line for a start from it.
    #[must_use]
    pub fn words(&self) -> Vec<String> {
        let path = |p: PathBuf| p.display().to_string();
        let (all, model) = (path(self.0.clone()), path(self.0.join("model")));
        let objects = path(self.0.join("objects"));
        let mut words = vec!["serve", F::NAME, &model, "127.0.0.1:0", FLAG];
        for (option, folder) in [
            ("--kernels", &all),
            ("--objects", &objects),
            ("--programs", &all),
            ("--libtpu", &all),
        ] {
            words.extend([option, folder]);
        }
        // A reply says how many words of its prompt the server had already.
        words.extend(["--enable-prompt-tokens-details", "on"]);
        words.into_iter().map(str::to_string).collect()
    }
}

/// Writes the checkpoint of the model that `config` describes: every tensor that it reads, by its
/// name and shape, and no number but 0. Nothing is written of the numbers, so the disk has the
/// file's head alone.
fn checkpoint<F: Served>(config: &str, at: &std::path::Path) {
    let source = read_config(config.as_bytes()).expect("a configuration");
    let model = F::MODEL.read(source).expect("Llama");
    let all = model.reference.data.weights.iter().flat_map(|w| &w.tensors);
    let (mut entries, mut end) = (vec![], 0);
    // `coral pin` makes the table of angles.
    for t in all.filter(|t| t.name != ROPE_TABLE) {
        let from = end;
        end += 2 * t.shape.iter().product::<u64>();
        let shape: Vec<String> = t.shape.iter().map(u64::to_string).collect();
        entries.push(format!(
            r#""{}":{{"dtype":"BF16","shape":[{}],"data_offsets":[{from},{end}]}}"#,
            t.name,
            shape.join(",")
        ));
    }
    let mut head = format!("{{{}}}", entries.join(",")).into_bytes();
    head.resize(head.len().next_multiple_of(8), b' ');
    let mut file = std::fs::File::create(at).expect("a file");
    let long = head.len() as u64;
    file.write_all(&long.to_le_bytes()).expect("its length");
    file.write_all(&head).expect("its head");
    file.set_len(8 + long + end).expect("its numbers");
}
