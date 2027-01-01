//! **What a small model brings to the simulated mesh** ([`SmallModel`]). The start, the root, the
//! chips, the emitter's texts and the client are one for all of them, and take the model as a type.
//! A name without one means the small Llama with merged units ([`MergedInRanks`]).
use crate::model::WordsTold;
use crate::texts::{self, Emitted};
use coral_lowering_stablehlo::calls::{plain, PinnedCalls};
use coral_backend_compiled_driver::arrays::ArrayType;
use coral_plan_ir::plugin::kernels::KernelDeclarations;
use coral_plan_schema::binary::Binary;
use coral_plan_schema::config::{ConfigReader, ModelError, ModelSpec};
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::{Placement, PlannedDeployment};
use coral_plan_schema::program::ProgramArrayWire;
use coral_plan_schema::token_step::{MadeTable, TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use coral_server_startup::{Application, PolicyOf};
use std::sync::OnceLock;

pub use crate::llama::twin::{TwinFewSaidMany, TwinGreedyFirst, TwinInRanks, TwinManyToFew, TwinWhole};
pub use crate::llama::LlamaInRanks;
pub use crate::merged::{MergedInRanks, WholeInRanks};

/// An array of a plan that outlives a step: the pages or the states of a layer.
pub struct KeptStore {
    /// Its type on one chip. The chips tell a store by it, so no other array has it.
    pub of: ArrayType,
    /// How many of its first dimensions count its entries: the states alone, or the pages and the
    /// positions of each.
    pub entry_dims: usize,
    /// Whether each chip has its own run of the pages, chip after chip, and not all of them.
    pub dealt: bool,
    /// Whether no request is ever given entry 0. The chips end a run in which a live row depends on
    /// it.
    pub first_is_nobodys: bool,
}

/// A small model: what its files say, its programs, how they lie on the chips, and its words by a
/// separate program.
pub trait SmallModel: Sized + Send + Sync + 'static {
    /// Its table, as a startup asks for it. The digests are those of the texts
    /// ([`crate::texts::digest_in`]).
    type Kernels: KernelDeclarations;

    /// The name of its target.
    const NAME: &'static str;
    /// Every program, by operator.
    const PROGRAMS: &'static [&'static [&'static Binary]];
    /// The pages of its pool, the positions of a page, and the requests that a table holds.
    const PAGES: u64;
    /// Of a second store, for layers with a window: its pages, and how many of them beside those
    /// that the requests count on.
    const WINDOW: Option<(u64, u32)> = None;
    /// How many such stores it has, each with so many pages.
    const WINDOWS: usize = 1;
    /// How many steps it may have under way, where the served target has another number.
    const IN_FLIGHT: Option<u32> = None;
    /// The positions of a page.
    const PAGE_ROWS: u64;
    /// The requests that a table holds.
    const SLOTS: u64;
    /// The units of its stores of states, if it has any.
    const STATES: Option<u64>;
    /// The ranks of its plans, all on the one device.
    const RANKS: usize;
    /// How the names of the programs begin that no unit has alone: the emitter refuses their text,
    /// and only a merged unit takes them in. Their digest stays a stand-in, which no text has.
    const NEVER_ALONE: &'static [&'static str] = &[];
    /// What its target decides of each step. `None`: what the served Llama of v5e decides.
    const POLICY: Option<PolicyOf> = None;

    /// Whether its plans launch every program of [`Self::PROGRAMS`], so that one without a text is
    /// a fault.
    fn launches_all() -> bool {
        true
    }

    /// The served target that its server is made of, but for the model, the kernels, the plans and
    /// the chips: how requests are taken in, how many steps are under way, the limits.
    fn served() -> Application {
        coral_llama31_tpu::tpu()
    }
    /// Its `config.json`.
    fn config() -> &'static str;
    /// What reads that file.
    fn family() -> &'static dyn TokenFamily;
    /// The model as a start reads it.
    fn model() -> TokenModel;
    /// The catalog that a plan builder asks.
    fn catalog() -> KernelCatalogWire;
    /// Its plans, placed as `at` says.
    ///
    /// # Errors
    /// The builder's own word.
    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String>;
    /// Its checkpoint, one safetensors file.
    fn checkpoint() -> Vec<u8>;
    /// The files that its folder has beside `config.json` and the checkpoint: those of its text.
    fn files() -> Vec<(&'static str, Vec<u8>)> {
        vec![]
    }
    /// The arrays of a program's arguments, in their order, and how they lie on the chips.
    fn arrays(b: &Binary) -> Vec<ProgramArrayWire>;
    /// What the start is told of the plans: what they say of themselves.
    fn said(plans: PlannedDeployment) -> PlannedDeployment {
        plans
    }
    /// The kernels and the chips that the texts are written for: plain operations for any chips,
    /// unless the model says otherwise.
    fn calls() -> PinnedCalls {
        plain()
    }
    /// What outlives a step, each type once.
    fn stores() -> Vec<KeptStore>;
    /// The text of every program of its plans, or every reason why there is none.
    ///
    /// # Errors
    /// The emitter's words.
    fn made() -> Result<Vec<Emitted>, Vec<String>> {
        texts::emitted::<Self>()
    }
    /// The place of its texts, one for each model.
    fn emitted() -> &'static OnceLock<Vec<Emitted>>;
    /// The `n` words behind `prompt` by the separate program, with each operator's result rounded
    /// to bf16 if `rounds`.
    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold;
}

/// The model `F` whose step can take its token from the step before, on the chips.
pub struct Fed<F>(pub F);

impl<F: TokenFamily> TokenFamily for Fed<F> {
    fn read(&self, source: ConfigReader) -> Result<TokenModel, ModelError> {
        let model = self.0.read(source)?;
        Ok(model.fed().expect("a model that can take the edge"))
    }

    fn tables(&self, source: ConfigReader) -> Result<Vec<MadeTable>, String> {
        self.0.tables(source)
    }
}

impl<F: TokenFamily> ModelSpec for Fed<F> {
    fn name(&self) -> &'static str {
        self.0.name()
    }

    fn model_types(&self) -> &'static [&'static str] {
        self.0.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        self.0.reference(config)
    }
}
