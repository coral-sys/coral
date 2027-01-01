//! The real Llama 3.1 8B's plans on one and on two MI210s, for the tests that read them
//! (`tests/llama`, `tests/llama_served`): one placement, and each deployment built once a process.
use coral_llama31_mi210::MI210;
use coral_model_llama31::{tp2::HALVES, Config, Llama31, Model};
use coral_planner_lm::plan::frame::{Pool, PoolRegion, PoolUnits};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_planner_lm::plan::Plans;
use coral_plan_schema::config::{ConfigReader, ConfigValue, ModelError, ModelSpec};
use coral_plan_schema::ids::{NodeIxWire, ParamIxWire};
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::model::ReferenceModelWire;
use coral_plan_schema::token_step::{MadeTable, PromptForm, TokenFamily, TokenModel};
use crate::qwen36::without;
use crate::read::ReadPlans;
use crate::config;
use std::collections::BTreeMap;
use std::sync::LazyLock;

/// The kernels that `coral serve mi210` makes its plans from.
pub fn catalog() -> KernelCatalogWire {
    (MI210.catalog)()
}

/// The published settings of Llama 3.1 8B that Coral reads (`std/models/configs/README.md`).
pub const EIGHT_B: &str = include_str!("../../../std/models/configs/llama31_8b.config.json");
/// The same with the settings of its drafter in it, as `tools/drafters/make_drafter.py` puts them
/// there.
pub const EIGHT_B_EAGLE3: &str =
    include_str!("../../../std/models/configs/llama31_8b_eagle3.config.json");

/// The plans on one and on two GPUs, built once a test process (about 5 s together): nothing
/// changes them, and a control that needs a wrong plan changes a copy.
static ONE: LazyLock<Result<ReadPlans, String>> = LazyLock::new(|| plans_of(&catalog(), 1));
static TWO: LazyLock<Result<ReadPlans, String>> = LazyLock::new(|| plans_of(&catalog(), 2));

/// The plans on `gpus` GPUs, one or two.
pub fn plans(gpus: u64) -> Result<&'static ReadPlans, String> {
    if gpus == 1 { &ONE } else { &TWO }
        .as_ref()
        .map_err(Clone::clone)
}

/// The plans on one GPU of steps that may take their word from the step before on the device
/// ([`TokenModel::fed`](coral_plan_schema::token_step::TokenModel::fed)), built once a test
/// process.
static FED: LazyLock<Result<ReadPlans, String>> = LazyLock::new(|| {
    let model = Llama31
        .read(config(EIGHT_B)?)
        .map_err(|e| format!("{e:?}"))?
        .fed()?;
    plans_at(&model, &catalog(), &placement(1)).map(ReadPlans::from)
});

/// The plans on one GPU whose step takes its word there. No server runs them.
pub fn fed_plans() -> Result<&'static ReadPlans, String> {
    FED.as_ref().map_err(Clone::clone)
}

/// The pages of the pool that `coral serve mi210` gives `gpus` GPUs: 21,056 a GPU.
pub const fn pages(gpus: u64) -> u32 {
    21_056 * gpus as u32
}

/// Where the plans run: `gpus` MI210s, a pool of [`pages`] pages of 16 rows and 32 slots.
pub fn placement(gpus: u64) -> Placement {
    Placement {
        device_kind: "hip:gfx90a:64".into(),
        backend: "hip:gfx90a".into(),
        devices: (1..=gpus).collect(),
        rows_per_page: 16,
        pages: vec![pages(gpus).into()],
        slots: 32,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    }
}

/// The plans that kernels of `catalog` give on `gpus` GPUs, one or two; each call builds them.
pub fn plans_of(catalog: &KernelCatalogWire, gpus: u64) -> Result<ReadPlans, String> {
    plans_of_text(EIGHT_B, catalog, &placement(gpus)).map(ReadPlans::from)
}

/// The plans of the Llama whose `config.json` is `text`, on the GPUs of `at`: one or two.
pub fn plans_of_text(
    text: &str,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_at(
        &Llama31.read(config(text)?).map_err(|e| format!("{e:?}"))?,
        catalog,
        at,
    )
}

/// The plans of `model`, a Llama, on the GPUs of `at`: one, or two by the model's halves.
pub fn plans_at(
    model: &TokenModel,
    catalog: &KernelCatalogWire,
    at: &Placement,
) -> Result<Plans, String> {
    plans_on_gpus(model, &Parallelism::of(&[1, 2], &HALVES), catalog, at)
        .map_err(|e| format!("plan builder: {e:?}"))
}

/// The pool of what `m` keeps on each of `gpus` GPUs, in pages of `page_rows` rows, for a test that
/// puts a target together by hand: each region that the model names, with a GPU's equal share of
/// the bytes of each row.
///
/// # Panics
/// So many GPUs cannot share the key heads.
pub fn pool(m: &Model, page_rows: u64, gpus: u64) -> Pool {
    assert!(
        gpus > 0 && m.config.kv_heads.is_multiple_of(gpus),
        "{} key heads on {gpus} GPUs",
        m.config.kv_heads
    );
    let regions = m.regions().into_iter().map(|r| {
        let (unit_bytes, units) = (
            page_rows * (r.cell_bytes / gpus),
            PoolUnits::Pages(ParamIxWire(0)),
        );
        PoolRegion {
            store: r.store,
            cells_per_unit: page_rows,
            unit_bytes,
            units,
            steps_read: None,
            stated: r.has_stated_values,
        }
    });
    Pool {
        regions: regions.collect(),
        once: false,
    }
}

/// **Llama 3.1 without its attention**: each layer is its norm, its feed-forward block and the sum
/// with its input. Nothing outlives a step. No model of the family: it is for a test of what
/// several GPUs join, on numbers of GPUs that no kernel for a part of the heads is built for.
pub struct FeedForwardAlone;

impl ModelSpec for FeedForwardAlone {
    fn name(&self) -> &'static str {
        "Llama 3.1 without its attention"
    }

    fn model_types(&self) -> &'static [&'static str] {
        Llama31.model_types()
    }

    fn reference(&self, config: &mut ConfigReader) -> Result<ReferenceModelWire, ModelError> {
        Ok(feed_forward_alone(config)?.reference)
    }
}

impl TokenFamily for FeedForwardAlone {
    fn read(&self, mut source: ConfigReader) -> Result<TokenModel, ModelError> {
        let model = feed_forward_alone(&mut source)?;
        source.finish()?;
        Ok(model)
    }

    /// No place is rotated, so it asks for no table.
    fn tables(&self, _: ConfigReader) -> Result<Vec<MadeTable>, String> {
        Ok(vec![])
    }
}

fn feed_forward_alone(config: &mut ConfigReader) -> Result<TokenModel, ModelError> {
    let said = |e: String| ModelError::Unsupported(e, ConfigValue::Null);
    let m = Model::new(Config::read(config)?).map_err(said)?;
    let whole = TokenModel {
        region_of: vec![None; m.graph.nodes.len()],
        graph: m.graph.clone(),
        reference: m.reference().map_err(|e| said(format!("{e:?}")))?,
        stores: vec![],
        regions: vec![],
        max_context_tokens: m.config.max_context_tokens,
        prompt: PromptForm::Pieces,
    };
    // A layer's second half reads what the layer before it gave.
    let given = std::iter::once(m.embed).chain(m.layers.iter().map(|l| l.sum_ffn));
    let passed: BTreeMap<u64, NodeIxWire> =
        m.layers.iter().map(|l| l.sum_attn.0).zip(given).collect();
    without(&whole, &m.step(), &passed).map_err(said)
}
