//! The plans of the tiny Gemma 3 ([`crate::authors::gemma3`]), built by `coral-planner-lm` from the
//! CPU's catalog. The layers keep their keys and values in pages of [`PAGE_ROWS`] rows, those with
//! a window in a store of their own, which gives old pages back ([`build_paged`]). They are checked
//! under the served library.
use coral_cpu_kernels::{apart_catalog, sliding_window_catalog, TARGET};
use coral_model_gemma3::config::{Gemma3Config, Sight};
use coral_model_gemma3::graph::{Gemma3Model, Gemma3Window};
use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
use coral_plan_schema::planned::Placement;
use coral_plan_schema::kernel::{BatchBucketListWire, KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{PromptForm, RegionWire, StoreWire, TokenFamily, TokenModel};
use crate::authors::gemma3::config;
use crate::read::ReadPlans;
use crate::tiny::copy::{COPY_DIGEST, HOST_COPY_DIGEST, HOST_READ_DIGEST};
use crate::tiny::paged::state_ranges;
use crate::tiny::plan::DEVICE;

/// Rows a page holds.
pub const PAGE_ROWS: u64 = 4;
/// Pages of the store that keeps every page.
pub const PAGES: u64 = 97;
/// Pages of the store with a sliding window, fewer than the other one has: a page number of the one
/// is not that of the other.
pub const WINDOW_PAGES: u64 = 29;
/// The rows of the block table and the entries of one, as the CPU's kernels read it.
pub const TABLE: (usize, usize) = (32, 16);
/// The record classes, one plan each, of no more than 8 rows: a class where a prompt goes in
/// gathers its emitting rows by a pick table, and in the class of one row the row emits.
pub const CLASSES: [BatchBucketWire; 3] = [
    BatchBucketWire {
        requests: 4,
        tokens: 8,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 1,
    },
    BatchBucketWire {
        requests: 1,
        tokens: 8,
    },
];

/// The model's graph.
pub fn graph() -> Result<Gemma3Model, String> {
    Gemma3Model::new(Gemma3Config::read(&mut config()?).map_err(|e| format!("{e:?}"))?)
}

/// The model as its family gives it to a server.
pub fn token_model() -> Result<TokenModel, String> {
    Gemma3Window.read(config()?).map_err(|e| format!("{e:?}"))
}

/// The store of the layers that see every place.
pub const WHOLE: u64 = 0;
/// That of the layers with a window.
pub const WINDOW: u64 = 1;

/// The plans over [`PAGES`] and [`WINDOW_PAGES`] pages. Their contracts bound their parameters
/// ([`state_ranges`]).
pub fn build_paged() -> Result<ReadPlans, String> {
    build_paged_with([PAGES, WINDOW_PAGES], |_| ())
}

/// The plans with so many `pages` in the stores [`WHOLE`] and [`WINDOW`], by the CPU's kernels as
/// `change` leaves them.
pub fn build_paged_with(
    pages: [u64; 2],
    change: impl FnOnce(&mut KernelCatalogWire),
) -> Result<ReadPlans, String> {
    build_model(&token_model()?, &pages, change)
}

/// The same with one plan for each of `classes`.
pub fn build_paged_at(pages: [u64; 2], classes: &[BatchBucketWire]) -> Result<ReadPlans, String> {
    build_paged_with(pages, |kernels| {
        kernels.batch_buckets = vec![BatchBucketListWire {
            devices: 1,
            buckets: classes.to_vec(),
        }];
        kernels
            .entries
            .iter_mut()
            .for_each(|e| e.covers.buckets = classes.to_vec());
    })
}

/// The plans of another `model`, with so many `pages` in each of its stores: for one with a planted
/// mistake.
pub fn build_model(
    model: &TokenModel,
    pages: &[u64],
    change: impl FnOnce(&mut KernelCatalogWire),
) -> Result<ReadPlans, String> {
    plans_of(model, pages.to_vec(), sliding_window_catalog(), change)
}

/// The store of the sliding-window layers in [`apart_model`].
pub const THIRD: u64 = 2;

/// The model with the keys of each layer that sees every place in store `keys` of pages, 0 or 1,
/// and its values in the other, each of which keeps every page. So the attention of these layers
/// reads two stores. A layer with a window has both in store [`THIRD`], which gives old pages back.
/// A region has room for twice as much as one of the two: the CPU's kernels ask for the page of a
/// layer with both.
pub fn apart_model(keys: u64) -> Result<TokenModel, String> {
    let m = graph()?;
    let mut region_of = vec![None; m.graph.nodes.len()];
    let mut stores = vec![];
    for (l, layer) in (0u64..).zip(&m.layers) {
        let whole = m.config.sight(l) == Sight::Whole;
        stores.push(if whole { keys } else { THIRD });
        for n in layer.norm_in.0..=layer.sum_ffn.0 {
            region_of[n as usize] = Some(stores.len() as u64 - 1);
        }
        if whole {
            stores.push(1 - keys);
            region_of[layer.qkv[2].0 as usize] = Some(stores.len() as u64 - 1);
        }
    }
    let region = |store| RegionWire {
        store,
        cell_bytes: 2 * m.config.kv_width() * 4,
        has_stated_values: true,
    };
    let of_pages = |back| StoreWire {
        cells: None,
        steps_read: back,
        in_place: false,
    };
    Ok(TokenModel {
        stores: vec![
            of_pages(None),
            of_pages(None),
            of_pages(Some(m.config.window)),
        ],
        regions: stores.into_iter().map(region).collect(),
        region_of,
        reference: m.reference()?,
        max_context_tokens: m.config.max_context_tokens,
        prompt: PromptForm::Pieces,
        graph: m.graph,
    })
}

/// The plans of [`apart_model`] with `pages` pages in its stores, by the CPU's kernels of two
/// stores as `change` leaves them.
pub fn build_apart_stores(
    keys: u64,
    pages: [u64; 3],
    change: impl FnOnce(&mut KernelCatalogWire),
) -> Result<ReadPlans, String> {
    plans_of(&apart_model(keys)?, pages.to_vec(), apart_catalog(), change)
}

/// The plans of `model` on the CPU, with a pool of `pages` for each of its stores.
fn plans_of(
    model: &TokenModel,
    pages: Vec<u64>,
    mut kernels: KernelCatalogWire,
    change: impl FnOnce(&mut KernelCatalogWire),
) -> Result<ReadPlans, String> {
    let at = Placement {
        device_kind: TARGET.to_string(),
        backend: TARGET.to_string(),
        devices: vec![DEVICE],
        rows_per_page: PAGE_ROWS,
        pages,
        slots: TABLE.0 as u64,
        recurrent_states: None,
        copy_digest: COPY_DIGEST.to_vec(),
        host_copy_digest: HOST_COPY_DIGEST.to_vec(),
        host_read_digest: HOST_READ_DIGEST.to_vec(),
        host_slice_digest: vec![6; 32],
    };
    // The CPU's kernels take any number of rows; their entries list the classes that other tests
    // use.
    kernels.batch_buckets = vec![BatchBucketListWire {
        devices: 1,
        buckets: CLASSES.to_vec(),
    }];
    for e in &mut kernels.entries {
        e.covers.buckets = CLASSES.to_vec();
    }
    change(&mut kernels);
    let mut plans: ReadPlans = plans_on_gpus(model, &Parallelism::ONE, &kernels, &at)
        .map_err(|e| format!("{e:?}"))?
        .into();
    state_ranges(&mut plans.deployment);
    Ok(plans)
}
