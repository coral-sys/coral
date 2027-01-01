//! **What a start computes before it has plans**: how many batches are in flight, the bytes that
//! the plans may take of each GPU, the pages of each store, and from these the plans. It is a
//! function of the target, the model's `config.json`, the options and the memory of the GPUs; no
//! file and no GPU is looked at here. A test that builds a target's plans asks this too, so that
//! they are the server's.
use super::{copy_pages, host_cache_places, listed, most_pages, pool_pages};
use super::{
    in_flight, prefix_cache, window_kept_pages, HOST_CACHE_PAGES, HOST_CACHE_STATES, IN_FLIGHT,
    MAX_COPY_PAGES, WINDOW_KEPT_PAGES,
};
use crate::config::MOST_IN_FLIGHT;
use crate::uses::check_uses;
use crate::{Application, OwnHostCache};
use coral_plan_schema::config::ConfigReader;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::open::{HostCacheSizesWire, TargetConstants};
use coral_plan_schema::planned::{CopyPages, Placement, PlannedDeployment};
use coral_plan_schema::token_step::{StoreWire, TokenModel};
use coral_server_command::Options;

/// **What a start computes before it has plans** ([`Application::sizing`]).
pub struct Sizing<'a> {
    target: &'a Application,
    options: &'a Options<'a>,
    fixed: TargetConstants,
    /// A reader of `config.json` that nobody has read yet.
    pub source: ConfigReader,
    /// The model that it describes.
    pub model: TokenModel,
    /// The target's kernels.
    pub catalog: KernelCatalogWire,
    /// The most batches in flight at once.
    pub depth: u32,
    /// The most bytes that the plans may take of each GPU.
    pub limit_bytes: u64,
    /// The bytes of each GPU that the collective library takes beside them.
    pub(super) library_bytes: u64,
    /// Whether requests may share prefixes, by the options alone.
    pub(super) prefix_cache: bool,
    /// The number of pages that the option or the target names. `None`: as many as fit.
    pub(super) said_pages: Option<u64>,
}

impl Application {
    /// The [`Sizing`] of a start of this target with `options`, for the model of the `config.json`
    /// with the bytes `json`. `card_memory`: the bytes of the smallest GPU, as the driver tells
    /// them ([`Card::card_memory`](crate::Card::card_memory)); `None`: the target's own number.
    ///
    /// # Errors
    /// An option with a wrong value, or a `config.json` that the target does not serve; and more
    /// than one batch in flight beside a store behind a window or beside recurrent states, on a
    /// card where no run has shown that to be right.
    pub fn sizing<'a>(
        &'a self,
        json: &[u8],
        options: &'a Options<'a>,
        card_memory: Option<u64>,
    ) -> Result<Sizing<'a>, String> {
        let (world, fixed) = (&self.config.world, (self.card.root.constants)());
        let several = self.several();
        let tried = several.map_or(MOST_IN_FLIGHT, |s| s.max_in_flight_batches);
        let depth = in_flight(options.get(IN_FLIGHT), world.max_in_flight_batches, tried)?;
        // Beside the plans lies as much on a card of any size, and what the collective library
        // takes.
        let library_bytes = several.map_or(0, |s| (s.library_bytes)(world.devices as u32));
        let beside = fixed
            .device_memory_bytes
            .saturating_sub(fixed.max_plan_device_bytes)
            .saturating_add(library_bytes);
        let limit_bytes = card_memory
            .unwrap_or(fixed.device_memory_bytes)
            .saturating_sub(beside);
        let most = most_pages(world.max_pages, world.devices)?;
        let (source, model) = self.model(json)?;
        // A store of states has cells. It reads older steps, as a store behind a window does.
        let states = |s: &StoreWire| s.cells.is_some();
        let window = |s: &StoreWire| s.steps_read.is_some() && !states(s);
        let has = |of: &dyn Fn(&StoreWire) -> bool| model.stores.iter().any(of);
        let card = &self.card;
        for (there, several, beside, shown) in [
            (
                has(&window),
                card.several_beside_a_window,
                "a store behind a window",
                "more to be right",
            ),
            (
                has(&states),
                card.several_beside_states,
                "recurrent states",
                "that states go rightly from one to the next",
            ),
        ] {
            if depth > 1 && there && !several {
                return Err(format!(
                    "{IN_FLIGHT} {depth}: beside {beside} this card takes one batch in flight, \
                     since no run on it has shown {shown}"
                ));
            }
        }
        let said_pages = pool_pages(&model, options.get("--pages"), most)?;
        Ok(Sizing {
            target: self,
            options,
            fixed,
            source,
            model,
            catalog: (self.catalog)(),
            depth,
            limit_bytes,
            library_bytes,
            prefix_cache: prefix_cache(options)?,
            said_pages,
        })
    }
}

impl Sizing<'_> {
    /// The pages that the sliding-window stores keep for requests that share a prefix, in a start
    /// with a host cache (`offloads`) or without. Without the prefix cache no request keeps a page
    /// there for another.
    pub(super) fn window_kept(&self, offloads: bool) -> Result<Option<u32>, String> {
        let world = &self.target.config.world;
        let ours = world
            .window_kept_pages(offloads)
            .filter(|_| self.prefix_cache);
        window_kept_pages(self.options.get(WINDOW_KEPT_PAGES), ours, &self.model)
    }

    /// Where the plans run, with `pages` pages for the stores that keep every step.
    ///
    /// # Errors
    /// An option with a wrong value, or a number of pages that no store can have.
    pub fn placement(&self, pages: u64, offloads: bool) -> Result<Placement, String> {
        let (world, fixed) = (&self.target.config.world, &self.fixed);
        let classes = self
            .catalog
            .classes_on(world.ranks as u64)
            .unwrap_or_default();
        Ok(Placement {
            device_kind: fixed.device_kind.clone(),
            backend: fixed.backend.clone(),
            devices: world.device_of_each_rank(fixed.first_gpu),
            rows_per_page: world.page_rows,
            pages: world.pages_by_store(
                &self.model,
                classes,
                fixed.max_requests,
                pages,
                (self.depth, self.window_kept(offloads)?),
            )?,
            slots: fixed.max_requests,
            recurrent_states: world.recurrent_states,
            copy_digest: fixed.copy_digest.clone(),
            host_copy_digest: fixed.host_copy_digest.to_vec(),
            host_read_digest: fixed.host_read_digest.to_vec(),
            host_slice_digest: fixed.host_slice_digest.to_vec(),
        })
    }

    /// The target's own host cache, which a start without a prefix cache does not have.
    pub(super) fn own_host_cache(&self) -> OwnHostCache {
        if self.prefix_cache {
            self.target.config.world.host_cache_pages
        } else {
            OwnHostCache::NONE
        }
    }

    /// The host cache by the options, or else with `own` pages.
    pub(super) fn places(&self, own: &[u32]) -> Result<HostCacheSizesWire, String> {
        let (world, options) = (&self.target.config.world, self.options);
        host_cache_places(
            &self.model,
            (
                options.get(HOST_CACHE_PAGES),
                options.get(MAX_COPY_PAGES),
                options.get(HOST_CACHE_STATES),
            ),
            (
                own,
                world.tokens_per_host_state,
                self.target.measured.initial_copy_pacing.pages,
            ),
            (world.recurrent_states, self.fixed.max_requests),
            world.page_rows,
        )
    }

    /// The plans with `pages` pages, for a start whose host cache has `resting` pages in each
    /// store.
    fn built(&self, resting: &[u64], pages: u64) -> Result<PlannedDeployment, String> {
        let offloads = !resting.is_empty();
        let at = self.placement(pages, offloads)?;
        let make = |copies: &CopyPages| {
            (self.target.plans)(self.source.clone(), &self.model, &self.catalog, &at, copies)
        };
        let made = make(&copy_pages(resting)).map_err(|why| {
            // It is the option's fault only if there are plans without the copies.
            match offloads && make(&CopyPages::default()).is_ok() {
                true => format!("{HOST_CACHE_PAGES} {}: {why}", listed(resting)),
                false => why,
            }
        })?;
        check_uses(&made.deployment, &made.uses)?;
        Ok(made)
    }

    /// The pages of a start whose host cache has `resting` pages in each store: those that somebody
    /// named, or else as many as fit.
    fn pages(&self, resting: &[u64]) -> Result<u64, String> {
        let (world, context) = (&self.target.config.world, self.model.max_context_tokens);
        let built = |pages| self.built(resting, pages);
        self.said_pages.map_or_else(
            || world.pages_that_fit(context, self.limit_bytes, built),
            Ok,
        )
    }

    /// **The pages of the GPUs and the plans** of a start whose host cache has `resting` pages in
    /// each store. Empty: it has none.
    ///
    /// # Errors
    /// An option with a wrong value, the planner's word, or plans that do not fit.
    pub fn sized(&self, resting: &[u64]) -> Result<(u64, PlannedDeployment), String> {
        let pages = self.pages(resting)?;
        Ok((pages, self.built(resting, pages)?))
    }

    /// **Where the plans of a start run** whose host has room for the target's whole host cache,
    /// and the plans that it asks for beside them, those that copy pages to that cache and back:
    /// none for a target without one.
    ///
    /// # Errors
    /// As [`Self::sized`].
    pub fn placed(&self) -> Result<(Placement, CopyPages), String> {
        let resting = self.places(self.own_host_cache().most)?.pages;
        let at = self.placement(self.pages(&resting)?, !resting.is_empty())?;
        Ok((at, copy_pages(&resting)))
    }
}
