//! **How many pages, recurrent states and places in host memory a start gives**, and what it says
//! of them.
use super::*;

/// The most pages of the pool on `gpus` GPUs, with `each` for each GPU, since a page's bytes are
/// split over them. `None`: the target names no number, and the start counts them. Refused: a
/// product that is too large.
pub(super) fn most_pages(each: Option<u64>, gpus: usize) -> Result<Option<u64>, String> {
    let Some(each) = each else { return Ok(None) };
    let all = u64::try_from(gpus).ok().and_then(|n| each.checked_mul(n));
    all.map(Some)
        .ok_or_else(|| format!("{each} pages a GPU on {gpus} GPUs: too many pages"))
}

/// The most pages that `--pages` may ask for if the target names no number: the kernels count pages
/// in signed 32-bit words. A start whose plans do not fit the card is refused by their bytes.
const COUNTED: u64 = i32::MAX as u64;

/// The pages of the pool: the value of `--pages` (`said`), or else `most`, what the card has room
/// for. `None`: the start is to count them. Refused: a number out of range, and any number for a
/// model that keeps no pages.
///
/// A model with a sliding-window store may be given up to twice `most`, since fewer pages there
/// ([`WINDOW_KEPT_PAGES`]) leave room for more here. A start whose plans do not fit the card is
/// refused by their bytes.
pub(super) fn pool_pages(
    model: &TokenModel,
    said: Option<&str>,
    most: Option<u64>,
) -> Result<Option<u64>, String> {
    let limit = most.map_or(COUNTED, |n| {
        if has_a_window(model) {
            n.saturating_mul(2)
        } else {
            n
        }
    });
    match said {
        None => Ok(most),
        Some(n) if !keeps_pages(model) => Err(format!("--pages {n}: the model keeps no pages")),
        Some(n) => match n.parse() {
            Ok(n) if (1..=limit).contains(&n) => Ok(Some(n)),
            _ => Err(format!("--pages {n}: 1 to {limit}")),
        },
    }
}

/// **The size of the host cache of a start**, with pages of `page_rows` positions.
/// It has three numbers:
/// - The pages of each store of pages, in the model's order: the value of [`HOST_CACHE_PAGES`]
///   (`said`), or else the target's `own`. A single number applies to every store.
/// - The recurrent states: the value of [`HOST_CACHE_STATES`] (`places`). Without it there is one
///   for each `tokens_per_state` tokens of the pages ([`WorldConfig::tokens_per_host_state`]), and
///   no fewer than the GPU has (`recurrent_states`).
/// - The pages in flight at once: the value of [`MAX_COPY_PAGES`] (`copies`), or else [`COPIES`].
///
/// Without a number of pages, or with 0, there is no host cache.
///
/// Refused:
/// - a word that is not a number, or more or fewer page numbers than there are stores
/// - pages for a model that keeps none
/// - no pages for one store beside pages for another, or fewer pages for a sliding-window store
///   than one window has, since an idle conversation needs its pages of every store
/// - a number of states without pages, for a model that keeps no state, or below `most`, the
///   requests that run at once: then not even their last states fit
pub(super) fn host_cache_places(
    model: &TokenModel,
    (said, copies, places): (Option<&str>, Option<&str>, Option<&str>),
    (own, tokens_per_state, copies_at_once): (&[u32], Option<u64>, u32),
    (recurrent_states, most): (Option<u64>, u64),
    page_rows: u64,
) -> Result<HostCacheSizesWire, String> {
    let (asked, numbers): (_, Option<Vec<u32>>) = match said {
        Some(said) => (
            format!("{HOST_CACHE_PAGES} {said}"),
            said.split(',').map(|n| n.parse().ok()).collect(),
        ),
        None => (
            format!(
                "{HOST_CACHE_PAGES} {}, the target's own number",
                listed(own)
            ),
            Some(own.to_vec()),
        ),
    };
    let none = numbers
        .as_ref()
        .is_some_and(|of| of.iter().all(|n| *n == 0));
    let recurrent_states = match (places, recurrent_states) {
        (None, has) => has.unwrap_or(0),
        (Some(n), _) if none => {
            return Err(format!(
                "{HOST_CACHE_STATES} {n}: no request is offloaded to the host cache without {HOST_CACHE_PAGES}"
            ))
        }
        (Some(n), None) => return Err(format!("{HOST_CACHE_STATES} {n}: the model keeps no recurrent state")),
        (Some(n), Some(_)) => match n.parse::<u32>() {
            Ok(n) if u64::from(n) >= most => n.into(),
            Ok(_) => {
                return Err(format!("{HOST_CACHE_STATES} {n}: {most} requests run at once, and each has a last state"))
            }
            Err(_) => return Err(format!("{HOST_CACHE_STATES} {n}: how many states, a whole number")),
        },
    };
    if said.is_none() && none {
        return Ok(HostCacheSizesWire::default());
    }
    let copies = match copies.map(|said| (said, said.parse::<u32>())) {
        None => copies_at_once.into(),
        Some((_, Ok(n))) if n > 0 => n.into(),
        Some((said, _)) => {
            return Err(format!(
                "{MAX_COPY_PAGES} {said}: how many pages, 1 or more"
            ))
        }
    };
    let numbers: Vec<u32> = numbers.ok_or_else(|| {
        format!("{asked}: how many pages, a whole number, or one for each store of pages")
    })?;
    let stores: Vec<_> = (0..)
        .zip(&model.stores)
        .filter(|(_, s)| s.cells.is_none())
        .collect();
    let pages: Vec<u64> = match numbers[..] {
        [0] => return Ok(HostCacheSizesWire::default()),
        _ if stores.is_empty() => return Err(format!("{asked}: the model keeps no pages")),
        [n] => vec![n.into(); stores.len()],
        _ => numbers.iter().copied().map(u64::from).collect(),
    };
    if pages.len() != stores.len() {
        return Err(format!(
            "{asked}: {} numbers, and the model's stores of pages are {}",
            pages.len(),
            stores.len()
        ));
    }
    if pages.iter().all(|n| *n == 0) {
        return Ok(HostCacheSizesWire::default());
    }
    for (
        n,
        (
            store,
            StoreWire {
                steps_read: back, ..
            },
        ),
    ) in pages.iter().zip(stores)
    {
        if *n == 0 {
            return Err(format!("{asked}: store {store} has no place, and a request is offloaded with its pages of every store"));
        }
        let window = back.map_or(0, |steps| steps.div_ceil(page_rows.max(1)));
        if *n < window {
            return Err(format!(
                "{asked}: {n} places for store {store}, where one request's window has {window} pages, so no request could be offloaded"
            ));
        }
    }
    // The pages of a text are useless after its last state that is still kept, so the two grow
    // together.
    let recurrent_states = if places.is_none() && recurrent_states > 0 {
        let most = pages.iter().copied().max().unwrap_or(0);
        let by_pages = tokens_per_state.and_then(|n| most.saturating_mul(page_rows).checked_div(n));
        recurrent_states.max(by_pages.unwrap_or(0))
    } else {
        recurrent_states
    };
    Ok(HostCacheSizesWire {
        pages,
        recurrent_states,
        max_copies_in_flight: copies,
    })
}

/// A target's own host cache leaves one part in this many of the free host memory, and of the GPUs'
/// memory nodes, to whatever else runs there: a start that gives no number was not asked to fill
/// the machine.
const LEFT_FREE: u64 = 8;

/// `bytes` of free memory less the part that a target's own host cache leaves.
pub(super) fn for_own_places(bytes: u64) -> u64 {
    bytes - bytes / LEFT_FREE
}

/// What a start says if its host cache is smaller than the most of the target's `own`: the pages
/// `found`, or `None` for no host cache.
pub(super) fn fewer_own_places(own: OwnHostCache, found: Option<&[u32]>) -> String {
    let (most, least) = (listed(own.most), listed(own.least));
    match found {
        Some(of) => format!(
            "the host's memory has room for {} pages of offloaded requests, and with more of it for {most}: {HOST_CACHE_PAGES} says another number",
            listed(of)
        ),
        None => format!(
            "no request is offloaded to the host cache: it has no room for {least} pages beside the load{}. A request that continues one whose pages left the GPUs is read from its beginning; {HOST_CACHE_PAGES} says another number",
            if least == most { String::new() } else { format!(", and with room there would be up to {most}") }
        ),
    }
}

/// The frame parameters of the load plan, each at the least value that the plan allows: the pages
/// of each store, the slots, and no batch index, request or pick.
pub(super) fn load_sizing(p: &PlannedDeployment) -> Result<Vec<i64>, String> {
    let load = p.deployment.plans.get(p.uses.load_plan as usize);
    load.map(least_params)
        .ok_or_else(|| "the plans have no load plan".to_string())
}

/// In how many equal steps the size of a target's own host cache goes from its least to its most.
const OWN_STEPS: u32 = 64;

/// **The largest of the target's `own` host cache sizes that `fits` accepts**, as a number for each
/// store: the most, or fewer in equal steps down to the least. `None`: not even the least fits, or
/// the target has no host cache of its own.
pub(super) fn own_places_that_fit(
    own: OwnHostCache,
    mut fits: impl FnMut(&[u32]) -> Result<bool, String>,
) -> Result<Option<Vec<u32>>, String> {
    if own.most.is_empty() {
        return Ok(None);
    }
    for step in (0..=OWN_STEPS).rev() {
        let of = |(least, most): (&u32, &u32)| {
            let more = u64::from(most - least) * u64::from(step) / u64::from(OWN_STEPS);
            least + u32::try_from(more).unwrap_or(0)
        };
        let places: Vec<u32> = own.least.iter().zip(own.most).map(of).collect();
        if fits(&places)? {
            return Ok(Some(places));
        }
    }
    Ok(None)
}

/// `host_cache_sizes` with the pages in the order of the plans' `stores`. The plans name the store
/// that the first layer reads first, which may not be the first of `model`. Refused: a store of the
/// plans that the model does not have.
pub(super) fn host_cache_sizes_by_plans(
    host_cache_sizes: &HostCacheSizesWire,
    model: &TokenModel,
    stores: &[PagedStore],
) -> Result<HostCacheSizesWire, String> {
    if host_cache_sizes.pages.is_empty() {
        return Ok(host_cache_sizes.clone());
    }
    let paged = (0..)
        .zip(&model.stores)
        .filter(|(_, s)| s.cells.is_none())
        .map(|(store, _)| store);
    let by_store: Vec<(u64, u64)> = paged.zip(host_cache_sizes.pages.iter().copied()).collect();
    let of = |s: &PagedStore| {
        let mine = by_store
            .iter()
            .find(|(store, _)| *store == s.store)
            .map(|(_, pages)| *pages);
        mine.ok_or_else(|| {
            format!(
                "{HOST_CACHE_PAGES}: the plans have a store of pages, {}, that the model has not",
                s.store
            )
        })
    };
    Ok(HostCacheSizesWire {
        pages: stores.iter().map(of).collect::<Result<_, _>>()?,
        ..host_cache_sizes.clone()
    })
}

/// **The plans that copy pages and states to host memory and back**, as a start asks the plan
/// builder for them; `pages` are its pages of each store in host memory. Without any it asks for
/// none. No plan offloads more pages at once than the smallest store has there.
pub(super) fn copy_pages(pages: &[u64]) -> CopyPages {
    pages
        .iter()
        .min()
        .map_or_else(CopyPages::default, |least| CopyPages {
            offload: OFFLOAD_PAGE_COUNTS
                .into_iter()
                .filter(|n| n <= least)
                .collect(),
            restore: RESTORE_PAGE_COUNTS.to_vec(),
        })
}

/// **How many pages the session has room for in flight, in each direction**: the number in `asked`
/// if the start gives one (`said`). Otherwise as many as the GPU has pages (`pages`), since no more
/// can come back, and the scheduler decides as it runs how many go. It does so where the copies
/// share the queue of the steps, or have one of their own beside a draft model. This is a limit,
/// and takes no memory.
pub(super) fn room_for_copies(asked: &HostCacheSizesWire, said: Option<&str>, pages: u64) -> u64 {
    if said.is_none() && !asked.pages.is_empty() {
        pages.max(asked.max_copies_in_flight)
    } else {
        asked.max_copies_in_flight
    }
}

/// The numbers `pages` as [`HOST_CACHE_PAGES`] takes them.
pub(super) fn listed<N: ToString>(pages: &[N]) -> String {
    pages.iter().map(N::to_string).collect::<Vec<_>>().join(",")
}

/// What the start says of its host cache: the pages of each of the plans' `stores`, named by the
/// store's number if there are several, and the states.
pub(super) fn host_cache_line(
    stores: &[PagedStore],
    host_cache_sizes: &HostCacheSizesWire,
) -> String {
    let each: Vec<String> = match (stores, &host_cache_sizes.pages[..]) {
        ([_], [n]) => vec![format!("{n} pages")],
        _ => stores
            .iter()
            .zip(&host_cache_sizes.pages)
            .map(|(s, n)| format!("{n} pages of store {}", s.store))
            .collect(),
    };
    format!(
        "host cache for offloaded requests: {}, {} states",
        each.join(", "),
        host_cache_sizes.recurrent_states
    )
}

/// What the start says if a store that keeps every page has fewer pages in the host cache than on a
/// GPU. This is allowed, but copies of pages that are still on the GPU can fill the host cache, and
/// then an idle conversation finds no room for its own.
pub(super) fn fewer_places_line(
    stores: &[PagedStore],
    host_cache_sizes: &HostCacheSizesWire,
) -> Option<String> {
    let fewer = |(s, n): (&PagedStore, &u64)| {
        let pages = s.units - s.reserved_pages;
        let few = s.back.is_none() && (1..pages).contains(n);
        few.then(|| format!("{n} places for the {pages} GPU pages of store {}", s.store))
    };
    let all: Vec<String> = stores
        .iter()
        .zip(&host_cache_sizes.pages)
        .filter_map(fewer)
        .collect();
    (!all.is_empty()).then(|| {
        format!(
            "host memory has fewer places than the GPU has pages: {}; copies of pages that are still on the GPU can fill it, so give {HOST_CACHE_PAGES} more if there is memory",
            all.join(", ")
        )
    })
}

/// Whether `model` keeps a store of pages.
pub(super) fn keeps_pages(model: &TokenModel) -> bool {
    model.stores.iter().any(|s| s.cells.is_none())
}

/// What the start says of the page pool.
pub(super) fn pages_line(model: &TokenModel, pages: u64, positions: u64) -> String {
    if keeps_pages(model) {
        format!("{pages} pages of {positions} rows")
    } else {
        "a model that keeps no pages".to_string()
    }
}

/// The pages of each store of pages of `model`, in its order. A store of which a step reads all
/// older steps gets `kept`, what the card has room for. A sliding-window store gets what the
/// scheduler needs to give every request slot of `load` its pages, and `load.kept` more
/// ([`Window::sized`]), with `cells` positions a page. Refused: a window that does not fit in 32
/// bits.
pub(super) fn store_pages(
    model: &TokenModel,
    kept: u64,
    cells: u32,
    load: WindowPoolSizing,
) -> Result<Vec<u64>, String> {
    let of = |(store, s): (usize, &StoreWire)| match s.steps_read {
        None => Ok(kept),
        Some(steps) => match u32::try_from(steps) {
            Ok(n) => Ok(Window::sized(n, cells, load).pages.into()),
            Err(_) => Err(format!(
                "store {store} keeps the last {steps} steps of a request: too many to count"
            )),
        },
    };
    model
        .stores
        .iter()
        .enumerate()
        .filter(|(_, s)| s.cells.is_none())
        .map(of)
        .collect()
}

impl WorldConfig {
    /// **The pages of each store of pages of `model`, in its order, as a start gives them**:
    /// `pages` for a store of which a step reads all older steps. A sliding-window store gets what
    /// `slots` request slots need for the batches of the catalog's `classes`, with `depth` of them
    /// in flight, and `kept` pages more.
    pub(super) fn pages_by_store(
        &self,
        model: &TokenModel,
        classes: &[BatchBucketWire],
        slots: u64,
        pages: u64,
        (depth, kept): (u32, Option<u32>),
    ) -> Result<Vec<u64>, String> {
        let places = model
            .max_context_tokens
            .min(pages.saturating_mul(self.page_rows));
        let load = windowed_store_load(classes, slots, places, depth, kept.unwrap_or(0));
        let cells = u32::try_from(self.page_rows)
            .map_err(|_| "the positions of a page are too many".to_string())?;
        store_pages(model, pages, cells, load)
    }

    /// **The most pages that fit into `limit` bytes of each GPU** beside all else that the plans
    /// need there. It is one number for all GPUs together, a multiple of their number.
    ///
    /// `built` gives the target's plans for a number of pages. It is called once, for the pages of
    /// the longest request, `context` steps: from there on one more page costs a GPU a page's bytes
    /// and nothing else. Nothing relies on this result: the start checks the bytes of the plans for
    /// the final number again ([`check_placement`]).
    pub(super) fn pages_that_fit(
        &self,
        context: u64,
        limit: u64,
        built: impl FnOnce(u64) -> Result<PlannedDeployment, String>,
    ) -> Result<u64, String> {
        let gpus = self.devices as u64;
        let least = context.div_ceil(self.page_rows).next_multiple_of(gpus);
        let plans = built(least)?;
        let sizing = load_sizing(&plans)?;
        // The bytes of a page in the stores that keep every step. A sliding-window store has a
        // number of its own, whatever this one is.
        let page: u64 = plans
            .uses
            .stores
            .iter()
            .filter(|s| s.back.is_none())
            .map(|s| s.unit_bytes)
            .sum();
        let mut most = u64::MAX;
        // Device 0 of the device table is the host's.
        for gpu in 1..plans.deployment.devices.len() as u64 {
            let need = check_placement(&plans.deployment, &plans.uses, &sizing, gpu, limit).map_err(|e| {
                format!("the {least} pages of the longest request do not fit, and --pages says fewer: {e}")
            })?;
            let more = (limit - need.bytes)
                .checked_div(page)
                .ok_or("the plans have no page by which to count them")?;
            most = most.min(more);
        }
        Ok(least + most / gpus * gpus)
    }
}

/// How the memory is divided among several stores of pages, one line each: `--pages` sets only the
/// pages of those that keep every step. No line if there is one store.
pub(super) fn store_lines(stores: &[PagedStore]) -> Vec<String> {
    let line = |s: &PagedStore| {
        let keeps = s
            .back
            .map_or("every step".to_string(), |n| format!("the last {n} steps"));
        let bytes = u128::from(s.units) * u128::from(s.unit_bytes);
        format!(
            "store {} keeps {keeps} of a request: {} pages of {} rows, {bytes} bytes a GPU",
            s.store, s.units, s.cells
        )
    };
    if let [_] = stores {
        return vec![];
    }
    stores.iter().map(line).collect()
}

/// How many pages one plan invocation offloads, with a plan for each number. A transfer takes the
/// largest that it can fill. The plan of 32 costs the check of the plans a quarter of a second for
/// Qwen3.6.
pub(super) const OFFLOAD_PAGE_COUNTS: [u64; 3] = [1, 8, 32];

/// How many pages one plan invocation restores. With more, the check would have to tell more places
/// in one invocation apart.
pub(super) const RESTORE_PAGE_COUNTS: [u64; 1] = [1];

/// How many recurrent states the prefix cache can keep beside `active_requests` requests: what they
/// leave of the `units` that the target gives a store. Unit 0 is never given out, and one is kept
/// free for the next request. `apart` units are set aside for the states that one batch writes
/// beside those of its requests ([`live::states_aside`]) and for a copy to host memory. A request
/// that waits for a slot may hold a unit too, so with more requests fewer states stay. A target
/// without a number has only as many units as its plans need, so none to spare.
pub(super) fn states_beside(units: Option<u64>, active_requests: u64, apart: u64) -> u64 {
    units
        .unwrap_or(0)
        .saturating_sub(2 + active_requests + apart)
}

/// Whether requests share prefixes, given `shared`, in a model that `keeps_states` and has room to
/// keep `recurrent_states` of them. Without room the answer is no: a request continues only from a
/// kept state, so it could use no page. `said`: the value of `--prefix-cache`. Refused: `on`
/// without room.
pub(super) fn beside_states(
    shared: bool,
    said: Option<&str>,
    keeps_states: bool,
    recurrent_states: u64,
) -> Result<bool, String> {
    let none = keeps_states && recurrent_states == 0;
    if none && said == Some("on") {
        return Err(
            "--prefix-cache on: no recurrent state can be kept, since no unit is to spare".into(),
        );
    }
    Ok(shared && !none)
}

/// Refused: `host_pages` in host memory for a start whose requests share no prefixes (`shared`).
/// Only what the prefix cache keeps is offloaded, so these pages would never be used.
pub(super) fn check_host_cache_usable(host_pages: &[u64], shared: bool) -> Result<(), String> {
    match !host_pages.is_empty() && !shared {
        true => Err(format!(
            "{HOST_CACHE_PAGES} {}: no conversation would be offloaded, since this start has no prefix cache: --prefix-cache off, or no recurrent state to spare",
            listed(host_pages)
        )),
        false => Ok(()),
    }
}

/// What a start says of the states that the prefix cache can keep. `copies`: one more unit is set
/// apart for copies to host memory.
pub(super) fn states_line(recurrent_states: u64, active_requests: u64, copies: bool) -> String {
    match recurrent_states {
        0 => format!(
            "no prefix cache: no recurrent state can be kept beside {active_requests} requests, since no unit is to spare"
        ),
        n => {
            let apart = if copies { "; one more is set apart for offload to the host cache" } else { "" };
            format!(
                "the prefix cache can keep {n} recurrent states beside {active_requests} requests, and fewer if others wait{apart}"
            )
        }
    }
}

/// What the server runs over the sliding-window stores: the most requests and steps of a batch in
/// the catalog's `classes`, on `slots` lists of a block table, for requests of at most `places`
/// steps, with `depth` batches in flight.
///
/// A batch adds to a decoding request the step of its token and of the draft tokens after it. The
/// class with the fewest steps for each of its requests says how many. It is one if no draft tokens
/// are proposed, since some class then has one step for each request.
pub(super) fn windowed_store_load(
    classes: &[BatchBucketWire],
    slots: u64,
    places: u64,
    depth: u32,
    kept: u32,
) -> WindowPoolSizing {
    let most = |of: fn(&BatchBucketWire) -> u64| classes.iter().map(of).max().unwrap_or(0);
    let word = |n: u64| u32::try_from(n).unwrap_or(u32::MAX);
    let request_slots = word(most(|c| c.requests).min(slots));
    let each = classes
        .iter()
        .map(|c| c.tokens / c.requests.max(1))
        .min()
        .unwrap_or(1)
        .max(1);
    WindowPoolSizing {
        request_slots,
        places: word(places),
        ahead: depth.saturating_mul(word(each)),
        batches: depth,
        steps: word(most(|c| c.tokens)),
        kept,
    }
}
