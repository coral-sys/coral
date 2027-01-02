//! The running session behind HTTP: what the session and the scheduler are told of the plans, the
//! loop, and the frontend of the pinned checkpoint. Every number here is a proposal: a wrong one
//! costs a refusal at the start or some time, never a wrong token.
use crate::drafts::Drafting;
use crate::PolicyOf;
use coral_server_scheduling_policy::{CopyPacing, Knobs, Window};
use crate::uses::table_writers;
use coral_plan_schema::open::{HostCacheSizesWire, SessionConfig, StoreConfigWire, TableConfigWire};
use coral_plan_schema::data::DeploymentWire;
use coral_plan_schema::planned::{PagedStore, PlanUses};
use coral_plan_schema::token_step::{PromptForm, TokenModel};
use coral_server_worker::{
    live_for, standard_engine, RequestQueue, CachedPromptTokens, Executor, Listen, NoLoop,
    OwnTextOnly, RequestReports, Scheduler, RecordLog, BatchExecutor, BatchScheduler, ServedEngine,
    StopReason, Stopped, TextDraftsPerStep, AuxInputPlans,
};
use crate::web::{openai_frontend, DecodeRule, HttpFrontend, PicturesOf, ReadFile, MOST_REQUESTS};
use coral_server_worker::wire::{ModelInfo, PlanLimits, StatesKept, StepSchemaWire};
use coral_server_command::{HashOf, NotServed, OpenedServer, PluginKind, Say};
use std::ffi::OsString;
use std::time::Instant;

/// The pages that a request takes at once when it needs more.
const PAGES_AT_ONCE: u32 = 8;
/// The requests that may be in the server, those that wait for a request slot among them: as many
/// as may have a connection. How many of these there are is bounded by their memory too
/// ([`Batching::max_held`]).
pub(crate) const REQUESTS: usize = MOST_REQUESTS;
/// The most outputs that a client may leave unread.
const UNREAD: u64 = 64;
/// Who `GET /v1/models` says owns the model.
const OWNER: &str = "coral";
/// The bytes of one entry of the block table.
const ENTRY: u64 = 4;
/// With this set to 1 in the environment, in any build, each request and each batch is a line on
/// standard error ([`RecordLog`]): for test runs that are compared with one another. It changes no
/// batch, and the server's banner names it.
const RECORD_LOG: &str = "CORAL_RECORD_LOG";

/// Whether this process writes a record log ([`RECORD_LOG`]). Asked before the session opens, and
/// kept in [`Batching::record_log`]: an opening may take the environment's variables away.
pub(crate) fn record_log() -> bool {
    std::env::var(RECORD_LOG).as_deref() == Ok("1")
}

/// What the environment switched on, for the banner.
pub(crate) fn switches() -> Vec<String> {
    let log = || format!("{RECORD_LOG}=1: each request and each batch is a line on standard error");
    record_log().then(log).into_iter().collect()
}

/// The steps that a batch may add to a request behind its input: the token that it was given last
/// and the most draft tokens that a plan of `sizes` takes for one request.
pub fn width(sizes: &[Option<PlanLimits>]) -> u64 {
    sizes
        .iter()
        .flatten()
        .map(|s| s.max_proposed_tokens)
        .max()
        .unwrap_or(0)
        .saturating_add(1)
}

/// **The most tokens of one request, its prompt and its answer**, where a request may have `places`
/// steps and `width` of them are checked at once. The session keeps a place for every step and for
/// each draft token that is checked beside the last one, and refuses a request that may need more.
/// An answer's last token takes no step. So up to one draft token costs no token of the answer, and
/// three cost two.
pub fn longest_request(places: u64, width: u64) -> u64 {
    places.min(places.saturating_add(2).saturating_sub(width))
}

/// **The most tokens of one request, its prompt and its answer**, for the session that says `info`
/// (`longest_request`). The width is that of the rule which the session opened with, and not of the
/// plans: the session counts it for every request, also where no plan has a step with draft tokens.
pub fn longest_told(info: &ModelInfo) -> u64 {
    longest_request(info.max_request_tokens, info.width.into())
}

/// The request slots that the scheduler gives: the most requests that some plan of `sizes` holds,
/// and no more than the `slots` lists of the block table. A list with small classes alone gives
/// slots to few, and the other requests wait: a prompt has to go in beside every running request.
pub fn request_slots(sizes: &[Option<PlanLimits>], slots: u64) -> u64 {
    sizes
        .iter()
        .flatten()
        .map(|s| s.max_requests)
        .max()
        .unwrap_or(0)
        .min(slots)
}

/// The states that the session's store sets aside for the steps of the next record that may not
/// count, by the plans' `sizes` (`spare_units` of coral-runtime-table-checks): where a request may
/// have draft tokens, one for each request of the largest plan, so a step without draft tokens
/// always goes. For draft tokens the scheduler asks for more, and states that chats left give their
/// places. 0: each step writes over its request's state.
pub fn states_aside(sizes: &[Option<PlanLimits>]) -> u64 {
    sizes
        .iter()
        .flatten()
        .filter(|s| s.max_proposed_tokens > 0)
        .map(|s| s.max_requests.min(s.max_steps))
        .max()
        .unwrap_or(0)
}

/// The most tokens of a prompt in one batch, and the number of tokens of which a piece that does
/// not end the prompt is a multiple: one request's prompt may fill the largest batch of `sizes`
/// that takes prompts, and its pieces end where a page of `page_rows` does, unless the model takes
/// a prompt token by token.
pub fn piece(prompt: PromptForm, sizes: &[Option<PlanLimits>], page_rows: u64) -> (u64, u64) {
    match prompt {
        PromptForm::Pieces => (
            sizes
                .iter()
                .flatten()
                .filter(|s| s.takes_prompts)
                .map(|s| s.max_steps)
                .max()
                .unwrap_or(0),
            page_rows,
        ),
        PromptForm::OneToken => (1, 1),
    }
}

/// What the plans were built for, what the host has, and how far ahead the target runs.
pub(crate) struct Room {
    /// The lists of the block table, one a request slot.
    pub slots: u64,
    /// The bytes of host memory that are left beside the checkpoint's files and the scales made
    /// from them: the most that may be pinned.
    pub host: u64,
    /// The most batches on their way at once.
    pub depth: u32,
    /// The most batch tokens of a step whose launches may run at one time
    /// (`Measured::side_by_side_tokens`).
    pub side_by_side_tokens: u64,
}

/// Store `s` with its block table, whose lists are `slots`, and the plans `updates` that write it,
/// by their places. Refused: no plan writes the table, or it has no whole lists.
pub(crate) fn store_config(
    updates: Vec<u64>,
    s: &PagedStore,
    slots: u64,
) -> Result<StoreConfigWire, String> {
    if updates.is_empty() {
        return Err(format!(
            "the builder made no plan that writes the block table \"{}\"",
            s.table
        ));
    }
    let entries = slots * ENTRY;
    if s.table_bytes == 0 || !s.table_bytes.is_multiple_of(entries) {
        return Err(format!(
            "the block table \"{}\" has {} bytes, not a whole list for each of {slots} requests",
            s.table, s.table_bytes
        ));
    }
    let table = Some(TableConfigWire {
        requests: slots,
        max_units_per_request: s.table_bytes / entries,
        update_plans: updates,
    });
    Ok(StoreConfigWire {
        units: s.units,
        reserved_pages: s.reserved_pages,
        cells_per_unit: s.cells,
        table,
        steps_read: s.back,
        pass_rows: s.pass_rows,
    })
}

/// How many pages of store `s` requests can have: all but those that it sets aside. The verified
/// start counts them for itself (`given`, `coral-runtime-session-tables`), which this crate may not
/// call, and refuses a session whose longest request needs more.
fn given(s: &StoreConfigWire) -> u64 {
    s.units.saturating_sub(s.reserved_pages)
}

/// The most positions of one request: the model's context, or what the smallest of the `stores`
/// that keep all of its pages has room for where that is less. A store may have room for more than
/// the context: its block table is as wide as the kernels say. But the model's tables of angles
/// have a line for each place of the context, and a step behind them would get a line of zeros and
/// no refusal. Refused: the model keeps a store of pages in which no block table finds a request's,
/// whether it is missing among `stores` or stands there without a table: nothing would hold a
/// request's length to its room.
pub fn longest(model: &TokenModel, stores: &[StoreConfigWire]) -> Result<u64, String> {
    let paged = model.stores.iter().filter(|s| s.cells.is_none()).count();
    if paged != stores.len() {
        return Err(format!(
            "no plan finds a request's pages by a block table in each of the model's stores of pages: they are {paged}, and the plans find {}",
            stores.len()
        ));
    }
    let room = |s: &StoreConfigWire| {
        let table = s.table.as_ref().ok_or(
            "a store of pages has no block table, so nothing says how long a request may be",
        )?;
        Ok(table
            .max_units_per_request
            .min(given(s))
            .saturating_mul(s.cells_per_unit))
    };
    // Of every store, also of one whose old pages leave, which bounds no length.
    let rooms: Vec<u64> = stores.iter().map(room).collect::<Result<_, String>>()?;
    let whole = stores
        .iter()
        .zip(rooms)
        .filter(|(s, _)| s.steps_read.is_none())
        .map(|(_, room)| room);
    Ok(whole.fold(model.max_context_tokens, u64::min))
}

/// What the session is started with: every store of pages that the builder names, with its block
/// table ([`store_config`]), and the longest request ([`longest`]). `name` is the model's, for
/// clients; `digest` names the checkpoint; `host_cache_sizes`: the places in the host's memory,
/// those for pages in the order of the plans' stores.
pub(crate) fn session_config(
    d: &DeploymentWire,
    uses: &PlanUses,
    model: &TokenModel,
    room: &Room,
    name: &str,
    digest: &[u8; 32],
    host_cache_sizes: HostCacheSizesWire,
) -> Result<SessionConfig, String> {
    let stores: Vec<_> = uses
        .stores
        .iter()
        .map(|s| store_config(table_writers(d, uses, s), s, room.slots))
        .collect::<Result<_, _>>()?;
    let [a, b, c, d, e, f, g, h, ..] = *digest;
    Ok(SessionConfig {
        name: name.as_bytes().to_vec(),
        max_request_tokens: longest(model, &stores)?,
        stores,
        store_by_cache: uses.store_of.clone(),
        max_live_requests: live_for(REQUESTS) as u64,
        max_unread_outputs: UNREAD,
        max_submissions_in_flight: room.depth.into(),
        side_by_side_tokens: room.side_by_side_tokens,
        max_pinned_host_bytes: room.host,
        max_remembered_aux_inputs: coral_plan_schema::open::KEPT_VALUES,
        salt: u64::from_le_bytes([a, b, c, d, e, f, g, h]),
        request_slots: 0,
        host_cache_sizes,
    })
}

/// The pages that the scheduler counts requests in: those that requests can have ([`given`]) in the
/// smallest of the stores that keep all of a request's pages, or `pages` where each store has a
/// window. Without a store of pages it takes none from the session, and this count must keep nobody
/// out: each of the `active_requests` requests has those of the longest one, of `page_rows`
/// positions. The scheduler counts 2^32 - 1 at the most; where the requests together may be longer
/// than that, one may wait for a request slot that is free, and none is refused for it.
pub(crate) fn pages_for_scheduler(
    session: &SessionConfig,
    pages: u64,
    active_requests: u64,
    page_rows: u64,
) -> u64 {
    if session.stores.is_empty() {
        return active_requests
            .saturating_mul(session.max_request_tokens.div_ceil(page_rows.max(1)))
            .min(u32::MAX.into());
    }
    // Store by store: the page that one sets aside says nothing of the room in another.
    session
        .stores
        .iter()
        .filter(|s| s.steps_read.is_none())
        .map(given)
        .min()
        .unwrap_or(pages)
}

/// A session that runs, with the frontend it is served through.
struct Live<Q: RequestQueue> {
    engine: ServedEngine<Q>,
    web: HttpFrontend,
    /// The most tokens of one request.
    longest: u64,
    /// The bytes of the host's memory that conversations rest in: they go back at the end.
    host_cache_bytes: u64,
}

impl<Q: RequestQueue> OpenedServer for Live<Q> {
    fn rules(&self) -> Vec<&str> {
        self.engine.rules()
    }
    fn outside_plugins(&self) -> Vec<(PluginKind, &str)> {
        // Holding wraps Live and supplies the plan's outside plugins.
        vec![]
    }
    fn refuse(self: Box<Self>, why: String) -> NotServed {
        refused(self.engine, why)
    }
    fn serve(self: Box<Self>, at: Listen, say: &mut Say<'_>) -> Result<Stopped, NotServed> {
        self.serve_telling(at, say, &mut |_, _| {})
    }
    fn serve_telling(
        self: Box<Self>,
        at: Listen,
        say: &mut Say<'_>,
        stopped: &mut dyn FnMut(&Stopped, &mut Say<'_>),
    ) -> Result<Stopped, NotServed> {
        let Live {
            engine,
            web,
            longest,
            host_cache_bytes,
        } = *self;
        let reason = engine.stop_reason();
        let web = match web.listen(at) {
            Ok(web) => web,
            Err(why) => return Err(refused(engine, why)),
        };
        say(&format!("coral-server: {}", web.room()));
        say(&format!("coral-server: a request takes up to {longest} tokens, its prompt and its answer together; a longer one is refused"));
        say(&format!(
            "coral-server: ready, listening on {}",
            web.address()
        ));
        let tally = engine.tally();
        let mut told = false;
        let ended = engine
            .serve_telling(web, at, |why| {
                goes_back(host_cache_bytes)
                    .iter()
                    .for_each(|line| say(line));
                say(&tally.line(&match why {
                    Stopped::Signal(signal) => format!("{signal:?}"),
                    Stopped::Finished => "Finished".to_string(),
                }));
                stopped(why, say);
                told = true;
            })
            .map_err(|why| ended(why, &reason, NotServed::Stopped));
        // A session that stopped by itself says why in its counts, once it is closed.
        if let (
            false,
            Err(NotServed::Refused(why) | NotServed::Stopped(why) | NotServed::NotAtRest(why)),
        ) = (told, &ended)
        {
            say(&tally.line(why));
        }
        ended
    }
}

/// What a server says as it stops that gives back so many bytes of the host's memory. `None`: less
/// than a GB, which is over at once.
fn goes_back(bytes: u64) -> Option<String> {
    let gb = bytes / 1_000_000_000;
    (gb > 0).then(|| {
        format!("coral-server: nothing is served any more; {gb} GB of the host's memory go back before the process ends, which can take a minute or two")
    })
}

#[test]
fn a_server_says_how_much_memory_goes_back() {
    let says = |bytes| goes_back(bytes).unwrap_or_default();
    assert!(says(161_400_000_000).contains("; 161 GB of the host's memory go back"));
    assert_eq!([says(0), says(999_999_999)], ["", ""]);
}

/// Closes `engine` unserved, for `why`.
fn refused<Q: RequestQueue>(engine: ServedEngine<Q>, why: String) -> NotServed {
    let reason = engine.stop_reason();
    ended(engine.refuse(why), &reason, NotServed::Refused)
}

/// Why no loop serves a session.
fn no_loop(not: NoLoop) -> NotServed {
    if not.not_at_rest {
        NotServed::NotAtRest(not.why)
    } else {
        NotServed::Refused(not.why)
    }
}

/// How a closed session ended, for `why`: as `how` says, unless its devices did not come to rest.
fn ended(why: String, reason: &StopReason, how: fn(String) -> NotServed) -> NotServed {
    if reason.not_at_rest() {
        NotServed::NotAtRest(why)
    } else {
        how(why)
    }
}

/// What the scheduler is told of the plans, and how it shall work.
#[derive(Clone, Debug)]
pub struct Batching {
    /// The batches that each plan takes; `None` for a plan that runs no step of a request.
    pub sizes: Vec<Option<PlanLimits>>,
    /// The most steps that a batch adds to a request: `width` of the plans, or 1 where nobody tries
    /// a draft token, whatever the plans have room for.
    pub width: u64,
    /// The pages of the pool. For a model that keeps no pages, as many as the request slots ask
    /// for.
    pub pages: u64,
    /// Requests share the pages of equal prefixes.
    pub prefix_cache: bool,
    /// They do so also behind an attention window, where the session has a store with one.
    pub shares_windowed_prefixes: bool,
    /// The model keeps a state of each request beside its pages, so of an equal prefix a request
    /// needs both: the prefix cache asks for a state to stay where its pages end.
    pub keeps_states: bool,
    /// So many states the session can keep while nobody has a request slot, as the start says; it
    /// is asked for as many before the first request. 0: nobody counted.
    pub places: u64,
    /// How the texts of such a model keep their states: one on the way in each stretch of so many
    /// tokens, and how far a later one is looked for.
    pub states_kept: StatesKept,
    /// No text is copied to the host's memory while one part in so many of the pages is free or
    /// lies there too. 0: each text goes as it rests.
    pub offload_free_divisor: u32,
    /// The copies to the host's memory and back have a queue of their own on the GPU. Known once
    /// the session is open.
    pub copies_have_own_queue: bool,
    /// The most pages on their way at once each way in a server that does not count them, as the
    /// start says or without a word of it ([`BatchScheduler::uncounted_copies`]). 0: what the
    /// session has room for.
    pub uncounted_copies: u32,
    /// A request gets a slot beside others only while all of them hold, with some to spare for
    /// each, no more than so many tokens. `None`: as many as the pages hold.
    pub active_request_token_budget: Option<u64>,
    /// What the target decides of each step.
    pub policy: PolicyOf,
    /// How many pages go to the host's memory or come back at once, and what one is taken to cost,
    /// until the server has timed a step and a page.
    pub initial_copy_pacing: CopyPacing,
    /// The requests that may be in the server, those that wait among them. The session has to take
    /// [`live_for`] them in.
    pub requests: usize,
    /// The most bytes of the host's memory that their bodies, prompts and pictures take together.
    pub max_held: usize,
    /// A reply's usage says how many of the prompt's tokens the prefix cache had.
    pub prompt_tokens_details: bool,
    /// The positions of a page.
    pub page_rows: u64,
    /// The request slots: the most requests a step holds.
    pub slots: u64,
    /// The most batches on their way at once: the depth that the session is started with.
    pub depth: u32,
    /// The decode rules that the target serves. The session's deployment has to hold exactly one of
    /// them.
    pub rules: &'static [DecodeRule],
    /// How the model takes a chat's pictures; `None`: it takes none.
    pub pictures: Option<PicturesOf>,
    /// How a prompt goes in.
    pub prompt: PromptForm,
    /// Each request and each batch is a line on standard error.
    pub record_log: bool,
    /// What the environment says of the threads that serve the connections, as it stood before the
    /// session opened: an opening may take its variables away.
    pub http_threads: Option<OsString>,
    /// The SHA-256 of the root, for the record log.
    pub sha256: HashOf,
    /// The drafter that proposes tokens behind each batch; `None`: no speculative decoding.
    pub drafter: Option<Drafting>,
    /// How many draft tokens a request gets from its own text; with a drafter, behind the
    /// drafter's. `None`: none.
    pub text_drafts: Option<TextDraftsPerStep>,
    /// The draft tokens from the text may come from the answers of all requests too.
    pub drafts_from_all_answers: bool,
    /// The plans for the auxiliary inputs of requests ([`crate::value_plans`]); `None`: they have
    /// none.
    pub values: Option<AuxInputPlans>,
    /// The version of the devices' driver, if the server was not tested on it: said in the record
    /// log and in `GET /health`.
    pub untested_driver: Option<String>,
}

/// **Starts the loop over `session`**, and loads the checkpoint's text files, which `read` gives by
/// name. Refused: settings under which some prompt could never go in, a deployment that does not
/// hold exactly one of the target's rules, or text files that are not of the served model. The
/// session is closed then, and a fault of that close is said too. `late` says whether a step of the
/// session's devices is past its limit now. (`pub` for the test server on the fake GPU, whose
/// session is of another type.)
pub fn serve_requests<S>(
    session: S,
    how: Batching,
    late: fn() -> bool,
    read: &mut ReadFile<'_>,
) -> Result<Box<dyn OpenedServer>, NotServed>
where
    S: BatchExecutor + Send + 'static,
{
    serve_keeping(session, how, 0, late, read)
}

/// [`serve_requests`], where conversations rest in `kept` bytes of the host's memory.
pub(crate) fn serve_keeping<S>(
    session: S,
    how: Batching,
    kept: u64,
    late: fn() -> bool,
    read: &mut ReadFile<'_>,
) -> Result<Box<dyn OpenedServer>, NotServed>
where
    S: BatchExecutor + Send + 'static,
{
    serve_with(session, how, kept, late, read, |session, how, reports| {
        let RequestReports {
            log,
            cached,
            own_text,
        } = reports;
        let knobs = knobs(session, &how)?;
        let scheduler = BatchScheduler::new(
            how.sizes,
            knobs,
            u16::try_from(how.slots).map_err(|_| "too many request slots")?,
        )?;
        let scheduler = if how.prefix_cache {
            scheduler
                .with_prefix_cache(how.keeps_states, how.states_kept)
                .with_places(how.places)
                .offload_free_divisor(how.offload_free_divisor)
                .copies_have_own_queue(how.copies_have_own_queue)
                .uncounted_copies(how.uncounted_copies)
        } else {
            scheduler
        };
        let scheduler = match how.values {
            // The drafter's pass goes by a plan that is told of no unit. Draft tokens from the text
            // have no pass, and a batch that reads a value has none of them.
            Some(_) if how.drafter.is_some() => {
                return Err("auxiliary input of requests does not go with a drafter".into())
            }
            Some(values) => scheduler.with_values(values)?,
            None => scheduler,
        };
        let scheduler = match how.active_request_token_budget {
            Some(tokens) => scheduler.active_request_token_budget(tokens),
            None => scheduler,
        };
        let scheduler = match how.drafter {
            Some(Drafting(drafter)) => {
                let scheduler = scheduler.drafting(drafter, how.keeps_states)?;
                match how.text_drafts {
                    Some(TextDraftsPerStep::ByWorth(most, prior)) => {
                        let start = Instant::now();
                        scheduler.with_text_behind_drafter(most, prior, move || start.elapsed())
                    }
                    _ => scheduler,
                }
            }
            None => match how.text_drafts {
                Some(drafts) => {
                    let start = Instant::now();
                    let scheduler =
                        scheduler.drafting_from_text(drafts, how.keeps_states, move || {
                            start.elapsed()
                        })?;
                    match own_text {
                        Some(own_text) => scheduler
                            .drafting_from_all_answers()
                            .own_text_only(own_text),
                        None => scheduler,
                    }
                }
                None => scheduler,
            },
        };
        let start = Instant::now();
        let scheduler = scheduler.paced_by(move || start.elapsed(), how.initial_copy_pacing);
        let scheduler = scheduler
            .timing(move || start.elapsed())
            .with_policy((how.policy)());
        let scheduler = match log {
            Some(log) => scheduler.with_record_log(log),
            None => scheduler,
        };
        // It is as it serves: what it asks of the session's request slots is asked here.
        let scheduler = scheduler.opened(session)?;
        Ok(Box::new(match cached {
            Some(cached) => scheduler.with_cached_prompt_tokens(cached),
            None => scheduler,
        }))
    })
}

/// Who decides what runs next in `S`.
type Decides<S> = Box<dyn Scheduler<S> + Send>;

fn serve_with<S>(
    mut session: S,
    how: Batching,
    kept: u64,
    late: fn() -> bool,
    read: &mut ReadFile<'_>,
    decides: impl FnOnce(&mut S, Batching, RequestReports) -> Result<Decides<S>, String>,
) -> Result<Box<dyn OpenedServer>, NotServed>
where
    S: Executor + Send + 'static,
{
    // What the frontend gives a request that names no length, and what it refuses more than: a
    // request that the session takes.
    let longest = session.model_info().map_or(0, |i| longest_told(&i));
    let (requests, max_held, sha256) = (how.requests, how.max_held, how.sha256);
    let (rules, pictures) = (how.rules, how.pictures);
    let untested_driver = how.untested_driver.clone();
    let http_threads = how.http_threads.clone();
    let reports = RequestReports {
        log: how
            .record_log
            .then(|| RecordLog::to(sha256, std::io::stderr())),
        cached: how.prompt_tokens_details.then(CachedPromptTokens::default),
        own_text: how.drafts_from_all_answers.then(OwnTextOnly::default),
    };
    if let (Some(log), Some(version)) = (&reports.log, &untested_driver) {
        log.untested_driver(version);
    }
    let scheduler = match decides(&mut session, how, reports.clone()) {
        Ok(b) => b,
        Err(why) => {
            return Err(match session.close() {
                Ok(_at_rest) => NotServed::Refused(why),
                Err(fault) => NotServed::NotAtRest(format!(
                    "{why}; then the session did not close: {fault:?}"
                )),
            })
        }
    };
    let engine = ServedEngine::start_reporting(requests, reports, |handle| {
        standard_engine(session, scheduler, handle)
    })
    .map_err(no_loop)?
    .with_late_step(late)
    .with_untested_driver(untested_driver)
    .with_longest(longest);
    let reason = engine.stop_reason();
    match openai_frontend(&engine, rules, pictures, OWNER, read) {
        Ok(web) => Ok(Box::new(Live {
            engine,
            web: web.holding(max_held).with_threads(http_threads),
            longest,
            host_cache_bytes: kept,
        })),
        Err(why) => Err(ended(engine.refuse(why), &reason, NotServed::Refused)),
    }
}

/// How large batches and requests are, for whoever decides.
fn knobs<S: Executor>(session: &S, how: &Batching) -> Result<Knobs, String> {
    let (chunk, grain) = piece(how.prompt, &how.sizes, how.page_rows);
    let StepSchemaWire { stores, feed, .. } = session.shape().ok_or("the session is gone")?;
    let page = number("positions of a page", how.page_rows)?;
    Ok(Knobs {
        chunk: number("steps of a batch", chunk)?,
        page,
        // Where a piece of a prompt may end: at a page's end, or after any token.
        grain: number("tokens between the places where a prompt may be cut", grain)?,
        steps_per_batch: number("steps of a request in a batch", how.width)?,
        pages_at_once: PAGES_AT_ONCE,
        // The host feeds each continuing step, but that behind a batch in flight: there the GPU has
        // the token.
        token_from_host: true,
        token_from_gpu: feed.is_some() && how.depth > 1,
        depth: how.depth as usize,
        places: number(
            "positions of a request",
            session
                .model_info()
                .ok_or("the session is gone")?
                .max_request_tokens,
        )?,
        pages: number("pages", how.pages)?,
        window: Window::of(&stores, page)?,
    })
}

fn number(what: &str, n: u64) -> Result<u32, String> {
    u32::try_from(n).map_err(|_| format!("{what}: {n} is too many"))
}
