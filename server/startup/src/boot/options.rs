//! **The options of a start**, their defaults, and how each is read. A value that is not valid is
//! refused by the option's name.
use super::*;
use coral_server_scheduling_policy::AcceptancePrior;

/// The GPUs that are opened when none is named.
pub(super) const GPUS: &str = "0";

/// The GPUs that `list` names, as ordinals with commas between: rank `i` runs on the `i`-th.
/// Refused: a word that is not an ordinal, and a GPU that is there twice.
pub(super) fn ordinals(list: &str) -> Result<Vec<u32>, String> {
    let gpus: Result<Vec<u32>, _> = list.split(',').map(str::parse).collect();
    let gpus =
        gpus.map_err(|_| format!("--gpus {list}: ordinals with commas between, such as 0,1"))?;
    match gpus.iter().enumerate().any(|(i, g)| gpus[..i].contains(g)) {
        true => Err(format!("--gpus {list}: a GPU is there twice")),
        false => Ok(gpus),
    }
}

/// What an option takes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Takes {
    /// The path of a file or a directory.
    Path,
    /// A word. The one given here is valid. For most options it is not the default.
    Word(&'static str),
}

/// The options before those of a target's groups, and what each takes.
pub(super) const FIRST: [(&str, Takes); 2] =
    [("--kernels", Takes::Path), ("--objects", Takes::Path)];

/// The options after them.
pub(super) const NEXT: [(&str, Takes); 2] = [
    ("--pages", Takes::Word("1025")),
    ("--gpus", Takes::Word("0,1")),
];

/// The options after those of [`Card::several`].
pub(super) const LAST: [(&str, Takes); 15] = [
    ("--name", Takes::Word("a-model")),
    ("--prefix-cache", Takes::Word("off")),
    ("--max-waiting", Takes::Word("1000")),
    (STATES_EACH, Takes::Word("0")),
    (WINDOW_KEPT_PAGES, Takes::Word("0")),
    (PROMPT_ENDS, Takes::Word("gpu")),
    (TEXT_DRAFTS, Takes::Word("0,1")),
    (DRAFTS_FROM, Takes::Word("own")),
    (DETAILS, Takes::Word("on")),
    // The default, since more needs plans that take a token on the GPU.
    (IN_FLIGHT, Takes::Word("1")),
    (HOST_CACHE_PAGES, Takes::Word("0")),
    (MAX_COPY_PAGES, Takes::Word("64")),
    (HOST_CACHE_STATES, Takes::Word("160")),
    (OFFLOAD_FREE_DIVISOR, Takes::Word(ROOM)),
    (ACTIVE_TOKEN_BUDGET_OPTION, Takes::Word("1750000")),
];

/// How many tokens a stretch has: a token sequence keeps one recurrent state in each stretch,
/// beside its last one. The default is [`EACH`].
pub(super) const STATES_EACH: &str = "--state-every-tokens";

/// The default for [`STATES_EACH`]. An agent cuts or rewrites what it said in some 3 of 100 rounds,
/// and then continues from the last state before the cut.
pub(super) const EACH: u32 = 32_768;

/// Without stretches, a sequence's state is dropped for a later one that is at most this many pages
/// after it. Counted in pages, as [`LOOK`] is, since the cost of a search goes by the page.
pub(super) const BACK: u32 = 256;

/// The most pages that one call searches for a later state. The call may run before a launch, so it
/// must be short: this many take some 18 us. With stretches of 512 pages, and prompts that take in
/// up to 256 pages a batch, the states of a prompt are no farther apart than this.
pub(super) const LOOK: u32 = 768;

/// How many pages the sliding-window store has beside those of the request slots, for requests that
/// share a prefix. It overrides the target's own number.
pub(super) const WINDOW_KEPT_PAGES: &str = "--window-kept-pages";

/// Where the pages of the sliding-window store before a prompt's end are kept. `gpu`: on the GPU
/// alone. `host`: those before the end of a conversation's last prompt are also offloaded with the
/// conversation. A client that changes an answer before it sends it back continues from there.
pub(super) const PROMPT_ENDS: &str = "--keep-prompt-ends";

/// How many draft tokens a request may have in a step.
/// - One number, for every server that tries some. With a drafter it is the drafter's own number
///   and no other. From a request's own text up to this many are tried, as many as are worth the
///   longer step.
/// - Two numbers, for a server without a drafter: always the first number from each request's own
///   text, behind a match of at least the second number of tokens. This is for tests of speed.
/// - `0,1`: none, which every server takes. The rule then opens with one step a batch.
///
/// Without the option the target decides ([`text_drafts`]).
pub(super) const TEXT_DRAFTS: &str = "--draft-tokens";

/// Which texts are searched for draft tokens, where as many are tried as are worth it. `own`: each
/// request's own prompt and answer, so that no request's time tells of another's answer. `server`:
/// the answers of all requests too, which is what a target does without the option if its policy
/// says so ([`crate::policy::SchedulingPolicy::searches_all_answers`]). vLLM searches all of them.
pub(super) const DRAFTS_FROM: &str = "--draft-tokens-from";

/// vLLM's name for the same switch. There too it is off unless it is given.
pub(super) const DETAILS: &str = "--enable-prompt-tokens-details";

/// How many batches may be in flight at once.
pub(super) const IN_FLIGHT: &str = "--max-in-flight";

/// The pages of the host cache: one number for every store of pages, or one for each with commas
/// between, in the model's order, by which the start numbers the stores. 0: no host cache, and
/// nothing is pinned for it. Without the option the target's own number is used
/// ([`WorldConfig::host_cache_pages`]), if it has one.
pub(super) const HOST_CACHE_PAGES: &str = "--host-cache-pages";

/// The recurrent states of the host cache, beside [`HOST_CACHE_PAGES`]. Without the option there
/// are as many as on the GPU, or more if the target ties them to the pages
/// ([`WorldConfig::tokens_per_host_state`]). More of them also keep the states in the middle of a
/// sequence, one in each stretch ([`STATES_EACH`]), for a client that cuts what it said.
pub(super) const HOST_CACHE_STATES: &str = "--host-cache-states";

/// The most pages in flight to host memory, and as many back. More bring a conversation back sooner
/// and give more tokens a second, but running requests wait longer behind the copies. The option is
/// not needed if the copies share the queue of the steps and no draft model runs, or if they have
/// their own queue beside one: there the scheduler decides how many go. Elsewhere, without the
/// option, as many go in each direction as the target allows before the server has timed a page
/// ([`Measured::initial_copy_pacing`]).
pub(super) const MAX_COPY_PAGES: &str = "--max-copy-pages";

/// No conversation is offloaded while one part in this many of the GPU's pages is free or already
/// has a copy in host memory: conversations that fit on the GPU pay for no copy. 0: each is
/// offloaded as soon as it is idle.
pub(super) const OFFLOAD_FREE_DIVISOR: &str = "--offload-free-divisor";

/// The default for [`OFFLOAD_FREE_DIVISOR`]: a quarter of the pages.
pub(super) const ROOM: &str = "4";

/// A request gets a slot beside others only while all of them together, with some to spare for
/// each, hold no more than this many tokens. The pages above that are left to the prefix cache.
/// Without the option they may hold as many as the pages do.
pub(super) const ACTIVE_TOKEN_BUDGET_OPTION: &str = "--running-tokens";

/// Whether requests share the pages of equal prefixes: yes, unless `--prefix-cache` says `off`.
pub(super) fn prefix_cache(options: &Options<'_>) -> Result<bool, String> {
    match options.get("--prefix-cache") {
        None | Some("on") => Ok(true),
        Some("off") => Ok(false),
        Some(other) => Err(format!("--prefix-cache {other}: on or off")),
    }
}

/// Whether requests share prefixes, given `shared` and whether the model keeps pages (`paged`).
/// Without pages the answer is no: the cache finds an equal prefix by its pages, also where a
/// request continues from a recurrent state. `said`: the value of `--prefix-cache`. Refused: `on`
/// without pages.
pub(super) fn over_pages(shared: bool, said: Option<&str>, paged: bool) -> Result<bool, String> {
    if !paged && said == Some("on") {
        return Err(
            "--prefix-cache on: the model keeps no pages, by which an equal beginning is found"
                .into(),
        );
    }
    Ok(shared && paged)
}

/// Whether the usage of a reply says how many prompt tokens came from the prefix cache and, with
/// speculative decoding, how many draft tokens were accepted and how many were not: the value of
/// `--enable-prompt-tokens-details`, off by default.
pub(super) fn prompt_tokens_details(said: Option<&str>) -> Result<bool, String> {
    match said {
        Some("on") => Ok(true),
        None | Some("off") => Ok(false),
        Some(other) => Err(format!("{DETAILS} {other}: on or off")),
    }
}

/// Whether some store of `model` drops the pages that a sliding window has passed.
pub(super) fn has_a_window(model: &TokenModel) -> bool {
    model
        .stores
        .iter()
        .any(|s| s.cells.is_none() && s.steps_read.is_some())
}

/// Whether requests share prefixes in a model with a sliding-window store. `cache`: requests share
/// prefixes at all. `said`: the value of `--prefix-cache`. `kept`: the pages kept for shared
/// prefixes ([`window_kept_pages`]).
///
/// **Refused, by name: a model with such a store for which neither the start nor the target says
/// what to do with the prefix cache**, since it would lose the cache in silence. Refused too:
/// `--prefix-cache off` beside a number of such pages, which nobody would use.
pub(super) fn shares_windowed_prefixes(
    model: &TokenModel,
    cache: bool,
    said: Option<&str>,
    kept: Option<u32>,
) -> Result<bool, String> {
    match (has_a_window(model), cache, kept) {
        (false, _, _) => Ok(false),
        (true, true, Some(_)) => Ok(true),
        (true, _, Some(n)) if said == Some("off") => {
            Err(format!("{WINDOW_KEPT_PAGES} {n} beside --prefix-cache off: no request shares a prefix then, so give one of the two"))
        }
        (true, _, _) if said == Some("off") => Ok(false),
        (true, ..) => Err(format!(
            "this model frees the pages that its sliding window has passed, and its prefix cache is not on with that: {WINDOW_KEPT_PAGES} turns it on, --prefix-cache off goes without"
        )),
    }
}

/// The value of [`WINDOW_KEPT_PAGES`], or else `ours`, the target's own number, if some store of
/// `model` has a window. Refused: a word that is not a number, and any number but 0 for a model
/// whose stores all keep every step.
pub(super) fn window_kept_pages(
    said: Option<&str>,
    ours: Option<u32>,
    model: &TokenModel,
) -> Result<Option<u32>, String> {
    let Some(said) = said else {
        return Ok(ours.filter(|_| has_a_window(model)));
    };
    match said.parse() {
        Ok(n) if n > 0 && !has_a_window(model) => Err(format!(
            "{WINDOW_KEPT_PAGES} {n}: this model keeps every step of a request"
        )),
        Ok(n) => Ok(Some(n)),
        Err(_) => Err(format!(
            "{WINDOW_KEPT_PAGES} {said}: how many pages, a whole number"
        )),
    }
}

/// Whether the window's pages before the end of a conversation's last prompt are offloaded with it:
/// the value of [`PROMPT_ENDS`], or else `ours`, the target's own choice, where it has an effect.
/// `host` is refused where it has none: no prefix is shared behind a window (`shares`), or no
/// conversation is offloaded (`offloads`).
pub(super) fn prompt_ends_offloaded(
    said: Option<&str>,
    ours: bool,
    shares: bool,
    offloads: bool,
) -> Result<bool, String> {
    match said {
        None => Ok(ours && shares && offloads),
        Some("gpu") => Ok(false),
        Some("host") if !shares => Err(format!(
            "{PROMPT_ENDS} host: no request shares pages behind a sliding window here"
        )),
        Some("host") if !offloads => {
            Err(format!("{PROMPT_ENDS} host: it needs {HOST_CACHE_PAGES}"))
        }
        Some("host") => Ok(true),
        Some(other) => Err(format!("{PROMPT_ENDS} {other}: gpu or host")),
    }
}

/// The number of draft tokens a request if [`TEXT_DRAFTS`] is a single number, whoever proposes
/// them. `None`: the option is not there, or it has two numbers, which are about a request's own
/// text only.
pub(super) fn draft_number(said: Option<&str>) -> Result<Option<u64>, String> {
    let Some(said) = said.filter(|said| !said.contains(',')) else {
        return Ok(None);
    };
    said.parse().map(Some).map_err(|_| {
        format!("{TEXT_DRAFTS} {said}: how many draft tokens a request, a whole number")
    })
}

/// [`text_drafts`] beside a drafter that proposes `own` of the `judged` draft tokens that a step
/// takes. `behind`: the prior by which the text goes on behind them.
fn behind_drafter(
    said: Option<&str>,
    judged: u32,
    own: u32,
    behind: Option<&'static AcceptancePrior>,
) -> Result<Option<TextDraftsPerStep>, String> {
    let both = behind
        .filter(|_| judged > own)
        .map(|prior| TextDraftsPerStep::ByWorth(judged - own, prior));
    let Some(said) = said else {
        return Ok(both);
    };
    if let Some((most, least)) = said.split_once(',') {
        return match (most.parse::<u32>(), least.parse::<u32>()) {
            (Ok(0), Ok(1..)) => Ok(None),
            _ => Err(format!(
                "{TEXT_DRAFTS} {said}: the draft tokens of this target come from its drafter"
            )),
        };
    }
    match draft_number(Some(said))? {
        Some(n) if n == u64::from(own) => Ok(None),
        Some(n) if n == u64::from(judged) => Ok(both),
        _ if both.is_some() => Err(format!(
            "{TEXT_DRAFTS} {said}: this target's drafter proposes {own} draft tokens a request, and with those from its text a step takes {judged}"
        )),
        _ => Err(format!(
            "{TEXT_DRAFTS} {said}: this target's drafter proposes {own} draft tokens a request"
        )),
    }
}

/// How many draft tokens a request gets from its own text, by [`TEXT_DRAFTS`]. `width` - 1 is the
/// most that a step takes, and `drafter` says whether a draft model proposes some.
///
/// **Beside a drafter the text goes on behind the drafter's own tokens** if the `prior` says how
/// often those are accepted ([`AcceptancePrior::drafter`]) and a step takes more than they are.
/// Else none come from the text.
/// - Without the option: as many as are worth it if the target has a `prior`, else none.
/// - One number: the most that are tried, as many of them as are worth it.
/// - Two numbers: always the first number, behind a match of at least the second number of tokens.
///
/// Refused:
/// - more than a step takes, or a match of 0 tokens
/// - one number other than 0 without a `prior`
/// - with a drafter, one number other than the drafter's own (then none come from the text) or, if
///   the text goes on behind these, than the most that a step takes; or two numbers of which the
///   first is not 0
pub(super) fn text_drafts(
    said: Option<&str>,
    width: u64,
    drafter: bool,
    prior: Option<&'static AcceptancePrior>,
) -> Result<Option<TextDraftsPerStep>, String> {
    let judged = u32::try_from(width.saturating_sub(1)).unwrap_or(u32::MAX);
    if drafter {
        let behind = prior.filter(|prior| !prior.drafter.is_empty());
        let own = behind.map_or(judged, |prior| judged.min(prior.drafter.len() as u32));
        return behind_drafter(said, judged, own, behind);
    }
    let Some(said) = said else {
        return Ok(prior
            .filter(|_| judged > 0)
            .map(|prior| TextDraftsPerStep::ByWorth(judged, prior)));
    };
    if let Some(n) = draft_number(Some(said))? {
        return match (n, prior) {
            (0, _) => Ok(None),
            _ if n > u64::from(judged) => {
                Err(format!("{TEXT_DRAFTS} {n}: this target has kernels and plans for 0 to {judged} draft tokens a request"))
            }
            (_, Some(prior)) => Ok(Some(TextDraftsPerStep::ByWorth(u32::try_from(n).unwrap_or(judged), prior))),
            (_, None) => Err(format!(
                "{TEXT_DRAFTS} {n}: nobody measured how often this target's draft tokens are accepted, so say behind a match of how many tokens too, as {n},1"
            )),
        };
    }
    let two = said
        .split_once(',')
        .and_then(|(most, least)| Some((most.parse().ok()?, least.parse().ok()?)));
    match two.filter(|(most, least)| *most <= judged && *least >= 1) {
        // With 0 the loop searches for none, and the rule opens with one step a batch.
        Some((0, _)) => Ok(None),
        Some((most, least)) if judged > 0 => Ok(Some(TextDraftsPerStep::Fixed(most, least))),
        Some(_) => Ok(None),
        None => Err(format!(
            "{TEXT_DRAFTS} {said}: up to {judged} draft tokens, a comma, and a match of how many tokens, 1 at the least"
        )),
    }
}

/// Whether the answers of all requests are searched for draft tokens too: the value of
/// [`DRAFTS_FROM`], or else what the target does (`all`). `searched`: as many draft tokens from the
/// text are tried as are worth it, and no draft model runs; else nobody searches them. Refused:
/// `server` for a target that does not, or where nobody searches.
pub(super) fn drafts_from_all_answers(
    said: Option<&str>,
    all: bool,
    searched: bool,
) -> Result<bool, String> {
    match said {
        None => Ok(all && searched),
        Some("own") => Ok(false),
        Some("server") if !all => Err(format!(
            "{DRAFTS_FROM} server: this target searches each request's own text alone"
        )),
        Some("server") if !searched => Err(format!(
            "{DRAFTS_FROM} server: the answers of others are searched only where as many draft tokens are tried as are worth it, so without {TEXT_DRAFTS} or with one number above 0"
        )),
        Some("server") => Ok(true),
        Some(said) => Err(format!("{DRAFTS_FROM} {said}: server or own")),
    }
}

/// How many requests may wait to be served: the value of `--max-waiting`, where 0 lets none wait.
/// `None`: as many as the connections leave.
pub(super) fn max_waiting(said: Option<&str>) -> Result<Option<usize>, String> {
    let Some(said) = said else { return Ok(None) };
    said.parse()
        .map(Some)
        .map_err(|_| format!("--max-waiting {said}: how many requests may wait, a whole number"))
}

/// The tokens of a stretch in which a sequence keeps one state: the value of
/// `--state-every-tokens`, where 0 keeps a sequence's last state alone, or else [`EACH`]. Refused:
/// a number other than 0 for a model that keeps no states (`keeps`).
pub(super) fn states_each(said: Option<&str>, keeps: bool) -> Result<u32, String> {
    let Some(said) = said else { return Ok(EACH) };
    let tokens: u32 = said
        .parse()
        .map_err(|_| format!("{STATES_EACH} {said}: a number of tokens, or 0"))?;
    if tokens > 0 && !keeps {
        return Err(format!(
            "{STATES_EACH} {said}: the model keeps no recurrent state"
        ));
    }
    Ok(tokens)
}

/// The most tokens that all requests with a slot may hold together, with some to spare for each,
/// when one more gets a slot beside them: the value of `--running-tokens`. `None`, also for 0: as
/// many as the pages hold. Refused: a limit for a model that keeps no pages (`paged`).
pub(super) fn active_request_token_budget(
    said: Option<&str>,
    paged: bool,
) -> Result<Option<u64>, String> {
    let Some(said) = said else { return Ok(None) };
    let tokens: u64 = said
        .parse()
        .map_err(|_| format!("{ACTIVE_TOKEN_BUDGET_OPTION} {said}: a number of tokens, or 0"))?;
    if tokens > 0 && !paged {
        return Err(format!(
            "{ACTIVE_TOKEN_BUDGET_OPTION} {said}: the model keeps no pages"
        ));
    }
    Ok(Some(tokens).filter(|tokens| *tokens > 0))
}

/// What a start says of the limit `tokens`, for a pool of `pages.0` pages of `pages.1` tokens.
/// `None`: the pool cannot reach the limit, so it limits nobody.
pub(super) fn running_line(tokens: Option<u64>, pages: (u64, u64)) -> Option<String> {
    let tokens = tokens.filter(|tokens| *tokens < pages.0.saturating_mul(pages.1))?;
    if tokens < pages.1 {
        return Some(format!(
            "{tokens} tokens are less than a page of {}: each request runs alone",
            pages.1
        ));
    }
    Some(format!("a request runs beside others only while all of them hold, with some tokens to spare for each, no more than {tokens} tokens"))
}

/// How a served model keeps the states of token sequences: one in each stretch of `each` tokens, or
/// with 0 only the last. `prompt_ends_offloaded`: whether the window's pages before a prompt's end
/// are offloaded too (`--keep-prompt-ends`).
pub fn states_kept(each: u32, prompt_ends_offloaded: bool) -> StatesKept {
    StatesKept {
        tokens_between_states: each,
        lookback: BACK,
        max_pages_searched: LOOK,
        prompt_ends_offloaded,
    }
}

/// How many batches may be in flight: the value of `--max-in-flight`, or else `own`, the target's
/// number. Refused: more than `most`. On several GPUs that is the number that the card was tried
/// with ([`MultiGpu::max_in_flight_batches`]).
pub(super) fn in_flight(said: Option<&str>, own: u32, most: u32) -> Result<u32, String> {
    let Some(said) = said else { return Ok(own) };
    let n = said
        .parse()
        .ok()
        .filter(|n| (1..=most.min(MOST_IN_FLIGHT)).contains(n));
    n.ok_or_else(|| {
        format!(
            "{IN_FLIGHT} {said}: a number of batches from 1 to {}",
            most.min(MOST_IN_FLIGHT)
        )
    })
}

/// The model's name for clients: the value of `--name`, or else the name of the checkpoint's
/// directory.
pub(super) fn model_name(options: &Options<'_>, dir: &Path) -> Result<String, String> {
    let of_dir = || {
        std::fs::canonicalize(dir)
            .ok()?
            .file_name()?
            .to_str()
            .map(str::to_string)
    };
    let name = options.get("--name").map(str::to_string).or_else(of_dir);
    name.filter(|n| !n.is_empty())
        .ok_or_else(|| "--name <text> is needed: the checkpoint's directory gives none".into())
}
