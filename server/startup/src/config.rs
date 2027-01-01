//! How a target runs its sessions.
use crate::Card;
use crate::web::DecodeRule;

/// **How a target runs its sessions.** No default: a target that leaves a field out does not
/// compile.
#[derive(Clone, Copy)]
pub struct BootConfig {
    /// How many devices it serves on, and how. A model that is served on another number too has an
    /// application for each.
    pub world: WorldConfig,
    /// The decode rules that the target serves. The opened deployment must hold exactly one of them
    /// and no other rule, and that one is served.
    pub rules: &'static [DecodeRule],
    /// How long a step may take, in seconds: 1 to 600. Past it the server asks the GPUs to abort,
    /// and the process ends if that does not end the step. Choose far more than the longest correct
    /// step takes. A wrong value ends a session early or late, and gives no wrong token.
    pub step_limit_secs: u32,
}

/// **How many devices a target serves on, in how many parts, and how.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct WorldConfig {
    /// The number of devices that a start opens: as many as `--gpus` names.
    pub devices: usize,
    /// The number of ranks: the parts that the plans are cut into. Each rank has its part of what
    /// the model's lines cut, and its own copy of the rest. A whole multiple of `devices`, with as
    /// many on each and neighbours together: 8 ranks on 2 devices are 4 on the first and 4 on the
    /// second. As many as devices where each device is one part, as on GPUs. The model's kernels
    /// and step sizes are those for this many ranks.
    pub ranks: usize,
    /// The most pages that the pool may have for each GPU: what a card's memory has room for beside
    /// its part of the model's weights. With several GPUs each one holds a part of every page.
    /// `None`: the start itself counts how many fit ([`Sizing`](crate::Sizing)), and `--pages` may
    /// ask for any other number that fits.
    pub max_pages: Option<u64>,
    /// The positions of a page: the number that the model's kernels for this many GPUs are built
    /// for. Kernels with another page size refuse the plan.
    pub page_rows: u64,
    /// The most batches in flight at once: at most 8, the most that any
    /// test had. On several GPUs also at most the card's
    /// [`MultiGpu::max_in_flight_batches`](crate::MultiGpu::max_in_flight_batches).
    pub max_in_flight_batches: u32,
    /// The states that each store of a recurrent model keeps, including number 0, which no request
    /// gets: the number that the model's kernels for this many GPUs are built for. `None`: as many
    /// as the plans need. The plans are refused if they need more, and a kernel with another number
    /// refuses the plan.
    pub recurrent_states: Option<u64>,
    /// The pages that the sliding-window store has beside those of the request slots, for requests
    /// that share a prefix, unless `--window-kept-pages` gives another number. `None`: no number
    /// was chosen, and a model with such a store is refused until the start says what to do with
    /// its prefix cache.
    pub window_kept_pages: Option<u32>,
    /// The size of the host cache for a start with a prefix cache and without `--host-cache-pages`.
    pub host_cache_pages: OwnHostCache,
    /// Whether the window's pages before the end of a conversation's last prompt are offloaded with
    /// the conversation, in a start with a host cache and without `--keep-prompt-ends`.
    pub prompt_ends_offloaded: bool,
    /// How many tokens of the host cache's pages come with room for one recurrent state there. The
    /// host cache never has room for fewer states than the GPU has. `--host-cache-states` overrides
    /// this. `None`: as many states as the GPU has.
    ///
    /// The pages of a text are useless after the last of its states that is still kept, so a target
    /// that measured where its conversations continue sets this.
    pub tokens_per_host_state: Option<u64>,
}

/// **The size of a target's own host cache**, the host memory that keeps idle conversations: a
/// number of pages for each store of pages, in the model's order. A start takes as many as the
/// host's memory has room for, up to `most` and no fewer than `least`. If not even these fit it
/// takes none, and says so.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct OwnHostCache {
    /// The most pages. Empty: the target has no host cache of its own.
    pub most: &'static [u32],
    /// The fewest pages, with as many entries as `most`.
    pub least: &'static [u32],
    /// The window's pages for requests that share a beginning, in the place of
    /// `WorldConfig::window_kept_pages`, where a start has a host cache, by its own word or by the
    /// target's: what the GPUs let go comes back from there. `None`: the same number.
    pub window_kept_pages: Option<u32>,
}

impl OwnHostCache {
    /// No host cache: idle conversations stay on the GPUs alone, unless the start gives a number.
    pub const NONE: OwnHostCache = OwnHostCache {
        most: &[],
        least: &[],
        window_kept_pages: None,
    };

    /// Whether each store has a least number that is not 0 and not above its most.
    const fn right(&self) -> bool {
        if self.most.len() != self.least.len() {
            return false;
        }
        let mut store = 0;
        while store < self.most.len() {
            if self.least[store] == 0 || self.least[store] > self.most[store] {
                return false;
            }
            store += 1;
        }
        true
    }
}

impl WorldConfig {
    /// The device of each rank, in rank order, by its row in the device table, of which the first
    /// is `first`.
    pub(crate) fn device_of_each_rank(&self, first: u64) -> Vec<u64> {
        let on_each = self.ranks / self.devices.max(1);
        (first..)
            .take(self.devices)
            .flat_map(|device| std::iter::repeat_n(device, on_each))
            .collect()
    }

    /// The target's own number of the window's pages for requests that share a beginning, in a
    /// start that has a host cache (`offloads`) or none.
    pub(crate) fn window_kept_pages(&self, offloads: bool) -> Option<u32> {
        let beside = self.host_cache_pages.window_kept_pages.filter(|_| offloads);
        beside.or(self.window_kept_pages)
    }
}

/// The most batches in flight that any test had. No target and no option may have more.
pub(crate) const MOST_IN_FLIGHT: u32 = 8;

impl BootConfig {
    /// Whether a target on `card` can run with this:
    /// - no 0 in `world`, except in `window_kept_pages`, and a valid [`OwnHostCache`]
    /// - as many ranks on each device, and no more than the card takes ([`Card::most_ranks`])
    /// - at most 8 batches in flight, and on several GPUs no more than the card allows
    /// - at least one rule, and no id twice
    /// - a step's limit of 1 to 600 seconds
    ///
    /// A target asserts this at compile time. The start asks again, since a target from outside may
    /// not have done so.
    pub const fn right_for(&self, card: &Card) -> bool {
        // A target for several GPUs on a card that serves alone is refused by the start, in words
        // of its own.
        let several = if let Some(s) = &card.several {
            s.max_in_flight_batches
        } else {
            MOST_IN_FLIGHT
        };
        if self.rules.is_empty() || self.step_limit_secs == 0 || self.step_limit_secs > 600 {
            return false;
        }
        let WorldConfig {
            devices,
            ranks,
            max_pages,
            page_rows,
            max_in_flight_batches,
            recurrent_states,
            window_kept_pages: _,
            host_cache_pages,
            prompt_ends_offloaded: _,
            tokens_per_host_state,
        } = self.world;
        if devices == 0
            || ranks == 0
            || !ranks.is_multiple_of(devices)
            || ranks / devices > card.most_ranks
            || matches!(max_pages, Some(0))
            || page_rows == 0
            || max_in_flight_batches == 0
            || matches!(recurrent_states, Some(0))
            || matches!(tokens_per_host_state, Some(0))
            || !host_cache_pages.right()
            || max_in_flight_batches > MOST_IN_FLIGHT
            || (devices > 1 && max_in_flight_batches > several)
        {
            return false;
        }
        let mut at = 1;
        while at < self.rules.len() {
            let mut before = 0;
            while before < at {
                if same(self.rules[before].id, self.rules[at].id) {
                    return false;
                }
                before += 1;
            }
            at += 1;
        }
        true
    }

    /// The ids of its rules, in their order.
    pub(crate) fn rule_ids(&self) -> Vec<&'static str> {
        self.rules.iter().map(|r| r.id).collect()
    }
}

/// `a == b`, which a `const fn` cannot ask of two strings.
const fn same(a: &str, b: &str) -> bool {
    let (a, b) = (a.as_bytes(), b.as_bytes());
    if a.len() != b.len() {
        return false;
    }
    let mut at = 0;
    while at < a.len() {
        if a[at] != b[at] {
            return false;
        }
        at += 1;
    }
    true
}
