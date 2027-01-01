//! **A model with pages**, to choose the prefix cache and the scheduler apart from each other: a
//! session with either cache ([`Cache`]) under either scheduler ([`Order`]).
//!
//! A cache of equal beginnings can only show where a model keeps pages, and neither RWKV-7 nor
//! Mamba-2 does. This is Coral's own tiny model in Llama's shape, with two layers and pages of 4
//! rows (`coral_test_plans::tiny`), on the library of this engine's own root for dense models
//! ([`DenseRoot`]). Its reference is a straight-line program that keeps nothing between tokens.
use crate::card::OneCpu;
use crate::config::{open_config, session_config, sizes, Opens};
use crate::tiny::Case;
use crate::{drive, open, Order, Pages, Ran, Session, Wave};
use coral_runtime_execution::session::control::PageReusePolicy;
use coral_plan_schema::open::{StoreConfigWire, TableConfigWire};
use coral_planner_lm::plan::PlanRole;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_serving::{LibraryOf, RootPicks};
use coral_test_plans::made_up;
use coral_test_plans::tiny::{self, paged};
use external_composed_engine::root::DenseRoot;
use external_composed_engine::NoPrefixes;

/// The engine's own root for dense models, on its card, with the declarations that a test makes up.
pub type Dense = DenseRoot<OneCpu, made_up::Kernels>;

/// The prefix cache of a session.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cache {
    /// Coral's `RadixCache`: a request goes on after the whole pages of its prompt that an earlier
    /// one ran.
    EqualBeginnings,
    /// This engine's `NoPrefixes`: each request runs its whole prompt.
    Nothing,
}

/// The rows of the block table in these plans: the most requests at once.
const TABLE_ROWS: u64 = 32;

/// The prompts of the tiny model, each with its 12 tokens by the reference. The fifth and the sixth
/// begin with the same 9 tokens: two whole pages.
pub fn cases() -> Vec<Case> {
    tiny::CLIENTS
        .iter()
        .map(|c| Case {
            prompt: c.prompt.to_vec(),
            tokens: c.tokens.to_vec(),
        })
        .collect()
}

/// What the engine starts from, and its store of pages: the rows of a page, and the pages.
fn opens() -> (Opens, (u32, u32)) {
    let built = paged::build_layers(2).unwrap_or_else(|e| panic!("the plans: {e}"));
    let model = tiny::model()
        .unwrap_or_else(|e| panic!("the model: {e:?}"))
        .data;
    let stored = tiny::weights().unwrap_or_else(|e| panic!("the weights: {e:?}"));
    let [store] = &built.stores[..] else {
        panic!("one store of pages")
    };
    let width = store.table_bytes / (4 * TABLE_ROWS);
    let writes =
        |r: &PlanRole| matches!(r, PlanRole::Update { table, .. } if *table == store.table);
    let updates = (0..)
        .zip(&built.plans)
        .filter(|(_, p)| writes(&p.role))
        .map(|(at, _)| at)
        .collect();
    let longest = store.units.min(width) * store.cells;
    let mut session = session_config("llama-tiny", longest, TABLE_ROWS);
    session.stores = vec![StoreConfigWire {
        units: store.units,
        reserved_pages: store.reserved_pages,
        parts: 1,
        cells_per_unit: store.cells,
        table: Some(TableConfigWire {
            requests: TABLE_ROWS,
            max_units_per_request: width,
            update_plans: updates,
        }),
        steps_read: store.back,
        pass_rows: false,
    }];
    session.store_by_cache = built.store_of.clone();
    let pages = [store.cells, store.units - store.reserved_pages]
        .map(|n| u32::try_from(n).expect("a small store"));
    let plans = sizes(&built);
    let numbers = |name: &str, _: u64| {
        stored
            .iter()
            .find(|t| t.name == name)
            .expect("a weight")
            .values
            .clone()
    };
    let open = open_config(built, model, numbers);
    (
        Opens {
            open,
            session,
            plans,
        },
        (pages[0], pages[1]),
    )
}

/// The session of the model with pages and no prefix cache, and the rows of a page: for a caller
/// that schedules by itself.
///
/// # Panics
/// Where the engine does not start.
pub fn session() -> (Session<LibraryOf<Dense>, <Dense as RootPicks>::Rule>, u32) {
    let (opens, (rows, _)) = opens();
    let session =
        open::<LibraryOf<Dense>, <Dense as RootPicks>::Rule, NoPrefixes, _, _>(opens, Some(()));
    (
        session.unwrap_or_else(|e| panic!("no start: {:?}", e.why)),
        rows,
    )
}

/// **Runs `waves` with one request slot**, under the scheduler that `order` says and with the
/// prefix cache that `cache` says. Nothing else differs between two such runs.
///
/// # Panics
/// Where the engine does not start, a request is refused, or one has no end.
pub fn run(order: Order, cache: Cache, waves: &[Wave]) -> Ran {
    let (opens, pages) = opens();
    match cache {
        // A page has so many rows of one token, 4 bytes each.
        Cache::EqualBeginnings => {
            let sizes = RadixConfig::try_new(pages.0 as usize, 4)
                .unwrap_or_else(|_| panic!("the cache's sizes"));
            run_with::<RadixCache>(order, sizes, true, opens, pages, waves)
        }
        Cache::Nothing => run_with::<NoPrefixes>(order, (), false, opens, pages, waves),
    }
}

fn run_with<P: PageReusePolicy + 'static>(
    order: Order,
    cache: P::Config,
    shares: bool,
    opens: Opens,
    (rows, all): (u32, u32),
    waves: &[Wave],
) -> Ran {
    let plans = opens.plans.clone();
    let session = open::<LibraryOf<Dense>, <Dense as RootPicks>::Rule, P, _, _>(opens, Some(cache));
    let session = session.unwrap_or_else(|e| panic!("no start: {:?}", e.why));
    drive(
        session,
        order,
        plans,
        1,
        Some(Pages { rows, all, shares }),
        waves,
    )
}

/// The same, opened by the root itself and with all that it picks, its prefix cache too.
///
/// # Panics
/// As [`run`].
pub fn run_by_root(order: Order, waves: &[Wave]) -> Ran {
    let (
        Opens {
            open,
            session,
            plans,
        },
        (rows, all),
    ) = opens();
    let opened = Dense::on(OneCpu)
        .open(open)
        .unwrap_or_else(|e| panic!("no start: {:?}", e.into_parts()));
    let cache = Dense::cache(&session);
    let running =
        opened.running::<RadixCache>(session, Dense::row_codec(), cache, Dense::several_rule());
    let running = running.unwrap_or_else(|e| panic!("no session: {:?}", e.why));
    drive(
        running,
        order,
        plans,
        1,
        Some(Pages {
            rows,
            all,
            shares: true,
        }),
        waves,
    )
}
