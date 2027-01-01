//! **Words over HTTP where prompts are cut inside a page**: the tests of `both/words.rs` once more,
//! with a target whose policy cuts a prompt behind a multiple of five tokens. A page has four, and
//! a step 32 rows, so a prompt of 40 words is cut behind the 30th, in the middle of a page, and its
//! second piece goes on in that page beside words that the first one wrote. The shared beginning of
//! two prompts is still found as far as its pages go.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral_plan_schema::binary::Binary;
use coral_plan_schema::kernel::KernelCatalogWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::program::ProgramArrayWire;
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_planner_lm::plan::Plans;
use coral_server_startup::policy::SchedulingPolicy;
use coral_server_startup::PolicyOf;
use coral_tpu_sim::model::WordsTold;
use coral_tpu_sim::small::{KeptStore, MergedInRanks, SmallModel};
use coral_tpu_sim::texts::Emitted;
use std::num::NonZeroU32;
use std::sync::OnceLock;

/// Behind a multiple of how many tokens a prompt is cut: no divisor of a page's rows or a step's.
const CUT: u32 = 5;

/// By arrival, with the cut.
struct CutsInside;

impl SchedulingPolicy for CutsInside {
    fn describe(&self) -> Vec<String> {
        vec![format!("a prompt is cut behind a multiple of {CUT} tokens")]
    }

    fn cuts_prompts_at(&self) -> Option<NonZeroU32> {
        NonZeroU32::new(CUT)
    }
}

/// The small Llama with merged units, under that policy.
struct Model;

impl SmallModel for Model {
    type Kernels = <MergedInRanks as SmallModel>::Kernels;

    const NAME: &'static str = MergedInRanks::NAME;
    const PROGRAMS: &'static [&'static [&'static Binary]] = MergedInRanks::PROGRAMS;
    const PAGES: u64 = MergedInRanks::PAGES;
    const PAGE_ROWS: u64 = MergedInRanks::PAGE_ROWS;
    const SLOTS: u64 = MergedInRanks::SLOTS;
    const STATES: Option<u64> = MergedInRanks::STATES;
    const RANKS: usize = MergedInRanks::RANKS;
    const NEVER_ALONE: &'static [&'static str] = MergedInRanks::NEVER_ALONE;
    const POLICY: Option<PolicyOf> = Some(|| Box::new(CutsInside));

    fn config() -> &'static str {
        MergedInRanks::config()
    }
    fn family() -> &'static dyn TokenFamily {
        MergedInRanks::family()
    }
    fn model() -> TokenModel {
        MergedInRanks::model()
    }
    fn catalog() -> KernelCatalogWire {
        MergedInRanks::catalog()
    }
    fn plans_at(
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        MergedInRanks::plans_at(model, catalog, at)
    }
    fn checkpoint() -> Vec<u8> {
        MergedInRanks::checkpoint()
    }
    fn arrays(b: &Binary) -> Vec<ProgramArrayWire> {
        MergedInRanks::arrays(b)
    }
    fn stores() -> Vec<KeptStore> {
        MergedInRanks::stores()
    }
    fn made() -> Result<Vec<Emitted>, Vec<String>> {
        MergedInRanks::made()
    }
    fn emitted() -> &'static OnceLock<Vec<Emitted>> {
        // Its plans name the texts by those of the model under them.
        MergedInRanks::emitted()
    }
    fn told(rounds: bool, prompt: &[u32], n: usize) -> WordsTold {
        MergedInRanks::told(rounds, prompt, n)
    }
}

/// The cut of the longest prompt of these tests falls inside a page.
#[test]
fn the_cut_is_inside_a_page() {
    let step = 32;
    let (cut, page) = (step - step % u64::from(CUT), Model::PAGE_ROWS);
    assert!(
        !cut.is_multiple_of(page),
        "{cut} is where a page of {page} ends"
    );
}

#[path = "both/words.rs"]
mod both;
