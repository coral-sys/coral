//! **The contracts of DeepSeek-V4 over all eight chips** (`coral_kernel_tpu::catalog`), beside the
//! stand-ins for what no contract is written for: the planner takes a unit over all chips wherever
//! one covers its operators.
use crate::v4_eight_plan::{LONG, STEP};
use coral_kernel_tpu::catalog::{catalog_ranks_v4, faults_ranks_v4};
use coral_kernel_tpu::pools::v4::{ENTRY_PAGES, WINDOW_PAGES};
use coral_model_deepseek4::graph::own;
use coral_plan_schema::declared::OpModeWire;
use coral_plan_schema::kernel::{KernelCatalogWire, KernelEntryWire};
use coral_plan_schema::planned::Placement;

/// The pages of the three stores for which the contracts' programs are made.
pub const PAGES: [u64; 3] = [ENTRY_PAGES as u64, WINDOW_PAGES as u64, WINDOW_PAGES as u64];

/// Whether `e` reads what is kept in the stores, or keeps something there.
fn touches_a_store(e: &KernelEntryWire) -> bool {
    let reads = [
        own::ATTEND_BLOCKS,
        own::ATTEND_TAKEN_BLOCKS,
        own::BLOCK_ENTRY,
        own::BLOCK_SCORES,
        own::ENTRIES_OF_PART,
    ];
    let mut ops = e.covers.ops.iter();
    ops.any(|o| matches!(o.mode, OpModeWire::Store(_)) || reads.contains(&o.op.as_str()))
}

/// `beside` with the contracts over all chips. A row that gives no entry is a fault, and it is
/// said. Of `beside` nothing stays that touches a store: the tables of one store have one form in
/// all units, and a contract that does not bind there shall be missed by name.
pub fn with_contracts(mut beside: KernelCatalogWire, at: &Placement) -> KernelCatalogWire {
    let faults = faults_ranks_v4(&[STEP, LONG]);
    assert!(faults.is_empty(), "{faults:#?}");
    let mut all = catalog_ranks_v4(&[STEP, LONG]);
    for e in &mut all.entries {
        e.covers.target.clone_from(&at.device_kind);
    }
    beside.entries.retain(|e| !touches_a_store(e));
    beside.entries.append(&mut all.entries);
    beside
}
