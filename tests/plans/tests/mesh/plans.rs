//! **The plans of a target of Llama 3.1 8B on eight chips**, that which the test program names
//! (`crate::Of`): the model at its published sizes, cut into eight ranks, each with a chip of the
//! one device, for each step size, with load and updates. Every operator is one of the mesh's own
//! programs over all ranks (`coral_kernel_tpu::contracts::ranks`); one without a program gives no
//! plan.
use crate::Of;
use coral_kernel_tpu::catalog::{catalog_without, HeadChoice};
use coral_kernel_tpu_declarations::ChipKind;
use coral_llama31_tpu::{plans as single, Form, PinsPrograms, PARTS};
use coral_plan_schema::kernel::BatchBucketWire;
use coral_plan_schema::planned::Placement;
use coral_plan_schema::token_step::TokenModel;
use coral_planner_lm::plan::Plans;
use coral_test_plans::{config, llama::EIGHT_B};
use std::sync::LazyLock;

/// The kind of the target's chips, as the test program names it. [`at_mesh`] holds it to the
/// target.
pub type Kind = crate::Chips;

/// The ranks.
pub const RANKS: usize = PARTS;

/// The step sizes, those of the target: the most requests of a step, and its rows.
pub const CLASSES: &[BatchBucketWire] = Of::STEPS;

pub fn model() -> TokenModel {
    Of::MODEL
        .read(config(EIGHT_B).expect("a config"))
        .unwrap_or_else(|e| panic!("{e:?}"))
}

pub fn at_mesh() -> Placement {
    assert_eq!(Kind::target(), Of::KIND.target());
    Placement {
        device_kind: format!("{}:8", Kind::target()),
        backend: Kind::target().into(),
        devices: vec![1; RANKS],
        rows_per_page: Of::PAGE_ROWS,
        pages: vec![Of::PAGES],
        slots: Of::REQUESTS,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![1; 32],
        host_read_digest: vec![2; 32],
        host_slice_digest: vec![6; 32],
    }
}

/// Its plans for some of the step sizes, each array in storage of its own and a program an
/// operator. A target with two heads of a size is planned with the one that samples: a planner is
/// given one kind.
pub fn plans_of(sizes: &[BatchBucketWire]) -> Plans {
    let mut catalog = catalog_without(&Of::catalog(), HeadChoice::Greedy);
    for all in &mut catalog.batch_buckets {
        all.buckets.retain(|size| sizes.contains(size));
        assert_eq!(all.buckets, sizes, "step sizes of the target, in its order");
    }
    single::<Of>(&model(), &catalog, &at_mesh()).unwrap_or_else(|e| panic!("no plans: {e}"))
}

/// Its plans for all step sizes. They take some seconds to build, so the tests of a program share
/// them, and one that changes them changes a copy ([`ClonePlans`]).
pub static PLANS: LazyLock<Plans> = LazyLock::new(|| plans_of(CLASSES));

/// A copy, to change.
pub trait ClonePlans {
    fn clone_plans(&self) -> Plans;
}

impl ClonePlans for Plans {
    fn clone_plans(&self) -> Plans {
        Plans {
            deployment: self.deployment.clone(),
            origins: self.origins.clone(),
            plans: self.plans.clone(),
            stores: self.stores.clone(),
            store_of: self.store_of.clone(),
            unstated: self.unstated.clone(),
            regions: self.regions.clone(),
            work: self.work,
        }
    }
}
