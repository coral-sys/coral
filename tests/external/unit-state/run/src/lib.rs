//! The model of three values of `../../state/session`, all of it as it stands there, with its
//! states in the store that hands out its own units ([`external_unit_state`]). A test run, not
//! verified.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    reason = "a test's own library fails the test loudly"
)]
pub mod watched;

use coral_simulated_driver::device::CpuKernel;
use coral_format_tensor::numeric::{F32, I32, I64, U32};
use coral_graph_ir::list;
use coral_plan_ir::plugin::Plugins;
use coral_plan_dataflow::std_stores::{KeptBufferParts, KeptPages, KeptPicks};
use coral_plan_schema::kernel::{BatchBucketWire, KernelCatalogWire};
use coral_plan_schema::token_step::TokenModel;
use coral_test_plans::made_up;
use external_state_session::{reference, Three};
use external_state_three::{Operators, Rule};
use external_unit_state::kind::KeptUnits;
use rwkv7_run::served::Tiny;
use serde_json::Value;
use std::marker::PhantomData;
use watched::KeptWatched;

/// The library of the model, with the kind `A` in the place of Coral's states.
pub type Library<A> = Plugins<
    Operators,
    (),
    list![F32, I32, I64, U32],
    list![Rule],
    list![KeptPages, KeptBufferParts, KeptPicks, A],
    made_up::Kernels,
>;

/// The model with its states in a store of the kind `A`.
pub struct Over<A>(PhantomData<A>);

/// Over the outside store as it is.
pub type OwnUnits = Over<KeptUnits>;

/// Over the same store behind a wrapper that counts what the session asks ([`watched`]).
pub type WatchedUnits = Over<KeptWatched>;

macro_rules! over {
    ($kind:ty, $name:literal) => {
        impl Tiny for Over<$kind> {
            type Library = Library<$kind>;
            type Rule = Rule;
            const NAME: &'static str = $name;

            fn model() -> Result<TokenModel, String> {
                Three::model()
            }

            fn numbers(name: &str, n: u64) -> Vec<f32> {
                Three::numbers(name, n)
            }

            fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
                Three::catalog(classes)
            }

            fn kernels() -> Vec<([u8; 32], CpuKernel)> {
                Three::kernels()
            }
        }
    };
}
over!(KeptUnits, "three-values-own-units");
over!(KeptWatched, "three-values-own-units-watched");

/// A prompt, and how many tokens it asks for.
pub type Asked = (Vec<u32>, u32);

/// The reference's six prompts, each with how many tokens it wants, and those tokens.
///
/// # Panics
/// Where the reference's file is not as its program writes it.
pub fn reference_cases() -> (Vec<Asked>, Vec<Vec<u32>>) {
    let ids = |v: &Value| -> Vec<u32> {
        let all = v.as_array().expect("ids").iter();
        all.map(|x| {
            x.as_u64()
                .and_then(|x| u32::try_from(x).ok())
                .expect("an id")
        })
        .collect()
    };
    let all = reference();
    let cases = all["cases"].as_array().expect("cases").iter();
    cases
        .map(|c| (ids(&c["prompt"]), ids(&c["tokens"])))
        .map(|(prompt, tokens)| ((prompt, tokens.len() as u32), tokens))
        .unzip()
}
