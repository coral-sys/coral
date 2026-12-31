//! The model of three values with made-up weights in Coral's session on the simulated CPU device,
//! through the start that a server uses and with the server's scheduler. The harness is the outside
//! RWKV-7's (`rwkv7_run::served`), which takes any model that says what [`Tiny`] asks. **A test
//! run, not verified**: its kernel is declared by the test, and nobody tested one.
#![forbid(unsafe_code)]
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "a test's own library fails the test loudly"
)]
pub mod card;
pub mod cost;
pub mod preempting;
pub mod kernels;
pub mod model;

use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, OutOfRange};
use coral_plan_schema::kernel::{KernelCatalogWire, BatchBucketWire};
use coral_plan_schema::token_step::{TokenFamily, TokenModel};
use coral_test_plans::made_up;
use external_state_three::Rule;
use model::Values;
use rwkv7_kernels::launch::Ran;
use rwkv7_run::served::Tiny;
use rwkv7_run::{hashed, watch};
use serde_json::{json, Value};
use std::cell::Cell;

/// What the reference said (`reference/three_values.py`): the config, the digest of the weights,
/// and for six prompts the tokens, those of the model that reads two steps back, how far each token
/// led the next best, and two rows of logits.
pub fn reference() -> Value {
    serde_json::from_str(include_str!("../../reference/three_values.json")).expect("json")
}

/// The model that reads `d` steps back, of the reference's other sizes.
///
/// # Errors
/// What the model's reader refuses.
pub fn model_at(d: u64) -> Result<TokenModel, String> {
    let mut config = reference()["config"].clone();
    config["far_distance"] = json!(d);
    Values
        .read(coral_test_plans::config(&config.to_string())?)
        .map_err(|e| format!("{e:?}"))
}

/// The tiny model.
pub struct Three;

impl Tiny for Three {
    type Library = external_state_three::Library<made_up::Kernels>;
    type Rule = Rule;
    const NAME: &'static str = "three-values-tiny";

    fn model() -> Result<TokenModel, String> {
        model_at(
            reference()["config"]["far_distance"]
                .as_u64()
                .ok_or("a distance")?,
        )
    }

    /// As the reference makes them.
    fn numbers(name: &str, n: u64) -> Vec<f32> {
        let number = |y: f64| match name {
            "mix.near" => y * 0.8,
            "mix.far" => y * 1.1,
            "norm.weight" => 1.0 + y,
            _ => y * 3.0,
        };
        hashed(name, n).map(|y| number(y) as f32).collect()
    }

    fn catalog(classes: &[BatchBucketWire]) -> KernelCatalogWire {
        kernels::catalog(classes)
    }

    fn kernels() -> Vec<([u8; 32], CpuKernel)> {
        kernels::table()
            .into_iter()
            .map(|(d, _, _)| (d, watched as CpuKernel))
            .collect()
    }
}

thread_local! {
    static SECOND: Cell<bool> = const { Cell::new(false) };
    static STRUCK: Cell<usize> = const { Cell::new(0) };
    static BEGUN: Cell<usize> = const { Cell::new(0) };
}

/// A planted fault from here on, or none: each step takes the value of two steps before in place of
/// three. What it keeps for the next step is right. Returns how many rows the fault struck since
/// the last call.
pub fn take_the_second(on: bool) -> usize {
    SECOND.set(on);
    STRUCK.take()
}

/// How many rows of a request the kernel was told to begin without a state, since the last call.
pub fn begun() -> usize {
    BEGUN.take()
}

/// The kernel as a test wants it. Its arguments: the row and the two weights; the store, each row's
/// unit and whether it has a state; the result; then the numbers of a value and how many the state
/// has.
fn watched(grid: [u32; 3], _: [u32; 3], args: &[KernelArg], mem: &mut DeviceMem) -> Ran {
    let at = |i: usize| args.get(i).map(|a| a.word).ok_or(OutOfRange);
    let (store, unit, has) = (at(3)?, at(4)?, at(5)?);
    let (value, all) = (4 * at(7)?, 4 * at(7)? * at(8)?);
    let word = |mem: &DeviceMem, table: u64, r: u64| -> Result<u64, OutOfRange> {
        let b = mem.read(table + 4 * r, 4)?;
        Ok(u32::from_le_bytes([b[0], b[1], b[2], b[3]]).into())
    };
    let mut units = vec![];
    for r in 0..u64::from(grid[0]) {
        let (u, had) = (word(mem, unit, r)?, word(mem, has, r)? != 0);
        // Unit 0 is nobody's: such a row is padding.
        if u == 0 {
            continue;
        }
        units.push(u);
        if !had {
            BEGUN.set(BEGUN.get() + 1);
        } else if SECOND.get() {
            // The oldest value is read and not kept, so the next one in its place changes this step
            // alone.
            let next = mem.read(store + u * all + value, value as usize)?;
            mem.write(store + u * all, &next)?;
            STRUCK.set(STRUCK.get() + 1);
        }
    }
    let run = |mem: &mut DeviceMem| kernels::advance(grid, [1; 3], args, mem);
    cost::measure(run, mem, (store, has, all), &units, grid[0] as usize)?;
    watch::faulty(kernels::advance, grid, args, mem, 3, all)
}
