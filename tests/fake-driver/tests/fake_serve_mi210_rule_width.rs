//! **A server whose rule judges draft tokens and whose plans have no step for them, on the fake
//! GPU** (compiled only with `--cfg coral_fake_driver`): Llama 3.1 on one MI210 with plans for one
//! step of a request in each record, whose token rule judges six steps at once. The session keeps
//! places for five draft tokens behind the last token of every request, whether or not a plan has a
//! step with one. So the longest request that the server tells has to go by the rule: reckoned from
//! the plans it is four tokens longer than the session takes, and every request that leaves its
//! length to the server would be refused. One layer and few tokens.
//!
//! What it does not show: that a kernel computes a token, or anything of a draft token.
//!
//! It is its own server (`support/own_server.rs`): `RUSTFLAGS="--cfg coral_fake_driver" cargo test
//! --features only-by-run-sh --test fake_serve_mi210_rule_width`.
#![allow(
    clippy::print_stdout,
    clippy::print_stderr,
    reason = "a program that is read by its lines"
)]

#[cfg(coral_fake_driver)]
extern crate coral_device_mi210 as real_mi210;
#[cfg(coral_fake_driver)]
extern crate self as coral_device_mi210;

// What the root names of its startup, and takes from this program.
#[cfg(coral_fake_driver)]
pub use mi210_server::Mi210Target;
#[cfg(coral_fake_driver)]
pub use real_mi210::{a_step_is_late, constants, look_first, pins};
/// The kernels that the root names: made up from its plans, whose stand-ins no card declares.
pub use coral_test_plans::made_up::Kernels as Mi210Kernels;

/// The root, by its own source.
#[cfg(coral_fake_driver)]
#[path = "support/root_mi210_lm.rs"]
#[allow(
    dead_code,
    unused_imports,
    reason = "a root's calls and names that this program does not use"
)]
mod root;

#[cfg(coral_fake_driver)]
#[path = "support/fake_server.rs"]
mod fake_server;
#[cfg(coral_fake_driver)]
#[path = "support/mi210_server.rs"]
#[allow(dead_code, reason = "the servers on two GPUs")]
mod mi210_server;
#[cfg(coral_fake_driver)]
#[path = "support/own_server.rs"]
#[allow(dead_code, reason = "the starts that are refused")]
mod own_server;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/pick.rs"]
#[allow(
    dead_code,
    reason = "another sampler, of which this program's takes two functions"
)]
mod pick;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/story.rs"]
#[allow(dead_code, reason = "the wrong tokens that other tests plant")]
mod story;
#[cfg(coral_fake_driver)]
#[path = "support/two_gpus/widths.rs"]
#[allow(dead_code, reason = "the small models of other programs")]
mod widths;

#[cfg(not(coral_fake_driver))]
fn main() {}

#[cfg(coral_fake_driver)]
fn main() -> std::process::ExitCode {
    use coral_model_llama31::tp2::HALVES;
    use coral_plan_schema::config::ConfigReader;
    use coral_plan_schema::kernel::KernelCatalogWire;
    use coral_plan_schema::token_step::TokenModel;
    use coral_planner_lm::plan::halves::{plans_on_gpus, Parallelism};
    use coral_plan_schema::planned::Placement;
    use coral_planner_lm::plan::Plans;
    use coral_server_startup::Application;
    use mi210_server::{llama, serve_small, Small};
    use std::io::Error;

    /// The pages of the start: with 16 places each, those of a request of 2,048.
    const PAGES: [&str; 2] = ["--pages", "128"];

    /// Plans with one step of a request in each record.
    fn a_step_each(
        _: ConfigReader,
        model: &TokenModel,
        catalog: &KernelCatalogWire,
        at: &Placement,
    ) -> Result<Plans, String> {
        plans_on_gpus(model, &Parallelism::of(&[1], &HALVES), catalog, at)
            .map_err(|e| format!("plan builder: {e:?}"))
    }

    /// The server's process: `mi210` with the rule for draft tokens, and plans and step sizes
    /// without a place for one.
    fn serve(more: &[String]) -> Result<i32, String> {
        let served = llama(1, 1)?;
        let target = Application {
            catalog: widths::catalog,
            plans: |source, m, kernels, at, copies| {
                a_step_each(source, m, kernels, at)?.planned(copies)
            },
            ..served.target
        };
        serve_small(Small { target, ..served }, false, more)
    }

    /// It tells 2,044 tokens for 2,048 places, takes a request that leaves its length to the server
    /// and one of just that length, and refuses one with a token more.
    fn a_request_without_a_length_is_taken() -> Result<(), Error> {
        let running = own_server::start(&PAGES)?;
        let told = running
            .said
            .iter()
            .any(|l| l.contains("a request takes up to 2044 tokens"));
        let (said, went) = (
            running.said.join("\n"),
            fake_server::takes_the_longest(&running),
        );
        let (last, code, _) = running.ended()?;
        went?;
        assert!(told, "{said}");
        assert_eq!(code, Some(0), "{last:#?}");
        Ok(())
    }
    own_server::main(
        &[(
            "a_request_without_a_length_is_taken",
            a_request_without_a_length_is_taken,
        )],
        serve,
    )
}
