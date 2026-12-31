//! The binary of the third party's server in `lib.rs`.
#![forbid(unsafe_code)]

use coral_runtime_execution::Session;
use coral_frontend_traits::ServeFault;
use coral_plan_verifier::verify::VerifiedDeployment;
use external_engine::{open, serve, serve_runtime, Fifo, Lib};
use external_plugin::rule::EchoRule;

fn main() {
    // Only the plan verifier makes a `VerifiedDeployment`, and this root builds no plan.
    let _root: fn(
        VerifiedDeployment<'static, Lib>,
    ) -> Result<Session<'static, Fifo, Lib, EchoRule>, ServeFault> = open;
    eprintln!(
        "external-engine: no deployment to serve; its own engine ended: {:?}",
        serve()
    );
    eprintln!(
        "external-engine: its own executor and controller, as one engine, ended: {:?}",
        serve_runtime()
    );
}
