//! The plan verifier's command line, as a library. It reads the arguments, runs `verify_plan` or
//! `verify_deployment` on a named target, prints the verdict and returns the exit code. It holds no
//! check: every check is in `coral-plan-verifier`. A program lists its targets and calls [`run`]:
//! the `coral-plan` binary beside this library, or an outside author's own.
//!
//! Commands (`<target>` is a name from the program's list):
//! - `list`: print the target names.
//! - `verify <target>`: `verify_plan` on the target's deployment data.
//! - `deploy <target>`: `verify_deployment` on the same data, each contract held to the declaration
//!   that the target names for it.
#![forbid(unsafe_code)]

use coral_plan_ir::data::DeploymentData;
use coral_plan_ir::model::ModelData;
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_ir::refusal::Refusal;
use coral_plan_verifier::verify::{verify_deployment, verify_plan, OriginData};
use std::io::{self, Write};

/// A named deployment: a model (its reference graph and weight rows) paired with a plan builder,
/// checked against one library.
pub trait Target {
    /// The op, law and codec library the deployment is checked against.
    type Lib: ServedLibrary;
    /// The name the command line selects the target by.
    fn name(&self) -> &'static str;
    /// The model: its reference graph and weight rows, from the model crate, never from the
    /// builder.
    fn model(&self) -> ModelData;
    /// The builder's deployment data for that model.
    fn build(&self, model: &ModelData) -> DeploymentData;
    /// Of each contract of `d`, the declaration of the library's kernels that it is said to be
    /// from; `None` for a copy and for the host's work.
    fn origins(&self, d: &DeploymentData) -> Vec<Option<OriginData>>;
}

/// What the command line runs on a target, with its library type hidden, so one list holds targets
/// over different libraries. Every [`Target`] is one.
pub trait Check {
    /// The name the command line selects the target by.
    fn name(&self) -> &'static str;
    /// `verify_plan` on the target's deployment data (the refusal boxed: it is large and only
    /// printed).
    fn verify_plan(&self) -> Result<(), Box<Refusal>>;
    /// `verify_deployment` on the target's deployment data with its contracts' declarations (the
    /// refusal boxed, as above).
    fn verify_deployment(&self) -> Result<(), Box<Refusal>>;
}

impl<T: Target> Check for T {
    fn name(&self) -> &'static str {
        Target::name(self)
    }

    fn verify_plan(&self) -> Result<(), Box<Refusal>> {
        let model = self.model();
        let d = self.build(&model);
        verify_plan::<T::Lib>(&model, &d)
            .map(|_| ())
            .map_err(Box::new)
    }

    fn verify_deployment(&self) -> Result<(), Box<Refusal>> {
        let model = self.model();
        let d = self.build(&model);
        verify_deployment::<T::Lib>(&model, &d, &self.origins(&d))
            .map(|_| ())
            .map_err(Box::new)
    }
}

/// How a command ended.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Exit {
    /// The verifier accepted the target, or `list` printed the names.
    Accepted,
    /// The verifier refused the target; the refusal is printed.
    Refused,
    /// The command line was wrong: an unknown command or target, or a missing argument.
    Usage,
}

impl Exit {
    /// The process exit code: 0 accepted, 1 refused, 2 a wrong command line.
    pub fn code(self) -> i32 {
        match self {
            Exit::Accepted => 0,
            Exit::Refused => 1,
            Exit::Usage => 2,
        }
    }
}

const USAGE: &str =
    "usage: coral-plan list | coral-plan verify <target> | coral-plan deploy <target>";

/// Runs the command in `args` (without the program name) on `targets`, writing what it prints to
/// `out`. The error is a failed write to `out`.
pub fn run(args: &[String], targets: &[&dyn Check], out: &mut dyn Write) -> io::Result<Exit> {
    let words: Vec<&str> = args.iter().map(String::as_str).collect();
    match words.as_slice() {
        ["list"] => {
            for t in targets {
                writeln!(out, "{}", t.name())?;
            }
            Ok(Exit::Accepted)
        }
        ["verify", name] => match find(targets, name) {
            Some(t) => verdict(out, name, t.verify_plan()),
            None => unknown(out, name, targets),
        },
        ["deploy", name] => match find(targets, name) {
            Some(t) => verdict(out, name, t.verify_deployment()),
            None => unknown(out, name, targets),
        },
        _ => {
            writeln!(out, "{USAGE}")?;
            Ok(Exit::Usage)
        }
    }
}

fn find<'a>(targets: &[&'a dyn Check], name: &str) -> Option<&'a dyn Check> {
    targets.iter().copied().find(|t| t.name() == name)
}

fn verdict<E: std::fmt::Debug>(
    out: &mut dyn Write,
    name: &str,
    r: Result<(), E>,
) -> io::Result<Exit> {
    match r {
        Ok(()) => {
            writeln!(out, "{name}: accepted")?;
            Ok(Exit::Accepted)
        }
        Err(refusal) => {
            writeln!(out, "{name}: refused: {refusal:?}")?;
            Ok(Exit::Refused)
        }
    }
}

fn unknown(out: &mut dyn Write, name: &str, targets: &[&dyn Check]) -> io::Result<Exit> {
    let names: Vec<&str> = targets.iter().map(|t| t.name()).collect();
    writeln!(
        out,
        "unknown target `{name}`; targets: [{}]",
        names.join(", ")
    )?;
    Ok(Exit::Usage)
}
