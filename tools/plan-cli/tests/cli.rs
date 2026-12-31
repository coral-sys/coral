//! The command line over a target that the plan verifier refuses (an empty model with an empty
//! plan): each command's verdict, printed line and exit code, and the refused command lines.
use coral_plan_cli::{run, Check, Exit, Target};
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::Plugins;
use coral_plan_verifier::verify::{verify_plan, OriginData};

/// The library of no ops, laws, codecs or step rules.
type NoOps = Plugins<(), (), (), ()>;

fn empty_graph() -> GraphData {
    GraphData {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        padding: PaddingSpecData {
            pad: None,
            padded: vec![],
        },
    }
}

/// An empty model with an empty plan.
struct Empty;

impl Target for Empty {
    type Lib = NoOps;

    fn name(&self) -> &'static str {
        "empty"
    }

    fn model(&self) -> ModelData {
        ModelData {
            graph: empty_graph(),
            ops: vec![],
            decode: vec![RegisteredSpec {
                id: String::new(),
                attributes: vec![],
            }],
            weights: vec![],
            leaves: vec![],
        }
    }

    fn build(&self, _model: &ModelData) -> DeploymentData {
        DeploymentData {
            policy: PolicyData {
                ops: vec![],
                codecs: vec![],
                decode: vec![RegisteredSpec {
                    id: String::new(),
                    attributes: vec![],
                }],
                laws: vec![],
                parts: vec![],
            },
            devices: vec![],
            reference_graph: empty_graph(),
            cert: vec![],
            contracts: vec![],
            plans: vec![],
        }
    }

    fn origins(&self, _d: &DeploymentData) -> Vec<Option<OriginData>> {
        vec![]
    }
}

fn cli(args: &[&str]) -> (Exit, String) {
    let targets: [&dyn Check; 1] = [&Empty];
    let args: Vec<String> = args.iter().map(|a| a.to_string()).collect();
    let mut out = Vec::new();
    let r = run(&args, &targets, &mut out);
    assert!(r.is_ok(), "writing to a Vec cannot fail: {r:?}");
    let exit = r.unwrap_or(Exit::Usage);
    (exit, String::from_utf8_lossy(&out).into_owned())
}

#[test]
fn list_prints_the_target_names() {
    assert_eq!(cli(&["list"]), (Exit::Accepted, "empty\n".to_string()));
}

#[test]
fn verify_prints_the_refusal_and_exits_1() {
    let (exit, out) = cli(&["verify", "empty"]);
    assert_eq!(exit, Exit::Refused);
    assert_eq!(exit.code(), 1);
    let model = Empty.model();
    let Err(refusal) = verify_plan::<NoOps>(&model, &Empty.build(&model)).map(|_| ()) else {
        panic!("the plan verifier accepted an empty plan")
    };
    assert_eq!(out, format!("empty: refused: {refusal:?}\n"));
}

/// The plan verifier refuses the empty plan before a contract is asked for, so both commands print
/// one refusal.
#[test]
fn deploy_prints_the_refusal_and_exits_1() {
    let (exit, out) = cli(&["deploy", "empty"]);
    assert_eq!((exit, exit.code()), (Exit::Refused, 1));
    assert_eq!(out, cli(&["verify", "empty"]).1);
}

// Negative controls: each refused command line exits for its own reason.

#[test]
fn an_unknown_target_is_refused_with_the_list() {
    assert_eq!(
        cli(&["verify", "llama"]),
        (
            Exit::Usage,
            "unknown target `llama`; targets: [empty]\n".to_string()
        )
    );
}

#[test]
fn a_wrong_command_line_prints_the_usage() {
    let wrong: [&[&str]; 6] = [
        &[],
        &["verify"],
        &["check", "empty"],
        &["verify", "empty", "extra"],
        &["deploy"],
        &["deploy", "empty", "dir"],
    ];
    for args in wrong {
        let (exit, out) = cli(args);
        assert_eq!(exit, Exit::Usage, "{args:?}");
        assert!(out.starts_with("usage: "), "{args:?}: {out}");
    }
}
