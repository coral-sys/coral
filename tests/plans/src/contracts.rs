//! What a test asks of one contract of a plan or of a kernel library: whether it launches a kernel,
//! and a library's contract as the checked crates read it.
use coral_plan_ir::data::{ContractData, DeploymentData, DeviceKindData};
use coral_plan_verifier::from_wire::deployment_of;
use coral_plan_schema::data::{ContractWire, DeploymentWire, GraphWire, HistoryWire, PolicyWire};
use coral_plan_schema::normal::normal;

/// **A contract launches a kernel**: one of its launches names no other device (`peer`, set only
/// for a copy) and runs on a device that is not the host (the host runs no kernel).
#[must_use]
pub fn runs_kernel(d: &DeploymentData, k: &ContractData) -> bool {
    k.events.iter().flat_map(|e| &e.launches).any(|l| {
        let on = usize::try_from(l.device)
            .ok()
            .and_then(|i| d.devices.get(i));
        l.peer.is_none() && on.is_some_and(|x| !matches!(x.kind, DeviceKindData::Host))
    })
}

/// One contract in the form the catalogue returns it ([`normal`]), through the plan's one
/// conversion, as the only thing of a deployment.
///
/// # Panics
/// A contract with no sorted form: the catalogue never returns one.
pub fn contract_of(contract: ContractWire) -> ContractData {
    let contracts = match normal(contract) {
        Ok(k) => vec![k],
        Err(e) => unreachable!("the catalogue refuses this contract: {e}"),
    };
    let hist = HistoryWire {
        pad: None,
        padded: vec![],
    };
    let g1 = GraphWire {
        nodes: vec![],
        kinds: vec![],
        laws: vec![],
        parts: vec![],
        stages: vec![],
        lens: vec![],
        hist,
    };
    let policy = PolicyWire {
        ops: vec![],
        codecs: vec![],
        decode: vec![],
        laws: vec![],
        parts: vec![],
    };
    let of = DeploymentWire {
        policy,
        devices: vec![],
        reference_graph: g1,
        cert: vec![],
        contracts,
        plans: vec![],
    };
    match deployment_of(of).contracts.pop() {
        Some(k) => k,
        None => unreachable!("the conversion keeps every contract"),
    }
}
