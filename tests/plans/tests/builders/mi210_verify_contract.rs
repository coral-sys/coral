//! Every paged kernel's contract that the MI210's catalog serves, through `check_contract` and
//! `launch_args::check_args` (one contract, one unit, one plan): rotary, KV write, unified
//! attention, split-KV and prefix prefill, at every class of both Llama 3.1 8B plans, and those of
//! its draft head on two GPUs. Each buffer is its own allocation of the size the served launch
//! binds, the pool's that of one layer's region. The test prints one line per contract, accepted or
//! refused with the rule's phrase and values, and fails if any is refused, so a refusal is read,
//! not hidden.
use crate::served::{
    served, ATTENTION, ATTENTION_LAST, KV_WRITE, KV_WRITE_WITH_DRAFT_HEAD, ROTARY, ROTARY_OF_KEYS,
};
use coral_graph_ir::data::*;
use coral_plan_analysis::contract_check::check_contract;
use coral_plan_devices::launch_args::check_args;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_ir::refusal::{Refusal, Site};

fn lin(c: i64) -> LinearData {
    LinearData {
        constant: c,
        terms: Vec::new(),
        stride_terms: Vec::new(),
    }
}

fn konst(c: i64) -> AffineData {
    AffineData {
        linear: lin(c),
        words: Vec::new(),
    }
}

/// One plan of one unit running `contract`; buffer `b` is an allocation of `sizes[b]` bytes;
/// `params` are the frame's parameter ranges (pages, live rows, live requests).
pub fn deployment(
    contract: ContractData,
    sizes: Vec<i64>,
    params: Vec<(i64, i64)>,
) -> DeploymentData {
    let binding = BindingData {
        body_nodes: Vec::new(),
        item_group: konst(-2),
        item_index: konst(0),
        inputs: Vec::new(),
        outputs: Vec::new(),
    };
    let unit = UnitData {
        contract: ContractIx(0),
        binding,
        stream: StreamIx(0),
        waits: Vec::new(),
        int_srcs: Vec::new(),
    };
    let buffers = (0..sizes.len() as u64)
        .map(|alloc| BufferData {
            alloc,
            first: 0,
            count: 1,
        })
        .collect();
    let allocs = sizes
        .into_iter()
        .map(|b| AllocData {
            device: 0,
            tiles: vec![lin(b)],
        })
        .collect();
    let frame = FrameData {
        params,
        allocs,
        buffers,
    };
    let plan = PlanData {
        units: vec![unit],
        streams: 1,
        entry: Vec::new(),
        exit: Vec::new(),
        exit_srcs: Vec::new(),
        frame,
        captured: None,
        hints: Vec::new(),
    };
    let policy = PolicyData {
        ops: Vec::new(),
        codecs: Vec::new(),
        decode: Vec::new(),
        laws: Vec::new(),
        parts: Vec::new(),
    };
    let g1 = GraphData {
        nodes: Vec::new(),
        kinds: Vec::new(),
        laws: Vec::new(),
        parts: Vec::new(),
        stages: Vec::new(),
        lens: Vec::new(),
        padding: PaddingSpecData {
            pad: None,
            padded: Vec::new(),
        },
    };
    DeploymentData {
        policy,
        devices: Vec::new(),
        reference_graph: g1,
        cert: Vec::new(),
        contracts: vec![contract],
        plans: vec![plan],
    }
}

/// Runs both single-unit contract checks (`check_contract` and `launch_args::check_args`) on unit
/// `unit` of plan `plan`.
pub fn check_one_unit(d: &DeploymentData, plan: PlanIx, unit: UnitIx) -> Result<(), Box<Refusal>> {
    let mut steps: u64 = 0;
    check_contract(d, plan, unit, &mut steps).map_err(Box::new)?;
    let p = &d.plans[plan.0 as usize];
    let c = p.units[unit.0 as usize].contract;
    let site = Site {
        plan: Some(plan.0),
        unit: Some(unit),
        contract: Some(c),
        ..Site::none()
    };
    check_args(
        &d.devices,
        &p.frame,
        &d.contracts[c.0 as usize],
        site,
        &mut steps,
    )
    .map_err(Box::new)
}

/// The verdict line of one contract.
fn verdict(name: &str, d: &DeploymentData) -> (String, bool) {
    match check_one_unit(d, PlanIx(0), UnitIx(0)).map_err(|e| *e) {
        Ok(_) => (format!("ACCEPTED {name}"), true),
        Err(Refusal::Failed {
            rule,
            cause,
            values,
            ..
        }) => (
            format!("REFUSED  {name}: {rule:?}: {cause} {values:?}"),
            false,
        ),
        Err(e) => (format!("REFUSED  {name}: {e:?}"), false),
    }
}

#[test]
fn every_contract_through_verify_contract() {
    let of = [
        &ROTARY,
        &ROTARY_OF_KEYS,
        &KV_WRITE,
        &KV_WRITE_WITH_DRAFT_HEAD,
        &ATTENTION,
        &ATTENTION_LAST,
    ]
    .into_iter()
    .flat_map(served);
    let lines: Vec<_> = of
        .map(|of| {
            let params = of.params();
            verdict(&of.name, &deployment(of.contract, of.bytes, params))
        })
        .collect();
    let refused = lines.iter().filter(|(_, ok)| !ok).count();
    for (l, _) in &lines {
        println!("{l}");
    }
    println!(
        "verify_contract: {} contracts, {} accepted, {refused} refused",
        lines.len(),
        lines.len() - refused
    );
    assert_eq!(refused, 0, "a contract was refused: read the lines above");
}

/// **The draft head's attention rests on the block of a step's tables**: its second launch is given
/// the row starts, and by them the lengths and the first rows by which its reads are said. Given
/// none of the block it is refused for that.
#[test]
fn a_read_by_a_table_that_is_not_given_is_refused() {
    for mut of in served(&ATTENTION_LAST) {
        let block = of.step_tables.expect("the tables of a step in one buffer");
        let pair = &mut of.contract.events[1].launches[0].args;
        let mut given = 0;
        for a in pair {
            if matches!(a, ArgData::Ptr { buffer, .. } if *buffer == block) {
                *a = ArgData::Null;
                given += 1;
            }
        }
        assert_eq!(given, 2, "{}: the starts and the first rows", of.name);
        let params = of.params();
        let (line, taken) = verdict(&of.name, &deployment(of.contract, of.bytes, params));
        assert!(
            !taken && line.contains("no launch on its device is passed"),
            "{line}"
        );
    }
}
