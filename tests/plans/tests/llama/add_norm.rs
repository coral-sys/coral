//! The residual adds of the Llama 3.1 8B plans, on one MI210 and on two: each is one launch with
//! the norm after it, over five buffers of its own. The running sum therefore moves: a site reads
//! the residual where the site before it stored it, and stores the next one elsewhere. No unit
//! writes a buffer that a later unit still reads: `verify_plan` accepts the plans, and refuses the
//! same plans from a kernel that stores over its addends once the model reads an addend again.
use crate::plans;
use coral_test_plans::llama::catalog;
use coral_kernel_mi210::binaries::code::IND_5727E995;
use coral_model_llama31::{Config, Llama31, Model};
use coral_planner_lm::plan::PlanRole;
use coral_test_plans::libraries::LmLibrary;
use coral_plan_ir::data::{ContractData, ViewData};
use coral_plan_verifier::model_wire::model_of;
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_dataflow::values_src::CAUSE_WRITER_BETWEEN;
use coral_plan_verifier::verify::verify_plan;
use coral_plan_schema::config::reference_of;
use coral_plan_schema::data::{ArgWire, ViewWire};
use coral_plan_schema::ids::{BufferIxWire, NodeIxWire};
use coral_plan_schema::kernel::{KernelBuild, BuiltWire, KernelCatalogWire, NeedWire};
use coral_test_plans::config;
use coral_test_plans::llama::{placement, plans_at, EIGHT_B};
use coral_test_plans::read::{checked, ReadPlans};
use std::collections::BTreeSet;
use std::sync::LazyLock;

/// The buffer a view's first cell lies in.
fn buffer(v: &ViewData) -> u64 {
    v.cells.first().map(|c| c.buffer.0).expect("a cell")
}

/// The buffers of one site: the residual and the other addend it reads, the weight, the normed rows
/// and the sum it writes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Site {
    a: u64,
    b: u64,
    w: u64,
    y: u64,
    sum: u64,
}

/// The add + norm sites of plan `q` on GPU `rank`, in unit order.
fn sites(p: &ReadPlans, q: usize, rank: u64) -> Vec<Site> {
    let digest =
        coral_kernel_mi210::declared::table_digest_of(IND_5727E995.entry).expect("in the table");
    let d = &p.deployment;
    let of = |c: &ContractData| {
        let l = &c.events[0].launches[0];
        assert!(
            l.digest != digest || (c.events.len(), c.events[0].launches.len()) == (1, 1),
            "one launch"
        );
        (l.digest == digest && l.rank == rank).then(|| {
            let [a, b, w] = [0, 1, 2].map(|i| buffer(&c.inputs[i].view));
            let [y, sum] = [0, 1].map(|o| buffer(&c.outputs[o].view));
            Site { a, b, w, y, sum }
        })
    };
    d.plans[q]
        .units
        .iter()
        .filter_map(|u| of(&d.contracts[u.contract.0 as usize]))
        .collect()
}

/// **64 sites a step on each GPU, each over five buffers of its own**: no output of a site lies
/// over an input of it, each site reads the residual in the buffer where the site before it stored
/// the sum, and no two sites store to one buffer.
#[test]
fn each_site_reads_the_sum_where_the_one_before_it_stored_it() -> Result<(), String> {
    for gpus in [1, 2] {
        let p = plans(gpus)?;
        for (q, made) in p
            .plans
            .iter()
            .enumerate()
            .filter(|(_, m)| matches!(m.role, PlanRole::Serving(_)))
        {
            for rank in 0..gpus {
                let (s, at) = (
                    sites(p, q, rank),
                    format!("{gpus} GPU(s), {:?}, GPU {rank}", made.role),
                );
                assert_eq!(s.len(), 64, "{at}");
                for x in &s {
                    assert_eq!(
                        BTreeSet::from([x.a, x.b, x.w, x.y, x.sum]).len(),
                        5,
                        "{at}: {x:?}"
                    );
                }
                assert!(
                    s.windows(2).all(|x| x[1].a == x[0].sum),
                    "{at}: the residual moves with the sum"
                );
                let stored: BTreeSet<u64> = s.iter().flat_map(|x| [x.y, x.sum]).collect();
                assert_eq!(
                    stored.len(),
                    128,
                    "{at}: each stored value has a buffer of its own"
                );
            }
        }
    }
    Ok(())
}

/// The served catalog, made once: [`over_its_addends`] runs for every contract that a plan asks of
/// it.
static SERVED: LazyLock<KernelCatalogWire> = LazyLock::new(catalog);

/// The add + norm's build as a kernel would have it that stores over its addends: the sum over the
/// residual (buffer 0), the normed rows over the other addend (buffer 1).
fn over_its_addends(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let entry = SERVED
        .entries
        .iter()
        .find(|e| e.id.ends_with(IND_5727E995.entry))
        .ok_or("no add + norm")?;
    let mut b = entry.build.of(need)?;
    let onto = |x: &mut BufferIxWire| match x.0 {
        3 => *x = BufferIxWire(1),
        4 => *x = BufferIxWire(0),
        _ => {}
    };
    let view = |v: &mut ViewWire| {
        v.cells
            .iter_mut()
            .chain(&mut v.write_units)
            .for_each(|c| onto(&mut c.buffer))
    };
    for e in &mut b.contract.events {
        e.writes.iter_mut().for_each(view);
        for a in e.launches.iter_mut().flat_map(|l| &mut l.args) {
            if let ArgWire::Ptr { buffer, .. } = a {
                onto(buffer);
            }
        }
    }
    b.contract
        .outputs
        .iter_mut()
        .for_each(|o| view(&mut o.view));
    b.buffers.truncate(3);
    // No declaration gives this kernel.
    b.origin = None;
    Ok(b)
}

/// What `verify_plan` says of the one-GPU plans of Llama 3.1 8B whose first layer's second add
/// takes `first(model)` in the place of the first sum, from the served add + norm or from one that
/// stores over its addends (`over`). The model it checks against is changed alike, so only the
/// plan's own use of memory can be wrong.
fn verdict(first: fn(&Model) -> NodeIxWire, over: bool) -> Result<Option<Refusal>, String> {
    let mut m = Model::new(Config::read(&mut config(EIGHT_B)?).map_err(|e| format!("{e:?}"))?)?;
    let mut r = reference_of(&Llama31, &mut config(EIGHT_B)?).map_err(|e| format!("{e:?}"))?;
    let (at, source) = (m.layers[0].sum_ffn.0 as usize, first(&m));
    m.graph.nodes[at].inputs[0].0 = source;
    r.data.graph.nodes[at].inputs[0].source.base = source;
    let mut kernels = catalog();
    let entry = kernels
        .entries
        .iter_mut()
        .find(|e| e.id.ends_with(IND_5727E995.entry))
        .ok_or("no add + norm")?;
    if over {
        entry.build = KernelBuild::Whole(over_its_addends);
    }
    let built = plans_at(&m.token_model(r.clone()), &kernels, &placement(1))?;
    let d = checked(&built.deployment);
    Ok(verify_plan::<LmLibrary>(&model_of(r.data), &d).err())
}

/// The served kernel leaves its addends as they were: a model that reads the attention output again
/// gets an accepted plan. And storing over them is no fault where nothing reads them again.
#[test]
fn the_addends_stay_and_llama_does_not_need_them() -> Result<(), String> {
    assert_eq!(verdict(|m| m.layers[0].o, false)?, None);
    assert_eq!(verdict(|m| m.layers[0].sum_attn, true)?, None);
    Ok(())
}

/// Control: from a kernel that stores over its addends, a later read of either one is refused, for
/// a unit between the value's writer and its reader writes the reader's buffer.
#[test]
fn a_later_read_of_an_overwritten_addend_is_refused() -> Result<(), String> {
    for (what, first) in [
        (
            "the attention output",
            (|m| m.layers[0].o) as fn(&Model) -> NodeIxWire,
        ),
        ("the residual", |m| m.embed),
    ] {
        let got = verdict(first, true)?;
        let refused = matches!(&got, Some(Refusal::Failed { rule: Rule::ReachingDefs, cause, .. }) if *cause == CAUSE_WRITER_BETWEEN);
        assert!(refused, "{what}: {got:?}");
    }
    Ok(())
}
