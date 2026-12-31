//! **Where the keys and values lie that later steps read**, by the plans of the real 27B for two
//! GPUs: the session asks this of every such read before it opens
//! (`execution_state/read_stores.rs`), and one read without a store refuses the start.
use coral_gemma3_mi210::kernels;
use coral_plan_ir::data::AssertData;
use coral_plan_dataflow::cache_writers::cache_at;
use coral_plan_dataflow::kept_cache_writes::caches_of;
use coral_test_plans::gemma3_27b::{plans_of, TWENTY_SEVEN_B};
use std::collections::{BTreeMap, BTreeSet};

/// The edge that weights are read over. They lie in no page.
const LOAD: u64 = 1;

/// **Each read finds one store, though no GPU keeps the whole value**: a GPU keeps the keys and
/// values of its half of the heads, and the plans name each half as a part of the value that the
/// graph reads. The halves of one value are in one store: 52 layers read through the window and 10
/// read every step, keys and values each. And the graph reads the stores first in the order in
/// which the builder lists them, which verified startup asks too.
///
/// It reads the plans and does not call the session. That the session finds the halves is asked by
/// the start of this target on two fake GPUs, with two layers.
#[test]
fn every_kept_key_and_value_of_the_62_layers_is_in_one_store() -> Result<(), String> {
    let p = plans_of(TWENTY_SEVEN_B, &kernels::text(), [31_638, 3_264])?;
    let d = &p.deployment;
    let caches = caches_of(d, &mut 0).map_err(|e| format!("{e:?}"))?;
    let mut kept: BTreeMap<u64, BTreeSet<(u64, u64)>> = BTreeMap::new();
    for a in d.plans.iter().flat_map(|q| &q.entry) {
        let AssertData::Stores { target, .. } = a else {
            continue;
        };
        if let Some(c) = cache_at(a, &caches) {
            let store = *p.built.store_of.get(c).ok_or("a cache without a store")?;
            kept.entry(target.node.base.0)
                .or_default()
                .insert((target.node.sub, store));
        }
    }
    let (mut order, mut reads) = (vec![], BTreeMap::new());
    let across = d
        .reference_graph
        .nodes
        .iter()
        .flat_map(|n| &n.inputs)
        .filter(|x| x.edge != LOAD && !((x.lo, x.hi) == (0, Some(1)) && x.pick.is_each()));
    for x in across {
        assert!(
            x.pick.is_each(),
            "node {} is read at the ends of blocks",
            x.source.base.0
        );
        let node = x.source.base.0;
        let parts = kept
            .get(&node)
            .ok_or_else(|| format!("no store keeps node {node}"))?;
        let (named, stores): (Vec<u64>, BTreeSet<u64>) = parts.iter().copied().unzip();
        assert_eq!(
            (x.source.sub, &named[..], stores.len()),
            (0, &[1, 2][..], 1),
            "node {node}: {parts:?}"
        );
        let store = *stores.first().ok_or("no store")?;
        *reads.entry((store, x.hi)).or_insert(0) += 1;
        if !order.contains(&store) {
            order.push(store);
        }
    }
    assert_eq!(
        reads,
        BTreeMap::from([((0, Some(1_024)), 104), ((1, None), 20)])
    );
    assert_eq!(order, [0, 1]);
    assert_eq!(
        p.built.stores.iter().map(|s| s.back).collect::<Vec<_>>(),
        [Some(1_024), None]
    );
    Ok(())
}
