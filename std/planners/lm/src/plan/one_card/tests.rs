//! What [`target`], [`pool`] and [`classes`] accept and refuse of a model, a placement and a
//! catalog, on a small model of two layers.
use super::*;
use coral_plan_schema::graph::{Kind, ModelGraph};
use coral_plan_schema::ids::ParamIxWire;
use coral_plan_schema::kernel::BatchBucketListWire;
use coral_plan_schema::model::{ModelWire, ReferenceModelWire};
use coral_plan_schema::token_step::{ops, slot, RegionWire, TokenStep, SETTINGS_WORDS};

/// The pool for a rule that gives a request one token a plan invocation.
fn pool_of(
    m: &TokenModel,
    at: &Placement,
    classes: &[BatchBucketWire],
) -> Result<Pool, BuildError> {
    pool(m, at, classes, StepsKept::ONE_STEP, None, &[])
}

/// A node of the operator `op` with the parameters `words` over `inputs`, `len` numbers wide.
fn node(
    g: &mut ModelGraph,
    (op, words): (&str, &[u64]),
    kind: Kind,
    inputs: &[(NodeIxWire, Reach)],
    len: u64,
) -> NodeIxWire {
    let row = g.op_index(op, words, kind).expect("a row");
    g.node(row, inputs, len).expect("a node")
}

/// Two layers of width 16 in f32, each an attention with its products and a sum. One key and value
/// head of 8 numbers, which later steps read.
pub(in crate::plan) fn two_layers() -> TokenModel {
    const F32: u64 = 1;
    let mut graph = ModelGraph::default();
    let g = &mut graph;
    let now = |n| (n, Reach::Now);
    let [token, position, settings] = [
        (slot::TOKEN, 1),
        (slot::POSITION, 1),
        (slot::SETTINGS, SETTINGS_WORDS),
    ]
    .map(|(which, len)| node(g, (ops::INPUT, &[which]), Kind::ClientInput, &[], len));
    // The token table, which is the output head too, the table of angles, and the weights of q, k,
    // v and the output of each layer.
    let weights = [32 * 16, 64 * 8, 256, 128, 128, 256, 256, 128, 128, 256];
    let mut i = 0;
    let weights = weights.map(|n| {
        i += 1;
        node(g, (ops::WEIGHT, &[i - 1, n]), Kind::Weight, &[], n)
    });
    let made = Kind::Continuous;
    let mut h = node(
        g,
        (ops::LOOKUP, &[1, 32, 16]),
        made,
        &[now(token), now(weights[0])],
        16,
    );
    let angles = node(
        g,
        (ops::LOOKUP, &[1, 64, 8]),
        made,
        &[now(position), now(weights[1])],
        8,
    );
    let mut region_of = vec![None; g.nodes.len()];
    for layer in 0..2 {
        let w = &weights[2 + 4 * layer..];
        let product = |g: &mut ModelGraph, x, w, out| {
            node(
                g,
                (ops::MATMUL, &[1, out, 16, F32]),
                made,
                &[now(x), now(w)],
                out,
            )
        };
        let [q, k, v] = [(w[0], 16), (w[1], 8), (w[2], 8)].map(|(w, out)| product(g, h, w, out));
        let [q, k] = [(q, 2), (k, 1)].map(|(x, heads)| {
            node(
                g,
                (ops::ROTATE, &[1, heads, 8, F32]),
                made,
                &[now(x), now(angles), now(angles)],
                heads * 8,
            )
        });
        let reads = [now(q), (k, Reach::Prefix), (v, Reach::Prefix)];
        let attention = node(
            g,
            (ops::ATTENTION, &[1, 2, 1, 8, 1, 0, 0, F32]),
            made,
            &reads,
            16,
        );
        let o = product(g, attention, w[3], 16);
        h = node(g, (ops::ADD, &[16, 2, F32]), made, &[now(h), now(o)], 16);
        region_of.resize(g.nodes.len(), Some(layer as u64));
    }
    let logits = node(
        g,
        (ops::MATMUL, &[1, 32, 16, F32]),
        made,
        &[now(h), now(weights[0])],
        32,
    );
    let sample = node(
        g,
        (ops::SAMPLE, &[32]),
        Kind::Discrete,
        &[now(logits), now(settings), now(position)],
        1,
    );
    g.emitting = vec![logits, sample];
    region_of.resize(g.nodes.len(), None);
    let step = TokenStep {
        token,
        position,
        settings,
        logits,
        sample,
        vocab: 32,
    };
    let data = ModelWire {
        graph: step.graph_data(&graph).expect("plan data"),
        ops: graph.registered_specs(),
        decode: vec![],
        // No test here looks at a weight's tensor or its format.
        weights: vec![],
        leaves: step.leaf_codecs(),
    };
    TokenModel {
        graph,
        reference: ReferenceModelWire {
            data,
            codecs: vec![],
        },
        stores: vec![StoreWire {
            cells: None,
            steps_read: None,
            in_place: false,
        }],
        // A key and a value of 8 numbers of 4 bytes.
        regions: vec![
            RegionWire {
                store: 0,
                cell_bytes: 64,
                has_stated_values: true
            };
            2
        ],
        region_of,
        max_context_tokens: 64,
        prompt: PromptForm::Pieces,
    }
}

pub(in crate::plan) fn on(devices: Vec<u64>) -> Placement {
    Placement {
        device_kind: "toy:1".to_string(),
        backend: "toy".to_string(),
        devices,
        rows_per_page: 16,
        pages: vec![8],
        slots: 2,
        recurrent_states: None,
        copy_digest: vec![0; 32],
        host_copy_digest: vec![0; 32],
        host_read_digest: vec![0; 32],
        host_slice_digest: vec![0; 32],
    }
}

/// The class of `rows` requests with one row each.
fn each(rows: u64) -> BatchBucketWire {
    BatchBucketWire {
        requests: rows,
        tokens: rows,
    }
}

fn of_model(m: &TokenModel) -> Result<Pool, BuildError> {
    pool_of(m, &on(vec![1]), &[each(1)])
}

/// [`two_layers`] with a value of 8 numbers that each step makes from the last step's, in a store
/// of states of its own, and a node that reads it in the step that made it. Also returns the
/// numbers of the two nodes.
fn with_a_state() -> (TokenModel, [u64; 2]) {
    let mut m = two_layers();
    let state = NodeIxWire(m.graph.nodes.len() as u64);
    let row = m
        .graph
        .op_index("t/step", &[8], Kind::Continuous)
        .expect("a row");
    m.graph
        .node(row, &[(state, Reach::Before)], 8)
        .expect("a state");
    let row = m
        .graph
        .op_index("t/read", &[8], Kind::Continuous)
        .expect("a row");
    m.graph
        .node(row, &[(state, Reach::Now)], 8)
        .expect("a reader");
    m.stores.push(StoreWire {
        cells: Some(1),
        steps_read: Some(1),
        in_place: true,
    });
    m.regions.push(RegionWire {
        store: 1,
        cell_bytes: 32,
        has_stated_values: true,
    });
    m.region_of.extend([Some(2); 2]);
    (m, [state.0, state.0 + 1])
}

/// The two layers keep 8 numbers of keys and 8 of values for each token: 64 bytes in f32, 16 rows a
/// page. A state lies in units of one cell.
#[test]
fn a_region_is_as_large_as_its_units() {
    let m = two_layers();
    let kept: Vec<u64> = m
        .graph
        .nodes_read_over_steps()
        .iter()
        .map(|n| m.graph.nodes[n.0 as usize].len)
        .collect();
    assert_eq!((kept, m.max_context_tokens), (vec![8; 4], 64));
    let units = PoolUnits::Pages(ParamIxWire(0));
    let pages = PoolRegion {
        store: 0,
        cells_per_unit: 16,
        unit_bytes: 1024,
        units,
        steps_read: None,
        stated: true,
    };
    assert_eq!(
        of_model(&m),
        Ok(Pool {
            regions: vec![pages; 2],
            once: false
        })
    );
    // Each of two devices holds half of each row.
    let halves = PoolRegion {
        unit_bytes: 512,
        ..pages
    };
    assert_eq!(
        pool_of(&m, &on(vec![1, 2]), &[each(1)]).map(|p| p.regions),
        Ok(vec![halves; 2])
    );
    let recurrent_states = PoolRegion {
        store: 1,
        cells_per_unit: 1,
        unit_bytes: 32,
        units: PoolUnits::Fixed(3),
        steps_read: Some(1),
        stated: true,
    };
    let (m, _) = with_a_state();
    assert_eq!(
        of_model(&m).map(|p| p.regions),
        Ok(vec![pages, pages, recurrent_states])
    );
}

/// **A page row that has no equal share for each device is refused**, with its bytes and the number
/// of devices. Here the sizes alone are asked, without a split of the graph, which may refuse the
/// same model first and for a reason of its own. One device takes the row as it is.
#[test]
fn a_page_row_without_equal_shares_is_refused_by_its_bytes() {
    let mut m = two_layers();
    m.regions[1].cell_bytes += 1;
    let on_devices = |devices| pool_of(&m, &on(devices), &[each(1)]).map(|p| p.regions.len());
    assert_eq!(on_devices(vec![1]), Ok(2));
    let why = "a page row of 65 bytes has no 2 equal shares".to_string();
    assert_eq!(on_devices(vec![1, 2]), Err(BuildError::NoSplit(why)));
}

/// **A target may keep more states than its plan invocations need, but not fewer.** A store that
/// needs 3 units may have 3 or 65; 2 are refused with the store's number. The pages stay as they
/// are, and the number changes nothing in a model without a store of states.
#[test]
fn the_target_says_how_many_states_there_are() {
    let (m, _) = with_a_state();
    let with = |m: &TokenModel, recurrent_states| {
        pool_of(
            m,
            &Placement {
                recurrent_states,
                ..on(vec![1])
            },
            &[each(1)],
        )
        .map(|p| p.regions.iter().map(|r| r.units).collect::<Vec<_>>())
    };
    let pages = PoolUnits::Pages(ParamIxWire(0));
    let and = |n| Ok(vec![pages, pages, PoolUnits::Fixed(n)]);
    assert_eq!(
        (with(&m, None), with(&m, Some(3)), with(&m, Some(65))),
        (and(3), and(3), and(65))
    );
    assert_eq!(
        with(&m, Some(2)),
        Err(BuildError::FewStates {
            store: 1,
            least: 3,
            given: 2
        })
    );
    assert_eq!(with(&two_layers(), Some(2)), Ok(vec![pages; 2]));
    // A rule whose plan invocations write 8 states beside those that they read needs units for
    // those as well.
    let mut beside = m;
    beside.stores[1].in_place = false;
    let eight = StepsKept {
        width: NonZeroU64::new(4).expect("4"),
        fresh: Some(8),
    };
    let kept = |n| {
        pool(
            &beside,
            &Placement {
                recurrent_states: Some(n),
                ..on(vec![1])
            },
            &[each(1)],
            eight,
            None,
            &[],
        )
        .map(|p| p.regions[2].units)
    };
    assert_eq!(kept(11), Ok(PoolUnits::Fixed(11)));
    assert_eq!(
        kept(10),
        Err(BuildError::FewStates {
            store: 1,
            least: 11,
            given: 10
        })
    );
}

/// Layers of different width have regions of different size, and so does a layer that keeps 5 and 3
/// numbers.
#[test]
fn layers_may_keep_different_amounts() {
    let mut m = two_layers();
    m.regions[0].cell_bytes = (5 + 3) * 4;
    let bytes = |p: Pool| p.regions.iter().map(|r| r.unit_bytes).collect::<Vec<_>>();
    assert_eq!(of_model(&m).map(bytes), Ok(vec![16 * 32, 16 * 64]));
}

/// Two stores of pages with a store of states between them. Each store of pages has its own
/// parameter: the first store has "pages", and the second has the first one after all others. Each
/// store's regions have the size that it says. Page counts for another number of stores are
/// refused.
#[test]
fn each_store_of_pages_has_its_own_parameter_and_size() {
    let (mut m, _) = with_a_state();
    m.stores.push(StoreWire {
        cells: None,
        steps_read: Some(3),
        in_place: false,
    });
    m.regions[1].store = 2;
    let at = |pages: &[u64]| {
        pool_of(
            &m,
            &Placement {
                pages: pages.to_vec(),
                ..on(vec![1])
            },
            &[each(1)],
        )
    };
    let regions = at(&[8, 5]).expect("a pool").regions;
    let of = |r: &PoolRegion| (r.store, r.units, r.steps_read);
    let pages = |p| PoolUnits::Pages(ParamIxWire(p));
    assert_eq!(of(&regions[0]), (0, pages(0), None));
    assert_eq!(of(&regions[1]), (2, pages(5), Some(3)));
    assert_eq!(of(&regions[2]), (1, PoolUnits::Fixed(3), Some(1)));
    for given in [vec![], vec![8], vec![8, 5, 5]] {
        assert_eq!(
            at(&given),
            Err(BuildError::PageCounts {
                stores: 2,
                given: given.len()
            })
        );
    }
    // Each store's own number bounds its regions.
    let most = i64::MAX as u64;
    assert_eq!(at(&[most / 1024, 5]).map(|p| p.regions.len()), Ok(3));
    assert_eq!(
        at(&[most / 1024 + 1, 5]),
        Err(BuildError::TooLarge { region: 0 })
    );
    assert_eq!(
        at(&[8, most / 1024 + 1]),
        Err(BuildError::TooLarge { region: 1 })
    );
}

/// With 2 slots, unit 0 belongs to nobody, each request held has a unit, and each request of the
/// plan invocation in flight writes one more, unless it writes in place. A class of more requests
/// than slots counts as many as there are slots. Draft tokens need no more units, but larger ones.
#[test]
fn units_are_counted_from_slots_and_the_record_on_its_way() {
    let of = |cells, in_place, rows: &[u64]| {
        let (mut m, _) = with_a_state();
        m.stores[1] = StoreWire {
            cells: Some(cells),
            steps_read: Some(1),
            in_place,
        };
        let r = pool_of(
            &m,
            &on(vec![1]),
            &rows.iter().map(|n| each(*n)).collect::<Vec<_>>(),
        )
        .expect("a pool")
        .regions[2];
        (r.cells_per_unit, r.unit_bytes, r.units)
    };
    assert_eq!(of(1, true, &[1, 2]), (1, 32, PoolUnits::Fixed(1 + 2)));
    assert_eq!(of(1, false, &[1, 2]), (1, 32, PoolUnits::Fixed(1 + 2 + 2)));
    assert_eq!(of(1, false, &[1]), (1, 32, PoolUnits::Fixed(1 + 2 + 1)));
    assert_eq!(
        (of(1, true, &[1, 8]), of(1, false, &[1, 8])),
        (of(1, true, &[1, 2]), of(1, false, &[1, 2]))
    );
    assert_eq!(of(4, false, &[1, 2]), (4, 128, PoolUnits::Fixed(1 + 2 + 2)));
}

/// One mistake in a model each, refused with the number of the node, region or store that it is
/// about.
#[test]
fn a_model_whose_regions_do_not_fit_its_graph_is_refused() {
    let (m, [state, reader]) = with_a_state();
    let refused = |change: &dyn Fn(&mut TokenModel)| {
        let mut m = m.clone();
        change(&mut m);
        of_model(&m).err()
    };
    assert_eq!(refused(&|_| {}), None);
    let [first, last] = [
        m.graph.nodes_read_over_steps()[0].0,
        m.graph.nodes_read_over_steps()[3].0,
    ];
    let reads =
        |n: &coral_plan_schema::graph::Node| n.inputs.iter().any(|(_, r)| *r == Reach::Prefix);
    let attention = m.graph.nodes.iter().position(reads).expect("an attention");
    // The attention's first kept input, in the graph's order of its inputs.
    let source = m.graph.nodes[attention]
        .inputs
        .iter()
        .find(|(_, r)| *r == Reach::Prefix)
        .expect("a kept value")
        .0
         .0;

    assert_eq!(
        refused(&|m| m.region_of[last as usize] = None),
        Some(BuildError::KeptOutsideLayers(last))
    );
    assert_eq!(
        refused(&|m| m.region_of[state as usize] = None),
        Some(BuildError::KeptOutsideLayers(state))
    );
    assert_eq!(
        refused(&|m| m.region_of.truncate(state as usize)),
        Some(BuildError::KeptOutsideLayers(state))
    );
    assert_eq!(
        refused(&|m| m.regions.push(m.regions[0])),
        Some(BuildError::KeepsNothing(3))
    );
    // A region whose values the model's step keeps, marked as one for which no plan states a value.
    for region in 0..3 {
        let said = refused(&|m| m.regions[region as usize].has_stated_values = false);
        assert_eq!(
            said,
            Some(BuildError::Stated {
                region,
                stated: false
            })
        );
    }
    // The attention in another region of pages, in one of states, and in none; and the state's
    // reader in no region, and in one of pages.
    let other = |node: u64, region| refused(&move |m| m.region_of[node as usize] = region);
    let reads_another = |node: u64, source| Some(BuildError::ReadsAnotherLayer { node, source });
    for region in [Some(1), Some(2), None] {
        assert_eq!(
            other(attention as u64, region),
            reads_another(attention as u64, source)
        );
    }
    assert_eq!(
        (other(reader, None), other(reader, Some(1))),
        (reads_another(reader, state), reads_another(reader, state))
    );

    assert_eq!(
        (other(0, Some(2)), other(0, Some(3))),
        (None, Some(BuildError::NoRegion { node: 0, region: 3 }))
    );
    assert_eq!(
        refused(&|m| m.regions[1].store = 2),
        Some(BuildError::NoStore {
            region: 1,
            store: 2
        })
    );
    // A layer's pages declared as states, a state declared to lie in pages, and a state that a step
    // would read further back.
    assert_eq!(
        refused(&|m| m.regions[0].store = 1),
        Some(BuildError::WrongStore {
            node: first,
            store: 1
        })
    );
    assert_eq!(
        refused(&|m| m.regions[2].store = 0),
        Some(BuildError::WrongStore {
            node: state,
            store: 0
        })
    );
    for back in [None, Some(2)] {
        assert_eq!(
            refused(&|m| m.stores[1].steps_read = back),
            Some(BuildError::WrongStore {
                node: state,
                store: 1
            })
        );
    }

    assert_eq!(
        refused(&|m| m.stores[0].cells = Some(0)),
        Some(BuildError::EmptyStore { store: 0 })
    );
    assert_eq!(
        refused(&|m| m.stores[0].steps_read = Some(0)),
        Some(BuildError::EmptyStore { store: 0 })
    );
    assert_eq!(refused(&|m| m.stores[0].steps_read = Some(1)), None);
    assert_eq!(
        refused(&|m| m.regions[1].cell_bytes = 0),
        Some(BuildError::EmptyRegion { region: 1 })
    );
    // In place with two states a unit, and in place with pages. If the store is not written in
    // place, two states a unit are right.
    let drafts = |store: usize, cells, in_place| {
        refused(&move |m| {
            m.stores[store] = StoreWire {
                cells,
                in_place,
                ..m.stores[store]
            }
        })
    };
    assert_eq!(
        drafts(1, Some(2), true),
        Some(BuildError::DraftsInPlace { store: 1 })
    );
    assert_eq!(
        drafts(0, None, true),
        Some(BuildError::DraftsInPlace { store: 0 })
    );
    assert_eq!(drafts(1, Some(2), false), None);
}

/// No row a page, and no slot. A class of several rows a request has a pool, with a state and
/// without: whether its rows follow each other is the kernel's to say.
#[test]
fn a_device_without_room_is_refused() {
    let (m, _) = with_a_state();
    let why = |at: &dyn Fn(&mut Placement), m: &TokenModel, class| {
        let mut place = on(vec![1]);
        at(&mut place);
        pool_of(m, &place, &[each(1), class]).err()
    };
    assert_eq!(why(&|_| {}, &m, each(2)), None);
    assert_eq!(
        why(&|p| p.rows_per_page = 0, &m, each(2)),
        Some(BuildError::EmptyPageOrNoSlots)
    );
    assert_eq!(
        why(&|p| p.slots = 0, &m, each(2)),
        Some(BuildError::EmptyPageOrNoSlots)
    );
    let piece = BatchBucketWire {
        requests: 1,
        tokens: 2,
    };
    assert_eq!(why(&|_| {}, &m, piece), None);
    assert_eq!(why(&|_| {}, &two_layers(), piece), None);
}

/// The largest region that plan data can express, and one with one byte, one unit or one page more:
/// for a page, for all pages, for a unit of states, and for all units.
#[test]
fn a_region_past_the_largest_number_is_refused() {
    let most = i64::MAX as u64;
    let (m, _) = with_a_state();
    let at = |pages, rows_per_page| Placement {
        pages: vec![pages],
        rows_per_page,
        ..on(vec![1])
    };
    let with = |region: usize, cell_bytes, place: Placement| {
        let mut m = m.clone();
        m.regions[region].cell_bytes = cell_bytes;
        pool_of(&m, &place, &[each(1)]).map(|p| p.regions[region].unit_bytes)
    };
    let large = |region| Err(BuildError::TooLarge { region });
    assert_eq!(
        (with(1, most, at(1, 1)), with(1, most + 1, at(1, 1))),
        (Ok(most), large(1))
    );
    // 7 divides the largest number.
    assert_eq!(
        (with(1, most / 7, at(7, 1)), with(1, most / 7, at(8, 1))),
        (Ok(most / 7), large(1))
    );
    assert_eq!(
        (with(1, most / 7, at(1, 7)), with(1, most / 7, at(1, 8))),
        (Ok(most), large(1))
    );
    assert_eq!(with(1, u64::MAX, at(1, 2)), large(1));
    // No page at all, and a page past the largest number.
    assert_eq!(
        (with(1, most, at(0, 1)), with(1, most + 1, at(0, 1))),
        (Ok(most), large(1))
    );
    // Three units, for one plan invocation that writes in place.
    assert_eq!(
        (with(2, most / 3, at(1, 1)), with(2, most / 3 + 1, at(1, 1))),
        (Ok(most / 3), large(2))
    );
    // More pages than plan data can express, and more slots, in a model that keeps nothing.
    let mut none = two_layers();
    none.graph
        .nodes
        .iter_mut()
        .flat_map(|n| &mut n.inputs)
        .for_each(|(_, reach)| *reach = Reach::Now);
    (none.stores, none.regions, none.region_of) = (vec![], vec![], vec![]);
    let place = |pages: &[u64], slots| {
        let at = Placement {
            slots,
            pages: pages.to_vec(),
            ..on(vec![1])
        };
        pool_of(&none, &at, &[each(1)]).map(|p| p.regions.len())
    };
    assert_eq!((place(&[], most), place(&[], 1)), (Ok(0), Ok(0)));
    for (pages, slots) in [
        (vec![most + 1], 1),
        (vec![1, most + 1], 1),
        (vec![], most + 1),
    ] {
        assert_eq!(
            place(&pages, slots),
            Err(BuildError::TooMany { pages, slots })
        );
    }
    let recurrent_states = |cells| StoreWire {
        cells: Some(cells),
        steps_read: Some(1),
        in_place: false,
    };
    assert_eq!(
        least_units(&recurrent_states(1), u64::MAX - 2, 1, StepsKept::ONE_STEP),
        Some(u64::MAX)
    );
    assert_eq!(
        (
            least_units(&recurrent_states(1), u64::MAX - 1, 1, StepsKept::ONE_STEP),
            least_units(&recurrent_states(1), 1, u64::MAX, StepsKept::ONE_STEP)
        ),
        (None, None)
    );
    // A rule of 4 steps, 32 requests held, and plan invocations that write 32 states: four for each
    // of 8 requests, or one for each of 32.
    let four = StepsKept {
        width: NonZeroU64::new(4).expect("4"),
        fresh: Some(32),
    };
    assert_eq!(
        (
            least_units(&recurrent_states(1), 32, 8, four),
            least_units(&recurrent_states(1), 32, 32, four)
        ),
        (Some(65), Some(65))
    );
    let in_place = StoreWire {
        in_place: true,
        ..recurrent_states(1)
    };
    assert_eq!(
        (
            least_units(&in_place, 32, 8, four),
            least_units(
                &recurrent_states(1),
                32,
                1,
                StepsKept {
                    fresh: Some(u64::MAX),
                    ..four
                }
            )
        ),
        (Some(33), None)
    );
}

/// A catalog without a kernel, with one list of classes, each as (requests, steps).
fn listed(devices: u64, list: &[(u64, u64)]) -> KernelCatalogWire {
    let classes = list
        .iter()
        .map(|&(rows, steps)| BatchBucketWire {
            requests: rows,
            tokens: steps,
        })
        .collect();
    KernelCatalogWire {
        batch_buckets: vec![BatchBucketListWire {
            devices,
            buckets: classes,
        }],
        ..Default::default()
    }
}

fn of(list: &[(u64, u64)]) -> Result<usize, BuildError> {
    classes(&listed(1, list), "k", 1).map(|c| c.len())
}

#[test]
fn a_list_rises_among_the_classes_of_one_request_count() {
    assert_eq!(of(&[(1, 1)]).ok(), Some(1));
    assert_eq!(of(&[(1, 1), (32, 64)]).ok(), Some(2));
    // A class for one prompt alone after the classes of many requests, or between them.
    assert_eq!(of(&[(1, 1), (32, 64), (32, 512), (1, 384)]).ok(), Some(4));
    assert_eq!(
        of(&[(1, 1), (1, 256), (32, 256), (1, 384), (32, 384)]).ok(),
        Some(5)
    );
}

/// What the refusal names: the class's place in the list, the class, and the earlier one.
fn not_above(list: &[(u64, u64)]) -> (usize, (u64, u64), (u64, u64)) {
    match of(list) {
        Err(BuildError::ClassNotAbove {
            class,
            bucket,
            earlier,
        }) => (
            class,
            (bucket.requests, bucket.tokens),
            (earlier.requests, earlier.tokens),
        ),
        other => panic!("{other:?}"),
    }
}

#[test]
fn a_list_that_falls_or_has_a_class_twice_is_refused_by_the_class() {
    assert_eq!(
        not_above(&[(1, 1), (32, 128), (32, 64)]),
        (2, (32, 64), (32, 128))
    );
    assert_eq!(
        not_above(&[(1, 1), (32, 64), (32, 64)]),
        (2, (32, 64), (32, 64))
    );
    // The two classes do not stand next to each other.
    assert_eq!(
        not_above(&[(1, 1), (32, 128), (1, 256), (32, 64)]),
        (3, (32, 64), (32, 128))
    );
}

#[test]
fn a_list_without_a_place_for_one_live_row_is_refused() {
    for list in [&[][..], &[(0, 0)], &[(0, 8)], &[(4, 0), (0, 8)]] {
        assert!(
            matches!(of(list), Err(BuildError::NoOneTokenClass)),
            "{list:?}"
        );
    }
    // A class need not have one row: the rows after the live one are padding.
    for list in [&[(2, 2)][..], &[(32, 64)], &[(1, 384)]] {
        assert_eq!(of(list).ok(), Some(1), "{list:?}");
    }
}

#[test]
fn a_number_of_devices_without_a_list_is_refused_by_name() {
    let one = listed(1, &[(1, 1)]);
    let why = classes(&one, "cuda:sm_90:132", 2).expect_err("no list for two");
    assert_eq!(
        format!("{why:?}"),
        r#"NoClasses { device_kind: "cuda:sm_90:132", devices: 2 }"#
    );
    assert!(matches!(
        classes(&KernelCatalogWire::default(), "k", 1),
        Err(BuildError::NoClasses { devices: 1, .. })
    ));
    // No device at all is refused before the catalog is asked, even if the catalog lists classes
    // for none.
    let of_none = target(
        &two_layers(),
        &listed(0, &[(1, 1)]),
        &on(vec![]),
        StepsKept::ONE_STEP,
        None,
        &[],
    )
    .err();
    assert_eq!(
        of_none,
        Some(BuildError::OtherCards {
            given: 0,
            serves: vec![]
        })
    );
}

/// Steps without an output occur where a prompt goes in token by token, on one device and on two.
#[test]
fn a_prompt_token_by_token_has_steps_without_an_output() {
    let mut m = two_layers();
    let of = |m: &TokenModel, devices: Vec<u64>, classes: &[(u64, u64)]| {
        let catalog = listed(devices.len() as u64, classes);
        target(m, &catalog, &on(devices), StepsKept::ONE_STEP, None, &[]).map(|t| t.silent_steps)
    };
    let silent = |m: &TokenModel, devices| of(m, devices, &[(1, 1)]);
    assert_eq!(
        (silent(&m, vec![1]), silent(&m, vec![1, 2])),
        (Ok(false), Ok(false))
    );
    m.prompt = PromptForm::OneToken;
    assert_eq!(
        (silent(&m, vec![1]), silent(&m, vec![1, 2])),
        (Ok(true), Ok(true))
    );
    // A model that takes its prompt token by token has such steps even if there is a class for
    // prompt pieces.
    assert_eq!(of(&m, vec![1], &[(1, 1), (2, 2), (2, 8)]), Ok(true));
}

/// **A node may read what is kept in two regions if the second is of another store, or if both hold
/// the parts of one row**: then the same nodes read both. Its own region is that of the first
/// value. Refused, with the node and the value: a region of the same store that another node reads
/// too, a third region, and a node in the region of the second value.
#[test]
fn a_node_may_read_from_two_stores() {
    let m = two_layers();
    let reads =
        |n: &coral_plan_schema::graph::Node| n.inputs.iter().any(|(_, r)| *r == Reach::Prefix);
    let attention = m.graph.nodes.iter().position(reads).expect("an attention");
    let kept: Vec<_> = m.graph.nodes[attention]
        .inputs
        .iter()
        .filter(|(_, r)| *r == Reach::Prefix)
        .map(|(n, _)| *n)
        .collect();
    let [first, second] = kept[..] else {
        panic!("a key and a value")
    };
    // The value of the first layer in a region of its own, in store `store`.
    let apart = |store: u64, change: &dyn Fn(&mut TokenModel)| {
        let mut m = m.clone();
        m.stores.push(StoreWire {
            cells: None,
            steps_read: Some(3),
            in_place: false,
        });
        m.regions.push(RegionWire {
            store,
            cell_bytes: 32,
            has_stated_values: true,
        });
        m.region_of[second.0 as usize] = Some(2);
        change(&mut m);
        pool_of(
            &m,
            &Placement {
                pages: vec![8, 8],
                ..on(vec![1])
            },
            &[each(1)],
        )
        .err()
    };
    let refused = |source: NodeIxWire| {
        Some(BuildError::ReadsAnotherLayer {
            node: attention as u64,
            source: source.0,
        })
    };
    assert_eq!(apart(1, &|_| {}), None);
    assert_eq!(apart(0, &|_| {}), None, "one row in two arrays");
    assert_eq!(
        apart(0, &|m| m.region_of[attention] = Some(2)),
        refused(first),
        "in the second array of its row"
    );
    let other = m.graph.nodes.iter().rposition(reads).expect("another one");
    assert_ne!(other, attention);
    assert_eq!(
        apart(0, &|m| m.graph.nodes[other]
            .inputs
            .push((second, Reach::Prefix))),
        refused(second),
        "a region of the same store that has another reader"
    );
    // A node that reads the second array and nothing else, such as the count of what is kept there.
    let counts = |own: u64| {
        apart(0, &move |m| {
            let op = m.graph.op_index("t/count", &[], Kind::Continuous);
            let inputs = [(second, Reach::Prefix)];
            let count = m.graph.node(op.expect("row"), &inputs, 1).expect("node");
            m.region_of.resize(count.0 as usize, None);
            m.region_of.push(Some(own));
        })
    };
    let node = m.graph.nodes.len() as u64;
    let source = second.0;
    assert_eq!(
        [counts(2), counts(0)],
        [None, Some(BuildError::ReadsAnotherLayer { node, source })],
        "it has the region of what it reads"
    );
    assert_eq!(
        apart(1, &|m| m.region_of[attention] = Some(2)),
        refused(first),
        "in the region of the second"
    );
    // A node that reads a third region: the first layer's attention also reads the second layer's
    // key.
    let third = *m
        .graph
        .nodes_read_over_steps()
        .last()
        .expect("a kept value");
    let more = |region_store: u64| {
        apart(1, &move |m| {
            m.graph.nodes[attention].inputs.push((third, Reach::Prefix));
            m.regions[1].store = region_store;
        })
    };
    assert_eq!([more(0), more(1)], [refused(third), refused(third)]);
}

/// A value whose only reader takes the ends of blocks is kept that way. If another reader takes it
/// at each step, or by blocks of another size, it is refused with its number.
#[test]
fn a_value_is_kept_in_one_way() {
    let mut m = two_layers();
    let kept = m.graph.nodes_read_over_steps()[0];
    let set = |m: &mut TokenModel, to: Reach| {
        let inputs = m.graph.nodes.iter_mut().flat_map(|n| &mut n.inputs);
        inputs
            .filter(|(s, r)| *s == kept && r.reads_many_steps())
            .for_each(|(_, r)| *r = to);
    };
    set(&mut m, Reach::Ends(4));
    assert!(of_model(&m).is_ok());
    let row = m
        .graph
        .op_index("t/read", &[8], Kind::Continuous)
        .expect("a row");
    let region = m.region_of[kept.0 as usize];
    for other in [Reach::Prefix, Reach::Ends(8)] {
        let mut two = m.clone();
        two.graph.node(row, &[(kept, other)], 8).expect("a reader");
        two.region_of.push(region);
        let why = of_model(&two).expect_err("two ways");
        assert!(
            matches!(&why, BuildError::KeptInTwoWays(at) if at.contains(&format!("node {}:", kept.0))),
            "{why:?}"
        );
    }
}
