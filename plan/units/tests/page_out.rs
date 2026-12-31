//! A row of a page, stored by the one form of an output (`one_output`): the served keys and values
//! pass, and each wrong write is refused for its own cause.
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::*;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_analysis::overlap::answered::Answers;
use coral_plan_units::unit::StartAnswers;
use coral_plan_units::one_output::*;
use coral_plan_units::port_points::UnitAsked;
use coral_plan_units::unit_pairs::check_keeps_views_apart;
use coral_plan_units::one_output::NOT_SHOWN;
use coral_spec::model::value::WordKindData;

/// Two outputs of one launch, by the overlap rule alone: no fact helps it.
fn views_apart(a: &ViewData, b: &ViewData) -> bool {
    check_keeps_views_apart(&frame().params, &vec![], a, b, &mut Answers::new(), &mut 0)
}

/// A layer's part of the 1-GPU pool of the served Llama 3.1 8B plan: 16 positions a page, 1,024
/// bf16 a cached position, the layer's keys and then its values in a page of 64 KiB, 21,056 pages.
/// `base` is the first byte of the keys or the values.
const PER_PAGE: i64 = 16;
const ELEMS: i64 = 1024;
const POSITION_BYTES: i64 = 2048;
const PAGE: i64 = 65_536;
const PAGES: i64 = 21_056;
const VALUES: i64 = 32_768;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn slot(k: i64) -> (i64, WordData) {
    (
        k,
        WordData {
            buffer: BufferIx(1),
            index: lin(0, vec![(1, VarData::Dim(0))]),
            kind: WordKindData::I64,
        },
    )
}

fn term(linear: LinearData, k: i64) -> AffineData {
    AffineData {
        linear,
        words: vec![slot(k)],
    }
}

fn stored() -> AffineData {
    term(lin(0, vec![]), 1)
}

fn tokens() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(0)))])
}

fn output(base: i64, position: i64) -> OutputData {
    output_at(Place {
        base,
        position_bytes: position,
        elems: ELEMS,
        page: PAGE,
        positions: PER_PAGE,
    })
}

/// Where a value of `elems` bf16 lies in a page of `page` bytes with `positions` cached positions.
#[derive(Clone, Copy)]
struct Place {
    base: i64,
    position_bytes: i64,
    elems: i64,
    page: i64,
    positions: i64,
}

/// DeepSeek-V2-Lite's page: 16 cached positions of 1,152 bytes, 512 numbers of the latent and after
/// them 64 of the turned key.
const LATENT: Place = Place {
    base: 0,
    position_bytes: 1_152,
    elems: 512,
    page: 18_432,
    positions: 16,
};
const KEY: Place = Place {
    base: 1_024,
    elems: 64,
    ..LATENT
};

fn output_at(p: Place) -> OutputData {
    let cell = || CellData {
        buffer: BufferIx(0),
        offset: AffineData {
            linear: lin(
                p.base,
                vec![
                    (p.page, VarData::Dim(3)),
                    (p.position_bytes, VarData::Dim(4)),
                    (2, VarData::Dim(2)),
                ],
            ),
            words: vec![],
        },
        width: 2,
    };
    let split = |s: i64| {
        term(
            lin(
                0,
                vec![(-s * p.positions, VarData::Dim(3)), (-s, VarData::Dim(4))],
            ),
            s,
        )
    };
    let view = ViewData {
        rank: 5,
        bounds: vec![
            tokens(),
            lin(1, vec![]),
            lin(p.elems, vec![]),
            pages(0, 1),
            lin(p.positions, vec![]),
        ],
        guards: vec![stored(), split(-1), split(1)],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    };
    OutputData {
        view,
        source: OperandData::Body(0),
        live: vec![stored()],
        pin: None,
    }
}

/// `constant + k * pages`, the pool's page count a parameter.
fn pages(constant: i64, k: i64) -> LinearData {
    lin(constant, vec![(k, VarData::Param(ParamIx(1)))])
}

fn below(room: LinearData) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![tokens()],
        guards: vec![stored()],
        conclusion: term(room, -1),
    }
}

fn distinct() -> AssertData {
    AssertData::Distinct {
        rank: 1,
        bounds: vec![tokens()],
        guards: vec![stored()],
        value: stored(),
    }
}

fn event(writes: Vec<ViewData>, int_pre: Vec<AssertData>) -> EventData {
    EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![],
        writes,
        int_pre,
        int_post: vec![],
    }
}

/// Up to 12 tokens; the pool and the slot table are two allocations.
fn frame() -> FrameData {
    let alloc = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    let buf = |alloc: u64| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    FrameData {
        params: vec![(1, 12), (PAGES, PAGES)],
        allocs: vec![alloc(PAGES * PAGE), alloc(96)],
        buffers: vec![buf(0), buf(1)],
    }
}

fn number(constant: i64) -> AffineData {
    AffineData {
        linear: lin(constant, vec![]),
        words: vec![],
    }
}

/// A unit that stores one body value in `o`, by one event, with a name that loads nothing.
fn unit(
    o: &OutputData,
    writes: Vec<ViewData>,
    int_pre: Vec<AssertData>,
) -> (ContractData, BindingData) {
    let k = ContractData {
        events: vec![event(writes, int_pre)],
        items: AffineData {
            linear: tokens(),
            words: vec![],
        },
        inputs: vec![],
        body: vec![],
        outputs: vec![o.clone()],
    };
    let name = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: number(0),
        index: number(0),
        element: number(0),
        pin: None,
    };
    let b = BindingData {
        item_group: number(0),
        item_index: number(0),
        body_nodes: vec![],
        inputs: vec![],
        outputs: vec![name],
    };
    (k, b)
}

/// The check of output 0, whose values have `len` elements and which has `members` members an item.
fn asked(
    f: &FrameData,
    u: &(ContractData, BindingData),
    len: i64,
    members: i64,
) -> Result<(), &'static str> {
    let mut before = StartAnswers::new();
    let h = before.points.given(&f.params, &u.0.events[0].int_pre);
    let of = number(members);
    check_out_exact(
        f,
        &u.0,
        &u.1,
        (0, &of, len as u64),
        &mut UnitAsked::new(h),
        &mut before,
        &mut 0,
    )
}

fn check(
    o: &OutputData,
    writes: Vec<ViewData>,
    int_pre: Vec<AssertData>,
) -> Result<(), &'static str> {
    asked(&frame(), &unit(o, writes, int_pre), ELEMS, 1)
}

fn facts() -> Vec<AssertData> {
    vec![below(pages(-1, PER_PAGE)), distinct()]
}

#[test]
fn the_served_write_passes() {
    for base in [0, VALUES] {
        assert_eq!(
            check(
                &output(base, POSITION_BYTES),
                vec![
                    output(0, POSITION_BYTES).view,
                    output(VALUES, POSITION_BYTES).view
                ],
                facts()
            ),
            Ok(())
        );
    }
    assert!(views_apart(
        &output(0, POSITION_BYTES).view,
        &output(VALUES, POSITION_BYTES).view
    ));
    assert!(views_apart(
        &output(VALUES, POSITION_BYTES).view,
        &output(0, POSITION_BYTES).view
    ));
}

#[test]
fn a_wrong_write_is_refused_by_name() {
    let writes = || vec![output(0, POSITION_BYTES).view];
    let served = || output(0, POSITION_BYTES);
    // Cached positions two bytes closer than their elements need.
    assert_eq!(
        check(
            &output(0, POSITION_BYTES - 2),
            vec![output(0, POSITION_BYTES - 2).view],
            facts()
        ),
        Err(ELEMENTS_MEET)
    );
    // The values' cached positions would leave the page, and in the last one the pool.
    assert_eq!(
        check(
            &output(PAGE - VALUES + 2, POSITION_BYTES),
            writes(),
            facts()
        ),
        Err(OUT_OFFSET)
    );
    // One fact missing, and a bound that lets a slot fall in the page after the last.
    assert_eq!(check(&served(), writes(), vec![distinct()]), Err(NOT_SHOWN));
    assert_eq!(
        check(
            &served(),
            writes(),
            vec![below(pages(0, PER_PAGE)), distinct()]
        ),
        Err(NOT_SHOWN)
    );
    assert_eq!(
        check(&served(), writes(), vec![below(pages(-1, PER_PAGE))]),
        Err(ELEMENTS_MEET)
    );
    // The live term is missing, the output has a pin, the page is not tied to the slot.
    assert_eq!(
        check(
            &OutputData {
                live: vec![],
                ..served()
            },
            writes(),
            facts()
        ),
        Err(NOT_SHOWN)
    );
    let pin = PinData {
        guards: vec![],
        count: lin(1, vec![]),
    };
    assert_eq!(
        check(
            &OutputData {
                pin: Some(pin),
                ..served()
            },
            writes(),
            facts()
        ),
        Err(PIN_NOT_THE_VIEWS)
    );
    let mut free = served();
    free.view.guards[1] = stored();
    assert_eq!(check(&free, writes(), facts()), Err(NOT_SHOWN));
    let mut lane = served();
    lane.view.lane = lin(0, vec![(1, VarData::Param(ParamIx(7)))]);
    assert_eq!(check(&lane, writes(), facts()), Err(OUT_OFFSET));
}

/// The served unit, after `change`.
fn changed(
    change: impl FnOnce(&mut FrameData, &mut ContractData, &mut BindingData),
) -> Result<(), &'static str> {
    let o = output(0, POSITION_BYTES);
    let (mut f, mut u) = (frame(), unit(&o, vec![o.view.clone()], facts()));
    change(&mut f, &mut u.0, &mut u.1);
    asked(&f, &u, ELEMS, 1)
}

#[test]
fn a_wrong_unit_is_refused_by_name() {
    assert_eq!(changed(|_, _, _| ()), Ok(()));
    let served = || {
        let o = output(0, POSITION_BYTES);
        unit(&o, vec![o.view.clone()], facts())
    };
    assert_eq!(asked(&frame(), &served(), ELEMS - 1, 1), Err(OUT_LENGTH));
    // Two members an item, and points for one.
    assert_eq!(asked(&frame(), &served(), ELEMS, 2), Err(NOT_SHOWN));
    assert_eq!(
        changed(|_, k, _| k.items.words.push(slot(1))),
        Err(OUT_WORD_WRITTEN)
    );
    // A pool one page short.
    assert_eq!(
        changed(|f, _, _| f.allocs[0].tiles[0].constant = (PAGES - 1) * PAGE),
        Err(OUT_OFFSET)
    );
    // A pin in the name alone, and a name that loads a word behind its table.
    let pin = || PinData {
        guards: vec![],
        count: tokens(),
    };
    assert_eq!(
        changed(|_, _, b| b.outputs[0].pin = Some(pin())),
        Err(PIN_NOT_THE_VIEWS)
    );
    let behind = || {
        let mut w = slot(1);
        w.1.index = tokens();
        w
    };
    assert_eq!(
        changed(|_, _, b| b.outputs[0].index.words.push(behind())),
        Err(OUT_WORD_WRITTEN)
    );
    // The table's own entry of the row is a word like the view's.
    assert_eq!(
        changed(|_, _, b| b.outputs[0].index.words.push(slot(1))),
        Ok(())
    );
}

/// Where the pool may have no page no row is stored: a stored row has a slot of the pool, by the
/// facts.
#[test]
fn a_pool_that_may_be_empty_stores_nothing() {
    assert_eq!(changed(|f, _, _| f.params[1] = (0, PAGES)), Ok(()));
}

/// A write of the slot table itself.
fn table_write() -> ViewData {
    let offset = AffineData {
        linear: lin(0, vec![(8, VarData::Dim(0))]),
        words: vec![],
    };
    let cell = CellData {
        buffer: BufferIx(1),
        offset,
        width: 8,
    };
    ViewData {
        rank: 3,
        bounds: vec![tokens(), lin(1, vec![]), lin(1, vec![])],
        guards: vec![],
        cells: vec![],
        write_units: vec![cell],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

#[test]
fn a_unit_that_writes_its_slot_table_is_refused() {
    assert_eq!(
        check(
            &output(0, POSITION_BYTES),
            vec![output(0, POSITION_BYTES).view, table_write()],
            facts()
        ),
        Err(OUT_WORD_WRITTEN)
    );
}

#[test]
fn the_cost_is_linear_in_the_units_writes() {
    let cost = |n: usize| {
        let o = output(0, POSITION_BYTES);
        let writes = (0..n).map(|_| o.view.clone()).collect();
        let (k, b) = unit(&o, writes, facts());
        let mut steps = 0;
        let (f, one, mut before) = (frame(), number(1), StartAnswers::new());
        let h = before.points.given(&f.params, &k.events[0].int_pre);
        let of = (0, &one, ELEMS as u64);
        let r = check_out_exact(
            &f,
            &k,
            &b,
            of,
            &mut UnitAsked::new(h),
            &mut before,
            &mut steps,
        );
        assert_eq!(r, Ok(()));
        steps
    };
    let (one, ten, hundred) = (cost(1), cost(10), cost(100));
    assert_eq!(hundred - ten, 10 * (ten - one));
}

#[test]
fn cached_positions_that_share_bytes_of_a_page_are_refused() {
    // Keys end at byte 32,768; values that start two bytes earlier meet them.
    assert!(!views_apart(
        &output(0, POSITION_BYTES).view,
        &output(VALUES - 2, POSITION_BYTES).view
    ));
    assert!(!views_apart(
        &output(0, POSITION_BYTES).view,
        &output(0, POSITION_BYTES).view
    ));
}

fn check_at(p: Place) -> Result<(), &'static str> {
    let o = output_at(p);
    asked(
        &frame(),
        &unit(&o, vec![o.view.clone()], facts()),
        p.elems,
        1,
    )
}

fn share(a: Place, b: Place) -> bool {
    let (x, y) = (output_at(a), output_at(b));
    let one_way = views_apart(&x.view, &y.view);
    assert_eq!(one_way, views_apart(&y.view, &x.view));
    one_way
}

#[test]
fn two_values_side_by_side_in_each_cached_position_pass() {
    assert_eq!((check_at(LATENT), check_at(KEY)), (Ok(()), Ok(())));
    assert!(share(LATENT, KEY));
}

/// Each value has its own number of cached positions a page. With fewer cached positions of keys
/// than of latents the two still lie apart; with one cached position more they do not. After the
/// latents' last cached position there is room for a value kept once a page, and none before it.
#[test]
fn two_values_with_another_number_of_cached_positions_share_a_page() {
    assert!(share(
        LATENT,
        Place {
            positions: 15,
            ..KEY
        }
    ));
    let one_more = Place {
        positions: 17,
        ..KEY
    };
    assert!(share(LATENT, one_more));
    assert!(!share(
        LATENT,
        Place {
            page: LATENT.page + 2,
            ..one_more
        }
    ));
    let once = |base| Place {
        base,
        elems: 64,
        positions: 1,
        ..LATENT
    };
    assert!(share(LATENT, once(18_304)));
    assert!(!share(LATENT, once(18_302)));
}

#[test]
fn two_values_side_by_side_that_meet_are_refused() {
    // The key's last cached position ends at the page's last byte: one element later its rows still
    // miss each other, and one meets the latent of the page behind; with one cached position more
    // two of its own rows meet.
    assert_eq!(
        check_at(Place {
            base: KEY.base + 2,
            ..KEY
        }),
        Ok(())
    );
    assert!(!share(
        LATENT,
        Place {
            base: KEY.base + 2,
            ..KEY
        }
    ));
    assert_eq!(
        check_at(Place {
            positions: 17,
            ..KEY
        }),
        Err(ELEMENTS_MEET)
    );
    // The key starts one element early, in the latent's cached position.
    assert!(!share(
        LATENT,
        Place {
            base: KEY.base - 2,
            ..KEY
        }
    ));
    // Cached positions one element too close: a key ends in the next cached position's latent.
    assert!(!share(
        Place {
            position_bytes: 1_150,
            ..LATENT
        },
        Place {
            position_bytes: 1_150,
            ..KEY
        }
    ));
    // Two strides, and pages of two sizes.
    assert!(!share(
        LATENT,
        Place {
            position_bytes: 1_150,
            ..KEY
        }
    ));
    assert!(!share(
        LATENT,
        Place {
            page: 18_434,
            ..KEY
        }
    ));
}
