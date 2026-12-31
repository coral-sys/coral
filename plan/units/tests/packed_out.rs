//! The write of a value kept once in `k` places (`unit_packed_out`): honest writes pass for several
//! `k`, and each lie is refused by its own name. Pages of 16 places, 1,024 pages; up to 12 batch
//! tokens; an i64 slot a token.
use coral_plan_analysis::overlap::answered::Answers;
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_plan_units::page_out::*;
use coral_plan_units::unit_packed_out::*;
use coral_plan_units::unit_pairs::check_keeps_views_apart;
use coral_spec::model::value::WordKindData;

const PLACES: i64 = 16;
const PAGES: i64 = 1_024;
const ELEMS: i64 = 32;
const POSITION_BYTES: i64 = 64;
const PAGE: i64 = 4_096;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn dims(constant: i64, terms: &[(i64, u64)]) -> LinearData {
    lin(
        constant,
        terms.iter().map(|&(k, d)| (k, VarData::Dim(d))).collect(),
    )
}

fn tokens() -> LinearData {
    lin(0, vec![(1, VarData::Param(ParamIx(0)))])
}

fn pages(constant: i64, k: i64) -> LinearData {
    lin(constant, vec![(k, VarData::Param(ParamIx(1)))])
}

/// The slot of the batch token `behind` tokens after the point's.
fn slot_of(behind: i64) -> WordData {
    WordData {
        buffer: BufferIx(1),
        index: dims(behind, &[(1, 0)]),
        kind: WordKindData::I64,
    }
}

fn term(linear: LinearData, k: i64) -> AffineData {
    AffineData {
        linear,
        words: vec![(k, slot_of(0))],
    }
}

fn free(linear: LinearData) -> AffineData {
    AffineData {
        linear,
        words: vec![],
    }
}

fn stored() -> AffineData {
    term(lin(0, vec![]), 1)
}

/// A unit that computes a value and keeps it once in `k` places, `r` cached positions a page.
struct Unit {
    k: ContractData,
    b: BindingData,
    f: FrameData,
}

fn least(low: i64) -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![tokens()],
        guards: vec![],
        conclusion: term(lin(low, vec![]), 1),
    }
}

fn below() -> AssertData {
    AssertData::AllHold {
        rank: 1,
        bounds: vec![tokens()],
        guards: vec![stored()],
        conclusion: term(pages(-1, PLACES), -1),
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

/// The view that reads the slot of every batch token.
fn slots_view(tokens: LinearData) -> ViewData {
    let one = || lin(1, vec![]);
    let cell = CellData {
        buffer: BufferIx(1),
        offset: free(dims(0, &[(8, 0)])),
        width: 8,
    };
    ViewData {
        rank: 3,
        bounds: vec![tokens, one(), one()],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn view(k: i64, r: i64) -> ViewData {
    let cell = || CellData {
        buffer: BufferIx(0),
        offset: free(dims(128, &[(PAGE, 4), (POSITION_BYTES, 5), (2, 2)])),
        width: 2,
    };
    ViewData {
        rank: 6,
        bounds: vec![
            tokens(),
            lin(1, vec![]),
            lin(ELEMS, vec![]),
            pages(1, r),
            pages(0, 1),
            lin(r, vec![]),
        ],
        guards: vec![
            stored(),
            term(dims(1, &[(-k, 3)]), 1),
            term(dims(k, &[(-k, 3)]), 1),
            term(dims(-1, &[(k, 3)]), -1),
            free(dims(1, &[(r, 4), (1, 5), (-1, 3)])),
            free(dims(-1, &[(1, 3), (-r, 4), (-1, 5)])),
        ],
        cells: vec![cell()],
        write_units: vec![cell()],
        codec: 0,
        lane: lin(0, vec![]),
    }
}

fn unit(k: i64, r: i64) -> Unit {
    let v = view(k, r);
    let pin = || {
        Some(PinData {
            guards: v.guards[2..4].to_vec(),
            count: v.bounds[3].clone(),
        })
    };
    let live = v.guards[..2].to_vec();
    let event = EventData {
        launches: vec![],
        preds: vec![],
        reads: vec![slots_view(tokens())],
        writes: vec![v.clone()],
        int_pre: vec![below(), least(0), distinct()],
        int_post: vec![],
    };
    let zero = || free(lin(0, vec![]));
    let name = TargetData {
        node: NodeIdData {
            base: NodeIx(0),
            sub: 0,
        },
        group: free(lin(-2, vec![])),
        index: free(dims(0, &[(1, 0)])),
        element: free(dims(0, &[(1, 2)])),
        pin: pin(),
    };
    let alloc = |bytes: i64| AllocData {
        device: 0,
        tiles: vec![lin(bytes, vec![])],
    };
    let buf = |alloc: u64| BufferData {
        alloc,
        first: 0,
        count: 1,
    };
    Unit {
        k: ContractData {
            events: vec![event],
            items: free(tokens()),
            inputs: vec![],
            body: vec![],
            outputs: vec![OutputData {
                view: v.clone(),
                source: OperandData::Body(0),
                live,
                pin: pin(),
            }],
        },
        b: BindingData {
            item_group: zero(),
            item_index: zero(),
            body_nodes: vec![],
            inputs: vec![],
            outputs: vec![name],
        },
        f: FrameData {
            params: vec![(1, 12), (PAGES, PAGES)],
            allocs: vec![alloc(PAGES * PAGE), alloc(96)],
            buffers: vec![buf(0), buf(1)],
        },
    }
}

fn check(u: &Unit) -> Result<(), &'static str> {
    check_unit_packed_out(
        &u.f,
        &u.k,
        &u.b,
        0,
        ELEMS as u64,
        &u.k.events[0].int_pre,
        &mut 0,
    )
}

/// The unit with `k = 4` after a change.
fn four(change: impl Fn(&mut Unit)) -> Result<(), &'static str> {
    let mut u = unit(4, 4);
    change(&mut u);
    check(&u)
}

/// Changes one guard of the view, and the output's live term or the pins that stand for it.
fn guard(u: &mut Unit, g: usize, a: AffineData) {
    let o = &mut u.k.outputs[0];
    if g < 2 {
        o.live[g] = a.clone();
    } else if g < 4 {
        for p in [&mut o.pin, &mut u.b.outputs[0].pin].into_iter().flatten() {
            p.guards[g - 2] = a.clone();
        }
    }
    o.view.guards[g] = a;
}

#[test]
fn an_honest_write_passes_for_every_k_that_divides_the_page() {
    for (k, r) in [(2, 8), (4, 4), (8, 2), (16, 1)] {
        assert_eq!(check(&unit(k, r)), Ok(()), "k = {k}");
    }
    // The table may give a padded token the slot -1.
    assert_eq!(four(|u| u.k.events[0].int_pre[1] = least(1)), Ok(()));
}

#[test]
fn a_k_that_does_not_divide_the_page_is_refused() {
    for (k, r) in [(3, 5), (3, 6), (5, 3), (6, 2), (32, 1)] {
        assert_eq!(check(&unit(k, r)), Err(SLOT_RANGE), "k = {k}");
    }
}

#[test]
fn a_value_of_each_place_has_the_paged_writes_view() {
    assert_eq!(check(&unit(1, 16)), Err(PACKED_ONE));
}

#[test]
fn a_token_that_ends_no_block_does_not_store() {
    // One place early: `slot + 2 - 4 z`.
    assert_eq!(
        four(|u| guard(u, 1, term(dims(2, &[(-4, 3)]), 1))),
        Err(PACKED_LIVE)
    );
    // The second live term says nothing, or is not in the output's list.
    assert_eq!(four(|u| guard(u, 1, stored())), Err(PACKED_LIVE));
    assert_eq!(four(|u| u.k.outputs[0].live.truncate(1)), Err(PACKED_LIVE));
}

#[test]
fn a_padded_token_does_not_store() {
    // The slot -1 has the quotient 0, whose block ends at -1: `slot + 1 >= 0` lets it through.
    assert_eq!(
        four(|u| guard(u, 0, term(lin(1, vec![]), 1))),
        Err(PACKED_LIVE)
    );
    // A slot below -1 has no value of the pin.
    assert_eq!(
        four(|u| u.k.events[0].int_pre[1] = least(2)),
        Err(PACKED_LEAST)
    );
    assert_eq!(
        four(|u| drop(u.k.events[0].int_pre.remove(1))),
        Err(PACKED_LEAST)
    );
}

#[test]
fn the_slot_of_a_neighbour_is_refused() {
    let next = |a: &AffineData| AffineData {
        words: vec![(a.words[0].0, slot_of(1))],
        ..a.clone()
    };
    for (g, why) in [(1, PACKED_LIVE), (2, PACKED_PIN), (3, PACKED_PIN)] {
        assert_eq!(
            four(|u| {
                let a = next(&u.k.outputs[0].view.guards[g]);
                guard(u, g, a);
            }),
            Err(why),
            "guard {g}"
        );
    }
    // All of them the neighbour's: the facts are of the token's own.
    let all = four(|u| {
        for g in 0..4 {
            let a = next(&u.k.outputs[0].view.guards[g]);
            guard(u, g, a);
        }
    });
    assert_eq!(all, Err(PACKED_LEAST));
}

#[test]
fn two_tokens_with_one_slot_are_refused() {
    assert_eq!(
        four(|u| drop(u.k.events[0].int_pre.remove(2))),
        Err(SLOT_TWICE)
    );
    assert_eq!(
        four(|u| drop(u.k.events[0].int_pre.remove(0))),
        Err(SLOT_RANGE)
    );
}

#[test]
fn another_cached_position_of_the_page_is_refused() {
    // The packed position behind: `z - r q - position`.
    assert_eq!(
        four(|u| guard(u, 5, free(dims(0, &[(1, 3), (-4, 4), (-1, 5)])))),
        Err(PACKED_PLACE)
    );
    assert_eq!(
        four(|u| guard(u, 4, free(dims(2, &[(4, 4), (1, 5), (-1, 3)])))),
        Err(PACKED_PLACE)
    );
}

#[test]
fn a_pin_that_is_not_the_quotient_is_refused() {
    assert_eq!(four(|u| u.b.outputs[0].pin = None), Err(PACKED_PIN));
    assert_eq!(
        four(|u| u.k.outputs[0]
            .pin
            .iter_mut()
            .for_each(|p| p.count = pages(0, 4))),
        Err(PACKED_PIN)
    );
    // Two quotients fit: `slot + 5 - 4 z`.
    assert_eq!(
        four(|u| guard(u, 2, term(dims(5, &[(-4, 3)]), 1))),
        Err(PACKED_PIN)
    );
    // The range leaves out the pool's last cached position.
    assert_eq!(
        four(|u| u.k.outputs[0].view.bounds[3] = pages(0, 4)),
        Err(PACKED_SHAPE)
    );
}

#[test]
fn the_slots_that_the_pin_loads_are_declared() {
    assert_eq!(four(|u| u.k.events[0].reads.clear()), Err(PACKED_DECLARED));
    let one = || lin(1, vec![]);
    assert_eq!(
        four(|u| u.k.events[0].reads = vec![slots_view(one())]),
        Err(PACKED_DECLARED)
    );
}

#[test]
fn a_wrong_unit_is_refused_by_name() {
    assert_eq!(
        four(|u| u.b.outputs[0].index.words.push((1, slot_of(0)))),
        Err(PACKED_NAME)
    );
    assert_eq!(
        four(|u| u.k.outputs[0].source = OperandData::Input(0)),
        Err(PACKED_MEMBERS)
    );
    assert_eq!(four(|u| u.f.params[1] = (0, PAGES)), Err(NO_PAGE));
    assert_eq!(
        four(|u| u.f.allocs[0].tiles[0].constant -= PAGE),
        Err(LEAVES)
    );
    // The unit writes the slot table.
    let table = |u: &mut Unit| {
        let v = slots_view(tokens());
        u.k.events[0].writes.push(ViewData {
            cells: vec![],
            write_units: v.cells.clone(),
            ..v
        });
    };
    assert_eq!(four(table), Err(TABLE));
    // The graph's value has one element more; a lane by a parameter that the plan has not.
    let u = unit(4, 16);
    let longer = check_unit_packed_out(
        &u.f,
        &u.k,
        &u.b,
        0,
        ELEMS as u64 + 1,
        &u.k.events[0].int_pre,
        &mut 0,
    );
    assert_eq!(longer, Err(LENGTH));
    let lane = |u: &mut Unit| {
        u.k.outputs[0].view.lane = LinearData {
            constant: 0,
            terms: vec![(1, VarData::Param(ParamIx(9)))],
            stride_terms: vec![],
        };
    };
    assert_eq!(four(lane), Err(LANE));
    // Cached positions closer than their elements need, and a last one that leaves the page.
    let place = |u: &mut Unit, base: i64, stride: i64| {
        let v = &mut u.k.outputs[0].view;
        for c in v.cells.iter_mut().chain(v.write_units.iter_mut()) {
            c.offset = free(dims(base, &[(PAGE, 4), (stride, 5), (2, 2)]));
        }
    };
    assert_eq!(four(|u| place(u, 128, POSITION_BYTES - 2)), Err(ROOM));
    assert_eq!(
        four(|u| place(u, PAGE - 4 * POSITION_BYTES, POSITION_BYTES)),
        Ok(())
    );
    assert_eq!(
        four(|u| place(u, PAGE - 4 * POSITION_BYTES + 2, POSITION_BYTES)),
        Err(ROOM)
    );
}

/// Where a value stands in a page: its first byte, the bytes of a cached position, the elements of
/// one and the bytes of one.
type Place = (i64, i64, i64, i64);

/// The write of a value at `at`, in pages of `page` bytes with `r` cached positions, each for `k`
/// places.
fn placed(k: i64, r: i64, page: i64, at: Place) -> ViewData {
    let mut v = view(k, r);
    let cell = || CellData {
        buffer: BufferIx(0),
        offset: free(dims(at.0, &[(page, 4), (at.1, 5), (at.3, 2)])),
        width: at.3 as u64,
    };
    v.bounds[2] = lin(at.2, vec![]);
    (v.cells, v.write_units) = (vec![cell()], vec![cell()]);
    v
}

/// Two outputs of one launch, by the overlap rule alone: no fact helps it.
fn views_apart(a: &ViewData, b: &ViewData) -> bool {
    check_keeps_views_apart(
        &vec![(0, 2_048), (0, PAGES)],
        &vec![],
        a,
        b,
        &mut Answers::new(),
        &mut 0,
    )
}

/// One launch stores three values of an entry into one page: 448 codes of one byte, 64 numbers of
/// two bytes after them in each cached position, and after all of them 7 scales of one byte, 8
/// bytes a token. With 32 cached positions a page and with one. No two of them meet, in whichever
/// order they are asked, and each one that is moved into another is refused.
#[test]
fn three_values_of_one_launch_share_a_page() {
    for (k, r, page) in [(4, 32, 18_688), (128, 1, 592)] {
        let (codes, floats, scales) = ((0, 576, 448, 1), (448, 576, 64, 2), (576 * r, 8, 7, 1));
        let share = |a: Place, b: Place| {
            let (a, b) = (placed(k, r, page, a), placed(k, r, page, b));
            assert_eq!(views_apart(&a, &b), views_apart(&b, &a));
            views_apart(&a, &b)
        };
        assert!(
            share(codes, floats) && share(codes, scales) && share(floats, scales),
            "{r} cached positions"
        );
        // Each value moved by a byte into the next one: the codes, the numbers both ways, and the
        // scales.
        assert!(!share((1, 576, 448, 1), floats) && !share(codes, (447, 576, 64, 2)));
        assert!(!share((449, 576, 64, 2), scales) && !share(floats, (576 * r - 1, 8, 7, 1)));
        // One element more: a code, and a number.
        assert!(!share((0, 576, 449, 1), floats) && !share((448, 576, 65, 2), scales));
        // One place twice, and the scales after the page's end.
        assert!(!share(codes, codes) && !share(codes, (page - 8 * r + 2, 8, 7, 1)));
        // Twice as wide, the codes reach over the numbers.
        assert!(!share((0, 576, 448, 2), floats));
    }
    // Pages of two sizes, and another pool.
    let codes = placed(4, 32, 18_688, (0, 576, 448, 1));
    assert!(!views_apart(
        &codes,
        &placed(4, 32, 18_704, (448, 576, 64, 2))
    ));
    let mut other = placed(4, 32, 18_688, (448, 576, 64, 2));
    other.write_units[0].buffer = BufferIx(1);
    assert!(!views_apart(&codes, &other));
    // A value of every place beside one of each four: 128 cached positions of 8 bytes after the 32.
    let mut each = placed(4, 128, 18_688 + 1_024, (18_688, 8, 7, 1));
    each.bounds.remove(3);
    for c in each.cells.iter_mut().chain(&mut each.write_units) {
        c.offset = free(dims(18_688, &[(18_688 + 1_024, 3), (8, 4), (1, 2)]));
    }
    each.rank = 5;
    assert!(views_apart(
        &placed(4, 32, 18_688 + 1_024, (0, 576, 448, 1)),
        &each
    ));
}

/// A kernel that counts the elements last, and names the page's stride last: its numbers lie apart
/// from the codes, and one byte earlier they do not.
#[test]
fn a_view_with_its_coordinates_in_another_order_shares_a_page() {
    let codes = placed(4, 32, 18_688, (0, 576, 448, 1));
    let floats = |base: i64| {
        let mut v = placed(4, 32, 18_688, (base, 576, 64, 2));
        v.bounds.swap(2, 5);
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            c.offset = free(dims(base, &[(2, 5), (576, 2), (18_688, 4)]));
        }
        v
    };
    assert!(views_apart(&codes, &floats(448)) && views_apart(&floats(448), &codes));
    assert!(!views_apart(&codes, &floats(447)) && !views_apart(&floats(447), &codes));
}
