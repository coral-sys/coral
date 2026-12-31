//! The kinds of stored entry fact that a session has a source for (`check_entry_kinds`): one plan
//! with one fact, of each kind in turn, and each made of no kind by the one change that takes its
//! kind away. The library is one that keeps state of Coral's own kinds (`StdStores`), but where a
//! test says otherwise.
#![allow(
    clippy::result_large_err,
    reason = "the checks return the crate's Refusal, as lib.rs allows"
)]
use coral_graph_ir::data::*;
use coral_plan_ir::data::*;
use coral_graph_ir::ids::*;
use coral_plan_ir::ids::*;
use coral_graph_ir::plugin::list::{Cons, Named};
use coral_plan_ir::refusal::*;
use coral_plan_units::key_forms::{EdgeCount, KeyParts};
use coral_plan_dataflow::entry_kinds::*;
use coral_plan_dataflow::kept_picks::{check_kept_picks, CAUSE_PICKS_FORM};
use coral_plan_dataflow::kept_states::KeptStates;
use coral_plan_dataflow::std_stores::{KeptPages, KeptPicks, KeptBufferParts, StdStores};
use coral_plan_dataflow::stores::StoreList;
use coral_spec::model::value::WordKindData;

/// The nodes, each of its own kind, and the buffers.
const WORD: u64 = 0;
const WEIGHT: u64 = 1;
const STATE: u64 = 2;
const ON_HOST: u64 = 0;
const ON_DEVICE: u64 = 1;

fn lin(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn plain(l: LinearData) -> AffineData {
    AffineData {
        linear: l,
        words: vec![],
    }
}

/// Eight numbers of `node` at `4 x + at` of `buffer`, under the key `(group, 0)`.
fn fact(node: u64, buffer: u64, group: i64, mut at: AffineData) -> AssertData {
    at.linear.terms.push((4, VarData::Dim(0)));
    AssertData::Stores {
        view: ViewData {
            rank: 1,
            bounds: vec![lin(8, vec![])],
            guards: vec![],
            cells: vec![CellData {
                buffer: BufferIx(buffer),
                offset: at,
                width: 4,
            }],
            write_units: vec![],
            codec: 0,
            lane: lin(0, vec![]),
        },
        target: TargetData {
            node: NodeIdData {
                base: NodeIx(node),
                sub: 0,
            },
            group: plain(lin(group, vec![])),
            index: plain(lin(0, vec![])),
            element: plain(lin(0, vec![(1, VarData::Dim(0))])),
            pin: None,
        },
    }
}

/// `a`, with coordinate 0 for its key's index: entry `i` of a buffer names step `i` of the group.
fn by_entry(mut a: AssertData) -> AssertData {
    if let AssertData::Stores { target, .. } = &mut a {
        target.index = plain(lin(0, vec![(1, VarData::Dim(0))]));
    }
    a
}

/// The check of a plan that computes and whose second entry fact is `a`; the first is a request's
/// word.
fn check(a: AssertData) -> Result<(), Refusal> {
    check_in(vec![computing()], vec![fact(WORD, ON_HOST, -2, start()), a])
}

/// A unit that computes a node of the graph; nothing else of it is read.
fn computing() -> UnitData {
    let state = || NodeIdData {
        base: NodeIx(STATE),
        sub: 0,
    };
    UnitData {
        contract: ContractIx(0),
        binding: BindingData {
            body_nodes: vec![state()],
            item_group: plain(lin(-2, vec![])),
            item_index: plain(lin(0, vec![])),
            inputs: vec![],
            outputs: vec![],
        },
        stream: StreamIx(0),
        waits: vec![],
        int_srcs: vec![],
    }
}

/// The check of a plan with these units and entry facts.
fn check_in(units: Vec<UnitData>, entry: Vec<AssertData>) -> Result<(), Refusal> {
    check_with::<StdStores>(units, entry)
}

/// The same with the kinds of a library's own.
fn check_with<S: StoreList>(units: Vec<UnitData>, entry: Vec<AssertData>) -> Result<(), Refusal> {
    check_entry_kinds::<S>(&deployment(units, entry), &mut 0)
}

fn deployment(units: Vec<UnitData>, entry: Vec<AssertData>) -> DeploymentData {
    let alloc = |device| AllocData {
        device,
        tiles: vec![lin(1024, vec![])],
    };
    let plan = PlanData {
        units,
        streams: 1,
        entry,
        exit: vec![],
        exit_srcs: vec![],
        frame: FrameData {
            params: vec![(0, 2)],
            allocs: vec![alloc(0), alloc(1)],
            buffers: (0..2)
                .map(|alloc| BufferData {
                    alloc,
                    first: 0,
                    count: 1,
                })
                .collect(),
        },
        captured: None,
        hints: vec![],
    };
    let kinds = vec![
        OpKindData::ClientInput,
        OpKindData::Weight,
        OpKindData::Continuous,
    ];
    DeploymentData {
        policy: PolicyData {
            ops: vec![],
            codecs: vec![],
            decode: vec![],
            laws: vec![],
            parts: vec![],
        },
        devices: vec![
            DeviceData {
                node: 0,
                kind: DeviceKindData::Host,
                ordinal: 0,
            },
            DeviceData {
                node: 0,
                kind: DeviceKindData::Device {
                    backend: "cpu".into(),
                },
                ordinal: 0,
            },
        ],
        reference_graph: GraphData {
            nodes: (0..3).map(|op| NodeData { op, inputs: vec![] }).collect(),
            kinds,
            laws: vec![],
            parts: vec![],
            stages: vec![],
            lens: vec![],
            padding: PaddingSpecData {
                pad: None,
                padded: vec![],
            },
        },
        cert: vec![],
        contracts: vec![],
        plans: vec![plan],
    }
}

/// The start of the buffer; the part that parameter 0 names; the page that a word of the host's
/// buffer names, by its batched request and its number; a place that a word of the batched request
/// alone names.
fn start() -> AffineData {
    plain(lin(0, vec![]))
}
fn part() -> AffineData {
    plain(lin(0, vec![(256, VarData::Param(ParamIx(0)))]))
}
fn page() -> AffineData {
    at_word(vec![(3, VarData::Dim(0)), (1, VarData::Dim(1))])
}
fn by_row() -> AffineData {
    at_word(vec![(1, VarData::Dim(0))])
}
fn at_word(terms: Vec<(i64, VarData)>) -> AffineData {
    let word = WordData {
        buffer: BufferIx(ON_HOST),
        index: lin(0, terms),
        kind: WordKindData::I32,
    };
    AffineData {
        linear: lin(0, vec![]),
        words: vec![(256, word)],
    }
}

fn refused(cause: &'static str) -> Result<(), Refusal> {
    let site = Site {
        plan: Some(0),
        unit: None,
        contract: None,
        buffer: None,
        port: None,
        node: None,
    };
    Err(Refusal::Failed {
        rule: Rule::ReachingDefs,
        cause,
        site,
        values: vec![1],
    })
}

#[test]
fn a_fact_of_each_kind_passes() {
    for (what, a) in [
        ("a request's word", fact(WORD, ON_HOST, -2, start())),
        ("a weight's file", fact(WEIGHT, ON_HOST, -1, start())),
        ("a weight on a device", fact(WEIGHT, ON_DEVICE, -1, start())),
        (
            "another value of the load step",
            fact(STATE, ON_DEVICE, -1, start()),
        ),
        ("a value in a page", fact(STATE, ON_DEVICE, -3, page())),
        (
            "a value in a buffer part",
            fact(STATE, ON_DEVICE, -3, part()),
        ),
        (
            "the last record's outputs",
            by_entry(fact(STATE, ON_DEVICE, -4, start())),
        ),
    ] {
        assert_eq!(check(a), Ok(()), "{what}");
    }
}

/// Controls: outputs of the last record under one entry's name, and in host memory. They are known
/// by their key, and the kind's own check refuses them. In the group of the step before they are of
/// no kind.
#[test]
fn outputs_kept_another_way_are_refused() {
    let words = || vec![fact(WORD, ON_HOST, -2, start())];
    let none = KeyParts {
        token_count_param: 0,
        picks: 0,
        load: 0,
        chain: 0,
        back: EdgeCount { edge: 0, count: 0 },
        past: EdgeCount { edge: 0, count: 0 },
        feed: 0,
        prev: 0,
        value: 0,
        per_gpu_counts: (0, 0),
    };
    for (what, a) in [
        (
            "one name for every entry",
            fact(STATE, ON_DEVICE, -4, start()),
        ),
        (
            "in host memory",
            by_entry(fact(STATE, ON_HOST, -4, start())),
        ),
    ] {
        let d = deployment(vec![computing()], [words(), vec![a]].concat());
        assert_eq!(check_entry_kinds::<StdStores>(&d, &mut 0), Ok(()), "{what}");
        match check_kept_picks(&d, &none, &mut 0) {
            Err(Refusal::Failed { rule, cause, .. }) => {
                assert_eq!(
                    (rule, cause),
                    (Rule::ReachingDefs, CAUSE_PICKS_FORM),
                    "{what}"
                )
            }
            r => panic!("{what}: {r:?}"),
        }
    }
    assert_eq!(
        check(by_entry(fact(STATE, ON_DEVICE, -3, start()))),
        refused(CAUSE_NO_KIND)
    );
}

/// **A plan of twice the units and facts takes twice the work**: what is asked of the plan itself
/// is asked once, and not again for each of its facts. A plan that copies 32 pages has 3,328 units
/// and 8,284 facts, and a start waits for this check.
#[test]
fn twice_the_plan_is_twice_the_work() {
    let work = |n: usize| {
        let kept = by_entry(fact(STATE, ON_DEVICE, -4, start()));
        let units = (0..n).map(|_| computing()).collect();
        let (d, mut steps) = (deployment(units, vec![kept; n]), 0);
        assert_eq!(check_entry_kinds::<StdStores>(&d, &mut steps), Ok(()));
        steps
    };
    let (once, twice) = (work(100), work(200));
    assert!(
        0 < once && twice <= 2 * once,
        "{once} steps for 100 units and facts, {twice} for 200"
    );
}

/// **A library that lists no kind keeps nothing**: each kept value is refused under it, and a word
/// and a weight pass.
#[test]
fn a_library_without_a_kind_takes_no_kept_value() {
    let under_none =
        |a| check_with::<()>(vec![computing()], vec![fact(WORD, ON_HOST, -2, start()), a]);
    for (what, a) in [
        ("a page", fact(STATE, ON_DEVICE, -3, page())),
        ("a buffer part", fact(STATE, ON_DEVICE, -3, part())),
        (
            "a kept output",
            by_entry(fact(STATE, ON_DEVICE, -4, start())),
        ),
    ] {
        assert_eq!(under_none(a), refused(CAUSE_NO_KIND), "{what}");
    }
    assert_eq!(under_none(fact(WEIGHT, ON_DEVICE, -1, start())), Ok(()));
}

/// Each of Coral's kinds has a name of its own.
#[test]
fn the_kinds_have_names_of_their_own() {
    let names = [
        KeptPages::id_exec(),
        KeptBufferParts::id_exec(),
        KeptPicks::id_exec(),
        KeptStates::id_exec(),
    ];
    assert_eq!(
        names,
        [
            "coral/pages",
            "coral/buffer-parts",
            "coral/kept-picks",
            "coral/states"
        ]
    );
}

/// **A library that lists the kind of recurrent states takes a value that a word of the batched
/// request alone finds**, under the key of the step before. A page is a page there too.
#[test]
fn a_state_is_found_by_its_batched_request_alone() {
    let with_states = |a| {
        check_with::<Cons<KeptStates, StdStores>>(
            vec![computing()],
            vec![fact(WORD, ON_HOST, -2, start()), a],
        )
    };
    assert_eq!(with_states(fact(STATE, ON_DEVICE, -3, by_row())), Ok(()));
    assert_eq!(with_states(fact(STATE, ON_DEVICE, -3, page())), Ok(()));
    assert_eq!(
        with_states(fact(STATE, ON_DEVICE, -5, by_row())),
        refused(CAUSE_NO_KIND),
        "another key"
    );
    assert_eq!(
        with_states(fact(STATE, ON_DEVICE, -3, start())),
        refused(CAUSE_NO_KIND),
        "no word"
    );
}

/// **No fact is of two kinds**: each could leave it to the other. An output kept in place that a
/// page table finds, or that lies in a buffer part, and one that a library's second kind is about
/// as well.
#[test]
fn a_fact_of_two_kinds_is_refused() {
    for (what, at) in [
        ("in a page", page as fn() -> AffineData),
        ("in a buffer part", part),
    ] {
        assert_eq!(
            check(by_entry(fact(STATE, ON_DEVICE, -4, at()))),
            refused(CAUSE_TWO_KINDS),
            "{what}"
        );
    }
    let kept = || {
        vec![
            fact(WORD, ON_HOST, -2, start()),
            by_entry(fact(STATE, ON_DEVICE, -4, start())),
        ]
    };
    assert_eq!(
        check_with::<Cons<KeptPicks, ()>>(vec![computing()], kept()),
        Ok(())
    );
    assert_eq!(
        check_with::<Cons<KeptPicks, StdStores>>(vec![computing()], kept()),
        refused(CAUSE_TWO_KINDS)
    );
}

/// **A plan that only writes tables reads no kept value**: it computes nothing and names no
/// request, so its record runs no step whose value that could be. A plan that takes a request's
/// input in computes nothing either, and may read one.
#[test]
fn a_plan_that_only_writes_tables_reads_no_kept_value() {
    let weight = || fact(WEIGHT, ON_DEVICE, -1, start());
    for (what, at) in [
        ("a page", page as fn() -> AffineData),
        ("a buffer part", part),
    ] {
        let kept = fact(STATE, ON_DEVICE, -5, at());
        assert_eq!(
            check_in(vec![], vec![weight(), kept.clone()]),
            refused(CAUSE_NO_KIND),
            "{what}"
        );
        assert_eq!(
            check_in(vec![], vec![fact(WORD, ON_HOST, 0, start()), kept.clone()]),
            Ok(()),
            "{what}"
        );
        assert_eq!(
            check_in(vec![computing()], vec![weight(), kept]),
            Ok(()),
            "{what}"
        );
    }
}

#[test]
fn a_fact_of_no_kind_is_refused() {
    for (what, a) in [
        (
            "a request's word on a device",
            fact(WORD, ON_DEVICE, -2, start()),
        ),
        (
            "a request's word by its position, in a plan that computes",
            fact(WORD, ON_HOST, 0, start()),
        ),
        (
            "a request's word of the step before",
            fact(WORD, ON_HOST, -3, start()),
        ),
        (
            "a request's word of the load step",
            fact(WORD, ON_HOST, -1, start()),
        ),
        (
            "a value of the load step in host memory",
            fact(STATE, ON_HOST, -1, start()),
        ),
        (
            "a value of the step before, in no page and in no buffer part",
            fact(STATE, ON_DEVICE, -3, start()),
        ),
        (
            "a request's word at a place that a word names",
            fact(WORD, ON_HOST, -2, by_row()),
        ),
        (
            "a value that a word finds, but not by a page's number",
            fact(STATE, ON_DEVICE, -3, by_row()),
        ),
    ] {
        assert_eq!(check(a), refused(CAUSE_NO_KIND), "{what}");
    }
}

/// A plan that computes nothing takes a request's input in by its positions, and has no token row
/// to name.
#[test]
fn a_plan_that_computes_nothing_names_a_word_by_its_position() {
    let word = |group| fact(WORD, ON_HOST, group, start());
    assert_eq!(check_in(vec![], vec![word(0), word(0)]), Ok(()));
    assert_eq!(
        check_in(vec![], vec![word(0), word(-2)]),
        refused(CAUSE_NO_KIND)
    );
}

/// A weight on a device, and a weight's file, under the key of another step than the load's.
#[test]
fn a_weight_that_does_not_last_is_refused_as_a_weight() {
    for buffer in [ON_DEVICE, ON_HOST] {
        assert_eq!(
            check(fact(WEIGHT, buffer, -2, start())),
            refused(CAUSE_WEIGHT),
            "buffer {buffer}"
        );
    }
}

/// A value that a copy finds in `buffer`: it names its row by a parameter, and its place by none.
fn host_fact(buffer: u64) -> AssertData {
    let mut a = fact(STATE, buffer, 0, start());
    if let AssertData::Stores { target, .. } = &mut a {
        target.group = plain(lin(0, vec![(1, VarData::Param(ParamIx(0)))]));
    }
    a
}

/// **A value in the host's memory is known in a plan that copies**, and there alone: no record that
/// runs steps reads one, and on the card such a fact says no place.
#[test]
fn a_host_cache_value_is_known_in_a_copy_alone() {
    let weight = || fact(WEIGHT, ON_DEVICE, -1, start());
    assert_eq!(check_in(vec![], vec![weight(), host_fact(ON_HOST)]), Ok(()));
    assert_eq!(check(host_fact(ON_HOST)), refused(CAUSE_NO_KIND));
    assert_eq!(
        check_in(vec![], vec![weight(), host_fact(ON_DEVICE)]),
        refused(CAUSE_NO_KIND)
    );
}

/// **A value that a copy finds on the card by its record's numbers is known in a plan that copies,
/// and there alone**: in a plan that runs a step it is refused.
#[test]
fn a_page_by_number_is_known_in_a_copy_alone() {
    let device_fact = || {
        let mut a = host_fact(ON_DEVICE);
        if let AssertData::Stores { view, .. } = &mut a {
            view.cells[0]
                .offset
                .linear
                .terms
                .push((256, VarData::Param(ParamIx(1))));
        }
        a
    };
    assert_eq!(
        check_in(
            vec![],
            vec![fact(WEIGHT, ON_DEVICE, -1, start()), device_fact()]
        ),
        Ok(())
    );
    assert_eq!(check(device_fact()), refused(CAUSE_NO_KIND));
}
