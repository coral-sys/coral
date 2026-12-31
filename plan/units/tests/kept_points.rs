//! The questions about points that were asked before (`coral_plan_units::kept_points`): the same
//! question is answered from what is kept, though the cells of its view are others; a question with
//! one term changed is asked anew, and has its own answer.
use coral_graph_ir::data::NodeIdData;
use coral_graph_ir::ids::NodeIx;
use coral_plan_ir::data::*;
use coral_plan_ir::ids::*;
use coral_plan_units::kept_points::PointsKept;
use coral_plan_units::wanted_points::PointsWantedData;
use coral_spec::execution::kernel_contract::Port;
use coral_spec::model::value::WordKindData;
use vstd::prelude::Ghost;

const ITEM: VarData = VarData::Dim(0);
const MEMBER: VarData = VarData::Dim(1);
const PINNED: VarData = VarData::Dim(3);
const ITEMS: i64 = 4;
const LEN: u64 = 8;

fn linear(constant: i64, terms: Vec<(i64, VarData)>) -> LinearData {
    LinearData {
        constant,
        terms,
        stride_terms: vec![],
    }
}

fn affine(constant: i64, terms: Vec<(i64, VarData)>) -> AffineData {
    AffineData {
        linear: linear(constant, terms),
        words: vec![],
    }
}

/// The first position of an item, a word of buffer `buffer`.
fn first_position(buffer: u64) -> WordData {
    WordData {
        buffer: BufferIx(buffer),
        index: linear(0, vec![(1, ITEM)]),
        kind: WordKindData::I32,
    }
}

/// A question, with its parts its own.
#[derive(Clone)]
struct Question {
    params: Vec<(i64, i64)>,
    facts: Vec<AssertData>,
    view: ViewData,
    members: AffineData,
    pin: Option<PinData>,
}

impl Question {
    fn wanted<'a>(
        &'a self,
        items: &'a AffineData,
        live: &'a Vec<AffineData>,
    ) -> PointsWantedData<'a> {
        PointsWantedData {
            view: &self.view,
            items,
            members: &self.members,
            live,
            pin: &self.pin,
            loads: live, // no cell loads a word
            len: LEN,
        }
    }

    /// The answer, and whether it was a new question.
    fn ask(&self, kept: &mut PointsKept) -> (bool, bool) {
        let (items, live, mut steps) = (affine(ITEMS, vec![]), vec![], 0);
        let given = kept.given(&self.params, &self.facts);
        let ok = kept.ask(&given, &self.wanted(&items, &live), &mut steps);
        (ok, steps > 0)
    }

    /// The same of the last members, for the name whose first position is a word of buffer
    /// `buffer`.
    fn ask_last(&self, kept: &mut PointsKept, buffer: u64) -> (bool, bool) {
        let (items, live, mut steps) = (affine(ITEMS, vec![]), vec![], 0);
        let name = TargetData {
            node: NodeIdData {
                base: NodeIx(0),
                sub: 0,
            },
            group: affine(0, vec![(1, PINNED)]),
            index: AffineData {
                linear: linear(0, vec![(1, MEMBER)]),
                words: vec![(1, first_position(buffer))],
            },
            element: affine(0, vec![(1, VarData::Dim(2))]),
            pin: self.pin.clone(),
        };
        let w = self.wanted(&items, &live);
        let port: Ghost<Port> = Ghost::assume_new();
        let given = kept.given(&self.params, &self.facts);
        let (points, last) = kept.ask_port(&given, &w, &name, port, &mut steps);
        assert_eq!(points, self.ask(kept).0);
        (last, steps > 0)
    }
}

/// Whether the facts load the pin's words, and whether it was a new question.
fn ask_pin(q: &Question, kept: &mut PointsKept) -> (bool, bool) {
    let (items, live, mut steps) = (affine(ITEMS, vec![]), vec![], 0);
    let Some(pin) = &q.pin else {
        return (false, false);
    };
    let given = kept.given(&q.params, &q.facts);
    let ok = kept.ask_pin(&given, &q.wanted(&items, &live), pin, &mut steps);
    (ok, steps > 0)
}

const SHOWN_NEW: (bool, bool) = (true, true);
const SHOWN_KEPT: (bool, bool) = (true, false);
const REFUSED_NEW: (bool, bool) = (false, true);
const REFUSED_KEPT: (bool, bool) = (false, false);

/// Four items of one member of eight elements; the one guard lets items 0 to `most` pass.
fn rows(most: i64) -> Question {
    let elements = i64::try_from(LEN).unwrap_or(0);
    Question {
        params: vec![(1, 4)],
        facts: vec![],
        view: ViewData {
            rank: 3,
            bounds: vec![
                linear(ITEMS, vec![]),
                linear(1, vec![]),
                linear(elements, vec![]),
            ],
            guards: vec![affine(most, vec![(-1, ITEM)])],
            cells: vec![],
            write_units: vec![],
            codec: 0,
            lane: linear(0, vec![]),
        },
        members: affine(1, vec![]),
        pin: None,
    }
}

/// Four items of two members, with a pinned coordinate that is the item; a fact says that their
/// first positions, words of buffer 1, are 0 or more.
fn pinned_rows() -> Question {
    let mut q = rows(ITEMS - 1);
    let guards = vec![
        affine(0, vec![(1, ITEM), (-1, PINNED)]),
        affine(0, vec![(-1, ITEM), (1, PINNED)]),
    ];
    q.view.rank = 4;
    q.view.bounds[1] = linear(2, vec![]);
    q.view.bounds.push(linear(ITEMS, vec![]));
    q.view.guards = guards.clone();
    q.members = affine(2, vec![]);
    q.pin = Some(PinData {
        guards,
        count: linear(ITEMS, vec![]),
    });
    q.facts.push(AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(ITEMS, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(0, vec![]),
            words: vec![(1, first_position(1))],
        },
    });
    q
}

#[test]
fn the_same_question_is_kept_and_one_with_another_guard_is_not() {
    let mut kept = PointsKept::new();
    let q = rows(ITEMS - 1);
    assert_eq!(q.ask(&mut kept), SHOWN_NEW);
    assert_eq!(q.ask(&mut kept), SHOWN_KEPT);
    // The guard takes away the last item: a kept yes would be wrong of it.
    let short = rows(ITEMS - 2);
    assert_eq!(short.ask(&mut kept), REFUSED_NEW);
    assert_eq!(short.ask(&mut kept), REFUSED_KEPT);
    // Other cells and another lane are no part of the question.
    let mut moved = q.clone();
    moved.view.lane = linear(1, vec![]);
    moved.view.cells.push(CellData {
        buffer: BufferIx(7),
        offset: affine(64, vec![(4, ITEM)]),
        width: 4,
    });
    assert_eq!(moved.ask(&mut kept), SHOWN_KEPT);
    // Each other part is.
    let mut other = q.clone();
    other.params[0].1 = 5;
    assert_eq!(other.ask(&mut kept), SHOWN_NEW);
    let mut other = q.clone();
    other.members = affine(2, vec![]);
    assert_eq!(other.ask(&mut kept), REFUSED_NEW);
    assert_eq!(pinned_rows().ask(&mut kept), SHOWN_NEW);
    assert_eq!(q.ask(&mut kept), SHOWN_KEPT);
}

#[test]
fn the_last_members_are_kept_with_the_index_of_the_name() {
    let mut kept = PointsKept::new();
    let q = pinned_rows();
    assert_eq!(q.ask_last(&mut kept, 1), SHOWN_NEW);
    assert_eq!(q.ask_last(&mut kept, 1), SHOWN_KEPT);
    // No fact speaks of the words of buffer 2.
    assert_eq!(q.ask_last(&mut kept, 2), REFUSED_NEW);
    assert_eq!(q.ask_last(&mut kept, 2), REFUSED_KEPT);
    // One search answered for the points too.
    assert_eq!(q.ask(&mut kept), SHOWN_KEPT);
    let mut other = q.clone();
    other.facts.clear();
    assert_eq!(other.ask_last(&mut kept, 1), REFUSED_NEW);
}

#[test]
fn that_the_facts_load_the_pins_words_is_kept_apart_from_the_points() {
    let mut kept = PointsKept::new();
    let mut q = pinned_rows();
    // The item is at least its first position, a word that the fact loads.
    let guard = AffineData {
        linear: linear(0, vec![(1, ITEM)]),
        words: vec![(-1, first_position(1))],
    };
    if let Some(pin) = &mut q.pin {
        pin.guards.push(guard);
    }
    assert_eq!(ask_pin(&q, &mut kept), SHOWN_NEW);
    assert_eq!(ask_pin(&q, &mut kept), SHOWN_KEPT);
    let mut other = q.clone();
    other.facts.clear();
    assert_eq!(ask_pin(&other, &mut kept), REFUSED_NEW);
    assert_eq!(ask_pin(&other, &mut kept), REFUSED_KEPT);
    // A yes about the pin says nothing of the points.
    let (_, new) = q.ask(&mut kept);
    assert!(new);
}

/// `q` with a fact that no answer about it needs: the words of buffer `buffer` are 0 or more.
fn with_an_idle_fact(q: &Question, buffer: u64) -> Question {
    let mut more = q.clone();
    let idle = AssertData::AllHold {
        rank: 1,
        bounds: vec![linear(ITEMS, vec![])],
        guards: vec![],
        conclusion: AffineData {
            linear: linear(0, vec![]),
            words: vec![(1, first_position(buffer))],
        },
    };
    more.facts.insert(0, idle);
    more
}

#[test]
fn a_yes_answers_for_more_facts_and_not_for_fewer() {
    let mut kept = PointsKept::new();
    let q = pinned_rows();
    let more = with_an_idle_fact(&q, 9);
    assert_eq!(more.ask_last(&mut kept, 1), SHOWN_NEW);
    // The view comes back under other facts: it is asked with those that were used and are here
    // too, and that yes answers from now on.
    let other = with_an_idle_fact(&q, 8);
    assert_eq!(other.ask_last(&mut kept, 1), SHOWN_NEW);
    assert_eq!(q.ask_last(&mut kept, 1), SHOWN_KEPT);
    assert_eq!(with_an_idle_fact(&q, 7).ask_last(&mut kept, 1), SHOWN_KEPT);
    // Without the fact that the answer needs there is no yes, idle facts or not.
    let mut fewer = more.clone();
    fewer.facts.pop();
    assert!(!fewer.ask_last(&mut kept, 1).0);
}

/// Four items at the most, as many as the parameter says; the guard lets items 0 to 3 pass.
fn rows_of_a_parameter(most: i64) -> Question {
    let mut q = rows(ITEMS - 1);
    q.params = vec![(1, most)];
    q
}

#[test]
fn a_yes_answers_for_narrower_ranges_and_not_for_wider() {
    let of = VarData::Param(ParamIx(0));
    let ask = |most: i64, kept: &mut PointsKept| {
        let mut q = rows_of_a_parameter(most);
        q.view.bounds[0] = linear(0, vec![(1, of.clone())]);
        let (items, live, mut steps) = (affine(0, vec![(1, of.clone())]), vec![], 0);
        let given = kept.given(&q.params, &q.facts);
        let ok = kept.ask(&given, &q.wanted(&items, &live), &mut steps);
        (ok, steps)
    };
    let mut kept = PointsKept::new();
    assert_eq!(ask(3, &mut kept), (true, 1));
    assert_eq!(ask(2, &mut kept), (true, 0));
    // Four items all pass the guard: a new question, asked for both ranges.
    assert_eq!(ask(4, &mut kept), (true, 1));
    assert_eq!(ask(3, &mut kept), (true, 0));
    // The guard takes the fifth away: neither the wider question nor this one is a yes.
    assert_eq!(ask(5, &mut kept), (false, 2));
    assert_eq!(ask(5, &mut kept), (false, 0));
    assert_eq!(ask(4, &mut kept), (true, 0));
}

#[test]
fn a_yes_answers_for_shorter_members_and_not_for_longer() {
    let ask = |len: u64, bound: i64, kept: &mut PointsKept| {
        let mut q = rows(ITEMS - 1);
        q.view.bounds[2] = linear(bound, vec![]);
        let (items, live, mut steps) = (affine(ITEMS, vec![]), vec![], 0);
        let w = PointsWantedData {
            len,
            ..q.wanted(&items, &live)
        };
        let given = kept.given(&q.params, &q.facts);
        let ok = kept.ask(&given, &w, &mut steps);
        (ok, steps)
    };
    let mut kept = PointsKept::new();
    assert_eq!(ask(128, 128, &mut kept), (true, 1));
    assert_eq!(ask(7, 7, &mut kept), (true, 0));
    // A longer one is asked for itself, and answers for all that are shorter.
    assert_eq!(ask(448, 448, &mut kept), (true, 1));
    assert_eq!(ask(300, 300, &mut kept), (true, 0));
    // A view with fewer elements than the member has is no yes, though both lengths were seen.
    assert!(!ask(128, 7, &mut kept).0);
    assert!(!ask(7, 128, &mut kept).0);
}

#[test]
fn the_same_ranges_and_facts_have_one_number() {
    let mut kept = PointsKept::new();
    let (q, mut other) = (pinned_rows(), pinned_rows());
    other.facts.clear();
    let (items, live) = (affine(ITEMS, vec![]), vec![]);
    let (a, b) = (
        kept.given(&q.params, &q.facts),
        kept.given(&other.params, &other.facts),
    );
    let mut steps = 0;
    assert!(kept.ask(&a, &q.wanted(&items, &live), &mut steps));
    // A copy of the ranges and facts is known by what it says; the empty list is another one.
    let copy = pinned_rows();
    let c = kept.given(&copy.params, &copy.facts);
    let before = steps;
    assert!(kept.ask(&c, &q.wanted(&items, &live), &mut steps));
    assert_eq!(steps, before);
    let pin = q
        .pin
        .as_ref()
        .map(|p| kept.ask_pin(&b, &q.wanted(&items, &live), p, &mut steps));
    assert!(pin.is_some() && steps > before);
}
