//! **The walk to the first wrong unit of a step, on host memory** (`graph_order/engine/walk.rs`):
//! on a right step it refuses nothing, and where one layer gives what the next one should it names
//! the unit that does, and none before it. No GPU is here, and no kernel.
#![allow(clippy::expect_used, clippy::panic, reason = "a test: it fails loudly")]

#[path = "graph_order/engine/walk.rs"]
mod walk;

use coral_deepseek2_h100::H100_DEEPSEEK;
use coral_test_plans::deepseek::LITE;
use coral_test_plans::read::ReadPlans;
use coral_test_plans::start::started;
use walk::{first_wrong, nodes_of, words, Asked, Found, Verdict, Walk};

/// The units of a layer, and the layers.
const OF_A_LAYER: usize = 3;
const LAYERS: usize = 4;
const UNITS: usize = OF_A_LAYER * LAYERS;

/// A step whose unit `u` reads number `u` and leaves number `u + 1`; the first stands there.
struct Chain {
    memory: Vec<f64>,
    /// Two units whose results are exchanged.
    exchanged: Option<(usize, usize)>,
    /// One that nobody can judge.
    closed: Option<usize>,
    /// One that has to do with no node.
    without_a_node: Option<usize>,
    /// The layers to ask.
    layers: std::ops::Range<usize>,
    /// The units that ran, for those after them.
    ran: Vec<usize>,
}

/// What unit `u` makes of `x`.
fn right(u: usize, x: f64) -> f64 {
    x * 0.5 + u as f64 + 1.0
}

impl Chain {
    fn new(layers: std::ops::Range<usize>) -> Chain {
        let memory = [vec![1.0], vec![f64::NAN; UNITS]].concat();
        Chain {
            memory,
            exchanged: None,
            closed: None,
            without_a_node: None,
            layers,
            ran: vec![],
        }
    }

    /// What the unit's kernel gives.
    fn kernel(&self, u: usize) -> f64 {
        let takes = match self.exchanged {
            Some((a, b)) if u == a => b,
            Some((a, b)) if u == b => a,
            _ => u,
        };
        right(takes, self.memory[u])
    }

    /// The nodes of the layers to ask: unit `u` has node `u`.
    fn asked(&self) -> (u64, u64) {
        (
            (self.layers.start * OF_A_LAYER) as u64,
            (self.layers.end * OF_A_LAYER - 1) as u64,
        )
    }

    fn found(mut self) -> (Found, Vec<usize>) {
        let mut told = vec![];
        let nodes = self.asked();
        let found = first_wrong(&mut self, nodes, &mut |line| told.push(line)).expect("a walk");
        println!("{told:#?}\n{}", found.told());
        (found, self.ran)
    }
}

impl Walk for Chain {
    fn units(&self) -> Vec<usize> {
        (0..UNITS).collect()
    }

    fn nodes(&self, unit: usize) -> Vec<u64> {
        if self.without_a_node == Some(unit) {
            vec![]
        } else {
            vec![unit as u64]
        }
    }

    fn name(&self, unit: usize) -> String {
        format!("unit {unit}")
    }

    fn ask(&mut self, unit: usize) -> Result<Verdict, String> {
        let x = self.memory[unit];
        assert!(
            x.is_finite(),
            "unit {unit} is asked before the one in front of it ran"
        );
        if self.closed == Some(unit) {
            return Ok(Verdict::NotAsked("no judge".into()));
        }
        let (is, should) = (self.kernel(unit), right(unit, x));
        let faults = if is == should {
            vec![]
        } else {
            vec![format!("{is} and not {should}")]
        };
        Ok(Verdict::of(1, faults, &[]))
    }

    fn go_on(&mut self, unit: usize) -> Result<(), String> {
        self.memory[unit + 1] = self.kernel(unit);
        self.ran.push(unit);
        Ok(())
    }
}

/// On a right step nothing is refused, whichever layers are asked, and nothing runs after the last
/// unit to ask.
#[test]
fn a_right_step_is_not_refused() {
    for layers in [0..LAYERS, 0..1, 2..3, 3..4] {
        let (asked, last) = (layers.len() * OF_A_LAYER, layers.end * OF_A_LAYER - 1);
        let (found, ran) = Chain::new(layers).found();
        assert_eq!(
            found,
            Found {
                first: None,
                not_refused: asked,
                not_asked: vec![]
            }
        );
        assert_eq!(ran, (0..last).collect::<Vec<_>>());
        assert!(found.told().starts_with("NONE REFUSED: ") && !found.told().contains("NOT ASKED"));
    }
}

/// Planted: the last unit of a layer leaves what that of the next one should. The first of the two
/// is named, none before it, and nothing after it is asked.
#[test]
fn a_layer_that_gives_the_next_ones_result_is_named() {
    for layer in 0..LAYERS - 1 {
        let (a, b) = (OF_A_LAYER * layer + 2, OF_A_LAYER * layer + 5);
        let (found, ran) = Chain {
            exchanged: Some((a, b)),
            ..Chain::new(0..LAYERS)
        }
        .found();
        assert_eq!(
            found.first.as_ref().map(|f| f.0.clone()),
            Some(format!("unit {a}"))
        );
        assert_eq!((found.not_refused, ran.len()), (a, a));
        // Asked of the layer after alone, the other one of the two is found, on the numbers that it
        // really read.
        let (found, _) = Chain {
            exchanged: Some((a, b)),
            ..Chain::new(layer + 1..layer + 2)
        }
        .found();
        assert_eq!(found.first.map(|f| f.0), Some(format!("unit {b}")));
    }
}

/// A unit that nobody can judge is told, also where a later one is wrong: the fault may begin
/// there.
#[test]
fn what_was_not_asked_is_told() {
    let (found, _) = Chain {
        closed: Some(1),
        ..Chain::new(0..1)
    }
    .found();
    assert_eq!(
        (
            found.first.is_none(),
            found.not_refused,
            found.not_asked.len()
        ),
        (true, 2, 1)
    );
    assert!(found
        .told()
        .contains("1 NOT ASKED, and the fault may lie there: [(\"unit 1\", \"no judge\")]"));
    let (found, _) = Chain {
        closed: Some(1),
        exchanged: Some((2, 5)),
        ..Chain::new(0..2)
    }
    .found();
    assert!(
        found.told().starts_with("WRONG FIRST: unit 2: ") && found.told().contains("1 NOT ASKED")
    );
}

/// No unit between the two nodes is no answer.
#[test]
fn a_walk_without_a_unit_is_refused() {
    let mut chain = Chain::new(LAYERS..LAYERS + 1);
    let nodes = chain.asked();
    let none = first_wrong(&mut chain, nodes, &mut |_| ());
    assert_eq!(
        none,
        Err("no unit of the plan computes or stores a node between the two".to_string())
    );
}

/// **A unit that has to do with no node is told**, also in front of the layer that is asked: others
/// go by the words that it makes. After the last unit to ask nobody does.
#[test]
fn a_unit_without_a_node_is_told() {
    for (unit, told) in [(0, 1), (4, 1), (8, 0)] {
        let (found, _) = Chain {
            without_a_node: Some(unit),
            ..Chain::new(1..2)
        }
        .found();
        let of = found
            .not_asked
            .iter()
            .map(|x| x.0.clone())
            .collect::<Vec<_>>();
        assert_eq!(of, vec![format!("unit {unit}"); told], "{found:?}");
    }
}

/// A unit of which no number was judged is not one that was not refused.
#[test]
fn nothing_judged_is_no_verdict() {
    assert_eq!(Verdict::of(3, vec![], &[]), Verdict::NotRefused(3));
    assert!(
        matches!(Verdict::of(0, vec![], &["why".into()]), Verdict::NotAsked(x) if x.contains("why"))
    );
    assert_eq!(
        Verdict::of(0, vec!["wrong".into()], &[]),
        Verdict::Wrong(vec!["wrong".into()])
    );
}

/// **In a served model's plans each unit that states a value has a node**, one that only moves it
/// too: DeepSeek-V2-Lite's write into the cache computes none and has those that it stores.
#[test]
fn a_unit_that_only_moves_a_value_has_its_node() {
    let served = started(&H100_DEEPSEEK, coral_deepseek2_h100::plans, LITE);
    let read = ReadPlans::from(served.expect("the plans").plans);
    let d = &read.deployment;
    let mut only_moves = 0;
    for u in d.plans.iter().flat_map(|p| &p.units) {
        let c = &d.contracts[usize::try_from(u.contract.0).expect("a contract")];
        let states_none = c.body.is_empty() && c.outputs.is_empty();
        assert_eq!(
            nodes_of(&u.binding).is_empty(),
            states_none,
            "contract {}",
            u.contract.0
        );
        only_moves += usize::from(c.body.is_empty() && !c.outputs.is_empty());
    }
    println!("{only_moves} units only move a value");
    assert!(only_moves > 0, "the test asks nothing");
}

#[test]
fn the_command_is_read_or_refused() {
    let read = |file: &str| {
        if file == "text" {
            Ok("5 6\n7 8".to_string())
        } else {
            Err(format!("{file}: not there"))
        }
    };
    assert_eq!(
        words("text 2 10 20", read),
        Ok(Asked {
            words: vec![5, 6, 7],
            nodes: (10, 20)
        })
    );
    assert_eq!(
        words("text 0 10 10", read),
        Ok(Asked {
            words: vec![5],
            nodes: (10, 10)
        })
    );
    for (said, why) in [
        ("text 4 10 20", "has 4 tokens, and no place 4"),
        ("other 2 10 20", "other: not there"),
        ("text 2 20 10", "a file of tokens, a place"),
        ("text 2 10", "a file of tokens, a place"),
        ("text x 10 20", "a file of tokens, a place"),
    ] {
        let refused = words(said, read).expect_err(said);
        assert!(refused.contains(why), "{said}: {refused}");
    }
    assert!(words("text 0 1 2", |_| Ok("5 a".into()))
        .expect_err("no number")
        .contains("\"a\" is no token's number"));
}
