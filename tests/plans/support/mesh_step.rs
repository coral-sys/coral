//! **A step of a plan over ranks, as a program that has no server runs it**: [`write`] gives a
//! folder with `step.json` and `texts/<sha256>.mlir`, in the form `coral-step/1`. It says every
//! array that a launch takes or gives, who makes it, and the launches in the plan's order. What it
//! says is the plan's own word: nothing here knows a model.
//!
//! An array that each rank has is said once, with the shape of ONE chip's part, and stands for
//! eight arguments one behind the other, those of chips 0 to 7. `cut` is empty, since no array is
//! one value over several chips. A weight has two fields more:
//! - `tensors`: the names of the checkpoint's tensors that it is made of, one behind the other.
//! - `slices`: for each chip `[rows, columns, first, count]`. The numbers of the tensors are seen
//!   as so many rows of so many columns, and the chip has columns `first .. first + count` of each
//!   row, row behind row. Empty: each chip has all of them.
use crate::mesh_texts::{given, place, runs, Arrays, At, Mesh, Runs};
use coral_lowering_stablehlo::calls::PinnedCalls;
use coral_lowering_stablehlo::layout::MeshShape;
use coral_lowering_stablehlo::{emit, Module};
use coral_plan_schema::program::{ElementWire, ProgramArrayWire, ProgramPlaceWire, ProgramResultWire};
use coral_plan_schema::token_step::{ops, MadeTable, TokenModel};
use coral_planner_lm::merge::PlanMerged;
use coral_planner_lm::plan::frame::{Home, Side};
use coral_planner_lm::plan::halves::SLICE;
use coral_planner_lm::plan::Plans;
use coral_tcb::digest::sha256;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::path::Path;

const CHIPS: usize = 8;

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|b| format!("{b:02x}")).collect()
}

/// StableHLO's word for an element.
fn word(e: ElementWire) -> &'static str {
    match e {
        ElementWire::Bool => "i1",
        ElementWire::I8 => "i8",
        ElementWire::I32 => "i32",
        ElementWire::I64 => "i64",
        ElementWire::U8 => "ui8",
        ElementWire::U16 => "ui16",
        ElementWire::U32 => "ui32",
        ElementWire::F8E4M3Fn => "f8E4M3FN",
        ElementWire::Bf16 => "bf16",
        ElementWire::F16 => "f16",
        ElementWire::F32 => "f32",
    }
}

/// Who makes what lies in a buffer of the plan.
#[derive(Clone, PartialEq, Eq, Debug)]
enum From {
    /// The weight of this node, and the operator that cuts the rank's part out of it.
    Weight(u64, Option<u64>),
    Kept(u64),
    Table(String),
    /// A launch of the step: the node whose value it is.
    Made(u64),
}

/// The merged plans, and what lies in the buffers of one of them.
struct Said<'a> {
    model: &'a TokenModel,
    plans: &'a Plans,
    from: BTreeMap<At, From>,
}

impl<'a> Said<'a> {
    fn of(model: &'a TokenModel, plans: &'a Plans, q: usize) -> Said<'a> {
        let out = &plans.plans[q];
        let mut said = Said {
            model,
            plans,
            from: BTreeMap::new(),
        };
        let is_weight = |n: u64| model.reference.data.weights.iter().any(|w| w.node.0 == n);
        for (_, home, b) in &out.homes {
            let is = match home {
                Home::Value(n, sub) if is_weight(*n) => From::Weight(*n, sub.checked_sub(1)),
                Home::Value(n, _) | Home::Gathered(n) => From::Made(*n),
                Home::Pool(r) => From::Kept(*r),
                Home::Shared(name) => From::Table(name.clone()),
                _ => continue,
            };
            said.from.entry((*b, 0)).or_insert(is);
        }
        // The tables of a step lie side by side in one block.
        for picks in [false, true] {
            let side = |s: Side| {
                let is = |h: &Home| matches!(h, Home::Block(p, of) if (*p, *of) == (picks, s));
                out.homes.iter().find(|(_, h, _)| is(h)).map(|h| h.2)
            };
            let (Some(block), Some(inbox)) = (side(Side::Device), side(Side::Inbox)) else {
                continue;
            };
            for (_, home, b, at) in &out.staged {
                if *b == inbox {
                    let is = From::Table(said.table(home));
                    said.from.insert((block, *at), is);
                }
            }
        }
        said
    }

    /// The name of a table of the host: those of the client's three inputs, whose formats differ,
    /// and the engine's own.
    fn table(&self, home: &Home) -> String {
        let (n, gathered) = match home {
            Home::Shared(name) => return name.clone(),
            Home::Value(n, 0) => (*n, false),
            Home::Gathered(n) => (*n, true),
            other => panic!("no table is {other:?}"),
        };
        let leaves = &self.model.reference.data.leaves;
        let leaf = leaves.iter().find(|l| l.node.0 == n).expect("a leaf");
        match (leaf.codec.id.as_str(), gathered) {
            ("coral/i32", false) => "tok",
            ("coral/i64", false) => "pos",
            ("coral/i64", true) => "pick_pos",
            ("coral/u32", _) => "words",
            other => panic!("no table of the client's is {other:?}"),
        }
        .to_string()
    }

    /// The word of the array `a` at `at`, of which chip `c` has the one in the buffer `on(c)`.
    fn array(&self, a: &ProgramArrayWire, on: &[At], tables: &[MadeTable]) -> Value {
        let what = |at: &At| {
            // A pool has a part for each chip, one behind the other in its buffer.
            let pool = self.from.get(&(at.0, 0));
            let pool = pool.filter(|w| matches!(w, From::Kept(_)));
            let is = self.from.get(at).or(pool);
            is.unwrap_or_else(|| panic!("nobody makes what lies at {at:?}"))
        };
        let mut said = json!({
            "dtype": word(a.element),
            "shape": a.shape,
            "cut": null,
        });
        let (name, from) = match what(&on[0]) {
            From::Kept(r) => {
                assert!(on.iter().all(|at| *what(at) == From::Kept(*r)));
                let each = on.last().expect("a chip").1 / (CHIPS as u64 - 1);
                let runs = on.iter().zip(0..).all(|(at, c)| *at == (on[0].0, c * each));
                assert!(runs && each > 0, "a chip's part of a pool: {on:?}");
                (format!("pool{r}"), json!("kept"))
            }
            From::Table(t) => (t.clone(), json!({ "table": t })),
            // The picks that the step before left on the first chip, which this step may take a
            // token of, and what the other chips have in their place.
            From::Made(n) if self.model.graph.fed().iter().any(|f| f.0 == *n) => {
                (format!("n{n}_{}", on[0].0 .0), json!({ "last_picks": n }))
            }
            From::Made(n) => (format!("n{n}_{}", on[0].0 .0), json!("made")),
            From::Weight(n, _) => {
                let weights = &self.model.reference.data.weights;
                let w = weights.iter().find(|w| w.node.0 == *n).expect("a weight");
                let names: Vec<&str> = w.tensors.iter().map(|t| t.name.as_str()).collect();
                let numbers: u64 = w
                    .tensors
                    .iter()
                    .map(|t| t.shape.iter().product::<u64>())
                    .sum();
                let own: u64 = a.shape.iter().product();
                let slices: Vec<Vec<u64>> = on
                    .iter()
                    .filter_map(|at| match what(at) {
                        From::Weight(m, Some(op)) if m == n => {
                            let op = &self.plans.deployment.policy.ops[*op as usize];
                            assert_eq!(op.id, SLICE, "{names:?}");
                            Some(op.attributes.clone())
                        }
                        From::Weight(m, None) if m == n => None,
                        other => panic!("{names:?} beside {other:?}"),
                    })
                    .collect();
                if slices.is_empty() {
                    assert_eq!(own, numbers, "each chip has all of {names:?}");
                } else {
                    // The parts lie one behind the other, and together they are the weight.
                    assert_eq!(slices.len(), CHIPS);
                    let mut next = 0;
                    for s in &slices {
                        let [rows, columns, first, count] = s[..] else {
                            panic!("the words of a slice")
                        };
                        assert_eq!((rows * columns, rows * count), (numbers, own), "{names:?}");
                        assert_eq!(first, next, "{names:?}");
                        next = first + count;
                    }
                    assert_eq!(next, slices[0][1], "{names:?}");
                }
                said["tensors"] = json!(names);
                said["slices"] = json!(slices);
                let made = tables.iter().find(|t| [t.name] == names[..]);
                let from = match made {
                    Some(t) => json!({"file": {"path": t.name, "sha256": hex(&sha256(&t.bytes))}}),
                    None => json!({ "weight": names[0] }),
                };
                (format!("v{n}"), from)
            }
        };
        said["name"] = json!(name);
        said["from"] = from;
        said
    }
}

/// The arrays of a step, each by the place of its first chip's part.
#[derive(Default)]
struct Listed {
    arrays: Vec<Value>,
    at: BTreeMap<At, usize>,
}

/// `all` in groups: eight that differ in their chips alone, 0 to 7, or one for all chips.
fn by_chips<T>(all: &[T], array: impl Fn(&T) -> &ProgramArrayWire) -> Vec<&[T]> {
    let (mut out, mut at) = (vec![], 0);
    while at < all.len() {
        let one = array(&all[at]);
        let many = match one.place {
            ProgramPlaceWire::Whole => 1,
            ProgramPlaceWire::OnChip(0) => CHIPS,
            other => panic!("array {at} lies {other:?}"),
        };
        let group = &all[at..at + many];
        for (c, x) in (0..).zip(group) {
            let x = array(x);
            assert_eq!((x.element, &x.shape), (one.element, &one.shape));
            assert!(
                many == 1 || x.place == ProgramPlaceWire::OnChip(c),
                "array {at}"
            );
        }
        out.push(group);
        at += many;
    }
    out
}

/// One launch of the step, whose program is `m`; `args` are the places of its pointers.
fn launch(said: &Said<'_>, l: &mut Listed, tables: &[MadeTable], m: &Module, args: &[At]) -> Value {
    let mut entry = |a: &ProgramArrayWire, on: &[At]| -> (usize, String) {
        let known = l.at.get(&on[0]).copied();
        let n = known.unwrap_or_else(|| {
            l.arrays.push(said.array(a, on, tables));
            l.at.insert(on[0], l.arrays.len() - 1);
            l.arrays.len() - 1
        });
        let has = &l.arrays[n];
        assert_eq!(
            (&has["dtype"], &has["shape"]),
            (&json!(word(a.element)), &json!(a.shape))
        );
        (n, has["name"].as_str().expect("a name").to_string())
    };
    let mut takes = vec![];
    // Which of the groups each argument of the program is in.
    let mut group_of = vec![];
    for group in by_chips(&m.takes, |t| &t.array) {
        let on: Vec<At> = group.iter().map(|t| args[t.slot as usize]).collect();
        let (n, name) = entry(&group[0].array, &on);
        assert!(group.iter().all(|t| t.donated == group[0].donated));
        group_of.extend(group.iter().map(|_| takes.len()));
        takes.push(json!({"param": name, "array": n, "donated": group[0].donated}));
    }
    let mut gives = vec![];
    for group in by_chips(&m.gives, |g| &g.array) {
        let result = match group[0].into {
            ProgramResultWire::InPlace(n) => {
                let of = group_of[n as usize];
                json!({"param": takes[of]["param"], "array": takes[of]["array"], "in_place": of})
            }
            ProgramResultWire::Fresh(_) => {
                let on: Vec<At> = group
                    .iter()
                    .map(|g| match g.into {
                        ProgramResultWire::Fresh(slot) => args[slot as usize],
                        ProgramResultWire::InPlace(_) => {
                            panic!("a result in place beside a new one")
                        }
                    })
                    .collect();
                let (n, name) = entry(&group[0].array, &on);
                json!({"param": name, "array": n, "in_place": null})
            }
        };
        gives.push(result);
    }
    json!({"args": takes, "results": gives})
}

/// Writes step plan `q` of the merged plans `now`, which came about from `mesh` as `how` says, into
/// the new folder `to`: its launches with the texts that the lowering gives for them by `calls`.
/// Gives back the step.
#[allow(clippy::too_many_arguments, reason = "a test's own writer")]
pub(crate) fn write(
    mesh: &Mesh,
    model: &TokenModel,
    tables: &[MadeTable],
    (now, how): &(Plans, Vec<PlanMerged>),
    (q, before): (usize, &Arrays),
    calls: &PinnedCalls,
    [rows, requests, page, pages]: [u64; 4],
    to: &Path,
) -> Value {
    let d = &now.deployment;
    let number = |((b, offset), a): (&At, &ProgramArrayWire)| {
        Some(((how[q].buffers[b.0 as usize]?, *offset), a.clone()))
    };
    let own = given(before.iter().filter_map(number));
    let said = Said::of(model, now, q);
    std::fs::create_dir_all(to.join("texts")).expect("the folder");
    let mut listed = Listed::default();
    let mut launches = vec![];
    for (u, unit) in d.plans[q].units.iter().enumerate() {
        let k = &d.contracts[unit.contract.0 as usize];
        let l = &k.events[0].launches[0];
        // A copy, or the host's own work, is no program.
        let is_part = |(x, now): &(usize, &usize)| {
            **now == u && matches!(runs(mesh, q, *x), Runs::Program(..))
        };
        let parts = how[q].now_in.iter().enumerate().filter(is_part).count();
        if parts == 0 {
            continue;
        }
        let shape = MeshShape {
            chips: CHIPS as u64,
        };
        let m = emit(d, q as u64, u as u64, &own, shape, calls);
        let m = m.unwrap_or_else(|why| panic!("unit {u}: {why:?}"));
        let text = m.text();
        let digest = hex(&sha256(&text));
        std::fs::write(to.join(format!("texts/{digest}.mlir")), &text).expect("a text");
        let args: Vec<At> = l.args.iter().map(|a| place(a).expect("a place")).collect();
        let mut one = launch(&said, &mut listed, tables, &m, &args);
        one["unit"] = json!(u);
        one["entry"] = json!(format!("{parts} kernels in one program"));
        one["text"] = json!(digest);
        (one["nodes"], one["ops"]) = (json!([]), json!([]));
        launches.push(one);
    }
    for t in tables {
        std::fs::write(to.join(t.name), &t.bytes).expect("a table");
    }
    // The words that the step chose: the one value of the sampler.
    let g = &model.graph;
    let sampled = (0..g.nodes.len()).find(|n| g.ops[g.nodes[*n].op].id == ops::SAMPLE);
    let sampled = From::Made(sampled.expect("a sampler") as u64);
    let is = |x: &(&At, &usize)| said.from.get(x.0) == Some(&sampled);
    let out = listed.at.iter().find(is).expect("the step's words").1;
    let step = json!({
        "format": "coral-step/1", "chips": CHIPS, "rows": rows, "requests": requests,
        "page": page, "pages": pages, "arrays": listed.arrays, "launches": launches,
        "out": out, "missing": [],
    });
    std::fs::write(to.join("step.json"), step.to_string()).expect("the step");
    step
}
