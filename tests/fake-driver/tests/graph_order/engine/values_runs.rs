//! **The values' check of a unit whose items go on from one another** ([`Carried`]): the rows of a
//! prompt in a layer that keeps a state. A request's rows are a **run**. Its first row starts from
//! the state that the store holds, or from none; every other one from what the row before it left,
//! which no buffer has.
//!
//! **What is right.** The exact run is worked out from the stored state, row by row, on the numbers
//! that the unit read. A row's results are held against it, by the operators' own rules; a state
//! that a row stores is an output like any other. This asks more than the contract, which lets each
//! row round its state, so a wrong kernel never passes by it. FlashInfer's rule uses about half of
//! what is allowed.
//!
//! **The rows** of `coral_oracle::inputs` are laid on the step's own requests: a row of one item is
//! the first of a request, its second and its last. A row of several items needs a request as long
//! as that, else its first items are asked. What is after stays the step's.
use super::*;
use coral_oracle::oracle::recurrent::{gated_delta, DeltaItem};
use coral_oracle::oracle::par_map;
use coral_oracle::questions::ROW_BEHIND;
use std::collections::{BTreeMap, BTreeSet};
use std::ops::Range;

/// A run up to so long is judged at its last row in every launch. A longer one costs seconds each
/// time, and is judged there with the step's own numbers.
const SHORT: usize = 130;
/// In a step of so many rows at the most a mistake may be told idle ([`Runs::at_each_item`]). The
/// least step of a plan for prompts has three.
const LITTLE: usize = 16;

/// **One state that goes from item to item.**
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct State {
    /// The port with the state that a run starts from.
    pub init: usize,
    /// The step that gives the state after an item.
    pub step: usize,
}

/// **How the items hang together.** A unit may keep several states, as a recurrent layer in one
/// text does: the last inputs of its convolution, and what its rule keeps.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Carried {
    /// Each state once.
    pub states: Vec<State>,
    /// By item: whether it goes on from the item before it, in every state.
    pub on: Vec<bool>,
}

/// A unit that keeps a state for requests of one row each: every item is a run of its own. `None`
/// for a unit without a state that it stores.
#[must_use]
pub fn of_one_row(shape: &Shape, nodes: &[OpNode]) -> Option<Carried> {
    let stored = |j: usize| shape.outputs.iter().any(|o| o.of == OpArg::Body(j));
    let kept = nodes.iter().enumerate();
    let states: Vec<State> = kept
        .filter_map(|(step, node)| match (&node.op, node.args.first()) {
            (Op::ConvShift { .. } | Op::GatedDelta { .. }, Some(OpArg::Input(init)))
                if stored(step) =>
            {
                Some(State { init: *init, step })
            }
            _ => None,
        })
        .collect();
    (!states.is_empty()).then(|| Carried {
        states,
        on: vec![false; shape.items],
    })
}

/// One judged item, with all that it reads.
struct Kept {
    item: usize,
    /// By port its own numbers; none at a shared port, nor at a state's.
    own: Vec<Vec<f64>>,
    /// The exact states before it.
    state: States,
    /// The exact states after it, for whatever reads one that the unit does not store.
    after: States,
}

/// **The numbers of each state of the unit**, in the order of [`Carried::states`]; empty for one
/// that is none.
type States = Vec<Vec<f64>>;

/// `states` with `x` for state `s`.
fn with(states: &States, s: usize, x: &[f64]) -> States {
    let mut all = states.clone();
    all[s] = x.to_vec();
    all
}

/// A run of one launch: its row, the items that are judged, and how many items the row has if it is
/// one of several.
struct Laid {
    run: usize,
    row: String,
    judged: Vec<usize>,
    several: usize,
}

/// What the exact values are worked out from.
struct Body<'a> {
    shape: &'a Shape,
    carried: &'a Carried,
    runs: Vec<Range<usize>>,
    nodes: Vec<OpNode>,
    members: Vec<Option<usize>>,
    shared: Vec<Option<Vec<f64>>>,
}

/// The unit while it is asked.
struct Runs<'a> {
    on: &'a mut dyn Unit,
    body: Body<'a>,
    /// The listed mistakes, by step, with the row that refused each.
    mistakes: Vec<Planted>,
    /// By output: the row that refuses what stood there before the run.
    unwritten: Vec<Option<String>>,
    /// The mistakes, by their places in the list, that change an exact number of some judged row
    /// ([`Body::moves`]).
    moved: BTreeSet<usize>,
    /// Those that take another row's numbers, by step.
    of_two: BTreeSet<(usize, &'static str)>,
    said: Said,
    /// By how many rows a state was handed over, by the state, and by each way of [`LOST`]: the
    /// made row that refused a kernel which goes wrong that way with that state alone.
    handed: BTreeMap<(usize, usize), [Handed; LOST.len()]>,
    reached: Reached,
    /// The rows that start from a state: how many the oracle made, and how many were asked.
    with_a_state: (usize, usize),
    /// The outputs that lie where an input is, each with the items in which the numbers that stood
    /// there would have been refused.
    in_place: Vec<(usize, BTreeSet<usize>)>,
    /// Why no later unit of the run can be asked.
    broken: Option<String>,
    /// By state: the row that refuses a kernel which starts a request without one from what stands
    /// in its row of the store.
    old: Vec<Option<String>>,
    /// By state: the row that refuses a kernel which starts a request that has one from none.
    none: Vec<Option<String>>,
}

/// **The ways to go wrong within a request**: two that lose the state from one row to the next, one
/// that leaves a row out of it, and one in which a row takes what only the row after it brings.
pub const LOST: [&str; 4] = [
    "the state before a row lost",
    "the state before a run taken again",
    "a row left out of the state",
    ROW_BEHIND,
];

/// What is known of one of the ways of [`LOST`].
#[derive(Clone, Debug, Default)]
struct Handed {
    /// The row that refuses it.
    by: Option<String>,
    /// Whether some row that lets it pass stores other bytes with it. Where none does no judge
    /// could tell it: the state is the same without the row, or a head has forgotten it.
    changes: bool,
}

/// The question whether going wrong in the way `way` within `rows` rows of a request shows.
fn lost_in(way: &str, rows: usize) -> String {
    format!("{way}, in {rows} rows of a request")
}

/// **The way to go wrong with one state too many**: an ended request's state stands where a new
/// one's goes, and the new one starts from it.
pub const OLD: &str = "an old state taken by a request that begins";

/// **The way to go wrong with one state too few**: a request that goes on, at the first row of the
/// step that it has, starts from none.
pub const NONE: &str = "a state taken for none by a request that goes on";

/// The numbers of an old state of `n` numbers: no listed row has them.
fn old_state(n: usize) -> Vec<f64> {
    inputs::plain(900, 0, n)
}

/// **Asks one unit**, whose inputs are in place, and puts back what it wrote. `with_rows`: with the
/// rows that are made for each listed mistake, and the mistakes themselves.
///
/// # Errors
/// Why it has no answer.
pub fn check(
    on: &mut dyn Unit,
    shape: &Shape,
    carried: &Carried,
    with_rows: bool,
) -> Result<Said, Stop> {
    let nodes = shape
        .steps
        .iter()
        .map(UnitStep::node)
        .collect::<R<Vec<_>>>()?;
    let runs = runs_of(&carried.on)?;
    if carried.on.len() != shape.items {
        let why = format!(
            "{} items, and it is said of {} where they go on from",
            shape.items,
            carried.on.len()
        );
        return Err(Stop::NotAsked(why));
    }
    let held = |s: &State| {
        nodes.len() > s.step && shape.outputs.iter().any(|o| o.of == OpArg::Body(s.step))
    };
    if carried.states.is_empty() || !carried.states.iter().all(held) {
        return Err(Stop::NotAsked("a state that no output holds".into()));
    }
    let (shared, zeros) = shared_numbers(on, shape)?;
    let raw = vec![None; shape.ports.len()];
    let members = members(&nodes, shape.ports.len());
    let known = |s: &State| members.get(s.init).copied().flatten().is_some();
    if !carried.states.iter().all(known) {
        return Err("a state of no known size".to_string().into());
    }
    let elements = |(p, port): (usize, &Port)| match members[p] {
        Some(size) if carried.is_state(p) => size,
        _ => port.places.first().map_or(0, |of| numbers(of, port.elem)),
    };
    let ports: Vec<usize> = shape.ports.iter().enumerate().map(elements).collect();
    let live: Vec<usize> = (0..shape.items).collect();
    let given = Given {
        live: &live,
        requests: &shape.requests,
        ports: &shape.ports,
        shared: &shared,
        raw: &raw,
        members: &members,
        items: shape.items,
        tables: &[],
        absent: &shape.absent,
    };
    let joined_rows = if with_rows {
        cases(&shape.steps, &ports, &given)?
    } else {
        JoinedCases::default()
    };
    // A request alone has no neighbour.
    let common: Vec<bool> = shape.ports.iter().map(|p| p.shared).collect();
    let said = shape.said(&common);
    let over = |items: u64| {
        if with_rows {
            mistakes_over(&shape.steps, said, items)
        } else {
            Ok(vec![])
        }
    };
    let mistakes = over(runs.len() as u64)?;
    // Over one item none has another one's numbers to take.
    let alone = over(1)?;
    let of_one = |j: usize, name: &str| alone.iter().any(|(i, m)| (*i, m.name) == (j, name));
    let of_two = mistakes
        .iter()
        .filter(|(j, m)| !of_one(*j, m.name))
        .map(|(j, m)| (*j, m.name))
        .collect();
    let mistakes = mistakes.into_iter().map(|(j, m)| (j, m, None)).collect();
    let ports = shape
        .ports
        .iter()
        .filter(|p| !p.shared)
        .flat_map(|p| p.places.iter().flatten());
    let before = Image::of(
        on,
        ports
            .chain(shape.outputs.iter().flat_map(|o| o.places.iter().flatten()))
            .copied()
            .collect(),
    )?;
    let stands = if on.kernels_run() {
        before.clone()
    } else {
        numbered(shape, &before)?
    };
    let mut said = Said::default();
    rows_not_made(&mut said, joined_rows.left_out);
    let all_in = joined(
        shape
            .ports
            .iter()
            .flat_map(|p| p.places.iter().flatten())
            .copied()
            .collect(),
    );
    let lies_in = |o: &usize| {
        let all = joined(shape.outputs[*o].places.iter().flatten().copied().collect());
        without(&all, &all_in) != all
    };
    let in_place = (0..shape.outputs.len())
        .filter(lies_in)
        .map(|o| (o, BTreeSet::new()))
        .collect();
    let mut asking = Runs {
        on,
        body: Body {
            shape,
            carried,
            runs,
            nodes,
            members,
            shared,
        },
        mistakes,
        unwritten: vec![None; shape.outputs.len()],
        said,
        handed: BTreeMap::new(),
        reached: Reached::default(),
        moved: BTreeSet::new(),
        of_two,
        with_a_state: (0, 0),
        in_place,
        broken: None,
        old: vec![None; carried.states.len()],
        none: vec![None; carried.states.len()],
    };
    let homes = homes(shape, !zeros.is_empty());
    let ran = stand_in(asking.on, &homes, &zeros, true)
        .and_then(|()| asking.sets(&stands, &joined_rows.sets));
    let back = before
        .write(asking.on)
        .and_then(|()| stand_in(asking.on, &homes, &zeros, false));
    let broken = asking.broken.take();
    if !asking.on.judged_now() && broken.is_none() && back.is_ok() {
        // Which launches are made hangs on no answer, so the judge who comes later makes the same.
        return Err(Stop::Later);
    }
    ended(&mut asking.said, ran, back, broken)?;
    Ok(asking.end())
}

/// Places with zeros where made numbers have to stand, each with its format: no kernel runs there.
type Zeros = Vec<(Elem, Vec<Span>)>;

/// The numbers of the shared ports, and the [`Zeros`] among them.
fn shared_numbers(on: &mut dyn Unit, shape: &Shape) -> R<(Vec<Option<Vec<f64>>>, Zeros)> {
    let (mut shared, mut zeros) = (vec![], vec![]);
    let homes = homes(shape, !on.kernels_run());
    for port in &shape.ports {
        let of = if port.shared {
            port.places.first()
        } else {
            None
        };
        let Some(of) = of else {
            shared.push(None);
            continue;
        };
        let mut bytes = Image::of(on, of.to_vec())?.bytes(of)?;
        if !on.kernels_run() && port.elem.is_floating() && bytes.iter().all(|b| *b == 0) {
            zeros.push((port.elem, of.to_vec()));
            bytes = made(port.elem, of, &homes)?;
        }
        shared.push(Some(read(port.elem, of, &bytes, false)));
    }
    Ok((shared, zeros))
}

/// `before` with made numbers at each port of an item that holds none. Where no kernel runs nobody
/// made what the units before this one leave, and a row without numbers spoils every row after it
/// in its request.
pub(super) fn numbered(shape: &Shape, before: &Image) -> R<Image> {
    let mut all = before.clone();
    for (p, port) in shape
        .ports
        .iter()
        .enumerate()
        .filter(|(_, p)| !p.shared && !p.still && p.elem.is_floating())
    {
        for (item, of) in port
            .places
            .iter()
            .enumerate()
            .filter(|(_, of)| !of.is_empty())
        {
            if read(port.elem, of, &before.bytes(of)?, false)
                .iter()
                .any(|x| !x.is_finite())
            {
                let x = inputs::plain(2_000 + item, p, numbers(of, port.elem));
                all.set(of, &encoded(port.elem, of, &PortNumbers::Of(x))?)?;
            }
        }
    }
    Ok(all)
}

/// Writes the made numbers over the places `zeros`, or zeros again.
fn stand_in(on: &mut dyn Unit, homes: &Homes, zeros: &[(Elem, Vec<Span>)], put: bool) -> R<()> {
    for (elem, of) in zeros {
        let mut image = Image::of(on, of.clone())?;
        let size = image.bytes(of)?.len();
        image.set(
            of,
            &if put {
                made(*elem, of, homes)?
            } else {
                vec![0; size]
            },
        )?;
        image.write(on)?;
    }
    Ok(())
}

/// The runs, by the items that go on from the one before.
fn runs_of(on: &[bool]) -> R<Vec<Range<usize>>> {
    if on.first().is_none_or(|on| *on) {
        return Err("no item, or a first one that goes on from another".into());
    }
    let starts: Vec<usize> = (0..on.len()).filter(|i| !on[*i]).collect();
    let ends = starts.iter().skip(1).copied().chain([on.len()]);
    Ok(starts
        .iter()
        .copied()
        .zip(ends)
        .map(|(a, b)| a..b)
        .collect())
}

impl Carried {
    /// Whether port `p` holds a state that a run starts from.
    fn is_state(&self, p: usize) -> bool {
        self.states.iter().any(|s| s.init == p)
    }

    /// `what` said of state `s`: by its port where the unit has several.
    fn named(&self, what: &str, s: usize) -> String {
        match &self.states[..] {
            [_] => what.to_string(),
            all => format!("{what}, of the state at port {}", all[s].init),
        }
    }

    /// **A made row as requests may have it.** A request has each of its states or none of them,
    /// and from its second row on each goes on. The rows of a joined unit fill up one state's row
    /// with another's, so one may say both: then it is asked as a request that has them and as one
    /// that begins.
    fn whole(&self, input_case: &InputCase) -> Vec<InputCase> {
        if self.states.len() < 2 {
            return vec![input_case.clone()];
        }
        let mut row = input_case.clone();
        for item in row.items.iter_mut().skip(1) {
            for s in &self.states {
                if let Some(x) = item.get_mut(s.init) {
                    *x = PortNumbers::Before;
                }
            }
        }
        let first = |of: &InputCase, s: &State| of.items[0].get(s.init).cloned();
        let nothing = |s: &&State| first(&row, s) == Some(PortNumbers::Nothing);
        let begins = self.states.iter().filter(nothing).count();
        if begins == 0 || begins == self.states.len() {
            return vec![row];
        }
        let all = |x: &dyn Fn(PortNumbers) -> PortNumbers| {
            let mut row = row.clone();
            for s in &self.states {
                let was = std::mem::replace(&mut row.items[0][s.init], PortNumbers::Held);
                row.items[0][s.init] = x(was);
            }
            row
        };
        let has = all(&|x| {
            if x == PortNumbers::Nothing {
                PortNumbers::Held
            } else {
                x
            }
        });
        vec![has, all(&|_| PortNumbers::Nothing)]
    }
}

impl Body<'_> {
    /// How many states the unit keeps.
    fn states(&self) -> Range<usize> {
        0..self.carried.states.len()
    }

    /// The outputs that hold state `s`.
    fn holds(&self, s: usize) -> impl Iterator<Item = &Out> {
        let of = OpArg::Body(self.carried.states[s].step);
        self.shape.outputs.iter().filter(move |o| o.of == of)
    }

    /// Whether the store holds state `s` of run `r`, for it to start from.
    fn has(&self, r: usize, s: usize) -> bool {
        !self.shape.ports[self.carried.states[s].init].places[self.runs[r].start].is_empty()
    }

    /// Where run `r` leaves its state `s`, and in which format, if it starts from none.
    fn begins(&self, r: usize, s: usize) -> Option<(&[Span], Elem)> {
        let last = self.runs[r].end - 1;
        let state = self.holds(s).find(|o| !o.places[last].is_empty())?;
        (!self.has(r, s)).then_some((state.places[last].as_slice(), state.elem))
    }

    /// The items of run `r` before its last one that store a state after them: one that a prompt
    /// leaves on its way.
    fn on_the_way(&self, r: usize) -> Vec<usize> {
        let kept: Vec<_> = self.states().flat_map(|s| self.holds(s)).collect();
        let run = self.runs[r].start..self.runs[r].end - 1;
        run.filter(|item| kept.iter().any(|o| !o.places[*item].is_empty()))
            .collect()
    }

    /// An item's inputs as the oracle takes them, with the states `state`: behind the ports one
    /// more for each state, which holds it after the item.
    fn inputs<'x>(&'x self, k: &'x Kept, state: &'x States) -> UnitInputs<'x> {
        let mut inputs = operands(&self.shared, &k.own, &self.members);
        let tensor = |values: &'x [f64]| {
            Members(if values.is_empty() {
                vec![]
            } else {
                vec![Term {
                    values,
                    bounds: &[],
                }]
            })
        };
        for (s, x) in self.carried.states.iter().zip(state) {
            inputs.0[s.init] = tensor(x);
        }
        // Not known yet while it is worked out.
        let after = |s: usize| tensor(k.after.get(s).map_or(&[], Vec::as_slice));
        inputs.0.extend(self.states().map(after));
        inputs
    }

    /// The exact states after an item with these inputs. What a step makes on the way to one is
    /// rounded to its own format, as whoever hands it on has it: over a run the errors of a row
    /// that is not would be told of the state.
    fn after(&self, inputs: &UnitInputs<'_>) -> R<States> {
        let states = &self.carried.states;
        // The first `n` steps, each with its result.
        let first = |n: usize| -> R<Vec<Vec<f64>>> {
            if n == 0 {
                return Ok(vec![]);
            }
            let mut all = coral_oracle::fused::stored(
                &self.shape.steps[..n],
                std::slice::from_ref(inputs),
                &vec![None; n],
                Hidden::Rounded,
                None,
            )?;
            let steps = all.pop().ok_or("an item without a result")?;
            Ok(steps.0.into_iter().map(|v| v.values).collect())
        };
        let last = states
            .iter()
            .max_by_key(|s| s.step)
            .ok_or("a unit without a state")?;
        let Op::GatedDelta { sizes, eps } = &self.nodes[last.step].op else {
            let all = first(last.step + 1)?;
            return Ok(states.iter().map(|s| all[s.step].clone()).collect());
        };
        // By heads side by side: a step of the served size is half a million numbers, and a run has
        // thousands of steps.
        let ahead = first(last.step)?;
        let of = |a: usize| match self.nodes[last.step].args.get(a) {
            Some(OpArg::Input(p)) => Ok(inputs.0[*p].0.first().map(|m| m.values)),
            Some(OpArg::Body(j)) => Ok(Some(ahead[*j].as_slice())),
            None => Err(format!("a state's step without an operand {a}")),
        };
        let port = |a: usize| of(a)?.ok_or_else(|| format!("operand {a} has no numbers"));
        let (qkv, beta, alpha, rates, biases) = (port(1)?, port(2)?, port(3)?, port(4)?, port(5)?);
        let (none, n) = (vec![0.0; sizes.matrix()], sizes.matrix());
        let old = of(0)?;
        let head = |h: usize| {
            let state = old.map_or(none.as_slice(), |old| &old[h * n..][..n]);
            let own = sizes.qkv_of_head(qkv, h);
            let row = DeltaItem {
                qkv: &own,
                beta: &beta[h..=h],
                alpha: &alpha[h..=h],
            };
            gated_delta(
                state,
                &row,
                &rates[h..=h],
                &biases[h..=h],
                sizes.one_head(),
                *eps,
            )
            .map(|v| v.values)
        };
        let heads = par_map(sizes.v_heads, 16 * n, &head)
            .into_iter()
            .collect::<R<Vec<_>>>()?;
        let new = |s: &State| {
            if s.step == last.step {
                heads.concat()
            } else {
                ahead[s.step].clone()
            }
        };
        Ok(states.iter().map(new).collect())
    }

    /// `f` of each item of `items`, which begin a run, with what it reads: the exact states go from
    /// one to the next.
    fn walk(&self, items: Range<usize>, read: &Image, f: &mut dyn FnMut(Kept) -> R<()>) -> R<()> {
        let shape = self.shape;
        let old = |s: &State| {
            let port = &shape.ports[s.init];
            let old = &port.places[items.start];
            if old.is_empty() {
                Ok(vec![])
            } else {
                read.bytes(old).map(|b| port.elem.values(&b))
            }
        };
        let mut state: States = self.carried.states.iter().map(old).collect::<R<_>>()?;
        for item in items {
            let one = |(p, port): (usize, &Port)| {
                if port.shared || self.carried.is_state(p) {
                    Ok(vec![])
                } else {
                    read.bytes(&port.places[item])
                        .map(|b| super::read(port.elem, &port.places[item], &b, false))
                }
            };
            let own = shape.ports.iter().enumerate().map(one).collect::<R<_>>()?;
            let mut now = Kept {
                item,
                own,
                state,
                after: vec![],
            };
            let after = self.after(&self.inputs(&now, &now.state))?;
            now.after.clone_from(&after);
            f(now)?;
            state = after;
        }
        Ok(())
    }

    /// The judged items of `laid` with what they read, from the memory before the run.
    fn exact(&self, laid: &Laid, read: &Image) -> R<Vec<Kept>> {
        let last = *laid.judged.last().ok_or("a row without an item")?;
        let mut kept = vec![];
        self.walk(self.runs[laid.run].start..last + 1, read, &mut |k| {
            if laid.judged.contains(&k.item) {
                kept.push(k);
            }
            Ok(())
        })?;
        Ok(kept)
    }

    /// The outputs that `item` stores.
    fn stored(&self, item: usize) -> Vec<usize> {
        let of = &self.shape.outputs;
        (0..of.len())
            .filter(|o| !of[*o].places[item].is_empty())
            .collect()
    }

    /// What the judge says of `bytes`, by the outputs that the item stores.
    fn judged(&self, k: &Kept, bytes: &[Vec<u8>]) -> R<Vec<OutputAnswer>> {
        let of = self.stored(k.item);
        // Whatever reads a state that the item does not store reads the exact one instead
        // ([`Body::inputs`]).
        let mut nodes = self.nodes.clone();
        for (s, state) in self.carried.states.iter().enumerate() {
            let state = OpArg::Body(state.step);
            if of.iter().any(|o| self.shape.outputs[*o].of == state) {
                continue;
            }
            for arg in nodes.iter_mut().flat_map(|n| &mut n.args) {
                if *arg == state {
                    *arg = OpArg::Input(self.shape.ports.len() + s);
                }
            }
        }
        let outputs: Vec<UnitOutput> = of
            .iter()
            .map(|o| UnitOutput {
                of: self.shape.outputs[*o].of,
                elem: self.shape.outputs[*o].elem,
            })
            .collect();
        let item = UnitItem {
            number: k.item,
            inputs: self.inputs(k, &k.state),
            stored: bytes.iter().map(Vec::as_slice).collect(),
        };
        judge_on(&nodes, &outputs, &[item], &self.shape.coded_rows())
    }

    /// What a kernel stores at the items `k`, right or with one mistake, each from the state beside
    /// it: by item, and by the outputs that it stores.
    fn made(
        &self,
        k: &[(&Kept, &States)],
        hidden: Hidden,
        wrong: Option<(usize, &Mistake)>,
    ) -> R<Vec<Vec<Vec<u8>>>> {
        let inputs: Vec<_> = k.iter().map(|(k, state)| self.inputs(k, state)).collect();
        let outputs = self
            .shape
            .outputs
            .iter()
            .map(|o| UnitOutput {
                of: o.of,
                elem: o.elem,
            })
            .collect::<Vec<_>>();
        let made = kernel(&self.shape.steps, &outputs, &inputs, hidden, wrong)?;
        let only = |((k, _), all): (&(&Kept, &States), KernelOutputs)| {
            self.stored(k.item)
                .into_iter()
                .map(|o| all.0[o].0.to_vec())
                .collect()
        };
        Ok(k.iter().zip(made).map(only).collect())
    }

    /// Whether the judge refuses `bytes` at an item.
    fn refused(&self, k: &Kept, bytes: &[Vec<u8>]) -> R<bool> {
        Ok(!self.judged(k, bytes)?.iter().all(OutputAnswer::right))
    }

    /// By item, whether the judge refuses what a kernel with a mistake stores, in each way of
    /// [`in_each_way`].
    fn shows(&self, k: &[(&Kept, &States)], wrong: Option<(usize, &Mistake)>) -> R<Vec<bool>> {
        let mut one = |hidden: Hidden| -> R<Vec<bool>> {
            let made = self.made(k, hidden, wrong)?;
            k.iter()
                .zip(&made)
                .map(|((k, _), bytes)| self.refused(k, bytes))
                .collect()
        };
        in_each_way(self.shape.steps.len() > 1, k.len(), &mut one)
    }

    /// Whether the mistake `wrong`, made over the items `k` as [`Body::shows`] makes it, changes a
    /// number that one of them stores, before it is rounded to what the output holds
    /// ([`UnitOverInputs::unmoved_by`]). `n`: the items that count.
    fn moves(&self, k: &[(&Kept, &States)], wrong: (usize, &Mistake), n: usize) -> R<bool> {
        let ways: &[Hidden] = if self.shape.steps.len() > 1 {
            &[Hidden::Kept, Hidden::Rounded]
        } else {
            &[Hidden::Kept]
        };
        let inputs: Vec<_> = k.iter().map(|(k, state)| self.inputs(k, state)).collect();
        let places: Vec<usize> = (0..k.len()).collect();
        // The items by the outputs that they store: what an item does not store nobody sees.
        let mut by_outputs = BTreeMap::<Vec<usize>, Vec<usize>>::new();
        k.iter()
            .take(n)
            .enumerate()
            .for_each(|(at, (k, _))| by_outputs.entry(self.stored(k.item)).or_default().push(at));
        for (of, items) in by_outputs {
            let of = of.into_iter().map(|o| &self.shape.outputs[o]);
            let outputs: Vec<UnitOutput> = of
                .map(|o| UnitOutput {
                    of: o.of,
                    elem: o.elem,
                })
                .collect();
            let once = UnitOverInputs::of(&self.shape.steps, &outputs, &inputs)?;
            for hidden in ways {
                let same = once.unmoved_by(&places, places.len(), *hidden, wrong)?;
                if items.iter().any(|at| !same[*at]) {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Whether the judge refuses at the item of `k` what a right kernel stores that starts from the
    /// states `state` and takes the numbers of `takes`, which has the same item, in each way of
    /// [`in_each_way`].
    fn shows_as(&self, k: &Kept, state: &States, takes: &Kept) -> R<bool> {
        let mut one = |hidden: Hidden| -> R<Vec<bool>> {
            let made = self.made(&[(takes, state)], hidden, None)?;
            made.iter().map(|bytes| self.refused(k, bytes)).collect()
        };
        Ok(in_each_way(self.shape.steps.len() > 1, 1, &mut one)?[0])
    }

    /// The outputs that `item` stores, as the judge takes them.
    fn bytes_of(&self, item: usize, of: &Image) -> R<Vec<Vec<u8>>> {
        self.stored(item)
            .into_iter()
            .map(|o| held_out(false, of, &self.shape.outputs[o], item))
            .collect()
    }

    /// Puts `bytes`, what a kernel stores at `item` as the judge takes it, into `left`.
    fn leave(&self, item: usize, bytes: &[Vec<u8>], left: &mut Image) -> R<()> {
        for (o, bytes) in self.stored(item).into_iter().zip(bytes) {
            let o = &self.shape.outputs[o];
            let at = &o.places[item];
            match o.elem {
                Elem::Scaled => left.set(at, &coded::written(at, &o.elem.values(bytes))?)?,
                _ => left.set(at, bytes)?,
            }
        }
        Ok(())
    }
}

impl Runs<'_> {
    fn sets(&mut self, before: &Image, sets: &[Set]) -> R<()> {
        for set in sets {
            if set.put.is_empty() && set.beside.is_empty() {
                self.rows(before, &set.cases)?;
            } else {
                for input_case in &set.cases {
                    row_left_out(
                        &mut self.said,
                        &mut self.reached,
                        input_case,
                        "a set that writes more than its rows",
                    );
                }
            }
        }
        // The real step: its first requests and its last, each at its first row and its last.
        before.write(self.on)?;
        let n = self.body.runs.len();
        let some = (0..n).filter(|r| *r < OF_THE_STEP / 2 || *r + OF_THE_STEP / 2 >= n);
        let own = |run: usize| {
            let (first, last) = (self.body.runs[run].start, self.body.runs[run].end - 1);
            let mut judged = [vec![first], self.body.on_the_way(run), vec![last]].concat();
            judged.dedup();
            Laid {
                run,
                row: "the step's own".into(),
                judged,
                several: 0,
            }
        };
        let step: Vec<Laid> = some.map(own).collect();
        self.once(&step)?;
        before.write(self.on)?;
        self.every_row()
    }

    /// **Every row of every request of the real step, judged once**: a kernel that takes a
    /// request's rows in blocks may be wrong in one of them alone, and right at the last row again.
    fn every_row(&mut self) -> R<()> {
        let from = Instant::now();
        let (body, shape) = (&self.body, self.body.shape);
        let ports = shape
            .ports
            .iter()
            .enumerate()
            .filter(|(_, port)| !port.shared);
        let starts = |p: usize, item: usize| {
            !body.carried.is_state(p) || body.runs.iter().any(|r| r.start == item)
        };
        let own = ports.flat_map(|(p, port)| {
            port.places
                .iter()
                .enumerate()
                .filter(move |x| starts(p, x.0))
        });
        let read = Image::of(self.on, own.flat_map(|x| x.1.iter().copied()).collect())?;
        let results: Vec<Span> = joined(
            shape
                .outputs
                .iter()
                .flat_map(|o| o.places.iter().flatten())
                .copied()
                .collect(),
        );
        let all_in = joined(
            shape
                .ports
                .iter()
                .flat_map(|p| p.places.iter().flatten())
                .copied()
                .collect(),
        );
        for s in without(&results, &all_in) {
            self.on.put(s, &vec![0xff; to_usize(s.bytes)])?;
        }
        put_old_states(self.on, body, &mut (0..body.runs.len()))?;
        let was = Image::of(self.on, results.clone())?;
        self.on
            .run()
            .inspect_err(|why| self.broken = Some(format!("a launch failed: {why}")))?;
        let mut left = Image::of(self.on, results.clone())?;
        if !self.on.kernels_run() {
            for run in &body.runs {
                body.walk(run.clone(), &read, &mut |k| {
                    let made = body.made(&[(&k, &k.state)], Hidden::Rounded, None)?;
                    body.leave(k.item, &made[0], &mut left)
                })?;
            }
            left.write(self.on)?;
            left = Image::of(self.on, results)?;
        }
        if !self.on.judged_now() {
            return Ok(());
        }
        let (said, in_place) = (&mut self.said, &mut self.in_place);
        for run in &body.runs {
            body.walk(run.clone(), &read, &mut |k| {
                let bytes = body.bytes_of(k.item, &left)?;
                let answers = body.judged(&k, &bytes)?;
                let stood = body.bytes_of(k.item, &was)?;
                tell(
                    said,
                    body,
                    ("each row of the step", run.start),
                    &k,
                    answers,
                    &bytes,
                );
                for (at, o) in body.stored(k.item).into_iter().enumerate() {
                    if let Some((_, seen)) = in_place.iter_mut().find(|x| x.0 == o) {
                        let mut old = bytes.clone();
                        old[at].clone_from(&stood[at]);
                        if !body.judged(&k, &old)?[at].right() {
                            seen.insert(k.item);
                        }
                    }
                }
                Ok(())
            })?;
        }
        spent(&format!("each of {} rows judged", shape.items), from);
        self.at_each_item(&read)
    }

    /// The rows over the step's requests, one on each, as many launches as they take.
    fn rows(&mut self, before: &Image, input_cases: &[InputCase]) -> R<()> {
        let whole = |of: &InputCase| self.body.carried.whole(of);
        let input_cases: Vec<InputCase> = input_cases.iter().flat_map(whole).collect();
        let mut waiting: Vec<&InputCase> = vec![];
        for input_case in &input_cases {
            self.with_a_state.0 += usize::from(starts_from(self.body.carried, input_case));
            match (0..self.body.runs.len())
                .map(|r| self.fits(input_case, r))
                .find(|f| !matches!(f, Err(None)))
            {
                Some(Ok(())) => {
                    self.with_a_state.1 += usize::from(starts_from(self.body.carried, input_case));
                    self.reached.ran.extend(input_case.shows);
                    self.reached.brings(&input_case.brings);
                    waiting.push(input_case);
                }
                Some(Err(Some(why))) => {
                    row_left_out(&mut self.said, &mut self.reached, input_case, &why)
                }
                // What it is there for is asked under the name [`OLD`], and stays open there.
                _ if !starts_from(self.body.carried, input_case) && input_case.shows.is_empty() => {
                    self.said.left_out.push(format!(
                        "{}: no request of the step is one without a state",
                        input_case.name
                    ));
                }
                _ => {
                    let what = if starts_from(self.body.carried, input_case) {
                        "with"
                    } else {
                        "without"
                    };
                    let why = format!("no request of the step is one {what} a state");
                    self.reached.left_out.extend(input_case.shows);
                    self.said
                        .left_out
                        .push(format!("{}: {why}", input_case.name));
                }
            }
        }
        waiting.sort_by_key(|input_case| std::cmp::Reverse(input_case.items.len()));
        while !waiting.is_empty() {
            let mut free: Vec<usize> = (0..self.body.runs.len()).collect();
            let mut now = before.clone();
            let mut laid = vec![];
            let mut later = vec![];
            for input_case in waiting {
                // The shortest that takes as much of the row as any request does, one with a state
                // before one without. A row waits for it.
                let takes = |r: usize| self.body.runs[r].len().min(input_case.items.len());
                let fit = |r: &usize| self.fits(input_case, *r).is_ok();
                let most = (0..self.body.runs.len()).filter(fit).map(takes).max();
                let good = |r: &usize| {
                    (
                        self.body.states().any(|s| self.body.has(*r, s)),
                        std::cmp::Reverse(self.body.runs[*r].len()),
                    )
                };
                let fit = free
                    .iter()
                    .copied()
                    .filter(fit)
                    .filter(|r| Some(takes(*r)) == most)
                    .max_by_key(good);
                let Some(run) = fit else {
                    later.push(input_case);
                    continue;
                };
                free.retain(|r| *r != run);
                laid.push(self.lay(input_case, run, &mut now)?);
            }
            waiting = later;
            now.write(self.on)?;
            self.once(&laid)?;
        }
        Ok(())
    }

    /// Whether `row` can be written on run `r`: an error without words where another run may take
    /// it.
    fn fits(&self, input_case: &InputCase, r: usize) -> Result<(), Option<String>> {
        let carried = self.body.carried;
        let ports = &self.body.shape.ports;
        for (at, item) in input_case.items.iter().enumerate() {
            if item.len() != ports.len() {
                return Err(Some(format!(
                    "numbers for {} ports, the unit has {}",
                    item.len(),
                    ports.len()
                )));
            }
            for (p, (x, port)) in item.iter().zip(ports).enumerate() {
                let why = match x {
                    PortNumbers::Held => continue,
                    PortNumbers::From(..) => "a part of a port, which only a set may write",
                    PortNumbers::Before if carried.is_state(p) && at > 0 => continue,
                    PortNumbers::Of(_) | PortNumbers::Nothing if carried.is_state(p) && at == 0 => {
                        continue
                    }
                    _ if carried.is_state(p) => "a state in the middle of a run",
                    PortNumbers::Nothing | PortNumbers::Before => {
                        "no state, at a port that has none"
                    }
                    _ if port.shared => "every item reads it",
                    _ if port.still => "a view finds its cells by it",
                    _ => continue,
                };
                return Err(Some(format!("port {p}: {why}")));
            }
            Asking::in_bound(item, ports).map_err(Some)?;
        }
        for (s, state) in carried.states.iter().enumerate() {
            let has = self.body.has(r, s);
            match input_case.items[0][state.init] {
                PortNumbers::Held => {}
                PortNumbers::Nothing if !has => {}
                // A request that starts from none has a state from its second row on, and the row
                // stands there too.
                PortNumbers::Of(_) if has || self.body.runs[r].len() > 1 => {}
                _ => return Err(None),
            }
        }
        Ok(())
    }

    /// Writes `row` on run `r` into `now`.
    fn lay(&mut self, input_case: &InputCase, r: usize, now: &mut Image) -> R<Laid> {
        let (run, carried) = (self.body.runs[r].clone(), self.body.carried);
        let taken = input_case.items.len().min(run.len());
        let ports = &self.body.shape.ports;
        // Whether port `p` holds a state that no item but the first of a request that has one
        // reads.
        let kept = |p: usize, item: usize| {
            let mut all = carried.states.iter().enumerate();
            all.any(|(s, of)| of.init == p && (item != run.start || !self.body.has(r, s)))
        };
        let mut put = |item: usize, ports_of: &[PortNumbers]| -> R<()> {
            let own = |x: &PortNumbers| {
                !matches!(
                    x,
                    PortNumbers::Held | PortNumbers::Nothing | PortNumbers::Before
                )
            };
            for (p, x) in ports_of.iter().enumerate().filter(|(_, x)| own(x)) {
                if kept(p, item) {
                    continue;
                }
                now.lay(ports[p].elem, &ports[p].places[item], x)
                    .map_err(|e| format!("{}, port {p}: {e}", input_case.name))?;
            }
            Ok(())
        };
        for (item, x) in run.clone().zip(&input_case.items) {
            put(item, x)?;
        }
        let mut judged: Vec<usize> = run.clone().take(taken).collect();
        // The same numbers after a state that was handed on: at the next row, and at the last one,
        // which stores what it leaves.
        let last = if run.len() <= SHORT {
            run.end - 1
        } else {
            run.start + taken
        };
        for item in [run.start + taken, last] {
            if run.contains(&item) && !judged.contains(&item) {
                put(item, &input_case.items[taken - 1])?;
                judged.push(item);
            }
        }
        // A state on the way of a run whose last row is judged is judged too: what the kernel
        // handed on that far.
        if run.len() <= SHORT {
            judged.extend(self.body.on_the_way(r));
            judged.sort_unstable();
            judged.dedup();
        }
        if taken < input_case.items.len() {
            let n = input_case.items.len();
            self.said.left_out.push(format!(
                "{}: no request has {n} rows, so its first {taken} are asked",
                input_case.name
            ));
            // A step of as many rows could hold such a request. A contract that hands no state on,
            // or a step too small for one, has no such question.
            if self.body.shape.carried.is_some() && self.body.shape.items >= n {
                let longest = self.body.runs.iter().map(Range::len).max().unwrap_or(0);
                let why = format!("the longest request of the step has {longest}");
                for (s, way) in self.body.states().flat_map(|s| LOST.map(|way| (s, way))) {
                    let line = format!("{}: {why}", carried.named(&lost_in(way, n), s));
                    // Two steps of the unit may have a row of as many.
                    if !self.said.open.contains(&line) {
                        self.said.open.push(line);
                    }
                }
            }
        }
        let several = if input_case.items.len() > 1 && taken > 1 {
            taken
        } else {
            0
        };
        Ok(Laid {
            run: r,
            row: input_case.name.clone(),
            judged,
            several,
        })
    }

    /// One run of the unit with what now stands there, judged at `laid`.
    fn once(&mut self, laid: &[Laid]) -> R<()> {
        let (shape, carried) = (self.body.shape, self.body.carried);
        // Before the run: a state may be left where the old one stood.
        let mut own = vec![];
        for l in laid {
            let run = &self.body.runs[l.run];
            let states = carried.states.iter();
            own.extend(states.flat_map(|s| shape.ports[s.init].places[run.start].iter().copied()));
            let ports = shape
                .ports
                .iter()
                .enumerate()
                .filter(|(p, port)| !carried.is_state(*p) && !port.shared);
            let last = l.judged.last().copied().ok_or("a row without an item")?;
            own.extend(
                ports.flat_map(|(_, port)| port.places[run.start..=last].iter().flatten().copied()),
            );
        }
        let read = Image::of(self.on, own)?;
        let judged = || laid.iter().flat_map(|l| l.judged.iter().copied());
        let places = |item: usize| {
            shape
                .outputs
                .iter()
                .flat_map(move |o| o.places[item].iter().copied())
        };
        let results: Vec<Span> = joined(judged().flat_map(places).collect());
        let all_in = joined(
            shape
                .ports
                .iter()
                .flat_map(|p| p.places.iter().flatten())
                .copied()
                .collect(),
        );
        for s in without(&results, &all_in) {
            let size = usize::try_from(s.bytes).map_err(|e| e.to_string())?;
            self.on.put(s, &vec![0xff; size])?;
        }
        put_old_states(self.on, &self.body, &mut laid.iter().map(|l| l.run))?;
        let was = Image::of(self.on, results.clone())?;
        self.on
            .run()
            .inspect_err(|why| self.broken = Some(format!("a launch failed: {why}")))?;
        let mut left = Image::of(self.on, results.clone())?;
        if self.on.kernels_run() && !self.on.judged_now() {
            return Ok(());
        }
        let kept: Vec<Vec<Kept>> = laid
            .iter()
            .map(|l| self.body.exact(l, &read))
            .collect::<R<_>>()?;
        if !self.on.kernels_run() {
            for k in &kept {
                let own: Vec<(&Kept, &States)> = k.iter().map(|k| (k, &k.state)).collect();
                for (k, right) in k.iter().zip(self.body.made(&own, Hidden::Rounded, None)?) {
                    self.body.leave(k.item, &right, &mut left)?;
                }
            }
            left.write(self.on)?;
            left = Image::of(self.on, results)?;
        }
        if !self.on.judged_now() {
            return Ok(());
        }
        for (l, kept) in laid.iter().zip(&kept) {
            self.answers(l, kept, &left)?;
            self.not_written(l, kept, (&was, &left))?;
            self.lost(l, kept)?;
            self.taken_over(l, kept)?;
            self.taken_for_none(l, kept)?;
        }
        self.plant(laid, &kept)
    }

    /// What the unit stored, item by item.
    fn answers(&mut self, l: &Laid, kept: &[Kept], left: &Image) -> R<()> {
        let body = &self.body;
        let one = |i: usize| -> R<_> {
            let bytes = body.bytes_of(kept[i].item, left)?;
            Ok((body.judged(&kept[i], &bytes)?, bytes))
        };
        let all = par_map(kept.len(), 1 << 20, &one)
            .into_iter()
            .collect::<R<Vec<_>>>()?;
        for (k, (answers, bytes)) in kept.iter().zip(all) {
            tell(
                &mut self.said,
                &self.body,
                (&l.row, self.body.runs[l.run].start),
                k,
                answers,
                &bytes,
            );
        }
        Ok(())
    }

    /// Whether what stood in an output before the run is refused there.
    fn not_written(&mut self, l: &Laid, kept: &[Kept], (was, left): (&Image, &Image)) -> R<()> {
        for k in kept {
            for (at, o) in self.body.stored(k.item).into_iter().enumerate() {
                if self.unwritten[o].is_some() {
                    continue;
                }
                let mut bytes = self.body.bytes_of(k.item, left)?;
                bytes[at] = self.body.bytes_of(k.item, was)?.swap_remove(at);
                if !self.body.judged(k, &bytes)?[at].right() {
                    self.unwritten[o] = Some(l.row.clone());
                }
            }
        }
        Ok(())
    }

    /// **A state that is not handed on**, at the last item of a row of several: a kernel that takes
    /// a request's rows in blocks loses it from one block to the next, or leaves a row out. And at
    /// the item before the last one: a kernel that takes the row after it there, whose numbers no
    /// earlier row of the request may see.
    fn lost(&mut self, l: &Laid, kept: &[Kept]) -> R<()> {
        let Some([.., before, k]) = kept.get(..l.several) else {
            return Ok(());
        };
        let mut with_next_row = Kept {
            item: before.item,
            own: k.own.clone(),
            state: before.state.clone(),
            after: vec![],
        };
        with_next_row.after = self
            .body
            .after(&self.body.inputs(&with_next_row, &with_next_row.state))?;
        for s in self.body.states() {
            let ways = [
                (k, with(&k.state, s, &[]), k),
                (k, with(&k.state, s, &kept[0].state[s]), k),
                (k, with(&k.state, s, &before.state[s]), k),
                (before, before.state.clone(), &with_next_row),
            ];
            let handed = self.handed.entry((l.several, s)).or_default();
            for (by, (at, state, takes)) in handed.iter_mut().zip(ways) {
                if by.by.is_some() {
                    continue;
                }
                if self.body.shows_as(at, &state, takes)? {
                    by.by = Some(l.row.clone());
                } else if !by.changes {
                    let stored = |k, state| self.body.made(&[(k, state)], Hidden::Kept, None);
                    by.changes = stored(takes, &state)? != stored(at, &at.state)?;
                }
            }
        }
        Ok(())
    }

    /// **An old state under a request that begins**, at its first row: a kernel that starts from it
    /// instead of from none.
    fn taken_over(&mut self, l: &Laid, kept: &[Kept]) -> R<()> {
        let start = self.body.runs[l.run].start;
        let Some(k) = kept.first().filter(|k| k.item == start) else {
            return Ok(());
        };
        for s in self.body.states() {
            if self.old[s].is_some() {
                continue;
            }
            let Some((at, elem)) = self.body.begins(l.run, s) else {
                continue;
            };
            let old = with(&k.state, s, &old_state(numbers(at, elem)));
            if self.body.shows(&[(k, &old)], None)?[0] {
                self.old[s] = Some(l.row.clone());
            }
        }
        Ok(())
    }

    /// **No state under a request that goes on**, at its first row: a kernel that does not look
    /// whether it has one. [`Runs::lost`] asks a state that a row of the same step handed on, and a
    /// step of a row each hands none on.
    fn taken_for_none(&mut self, l: &Laid, kept: &[Kept]) -> R<()> {
        let start = self.body.runs[l.run].start;
        let Some(k) = kept.first().filter(|k| k.item == start) else {
            return Ok(());
        };
        for s in self.body.states() {
            if self.none[s].is_some() {
                continue;
            }
            if self.body.has(l.run, s) && self.body.shows(&[(k, &with(&k.state, s, &[]))], None)?[0]
            {
                self.none[s] = Some(l.row.clone());
            }
        }
        Ok(())
    }

    /// Each listed mistake that no row has shown yet, made at the judged items, with another
    /// request's row as the next one, as they were laid together, and with the next item of the
    /// unit. Of one that is not shown is noted whether it changes any exact number that a row
    /// stores.
    fn plant(&mut self, laid: &[Laid], kept: &[Vec<Kept>]) -> R<()> {
        let most = kept.iter().map(Vec::len).max().unwrap_or(0);
        // The requests' first judged rows together, then their second, and so on.
        let together = |t: usize| {
            laid.iter()
                .zip(kept)
                .filter_map(move |(l, k)| Some((l, k.get(t)?)))
                .collect()
        };
        let mut groups: Vec<Vec<(&Laid, &Kept)>> = (0..most).map(together).collect();
        let mut all: Vec<(&Laid, &Kept)> = laid
            .iter()
            .zip(kept)
            .flat_map(|(l, k)| k.iter().map(move |k| (l, k)))
            .collect();
        all.sort_unstable_by_key(|x| x.1.item);
        let meet = |w: &&[(&Laid, &Kept)]| w[0].1.item + 1 == w[1].1.item;
        groups.extend(all.windows(2).filter(meet).map(<[_]>::to_vec));
        for n in 0..self.mistakes.len() {
            for here in &groups {
                if self.mistakes[n].2.is_some() {
                    break;
                }
                let (step, mistake, _) = self.mistakes[n];
                let counts = self.counts(n, here.len());
                let own: Vec<(&Kept, &States)> = here.iter().map(|(_, k)| (*k, &k.state)).collect();
                let shown = self.body.shows(&own, Some((step, mistake)))?;
                let by = here
                    .iter()
                    .zip(shown)
                    .take(counts)
                    .find(|(_, shown)| *shown);
                self.mistakes[n].2 = by.map(|((l, _), _)| l.row.clone());
                let open = self.mistakes[n].2.is_none() && !self.moved.contains(&n);
                if open && self.body.moves(&own, (step, mistake), counts)? {
                    self.moved.insert(n);
                }
            }
        }
        Ok(())
    }

    /// How many of `rows` rows beside each other say something of the mistake at `n`: where it
    /// takes the next row's numbers the last one would take those of the first, which does not lie
    /// after it.
    fn counts(&self, n: usize, rows: usize) -> usize {
        rows - usize::from(
            self.of_two
                .contains(&(self.mistakes[n].0, self.mistakes[n].1.name)),
        )
    }

    /// **What no made row showed may be told idle only where no row of the step could show it.**
    /// The made rows are judged at some items, so here each item of the real step is asked with the
    /// one after it. In a step of more than [`LITTLE`] rows nothing is told idle: there each
    /// mistake has a row.
    fn at_each_item(&mut self, read: &Image) -> R<()> {
        let left = |n: &usize| self.mistakes[*n].2.is_none() && !self.moved.contains(n);
        let left: Vec<usize> = (0..self.mistakes.len()).filter(left).collect();
        if left.is_empty() || self.body.shape.items > LITTLE {
            self.moved.extend(left);
            return Ok(());
        }
        let mut all: Vec<Kept> = vec![];
        for run in &self.body.runs {
            self.body.walk(run.clone(), read, &mut |k| {
                all.push(k);
                Ok(())
            })?;
        }
        let own: Vec<(&Kept, &States)> = all.iter().map(|k| (k, &k.state)).collect();
        for n in left {
            let (step, mistake, _) = self.mistakes[n];
            for at in 0..own.len() {
                let two = &own[at..own.len().min(at + 2)];
                if self
                    .body
                    .moves(two, (step, mistake), self.counts(n, two.len()))?
                {
                    self.moved.insert(n);
                    break;
                }
            }
        }
        Ok(())
    }

    fn end(self) -> Said {
        let longest = self.body.runs.iter().map(Range::len).max().unwrap_or(0);
        let shape = self.body.shape;
        let (carried, runs) = (self.body.carried, 0..self.body.runs.len());
        // By state, whether some request of the step begins without it, and whether some goes on
        // from it.
        let by_state = |of: &dyn Fn(usize, usize) -> bool| -> Vec<bool> {
            let some = |s: usize| runs.clone().any(|r| of(r, s));
            self.body.states().map(some).collect()
        };
        let begins = by_state(&|r, s| self.body.begins(r, s).is_some());
        let goes_on = by_state(&|r, s| self.body.has(r, s));
        let (old, none) = (self.old.clone(), self.none.clone());
        let mut said = self.said;
        let not = |(o, seen): (usize, BTreeSet<usize>)| {
            let live = (0..shape.items).filter(|item| !shape.outputs[o].places[*item].is_empty());
            (o, live.filter(|item| !seen.contains(item)).collect())
        };
        in_place(&mut said, self.in_place.into_iter().map(not).collect());
        // The rows of a joined unit do not say what they show. Where none starts from a state,
        // nobody was asked what such a row shows.
        let still = self
            .mistakes
            .iter()
            .enumerate()
            .filter(|(n, x)| x.2.is_none() && !self.moved.contains(n));
        let unmoved = still
            .map(|(_, (step, mistake, _))| (*step, mistake.name))
            .collect();
        let no_state = self.with_a_state.0 > 0 && self.with_a_state.1 == 0;
        let reached = Reached {
            no_state,
            unmoved,
            ..self.reached
        };
        let mut said = summed(shape, said, (self.mistakes, self.unwritten), &reached);
        // A step of one row a request hands nothing on.
        if longest > 1 && self.handed.is_empty() {
            said.open
                .extend(LOST.map(|way| format!("{way}: no row of several items is laid")));
        }
        for ((rows, s), handed) in self.handed {
            for (way, by) in LOST.iter().zip(handed) {
                let what = carried.named(&lost_in(way, rows), s);
                match by {
                    Handed { by: Some(row), .. } => said.caught.push(format!("{what}: by {row}")),
                    Handed { changes: true, .. } => {
                        said.missed.push(format!("{what}: every row lets it pass"));
                    }
                    Handed { .. } => {
                        said.idle
                            .push(format!("{what}: every row stores the same with it"));
                    }
                }
            }
        }
        for (s, by) in old.into_iter().enumerate() {
            let what = carried.named(OLD, s);
            match by {
                Some(row) => said.caught.push(format!("{what}: by {row}")),
                None if begins[s] => said.missed.push(format!("{what}: every row lets it pass")),
                None => said
                    .open
                    .push(format!("{what}: no request of the step begins")),
            }
        }
        for (s, by) in none.into_iter().enumerate() {
            let what = carried.named(NONE, s);
            match by {
                Some(row) => said.caught.push(format!("{what}: by {row}")),
                None if goes_on[s] => said.missed.push(format!("{what}: every row lets it pass")),
                None => said.open.push(format!(
                    "{what}: no request of the step goes on from a state"
                )),
            }
        }
        said
    }
}

/// Whether `row` says that its request has a state.
fn starts_from(carried: &Carried, input_case: &InputCase) -> bool {
    let begins = |s: &State| matches!(input_case.items[0][s.init], PortNumbers::Nothing);
    !carried.states.iter().all(begins)
}

/// Writes an old state under each request of `runs` that begins, so that a kernel which starts from
/// it and not from none shows.
fn put_old_states(
    on: &mut dyn Unit,
    body: &Body<'_>,
    runs: &mut dyn Iterator<Item = usize>,
) -> R<()> {
    let all = runs.flat_map(|r| body.states().filter_map(move |s| body.begins(r, s)));
    for (at, elem) in all {
        let bytes: Vec<u8> = old_state(numbers(at, elem))
            .iter()
            .flat_map(|x| elem.encode(*x))
            .collect();
        let mut store = Image::of(on, at.to_vec())?;
        store.set(at, &bytes)?;
        store.write(on)?;
    }
    Ok(())
}

/// Puts into `said` what the judge says of the outputs `bytes` that the item of `k` stores, in the
/// row `row` of a request whose first item is `start`.
fn tell(
    said: &mut Said,
    body: &Body<'_>,
    (row, start): (&str, usize),
    k: &Kept,
    answers: Vec<OutputAnswer>,
    bytes: &[Vec<u8>],
) {
    for ((answer, bytes), o) in answers.into_iter().zip(bytes).zip(body.stored(k.item)) {
        said.compared += (bytes.len() / body.shape.outputs[o].elem.bytes()) as u64;
        said.pulled(&answer);
        let at = format!(
            "{row}, item {} (row {} of its request), output {o} ({})",
            k.item,
            k.item - start,
            answer.op
        );
        if let Some(w) = &answer.worst {
            if said
                .nearest
                .as_ref()
                .is_none_or(|(share, _)| w.share > *share)
            {
                said.nearest = Some((w.share, format!("{at}, element {}", w.element)));
            }
        }
        if let Some((_, why)) = answer.refused {
            let worst = answer.worst.map(|w| {
                format!(
                    "; the worst is element {}: {} is stored, {} is right, {} is allowed",
                    w.element, w.stored, w.exact, w.allowed
                )
            });
            said.faults
                .push(format!("{at}: {why}{}", worst.unwrap_or_default()));
        }
    }
}
