//! The step of a recurrent layer: four nodes of a body, from the kept inputs of the convolution to
//! what the rows read of the memory, and the two stores of states.
//!
//! Row `t` of request `r` goes on from the state that the row before it left, and the request's
//! first row from unit `from[r]` of a store, or from nothing; the last row leaves its state in unit
//! `to[r]`. Both views, that of the state before and that of the state behind, are written down
//! here from the store's sizes and compared with the contract's as a whole.
use super::groups::{is_node, Arg, Expected};
use super::unit::{Stores, Unit};
use super::view::{linear, linear_form, number, pin_form, seen, sum, sum_form, word, zeros, Not, Seen};
use coral_plan_schema::data::{
    AffineWire, AssertWire, LinearWire, OperandWire, OutputWire, PinWire, PortWire, VarWire,
    ViewWire, WordKindWire, WordWire,
};
use coral_plan_schema::ids::BufferIxWire;

/// Coordinates of a view of states: the item, the member, the number and the request.
pub(super) const RANK: u64 = 4;
const ITEM: VarWire = VarWire::Dim(0);
const ELEMENT: VarWire = VarWire::Dim(2);
const REQUEST: VarWire = VarWire::Dim(3);

/// A store of states, `[units, ..]`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Sizes {
    /// How many states.
    pub units: u64,
    /// Numbers of one.
    pub numbers: u64,
    /// Bytes of a number.
    pub bytes: u64,
}

impl Sizes {
    /// The sizes of a store of this shape.
    pub(super) fn of(shape: &[u64], bytes: u64) -> Result<Self, Not> {
        let [units, rest @ ..] = shape else {
            return Err("a store of states is not [units, ..]");
        };
        let numbers = crate::builder::count(rest).ok_or("a state of more than 64 bits")?;
        Ok(Sizes {
            units: *units,
            numbers,
            bytes,
        })
    }
}

/// The tables of a step, i32: which requests it has and which states they start from.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct From {
    /// `[Q]`: the unit that a request starts from.
    pub from: BufferIxWire,
    /// `[Q]`: 1 if it has a state.
    pub has: BufferIxWire,
    /// `[Q + 1]`: the first row of each.
    pub starts: BufferIxWire,
    /// How many requests are live.
    pub requests: LinearWire,
}

/// The same for the state that a request leaves.
#[derive(Clone, PartialEq, Eq, Debug)]
pub(super) struct To {
    /// `[Q]`: the unit that a request's state goes to.
    pub to: BufferIxWire,
    /// `[Q + 1]`: the first row of each.
    pub starts: BufferIxWire,
    /// How many requests are live.
    pub requests: LinearWire,
}

fn of_request(table: BufferIxWire, more: i64, r: VarWire) -> WordWire {
    word(table, WordKindWire::I32, more, &[(1, r)])
}

/// Row `t` is one of request `r`'s.
fn own(starts: BufferIxWire) -> [AffineWire; 2] {
    let first = of_request(starts, 0, REQUEST);
    let next = of_request(starts, 1, REQUEST);
    [
        sum(0, &[(1, ITEM)], &[(-1, first)]),
        sum(-1, &[(-1, ITEM)], &[(1, next)]),
    ]
}

/// The buffer of the one word that a sum has `times` over.
fn table_of(a: &AffineWire, times: i64) -> Option<BufferIxWire> {
    let mut found = a.words.iter().filter(|w| w.0 == times);
    match (found.next(), found.next()) {
        (Some(w), None) => Some(w.1.buffer),
        _ => None,
    }
}

/// The table of first rows that a pin's two conditions name.
fn starts_of(pin: &PinWire) -> Option<BufferIxWire> {
    pin.guards.iter().find_map(|g| table_of(g, -1))
}

/// Every number of the unit that `table` names for request `r`, for item `t` and request `r` where
/// `guards` hold.
fn state_of(
    view: &ViewWire,
    z: Sizes,
    table: BufferIxWire,
    [items, requests]: [&LinearWire; 2],
    guards: Vec<AffineWire>,
) -> Result<Seen, Not> {
    let large = "a store of more than 64 bits";
    let numbers = i64::try_from(z.numbers).map_err(|_| large)?;
    let bytes = z.bytes as i64;
    let unit = numbers.checked_mul(bytes).ok_or(large)?;
    let mut cell = view.cells.first().cloned().ok_or("a value of no cell")?;
    cell.offset = sum(
        0,
        &[(bytes, ELEMENT)],
        &[(unit, of_request(table, 0, REQUEST))],
    );
    cell.width = z.bytes;
    seen(&ViewWire {
        rank: RANK,
        bounds: vec![
            items.clone(),
            linear(1, &[]),
            linear(numbers, &[]),
            requests.clone(),
        ],
        guards,
        cells: vec![cell],
        write_units: vec![],
        ..view.clone()
    })
}

/// `port` as the state that row `t`'s request starts from, or nothing where it has none.
pub(super) fn reads(port: &PortWire, items: &LinearWire, z: Sizes) -> Result<From, Not> {
    let other = "no view of the state that a row's request starts from";
    let has = seen(&port.view)?;
    let pin = port.pin.as_ref().ok_or(other)?;
    let unit = z
        .numbers
        .checked_mul(z.bytes)
        .and_then(|n| i64::try_from(n).ok());
    let tables = From {
        from: table_of(&has.offset, unit.ok_or(other)?).ok_or(other)?,
        has: table_of(&port.members, 1).ok_or(other)?,
        starts: starts_of(pin).ok_or(other)?,
        requests: pin.count.clone(),
    };
    let own = own(tables.starts).to_vec();
    let there = of_request(tables.has, 0, REQUEST);
    let from = of_request(tables.from, 0, REQUEST);
    let last = i64::try_from(z.units).map_err(|_| other)? - 1;
    let mut guards = own.clone();
    guards.extend([
        sum(-1, &[], &[(1, there.clone())]),
        sum(0, &[], &[(1, from.clone())]),
        sum(last, &[], &[(-1, from)]),
    ]);
    let pinned = PinWire {
        guards: own,
        count: tables.requests.clone(),
    };
    let bounds = [items, &tables.requests];
    let zero = zeros(&port.view);
    let same = has == state_of(&port.view, z, tables.from, bounds, guards)?
        && pin_form(pin, &zero)? == pin_form(&pinned, &zero)?
        && sum_form(&port.members, &zero)? == sum_form(&sum(0, &[], &[(1, there)]), &zero)?;
    if same {
        Ok(tables)
    } else {
        Err(other)
    }
}

/// `o` as the state that a request's last row leaves.
pub(super) fn stores(o: &OutputWire, items: &LinearWire, z: Sizes) -> Result<To, Not> {
    let other = "no store of the state that a request's last row leaves";
    let has = seen(&o.view)?;
    let pin = o.pin.as_ref().ok_or(other)?;
    let unit = z
        .numbers
        .checked_mul(z.bytes)
        .and_then(|n| i64::try_from(n).ok());
    let tables = To {
        to: table_of(&has.offset, unit.ok_or(other)?).ok_or(other)?,
        starts: starts_of(pin).ok_or(other)?,
        requests: pin.count.clone(),
    };
    let own = own(tables.starts).to_vec();
    let next = of_request(tables.starts, 1, REQUEST);
    let last = sum(1, &[(1, ITEM)], &[(-1, next)]);
    let mut guards = own.clone();
    guards.push(last.clone());
    let pinned = PinWire {
        guards: own,
        count: tables.requests.clone(),
    };
    let bounds = [items, &tables.requests];
    let zero = zeros(&o.view);
    let [live] = &o.live[..] else {
        return Err(other);
    };
    let same = has == state_of(&o.view, z, tables.to, bounds, guards)?
        && pin_form(pin, &zero)? == pin_form(&pinned, &zero)?
        && sum_form(live, &zero)? == sum_form(&last, &zero)?;
    if same {
        Ok(tables)
    } else {
        Err(other)
    }
}

/// The launch's own words for the same bytes: for each live request the whole unit that `to` names.
pub(super) fn written(view: &ViewWire, z: Sizes, to: &To) -> Result<Seen, Not> {
    let r = VarWire::Dim(0);
    let numbers = i64::try_from(z.numbers).map_err(|_| "a state of more than 64 bits")?;
    let mut cell = view.cells.first().cloned().ok_or("a value of no cell")?;
    let unit = numbers * z.bytes as i64;
    cell.offset = sum(
        0,
        &[(z.bytes as i64, ELEMENT)],
        &[(unit, of_request(to.to, 0, r))],
    );
    seen(&ViewWire {
        rank: 3,
        bounds: vec![to.requests.clone(), linear(1, &[]), linear(numbers, &[])],
        guards: vec![],
        cells: vec![cell],
        write_units: vec![],
        ..view.clone()
    })
}

/// What the program takes for true of the tables, since it writes every unit that `to` names but
/// unit 0 and counts rows by `starts`: whether the launch may rely on each. The first that it may
/// not.
pub(super) fn unsaid(facts: &[AssertWire], to: &To, held: u64, rows: &LinearWire) -> Option<Not> {
    let r = VarWire::Dim(0);
    let live = &to.requests;
    let held = i64::try_from(held).unwrap_or(i64::MAX);
    let past = {
        let mut all = linear(held, &[]);
        all.constant -= live.constant;
        all.terms
            .extend(live.terms.iter().map(|(n, v)| (-n, v.clone())));
        all
    };
    let mut dead = of_request(to.to, live.constant, r.clone());
    dead.index.terms.extend(live.terms.clone());
    let start = |more| of_request(to.starts, more, r.clone());
    let end = word(to.starts, WordKindWire::I32, held, &[]);
    let less = |a: &LinearWire| linear(a.constant, &a.terms);
    let wanted: [(Not, Vec<LinearWire>, AffineWire); 4] = [
        (
            "nothing says that a live request's state goes to a unit, which unit 0 is not",
            vec![live.clone()],
            sum(-1, &[], &[(1, of_request(to.to, 0, r.clone()))]),
        ),
        (
            "nothing says that a request past the live ones names unit 0",
            vec![past],
            sum(0, &[], &[(-1, dead)]),
        ),
        (
            "nothing says that the requests' rows stand one behind the other",
            vec![linear(held, &[])],
            sum(0, &[], &[(1, start(1)), (-1, start(0))]),
        ),
        (
            "nothing says that the last request ends at the last row",
            vec![],
            {
                let mut a = sum(0, &[], &[(1, end)]);
                let n = less(rows);
                a.linear.constant = -n.constant;
                a.linear.terms = n.terms.into_iter().map(|(n, v)| (-n, v)).collect();
                a
            },
        ),
    ];
    let form = |l: &LinearWire| linear_form(l, &[]).ok();
    let is_said = |bounds: &[LinearWire], fact: &AffineWire| {
        facts.iter().any(|f| match f {
            AssertWire::AllHold {
                bounds: of,
                guards,
                conclusion,
                ..
            } => {
                guards.is_empty()
                    && of.len() == bounds.len()
                    && of
                        .iter()
                        .zip(bounds)
                        .all(|(a, b)| form(a) == form(b) && form(a).is_some())
                    && sum_form(conclusion, &[]) == sum_form(fact, &[])
            }
            _ => false,
        })
    };
    let missing = wanted
        .iter()
        .find(|(_, bounds, fact)| !is_said(bounds, fact));
    missing.map(|m| m.0)
}

/// A recurrent layer's step, as four nodes of a body say it.
#[derive(Clone, Debug)]
pub(super) struct Step {
    /// The words of `coral/conv-step`.
    pub conv: Vec<u64>,
    /// The words of `coral/gated-delta-read`.
    pub delta: Vec<u64>,
    /// Each row's queries, keys and values.
    pub rows: OperandWire,
    /// The convolution's weight.
    pub weight: OperandWire,
    /// The write gate and the forget gate.
    pub gates: [OperandWire; 2],
    /// The logarithm of the rate of forgetting and its bias.
    pub rates: [OperandWire; 2],
    /// The stores of the kept inputs and of the memory.
    pub stores: [BufferIxWire; 2],
    /// Which states the requests start from.
    pub from: From,
    /// Where they leave them.
    pub to: BufferIxWire,
}

/// How many nodes a step is.
pub(super) const NODES: usize = 4;

/// The step whose first node is node `at` of the body; `None` where that begins no recurrent step.
pub(super) fn step(
    unit: &Unit,
    stores: &[(BufferIxWire, Stores)],
    from: &dyn Fn(u64) -> Option<(BufferIxWire, From)>,
    at: usize,
) -> Option<Step> {
    let word = |k: usize| unit.words(at + k);
    let (conv, delta) = (word(1)?, word(3)?);
    let (&[channels, taps, _], &[heads, v_heads, key, value, over, under, _]) = (conv, delta)
    else {
        return None;
    };
    let shift = [channels, taps];
    let after = [heads, v_heads, key, value, over, under];
    let lens = [
        channels.checked_mul(taps)?,
        channels,
        v_heads.checked_mul(value)?.checked_mul(key)?,
        v_heads.checked_mul(value)?,
    ];
    // Which port each store's state comes from, and how a row goes on from the one before it.
    let init = |k: usize| match unit.contract.body.get(at + k)?.args.first()? {
        OperandWire::Carry { init, .. } => from(*init).map(|(b, f)| (*init, b, f)),
        _ => None,
    };
    let ((kept_port, kept, tables), (memory_port, memory, also)) = (init(0)?, init(2)?);
    if tables != also {
        return None;
    }
    let before = |port: u64, body: usize| {
        let first = of_request(tables.starts, 0, REQUEST);
        Arg::Carry {
            init: port,
            body: at + body,
            cont: sum(-1, &[(1, ITEM)], &[(-1, first)]),
        }
    };
    let (inputs, old) = (before(kept_port, 0), before(memory_port, 2));
    let mut e = Expected::new(unit, at);
    let fits = is_node(
        &mut e,
        0,
        "coral/conv-shift",
        &shift,
        lens[0],
        &[inputs.clone(), Arg::Any("rows")],
    ) && is_node(
        &mut e,
        1,
        "coral/conv-step",
        conv,
        lens[1],
        &[inputs, Arg::Any("rows"), Arg::Any("weight")],
    ) && is_node(
        &mut e,
        2,
        "coral/gated-delta",
        &after,
        lens[2],
        &[
            old,
            Arg::Node(1),
            Arg::Any("write"),
            Arg::Any("forget"),
            Arg::Any("rate"),
            Arg::Any("bias"),
        ],
    ) && is_node(
        &mut e,
        3,
        "coral/gated-delta-read",
        delta,
        lens[3],
        &[Arg::Node(2), Arg::Node(1)],
    );
    if !fits {
        return None;
    }
    // Where the two states go.
    let leaves = |buffer: BufferIxWire, node: usize| {
        stores.iter().find_map(|(b, s)| match s {
            Stores::State { to, output } if *b == buffer => {
                let of = &unit.contract.outputs[*output].source;
                (*of == OperandWire::Body((at + node) as u64)).then_some(to)
            }
            _ => None,
        })
    };
    let (to, other) = (leaves(kept, 0)?, leaves(memory, 2)?);
    if to != other || (to.starts, &to.requests) != (tables.starts, &tables.requests) {
        return None;
    }
    let mut any = |name| e.found(name);
    Some(Step {
        conv: conv.to_vec(),
        delta: delta.to_vec(),
        rows: any("rows")?,
        weight: any("weight")?,
        gates: [any("write")?, any("forget")?],
        rates: [any("rate")?, any("bias")?],
        stores: [kept, memory],
        to: to.to,
        from: tables,
    })
}

/// Whether tables are i32 arrays for one number of requests, at least as many as may be live.
pub(super) fn of_one_step(shapes: [&[u64]; 4], most: Option<u64>) -> bool {
    match shapes {
        [[from], [to], [has], [starts]] => {
            from == to && from == has && *starts == from + 1 && most.is_some_and(|n| n <= *from)
        }
        _ => false,
    }
}

/// The number that a bound always is.
pub(super) fn fixed(l: &LinearWire) -> Option<u64> {
    u64::try_from(number(l)?).ok()
}
