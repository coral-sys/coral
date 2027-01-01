//! **The tables of a recurrent layer's step, found** (`find_states`): the four that the call is
//! handed are whole arguments of the program, and the contract asks of them, of its launch, all
//! that the pinned kernel may rest on. What is missing is refused by its name.
use super::super::asked::{Asked, No};
#[cfg(verus_keep_ghost)]
use super::super::blocks::{has_types, lemma_has_types};
#[cfg(verus_keep_ghost)]
use super::super::note::ModuleValues;
use super::super::origin::Steps;
use super::super::pool::check_numbers;
use super::super::pool::facts::SlotWords;
use super::super::pool::flat::is_param;
#[cfg(verus_keep_ghost)]
use super::super::pool::flat::param_sum;
use super::super::pool::step::{find_taken, is_index, Taken};
#[cfg(verus_keep_ghost)]
use super::super::pool::{
    facts::has_both,
    numbers_fit,
    step::{is_taken, lemma_table_there},
};
use super::super::stepped::CallSeen;
#[cfg(verus_keep_ghost)]
use super::super::stepped::step_arrays;
use super::facts::{asks_some, check_states, StatesSeen};
#[cfg(verus_keep_ghost)]
use super::facts::states_fit;
#[cfg(verus_keep_ghost)]
use super::port::{lemma_call_right, states_there, takes_tables, StateTables};
#[cfg(verus_keep_ghost)]
use super::view::stands;
use crate::ir::{Module, Val};
#[cfg(verus_keep_ghost)]
use crate::ir::float_format;
#[cfg(verus_keep_ghost)]
use crate::meaning::{border::*, unit::*, wire::*, RunsOwn};
#[cfg(verus_keep_ghost)]
use crate::proofs::{recurrent_call::*, recurrent_left::*, recurrent_step::*};
use coral_plan_schema::data::PortWire;
#[cfg(verus_keep_ghost)]
use coral_spec::execution::{
    kernel_contract::*,
    memory::{Args, Mem, ParamId},
};
use vstd::prelude::*;

verus! {

/// The tables of a step, as the contract speaks of them and as the program takes them.
#[cfg_attr(not(verus_keep_ghost), allow(dead_code, reason = "read by proofs, too"))]
#[derive(Clone, Copy)]
pub(crate) struct StatesFound {
    /// As the contract does.
    pub t: StatesSeen,
    /// The unit that each request starts from.
    pub from: Taken,
    /// The one that it leaves its state in.
    pub to: Taken,
    /// Whether it has a state.
    pub has: Taken,
    /// Its first row.
    pub starts: Taken,
    /// Rows that the call takes.
    pub rows: u64,
}

impl StatesFound {
    /// The same for what is said of them.
    pub(crate) open spec fn tables(self, f: ModuleValues, chip: int) -> StateTables {
        StateTables {
            t: self.t,
            from: self.from.table(f),
            to: self.to.table(f),
            has: self.has.table(f),
            starts: self.starts.table(f),
            rows: self.rows as int,
            chip,
        }
    }
}

/// A table of so many words that the program takes whole on the chip.
fn find_words(asked: Asked<'_>, of: (&Module, &Steps<'_>), v: Val, words: u64, chip: u64) -> (r:
    Result<Taken, No>)
    requires
        of.1.right() && of.1.it() == *of.0,
    ensures
        r matches Ok(x) ==> {
            let f = of.1.values();
            &&& x.value == v && is_taken(
                of.0.program(),
                read_launch(*asked.launch),
                f,
                x,
                chip as int,
            )
            &&& f.ty(v).shape == seq![words] && !float_format(x.at.element)
        },
{
    let Some(ty) = of.1.ty(v) else {
        return Err("a table of a recurrent step that the module has not");
    };
    if ty.shape.len() != 1 || ty.shape[0] != words {
        return Err("a table of a recurrent step for another number of requests than the call's");
    }
    let x = find_taken(asked, of, v, chip)?;
    if !is_index(x.at.element) {
        return Err("a table of a recurrent step that is no index words");
    }
    proof {
        assert(of.1.values().ty(v).shape =~= seq![words]);
    }
    Ok(x)
}

/// What the contract says of the tables, with the number of the launch by which it counts the live
/// requests: one that a port of it is pinned over. Which of these it is the facts decide.
fn find_served(asked: Asked<'_>, bare: StatesSeen, rows: u64) -> (r: Result<StatesSeen, No>)
    requires
        0 < bare.requests < i64::MAX && 0 < bare.units < i64::MAX,
    ensures
        r matches Ok(t) ==> {
            &&& t == (StatesSeen { served: t.served, ..bare })
            &&& forall|m: Mem, args: Args| #[trigger]
                ints_hold(read_asserts(asked.facts@), m, args) ==> stands(t, m, args) && t.live(
                    args,
                ) <= rows
        },
{
    let ports: &Vec<PortWire> = &asked.contract.inputs;
    let mut why = "a recurrent step whose requests no number of the launch counts";
    let mut i: usize = 0;
    while i < ports.len()
        invariant
            0 < bare.requests < i64::MAX && 0 < bare.units < i64::MAX,
        decreases ports.len() - i,
    {
        if let Some(pin) = &ports[i].pin {
            if let Some(served) = is_param(&pin.count) {
                let t = StatesSeen { served, ..bare };
                let own = SlotWords {
                    table: bare.starts,
                    rows: bare.rows,
                    pages: served,
                    positions: 1,
                };
                if check_numbers(asked, &own, rows, bare.requests) {
                    match check_states(asked.facts, &t) {
                        Ok(()) => {
                            proof {
                                lemma_stands(asked, t, own, rows);
                            }
                            return Ok(t);
                        },
                        Err(no) => why = no,
                    }
                }
            }
        }
        i += 1;
    }
    Err(why)
}

/// The ranges of the launch's numbers and the facts together.
proof fn lemma_stands(asked: Asked<'_>, t: StatesSeen, own: SlotWords, rows: u64)
    requires
        own.rows == t.rows && own.pages == t.served && 0 < t.requests < i64::MAX,
        numbers_fit(read_asserts(asked.facts@), own, rows as int, t.requests as int),
        forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(asked.facts@), m, args) && t.has_numbers(args) && 0 <= t.on(args)
                <= t.requests ==> states_fit(t, m, args),
    ensures
        forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(asked.facts@), m, args) ==> stands(t, m, args) && t.live(args)
                <= rows,
{
    assert forall|m: Mem, args: Args| #[trigger]
        ints_hold(read_asserts(asked.facts@), m, args) implies stands(t, m, args) && t.live(args)
        <= rows by {
        assert(has_both(own, args) && 0 <= t.on(args) <= t.requests && t.live(args) <= rows) by {
            reveal(numbers_fit);
        }
        assert(t.has_numbers(args));
    }
}

/// **The tables of the call's step, by the module's values for them**: the program takes them
/// there, and the contract asks of them all that the kernel may rest on wherever a launch has a
/// row.
///
/// # Errors
/// What of the arrays or of the contract is another, by its name.
pub(crate) fn find_states(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    call: &CallSeen,
    chip: u64,
) -> (r: Result<StatesFound, No>)
    requires
        asked.right() && of.1.right() && of.1.it() == *of.0,
    ensures
        r matches Ok(x) ==> {
            let (p, k, f) = (of.0.program(), read_contract(*asked.contract), of.1.values());
            let (z, a) = (call.sizes(), step_arrays(f, call.operands));
            &&& states_there(p, k, x.tables(f, chip as int)) && takes_tables(
                x.tables(f, chip as int),
                z,
                a,
            )
            &&& x.to.value == call.operands.to && is_taken(p, launch_of(k), f, x.to, chip as int)
            &&& x.t.requests == call.requests && x.t.units == call.units
            &&& 0 < x.t.units < i64::MAX
        },
{
    if call.requests == 0 || call.requests >= i64::MAX as u64 || call.units == 0 || call.units
        >= i64::MAX as u64 {
        return Err(
            "a recurrent step of no requests or units, or of more than a contract's numbers",
        );
    }
    let from = find_words(asked, of, call.operands.from, call.requests, chip)?;
    let to = find_words(asked, of, call.operands.to, call.requests, chip)?;
    let has = find_words(asked, of, call.operands.has, call.requests, chip)?;
    let starts = find_words(asked, of, call.operands.starts, call.requests + 1, chip)?;
    let items = &asked.contract.items;
    let Some(rows) = is_param(&items.linear) else {
        return Err("a recurrent step whose rows no number of the launch counts");
    };
    if !items.words.is_empty() {
        return Err("a recurrent step whose rows no number of the launch counts");
    }
    let bare = StatesSeen {
        from: from.at,
        to: to.at,
        has: has.at,
        starts: starts.at,
        rows,
        served: 0,
        requests: call.requests,
        units: call.units,
    };
    let t = find_served(asked, bare, call.rows)?;
    let x = StatesFound { t, from, to, has, starts, rows: call.rows };
    proof {
        lemma_found(asked, of, *call, x, chip as int);
    }
    Ok(x)
}

/// What was asked one by one is the whole.
proof fn lemma_found(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    call: CallSeen,
    x: StatesFound,
    chip: int,
)
    requires
        asked.right() && of.1.right() && of.1.it() == *of.0,
        ({
            let (f, l, t) = (of.1.values(), read_launch(*asked.launch), x.t);
            let (p, o) = (of.0.program(), call.operands);
            &&& x.from.value == o.from && x.to.value == o.to && x.has.value == o.has
                && x.starts.value == o.starts
            &&& is_taken(p, l, f, x.from, chip) && is_taken(p, l, f, x.to, chip)
            &&& is_taken(p, l, f, x.has, chip) && is_taken(p, l, f, x.starts, chip)
            &&& f.ty(o.from).shape == seq![t.requests] && f.ty(o.to).shape == seq![t.requests]
            &&& f.ty(o.has).shape == seq![t.requests] && f.ty(o.starts).shape == seq![
                (t.requests + 1) as u64,
            ]
            &&& !float_format(x.from.at.element) && !float_format(x.to.at.element)
            &&& !float_format(x.has.at.element) && !float_format(x.starts.at.element)
            &&& t.from == x.from.at && t.to == x.to.at && t.has == x.has.at && t.starts
                == x.starts.at
            &&& t.requests == call.requests && t.units == call.units && x.rows == call.rows
            &&& 0 < t.requests < i64::MAX && 0 < t.units < i64::MAX
            &&& asked.contract.items.words@.len() == 0 && read_linear(asked.contract.items.linear)
                == param_sum(t.rows)
        }),
        forall|m: Mem, args: Args| #[trigger]
            ints_hold(read_asserts(asked.facts@), m, args) ==> stands(x.t, m, args) && x.t.live(
                args,
            ) <= x.rows,
    ensures
        ({
            let (p, k, f) = (of.0.program(), read_contract(*asked.contract), of.1.values());
            let (z, a) = (call.sizes(), step_arrays(f, call.operands));
            &&& states_there(p, k, x.tables(f, chip)) && takes_tables(x.tables(f, chip), z, a)
            &&& is_taken(p, launch_of(k), f, x.to, chip)
        }),
{
    let (p, k, f) = (of.0.program(), read_contract(*asked.contract), of.1.values());
    let (z, a, s) = (call.sizes(), step_arrays(f, call.operands), x.tables(f, chip));
    asked.lemma_reads();
    lemma_table_there(p, k, f, x.from, chip);
    lemma_table_there(p, k, f, x.to, chip);
    lemma_table_there(p, k, f, x.has, chip);
    lemma_table_there(p, k, f, x.starts, chip);
    assert(k.items == read_affine(asked.contract.items) && k.items.words.len() == 0);
    assert(s.from.at == s.t.from.array() && s.to.at == s.t.to.array());
    assert(s.has.at == s.t.has.array() && s.starts.at == s.t.starts.array());
    assert(s.from.shape =~= seq![s.t.requests] && s.to.shape =~= seq![s.t.requests]);
    assert(s.has.shape =~= seq![s.t.requests]);
    assert(s.starts.shape =~= seq![(s.t.requests + 1) as u64]);
    assert(k.events[0].int_pre == read_asserts(asked.facts@));
    assert forall|m: Mem, args: Args| #[trigger]
        ints_hold(k.events[0].int_pre, m, args) implies stands(s.t, m, args) && s.t.live(args)
        <= s.rows by {
        assert(ints_hold(read_asserts(asked.facts@), m, args));
    }
    assert(states_there(p, k, s)) by {
        reveal(states_there);
    }
    assert(takes_tables(s, z, a)) by {
        reveal(is_taken);
        reveal(takes_tables);
    }
}

/// **The same where each launch of the contract has a row**, so that the kernel may rest on its
/// tables in each. The kernel says nothing of a step without one, and so nothing of the units that
/// it leaves alone: the bytes of a store ask this one, a node has its row.
///
/// # Errors
/// As [`find_states`], or a contract that lets a launch have no row.
#[allow(dead_code, reason = "the bytes of a store ask it, and those are the next piece")]
pub(crate) fn find_states_of_all(
    asked: Asked<'_>,
    of: (&Module, &Steps<'_>),
    call: &CallSeen,
    chip: u64,
) -> (r: Result<StatesFound, No>)
    requires
        asked.right() && of.1.right() && of.1.it() == *of.0,
    ensures
        r matches Ok(x) ==> {
            let (p, k, f) = (of.0.program(), read_contract(*asked.contract), of.1.values());
            let (z, a) = (call.sizes(), step_arrays(f, call.operands));
            &&& states_there(p, k, x.tables(f, chip as int)) && takes_tables(
                x.tables(f, chip as int),
                z,
                a,
            )
            &&& forall|rd: ByteReading| #[trigger]
                launches_say_tables((p, rd, k), z, a, chip as int)
            &&& x.to.value == call.operands.to && is_taken(p, launch_of(k), f, x.to, chip as int)
            &&& x.t.requests == call.requests && x.t.units == call.units
            &&& 0 < x.t.units < i64::MAX
        },
{
    let x = find_states(asked, of, call, chip)?;
    if !asks_some(asked.facts, x.t.rows) {
        return Err("a contract that does not say that a step has a row");
    }
    proof {
        let (p, k, f) = (of.0.program(), read_contract(*asked.contract), of.1.values());
        let (z, a, s) = (call.sizes(), step_arrays(f, call.operands), x.tables(f, chip as int));
        asked.lemma_reads();
        let facts = read_asserts(asked.facts@);
        assert(k.events[0].int_pre == facts);
        assert forall|m: Mem, args: Args| #[trigger]
            ints_hold(k.events[0].int_pre, m, args) && args.ints.contains_key(
                ParamId(s.t.rows as nat),
            ) implies 1 <= args.ints[ParamId(s.t.rows as nat)] by {
            assert(ints_hold(facts, m, args));
        }
        assert forall|rd: ByteReading| #[trigger]
            launches_say_tables((p, rd, k), z, a, chip as int) by {
            lemma_say_tables((p, rd, k), s, (z, a));
        }
    }
    Ok(x)
}

/// **Each launch gives the kernel tables that it may rest on**, in both readings, where the
/// contract says that each has a row.
proof fn lemma_say_tables(
    (p, rd, k): (Program, ByteReading, KernelContract),
    x: StateTables,
    (z, a): (StepKernelSizes, StepArrays),
)
    requires
        states_there(p, k, x) && takes_tables(x, z, a),
        forall|m: Mem, args: Args| #[trigger]
            ints_hold(k.events[0].int_pre, m, args) && args.ints.contains_key(
                ParamId(x.t.rows as nat),
            ) ==> 1 <= args.ints[ParamId(x.t.rows as nat)],
    ensures
        launches_say_tables((p, rd, k), z, a, x.chip),
{
    assert forall|run: (Args, Mem, bool, RunsOwn)| #[trigger]
        launched(p, k, run.0, run.1) implies some_tables_right(
        the_step(z, a, world(p, rd, launch_of(k), run.0, run.1, run.2, run.3), x.chip),
    ) by {
        super::port::lemma_launch(p, k, x, (run.0, run.1));
        lemma_call_right((p, rd, k), x, (z, a), run);
        reveal(some_tables_right);
    }
    reveal(launches_say_tables);
}

} // verus!
