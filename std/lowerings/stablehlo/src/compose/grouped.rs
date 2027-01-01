//! **Where each row of a step reads its kept rows**: in a group of rows of its request, or by
//! itself. No port names the tables that say so; the launch asks for them as facts (`grouped_rows`
//! of the TPU's V4 parts), and by the shape of these facts they are found here. The text rests on
//! them, so each that it needs is asked for whole.
use super::facts::unsaid;
use super::pool::{i32_word, own_rows, Tables};
use super::view::{linear, number, sum, Not};
use coral_plan_schema::data::{AffineWire, AssertWire, LinearWire, VarWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;

/// The tables, each i32.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct RowGroups {
    /// `[groups]`: the first row of each group.
    pub group_start: BufferIxWire,
    /// `[singles]`: the rows that are read alone.
    pub single: BufferIxWire,
    /// `[rows]`: for each row the number of its group, or `groups` and the number of its place in
    /// `single`.
    pub seat: BufferIxWire,
    /// `[rows]`: the first row of the row's group. The program is not given it.
    pub front: BufferIxWire,
    /// How many groups.
    pub groups: u64,
    /// How many single rows.
    pub singles: u64,
    /// How many rows a group has at the most.
    pub many: u64,
}

const ROW: VarWire = VarWire::Dim(0);
const PLACE: VarWire = VarWire::Dim(1);

/// Whether `facts` speak of groups by a table that is none of the arrays: its words stand somewhere
/// in a buffer, and not from an array's first byte on.
fn lacks_a_table(facts: &[AssertWire]) -> bool {
    let moved = |w: &(i64, WordWire)| {
        let mut word = w.clone();
        word.1.index.constant = 0;
        word
    };
    facts.iter().any(|f| match f {
        AssertWire::AllHold {
            rank,
            bounds,
            guards,
            conclusion,
        } => {
            let begun = |a: &AffineWire| AffineWire {
                linear: a.linear.clone(),
                words: a.words.iter().map(moved).collect(),
            };
            let at_first = AssertWire::AllHold {
                rank: *rank,
                bounds: bounds.clone(),
                guards: guards.iter().map(begun).collect(),
                conclusion: begun(conclusion),
            };
            seated(&at_first).is_some()
        }
        _ => false,
    })
}

/// Word `at` of a table, if `w` is one.
fn is_at(w: &WordWire, at: &VarWire) -> bool {
    w.index == linear(0, &[(1, at.clone())])
}

/// What two facts of the law say in one shape: "a row whose seat is `from + p` has `front[t]` no
/// less than `table[p]`".
#[derive(PartialEq, Eq)]
struct Seated {
    seat: BufferIxWire,
    from: i64,
    table: BufferIxWire,
    front: BufferIxWire,
    places: u64,
}

fn seated(fact: &AssertWire) -> Option<Seated> {
    let AssertWire::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = fact
    else {
        return None;
    };
    let ([_, places], [_, _]) = (&bounds[..], &guards[..]) else {
        return None;
    };
    // `seat[t] - p - from >= 0` is the one of the two guards that has the seat as it is.
    let lower = guards.iter().find_map(|g| match &g.words[..] {
        [(1, seat)] if is_at(seat, &ROW) && g.linear.terms == [(-1, PLACE)] => {
            Some((seat.buffer, -g.linear.constant))
        }
        _ => None,
    });
    let (seat, from) = lower?;
    if !conclusion.linear.terms.is_empty() || conclusion.linear.constant != 0 {
        return None;
    }
    let of = |sign: i64, at: &VarWire| {
        let mut found = (conclusion.words.iter()).filter(|w| w.0 == sign && is_at(&w.1, at));
        found.next().map(|w| w.1.buffer)
    };
    (conclusion.words.len() == 2).then_some(())?;
    Some(Seated {
        seat,
        from,
        front: of(1, &ROW)?,
        table: of(-1, &PLACE)?,
        places: number(places).and_then(|n| u64::try_from(n).ok())?,
    })
}

/// How many rows a group of `table` has at the most: of "a row whose seat is `p` is before
/// `table[p] + many`".
fn many(facts: &[AssertWire], table: BufferIxWire) -> Option<u64> {
    facts.iter().find_map(|f| match f {
        AssertWire::AllHold { conclusion, .. } => match &conclusion.words[..] {
            [(1, w)]
                if w.buffer == table
                    && is_at(w, &PLACE)
                    && conclusion.linear.terms == [(-1, ROW)] =>
            {
                u64::try_from(conclusion.linear.constant)
                    .ok()?
                    .checked_add(1)
            }
            _ => None,
        },
        _ => None,
    })
}

/// The tables of the groups in which the rows of a step read, if its launch has such; an error
/// where it says too little of them. `rows` gives how many words a table of rows has.
pub(super) fn of(
    facts: &[AssertWire],
    tables: &Tables,
    items: &LinearWire,
    rows: impl FnOnce(BufferIxWire) -> Option<u64>,
) -> Result<Option<RowGroups>, Not> {
    // A unit of several layers may say the law once for each.
    let mut all: Vec<Seated> = vec![];
    for one in facts.iter().filter_map(seated) {
        if !all.contains(&one) {
            all.push(one);
        }
    }
    let two = "more tables of groups than one step has";
    let (b, a) = match (all.pop(), all.pop(), all.is_empty()) {
        (None, _, _) if lacks_a_table(facts) => {
            // Without them every row would be read alone: right, slow, and nobody would see why.
            return Err("the launch names groups of its rows, and the list of arrays lacks a table of theirs: the seats, the groups' first rows, the single rows or the first row of each row's group");
        }
        (None, _, _) => return Ok(None),
        (Some(b), Some(a), true) if (a.seat, a.front) == (b.seat, b.front) => (b, a),
        _ => return Err(two),
    };
    let (groups, singles) = if a.from == 0 { (a, b) } else { (b, a) };
    let behind = i64::try_from(groups.places).ok();
    if groups.from != 0 || Some(singles.from) != behind {
        return Err(two);
    }
    let none = "nothing says how many rows a group has";
    let g = RowGroups {
        group_start: groups.table,
        single: singles.table,
        seat: groups.seat,
        front: groups.front,
        groups: groups.places,
        singles: singles.places,
        many: many(facts, groups.table).ok_or(none)?,
    };
    if many(facts, singles.table) != Some(1) {
        return Err("a place for single rows that has room for more");
    }
    let rows = rows(g.seat).ok_or("a table of seats that is no list")?;
    let wanted = law(&g, tables, items, rows)?;
    match unsaid(facts, wanted)? {
        Some(why) => Err(why),
        None => Ok(Some(g)),
    }
}

/// What the text rests on. Each live row has one seat; where that is a group, the row is one of the
/// `many` from the group's first one on, and that one is of the row's own request, so the first
/// one's position tells the pages of all; where it is a single place, the row itself stands there.
fn law(
    g: &RowGroups,
    tables: &Tables,
    items: &LinearWire,
    rows: u64,
) -> Result<Vec<(AssertWire, Not)>, Not> {
    let large = "tables of groups of more than 64 bits";
    let signed = |n: u64| i64::try_from(n).map_err(|_| large);
    let (groups, singles, many) = (signed(g.groups)?, signed(g.singles)?, signed(g.many)?);
    let all = groups.checked_add(singles).ok_or(large)?;
    let hold = |bounds: Vec<LinearWire>, guards: Vec<AffineWire>, conclusion| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    };
    let seat = i32_word(g.seat, 0, ROW);
    let front = i32_word(g.front, 0, ROW);
    let no_seat = "nothing says that every live row has a seat";
    let mut wanted = vec![
        (
            hold(
                vec![items.clone()],
                vec![],
                sum(0, &[], &[(1, seat.clone())]),
            ),
            no_seat,
        ),
        (
            hold(
                vec![linear(signed(rows)?, &[])],
                vec![],
                sum(all - 1, &[], &[(-1, seat.clone())]),
            ),
            no_seat,
        ),
    ];
    for (table, from, places, many, why) in [
        (
            g.group_start,
            0,
            groups,
            many,
            "nothing says that a row of a group stands behind its first one",
        ),
        (
            g.single,
            groups,
            singles,
            1,
            "nothing says that a single place has the row that sits there",
        ),
    ] {
        let first = i32_word(table, 0, PLACE);
        let guards = [1, -1].map(|s| sum(-s * from, &[(-s, PLACE)], &[(s, seat.clone())]));
        for conclusion in [
            sum(0, &[], &[(1, first.clone())]),
            sum(0, &[(1, ROW)], &[(-1, first.clone())]),
            sum(many - 1, &[(-1, ROW)], &[(1, first.clone())]),
            sum(0, &[], &[(1, front.clone()), (-1, first.clone())]),
            sum(0, &[], &[(-1, front.clone()), (1, first.clone())]),
        ] {
            let bounds = vec![items.clone(), linear(places, &[])];
            wanted.push((hold(bounds, guards.to_vec(), conclusion), why));
        }
    }
    let begins = i32_word(tables.starts, 0, PLACE);
    let of_its_own = hold(
        vec![items.clone(), tables.requests.clone()],
        own_rows(tables.starts, &PLACE).to_vec(),
        sum(0, &[], &[(1, front), (-1, begins)]),
    );
    wanted.push((
        of_its_own,
        "nothing says that a group's rows are of one request",
    ));
    Ok(wanted)
}
