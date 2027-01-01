//! **Which rows of a step end a block of positions**, as the launch's table names them
//! (`v4_tables::closing_rows` of the TPU's parts). What is made for a block is wanted of the row
//! that ends it alone, so a program makes it for the rows of the table and for no other.
use super::facts::unsaid;
use super::pool::{i32_word, own_rows, Tables};
use super::view::{linear, number, sum, Not};
use coral_plan_schema::data::{AffineWire, AssertWire, LinearWire, VarWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;

/// The table of the rows that end a block.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(super) struct Closing {
    /// `[many]`: a row each, and -1 where there is none.
    pub which: BufferIxWire,
    /// How many it has room for.
    pub many: u64,
}

const ROW: VarWire = VarWire::Dim(0);
/// The place in the table, or a request.
const AT: VarWire = VarWire::Dim(1);

/// The table that `w` is of, if it is entry `at` of it.
fn entry(w: &WordWire, at: &VarWire) -> Option<BufferIxWire> {
    (*w == i32_word(w.buffer, 0, at.clone())).then_some(w.buffer)
}

/// The tables of "a row whose place is `k` is row `which[k]`", with the most that `k` may be: the
/// one of the rows, that of the places, and how many of them there are.
fn placed(fact: &AssertWire) -> Option<(Closing, BufferIxWire)> {
    let AssertWire::AllHold {
        bounds,
        guards,
        conclusion,
        ..
    } = fact
    else {
        return None;
    };
    let ([_, many], [one, other]) = (&bounds[..], &guards[..]) else {
        return None;
    };
    let ([(1, which)], [(1, nth)], [(-1, again)]) =
        (&conclusion.words[..], &one.words[..], &other.words[..])
    else {
        return None;
    };
    let many = number(many).and_then(|n| u64::try_from(n).ok())?;
    let which = entry(which, &AT)?;
    let nth = entry(nth, &ROW).filter(|n| Some(*n) == entry(again, &ROW))?;
    Some((Closing { which, many }, nth))
}

/// The table of how many blocks of `block` positions are closed at a row, of "a row that ends one
/// has a place", `nth[t]`.
fn closed(facts: &[AssertWire], nth: BufferIxWire, block: i64) -> Option<BufferIxWire> {
    let place = i32_word(nth, 0, ROW);
    facts.iter().find_map(|f| match f {
        AssertWire::AllHold {
            guards, conclusion, ..
        } if conclusion.words == [(1, place.clone())] => {
            let words = guards.iter().flat_map(|g| &g.words);
            let mut counts = words.filter(|w| w.0 == block);
            counts.find_map(|w| entry(&w.1, &ROW))
        }
        _ => None,
    })
}

/// The table of the rows of `tables`' requests that end a block of `block` positions. `None`: the
/// launch has none, or says too little of it. A step has up to `rows` rows.
pub(super) fn of(
    facts: &[AssertWire],
    tables: &Tables,
    items: &LinearWire,
    [block, rows]: [u64; 2],
) -> Result<Option<Closing>, Not> {
    let large = "a table of closing rows of more than 64 bits";
    let signed = |n: u64| i64::try_from(n).map_err(|_| large);
    let (block, rows) = (signed(block)?, signed(rows)?);
    for (found, nth) in facts.iter().filter_map(placed) {
        let Some(closed) = closed(facts, nth, block) else {
            continue;
        };
        let wanted = law(&found, [nth, closed], tables, items, block)?;
        if unsaid(facts, wanted)?.is_some() {
            continue;
        }
        // No place is behind the table's end. It may be said of more rows than are live.
        let most = sum(signed(found.many)? - 1, &[], &[(-1, i32_word(nth, 0, ROW))]);
        let of_all = |bounds: &[LinearWire]| match bounds {
            [b] => b == items || number(b).is_some_and(|n| n >= rows),
            _ => false,
        };
        let inside = facts.iter().any(|f| match f {
            AssertWire::AllHold {
                bounds,
                guards,
                conclusion,
                ..
            } => guards.is_empty() && *conclusion == most && of_all(bounds),
            _ => false,
        });
        if inside {
            return Ok(Some(found));
        }
    }
    Ok(None)
}

/// What the text rests on. A live row at position `p` of its request has `closed` blocks, the whole
/// ones among its `p + 1` positions; so where `p + 1` is a multiple of `block`, `p + 1` is no more
/// than `block * closed`, and the row has a place in the table. There stands the row itself, and it
/// stands at no other place.
fn law(
    of: &Closing,
    [nth, closed]: [BufferIxWire; 2],
    tables: &Tables,
    items: &LinearWire,
    block: i64,
) -> Result<Vec<(AssertWire, Not)>, Not> {
    let many = i64::try_from(of.many).map_err(|_| "a table of more than 64 bits")?;
    let hold = |bounds: Vec<LinearWire>, guards: Vec<AffineWire>, conclusion| AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds,
        guards,
        conclusion,
    };
    let place = i32_word(nth, 0, ROW);
    // `block * closed[t] - (p + 1) + more`, of row `t` at position `p` of request `r`.
    let less = |more: i64| {
        let words = [
            (block, i32_word(closed, 0, ROW)),
            (-1, i32_word(tables.all(), 0, AT)),
            (1, i32_word(tables.starts, 1, AT)),
        ];
        sum(more - 1, &[(-1, ROW)], &words)
    };
    let own = own_rows(tables.starts, &AT).to_vec();
    let of_requests = || vec![items.clone(), tables.requests.clone()];
    let mut ends = own.clone();
    ends.push(less(0));
    let why = "nothing says which rows end a block";
    // `p + 1 - block * closed[t]`: no more blocks are closed than the row has whole ones.
    let whole = {
        let words = [
            (-block, i32_word(closed, 0, ROW)),
            (1, i32_word(tables.all(), 0, AT)),
            (-1, i32_word(tables.starts, 1, AT)),
        ];
        sum(1, &[(1, ROW)], &words)
    };
    let mut wanted = vec![
        (hold(of_requests(), own.clone(), whole), why),
        (hold(of_requests(), own, less(block - 1)), why),
        (
            hold(of_requests(), ends, sum(0, &[], &[(1, place.clone())])),
            why,
        ),
    ];
    let named = i32_word(of.which, 0, AT);
    let same = |x: &WordWire, at: &VarWire| {
        [1, -1].map(|s| sum(0, &[(-s, at.clone())], &[(s, x.clone())]))
    };
    let (is_place, is_row) = (same(&place, &AT), same(&named, &ROW));
    for (guards, says) in [(&is_place, &is_row), (&is_row, &is_place)] {
        for one in says {
            let bounds = vec![items.clone(), linear(many, &[])];
            wanted.push((hold(bounds, guards.to_vec(), one.clone()), why));
        }
    }
    Ok(wanted)
}
