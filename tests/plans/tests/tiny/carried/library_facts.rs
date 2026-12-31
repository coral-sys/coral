//! What the made-up convolution's program asks of its words, in the form of the kernel library's
//! contracts (`written_rows`, `rows_started_from`, `run_starts` and `rows_of_drafts` of
//! `std/kernels/contract-parts/src/recurrent.rs`). A server opens a plan only if its writer's laws
//! show each fact, and those laws are of the library's forms.
use super::*;
use coral_plan_schema::data::{FamilyWire, WordKindWire};
use coral_plan_schema::ids::BufferIxWire;

fn lin(constant: i64, terms: &[(i64, VarWire)]) -> LinearWire {
    LinearWire {
        constant,
        terms: terms.to_vec(),
        stride_terms: vec![],
    }
}

fn dim(k: i64, d: u64) -> (i64, VarWire) {
    (k, VarWire::Dim(d))
}

/// `linear`, and `k` times each word.
fn sum(linear: LinearWire, words: &[(i64, &WordWire)]) -> AffineWire {
    AffineWire {
        linear,
        words: words.iter().map(|(k, w)| (*k, (*w).clone())).collect(),
    }
}

/// The conclusion holds for every index below `bounds` that meets `guards`.
fn hold(bounds: &[LinearWire], guards: &[AffineWire], conclusion: AffineWire) -> AssertWire {
    AssertWire::AllHold {
        rank: bounds.len() as u64,
        bounds: bounds.to_vec(),
        guards: guards.to_vec(),
        conclusion,
    }
}

/// `at` is 0 at least and `most` at most, for each index below `bound`.
fn within(bound: &LinearWire, at: &WordWire, most: i64) -> [AssertWire; 2] {
    let one = |linear, k| hold(std::slice::from_ref(bound), &[], sum(linear, &[(k, at)]));
    [one(lin(0, &[]), 1), one(lin(most, &[]), -1)]
}

/// The facts of `b`, the program for `need` that keeps `keeps` states of a request.
///
/// # Errors
/// What the need or the program does not have.
pub(super) fn of(
    need: &NeedWire<'_>,
    b: &BuiltWire,
    keeps: i64,
) -> Result<Vec<AssertWire>, &'static str> {
    let (room, last) = (
        need.bucket.requests as i64,
        need.state_layout
            .and_then(|s| s.units)
            .ok_or("no store of units")? as i64
            - 1,
    );
    let piece = need.bucket.tokens > need.bucket.requests;
    let rows = VarWire::Param(need.param("rows").ok_or("no rows")?);
    let live = if piece {
        VarWire::Param(need.param("requests").ok_or("no requests")?)
    } else {
        rows.clone()
    };
    let table = |name: &str| {
        b.buffers
            .iter()
            .find(|r| r.role == name)
            .map(|r| r.buffer)
            .ok_or("no such table")
    };
    let (from, to, has, starts) = (
        table("from")?,
        table("to")?,
        table("started")?,
        table("starts")?,
    );
    let word = |buffer: BufferIxWire, index| WordWire {
        buffer,
        index,
        kind: WordKindWire::I32,
    };
    let own = |buffer| word(buffer, lin(0, &[dim(1, 0)]));
    let (all, held) = (lin(room, &[]), lin(0, &[(1, live.clone())]));
    // `keeps` words of a request in the table, and the word of the rows past the live ones.
    let places = lin(room * keeps, &[]);
    let past = |buffer, k: i64| {
        let word = word(buffer, lin(0, &[dim(1, 0), (k, live.clone())]));
        within(&lin(room * k, &[(-k, live.clone())]), &word, 0)
    };
    let held_is_named = |buffer| {
        hold(
            std::slice::from_ref(&held),
            &[],
            sum(lin(-1, &[]), &[(1, &own(buffer))]),
        )
    };
    let (first, next) = (own(starts), word(starts, lin(1, &[dim(1, 0)])));
    let run = |linear| sum(linear, &[(1, &next), (-1, &first)]);
    let mut facts = vec![];
    if piece {
        let is = |at: LinearWire, value: LinearWire| {
            let less = LinearWire {
                terms: value.terms.iter().map(|(k, v)| (-k, v.clone())).collect(),
                ..lin(0, &[])
            };
            let at = word(starts, at);
            [
                hold(&[], &[], sum(value, &[(-1, &at)])),
                hold(&[], &[], sum(less, &[(1, &at)])),
            ]
        };
        let n = lin(0, &[(1, rows)]);
        let each = std::slice::from_ref(&all);
        facts.push(hold(each, &[], sum(lin(0, &[]), &[(1, &first)])));
        facts.push(hold(each, &[], run(lin(0, &[]))));
        facts.push(hold(each, &[], sum(n.clone(), &[(-1, &next)])));
        facts.push(hold(std::slice::from_ref(&held), &[], run(lin(-1, &[]))));
        facts.extend(is(lin(0, &[]), lin(0, &[])));
        facts.extend(is(held.clone(), n.clone()));
        facts.extend(is(all.clone(), n));
    }
    facts.extend(within(&all, &own(from), last));
    facts.push(held_is_named(from));
    facts.extend(past(from, 1));
    facts.extend(within(&places, &own(to), last));
    facts.extend(past(to, keeps));
    facts.extend(within(&all, &own(has), 1));
    let family = |guards: Vec<AffineWire>, w: &WordWire| FamilyWire {
        rank: 1,
        bounds: vec![held.clone()],
        guards,
        value: sum(lin(0, &[]), &[(1, w)]),
    };
    if keeps == 1 {
        let (from, to) = (own(from), own(to));
        facts.push(held_is_named(to.buffer));
        let of = family(vec![], &to);
        facts.push(AssertWire::Distinct {
            rank: 1,
            bounds: of.bounds.clone(),
            guards: vec![],
            value: of.value.clone(),
        });
        // No request writes where another one reads, though it may where it read itself. Two units
        // differ where one is larger by 1 at least, so the fact is stated once for each of the two.
        for (larger, less) in [(&to, &from), (&from, &to)] {
            let other = sum(lin(-1, &[]), &[(1, larger), (-1, less)]);
            facts.push(AssertWire::Apart {
                left: of.clone(),
                right: family(vec![other], &from),
            });
        }
        return Ok(facts);
    }
    // With several states a request, the program cannot start one: every live request has its
    // state.
    facts.push(held_is_named(has));
    facts.push(hold(
        std::slice::from_ref(&all),
        &[],
        sum(lin(keeps, &[]), &[(-1, &next), (1, &first)]),
    ));
    // Row `j` of a request has a place, and a place that is not the empty one has its row. No two
    // of them are one.
    let steps = [held.clone(), lin(keeps, &[])];
    let place = word(to, lin(0, &[dim(keeps, 0), dim(1, 1)]));
    let (named, there) = (
        sum(lin(-1, &[]), &[(1, &place)]),
        run(lin(-1, &[dim(-1, 1)])),
    );
    facts.push(hold(&steps, std::slice::from_ref(&there), named.clone()));
    facts.push(hold(&steps, std::slice::from_ref(&named), there));
    let value = sum(lin(0, &[]), &[(1, &place)]);
    facts.push(AssertWire::Distinct {
        rank: 2,
        bounds: steps.to_vec(),
        guards: vec![named],
        value,
    });
    // No state goes to a place that a request starts from: one fact for each of a request's words,
    // since a side has one coordinate.
    for j in 0..keeps {
        let place = word(to, lin(j, &[dim(keeps, 0)]));
        let left = family(vec![sum(lin(-1, &[]), &[(1, &place)])], &place);
        facts.push(AssertWire::Apart {
            left,
            right: family(vec![], &own(from)),
        });
    }
    Ok(facts)
}
