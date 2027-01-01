//! **The same pair where a page has all keys and behind them all values**, as a page of long text
//! has the codes of its rows and then their scales. The two lie at two lengths of a row, and there
//! may be more such parts. Each fault is one change in the bytes of that pair.
use super::*;

/// A piece of each row: the byte of the page where that of the first row begins, and the bytes to
/// that of the next.
#[derive(Clone, Copy)]
struct Place {
    at: i64,
    row: i64,
}

/// The keys side by side, a row of `KEYS` bytes each; behind them the values, with a number more in
/// each row that is no value; and behind them a mark of a number a row.
const BY_KEYS: Place = Place { at: 0, row: KEYS };
const BY_VALUES: Place = Place {
    at: PAGE * KEYS,
    row: KEYS + W,
};
const FILL: Place = Place {
    at: BY_VALUES.at + KEYS,
    row: BY_VALUES.row,
};
const MARKS: Place = Place {
    at: PAGE * (KEYS + BY_VALUES.row),
    row: W,
};
/// The bytes of such a page.
const BYTES: i64 = PAGE * (KEYS + BY_VALUES.row + MARKS.row);

/// Contract `k` with the pool's pages laid so: keys, values, and the bytes of a page.
fn laid(mut k: ContractData, places: [Place; 2], bytes: i64) -> ContractData {
    let pool = BufferIx(of(0, 0));
    let to = |v: &mut ViewData| {
        for c in v.cells.iter_mut().chain(&mut v.write_units) {
            if c.buffer != pool {
                continue;
            }
            let sum = &mut c.offset;
            let place = places[(sum.linear.constant / KEYS) as usize];
            sum.linear.constant = place.at;
            for (n, _) in &mut sum.linear.terms {
                match *n {
                    RB => *n = place.row,
                    PB => *n = bytes,
                    _ => {}
                }
            }
            sum.words.iter_mut().for_each(|(n, _)| *n = bytes);
        }
    };
    for e in &mut k.events {
        e.reads.iter_mut().chain(&mut e.writes).for_each(to);
    }
    k.inputs.iter_mut().for_each(|q| to(&mut q.view));
    k.outputs.iter_mut().for_each(|o| to(&mut o.view));
    k
}

/// One more write of a number a row, at this place of the pages.
fn also(mut a: ContractData, place: Place, bytes: i64) -> ContractData {
    let mut v = stored(of(0, 0), 0);
    v.bounds[2] = lin(1, vec![]);
    for c in v.cells.iter_mut().chain(&mut v.write_units) {
        c.offset = sum(
            place.at,
            vec![(bytes, d(3)), (place.row, d(4)), (W, d(2))],
            vec![],
        );
    }
    a.events[0].writes.push(v);
    a
}

const PLACES: [Place; 2] = [BY_KEYS, BY_VALUES];

/// The store that fills its rows up and marks them, and the unit with what it writes beside.
fn whole(places: [Place; 2], more: &[Place], bytes: i64) -> (ContractData, ContractData) {
    let mut a = laid(store(1), places, bytes);
    let mut one = laid(unit(1), places, bytes);
    for m in more {
        a = also(a, *m, bytes);
        // The unit writes what the store does, and then what the attention does.
        one = also(one, *m, bytes);
        let n = one.events[0].writes.len();
        one.events[0].writes.swap(n - 2, n - 1);
    }
    (a, one)
}

#[test]
fn an_attention_goes_on_over_a_page_in_parts() {
    let k = laid(attention(1), PLACES, BYTES);
    for more in [&[][..], &[FILL], &[FILL, MARKS], &[MARKS]] {
        let (a, one) = whole(PLACES, more, BYTES);
        assert_eq!(says(&a, &k, &one), Ok(()), "{} more", more.len());
    }
}

/// A page of one row length for all, as before, is a page of pieces side by side.
#[test]
fn a_page_of_whole_rows_stays_what_it_was() {
    let rows = [Place { at: 0, row: RB }, Place { at: KEYS, row: RB }];
    let (a, one) = whole(rows, &[], PB);
    let k = laid(attention(1), rows, PB);
    assert_eq!(says(&a, &k, &one), Ok(()));
    assert_eq!(says(&store(1), &attention(1), &one), Ok(()));
}

/// The pair is refused where the store lays its pages so.
fn refused(places: [Place; 2], more: &[Place], bytes: i64, fault: &str) {
    let (a, one) = whole(places, more, bytes);
    let k = laid(attention(1), places, bytes);
    assert_eq!(says(&a, &k, &one), Err((1, reads_written())), "{fault}");
}

#[test]
fn values_at_the_length_of_other_rows_are_refused() {
    // The values run out of the page, into the keys of the next one.
    let long = Place {
        row: RB,
        ..BY_VALUES
    };
    refused([BY_KEYS, long], &[], PAGE * (KEYS + KEYS + W), "too long");
    // The attention reads them at another length than the store writes them.
    let (a, one) = whole(PLACES, &[], BYTES);
    let k = laid(
        attention(1),
        [
            BY_KEYS,
            Place {
                row: KEYS,
                ..BY_VALUES
            },
        ],
        BYTES,
    );
    assert_eq!(says(&a, &k, &one), Err((1, reads_written())));
}

#[test]
fn parts_that_overlap_by_one_row_are_refused() {
    let early = Place {
        at: BY_VALUES.at - KEYS,
        ..BY_VALUES
    };
    refused([BY_KEYS, early], &[], BYTES, "the values");
    let early = Place {
        at: MARKS.at - FILL.row,
        ..MARKS
    };
    refused(PLACES, &[early], BYTES, "the marks");
}

#[test]
fn a_part_that_ends_behind_the_page_is_refused() {
    refused(PLACES, &[MARKS], BYTES - 1, "by one byte");
    refused(PLACES, &[], BY_VALUES.at + 3 * BY_VALUES.row, "by a row");
}

/// Of two pieces side by side the second may not run into the first of the next row.
#[test]
fn a_piece_that_runs_into_the_next_row_is_refused() {
    let next = Place {
        at: FILL.at + W / 2,
        ..FILL
    };
    refused(PLACES, &[next], BYTES, "half a number too far");
}

/// A write at another length of a row that misses the first by chance is refused all the same: the
/// rule goes by whole parts and by rows of one length.
#[test]
fn a_write_between_two_rows_by_chance_is_refused() {
    // The values' rows of six bytes have a free number each. This write stands in that of the first
    // row and of the third, and then behind all of them.
    let between = Place {
        at: FILL.at,
        row: 2 * FILL.row,
    };
    refused(PLACES, &[between], 2 * BYTES, "in every other row");
}
