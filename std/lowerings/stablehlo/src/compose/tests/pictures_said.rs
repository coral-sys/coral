//! How many rows a picture has, as the emitter reads it in what a launch says of its tables. The
//! facts are written here as `attends_group` of the kernels' contract parts says them.
use super::super::pool::group_said;
use super::super::view::{sum, word};
use super::by_hand::dim;
use coral_plan_schema::data::{AssertWire, WordKindWire, WordWire};
use coral_plan_schema::ids::BufferIxWire;

/// A table: its buffer, and where in it the table begins.
type Table = (BufferIxWire, i64);

/// The ends of the groups, the first positions that rows see, and the rows' own positions.
type Tables = [Table; 3];

/// The tables as plans have them. In the second form, as a small server's plans had them, the rows'
/// positions stand in a buffer of several tables, 1,152 words in, and the two others in one each.
const FORMS: [Tables; 2] = [
    [
        (BufferIxWire(7), 0),
        (BufferIxWire(8), 0),
        (BufferIxWire(9), 0),
    ],
    [
        (BufferIxWire(846), 0),
        (BufferIxWire(840), 0),
        (BufferIxWire(3204), 1152),
    ],
];

fn at_row((buffer, begins): Table, more: i64) -> WordWire {
    word(buffer, WordKindWire::I32, begins + more, &[(1, dim(0))])
}

/// `n <= end[t + at] - of[t + at]`.
fn past(n: i64, at: i64, [end, of]: [Table; 2]) -> AssertWire {
    AssertWire::AllHold {
        rank: 1,
        bounds: vec![],
        guards: vec![],
        conclusion: sum(-n, &[], &[(1, at_row(end, at)), (-1, at_row(of, at))]),
    }
}

#[test]
fn a_picture_has_as_many_rows_as_both_facts_say() {
    for [high, low, own] in FORMS {
        let said = |facts: &[AssertWire]| group_said([&at_row(high, 0), &at_row(low, 0)], facts);
        let first = |n| past(n, 0, [high, own]);
        let behind = |n| past(n, 1, [high, own]);
        let sees = past(1, 0, [high, low]);
        assert_eq!(said(&[sees.clone(), first(256), behind(256)]), Some(256));
        assert_eq!(said(&[sees.clone(), first(4), behind(4)]), Some(4));
        // The least of the two counts.
        assert_eq!(said(&[first(256), behind(4)]), Some(4));
        assert_eq!(said(&[first(4), behind(256)]), Some(4));
        // One of them alone leaves pictures of any size at the other rows.
        assert_eq!(said(&[sees.clone(), first(256)]), None);
        assert_eq!(said(&[sees, behind(256)]), None);
        // That a row sees at least itself says nothing of a picture.
        assert_eq!(
            said(&[past(1, 0, [high, low]), past(1, 1, [high, low])]),
            None
        );
        // Two facts of two tables are no two facts of one.
        let other = (BufferIxWire(10), 0);
        assert_eq!(said(&[first(256), past(256, 1, [high, other])]), None);
    }
}
