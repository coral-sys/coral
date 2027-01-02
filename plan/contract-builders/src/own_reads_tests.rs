//! What a contract has to say of a read of its own scratch: the name that a launch needs, and each
//! name that it must not have, by the words of its refusal.
use crate::buffer::{dim, live_rows, word, Buf, OnGpu};
use crate::contract::{
    both, seen, slot, written, AskedSizes, BuildParam, Builder, LaunchBuild, ParamTakes,
};
use crate::formats::f32;
use crate::num::{num, WhyNot};
use crate::own_reads::all_of;
use crate::table::BuildTable;
use coral_plan_devices::declared::{name_not_needed, named_not_written, named_rested_on, read_untold};
use coral_plan_ir::ids::ParamIx;

/// A build of three pointers.
fn build() -> LaunchBuild {
    let param = |name| BuildParam {
        name,
        takes: ParamTakes::Pointer(None),
        range32: false,
        multiple_of: 1,
        field: None,
    };
    LaunchBuild {
        entry: "through_scratch",
        block: Some((1, 1, 1)),
        params: vec![param("x"), param("s"), param("y")],
        unread: vec![],
        masks: false,
        together: false,
        waits: false,
        table: BuildTable {
            consts: &[],
            tune: &[],
            texts: &[],
            picks: &[],
        },
        chosen: false,
    }
}

/// What the first launch does with the scratch; the second reads and writes it.
#[derive(Clone, Copy, PartialEq)]
enum First {
    Writes,
    Adds,
}

/// What a text names.
#[derive(Clone, Copy, PartialEq)]
enum Names {
    Nothing,
    /// The scratch at the first launch, by each of the two words.
    Inside,
    Changes,
    /// The scratch at the second launch, which finds what the first wrote.
    Second,
    /// The input at the first launch.
    Input,
}

/// Why the contract of two launches over one scratch buffer is refused, or how many reads it names.
fn said(first: First, names: Names) -> Result<usize, WhyNot> {
    let asked = AskedSizes {
        sizes: vec![8],
        params: vec![ParamIx(0)],
    };
    let mut b = Builder::new(asked, OnGpu { this: 0, of: 1 });
    let n = b.live("n", "ROWS", 1);
    let x = Buf::input(&mut b, "x", f32, vec![dim(n), dim(4usize)]);
    let y = Buf::output(&mut b, "y", f32, vec![dim(n), dim(4usize)]);
    let s = Buf::scratch(&mut b, "s", f32, vec![dim(8usize), dim(4usize)]);
    let given = match first {
        First::Writes => written(s),
        First::Adds => both(s),
    };
    let slots = vec![slot("x", seen(x)), slot("s", given), slot("y", written(y))];
    let one = b.launch(vec![num(1usize)], &build(), slots);
    let slots = vec![
        slot("x", seen(x)),
        slot("s", both(s)),
        slot("y", written(y)),
    ];
    let two = b.launch(vec![num(1usize)], &build(), slots);
    b.after(two, one);
    match names {
        Names::Nothing => {}
        Names::Inside => b.written_inside_at(one, all_of(s)),
        Names::Changes => b.changes_nothing_at(one, all_of(s)),
        Names::Second => b.written_inside_at(two, all_of(s)),
        Names::Input => b.written_inside_at(one, live_rows(x)),
    }
    b.in_ranges();
    b.items(n);
    let v = b.port(live_rows(x));
    let w = b.op("test/times", vec![word(2usize)], vec![v], 4usize);
    b.gives(live_rows(y), w);
    b.finish().map(|k| k.own_reads.len())
}

#[test]
fn a_read_of_scratch_is_written_earlier_or_named() {
    assert_eq!(said(First::Writes, Names::Nothing), Ok(0));
    assert_eq!(said(First::Adds, Names::Nothing), Err(read_untold()));
    assert_eq!(said(First::Adds, Names::Inside), Ok(1));
    assert_eq!(said(First::Adds, Names::Changes), Ok(1));
}

#[test]
fn a_name_is_right_and_needed() {
    // The first launch writes the scratch and does not read it.
    let needless = Err(name_not_needed());
    assert_eq!(said(First::Writes, Names::Inside), needless);
    // The second finds what the first wrote.
    assert_eq!(said(First::Writes, Names::Second), needless);
    assert_eq!(said(First::Writes, Names::Input), Err(named_rested_on()));
    // And a name at another launch is none for the read.
    assert_ne!(said(First::Adds, Names::Second), Ok(1));
    assert_ne!(named_not_written(), name_not_needed());
}
