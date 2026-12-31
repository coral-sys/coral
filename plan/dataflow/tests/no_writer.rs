//! The writer of a library whose kernels have no tables of their own finds none in any plan and
//! answers for no launch.
use coral_plan_ir::ids::BufferIx;
use coral_plan_dataflow::table_writer::{ChosenPlan, CopiedPart, OwnTables, TableWriter};
use coral_plan_dataflow::with_writers::NoWriter;
use coral_spec::model::value::WordKindData::I32;

#[test]
fn a_library_without_a_writer_has_no_table_and_answers_for_no_launch() {
    let at = (0, I32);
    let own = OwnTables {
        starts: at,
        cuts: at,
        kept: at,
        last: at,
        rows: 1,
        live: 0,
        steps: 1,
    };
    let copy = CopiedPart {
        dev: BufferIx(0),
        start: 0,
        end: 64,
    };
    let p = ChosenPlan {
        own,
        page: 64,
        most: 64,
        units: 2,
        len: 64,
        events: &[],
        copy,
    };
    assert!(matches!(NoWriter::find(&p, &[]), Ok(None)));
    assert_eq!(NoWriter::slots(&[("pool", 0)]), None);
    assert!(NoWriter.list_columns().is_empty());
    assert_eq!(
        NoWriter.is_bound(&p, &[], &[], BufferIx(0)),
        Err("no kernel of the library has tables of its own")
    );
}
