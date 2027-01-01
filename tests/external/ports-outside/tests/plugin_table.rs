//! **The same search on the kernels of `../plugin-table`**: the attention whose contract reads the
//! plugin's table, and the slice that stands before it in one of that example's faults. Each at the
//! sizes of that example, for which their contracts are written. Test runs, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral::author::kernel::KernelDeclarations;
use coral_ports_read::{ports_read, KernelAnswer, KernelAsks, NoKernel, PortsAsk};
use external_plugin_table_run::{alias, DeclaredWithTable, AS_DATA, BY_ANOTHER_NUMBER};
use external_session_run::kernels::ROWS;
use external_session_run::model::VOCAB;
use external_session_run::pages::PageKernel;
use external_session_run::PAGE;

/// The device's answer, its buffers named by their numbers.
fn declared(name: &str, row: u64, size: &[i64]) -> Option<Result<KernelAnswer, NoKernel>> {
    let kernel = if name == alias::NAME {
        DeclaredWithTable::<BY_ANOTHER_NUMBER>::declared(name, row, size)?
    } else {
        DeclaredWithTable::<AS_DATA>::declared(name, row, size)?
    };
    let buffers = (0..kernel.roles.len()).map(|b| format!("b{b}")).collect();
    Some(Ok(KernelAnswer { kernel, buffers }))
}

#[test]
fn each_port_of_the_plugin_tables_kernels_lies_in_a_stated_read() {
    let of = |name: &str, sizes: &[u64]| KernelAsks {
        name: name.to_string(),
        rows: 1,
        barred: vec![],
        asks: vec![PortsAsk {
            name: name.to_string(),
            row: 0,
            sizes: sizes.iter().map(|n| *n as i64).collect(),
        }],
    };
    // Length, rows, requests, rows a page, bytes a page and slots; and the slice's length and rows.
    let attention = [VOCAB, ROWS, ROWS, PAGE, 4 * VOCAB * PAGE, ROWS];
    let all = [
        of(PageKernel::Attend.name(), &attention),
        of(alias::NAME, &[VOCAB, ROWS]),
    ];
    let found = ports_read(&all, &declared);
    found.print("external:session");
    assert_eq!(found.counts(), [all.len(), 0, 0, 0]);
    assert_eq!(found.refused(), Vec::<String>::new());
}
