//! **The search of each port's cells against the stated reads, run by the author of an outside
//! library on theirs** (`coral-ports-read`): each kernel of this session's device at sizes
//! that it is declared for passes, and a contract that leaves out a read is named by kernel,
//! buffer, port and cell. Test runs, not verified.
#![allow(
    clippy::expect_used,
    clippy::panic,
    reason = "integration test target: helpers fail the test loudly"
)]
use coral::author::kernel::KernelDeclarations;
use coral_ports_read::{cells, ports_read, PortsAsk, KernelAnswer, KernelAsks, NoKernel};
use external_session_run::kernels::{Declared as Session, KERNELS};
use external_session_run::pages::PAGE_KERNELS;

/// The sizes at which each kernel of the device is asked: vocabulary and rows for the three of a
/// step, and length, rows, requests, rows a page, bytes a page and slots for the two over pages.
fn kernels() -> Vec<KernelAsks> {
    let step = [[64, 1], [64, 4], [4_096, 32]].map(|s| s.to_vec());
    let paged = [[8, 4, 2, 1, 32, 4], [16, 8, 4, 2, 128, 4]].map(|s| s.to_vec());
    let of = |name: &str, sizes: &[Vec<i64>]| KernelAsks {
        name: name.to_string(),
        rows: 1,
        barred: vec![],
        asks: sizes
            .iter()
            .map(|s| PortsAsk {
                name: name.to_string(),
                row: 0,
                sizes: s.clone(),
            })
            .collect(),
    };
    let first = KERNELS.into_iter().map(|k| of(k.name(), &step));
    first
        .chain(PAGE_KERNELS.into_iter().map(|k| of(k.name(), &paged)))
        .collect()
}

/// The device's answer, its buffers named by their numbers.
fn declared(name: &str, row: u64, size: &[i64]) -> Option<Result<KernelAnswer, NoKernel>> {
    let kernel = Session::declared(name, row, size)?;
    let buffers = (0..kernel.roles.len()).map(|b| format!("b{b}")).collect();
    Some(Ok(KernelAnswer { kernel, buffers }))
}

#[test]
fn each_port_of_the_sessions_kernels_lies_in_a_stated_read() {
    let all = kernels();
    let found = ports_read(&all, &declared);
    found.print("external:session");
    assert_eq!(found.counts(), [all.len(), 0, 0, 0]);
    assert_eq!(found.refused(), Vec::<String>::new());
}

/// **Planted: the look-up kernel's contract without the reads of its first port's buffer.** The
/// search names the kernel, the buffer, the port and the cell.
#[test]
fn a_contract_that_leaves_out_a_read_is_named() {
    let name = KERNELS[0].name();
    let cut = |n: &str, row: u64, size: &[i64]| {
        let mut d = declared(n, row, size)?.ok()?;
        let first = d.kernel.contract.inputs.first().map(cells)?;
        let b = first.first()?.cells[0].buffer.0;
        for e in &mut d.kernel.contract.events {
            e.reads.retain(|r| r.cells.iter().all(|c| c.buffer.0 != b));
        }
        Some(Ok(d))
    };
    let k = [KernelAsks {
        name: name.to_string(),
        rows: 1,
        barred: vec![],
        asks: vec![PortsAsk {
            name: name.to_string(),
            row: 0,
            sizes: vec![64, 4],
        }],
    }];
    assert_eq!(ports_read(&k, &declared).refused(), Vec::<String>::new());
    let planted = ports_read(&k, &cut).refused();
    println!("PLANTED {name} without the reads of its first port's buffer: {planted:?}");
    assert!(
        planted
            .iter()
            .any(|t| t.starts_with(&format!("{name} b")) && t.contains(" port 0: PORT ")),
        "{planted:?}"
    );
}
