//! The hipBLASLt modes: `lt-query` (one pick's workspace need, from its manifest, at given rows)
//! and `lt-time` (timing only: for each line of a table, a pick's product with its inputs uploaded,
//! run 5 times and its output read back). No kernel of the probe's step runs in either.

use super::*;
use coral_driver_ffi::{LibBatch, LtRowAxis, LtTemplate, LtTemplateMat};

/// **The pick of manifest `m`, admitted on `lt` at `rows` rows as a server admits it**: the product
/// of its `lt-op` and its four `lt-matrix` lines, with the 64 bytes of its algorithm.
pub(crate) fn admit(
    lt: &LtHandle<HipblasLt>,
    m: &manifest::Manifest,
    rows: u64,
    rt: &LiveHipFfi,
) -> Result<LtPick, String> {
    let ops = m.family("lt-op");
    let op = ops.first().ok_or("no lt-op")?;
    let mats = m.family("lt-matrix");
    let mat = |name: &str| -> Result<LtTemplateMat, String> {
        let w = mats
            .iter()
            .find(|w| w.get(1).map(String::as_str) == Some(name))
            .ok_or("no lt-matrix")?;
        Ok(LtTemplateMat {
            dtype: i32_of(int(w, 2)?)?,
            rows: int(w, 3)?.unsigned_abs(),
            cols: int(w, 4)?.unsigned_abs(),
            ld: int(w, 5)?.unsigned_abs(),
            m_axis: match w.get(6).map(String::as_str) {
                Some("cols") => LtRowAxis::Cols,
                Some("fixed") => LtRowAxis::Fixed,
                other => return Err(format!("lt-matrix {name} says {other:?}")),
            },
        })
    };
    let product = LtTemplate {
        compute: i32_of(int(op, 1)?)?,
        scale: i32_of(int(op, 2)?)?,
        trans: [i32_of(int(op, 3)?)?, i32_of(int(op, 4)?)?],
        beta: match int(op, 5)? {
            0 => 0,
            1 => 1,
            other => return Err(format!("lt-op says beta {other}")),
        },
        mats: [mat("a")?, mat("b")?, mat("c")?, mat("d")?],
        batch: LibBatch::ONE,
    };
    let before = rows.checked_sub(1).ok_or("no rows")?;
    lt.admit_pick(
        &product,
        (before, rows),
        &manifest::lt_algo(m)?,
        u64::MAX,
        rt,
    )
    .map_err(|x| format!("the library refused: {x:?}"))
}

/// **The workspace query of one hipBLASLt pick** (`lt-query`): on the pinned library, the pick's
/// product built exactly from its manifest (`lt-op`, the four `lt-matrix` layouts with `rows`
/// columns where a matrix says `cols`, the 64 algorithm bytes) and checked by hipBLASLt's
/// `matmulIsAlgoSupported` at each of `--rows`; prints the status and the workspace the library
/// needs. No kernel runs.
pub(crate) fn lt_query(o: &Opts) -> Result<bool, String> {
    let entry = o.pick.as_ref().ok_or("--pick ENTRY is required")?;
    let m = manifest::read(
        &o.kernels
            .join("hipblaslt/manifests")
            .join(format!("{entry}.manifest")),
    )?;
    let max_ws = m
        .family("lt-workspace-max")
        .first()
        .map_or(Ok(-1), |w| int(w, 1))?;
    let _closure = open_closure(o)?;
    let rt = LiveHipFfi::open_on_device(0).map_err(err("open runtime"))?;
    rt.bind_device().map_err(err("bind"))?;
    let lt = LtHandle::blas_on(open_lt(o)?, rt.device_bind()).map_err(err("hipBLASLt handle"))?;
    let op = m
        .family("lt-op")
        .first()
        .map(|v| (*v).clone())
        .ok_or("no lt-op")?;
    println!(
        "LTQUERY pick={entry} lt-op={} lt-workspace-max={max_ws}",
        op[1..].join(" ")
    );
    let mut all_ok = true;
    for &rows in &o.query_rows {
        let res = admit(&lt, &m, rows, &rt).map(|p| p.admitted().workspace());
        match res {
            Ok(ws) => println!(
                "LTQUERY pick={entry} rows={rows} status=supported workspace_bytes={ws} passes_with_0={}",
                ws == 0
            ),
            Err(x) => {
                all_ok = false;
                println!("LTQUERY pick={entry} rows={rows} status=ERROR {x}");
            }
        }
    }
    Ok(all_ok)
}

/// Make `held` hold at least `n` bytes (one at least). A dropped buffer's memory comes back only
/// when the runtime closes, so a buffer is kept and grown to a power of two: all the smaller ones
/// dropped add up to less than the one held.
fn grow(rt: &LiveHipFfi, held: &mut Option<DeviceBuffer>, n: usize) -> Result<(), String> {
    if held.as_ref().is_none_or(|b| b.len() < n) {
        *held = Some(
            rt.malloc(n.max(1).next_power_of_two())
                .map_err(err("malloc"))?,
        );
    }
    Ok(())
}

/// **Timing only** (`lt-time`): for every line of `--table` (kernel, manifest, rows, k, n,
/// workspace_max), the pick's product exactly from its manifest at `rows`; seeded inputs uploaded,
/// 5 launches, the output read back; one line of milliseconds per (kernel, rows) and totals. No
/// value is compared and nothing is stored.
pub(crate) fn lt_time(o: &Opts) -> Result<bool, String> {
    println!("timing only: not a receipt, nothing is judged or stored");
    let table = std::fs::read_to_string(o.table.as_ref().ok_or("--table FILE is required")?)
        .map_err(|x| format!("table: {x}"))?;
    let _closure = open_closure(o)?;
    // Behind that start of the closure, which demands a process with one thread.
    crate::watchdog();
    crate::STARTING.store(false, std::sync::atomic::Ordering::Relaxed);
    let mut rt = LiveHipFfi::open_on_device(0).map_err(err("open runtime"))?;
    rt.bind_device().map_err(err("bind"))?;
    let lt = LtHandle::blas_on(open_lt(o)?, rt.device_bind()).map_err(err("hipBLASLt handle"))?;
    let mut stage = Stage::new(&mut rt)?;
    // The buffers of A, B, D and the workspace, kept from line to line.
    let mut held: [Option<DeviceBuffer>; 4] = [const { None }; 4];
    let (mut tu, mut tl, mut tr, mut lines, mut bad) = (0.0, 0.0, 0.0, 0usize, 0usize);
    for line in table
        .lines()
        .filter(|l| !l.starts_with('#') && !l.trim().is_empty())
    {
        let w: Vec<&str> = line.split('\t').collect();
        let res = (|| -> Result<(f64, f64, f64, u64), String> {
            let [kernel, _manifest, rows, _k, _n, ws_max] = w.as_slice() else {
                return Err(format!("bad line: {line}"));
            };
            let rows: u64 = rows.parse().map_err(|_| "rows")?;
            let ws_max: usize = ws_max.parse().map_err(|_| "workspace_max")?;
            let m = manifest::read(
                &o.kernels
                    .join("hipblaslt/manifests")
                    .join(format!("{kernel}.manifest")),
            )?;
            let pick = admit(&lt, &m, rows, &rt)?;
            // A, B and D (C is D), then the workspace.
            let mut lens = Vec::new();
            for i in [0, 1, 3] {
                let of = &pick.admitted().template().mats[i];
                let cols = if of.m_axis == LtRowAxis::Cols {
                    rows
                } else {
                    of.cols
                };
                lens.push(usize::try_from(((cols - 1) * of.ld + of.rows) * 2).map_err(|_| "size")?);
            }
            lens.push(ws_max);
            for (h, &n) in held.iter_mut().zip(&lens) {
                grow(&rt, h, n)?;
            }
            let bufs: Vec<u64> = held.iter().flatten().map(|b| b.addr()).collect();
            let [a, b, d, ws] = bufs[..] else {
                return Err("no buffer".to_string());
            };
            let run = LibRun {
                pick: pick.index(),
                m: rows,
                addrs: [a, b, d, d],
                workspace: if ws_max > 0 { ws } else { 0 },
                workspace_len: ws_max as u64,
            };
            let t0 = Instant::now();
            for (i, to) in [a, b].into_iter().enumerate() {
                stage.put(&mut rt, 0, to, lens[i] as u64, &mut |at, c| {
                    bf16_fill(7 + i as u64, at, c)
                })?;
            }
            let t1 = Instant::now();
            for _ in 0..5 {
                lt.matmul_call(false, &pick, &run, &rt)
                    .map_err(|x| format!("matmul: {x:?}"))?;
            }
            rt.stream_sync().map_err(err("sync"))?;
            let t2 = Instant::now();
            let n = lens[2];
            stage.get(&mut rt, 0, d, n as u64, &mut |_| ())?;
            let t3 = Instant::now();
            tick();
            Ok((
                elapsed_ms(t0, t1),
                elapsed_ms(t1, t2),
                elapsed_ms(t2, t3),
                n as u64,
            ))
        })();
        lines += 1;
        match res {
            Ok((u, l, rb, out)) => {
                tu += u;
                tl += l;
                tr += rb;
                println!(
                    "LTTIME {} rows={} upload_ms={u:.2} launch5_ms={l:.2} readback_ms={rb:.2} out_bytes={out}",
                    w[0],
                    w.get(2).unwrap_or(&"?")
                );
            }
            Err(x) => {
                bad += 1;
                println!(
                    "LTTIME {} rows={} ERROR {x}",
                    w.first().unwrap_or(&"?"),
                    w.get(2).unwrap_or(&"?")
                );
            }
        }
    }
    println!("LTTIME total lines={lines} errors={bad} upload_ms={tu:.1} launch5_ms={tl:.1} readback_ms={tr:.1}");
    Ok(bad == 0)
}
