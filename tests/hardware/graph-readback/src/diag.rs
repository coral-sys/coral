//! The launch-by-launch non-finite check (`--diag`): one eager step call by call, each call's
//! written activation buffers counted in their own type right after it, with one planted f32 and
//! one bf16 value as controls.

use super::*;

/// A planted cell: region, byte offset, element type, the call after which it is planted, the later
/// call that overwrites it.
pub(crate) struct Plant {
    region: u32,
    off: u64,
    ty: &'static str,
    after: usize,
    over: usize,
}

/// A cell of an activation write of type `ty` that a later call's write covers: where a value
/// planted right after the first write would be gone by the end of the step.
pub(crate) fn find_plant(r: &Rank, ws: &[Write], ty: &'static str) -> Option<Plant> {
    let act = |reg: u32| r.prog.regions.get(&reg).map(|x| x.0.as_str()) == Some("Activation");
    let sz = family::size(ty)?;
    for w in ws.iter().filter(|w| w.ty == ty && act(w.region)) {
        for w2 in ws
            .iter()
            .filter(|x| x.call > w.call && x.region == w.region)
        {
            let (a, b) = (w.off.max(w2.off), w.end.min(w2.end));
            let a = a.div_ceil(sz) * sz;
            if a + sz <= b {
                return Some(Plant {
                    region: w.region,
                    off: a,
                    ty,
                    after: w.call,
                    over: w2.call,
                });
            }
        }
    }
    None
}

/// **One eager step launch by launch**: after each call, every activation buffer it wrote is read
/// back and counted in its own type, so a non-finite value a later call overwrites is still seen.
/// With `plants`, one non-finite f32 and one bf16 are written into such cells right after their
/// writer and before its check (the controls). Returns the non-finite count (plants included) and
/// one line per finding.
pub(crate) fn per_launch(
    r: &mut Rank,
    cat: &Catalog,
    plants: &[Plant],
) -> Result<(usize, Vec<String>), String> {
    let ws = writes(&r.prog, &cat.families);
    let act =
        |r: &Rank, reg: u32| r.prog.regions.get(&reg).map(|x| x.0.as_str()) == Some("Activation");
    r.clear()?;
    let (mut found, mut lines) = (0usize, Vec::new());
    for n in 0..r.prog.calls.len() {
        r.issue_one(n)?;
        r.hip.stream_sync().map_err(err("sync"))?;
        // A plant lives only from right after its writer to the end of the writer's check: the
        // written bytes are saved, the non-finite value written, and the saved bytes put back after
        // the check, so nothing downstream reads it (the planted value stands for one a later
        // launch overwrites before anything reads it).
        let mut saved: Vec<(u32, u64, Vec<u8>)> = Vec::new();
        for pl in plants.iter().filter(|p| p.after == n) {
            let v: Vec<u8> = match pl.ty {
                "f32" => 0x7fc0_0000u32.to_le_bytes().to_vec(),
                _ => 0x7f80u16.to_le_bytes().to_vec(),
            };
            let mut old = Vec::new();
            r.download_with(pl.region, pl.off, v.len() as u64, &mut |c| {
                old.extend_from_slice(c)
            })?;
            saved.push((pl.region, pl.off, old));
            r.upload_with(pl.region, pl.off, v.len() as u64, &mut |_, c| {
                c.copy_from_slice(&v)
            })?;
        }
        let mine: Vec<&Write> = ws
            .iter()
            .filter(|w| w.call == n && act(r, w.region))
            .collect();
        for w in mine {
            let sz = family::size(&w.ty).unwrap_or(2) as usize;
            let (mut count, mut first) = (0usize, None);
            let mut pending: Vec<u8> = Vec::new();
            let mut at = w.off;
            let ty = w.ty.clone();
            r.download_with(w.region, w.off, w.end - w.off, &mut |c| {
                pending.extend_from_slice(c);
                let whole = pending.len() / sz * sz;
                for el in pending[..whole].chunks_exact(sz) {
                    if family::nonfinite(&ty, el) == Some(true) {
                        count += 1;
                        first.get_or_insert(at);
                    }
                    at += sz as u64;
                }
                pending.drain(..whole);
            })?;
            if count > 0 {
                found += count;
                lines.push(format!(
                    "call {n} {} word {} ({}): {count} non-finite, first at region {} offset {}",
                    r.prog.calls[n].entry,
                    w.word,
                    w.ty,
                    w.region,
                    first.unwrap_or(0)
                ));
            }
        }
        for (reg, off, old) in &saved {
            r.upload_with(*reg, *off, old.len() as u64, &mut |_, c| {
                c.copy_from_slice(old)
            })?;
        }
        tick();
    }
    Ok((found, lines))
}

/// **The diagnostic's rest** (`--diag`), after the typed count and the read-back: one eager step
/// launch by launch, then the same with the planted controls; no timed blocks, depth 2 or
/// re-captures. Each rank runs its launches on its own; its collectives meet the other rank's.
pub(crate) fn run(
    r: &mut Rank,
    cat: &Catalog,
    tag: &str,
    typed: usize,
    ok: bool,
    mut m: Measured,
) -> Result<Measured, String> {
    let (real, lines) = per_launch(r, cat, &[])?;
    for l in &lines {
        println!("LAUNCH_NONFINITE {tag} {l}");
    }
    println!(
        "PERLAUNCH {tag} launches={} nonfinite={real}",
        r.prog.calls.len()
    );
    let ws = writes(&r.prog, &cat.families);
    let plants: Vec<Plant> = ["f32", "bf16"]
        .iter()
        .filter_map(|t| find_plant(r, &ws, t))
        .collect();
    let (got, lines) = per_launch(r, cat, &plants)?;
    // Exactly the planted values are found: each plant is restored after its check, so none
    // spreads. A type with no activation write in this program (the 1-GPU program writes no f32
    // activation) has nothing to plant and is named; at least one plant must run.
    for t in ["f32", "bf16"] {
        if !plants.iter().any(|p| p.ty == t) {
            println!("PLANT {tag} {t}: no activation write of this type with a later overwrite in this program; nothing to plant");
        }
    }
    let mut controls_ok = !plants.is_empty() && got == real + plants.len();
    for pl in &plants {
        let at = format!("region {} offset {}", pl.region, pl.off);
        let seen = lines.iter().any(|l| {
            l.contains(&format!("call {} ", pl.after)) && l.contains(&format!("({})", pl.ty))
        });
        // The cell at the end of the step. It is finite whatever the later call does, since the
        // check put the saved bytes back: this is printed and is no part of the verdict.
        let sz = family::size(pl.ty).unwrap_or(2);
        let mut end = Vec::new();
        r.download_with(pl.region, pl.off, sz, &mut |c| end.extend_from_slice(c))?;
        let gone = family::nonfinite(pl.ty, &end) == Some(false);
        controls_ok &= seen;
        println!(
            "PLANT {tag} {} at {at} after call {} {}, overwritten later by call {} {}: reported={} finite at the end of the step={} (end bytes {})",
            pl.ty,
            pl.after,
            r.prog.calls[pl.after].entry,
            pl.over,
            r.prog.calls[pl.over].entry,
            if seen { "yes" } else { "NO" },
            if gone { "yes (an end-of-step count would miss it)" } else { "NO" },
            manifest::hex(&end)
        );
    }
    println!(
        "PLANTS {tag} planted={} found_with_plants={got} controls={}",
        plants.len(),
        if controls_ok { "CAUGHT" } else { "MISSED" }
    );
    println!(
        "DIAG {tag} typed_nonfinite={typed} per_launch_nonfinite={real} readback={}",
        if ok { "match" } else { "DIFFER" }
    );
    m.pass = ok && typed == 0 && real == 0 && controls_ok;
    Ok(m)
}
