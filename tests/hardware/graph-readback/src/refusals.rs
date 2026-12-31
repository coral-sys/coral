//! **Refusal cases** (`refusals`): inputs the probe must refuse before the first GPU launch of the
//! step, each reported with the check that refused it; the process then exits cleanly. Runs on the
//! CPU, before any GPU call.

use super::*;

/// Every refusal case against `progs` and the catalog; one line each; true when every case was
/// refused.
pub(crate) fn run(o: &Opts, progs: &[Program], cat: &Catalog) -> Result<bool, String> {
    let mut all = true;
    let mut line = |case: &str, refused: Option<String>| {
        all &= refused.is_some();
        match refused {
            Some(by) => println!("REFUSAL {case}: refused by {by}"),
            None => println!("REFUSAL {case}: NOT REFUSED"),
        }
    };
    let p = progs.first().ok_or("no program")?;
    // 1. A kernel word moved past the end of its region.
    let mut q = p.clone();
    let hit = q
        .calls
        .iter_mut()
        .filter(|c| c.kind == CallKind::Kernel)
        .find_map(|c| {
            c.words.iter_mut().find_map(|w| match w {
                Word::B { region, off, .. } => Some((*region, off)),
                _ => None,
            })
        });
    let past = match hit {
        Some((reg, off)) => {
            *off = q.regions.get(&reg).map_or(0, |x| x.1);
            program::check(&q, &cat.manifests).first().cloned()
        }
        None => None,
    };
    line(
        "kernel word past its region",
        past.map(|x| format!("the program check ({x})")),
    );
    // 2. A collective whose count does not match its buffer.
    let mut q = p.clone();
    let coll = q
        .calls
        .iter_mut()
        .find(|c| c.kind == CallKind::AllReduce)
        .and_then(|c| match c.words.get_mut(1) {
            Some(Word::C(n)) => {
                *n += 1;
                Some(())
            }
            _ => None,
        });
    let refused = coll.and_then(|()| program::check(&q, &cat.manifests).first().cloned());
    line(
        "collective count off by one",
        if p.world > 1 {
            refused.map(|x| format!("the program check ({x})"))
        } else {
            Some("no collective in a 1-GPU program (not applicable)".into())
        },
    );
    // 3. A code object whose bytes are not the pinned ones.
    let obj = cat.objects.iter().next().map(|(entry, (bytes, digest))| {
        let mut b = bytes.clone();
        if let Some(x) = b.last_mut() {
            *x ^= 1;
        }
        (entry.clone(), PinnedBytes::check(&b, digest).is_err())
    });
    line(
        "code object with one byte changed",
        obj.and_then(|(e, refused)| refused.then(|| format!("the object pin ({e})"))),
    );
    // 4. A tuner that is not the reviewed plugin (the RCCL library's bytes offered as the tuner).
    let tuner = o
        .rccl
        .as_ref()
        .map(std::fs::read)
        .transpose()
        .map_err(|x| format!("rccl: {x}"))?;
    let t = tuner.map(|b| {
        coral_driver_ffi::PinnedTuner::<coral_driver_hip::RcclTuner>::open(&b)
            .err()
            .map(|x| format!("PinnedTuner ({x:?})"))
    });
    line("tuner that is not the pinned plugin", t.flatten());
    // 5. A start without the lease: the guard with CORAL_GPU_LEASE removed (restored after) returns
    //    4, before any HIP
    // call. Runs on the main thread before any other starts.
    let saved = std::env::var_os("CORAL_GPU_LEASE");
    std::env::remove_var("CORAL_GPU_LEASE");
    let g = lease_guard();
    if let Some(v) = saved {
        std::env::set_var("CORAL_GPU_LEASE", v);
    }
    line(
        "start without the lease",
        (g == 4).then(|| "the lease guard (exit 4)".to_string()),
    );
    Ok(all)
}
