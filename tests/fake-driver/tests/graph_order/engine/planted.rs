//! **A kernel that is broken on purpose in the place of a right one**
//! (`PLANTED=<manifest>:<object>`, [`planted_files`]), so that each question of this tool can be
//! asked of a kernel whose fault is known. The manifest's entry is `<right entry>_mut_<fault>`:
//! behind startup the object is loaded beside the pinned ones, and every call of the right kernel
//! that this program makes, alone or in a graph of its own, launches the broken one over the same
//! arguments, under the contract of the right one. The server's own steps keep the right kernel.
//! Every line of such a run says so (`say`), and it is evidence for no contract.
//! `BROKEN=<manifest>:<object>[:<check>],..` instead has `qualify` ask the right kernels first, and
//! then each of these after them in the same start: one after the other it stands ([`stands`]), and
//! only the lines that it stands in say so.
use super::{planted_files, R};
use crate::card::{KERNELS, OBJECT};
use crate::drive::on;
use crate::say;
use crate::shared::Handle;
use coral_backend_gpu::device::probe::ProbeCall;
use coral_backend_gpu::table::kernel_digest;
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

/// Whether this run launches a broken kernel in all that it does.
pub fn asked() -> bool {
    std::env::var_os("PLANTED").is_some()
}

/// `--plants none`: nothing is done wrong on purpose in this run, for a machine that others use
/// too.
static NONE: AtomicBool = AtomicBool::new(false);

/// Says that this run plants nothing.
pub fn plant_none() {
    NONE.store(true, Ordering::Relaxed);
}

/// Whether this run plants nothing: no pointer moved, no launch left out, no byte changed.
pub fn none() -> bool {
    NONE.load(Ordering::Relaxed)
}

/// `--plants unmoved`: no pointer is moved in this run.
static UNMOVED: AtomicBool = AtomicBool::new(false);

/// Says that this run moves no pointer, and does the other things that are wrong on purpose.
pub fn move_none() {
    UNMOVED.store(true, Ordering::Relaxed);
}

/// Whether this run moves no pointer.
pub fn unmoved() -> bool {
    none() || UNMOVED.load(Ordering::Relaxed)
}

/// Whether one of `BROKEN` stands now.
static ONE_STANDS: AtomicBool = AtomicBool::new(false);

/// Whether a broken kernel stands in the place of a right one at this moment.
pub fn stands() -> bool {
    asked() || ONE_STANDS.load(Ordering::Relaxed)
}

/// Says from when on one of `BROKEN` stands, and from when on none does.
pub fn standing(one: bool) {
    ONE_STANDS.store(one, Ordering::Relaxed);
}

/// The launch digests of the right kernel and of the broken one.
pub struct Planted {
    /// The broken kernel's name.
    pub entry: String,
    /// The launch digest of the right one, as the plans on this GPU name it.
    pub right: Vec<u8>,
    broken: Vec<u8>,
    /// The check that has to refuse it, where the command names one: that one alone is asked.
    pub check: Option<String>,
    /// In how many calls the broken one stood.
    calls: Cell<usize>,
}

impl Drop for Planted {
    /// Steps in which no call was of the right kernel have asked nothing of the broken one,
    /// whatever their other lines say.
    fn drop(&mut self) {
        match self.calls.get() {
            0 => say(&format!(
                "{} was NEVER launched here: the lines above say nothing of it",
                self.entry
            )),
            n => say(&format!("{} stood in {n} calls here", self.entry)),
        }
    }
}

/// The digest `hex` as bytes.
fn bytes_of(hex: &str) -> R<Vec<u8>> {
    let byte = |i| {
        u8::from_str_radix(hex.get(i..i + 2).unwrap_or("?"), 16).map_err(|e| format!("{hex}: {e}"))
    };
    (0..hex.len()).step_by(2).map(byte).collect()
}

/// The kernel that `PLANTED` names, loaded on each of `gpus`.
///
/// # Errors
/// A file that is not there or is not the manifest's object, a struct without its table, an entry
/// of no right kernel, and a GPU that refuses the object.
pub fn load(gpus: &[Handle]) -> R<Option<Planted>> {
    let Ok(named) = std::env::var("PLANTED") else {
        return Ok(None);
    };
    let one = named_so(gpus, &named)?;
    say(&format!(
        "{} stands in the place of its right one in every call that this program makes itself",
        one.entry
    ));
    Ok(Some(one))
}

/// The kernels that `BROKEN` names, loaded on each of `gpus`; none stands yet.
///
/// # Errors
/// As for [`load`], and `PLANTED` beside it.
pub fn load_all(gpus: &[Handle]) -> R<Vec<Planted>> {
    let Ok(named) = std::env::var("BROKEN") else {
        return Ok(vec![]);
    };
    if asked() {
        return Err("BROKEN beside PLANTED: the right kernels would not be asked".into());
    }
    named
        .split(',')
        .filter(|x| !x.is_empty())
        .map(|x| named_so(gpus, x))
        .collect()
}

/// The launch digests of the right kernels in whose places those of `BROKEN` are to stand.
///
/// # Errors
/// A name of no right kernel.
pub fn rights() -> R<Vec<Vec<u8>>> {
    let named = std::env::var("BROKEN").unwrap_or_default();
    named
        .split(',')
        .filter(|x| !x.is_empty())
        .map(|x| right_of(x.split(':').next().unwrap_or(x)).map(|r| r.1))
        .collect()
}

/// The name of the broken kernel of `manifest`, and the launch digest of its right one as this
/// GPU's plans have it.
fn right_of(manifest: &str) -> R<(String, Vec<u8>)> {
    let entry = manifest
        .rsplit('/')
        .next()
        .unwrap_or(manifest)
        .trim_end_matches(".manifest")
        .to_string();
    let of = entry
        .split_once("_mut_")
        .ok_or_else(|| format!("{entry} is no broken kernel by its name"))?
        .0;
    let right = KERNELS
        .iter()
        .find(|k| k.0 == of)
        .ok_or_else(|| format!("no right kernel {of}"))?
        .1;
    let right = crate::gpu::launched_as(&bytes_of(right)?)
        .ok_or_else(|| format!("this GPU has no {of}"))?;
    Ok((entry, right))
}

/// The kernel `<manifest>:<object>`, loaded on each of `gpus`.
fn named_so(gpus: &[Handle], named: &str) -> R<Planted> {
    let (manifest, object) = named
        .split_once(':')
        .ok_or("PLANTED: not <manifest>:<object>")?;
    let (object, check) = object
        .split_once(':')
        .map_or((object, None), |(o, c)| (o, Some(c.to_string())));
    let (entry, right) = right_of(manifest)?;
    let kernel = &planted_files::read(OBJECT, manifest, object)?;
    let broken = kernel_digest(kernel)
        .ok_or("PLANTED: no launch digest")?
        .to_vec();
    if right == broken {
        return Err(format!("PLANTED: {entry} is the right kernel"));
    }
    for g in gpus {
        on(g, |b| {
            b.load_kernel(kernel)
                .map_err(|code| format!("PLANTED: the GPU refuses {entry}: {code}"))
        })?;
    }
    Ok(Planted {
        entry,
        right,
        broken,
        check,
        calls: Cell::new(0),
    })
}

impl Planted {
    /// In how many calls it stood so far.
    pub fn calls(&self) -> usize {
        self.calls.get()
    }

    /// Counts those of `calls`, which the GPU `g` launches or captures now, in which it stands.
    /// Whoever only looks at calls counts none.
    ///
    /// # Errors
    /// A GPU that does not answer.
    pub fn count(&self, g: &Handle, calls: &[(usize, ProbeCall)]) -> R<()> {
        for (_, c) in calls
            .iter()
            .filter(|c| matches!(c.1, ProbeCall::Kernel(..)))
        {
            let here = on(g, |b| {
                Ok(b.probe_code(c).is_some_and(|code| code == self.broken))
            })?;
            self.calls.set(self.calls.get() + usize::from(here));
        }
        Ok(())
    }

    /// Puts the broken kernel in the place of the right one in `calls` of the GPU `g`.
    ///
    /// # Errors
    /// A GPU that has it not.
    pub fn instead(&self, g: &Handle, calls: &mut [(usize, ProbeCall)]) -> R<()> {
        for (_, c) in calls
            .iter_mut()
            .filter(|c| matches!(c.1, ProbeCall::Kernel(..)))
        {
            *c = on(g, |b| {
                let here = b.probe_code(c).is_some_and(|code| code == self.right);
                if here {
                    b.probe_instead(c, &self.broken)
                } else {
                    Ok(c.clone())
                }
            })?;
        }
        Ok(())
    }
}
