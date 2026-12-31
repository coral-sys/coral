//! A closure's data file named in its variable, run where the process has one thread (no test
//! harness: `main` is the only thread, as when a server starts). The archive is named by its sealed
//! memory file's own `/proc/self/fd/N` name (no directory, no link) and reads back as its pinned
//! bytes. Planted control: a second closure opened while another thread runs is refused
//! (`FfiErr::EnvThreads`) and sets no variable.
use coral_driver_ffi::{process_threads, FfiErr, LoaderEnv, PinnedClosure};
use coral_tcb::digest::sha256;

fn main() -> Result<(), String> {
    let archive = b"device code archive".to_vec();
    let files = [(
        ".kpack/rccl_lib_gfx90a.kpack",
        archive.as_slice(),
        sha256(&archive),
    )];
    let var = format!("CORAL_TEST_CLOSURE_DATA_{}", std::process::id());
    let _closure = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), Some(&var))
        .map_err(|e| format!("one thread: the closure loads: {e}"))?;
    let path = std::env::var(&var).map_err(|e| format!("the variable names the archive: {e}"))?;
    if !path.starts_with("/proc/self/fd/") {
        return Err(format!("named {path}, not a sealed file's own name"));
    }
    if std::fs::read(&path).map_err(|e| e.to_string())? != archive {
        return Err("the named path does not read back the sealed bytes".into());
    }
    // A joined thread does not count as running, though the kernel may still list it for a moment.
    for round in 0..2000 {
        let many: Vec<_> = (0..8).map(|_| std::thread::spawn(|| ())).collect();
        for one in many {
            one.join().map_err(|_| "a thread panicked")?;
        }
        match process_threads() {
            Ok(1) => {}
            other => {
                return Err(format!(
                    "round {round}, every other thread joined: {other:?} threads"
                ))
            }
        }
    }
    let (hold, held) = std::sync::mpsc::channel::<()>();
    let other = std::thread::spawn(move || held.recv().ok());
    let var2 = format!("{var}_2");
    let r = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), Some(&var2));
    hold.send(()).map_err(|e| e.to_string())?;
    other.join().map_err(|_| "the held thread panicked")?;
    match r {
        Err(FfiErr::EnvThreads(2)) if std::env::var_os(&var2).is_none() => Ok(()),
        Err(e) => Err(format!(
            "two threads: refused for {e}, or the variable was set"
        )),
        Ok(_) => Err("two threads: the closure set its variable".into()),
    }
}
