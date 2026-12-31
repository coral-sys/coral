//! What a load of RCCL refuses. What a call refuses is asked in `std/drivers/ffi/src/checks` and
//! `std/drivers/ffi`.
use super::*;

/// Negative control: bytes whose SHA-256 is not the pin are refused before anything is loaded.
#[test]
fn bytes_off_the_pin_are_refused() {
    let pin = [0u8; 32];
    assert!(matches!(
        require_pinned(b"not librccl", &pin, &[IB_DISABLE]),
        Err(FfiErr::PinMismatch { .. })
    ));
}

/// Negative control: bytes on their pin are still refused, before anything is loaded, while the
/// process has no pinned ROCm closure open (RCCL never resolves the HIP runtime by soname). No test
/// of this binary opens one.
#[test]
fn rccl_without_an_open_closure_is_refused() {
    let code = b"pinned but no closure".to_vec();
    let pin = coral_tcb::digest::sha256(&code);
    let r = require_pinned(&code, &pin, &[IB_DISABLE]);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("none is open")),
        "{:?}",
        r.err()
    );
    assert!(!loaded(), "a refusal that loads nothing takes no claim");
}

/// **A second entry of a name does not hide behind the first**, and a name that is none of RCCL's
/// is on no list.
#[test]
fn a_name_twice_or_none_of_rccls_is_refused() {
    let why = |more| match rccl_environment(&[IB_DISABLE, more]) {
        Err(FfiErr::EnvRefused(w)) => w,
        _ => format!("{more:?} was taken"),
    };
    for value in ["0", "1"] {
        assert_eq!(
            why((IB_DISABLE.0, value)),
            "\"NCCL_IB_DISABLE\" cannot be on the list: Twice"
        );
    }
    for name in ["LD_PRELOAD", "HSA_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"] {
        assert!(
            why((name, "1")).ends_with(" cannot be on the list: NotWatched"),
            "{}",
            why((name, "1"))
        );
    }
    for fine in [
        ("RCCL_MSCCL_ENABLE", "0"),
        ("HSA_ENABLE_SDMA", "1"),
        ("CORAL_COLL_BANDS", "world=2;"),
    ] {
        assert!(
            rccl_environment(&[IB_DISABLE, fine]).is_ok(),
            "control: {fine:?}"
        );
    }
}

/// **RCCL's list must turn InfiniBand off**, and its scope covers each family of names. Controls:
/// the list without it, with another value of it, and a variable of each family that is not on the
/// list.
#[test]
fn rccls_environment_needs_infiniband_off_and_covers_every_family() {
    let env = rccl_environment(&[IB_DISABLE]).expect("the list");
    for bad in [
        &[][..],
        &[("NCCL_IB_DISABLE", "0")],
        &[("NCCL_ALGO", "ring")],
    ] {
        assert!(
            matches!(rccl_environment(bad), Err(FfiErr::EnvRefused(w)) if w.contains("InfiniBand")),
            "{bad:?}"
        );
    }
    let set = |n: &str, v: &str| coral_driver_ffi::EnvVar::of(n.as_bytes(), v.as_bytes());
    let ib = || set(IB_DISABLE.0, IB_DISABLE.1);
    assert!(
        env.refused(&[ib(), set("HSA_VISIBLE_DEVICES", "0")], &[])
            .is_none(),
        "which GPU is not in scope"
    );
    for foreign in [
        "NCCL_ALGO",
        "RCCL_MSCCL_ENABLE",
        "MSCCL_X",
        "CORAL_COLL_BANDS",
        "HSA_ENABLE_SDMA",
        "HSA_XNACK",
    ] {
        assert!(
            env.refused(&[ib(), set(foreign, "1")], &[]).is_some(),
            "{foreign}"
        );
    }
}

/// **One RCCL load per process**: the first claim passes, every later one is refused by name.
/// Control: a fresh flag (another process) passes again.
#[test]
fn a_second_rccl_load_in_one_process_is_refused() {
    let flag = AtomicBool::new(false);
    assert!(claim_load(&flag).is_ok());
    let r = claim_load(&flag);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("a second RCCL")),
        "{r:?}"
    );
    assert!(claim_load(&flag).is_err(), "still refused");
    assert!(
        claim_load(&AtomicBool::new(false)).is_ok(),
        "another process"
    );
}

/// **The plug-in's join, abort and all-reduce are called in the place of RCCL's, and nothing else
/// of it**: it is handed RCCL's three, and says who made the last sum. A plug-in without one of its
/// five functions is refused.
#[test]
fn the_plug_ins_sums_take_rccls_place() {
    use coral_ffi_fakes::plug_in as own;
    static HANDED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(vec![]);
    unsafe extern "C" fn take(join: CommInitRank, abort: CommAbortFn, reduce: AllReduce) {
        *HANDED.lock().expect("one test") = vec![join as usize, abort as usize, reduce as usize];
    }
    let before = own::addresses(&own::librarys());
    let env = rccl_environment(&[IB_DISABLE]).expect("the list");
    // SAFETY: functions of these types, which live as long as the process.
    let mut lib = unsafe { CollLibrary::of(&RCCL, own::librarys(), [0; 32], env, Arc::new(())) };
    let named = |name: &str, lacks: &str| {
        if name == lacks {
            return Err(FfiErr::ClosureOutside(name.into()));
        }
        Ok(match name {
            "coral_sum_take" => take as P,
            "coral_sum_join" => own::join::<21> as P,
            "coral_sum_abort" => own::abort::<22> as P,
            "coral_sum_reduce" => own::reduce::<23> as P,
            "coral_sum_by_library" => own::nothing::<24> as P,
            _ => panic!("{name} is no name of the plug-in"),
        })
    };
    let file: KeepsLoaded = Arc::new("the plug-in");
    // SAFETY: each has the C type that its name has in the plug-in.
    let mut ask =
        |lacks| unsafe { sums_from(&mut lib, |n| named(n, lacks), Arc::clone(&file)) }.is_ok();
    assert!(!ask("coral_sum_by_library"));
    assert!(ask(""));
    let handed = HANDED.lock().expect("one test").clone();
    assert_eq!(handed, before[..3]);
    assert!(!ask("coral_sum_by_library"));
    let own = [
        own::join::<21> as P as usize,
        own::abort::<22> as P as usize,
        own::reduce::<23> as P as usize,
        before[3],
        before[4],
        before[5],
        own::nothing::<24> as P as usize,
    ];
    assert_eq!(own::addresses(&lib.symbols()), own);
    assert_eq!(
        Arc::strong_count(&file),
        2,
        "the library holds the plug-in, once"
    );
}
