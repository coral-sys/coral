//! Whose functions are called once a plug-in with sums of its own stands beside NCCL.
use super::*;
use coral_driver_ffi::{CollEnv, CollEnvScope};

/// **The plug-in's join, abort and three sums are called in the place of NCCL's, and nothing else
/// of it**: it is handed NCCL's five. A plug-in without one of its six functions is refused.
#[test]
fn the_plug_ins_sums_take_nccls_place() {
    use coral_ffi_fakes::plug_in as own;
    static HANDED: std::sync::Mutex<Vec<usize>> = std::sync::Mutex::new(vec![]);
    unsafe extern "C" fn take(
        join: CommInitRank,
        abort: CommAbortFn,
        reduce: AllReduce,
        scatter: ReduceScatter,
        gather: AllGather,
    ) {
        *HANDED.lock().expect("one test") = vec![
            join as usize,
            abort as usize,
            reduce as usize,
            scatter as usize,
            gather as usize,
        ];
    }
    let before = own::addresses(&own::librarys());
    let scope = CollEnvScope {
        prefixes: &["CORAL_NO_SUCH_"],
        runtime: &[],
    };
    let env = CollEnv::new(scope, &[]).expect("an empty list");
    // SAFETY: functions of these types, which live as long as the process.
    let mut lib = unsafe { CollLibrary::of(&NCCL, own::librarys(), [0; 32], env, Arc::new(())) };
    let named = |name: &str, lacks: &str| {
        if name == lacks {
            return Err(FfiErr::ClosureOutside(name.into()));
        }
        Ok(match name {
            "coral_sum_take" => take as P,
            "coral_sum_join" => own::join::<21> as P,
            "coral_sum_abort" => own::abort::<22> as P,
            "coral_sum_reduce" => own::reduce::<23> as P,
            "coral_sum_scatter" => own::reduce::<24> as P,
            "coral_sum_gather" => own::gather::<25> as P,
            _ => panic!("{name} is no name of the plug-in"),
        })
    };
    let file: KeepsLoaded = Arc::new("the plug-in");
    // SAFETY: each has the C type that its name has in the plug-in.
    let mut ask =
        |lacks| unsafe { sums_from(&mut lib, |n| named(n, lacks), Arc::clone(&file)) }.is_ok();
    assert!(!ask("coral_sum_gather"));
    assert!(ask(""));
    let handed = HANDED.lock().expect("one test").clone();
    assert_eq!(handed, before[..5]);
    assert!(!ask("coral_sum_gather"));
    let own = [
        own::join::<21> as P as usize,
        own::abort::<22> as P as usize,
        own::reduce::<23> as P as usize,
        own::reduce::<24> as P as usize,
        own::gather::<25> as P as usize,
        before[5],
        0,
    ];
    assert_eq!(own::addresses(&lib.symbols()), own);
    assert_eq!(
        Arc::strong_count(&file),
        2,
        "the library holds the plug-in, once"
    );
}
