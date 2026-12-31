//! The pinned closure's tests (`PinnedClosure`): real shared objects built with the toolchain's
//! `cc`, loaded leaves first from sealed memory files, and the planted controls the closure must
//! refuse (a changed byte, a missing file, a loader variable, a needed name no closure soname
//! matches, a second copy of a closure library).

use crate::pinned_closure::is_ending;
use crate::pinned_tree::in_words;
use crate::{
    lib_stem, load_plan, loaded_objects, names_of, FfiErr, FileId, LoadPlan, LoadedLibrary,
    LoadedObject, LoaderEnv, PinnedBytes, PinnedClosure,
};
use crate::checks::elf::DynamicNames;
use crate::checks::text::RawText;
use coral_tcb::digest::sha256;
use std::path::{Path, PathBuf};

fn text(s: &str) -> RawText {
    RawText(s.as_bytes().to_vec())
}

/// A fresh work directory for test `tag`.
fn work(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("coral-closure-{tag}-{}", std::process::id()));
    std::fs::create_dir_all(&d).expect("work dir");
    d
}

/// Build shared object `name` (its file name and `DT_SONAME`) in `dir` from C source `src`, linked
/// against `deps` (paths of earlier objects, each becoming a `DT_NEEDED` of its soname), returning
/// its bytes.
fn build(dir: &Path, name: &str, src: &str, deps: &[&Path]) -> Vec<u8> {
    let c = dir.join(format!("{name}.c"));
    std::fs::write(&c, src).expect("c");
    let so = dir.join(name);
    let ok = std::process::Command::new("cc")
        .args([
            "-shared",
            "-fPIC",
            &format!("-Wl,-soname,{name}"),
            "-Wl,--no-as-needed",
            "-o",
        ])
        .arg(&so)
        .arg(&c)
        .args(deps)
        .status()
        .expect("cc runs (the toolchain's linker driver)")
        .success();
    assert!(ok, "cc builds {name}");
    std::fs::read(&so).expect("so")
}

/// A three-library chain `top -> mid -> leaf` named after `tag`: `(name, bytes)` in that order.
/// `top_value()` returns `(leaf + 1) * 10`, which is 80 for the leaf's 7, so a call shows that the
/// chain bound within the closure.
fn chain(dir: &Path, tag: &str) -> Vec<(String, Vec<u8>)> {
    let (leaf, mid, top) = (
        format!("libcl{tag}_leaf.so.1"),
        format!("libcl{tag}_mid.so.1"),
        format!("libcl{tag}_top.so.1"),
    );
    let lb = build(
        dir,
        &leaf,
        &format!("int cl{tag}_leaf(void) {{ return 7; }}\n"),
        &[],
    );
    let mb = build(
        dir,
        &mid,
        &format!(
            "int cl{tag}_leaf(void);\nint cl{tag}_mid(void) {{ return cl{tag}_leaf() + 1; }}\n"
        ),
        &[&dir.join(&leaf)],
    );
    let tb = build(
        dir,
        &top,
        &format!("int cl{tag}_mid(void);\nint top_value(void) {{ return cl{tag}_mid() * 10; }}\n"),
        &[&dir.join(&mid)],
    );
    vec![(top, tb), (mid, mb), (leaf, lb)]
}

/// The closure loads a real chain listed top first: the order is derived from the bytes (leaf, mid,
/// top), every library is loaded from its sealed memory file and none by path, and the top
/// library's function, called, returns the value computed through the whole chain. The process
/// check passes.
#[test]
fn a_closure_loads_leaves_first_from_sealed_files() {
    let dir = work("ok");
    let libs = chain(&dir, "ok");
    let files: Vec<(&str, &[u8], [u8; 32])> = libs
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice(), sha256(b)))
        .collect();
    let closure = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None)
        .expect("the closure loads");
    let order: Vec<&str> = closure.sonames().collect();
    assert_eq!(
        order,
        ["libclok_leaf.so.1", "libclok_mid.so.1", "libclok_top.so.1"],
        "leaves first"
    );
    assert!(
        !loaded_objects().iter().any(|o| o.contains("libclok_")),
        "no closure library is loaded by a path: each is its /proc/self/fd/N"
    );
    let top = closure.library("libclok_top.so.1").expect("top");
    // SAFETY: `top_value` is `int top_value(void)`, as built above.
    let f = unsafe { top.get::<unsafe extern "C" fn() -> i32>("top_value") }.expect("symbol");
    // SAFETY: a C function of no arguments in a loaded library.
    assert_eq!(
        unsafe { f() },
        80,
        "bound leaf -> mid -> top inside the closure"
    );
    assert!(closure.check_process().is_ok());
    assert_eq!(
        closure.digest_of("libclok_leaf.so.1"),
        Some(sha256(&libs[2].1))
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// **A second copy of a closure library is refused on real loads**: one that is loaded by its path
/// before the closure opens stops the open, and one that is loaded after it is found by the next
/// process check. Each names the copy.
#[test]
fn a_second_copy_that_is_loaded_is_refused() {
    let dir = work("copy");
    let (before, after) = (chain(&dir, "before"), chain(&dir, "after"));
    let files = |libs: &[(String, Vec<u8>)]| -> Vec<(String, Vec<u8>, [u8; 32])> {
        let one = |(n, b): &(String, Vec<u8>)| (n.clone(), b.clone(), sha256(b));
        libs.iter().map(one).collect()
    };
    let open = |libs: &[(String, Vec<u8>)]| {
        let files = files(libs);
        let files: Vec<(&str, &[u8], [u8; 32])> = files
            .iter()
            .map(|(n, b, d)| (n.as_str(), b.as_slice(), *d))
            .collect();
        PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None)
    };
    let load = |name: &str| {
        let path = dir.join(name);
        let path = path.to_str().expect("a path").to_string();
        (LoadedLibrary::open(&path).expect("the copy loads"), path)
    };
    let refused = |r: Result<(), FfiErr>, path: &str| {
        assert!(
            matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains(path) && w.contains("second copy")),
            "{path}: {r:?}"
        );
    };
    let (_first, path) = load("libclbefore_leaf.so.1");
    refused(open(&before).map(drop), &path);
    let closure = open(&after).expect("no copy of its own is loaded");
    let (_second, path) = load("libclafter_leaf.so.1");
    refused(closure.check_process(), &path);
    std::fs::remove_dir_all(&dir).ok();
}

/// Planted controls, each refused before any library loads: a changed byte in any closure file (its
/// pin no longer matches), a closure file missing (a needed soname nothing in the closure carries:
/// the loader would search for it), and a loader variable set non-empty.
#[test]
fn a_changed_byte_a_missing_file_or_a_loader_variable_is_refused() {
    let dir = work("bad");
    let libs = chain(&dir, "bad");
    let pins: Vec<[u8; 32]> = libs.iter().map(|(_, b)| sha256(b)).collect();
    for i in 0..libs.len() {
        let mut changed: Vec<Vec<u8>> = libs.iter().map(|(_, b)| b.clone()).collect();
        let at = changed[i].len() / 2;
        changed[i][at] ^= 1;
        let files: Vec<(&str, &[u8], [u8; 32])> = libs
            .iter()
            .zip(&changed)
            .zip(&pins)
            .map(|(((n, _), b), p)| (n.as_str(), b.as_slice(), *p))
            .collect();
        let r = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None);
        assert!(
            matches!(r, Err(FfiErr::PinMismatch { .. })),
            "a changed byte in {} is refused",
            libs[i].0
        );
    }
    for missing in 1..libs.len() {
        let files: Vec<(&str, &[u8], [u8; 32])> = libs
            .iter()
            .zip(&pins)
            .enumerate()
            .filter(|(j, _)| *j != missing)
            .map(|(_, ((n, b), p))| (n.as_str(), b.as_slice(), *p))
            .collect();
        let r = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None);
        let want = format!("needs {}", libs[missing].0);
        assert!(
            matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains(&want)),
            "{} missing is refused: {:?}",
            libs[missing].0,
            r.err()
        );
    }
    let files: Vec<(&str, &[u8], [u8; 32])> = libs
        .iter()
        .zip(&pins)
        .map(|((n, b), p)| (n.as_str(), b.as_slice(), *p))
        .collect();
    for var in ["LD_LIBRARY_PATH", "LD_PRELOAD", "LD_AUDIT"] {
        let env = LoaderEnv::of([(var.into(), "/opt/unpinned".into())].into_iter());
        let r = PinnedClosure::require_with_env(&files, &env, None);
        assert!(
            matches!(&r, Err(FfiErr::EnvRefused(n)) if n == var),
            "{var} set is refused"
        );
    }
    assert!(
        !loaded_objects().iter().any(|o| o.contains("libclbad_")),
        "nothing was loaded by path"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// Planted control, the unversioned needed name: a library needing `libclu_rt.so` against a closure
/// whose runtime file carries the soname `libclu_rt.so.6` is refused before any load, since the
/// loader would search for `libclu_rt.so`. The closure adds no link of that name to satisfy it.
#[test]
fn an_unversioned_needed_name_is_refused() {
    let dir = work("unv");
    let rt6 = build(
        &dir,
        "libclu_rt.so.6",
        "int clu_rt(void) { return 1; }\n",
        &[],
    );
    // The same code under the unversioned soname, only to give the user a `DT_NEEDED` of
    // `libclu_rt.so`.
    build(
        &dir,
        "libclu_rt.so",
        "int clu_rt(void) { return 1; }\n",
        &[],
    );
    let user = build(
        &dir,
        "libclu_user.so.1",
        "int clu_rt(void);\nint clu_user(void) { return clu_rt(); }\n",
        &[&dir.join("libclu_rt.so")],
    );
    assert_eq!(
        names_of("libclu_user.so.1", &user)
            .expect("parses")
            .needed
            .first(),
        Some(&text("libclu_rt.so"))
    );
    let files = [
        ("libclu_user.so.1", user.as_slice(), sha256(&user)),
        ("libclu_rt.so.6", rt6.as_slice(), sha256(&rt6)),
    ];
    let r = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("needs libclu_rt.so,")),
        "{:?}",
        r.err()
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// What a closure needs of the operating system is the system's, loaded before the closure: a file
/// of the same name in a folder that a closure file's own run path leads to runs no code. The run
/// path goes from the folder of the open file (`/proc/self/fd`) by `/proc/self/root` to the test's
/// folder. Control: opened by its path, that file leaves its mark.
#[test]
fn the_systems_libraries_are_loaded_before_the_closure() {
    let dir = work("system");
    let mark = dir.join("ran");
    let other = format!(
        "#include <stdio.h>\n__attribute__((constructor)) static void ran(void) {{ fclose(fopen(\"{}\", \"w\")); }}\n",
        mark.display()
    );
    build(&dir, "librt.so.1", &other, &[]);
    let path = format!("-Wl,-rpath,$ORIGIN/../root{}", dir.display());
    let code = build(
        &dir,
        "libcls_top.so.1",
        "int cls_top(void) { return 1; }\n",
        &[&dir.join("librt.so.1"), Path::new(&path)],
    );
    let files = [("libcls_top.so.1", code.as_slice(), sha256(&code))];
    PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None)
        .expect("the closure opens");
    assert!(!mark.exists(), "the other librt.so.1 ran");
    LoadedLibrary::open(&dir.join("librt.so.1").to_string_lossy()).expect("it loads");
    assert!(mark.exists(), "control: it leaves its mark");
    std::fs::remove_dir_all(&dir).ok();
}

/// A library that is loaded later against an open closure needs only what the closure holds, or
/// what the system has: asked of its bytes before it loads. Planted control: a needed name that no
/// closure file carries.
#[test]
fn a_library_loaded_later_needs_only_the_closure() {
    let dir = work("later");
    let source = |name: &str| format!("int {name}(void) {{ return 1; }}\n");
    let held = build(&dir, "libclw_held.so.1", &source("clw_held"), &[]);
    build(&dir, "libclw_other.so.1", &source("clw_other"), &[]);
    let late = |name: &str, needs: &str| {
        let code = build(&dir, name, &source("clw_late"), &[&dir.join(needs)]);
        (sha256(&code), code)
    };
    let files = [("libclw_held.so.1", held.as_slice(), sha256(&held))];
    let closure = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None)
        .expect("the closure opens");
    let asked = |(pin, code): &([u8; 32], Vec<u8>)| {
        closure.check_needed("late", &PinnedBytes::check(code, pin).expect("its own pin"))
    };
    asked(&late("libclw_good.so.1", "libclw_held.so.1")).expect("the closure has it");
    let refused = asked(&late("libclw_bad.so.1", "libclw_other.so.1"));
    assert!(
        matches!(&refused, Err(FfiErr::ClosureOutside(w)) if w.contains("late needs libclw_other.so.1, which no closure")),
        "{refused:?}"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// A closure's data file (a device code archive the runtime reads by path) needs a variable to name
/// it, is checked against its pin before any library loads, and is named only while the process
/// runs one thread. A thread held here makes sure that there are two. The named path itself is
/// tested where the process has one thread (`tests/data_var_one_thread.rs`). Planted controls: a
/// data file with no variable to name it, a changed byte in the data file, a second thread running
/// when the variable would be set.
#[test]
fn a_data_file_is_named_only_by_a_one_thread_process() {
    let dir = work("data");
    let libs = chain(&dir, "data");
    let archive = b"device code archive".to_vec();
    let mut files: Vec<(&str, &[u8], [u8; 32])> = libs
        .iter()
        .map(|(n, b)| (n.as_str(), b.as_slice(), sha256(b)))
        .collect();
    files.push((
        ".kpack/rccl_lib_gfx90a.kpack",
        archive.as_slice(),
        sha256(&archive),
    ));
    let r = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), None);
    assert!(
        matches!(&r, Err(FfiErr::ClosureOutside(w)) if w.contains("no variable")),
        "{:?}",
        r.err()
    );
    let mut changed = archive.clone();
    changed[0] ^= 1;
    let mut bad = files.clone();
    bad[3] = (
        ".kpack/rccl_lib_gfx90a.kpack",
        changed.as_slice(),
        sha256(&archive),
    );
    let var = format!("CORAL_TEST_CLOSURE_DATA_{}", std::process::id());
    assert!(matches!(
        PinnedClosure::require_with_env(&bad, &LoaderEnv::default(), Some(&var)),
        Err(FfiErr::PinMismatch { .. })
    ));
    let (hold, held) = std::sync::mpsc::channel::<()>();
    let other = std::thread::spawn(move || held.recv().ok());
    let r = PinnedClosure::require_with_env(&files, &LoaderEnv::default(), Some(&var));
    assert!(
        matches!(&r, Err(FfiErr::EnvThreads(n)) if *n >= 2),
        "{:?}",
        r.err()
    );
    hold.send(()).expect("the held thread waits");
    other.join().expect("the held thread ends");
    assert!(
        std::env::var_os(&var).is_none(),
        "the refused closure set no variable"
    );
    assert!(
        !loaded_objects().iter().any(|o| o.contains("libcldata_")),
        "the refused closures loaded nothing by path"
    );
    std::fs::remove_dir_all(&dir).ok();
}

/// `is_ending` on lines as Linux writes them: the flags are the ninth field, and the thread's name
/// before them may hold spaces and parentheses.
#[test]
fn a_thread_is_ending_by_its_flags_alone() {
    let line = |name: &str, flags: &str| format!("70 ({name}) R 1 70 70 0 -1 {flags} 4 0 0 0 0 0");
    for name in ["coral", "a b) R 1 1 1 1 1 4", ") ("] {
        assert!(!is_ending(&line(name, "4194368")), "{name}");
        assert!(is_ending(&line(name, "4194372")), "{name}");
    }
    for other in [
        "",
        "70 (coral)",
        "70 (coral) R 1 70 70 0 -1",
        &line("coral", "x"),
        &line("coral", "-4"),
    ] {
        assert!(
            !is_ending(other),
            "{other:?} is of another form: the thread counts"
        );
    }
}

/// The names of a real object, and refusals in words that name the file.
#[test]
fn the_dynamic_names_are_read_from_the_bytes() {
    let dir = work("elf");
    let libs = chain(&dir, "elf");
    let d = names_of("mid", &libs[1].1).expect("parses");
    assert_eq!(d.soname, Some(text("libclelf_mid.so.1")));
    assert!(d.needed.contains(&text("libclelf_leaf.so.1")));
    assert!(d.needed.contains(&text("libc.so.6")));
    for cut in [&b"not an elf"[..], &libs[1].1[..64]] {
        assert!(names_of("mid", cut).is_err_and(|w| w.starts_with("mid: ")));
    }
    std::fs::remove_dir_all(&dir).ok();
}

/// The pure rules. Order: leaves first; refused: a file with no soname, a soname that is not its
/// file name, two files with one soname, a cycle. Process check: a closure loaded from its sealed
/// files passes, objects outside the closure are ignored; refused: a second, unpinned copy of a
/// closure library (`libamdhip64.so.6` beside a closure's `libamdhip64.so.7`, or a system copy of
/// the same soname), a closure file no object maps.
#[test]
fn the_order_and_process_rules() {
    let dy = |so: Option<&str>, needed: &[&str]| DynamicNames {
        soname: so.map(text),
        needed: needed.iter().map(|n| text(n)).collect(),
    };
    let top = dy(Some("libtop.so.1"), &["libleaf.so.2", "libc.so.6"]);
    let leaf = dy(Some("libleaf.so.2"), &["libstdc++.so.6", "libc.so.6"]);
    assert_eq!(
        load_plan(&["libtop.so.1", "sub/libleaf.so.2"], &[top, leaf]),
        Ok(LoadPlan {
            order: vec![1, 0],
            system: vec!["libc.so.6", "libstdc++.so.6"]
        })
    );
    assert!(load_plan(&["libx.so.1"], &[dy(None, &[])]).is_err_and(|w| w.contains("no DT_SONAME")));
    assert!(load_plan(&["libx.so.1"], &[dy(Some("liby.so.1"), &[])])
        .is_err_and(|w| w.contains("not its file name")));
    assert!(load_plan(&["libx.so.1"], &[]).is_err_and(|w| w.contains("needs its names")));
    let same = || dy(Some("libx.so.1"), &[]);
    assert!(
        load_plan(&["a/libx.so.1", "b/libx.so.1"], &[same(), same()])
            .is_err_and(|w| w.contains("two closure files"))
    );
    let needs = |own, other| dy(Some(own), &[other]);
    let circle = [
        needs("liba.so.1", "libb.so.1"),
        needs("libb.so.1", "liba.so.1"),
    ];
    assert!(load_plan(&["liba.so.1", "libb.so.1"], &circle).is_err_and(|w| w.contains("cycle")));
    assert!(load_plan(&["liba.so.1"], &circle[..1])
        .is_err_and(|w| w.contains("liba.so.1 needs libb.so.1, which no closure file carries")));

    assert_eq!(
        lib_stem("/opt/rocm/lib/libamdhip64.so.6"),
        Some("libamdhip64.so")
    );
    assert_eq!(
        lib_stem("/opt/rocm/lib/libamdhip64.so.7.2.60300"),
        Some("libamdhip64.so")
    );
    assert_eq!(lib_stem("libomp.so"), Some("libomp.so"));
    assert_eq!(
        lib_stem("libfoo.sort.so.1"),
        Some("libfoo.sort.so"),
        "the last `so` component, not the first `.so`"
    );
    assert_eq!(lib_stem("libLLVM.so.19.0git"), Some("libLLVM.so"));
    assert_eq!(lib_stem("/proc/self/fd/7"), None);
    assert_eq!(
        lib_stem("hipblaslt/library/gfx90a/Kernels.so-000-gfx90a.hsaco"),
        None
    );
    assert_eq!(lib_stem("libfoo.sox"), None);
    use crate::checks::loaded::check_closure;
    let refused = |objects: &[LoadedObject], pinned: &[FileId], libs: &[(&str, FileId)]| {
        let why = check_closure(objects, libs, pinned).err()?;
        Some(in_words(why, objects, libs).to_string())
    };
    let (hip, hsa) = ((1, 10), (1, 11));
    let closure = [("libamdhip64.so.7", hip), ("libhsa-runtime64.so.1", hsa)];
    let pinned = [hip, hsa, (1, 12)];
    let good: Vec<(String, Option<(u64, u64)>)> = vec![
        (String::new(), Some((2, 1))),
        ("/lib64/libc.so.6".into(), Some((2, 2))),
        ("/proc/self/fd/5".into(), Some(hip)),
        ("/proc/self/fd/6".into(), Some(hsa)),
        (
            "/tmp/coral-pinned-tree-x/libhipblaslt.so.1".into(),
            Some((1, 12)),
        ),
        ("/usr/lib/libunrelated.so.3".into(), Some((2, 3))),
    ];
    assert_eq!(refused(&good, &pinned, &closure), None);
    let mut second = good.clone();
    second.push(("/opt/rocm/lib/libamdhip64.so.6".into(), Some((2, 4))));
    assert!(refused(&second, &pinned, &closure).is_some_and(|w| w.contains("libamdhip64.so.6")));
    let mut system = good.clone();
    system.push((
        "/opt/rocm/core-10.2/lib/libhsa-runtime64.so.1".into(),
        Some((2, 5)),
    ));
    assert!(refused(&system, &pinned, &closure).is_some_and(|w| w.contains("second copy")));
    let mut renamed = good.clone();
    renamed.push(("/opt/x/libhsa-runtime64.so.1".into(), None));
    assert!(
        refused(&renamed, &pinned, &closure).is_some(),
        "an unmapped object of a closure soname"
    );
    let mut sort = good.clone();
    sort.push(("/usr/lib/libamdhip64.sort.so.7".into(), Some((2, 6))));
    assert_eq!(
        refused(&sort, &pinned, &closure),
        None,
        "libamdhip64.sort.so is another library"
    );
    let unmapped: Vec<_> = good
        .iter()
        .filter(|(_, id)| *id != Some(hsa))
        .cloned()
        .collect();
    assert!(
        refused(&unmapped, &pinned, &closure).is_some_and(|w| w.contains("libhsa-runtime64.so.1"))
    );
}
