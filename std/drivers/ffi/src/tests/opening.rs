//! Where the system's loader would find a library that no pin covers ([`refuse_found`]).
use crate::opening::{found, listed_file};
use crate::{refuse_found, LoaderPlaces};

/// A directory of this test's own, and the path of a loader cache in it that holds `text`.
fn machine(test: &str, text: &str) -> (std::path::PathBuf, String) {
    let dir = std::env::temp_dir().join(format!("coral-{test}-{}", std::process::id()));
    std::fs::create_dir_all(&dir).expect("a folder");
    let cache = dir.join("cache");
    std::fs::write(&cache, text).expect("the cache");
    (dir, cache.to_string_lossy().into_owned())
}

/// **A library that a vendor looks for is found where the loader would find it**: by its name in
/// the cache, also when the entry's path ends in another name or other bytes come directly before
/// the string, or as a file in one of the directories. Not found: a longer name, a path with a
/// directory of that name, and a device in the file's place.
#[test]
fn a_library_the_loader_would_find_is_found() {
    let (dir, _) = machine("found", "");
    let dirs = [dir.to_str().expect("a path")];
    for n in ["libhsa-amd-aqlprofile64.so.1", "libnccl-net.so"] {
        let near = format!("glibc-ld.so.cache1.1\0{n}x\0/opt/{n}x\0/opt/{n}/other.so\0");
        let find = |more: &str| found(&[n], format!("{near}{more}").as_bytes(), &dirs);
        assert_eq!(find(""), None, "{n}: other names");
        assert_eq!(
            find(&format!("/opt/rocm/lib/{n}\0")),
            Some(format!("/opt/rocm/lib/{n}")),
            "its path"
        );
        assert_eq!(
            find(&format!("{n}\0/opt/rocm/lib/{n}.0.60400\0")).as_deref(),
            Some(n),
            "the path ends otherwise"
        );
        assert_eq!(
            find(&format!("@/opt/{n}\0")),
            Some(format!("@/opt/{n}")),
            "the last byte of an entry in front"
        );
        let file = dir.join(n);
        std::os::unix::fs::symlink("/dev/null", &file)
            .expect("what a mount that hides the file looks like");
        assert_eq!(find(""), None, "hidden");
        std::fs::remove_file(&file).expect("the link goes");
        std::fs::write(&file, b"a library").expect("a file");
        assert_eq!(find("").as_deref(), file.to_str(), "in a folder");
        std::fs::remove_file(&file).expect("the file goes");
    }
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}

/// **A refusal names the file that an entry of the loader's cache leads to**, also when that file
/// has another name. Controls: a name without an entry, a truncated list and an empty cache give no
/// file; for a cache of another form the refusal names the string that it found.
#[test]
fn the_file_of_an_entry_is_named() {
    let (name, file) = ("libnccl-net.so", "/opt/other/plugin.so.7");
    // One entry: the header of 48 bytes, the entry of 24, then the two strings.
    let mut cache = b"glibc-ld.so.cache1.1".to_vec();
    cache.extend(1u32.to_le_bytes());
    cache.resize(48, 0);
    let after = u32::try_from(name.len()).expect("a short name") + 1;
    for word in [3, 72, 72 + after, 0, 0, 0] {
        cache.extend(word.to_le_bytes());
    }
    cache.extend(format!("{name}\0{file}\0").bytes());
    assert_eq!(listed_file(&cache, name).as_deref(), Some(file));
    assert_eq!(
        listed_file(&[b"an older list\0", &cache[..]].concat(), name).as_deref(),
        Some(file),
        "behind another list"
    );
    assert_eq!(listed_file(&cache, "librccl-profiler.so"), None);
    assert_eq!(
        (listed_file(&cache[..60], name), listed_file(b"", name)),
        (None, None)
    );
    let (dir, path) = machine("entry", "");
    std::fs::write(&path, &cache).expect("the cache");
    let refuse = || {
        refuse_found(
            &[name],
            &LoaderPlaces {
                cache: &path,
                dirs: &[],
            },
            "The vendor",
            "look there",
        )
    };
    let why = refuse().expect_err("refused").to_string();
    assert!(
        why.contains(&format!(
            "The vendor would find and load {file}, which no pin covers: look there"
        )),
        "{why}"
    );
    std::fs::write(&path, format!("{name}\0")).expect("the cache");
    let why = refuse().expect_err("refused").to_string();
    assert!(why.contains(&format!("load {name},")), "{why}");
    std::fs::remove_dir_all(&dir).expect("the folder goes");
}
