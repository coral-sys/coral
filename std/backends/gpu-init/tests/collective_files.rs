//! **A collective library's files are found by their names**, in the order asked for. A list that
//! does not hold exactly those files, each once, is refused, and the refusal names the wrong file.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_gpu_init::collective_files;
use coral_runtime_plugin::plugin::pinned::PinnedFile;

fn list(names: &[&str]) -> Vec<PinnedFile> {
    names
        .iter()
        .map(|n| ((*n).to_string(), n.as_bytes().to_vec(), [0; 32]))
        .collect()
}

/// Why the files `given` are refused for the names `a` and `b`.
fn why(given: &[&str]) -> Option<String> {
    collective_files(&["a", "b"], &list(given)).err()
}

#[test]
fn files_are_found_by_name_whatever_their_place() {
    for given in [["a", "b"], ["b", "a"]] {
        let files = list(&given);
        let found = collective_files(&["a", "b"], &files).expect("both are there");
        assert_eq!(
            found.iter().map(|f| f.0.as_str()).collect::<Vec<_>>(),
            ["a", "b"],
            "given {given:?}"
        );
    }
}

#[test]
fn a_list_that_is_not_the_files_is_refused_by_name() {
    let cases: [(&[&str], &str); 7] = [
        (&[], "the collective library lacks its file a"),
        (&["a"], "the collective library lacks its file b"),
        (&["b"], "the collective library lacks its file a"),
        (&["a", "b2"], "the collective library lacks its file b"),
        (
            &["a", "b", "c"],
            "the collective library has no use for the file c",
        ),
        (
            &["c", "b", "a"],
            "the collective library has no use for the file c",
        ),
        (
            &["a", "b", "a"],
            "the collective library has twice the file a",
        ),
    ];
    for (given, want) in cases {
        assert_eq!(why(given).as_deref(), Some(want), "given {given:?}");
    }
}
