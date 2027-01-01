//! **No server's list of laws holds the law of a row of rows** (`coral/row-of-rows`). It is there
//! for a test that compares two graphs of one model (`qwen_query_heads.rs`). A plan's node that a
//! law replaces is none of the plain rewrites that the sentence over several GPUs speaks of
//! (`plain_at`, `core/spec/src/serving/by_model.rs`), so a server that took it would serve plans
//! outside that sentence.
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_gemma3_mi210_session::Mi210Pictures;
use coral_graph_ir::list;
use coral_graph_ir::plugin::list::IdList;
use coral_deepseek4_h100_session::H100DeepSeek4;
use coral_qwen36_h100_fp8_session::H100Qwen36Fp8;
use coral_rewrite_deepseek4::lists::V4MeshLaws;
use coral_shared_h100::H100Lm;
use coral_rewrite_dense::row_of_rows::RowOfRows;
use coral_shared_mi210::Mi210Lm;
use coral_runtime_serving::RootPicks;
use coral_test_plans::libraries::{LmHeld, LmLaws};
use coral_shared_tpu::MeshV5e;
use coral_shared_tpu_v6e::MeshV6e;
use std::path::Path;

fn holds<L: IdList>() -> bool {
    L::find("coral/row-of-rows").is_some()
}

fn of_root<P: RootPicks>() -> bool {
    holds::<P::Laws>()
}

/// The source of DeepSeek-V4's root on eight v6e chips, in the folder of the engines.
const V4_MESH: &str = "deepseek4/tpu-session/src/lib.rs";

#[test]
fn no_server_holds_the_law_of_a_row_of_rows() {
    let roots = [
        ("deepseek4 on the H100", of_root::<H100DeepSeek4>()),
        ("dense on the H100", of_root::<H100Lm>()),
        ("dense on the MI210", of_root::<Mi210Lm>()),
        ("dense on eight v5e chips", of_root::<MeshV5e>()),
        ("dense on eight v6e chips", of_root::<MeshV6e>()),
        ("gemma3 with pictures", of_root::<Mi210Pictures>()),
        ("qwen36 in FP8", of_root::<H100Qwen36Fp8>()),
        // This root is no dependency of these tests: its list is asked by the name that it has
        // there.
        (V4_MESH, holds::<V4MeshLaws>()),
    ];
    for (root, holds) in roots {
        assert!(!holds, "{root}");
    }
    // The law is found by that name where a list has it.
    assert!(holds::<list![RowOfRows<LmHeld>, ..LmLaws<LmHeld>]>());
    // These are all roots of the engines: a new one is asked too.
    let engines = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../engines");
    let mesh = std::fs::read_to_string(engines.join(V4_MESH)).expect("the root's source");
    let laws: Vec<&str> = mesh.lines().filter(|l| l.contains("type Laws =")).collect();
    assert_eq!(laws, ["    type Laws = V4MeshLaws;"], "{V4_MESH}");
    assert_eq!(roots_under(&engines), roots.len());
}

/// How many `impl RootPicks for` the sources under `folder` have.
fn roots_under(folder: &Path) -> usize {
    let entries = std::fs::read_dir(folder).expect("a folder of the engines");
    let count = |at: &Path| {
        if at.is_dir() {
            return roots_under(at);
        }
        if at.extension().is_none_or(|e| e != "rs") {
            return 0;
        }
        let text = std::fs::read_to_string(at).expect("a source");
        text.lines()
            .filter(|l| l.starts_with("impl RootPicks for "))
            .count()
    };
    entries.map(|e| count(&e.expect("an entry").path())).sum()
}
