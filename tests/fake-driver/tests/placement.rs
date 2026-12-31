//! **A plan that lays the page pool out otherwise than the other plans do is refused before a GPU
//! opens**, though the target's own look at the plans (`check_placement`) is not asked here: the
//! plan verifier compares the buffers that last from one record to another. Compiled only with
//! `--cfg coral_fake_driver`. Control: the plans as they were built start a session.
#![cfg(coral_fake_driver)]
#![allow(clippy::expect_used, reason = "a test: it fails loudly")]
use coral_backend_hip::HipGpu;
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::stand_in::declare;
use coral_fake_driver::startup::open_on_fake;
use coral_fake_driver::{fake_device, register_kernels, small, without_loader_variables};
use coral_plan_schema::data::LinearWire;
use coral_policy_prefix_cache::{RadixCache, RadixConfig};
use coral_runtime_serving::{MultiGpuLimits, TensorCodec, WordKindData};
use coral_runtime_plugin::plugin::pinned::PinnedFile;

type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<HipGpu, String>;

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<HipGpu, String> {
    register_kernels(kernels);
    fake_device(ordinal, matrix)
}

/// Why the small model starts no session, with `edit` made to it. `None`: it started, and closed.
fn refused(edit: impl FnOnce(&mut small::SmallModel)) -> Result<Option<String>, String> {
    let made = small::files()?;
    let mut x = small::all(&made)?;
    edit(&mut x);
    declare(&mut x.open)?;
    let opened = match open_on_fake(x.open, made.pins(), device as Make) {
        Ok(s) => s,
        Err(n) => return Ok(Some(format!("startup: {:?}", n.into_parts().0))),
    };
    let cache = RadixConfig::try_new(16, 4).ok();
    match opened.running::<RadixCache>(
        x.session,
        TensorCodec::Int(WordKindData::U32),
        cache,
        MultiGpuLimits {
            depth: 1,
            feed: false,
        },
    ) {
        Ok(s) => s.close().map(|_| None).map_err(|f| format!("{f:?}")),
        Err(n) => Ok(Some(format!("the session: {:?}", n.why))),
    }
}

/// Puts 4096 bytes into the allocation that the first plan has the pool in: before the pool, or
/// after all of it.
fn grown(x: &mut small::SmallModel, before: bool) {
    let frame = &mut x.open.plan.plans[0].frame;
    let alloc = frame.buffers[x.pool[0]].alloc;
    let tiles = &mut frame.allocs[usize::try_from(alloc).expect("its number")].tiles;
    let more = LinearWire {
        constant: 4096,
        terms: vec![],
        stride_terms: vec![],
    };
    if before {
        tiles.insert(0, more);
        frame
            .buffers
            .iter_mut()
            .filter(|b| b.alloc == alloc)
            .for_each(|b| b.first += 1);
    } else {
        tiles.push(more);
    }
}

#[test]
fn a_pool_laid_out_otherwise_in_one_plan_is_refused() -> Result<(), String> {
    if !without_loader_variables("a_pool_laid_out_otherwise_in_one_plan_is_refused")? {
        return Ok(());
    }
    assert_eq!(
        refused(|_| ())?,
        None,
        "control: the plans as they were built"
    );
    // Before the pool, so that its first byte is another; and after it, so that its memory has
    // another size.
    for before in [true, false] {
        let why = refused(|x| grown(x, before))?.ok_or(format!("before: {before}: it started"))?;
        assert!(
            why.starts_with("startup: Plan {") && why.contains("a plan has another buffer"),
            "{why}"
        );
    }
    Ok(())
}
