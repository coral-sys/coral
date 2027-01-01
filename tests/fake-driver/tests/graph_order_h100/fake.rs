//! The fake NVIDIA driver in the card's place: the H100's own boot, target and plans, with the
//! model of `model.rs` made small, as `fake-serve` serves the small Llama on that card
//! (`coral_fake_driver::h100_boot`).
use crate::card::{FakeTarget, Target};
use crate::drive::Drive;
pub use crate::model::{ROW, PROMPT_TOKENS};
use coral_backend_cuda::CudaGpu;
use coral_backend_gpu::files::KernelFile;
use coral_fake_driver::h100_boot::{ready_with, H100Start};
use coral_fake_driver::startup::NoCollectives;
use coral_fake_driver::stand_in::declare;
use coral_plan_schema::open::OpenConfig;
use coral_server_command::{Options, Say};
use coral_runtime_plugin::plugin::pinned::PinnedFile;
use coral_server_startup::{Application, NoSession};
use std::sync::OnceLock;

type Make = fn(i32, &[KernelFile], &[PinnedFile]) -> Result<CudaGpu, String>;

/// No kernel runs here, so no control can be seen and no word is the session's.
pub const KERNELS_RUN: bool = false;

/// The pages of the pool where the words of the run say none: more than all requests of both sets
/// take where a page holds 64 rows. DeepSeek-V2-Lite's hold 16, and its step of 16,384 rows wants
/// `--pages 4096`. A card's pool is larger, and a view of it has more places for a walk.
const PAGES: &str = "1024";

static START: OnceLock<H100Start> = OnceLock::new();

/// The server's target.
pub fn card() -> &'static Application {
    &START.get().expect("the boot makes it first").target
}

/// There is none to look for.
pub fn find_device(_: &Options<'_>, _: &mut Say<'_>) -> Result<(), String> {
    Ok(())
}

/// The target that the root opens, with the fake's device.
pub type Inner = FakeTarget<Make, NoCollectives>;

fn device(ordinal: i32, kernels: &[KernelFile], matrix: &[PinnedFile]) -> Result<CudaGpu, String> {
    // Several GPUs load at the same time.
    coral_fake_driver::register_kernels_on(ordinal, kernels);
    coral_fake_driver::fake_cuda_device(ordinal, matrix.first().map(|f| (f.1.as_slice(), f.2)))
}

/// The target of the stand-in files, with made-up kernels that the plans' contracts declare. In
/// `config` each launch goes by its stand-in's digest.
pub fn inner(config: &mut OpenConfig) -> Result<Inner, String> {
    // Nobody here asks which calls came, and what a whole run uploads fills a machine.
    coral_ffi_fakes::recorder::keep_no_calls();
    let made = &START.get().ok_or("no stand-in files")?.made;
    made.accept();
    made.rename(&mut config.plan);
    declare(config)?;
    Ok(FakeTarget {
        target: Target::pinned(made.pins()),
        device: device as Make,
        // For several GPUs: the pinned library by its digest, under the settings of so many ranks.
        // One GPU never asks.
        collectives: |ranks, _| {
            coral_fake_driver::fake_nccl_for(ranks, coral_device_h100::pins::NCCL, None)
        },
    })
}

/// The launch digest by which this GPU has the kernel that the served tables launch as `served`.
pub fn launched_as(served: &[u8]) -> Option<Vec<u8>> {
    START.get()?.made.in_place_of(served).map(<[u8]>::to_vec)
}

/// Makes the inputs in a new directory, runs `coral pin` and the boot order on them, and removes
/// the directory.
pub fn boot(more: &[String]) -> Result<i32, String> {
    let dir = std::env::temp_dir().join(format!("coral-graph-order-h100-{}", std::process::id()));
    std::fs::create_dir(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    // Of a checkpoint of zeros nobody could tell one weight from another.
    if crate::engine::loaded_on::asked().is_some() {
        coral_fake_driver::ckpt::OWN_NUMBERS.store(true, std::sync::atomic::Ordering::Relaxed);
    }
    // The program opens the target itself: the server's own startup is never called.
    #[allow(
        clippy::result_large_err,
        reason = "a refused open comes once, as the program starts"
    )]
    let started = crate::model::on_fake().and_then(|of| {
        ready_with(
            &dir,
            "127.0.0.1:0",
            |_, _, _, _| Err(NoSession::Stopped),
            of,
        )
    });
    let code = started.and_then(|mut start| {
        let mut args = std::mem::take(&mut start.args);
        // `CHECKPOINT`: another folder with a checkpoint of this model, in the place of the one
        // that was made here: so whoever made it sees whether a start takes its files, names,
        // shapes and pins.
        if let Ok(folder) = std::env::var("CHECKPOINT") {
            crate::say(&format!("CHECKPOINT {folder}: its own numbers, not zeros"));
            *args.get_mut(2).ok_or("a start without a checkpoint")? = folder;
        }
        // A target of several GPUs has kernels that are made for its own number of pages.
        if !more
            .iter()
            .any(|word| word == "--pages" || word == "--gpus")
        {
            args.extend(["--pages", PAGES].map(str::to_string));
        }
        args.extend(more.iter().cloned());
        START
            .set(start)
            .map_err(|_| "the stand-in files were made before")?;
        crate::say(
            "FAKE GPU: no kernel runs, the weights are made up and the tokens are the fake's",
        );
        coral_server_command::run(&args, &[&Drive], &mut std::io::stdout())
            .map_err(|e| e.to_string())
    });
    std::fs::remove_dir_all(&dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    code
}
