//! **What a start tells the user**: why it did not start, and where the copies to host memory run.
//! Also what the server says of a math operator that has no description.
use super::*;

/// Said of a math operator that the operator library does not describe.
pub(super) const NO_WORDS: &str = "and nothing states how wide its error bound is";

/// The line at the end of a stage of the start of `target`: the seconds since it `began`, and
/// `what` has ended. So its log says where a start spends its time.
pub(super) fn stage_line(target: &str, began: Instant, what: &str) -> String {
    format!(
        "{target}: start: {:.1} s: {what}",
        began.elapsed().as_secs_f64()
    )
}

/// What the load takes of the host's memory at once, on a card whose driver says what it holds.
pub(super) fn at_once_line(target: &str, bytes: u64) -> String {
    format!(
        "{target}: of that memory the load takes at most {bytes} bytes at once, the checkpoint's files and the server itself among them"
    )
}

/// **Why the session did not start on `gpus`**, for the server to print. A lack of memory is said
/// in words, with the GPU's number as the user gave it and what to do. `first`: the row of the
/// first GPU in the plans' device table. `host_cache_sizes`: the size of the host cache.
pub(super) fn not_started(
    why: &OpenRefusedWire,
    first: u64,
    gpus: &[u32],
    host_cache_sizes: &HostCacheFootprint,
) -> String {
    let HostCacheFootprint { pages, bytes } = host_cache_sizes;
    let host_cache = match &pages[..] {
        [] => String::new(),
        _ => format!(
            ". {HOST_CACHE_PAGES} {} asks for {bytes} bytes of it, and somewhat more is pinned, in whole blocks: {FEWER_HOST_CACHE_PAGES}",
            listed(pages)
        ),
    };
    match why {
        OpenRefusedWire::PinnedMemory { needs, may } => format!(
            "the host may not pin the memory that the session needs: {needs} bytes needed, {may} bytes that the server allows itself to pin, \
             which is what the host had free beside the checkpoint. Free host memory, or raise the limit of its container, and start again{host_cache}"
        ),
        OpenRefusedWire::PinnedRefused { why, code } => {
            let code = code.map_or(String::new(), |c| format!(", code {c}"));
            format!("the driver did not give the pinned host memory that the session needs ({why}{code}){host_cache}")
        }
        OpenRefusedWire::DeviceMemory { device, needs, gave, refused, why, code } => {
            let code = code.map_or(String::new(), |c| format!(", code {c}"));
            let gpu = (first..).zip(gpus).find(|(r, _)| r == device).map_or(format!("in row {device}"), |(_, n)| n.to_string());
            format!(
                "GPU {gpu} did not give the memory that the session needs on it: {needs} bytes needed; it gave {gave} and refused a buffer of \
                 {refused} ({why}{code}). Another process may hold memory there{}",
                flag_suffix_hint("starts with fewer --pages, which need less")
            )
        }
        why => format!("{why:?}"),
    }
}

/// Which queue the copies to host memory and back use, in one sentence. `None`: no plan copies.
pub(super) fn copies_line(copies: HostCopyQueue) -> Option<String> {
    const COPIES: &str = "offload to the host cache and restore";
    match copies {
        HostCopyQueue::Unused => None,
        HostCopyQueue::Own => Some(format!(
            "{COPIES} have a queue of their own, the copy stream"
        )),
        HostCopyQueue::Steps { why, plan } => {
            let of = plan.map_or(String::new(), |q| format!(" (plan {q})"));
            Some(format!(
                "{COPIES} share the queue of the steps, since {why}{of}"
            ))
        }
    }
}

/// For a server whose draft model runs a pass behind each step (`passes`) and whose copies have a
/// queue of their own: when the copies run, and how many at once, which is either what the start
/// says (`most`) or decided by the server. `None` for any other server: there all copies go behind
/// a launch.
pub(super) fn copies_beside_passes(
    copies: HostCopyQueue,
    passes: bool,
    most: Option<&str>,
) -> Option<String> {
    let at_once = most.map_or(
        "the server counts how many go at once, by its own times".into(),
        |n| format!("at most {n} go at once, as the start says"),
    );
    (copies == HostCopyQueue::Own && passes).then(|| format!(
        "pages are restored from the host cache while a step and its draft pass run, and are offloaded behind a step's launch, in pieces sized to be through before that step's tokens are due; {at_once}"
    ))
}

/// What a start with `HOST_CACHE_PAGES` says on a card whose `Card::host_copies_seen` is false.
pub(super) const NOT_SEEN: &str = "that a restore reads what an offload left in the host cache was seen on a card of another kind only, not on one of this kind";

/// Why target `name`, which serves `model`, does not take a checkpoint. The likely cases are said
/// in words: a model of another kind, and weights in a form that the target has no kernels for.
pub(super) fn not_the_targets(e: ModelError, name: &str, model: &str) -> String {
    const QUANTIZED: &str = "quantization_config.quant_method";
    match e {
        ModelError::Unsupported(key, ConfigValue::Text(kind)) if key == "model_type" => {
            format!("config.json describes a model of the kind `{kind}`, and `coral serve {name}` serves {model}")
        }
        ModelError::Unsupported(key, ConfigValue::Text(form)) if key == QUANTIZED => {
            format!(
                "config.json: the weights are quantized (`{form}`), and `coral serve {name}` has no kernels for that"
            )
        }
        ModelError::Missing(key) if key == QUANTIZED => {
            format!("config.json: the weights are not quantized, and `coral serve {name}` has kernels for quantized ones alone")
        }
        e => format!("config.json: {e:?}"),
    }
}
