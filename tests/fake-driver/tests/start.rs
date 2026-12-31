//! **A session that does not start says why, and closes the GPU that was open** (compiled only with
//! `--cfg coral_fake_driver`), through coral-runtime-serving's `ServingSession::running` over the
//! small model on the fake GPU. `start_refused.rs` has the wrong numbers of the session's config. A
//! close is told from a drop by the waits that it asks the vendor for. A fault of that close comes
//! back beside the refusal.
#![cfg(coral_fake_driver)]
use coral_backend_gpu::device::RING_BYTES;
use coral_fake_driver::{all_without_loader_variables, small};
use coral_ffi_fakes::recorder::Call;
use coral_plan_schema::open::{HostCacheSizesWire, OpenRefusedWire, SessionConfig};
use coral_policy_prefix_cache::RadixConfig;
use coral_runtime_serving::NotStarted;
use coral_runtime_plugin::plugin::backend::DRIVER_FAILED;
use coral_runtime_requests::{DeviceFaultWire, FaultOriginWire, FaultWire};
use session_start::{
    asked_at_start, calls_of_a_start, dropped, right, started, turn, whole, ASKED, FULL_AT,
    NO_ROOM, WAITS, Right,
};
use std::ffi::c_int;
use std::sync::atomic::Ordering;

#[path = "support/session_start.rs"]
mod session_start;

/// The planted code: hipErrorLaunchFailure.
const LOST: c_int = 719;
/// The small model's GPU, a row of the plans' device table.
const GPU: u64 = 1;
/// The refusal, over a GPU that was then closed.
fn said(got: Option<NotStarted>) -> Result<OpenRefusedWire, String> {
    let got = got.ok_or("it started")?;
    got.closed
        .map(|_| got.why)
        .map_err(|fault| format!("the close: {fault:?}"))
}

/// The bytes of `lens`.
fn sum(lens: &[usize]) -> u64 {
    lens.iter().map(|&l| l as u64).sum()
}

/// The bytes that a session as `c` says is to pin: what the refusal says of a host that may pin
/// none.
fn least(right: &Right, c: &SessionConfig) -> Result<u64, String> {
    match said(
        asked_at_start(
            right,
            SessionConfig {
                max_pinned_host_bytes: 0,
                ..c.clone()
            },
        )?
        .refused,
    )? {
        OpenRefusedWire::PinnedMemory { needs, may: 0 } => Ok(needs),
        why => Err(format!("{why:?}")),
    }
}

/// **A host that may not pin enough is told how much is needed and what its limit is**, before a
/// byte is pinned. The bytes needed are those of the slots that stay pinned; the vendor is asked
/// for the blocks that hold them, and beside them for the ring alone, through which the slots go
/// that only the load takes. **Those count for nothing**: a limit of the pinned bytes alone is
/// enough, and one byte less is refused.
#[test]
fn a_host_without_the_memory_is_told_the_bytes_and_the_limit() -> Result<(), String> {
    if !all_without_loader_variables("a_host_without_the_memory_is_told_the_bytes_and_the_limit")? {
        return Ok(());
    }
    let _turn = turn();
    let (right, (_, blocks)) = (right()?, whole()?);
    let needs = least(right, &right.session)?;
    // The ring's pieces are cut from the same blocks, behind the slots.
    let pinned = needs + RING_BYTES;
    let last = *blocks.last().ok_or("it starts, and nothing is pinned")? as u64;
    assert!(
        pinned <= sum(&blocks) && sum(&blocks) - last < pinned,
        "{needs} bytes and the ring need each of the blocks {blocks:?}"
    );
    let with = |host_limit| SessionConfig {
        max_pinned_host_bytes: host_limit,
        ..right.session.clone()
    };
    for may in [0, 1, needs - 1] {
        let got = asked_at_start(right, with(may))?;
        assert_eq!(
            said(got.refused)?,
            OpenRefusedWire::PinnedMemory { needs, may }
        );
        assert!(
            got.buffers.is_empty() && got.slots.is_empty(),
            "nothing was asked for: {:?}, {:?}",
            got.buffers,
            got.slots
        );
    }
    assert!(
        asked_at_start(right, with(needs))?.refused.is_none(),
        "the limit is enough"
    );
    Ok(())
}

/// **The slots that only the load takes, and the ring that they went through, go back before the
/// session has started**: behind the last copy of the load the start waits for both streams of the
/// GPU once, for the ring, and gives its blocks back to the driver. No copy names such a slot, so
/// none of them is waited for. Which they are is counted here from the plans: a slot of the load as
/// long as none of any other plan and longer than the whole block table.
#[test]
fn the_loads_own_slots_go_back_before_the_first_step() -> Result<(), String> {
    if !all_without_loader_variables("the_loads_own_slots_go_back_before_the_first_step")? {
        return Ok(());
    }
    let _turn = turn();
    let right = right()?;
    let calls = calls_of_a_start(right)?;
    let copies: Vec<(usize, usize)> = calls
        .iter()
        .enumerate()
        .filter_map(|(i, c)| {
            if let Call::Copy { len, .. } = c {
                Some((i, *len))
            } else {
                None
            }
        })
        .collect();
    let load = right.open.load_plan as usize;
    let of_others: Vec<i64> = (right.open.plan.plans.iter().enumerate())
        .filter(|(q, _)| *q != load)
        .flat_map(|(_, p)| p.frame.allocs.iter().filter(|a| a.device != GPU))
        .map(|a| a.tiles.iter().map(|t| t.constant).sum())
        .collect();
    let table = right
        .session
        .stores
        .iter()
        .filter_map(|s| s.table.as_ref())
        .map(|t| 4 * t.requests * t.max_units_per_request)
        .max();
    let alone = |len: usize| !of_others.contains(&(len as i64)) && Some(len as u64) > table;
    let gone = copies.iter().filter(|c| alone(c.1)).count();
    println!(
        "{gone} of the load's {} slots go back; the block table has {table:?} bytes",
        copies.len()
    );
    assert!(
        0 < gone && gone < copies.len(),
        "some go and some stay, or this test shows nothing"
    );
    let (last, _) = *copies.last().ok_or("the load copies")?;
    let waits = calls[last..]
        .iter()
        .filter(|c| matches!(c, Call::StreamSync { .. }))
        .count();
    assert_eq!(waits, 2, "both streams, once, for the ring");
    assert!(
        calls[last..].iter().any(|c| matches!(c, Call::HostFree(_))),
        "the ring's memory is the driver's again"
    );
    Ok(())
}

/// **The host cache places cost nothing unless they are asked for**: with 0 pages the start asks
/// the driver for the same buffers and the same slots, to the byte and in their order. A start that
/// asks for some over plans that take no page there is refused, and asks for nothing.
#[test]
fn host_cache_asks_for_nothing_unless_wanted() -> Result<(), String> {
    if !all_without_loader_variables("host_cache_asks_for_nothing_unless_wanted")? {
        return Ok(());
    }
    let _turn = turn();
    let (right, (buffers, slots)) = (right()?, whole()?);
    let with = |pages: &[u64], states| {
        let host_cache_sizes = HostCacheSizesWire {
            pages: pages.to_vec(),
            recurrent_states: states,
            max_copies_in_flight: 1,
        };
        SessionConfig {
            max_pinned_host_bytes: u64::MAX,
            host_cache_sizes,
            ..right.session.clone()
        }
    };
    let off = asked_at_start(right, with(&[], 7))?;
    assert!(off.refused.is_none());
    assert_eq!((&off.buffers, &off.slots), (&buffers, &slots));
    assert_eq!(least(right, &with(&[], 7))?, least(right, &right.session)?);
    let none = asked_at_start(right, with(&[2], 0))?;
    assert!(none.buffers.is_empty() && none.slots.is_empty());
    let why = said(none.refused)?;
    assert!(
        matches!(&why, OpenRefusedWire::Startup { why, .. } if why.contains("no plan takes a page there")),
        "{why:?}"
    );
    Ok(())
}

/// **The host cache places of plans that copy are pinned beside the steps' slots**, as many bytes
/// for each page, and the host's limit counts them: the bytes of both are enough, and one less is
/// refused by both numbers before a byte is pinned. **Fewer places than a plan has pages**, or
/// none, are refused with the plan's pieces and the room.
#[test]
fn host_cache_slots_are_counted_beside_the_steps_slots_and_hold_the_largest_copy(
) -> Result<(), String> {
    if !all_without_loader_variables(
        "host_cache_slots_are_counted_beside_the_steps_slots_and_hold_the_largest_copy",
    )? {
        return Ok(());
    }
    let _turn = turn();
    let (copies, (buffers, _)) = (
        Right::new(|made| small::one_layer_that_copies(made, &[1, 2]))?,
        whole()?,
    );
    let units = copies
        .session
        .stores
        .first()
        .ok_or("the small model keeps pages")?
        .units;
    let with = |pages, host_limit| {
        // No place is no list.
        let pages = if pages == 0 { vec![] } else { vec![pages] };
        SessionConfig {
            max_pinned_host_bytes: host_limit,
            host_cache_sizes: HostCacheSizesWire {
                pages,
                recurrent_states: 0,
                max_copies_in_flight: 1,
            },
            ..copies.session.clone()
        }
    };
    let asked = |pages, host_limit| asked_at_start(&copies, with(pages, host_limit));
    let (steps, one, needs) = (
        least(right()?, &right()?.session)?,
        least(&copies, &with(1, 0))?,
        least(&copies, &with(2, 0))?,
    );
    let page = one - steps;
    assert!(
        page > 0 && needs == steps + 2 * page,
        "{steps} for the steps, {one} with a page, {needs} with two"
    );
    let on = asked(2, needs)?;
    assert!(
        on.refused.is_none(),
        "the bytes of both are enough: {:?}",
        on.refused.map(|n| n.why)
    );
    assert_eq!(on.buffers, buffers);
    let short = asked(2, needs - 1)?;
    assert!(short.slots.is_empty(), "nothing was pinned");
    assert_eq!(
        said(short.refused)?,
        OpenRefusedWire::PinnedMemory {
            needs,
            may: needs - 1
        }
    );
    // The plans out have one page and two; they stand after the others, and the one back is the
    // last.
    let plans = i64::try_from(copies.open.plan.plans.len()).expect("few");
    for (pages, plan, more) in [(1, plans - 2, 2), (0, plans - 3, 1)] {
        let why = said(asked(pages, u64::MAX)?.refused)?;
        let OpenRefusedWire::Startup { why, numbers } = &why else {
            return Err(format!("{pages} places: {why:?}"));
        };
        let [p, pieces, room] = numbers[..] else {
            return Err(format!("{pages} places: {numbers:?}"));
        };
        // A page's pieces are alike, each a part of some buffer of the GPU.
        let of_page = u64::try_from(pieces / more).expect("a count");
        assert!(
            why.contains("more pieces at once")
                && p == plan
                && room == i64::from(pages == 1) * (pieces / more),
            "{why}: {numbers:?}"
        );
        assert!(
            buffers.iter().any(|b| *b as u64 == page / of_page * units),
            "{of_page} pieces of a page of {page} bytes: {buffers:?}"
        );
    }
    Ok(())
}

/// **A GPU without room is named, with the bytes that the session needs on it, those that it gave
/// before and those that it refused**, whichever buffer it has no room for.
#[test]
fn a_gpu_without_the_memory_is_named_with_its_bytes() -> Result<(), String> {
    if !all_without_loader_variables("a_gpu_without_the_memory_is_named_with_its_bytes")? {
        return Ok(());
    }
    let _turn = turn();
    let (right, (all, _)) = (right()?, whole()?);
    assert!(all.len() > 2, "it starts, over {} buffers", all.len());
    for at in [0, 1, all.len() - 1] {
        FULL_AT.store(at, Ordering::SeqCst);
        let got = asked_at_start(right, right.session.clone());
        FULL_AT.store(usize::MAX, Ordering::SeqCst);
        let got = got?;
        let (needs, gave, refused) = (sum(&all), sum(&all[..at]), sum(&all[at..=at]));
        let want = OpenRefusedWire::DeviceMemory {
            device: GPU,
            needs,
            gave,
            refused,
            why: DRIVER_FAILED.into(),
            code: Some(NO_ROOM),
        };
        assert_eq!(said(got.refused)?, want, "buffer {at}");
        assert!(
            got.buffers == all[..=at] && got.slots.is_empty(),
            "nothing was asked for after it"
        );
    }
    Ok(())
}

/// The control of the counts above: a clean close asks for more waits than a drop.
#[test]
fn a_close_waits_and_a_drop_waits_less() -> Result<(), String> {
    if !all_without_loader_variables("a_close_waits_and_a_drop_waits_less")? {
        return Ok(());
    }
    let _turn = turn();
    let (right, dropped) = (right()?, dropped()?);
    ASKED.store(0, Ordering::SeqCst);
    assert!(right.opened()?.close().is_ok(), "a clean close");
    let closed = ASKED.load(Ordering::SeqCst);
    assert!(
        closed > dropped,
        "{closed} waits of a close, {dropped} of a drop"
    );
    Ok(())
}

/// A prefix cache that takes no such sizes is a refusal too, though every number of the config is
/// right.
#[test]
fn no_prefix_cache_is_refused_by_name() -> Result<(), String> {
    if !all_without_loader_variables("no_prefix_cache_is_refused_by_name")? {
        return Ok(());
    }
    let _turn = turn();
    let right = right()?;
    let got = started(right.opened()?, right.session.clone(), None).ok_or("it started")?;
    assert!(
        matches!(&got.why, OpenRefusedWire::Startup { why, .. } if why.contains("the prefix cache")),
        "{:?}",
        got.why
    );
    assert!(got.closed.is_ok());
    Ok(())
}

/// The refusal stays the config's, and the fault of the close stands beside it.
#[test]
fn a_fault_of_the_refusals_close_comes_back() -> Result<(), String> {
    if !all_without_loader_variables("a_fault_of_the_refusals_close_comes_back")? {
        return Ok(());
    }
    let _turn = turn();
    let right = right()?;
    let s = right.opened()?;
    WAITS.store(LOST, Ordering::SeqCst);
    let got = started(
        s,
        SessionConfig {
            max_live_requests: 0,
            ..right.session.clone()
        },
        None,
    );
    WAITS.store(0, Ordering::SeqCst);
    let got = got.ok_or("it started")?;
    assert!(
        matches!(&got.why, OpenRefusedWire::Startup { why, .. } if why.contains("live")),
        "{:?}",
        got.why
    );
    let told = |c: &DeviceFaultWire| {
        (c.origin, c.code, c.reason) == (FaultOriginWire::Driver, Some(LOST), DRIVER_FAILED)
    };
    assert!(
        matches!(&got.closed, Err(FaultWire::Device { cause: Some(c) }) if told(c)),
        "{:?}",
        got.closed.err()
    );
    Ok(())
}

/// A session whose state went with a panic starts nothing, and says that it was the panic.
#[test]
fn a_session_that_lost_its_state_starts_nothing() -> Result<(), String> {
    if !all_without_loader_variables("a_session_that_lost_its_state_starts_nothing")? {
        return Ok(());
    }
    let _turn = turn();
    let right = right()?;
    let mut s = right.opened()?;
    s.lose_the_state();
    let got =
        started(s, right.session.clone(), RadixConfig::try_new(16, 4).ok()).ok_or("it started")?;
    assert!(
        matches!(got.closed, Err(FaultWire::Panicked)),
        "{:?}",
        got.closed.err()
    );
    Ok(())
}
