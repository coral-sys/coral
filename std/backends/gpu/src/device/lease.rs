//! **Whether this process may open a GPU at all**, by three variables of its environment. On
//! hardware of one's own none of them is set, and the GPU opens. In a job of the scheduler the job
//! has to say that its GPUs are meant. The look guards against mistakes. It is no security
//! boundary: whoever starts the process sets its environment.
use super::DeviceOpenRefusal;
use std::ffi::{OsStr, OsString};

/// The variable in which a job names itself as the holder of its GPUs, by its own id
/// ([`JOB_ENV`]).
pub const LEASE_ENV: &str = "CORAL_GPU_LEASE";
/// The scheduler's job id variable.
pub const JOB_ENV: &str = "SLURM_JOB_ID";
/// The variable by which a managed deployment asks for a lease outside a job too: `1` does, `0` is
/// as unset, and any other value is refused.
pub const REQUIRE_LEASE_ENV: &str = "CORAL_REQUIRE_GPU_LEASE";

/// A build for the programs that try things on a card. They always need a lease, for they are
/// started by hand, on machines that others use too. No served build has one of these cfgs
/// (`tools/served_rustc.sh`).
#[cfg(any(coral_graph_probe, coral_event_times, coral_record_calls))]
const TRIES_CARDS: bool = true;
#[cfg(not(any(coral_graph_probe, coral_event_times, coral_record_calls)))]
const TRIES_CARDS: bool = false;

/// **The GPU lease check, as a pure function** of what [`LEASE_ENV`], [`JOB_ENV`] and
/// [`REQUIRE_LEASE_ENV`] hold (`None`: not set):
///
/// | lease | job | |
/// | --- | --- | --- |
/// | not set | not set | opens, unless a lease is required |
/// | not set | a job | refused |
/// | the job's id | a job | opens |
/// | another word | a job | refused |
/// | a word | not set | refused |
///
/// A value that is empty, is not UTF-8 or has a blank or a control character in it is refused, and
/// never read as unset.
pub fn lease_refusal(
    lease: Option<&OsStr>,
    job: Option<&OsStr>,
    require: Option<&OsStr>,
) -> Option<DeviceOpenRefusal> {
    judged(lease, job, require).err()
}

fn judged(
    lease: Option<&OsStr>,
    job: Option<&OsStr>,
    require: Option<&OsStr>,
) -> Result<(), DeviceOpenRefusal> {
    let required = match require.map(OsStr::to_str) {
        None | Some(Some("0")) => false,
        Some(Some("1")) => true,
        Some(_) => return Err(malformed(REQUIRE_LEASE_ENV, require)),
    };
    let job = word(JOB_ENV, job)?;
    match (word(LEASE_ENV, lease)?, job) {
        (None, None) if required => Err(DeviceOpenRefusal::LeaseRequired),
        (None, None) => Ok(()),
        (None, Some(job)) => Err(DeviceOpenRefusal::NoLease { job: job.into() }),
        (Some(lease), Some(job)) if lease == job => Ok(()),
        (Some(lease), job) => Err(DeviceOpenRefusal::OtherJob {
            lease: lease.into(),
            job: job.map(Into::into),
        }),
    }
}

/// What the variable `name` holds, if it is set.
fn word<'a>(
    name: &'static str,
    value: Option<&'a OsStr>,
) -> Result<Option<&'a str>, DeviceOpenRefusal> {
    let Some(set) = value else { return Ok(None) };
    let bad = |c: char| c.is_whitespace() || c.is_control();
    match set.to_str() {
        Some(w) if !w.is_empty() && !w.contains(bad) => Ok(Some(w)),
        _ => Err(malformed(name, value)),
    }
}

fn malformed(name: &'static str, value: Option<&OsStr>) -> DeviceOpenRefusal {
    DeviceOpenRefusal::LeaseMalformed {
        name,
        value: value.map(OsStr::to_os_string).unwrap_or_default(),
    }
}

/// What [`REQUIRE_LEASE_ENV`] says to a build, which may ask for a lease by itself.
pub(super) fn required(tries_cards: bool, set: Option<OsString>) -> Option<OsString> {
    if tries_cards {
        Some("1".into())
    } else {
        set
    }
}

/// Refuses by [`lease_refusal`] on the process environment, before any vendor library loads.
pub(super) fn check_lease() -> Result<(), DeviceOpenRefusal> {
    let require = required(TRIES_CARDS, std::env::var_os(REQUIRE_LEASE_ENV));
    judged(
        std::env::var_os(LEASE_ENV).as_deref(),
        std::env::var_os(JOB_ENV).as_deref(),
        require.as_deref(),
    )
}

/// What is set and what to do about it, for a refusal of this file's.
pub(crate) fn lease_words(why: &DeviceOpenRefusal) -> Option<String> {
    Some(match why {
        DeviceOpenRefusal::NoLease { job } => format!(
            "{JOB_ENV} is {job} and {LEASE_ENV} is not set: in a Slurm job the GPU lease has to be \
             given; if this job holds the GPUs, set {LEASE_ENV}={job}"
        ),
        DeviceOpenRefusal::OtherJob {
            lease,
            job: Some(job),
        } => format!(
            "{LEASE_ENV} is {lease} and {JOB_ENV} is {job}: the GPU lease is another job's; if \
             this job holds the GPUs, set {LEASE_ENV}={job}"
        ),
        DeviceOpenRefusal::OtherJob { lease, job: None } => format!(
            "{LEASE_ENV} is {lease} and {JOB_ENV} is not set: the GPU lease is of a job that this \
             process is not in; start it inside that job, or, on GPUs of your own without Slurm, \
             unset {LEASE_ENV}"
        ),
        DeviceOpenRefusal::LeaseRequired => format!(
            "a GPU lease is required, by {REQUIRE_LEASE_ENV}=1 or by a test build, and neither \
             {LEASE_ENV} nor {JOB_ENV} is set: start it inside a Slurm job that holds the GPUs, \
             with {LEASE_ENV} set to the job's id; on a machine without Slurm whose GPUs you hold, \
             set both to one word"
        ),
        DeviceOpenRefusal::LeaseMalformed { name, value } if *name == REQUIRE_LEASE_ENV => format!(
            "{name} is {value:?}: 1 requires a GPU lease, 0 or unset does not, and nothing else is \
             taken"
        ),
        DeviceOpenRefusal::LeaseMalformed { name, value } => format!(
            "{name} is set to {value:?}, which is no job's id: it is empty, is not UTF-8 or has a \
             blank or a control character in it; unset it, or set it to the id of the Slurm job"
        ),
        DeviceOpenRefusal::Ffi(_) => return None,
    })
}
