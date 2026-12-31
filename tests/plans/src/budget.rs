//! **The upload budget of a serving step**: how many bytes the uploads of one step stage. Counted
//! from the plan's data at the largest parameters, so a plan whose step would send a large table is
//! seen before it runs. A serving step evaluates none of the uploads' facts: its block is written
//! in place (`written_targets`).
use coral_plan_ir::data::*;

/// The largest number of points of a box: each bound at the largest parameters and coordinates.
fn volume(bounds: &[LinearData], params: &[(i64, i64)]) -> u128 {
    let mut sides: Vec<i128> = Vec::new();
    for b in bounds {
        let mut n = i128::from(b.constant);
        for (c, v) in &b.terms {
            let top = match v {
                VarData::Param(p) => params
                    .get(p.0 as usize)
                    .map_or(0, |r| if *c < 0 { r.0 } else { r.1 }.into()),
                VarData::Dim(d) if *c > 0 => sides.get(*d as usize).map_or(0, |s| s - 1),
                VarData::Dim(_) | VarData::ItemDiv(_) | VarData::ItemMod(_) => 0,
            };
            n += i128::from(*c) * top;
        }
        sides.push(n.max(0));
    }
    sides.iter().map(|&s| s.unsigned_abs()).product()
}

fn view_bytes(v: &ViewData, params: &[(i64, i64)]) -> u128 {
    volume(&v.bounds, params) * v.cells.iter().map(|c| u128::from(c.width)).sum::<u128>()
}

fn is_host(d: &DeploymentData, dev: u64) -> bool {
    d.devices
        .get(dev as usize)
        .is_some_and(|x| matches!(x.kind, DeviceKindData::Host))
}

/// `e` has a launch that copies from the host onto a device.
pub fn is_upload(d: &DeploymentData, e: &EventData) -> bool {
    e.launches
        .iter()
        .any(|l| !is_host(d, l.device) && l.peer.is_some_and(|x| is_host(d, x)))
}

/// The upload events of plan `p`.
fn uploads<'a>(d: &'a DeploymentData, p: usize) -> impl Iterator<Item = &'a EventData> + 'a {
    d.plans[p]
        .units
        .iter()
        .flat_map(move |u| &d.contracts[u.contract.0 as usize].events)
        .filter(move |e| is_upload(d, e))
}

/// The bytes that one step of plan `p` stages, over all its upload units, whether an upload states
/// a fact of what it wrote or none.
pub fn step_bytes(d: &DeploymentData, p: usize) -> u128 {
    let params = &d.plans[p].frame.params;
    let of = |e: &EventData| e.writes.iter().map(|v| view_bytes(v, params)).sum::<u128>();
    uploads(d, p).map(of).sum()
}

/// The bytes of each upload of [`step_bytes`], the largest first: for a step that is over, which
/// tables make it so.
pub fn upload_bytes(d: &DeploymentData, p: usize) -> Vec<u128> {
    let params = &d.plans[p].frame.params;
    let mut each: Vec<_> = uploads(d, p)
        .flat_map(|e| &e.writes)
        .map(|v| view_bytes(v, params))
        .collect();
    each.sort_unstable_by(|a, b| b.cmp(a));
    each
}

/// The tables that name a place of the store of states for each row of a request that may leave one
/// there: where the state goes (`to`), the same for the convolution's own kernel, which takes a
/// piece of a prompt out of it (`word_to`), and for the rule's kernel, with the place that the
/// request starts from in front (`word_places`).
const STATE_TABLES: u128 = 3;

/// The most that a step of `rows` rows of `reqs` requests may stage on `devices` devices: on each,
/// 64 bytes a row, 128 a request, and 4,096 beside them; and where a request may leave a state
/// after each of `states` rows of its own, a word for each in each of the three tables that name
/// such a place. `states` is 0 for a target that leaves one state a request and a step, whose word
/// is among the 128 bytes. It is an alarm, set just over what the served plans stage, and no limit
/// of a card: a word for each place of a context of 131,072 tokens is over it in every step of up
/// to 4,096 rows.
pub fn most_bytes(devices: u64, rows: u64, reqs: u64, states: u64) -> u128 {
    let a_request = 128 + 4 * STATE_TABLES * u128::from(states);
    u128::from(devices) * (64 * u128::from(rows) + a_request * u128::from(reqs) + 4096)
}
