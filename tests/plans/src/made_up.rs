//! **Kernels made up for a test** ([`Kernels`]): what they are declared to be is what a test put in
//! ([`origins`]), so a test opens plans whose kernels no target declares, the CPU's or those of a
//! small model at widths that no kernel has. A library takes them as its last part, for example
//! `LmLibrary<made_up::Kernels>`. Nothing is shown by it about a kernel. No server has them: a root
//! names its own.
use coral_plan_ir::each_part::Sequential;
use crate::moved::{buffers_of, renamed};
use crate::read::run_by;
use coral_made_up::{MadeUpAnswer, MadeUp, Question};
use coral_graph_ir::data::RegisteredSpec;
use coral_plan_ir::data::{
    BufferData, CellData, ContractData, DeploymentData, DeviceKindData, LaunchData, PortData,
    ViewData,
};
use coral_plan_ir::ids::BufferIx;
use coral_plan_ir::model::ModelData;
use coral_plan_ir::plugin::kernels::{
    DeclaredKernel, DeclaredOp, NamesKernels, OwnRead, OwnReadWhy, RoleData,
};
use coral_plan_ir::refusal::{Refusal, Rule};
use coral_plan_devices::declared::{
    check_reads_named, no_origin, read_not_held, read_untold, DeclarationCheck,
};
use coral_plan_dataflow::served_library::ServedLibrary;
use coral_plan_verifier::from_wire::origins_of;
use coral_plan_verifier::verify::{verify_deployment, VerifiedDeployment};
use coral_plan_schema::data::LinearWire;
use coral_plan_schema::ids::{BufferIxWire, ParamIxWire};
use coral_plan_schema::origin::{OriginPlaceWire, DeclarationOriginWire};
use std::collections::BTreeMap;
use std::sync::{Mutex, OnceLock, PoisonError};

/// A contract that a test put in. Its parameters have the numbers that the plans give them. Its
/// buffers are those that it names and no other, counted in the order of the plans: a kernel
/// answers for its own buffers, and two others of a plan may name the same bytes.
struct Made {
    contract: ContractData,
    ops: Vec<RegisteredSpec>,
    codecs: Vec<RegisteredSpec>,
    params: Vec<(i64, i64)>,
    /// Of each buffer the device that it lies on.
    buffers: Vec<u64>,
}

/// What was put in, by the number that [`DeclarationOriginWire::row`] names, and the backend of its
/// devices, which is one for the process.
static MADE: Mutex<Vec<Made>> = Mutex::new(Vec::new());
static BACKEND: OnceLock<String> = OnceLock::new();

/// The name of each made-up kernel.
const NAME: &str = "made-up";

/// Whether `o` names one of these kernels.
#[must_use]
pub fn is_made_up(o: &DeclarationOriginWire) -> bool {
    o.name == NAME
}

/// **The kernels that this process put in.**
pub type Kernels = MadeUp<PutIn>;

/// What was put in answers one [`Question`] of verified startup.
pub struct PutIn(MadeUpAnswer);

impl From<Question> for PutIn {
    fn from(asked: Question) -> PutIn {
        PutIn(MadeUpAnswer {
            target: BACKEND.get().map_or("", String::as_str),
            kernel: Made::of(&asked),
        })
    }
}

impl From<PutIn> for MadeUpAnswer {
    fn from(p: PutIn) -> MadeUpAnswer {
        p.0
    }
}

impl Made {
    /// What was put in under the number that `asked` names.
    fn of(asked: &Question) -> Option<DeclaredKernel> {
        let all = MADE.lock().unwrap_or_else(PoisonError::into_inner);
        let made = all
            .get(usize::try_from(asked.variant).ok()?)
            .filter(|_| asked.name == NAME && asked.args.is_empty())?;
        let op = |r: &RegisteredSpec| DeclaredOp {
            id: r.id.clone(),
            words: r.attributes.iter().map(|w| Some(*w)).collect(),
        };
        let mut x = DeclaredKernel {
            contract: shown(made.contract.clone()),
            ops: made.ops.iter().map(op).collect(),
            codecs: (0u64..).zip(made.codecs.iter().cloned()).collect(),
            params: made.params.clone(),
            // A rank is the device of its number here ([`origins`]).
            roles: made
                .buffers
                .iter()
                .map(|d| RoleData {
                    bytes: None,
                    rank: *d,
                    align: 1,
                    scratch: false,
                })
                .collect(),
            places: vec![],
            masked: vec![],
            own_reads: vec![],
            for_value: vec![],
        };
        name_reads(&mut x);
        Some(x)
    }
}

/// Names each read for which a start asks a name, as what the launch wrote itself: these kernels
/// are made from a plan's contracts, and the names stand in the kernels' own texts.
fn name_reads(x: &mut DeclaredKernel) {
    while let Err(old) = check_reads_named(x) {
        let of = usize::try_from(old.event).ok();
        let Some(e) = of.and_then(|n| x.contract.events.get(n)) else {
            return;
        };
        let cells = |v: &ViewData| -> Vec<ViewData> {
            let own = v.cells.iter().filter(|c| c.buffer.0 == old.buffer);
            let one = |c: &CellData| ViewData {
                cells: vec![c.clone()],
                ..v.clone()
            };
            own.map(one).collect()
        };
        let named = x
            .own_reads
            .iter()
            .any(|o| o.event == old.event && o.view.cells.iter().any(|c| c.buffer.0 == old.buffer));
        // What is still refused with the names is a start's to refuse.
        if named || ![read_untold(), read_not_held()].contains(&old.cause) {
            return;
        }
        let views = e.reads.iter().flat_map(cells);
        x.own_reads.extend(views.map(|view| OwnRead {
            event: old.event,
            view,
            why: OwnReadWhy::WrittenInside,
        }));
    }
}

/// Whether the plan that has the contract `k` states no value of it.
fn states_no_value(k: &ContractData) -> bool {
    let (items, one) = (&k.items, &k.items.linear);
    k.inputs.is_empty()
        && k.body.is_empty()
        && k.outputs.is_empty()
        && items.words.is_empty()
        && one.constant == 1
        && one.terms.is_empty()
        && one.stride_terms.is_empty()
}

/// The contract `k` of a plan, as a kernel's declaration. Where the plan states no value it has the
/// contract without its inputs, and the kernel's own text has them. So each cell that such a
/// contract reads is an input here, and the plan is still asked what fills it.
fn shown(mut k: ContractData) -> ContractData {
    if !states_no_value(&k) {
        return k;
    }
    let cells = k.events.iter().flat_map(|e| &e.reads);
    k.inputs = cells
        .map(|view| PortData {
            view: view.clone(),
            members: k.items.clone(),
            zero: vec![],
            mirror: None,
            pin: None,
        })
        .collect();
    k
}

/// Buffers, each with its device.
type Homes = Vec<(u64, u64)>;

/// The backend of the device that `l` runs a kernel on; `None` for a copy and for the host's work,
/// which need no declaration.
fn target_of<'a>(d: &'a DeploymentData, l: &LaunchData) -> Option<&'a str> {
    match (&l.peer, &d.devices.get(l.device as usize)?.kind) {
        (None, DeviceKindData::Device { backend }) => Some(backend),
        _ => None,
    }
}

/// **Puts every contract of `d` that a plan runs on a device among [`Kernels`]**, each parameter
/// from the least to the largest value that a plan which runs it gives it, and gives the origins
/// that name them, one for each contract of `d`. A contract changed after this is not the declared
/// one.
///
/// # Errors
/// Kernels of two backends in one process, a plan that runs a contract that is not there, or two
/// plans that run one contract and have a buffer of it on two devices.
pub fn origins(d: &DeploymentData) -> Result<Vec<Option<DeclarationOriginWire>>, String> {
    // Of each contract that a plan runs: the ranges of the parameters, as far as all the plans that
    // run it have them, and each buffer that it names with its device.
    let mut runs: BTreeMap<usize, (Vec<(i64, i64)>, Homes)> = BTreeMap::new();
    for plan in &d.plans {
        let device = |b: &BufferData| plan.frame.allocs.get(b.alloc as usize).map(|a| a.device);
        let buffers: Vec<u64> = plan
            .frame
            .buffers
            .iter()
            .map(device)
            .collect::<Option<_>>()
            .ok_or("a buffer without its allocation")?;
        for k in run_by(plan) {
            let params = &plan.frame.params;
            let named = buffers_of(
                d.contracts
                    .get(k.0 as usize)
                    .ok_or("a unit without a contract")?,
            );
            let own = named
                .into_iter()
                .map(|b| buffers.get(b as usize).map(|at| (b, *at)));
            let own: Homes = own
                .collect::<Option<_>>()
                .ok_or("a contract names a buffer that its plan has not")?;
            let (ranges, homes) = runs
                .entry(k.0 as usize)
                .or_insert_with(|| (params.clone(), own.clone()));
            ranges.truncate(params.len());
            ranges
                .iter_mut()
                .zip(params)
                .for_each(|(r, p)| *r = (r.0.min(p.0), r.1.max(p.1)));
            if let Some((a, _)) = homes.iter().zip(&own).find(|(a, b)| a != b) {
                return Err(format!(
                    "contract {}: two plans have buffer {} on two devices",
                    k.0, a.0
                ));
            }
        }
    }
    let mut all = vec![None; d.contracts.len()];
    for (at, (params, buffers)) in runs {
        let contract = d.contracts.get(at).ok_or("a unit without a contract")?;
        let launches = || contract.events.iter().flat_map(|e| &e.launches);
        let Some(on) = launches().find_map(|l| target_of(d, l)) else {
            continue;
        };
        let one = BACKEND.get_or_init(|| on.to_string());
        if one != on {
            return Err(format!(
                "contract {at}: a kernel of {on}, and this process has made-up kernels of {one}"
            ));
        }
        let ranks = launches()
            .map(|l| l.rank + 1)
            .max()
            .unwrap_or(0)
            .max(d.devices.len() as u64);
        let own = |b: BufferIx| BufferIx(buffers.iter().take_while(|x| x.0 < b.0).count() as u64);
        let place = |b| {
            let at = LinearWire {
                constant: 0,
                terms: vec![],
                stride_terms: vec![],
            };
            OriginPlaceWire {
                buffer: BufferIxWire(b),
                offset: at,
            }
        };
        let row = {
            let mut made = MADE.lock().unwrap_or_else(PoisonError::into_inner);
            let (ops, codecs) = (d.policy.ops.clone(), d.policy.codecs.clone());
            made.push(Made {
                contract: renamed(contract, &own),
                ops,
                codecs,
                params: params.clone(),
                buffers: buffers.iter().map(|b| b.1).collect(),
            });
            made.len() as u64 - 1
        };
        all[at] = Some(DeclarationOriginWire {
            name: NAME.to_string(),
            variant: row,
            sizes: vec![],
            places: buffers.iter().map(|b| place(b.0)).collect(),
            params: (0..params.len() as u64).map(ParamIxWire).collect(),
            ops: (0..d.policy.ops.len() as u64).collect(),
            codecs: (0..d.policy.codecs.len() as u64).map(|n| (n, n)).collect(),
            rank_devices: (0..ranks).map(|n| (n, n)).collect(),
            states_values: !states_no_value(contract),
            for_value: vec![],
        });
    }
    Ok(all)
}

/// `verify_deployment` with the contracts of `d` among the made-up kernels ([`origins`]).
///
/// # Errors
/// As [`origins`], or the refusal in words.
pub fn verified<'a, L: ServedLibrary>(
    model: &'a ModelData,
    d: &'a DeploymentData,
) -> Result<VerifiedDeployment<'a, L>, String> {
    verify_deployment::<L>(model, d, &origins_of(origins(d)?))
        .map_err(|e| format!("the plan verifier: {e:?}"))
}

/// What `verify_deployment` refuses of `d` once its contracts are among the made-up kernels.
///
/// # Errors
/// As [`origins`].
pub fn refusal<L: ServedLibrary>(
    model: &ModelData,
    d: &DeploymentData,
) -> Result<Option<Refusal>, String> {
    Ok(verify_deployment::<L>(model, d, &origins_of(origins(d)?)).err())
}

/// What `verify_deployment` refuses of `d` where no contract has an origin: right plans, for want
/// of one.
#[must_use]
pub fn refusal_without_origins<L: ServedLibrary>(
    model: &ModelData,
    d: &DeploymentData,
) -> Option<Refusal> {
    verify_deployment::<L>(model, d, &origins_of(vec![None; d.contracts.len()])).err()
}

/// Why the check of the declarations alone refuses `d` with these origins, by its cause. `None`:
/// every contract is declared.
#[must_use]
pub fn undeclared<L: NamesKernels + Send + Sync + 'static>(
    d: &DeploymentData,
    origins: Vec<Option<DeclarationOriginWire>>,
) -> Option<&'static str> {
    match DeclarationCheck::<L>::of(d, &origins_of(origins))
        .deployment_verdict(&Sequential, &mut 0)
        .err()?
    {
        Refusal::Failed {
            rule: Rule::KernelDeclared,
            cause,
            ..
        } => Some(cause),
        _ => Some("another rule"),
    }
}

/// What the check of a whole deployment answers: of its plans as they are, and with each contract
/// declared.
pub struct DeploymentAnswers {
    /// What `verify_plan` refuses.
    pub plans: Option<Refusal>,
    /// What `verify_deployment` refuses once each contract is among the made-up kernels
    /// ([`origins`]), or why it cannot be.
    pub declared: Result<Option<Refusal>, String>,
}

/// **The two [`DeploymentAnswers`] on `d`.** If neither refuses, `verify_plan` takes the plans and
/// the deployment lacks nothing but the declarations of its kernels.
///
/// The first is taken from `verify_deployment` without an origin, which asks `verify_plan` and then
/// for the declarations: refused as a contract has no origin, the plans passed. So `verify_plan` is
/// not asked a third time by itself. The two checks run side by side, and what stops the second
/// does not hide the first.
///
/// # Errors
/// A deployment that is accepted without an origin, or a check that panics.
pub fn lacks_only_declarations<L: ServedLibrary>(
    model: &ModelData,
    d: &DeploymentData,
) -> Result<DeploymentAnswers, String> {
    let bare = || -> Result<Option<Refusal>, String> {
        match refusal_without_origins::<L>(model, d).ok_or("accepted without an origin")? {
            Refusal::Failed {
                rule: Rule::KernelDeclared,
                cause,
                ..
            } if cause == no_origin() => Ok(None),
            other => Ok(Some(other)),
        }
    };
    std::thread::scope(|s| {
        let second = s.spawn(|| refusal::<L>(model, d));
        let plans = bare()?;
        Ok(DeploymentAnswers {
            plans,
            declared: second
                .join()
                .map_err(|_| "the check on made-up kernels panicked")?,
        })
    })
}
