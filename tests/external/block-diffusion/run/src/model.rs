//! The model, its plans and its kernels, with prompts of either width ([`Words`]). The graph is
//! that of Coral's public model crate `coral-model-diffusion`, and the plan builder is
//! `coral-planner-block-diffusion`.
//!
//! For prompts of 32 bits this crate brings one kernel of its own, the one that reads the prompt,
//! and its contract: Coral's for the same operator, with the prompt's numbers half as wide.
use coral_simulated_driver::device::{CpuKernel, DeviceMem, KernelArg, KernelTable, OutOfRange};
use coral_model_diffusion::graph::{nodes, BlockDiffusion};
use coral_planner_block_diffusion::plan::{build, BlockPlan};
use coral_plan_schema::config::reference_of;
use coral_plan_schema::data::{RegisteredSpecWire, ViewWire};
use coral_plan_schema::ids::NodeIxWire;
use coral_plan_schema::kernel::{KernelBuild, BuiltWire, CodeImageWire, KernelCatalogWire, NeedWire};
use coral_plan_schema::model::ReferenceModelWire;
use coral_runtime_serving::sha256;
use coral_test_plans::block::{config, target, weights};

/// The most words of a prompt.
pub const CONTEXT: i64 = 6;

/// How wide the words of a prompt are. The words of a block have 64 bits in either case.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Words {
    /// 32 bits.
    Narrow,
    /// 64 bits, as Coral's own model has them.
    Wide,
}

const NARROW: &str = "coral/u32";
/// Coral's entry for the operator that reads the prompt.
const IDS: &str = "coral.cpu/block-ids";

/// The reference model.
pub fn reference(words: Words) -> ReferenceModelWire {
    let mut m = reference_of(&BlockDiffusion, &mut config(CONTEXT))
        .unwrap_or_else(|e| panic!("the model: {e:?}"));
    if words == Words::Narrow {
        let at = nodes(&mut config(CONTEXT)).unwrap_or_else(|e| panic!("the nodes: {e:?}"));
        narrowed(&mut m, at.prompt);
    }
    m
}

/// The words of the prompt, which the node `prompt` holds, have 32 bits.
pub(crate) fn narrowed(m: &mut ReferenceModelWire, prompt: NodeIxWire) {
    let row = || RegisteredSpecWire {
        id: NARROW.into(),
        attributes: vec![],
    };
    m.data
        .leaves
        .iter_mut()
        .find(|l| l.node == prompt)
        .expect("the prompt's leaf")
        .codec = row();
    m.codecs.push(row());
}

/// Its plans, on the simulated CPU.
pub fn planned(words: Words) -> BlockPlan {
    let plan = build(reference(words), &catalog(words), &target(), CONTEXT as u64);
    plan.unwrap_or_else(|e| panic!("the plans: {e:?}"))
}

/// The numbers of the checkpoint's tensor `name`.
pub fn numbers(name: &str) -> Vec<f32> {
    let all = weights(CONTEXT).unwrap_or_else(|e| panic!("the weights: {e:?}"));
    all.into_iter()
        .find(|w| w.name == name)
        .expect("a weight")
        .values
}

/// The code of this crate's kernel: this file.
fn image() -> Vec<u8> {
    include_bytes!("model.rs").to_vec()
}

/// The kernels for one block and prompts of `words`.
pub(crate) fn catalog(words: Words) -> KernelCatalogWire {
    let mut all = coral_cpu_kernels::catalog();
    if words == Words::Narrow {
        let own = all
            .entries
            .iter_mut()
            .find(|e| e.id == IDS)
            .expect("Coral's entry");
        (own.id, own.build) = (
            "external.block/ids-of-32-bits".into(),
            KernelBuild::Whole(narrow_ids),
        );
        all.images.push(CodeImageWire {
            digest: sha256(&image()),
            bytes: image(),
        });
    }
    all
}

/// The contract of [`ids_of_32_bits`]: Coral's own for the operator, whose prompt has numbers of 4
/// bytes.
fn narrow_ids(need: &NeedWire<'_>) -> Result<BuiltWire, &'static str> {
    let all = coral_cpu_kernels::catalog();
    let corals = all
        .entries
        .iter()
        .find(|e| e.id == IDS)
        .ok_or("Coral has no such kernel")?;
    let mut built = corals.build.of(need)?;
    let codec = need
        .policy
        .codecs
        .iter()
        .position(|c| c.id == NARROW)
        .ok_or("the plan lists no 32-bit words")? as u64;
    let halved = |view: &mut ViewWire| {
        view.codec = codec;
        for c in view.cells.iter_mut().chain(&mut view.write_units) {
            c.width /= 2;
            c.offset
                .linear
                .terms
                .iter_mut()
                .for_each(|(stride, _)| *stride /= 2);
        }
    };
    halved(
        &mut built
            .contract
            .inputs
            .first_mut()
            .ok_or("the contract has no prompt")?
            .view,
    );
    let event = built
        .contract
        .events
        .first_mut()
        .ok_or("the contract has no event")?;
    halved(event.reads.first_mut().ok_or("the event reads no prompt")?);
    event
        .launches
        .iter_mut()
        .for_each(|l| l.digest = sha256(&image()).to_vec());
    let prompt = built
        .buffers
        .first_mut()
        .ok_or("the contract has no buffer")?;
    prompt.bytes = prompt.bytes.map(|n| n / 2);
    Ok(built)
}

/// The ids of a round's places: the prompt's, padded on the left, then the block that the round
/// before left, or a block of masks. Its arguments are those of Coral's kernel: the prompt, the
/// block before and the result; the words of the prompt, the rounds before (0 or 1), the most
/// words, the places of the block, the mask's id and the padding's.
fn ids_of_32_bits(
    _: [u32; 3],
    _: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let at = |i: usize| args.get(i).map(|a| a.word).ok_or(OutOfRange);
    let count = |i: usize| usize::try_from(at(i)?).map_err(|_| OutOfRange);
    let (words, context, block) = (count(3)?, count(5)?, count(6)?);
    let unused = context.checked_sub(words).ok_or(OutOfRange)?;
    let mut ids = vec![at(8)? as i64; unused];
    let prompt = mem.read(at(0)?, 4 * words)?;
    ids.extend(
        prompt
            .as_chunks::<4>()
            .0
            .iter()
            .map(|w| i64::from(u32::from_le_bytes(*w))),
    );
    if at(4)? == 0 {
        ids.extend(vec![at(7)? as i64; block]);
    } else {
        ids.extend(crate::words(&mem.read(at(1)?, 8 * block)?));
    }
    mem.write(
        at(2)?,
        &ids.iter()
            .flat_map(|x| x.to_le_bytes())
            .collect::<Vec<u8>>(),
    )
}

/// The token whose numbers `lookup_that_spoils` loses.
pub const SPOILED: i64 = 8;

/// The digest of Coral's kernel that looks rows of a table up.
fn lookup() -> [u8; 32] {
    coral_cpu_kernels::codes()
        .find(|c| c.name == "lookup")
        .expect("Coral's lookup")
        .digest()
}

/// **A kernel that goes wrong on one token**: Coral's lookup, but the row of token [`SPOILED`]
/// comes out as "not a number". The model looks its places up by the same kernel in another table,
/// and those rows stay.
fn lookup_that_spoils(
    grid: [u32; 3],
    block: [u32; 3],
    args: &[KernelArg],
    mem: &mut DeviceMem,
) -> Result<(), OutOfRange> {
    let known = coral_cpu_kernels::table().unwrap_or_else(|_| panic!("Coral's kernels"));
    known.get(&lookup()).expect("Coral's lookup")(grid, block, args, mem)?;
    let at = |i: usize| args.get(i).map(|a| a.word).ok_or(OutOfRange);
    let count = |i: usize| usize::try_from(at(i)?).map_err(|_| OutOfRange);
    let (width, size) = (count(4)?, count(5)?);
    let tokens: Vec<u8> = numbers("embed_tokens.weight")
        .iter()
        .take(width)
        .flat_map(|x| x.to_le_bytes())
        .collect();
    if mem.read(at(1)?, 4 * width)? != tokens {
        return Ok(());
    }
    for t in 0..grid[0] as usize {
        let id = mem.read(at(0)? + (t * size) as u64, size)?;
        if id.iter().eq(SPOILED.to_le_bytes().iter().take(size)) {
            mem.write(
                at(2)? + (4 * t * width) as u64,
                &f32::NAN.to_le_bytes().repeat(width),
            )?;
        }
    }
    Ok(())
}

/// Coral's kernels and this crate's, by the digests of their code.
pub fn table() -> KernelTable {
    table_with(vec![])
}

/// The same with `lookup_that_spoils` in the place of Coral's lookup.
pub fn table_that_spoils() -> KernelTable {
    let spoils: CpuKernel = lookup_that_spoils;
    table_with(vec![(lookup(), spoils)])
}

/// The kernels `others`, this crate's own, and Coral's for every other code.
pub(crate) fn table_with(others: Vec<([u8; 32], CpuKernel)>) -> KernelTable {
    let known = coral_cpu_kernels::table().unwrap_or_else(|_| panic!("Coral's kernels"));
    let own: CpuKernel = ids_of_32_bits;
    let mut all = others;
    all.push((sha256(&image()), own));
    for (image, run) in crate::answers::kernels() {
        let digest = sha256(&image);
        if !all.iter().any(|(d, _)| *d == digest) {
            all.push((digest, run));
        }
    }
    for digest in coral_cpu_kernels::codes().map(|c| c.digest()) {
        if !all.iter().any(|(d, _)| *d == digest) {
            all.push((digest, known.get(&digest).expect("a kernel of the table")));
        }
    }
    KernelTable::new(all).unwrap_or_else(|_| panic!("two kernels with one digest"))
}
