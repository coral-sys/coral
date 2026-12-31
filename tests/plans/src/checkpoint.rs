//! A test model's weights as a safetensors file, in memory, and the names of its rows.
use coral_plan_ir::model::{CheckpointTensorData, WeightSourceData};
use coral_plan_schema::model::CheckpointTensorWire;

/// The name of a row of one tensor, which every row of the models here is. Of a row of several it
/// is their names joined, which no tensor has.
pub fn one_name(tensors: &[CheckpointTensorWire]) -> String {
    tensors
        .iter()
        .map(|t| &t.name[..])
        .collect::<Vec<_>>()
        .join(" and ")
}

/// The file of 32-bit floats that holds `values(name)` for each tensor of each weight row, in
/// order: its header, the length word included, and its data.
pub fn file(sources: &[WeightSourceData], values: impl Fn(&str) -> Vec<f32>) -> (Vec<u8>, Vec<u8>) {
    file_with(sources, |_| true, values)
}

/// The file of those tensors that are `here`, by their names.
pub fn file_with(
    sources: &[WeightSourceData],
    here: impl Fn(&str) -> bool,
    values: impl Fn(&str) -> Vec<f32>,
) -> (Vec<u8>, Vec<u8>) {
    let (mut entries, mut data) = (vec![], vec![]);
    for source in sources {
        for CheckpointTensorData { name, shape } in source.tensors.iter().filter(|t| here(&t.name))
        {
            let shape: Vec<String> = shape.iter().map(u64::to_string).collect();
            let at = data.len();
            data.extend(values(name).iter().flat_map(|x| x.to_le_bytes()));
            let of = format!(
                r#"{{"dtype":"F32","shape":[{}],"data_offsets":[{at},{}]}}"#,
                shape.join(","),
                data.len()
            );
            entries.push(format!(r#""{name}":{of}"#));
        }
    }
    let json = format!("{{{}}}", entries.join(",")).into_bytes();
    let mut header = (json.len() as u64).to_le_bytes().to_vec();
    header.extend(json);
    (header, data)
}
