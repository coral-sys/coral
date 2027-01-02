//! **The printer over two lists that have every kind of line between them.** The bytes that it has
//! to give stand here in full, and were not made with it. And the lists that it has to refuse.
use coral_tpu_program::lines::{
    BinaryOp, Comparison, ExternalKernel, Line, Number, ProgramText, ProgramValue, Reduction,
    UnaryOp,
};
use coral_tpu_program::text::print::{are_known, print};
use coral_tpu_words::shapes::Element;

fn value(element: Element, shape: &[u64], line: Line) -> ProgramValue {
    ProgramValue {
        element,
        shape: shape.to_vec(),
        line,
    }
}

/// A list with a line of each form that is not plain.
fn right() -> ProgramText {
    use Element::{Bf16, Bool, F32, I32};
    let decimal = |minus, whole, part, places, low, power| {
        Line::Constant(Number::Decimal {
            minus,
            whole,
            part,
            places,
            low,
            power,
        })
    };
    ProgramText {
        chips: 2,
        into: vec![Some(0), None, None],
        values: vec![
            value(Bf16, &[4, 5, 3], Line::Argument(0)),
            value(I32, &[2, 2], Line::Argument(1)),
            value(Bf16, &[2, 3], Line::Argument(2)),
            value(Bf16, &[2, 3], Line::TakeRows { x: 0, at: 1 }),
            value(
                Bf16,
                &[4, 5, 3],
                Line::PutRows {
                    x: 0,
                    at: 1,
                    new: 2,
                    differ: true,
                },
            ),
            value(F32, &[2, 3], Line::Convert(3)),
            value(F32, &[2, 3], Line::Unary(UnaryOp::Cosine, 5)),
            value(Bool, &[2, 3], Line::IsFinite(6)),
            value(
                Bool,
                &[2],
                Line::Reduce {
                    x: 7,
                    by: Reduction::Minimum,
                    dims: vec![1],
                },
            ),
            value(F32, &[2, 3], decimal(true, 1, 625, 4, true, 3)),
            value(F32, &[2, 3], Line::Sort { xs: vec![6, 9] }),
            value(F32, &[2, 3], Line::Part { of: 10, which: 1 }),
            value(F32, &[2, 3], Line::Binary(BinaryOp::Add, 10, 11)),
            value(
                F32,
                &[2, 2],
                Line::Slice {
                    x: 12,
                    starts: vec![0, 1],
                },
            ),
            value(F32, &[2, 2], Line::AllReduce(13)),
            value(
                F32,
                &[2, 2],
                Line::Call {
                    kernel: 0,
                    xs: vec![14],
                    results: 1,
                },
            ),
        ],
        results: vec![4, 8, 15],
        kernels: vec![ExternalKernel {
            name: b"own".to_vec(),
            text: b"func.func private @own(tensor<2x2xf32>) -> tensor<2x2xf32>".to_vec(),
        }],
    }
}

const BYTES: &str = r#"module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
func.func public @main(%arg0: tensor<4x5x3xbf16> {tf.aliasing_output = 0 : i32}, %arg1: tensor<2x2xi32>, %arg2: tensor<2x3xbf16>) -> (tensor<4x5x3xbf16>, tensor<2xi1>, tensor<2x2xf32>) {
  %v0 = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, slice_sizes = array<i64: 1, 1, 3>, indices_are_sorted = false}> : (tensor<4x5x3xbf16>, tensor<2x2xi32>) -> tensor<2x3xbf16>
  %v1 = "stablehlo.scatter"(%arg0, %arg1, %arg2) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1], inserted_window_dims = [0, 1], scatter_dims_to_operand_dims = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = true}> ({
  ^bb0(%a: tensor<bf16>, %b: tensor<bf16>):
    "stablehlo.return"(%b) : (tensor<bf16>) -> ()
  }) : (tensor<4x5x3xbf16>, tensor<2x2xi32>, tensor<2x3xbf16>) -> tensor<4x5x3xbf16>
  %v2 = "stablehlo.convert"(%v0) : (tensor<2x3xbf16>) -> tensor<2x3xf32>
  %v3 = "stablehlo.cosine"(%v2) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %v4 = "stablehlo.is_finite"(%v3) : (tensor<2x3xf32>) -> tensor<2x3xi1>
  %i5 = "stablehlo.constant"() <{value = dense<true> : tensor<i1>}> : () -> tensor<i1>
  %v5 = "stablehlo.reduce"(%v4, %i5) <{dimensions = array<i64: 1>}> ({
  ^bb0(%a: tensor<i1>, %b: tensor<i1>):
    %c = "stablehlo.minimum"(%a, %b) : (tensor<i1>, tensor<i1>) -> tensor<i1>
    "stablehlo.return"(%c) : (tensor<i1>) -> ()
  }) : (tensor<2x3xi1>, tensor<i1>) -> tensor<2xi1>
  %v6 = "stablehlo.constant"() <{value = dense<-1.0625e-3> : tensor<2x3xf32>}> : () -> tensor<2x3xf32>
  %v7:2 = "stablehlo.sort"(%v3, %v6) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%a0: tensor<f32>, %b0: tensor<f32>, %a1: tensor<f32>, %b1: tensor<f32>):
    %c = "stablehlo.compare"(%a0, %b0) <{compare_type = #stablehlo<comparison_type TOTALORDER>, comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<f32>, tensor<f32>) -> tensor<i1>
    "stablehlo.return"(%c) : (tensor<i1>) -> ()
  }) : (tensor<2x3xf32>, tensor<2x3xf32>) -> (tensor<2x3xf32>, tensor<2x3xf32>)
  %v8 = "stablehlo.add"(%v7#0, %v7#1) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %v9 = "stablehlo.slice"(%v8) <{start_indices = array<i64: 0, 1>, limit_indices = array<i64: 2, 3>, strides = array<i64: 1, 1>}> : (tensor<2x3xf32>) -> tensor<2x2xf32>
  %v10 = "stablehlo.all_reduce"(%v9) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v11 = "func.call"(%v10) <{callee = @own}> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  "func.return"(%v1, %v5, %v11) : (tensor<4x5x3xbf16>, tensor<2xi1>, tensor<2x2xf32>) -> ()
}
func.func private @own(tensor<2x2xf32>) -> tensor<2x2xf32>
}
"#;

/// A list with every other kind of line, operation and comparison, and a constant of each form.
fn the_others() -> ProgramText {
    use Element::{Bf16, Bool, F32, I32, U32};
    ProgramText {
        chips: 2,
        into: vec![None, None, None],
        values: vec![
            value(F32, &[2, 2], Line::Argument(0)),
            value(I32, &[2, 2], Line::Argument(1)),
            value(Bool, &[2, 2], Line::Argument(2)),
            value(I32, &[2, 2], Line::Iota { dim: 1 }),
            value(U32, &[], Line::ChipIndex),
            value(U32, &[2, 2], Line::BitcastConvert(0)),
            value(F32, &[2, 2], Line::Unary(UnaryOp::Negate, 0)),
            value(F32, &[2, 2], Line::Unary(UnaryOp::Exponential, 0)),
            value(F32, &[2, 2], Line::Unary(UnaryOp::Log, 0)),
            value(F32, &[2, 2], Line::Unary(UnaryOp::LogPlusOne, 0)),
            value(F32, &[2, 2], Line::Unary(UnaryOp::Sqrt, 0)),
            value(F32, &[2, 2], Line::Unary(UnaryOp::Rsqrt, 0)),
            value(F32, &[2, 2], Line::Unary(UnaryOp::Sine, 0)),
            value(Bool, &[2, 2], Line::Unary(UnaryOp::Not, 2)),
            value(F32, &[2, 2], Line::Binary(BinaryOp::Subtract, 0, 6)),
            value(F32, &[2, 2], Line::Binary(BinaryOp::Multiply, 0, 6)),
            value(F32, &[2, 2], Line::Binary(BinaryOp::Divide, 0, 6)),
            value(F32, &[2, 2], Line::Binary(BinaryOp::Maximum, 0, 6)),
            value(F32, &[2, 2], Line::Binary(BinaryOp::Minimum, 0, 6)),
            value(I32, &[2, 2], Line::Binary(BinaryOp::And, 1, 3)),
            value(I32, &[2, 2], Line::Binary(BinaryOp::Or, 1, 3)),
            value(I32, &[2, 2], Line::Binary(BinaryOp::Xor, 1, 3)),
            value(
                I32,
                &[2, 2],
                Line::Binary(BinaryOp::ShiftRightLogical, 1, 3),
            ),
            value(Bool, &[2, 2], Line::Compare(Comparison::Eq, 1, 3)),
            value(Bool, &[2, 2], Line::Compare(Comparison::Ne, 1, 3)),
            value(Bool, &[2, 2], Line::Compare(Comparison::Lt, 1, 3)),
            value(Bool, &[2, 2], Line::Compare(Comparison::Le, 1, 3)),
            value(Bool, &[2, 2], Line::Compare(Comparison::Gt, 1, 3)),
            value(Bool, &[2, 2], Line::Compare(Comparison::Ge, 1, 3)),
            value(F32, &[2, 2], Line::Select(2, 0, 6)),
            value(F32, &[4], Line::Reshape(0)),
            value(F32, &[2, 2], Line::Barrier(0)),
            value(
                F32,
                &[2, 2],
                Line::Transpose {
                    x: 0,
                    from: vec![1, 0],
                },
            ),
            value(U32, &[2, 2], Line::Broadcast { x: 4, to: vec![] }),
            value(
                F32,
                &[4, 2],
                Line::Concatenate {
                    xs: vec![0, 6],
                    dim: 0,
                },
            ),
            value(
                F32,
                &[2, 2],
                Line::Dot {
                    x: 0,
                    y: 6,
                    batch_x: vec![],
                    batch_y: vec![],
                    sum_x: vec![1],
                    sum_y: vec![0],
                },
            ),
            value(Bf16, &[], Line::Constant(Number::Infinity { minus: true })),
            value(F32, &[2, 2], Line::Constant(Number::TwiceRootOfTwoOverPi)),
            value(Bool, &[], Line::Constant(Number::Truth(false))),
            value(
                I32,
                &[],
                Line::Constant(Number::Whole {
                    minus: true,
                    size: 5,
                }),
            ),
            value(F32, &[2, 2], Line::TakeAlong { x: 0, at: 1 }),
            value(
                F32,
                &[2],
                Line::Reduce {
                    x: 0,
                    by: Reduction::Add,
                    dims: vec![0],
                },
            ),
            value(
                I32,
                &[2],
                Line::Reduce {
                    x: 1,
                    by: Reduction::Maximum,
                    dims: vec![1],
                },
            ),
            value(F32, &[4, 2], Line::AllGather { x: 0, dim: 0 }),
            value(
                F32,
                &[4, 1],
                Line::AllToAll {
                    x: 0,
                    concat: 0,
                    split: 1,
                },
            ),
            value(Bf16, &[2, 2], Line::Convert(0)),
            value(
                Bf16,
                &[2],
                Line::Dot {
                    x: 45,
                    y: 45,
                    batch_x: vec![0],
                    batch_y: vec![0],
                    sum_x: vec![1],
                    sum_y: vec![1],
                },
            ),
        ],
        results: vec![46],
        kernels: vec![],
    }
}

const OTHERS: &str = r#"module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
func.func public @main(%arg0: tensor<2x2xf32>, %arg1: tensor<2x2xi32>, %arg2: tensor<2x2xi1>) -> (tensor<2xbf16>) {
  %v0 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<2x2xi32>
  %v1 = "stablehlo.replica_id"() : () -> tensor<ui32>
  %v2 = "stablehlo.bitcast_convert"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xui32>
  %v3 = "stablehlo.negate"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v4 = "stablehlo.exponential"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v5 = "stablehlo.log"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v6 = "stablehlo.log_plus_one"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v7 = "stablehlo.sqrt"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v8 = "stablehlo.rsqrt"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v9 = "stablehlo.sine"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v10 = "stablehlo.not"(%arg2) : (tensor<2x2xi1>) -> tensor<2x2xi1>
  %v11 = "stablehlo.subtract"(%arg0, %v3) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %v12 = "stablehlo.multiply"(%arg0, %v3) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %v13 = "stablehlo.divide"(%arg0, %v3) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %v14 = "stablehlo.maximum"(%arg0, %v3) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %v15 = "stablehlo.minimum"(%arg0, %v3) : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %v16 = "stablehlo.and"(%arg1, %v0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
  %v17 = "stablehlo.or"(%arg1, %v0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
  %v18 = "stablehlo.xor"(%arg1, %v0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
  %v19 = "stablehlo.shift_right_logical"(%arg1, %v0) : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi32>
  %v20 = "stablehlo.compare"(%arg1, %v0) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %v21 = "stablehlo.compare"(%arg1, %v0) <{comparison_direction = #stablehlo<comparison_direction NE>}> : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %v22 = "stablehlo.compare"(%arg1, %v0) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %v23 = "stablehlo.compare"(%arg1, %v0) <{comparison_direction = #stablehlo<comparison_direction LE>}> : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %v24 = "stablehlo.compare"(%arg1, %v0) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %v25 = "stablehlo.compare"(%arg1, %v0) <{comparison_direction = #stablehlo<comparison_direction GE>}> : (tensor<2x2xi32>, tensor<2x2xi32>) -> tensor<2x2xi1>
  %v26 = "stablehlo.select"(%arg2, %arg0, %v3) : (tensor<2x2xi1>, tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %v27 = "stablehlo.reshape"(%arg0) : (tensor<2x2xf32>) -> tensor<4xf32>
  %v28 = "stablehlo.optimization_barrier"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v29 = "stablehlo.transpose"(%arg0) <{permutation = array<i64: 1, 0>}> : (tensor<2x2xf32>) -> tensor<2x2xf32>
  %v30 = "stablehlo.broadcast_in_dim"(%v1) <{broadcast_dimensions = array<i64>}> : (tensor<ui32>) -> tensor<2x2xui32>
  %v31 = "stablehlo.concatenate"(%arg0, %v3) <{dimension = 0 : i64}> : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<4x2xf32>
  %v32 = "stablehlo.dot_general"(%arg0, %v3) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<2x2xf32>, tensor<2x2xf32>) -> tensor<2x2xf32>
  %v33 = "stablehlo.constant"() <{value = dense<0xFF80> : tensor<bf16>}> : () -> tensor<bf16>
  %v34 = "stablehlo.constant"() <{value = dense<1.595769121605731e0> : tensor<2x2xf32>}> : () -> tensor<2x2xf32>
  %v35 = "stablehlo.constant"() <{value = dense<false> : tensor<i1>}> : () -> tensor<i1>
  %v36 = "stablehlo.constant"() <{value = dense<-5> : tensor<i32>}> : () -> tensor<i32>
  %v37 = "stablehlo.gather"(%arg0, %arg1) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [1], operand_batching_dims = [0], start_indices_batching_dims = [0], start_index_map = [1], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1>, indices_are_sorted = false}> : (tensor<2x2xf32>, tensor<2x2xi32>) -> tensor<2x2xf32>
  %i38 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v38 = "stablehlo.reduce"(%arg0, %i38) <{dimensions = array<i64: 0>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<2x2xf32>, tensor<f32>) -> tensor<2xf32>
  %i39 = "stablehlo.constant"() <{value = dense<-2147483648> : tensor<i32>}> : () -> tensor<i32>
  %v39 = "stablehlo.reduce"(%arg1, %i39) <{dimensions = array<i64: 1>}> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %c = "stablehlo.maximum"(%a, %b) : (tensor<i32>, tensor<i32>) -> tensor<i32>
    "stablehlo.return"(%c) : (tensor<i32>) -> ()
  }) : (tensor<2x2xi32>, tensor<i32>) -> tensor<2xi32>
  %v40 = "stablehlo.all_gather"(%arg0) <{all_gather_dim = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> : (tensor<2x2xf32>) -> tensor<4x2xf32>
  %v41 = "stablehlo.all_to_all"(%arg0) <{concat_dimension = 0 : i64, replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>, split_count = 2 : i64, split_dimension = 1 : i64}> : (tensor<2x2xf32>) -> tensor<4x1xf32>
  %v42 = "stablehlo.convert"(%arg0) : (tensor<2x2xf32>) -> tensor<2x2xbf16>
  %v43 = "stablehlo.dot_general"(%v42, %v42) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>}> : (tensor<2x2xbf16>, tensor<2x2xbf16>) -> tensor<2xbf16>
  "func.return"(%v43) : (tensor<2xbf16>) -> ()
}
}
"#;

/// The kind of a line. A new one does not compile here until it has a name.
fn kind(line: &Line) -> &'static str {
    match line {
        Line::Argument(_) => "Argument",
        Line::Part { .. } => "Part",
        Line::Constant(_) => "Constant",
        Line::Iota { .. } => "Iota",
        Line::ChipIndex => "ChipIndex",
        Line::Convert(_) => "Convert",
        Line::BitcastConvert(_) => "BitcastConvert",
        Line::IsFinite(_) => "IsFinite",
        Line::Unary(..) => "Unary",
        Line::Binary(..) => "Binary",
        Line::Compare(..) => "Compare",
        Line::Select(..) => "Select",
        Line::Reshape(_) => "Reshape",
        Line::Barrier(_) => "Barrier",
        Line::Transpose { .. } => "Transpose",
        Line::Broadcast { .. } => "Broadcast",
        Line::Slice { .. } => "Slice",
        Line::Concatenate { .. } => "Concatenate",
        Line::Dot { .. } => "Dot",
        Line::TakeRows { .. } => "TakeRows",
        Line::TakeAlong { .. } => "TakeAlong",
        Line::PutRows { .. } => "PutRows",
        Line::Reduce { .. } => "Reduce",
        Line::Sort { .. } => "Sort",
        Line::AllReduce(_) => "AllReduce",
        Line::AllGather { .. } => "AllGather",
        Line::AllToAll { .. } => "AllToAll",
        Line::Call { .. } => "Call",
    }
}

#[test]
fn the_bytes_of_every_kind_of_line() {
    let (one, two) = (right(), the_others());
    for (list, want) in [(&one, BYTES), (&two, OTHERS)] {
        let bytes = print(list).expect("a right list");
        let bytes = String::from_utf8(bytes).expect("a text");
        for (own, want) in bytes.lines().zip(want.lines()) {
            assert_eq!(own, want);
        }
        assert_eq!(bytes, want);
    }
    let lines = || one.values.iter().chain(&two.values).map(|v| &v.line);
    let kinds: std::collections::BTreeSet<_> = lines().map(kind).collect();
    assert_eq!(kinds.len(), 28, "{kinds:?}");
    let mut names: Vec<&str> = BYTES
        .lines()
        .chain(OTHERS.lines())
        .filter_map(operation)
        .collect();
    names.sort_unstable();
    names.dedup();
    assert_eq!(names.len(), 42, "{names:?}");
}

/// The operation that a line of text names.
fn operation(line: &str) -> Option<&str> {
    let name = line.strip_prefix("  %v")?.split('"').nth(1)?;
    Some(name)
}

#[test]
fn a_wrong_list_is_refused() {
    type Wrong = (&'static str, fn(&mut ProgramText));
    let faults: [Wrong; 24] = [
        ("a value read before it is made", |t| {
            t.values[5].line = Line::Convert(5)
        }),
        ("a result of a line that has one", |t| {
            t.values[12].line = Line::Part { of: 11, which: 1 }
        }),
        ("the second result named as the third", |t| {
            t.values[11].line = Line::Part { of: 10, which: 2 }
        }),
        ("a sort whose second result is another line", |t| {
            t.values[11].line = Line::Convert(6)
        }),
        ("an argument behind the lines", |t| {
            t.values[12].line = Line::Argument(12)
        }),
        ("two arguments exchanged", |t| {
            t.values[0].line = Line::Argument(1)
        }),
        ("a place of four numbers in three dimensions", |t| {
            t.values[1].shape = vec![2, 4]
        }),
        ("places put by a list of one dimension", |t| {
            t.values[1].shape = vec![2]
        }),
        ("new rows of another length", |t| {
            t.values[2].shape = vec![2, 4]
        }),
        ("more digits behind the point than are said", |t| {
            t.values[9].line = Line::Constant(Number::Decimal {
                minus: true,
                whole: 1,
                part: 62_500,
                places: 4,
                low: true,
                power: 3,
            })
        }),
        ("a whole number of a float type", |t| {
            t.values[9].line = Line::Constant(Number::Whole {
                minus: false,
                size: 1,
            })
        }),
        ("an infinity in f8E4M3FN", |t| {
            t.values[9].element = Element::F8E4M3Fn;
            t.values[9].line = Line::Constant(Number::Infinity { minus: true })
        }),
        ("a kernel that is not there", |t| {
            t.values[15].line = Line::Call {
                kernel: 1,
                xs: vec![14],
                results: 1,
            }
        }),
        ("a take along by a list of other dimensions", |t| {
            t.values[3].line = Line::TakeAlong { x: 0, at: 1 }
        }),
        ("a choice by truth values of another shape", |t| {
            t.values[6].line = Line::Select(1, 5, 5)
        }),
        ("bits read again in another width", |t| {
            t.values[13] = value(Element::U16, &[2, 3, 2], Line::BitcastConvert(12))
        }),
        ("a product of two types", |t| {
            t.values[12].line = Line::Dot {
                x: 10,
                y: 3,
                batch_x: vec![],
                batch_y: vec![],
                sum_x: vec![1],
                sum_y: vec![1],
            }
        }),
        ("rows of another type put into an array", |t| {
            t.values[2].element = Element::F32
        }),
        ("what two chips have, as long as one chip's part", |t| {
            t.values[14].line = Line::AllGather { x: 13, dim: 0 }
        }),
        ("no chip", |t| t.chips = 0),
        ("an argument's memory for a result that is not there", |t| {
            t.into[0] = Some(3)
        }),
        ("one result for two arguments' memory", |t| {
            t.values[2] = value(Element::Bf16, &[4, 5, 3], Line::Argument(2));
            t.into[2] = Some(0)
        }),
        ("an argument's memory for another array", |t| {
            t.into[1] = Some(0)
        }),
        ("a result that is no value", |t| t.results[0] = 16),
    ];
    for (what, plant) in &faults {
        let mut list = right();
        plant(&mut list);
        let said = print(&list).map(|b| b.len());
        assert!(said.is_err(), "{what}: {said:?}");
        println!("REFUSED {what}: at value {said:?}");
    }
    println!("REFUSED {} of {} wrong lists", faults.len(), faults.len());
}

#[test]
fn a_kernel_goes_by_its_name_and_its_bytes() {
    // The kernels: each goes by its name and its own bytes together.
    let kernel = |name: &str, text: &str| ExternalKernel {
        name: name.into(),
        text: text.into(),
    };
    let known = || {
        vec![
            kernel("other", "its text"),
            kernel(
                "own",
                "func.func private @own(tensor<2x2xf32>) -> tensor<2x2xf32>",
            ),
        ]
    };
    let ask = |own: ExternalKernel| {
        let mut list = right();
        list.kernels = vec![own];
        are_known(&list, &known())
    };
    assert_eq!(
        ask(kernel(
            "own",
            "func.func private @own(tensor<2x2xf32>) -> tensor<2x2xf32>"
        )),
        Ok(())
    );
    for (what, own) in [
        (
            "one byte of its text",
            kernel(
                "own",
                "func.func private @owm(tensor<2x2xf32>) -> tensor<2x2xf32>",
            ),
        ),
        (
            "another name",
            kernel(
                "new",
                "func.func private @own(tensor<2x2xf32>) -> tensor<2x2xf32>",
            ),
        ),
        (
            "the name of one and the text of another, both known",
            kernel("own", "its text"),
        ),
    ] {
        assert_eq!(ask(own), Err(0), "{what}");
        println!("REFUSED a kernel, {what}");
    }
}
