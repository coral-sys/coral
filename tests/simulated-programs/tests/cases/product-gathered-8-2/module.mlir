module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32} {
func.func public @main(%arg0: tensor<8x16xf32>, %arg1: tensor<2x16xui32> {tf.aliasing_output = 0 : i32}) -> (tensor<2x16xui32>) {
  %v0 = "stablehlo.bitcast_convert"(%arg1) : (tensor<2x16xui32>) -> tensor<2x16xf32>
  %v1 = "stablehlo.dot_general"(%v0, %arg0) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [1]>}> : (tensor<2x16xf32>, tensor<8x16xf32>) -> tensor<2x8xf32>
  %v2 = "stablehlo.all_gather"(%v1) <{all_gather_dim = 1 : i64, replica_groups = dense<[[0, 4], [1, 5], [2, 6], [3, 7]]> : tensor<4x2xi64>}> : (tensor<2x8xf32>) -> tensor<2x16xf32>
  %v3 = "stablehlo.bitcast_convert"(%v2) : (tensor<2x16xf32>) -> tensor<2x16xui32>
  "func.return"(%v3) : (tensor<2x16xui32>) -> ()
}
}
