module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 2 : i32} {
func.func public @main(%arg0: tensor<2x3xui32> {tf.aliasing_output = 0 : i32}, %arg1: tensor<2x3xf32>) -> (tensor<2x3xui32>) {
  %v0 = "stablehlo.bitcast_convert"(%arg0) : (tensor<2x3xui32>) -> tensor<2x3xf32>
  %v1 = "stablehlo.add"(%v0, %arg1) : (tensor<2x3xf32>, tensor<2x3xf32>) -> tensor<2x3xf32>
  %v2 = "stablehlo.all_reduce"(%v1) <{replica_groups = dense<[[0, 1]]> : tensor<1x2xi64>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<2x3xf32>) -> tensor<2x3xf32>
  %v3 = "stablehlo.bitcast_convert"(%v2) : (tensor<2x3xf32>) -> tensor<2x3xui32>
  "func.return"(%v3) : (tensor<2x3xui32>) -> ()
}
}
