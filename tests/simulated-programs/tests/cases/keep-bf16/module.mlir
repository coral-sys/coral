module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
func.func public @main(%arg0: tensor<5x4x2x2x3xui16> {tf.aliasing_output = 0 : i32}, %arg1: tensor<6xi64>, %arg2: tensor<6x6xbf16>, %arg3: tensor<6x6xbf16>) -> (tensor<5x4x2x2x3xui16>) {
  %v0 = "stablehlo.bitcast_convert"(%arg2) : (tensor<6x6xbf16>) -> tensor<6x6xui16>
  %v1 = "stablehlo.reshape"(%v0) : (tensor<6x6xui16>) -> tensor<6x2x1x3xui16>
  %v2 = "stablehlo.bitcast_convert"(%arg3) : (tensor<6x6xbf16>) -> tensor<6x6xui16>
  %v3 = "stablehlo.reshape"(%v2) : (tensor<6x6xui16>) -> tensor<6x2x1x3xui16>
  %v4 = "stablehlo.concatenate"(%v1, %v3) <{dimension = 2 : i64}> : (tensor<6x2x1x3xui16>, tensor<6x2x1x3xui16>) -> tensor<6x2x2x3xui16>
  %v5 = "stablehlo.constant"() <{value = dense<-1> : tensor<6xi64>}> : () -> tensor<6xi64>
  %v6 = "stablehlo.maximum"(%arg1, %v5) : (tensor<6xi64>, tensor<6xi64>) -> tensor<6xi64>
  %v7 = "stablehlo.convert"(%v6) : (tensor<6xi64>) -> tensor<6xi32>
  %v8 = "stablehlo.reshape"(%arg0) : (tensor<5x4x2x2x3xui16>) -> tensor<20x2x2x3xui16>
  %v9 = "stablehlo.scatter"(%v8, %v7, %v4) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2, 3], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<ui16>, %b: tensor<ui16>):
    "stablehlo.return"(%b) : (tensor<ui16>) -> ()
  }) : (tensor<20x2x2x3xui16>, tensor<6xi32>, tensor<6x2x2x3xui16>) -> tensor<20x2x2x3xui16>
  %v10 = "stablehlo.reshape"(%v9) : (tensor<20x2x2x3xui16>) -> tensor<5x4x2x2x3xui16>
  "func.return"(%v10) : (tensor<5x4x2x2x3xui16>) -> ()
}
}
