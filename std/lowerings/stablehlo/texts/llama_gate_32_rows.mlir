// coral program 1
// mesh 8
// takes slot 0 ui16 [32, 1792] on 0
// takes slot 1 ui16 [32, 1792] on 1
// takes slot 2 ui16 [32, 1792] on 2
// takes slot 3 ui16 [32, 1792] on 3
// takes slot 4 ui16 [32, 1792] on 4
// takes slot 5 ui16 [32, 1792] on 5
// takes slot 6 ui16 [32, 1792] on 6
// takes slot 7 ui16 [32, 1792] on 7
// takes slot 8 ui16 [32, 1792] on 0
// takes slot 9 ui16 [32, 1792] on 1
// takes slot 10 ui16 [32, 1792] on 2
// takes slot 11 ui16 [32, 1792] on 3
// takes slot 12 ui16 [32, 1792] on 4
// takes slot 13 ui16 [32, 1792] on 5
// takes slot 14 ui16 [32, 1792] on 6
// takes slot 15 ui16 [32, 1792] on 7
// gives slot 16 ui16 [32, 1792] on 0
// gives slot 17 ui16 [32, 1792] on 1
// gives slot 18 ui16 [32, 1792] on 2
// gives slot 19 ui16 [32, 1792] on 3
// gives slot 20 ui16 [32, 1792] on 4
// gives slot 21 ui16 [32, 1792] on 5
// gives slot 22 ui16 [32, 1792] on 6
// gives slot 23 ui16 [32, 1792] on 7
// end of head
module @step attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 8 : i32} {
func.func public @main(%arg0: tensor<32x1792xui16>, %arg1: tensor<32x1792xui16>) -> (tensor<32x1792xui16>) {
  %v0 = "stablehlo.bitcast_convert"(%arg0) : (tensor<32x1792xui16>) -> tensor<32x1792xbf16>
  %v1 = "stablehlo.bitcast_convert"(%arg1) : (tensor<32x1792xui16>) -> tensor<32x1792xbf16>
  %v2 = "stablehlo.convert"(%v0) : (tensor<32x1792xbf16>) -> tensor<32x1792xf32>
  %v3 = "stablehlo.convert"(%v1) : (tensor<32x1792xbf16>) -> tensor<32x1792xf32>
  %v4 = "stablehlo.constant"() <{value = dense<1.0e0> : tensor<32x1792xf32>}> : () -> tensor<32x1792xf32>
  %v5 = "stablehlo.negate"(%v2) : (tensor<32x1792xf32>) -> tensor<32x1792xf32>
  %v6 = "stablehlo.exponential"(%v5) : (tensor<32x1792xf32>) -> tensor<32x1792xf32>
  %v7 = "stablehlo.add"(%v4, %v6) : (tensor<32x1792xf32>, tensor<32x1792xf32>) -> tensor<32x1792xf32>
  %v8 = "stablehlo.divide"(%v4, %v7) : (tensor<32x1792xf32>, tensor<32x1792xf32>) -> tensor<32x1792xf32>
  %v9 = "stablehlo.multiply"(%v2, %v8) : (tensor<32x1792xf32>, tensor<32x1792xf32>) -> tensor<32x1792xf32>
  %v10 = "stablehlo.multiply"(%v9, %v3) : (tensor<32x1792xf32>, tensor<32x1792xf32>) -> tensor<32x1792xf32>
  %v11 = "stablehlo.convert"(%v10) : (tensor<32x1792xf32>) -> tensor<32x1792xbf16>
  %v12 = "stablehlo.bitcast_convert"(%v11) : (tensor<32x1792xbf16>) -> tensor<32x1792xui16>
  "func.return"(%v12) : (tensor<32x1792xui16>) -> ()
}
}
