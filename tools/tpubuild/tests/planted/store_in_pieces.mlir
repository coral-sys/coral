module @m attributes {mhlo.num_partitions = 1 : i32, mhlo.num_replicas = 1 : i32} {
  func.func public @main(%a0: tensor<512x1024xbf16>, %a1: tensor<512x4xbf16>, %a2: tensor<512x4xbf16>, %a3: tensor<32x3x1024xui16>, %a4: tensor<113x4x128x128xui32> {tf.aliasing_output = 1 : i32}, %a5: tensor<1024x4xbf16>, %a6: tensor<4xbf16>, %a7: tensor<4xbf16>, %a8: tensor<32xi32>, %a9: tensor<32xi32>, %a10: tensor<32xi32>, %a11: tensor<33xi32>) -> (tensor<32x3x1024xui16>, tensor<113x4x128x128xui32>, tensor<512x512xbf16>) {
    %r:3 = func.call @plain_r512(%a0, %a1, %a2, %a3, %a4, %a5, %a6, %a7, %a8, %a9, %a10, %a11) : (tensor<512x1024xbf16>, tensor<512x4xbf16>, tensor<512x4xbf16>, tensor<32x3x1024xui16>, tensor<113x4x128x128xui32>, tensor<1024x4xbf16>, tensor<4xbf16>, tensor<4xbf16>, tensor<32xi32>, tensor<32xi32>, tensor<32xi32>, tensor<33xi32>) -> (tensor<32x3x1024xui16>, tensor<113x4x128x128xui32>, tensor<512x512xbf16>)
    return %r#0, %r#1, %r#2 : tensor<32x3x1024xui16>, tensor<113x4x128x128xui32>, tensor<512x512xbf16>
  }
func.func private @plain_r512(%arg0: tensor<512x1024xbf16>, %arg1: tensor<512x4xbf16>, %arg2: tensor<512x4xbf16>, %arg3: tensor<32x3x1024xui16>, %arg4: tensor<113x4x128x128xui32>, %arg5: tensor<1024x4xbf16>, %arg6: tensor<4xbf16>, %arg7: tensor<4xbf16>, %arg8: tensor<32xi32>, %arg9: tensor<32xi32>, %arg10: tensor<32xi32>, %arg11: tensor<33xi32>) -> (tensor<32x3x1024xui16>, tensor<113x4x128x128xui32>, tensor<512x512xbf16>) {
  %v0 = "stablehlo.bitcast_convert"(%arg0) : (tensor<512x1024xbf16>) -> tensor<512x1024xui16>
  %v1 = "stablehlo.constant"() <{value = dense<0> : tensor<32xi32>}> : () -> tensor<32xi32>
  %v2 = "stablehlo.compare"(%arg10, %v1) <{comparison_direction = #stablehlo<comparison_direction NE>}> : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi1>
  %v3 = "stablehlo.broadcast_in_dim"(%v2) <{broadcast_dimensions = array<i64: 0>}> : (tensor<32xi1>) -> tensor<32x3x1024xi1>
  %v4 = "stablehlo.constant"() <{value = dense<0> : tensor<32x3x1024xui16>}> : () -> tensor<32x3x1024xui16>
  %v5 = "stablehlo.select"(%v3, %arg3, %v4) : (tensor<32x3x1024xi1>, tensor<32x3x1024xui16>, tensor<32x3x1024xui16>) -> tensor<32x3x1024xui16>
  %v6 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<32xi32>
  %v7 = "stablehlo.slice"(%arg11) <{start_indices = array<i64: 0>, limit_indices = array<i64: 32>, strides = array<i64: 1>}> : (tensor<33xi32>) -> tensor<32xi32>
  %v8 = "stablehlo.slice"(%arg11) <{start_indices = array<i64: 1>, limit_indices = array<i64: 33>, strides = array<i64: 1>}> : (tensor<33xi32>) -> tensor<32xi32>
  %v9 = "stablehlo.subtract"(%v8, %v7) : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi32>
  %v10 = "stablehlo.constant"() <{value = dense<3> : tensor<32x3xi32>}> : () -> tensor<32x3xi32>
  %v11 = "stablehlo.broadcast_in_dim"(%v9) <{broadcast_dimensions = array<i64: 0>}> : (tensor<32xi32>) -> tensor<32x3xi32>
  %v12 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<32x3xi32>
  %v13 = "stablehlo.add"(%v11, %v12) : (tensor<32x3xi32>, tensor<32x3xi32>) -> tensor<32x3xi32>
  %v14 = "stablehlo.broadcast_in_dim"(%v6) <{broadcast_dimensions = array<i64: 0>}> : (tensor<32xi32>) -> tensor<32x3xi32>
  %v15 = "stablehlo.multiply"(%v14, %v10) : (tensor<32x3xi32>, tensor<32x3xi32>) -> tensor<32x3xi32>
  %v16 = "stablehlo.add"(%v15, %v13) : (tensor<32x3xi32>, tensor<32x3xi32>) -> tensor<32x3xi32>
  %v17 = "stablehlo.reshape"(%v5) : (tensor<32x3x1024xui16>) -> tensor<96x1024xui16>
  %v18 = "stablehlo.gather"(%v17, %v16) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1024>, indices_are_sorted = false}> : (tensor<96x1024xui16>, tensor<32x3xi32>) -> tensor<32x3x1024xui16>
  %v19 = "stablehlo.broadcast_in_dim"(%v7) <{broadcast_dimensions = array<i64: 0>}> : (tensor<32xi32>) -> tensor<32x3xi32>
  %v20 = "stablehlo.subtract"(%v13, %v10) : (tensor<32x3xi32>, tensor<32x3xi32>) -> tensor<32x3xi32>
  %v21 = "stablehlo.add"(%v19, %v20) : (tensor<32x3xi32>, tensor<32x3xi32>) -> tensor<32x3xi32>
  %v22 = "stablehlo.gather"(%v0, %v21) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1024>, indices_are_sorted = false}> : (tensor<512x1024xui16>, tensor<32x3xi32>) -> tensor<32x3x1024xui16>
  %v23 = "stablehlo.compare"(%v13, %v10) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<32x3xi32>, tensor<32x3xi32>) -> tensor<32x3xi1>
  %v24 = "stablehlo.broadcast_in_dim"(%v23) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<32x3xi1>) -> tensor<32x3x1024xi1>
  %v25 = "stablehlo.select"(%v24, %v18, %v22) : (tensor<32x3x1024xi1>, tensor<32x3x1024xui16>, tensor<32x3x1024xui16>) -> tensor<32x3x1024xui16>
  %v26 = "stablehlo.constant"() <{value = dense<0> : tensor<32xi32>}> : () -> tensor<32xi32>
  %v27 = "stablehlo.compare"(%arg9, %v26) <{comparison_direction = #stablehlo<comparison_direction NE>}> : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi1>
  %v28 = "stablehlo.broadcast_in_dim"(%v27) <{broadcast_dimensions = array<i64: 0>}> : (tensor<32xi1>) -> tensor<32x3x1024xi1>
  %v29 = "stablehlo.constant"() <{value = dense<0> : tensor<32x3x1024xui16>}> : () -> tensor<32x3x1024xui16>
  %v30 = "stablehlo.select"(%v28, %v25, %v29) : (tensor<32x3x1024xi1>, tensor<32x3x1024xui16>, tensor<32x3x1024xui16>) -> tensor<32x3x1024xui16>
  %v31 = "stablehlo.bitcast_convert"(%arg0) : (tensor<512x1024xbf16>) -> tensor<512x1024xui16>
  %v32 = "stablehlo.constant"() <{value = dense<0> : tensor<32xi32>}> : () -> tensor<32xi32>
  %v33 = "stablehlo.compare"(%arg10, %v32) <{comparison_direction = #stablehlo<comparison_direction NE>}> : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi1>
  %v34 = "stablehlo.broadcast_in_dim"(%v33) <{broadcast_dimensions = array<i64: 0>}> : (tensor<32xi1>) -> tensor<32x3x1024xi1>
  %v35 = "stablehlo.constant"() <{value = dense<0> : tensor<32x3x1024xui16>}> : () -> tensor<32x3x1024xui16>
  %v36 = "stablehlo.select"(%v34, %arg3, %v35) : (tensor<32x3x1024xi1>, tensor<32x3x1024xui16>, tensor<32x3x1024xui16>) -> tensor<32x3x1024xui16>
  %v37 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<512xi32>
  %v38 = "stablehlo.slice"(%arg11) <{start_indices = array<i64: 1>, limit_indices = array<i64: 33>, strides = array<i64: 1>}> : (tensor<33xi32>) -> tensor<32xi32>
  %v39 = "stablehlo.broadcast_in_dim"(%v38) <{broadcast_dimensions = array<i64: 1>}> : (tensor<32xi32>) -> tensor<512x32xi32>
  %v40 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<512x32xi32>
  %v41 = "stablehlo.compare"(%v39, %v40) <{comparison_direction = #stablehlo<comparison_direction LE>}> : (tensor<512x32xi32>, tensor<512x32xi32>) -> tensor<512x32xi1>
  %v42 = "stablehlo.convert"(%v41) : (tensor<512x32xi1>) -> tensor<512x32xi32>
  %i43 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
  %v43 = "stablehlo.reduce"(%v42, %i43) <{dimensions = array<i64: 1>}> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<i32>, tensor<i32>) -> tensor<i32>
    "stablehlo.return"(%c) : (tensor<i32>) -> ()
  }) : (tensor<512x32xi32>, tensor<i32>) -> tensor<512xi32>
  %v44 = "stablehlo.gather"(%arg11, %v43) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<33xi32>, tensor<512xi32>) -> tensor<512xi32>
  %v45 = "stablehlo.subtract"(%v37, %v44) : (tensor<512xi32>, tensor<512xi32>) -> tensor<512xi32>
  %v46 = "stablehlo.constant"() <{value = dense<3> : tensor<512x4xi32>}> : () -> tensor<512x4xi32>
  %v47 = "stablehlo.broadcast_in_dim"(%v45) <{broadcast_dimensions = array<i64: 0>}> : (tensor<512xi32>) -> tensor<512x4xi32>
  %v48 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<512x4xi32>
  %v49 = "stablehlo.add"(%v47, %v48) : (tensor<512x4xi32>, tensor<512x4xi32>) -> tensor<512x4xi32>
  %v50 = "stablehlo.broadcast_in_dim"(%v43) <{broadcast_dimensions = array<i64: 0>}> : (tensor<512xi32>) -> tensor<512x4xi32>
  %v51 = "stablehlo.multiply"(%v50, %v46) : (tensor<512x4xi32>, tensor<512x4xi32>) -> tensor<512x4xi32>
  %v52 = "stablehlo.add"(%v51, %v49) : (tensor<512x4xi32>, tensor<512x4xi32>) -> tensor<512x4xi32>
  %v53 = "stablehlo.reshape"(%v36) : (tensor<32x3x1024xui16>) -> tensor<96x1024xui16>
  %v54 = "stablehlo.gather"(%v53, %v52) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1024>, indices_are_sorted = false}> : (tensor<96x1024xui16>, tensor<512x4xi32>) -> tensor<512x4x1024xui16>
  %v55 = "stablehlo.broadcast_in_dim"(%v44) <{broadcast_dimensions = array<i64: 0>}> : (tensor<512xi32>) -> tensor<512x4xi32>
  %v56 = "stablehlo.subtract"(%v49, %v46) : (tensor<512x4xi32>, tensor<512x4xi32>) -> tensor<512x4xi32>
  %v57 = "stablehlo.add"(%v55, %v56) : (tensor<512x4xi32>, tensor<512x4xi32>) -> tensor<512x4xi32>
  %v58 = "stablehlo.gather"(%v31, %v57) <{dimension_numbers = #stablehlo.gather<offset_dims = [2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 2>, slice_sizes = array<i64: 1, 1024>, indices_are_sorted = false}> : (tensor<512x1024xui16>, tensor<512x4xi32>) -> tensor<512x4x1024xui16>
  %v59 = "stablehlo.compare"(%v49, %v46) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<512x4xi32>, tensor<512x4xi32>) -> tensor<512x4xi1>
  %v60 = "stablehlo.broadcast_in_dim"(%v59) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xi1>) -> tensor<512x4x1024xi1>
  %v61 = "stablehlo.select"(%v60, %v54, %v58) : (tensor<512x4x1024xi1>, tensor<512x4x1024xui16>, tensor<512x4x1024xui16>) -> tensor<512x4x1024xui16>
  %v62 = "stablehlo.bitcast_convert"(%v61) : (tensor<512x4x1024xui16>) -> tensor<512x4x1024xbf16>
  %v63 = "stablehlo.convert"(%v62) : (tensor<512x4x1024xbf16>) -> tensor<512x4x1024xf32>
  %v64 = "stablehlo.convert"(%arg5) : (tensor<1024x4xbf16>) -> tensor<1024x4xf32>
  %v65 = "stablehlo.transpose"(%v64) <{permutation = array<i64: 1, 0>}> : (tensor<1024x4xf32>) -> tensor<4x1024xf32>
  %v66 = "stablehlo.broadcast_in_dim"(%v65) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<4x1024xf32>) -> tensor<512x4x1024xf32>
  %v67 = "stablehlo.multiply"(%v63, %v66) : (tensor<512x4x1024xf32>, tensor<512x4x1024xf32>) -> tensor<512x4x1024xf32>
  %i68 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v68 = "stablehlo.reduce"(%v67, %i68) <{dimensions = array<i64: 1>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x4x1024xf32>, tensor<f32>) -> tensor<512x1024xf32>
  %v69 = "stablehlo.logistic"(%v68) : (tensor<512x1024xf32>) -> tensor<512x1024xf32>
  %v70 = "stablehlo.multiply"(%v68, %v69) : (tensor<512x1024xf32>, tensor<512x1024xf32>) -> tensor<512x1024xf32>
  %v71 = "stablehlo.convert"(%v70) : (tensor<512x1024xf32>) -> tensor<512x1024xbf16>
  %v72 = "stablehlo.gather"(%arg4, %arg8) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2, 3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4, 128, 128>, indices_are_sorted = false}> : (tensor<113x4x128x128xui32>, tensor<32xi32>) -> tensor<32x4x128x128xui32>
  %v73 = "stablehlo.constant"() <{value = dense<0> : tensor<32xi32>}> : () -> tensor<32xi32>
  %v74 = "stablehlo.compare"(%arg10, %v73) <{comparison_direction = #stablehlo<comparison_direction NE>}> : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi1>
  %v75 = "stablehlo.broadcast_in_dim"(%v74) <{broadcast_dimensions = array<i64: 0>}> : (tensor<32xi1>) -> tensor<32x4x128x128xi1>
  %v76 = "stablehlo.constant"() <{value = dense<0> : tensor<32x4x128x128xui32>}> : () -> tensor<32x4x128x128xui32>
  %v77 = "stablehlo.select"(%v75, %v72, %v76) : (tensor<32x4x128x128xi1>, tensor<32x4x128x128xui32>, tensor<32x4x128x128xui32>) -> tensor<32x4x128x128xui32>
  %v78 = "stablehlo.bitcast_convert"(%v77) : (tensor<32x4x128x128xui32>) -> tensor<32x4x128x128xf32>
  %v79 = "stablehlo.convert"(%v71) : (tensor<512x1024xbf16>) -> tensor<512x1024xf32>
  %v80 = "stablehlo.slice"(%v79) <{start_indices = array<i64: 0, 0>, limit_indices = array<i64: 512, 256>, strides = array<i64: 1, 1>}> : (tensor<512x1024xf32>) -> tensor<512x256xf32>
  %v81 = "stablehlo.reshape"(%v80) : (tensor<512x256xf32>) -> tensor<512x2x128xf32>
  %v82 = "stablehlo.multiply"(%v81, %v81) : (tensor<512x2x128xf32>, tensor<512x2x128xf32>) -> tensor<512x2x128xf32>
  %i83 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v83 = "stablehlo.reduce"(%v82, %i83) <{dimensions = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x2x128xf32>, tensor<f32>) -> tensor<512x2xf32>
  %v84 = "stablehlo.constant"() <{value = dense<1.0e-6> : tensor<512x2xf32>}> : () -> tensor<512x2xf32>
  %v85 = "stablehlo.add"(%v83, %v84) : (tensor<512x2xf32>, tensor<512x2xf32>) -> tensor<512x2xf32>
  %v86 = "stablehlo.sqrt"(%v85) : (tensor<512x2xf32>) -> tensor<512x2xf32>
  %v87 = "stablehlo.subtract"(%v85, %v85) : (tensor<512x2xf32>, tensor<512x2xf32>) -> tensor<512x2xf32>
  %v88 = "stablehlo.add"(%v86, %v87) : (tensor<512x2xf32>, tensor<512x2xf32>) -> tensor<512x2xf32>
  %v89 = "stablehlo.broadcast_in_dim"(%v88) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x2xf32>) -> tensor<512x2x128xf32>
  %v90 = "stablehlo.divide"(%v81, %v89) : (tensor<512x2x128xf32>, tensor<512x2x128xf32>) -> tensor<512x2x128xf32>
  %v91 = "stablehlo.broadcast_in_dim"(%v90) <{broadcast_dimensions = array<i64: 0, 1, 3>}> : (tensor<512x2x128xf32>) -> tensor<512x2x2x128xf32>
  %v92 = "stablehlo.reshape"(%v91) : (tensor<512x2x2x128xf32>) -> tensor<512x4x128xf32>
  %v93 = "stablehlo.slice"(%v79) <{start_indices = array<i64: 0, 256>, limit_indices = array<i64: 512, 512>, strides = array<i64: 1, 1>}> : (tensor<512x1024xf32>) -> tensor<512x256xf32>
  %v94 = "stablehlo.reshape"(%v93) : (tensor<512x256xf32>) -> tensor<512x2x128xf32>
  %v95 = "stablehlo.multiply"(%v94, %v94) : (tensor<512x2x128xf32>, tensor<512x2x128xf32>) -> tensor<512x2x128xf32>
  %i96 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v96 = "stablehlo.reduce"(%v95, %i96) <{dimensions = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x2x128xf32>, tensor<f32>) -> tensor<512x2xf32>
  %v97 = "stablehlo.constant"() <{value = dense<1.0e-6> : tensor<512x2xf32>}> : () -> tensor<512x2xf32>
  %v98 = "stablehlo.add"(%v96, %v97) : (tensor<512x2xf32>, tensor<512x2xf32>) -> tensor<512x2xf32>
  %v99 = "stablehlo.sqrt"(%v98) : (tensor<512x2xf32>) -> tensor<512x2xf32>
  %v100 = "stablehlo.subtract"(%v98, %v98) : (tensor<512x2xf32>, tensor<512x2xf32>) -> tensor<512x2xf32>
  %v101 = "stablehlo.add"(%v99, %v100) : (tensor<512x2xf32>, tensor<512x2xf32>) -> tensor<512x2xf32>
  %v102 = "stablehlo.broadcast_in_dim"(%v101) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x2xf32>) -> tensor<512x2x128xf32>
  %v103 = "stablehlo.divide"(%v94, %v102) : (tensor<512x2x128xf32>, tensor<512x2x128xf32>) -> tensor<512x2x128xf32>
  %v104 = "stablehlo.broadcast_in_dim"(%v103) <{broadcast_dimensions = array<i64: 0, 1, 3>}> : (tensor<512x2x128xf32>) -> tensor<512x2x2x128xf32>
  %v105 = "stablehlo.reshape"(%v104) : (tensor<512x2x2x128xf32>) -> tensor<512x4x128xf32>
  %v106 = "stablehlo.slice"(%v79) <{start_indices = array<i64: 0, 512>, limit_indices = array<i64: 512, 1024>, strides = array<i64: 1, 1>}> : (tensor<512x1024xf32>) -> tensor<512x512xf32>
  %v107 = "stablehlo.reshape"(%v106) : (tensor<512x512xf32>) -> tensor<512x4x128xf32>
  %v108 = "stablehlo.convert"(%arg1) : (tensor<512x4xbf16>) -> tensor<512x4xf32>
  %v109 = "stablehlo.logistic"(%v108) : (tensor<512x4xf32>) -> tensor<512x4xf32>
  %v110 = "stablehlo.subtract"(%v108, %v108) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v111 = "stablehlo.add"(%v109, %v110) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v112 = "stablehlo.convert"(%arg2) : (tensor<512x4xbf16>) -> tensor<512x4xf32>
  %v113 = "stablehlo.convert"(%arg7) : (tensor<4xbf16>) -> tensor<4xf32>
  %v114 = "stablehlo.broadcast_in_dim"(%v113) <{broadcast_dimensions = array<i64: 1>}> : (tensor<4xf32>) -> tensor<512x4xf32>
  %v115 = "stablehlo.add"(%v112, %v114) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v116 = "stablehlo.negate"(%v115) : (tensor<512x4xf32>) -> tensor<512x4xf32>
  %v117 = "stablehlo.maximum"(%v115, %v116) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v118 = "stablehlo.negate"(%v117) : (tensor<512x4xf32>) -> tensor<512x4xf32>
  %v119 = "stablehlo.exponential"(%v118) : (tensor<512x4xf32>) -> tensor<512x4xf32>
  %v120 = "stablehlo.log_plus_one"(%v119) : (tensor<512x4xf32>) -> tensor<512x4xf32>
  %v121 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4xf32>}> : () -> tensor<512x4xf32>
  %v122 = "stablehlo.maximum"(%v115, %v121) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v123 = "stablehlo.add"(%v122, %v120) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v124 = "stablehlo.convert"(%arg6) : (tensor<4xbf16>) -> tensor<4xf32>
  %v125 = "stablehlo.exponential"(%v124) : (tensor<4xf32>) -> tensor<4xf32>
  %v126 = "stablehlo.broadcast_in_dim"(%v125) <{broadcast_dimensions = array<i64: 1>}> : (tensor<4xf32>) -> tensor<512x4xf32>
  %v127 = "stablehlo.multiply"(%v123, %v126) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v128 = "stablehlo.subtract"(%v127, %v127) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v129 = "stablehlo.add"(%v127, %v128) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v130 = "stablehlo.subtract"(%v115, %v115) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v131 = "stablehlo.add"(%v129, %v130) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v132 = "stablehlo.slice"(%arg11) <{start_indices = array<i64: 1>, limit_indices = array<i64: 33>, strides = array<i64: 1>}> : (tensor<33xi32>) -> tensor<32xi32>
  %v133 = "stablehlo.broadcast_in_dim"(%v132) <{broadcast_dimensions = array<i64: 1>}> : (tensor<32xi32>) -> tensor<512x32xi32>
  %v134 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<512x32xi32>
  %v135 = "stablehlo.compare"(%v133, %v134) <{comparison_direction = #stablehlo<comparison_direction LE>}> : (tensor<512x32xi32>, tensor<512x32xi32>) -> tensor<512x32xi1>
  %v136 = "stablehlo.convert"(%v135) : (tensor<512x32xi1>) -> tensor<512x32xi32>
  %i137 = "stablehlo.constant"() <{value = dense<0> : tensor<i32>}> : () -> tensor<i32>
  %v137 = "stablehlo.reduce"(%v136, %i137) <{dimensions = array<i64: 1>}> ({
  ^bb0(%a: tensor<i32>, %b: tensor<i32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<i32>, tensor<i32>) -> tensor<i32>
    "stablehlo.return"(%c) : (tensor<i32>) -> ()
  }) : (tensor<512x32xi32>, tensor<i32>) -> tensor<512xi32>
  %v138 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4xf32>}> : () -> tensor<512x4xf32>
  %v139 = "stablehlo.subtract"(%v105, %v105) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %i140 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v140 = "stablehlo.reduce"(%v139, %i140) <{dimensions = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x4x128xf32>, tensor<f32>) -> tensor<512x4xf32>
  %v141 = "stablehlo.add"(%v138, %v140) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v142 = "stablehlo.subtract"(%v111, %v111) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %i143 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v143 = "stablehlo.reduce"(%v142, %i143) <{dimensions = array<i64>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x4xf32>, tensor<f32>) -> tensor<512x4xf32>
  %v144 = "stablehlo.add"(%v141, %v143) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v145 = "stablehlo.subtract"(%v131, %v131) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %i146 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v146 = "stablehlo.reduce"(%v145, %i146) <{dimensions = array<i64>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x4xf32>, tensor<f32>) -> tensor<512x4xf32>
  %v147 = "stablehlo.add"(%v144, %v146) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v148 = "stablehlo.compare"(%v147, %v138) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xi1>
  %v149 = "stablehlo.broadcast_in_dim"(%v148) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xi1>) -> tensor<512x4x128xi1>
  %v150 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4x128xf32>}> : () -> tensor<512x4x128xf32>
  %v151 = "stablehlo.select"(%v149, %v105, %v150) : (tensor<512x4x128xi1>, tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v152 = "stablehlo.broadcast_in_dim"(%v148) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xi1>) -> tensor<512x4xi1>
  %v153 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4xf32>}> : () -> tensor<512x4xf32>
  %v154 = "stablehlo.select"(%v152, %v111, %v153) : (tensor<512x4xi1>, tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v155 = "stablehlo.broadcast_in_dim"(%v148) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xi1>) -> tensor<512x4xi1>
  %v156 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4xf32>}> : () -> tensor<512x4xf32>
  %v157 = "stablehlo.select"(%v155, %v131, %v156) : (tensor<512x4xi1>, tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v158 = "stablehlo.not"(%v148) : (tensor<512x4xi1>) -> tensor<512x4xi1>
  %v159 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<512x512xi32>
  %v160 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<512x512xi32>
  %v161 = "stablehlo.compare"(%v160, %v159) <{comparison_direction = #stablehlo<comparison_direction LT>}> : (tensor<512x512xi32>, tensor<512x512xi32>) -> tensor<512x512xi1>
  %v162 = "stablehlo.compare"(%v160, %v159) <{comparison_direction = #stablehlo<comparison_direction LE>}> : (tensor<512x512xi32>, tensor<512x512xi32>) -> tensor<512x512xi1>
  %v163 = "stablehlo.broadcast_in_dim"(%v137) <{broadcast_dimensions = array<i64: 0>}> : (tensor<512xi32>) -> tensor<512x512xi32>
  %v164 = "stablehlo.broadcast_in_dim"(%v137) <{broadcast_dimensions = array<i64: 1>}> : (tensor<512xi32>) -> tensor<512x512xi32>
  %v165 = "stablehlo.compare"(%v163, %v164) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<512x512xi32>, tensor<512x512xi32>) -> tensor<512x512xi1>
  %v166 = "stablehlo.and"(%v165, %v162) : (tensor<512x512xi1>, tensor<512x512xi1>) -> tensor<512x512xi1>
  %v167 = "stablehlo.and"(%v165, %v161) : (tensor<512x512xi1>, tensor<512x512xi1>) -> tensor<512x512xi1>
  %v168 = "stablehlo.transpose"(%v157) <{permutation = array<i64: 1, 0>}> : (tensor<512x4xf32>) -> tensor<4x512xf32>
  %v169 = "stablehlo.broadcast_in_dim"(%v168) <{broadcast_dimensions = array<i64: 0, 2>}> : (tensor<4x512xf32>) -> tensor<4x512x512xf32>
  %v170 = "stablehlo.broadcast_in_dim"(%v166) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<512x512xi1>) -> tensor<4x512x512xi1>
  %v171 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<4x512x512xf32>}> : () -> tensor<4x512x512xf32>
  %v172 = "stablehlo.select"(%v170, %v169, %v171) : (tensor<4x512x512xi1>, tensor<4x512x512xf32>, tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %i173 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v173 = "stablehlo.reduce"(%v172, %i173) <{dimensions = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<4x512x512xf32>, tensor<f32>) -> tensor<4x512xf32>
  %v174 = "stablehlo.transpose"(%v173) <{permutation = array<i64: 1, 0>}> : (tensor<4x512xf32>) -> tensor<512x4xf32>
  %v175 = "stablehlo.negate"(%v174) : (tensor<512x4xf32>) -> tensor<512x4xf32>
  %v176 = "stablehlo.exponential"(%v175) : (tensor<512x4xf32>) -> tensor<512x4xf32>
  %v177 = "stablehlo.convert"(%v161) : (tensor<512x512xi1>) -> tensor<512x512xf32>
  %v178 = "stablehlo.dot_general"(%v172, %v177) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<4x512x512xf32>, tensor<512x512xf32>) -> tensor<4x512x512xf32>
  %v179 = "stablehlo.negate"(%v178) : (tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v180 = "stablehlo.exponential"(%v179) : (tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v181 = "stablehlo.broadcast_in_dim"(%v166) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<512x512xi1>) -> tensor<4x512x512xi1>
  %v182 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<4x512x512xf32>}> : () -> tensor<4x512x512xf32>
  %v183 = "stablehlo.select"(%v181, %v180, %v182) : (tensor<4x512x512xi1>, tensor<4x512x512xf32>, tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v184 = "stablehlo.gather"(%v78, %v137) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2, 3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4, 128, 128>, indices_are_sorted = false}> : (tensor<32x4x128x128xf32>, tensor<512xi32>) -> tensor<512x4x128x128xf32>
  %v185 = "stablehlo.broadcast_in_dim"(%v176) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xf32>) -> tensor<512x4x128x128xf32>
  %v186 = "stablehlo.multiply"(%v184, %v185) : (tensor<512x4x128x128xf32>, tensor<512x4x128x128xf32>) -> tensor<512x4x128x128xf32>
  %v187 = "stablehlo.dot_general"(%v151, %v186) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [3]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<512x4x128xf32>, tensor<512x4x128x128xf32>) -> tensor<512x4x128xf32>
  %v188 = "stablehlo.subtract"(%v107, %v187) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v189 = "stablehlo.broadcast_in_dim"(%v154) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xf32>) -> tensor<512x4x128xf32>
  %v190 = "stablehlo.multiply"(%v188, %v189) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v191 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4xf32>}> : () -> tensor<512x4xf32>
  %v192 = "stablehlo.subtract"(%v190, %v190) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %i193 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v193 = "stablehlo.reduce"(%v192, %i193) <{dimensions = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x4x128xf32>, tensor<f32>) -> tensor<512x4xf32>
  %v194 = "stablehlo.add"(%v191, %v193) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v195 = "stablehlo.compare"(%v194, %v191) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xi1>
  %v196 = "stablehlo.broadcast_in_dim"(%v195) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xi1>) -> tensor<512x4x128xi1>
  %v197 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4x128xf32>}> : () -> tensor<512x4x128xf32>
  %v198 = "stablehlo.select"(%v196, %v190, %v197) : (tensor<512x4x128xi1>, tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v199 = "stablehlo.not"(%v195) : (tensor<512x4xi1>) -> tensor<512x4xi1>
  %v200 = "stablehlo.transpose"(%v198) <{permutation = array<i64: 1, 0, 2>}> : (tensor<512x4x128xf32>) -> tensor<4x512x128xf32>
  %v201 = "stablehlo.dot_general"(%v151, %v151) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [1], rhs_batching_dimensions = [1], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<4x512x512xf32>
  %v202 = "stablehlo.broadcast_in_dim"(%v167) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<512x512xi1>) -> tensor<4x512x512xi1>
  %v203 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<4x512x512xf32>}> : () -> tensor<4x512x512xf32>
  %v204 = "stablehlo.select"(%v202, %v201, %v203) : (tensor<4x512x512xi1>, tensor<4x512x512xf32>, tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v205 = "stablehlo.transpose"(%v154) <{permutation = array<i64: 1, 0>}> : (tensor<512x4xf32>) -> tensor<4x512xf32>
  %v206 = "stablehlo.multiply"(%v183, %v204) : (tensor<4x512x512xf32>, tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v207 = "stablehlo.broadcast_in_dim"(%v205) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<4x512xf32>) -> tensor<4x512x512xf32>
  %v208 = "stablehlo.multiply"(%v206, %v207) : (tensor<4x512x512xf32>, tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v209 = "stablehlo.transpose"(%v208) <{permutation = array<i64: 1, 2, 0>}> : (tensor<4x512x512xf32>) -> tensor<512x512x4xf32>
  %v210 = "stablehlo.reshape"(%v209) : (tensor<512x512x4xf32>) -> tensor<262144x4xf32>
  %v211 = "stablehlo.reshape"(%v167) : (tensor<512x512xi1>) -> tensor<262144xi1>
  %v212 = "stablehlo.constant"() <{value = dense<1.0e0> : tensor<512x4x1x1xf32>}> : () -> tensor<512x4x1x1xf32>
  %v213 = "stablehlo.constant"() <{value = dense<512> : tensor<256x1x1xi32>}> : () -> tensor<256x1x1xi32>
  %v214 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<256x1x1xi32>
  %v215 = "stablehlo.constant"() <{value = dense<1026> : tensor<256x1x1xi32>}> : () -> tensor<256x1x1xi32>
  %v216 = "stablehlo.multiply"(%v214, %v215) : (tensor<256x1x1xi32>, tensor<256x1x1xi32>) -> tensor<256x1x1xi32>
  %v217 = "stablehlo.add"(%v213, %v216) : (tensor<256x1x1xi32>, tensor<256x1x1xi32>) -> tensor<256x1x1xi32>
  %v218 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<256x1x1xi32>
  %v219 = "stablehlo.constant"() <{value = dense<512> : tensor<256x1x1xi32>}> : () -> tensor<256x1x1xi32>
  %v220 = "stablehlo.multiply"(%v218, %v219) : (tensor<256x1x1xi32>, tensor<256x1x1xi32>) -> tensor<256x1x1xi32>
  %v221 = "stablehlo.add"(%v217, %v220) : (tensor<256x1x1xi32>, tensor<256x1x1xi32>) -> tensor<256x1x1xi32>
  %v222 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<256x1x1xi32>
  %v223 = "stablehlo.constant"() <{value = dense<1> : tensor<256x1x1xi32>}> : () -> tensor<256x1x1xi32>
  %v224 = "stablehlo.multiply"(%v222, %v223) : (tensor<256x1x1xi32>, tensor<256x1x1xi32>) -> tensor<256x1x1xi32>
  %v225 = "stablehlo.add"(%v221, %v224) : (tensor<256x1x1xi32>, tensor<256x1x1xi32>) -> tensor<256x1x1xi32>
  %v226 = "stablehlo.gather"(%v210, %v225) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<256x1x1xi32>) -> tensor<256x1x1x4xf32>
  %v227 = "stablehlo.transpose"(%v226) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<256x1x1x4xf32>) -> tensor<256x4x1x1xf32>
  %v228 = "stablehlo.gather"(%v211, %v225) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<256x1x1xi32>) -> tensor<256x1x1xi1>
  %v229 = "stablehlo.reshape"(%v212) : (tensor<512x4x1x1xf32>) -> tensor<256x2x4x1x1xf32>
  %v230 = "stablehlo.slice"(%v229) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 256, 1, 4, 1, 1>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<256x2x4x1x1xf32>) -> tensor<256x1x4x1x1xf32>
  %v231 = "stablehlo.reshape"(%v230) : (tensor<256x1x4x1x1xf32>) -> tensor<256x4x1x1xf32>
  %v232 = "stablehlo.slice"(%v229) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 256, 2, 4, 1, 1>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<256x2x4x1x1xf32>) -> tensor<256x1x4x1x1xf32>
  %v233 = "stablehlo.reshape"(%v232) : (tensor<256x1x4x1x1xf32>) -> tensor<256x4x1x1xf32>
  %v234 = "stablehlo.dot_general"(%v233, %v227) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<256x4x1x1xf32>, tensor<256x4x1x1xf32>) -> tensor<256x4x1x1xf32>
  %v235 = "stablehlo.broadcast_in_dim"(%v228) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<256x1x1xi1>) -> tensor<256x4x1x1xi1>
  %v236 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<256x4x1x1xf32>}> : () -> tensor<256x4x1x1xf32>
  %v237 = "stablehlo.select"(%v235, %v234, %v236) : (tensor<256x4x1x1xi1>, tensor<256x4x1x1xf32>, tensor<256x4x1x1xf32>) -> tensor<256x4x1x1xf32>
  %v238 = "stablehlo.dot_general"(%v237, %v231) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<256x4x1x1xf32>, tensor<256x4x1x1xf32>) -> tensor<256x4x1x1xf32>
  %v239 = "stablehlo.broadcast_in_dim"(%v228) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<256x1x1xi1>) -> tensor<256x4x1x1xi1>
  %v240 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<256x4x1x1xf32>}> : () -> tensor<256x4x1x1xf32>
  %v241 = "stablehlo.select"(%v239, %v238, %v240) : (tensor<256x4x1x1xi1>, tensor<256x4x1x1xf32>, tensor<256x4x1x1xf32>) -> tensor<256x4x1x1xf32>
  %v242 = "stablehlo.negate"(%v241) : (tensor<256x4x1x1xf32>) -> tensor<256x4x1x1xf32>
  %v243 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<256x4x1x1xf32>}> : () -> tensor<256x4x1x1xf32>
  %v244 = "stablehlo.concatenate"(%v231, %v243) <{dimension = 3 : i64}> : (tensor<256x4x1x1xf32>, tensor<256x4x1x1xf32>) -> tensor<256x4x1x2xf32>
  %v245 = "stablehlo.concatenate"(%v242, %v233) <{dimension = 3 : i64}> : (tensor<256x4x1x1xf32>, tensor<256x4x1x1xf32>) -> tensor<256x4x1x2xf32>
  %v246 = "stablehlo.concatenate"(%v244, %v245) <{dimension = 2 : i64}> : (tensor<256x4x1x2xf32>, tensor<256x4x1x2xf32>) -> tensor<256x4x2x2xf32>
  %v247 = "stablehlo.constant"() <{value = dense<1024> : tensor<128x2x2xi32>}> : () -> tensor<128x2x2xi32>
  %v248 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<128x2x2xi32>
  %v249 = "stablehlo.constant"() <{value = dense<2052> : tensor<128x2x2xi32>}> : () -> tensor<128x2x2xi32>
  %v250 = "stablehlo.multiply"(%v248, %v249) : (tensor<128x2x2xi32>, tensor<128x2x2xi32>) -> tensor<128x2x2xi32>
  %v251 = "stablehlo.add"(%v247, %v250) : (tensor<128x2x2xi32>, tensor<128x2x2xi32>) -> tensor<128x2x2xi32>
  %v252 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<128x2x2xi32>
  %v253 = "stablehlo.constant"() <{value = dense<512> : tensor<128x2x2xi32>}> : () -> tensor<128x2x2xi32>
  %v254 = "stablehlo.multiply"(%v252, %v253) : (tensor<128x2x2xi32>, tensor<128x2x2xi32>) -> tensor<128x2x2xi32>
  %v255 = "stablehlo.add"(%v251, %v254) : (tensor<128x2x2xi32>, tensor<128x2x2xi32>) -> tensor<128x2x2xi32>
  %v256 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<128x2x2xi32>
  %v257 = "stablehlo.constant"() <{value = dense<1> : tensor<128x2x2xi32>}> : () -> tensor<128x2x2xi32>
  %v258 = "stablehlo.multiply"(%v256, %v257) : (tensor<128x2x2xi32>, tensor<128x2x2xi32>) -> tensor<128x2x2xi32>
  %v259 = "stablehlo.add"(%v255, %v258) : (tensor<128x2x2xi32>, tensor<128x2x2xi32>) -> tensor<128x2x2xi32>
  %v260 = "stablehlo.gather"(%v210, %v259) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<128x2x2xi32>) -> tensor<128x2x2x4xf32>
  %v261 = "stablehlo.transpose"(%v260) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<128x2x2x4xf32>) -> tensor<128x4x2x2xf32>
  %v262 = "stablehlo.gather"(%v211, %v259) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<128x2x2xi32>) -> tensor<128x2x2xi1>
  %v263 = "stablehlo.reshape"(%v246) : (tensor<256x4x2x2xf32>) -> tensor<128x2x4x2x2xf32>
  %v264 = "stablehlo.slice"(%v263) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 128, 1, 4, 2, 2>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<128x2x4x2x2xf32>) -> tensor<128x1x4x2x2xf32>
  %v265 = "stablehlo.reshape"(%v264) : (tensor<128x1x4x2x2xf32>) -> tensor<128x4x2x2xf32>
  %v266 = "stablehlo.slice"(%v263) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 128, 2, 4, 2, 2>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<128x2x4x2x2xf32>) -> tensor<128x1x4x2x2xf32>
  %v267 = "stablehlo.reshape"(%v266) : (tensor<128x1x4x2x2xf32>) -> tensor<128x4x2x2xf32>
  %v268 = "stablehlo.dot_general"(%v267, %v261) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<128x4x2x2xf32>, tensor<128x4x2x2xf32>) -> tensor<128x4x2x2xf32>
  %v269 = "stablehlo.broadcast_in_dim"(%v262) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<128x2x2xi1>) -> tensor<128x4x2x2xi1>
  %v270 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<128x4x2x2xf32>}> : () -> tensor<128x4x2x2xf32>
  %v271 = "stablehlo.select"(%v269, %v268, %v270) : (tensor<128x4x2x2xi1>, tensor<128x4x2x2xf32>, tensor<128x4x2x2xf32>) -> tensor<128x4x2x2xf32>
  %v272 = "stablehlo.dot_general"(%v271, %v265) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<128x4x2x2xf32>, tensor<128x4x2x2xf32>) -> tensor<128x4x2x2xf32>
  %v273 = "stablehlo.broadcast_in_dim"(%v262) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<128x2x2xi1>) -> tensor<128x4x2x2xi1>
  %v274 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<128x4x2x2xf32>}> : () -> tensor<128x4x2x2xf32>
  %v275 = "stablehlo.select"(%v273, %v272, %v274) : (tensor<128x4x2x2xi1>, tensor<128x4x2x2xf32>, tensor<128x4x2x2xf32>) -> tensor<128x4x2x2xf32>
  %v276 = "stablehlo.negate"(%v275) : (tensor<128x4x2x2xf32>) -> tensor<128x4x2x2xf32>
  %v277 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<128x4x2x2xf32>}> : () -> tensor<128x4x2x2xf32>
  %v278 = "stablehlo.concatenate"(%v265, %v277) <{dimension = 3 : i64}> : (tensor<128x4x2x2xf32>, tensor<128x4x2x2xf32>) -> tensor<128x4x2x4xf32>
  %v279 = "stablehlo.concatenate"(%v276, %v267) <{dimension = 3 : i64}> : (tensor<128x4x2x2xf32>, tensor<128x4x2x2xf32>) -> tensor<128x4x2x4xf32>
  %v280 = "stablehlo.concatenate"(%v278, %v279) <{dimension = 2 : i64}> : (tensor<128x4x2x4xf32>, tensor<128x4x2x4xf32>) -> tensor<128x4x4x4xf32>
  %v281 = "stablehlo.constant"() <{value = dense<2048> : tensor<64x4x4xi32>}> : () -> tensor<64x4x4xi32>
  %v282 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<64x4x4xi32>
  %v283 = "stablehlo.constant"() <{value = dense<4104> : tensor<64x4x4xi32>}> : () -> tensor<64x4x4xi32>
  %v284 = "stablehlo.multiply"(%v282, %v283) : (tensor<64x4x4xi32>, tensor<64x4x4xi32>) -> tensor<64x4x4xi32>
  %v285 = "stablehlo.add"(%v281, %v284) : (tensor<64x4x4xi32>, tensor<64x4x4xi32>) -> tensor<64x4x4xi32>
  %v286 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<64x4x4xi32>
  %v287 = "stablehlo.constant"() <{value = dense<512> : tensor<64x4x4xi32>}> : () -> tensor<64x4x4xi32>
  %v288 = "stablehlo.multiply"(%v286, %v287) : (tensor<64x4x4xi32>, tensor<64x4x4xi32>) -> tensor<64x4x4xi32>
  %v289 = "stablehlo.add"(%v285, %v288) : (tensor<64x4x4xi32>, tensor<64x4x4xi32>) -> tensor<64x4x4xi32>
  %v290 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<64x4x4xi32>
  %v291 = "stablehlo.constant"() <{value = dense<1> : tensor<64x4x4xi32>}> : () -> tensor<64x4x4xi32>
  %v292 = "stablehlo.multiply"(%v290, %v291) : (tensor<64x4x4xi32>, tensor<64x4x4xi32>) -> tensor<64x4x4xi32>
  %v293 = "stablehlo.add"(%v289, %v292) : (tensor<64x4x4xi32>, tensor<64x4x4xi32>) -> tensor<64x4x4xi32>
  %v294 = "stablehlo.gather"(%v210, %v293) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<64x4x4xi32>) -> tensor<64x4x4x4xf32>
  %v295 = "stablehlo.transpose"(%v294) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<64x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v296 = "stablehlo.gather"(%v211, %v293) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<64x4x4xi32>) -> tensor<64x4x4xi1>
  %v297 = "stablehlo.reshape"(%v280) : (tensor<128x4x4x4xf32>) -> tensor<64x2x4x4x4xf32>
  %v298 = "stablehlo.slice"(%v297) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 64, 1, 4, 4, 4>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<64x2x4x4x4xf32>) -> tensor<64x1x4x4x4xf32>
  %v299 = "stablehlo.reshape"(%v298) : (tensor<64x1x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v300 = "stablehlo.slice"(%v297) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 64, 2, 4, 4, 4>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<64x2x4x4x4xf32>) -> tensor<64x1x4x4x4xf32>
  %v301 = "stablehlo.reshape"(%v300) : (tensor<64x1x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v302 = "stablehlo.dot_general"(%v301, %v295) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<64x4x4x4xf32>, tensor<64x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v303 = "stablehlo.broadcast_in_dim"(%v296) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<64x4x4xi1>) -> tensor<64x4x4x4xi1>
  %v304 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<64x4x4x4xf32>}> : () -> tensor<64x4x4x4xf32>
  %v305 = "stablehlo.select"(%v303, %v302, %v304) : (tensor<64x4x4x4xi1>, tensor<64x4x4x4xf32>, tensor<64x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v306 = "stablehlo.dot_general"(%v305, %v299) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<64x4x4x4xf32>, tensor<64x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v307 = "stablehlo.broadcast_in_dim"(%v296) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<64x4x4xi1>) -> tensor<64x4x4x4xi1>
  %v308 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<64x4x4x4xf32>}> : () -> tensor<64x4x4x4xf32>
  %v309 = "stablehlo.select"(%v307, %v306, %v308) : (tensor<64x4x4x4xi1>, tensor<64x4x4x4xf32>, tensor<64x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v310 = "stablehlo.negate"(%v309) : (tensor<64x4x4x4xf32>) -> tensor<64x4x4x4xf32>
  %v311 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<64x4x4x4xf32>}> : () -> tensor<64x4x4x4xf32>
  %v312 = "stablehlo.concatenate"(%v299, %v311) <{dimension = 3 : i64}> : (tensor<64x4x4x4xf32>, tensor<64x4x4x4xf32>) -> tensor<64x4x4x8xf32>
  %v313 = "stablehlo.concatenate"(%v310, %v301) <{dimension = 3 : i64}> : (tensor<64x4x4x4xf32>, tensor<64x4x4x4xf32>) -> tensor<64x4x4x8xf32>
  %v314 = "stablehlo.concatenate"(%v312, %v313) <{dimension = 2 : i64}> : (tensor<64x4x4x8xf32>, tensor<64x4x4x8xf32>) -> tensor<64x4x8x8xf32>
  %v315 = "stablehlo.constant"() <{value = dense<4096> : tensor<32x8x8xi32>}> : () -> tensor<32x8x8xi32>
  %v316 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<32x8x8xi32>
  %v317 = "stablehlo.constant"() <{value = dense<8208> : tensor<32x8x8xi32>}> : () -> tensor<32x8x8xi32>
  %v318 = "stablehlo.multiply"(%v316, %v317) : (tensor<32x8x8xi32>, tensor<32x8x8xi32>) -> tensor<32x8x8xi32>
  %v319 = "stablehlo.add"(%v315, %v318) : (tensor<32x8x8xi32>, tensor<32x8x8xi32>) -> tensor<32x8x8xi32>
  %v320 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<32x8x8xi32>
  %v321 = "stablehlo.constant"() <{value = dense<512> : tensor<32x8x8xi32>}> : () -> tensor<32x8x8xi32>
  %v322 = "stablehlo.multiply"(%v320, %v321) : (tensor<32x8x8xi32>, tensor<32x8x8xi32>) -> tensor<32x8x8xi32>
  %v323 = "stablehlo.add"(%v319, %v322) : (tensor<32x8x8xi32>, tensor<32x8x8xi32>) -> tensor<32x8x8xi32>
  %v324 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<32x8x8xi32>
  %v325 = "stablehlo.constant"() <{value = dense<1> : tensor<32x8x8xi32>}> : () -> tensor<32x8x8xi32>
  %v326 = "stablehlo.multiply"(%v324, %v325) : (tensor<32x8x8xi32>, tensor<32x8x8xi32>) -> tensor<32x8x8xi32>
  %v327 = "stablehlo.add"(%v323, %v326) : (tensor<32x8x8xi32>, tensor<32x8x8xi32>) -> tensor<32x8x8xi32>
  %v328 = "stablehlo.gather"(%v210, %v327) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<32x8x8xi32>) -> tensor<32x8x8x4xf32>
  %v329 = "stablehlo.transpose"(%v328) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<32x8x8x4xf32>) -> tensor<32x4x8x8xf32>
  %v330 = "stablehlo.gather"(%v211, %v327) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<32x8x8xi32>) -> tensor<32x8x8xi1>
  %v331 = "stablehlo.reshape"(%v314) : (tensor<64x4x8x8xf32>) -> tensor<32x2x4x8x8xf32>
  %v332 = "stablehlo.slice"(%v331) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 32, 1, 4, 8, 8>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<32x2x4x8x8xf32>) -> tensor<32x1x4x8x8xf32>
  %v333 = "stablehlo.reshape"(%v332) : (tensor<32x1x4x8x8xf32>) -> tensor<32x4x8x8xf32>
  %v334 = "stablehlo.slice"(%v331) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 32, 2, 4, 8, 8>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<32x2x4x8x8xf32>) -> tensor<32x1x4x8x8xf32>
  %v335 = "stablehlo.reshape"(%v334) : (tensor<32x1x4x8x8xf32>) -> tensor<32x4x8x8xf32>
  %v336 = "stablehlo.dot_general"(%v335, %v329) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<32x4x8x8xf32>, tensor<32x4x8x8xf32>) -> tensor<32x4x8x8xf32>
  %v337 = "stablehlo.broadcast_in_dim"(%v330) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<32x8x8xi1>) -> tensor<32x4x8x8xi1>
  %v338 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<32x4x8x8xf32>}> : () -> tensor<32x4x8x8xf32>
  %v339 = "stablehlo.select"(%v337, %v336, %v338) : (tensor<32x4x8x8xi1>, tensor<32x4x8x8xf32>, tensor<32x4x8x8xf32>) -> tensor<32x4x8x8xf32>
  %v340 = "stablehlo.dot_general"(%v339, %v333) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<32x4x8x8xf32>, tensor<32x4x8x8xf32>) -> tensor<32x4x8x8xf32>
  %v341 = "stablehlo.broadcast_in_dim"(%v330) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<32x8x8xi1>) -> tensor<32x4x8x8xi1>
  %v342 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<32x4x8x8xf32>}> : () -> tensor<32x4x8x8xf32>
  %v343 = "stablehlo.select"(%v341, %v340, %v342) : (tensor<32x4x8x8xi1>, tensor<32x4x8x8xf32>, tensor<32x4x8x8xf32>) -> tensor<32x4x8x8xf32>
  %v344 = "stablehlo.negate"(%v343) : (tensor<32x4x8x8xf32>) -> tensor<32x4x8x8xf32>
  %v345 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<32x4x8x8xf32>}> : () -> tensor<32x4x8x8xf32>
  %v346 = "stablehlo.concatenate"(%v333, %v345) <{dimension = 3 : i64}> : (tensor<32x4x8x8xf32>, tensor<32x4x8x8xf32>) -> tensor<32x4x8x16xf32>
  %v347 = "stablehlo.concatenate"(%v344, %v335) <{dimension = 3 : i64}> : (tensor<32x4x8x8xf32>, tensor<32x4x8x8xf32>) -> tensor<32x4x8x16xf32>
  %v348 = "stablehlo.concatenate"(%v346, %v347) <{dimension = 2 : i64}> : (tensor<32x4x8x16xf32>, tensor<32x4x8x16xf32>) -> tensor<32x4x16x16xf32>
  %v349 = "stablehlo.constant"() <{value = dense<8192> : tensor<16x16x16xi32>}> : () -> tensor<16x16x16xi32>
  %v350 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<16x16x16xi32>
  %v351 = "stablehlo.constant"() <{value = dense<16416> : tensor<16x16x16xi32>}> : () -> tensor<16x16x16xi32>
  %v352 = "stablehlo.multiply"(%v350, %v351) : (tensor<16x16x16xi32>, tensor<16x16x16xi32>) -> tensor<16x16x16xi32>
  %v353 = "stablehlo.add"(%v349, %v352) : (tensor<16x16x16xi32>, tensor<16x16x16xi32>) -> tensor<16x16x16xi32>
  %v354 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<16x16x16xi32>
  %v355 = "stablehlo.constant"() <{value = dense<512> : tensor<16x16x16xi32>}> : () -> tensor<16x16x16xi32>
  %v356 = "stablehlo.multiply"(%v354, %v355) : (tensor<16x16x16xi32>, tensor<16x16x16xi32>) -> tensor<16x16x16xi32>
  %v357 = "stablehlo.add"(%v353, %v356) : (tensor<16x16x16xi32>, tensor<16x16x16xi32>) -> tensor<16x16x16xi32>
  %v358 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<16x16x16xi32>
  %v359 = "stablehlo.constant"() <{value = dense<1> : tensor<16x16x16xi32>}> : () -> tensor<16x16x16xi32>
  %v360 = "stablehlo.multiply"(%v358, %v359) : (tensor<16x16x16xi32>, tensor<16x16x16xi32>) -> tensor<16x16x16xi32>
  %v361 = "stablehlo.add"(%v357, %v360) : (tensor<16x16x16xi32>, tensor<16x16x16xi32>) -> tensor<16x16x16xi32>
  %v362 = "stablehlo.gather"(%v210, %v361) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<16x16x16xi32>) -> tensor<16x16x16x4xf32>
  %v363 = "stablehlo.transpose"(%v362) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<16x16x16x4xf32>) -> tensor<16x4x16x16xf32>
  %v364 = "stablehlo.gather"(%v211, %v361) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<16x16x16xi32>) -> tensor<16x16x16xi1>
  %v365 = "stablehlo.reshape"(%v348) : (tensor<32x4x16x16xf32>) -> tensor<16x2x4x16x16xf32>
  %v366 = "stablehlo.slice"(%v365) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 16, 1, 4, 16, 16>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<16x2x4x16x16xf32>) -> tensor<16x1x4x16x16xf32>
  %v367 = "stablehlo.reshape"(%v366) : (tensor<16x1x4x16x16xf32>) -> tensor<16x4x16x16xf32>
  %v368 = "stablehlo.slice"(%v365) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 16, 2, 4, 16, 16>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<16x2x4x16x16xf32>) -> tensor<16x1x4x16x16xf32>
  %v369 = "stablehlo.reshape"(%v368) : (tensor<16x1x4x16x16xf32>) -> tensor<16x4x16x16xf32>
  %v370 = "stablehlo.dot_general"(%v369, %v363) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<16x4x16x16xf32>, tensor<16x4x16x16xf32>) -> tensor<16x4x16x16xf32>
  %v371 = "stablehlo.broadcast_in_dim"(%v364) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<16x16x16xi1>) -> tensor<16x4x16x16xi1>
  %v372 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<16x4x16x16xf32>}> : () -> tensor<16x4x16x16xf32>
  %v373 = "stablehlo.select"(%v371, %v370, %v372) : (tensor<16x4x16x16xi1>, tensor<16x4x16x16xf32>, tensor<16x4x16x16xf32>) -> tensor<16x4x16x16xf32>
  %v374 = "stablehlo.dot_general"(%v373, %v367) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<16x4x16x16xf32>, tensor<16x4x16x16xf32>) -> tensor<16x4x16x16xf32>
  %v375 = "stablehlo.broadcast_in_dim"(%v364) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<16x16x16xi1>) -> tensor<16x4x16x16xi1>
  %v376 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<16x4x16x16xf32>}> : () -> tensor<16x4x16x16xf32>
  %v377 = "stablehlo.select"(%v375, %v374, %v376) : (tensor<16x4x16x16xi1>, tensor<16x4x16x16xf32>, tensor<16x4x16x16xf32>) -> tensor<16x4x16x16xf32>
  %v378 = "stablehlo.negate"(%v377) : (tensor<16x4x16x16xf32>) -> tensor<16x4x16x16xf32>
  %v379 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<16x4x16x16xf32>}> : () -> tensor<16x4x16x16xf32>
  %v380 = "stablehlo.concatenate"(%v367, %v379) <{dimension = 3 : i64}> : (tensor<16x4x16x16xf32>, tensor<16x4x16x16xf32>) -> tensor<16x4x16x32xf32>
  %v381 = "stablehlo.concatenate"(%v378, %v369) <{dimension = 3 : i64}> : (tensor<16x4x16x16xf32>, tensor<16x4x16x16xf32>) -> tensor<16x4x16x32xf32>
  %v382 = "stablehlo.concatenate"(%v380, %v381) <{dimension = 2 : i64}> : (tensor<16x4x16x32xf32>, tensor<16x4x16x32xf32>) -> tensor<16x4x32x32xf32>
  %v383 = "stablehlo.constant"() <{value = dense<16384> : tensor<8x32x32xi32>}> : () -> tensor<8x32x32xi32>
  %v384 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<8x32x32xi32>
  %v385 = "stablehlo.constant"() <{value = dense<32832> : tensor<8x32x32xi32>}> : () -> tensor<8x32x32xi32>
  %v386 = "stablehlo.multiply"(%v384, %v385) : (tensor<8x32x32xi32>, tensor<8x32x32xi32>) -> tensor<8x32x32xi32>
  %v387 = "stablehlo.add"(%v383, %v386) : (tensor<8x32x32xi32>, tensor<8x32x32xi32>) -> tensor<8x32x32xi32>
  %v388 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<8x32x32xi32>
  %v389 = "stablehlo.constant"() <{value = dense<512> : tensor<8x32x32xi32>}> : () -> tensor<8x32x32xi32>
  %v390 = "stablehlo.multiply"(%v388, %v389) : (tensor<8x32x32xi32>, tensor<8x32x32xi32>) -> tensor<8x32x32xi32>
  %v391 = "stablehlo.add"(%v387, %v390) : (tensor<8x32x32xi32>, tensor<8x32x32xi32>) -> tensor<8x32x32xi32>
  %v392 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<8x32x32xi32>
  %v393 = "stablehlo.constant"() <{value = dense<1> : tensor<8x32x32xi32>}> : () -> tensor<8x32x32xi32>
  %v394 = "stablehlo.multiply"(%v392, %v393) : (tensor<8x32x32xi32>, tensor<8x32x32xi32>) -> tensor<8x32x32xi32>
  %v395 = "stablehlo.add"(%v391, %v394) : (tensor<8x32x32xi32>, tensor<8x32x32xi32>) -> tensor<8x32x32xi32>
  %v396 = "stablehlo.gather"(%v210, %v395) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<8x32x32xi32>) -> tensor<8x32x32x4xf32>
  %v397 = "stablehlo.transpose"(%v396) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<8x32x32x4xf32>) -> tensor<8x4x32x32xf32>
  %v398 = "stablehlo.gather"(%v211, %v395) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<8x32x32xi32>) -> tensor<8x32x32xi1>
  %v399 = "stablehlo.reshape"(%v382) : (tensor<16x4x32x32xf32>) -> tensor<8x2x4x32x32xf32>
  %v400 = "stablehlo.slice"(%v399) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 8, 1, 4, 32, 32>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<8x2x4x32x32xf32>) -> tensor<8x1x4x32x32xf32>
  %v401 = "stablehlo.reshape"(%v400) : (tensor<8x1x4x32x32xf32>) -> tensor<8x4x32x32xf32>
  %v402 = "stablehlo.slice"(%v399) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 8, 2, 4, 32, 32>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<8x2x4x32x32xf32>) -> tensor<8x1x4x32x32xf32>
  %v403 = "stablehlo.reshape"(%v402) : (tensor<8x1x4x32x32xf32>) -> tensor<8x4x32x32xf32>
  %v404 = "stablehlo.dot_general"(%v403, %v397) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) -> tensor<8x4x32x32xf32>
  %v405 = "stablehlo.broadcast_in_dim"(%v398) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<8x32x32xi1>) -> tensor<8x4x32x32xi1>
  %v406 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<8x4x32x32xf32>}> : () -> tensor<8x4x32x32xf32>
  %v407 = "stablehlo.select"(%v405, %v404, %v406) : (tensor<8x4x32x32xi1>, tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) -> tensor<8x4x32x32xf32>
  %v408 = "stablehlo.dot_general"(%v407, %v401) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) -> tensor<8x4x32x32xf32>
  %v409 = "stablehlo.broadcast_in_dim"(%v398) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<8x32x32xi1>) -> tensor<8x4x32x32xi1>
  %v410 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<8x4x32x32xf32>}> : () -> tensor<8x4x32x32xf32>
  %v411 = "stablehlo.select"(%v409, %v408, %v410) : (tensor<8x4x32x32xi1>, tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) -> tensor<8x4x32x32xf32>
  %v412 = "stablehlo.negate"(%v411) : (tensor<8x4x32x32xf32>) -> tensor<8x4x32x32xf32>
  %v413 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<8x4x32x32xf32>}> : () -> tensor<8x4x32x32xf32>
  %v414 = "stablehlo.concatenate"(%v401, %v413) <{dimension = 3 : i64}> : (tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) -> tensor<8x4x32x64xf32>
  %v415 = "stablehlo.concatenate"(%v412, %v403) <{dimension = 3 : i64}> : (tensor<8x4x32x32xf32>, tensor<8x4x32x32xf32>) -> tensor<8x4x32x64xf32>
  %v416 = "stablehlo.concatenate"(%v414, %v415) <{dimension = 2 : i64}> : (tensor<8x4x32x64xf32>, tensor<8x4x32x64xf32>) -> tensor<8x4x64x64xf32>
  %v417 = "stablehlo.constant"() <{value = dense<32768> : tensor<4x64x64xi32>}> : () -> tensor<4x64x64xi32>
  %v418 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<4x64x64xi32>
  %v419 = "stablehlo.constant"() <{value = dense<65664> : tensor<4x64x64xi32>}> : () -> tensor<4x64x64xi32>
  %v420 = "stablehlo.multiply"(%v418, %v419) : (tensor<4x64x64xi32>, tensor<4x64x64xi32>) -> tensor<4x64x64xi32>
  %v421 = "stablehlo.add"(%v417, %v420) : (tensor<4x64x64xi32>, tensor<4x64x64xi32>) -> tensor<4x64x64xi32>
  %v422 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<4x64x64xi32>
  %v423 = "stablehlo.constant"() <{value = dense<512> : tensor<4x64x64xi32>}> : () -> tensor<4x64x64xi32>
  %v424 = "stablehlo.multiply"(%v422, %v423) : (tensor<4x64x64xi32>, tensor<4x64x64xi32>) -> tensor<4x64x64xi32>
  %v425 = "stablehlo.add"(%v421, %v424) : (tensor<4x64x64xi32>, tensor<4x64x64xi32>) -> tensor<4x64x64xi32>
  %v426 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<4x64x64xi32>
  %v427 = "stablehlo.constant"() <{value = dense<1> : tensor<4x64x64xi32>}> : () -> tensor<4x64x64xi32>
  %v428 = "stablehlo.multiply"(%v426, %v427) : (tensor<4x64x64xi32>, tensor<4x64x64xi32>) -> tensor<4x64x64xi32>
  %v429 = "stablehlo.add"(%v425, %v428) : (tensor<4x64x64xi32>, tensor<4x64x64xi32>) -> tensor<4x64x64xi32>
  %v430 = "stablehlo.gather"(%v210, %v429) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<4x64x64xi32>) -> tensor<4x64x64x4xf32>
  %v431 = "stablehlo.transpose"(%v430) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<4x64x64x4xf32>) -> tensor<4x4x64x64xf32>
  %v432 = "stablehlo.gather"(%v211, %v429) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<4x64x64xi32>) -> tensor<4x64x64xi1>
  %v433 = "stablehlo.reshape"(%v416) : (tensor<8x4x64x64xf32>) -> tensor<4x2x4x64x64xf32>
  %v434 = "stablehlo.slice"(%v433) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 4, 1, 4, 64, 64>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<4x2x4x64x64xf32>) -> tensor<4x1x4x64x64xf32>
  %v435 = "stablehlo.reshape"(%v434) : (tensor<4x1x4x64x64xf32>) -> tensor<4x4x64x64xf32>
  %v436 = "stablehlo.slice"(%v433) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 4, 2, 4, 64, 64>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<4x2x4x64x64xf32>) -> tensor<4x1x4x64x64xf32>
  %v437 = "stablehlo.reshape"(%v436) : (tensor<4x1x4x64x64xf32>) -> tensor<4x4x64x64xf32>
  %v438 = "stablehlo.dot_general"(%v437, %v431) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<4x4x64x64xf32>, tensor<4x4x64x64xf32>) -> tensor<4x4x64x64xf32>
  %v439 = "stablehlo.broadcast_in_dim"(%v432) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<4x64x64xi1>) -> tensor<4x4x64x64xi1>
  %v440 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<4x4x64x64xf32>}> : () -> tensor<4x4x64x64xf32>
  %v441 = "stablehlo.select"(%v439, %v438, %v440) : (tensor<4x4x64x64xi1>, tensor<4x4x64x64xf32>, tensor<4x4x64x64xf32>) -> tensor<4x4x64x64xf32>
  %v442 = "stablehlo.dot_general"(%v441, %v435) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<4x4x64x64xf32>, tensor<4x4x64x64xf32>) -> tensor<4x4x64x64xf32>
  %v443 = "stablehlo.broadcast_in_dim"(%v432) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<4x64x64xi1>) -> tensor<4x4x64x64xi1>
  %v444 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<4x4x64x64xf32>}> : () -> tensor<4x4x64x64xf32>
  %v445 = "stablehlo.select"(%v443, %v442, %v444) : (tensor<4x4x64x64xi1>, tensor<4x4x64x64xf32>, tensor<4x4x64x64xf32>) -> tensor<4x4x64x64xf32>
  %v446 = "stablehlo.negate"(%v445) : (tensor<4x4x64x64xf32>) -> tensor<4x4x64x64xf32>
  %v447 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<4x4x64x64xf32>}> : () -> tensor<4x4x64x64xf32>
  %v448 = "stablehlo.concatenate"(%v435, %v447) <{dimension = 3 : i64}> : (tensor<4x4x64x64xf32>, tensor<4x4x64x64xf32>) -> tensor<4x4x64x128xf32>
  %v449 = "stablehlo.concatenate"(%v446, %v437) <{dimension = 3 : i64}> : (tensor<4x4x64x64xf32>, tensor<4x4x64x64xf32>) -> tensor<4x4x64x128xf32>
  %v450 = "stablehlo.concatenate"(%v448, %v449) <{dimension = 2 : i64}> : (tensor<4x4x64x128xf32>, tensor<4x4x64x128xf32>) -> tensor<4x4x128x128xf32>
  %v451 = "stablehlo.constant"() <{value = dense<65536> : tensor<2x128x128xi32>}> : () -> tensor<2x128x128xi32>
  %v452 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<2x128x128xi32>
  %v453 = "stablehlo.constant"() <{value = dense<131328> : tensor<2x128x128xi32>}> : () -> tensor<2x128x128xi32>
  %v454 = "stablehlo.multiply"(%v452, %v453) : (tensor<2x128x128xi32>, tensor<2x128x128xi32>) -> tensor<2x128x128xi32>
  %v455 = "stablehlo.add"(%v451, %v454) : (tensor<2x128x128xi32>, tensor<2x128x128xi32>) -> tensor<2x128x128xi32>
  %v456 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<2x128x128xi32>
  %v457 = "stablehlo.constant"() <{value = dense<512> : tensor<2x128x128xi32>}> : () -> tensor<2x128x128xi32>
  %v458 = "stablehlo.multiply"(%v456, %v457) : (tensor<2x128x128xi32>, tensor<2x128x128xi32>) -> tensor<2x128x128xi32>
  %v459 = "stablehlo.add"(%v455, %v458) : (tensor<2x128x128xi32>, tensor<2x128x128xi32>) -> tensor<2x128x128xi32>
  %v460 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<2x128x128xi32>
  %v461 = "stablehlo.constant"() <{value = dense<1> : tensor<2x128x128xi32>}> : () -> tensor<2x128x128xi32>
  %v462 = "stablehlo.multiply"(%v460, %v461) : (tensor<2x128x128xi32>, tensor<2x128x128xi32>) -> tensor<2x128x128xi32>
  %v463 = "stablehlo.add"(%v459, %v462) : (tensor<2x128x128xi32>, tensor<2x128x128xi32>) -> tensor<2x128x128xi32>
  %v464 = "stablehlo.gather"(%v210, %v463) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<2x128x128xi32>) -> tensor<2x128x128x4xf32>
  %v465 = "stablehlo.transpose"(%v464) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<2x128x128x4xf32>) -> tensor<2x4x128x128xf32>
  %v466 = "stablehlo.gather"(%v211, %v463) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<2x128x128xi32>) -> tensor<2x128x128xi1>
  %v467 = "stablehlo.reshape"(%v450) : (tensor<4x4x128x128xf32>) -> tensor<2x2x4x128x128xf32>
  %v468 = "stablehlo.slice"(%v467) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 2, 1, 4, 128, 128>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<2x2x4x128x128xf32>) -> tensor<2x1x4x128x128xf32>
  %v469 = "stablehlo.reshape"(%v468) : (tensor<2x1x4x128x128xf32>) -> tensor<2x4x128x128xf32>
  %v470 = "stablehlo.slice"(%v467) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 2, 2, 4, 128, 128>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<2x2x4x128x128xf32>) -> tensor<2x1x4x128x128xf32>
  %v471 = "stablehlo.reshape"(%v470) : (tensor<2x1x4x128x128xf32>) -> tensor<2x4x128x128xf32>
  %v472 = "stablehlo.dot_general"(%v471, %v465) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<2x4x128x128xf32>, tensor<2x4x128x128xf32>) -> tensor<2x4x128x128xf32>
  %v473 = "stablehlo.broadcast_in_dim"(%v466) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<2x128x128xi1>) -> tensor<2x4x128x128xi1>
  %v474 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<2x4x128x128xf32>}> : () -> tensor<2x4x128x128xf32>
  %v475 = "stablehlo.select"(%v473, %v472, %v474) : (tensor<2x4x128x128xi1>, tensor<2x4x128x128xf32>, tensor<2x4x128x128xf32>) -> tensor<2x4x128x128xf32>
  %v476 = "stablehlo.dot_general"(%v475, %v469) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<2x4x128x128xf32>, tensor<2x4x128x128xf32>) -> tensor<2x4x128x128xf32>
  %v477 = "stablehlo.broadcast_in_dim"(%v466) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<2x128x128xi1>) -> tensor<2x4x128x128xi1>
  %v478 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<2x4x128x128xf32>}> : () -> tensor<2x4x128x128xf32>
  %v479 = "stablehlo.select"(%v477, %v476, %v478) : (tensor<2x4x128x128xi1>, tensor<2x4x128x128xf32>, tensor<2x4x128x128xf32>) -> tensor<2x4x128x128xf32>
  %v480 = "stablehlo.negate"(%v479) : (tensor<2x4x128x128xf32>) -> tensor<2x4x128x128xf32>
  %v481 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<2x4x128x128xf32>}> : () -> tensor<2x4x128x128xf32>
  %v482 = "stablehlo.concatenate"(%v469, %v481) <{dimension = 3 : i64}> : (tensor<2x4x128x128xf32>, tensor<2x4x128x128xf32>) -> tensor<2x4x128x256xf32>
  %v483 = "stablehlo.concatenate"(%v480, %v471) <{dimension = 3 : i64}> : (tensor<2x4x128x128xf32>, tensor<2x4x128x128xf32>) -> tensor<2x4x128x256xf32>
  %v484 = "stablehlo.concatenate"(%v482, %v483) <{dimension = 2 : i64}> : (tensor<2x4x128x256xf32>, tensor<2x4x128x256xf32>) -> tensor<2x4x256x256xf32>
  %v485 = "stablehlo.constant"() <{value = dense<131072> : tensor<1x256x256xi32>}> : () -> tensor<1x256x256xi32>
  %v486 = "stablehlo.iota"() <{iota_dimension = 0 : i64}> : () -> tensor<1x256x256xi32>
  %v487 = "stablehlo.constant"() <{value = dense<262656> : tensor<1x256x256xi32>}> : () -> tensor<1x256x256xi32>
  %v488 = "stablehlo.multiply"(%v486, %v487) : (tensor<1x256x256xi32>, tensor<1x256x256xi32>) -> tensor<1x256x256xi32>
  %v489 = "stablehlo.add"(%v485, %v488) : (tensor<1x256x256xi32>, tensor<1x256x256xi32>) -> tensor<1x256x256xi32>
  %v490 = "stablehlo.iota"() <{iota_dimension = 1 : i64}> : () -> tensor<1x256x256xi32>
  %v491 = "stablehlo.constant"() <{value = dense<512> : tensor<1x256x256xi32>}> : () -> tensor<1x256x256xi32>
  %v492 = "stablehlo.multiply"(%v490, %v491) : (tensor<1x256x256xi32>, tensor<1x256x256xi32>) -> tensor<1x256x256xi32>
  %v493 = "stablehlo.add"(%v489, %v492) : (tensor<1x256x256xi32>, tensor<1x256x256xi32>) -> tensor<1x256x256xi32>
  %v494 = "stablehlo.iota"() <{iota_dimension = 2 : i64}> : () -> tensor<1x256x256xi32>
  %v495 = "stablehlo.constant"() <{value = dense<1> : tensor<1x256x256xi32>}> : () -> tensor<1x256x256xi32>
  %v496 = "stablehlo.multiply"(%v494, %v495) : (tensor<1x256x256xi32>, tensor<1x256x256xi32>) -> tensor<1x256x256xi32>
  %v497 = "stablehlo.add"(%v493, %v496) : (tensor<1x256x256xi32>, tensor<1x256x256xi32>) -> tensor<1x256x256xi32>
  %v498 = "stablehlo.gather"(%v210, %v497) <{dimension_numbers = #stablehlo.gather<offset_dims = [3], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<262144x4xf32>, tensor<1x256x256xi32>) -> tensor<1x256x256x4xf32>
  %v499 = "stablehlo.transpose"(%v498) <{permutation = array<i64: 0, 3, 1, 2>}> : (tensor<1x256x256x4xf32>) -> tensor<1x4x256x256xf32>
  %v500 = "stablehlo.gather"(%v211, %v497) <{dimension_numbers = #stablehlo.gather<offset_dims = [], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 3>, slice_sizes = array<i64: 1>, indices_are_sorted = false}> : (tensor<262144xi1>, tensor<1x256x256xi32>) -> tensor<1x256x256xi1>
  %v501 = "stablehlo.reshape"(%v484) : (tensor<2x4x256x256xf32>) -> tensor<1x2x4x256x256xf32>
  %v502 = "stablehlo.slice"(%v501) <{start_indices = array<i64: 0, 0, 0, 0, 0>, limit_indices = array<i64: 1, 1, 4, 256, 256>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<1x2x4x256x256xf32>) -> tensor<1x1x4x256x256xf32>
  %v503 = "stablehlo.reshape"(%v502) : (tensor<1x1x4x256x256xf32>) -> tensor<1x4x256x256xf32>
  %v504 = "stablehlo.slice"(%v501) <{start_indices = array<i64: 0, 1, 0, 0, 0>, limit_indices = array<i64: 1, 2, 4, 256, 256>, strides = array<i64: 1, 1, 1, 1, 1>}> : (tensor<1x2x4x256x256xf32>) -> tensor<1x1x4x256x256xf32>
  %v505 = "stablehlo.reshape"(%v504) : (tensor<1x1x4x256x256xf32>) -> tensor<1x4x256x256xf32>
  %v506 = "stablehlo.dot_general"(%v505, %v499) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<1x4x256x256xf32>, tensor<1x4x256x256xf32>) -> tensor<1x4x256x256xf32>
  %v507 = "stablehlo.broadcast_in_dim"(%v500) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<1x256x256xi1>) -> tensor<1x4x256x256xi1>
  %v508 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<1x4x256x256xf32>}> : () -> tensor<1x4x256x256xf32>
  %v509 = "stablehlo.select"(%v507, %v506, %v508) : (tensor<1x4x256x256xi1>, tensor<1x4x256x256xf32>, tensor<1x4x256x256xf32>) -> tensor<1x4x256x256xf32>
  %v510 = "stablehlo.dot_general"(%v509, %v503) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [3], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<1x4x256x256xf32>, tensor<1x4x256x256xf32>) -> tensor<1x4x256x256xf32>
  %v511 = "stablehlo.broadcast_in_dim"(%v500) <{broadcast_dimensions = array<i64: 0, 2, 3>}> : (tensor<1x256x256xi1>) -> tensor<1x4x256x256xi1>
  %v512 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<1x4x256x256xf32>}> : () -> tensor<1x4x256x256xf32>
  %v513 = "stablehlo.select"(%v511, %v510, %v512) : (tensor<1x4x256x256xi1>, tensor<1x4x256x256xf32>, tensor<1x4x256x256xf32>) -> tensor<1x4x256x256xf32>
  %v514 = "stablehlo.negate"(%v513) : (tensor<1x4x256x256xf32>) -> tensor<1x4x256x256xf32>
  %v515 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<1x4x256x256xf32>}> : () -> tensor<1x4x256x256xf32>
  %v516 = "stablehlo.concatenate"(%v503, %v515) <{dimension = 3 : i64}> : (tensor<1x4x256x256xf32>, tensor<1x4x256x256xf32>) -> tensor<1x4x256x512xf32>
  %v517 = "stablehlo.concatenate"(%v514, %v505) <{dimension = 3 : i64}> : (tensor<1x4x256x256xf32>, tensor<1x4x256x256xf32>) -> tensor<1x4x256x512xf32>
  %v518 = "stablehlo.concatenate"(%v516, %v517) <{dimension = 2 : i64}> : (tensor<1x4x256x512xf32>, tensor<1x4x256x512xf32>) -> tensor<1x4x512x512xf32>
  %v519 = "stablehlo.reshape"(%v518) : (tensor<1x4x512x512xf32>) -> tensor<4x512x512xf32>
  %v520 = "stablehlo.slice"(%v519) <{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: 4, 512, 512>, strides = array<i64: 1, 1, 1>}> : (tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v521 = "stablehlo.slice"(%v520) <{start_indices = array<i64: 0, 0, 0>, limit_indices = array<i64: 4, 512, 512>, strides = array<i64: 1, 1, 1>}> : (tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v522 = "stablehlo.dot_general"(%v521, %v200) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<4x512x512xf32>, tensor<4x512x128xf32>) -> tensor<4x512x128xf32>
  %v523 = "stablehlo.transpose"(%v522) <{permutation = array<i64: 1, 0, 2>}> : (tensor<4x512x128xf32>) -> tensor<512x4x128xf32>
  %v524 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4xf32>}> : () -> tensor<512x4xf32>
  %v525 = "stablehlo.subtract"(%v523, %v523) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %i526 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v526 = "stablehlo.reduce"(%v525, %i526) <{dimensions = array<i64: 2>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<512x4x128xf32>, tensor<f32>) -> tensor<512x4xf32>
  %v527 = "stablehlo.add"(%v524, %v526) : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v528 = "stablehlo.compare"(%v527, %v524) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xi1>
  %v529 = "stablehlo.broadcast_in_dim"(%v528) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xi1>) -> tensor<512x4x128xi1>
  %v530 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4x128xf32>}> : () -> tensor<512x4x128xf32>
  %v531 = "stablehlo.select"(%v529, %v523, %v530) : (tensor<512x4x128xi1>, tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v532 = "stablehlo.not"(%v528) : (tensor<512x4xi1>) -> tensor<512x4xi1>
  %v533 = "stablehlo.transpose"(%v531) <{permutation = array<i64: 1, 0, 2>}> : (tensor<512x4x128xf32>) -> tensor<4x512x128xf32>
  %v534 = "stablehlo.or"(%v158, %v199) : (tensor<512x4xi1>, tensor<512x4xi1>) -> tensor<512x4xi1>
  %v535 = "stablehlo.or"(%v534, %v532) : (tensor<512x4xi1>, tensor<512x4xi1>) -> tensor<512x4xi1>
  %v536 = "stablehlo.convert"(%v535) : (tensor<512x4xi1>) -> tensor<512x4xf32>
  %v537 = "stablehlo.convert"(%v166) : (tensor<512x512xi1>) -> tensor<512x512xf32>
  %v538 = "stablehlo.dot_general"(%v537, %v536) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [], rhs_batching_dimensions = [], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [0]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<512x512xf32>, tensor<512x4xf32>) -> tensor<512x4xf32>
  %v539 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<512x4xf32>}> : () -> tensor<512x4xf32>
  %v540 = "stablehlo.compare"(%v538, %v539) <{comparison_direction = #stablehlo<comparison_direction GT>}> : (tensor<512x4xf32>, tensor<512x4xf32>) -> tensor<512x4xi1>
  %v541 = "stablehlo.dot_general"(%v92, %v186) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0, 1], rhs_batching_dimensions = [0, 1], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [3]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<512x4x128xf32>, tensor<512x4x128x128xf32>) -> tensor<512x4x128xf32>
  %v542 = "stablehlo.dot_general"(%v92, %v151) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [1], rhs_batching_dimensions = [1], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<4x512x512xf32>
  %v543 = "stablehlo.broadcast_in_dim"(%v166) <{broadcast_dimensions = array<i64: 1, 2>}> : (tensor<512x512xi1>) -> tensor<4x512x512xi1>
  %v544 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<4x512x512xf32>}> : () -> tensor<4x512x512xf32>
  %v545 = "stablehlo.select"(%v543, %v542, %v544) : (tensor<4x512x512xi1>, tensor<4x512x512xf32>, tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v546 = "stablehlo.multiply"(%v183, %v545) : (tensor<4x512x512xf32>, tensor<4x512x512xf32>) -> tensor<4x512x512xf32>
  %v547 = "stablehlo.dot_general"(%v546, %v533) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [0], lhs_contracting_dimensions = [2], rhs_contracting_dimensions = [1]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<4x512x512xf32>, tensor<4x512x128xf32>) -> tensor<4x512x128xf32>
  %v548 = "stablehlo.transpose"(%v547) <{permutation = array<i64: 1, 0, 2>}> : (tensor<4x512x128xf32>) -> tensor<512x4x128xf32>
  %v549 = "stablehlo.add"(%v541, %v548) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v550 = "stablehlo.constant"() <{value = dense<0xFF800000> : tensor<512x4x128xf32>}> : () -> tensor<512x4x128xf32>
  %v551 = "stablehlo.subtract"(%v550, %v550) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v552 = "stablehlo.broadcast_in_dim"(%v540) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<512x4xi1>) -> tensor<512x4x128xi1>
  %v553 = "stablehlo.select"(%v552, %v551, %v549) : (tensor<512x4x128xi1>, tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v554 = "stablehlo.slice"(%arg11) <{start_indices = array<i64: 1>, limit_indices = array<i64: 33>, strides = array<i64: 1>}> : (tensor<33xi32>) -> tensor<32xi32>
  %v555 = "stablehlo.constant"() <{value = dense<1> : tensor<32xi32>}> : () -> tensor<32xi32>
  %v556 = "stablehlo.subtract"(%v554, %v555) : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi32>
  %v557 = "stablehlo.gather"(%v176, %v556) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<512x4xf32>, tensor<32xi32>) -> tensor<32x4xf32>
  %v558 = "stablehlo.broadcast_in_dim"(%v557) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<32x4xf32>) -> tensor<32x4x128x128xf32>
  %v559 = "stablehlo.multiply"(%v78, %v558) : (tensor<32x4x128x128xf32>, tensor<32x4x128x128xf32>) -> tensor<32x4x128x128xf32>
  %v560 = "stablehlo.transpose"(%v183) <{permutation = array<i64: 1, 0, 2>}> : (tensor<4x512x512xf32>) -> tensor<512x4x512xf32>
  %v561 = "stablehlo.gather"(%v560, %v556) <{dimension_numbers = #stablehlo.gather<offset_dims = [1, 2], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4, 512>, indices_are_sorted = false}> : (tensor<512x4x512xf32>, tensor<32xi32>) -> tensor<32x4x512xf32>
  %v562 = "stablehlo.transpose"(%v151) <{permutation = array<i64: 1, 0, 2>}> : (tensor<512x4x128xf32>) -> tensor<4x512x128xf32>
  %v563 = "stablehlo.broadcast_in_dim"(%v562) <{broadcast_dimensions = array<i64: 1, 2, 3>}> : (tensor<4x512x128xf32>) -> tensor<32x4x512x128xf32>
  %v564 = "stablehlo.broadcast_in_dim"(%v561) <{broadcast_dimensions = array<i64: 0, 1, 2>}> : (tensor<32x4x512xf32>) -> tensor<32x4x512x128xf32>
  %v565 = "stablehlo.multiply"(%v563, %v564) : (tensor<32x4x512x128xf32>, tensor<32x4x512x128xf32>) -> tensor<32x4x512x128xf32>
  %v566 = "stablehlo.dot_general"(%v533, %v565) <{dot_dimension_numbers = #stablehlo.dot<lhs_batching_dimensions = [0], rhs_batching_dimensions = [1], lhs_contracting_dimensions = [1], rhs_contracting_dimensions = [2]>, precision_config = [#stablehlo<precision HIGHEST>, #stablehlo<precision HIGHEST>]}> : (tensor<4x512x128xf32>, tensor<32x4x512x128xf32>) -> tensor<4x128x32x128xf32>
  %v567 = "stablehlo.transpose"(%v566) <{permutation = array<i64: 2, 0, 1, 3>}> : (tensor<4x128x32x128xf32>) -> tensor<32x4x128x128xf32>
  %v568 = "stablehlo.add"(%v559, %v567) : (tensor<32x4x128x128xf32>, tensor<32x4x128x128xf32>) -> tensor<32x4x128x128xf32>
  %v569 = "stablehlo.gather"(%v540, %v556) <{dimension_numbers = #stablehlo.gather<offset_dims = [1], collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, slice_sizes = array<i64: 1, 4>, indices_are_sorted = false}> : (tensor<512x4xi1>, tensor<32xi32>) -> tensor<32x4xi1>
  %v570 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<32x4xf32>}> : () -> tensor<32x4xf32>
  %v571 = "stablehlo.subtract"(%v568, %v568) : (tensor<32x4x128x128xf32>, tensor<32x4x128x128xf32>) -> tensor<32x4x128x128xf32>
  %i572 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<f32>}> : () -> tensor<f32>
  %v572 = "stablehlo.reduce"(%v571, %i572) <{dimensions = array<i64: 2, 3>}> ({
  ^bb0(%a: tensor<f32>, %b: tensor<f32>):
    %c = "stablehlo.add"(%a, %b) : (tensor<f32>, tensor<f32>) -> tensor<f32>
    "stablehlo.return"(%c) : (tensor<f32>) -> ()
  }) : (tensor<32x4x128x128xf32>, tensor<f32>) -> tensor<32x4xf32>
  %v573 = "stablehlo.add"(%v570, %v572) : (tensor<32x4xf32>, tensor<32x4xf32>) -> tensor<32x4xf32>
  %v574 = "stablehlo.compare"(%v573, %v570) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<32x4xf32>, tensor<32x4xf32>) -> tensor<32x4xi1>
  %v575 = "stablehlo.broadcast_in_dim"(%v574) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<32x4xi1>) -> tensor<32x4x128x128xi1>
  %v576 = "stablehlo.constant"() <{value = dense<0.0e0> : tensor<32x4x128x128xf32>}> : () -> tensor<32x4x128x128xf32>
  %v577 = "stablehlo.select"(%v575, %v568, %v576) : (tensor<32x4x128x128xi1>, tensor<32x4x128x128xf32>, tensor<32x4x128x128xf32>) -> tensor<32x4x128x128xf32>
  %v578 = "stablehlo.not"(%v574) : (tensor<32x4xi1>) -> tensor<32x4xi1>
  %v579 = "stablehlo.or"(%v569, %v578) : (tensor<32x4xi1>, tensor<32x4xi1>) -> tensor<32x4xi1>
  %v580 = "stablehlo.constant"() <{value = dense<0xFF800000> : tensor<32x4x128x128xf32>}> : () -> tensor<32x4x128x128xf32>
  %v581 = "stablehlo.subtract"(%v580, %v580) : (tensor<32x4x128x128xf32>, tensor<32x4x128x128xf32>) -> tensor<32x4x128x128xf32>
  %v582 = "stablehlo.broadcast_in_dim"(%v579) <{broadcast_dimensions = array<i64: 0, 1>}> : (tensor<32x4xi1>) -> tensor<32x4x128x128xi1>
  %v583 = "stablehlo.select"(%v582, %v581, %v568) : (tensor<32x4x128x128xi1>, tensor<32x4x128x128xf32>, tensor<32x4x128x128xf32>) -> tensor<32x4x128x128xf32>
  %v584 = "stablehlo.bitcast_convert"(%v583) : (tensor<32x4x128x128xf32>) -> tensor<32x4x128x128xui32>
  %v585 = "stablehlo.constant"() <{value = dense<0> : tensor<32xi32>}> : () -> tensor<32xi32>
  %v586 = "stablehlo.constant"() <{value = dense<-1> : tensor<32xi32>}> : () -> tensor<32xi32>
  %v587 = "stablehlo.compare"(%arg9, %v585) <{comparison_direction = #stablehlo<comparison_direction EQ>}> : (tensor<32xi32>, tensor<32xi32>) -> tensor<32xi1>
  %v588 = "stablehlo.select"(%v587, %v586, %arg9) : (tensor<32xi1>, tensor<32xi32>, tensor<32xi32>) -> tensor<32xi32>
  %v589 = "stablehlo.scatter"(%arg4, %v588, %v584) <{scatter_dimension_numbers = #stablehlo.scatter<update_window_dims = [1, 2, 3], inserted_window_dims = [0], scatter_dims_to_operand_dims = [0], index_vector_dim = 1>, indices_are_sorted = false, unique_indices = false}> ({
  ^bb0(%a: tensor<ui32>, %b: tensor<ui32>):
    "stablehlo.return"(%b) : (tensor<ui32>) -> ()
  }) : (tensor<113x4x128x128xui32>, tensor<32xi32>, tensor<32x4x128x128xui32>) -> tensor<113x4x128x128xui32>
  %v590 = "stablehlo.constant"() <{value = dense<1.28e2> : tensor<512x4x128xf32>}> : () -> tensor<512x4x128xf32>
  %v591 = "stablehlo.sqrt"(%v590) : (tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v592 = "stablehlo.divide"(%v553, %v591) : (tensor<512x4x128xf32>, tensor<512x4x128xf32>) -> tensor<512x4x128xf32>
  %v593 = "stablehlo.reshape"(%v592) : (tensor<512x4x128xf32>) -> tensor<512x512xf32>
  %v594 = "stablehlo.convert"(%v593) : (tensor<512x512xf32>) -> tensor<512x512xbf16>
  "func.return"(%v30, %v589, %v594) : (tensor<32x3x1024xui16>, tensor<113x4x128x128xui32>, tensor<512x512xbf16>) -> ()
}
}
