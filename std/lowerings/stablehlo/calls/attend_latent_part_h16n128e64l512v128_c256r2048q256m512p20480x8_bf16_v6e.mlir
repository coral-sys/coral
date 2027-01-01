func.func private @attend_latent_part_h16n128e64l512v128_c256r2048q256m512p20480x8_bf16_v6e(%arg0: tensor<2048x16x192xbf16>, %arg1: tensor<4096x512xbf16>, %arg2: tensor<2560x128x2x640xui16>, %arg3: tensor<256x512xi32>, %arg4: tensor<256xi32>, %arg5: tensor<257xi32>, %arg6: tensor<i32>) -> (tensor<2048x16xf32>, tensor<2048x16xf32>, tensor<2048x16x128xf32>) {
  %0 = stablehlo.reshape %arg1 : (tensor<4096x512xbf16>) -> tensor<16x256x512xbf16>
  %1 = stablehlo.slice %arg0 [0:2048, 0:16, 0:128] : (tensor<2048x16x192xbf16>) -> tensor<2048x16x128xbf16>
  %2 = stablehlo.slice %0 [0:16, 0:128, 0:512] : (tensor<16x256x512xbf16>) -> tensor<16x128x512xbf16>
  %3 = stablehlo.dot_general %2, %1, batching_dims = [0] x [1], contracting_dims = [1] x [2], precision = [DEFAULT, DEFAULT] : (tensor<16x128x512xbf16>, tensor<2048x16x128xbf16>) -> tensor<16x512x2048xf32>
  %4 = stablehlo.transpose %3, dims = [2, 0, 1] : (tensor<16x512x2048xf32>) -> tensor<2048x16x512xf32>
  %5 = stablehlo.convert %4 : (tensor<2048x16x512xf32>) -> tensor<2048x16x512xbf16>
  %6 = stablehlo.slice %arg0 [0:2048, 0:16, 128:192] : (tensor<2048x16x192xbf16>) -> tensor<2048x16x64xbf16>
  %7 = stablehlo.concatenate %5, %6, dim = 2 : (tensor<2048x16x512xbf16>, tensor<2048x16x64xbf16>) -> tensor<2048x16x576xbf16>
  %c = stablehlo.constant dense<0> : tensor<i32>
  %8 = stablehlo.convert %c : (tensor<i32>) -> tensor<bf16>
  %9 = stablehlo.pad %7, %8, low = [0, 0, 0], high = [0, 0, 64], interior = [0, 0, 0] : (tensor<2048x16x576xbf16>, tensor<bf16>) -> tensor<2048x16x640xbf16>
  %10 = stablehlo.reshape %9 : (tensor<2048x16x640xbf16>) -> tensor<2048x8x2x640xbf16>
  %11 = stablehlo.iota dim = 0 : tensor<512xi32>
  %c_0 = stablehlo.constant dense<256> : tensor<i32>
  %12 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<512xi32>
  %13 = stablehlo.multiply %11, %12 : tensor<512xi32>
  %14 = stablehlo.broadcast_in_dim %arg4, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %15 = stablehlo.broadcast_in_dim %13, dims = [1] : (tensor<512xi32>) -> tensor<1x512xi32>
  %16 = stablehlo.broadcast_in_dim %15, dims = [0, 1] : (tensor<1x512xi32>) -> tensor<256x512xi32>
  %17 = stablehlo.broadcast_in_dim %14, dims = [0, 1] : (tensor<256x1xi32>) -> tensor<256x512xi32>
  %18 = stablehlo.compare LT, %16, %17, SIGNED : (tensor<256x512xi32>, tensor<256x512xi32>) -> tensor<256x512xi1>
  %c_1 = stablehlo.constant dense<2560> : tensor<i32>
  %19 = stablehlo.convert %c_1 : tensor<i32>
  %20 = stablehlo.broadcast_in_dim %19, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %21 = stablehlo.divide %arg3, %20 : tensor<256x512xi32>
  %22 = stablehlo.sign %arg3 : tensor<256x512xi32>
  %23 = stablehlo.sign %19 : tensor<i32>
  %24 = stablehlo.broadcast_in_dim %23, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %25 = stablehlo.compare NE, %22, %24, SIGNED : (tensor<256x512xi32>, tensor<256x512xi32>) -> tensor<256x512xi1>
  %26 = stablehlo.broadcast_in_dim %19, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %27 = stablehlo.remainder %arg3, %26 : tensor<256x512xi32>
  %c_2 = stablehlo.constant dense<0> : tensor<i32>
  %28 = stablehlo.broadcast_in_dim %c_2, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %29 = stablehlo.compare NE, %27, %28, SIGNED : (tensor<256x512xi32>, tensor<256x512xi32>) -> tensor<256x512xi1>
  %30 = stablehlo.and %25, %29 : tensor<256x512xi1>
  %c_3 = stablehlo.constant dense<1> : tensor<i32>
  %31 = stablehlo.broadcast_in_dim %c_3, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %32 = stablehlo.subtract %21, %31 : tensor<256x512xi32>
  %33 = stablehlo.select %30, %32, %21 : tensor<256x512xi1>, tensor<256x512xi32>
  %34 = stablehlo.broadcast_in_dim %arg6, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %35 = stablehlo.compare EQ, %33, %34, SIGNED : (tensor<256x512xi32>, tensor<256x512xi32>) -> tensor<256x512xi1>
  %36 = stablehlo.and %18, %35 : tensor<256x512xi1>
  %c_4 = stablehlo.constant dense<0> : tensor<i32>
  %c_5 = stablehlo.constant dense<1073741824> : tensor<i32>
  %37 = stablehlo.broadcast_in_dim %c_4, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %38 = stablehlo.broadcast_in_dim %c_5, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %39 = stablehlo.select %36, %37, %38 : tensor<256x512xi1>, tensor<256x512xi32>
  %c_6 = stablehlo.constant dense<16> : tensor<i32>
  %40 = stablehlo.broadcast_in_dim %c_6, dims = [] : (tensor<i32>) -> tensor<512xi32>
  %41 = stablehlo.shift_left %11, %40 : tensor<512xi32>
  %42 = stablehlo.convert %39 : tensor<256x512xi32>
  %43 = stablehlo.broadcast_in_dim %41, dims = [1] : (tensor<512xi32>) -> tensor<1x512xi32>
  %44 = stablehlo.broadcast_in_dim %43, dims = [0, 1] : (tensor<1x512xi32>) -> tensor<256x512xi32>
  %45 = stablehlo.or %42, %44 : tensor<256x512xi32>
  %c_7 = stablehlo.constant dense<2560> : tensor<i32>
  %46 = stablehlo.convert %c_7 : tensor<i32>
  %c_8 = stablehlo.constant dense<0> : tensor<i32>
  %47 = stablehlo.compare EQ, %46, %c_8, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %c_9 = stablehlo.constant dense<1> : tensor<i32>
  %48 = stablehlo.select %47, %c_9, %46 : tensor<i1>, tensor<i32>
  %49 = stablehlo.broadcast_in_dim %48, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %50 = stablehlo.remainder %arg3, %49 : tensor<256x512xi32>
  %c_10 = stablehlo.constant dense<0> : tensor<i32>
  %51 = stablehlo.broadcast_in_dim %c_10, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %52 = stablehlo.compare NE, %50, %51, SIGNED : (tensor<256x512xi32>, tensor<256x512xi32>) -> tensor<256x512xi1>
  %c_11 = stablehlo.constant dense<0> : tensor<i32>
  %53 = stablehlo.broadcast_in_dim %c_11, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %54 = stablehlo.compare LT, %50, %53, SIGNED : (tensor<256x512xi32>, tensor<256x512xi32>) -> tensor<256x512xi1>
  %c_12 = stablehlo.constant dense<0> : tensor<i32>
  %55 = stablehlo.compare LT, %48, %c_12, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %56 = stablehlo.broadcast_in_dim %55, dims = [] : (tensor<i1>) -> tensor<256x512xi1>
  %57 = stablehlo.compare NE, %54, %56, UNSIGNED : (tensor<256x512xi1>, tensor<256x512xi1>) -> tensor<256x512xi1>
  %58 = stablehlo.and %57, %52 : tensor<256x512xi1>
  %59 = stablehlo.broadcast_in_dim %48, dims = [] : (tensor<i32>) -> tensor<256x512xi32>
  %60 = stablehlo.add %50, %59 : tensor<256x512xi32>
  %61 = stablehlo.select %58, %60, %50 : tensor<256x512xi1>, tensor<256x512xi32>
  %62 = stablehlo.or %45, %61 : tensor<256x512xi32>
  %63 = "stablehlo.sort"(%62) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.compare LT, %arg7, %arg8, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %549 : tensor<i1>
  }) : (tensor<256x512xi32>) -> tensor<256x512xi32>
  %64 = stablehlo.convert %36 : (tensor<256x512xi1>) -> tensor<256x512xi32>
  %c_13 = stablehlo.constant dense<0> : tensor<i32>
  %65 = stablehlo.broadcast_in_dim %c_13, dims = [] : (tensor<i32>) -> tensor<i32>
  %66 = "stablehlo.reduce_window"(%64, %65) <{base_dilations = array<i64: 1, 1>, padding = dense<[[0, 0], [511, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 1, 512>, window_strides = array<i64: 1, 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<256x512xi32>, tensor<i32>) -> tensor<256x512xi32>
  %67 = stablehlo.convert %36 : (tensor<256x512xi1>) -> tensor<256x512xi32>
  %68 = stablehlo.subtract %66, %67 : tensor<256x512xi32>
  %69 = stablehlo.iota dim = 0 : tensor<2048xi32>
  %70 = stablehlo.slice %arg5 [1:257] : (tensor<257xi32>) -> tensor<256xi32>
  %71 = stablehlo.broadcast_in_dim %70, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %72 = stablehlo.broadcast_in_dim %69, dims = [1] : (tensor<2048xi32>) -> tensor<1x2048xi32>
  %73 = stablehlo.broadcast_in_dim %71, dims = [0, 1] : (tensor<256x1xi32>) -> tensor<256x2048xi32>
  %74 = stablehlo.broadcast_in_dim %72, dims = [0, 1] : (tensor<1x2048xi32>) -> tensor<256x2048xi32>
  %75 = stablehlo.compare LE, %73, %74, SIGNED : (tensor<256x2048xi32>, tensor<256x2048xi32>) -> tensor<256x2048xi1>
  %76 = stablehlo.convert %75 : (tensor<256x2048xi1>) -> tensor<256x2048xi32>
  %c_14 = stablehlo.constant dense<0> : tensor<i32>
  %77 = stablehlo.reduce(%76 init: %c_14) applies stablehlo.add across dimensions = [0] : (tensor<256x2048xi32>, tensor<i32>) -> tensor<2048xi32>
  %c_15 = stablehlo.constant dense<255> : tensor<i32>
  %78 = stablehlo.broadcast_in_dim %c_15, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %79 = stablehlo.minimum %77, %78 : tensor<2048xi32>
  %c_16 = stablehlo.constant dense<0> : tensor<i32>
  %80 = stablehlo.broadcast_in_dim %c_16, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %81 = stablehlo.compare LT, %79, %80, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_17 = stablehlo.constant dense<256> : tensor<i32>
  %82 = stablehlo.broadcast_in_dim %c_17, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %83 = stablehlo.add %79, %82 : tensor<2048xi32>
  %84 = stablehlo.select %81, %83, %79 : tensor<2048xi1>, tensor<2048xi32>
  %85 = stablehlo.broadcast_in_dim %84, dims = [0] : (tensor<2048xi32>) -> tensor<2048x1xi32>
  %86 = "stablehlo.gather"(%arg4, %85) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<2048x1xi32>) -> tensor<2048xi32>
  %c_18 = stablehlo.constant dense<1> : tensor<i32>
  %87 = stablehlo.broadcast_in_dim %c_18, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %88 = stablehlo.add %79, %87 : tensor<2048xi32>
  %c_19 = stablehlo.constant dense<0> : tensor<i32>
  %89 = stablehlo.broadcast_in_dim %c_19, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %90 = stablehlo.compare LT, %88, %89, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_20 = stablehlo.constant dense<257> : tensor<i32>
  %91 = stablehlo.broadcast_in_dim %c_20, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %92 = stablehlo.add %88, %91 : tensor<2048xi32>
  %93 = stablehlo.select %90, %92, %88 : tensor<2048xi1>, tensor<2048xi32>
  %94 = stablehlo.broadcast_in_dim %93, dims = [0] : (tensor<2048xi32>) -> tensor<2048x1xi32>
  %95 = "stablehlo.gather"(%arg5, %94) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<257xi32>, tensor<2048x1xi32>) -> tensor<2048xi32>
  %96 = stablehlo.subtract %86, %95 : tensor<2048xi32>
  %97 = stablehlo.add %96, %69 : tensor<2048xi32>
  %c_21 = stablehlo.constant dense<256> : tensor<i32>
  %98 = stablehlo.convert %c_21 : tensor<i32>
  %99 = stablehlo.broadcast_in_dim %98, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %100 = stablehlo.divide %97, %99 : tensor<2048xi32>
  %101 = stablehlo.sign %97 : tensor<2048xi32>
  %102 = stablehlo.sign %98 : tensor<i32>
  %103 = stablehlo.broadcast_in_dim %102, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %104 = stablehlo.compare NE, %101, %103, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %105 = stablehlo.broadcast_in_dim %98, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %106 = stablehlo.remainder %97, %105 : tensor<2048xi32>
  %c_22 = stablehlo.constant dense<0> : tensor<i32>
  %107 = stablehlo.broadcast_in_dim %c_22, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %108 = stablehlo.compare NE, %106, %107, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %109 = stablehlo.and %104, %108 : tensor<2048xi1>
  %c_23 = stablehlo.constant dense<1> : tensor<i32>
  %110 = stablehlo.broadcast_in_dim %c_23, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %111 = stablehlo.subtract %100, %110 : tensor<2048xi32>
  %112 = stablehlo.select %109, %111, %100 : tensor<2048xi1>, tensor<2048xi32>
  %c_24 = stablehlo.constant dense<0> : tensor<i32>
  %c_25 = stablehlo.constant dense<511> : tensor<i32>
  %113 = stablehlo.convert %c_24 : tensor<i32>
  %114 = stablehlo.broadcast_in_dim %113, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %115 = stablehlo.maximum %114, %112 : tensor<2048xi32>
  %116 = stablehlo.convert %c_25 : tensor<i32>
  %117 = stablehlo.broadcast_in_dim %116, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %118 = stablehlo.minimum %117, %115 : tensor<2048xi32>
  %119 = stablehlo.slice %arg5 [256:257] : (tensor<257xi32>) -> tensor<1xi32>
  %120 = stablehlo.reshape %119 : (tensor<1xi32>) -> tensor<i32>
  %121 = stablehlo.broadcast_in_dim %120, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %122 = stablehlo.compare LT, %69, %121, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_26 = stablehlo.constant dense<0> : tensor<i32>
  %123 = stablehlo.broadcast_in_dim %c_26, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %124 = stablehlo.compare LT, %79, %123, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_27 = stablehlo.constant dense<256> : tensor<i32>
  %125 = stablehlo.broadcast_in_dim %c_27, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %126 = stablehlo.add %79, %125 : tensor<2048xi32>
  %127 = stablehlo.select %124, %126, %79 : tensor<2048xi1>, tensor<2048xi32>
  %c_28 = stablehlo.constant dense<0> : tensor<i32>
  %128 = stablehlo.broadcast_in_dim %c_28, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %129 = stablehlo.compare LT, %118, %128, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_29 = stablehlo.constant dense<512> : tensor<i32>
  %130 = stablehlo.broadcast_in_dim %c_29, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %131 = stablehlo.add %118, %130 : tensor<2048xi32>
  %132 = stablehlo.select %129, %131, %118 : tensor<2048xi1>, tensor<2048xi32>
  %133 = stablehlo.broadcast_in_dim %127, dims = [0] : (tensor<2048xi32>) -> tensor<2048x1xi32>
  %134 = stablehlo.broadcast_in_dim %132, dims = [0] : (tensor<2048xi32>) -> tensor<2048x1xi32>
  %135 = stablehlo.concatenate %133, %134, dim = 1 : (tensor<2048x1xi32>, tensor<2048x1xi32>) -> tensor<2048x2xi32>
  %136 = "stablehlo.gather"(%68, %135) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<256x512xi32>, tensor<2048x2xi32>) -> tensor<2048xi32>
  %c_30 = stablehlo.constant dense<256> : tensor<i32>
  %137 = stablehlo.broadcast_in_dim %c_30, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %138 = stablehlo.multiply %136, %137 : tensor<2048xi32>
  %c_31 = stablehlo.constant dense<0> : tensor<i32>
  %139 = stablehlo.broadcast_in_dim %c_31, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %140 = stablehlo.compare LT, %79, %139, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_32 = stablehlo.constant dense<256> : tensor<i32>
  %141 = stablehlo.broadcast_in_dim %c_32, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %142 = stablehlo.add %79, %141 : tensor<2048xi32>
  %143 = stablehlo.select %140, %142, %79 : tensor<2048xi1>, tensor<2048xi32>
  %c_33 = stablehlo.constant dense<0> : tensor<i32>
  %144 = stablehlo.broadcast_in_dim %c_33, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %145 = stablehlo.compare LT, %118, %144, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_34 = stablehlo.constant dense<512> : tensor<i32>
  %146 = stablehlo.broadcast_in_dim %c_34, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %147 = stablehlo.add %118, %146 : tensor<2048xi32>
  %148 = stablehlo.select %145, %147, %118 : tensor<2048xi1>, tensor<2048xi32>
  %149 = stablehlo.broadcast_in_dim %143, dims = [0] : (tensor<2048xi32>) -> tensor<2048x1xi32>
  %150 = stablehlo.broadcast_in_dim %148, dims = [0] : (tensor<2048xi32>) -> tensor<2048x1xi32>
  %151 = stablehlo.concatenate %149, %150, dim = 1 : (tensor<2048x1xi32>, tensor<2048x1xi32>) -> tensor<2048x2xi32>
  %152 = "stablehlo.gather"(%36, %151) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<256x512xi1>, tensor<2048x2xi32>) -> tensor<2048xi1>
  %c_35 = stablehlo.constant dense<256> : tensor<i32>
  %153 = stablehlo.convert %c_35 : tensor<i32>
  %c_36 = stablehlo.constant dense<0> : tensor<i32>
  %154 = stablehlo.compare EQ, %153, %c_36, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %c_37 = stablehlo.constant dense<1> : tensor<i32>
  %155 = stablehlo.select %154, %c_37, %153 : tensor<i1>, tensor<i32>
  %156 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %157 = stablehlo.remainder %97, %156 : tensor<2048xi32>
  %c_38 = stablehlo.constant dense<0> : tensor<i32>
  %158 = stablehlo.broadcast_in_dim %c_38, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %159 = stablehlo.compare NE, %157, %158, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_39 = stablehlo.constant dense<0> : tensor<i32>
  %160 = stablehlo.broadcast_in_dim %c_39, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %161 = stablehlo.compare LT, %157, %160, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %c_40 = stablehlo.constant dense<0> : tensor<i32>
  %162 = stablehlo.compare LT, %155, %c_40, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %163 = stablehlo.broadcast_in_dim %162, dims = [] : (tensor<i1>) -> tensor<2048xi1>
  %164 = stablehlo.compare NE, %161, %163, UNSIGNED : (tensor<2048xi1>, tensor<2048xi1>) -> tensor<2048xi1>
  %165 = stablehlo.and %164, %159 : tensor<2048xi1>
  %166 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %167 = stablehlo.add %157, %166 : tensor<2048xi32>
  %168 = stablehlo.select %165, %167, %157 : tensor<2048xi1>, tensor<2048xi32>
  %c_41 = stablehlo.constant dense<1> : tensor<i32>
  %169 = stablehlo.broadcast_in_dim %c_41, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %170 = stablehlo.add %168, %169 : tensor<2048xi32>
  %c_42 = stablehlo.constant dense<0> : tensor<i32>
  %171 = stablehlo.convert %c_42 : tensor<i32>
  %172 = stablehlo.broadcast_in_dim %171, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %173 = stablehlo.select %152, %170, %172 : tensor<2048xi1>, tensor<2048xi32>
  %174 = stablehlo.add %138, %173 : tensor<2048xi32>
  %c_43 = stablehlo.constant dense<0> : tensor<i32>
  %175 = stablehlo.convert %c_43 : tensor<i32>
  %176 = stablehlo.broadcast_in_dim %175, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %177 = stablehlo.select %122, %174, %176 : tensor<2048xi1>, tensor<2048xi32>
  %178 = stablehlo.slice %arg5 [1:257] : (tensor<257xi32>) -> tensor<256xi32>
  %179 = stablehlo.slice %arg5 [0:256] : (tensor<257xi32>) -> tensor<256xi32>
  %180 = stablehlo.subtract %178, %179 : tensor<256xi32>
  %c_44 = stablehlo.constant dense<1> : tensor<i32>
  %181 = stablehlo.broadcast_in_dim %c_44, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %182 = stablehlo.compare EQ, %180, %181, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_45 = stablehlo.constant dense<1> : tensor<i32>
  %183 = stablehlo.broadcast_in_dim %c_45, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %184 = stablehlo.compare GT, %180, %183, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %185 = stablehlo.slice %arg5 [1:257] : (tensor<257xi32>) -> tensor<256xi32>
  %186 = stablehlo.slice %arg5 [0:256] : (tensor<257xi32>) -> tensor<256xi32>
  %187 = stablehlo.subtract %185, %186 : tensor<256xi32>
  %c_46 = stablehlo.constant dense<0> : tensor<i32>
  %188 = stablehlo.convert %c_46 : tensor<i32>
  %189 = stablehlo.broadcast_in_dim %188, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %190 = stablehlo.select %182, %187, %189 : tensor<256xi1>, tensor<256xi32>
  %191 = stablehlo.negate %190 : tensor<256xi32>
  %c_47 = stablehlo.constant dense<1> : tensor<i32>
  %192 = stablehlo.convert %c_47 : tensor<i32>
  %193 = stablehlo.broadcast_in_dim %192, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %194 = stablehlo.divide %191, %193 : tensor<256xi32>
  %195 = stablehlo.sign %191 : tensor<256xi32>
  %196 = stablehlo.sign %192 : tensor<i32>
  %197 = stablehlo.broadcast_in_dim %196, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %198 = stablehlo.compare NE, %195, %197, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %199 = stablehlo.broadcast_in_dim %192, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %200 = stablehlo.remainder %191, %199 : tensor<256xi32>
  %c_48 = stablehlo.constant dense<0> : tensor<i32>
  %201 = stablehlo.broadcast_in_dim %c_48, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %202 = stablehlo.compare NE, %200, %201, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %203 = stablehlo.and %198, %202 : tensor<256xi1>
  %c_49 = stablehlo.constant dense<1> : tensor<i32>
  %204 = stablehlo.broadcast_in_dim %c_49, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %205 = stablehlo.subtract %194, %204 : tensor<256xi32>
  %206 = stablehlo.select %203, %205, %194 : tensor<256xi1>, tensor<256xi32>
  %207 = stablehlo.negate %206 : tensor<256xi32>
  %c_50 = stablehlo.constant dense<0> : tensor<i32>
  %208 = stablehlo.broadcast_in_dim %c_50, dims = [] : (tensor<i32>) -> tensor<i32>
  %209 = "stablehlo.reduce_window"(%207, %208) <{base_dilations = array<i64: 1>, padding = dense<[[255, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 256>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<256xi32>, tensor<i32>) -> tensor<256xi32>
  %210 = stablehlo.iota dim = 0 : tensor<256xi32>
  %211 = stablehlo.broadcast_in_dim %209, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %212 = stablehlo.broadcast_in_dim %210, dims = [1] : (tensor<256xi32>) -> tensor<1x256xi32>
  %213 = stablehlo.broadcast_in_dim %211, dims = [0, 1] : (tensor<256x1xi32>) -> tensor<256x256xi32>
  %214 = stablehlo.broadcast_in_dim %212, dims = [0, 1] : (tensor<1x256xi32>) -> tensor<256x256xi32>
  %215 = stablehlo.compare LE, %213, %214, SIGNED : (tensor<256x256xi32>, tensor<256x256xi32>) -> tensor<256x256xi1>
  %216 = stablehlo.convert %215 : (tensor<256x256xi1>) -> tensor<256x256xi32>
  %c_51 = stablehlo.constant dense<0> : tensor<i32>
  %217 = stablehlo.reduce(%216 init: %c_51) applies stablehlo.add across dimensions = [0] : (tensor<256x256xi32>, tensor<i32>) -> tensor<256xi32>
  %c_52 = stablehlo.constant dense<255> : tensor<i32>
  %218 = stablehlo.broadcast_in_dim %c_52, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %219 = stablehlo.minimum %217, %218 : tensor<256xi32>
  %c_53 = stablehlo.constant dense<0> : tensor<i32>
  %220 = stablehlo.broadcast_in_dim %c_53, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %221 = stablehlo.compare LT, %219, %220, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_54 = stablehlo.constant dense<257> : tensor<i32>
  %222 = stablehlo.broadcast_in_dim %c_54, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %223 = stablehlo.add %219, %222 : tensor<256xi32>
  %224 = stablehlo.select %221, %223, %219 : tensor<256xi1>, tensor<256xi32>
  %225 = stablehlo.broadcast_in_dim %224, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %226 = "stablehlo.gather"(%arg5, %225) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<257xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %c_55 = stablehlo.constant dense<0> : tensor<i32>
  %227 = stablehlo.broadcast_in_dim %c_55, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %228 = stablehlo.compare LT, %219, %227, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_56 = stablehlo.constant dense<256> : tensor<i32>
  %229 = stablehlo.broadcast_in_dim %c_56, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %230 = stablehlo.add %219, %229 : tensor<256xi32>
  %231 = stablehlo.select %228, %230, %219 : tensor<256xi1>, tensor<256xi32>
  %232 = stablehlo.broadcast_in_dim %231, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %233 = "stablehlo.gather"(%209, %232) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %234 = stablehlo.subtract %210, %233 : tensor<256xi32>
  %c_57 = stablehlo.constant dense<0> : tensor<i32>
  %235 = stablehlo.broadcast_in_dim %c_57, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %236 = stablehlo.compare LT, %219, %235, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_58 = stablehlo.constant dense<256> : tensor<i32>
  %237 = stablehlo.broadcast_in_dim %c_58, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %238 = stablehlo.add %219, %237 : tensor<256xi32>
  %239 = stablehlo.select %236, %238, %219 : tensor<256xi1>, tensor<256xi32>
  %240 = stablehlo.broadcast_in_dim %239, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %241 = "stablehlo.gather"(%207, %240) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %242 = stablehlo.add %234, %241 : tensor<256xi32>
  %c_59 = stablehlo.constant dense<1> : tensor<i32>
  %243 = stablehlo.broadcast_in_dim %c_59, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %244 = stablehlo.multiply %242, %243 : tensor<256xi32>
  %245 = stablehlo.add %226, %244 : tensor<256xi32>
  %c_60 = stablehlo.constant dense<1> : tensor<i32>
  %246 = stablehlo.broadcast_in_dim %c_60, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %247 = stablehlo.add %219, %246 : tensor<256xi32>
  %c_61 = stablehlo.constant dense<0> : tensor<i32>
  %248 = stablehlo.broadcast_in_dim %c_61, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %249 = stablehlo.compare LT, %247, %248, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_62 = stablehlo.constant dense<257> : tensor<i32>
  %250 = stablehlo.broadcast_in_dim %c_62, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %251 = stablehlo.add %247, %250 : tensor<256xi32>
  %252 = stablehlo.select %249, %251, %247 : tensor<256xi1>, tensor<256xi32>
  %253 = stablehlo.broadcast_in_dim %252, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %254 = "stablehlo.gather"(%arg5, %253) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<257xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %255 = stablehlo.subtract %254, %245 : tensor<256xi32>
  %c_63 = stablehlo.constant dense<0> : tensor<i32>
  %c_64 = stablehlo.constant dense<1> : tensor<i32>
  %256 = stablehlo.convert %c_63 : tensor<i32>
  %257 = stablehlo.broadcast_in_dim %256, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %258 = stablehlo.maximum %257, %255 : tensor<256xi32>
  %259 = stablehlo.convert %c_64 : tensor<i32>
  %260 = stablehlo.broadcast_in_dim %259, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %261 = stablehlo.minimum %260, %258 : tensor<256xi32>
  %262 = stablehlo.slice %209 [255:256] : (tensor<256xi32>) -> tensor<1xi32>
  %263 = stablehlo.reshape %262 : (tensor<1xi32>) -> tensor<i32>
  %264 = stablehlo.broadcast_in_dim %263, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %265 = stablehlo.compare LT, %210, %264, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %266 = stablehlo.add %245, %261 : tensor<256xi32>
  %c_65 = stablehlo.constant dense<1> : tensor<i32>
  %267 = stablehlo.broadcast_in_dim %c_65, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %268 = stablehlo.subtract %266, %267 : tensor<256xi32>
  %c_66 = stablehlo.constant dense<0> : tensor<i32>
  %c_67 = stablehlo.constant dense<2047> : tensor<i32>
  %269 = stablehlo.convert %c_66 : tensor<i32>
  %270 = stablehlo.broadcast_in_dim %269, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %271 = stablehlo.maximum %270, %268 : tensor<256xi32>
  %272 = stablehlo.convert %c_67 : tensor<i32>
  %273 = stablehlo.broadcast_in_dim %272, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %274 = stablehlo.minimum %273, %271 : tensor<256xi32>
  %c_68 = stablehlo.constant dense<0> : tensor<i32>
  %275 = stablehlo.broadcast_in_dim %c_68, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %276 = stablehlo.compare LT, %274, %275, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_69 = stablehlo.constant dense<2048> : tensor<i32>
  %277 = stablehlo.broadcast_in_dim %c_69, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %278 = stablehlo.add %274, %277 : tensor<256xi32>
  %279 = stablehlo.select %276, %278, %274 : tensor<256xi1>, tensor<256xi32>
  %280 = stablehlo.broadcast_in_dim %279, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %281 = "stablehlo.gather"(%177, %280) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<2048xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %c_70 = stablehlo.constant dense<0> : tensor<i32>
  %282 = stablehlo.convert %c_70 : tensor<i32>
  %283 = stablehlo.broadcast_in_dim %282, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %284 = stablehlo.select %265, %281, %283 : tensor<256xi1>, tensor<256xi32>
  %c_71 = stablehlo.constant dense<0> : tensor<i32>
  %285 = stablehlo.broadcast_in_dim %c_71, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %286 = stablehlo.compare EQ, %284, %285, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %287 = stablehlo.iota dim = 0 : tensor<256xi32>
  %288:2 = "stablehlo.sort"(%286, %287) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%arg7: tensor<i1>, %arg8: tensor<i1>, %arg9: tensor<i32>, %arg10: tensor<i32>):
    %549 = stablehlo.compare LT, %arg7, %arg8, UNSIGNED : (tensor<i1>, tensor<i1>) -> tensor<i1>
    stablehlo.return %549 : tensor<i1>
  }) : (tensor<256xi1>, tensor<256xi32>) -> (tensor<256xi1>, tensor<256xi32>)
  %289 = stablehlo.negate %284 : tensor<256xi32>
  %c_72 = stablehlo.constant dense<1024> : tensor<i32>
  %290 = stablehlo.convert %c_72 : tensor<i32>
  %291 = stablehlo.broadcast_in_dim %290, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %292 = stablehlo.divide %289, %291 : tensor<256xi32>
  %293 = stablehlo.sign %289 : tensor<256xi32>
  %294 = stablehlo.sign %290 : tensor<i32>
  %295 = stablehlo.broadcast_in_dim %294, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %296 = stablehlo.compare NE, %293, %295, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %297 = stablehlo.broadcast_in_dim %290, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %298 = stablehlo.remainder %289, %297 : tensor<256xi32>
  %c_73 = stablehlo.constant dense<0> : tensor<i32>
  %299 = stablehlo.broadcast_in_dim %c_73, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %300 = stablehlo.compare NE, %298, %299, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %301 = stablehlo.and %296, %300 : tensor<256xi1>
  %c_74 = stablehlo.constant dense<1> : tensor<i32>
  %302 = stablehlo.broadcast_in_dim %c_74, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %303 = stablehlo.subtract %292, %302 : tensor<256xi32>
  %304 = stablehlo.select %301, %303, %292 : tensor<256xi1>, tensor<256xi32>
  %c_75 = stablehlo.constant dense<0> : tensor<i32>
  %305 = stablehlo.broadcast_in_dim %c_75, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %306 = stablehlo.compare LT, %288#1, %305, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_76 = stablehlo.constant dense<256> : tensor<i32>
  %307 = stablehlo.broadcast_in_dim %c_76, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %308 = stablehlo.add %288#1, %307 : tensor<256xi32>
  %309 = stablehlo.select %306, %308, %288#1 : tensor<256xi1>, tensor<256xi32>
  %310 = stablehlo.broadcast_in_dim %309, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %311 = "stablehlo.gather"(%304, %310) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %312 = stablehlo.negate %311 : tensor<256xi32>
  %c_77 = stablehlo.constant dense<0> : tensor<i32>
  %313 = stablehlo.broadcast_in_dim %c_77, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %314 = stablehlo.compare LT, %219, %313, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_78 = stablehlo.constant dense<256> : tensor<i32>
  %315 = stablehlo.broadcast_in_dim %c_78, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %316 = stablehlo.add %219, %315 : tensor<256xi32>
  %317 = stablehlo.select %314, %316, %219 : tensor<256xi1>, tensor<256xi32>
  %318 = stablehlo.broadcast_in_dim %317, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %319 = "stablehlo.gather"(%arg4, %318) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %c_79 = stablehlo.constant dense<1> : tensor<i32>
  %320 = stablehlo.broadcast_in_dim %c_79, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %321 = stablehlo.add %219, %320 : tensor<256xi32>
  %c_80 = stablehlo.constant dense<0> : tensor<i32>
  %322 = stablehlo.broadcast_in_dim %c_80, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %323 = stablehlo.compare LT, %321, %322, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_81 = stablehlo.constant dense<257> : tensor<i32>
  %324 = stablehlo.broadcast_in_dim %c_81, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %325 = stablehlo.add %321, %324 : tensor<256xi32>
  %326 = stablehlo.select %323, %325, %321 : tensor<256xi1>, tensor<256xi32>
  %327 = stablehlo.broadcast_in_dim %326, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %328 = "stablehlo.gather"(%arg5, %327) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<257xi32>, tensor<256x1xi32>) -> tensor<256xi32>
  %329 = stablehlo.subtract %319, %328 : tensor<256xi32>
  %330 = stablehlo.add %329, %245 : tensor<256xi32>
  %331 = stablehlo.broadcast_in_dim %219, dims = [1] : (tensor<256xi32>) -> tensor<1x256xi32>
  %332 = stablehlo.broadcast_in_dim %245, dims = [1] : (tensor<256xi32>) -> tensor<1x256xi32>
  %333 = stablehlo.broadcast_in_dim %261, dims = [1] : (tensor<256xi32>) -> tensor<1x256xi32>
  %334 = stablehlo.broadcast_in_dim %284, dims = [1] : (tensor<256xi32>) -> tensor<1x256xi32>
  %335 = stablehlo.broadcast_in_dim %330, dims = [1] : (tensor<256xi32>) -> tensor<1x256xi32>
  %336 = stablehlo.concatenate %331, %332, %333, %334, %335, dim = 0 : (tensor<1x256xi32>, tensor<1x256xi32>, tensor<1x256xi32>, tensor<1x256xi32>, tensor<1x256xi32>) -> tensor<5x256xi32>
  %c_82 = stablehlo.constant dense<0> : tensor<i32>
  %337 = stablehlo.broadcast_in_dim %c_82, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %338 = stablehlo.compare LT, %288#1, %337, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %c_83 = stablehlo.constant dense<256> : tensor<i32>
  %339 = stablehlo.broadcast_in_dim %c_83, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %340 = stablehlo.add %288#1, %339 : tensor<256xi32>
  %341 = stablehlo.select %338, %340, %288#1 : tensor<256xi1>, tensor<256xi32>
  %342 = stablehlo.broadcast_in_dim %341, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %343 = "stablehlo.gather"(%336, %342) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 5, 1>}> : (tensor<5x256xi32>, tensor<256x1xi32>) -> tensor<5x256xi32>
  %c_84 = stablehlo.constant dense<0> : tensor<i32>
  %344 = stablehlo.broadcast_in_dim %c_84, dims = [] : (tensor<i32>) -> tensor<i32>
  %345 = "stablehlo.reduce_window"(%312, %344) <{base_dilations = array<i64: 1>, padding = dense<[[255, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 256>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<256xi32>, tensor<i32>) -> tensor<256xi32>
  %346 = stablehlo.subtract %345, %312 : tensor<256xi32>
  %347 = stablehlo.broadcast_in_dim %346, dims = [1] : (tensor<256xi32>) -> tensor<1x256xi32>
  %348 = stablehlo.concatenate %343, %347, dim = 0 : (tensor<5x256xi32>, tensor<1x256xi32>) -> tensor<6x256xi32>
  %c_85 = stablehlo.constant dense<0> : tensor<i32>
  %349 = stablehlo.broadcast_in_dim %c_85, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %350 = stablehlo.compare GT, %284, %349, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %351 = stablehlo.convert %350 : (tensor<256xi1>) -> tensor<256xi32>
  %c_86 = stablehlo.constant dense<0> : tensor<i32>
  %352 = stablehlo.reduce(%351 init: %c_86) applies stablehlo.add across dimensions = [0] : (tensor<256xi32>, tensor<i32>) -> tensor<i32>
  %353 = stablehlo.reshape %63 : (tensor<256x512xi32>) -> tensor<131072xi32>
  %354:2 = stablehlo.custom_call @tpu_custom_call(%352, %353, %348, %10, %arg2) {backend_config = "{\22custom_call_config\22: {\22body\22: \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EDAwEDAwEDAwELBwEbA0cNOgQ+BEIERgRKBA4EAwMBAwMBAwMBAwMBAwMBAwMBCwcBGwNJDQcCBFIEVgRaBA4EMwUBPwdeBE4EIgQDAwEPAwUDAwEPAwUTBgEDAQcFYgRmBAMDAUEDBQMDAQ8DBRMGAQMBBwVuBHIEAwMBAwMBDQcBBQMBBXYEegQDAwFRAwUDAwEPAwUTBgEDAQcFggSGBAMDAQMDAQkHAQUDAQWKBI4EAwMBDQMBAwMBAwMBBQcBEQMDBZYEmgQDAwEJAwEHBgEDAQeeBKIElgQVBgEDAQWSBKYEAwMBAwMBBQcBCwMDBaoErgQDAwEDAwEFBwEHAwMFqgS2BAMDAQMDAQUHAQcDAwWmBL4EHQYBAwMFugTCBBEGAQMDBcYEsgQJBwEFAwEFqgSmBAcGAQMBB8oEzgSqBAMDAR8DAQkHAQUDAQV+BNYEAwMBCQMBDQcBBQMBBdoE3gQDAwEfAwEpBgEDAQXiBOYEAwMBAwMBBQcBFwMDBeIE7gQPBgEDAQPyBAMDAQMDAQUHAQcDAwXiBPoEDwYBAwED/gQNBwEFAwEF9gQCBQMDAQMDAQUHARcDAwXmBAoFDwYBAwEDDgUDAwEDAwEFBwEHAwMF5gQWBQ8GAQMBAxoFDQcBBQMBBRIFHgUFBwELAwMFBgUiBRUGAQMBBeIE5gQDAwEDAwEFBwELAwMFKgUuBREGAQMDBSYFMgUDAwEJAwENBwEFAwEF6gQ6BQcGAQMBBzYFPgXqBAMDASsDASUGAQMBBUIFRgUDAwEDAwENBwEFAwEFSgVOBQkHAQUDAQVOBVIFAwMBCQMBNxQBB04FVgVaBQUDe/sDAQEDAwEfAwEbBwEFAwEFYgVmBQ0HAQUDAQV+BGoFAwMBCQMBCQcBBQMBBW4FcgUDAwENAwEpBgEDAQV2BXoFAwMBAwMBBQcBFwMDBXYFggUPBgEDAQOGBQMDAQMDAQUHAQcDAwV2BY4FDwYBAwEDkgUNBwEFAwEFigWWBQMDAQMDAQUHARcDAwV6BZ4FDwYBAwEDogUDAwEDAwEFBwEHAwMFegWqBQ8GAQMBA64FDQcBBQMBBaYFsgUFBwELAwMFmgW2BRUGAQMBBXYFegUDAwEDAwEFBwELAwMFvgXCBREGAQMDBboFxgUDAwEJAwENBwEFAwEFfgXOBQcGAQMBB8oF0gV+BQMDAS0DASUGAQMBBdoF1gUDAwE9AwEbBwEFAwEFagTiBQMDAQMDAQkHAQUDAQXmBeoFCQcBBQMBBe4FYgUZBgEDBQPyBRMGAQMBBQP2BQMDAV8DAREGAQMBBfoF/gUDAwEtAwEbBwEFAwEFAgYGBgMDAS0DARsHAQUDAQViBQ4GAwMBCQMBCwcBGQMPBxcWBtIEFwYBAxEDGgYDAwEDAwEDAwEDAwEDAwEDAwELBwEpAzcLD9IEIgYmBioGFwYBAzkDLgYDAwEDAwEDAwEDAwELBwEdAzsLMgYSBjYGOgbeBTEGAQM9AwkvBgEDPwNCBgMDAQMDAQMDAQMDAQsHAR0DQQtGBgoGSgZOBt4FMwUBPwdSBj4GHgYhAAE5BgEDAQVOBUoFIQABAwEFIQABAwMBCQMBCQcBBQMBBQF7BQcBBwMDBX0fDwYBAwEDfwMDAQMDAQUHAQsDAwWBgy0UAQOFCQN18QMDAQkDAQkHAQUDAQUB+gMDAwE5AwUZBgEDBQP+AxMGAQMBBwUCBAYEAwMBOwMFGQYBAwUD/gMTBgEDAQcFDgQSBAMDAQ0DAQMDAQMDAQUHAREDAwUaBB4EAwMBCQMBBwYBAwEHIgQmBBoEFQYBAwEF/gMqBAMDAQMDAQUHAQsDAwUuBDIEAwMBAwMBBQcBBwMDBS4EOgQDAwEDAwEFBwEHAwMFKgRCBB0GAQMDBT4ERgQRBgEDAwVKBDYECQcBBQMBBS4EKgQHBgEDAQdOBFIELgQDAwENAwEDAwEDAwEFBwERAwMFWgReBAMDAQkDAQcGAQMBB2IEZgRaBBUGAQMBBf4DagQDAwEDAwEFBwELAwMFbgRyBAMDAQMDAQUHAQcDAwVuBHoEAwMBAwMBBQcBBwMDBWoEggQdBgEDAwV+BIYEEQYBAwMFigR2BAkHAQUDAQVuBGoEBwYBAwEHjgSSBG4EAwMBAwMBCwcBGQMPBxeaBJYEFwYBAxEDngQDAwEDAwEDAwEDAwEDAwEDAwEDAwEDAwELBwElA0MNEVYEpgSqBK4EsgQXBgEDRQO2BAMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHARsDRw26BL4EwgTGBMoEFgQDAwEDAwEDAwEDAwEDAwEDAwELBwEbA0kNBwoE0gTWBNoEFgQzBQE/B94EzgSiBCEAAQMBBSEAAQMDAQMDAQ0HAQUDAQVvhwkHAQUDAQWHiQMDAQkDATcUAQeHi40FAzYFvgoDAQEDAwEJAwEJBwEFAwEF+gP+AwUHAREDAwUCBG8DAwEJAwEJBwEFAwEFAQoEBwYBAwEHBgQOBAEDAwEJAwEJBwEFAwEF+gMWBAMDAQMDAQcGAQMBBwYEHgQaBAUHAQcDAwUSBB8PBgEDAQMmBAMDAQMDAQUHAQsDAwUqBC4ELRQBAzIECQOBEgIDAwEPAwUZBgEDBQMSBBMGAQMBBwUuCTIJAwMBQQMFGQYBAwUDEgQTBgEDAQcFOgk+CQMDAU8DARsHAQUDAQUiBEYJDQcBBQMBBUIJSgkDAwFRAwUZBgEDBQMSBBMGAQMBBwVSCVYJCQcBBQMBBVoJIgQDAwENAwEDAwEDAwEFBwERAwMFYglmCQMDAQkDAQcGAQMBB2oJbgliCRUGAQMBBV4JcgkDAwEDAwEFBwELAwMFdgl6CQMDAQMDAQUHAQcDAwV2CYIJAwMBAwMBBQcBBwMDBXIJigkdBgEDAwWGCY4JEQYBAwMFkgl+CQkHAQUDAQV2CXIJBwYBAwEHlgmaCXYJAwMBHwMBCQcBBQMBBU4JogkDAwEJAwENBwEFAwEFpgmqCQMDAR8DASkGAQMBBa4JsgkDAwEDAwEFBwEXAwMFrgm6CQ8GAQMBA74JAwMBAwMBBQcBBwMDBa4JxgkPBgEDAQPKCQ0HAQUDAQXCCc4JAwMBAwMBBQcBFwMDBbIJ1gkPBgEDAQPaCQMDAQMDAQUHAQcDAwWyCeIJDwYBAwED5gkNBwEFAwEF3gnqCQUHAQsDAwXSCe4JFQYBAwEFrgmyCQMDAQMDAQUHAQsDAwX2CfoJEQYBAwMF8gn+CQMDAQkDAQ0HAQUDAQW2CQYKBwYBAwEHAgoKCrYJAwMBKwMBJQYBAwEFDgoSCgMDAQMDAQ0HAQUDAQUWChoKCQcBBQMBBRoKHgoDAwEJAwE3FAEHGgoiCiYKBQN9/wMBAQMDAR8DARsHAQUDAQUuCjIKDQcBBQMBBU4JNgoDAwEJAwEJBwEFAwEFOgo+CgMDAQ0DASkGAQMBBUIKRgoDAwEDAwEFBwEXAwMFQgpOCg8GAQMBA1IKAwMBAwMBBQcBBwMDBUIKWgoPBgEDAQNeCg0HAQUDAQVWCmIKAwMBAwMBBQcBFwMDBUYKagoPBgEDAQNuCgMDAQMDAQUHAQcDAwVGCnYKDwYBAwEDegoNBwEFAwEFcgp+CgUHAQsDAwVmCoIKFQYBAwEFQgpGCgMDAQMDAQUHAQsDAwWKCo4KEQYBAwMFhgqSCgMDAQkDAQ0HAQUDAQVKCpoKBwYBAwEHlgqeCkoKAwMBLQMBJQYBAwEFpgqiCgMDAT0DARsHAQUDAQU2Ca4KAwMBKwMBGwcBBQMBBSIEtgoJBwEFAwEFsgq6CgkHAQUDAQW+Ci4KGQYBAwUDwgoTBgEDAQUDxgoDAwFfAwERBgEDAQXKCs4KAwMBLQMBGwcBBQMBBdIK1goDAwEtAwEbBwEFAwEFLgreCgMDAQkDAQsHARkDDwcX5gqeCRcGAQMRA+oKAwMBAwMBAwMBAwMBAwMBAwMBCwcBKQM3Cw+eCfIK9gr6ChcGAQM5A/4KAwMBAwMBAwMBAwMBCwcBHQM7CwIL4goGCwoLqgoxBgEDPQMJLwYBAz8DEgsDAwEDAwEDAwEDAwELBwEdA0ELFgvaChoLHguqCjMFAT8HIgsOC+4KIQABOQYBAwEFGgoWCiEAAQMBBSEAAQMDAQMDAQUHAREDAwX6AzYEDwYBAwEDOgQDAwEDAwEFBwELAwMFPgRCBC0UAQNGBAkDcekDAwE5AwUZBgEDBQMBEwYBAwEHBS4JMgkDAwE7AwUZBgEDBQMBEwYBAwEHBToJPgkDAwENAwEDAwEDAwEFBwERAwMFRglKCQMDAQkDAQcGAQMBB04JUglGCRUGAQMBBQFWCQMDAQMDAQUHAQsDAwVaCV4JAwMBAwMBBQcBBwMDBVoJZgkDAwEDAwEFBwEHAwMFVgluCR0GAQMDBWoJcgkRBgEDAwV2CWIJCQcBBQMBBVoJVgkHBgEDAQd6CX4JWgkDAwENAwEDAwEDAwEFBwERAwMFhgmKCQMDAQkDAQcGAQMBB44JkgmGCRUGAQMBBQGWCQMDAQMDAQUHAQsDAwWaCZ4JAwMBAwMBBQcBBwMDBZoJpgkDAwEDAwEFBwEHAwMFlgmuCR0GAQMDBaoJsgkRBgEDAwW2CaIJCQcBBQMBBZoJlgkHBgEDAQe6Cb4JmgkDAwEDAwELBwEZAw8HF8YJwgkXBgEDEQPKCQMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHASUDQw0RggnSCdYJ2gneCRcGAQNFA+IJAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCwcBGwNHDeYJ6gnuCfIJ9glCCQMDAQMDAQMDAQMDAQMDAQMDAQsHARsDSQ0HNgn+CQIKBgpCCSsFATUHCgr6Cc4JIQABAwEFIQABAwMBDwMFGQYBAwUDARMGAQMBBwVKBE4EAwMBQQMFGQYBAwUDARMGAQMBBwVWBFoEAwMBTwMBGwcBBQMBBfoDYgQNBwEFAwEFXgRmBAMDAVEDBRkGAQMFAwETBgEDAQcFbgRyBAkHAQUDAQV2BPoDAwMBDQMBAwMBAwMBBQcBEQMDBX4EggQDAwEJAwEHBgEDAQeGBIoEfgQVBgEDAQV6BI4EAwMBAwMBBQcBCwMDBZIElgQDAwEDAwEFBwEHAwMFkgSeBAMDAQMDAQUHAQcDAwWOBKYEHQYBAwMFogSqBBEGAQMDBa4EmgQJBwEFAwEFkgSOBAcGAQMBB7IEtgSSBAMDAR8DAQkHAQUDAQVqBL4EAwMBCQMBDQcBBQMBBcIExgQDAwEfAwEpBgEDAQXKBM4EAwMBAwMBBQcBFwMDBcoE1gQPBgEDAQPaBAMDAQMDAQUHAQcDAwXKBOIEDwYBAwED5gQNBwEFAwEF3gTqBAMDAQMDAQUHARcDAwXOBPIEDwYBAwED9gQDAwEDAwEFBwEHAwMFzgT+BA8GAQMBAwIFDQcBBQMBBfoEBgUFBwELAwMF7gQKBRUGAQMBBcoEzgQDAwEDAwEFBwELAwMFEgUWBREGAQMDBQ4FGgUDAwEJAwENBwEFAwEF0gQiBQcGAQMBBx4FJgXSBAMDASsDASUGAQMBBSoFLgUDAwEDAwENBwEFAwEFMgU2BQkHAQUDAQU2BToFAwMBCQMBNxQBBzYFPgVCBQUDff8DAQEDAwEfAwEbBwEFAwEFLgkyCQ0HAQUDAQVqBDYJAwMBCQMBCQcBBQMBBToJPgkDAwENAwEpBgEDAQVCCUYJAwMBAwMBBQcBFwMDBUIJTgkPBgEDAQNSCQMDAQMDAQUHAQcDAwVCCVoJDwYBAwEDXgkNBwEFAwEFVgliCQMDAQMDAQUHARcDAwVGCWoJDwYBAwEDbgkDAwEDAwEFBwEHAwMFRgl2CQ8GAQMBA3oJDQcBBQMBBXIJfgkFBwELAwMFZgmCCRUGAQMBBUIJRgkDAwEDAwEFBwELAwMFigmOCREGAQMDBYYJkgkDAwEJAwENBwEFAwEFSgmaCQcGAQMBB5YJnglKCQMDAS0DASUGAQMBBaYJogkDAwE9AwEbBwEFAwEFUgSuCQMDASsDARsHAQUDAQX6A7YJCQcBBQMBBbIJugkJBwEFAwEFvgkuCRkGAQMFA8IJEwYBAwEFA8YJAwMBXwMBEQYBAwEFygnOCQMDAS0DARsHAQUDAQXSCdYJAwMBLQMBGwcBBQMBBS4J3gkDAwEJAwELBwEZAw8HF+YJugQXBgEDEQPqCQMDAQMDAQMDAQMDAQMDAQMDAQsHASkDNwsPugTyCfYJ+gkXBgEDOQP+CQMDAQMDAQMDAQMDAQsHAR0DOwsCCuIJBgoKCqoJMQYBAz0DCS8GAQM/AxIKAwMBAwMBAwMBAwMBCwcBHQNBCxYK2gkaCh4KqgkrBQE1ByIKDgruCSEAATkGAQMBBTYFMgUDAwFPAwEbBwEFAwEF+gNKBQ0HAQUDAQUrTgUDAwFRAwUZBgEDBQMBEwYBAwEHBVYFWgUJBwEFAwEFXgX6AwMDAQ0DAQMDAQMDAQUHAREDAwVmBWoFAwMBCQMBBwYBAwEHbgVyBWYFFQYBAwEFYgV2BQMDAQMDAQUHAQsDAwV6BX4FAwMBAwMBBQcBBwMDBXoFhgUDAwEDAwEFBwEHAwMFdgWOBR0GAQMDBYoFkgURBgEDAwWWBYIFCQcBBQMBBXoFdgUHBgEDAQeaBZ4FegUxBgEDeQMPAwMBAwMBAwMBAwMBAwMBAwMBCwcBKQN7C6YFogWqBa4FsgUXBgEDfQO2BS8GAQN/A7oFAwMBDwMFAwMBDwMFIwYBA4EHvgXCBcYFPQYBAzMDygUnAwFzAzEfBgEDMQNSBQUHAQcDNQXSBdYFJwMBNwMxAwMB6QMBHwYBAzED4gUFBwEHAzUF3gXmBREGAQM1BdoF6gUDAwEDAwFbBgEDBwPyBR8GAQMzA/YFBwYBAzMH7gXOBfoFAwMBDQMBAwMBAwMBBQcBEQMDBQIGBgYDAwEJAwEHBgEDAQcKBg4GAgYVBgEDAQUBEgYDAwEDAwEFBwELAwMFFgYaBgMDAQMDAQUHAQcDAwUWBiIGAwMBAwMBBQcBBwMDBRIGKgYdBgEDAwUmBi4GEQYBAwMFMgYeBgkHAQUDAQUWBhIGBwYBAwEHNgY6BhYGMQYBA4MDEQMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHASUDhQ1CBj4GRgZKBk4GUgYXBgEDhwNWBi8GAQOJA1oGAwMBDwMFAwMBDwMFIwYBA4sHXgZiBmYGPQYBA40DagZDAQHtAwMBAgIDGUUHAQoCAxkHbgb+BXIGRwABAwMBDgIDCR8GAQMZA3oGPwcBIQMZBXYGfgYDAwE9AwEbBwEFAwEFJYYGAwMBKwMBGwcBBQMBBfoDjgYDAwEDAwEJBwEFAwEFkgaWBgMDAVMDASUGAQMBBZoGngYJBwEFAwEFigaiBhkGAQMFA6YGEwYBAwEFA6oGAwMBPQMBGwcBBQMBBSWyBgMDASsDARsHAQUDAQX6A7oGAwMBCQMBCQcBBQMBBb4GwgYDAwFTAwElBgEDAQXGBsoGCQcBBQMBBbYGzgYZBgEDBQPSBhMGAQMBBQPWBgMDAT0DARsHAQUDAQUl3gYDAwErAwEbBwEFAwEF+gPmBgMDAQ0DAQkHAQUDAQXqBu4GAwMBUwMBJQYBAwEF8gb2BgkHAQUDAQXiBvoGGQYBAwUD/gYTBgEDAQUDAgcDAwE9AwEbBwEFAwEFJQoHAwMBKwMBGwcBBQMBBfoDEgcDAwFHAwEJBwEFAwEFFgcaBwMDAVMDASUGAQMBBR4HIgcJBwEFAwEFDgcmBxkGAQMFAyoHEwYBAwEFAy4HAwMBSQMBOwYBAwEFrgY2BwMDAR8DARsHAQUDAQU6Bz4HJwMBNwMTHwYBAxMDQgcJBwEFAxMFSgdGBwMDAUkDATsGAQMBBdoGUgcDAwEfAwEbBwEFAwEFVgdaBycDATcDEx8GAQMTA14HCQcBBQMTBWYHYgcDAwFJAwE7BgEDAQUGB24HAwMBHwMBGwcBBQMBBXIHdgcnAwE3AxMfBgEDEwN6BwkHAQUDEwWCB34HAwMBSQMBOwYBAwEFMgeKBwMDAR8DARsHAQUDAQWOB5IHJwMBNwMTHwYBAxMDlgcJBwEFAxMFngeaB0EHAV0DCwlOB2oHhgeiBycDAXMDCwMDAUkDAR8GAQMLA64HKQYBAwsFqgeyBwMDAQMDAR8GAQMLA7oHBQcBFwMbBaoHvgcPBgEDCwPCBwMDAQMDAR8GAQMLA8oHBQcBBwMbBaoHzgcPBgEDCwPSBw0HAQUDCwXGB9YHAwMBAwMBBQcBFwMDBa4H3gcPBgEDAQPiBwMDAQMDAQUHAQcDAwWuB+oHDwYBAwED7gcNBwEFAwEF5gfyBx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OhAwMBDQMBAwMBAwMBBQcBEQMDBaWnAwMBCQMBBwYBAwEHqaulFQYBAwEFAa0DAwEDAwEFBwELAwMFr7EDAwEDAwEFBwEHAwMFr7UDAwEDAwEFBwEHAwMFrbkdBgEDAwW3uxEGAQMDBb2zCQcBBQMBBa+tBwYBAwEHv8GvMQYBA28DEwMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHASUDcQ3Fw8fJy80XBgEDcwPPLwYBA3UD0QMDAQ8DBQMDAQ8DBSMGAQNjB9PV1zUFAUUJo9PV1ycDATcDZQMDAQMDAR8GAQNlA90FBwERA3cF298DAwEPAwUDAwEPAwUjBgEDDQcZ4+UDAwEPAwUDAwEPAwUjBgEDDQcb6esHBgEDDQfh5+0DAwENAwEDAwEDAwEFBwERAwMF8fMDAwEJAwEHBgEDAQf19/EVBgEDAQUB+QMDAQMDAQUHAQsDAwX7/QMDAQMDAQUHAQcDAwX7AgIDAwEDAwEFBwEHAwMF+QoCHQYBAwMFBgIOAhEGAQMDBRIC/wkHAQUDAQX7+QcGAQMBBxYCGgL7AwMBAwMBAwMBAwMBAwMBAwMBCwcBKQMhCxUeAiICJgIqAhcGAQMjAy4CLwYBAx8DMgIDAwEPAwUDAwEPAwUjBgEDDQc2AjoCPgI1BQFFCe82AjoCPgIDAwE5AwUZBgEDBQMBEwYBAwEHBUYCSgIDAwE7AwUZBgEDBQMBEwYBAwEHBVICVgIDAwENAwEDAwEDAwEFBwERAwMFXgJiAgMDAQkDAQcGAQMBB2YCagJeAhUGAQMBBQFuAgMDAQMDAQUHAQsDAwVyAnYCAwMBAwMBBQcBBwMDBXICfgIDAwEDAwEFBwEHAwMFbgKGAh0GAQMDBYICigIRBgEDAwWOAnoCCQcBBQMBBXICbgIHBgEDAQeSApYCcgIDAwENAwEDAwEDAwEFBwERAwMFngKiAgMDAQkDAQcGAQMBB6YCqgKeAhUGAQMBBQGuAgMDAQMDAQUHAQsDAwWyArYCAwMBAwMBBQcBBwMDBbICvgIDAwEDAwEFBwEHAwMFrgLGAh0GAQMDBcICygIRBgEDAwXOAroCCQcBBQMBBbICrgIHBgEDAQfSAtYCsgIDAwENAwELBwEZAw8HF94C2gIXBgEDEQPiAgMDAQMDAQMDAQMDAQMDAQMDAQsHARsDJQ0LTgLqAu4C8gJaAgMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHASUDJw0TmgL6Av4CAgMGAxcGAQMpAwoDAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCwcBGwMrDQ4DEgMWAxoDHgNaAjMFAT8HIgP2AuYCAwMBDQMBAwMBAwMBBQcBEQMDBSYDKgMDAwEJAwEHBgEDAQcuAzIDJgMVBgEDAQUBNgMDAwEDAwEFBwELAwMFOgM+AwMDAQMDAQUHAQcDAwU6A0YDAwMBAwMBBQcBBwMDBTYDTgMdBgEDAwVKA1IDEQYBAwMFVgNCAwkHAQUDAQU6AzYDBwYBAwEHWgNeAzoDAwMBDQMBAwMBAwMBBQcBEQMDBWYDagMDAwEJAwEHBgEDAQduA3IDZgMVBgEDAQUBdgMDAwEDAwEFBwELAwMFegN+AwMDAQMDAQUHAQcDAwV6A4YDAwMBAwMBBQcBBwMDBXYDjgMdBgEDAwWKA5IDEQYBAwMFlgOCAwkHAQUDAQV6A3YDBwYBAwEHmgOeA3oDAwMBRwMBCwcBGQMPBxemA6IDFwYBAxEDqgMDAwEDAwEDAwEDAwELBwEdAy0LDU4CsgO2A1oCAwMBAwMBAwMBAwMBAwMBAwMBCwcBKQMhCxViA74DwgPGAxcGAQMjA8oDAwMBAwMBAwMBAwMBAwMBAwMBCwcBHQMvC84D0gPWA9oDWgIzBQE/B94DugOuAwMDAQkDAQ0HAQUDAQUf4gMFBwERAwMFAeYDDwYBAwED6gMDAwEDAwEFBwELAwMF7gPyAy0UAQP2AwkD2YIDAwMBCQMBBQcBWQMDBQH6Aw8GAQMBA/4DAwMBAwMBBQcBCwMDBQIEBgQtFAEDCgQJA9NiAwMDAQkDAQ0HAQUDAQUBqgUDAwE5AwUZBgEDBQOuBRMGAQMBBwWyBbYFAwMBOwMFGQYBAwUDrgUTBgEDAQcFvgXCBQMDAQ0DAQMDAQMDAQUHAREDAwXKBc4FAwMBCQMBBwYBAwEH0gXWBcoFFQYBAwEFrgXaBQMDAQMDAQUHAQsDAwXeBeIFAwMBAwMBBQcBBwMDBd4F6gUDAwEDAwEFBwEHAwMF2gXyBR0GAQMDBe4F9gURBgEDAwX6BeYFCQcBBQMBBd4F2gUHBgEDAQf+BQIG3gUDAwENAwEDAwEDAwEFBwERAwMFCgYOBgMDAQkDAQcGAQMBBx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R1bGUAYXJpdGguY29uc3RhbnQAYXJpdGguY21waQBhcml0aC5zZWxlY3QAYXJpdGguYWRkaQB0cHUubWVtcmVmX3NsaWNlAGFyaXRoLnN1YmkAYXJpdGguZXh0dWkAYXJpdGguYW5kaQBtZW1yZWYubG9hZABhcml0aC5yZW1zaQB0cHUubWVtcmVmX3NxdWVlemUAYXJpdGguaW5kZXhfY2FzdABhcml0aC5tdWxpAGFyaXRoLnhvcmkAdmVjdG9yLmJyb2FkY2FzdABzY2YueWllbGQAdmVjdG9yLmxvYWQAYXJpdGgubWluc2kAdHB1LmlvdGEAYXJpdGguZGl2c2kAdHB1LndhaXRfZG1hAHNjZi5pZgB0cHUubWVtcmVmX3Jlc2hhcGUAdHB1Lm1lbXJlZl9iaXRjYXN0AHRwdS5lbnF1ZXVlX2RtYQB0cHUudmVjdG9yX3N0b3JlAHNjZi5mb3IAYXJpdGgubWF4c2kAYXJpdGguc2hyc2kAdHB1LmJpdGNhc3QAYXJpdGgubXVsZgB0cHUuY29uY2F0ZW5hdGUAdHB1LnRyYWNlX3N0YXJ0AHRwdS5tYXRtdWwAdHB1LnRyYWNlX3N0b3AAdmVjdG9yLm11bHRpX3JlZHVjdGlvbgB2ZWN0b3Iuc2hhcGVfY2FzdABhcml0aC5zdWJmAG1hdGguZXhwAGFyaXRoLmFkZGYAZnVuYy5mdW5jAHRwdS5pdGVyYXRpb25fYm91bmQAYXJpdGgudHJ1bmNmAGZ1bmMucmV0dXJuAGFyaXRoLnNpdG9mcABhcml0aC5vcmkAYXJpdGgubWF4aW11bWYAdmVjdG9yLmV4dHJhY3Rfc3RyaWRlZF9zbGljZQB2YWx1ZQBvcGVyYW5kU2VnbWVudFNpemVzAHByZWRpY2F0ZQBmYXN0bWF0aABzeW1fbmFtZQBhdHRlbmRfbGF0ZW50X3BhcnRfcnVubmluZwBzdHJpZGVzAGRpbWVuc2lvbnMAcHJpb3JpdHkAc3RyaWN0X29yZGVyaW5nAGxldmVsAG1lc3NhZ2UAZGltZW5zaW9uX251bWJlcnMAdHJhbnNwb3NlX2xocwB0cmFuc3Bvc2VfbGhzX2hpbnQAdHJhbnNwb3NlX3JocwBraW5kAHJlZHVjdGlvbl9kaW1zAHN0YWJsZV9tb3NhaWMudmVyc2lvbgBkaW1lbnNpb25fc2VtYW50aWNzAGZ1bmN0aW9uX3R5cGUAaXRlcmF0aW9uX2JvdW5kcwBzY2FsYXJfcHJlZmV0Y2gAc2NyYXRjaF9vcGVyYW5kcwB0cHUuY29yZV90eXBlAHdpbmRvd19wYXJhbXMAZGltAG92ZXJmbG93RmxhZ3MAYWRkAHdhaXRfdGFyZ2V0AG5kLG1kLT5ubQBkaW1lbnNpb24Ab2Zmc2V0cwBzaXplcwBubSxtZC0+bmQA\22, \22serialization_format\22: 1, \22needs_layout_passes\22: true, \22disable_bounds_checks\22: true, \22disable_semaphore_checks\22: true}, \22scoped_memory_configs\22: [{\22memory_space\22:1, \22offset\22: 0, \22size\22: 16777216}]}", kernel_name = "attend_latent_part_running", mhlo.frontend_attributes = {kernel_metadata = "{}"}, operand_layouts = [dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>], result_layouts = [dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>]} : (tensor<i32>, tensor<131072xi32>, tensor<6x256xi32>, tensor<2048x8x2x640xbf16>, tensor<2560x128x2x640xui16>) -> (tensor<2048x8x2x512xbf16>, tensor<2048x16x128xf32>)
  %355 = stablehlo.slice %arg5 [1:257] : (tensor<257xi32>) -> tensor<256xi32>
  %356 = stablehlo.slice %arg5 [0:256] : (tensor<257xi32>) -> tensor<256xi32>
  %357 = stablehlo.subtract %355, %356 : tensor<256xi32>
  %c_87 = stablehlo.constant dense<0> : tensor<i32>
  %358 = stablehlo.convert %c_87 : tensor<i32>
  %359 = stablehlo.broadcast_in_dim %358, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %360 = stablehlo.select %184, %357, %359 : tensor<256xi1>, tensor<256xi32>
  %361 = stablehlo.negate %360 : tensor<256xi32>
  %c_88 = stablehlo.constant dense<64> : tensor<i32>
  %362 = stablehlo.convert %c_88 : tensor<i32>
  %363 = stablehlo.broadcast_in_dim %362, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %364 = stablehlo.divide %361, %363 : tensor<256xi32>
  %365 = stablehlo.sign %361 : tensor<256xi32>
  %366 = stablehlo.sign %362 : tensor<i32>
  %367 = stablehlo.broadcast_in_dim %366, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %368 = stablehlo.compare NE, %365, %367, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %369 = stablehlo.broadcast_in_dim %362, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %370 = stablehlo.remainder %361, %369 : tensor<256xi32>
  %c_89 = stablehlo.constant dense<0> : tensor<i32>
  %371 = stablehlo.broadcast_in_dim %c_89, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %372 = stablehlo.compare NE, %370, %371, SIGNED : (tensor<256xi32>, tensor<256xi32>) -> tensor<256xi1>
  %373 = stablehlo.and %368, %372 : tensor<256xi1>
  %c_90 = stablehlo.constant dense<1> : tensor<i32>
  %374 = stablehlo.broadcast_in_dim %c_90, dims = [] : (tensor<i32>) -> tensor<256xi32>
  %375 = stablehlo.subtract %364, %374 : tensor<256xi32>
  %376 = stablehlo.select %373, %375, %364 : tensor<256xi1>, tensor<256xi32>
  %377 = stablehlo.negate %376 : tensor<256xi32>
  %c_91 = stablehlo.constant dense<0> : tensor<i32>
  %378 = stablehlo.broadcast_in_dim %c_91, dims = [] : (tensor<i32>) -> tensor<i32>
  %379 = "stablehlo.reduce_window"(%377, %378) <{base_dilations = array<i64: 1>, padding = dense<[[255, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 256>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<256xi32>, tensor<i32>) -> tensor<256xi32>
  %380 = stablehlo.iota dim = 0 : tensor<288xi32>
  %381 = stablehlo.broadcast_in_dim %379, dims = [0] : (tensor<256xi32>) -> tensor<256x1xi32>
  %382 = stablehlo.broadcast_in_dim %380, dims = [1] : (tensor<288xi32>) -> tensor<1x288xi32>
  %383 = stablehlo.broadcast_in_dim %381, dims = [0, 1] : (tensor<256x1xi32>) -> tensor<256x288xi32>
  %384 = stablehlo.broadcast_in_dim %382, dims = [0, 1] : (tensor<1x288xi32>) -> tensor<256x288xi32>
  %385 = stablehlo.compare LE, %383, %384, SIGNED : (tensor<256x288xi32>, tensor<256x288xi32>) -> tensor<256x288xi1>
  %386 = stablehlo.convert %385 : (tensor<256x288xi1>) -> tensor<256x288xi32>
  %c_92 = stablehlo.constant dense<0> : tensor<i32>
  %387 = stablehlo.reduce(%386 init: %c_92) applies stablehlo.add across dimensions = [0] : (tensor<256x288xi32>, tensor<i32>) -> tensor<288xi32>
  %c_93 = stablehlo.constant dense<255> : tensor<i32>
  %388 = stablehlo.broadcast_in_dim %c_93, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %389 = stablehlo.minimum %387, %388 : tensor<288xi32>
  %c_94 = stablehlo.constant dense<0> : tensor<i32>
  %390 = stablehlo.broadcast_in_dim %c_94, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %391 = stablehlo.compare LT, %389, %390, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_95 = stablehlo.constant dense<257> : tensor<i32>
  %392 = stablehlo.broadcast_in_dim %c_95, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %393 = stablehlo.add %389, %392 : tensor<288xi32>
  %394 = stablehlo.select %391, %393, %389 : tensor<288xi1>, tensor<288xi32>
  %395 = stablehlo.broadcast_in_dim %394, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %396 = "stablehlo.gather"(%arg5, %395) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<257xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %c_96 = stablehlo.constant dense<0> : tensor<i32>
  %397 = stablehlo.broadcast_in_dim %c_96, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %398 = stablehlo.compare LT, %389, %397, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_97 = stablehlo.constant dense<256> : tensor<i32>
  %399 = stablehlo.broadcast_in_dim %c_97, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %400 = stablehlo.add %389, %399 : tensor<288xi32>
  %401 = stablehlo.select %398, %400, %389 : tensor<288xi1>, tensor<288xi32>
  %402 = stablehlo.broadcast_in_dim %401, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %403 = "stablehlo.gather"(%379, %402) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %404 = stablehlo.subtract %380, %403 : tensor<288xi32>
  %c_98 = stablehlo.constant dense<0> : tensor<i32>
  %405 = stablehlo.broadcast_in_dim %c_98, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %406 = stablehlo.compare LT, %389, %405, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_99 = stablehlo.constant dense<256> : tensor<i32>
  %407 = stablehlo.broadcast_in_dim %c_99, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %408 = stablehlo.add %389, %407 : tensor<288xi32>
  %409 = stablehlo.select %406, %408, %389 : tensor<288xi1>, tensor<288xi32>
  %410 = stablehlo.broadcast_in_dim %409, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %411 = "stablehlo.gather"(%377, %410) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %412 = stablehlo.add %404, %411 : tensor<288xi32>
  %c_100 = stablehlo.constant dense<64> : tensor<i32>
  %413 = stablehlo.broadcast_in_dim %c_100, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %414 = stablehlo.multiply %412, %413 : tensor<288xi32>
  %415 = stablehlo.add %396, %414 : tensor<288xi32>
  %c_101 = stablehlo.constant dense<1> : tensor<i32>
  %416 = stablehlo.broadcast_in_dim %c_101, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %417 = stablehlo.add %389, %416 : tensor<288xi32>
  %c_102 = stablehlo.constant dense<0> : tensor<i32>
  %418 = stablehlo.broadcast_in_dim %c_102, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %419 = stablehlo.compare LT, %417, %418, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_103 = stablehlo.constant dense<257> : tensor<i32>
  %420 = stablehlo.broadcast_in_dim %c_103, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %421 = stablehlo.add %417, %420 : tensor<288xi32>
  %422 = stablehlo.select %419, %421, %417 : tensor<288xi1>, tensor<288xi32>
  %423 = stablehlo.broadcast_in_dim %422, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %424 = "stablehlo.gather"(%arg5, %423) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<257xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %425 = stablehlo.subtract %424, %415 : tensor<288xi32>
  %c_104 = stablehlo.constant dense<0> : tensor<i32>
  %c_105 = stablehlo.constant dense<64> : tensor<i32>
  %426 = stablehlo.convert %c_104 : tensor<i32>
  %427 = stablehlo.broadcast_in_dim %426, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %428 = stablehlo.maximum %427, %425 : tensor<288xi32>
  %429 = stablehlo.convert %c_105 : tensor<i32>
  %430 = stablehlo.broadcast_in_dim %429, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %431 = stablehlo.minimum %430, %428 : tensor<288xi32>
  %432 = stablehlo.slice %379 [255:256] : (tensor<256xi32>) -> tensor<1xi32>
  %433 = stablehlo.reshape %432 : (tensor<1xi32>) -> tensor<i32>
  %434 = stablehlo.broadcast_in_dim %433, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %435 = stablehlo.compare LT, %380, %434, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %436 = stablehlo.add %415, %431 : tensor<288xi32>
  %c_106 = stablehlo.constant dense<1> : tensor<i32>
  %437 = stablehlo.broadcast_in_dim %c_106, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %438 = stablehlo.subtract %436, %437 : tensor<288xi32>
  %c_107 = stablehlo.constant dense<0> : tensor<i32>
  %c_108 = stablehlo.constant dense<2047> : tensor<i32>
  %439 = stablehlo.convert %c_107 : tensor<i32>
  %440 = stablehlo.broadcast_in_dim %439, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %441 = stablehlo.maximum %440, %438 : tensor<288xi32>
  %442 = stablehlo.convert %c_108 : tensor<i32>
  %443 = stablehlo.broadcast_in_dim %442, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %444 = stablehlo.minimum %443, %441 : tensor<288xi32>
  %c_109 = stablehlo.constant dense<0> : tensor<i32>
  %445 = stablehlo.broadcast_in_dim %c_109, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %446 = stablehlo.compare LT, %444, %445, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_110 = stablehlo.constant dense<2048> : tensor<i32>
  %447 = stablehlo.broadcast_in_dim %c_110, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %448 = stablehlo.add %444, %447 : tensor<288xi32>
  %449 = stablehlo.select %446, %448, %444 : tensor<288xi1>, tensor<288xi32>
  %450 = stablehlo.broadcast_in_dim %449, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %451 = "stablehlo.gather"(%177, %450) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<2048xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %c_111 = stablehlo.constant dense<0> : tensor<i32>
  %452 = stablehlo.convert %c_111 : tensor<i32>
  %453 = stablehlo.broadcast_in_dim %452, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %454 = stablehlo.select %435, %451, %453 : tensor<288xi1>, tensor<288xi32>
  %c_112 = stablehlo.constant dense<0> : tensor<i32>
  %455 = stablehlo.broadcast_in_dim %c_112, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %456 = stablehlo.compare EQ, %454, %455, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %457 = stablehlo.iota dim = 0 : tensor<288xi32>
  %458:2 = "stablehlo.sort"(%456, %457) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%arg7: tensor<i1>, %arg8: tensor<i1>, %arg9: tensor<i32>, %arg10: tensor<i32>):
    %549 = stablehlo.compare LT, %arg7, %arg8, UNSIGNED : (tensor<i1>, tensor<i1>) -> tensor<i1>
    stablehlo.return %549 : tensor<i1>
  }) : (tensor<288xi1>, tensor<288xi32>) -> (tensor<288xi1>, tensor<288xi32>)
  %459 = stablehlo.negate %454 : tensor<288xi32>
  %c_113 = stablehlo.constant dense<512> : tensor<i32>
  %460 = stablehlo.convert %c_113 : tensor<i32>
  %461 = stablehlo.broadcast_in_dim %460, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %462 = stablehlo.divide %459, %461 : tensor<288xi32>
  %463 = stablehlo.sign %459 : tensor<288xi32>
  %464 = stablehlo.sign %460 : tensor<i32>
  %465 = stablehlo.broadcast_in_dim %464, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %466 = stablehlo.compare NE, %463, %465, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %467 = stablehlo.broadcast_in_dim %460, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %468 = stablehlo.remainder %459, %467 : tensor<288xi32>
  %c_114 = stablehlo.constant dense<0> : tensor<i32>
  %469 = stablehlo.broadcast_in_dim %c_114, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %470 = stablehlo.compare NE, %468, %469, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %471 = stablehlo.and %466, %470 : tensor<288xi1>
  %c_115 = stablehlo.constant dense<1> : tensor<i32>
  %472 = stablehlo.broadcast_in_dim %c_115, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %473 = stablehlo.subtract %462, %472 : tensor<288xi32>
  %474 = stablehlo.select %471, %473, %462 : tensor<288xi1>, tensor<288xi32>
  %c_116 = stablehlo.constant dense<0> : tensor<i32>
  %475 = stablehlo.broadcast_in_dim %c_116, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %476 = stablehlo.compare LT, %458#1, %475, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_117 = stablehlo.constant dense<288> : tensor<i32>
  %477 = stablehlo.broadcast_in_dim %c_117, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %478 = stablehlo.add %458#1, %477 : tensor<288xi32>
  %479 = stablehlo.select %476, %478, %458#1 : tensor<288xi1>, tensor<288xi32>
  %480 = stablehlo.broadcast_in_dim %479, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %481 = "stablehlo.gather"(%474, %480) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<288xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %482 = stablehlo.negate %481 : tensor<288xi32>
  %c_118 = stablehlo.constant dense<0> : tensor<i32>
  %483 = stablehlo.broadcast_in_dim %c_118, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %484 = stablehlo.compare LT, %389, %483, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_119 = stablehlo.constant dense<256> : tensor<i32>
  %485 = stablehlo.broadcast_in_dim %c_119, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %486 = stablehlo.add %389, %485 : tensor<288xi32>
  %487 = stablehlo.select %484, %486, %389 : tensor<288xi1>, tensor<288xi32>
  %488 = stablehlo.broadcast_in_dim %487, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %489 = "stablehlo.gather"(%arg4, %488) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<256xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %c_120 = stablehlo.constant dense<1> : tensor<i32>
  %490 = stablehlo.broadcast_in_dim %c_120, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %491 = stablehlo.add %389, %490 : tensor<288xi32>
  %c_121 = stablehlo.constant dense<0> : tensor<i32>
  %492 = stablehlo.broadcast_in_dim %c_121, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %493 = stablehlo.compare LT, %491, %492, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_122 = stablehlo.constant dense<257> : tensor<i32>
  %494 = stablehlo.broadcast_in_dim %c_122, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %495 = stablehlo.add %491, %494 : tensor<288xi32>
  %496 = stablehlo.select %493, %495, %491 : tensor<288xi1>, tensor<288xi32>
  %497 = stablehlo.broadcast_in_dim %496, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %498 = "stablehlo.gather"(%arg5, %497) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<257xi32>, tensor<288x1xi32>) -> tensor<288xi32>
  %499 = stablehlo.subtract %489, %498 : tensor<288xi32>
  %500 = stablehlo.add %499, %415 : tensor<288xi32>
  %501 = stablehlo.broadcast_in_dim %389, dims = [1] : (tensor<288xi32>) -> tensor<1x288xi32>
  %502 = stablehlo.broadcast_in_dim %415, dims = [1] : (tensor<288xi32>) -> tensor<1x288xi32>
  %503 = stablehlo.broadcast_in_dim %431, dims = [1] : (tensor<288xi32>) -> tensor<1x288xi32>
  %504 = stablehlo.broadcast_in_dim %454, dims = [1] : (tensor<288xi32>) -> tensor<1x288xi32>
  %505 = stablehlo.broadcast_in_dim %500, dims = [1] : (tensor<288xi32>) -> tensor<1x288xi32>
  %506 = stablehlo.concatenate %501, %502, %503, %504, %505, dim = 0 : (tensor<1x288xi32>, tensor<1x288xi32>, tensor<1x288xi32>, tensor<1x288xi32>, tensor<1x288xi32>) -> tensor<5x288xi32>
  %c_123 = stablehlo.constant dense<0> : tensor<i32>
  %507 = stablehlo.broadcast_in_dim %c_123, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %508 = stablehlo.compare LT, %458#1, %507, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %c_124 = stablehlo.constant dense<288> : tensor<i32>
  %509 = stablehlo.broadcast_in_dim %c_124, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %510 = stablehlo.add %458#1, %509 : tensor<288xi32>
  %511 = stablehlo.select %508, %510, %458#1 : tensor<288xi1>, tensor<288xi32>
  %512 = stablehlo.broadcast_in_dim %511, dims = [0] : (tensor<288xi32>) -> tensor<288x1xi32>
  %513 = "stablehlo.gather"(%506, %512) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 5, 1>}> : (tensor<5x288xi32>, tensor<288x1xi32>) -> tensor<5x288xi32>
  %c_125 = stablehlo.constant dense<0> : tensor<i32>
  %514 = stablehlo.broadcast_in_dim %c_125, dims = [] : (tensor<i32>) -> tensor<i32>
  %515 = "stablehlo.reduce_window"(%482, %514) <{base_dilations = array<i64: 1>, padding = dense<[[287, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 288>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<288xi32>, tensor<i32>) -> tensor<288xi32>
  %516 = stablehlo.subtract %515, %482 : tensor<288xi32>
  %517 = stablehlo.broadcast_in_dim %516, dims = [1] : (tensor<288xi32>) -> tensor<1x288xi32>
  %518 = stablehlo.concatenate %513, %517, dim = 0 : (tensor<5x288xi32>, tensor<1x288xi32>) -> tensor<6x288xi32>
  %c_126 = stablehlo.constant dense<0> : tensor<i32>
  %519 = stablehlo.broadcast_in_dim %c_126, dims = [] : (tensor<i32>) -> tensor<288xi32>
  %520 = stablehlo.compare GT, %454, %519, SIGNED : (tensor<288xi32>, tensor<288xi32>) -> tensor<288xi1>
  %521 = stablehlo.convert %520 : (tensor<288xi1>) -> tensor<288xi32>
  %c_127 = stablehlo.constant dense<0> : tensor<i32>
  %522 = stablehlo.reduce(%521 init: %c_127) applies stablehlo.add across dimensions = [0] : (tensor<288xi32>, tensor<i32>) -> tensor<i32>
  %523 = stablehlo.reshape %63 : (tensor<256x512xi32>) -> tensor<131072xi32>
  %524:2 = stablehlo.custom_call @tpu_custom_call(%522, %523, %518, %10, %arg2, %354#0, %354#1) {backend_config = "{\22custom_call_config\22: {\22body\22: \22TUzvUgFNTElSMjQuMC4wZ2l0AAF3CwEDBQcJAQMLA2ENDxETFRcZGx0fISMlJykrLS8xMzU3OTs9P0FDRUdJS01PUVNVV1lbXV9hY2VnaWsD8gOCAo8B8QcTExMTExMTEwsLExMTExMTCxMTDxMXCwsLKxMTCyMTCyMTDxMTDw8TCxcXFwsLDw8LC4MLCxMLDwsTCwsLCxcLCzMXExsLD0sLDwsLCwszCwsPCwsjEwsPDxMPCxMPDw9DC1MTI0MPD0MLQw9DCw8PEyMTExsLHwUNYV2FYZFNBwVZWQE5LxcfEw8LFx8XHxcfJw8XHyc3CxMLExMfCy8TFwUFKgIqAgkFXUkBjQ8LBwcHHx8fHxcPHx8XJy8rHy8rSzMvS0dHHx8vK0czL0czL0tLIyMvMy8zMy8fJx8fG1MLHzMzLycfLy8rJx8zMy8nHx8FA00C3hsfAwMTRwMDuf8DA0FfAwMTYQMDQU0DAxO/AwMTsQMDQU8FbS8hAwNBvQMDM9MDAzPXAwMz2wMDE+MDA1P9LxkDAxO7AwMzwxEDAAMDM80DAxNqAi8RLykFbwMJM2dpR2sp3d8DAxPPAwMT0QMBAwczZ2lHaykDAxOzBXEDB8UpM8djyQMDZcsRAQEDAxPZAwMT4REVBREVAQMDQcEFcwMDExICAwMWAmEDAxNuAgV1BXcRFQkRAQUFeQV7IwEPOQEAAAAAAAAAAQAAAAEAAAAAAAAAAAAAAAAAAAAFfQV/AwNl5QWBEQEpBYMDAxPvBYUFhwWJBYsDAxMOAgWNBY8jFQMRAQAAAAAAAAADAxM2AhEVAhADBY2PW10FkREVWQMRk5WXmZ2foV+jpVtdp/upqwWTAQP5BZUNZy8JBZcjFQMRAAAAAAAAAIAFmQWbERUhBZ0FnwENOzs7Ozs7AwOvRwWhEQUBEQUNAwMTtxEFEQWjEQECEBEVEREBCREVFSMBBxkBAAAABQAAAAAAAAAFpSMBCSEBAAAAAQAAAAIAAAAAAAAAIwEBASMBAwkBAAAAIwEHGQEAAAAEAAAAAAAAABEFBREFCSMBBxkBAAAAAgAAAAAAAAAvASMBBxkBAAAABAAAAAEAAAARAQ0jAQcZAQAAAAMAAAABAAAABacRAwERBRURAQIIIwEDCQAAAAADAxPpEQECEgMFb3Fz7QWpJQsJAAAAACN0cHUubWVtb3J5X3NwYWNlPHZtZW0+ACN0cHUubWVtb3J5X3NwYWNlPGhibT4AI3RwdS5tZW1vcnlfc3BhY2U8c2VtYXBob3JlX21lbT4AI3RwdS5tZW1vcnlfc3BhY2U8c21lbT4AI3RwdS5kaW1lbnNpb25fc2VtYW50aWNzPGFyYml0cmFyeT4AI3RwdS5jb3JlX3R5cGU8dGM+ACNhcml0aC5mYXN0bWF0aDxub25lPgAjYXJpdGgub3ZlcmZsb3c8bm9uZT4AAwl3cgJ5KXspfSkDAxMKAhMJEMO8eg8RAfoPEQFBBasDAxMeAhMJkMzMzD8DAxMmAhMJEAAA4D8DAxMuAiUbCQAAgP8DB1P9gXoCg4UTCQEDAxM+AiUbCQAAAAADB1P9gX4Cg4UDB0oCTgJSAlYCY1oCBa0BBU9PBa8BBYmJAQVNTQMFb3FzYgIFsQMJd3YCeSl7KX0pEQECBBEB9P8PI3RwdS5kb3RfZGltZW5zaW9uX251bWJlcnM8WzFdLCBbMV0sIFswXSwgWzBdLCBbMCwgMCwgMSwgMF0sIFtdLCBbXT4AI3RwdS5kb3RfZGltZW5zaW9uX251bWJlcnM8WzFdLCBbMF0sIFswXSwgWzFdLCBbMCwgMCwgMSwgMV0sIFtdLCBbXT4AI3ZlY3Rvci5raW5kPG1heGltdW1mPgAjdmVjdG9yLmtpbmQ8YWRkPgABAgIBCQMHCycFAiACEAknBQIgAhABJwUCIAIECRf1BQUFjS8X9QGN1QECBCcFAiACEAMnBQIgAggBJwMCIAkX8QUCIAIECS8X8QkFAgJBAgQJFRfxBwICQQIECSMnBQIQAhQBF/MJAkAhCQIQBxUX8wcCQEECBAkjF/MJAP//////////IQkCEAcVF/ELBQICIQkCEAcxF/EJAgIhCQIQBxUX8QkA//////////8hCQIQBxUX8wcA//////////9BAgQJIxfxBwD//////////0ECBAkjJwUCEAIUBycFAhACFAMX8QkFAggJAhQHFRfxBwIICQIUByMX8QcA//////////8JAhQHIxfzCQJQAgQJAhQHFRfzBwQAUAkCFAcjF/MHAP//////////CQIUByMX8QsFAgIhCQIUBzEX8QkCAiEJAhQHFRfxCQD//////////yEJAhQHFRfzCQD//////////yEJAhQHFRf3AwQAIAGbF/cFGQIJAS8X8wkCQCEJAhQHFRfzCQJQAgQJAhRpFRfxCQkCCAkCFAcVF/ELCQICIQkCFAcxF/ELCQICIQkCEAcxF/EJCQICQQIECRUX9QURCY0vF/EFAiACEAkvJwUCEAIQAScFAiACBAEnBQIgBQkFIwFNT1FTJSclJ1VXWVtdHR1fAQGBJwUCIAIQBxfxCwkCAiEFAhABMRfxCwUCAiEFAhABMRfxCQICIQUCEAEVF/EFAhACEAEvJwUCIAIEAxfxCQkCCAUCFAEVF/EJBQIIBQIUARUX8QcCCAUCFAEjF/EFAggCFAEvJwUCCAIUARfxCwkCAiEFAhQBMRfxCwUCAiEFAhQBMRfxCQICIQUCFAEVF/EFAhACFAEvJwUCIAIUBycFAhACEAchdHB1LmRtYV9zZW1hcGhvcmUABGq4BQERAYsHAwEFUxEBkQcDAgTOByMBAU0BTwFRAVMBJQEnASUBJwFVAVcBWQFbAV0BHQEdAV8BVQMBrQMBAwMBDwMFGQYBAwUDARUGAQMBBwUlJwMDAT8DBRkGAQMFAwEVBgEDAQcFKy0DAwG1AwUZBgEDBQMBFQYBAwEHBTEzAwMBPwMFGQYBAwUDARUGAQMBBwU3OQMDAQMDAQ0HAQUDAQU9OwMDASUDASUGAQMBBT9BAwMBAwMBBQcBFwMDBT9FDwYBAwEDRwMDAQMDAQUHAQcDAwU/Sw8GAQMBA00NBwEFAwEFSU8DAwEDAwEFBwEXAwMFQVMPBgEDAQNVAwMBAwMBBQcBBwMDBUFZDwYBAwEDWw0HAQUDAQVXXQUHAQsDAwVRXxMGAQMBBT9BAwMBAwMBBQcBCwMDBWNlEQYBAwMFYWcDAwEJAwENBwEFAwEFQ2sHBgEDAQdpbUMDAwEDAwENBwEFAwEFcW8DAwEDAwEFBwERAwMFAXUPBgEDAQN3AwMBAwMBBQcBCwMDBXl7KxQBA30JA7XqAgMDATcDBQMDAQ8DBRUGAQMBBwUCBAYEAwMBOQMFAwMBDwMFFQYBAwEHBQ4EEgQDAwEDAwEDAwEDAwEDAwEDAwEJBwEZAxEHGx4EIgQXBgEDEwMmBAMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQkHAScDRQ0VGgQuBDIENgQ6BBcGAQNHAz4EAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCQcBGwNJDUIERgRKBE4EUgQWBAMDAQMDAQMDAQMDAQMDAQMDAQkHARsDSw0HCgRaBF4EYgQWBDMFAT0HZgRWBCoEAwMBDwMFAwMBDwMFFQYBAwEHBWoEbgQDAwE/AwUDAwEPAwUVBgEDAQcFdgR6BAMDAQMDAQ0HAQUDAQV+BIIEAwMBSwMFAwMBDwMFFQYBAwEHBYoEjgQDAwEDAwELBwEFAwEFkgSWBAMDAQ0DAQMDAQMDAQUHAREDAwWeBKIEAwMBCQMBBwYBAwEHpgSqBJ4EEwYBAwEFmgSuBAMDAQMDAQUHAQsDAwWyBLYEAwMBAwMBBQcBBwMDBbIEvgQDAwEDAwEFBwEHAwMFrgTGBBsGAQMDBcIEygQRBgEDAwXOBLoECwcBBQMBBbIErgQHBgEDAQfSBNYEsgQDAwEfAwELBwEFAwEFhgTeBAMDAQkDAQ0HAQUDAQXiBOYEAwMBHwMBJQYBAwEF6gTuBAMDAQMDAQUHARcDAwXqBPYEDwYBAwED+gQDAwEDAwEFBwEHAwMF6gQCBQ8GAQMBAwYFDQcBBQMBBf4ECgUDAwEDAwEFBwEXAwMF7gQSBQ8GAQMBAxYFAwMBAwMBBQcBBwMDBe4EHgUPBgEDAQMiBQ0HAQUDAQUaBSYFBQcBCwMDBQ4FKgUTBgEDAQXqBO4EAwMBAwMBBQcBCwMDBTIFNgURBgEDAwUuBToFAwMBCQMBDQcBBQMBBfIEQgUHBgEDAQc+BUYF8gQDAwENAwEpBgEDAQVKBU4FAwMBAwMBDQcBBQMBBVIFVgULBwEFAwEFVgVaBQMDAQkDATcUAQdWBV4FYgUFA3v7AwEBAwMBHwMBHQcBBQMBBWoFbgUNBwEFAwEFhgRyBQMDAQkDAQsHAQUDAQV2BXoFAwMBDQMBJQYBAwEFfgWCBQMDAQMDAQUHARcDAwV+BYoFDwYBAwEDjgUDAwEDAwEFBwEHAwMFfgWWBQ8GAQMBA5oFDQcBBQMBBZIFngUDAwEDAwEFBwEXAwMFggWmBQ8GAQMBA6oFAwMBAwMBBQcBBwMDBYIFsgUPBgEDAQO2BQ0HAQUDAQWuBboFBQcBCwMDBaIFvgUTBgEDAQV+BYIFAwMBAwMBBQcBCwMDBcYFygURBgEDAwXCBc4FAwMBCQMBDQcBBQMBBYYF1gUHBgEDAQfSBdoFhgUDAwEtAwEpBgEDAQXiBd4FAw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lqCW4JuggDAwEDAwEDAwEDAwEDAwEDAwEJBwEbA0sNB64Idgl6CX4JuggnBQE1B4IJcglGCSEAAQMBBSEAAQMDAQ8DBRkGAQMFAwEVBgEDAQcFUgRWBAMDAT8DBRkGAQMFAwEVBgEDAQcFXgRiBAMDASUDAR0HAQUDAQUCBGoEDQcBBQMBBWYEbgQDAwFLAwUZBgEDBQMBFQYBAwEHBXYEegQLBwEFAwEFfgQCBAMDAQ0DAQMDAQMDAQUHAREDAwWGBIoEAwMBCQMBBwYBAwEHjgSSBIYEEwYBAwEFggSWBAMDAQMDAQUHAQsDAwWaBJ4EAwMBAwMBBQcBBwMDBZoEpgQDAwEDAwEFBwEHAwMFlgSuBBsGAQMDBaoEsgQRBgEDAwW2BKIECwcBBQMBBZoElgQHBgEDAQe6BL4EmgQDAwEfAwELBwEFAwEFcgTGBAMDAQkDAQ0HAQUDAQXKBM4EAwMBHwMBJQYBAwEF0gTWBAMDAQMDAQUHARcDAwXSBN4EDwYBAwED4gQDAwEDAwEFBwEHAwMF0gTqBA8GAQMBA+4EDQcBBQMBBeYE8gQDAwEDAwEFBwEXAwMF1gT6BA8GAQMBA/4EAwMBAwMBBQcBBwMDBdYEBgUPBgEDAQMKBQ0HAQUDAQUCBQ4FBQcBCwMDBfYEEgUTBgEDAQXSBNYEAwMBAwMBBQcBCwMDBRoFHgURBgEDAwUWBSIFAwMBCQMBDQcBBQMBBdoEKgUHBgEDAQcmBS4F2gQDAwENAwEpBgEDAQUyBTYFAwMBAwMBDQcBBQMBBToFPgULBwEFAwEFPgVCBQMDAQkDATcUAQc+BUYFSgUFA33/AwEBAwMBHwMBHQcBBQMBBaYIqggNBwEFAwEFcgSuCAMDAQkDAQsHAQUDAQWyCLYIAwMBDQMBJQYBAwEFugi+CAMDAQMDAQUHARcDAwW6CMYIDwYBAwEDyggDAwEDAwEFBwEHAwMFugjSCA8GAQMBA9YIDQcBBQMBBc4I2ggDAwEDAwEFBwEXAwMFvgjiCA8GAQMBA+YIAwMBAwMBBQcBBwMDBb4I7ggPBgEDAQPyCA0HAQUDAQXqCPYIBQcBCwMDBd4I+ggTBgEDAQW6CL4IAwMBAwMBBQcBCwMDBQIJBgkRBgEDAwX+CAoJAwMBCQMBDQcBBQMBBcIIEgkHBgEDAQcOCRYJwggDAwEtAwEpBgEDAQUeCRoJAwMBJQMBHQcBBQMBBVoEJgkDAwENAwEdBwEFAwEFAgQuCQsHAQUDAQUqCTIJCwcBBQMBBTYJpggZBgEDBQM6CRUGAQMBBQM+CQMDAVkDAREGAQMBBUIJRgkDAwEtAwEdBwEFAwEFSglOCQMDAS0DAR0HAQUDAQWmCFYJAwMBCQMBCQcBGQMRBxteCcIEFwYBAxMDYgkDAwEDAwEDAwEDAwEDAwEDAwEJBwErAzkLE8IEagluCXIJFwYBAzsDdgkDAwEDAwEDAwEDAwEJBwEdAz0LeglaCX4JggkiCTEGAQM/AwktBgEDQQOKCQMDAQMDAQMDAQMDAQkHAR0DQwuOCVIJkgmWCSIJJwUBNQeaCYYJZgkhAAE5BgEDAQU+BToFAwMBJQMBHQcBBQMBBQIEUgUNBwEFAwEFL1YFAwMBSwMFGQYBAwUDARUGAQMBBwVeBWIFCwcBBQMBBWYFAgQDAwENAwEDAwEDAwEFBwERAwMFbgVyBQMDAQkDAQcGAQMBB3YFegVuBRMGAQMBBWoFfgUDAwEDAwEFBwELAwMFggWGBQMDAQMDAQUHAQcDAwWCBY4FAwMBAwMBBQcBBwMDBX4FlgUbBgEDAwWSBZoFEQYBAwMFngWKBQsHAQUDAQWCBX4FBwYBAwEHogWmBYIFMQYBA3cDEwMDAQMDAQMDAQMDAQMDAQMDAQkHASsDeQuuBaoFsgW2BboFFwYBA3sDvgUtBgEDfQPCBQMDAQ8DBQMDAQ8DBSMGAQN/B8YFygXOBTsGAQM1A9IFLwMBbQMjHwYBAyMDWgUFBwEHAzcF2gXeBS8DAUUDIwMDAecDAR8GAQMjA+oFBQcBBwM3BeYF7gURBgEDNwXiBfIFAwMBAwMBWwYBAwcD+gUfBgEDNQP+BQcGAQM1B/YF1gUCBgMDAQ0DAQMDAQMDAQUHAREDAwUKBg4GAwMBCQMBBwYBAwEHEgYWBgoGEwYBAwEFARoGAwMBAwMBBQcBCwMDBR4GIgYDAwEDAwEFBwEHAwMFHgYqBgMDAQMDAQUHAQcDAwUaBjIGGwYBAwMFLgY2BhEGAQMDBToGJgYLBwEFAwEFHgYaBgcGAQMBBz4GQgYeBjEGAQOBAxUDAwEDAwEDAwEDAwEDAwEDAwEDAwEDAwEJBwEnA4MNSgZGBk4GUgZWBloGFwYBA4UDXgYtBgEDhwNiBgMDAQ8DBQMDAQ8DBSMGAQMjB2YGagZuBjsGAQOJA3IGQQEB6wMDAXUDC0MHAQICAwsHdgYGBnoGRQABAwMBBgIDCR8GAQMLA4IGPQcBIQMLBX4GhgYDAwElAwEdBwEFAwEFKY4GAwMBDQMBHQcBBQMBBQIElgYDAwEDAwELBwEFAwEFmgaeBgMDAX8DASkGAQMBBaIGpgYLBwEFAwEFkgaqBhkGAQMFA64GFQYBAwEFA7IGAwMBJQMBHQcBBQMBBSm6BgMDAQ0DAR0HAQUDAQUCBMIGAwMBCQMBCwcBBQMBBcYGygYDAwF/AwEpBgEDAQXOBtIGCwcBBQMBBb4G1gYZBgEDBQPaBhUGAQMBBQPeBgMDAVUDAUcGAQMBBbYG5gYDAwEfAwEdBwEFAwEF6gbuBi8DAUUDGR8GAQMZA/IGCwcBBQMZBfoG9gYDAwFVAwFHBgEDAQXiBgIHAwMBHwMBHQcBBQMBBQYHCgcvAwFFAxkfBgEDGQMOBwsHAQUDGQUWBxIHPwcBVwMNBf4GGgcvAwFtAw0DAwFVAwEfBgEDDQMmByUGAQMNBSIHKgcDAwEDAwEfBgEDDQMyBwUHARcDFwUiBzYHDwYBAw0DOgcDAwEDAwEfBgEDDQNCBwUHAQcDFwUiB0YHDwYBAw0DSgcNBwEFAw0FPgdOBwMDAQMDAQUHARcDAwUmB1YHDwYBAwEDWgcDAwEDAwEFBwEHAwMFJgdiBw8GAQMBA2YHDQcBBQMBBV4HagcfBgEDDQNuBwUHAQsDFwVSB3IHHwYBAw0DJgcTBgEDDQUiB3oHAwMBAwMBHwYBAw0DggcFBwELAxcFfgeGBxEGAQMXBXYHigcDAwEJAwEfBgEDDQOSBw0HAQUDDQUuB5YHBwYBAw0HjgeaBy4HHwYBAw0DNQsHAQUDDQWiB54HBQcBBwMXBaYHHgcvAwFFAw0fBgEDDQNaBQUHAVEDFwWuB7IHXQYBAxcFqge2BwMDARoCAwkfBgEDCwO+BwcGAQMLB7oHwgeKBgMDAQMDAQUHAREDAwUCBMoHAwMBIgIDCR8GAQMPA9IHAwMBDwMFAwMBDwMFIwYBAw8HHdoH3gcHBgEDDwfOB9YH4gcDAwEqAgMbSQcBMgIDGwXGB+oHSwYBA2UD7gcfBgEDDwPyB18HASEDDwXmB/YHAwMBDwMFAwMBDwMFIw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0DAwEDAwEFBwELAwMF/wICAwMBAwMBBQcBBwMDBf8KAgMDAQMDAQUHAQcDAwX9EgIbBgEDAwUOAhYCEQYBAwMFGgIGAgsHAQUDAQX//QcGAQMBBx4CIgL/AwMBAwMBAwMBAwMBAwMBAwMBCQcBKwMfCxkmAioCLgIyAhcGAQMhAzYCLQYBAx0DOgIDAwEPAwUDAwEPAwUjBgEDDwc+AkICRgI1BQFDCfM+AkICRgIDAwE3AwUZBgEDBQMBFQYBAwEHBU4CUgIDAwE5AwUZBgEDBQMBFQYBAwEHBVoCXgIDAwENAwEDAwEDAwEFBwERAwMFZgJqAgMDAQkDAQcGAQMBB24CcgJmAhMGAQMBBQF2AgMDAQMDAQUHAQsDAwV6An4CAwMBAwMBBQcBBwMDBXoChgIDAwEDAwEFBwEHAwMFdgKOAhsGAQMDBYoCkgIRBgEDAwWWAoICCwcBBQMBBXoCdgIHBgEDAQeaAp4CegIDAwENAwEDAwEDAwEFBwERAwMFpgKqAgMDAQkDAQcGAQMBB64CsgKmAhMGAQMBBQG2AgMDAQMDAQUHAQsDAwW6Ar4CAwMBAwMBBQcBBwMDBboCxgIDAwEDAwEFBwEHAwMFtgLOAhsGAQMDBcoC0gIRBgEDAwXWAsICCwcBBQMBBboCtgIHBgEDAQfaAt4CugIDAwENAwEJBwEZAxEHG+YC4gIXBgEDEwPqAgMDAQMDAQMDAQMDAQMDAQMDAQkHARsDKQ0PVgLyAvYC+gJiAgMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQkHAScDKw0XogICAwYDCgMOAxcGAQMtAxIDAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCQcBGwMvDRYDGgMeAyIDJgNiAjMFAT0HKgP+Au4CAwMBDQMBAwMBAwMBBQcBEQMDBS4DMgMDAwEJAwEHBgEDAQc2AzoDLgMTBgEDAQUBPgMDAwEDAwEFBwELAwMFQgNGAwMDAQMDAQUHAQcDAwVCA04DAwMBAwMBBQcBBwMDBT4DVgMbBgEDAwVSA1oDEQYBAwMFXgNKAwsHAQUDAQVCAz4DBwYBAwEHYgNmA0IDAwMBDQMBAwMBAwMBBQcBEQMDBW4DcgMDAwEJAwEHBgEDAQd2A3oDbgMTBgEDAQUBfgMDAwEDAwEFBwELAwMFggOGAwMDAQMDAQUHAQcDAwWCA44DAwMBAwMBBQcBBwMDBX4DlgMbBgEDAwWSA5oDEQYBAwMFngOKAwsHAQUDAQWCA34DBwYBAwEHogOmA4IDAwMBSQMBCQcBGQMRBxuuA6oDFwYBAxMDsgMDAwEDAwEDAwEDAwEJBwEdAzELEVYCugO+A2ICAwMBAwMBAwMBAwMBAwMBAwMBCQcBKwMfCxlqA8YDygPOAxcGAQMhA9IDAwMBAwMBAwMBAwMBAwMBAwMBCQcBHQMzC9YD2gPeA+IDYgIzBQE9B+YDwgO2AwMDAQkDAQ0HAQUDAQUj6gMFBwERAwMFAe4DDwYBAwED8gMDAwEDAwEFBwELAwMF9gP6AysUAQP+AwkD2YIDAwMBCQMBBQcBUQMDBQECBA8GAQMBAwYEAwMBAwMBBQcBCwMDBQoEDgQrFAEDEgQJA9NiAwMDAQkDAQ0HAQUDAQUBsgUDAwE3AwUZBgEDBQO2BRUGAQMBBwW6Bb4FAwMBOQMFGQYBAwUDtgUVBgEDAQcFxgXKBQMDAQ0DAQMDAQMDAQUHAREDAwXSBdYFAwMBCQMBBwYBAwEH2gXeBdIFEwYBAwEFtgXiBQMDAQMDAQUHAQsDAwXmBeoFAwMBAwMBBQcBBwMDBeYF8gUDAwEDAwEFBwEHAwMF4gX6BRsGAQMDBfYF/gURBgEDAwUCBu4FCwcBBQMBBeYF4gUHBgEDAQcGBgoG5gUDAwENAwEDAwEDAwEFBwERAwMFEgYWBgMDAQkDAQcGAQMBBxoGHgYSBhMGAQMBBbYFIgYDAwEDAwEFBwELAwMFJgYqBgMDAQMDAQUHAQcDAwUmBjIGAwMBAwMBBQcBBwMDBSIGOgYbBgEDAwU2Bj4GEQYBAwMFQgYuBgsHAQUDAQUmBiIGBwYBAwEHRgZKBiYGAwMBDQMBCQcBGQMRBxtSBk4GFwYBAxMDVgYDAwEDAwEDAwEDAwEDAwEDAwEJBwEbAykND8IFXgZiBmYGzgUDAwEDAwEDAwEDAwEDAwEDAwEDAwEDAwEJBwEnAysNFw4GbgZyBnYGegYXBgEDLQN+BgMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQkHARsDLw2CBoYGigaOBpIGzgUnBQE1B5YGagZaBgMDAQ0DAQMDAQMDAQUHAREDAwWaBp4GAwMBCQMBBwYBAwEHogamBpoGEwYBAwEFtgWqBgMDAQMDAQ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B0cHUudmVjdG9yX3N0b3JlAHNjZi5mb3IAYXJpdGgubWF4c2kAdHB1LmJpdGNhc3QAYXJpdGgubXVsZgB0cHUuY29uY2F0ZW5hdGUAdHB1LnRyYWNlX3N0YXJ0AHRwdS5tYXRtdWwAdHB1LnRyYWNlX3N0b3AAYXJpdGguc2hyc2kAdmVjdG9yLm11bHRpX3JlZHVjdGlvbgB2ZWN0b3Iuc2hhcGVfY2FzdABhcml0aC5zdWJmAG1hdGguZXhwAGFyaXRoLmFkZGYAZnVuYy5mdW5jAHRwdS5pdGVyYXRpb25fYm91bmQAYXJpdGgudHJ1bmNmAGZ1bmMucmV0dXJuAGFyaXRoLnNpdG9mcABhcml0aC5vcmkAYXJpdGgubWF4aW11bWYAdmVjdG9yLmV4dHJhY3Rfc3RyaWRlZF9zbGljZQB2YWx1ZQBvcGVyYW5kU2VnbWVudFNpemVzAHByZWRpY2F0ZQBmYXN0bWF0aABzeW1fbmFtZQBhdHRlbmRfbGF0ZW50X3BhcnRfcHJvbXB0cwBzdHJpZGVzAGRpbWVuc2lvbnMAcHJpb3JpdHkAc3RyaWN0X29yZGVyaW5nAGxldmVsAG1lc3NhZ2UAZGltZW5zaW9uX251bWJlcnMAdHJhbnNwb3NlX2xocwB0cmFuc3Bvc2VfbGhzX2hpbnQAdHJhbnNwb3NlX3JocwBraW5kAHJlZHVjdGlvbl9kaW1zAHN0YWJsZV9tb3NhaWMudmVyc2lvbgBkaW1lbnNpb25fc2VtYW50aWNzAGZ1bmN0aW9uX3R5cGUAaXRlcmF0aW9uX2JvdW5kcwBzY2FsYXJfcHJlZmV0Y2gAc2NyYXRjaF9vcGVyYW5kcwB0cHUuY29yZV90eXBlAHdpbmRvd19wYXJhbXMAZGltAG92ZXJmbG93RmxhZ3MAYWRkAHdhaXRfdGFyZ2V0AG5kLG1kLT5ubQBkaW1lbnNpb24Ab2Zmc2V0cwBzaXplcwBubSxtZC0+bmQA\22, \22serialization_format\22: 1, \22needs_layout_passes\22: true, \22disable_bounds_checks\22: true, \22disable_semaphore_checks\22: true}, \22scoped_memory_configs\22: [{\22memory_space\22:1, \22offset\22: 0, \22size\22: 16777216}]}", kernel_name = "attend_latent_part_prompts", mhlo.frontend_attributes = {kernel_metadata = "{}"}, operand_layouts = [dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 6, operand_tuple_indices = []>], result_layouts = [dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>]} : (tensor<i32>, tensor<131072xi32>, tensor<6x288xi32>, tensor<2048x8x2x640xbf16>, tensor<2560x128x2x640xui16>, tensor<2048x8x2x512xbf16>, tensor<2048x16x128xf32>) -> (tensor<2048x8x2x512xbf16>, tensor<2048x16x128xf32>)
  %c_128 = stablehlo.constant dense<0> : tensor<i32>
  %525 = stablehlo.broadcast_in_dim %c_128, dims = [] : (tensor<i32>) -> tensor<2048xi32>
  %526 = stablehlo.compare GT, %177, %525, SIGNED : (tensor<2048xi32>, tensor<2048xi32>) -> tensor<2048xi1>
  %527 = stablehlo.broadcast_in_dim %526, dims = [0] : (tensor<2048xi1>) -> tensor<2048x1xi1>
  %528 = stablehlo.reshape %524#0 : (tensor<2048x8x2x512xbf16>) -> tensor<2048x16x512xbf16>
  %529 = stablehlo.slice %0 [0:16, 128:256, 0:512] : (tensor<16x256x512xbf16>) -> tensor<16x128x512xbf16>
  %530 = stablehlo.dot_general %529, %528, batching_dims = [0] x [1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<16x128x512xbf16>, tensor<2048x16x512xbf16>) -> tensor<16x128x2048xf32>
  %531 = stablehlo.transpose %530, dims = [2, 0, 1] : (tensor<16x128x2048xf32>) -> tensor<2048x16x128xf32>
  %532 = stablehlo.slice %524#1 [0:2048, 0:16, 0:1] : (tensor<2048x16x128xf32>) -> tensor<2048x16x1xf32>
  %533 = stablehlo.reshape %532 : (tensor<2048x16x1xf32>) -> tensor<2048x16xf32>
  %cst = stablehlo.constant dense<-3.40282347E+38> : tensor<f32>
  %534 = stablehlo.convert %cst : tensor<f32>
  %535 = stablehlo.broadcast_in_dim %527, dims = [0, 1] : (tensor<2048x1xi1>) -> tensor<2048x16xi1>
  %536 = stablehlo.broadcast_in_dim %534, dims = [] : (tensor<f32>) -> tensor<2048x16xf32>
  %537 = stablehlo.select %535, %533, %536 : tensor<2048x16xi1>, tensor<2048x16xf32>
  %538 = stablehlo.slice %524#1 [0:2048, 0:16, 1:2] : (tensor<2048x16x128xf32>) -> tensor<2048x16x1xf32>
  %539 = stablehlo.reshape %538 : (tensor<2048x16x1xf32>) -> tensor<2048x16xf32>
  %c_129 = stablehlo.constant dense<0> : tensor<i32>
  %540 = stablehlo.convert %c_129 : (tensor<i32>) -> tensor<f32>
  %541 = stablehlo.broadcast_in_dim %527, dims = [0, 1] : (tensor<2048x1xi1>) -> tensor<2048x16xi1>
  %542 = stablehlo.broadcast_in_dim %540, dims = [] : (tensor<f32>) -> tensor<2048x16xf32>
  %543 = stablehlo.select %541, %539, %542 : tensor<2048x16xi1>, tensor<2048x16xf32>
  %544 = stablehlo.broadcast_in_dim %527, dims = [0, 1] : (tensor<2048x1xi1>) -> tensor<2048x1x1xi1>
  %c_130 = stablehlo.constant dense<0> : tensor<i32>
  %545 = stablehlo.convert %c_130 : (tensor<i32>) -> tensor<f32>
  %546 = stablehlo.broadcast_in_dim %544, dims = [0, 1, 2] : (tensor<2048x1x1xi1>) -> tensor<2048x16x128xi1>
  %547 = stablehlo.broadcast_in_dim %545, dims = [] : (tensor<f32>) -> tensor<2048x16x128xf32>
  %548 = stablehlo.select %546, %531, %547 : tensor<2048x16x128xi1>, tensor<2048x16x128xf32>
  return %537, %543, %548 : tensor<2048x16xf32>, tensor<2048x16xf32>, tensor<2048x16x128xf32>
}
