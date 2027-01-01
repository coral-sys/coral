func.func private @attend_latent_part_h16n128e64l512v128_c256r128q128m512p20480x8_bf16_v6e(%arg0: tensor<128x16x192xbf16>, %arg1: tensor<4096x512xbf16>, %arg2: tensor<2560x128x2x640xui16>, %arg3: tensor<128x512xi32>, %arg4: tensor<128xi32>, %arg5: tensor<129xi32>, %arg6: tensor<i32>) -> (tensor<128x16xf32>, tensor<128x16xf32>, tensor<128x16x128xf32>) {
  %0 = stablehlo.reshape %arg1 : (tensor<4096x512xbf16>) -> tensor<16x256x512xbf16>
  %1 = stablehlo.slice %arg0 [0:128, 0:16, 0:128] : (tensor<128x16x192xbf16>) -> tensor<128x16x128xbf16>
  %2 = stablehlo.slice %0 [0:16, 0:128, 0:512] : (tensor<16x256x512xbf16>) -> tensor<16x128x512xbf16>
  %3 = stablehlo.dot_general %2, %1, batching_dims = [0] x [1], contracting_dims = [1] x [2], precision = [DEFAULT, DEFAULT] : (tensor<16x128x512xbf16>, tensor<128x16x128xbf16>) -> tensor<16x512x128xf32>
  %4 = stablehlo.transpose %3, dims = [2, 0, 1] : (tensor<16x512x128xf32>) -> tensor<128x16x512xf32>
  %5 = stablehlo.convert %4 : (tensor<128x16x512xf32>) -> tensor<128x16x512xbf16>
  %6 = stablehlo.slice %arg0 [0:128, 0:16, 128:192] : (tensor<128x16x192xbf16>) -> tensor<128x16x64xbf16>
  %7 = stablehlo.concatenate %5, %6, dim = 2 : (tensor<128x16x512xbf16>, tensor<128x16x64xbf16>) -> tensor<128x16x576xbf16>
  %c = stablehlo.constant dense<0> : tensor<i32>
  %8 = stablehlo.convert %c : (tensor<i32>) -> tensor<bf16>
  %9 = stablehlo.pad %7, %8, low = [0, 0, 0], high = [0, 0, 64], interior = [0, 0, 0] : (tensor<128x16x576xbf16>, tensor<bf16>) -> tensor<128x16x640xbf16>
  %10 = stablehlo.reshape %9 : (tensor<128x16x640xbf16>) -> tensor<128x8x2x640xbf16>
  %11 = stablehlo.iota dim = 0 : tensor<512xi32>
  %c_0 = stablehlo.constant dense<256> : tensor<i32>
  %12 = stablehlo.broadcast_in_dim %c_0, dims = [] : (tensor<i32>) -> tensor<512xi32>
  %13 = stablehlo.multiply %11, %12 : tensor<512xi32>
  %14 = stablehlo.broadcast_in_dim %arg4, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %15 = stablehlo.broadcast_in_dim %13, dims = [1] : (tensor<512xi32>) -> tensor<1x512xi32>
  %16 = stablehlo.broadcast_in_dim %15, dims = [0, 1] : (tensor<1x512xi32>) -> tensor<128x512xi32>
  %17 = stablehlo.broadcast_in_dim %14, dims = [0, 1] : (tensor<128x1xi32>) -> tensor<128x512xi32>
  %18 = stablehlo.compare LT, %16, %17, SIGNED : (tensor<128x512xi32>, tensor<128x512xi32>) -> tensor<128x512xi1>
  %c_1 = stablehlo.constant dense<2560> : tensor<i32>
  %19 = stablehlo.convert %c_1 : tensor<i32>
  %20 = stablehlo.broadcast_in_dim %19, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %21 = stablehlo.divide %arg3, %20 : tensor<128x512xi32>
  %22 = stablehlo.sign %arg3 : tensor<128x512xi32>
  %23 = stablehlo.sign %19 : tensor<i32>
  %24 = stablehlo.broadcast_in_dim %23, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %25 = stablehlo.compare NE, %22, %24, SIGNED : (tensor<128x512xi32>, tensor<128x512xi32>) -> tensor<128x512xi1>
  %26 = stablehlo.broadcast_in_dim %19, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %27 = stablehlo.remainder %arg3, %26 : tensor<128x512xi32>
  %c_2 = stablehlo.constant dense<0> : tensor<i32>
  %28 = stablehlo.broadcast_in_dim %c_2, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %29 = stablehlo.compare NE, %27, %28, SIGNED : (tensor<128x512xi32>, tensor<128x512xi32>) -> tensor<128x512xi1>
  %30 = stablehlo.and %25, %29 : tensor<128x512xi1>
  %c_3 = stablehlo.constant dense<1> : tensor<i32>
  %31 = stablehlo.broadcast_in_dim %c_3, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %32 = stablehlo.subtract %21, %31 : tensor<128x512xi32>
  %33 = stablehlo.select %30, %32, %21 : tensor<128x512xi1>, tensor<128x512xi32>
  %34 = stablehlo.broadcast_in_dim %arg6, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %35 = stablehlo.compare EQ, %33, %34, SIGNED : (tensor<128x512xi32>, tensor<128x512xi32>) -> tensor<128x512xi1>
  %36 = stablehlo.and %18, %35 : tensor<128x512xi1>
  %c_4 = stablehlo.constant dense<0> : tensor<i32>
  %c_5 = stablehlo.constant dense<1073741824> : tensor<i32>
  %37 = stablehlo.broadcast_in_dim %c_4, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %38 = stablehlo.broadcast_in_dim %c_5, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %39 = stablehlo.select %36, %37, %38 : tensor<128x512xi1>, tensor<128x512xi32>
  %c_6 = stablehlo.constant dense<16> : tensor<i32>
  %40 = stablehlo.broadcast_in_dim %c_6, dims = [] : (tensor<i32>) -> tensor<512xi32>
  %41 = stablehlo.shift_left %11, %40 : tensor<512xi32>
  %42 = stablehlo.convert %39 : tensor<128x512xi32>
  %43 = stablehlo.broadcast_in_dim %41, dims = [1] : (tensor<512xi32>) -> tensor<1x512xi32>
  %44 = stablehlo.broadcast_in_dim %43, dims = [0, 1] : (tensor<1x512xi32>) -> tensor<128x512xi32>
  %45 = stablehlo.or %42, %44 : tensor<128x512xi32>
  %c_7 = stablehlo.constant dense<2560> : tensor<i32>
  %46 = stablehlo.convert %c_7 : tensor<i32>
  %c_8 = stablehlo.constant dense<0> : tensor<i32>
  %47 = stablehlo.compare EQ, %46, %c_8, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %c_9 = stablehlo.constant dense<1> : tensor<i32>
  %48 = stablehlo.select %47, %c_9, %46 : tensor<i1>, tensor<i32>
  %49 = stablehlo.broadcast_in_dim %48, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %50 = stablehlo.remainder %arg3, %49 : tensor<128x512xi32>
  %c_10 = stablehlo.constant dense<0> : tensor<i32>
  %51 = stablehlo.broadcast_in_dim %c_10, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %52 = stablehlo.compare NE, %50, %51, SIGNED : (tensor<128x512xi32>, tensor<128x512xi32>) -> tensor<128x512xi1>
  %c_11 = stablehlo.constant dense<0> : tensor<i32>
  %53 = stablehlo.broadcast_in_dim %c_11, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %54 = stablehlo.compare LT, %50, %53, SIGNED : (tensor<128x512xi32>, tensor<128x512xi32>) -> tensor<128x512xi1>
  %c_12 = stablehlo.constant dense<0> : tensor<i32>
  %55 = stablehlo.compare LT, %48, %c_12, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %56 = stablehlo.broadcast_in_dim %55, dims = [] : (tensor<i1>) -> tensor<128x512xi1>
  %57 = stablehlo.compare NE, %54, %56, UNSIGNED : (tensor<128x512xi1>, tensor<128x512xi1>) -> tensor<128x512xi1>
  %58 = stablehlo.and %57, %52 : tensor<128x512xi1>
  %59 = stablehlo.broadcast_in_dim %48, dims = [] : (tensor<i32>) -> tensor<128x512xi32>
  %60 = stablehlo.add %50, %59 : tensor<128x512xi32>
  %61 = stablehlo.select %58, %60, %50 : tensor<128x512xi1>, tensor<128x512xi32>
  %62 = stablehlo.or %45, %61 : tensor<128x512xi32>
  %63 = "stablehlo.sort"(%62) <{dimension = 1 : i64, is_stable = true}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.compare LT, %arg7, %arg8, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
    stablehlo.return %549 : tensor<i1>
  }) : (tensor<128x512xi32>) -> tensor<128x512xi32>
  %64 = stablehlo.convert %36 : (tensor<128x512xi1>) -> tensor<128x512xi32>
  %c_13 = stablehlo.constant dense<0> : tensor<i32>
  %65 = stablehlo.broadcast_in_dim %c_13, dims = [] : (tensor<i32>) -> tensor<i32>
  %66 = "stablehlo.reduce_window"(%64, %65) <{base_dilations = array<i64: 1, 1>, padding = dense<[[0, 0], [511, 0]]> : tensor<2x2xi64>, window_dilations = array<i64: 1, 1>, window_dimensions = array<i64: 1, 512>, window_strides = array<i64: 1, 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<128x512xi32>, tensor<i32>) -> tensor<128x512xi32>
  %67 = stablehlo.convert %36 : (tensor<128x512xi1>) -> tensor<128x512xi32>
  %68 = stablehlo.subtract %66, %67 : tensor<128x512xi32>
  %69 = stablehlo.iota dim = 0 : tensor<128xi32>
  %70 = stablehlo.slice %arg5 [1:129] : (tensor<129xi32>) -> tensor<128xi32>
  %71 = stablehlo.broadcast_in_dim %70, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %72 = stablehlo.broadcast_in_dim %69, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %73 = stablehlo.broadcast_in_dim %71, dims = [0, 1] : (tensor<128x1xi32>) -> tensor<128x128xi32>
  %74 = stablehlo.broadcast_in_dim %72, dims = [0, 1] : (tensor<1x128xi32>) -> tensor<128x128xi32>
  %75 = stablehlo.compare LE, %73, %74, SIGNED : (tensor<128x128xi32>, tensor<128x128xi32>) -> tensor<128x128xi1>
  %76 = stablehlo.convert %75 : (tensor<128x128xi1>) -> tensor<128x128xi32>
  %c_14 = stablehlo.constant dense<0> : tensor<i32>
  %77 = stablehlo.reduce(%76 init: %c_14) applies stablehlo.add across dimensions = [0] : (tensor<128x128xi32>, tensor<i32>) -> tensor<128xi32>
  %c_15 = stablehlo.constant dense<127> : tensor<i32>
  %78 = stablehlo.broadcast_in_dim %c_15, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %79 = stablehlo.minimum %77, %78 : tensor<128xi32>
  %c_16 = stablehlo.constant dense<0> : tensor<i32>
  %80 = stablehlo.broadcast_in_dim %c_16, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %81 = stablehlo.compare LT, %79, %80, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_17 = stablehlo.constant dense<128> : tensor<i32>
  %82 = stablehlo.broadcast_in_dim %c_17, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %83 = stablehlo.add %79, %82 : tensor<128xi32>
  %84 = stablehlo.select %81, %83, %79 : tensor<128xi1>, tensor<128xi32>
  %85 = stablehlo.broadcast_in_dim %84, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %86 = "stablehlo.gather"(%arg4, %85) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %c_18 = stablehlo.constant dense<1> : tensor<i32>
  %87 = stablehlo.broadcast_in_dim %c_18, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %88 = stablehlo.add %79, %87 : tensor<128xi32>
  %c_19 = stablehlo.constant dense<0> : tensor<i32>
  %89 = stablehlo.broadcast_in_dim %c_19, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %90 = stablehlo.compare LT, %88, %89, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_20 = stablehlo.constant dense<129> : tensor<i32>
  %91 = stablehlo.broadcast_in_dim %c_20, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %92 = stablehlo.add %88, %91 : tensor<128xi32>
  %93 = stablehlo.select %90, %92, %88 : tensor<128xi1>, tensor<128xi32>
  %94 = stablehlo.broadcast_in_dim %93, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %95 = "stablehlo.gather"(%arg5, %94) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<129xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %96 = stablehlo.subtract %86, %95 : tensor<128xi32>
  %97 = stablehlo.add %96, %69 : tensor<128xi32>
  %c_21 = stablehlo.constant dense<256> : tensor<i32>
  %98 = stablehlo.convert %c_21 : tensor<i32>
  %99 = stablehlo.broadcast_in_dim %98, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %100 = stablehlo.divide %97, %99 : tensor<128xi32>
  %101 = stablehlo.sign %97 : tensor<128xi32>
  %102 = stablehlo.sign %98 : tensor<i32>
  %103 = stablehlo.broadcast_in_dim %102, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %104 = stablehlo.compare NE, %101, %103, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %105 = stablehlo.broadcast_in_dim %98, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %106 = stablehlo.remainder %97, %105 : tensor<128xi32>
  %c_22 = stablehlo.constant dense<0> : tensor<i32>
  %107 = stablehlo.broadcast_in_dim %c_22, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %108 = stablehlo.compare NE, %106, %107, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %109 = stablehlo.and %104, %108 : tensor<128xi1>
  %c_23 = stablehlo.constant dense<1> : tensor<i32>
  %110 = stablehlo.broadcast_in_dim %c_23, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %111 = stablehlo.subtract %100, %110 : tensor<128xi32>
  %112 = stablehlo.select %109, %111, %100 : tensor<128xi1>, tensor<128xi32>
  %c_24 = stablehlo.constant dense<0> : tensor<i32>
  %c_25 = stablehlo.constant dense<511> : tensor<i32>
  %113 = stablehlo.convert %c_24 : tensor<i32>
  %114 = stablehlo.broadcast_in_dim %113, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %115 = stablehlo.maximum %114, %112 : tensor<128xi32>
  %116 = stablehlo.convert %c_25 : tensor<i32>
  %117 = stablehlo.broadcast_in_dim %116, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %118 = stablehlo.minimum %117, %115 : tensor<128xi32>
  %119 = stablehlo.slice %arg5 [128:129] : (tensor<129xi32>) -> tensor<1xi32>
  %120 = stablehlo.reshape %119 : (tensor<1xi32>) -> tensor<i32>
  %121 = stablehlo.broadcast_in_dim %120, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %122 = stablehlo.compare LT, %69, %121, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_26 = stablehlo.constant dense<0> : tensor<i32>
  %123 = stablehlo.broadcast_in_dim %c_26, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %124 = stablehlo.compare LT, %79, %123, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_27 = stablehlo.constant dense<128> : tensor<i32>
  %125 = stablehlo.broadcast_in_dim %c_27, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %126 = stablehlo.add %79, %125 : tensor<128xi32>
  %127 = stablehlo.select %124, %126, %79 : tensor<128xi1>, tensor<128xi32>
  %c_28 = stablehlo.constant dense<0> : tensor<i32>
  %128 = stablehlo.broadcast_in_dim %c_28, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %129 = stablehlo.compare LT, %118, %128, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_29 = stablehlo.constant dense<512> : tensor<i32>
  %130 = stablehlo.broadcast_in_dim %c_29, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %131 = stablehlo.add %118, %130 : tensor<128xi32>
  %132 = stablehlo.select %129, %131, %118 : tensor<128xi1>, tensor<128xi32>
  %133 = stablehlo.broadcast_in_dim %127, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %134 = stablehlo.broadcast_in_dim %132, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %135 = stablehlo.concatenate %133, %134, dim = 1 : (tensor<128x1xi32>, tensor<128x1xi32>) -> tensor<128x2xi32>
  %136 = "stablehlo.gather"(%68, %135) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<128x512xi32>, tensor<128x2xi32>) -> tensor<128xi32>
  %c_30 = stablehlo.constant dense<256> : tensor<i32>
  %137 = stablehlo.broadcast_in_dim %c_30, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %138 = stablehlo.multiply %136, %137 : tensor<128xi32>
  %c_31 = stablehlo.constant dense<0> : tensor<i32>
  %139 = stablehlo.broadcast_in_dim %c_31, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %140 = stablehlo.compare LT, %79, %139, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_32 = stablehlo.constant dense<128> : tensor<i32>
  %141 = stablehlo.broadcast_in_dim %c_32, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %142 = stablehlo.add %79, %141 : tensor<128xi32>
  %143 = stablehlo.select %140, %142, %79 : tensor<128xi1>, tensor<128xi32>
  %c_33 = stablehlo.constant dense<0> : tensor<i32>
  %144 = stablehlo.broadcast_in_dim %c_33, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %145 = stablehlo.compare LT, %118, %144, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_34 = stablehlo.constant dense<512> : tensor<i32>
  %146 = stablehlo.broadcast_in_dim %c_34, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %147 = stablehlo.add %118, %146 : tensor<128xi32>
  %148 = stablehlo.select %145, %147, %118 : tensor<128xi1>, tensor<128xi32>
  %149 = stablehlo.broadcast_in_dim %143, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %150 = stablehlo.broadcast_in_dim %148, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %151 = stablehlo.concatenate %149, %150, dim = 1 : (tensor<128x1xi32>, tensor<128x1xi32>) -> tensor<128x2xi32>
  %152 = "stablehlo.gather"(%36, %151) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0, 1], start_index_map = [0, 1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1, 1>}> : (tensor<128x512xi1>, tensor<128x2xi32>) -> tensor<128xi1>
  %c_35 = stablehlo.constant dense<256> : tensor<i32>
  %153 = stablehlo.convert %c_35 : tensor<i32>
  %c_36 = stablehlo.constant dense<0> : tensor<i32>
  %154 = stablehlo.compare EQ, %153, %c_36, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %c_37 = stablehlo.constant dense<1> : tensor<i32>
  %155 = stablehlo.select %154, %c_37, %153 : tensor<i1>, tensor<i32>
  %156 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %157 = stablehlo.remainder %97, %156 : tensor<128xi32>
  %c_38 = stablehlo.constant dense<0> : tensor<i32>
  %158 = stablehlo.broadcast_in_dim %c_38, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %159 = stablehlo.compare NE, %157, %158, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_39 = stablehlo.constant dense<0> : tensor<i32>
  %160 = stablehlo.broadcast_in_dim %c_39, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %161 = stablehlo.compare LT, %157, %160, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_40 = stablehlo.constant dense<0> : tensor<i32>
  %162 = stablehlo.compare LT, %155, %c_40, SIGNED : (tensor<i32>, tensor<i32>) -> tensor<i1>
  %163 = stablehlo.broadcast_in_dim %162, dims = [] : (tensor<i1>) -> tensor<128xi1>
  %164 = stablehlo.compare NE, %161, %163, UNSIGNED : (tensor<128xi1>, tensor<128xi1>) -> tensor<128xi1>
  %165 = stablehlo.and %164, %159 : tensor<128xi1>
  %166 = stablehlo.broadcast_in_dim %155, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %167 = stablehlo.add %157, %166 : tensor<128xi32>
  %168 = stablehlo.select %165, %167, %157 : tensor<128xi1>, tensor<128xi32>
  %c_41 = stablehlo.constant dense<1> : tensor<i32>
  %169 = stablehlo.broadcast_in_dim %c_41, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %170 = stablehlo.add %168, %169 : tensor<128xi32>
  %c_42 = stablehlo.constant dense<0> : tensor<i32>
  %171 = stablehlo.convert %c_42 : tensor<i32>
  %172 = stablehlo.broadcast_in_dim %171, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %173 = stablehlo.select %152, %170, %172 : tensor<128xi1>, tensor<128xi32>
  %174 = stablehlo.add %138, %173 : tensor<128xi32>
  %c_43 = stablehlo.constant dense<0> : tensor<i32>
  %175 = stablehlo.convert %c_43 : tensor<i32>
  %176 = stablehlo.broadcast_in_dim %175, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %177 = stablehlo.select %122, %174, %176 : tensor<128xi1>, tensor<128xi32>
  %178 = stablehlo.slice %arg5 [1:129] : (tensor<129xi32>) -> tensor<128xi32>
  %179 = stablehlo.slice %arg5 [0:128] : (tensor<129xi32>) -> tensor<128xi32>
  %180 = stablehlo.subtract %178, %179 : tensor<128xi32>
  %c_44 = stablehlo.constant dense<1> : tensor<i32>
  %181 = stablehlo.broadcast_in_dim %c_44, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %182 = stablehlo.compare EQ, %180, %181, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_45 = stablehlo.constant dense<1> : tensor<i32>
  %183 = stablehlo.broadcast_in_dim %c_45, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %184 = stablehlo.compare GT, %180, %183, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %185 = stablehlo.slice %arg5 [1:129] : (tensor<129xi32>) -> tensor<128xi32>
  %186 = stablehlo.slice %arg5 [0:128] : (tensor<129xi32>) -> tensor<128xi32>
  %187 = stablehlo.subtract %185, %186 : tensor<128xi32>
  %c_46 = stablehlo.constant dense<0> : tensor<i32>
  %188 = stablehlo.convert %c_46 : tensor<i32>
  %189 = stablehlo.broadcast_in_dim %188, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %190 = stablehlo.select %182, %187, %189 : tensor<128xi1>, tensor<128xi32>
  %191 = stablehlo.negate %190 : tensor<128xi32>
  %c_47 = stablehlo.constant dense<1> : tensor<i32>
  %192 = stablehlo.convert %c_47 : tensor<i32>
  %193 = stablehlo.broadcast_in_dim %192, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %194 = stablehlo.divide %191, %193 : tensor<128xi32>
  %195 = stablehlo.sign %191 : tensor<128xi32>
  %196 = stablehlo.sign %192 : tensor<i32>
  %197 = stablehlo.broadcast_in_dim %196, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %198 = stablehlo.compare NE, %195, %197, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %199 = stablehlo.broadcast_in_dim %192, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %200 = stablehlo.remainder %191, %199 : tensor<128xi32>
  %c_48 = stablehlo.constant dense<0> : tensor<i32>
  %201 = stablehlo.broadcast_in_dim %c_48, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %202 = stablehlo.compare NE, %200, %201, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %203 = stablehlo.and %198, %202 : tensor<128xi1>
  %c_49 = stablehlo.constant dense<1> : tensor<i32>
  %204 = stablehlo.broadcast_in_dim %c_49, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %205 = stablehlo.subtract %194, %204 : tensor<128xi32>
  %206 = stablehlo.select %203, %205, %194 : tensor<128xi1>, tensor<128xi32>
  %207 = stablehlo.negate %206 : tensor<128xi32>
  %c_50 = stablehlo.constant dense<0> : tensor<i32>
  %208 = stablehlo.broadcast_in_dim %c_50, dims = [] : (tensor<i32>) -> tensor<i32>
  %209 = "stablehlo.reduce_window"(%207, %208) <{base_dilations = array<i64: 1>, padding = dense<[[127, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 128>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<128xi32>, tensor<i32>) -> tensor<128xi32>
  %210 = stablehlo.iota dim = 0 : tensor<128xi32>
  %211 = stablehlo.broadcast_in_dim %209, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %212 = stablehlo.broadcast_in_dim %210, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %213 = stablehlo.broadcast_in_dim %211, dims = [0, 1] : (tensor<128x1xi32>) -> tensor<128x128xi32>
  %214 = stablehlo.broadcast_in_dim %212, dims = [0, 1] : (tensor<1x128xi32>) -> tensor<128x128xi32>
  %215 = stablehlo.compare LE, %213, %214, SIGNED : (tensor<128x128xi32>, tensor<128x128xi32>) -> tensor<128x128xi1>
  %216 = stablehlo.convert %215 : (tensor<128x128xi1>) -> tensor<128x128xi32>
  %c_51 = stablehlo.constant dense<0> : tensor<i32>
  %217 = stablehlo.reduce(%216 init: %c_51) applies stablehlo.add across dimensions = [0] : (tensor<128x128xi32>, tensor<i32>) -> tensor<128xi32>
  %c_52 = stablehlo.constant dense<127> : tensor<i32>
  %218 = stablehlo.broadcast_in_dim %c_52, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %219 = stablehlo.minimum %217, %218 : tensor<128xi32>
  %c_53 = stablehlo.constant dense<0> : tensor<i32>
  %220 = stablehlo.broadcast_in_dim %c_53, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %221 = stablehlo.compare LT, %219, %220, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_54 = stablehlo.constant dense<129> : tensor<i32>
  %222 = stablehlo.broadcast_in_dim %c_54, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %223 = stablehlo.add %219, %222 : tensor<128xi32>
  %224 = stablehlo.select %221, %223, %219 : tensor<128xi1>, tensor<128xi32>
  %225 = stablehlo.broadcast_in_dim %224, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %226 = "stablehlo.gather"(%arg5, %225) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<129xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %c_55 = stablehlo.constant dense<0> : tensor<i32>
  %227 = stablehlo.broadcast_in_dim %c_55, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %228 = stablehlo.compare LT, %219, %227, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_56 = stablehlo.constant dense<128> : tensor<i32>
  %229 = stablehlo.broadcast_in_dim %c_56, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %230 = stablehlo.add %219, %229 : tensor<128xi32>
  %231 = stablehlo.select %228, %230, %219 : tensor<128xi1>, tensor<128xi32>
  %232 = stablehlo.broadcast_in_dim %231, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %233 = "stablehlo.gather"(%209, %232) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %234 = stablehlo.subtract %210, %233 : tensor<128xi32>
  %c_57 = stablehlo.constant dense<0> : tensor<i32>
  %235 = stablehlo.broadcast_in_dim %c_57, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %236 = stablehlo.compare LT, %219, %235, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_58 = stablehlo.constant dense<128> : tensor<i32>
  %237 = stablehlo.broadcast_in_dim %c_58, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %238 = stablehlo.add %219, %237 : tensor<128xi32>
  %239 = stablehlo.select %236, %238, %219 : tensor<128xi1>, tensor<128xi32>
  %240 = stablehlo.broadcast_in_dim %239, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %241 = "stablehlo.gather"(%207, %240) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %242 = stablehlo.add %234, %241 : tensor<128xi32>
  %c_59 = stablehlo.constant dense<1> : tensor<i32>
  %243 = stablehlo.broadcast_in_dim %c_59, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %244 = stablehlo.multiply %242, %243 : tensor<128xi32>
  %245 = stablehlo.add %226, %244 : tensor<128xi32>
  %c_60 = stablehlo.constant dense<1> : tensor<i32>
  %246 = stablehlo.broadcast_in_dim %c_60, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %247 = stablehlo.add %219, %246 : tensor<128xi32>
  %c_61 = stablehlo.constant dense<0> : tensor<i32>
  %248 = stablehlo.broadcast_in_dim %c_61, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %249 = stablehlo.compare LT, %247, %248, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_62 = stablehlo.constant dense<129> : tensor<i32>
  %250 = stablehlo.broadcast_in_dim %c_62, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %251 = stablehlo.add %247, %250 : tensor<128xi32>
  %252 = stablehlo.select %249, %251, %247 : tensor<128xi1>, tensor<128xi32>
  %253 = stablehlo.broadcast_in_dim %252, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %254 = "stablehlo.gather"(%arg5, %253) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<129xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %255 = stablehlo.subtract %254, %245 : tensor<128xi32>
  %c_63 = stablehlo.constant dense<0> : tensor<i32>
  %c_64 = stablehlo.constant dense<1> : tensor<i32>
  %256 = stablehlo.convert %c_63 : tensor<i32>
  %257 = stablehlo.broadcast_in_dim %256, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %258 = stablehlo.maximum %257, %255 : tensor<128xi32>
  %259 = stablehlo.convert %c_64 : tensor<i32>
  %260 = stablehlo.broadcast_in_dim %259, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %261 = stablehlo.minimum %260, %258 : tensor<128xi32>
  %262 = stablehlo.slice %209 [127:128] : (tensor<128xi32>) -> tensor<1xi32>
  %263 = stablehlo.reshape %262 : (tensor<1xi32>) -> tensor<i32>
  %264 = stablehlo.broadcast_in_dim %263, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %265 = stablehlo.compare LT, %210, %264, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %266 = stablehlo.add %245, %261 : tensor<128xi32>
  %c_65 = stablehlo.constant dense<1> : tensor<i32>
  %267 = stablehlo.broadcast_in_dim %c_65, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %268 = stablehlo.subtract %266, %267 : tensor<128xi32>
  %c_66 = stablehlo.constant dense<0> : tensor<i32>
  %c_67 = stablehlo.constant dense<127> : tensor<i32>
  %269 = stablehlo.convert %c_66 : tensor<i32>
  %270 = stablehlo.broadcast_in_dim %269, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %271 = stablehlo.maximum %270, %268 : tensor<128xi32>
  %272 = stablehlo.convert %c_67 : tensor<i32>
  %273 = stablehlo.broadcast_in_dim %272, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %274 = stablehlo.minimum %273, %271 : tensor<128xi32>
  %c_68 = stablehlo.constant dense<0> : tensor<i32>
  %275 = stablehlo.broadcast_in_dim %c_68, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %276 = stablehlo.compare LT, %274, %275, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_69 = stablehlo.constant dense<128> : tensor<i32>
  %277 = stablehlo.broadcast_in_dim %c_69, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %278 = stablehlo.add %274, %277 : tensor<128xi32>
  %279 = stablehlo.select %276, %278, %274 : tensor<128xi1>, tensor<128xi32>
  %280 = stablehlo.broadcast_in_dim %279, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %281 = "stablehlo.gather"(%177, %280) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %c_70 = stablehlo.constant dense<0> : tensor<i32>
  %282 = stablehlo.convert %c_70 : tensor<i32>
  %283 = stablehlo.broadcast_in_dim %282, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %284 = stablehlo.select %265, %281, %283 : tensor<128xi1>, tensor<128xi32>
  %c_71 = stablehlo.constant dense<0> : tensor<i32>
  %285 = stablehlo.broadcast_in_dim %c_71, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %286 = stablehlo.compare EQ, %284, %285, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %287 = stablehlo.iota dim = 0 : tensor<128xi32>
  %288:2 = "stablehlo.sort"(%286, %287) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%arg7: tensor<i1>, %arg8: tensor<i1>, %arg9: tensor<i32>, %arg10: tensor<i32>):
    %549 = stablehlo.compare LT, %arg7, %arg8, UNSIGNED : (tensor<i1>, tensor<i1>) -> tensor<i1>
    stablehlo.return %549 : tensor<i1>
  }) : (tensor<128xi1>, tensor<128xi32>) -> (tensor<128xi1>, tensor<128xi32>)
  %289 = stablehlo.negate %284 : tensor<128xi32>
  %c_72 = stablehlo.constant dense<512> : tensor<i32>
  %290 = stablehlo.convert %c_72 : tensor<i32>
  %291 = stablehlo.broadcast_in_dim %290, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %292 = stablehlo.divide %289, %291 : tensor<128xi32>
  %293 = stablehlo.sign %289 : tensor<128xi32>
  %294 = stablehlo.sign %290 : tensor<i32>
  %295 = stablehlo.broadcast_in_dim %294, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %296 = stablehlo.compare NE, %293, %295, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %297 = stablehlo.broadcast_in_dim %290, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %298 = stablehlo.remainder %289, %297 : tensor<128xi32>
  %c_73 = stablehlo.constant dense<0> : tensor<i32>
  %299 = stablehlo.broadcast_in_dim %c_73, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %300 = stablehlo.compare NE, %298, %299, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %301 = stablehlo.and %296, %300 : tensor<128xi1>
  %c_74 = stablehlo.constant dense<1> : tensor<i32>
  %302 = stablehlo.broadcast_in_dim %c_74, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %303 = stablehlo.subtract %292, %302 : tensor<128xi32>
  %304 = stablehlo.select %301, %303, %292 : tensor<128xi1>, tensor<128xi32>
  %c_75 = stablehlo.constant dense<0> : tensor<i32>
  %305 = stablehlo.broadcast_in_dim %c_75, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %306 = stablehlo.compare LT, %288#1, %305, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_76 = stablehlo.constant dense<128> : tensor<i32>
  %307 = stablehlo.broadcast_in_dim %c_76, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %308 = stablehlo.add %288#1, %307 : tensor<128xi32>
  %309 = stablehlo.select %306, %308, %288#1 : tensor<128xi1>, tensor<128xi32>
  %310 = stablehlo.broadcast_in_dim %309, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %311 = "stablehlo.gather"(%304, %310) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %312 = stablehlo.negate %311 : tensor<128xi32>
  %c_77 = stablehlo.constant dense<0> : tensor<i32>
  %313 = stablehlo.broadcast_in_dim %c_77, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %314 = stablehlo.compare LT, %219, %313, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_78 = stablehlo.constant dense<128> : tensor<i32>
  %315 = stablehlo.broadcast_in_dim %c_78, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %316 = stablehlo.add %219, %315 : tensor<128xi32>
  %317 = stablehlo.select %314, %316, %219 : tensor<128xi1>, tensor<128xi32>
  %318 = stablehlo.broadcast_in_dim %317, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %319 = "stablehlo.gather"(%arg4, %318) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %c_79 = stablehlo.constant dense<1> : tensor<i32>
  %320 = stablehlo.broadcast_in_dim %c_79, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %321 = stablehlo.add %219, %320 : tensor<128xi32>
  %c_80 = stablehlo.constant dense<0> : tensor<i32>
  %322 = stablehlo.broadcast_in_dim %c_80, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %323 = stablehlo.compare LT, %321, %322, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_81 = stablehlo.constant dense<129> : tensor<i32>
  %324 = stablehlo.broadcast_in_dim %c_81, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %325 = stablehlo.add %321, %324 : tensor<128xi32>
  %326 = stablehlo.select %323, %325, %321 : tensor<128xi1>, tensor<128xi32>
  %327 = stablehlo.broadcast_in_dim %326, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %328 = "stablehlo.gather"(%arg5, %327) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<129xi32>, tensor<128x1xi32>) -> tensor<128xi32>
  %329 = stablehlo.subtract %319, %328 : tensor<128xi32>
  %330 = stablehlo.add %329, %245 : tensor<128xi32>
  %331 = stablehlo.broadcast_in_dim %219, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %332 = stablehlo.broadcast_in_dim %245, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %333 = stablehlo.broadcast_in_dim %261, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %334 = stablehlo.broadcast_in_dim %284, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %335 = stablehlo.broadcast_in_dim %330, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %336 = stablehlo.concatenate %331, %332, %333, %334, %335, dim = 0 : (tensor<1x128xi32>, tensor<1x128xi32>, tensor<1x128xi32>, tensor<1x128xi32>, tensor<1x128xi32>) -> tensor<5x128xi32>
  %c_82 = stablehlo.constant dense<0> : tensor<i32>
  %337 = stablehlo.broadcast_in_dim %c_82, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %338 = stablehlo.compare LT, %288#1, %337, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %c_83 = stablehlo.constant dense<128> : tensor<i32>
  %339 = stablehlo.broadcast_in_dim %c_83, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %340 = stablehlo.add %288#1, %339 : tensor<128xi32>
  %341 = stablehlo.select %338, %340, %288#1 : tensor<128xi1>, tensor<128xi32>
  %342 = stablehlo.broadcast_in_dim %341, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %343 = "stablehlo.gather"(%336, %342) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 5, 1>}> : (tensor<5x128xi32>, tensor<128x1xi32>) -> tensor<5x128xi32>
  %c_84 = stablehlo.constant dense<0> : tensor<i32>
  %344 = stablehlo.broadcast_in_dim %c_84, dims = [] : (tensor<i32>) -> tensor<i32>
  %345 = "stablehlo.reduce_window"(%312, %344) <{base_dilations = array<i64: 1>, padding = dense<[[127, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 128>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<128xi32>, tensor<i32>) -> tensor<128xi32>
  %346 = stablehlo.subtract %345, %312 : tensor<128xi32>
  %347 = stablehlo.broadcast_in_dim %346, dims = [1] : (tensor<128xi32>) -> tensor<1x128xi32>
  %348 = stablehlo.concatenate %343, %347, dim = 0 : (tensor<5x128xi32>, tensor<1x128xi32>) -> tensor<6x128xi32>
  %c_85 = stablehlo.constant dense<0> : tensor<i32>
  %349 = stablehlo.broadcast_in_dim %c_85, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %350 = stablehlo.compare GT, %284, %349, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %351 = stablehlo.convert %350 : (tensor<128xi1>) -> tensor<128xi32>
  %c_86 = stablehlo.constant dense<0> : tensor<i32>
  %352 = stablehlo.reduce(%351 init: %c_86) applies stablehlo.add across dimensions = [0] : (tensor<128xi32>, tensor<i32>) -> tensor<i32>
  %353 = stablehlo.reshape %63 : (tensor<128x512xi32>) -> tensor<65536xi32>
  %354:2 = stablehlo.custom_call @tpu_custom_call(%352, %353, %348, %10, %arg2) {backend_config = "{\22custom_call_config\22: {\22body\22: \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EbA0cNBwIEUgRWBFoEDgQzBQE7B14ETgQiBAMDAQ8DBQMDAQ8DBRUGAQMBBwViBGYEAwMBPQMFAwMBDwMFFQYBAwEHBW4EcgQDAwEDAwENBwEFAwEFdgR6BAMDAUsDBQMDAQ8DBRUGAQMBBwWCBIYEAwMBAwMBCwcBBQMBBYoEjgQDAwENAwEDAwEDAwEFBwERAwMFlgSaBAMDAQkDAQcGAQMBB54EogSWBBMGAQMBBZIEpgQDAwEDAwEFBwELAwMFqgSuBAMDAQMDAQUHAQcDAwWqBLYEAwMBAwMBBQcBBwMDBaYEvgQbBgEDAwW6BMIEEQYBAwMFxgSyBAsHAQUDAQWqBKYEBwYBAwEHygTOBKoEAwMBHwMBCwcBBQMBBX4E1gQDAwEJAwENBwEFAwEF2gTeBAMDAR8DASUGAQMBBeIE5gQDAwEDAwEFBwEXAwMF4gTuBA8GAQMBA/IEAwMBAwMBBQcBBwMDBeIE+gQPBgEDAQP+BA0HAQUDAQX2BAIFAwMBAwMBBQcBFwMDBeYECgUPBgEDAQMOBQMDAQMDAQUHAQcDAwXmBBYFDwYBAwEDGgUNBwEFAwEFEgUeBQUHAQsDAwUGBSIFEwYBAwEF4gTmBAMDAQMDAQUHAQsDAwUqBS4FEQYBAwMFJgUyBQMDAQkDAQ0HAQUDAQXqBDoFBwYBAwEHNgU+BeoEAwMBDQMBKQYBAwEFQgVGBQMDAQMDAQ0HAQUDAQVKBU4FCwcBBQMBBU4FUgUDAwEJAwE3FAEHTgVWBVoFBQN7+wMBAQMDAR8DAR0HAQUDAQViBWYFDQcBBQMBBX4EagUDAwEJAwELBwEFAwEFbgVyBQMDAQ0DASUGAQMBBXYFegUDAwEDAwEFBwEXAwMFdgWCBQ8GAQMBA4YFAwMBAwMBBQcBBwMDBXYFjgUPBgEDAQOSBQ0HAQUDAQWKBZYFAwMBAwMBBQcBFwMDBXoFngUPBgEDAQOiBQMDAQMDAQUHAQcDAwV6BaoFDwYBAwEDrgUNBwEFAwEFpgWyBQUHAQsDAwWaBbYFEwYBAwEFdgV6BQMDAQMDAQUHAQsDAwW+BcIFEQYBAwMFugXGBQMDAQkDAQ0HAQUDAQV+Bc4FBwYBAwEHygXSBX4FAwMBLQMBKQYBAwEF2gXWBQMDASUDAR0HAQUDAQVqBOIFAwMBAwMBCwcBBQMBBeYF6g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emCG4Jcgl2CbIIJwUBNQd6CWoJPgkhAAEDAQUhAAEDAwEPAwUZBgEDBQMBFQYBAwEHBUoETgQDAwE9AwUZBgEDBQMBFQYBAwEHBVYEWgQDAwElAwEdBwEFAwEF+gNiBA0HAQUDAQVeBGYEAwMBSwMFGQYBAwUDARUGAQMBBwVuBHIECwcBBQMBBXYE+gMDAwENAwEDAwEDAwEFBwERAwMFfgSCBAMDAQkDAQcGAQMBB4YEigR+BBMGAQMBBXoEjgQDAwEDAwEFBwELAwMFkgSWBAMDAQMDAQUHAQcDAwWSBJ4EAwMBAwMBBQcBBwMDBY4EpgQbBgEDAwWiBKoEEQYBAwMFrgSaBAsHAQUDAQWSBI4EBwYBAwEHsgS2BJIEAwMBHwMBCwcBBQMBBWoEvgQDAwEJAwENBwEFAwEFwgTGBAMDAR8DASUGAQMBBcoEzgQDAwEDAwEFBwEXAwMFygTWBA8GAQMBA9oEAwMBAwMBBQcBBwMDBcoE4gQPBgEDAQPmBA0HAQUDAQXeBOoEAwMBAwMBBQcBFwMDBc4E8gQPBgEDAQP2BAMDAQMDAQUHAQcDAwXOBP4EDwYBAwEDAgUNBwEFAwEF+gQGBQUHAQsDAwXuBAoFEwYBAwEFygTOBAMDAQMDAQUHAQsDAwUSBRYFEQYBAwMFDgUaBQMDAQkDAQ0HAQUDAQXSBCIFBwYBAwEHHgUmBdIEAwMBDQMBKQYBAwEFKgUuBQMDAQMDAQ0HAQUDAQUyBTYFCwcBBQMBBTYFOgUDAwEJAwE3FAEHNgU+BUIFBQN9/wMBAQMDAR8DAR0HAQUDAQWeCKIIDQcBBQMBBWoEpggDAwEJAwELBwEFAwEFqgiuCAMDAQ0DASUGAQMBBbIItggDAwEDAwEFBwEXAwMFsgi+CA8GAQMBA8IIAwMBAwMBBQcBBwMDBbIIyggPBgEDAQPOCA0HAQUDAQXGCNIIAwMBAwMBBQcBFwMDBbYI2ggPBgEDAQPeCAMDAQMDAQUHAQcDAwW2COYIDwYBAwED6ggNBwEFAwEF4gjuCAUHAQsDAwXWCPIIEwYBAwEFsgi2CAMDAQMDAQUHAQsDAwX6CP4IEQYBAwMF9ggCCQMDAQkDAQ0HAQUDAQW6CAoJBwYBAwEHBgkOCboIAwMBLQMBKQYBAwEFFgkSCQMDASUDAR0HAQUDAQVSBB4JAwMBDQMBHQcBBQMBBfoDJgkLBwEFAwEFIgkqCQsHAQUDAQUuCZ4IGQYBAwUDMgkVBgEDAQUDNgkDAwFZAwERBgEDAQU6CT4JAwMBLQMBHQcBBQMBBUIJRgkDAwEtAwEdBwEFAwEFnghOCQMDAQkDAQkHARkDEQcXVgm6BBcGAQMTA1oJAwMBAwMBAwMBAwMBAwMBAwMBCQcBKwM1Cw+6BGIJZglqCRcGAQM3A24JAwMBAwMBAwMBAwMBCQcBHQM5C3IJUgl2CXoJGgkxBgEDOwMJLQYBAz0DggkDAwEDAwEDAwEDAwEJBwEdAz8LhglKCYoJjgkaCScFATUHkgl+CV4JIQABOQYBAwEFNgUyBQMDASUDAR0HAQUDAQX6A0oFDQcBBQMBBStOBQMDAUsDBRkGAQMFAwEVBgEDAQcFVgVaBQsHAQUDAQVeBfoDAwMBDQMBAwMBAwMBBQcBEQMDBWYFagUDAwEJAwEHBgEDAQduBXIFZgUTBgEDAQViBXYFAwMBAwMBBQcBCwMDBXoFfgUDAwEDAwEFBwEHAwMFegWGBQMDAQMDAQUHAQcDAwV2BY4FGwYBAwMFigWSBREGAQMDBZYFggULBwEFAwEFegV2BQcGAQMBB5oFngV6BTEGAQN3Aw8DAwEDAwEDAwEDAwEDAwEDAwEJBwErA3kLpgWiBaoFrgWyBRcGAQN7A7YFLQYBA30DugUDAwEPAwUDAwEPAwUjBgEDfwe+BcIFxgU7BgEDMQPKBS8DAW0DLx8GAQMvA1IFBQcBBwMzBdIF1gUvAwFDAy8DAwHnAwEfBgEDLwPiBQUHAQcDMwXeBeYFEQYBAzMF2gXqBQMDAQMDAVsGAQMHA/IFHwYBAzED9gUHBgEDMQfuBc4F+gUDAwENAwEDAwEDAwEFBwERAwMFAgYGBgMDAQkDAQcGAQMBBwoGDgYCBhMGAQMBBQESBgMDAQMDAQUHAQsDAwUWBhoGAwMBAwMBBQcBBwMDBRYGIgYDAwEDAwEFBwEHAwMFEgYqBhsGAQMDBSYGLgYRBgEDAwUyBh4GCwcBBQMBBRYGEgYHBgEDAQc2BjoGFgYxBgEDgQMRAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCQcBJwODDUIGPgZGBkoGTgZSBhcGAQOFA1YGLQYBA4cDWgYDAwEPAwUDAwEPAwUjBgEDiQdeBmIGZgY7BgEDiwNqBkEBAesDAwF1AwtDBwECAgMLB24G/gVyBkUAAQMDAQYCAwkfBgEDCwN6Bj0HASEDCwV2Bn4GAwMBJQMBHQcBBQMBBSWGBgMDAQ0DAR0HAQUDAQX6A44GAwMBAwMBCwcBBQMBBZIGlgYDAwF/AwEpBgEDAQWaBp4GCwcBBQMBBYoGogYZBgEDBQOmBhUGAQMBBQOqBgMDASUDAR0HAQUDAQUlsgYDAwENAwEdBwEFAwEF+gO6BgMDAQkDAQsHAQUDAQW+BsIGAwMBfwMBKQYBAwEFxgbKBgsHAQUDAQW2Bs4GGQYBAwUD0gYVBgEDAQUD1gYDAwFVAwFHBgEDAQWuBt4GAwMBHwMBHQcBBQMBBeIG5gYvAwFDAxkfBgEDGQPqBgsHAQUDGQXyBu4GAwMBVQMBRwYBAwEF2gb6BgMDAR8DAR0HAQUDAQX+BgIHLwMBQwMZHwYBAxkDBgcLBwEFAxkFDgcKBz8HAVcDDQX2BhIHLwMBbQMNAwMBVQMBHwYBAw0DHgclBgEDDQUaByIHAwMBAwMBHwYBAw0DKgcFBwEXAxcFGgcuBw8GAQMNAzIHAwMBAwMBHwYBAw0DOgcFBwEHAxcFGgc+Bw8GAQMNA0IHDQcBBQMNBTYHRgcDAwEDAwEFBwEXAwMFHgdOBw8GAQMBA1IHAwMBAwMBBQcBBwMDBR4HWgcPBgEDAQNeBw0HAQUDAQVWB2IHHwYBAw0DZgcFBwELAxcFSgdqBx8GAQMNAx4HEwYBAw0FGgdyBwMDAQMDAR8GAQMNA3oHBQcBCwMXBXYHfgcRBgEDFwVuB4IHAwMBCQMBHwYBAw0DigcNBwEFAw0FJgeOBwcGAQMNB4YHkgcmBx8GAQMNAzELBwEFAw0FmgeWBwUHAQcDFwWeBxYHLwMBQwMNHwYBAw0DUgUFBwFRAxcFpgeqB10GAQMXBaIHrgcDAwEaAgMJHwYBAwsDtgcHBgEDCweyB7oHggYDAwEDAwEFBwERAwMF+gPCBwMDASICAwkfBgEDDwPKBwMDAQ8DBQMDAQ8DBSMGAQMPBxnSB9YHBwYBAw8HxgfOB9oHAwMBKgIDG0kHATICAxsFvgfiB0sGAQNlA+YHHwYBAw8D6gdfBwEhAw8F3gfuBwMDAQ8DBQMDAQ8DBSMGAQMPBxn2B/oHNQUBQQnyBxn2B/oHPwcBVwMLCfIH8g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MDAQMDAQUHAQcDAwX5CgIbBgEDAwUGAg4CEQYBAwMFEgL/CwcBBQMBBfv5BwYBAwEHFgIaAvsDAwEDAwEDAwEDAwEDAwEDAwEJBwErAx8LFR4CIgImAioCFwYBAyEDLgItBgEDHQMyAgMDAQ8DBQMDAQ8DBSMGAQMPBzYCOgI+AjUFAUEJ7zYCOgI+AgMDATcDBRkGAQMFAwEVBgEDAQcFRgJKAgMDATkDBRkGAQMFAwEVBgEDAQcFUgJWAgMDAQ0DAQMDAQMDAQUHAREDAwVeAmICAwMBCQMBBwYBAwEHZgJqAl4CEwYBAwEFAW4CAwMBAwMBBQcBCwMDBXICdgIDAwEDAwEFBwEHAwMFcgJ+AgMDAQMDAQUHAQcDAwVuAoYCGwYBAwMFggKKAhEGAQMDBY4CegILBwEFAwEFcgJuAgcGAQMBB5IClgJyAgMDAQ0DAQMDAQMDAQUHAREDAwWeAqICAwMBCQMBBwYBAwEHpgKqAp4CEwYBAwEFAa4CAwMBAwMBBQcBCwMDBbICtgIDAwEDAwEFBwEHAwMFsgK+AgMDAQMDAQUHAQcDAwWuAsYCGwYBAwMFwgLKAhEGAQMDBc4CugILBwEFAwEFsgKuAgcGAQMBB9IC1gKyAgMDAQ0DAQkHARkDEQcX3gLaAhcGAQMTA+ICAwMBAwMBAwMBAwMBAwMBAwMBCQcBGwMjDQtOAuoC7gLyAloCAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCQcBJwMlDROaAvoC/gICAwYDFwYBAycDCgMDAwEDAwEDAwEDAwEDAwEDAwEDAwEDAwEJBwEbAykNDgMSAxYDGgMeA1oCMwUBOwciA/YC5gIDAwENAwEDAwEDAwEFBwERAwMFJgMqAwMDAQkDAQcGAQMBBy4DMgMmAxMGAQMBBQE2AwMDAQMDAQUHAQsDAwU6Az4DAwMBAwMBBQcBBwMDBToDRgMDAwEDAwEFBwEHAwMFNgNOAxsGAQMDBUoDUgMRBgEDAwVWA0IDCwcBBQMBBToDNgMHBgEDAQdaA14DOgMDAwENAwEDAwEDAwEFBwERAwMFZgNqAwMDAQkDAQcGAQMBB24DcgNmAxMGAQMBBQF2AwMDAQMDAQUHAQsDAwV6A34DAwMBAwMBBQcBBwMDBXoDhgMDAwEDAwEFBwEHAwMFdgOOAxsGAQMDBYoDkgMRBgEDAwWWA4IDCwcBBQMBBXoDdgMHBgEDAQeaA54DegMDAwFJAwEJBwEZAxEHF6YDogMXBgEDEwOqAwMDAQMDAQMDAQMDAQkHAR0DKwsNTgKyA7YDWgIDAwEDAwEDAwEDAwEDAwEDAwEJBwErAx8LFWIDvgPCA8YDFwYBAyEDygMDAwEDAwEDAwEDAwEDAwEDAwEJBwEdAy0LzgPSA9YD2gNaAjMFATsH3gO6A64DAwMBCQMBDQcBBQMBBR/iAwUHAREDAwUB5gMPBgEDAQPqAwMDAQMDAQUHAQsDAwXuA/IDKxQBA/YDCQPZggMDAwEJAwEFBwFRAwMFAfoDDwYBAwED/gMDAwEDAwEFBwELAwMFAgQGBCsUAQMKBAkD02IDAwMBCQMBDQcBBQMBBQGqBQMDATcDBRkGAQMFA64FFQYBAwEHBbIFtgUDAwE5AwUZBgEDBQOuBRUGAQMBBwW+BcIFAwMBDQMBAwMBAwMBBQcBEQMDBcoFzgUDAwEJAwEHBgEDAQfSBdYFygUTBgEDAQWuBdoFAwMBAwMBBQcBCwMDBd4F4gUDAwEDAwEFBwEHAwMF3gXqBQMDAQMDAQUHAQcDAwXaBfIFGwYBAwMF7gX2BREGAQMDBfoF5gULBwEFAwEF3gXaBQcGAQMBB/4FAgbeBQMDAQ0DAQMDAQMDAQUHAREDAwUKBg4GAwMBCQMBBwYBAwEHEgYWBgoGEwYBAwEFrgUaBgMDAQMDAQUHAQsDAwUeBiIGAwMBAwMBBQcBBwMDBR4GKgYDAwEDAwEFBwEHAwMFGgYyBhsGAQMDBS4GNgYRBgEDAwU6BiYGCwcBBQMBBR4GGgYHBgEDAQc+BkIGHgYDAwENAwEJBwEZAxEHF0oGRgYXBgEDEwNOBgMDAQMDAQMDAQMDAQMDAQMDAQkHARsDIw0LugVWBloGXgbGBQMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQkHAScDJQ0TBgZmBmoGbgZyBhcGAQMnA3YGAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCQcBGwMpDXoGfgaCBoYGigbGBScFATUHjgZiBlIGAwMBDQMBAwMBAwMBBQcBEQMDBZIGlgYDAwEJAwEHBgEDAQeaBp4GkgYTBgEDAQWuBaIGAwMBAwMBBQcBCwMDBaYGqgYDAwEDAwEFBwEHAwMFpgayBgMDAQMDAQUHAQcDAwWiBroGGwYBAwMFtga+BhEGAQMDBcIGrgYLBwEFAwEFpgaiBgcGAQMBB8YGygamBgMDAQ0DAQMDAQMDAQUHAREDAwXSBtYGAwMBCQMBBwYBAwEH2gbeBtIGEwYBAwEFrgXiBgMDAQMDAQUHAQsDAwXmBuoGAwMBAwMBBQcBBwMDBeYG8gYDAwEDAwEFBwEHAwMF4gb6BhsGAQMDBfYG/gYRBgEDAwUCB+4GCwcBBQMBBeYG4gYHBgEDAQcGBwoH5gYDAwFJAwEJBwEZAxEHFxIHDgcXBgEDEwMWBwMDAQMDAQMDAQMDAQkHAR0DKwsNugUeByIHxgUDAwEDAwEDAwEDAwEDAwEDAwEJBwErAx8LFc4GKgcuBzIHFwYBAyEDNgcDAwEDAwEDAwEDAwEDAwEDAwEJBwEdAy0LOgc+B0IHRgfGBScFATUHSgcmBxoHIQABAwEFIQABAwMBNwMFGQYBAwUDARUGAQMBBwUOBBIEAwMBOQMFGQYBAwUDARUGAQMBBwUaBB4EAwMBDQMBAwMBAwMBBQcBEQMDBSYEKgQDAwEJAwEHBgEDAQcuBDIEJgQTBgEDAQUBNgQDAwEDAwEFBwELAwMFOgQ+BAMDAQMDAQUHAQcDAwU6BEYEAwMBAwMBBQcBBwMDBTYETgQbBgEDAwVKBFIEEQYBAwMFVgRCBAsHAQUDAQU6BDYEBwYBAwEHWgReBDoEAwMBDQMBAwMBAwMBBQcBEQMDBWYEagQDAwEJAwEHBgEDAQduBHIEZgQTBgEDAQUBdgQDAwEDAwEFBwELAwMFegR+BAMDAQMDAQUHAQcDAwV6BIYEAwMBAwMBBQcBBwMDBXYEjgQbBgEDAwWKBJIEEQYBAwMFlgSCBAsHAQUDAQV6BHYEBwYBAwEHmgSeBHoEAwMBDQMBCQcBGQMRBxemBKIEFwYBAxMDqgQDAwEDAwEDAwEDAwEDAwEDAwEJBwEbAyMNCxYEsgS2BLoEIgQDAwEDAwEDAwEDAwEDAwEDAwEDAwEDAwEJBwEnAyUNE2IEwgTGBMoEzgQXBgEDJwPSBAMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQkHARsDKQ3WBNoE3gTiBOYEIgQnBQE1B+oEvgSuBAMDAQ0DAQMDAQMDAQUHAREDAwXuBPIEAwMBCQMBBwYBAwEH9gT6BO4EEwYBAwEFAf4EAwMBAwMBBQcBCwMDBQIFBgUDAwEDAwEFBwEHAwMFAgUOBQMDAQMDAQUHAQcDAwX+BBYFGwYBAwMFEgUaBREGAQMDBR4FCgULBwEFAwEFAgX+BAcGAQMBByIFJgUCBQMDAQ0DAQMDAQMDAQUHAREDAwUuBTIFAwMBCQMBBwYBAwEHNgU6BS4FEwYBAwEFAT4FAwMBAwMBBQcBCwMDBUIFRgUDAwEDAwEFBwEHAwMFQgVOBQMDAQMDAQUHAQcDAwU+BVYFGwYBAwMFUgVaBREGAQMDBV4FSgULBwEFAwEFQgU+BQcGAQMBB2IFZgVCBQMDAUkDAQkHARkDEQcXbgVqBRcGAQMTA3IFAwMBAwMBAwMBAwMBCQcBHQMrCw0WBHoFfgUiBAMDAQMDAQMDAQMDAQMDAQMDAQkHASsDHwsVKgWGBYoFjgUXBgEDIQOSBQMDAQMDAQMDAQMDAQMDAQMDAQkHAR0DLQuWBZoFngWiBSIEJwUBNQemBYIFdgUhAAEDAQUhAAFZAAEGAwEFAQAmE7MVDREVFRkJHQkdHSMhIx0pLR8LHScdJRENIRMXETcTExUpDTsfFRsZGykVFxMXJS8ZHxchIRcZGREjIScTJw8ZGxkZFSMXFyMnGRkXGRcXIxsXHw8PDQkdEWJ1aWx0aW4Ac3RhYmxlX21vc2FpYwB0cHUAYXJpdGgAdmVjdG9yAG1vZHVsZQBhcml0aC5jb25zdGFudABhcml0aC5jbXBpAGFyaXRoLnNlbGVjdAB0cHUubWVtcmVmX3NsaWNlAGFyaXRoLmFkZGkAYXJpdGguc3ViaQBhcml0aC5leHR1aQBhcml0aC5hbmRpAGFyaXRoLnJlbXNpAG1lbXJlZi5sb2FkAHRwdS5tZW1yZWZfc3F1ZWV6ZQBhcml0aC5pbmRleF9jYXN0AGFyaXRoLnhvcmkAYXJpdGgubXVsaQB2ZWN0b3IuYnJvYWRjYXN0AHNjZi55aWVsZAB2ZWN0b3IubG9hZABhcml0aC5kaXZzaQB0cHUud2FpdF9kbWEAYXJpdGgubWluc2kAc2NmLmlmAHRwdS5tZW1yZWZfcmVzaGFwZQB0cHUuaW90YQB0cHUubWVtcmVmX2JpdGNhc3QAdHB1LmVucXVldWVfZG1hAHRwdS52ZWN0b3Jfc3RvcmUAc2NmLmZvcgBhcml0aC5tYXhzaQB0cHUuYml0Y2FzdABhcml0aC5tdWxmAHRwdS5jb25jYXRlbmF0ZQB0cHUudHJhY2Vfc3RhcnQAdHB1Lm1hdG11bAB0cHUudHJhY2Vfc3RvcABhcml0aC5zaHJzaQB2ZWN0b3IubXVsdGlfcmVkdWN0aW9uAHZlY3Rvci5zaGFwZV9jYXN0AGFyaXRoLnN1YmYAbWF0aC5leHAAYXJpdGguYWRkZgBmdW5jLmZ1bmMAdHB1Lml0ZXJhdGlvbl9ib3VuZABhcml0aC50cnVuY2YAZnVuYy5yZXR1cm4AYXJpdGguc2l0b2ZwAGFyaXRoLm9yaQBhcml0aC5tYXhpbXVtZgB2ZWN0b3IuZXh0cmFjdF9zdHJpZGVkX3NsaWNlAHZhbHVlAG9wZXJhbmRTZWdtZW50U2l6ZXMAcHJlZGljYXRlAGZhc3RtYXRoAHN5bV9uYW1lAGF0dGVuZF9sYXRlbnRfcGFydF9ydW5uaW5nAHN0cmlkZXMAZGltZW5zaW9ucwBwcmlvcml0eQBzdHJpY3Rfb3JkZXJpbmcAbGV2ZWwAbWVzc2FnZQBkaW1lbnNpb25fbnVtYmVycwB0cmFuc3Bvc2VfbGhzAHRyYW5zcG9zZV9saHNfaGludAB0cmFuc3Bvc2VfcmhzAGtpbmQAcmVkdWN0aW9uX2RpbXMAc3RhYmxlX21vc2FpYy52ZXJzaW9uAGRpbWVuc2lvbl9zZW1hbnRpY3MAZnVuY3Rpb25fdHlwZQBpdGVyYXRpb25fYm91bmRzAHNjYWxhcl9wcmVmZXRjaABzY3JhdGNoX29wZXJhbmRzAHRwdS5jb3JlX3R5cGUAd2luZG93X3BhcmFtcwBkaW0Ab3ZlcmZsb3dGbGFncwBhZGQAd2FpdF90YXJnZXQAbmQsbWQtPm5tAGRpbWVuc2lvbgBvZmZzZXRzAHNpemVzAG5tLG1kLT5uZAA=\22, \22serialization_format\22: 1, \22needs_layout_passes\22: true, \22disable_bounds_checks\22: true, \22disable_semaphore_checks\22: true}, \22scoped_memory_configs\22: [{\22memory_space\22:1, \22offset\22: 0, \22size\22: 16777216}]}", kernel_name = "attend_latent_part_running", mhlo.frontend_attributes = {kernel_metadata = "{}"}, operand_layouts = [dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>], result_layouts = [dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>]} : (tensor<i32>, tensor<65536xi32>, tensor<6x128xi32>, tensor<128x8x2x640xbf16>, tensor<2560x128x2x640xui16>) -> (tensor<128x8x2x512xbf16>, tensor<128x16x128xf32>)
  %355 = stablehlo.slice %arg5 [1:129] : (tensor<129xi32>) -> tensor<128xi32>
  %356 = stablehlo.slice %arg5 [0:128] : (tensor<129xi32>) -> tensor<128xi32>
  %357 = stablehlo.subtract %355, %356 : tensor<128xi32>
  %c_87 = stablehlo.constant dense<0> : tensor<i32>
  %358 = stablehlo.convert %c_87 : tensor<i32>
  %359 = stablehlo.broadcast_in_dim %358, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %360 = stablehlo.select %184, %357, %359 : tensor<128xi1>, tensor<128xi32>
  %361 = stablehlo.negate %360 : tensor<128xi32>
  %c_88 = stablehlo.constant dense<32> : tensor<i32>
  %362 = stablehlo.convert %c_88 : tensor<i32>
  %363 = stablehlo.broadcast_in_dim %362, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %364 = stablehlo.divide %361, %363 : tensor<128xi32>
  %365 = stablehlo.sign %361 : tensor<128xi32>
  %366 = stablehlo.sign %362 : tensor<i32>
  %367 = stablehlo.broadcast_in_dim %366, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %368 = stablehlo.compare NE, %365, %367, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %369 = stablehlo.broadcast_in_dim %362, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %370 = stablehlo.remainder %361, %369 : tensor<128xi32>
  %c_89 = stablehlo.constant dense<0> : tensor<i32>
  %371 = stablehlo.broadcast_in_dim %c_89, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %372 = stablehlo.compare NE, %370, %371, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %373 = stablehlo.and %368, %372 : tensor<128xi1>
  %c_90 = stablehlo.constant dense<1> : tensor<i32>
  %374 = stablehlo.broadcast_in_dim %c_90, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %375 = stablehlo.subtract %364, %374 : tensor<128xi32>
  %376 = stablehlo.select %373, %375, %364 : tensor<128xi1>, tensor<128xi32>
  %377 = stablehlo.negate %376 : tensor<128xi32>
  %c_91 = stablehlo.constant dense<0> : tensor<i32>
  %378 = stablehlo.broadcast_in_dim %c_91, dims = [] : (tensor<i32>) -> tensor<i32>
  %379 = "stablehlo.reduce_window"(%377, %378) <{base_dilations = array<i64: 1>, padding = dense<[[127, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 128>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<128xi32>, tensor<i32>) -> tensor<128xi32>
  %380 = stablehlo.iota dim = 0 : tensor<68xi32>
  %381 = stablehlo.broadcast_in_dim %379, dims = [0] : (tensor<128xi32>) -> tensor<128x1xi32>
  %382 = stablehlo.broadcast_in_dim %380, dims = [1] : (tensor<68xi32>) -> tensor<1x68xi32>
  %383 = stablehlo.broadcast_in_dim %381, dims = [0, 1] : (tensor<128x1xi32>) -> tensor<128x68xi32>
  %384 = stablehlo.broadcast_in_dim %382, dims = [0, 1] : (tensor<1x68xi32>) -> tensor<128x68xi32>
  %385 = stablehlo.compare LE, %383, %384, SIGNED : (tensor<128x68xi32>, tensor<128x68xi32>) -> tensor<128x68xi1>
  %386 = stablehlo.convert %385 : (tensor<128x68xi1>) -> tensor<128x68xi32>
  %c_92 = stablehlo.constant dense<0> : tensor<i32>
  %387 = stablehlo.reduce(%386 init: %c_92) applies stablehlo.add across dimensions = [0] : (tensor<128x68xi32>, tensor<i32>) -> tensor<68xi32>
  %c_93 = stablehlo.constant dense<127> : tensor<i32>
  %388 = stablehlo.broadcast_in_dim %c_93, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %389 = stablehlo.minimum %387, %388 : tensor<68xi32>
  %c_94 = stablehlo.constant dense<0> : tensor<i32>
  %390 = stablehlo.broadcast_in_dim %c_94, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %391 = stablehlo.compare LT, %389, %390, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_95 = stablehlo.constant dense<129> : tensor<i32>
  %392 = stablehlo.broadcast_in_dim %c_95, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %393 = stablehlo.add %389, %392 : tensor<68xi32>
  %394 = stablehlo.select %391, %393, %389 : tensor<68xi1>, tensor<68xi32>
  %395 = stablehlo.broadcast_in_dim %394, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %396 = "stablehlo.gather"(%arg5, %395) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<129xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %c_96 = stablehlo.constant dense<0> : tensor<i32>
  %397 = stablehlo.broadcast_in_dim %c_96, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %398 = stablehlo.compare LT, %389, %397, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_97 = stablehlo.constant dense<128> : tensor<i32>
  %399 = stablehlo.broadcast_in_dim %c_97, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %400 = stablehlo.add %389, %399 : tensor<68xi32>
  %401 = stablehlo.select %398, %400, %389 : tensor<68xi1>, tensor<68xi32>
  %402 = stablehlo.broadcast_in_dim %401, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %403 = "stablehlo.gather"(%379, %402) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %404 = stablehlo.subtract %380, %403 : tensor<68xi32>
  %c_98 = stablehlo.constant dense<0> : tensor<i32>
  %405 = stablehlo.broadcast_in_dim %c_98, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %406 = stablehlo.compare LT, %389, %405, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_99 = stablehlo.constant dense<128> : tensor<i32>
  %407 = stablehlo.broadcast_in_dim %c_99, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %408 = stablehlo.add %389, %407 : tensor<68xi32>
  %409 = stablehlo.select %406, %408, %389 : tensor<68xi1>, tensor<68xi32>
  %410 = stablehlo.broadcast_in_dim %409, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %411 = "stablehlo.gather"(%377, %410) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %412 = stablehlo.add %404, %411 : tensor<68xi32>
  %c_100 = stablehlo.constant dense<32> : tensor<i32>
  %413 = stablehlo.broadcast_in_dim %c_100, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %414 = stablehlo.multiply %412, %413 : tensor<68xi32>
  %415 = stablehlo.add %396, %414 : tensor<68xi32>
  %c_101 = stablehlo.constant dense<1> : tensor<i32>
  %416 = stablehlo.broadcast_in_dim %c_101, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %417 = stablehlo.add %389, %416 : tensor<68xi32>
  %c_102 = stablehlo.constant dense<0> : tensor<i32>
  %418 = stablehlo.broadcast_in_dim %c_102, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %419 = stablehlo.compare LT, %417, %418, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_103 = stablehlo.constant dense<129> : tensor<i32>
  %420 = stablehlo.broadcast_in_dim %c_103, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %421 = stablehlo.add %417, %420 : tensor<68xi32>
  %422 = stablehlo.select %419, %421, %417 : tensor<68xi1>, tensor<68xi32>
  %423 = stablehlo.broadcast_in_dim %422, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %424 = "stablehlo.gather"(%arg5, %423) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<129xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %425 = stablehlo.subtract %424, %415 : tensor<68xi32>
  %c_104 = stablehlo.constant dense<0> : tensor<i32>
  %c_105 = stablehlo.constant dense<32> : tensor<i32>
  %426 = stablehlo.convert %c_104 : tensor<i32>
  %427 = stablehlo.broadcast_in_dim %426, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %428 = stablehlo.maximum %427, %425 : tensor<68xi32>
  %429 = stablehlo.convert %c_105 : tensor<i32>
  %430 = stablehlo.broadcast_in_dim %429, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %431 = stablehlo.minimum %430, %428 : tensor<68xi32>
  %432 = stablehlo.slice %379 [127:128] : (tensor<128xi32>) -> tensor<1xi32>
  %433 = stablehlo.reshape %432 : (tensor<1xi32>) -> tensor<i32>
  %434 = stablehlo.broadcast_in_dim %433, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %435 = stablehlo.compare LT, %380, %434, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %436 = stablehlo.add %415, %431 : tensor<68xi32>
  %c_106 = stablehlo.constant dense<1> : tensor<i32>
  %437 = stablehlo.broadcast_in_dim %c_106, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %438 = stablehlo.subtract %436, %437 : tensor<68xi32>
  %c_107 = stablehlo.constant dense<0> : tensor<i32>
  %c_108 = stablehlo.constant dense<127> : tensor<i32>
  %439 = stablehlo.convert %c_107 : tensor<i32>
  %440 = stablehlo.broadcast_in_dim %439, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %441 = stablehlo.maximum %440, %438 : tensor<68xi32>
  %442 = stablehlo.convert %c_108 : tensor<i32>
  %443 = stablehlo.broadcast_in_dim %442, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %444 = stablehlo.minimum %443, %441 : tensor<68xi32>
  %c_109 = stablehlo.constant dense<0> : tensor<i32>
  %445 = stablehlo.broadcast_in_dim %c_109, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %446 = stablehlo.compare LT, %444, %445, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_110 = stablehlo.constant dense<128> : tensor<i32>
  %447 = stablehlo.broadcast_in_dim %c_110, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %448 = stablehlo.add %444, %447 : tensor<68xi32>
  %449 = stablehlo.select %446, %448, %444 : tensor<68xi1>, tensor<68xi32>
  %450 = stablehlo.broadcast_in_dim %449, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %451 = "stablehlo.gather"(%177, %450) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %c_111 = stablehlo.constant dense<0> : tensor<i32>
  %452 = stablehlo.convert %c_111 : tensor<i32>
  %453 = stablehlo.broadcast_in_dim %452, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %454 = stablehlo.select %435, %451, %453 : tensor<68xi1>, tensor<68xi32>
  %c_112 = stablehlo.constant dense<0> : tensor<i32>
  %455 = stablehlo.broadcast_in_dim %c_112, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %456 = stablehlo.compare EQ, %454, %455, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %457 = stablehlo.iota dim = 0 : tensor<68xi32>
  %458:2 = "stablehlo.sort"(%456, %457) <{dimension = 0 : i64, is_stable = true}> ({
  ^bb0(%arg7: tensor<i1>, %arg8: tensor<i1>, %arg9: tensor<i32>, %arg10: tensor<i32>):
    %549 = stablehlo.compare LT, %arg7, %arg8, UNSIGNED : (tensor<i1>, tensor<i1>) -> tensor<i1>
    stablehlo.return %549 : tensor<i1>
  }) : (tensor<68xi1>, tensor<68xi32>) -> (tensor<68xi1>, tensor<68xi32>)
  %459 = stablehlo.negate %454 : tensor<68xi32>
  %c_113 = stablehlo.constant dense<1024> : tensor<i32>
  %460 = stablehlo.convert %c_113 : tensor<i32>
  %461 = stablehlo.broadcast_in_dim %460, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %462 = stablehlo.divide %459, %461 : tensor<68xi32>
  %463 = stablehlo.sign %459 : tensor<68xi32>
  %464 = stablehlo.sign %460 : tensor<i32>
  %465 = stablehlo.broadcast_in_dim %464, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %466 = stablehlo.compare NE, %463, %465, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %467 = stablehlo.broadcast_in_dim %460, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %468 = stablehlo.remainder %459, %467 : tensor<68xi32>
  %c_114 = stablehlo.constant dense<0> : tensor<i32>
  %469 = stablehlo.broadcast_in_dim %c_114, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %470 = stablehlo.compare NE, %468, %469, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %471 = stablehlo.and %466, %470 : tensor<68xi1>
  %c_115 = stablehlo.constant dense<1> : tensor<i32>
  %472 = stablehlo.broadcast_in_dim %c_115, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %473 = stablehlo.subtract %462, %472 : tensor<68xi32>
  %474 = stablehlo.select %471, %473, %462 : tensor<68xi1>, tensor<68xi32>
  %c_116 = stablehlo.constant dense<0> : tensor<i32>
  %475 = stablehlo.broadcast_in_dim %c_116, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %476 = stablehlo.compare LT, %458#1, %475, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_117 = stablehlo.constant dense<68> : tensor<i32>
  %477 = stablehlo.broadcast_in_dim %c_117, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %478 = stablehlo.add %458#1, %477 : tensor<68xi32>
  %479 = stablehlo.select %476, %478, %458#1 : tensor<68xi1>, tensor<68xi32>
  %480 = stablehlo.broadcast_in_dim %479, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %481 = "stablehlo.gather"(%474, %480) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<68xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %482 = stablehlo.negate %481 : tensor<68xi32>
  %c_118 = stablehlo.constant dense<0> : tensor<i32>
  %483 = stablehlo.broadcast_in_dim %c_118, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %484 = stablehlo.compare LT, %389, %483, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_119 = stablehlo.constant dense<128> : tensor<i32>
  %485 = stablehlo.broadcast_in_dim %c_119, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %486 = stablehlo.add %389, %485 : tensor<68xi32>
  %487 = stablehlo.select %484, %486, %389 : tensor<68xi1>, tensor<68xi32>
  %488 = stablehlo.broadcast_in_dim %487, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %489 = "stablehlo.gather"(%arg4, %488) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<128xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %c_120 = stablehlo.constant dense<1> : tensor<i32>
  %490 = stablehlo.broadcast_in_dim %c_120, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %491 = stablehlo.add %389, %490 : tensor<68xi32>
  %c_121 = stablehlo.constant dense<0> : tensor<i32>
  %492 = stablehlo.broadcast_in_dim %c_121, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %493 = stablehlo.compare LT, %491, %492, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_122 = stablehlo.constant dense<129> : tensor<i32>
  %494 = stablehlo.broadcast_in_dim %c_122, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %495 = stablehlo.add %491, %494 : tensor<68xi32>
  %496 = stablehlo.select %493, %495, %491 : tensor<68xi1>, tensor<68xi32>
  %497 = stablehlo.broadcast_in_dim %496, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %498 = "stablehlo.gather"(%arg5, %497) <{dimension_numbers = #stablehlo.gather<collapsed_slice_dims = [0], start_index_map = [0], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 1>}> : (tensor<129xi32>, tensor<68x1xi32>) -> tensor<68xi32>
  %499 = stablehlo.subtract %489, %498 : tensor<68xi32>
  %500 = stablehlo.add %499, %415 : tensor<68xi32>
  %501 = stablehlo.broadcast_in_dim %389, dims = [1] : (tensor<68xi32>) -> tensor<1x68xi32>
  %502 = stablehlo.broadcast_in_dim %415, dims = [1] : (tensor<68xi32>) -> tensor<1x68xi32>
  %503 = stablehlo.broadcast_in_dim %431, dims = [1] : (tensor<68xi32>) -> tensor<1x68xi32>
  %504 = stablehlo.broadcast_in_dim %454, dims = [1] : (tensor<68xi32>) -> tensor<1x68xi32>
  %505 = stablehlo.broadcast_in_dim %500, dims = [1] : (tensor<68xi32>) -> tensor<1x68xi32>
  %506 = stablehlo.concatenate %501, %502, %503, %504, %505, dim = 0 : (tensor<1x68xi32>, tensor<1x68xi32>, tensor<1x68xi32>, tensor<1x68xi32>, tensor<1x68xi32>) -> tensor<5x68xi32>
  %c_123 = stablehlo.constant dense<0> : tensor<i32>
  %507 = stablehlo.broadcast_in_dim %c_123, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %508 = stablehlo.compare LT, %458#1, %507, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %c_124 = stablehlo.constant dense<68> : tensor<i32>
  %509 = stablehlo.broadcast_in_dim %c_124, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %510 = stablehlo.add %458#1, %509 : tensor<68xi32>
  %511 = stablehlo.select %508, %510, %458#1 : tensor<68xi1>, tensor<68xi32>
  %512 = stablehlo.broadcast_in_dim %511, dims = [0] : (tensor<68xi32>) -> tensor<68x1xi32>
  %513 = "stablehlo.gather"(%506, %512) <{dimension_numbers = #stablehlo.gather<offset_dims = [0], collapsed_slice_dims = [1], start_index_map = [1], index_vector_dim = 1>, indices_are_sorted = false, slice_sizes = array<i64: 5, 1>}> : (tensor<5x68xi32>, tensor<68x1xi32>) -> tensor<5x68xi32>
  %c_125 = stablehlo.constant dense<0> : tensor<i32>
  %514 = stablehlo.broadcast_in_dim %c_125, dims = [] : (tensor<i32>) -> tensor<i32>
  %515 = "stablehlo.reduce_window"(%482, %514) <{base_dilations = array<i64: 1>, padding = dense<[[67, 0]]> : tensor<1x2xi64>, window_dilations = array<i64: 1>, window_dimensions = array<i64: 68>, window_strides = array<i64: 1>}> ({
  ^bb0(%arg7: tensor<i32>, %arg8: tensor<i32>):
    %549 = stablehlo.add %arg7, %arg8 : tensor<i32>
    stablehlo.return %549 : tensor<i32>
  }) : (tensor<68xi32>, tensor<i32>) -> tensor<68xi32>
  %516 = stablehlo.subtract %515, %482 : tensor<68xi32>
  %517 = stablehlo.broadcast_in_dim %516, dims = [1] : (tensor<68xi32>) -> tensor<1x68xi32>
  %518 = stablehlo.concatenate %513, %517, dim = 0 : (tensor<5x68xi32>, tensor<1x68xi32>) -> tensor<6x68xi32>
  %c_126 = stablehlo.constant dense<0> : tensor<i32>
  %519 = stablehlo.broadcast_in_dim %c_126, dims = [] : (tensor<i32>) -> tensor<68xi32>
  %520 = stablehlo.compare GT, %454, %519, SIGNED : (tensor<68xi32>, tensor<68xi32>) -> tensor<68xi1>
  %521 = stablehlo.convert %520 : (tensor<68xi1>) -> tensor<68xi32>
  %c_127 = stablehlo.constant dense<0> : tensor<i32>
  %522 = stablehlo.reduce(%521 init: %c_127) applies stablehlo.add across dimensions = [0] : (tensor<68xi32>, tensor<i32>) -> tensor<i32>
  %523 = stablehlo.reshape %63 : (tensor<128x512xi32>) -> tensor<65536xi32>
  %524:2 = stablehlo.custom_call @tpu_custom_call(%522, %523, %518, %10, %arg2, %354#0, %354#1) {backend_config = "{\22custom_call_config\22: {\22body\22: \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YEOgQXBgEDSQM+BAMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHARsDSw1CBEYESgROBFIEFgQDAwEDAwEDAwEDAwEDAwEDAwELBwEbA00NBwoEWgReBGIEFgQzBQFBB2YEVgQqBAMDAQ8DBQMDAQ8DBRMGAQMBBwVqBG4EAwMBQwMFAwMBDwMFEwYBAwEHBXYEegQDAwEDAwENBwEFAwEFfgSCBAMDAVEDBQMDAQ8DBRMGAQMBBwWKBI4EAwMBAwMBCQcBBQMBBZIElgQDAwENAwEDAwEDAwEFBwERAwMFngSiBAMDAQkDAQcGAQMBB6YEqgSeBBUGAQMBBZoErgQDAwEDAwEFBwELAwMFsgS2BAMDAQMDAQUHAQcDAwWyBL4EAwMBAwMBBQcBBwMDBa4ExgQdBgEDAwXCBMoEEQYBAwMFzgS6BAkHAQUDAQWyBK4EBwYBAwEH0gTWBLIEAwMBHwMBCQcBBQMBBYYE3gQDAwEJAwENBwEFAwEF4gTmBAMDAR8DASkGAQMBBeoE7gQDAwEDAwEFBwEXAwMF6gT2BA8GAQMBA/oEAwMBAwMBBQcBBwMDBeoEAgUPBgEDAQMGBQ0HAQUDAQX+BAoFAwMBAwMBBQcBFwMDBe4EEgUPBgEDAQMWBQMDAQMDAQUHAQcDAwXuBB4FDwYBAwEDIgUNBwEFAwEFGgUmBQUHAQsDAwUOBSoFFQYBAwEF6gTuBAMDAQMDAQUHAQsDAwUyBTYFEQYBAwMFLgU6BQMDAQkDAQ0HAQUDAQXyBEIFBwYBAwEHPgVGBfIEAwMBKwMBJQYBAwEFSgVOBQMDAQMDAQ0HAQUDAQVSBVYFCQcBBQMBBVYFWgUDAwEJAwE3FAEHVgVeBWIFBQN7+wMBAQMDAR8DARsHAQUDAQVqBW4FDQcBBQMBBYYEcgUDAwEJAwEJBwEFAwEFdgV6BQMDAQ0DASkGAQMBBX4FggUDAwEDAwEFBwEXAwMFfgWKBQ8GAQMBA44FAwMBAwMBBQcBBwMDBX4FlgUPBgEDAQOaBQ0HAQUDAQWSBZ4FAwMBAwMBBQcBFwMDBYIFpgUPBgEDAQOqBQMDAQMDAQUHAQcDAwWCBbIFDwYBAwEDtgUNBwEFAwEFrgW6BQUHAQsDAwWiBb4FFQYBAwEFfgWCBQMDAQMDAQUHAQsDAwXGBcoFEQYBAwMFwgXOBQMDAQkDAQ0HAQUDAQWGBdYFBwYBAwEH0gXaBYYFAwMBLQMBJQYBAwEF4gXeBQMDAT0DARsHAQUDAQVyBOoFAwMBAwMBCQcBBQMBBe4F8gUJBwEFAwEF9gVqBRkGAQMFA/oFEwYBAwEFA/4FAwMBXwMBEQYBAwEFAgYGBgMDAS0DARsHAQUDAQUKBg4GAwMBLQMBGwcBBQMBBWoFFgYDAwEJAwELBwEZAw8HGx4G2gQXBgEDEQMiBgMDAQMDAQMDAQMDAQMDAQMDAQsHASkDOwsT2gQqBi4GMgYXBgEDPQM2BgMDAQMDAQMDAQMDAQsHAR0DPws6BhoGPgZCBuYFMQYBA0EDCS8GAQNDA0oGAwMBAwMBAwMBAwMBCwcBHQNFC04GEgZSBlYG5gUzBQFBB1oGRgYmBiEAATkGAQMBBVYFUgUhAAEDAQUhAAEDAwEJAwEJBwEFAwEFAX8FBwEHAwMFgSMPBgEDAQODAwMBAwMBBQcBCwMDBYWHLRQBA4kJA3XxAwMBCQMBCQcBBQMBBQECBAMDATkDBRkGAQMFAwYEEwYBAwEHBQoEDgQDAwE7AwUZBgEDBQMGBBMGAQMBBwUWBBoEAwMBDQMBAwMBAwMBBQcBEQMDBSIEJgQDAwEJAwEHBgEDAQcqBC4EIgQVBgEDAQUGBDIEAwMBAwMBBQcBCwMDBTYEOgQDAwEDAwEFBwEHAwMFNgRCBAMDAQMDAQUHAQcDAwUyBEoEHQYBAwMFRgROBBEGAQMDBVIEPgQJBwEFAwEFNgQyBAcGAQMBB1YEWgQ2BAMDAQ0DAQMDAQMDAQUHAREDAwViBGYEAwMBCQMBBwYBAwEHagRuBGIEFQYBAwEFBgRyBAMDAQMDAQUHAQsDAwV2BHoEAwMBAwMBBQcBBwMDBXYEggQDAwEDAwEFBwEHAwMFcgSKBB0GAQMDBYYEjgQRBgEDAwWSBH4ECQcBBQMBBXYEcgQHBgEDAQeWBJoEdgQDAwEDAwELBwEZAw8HG6IEngQXBgEDEQOmBAMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHASUDRw0VXgSuBLIEtgS6BBcGAQNJA74EAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCwcBGwNLDcIExgTKBM4E0gQeBAMDAQMDAQMDAQMDAQMDAQMDAQsHARsDTQ0HEgTaBN4E4gQeBDMFAUEH5gTWBKoEIQABAwEFIQABAwMBAwMBDQcBBQMBBXOLCQcBBQMBBYuNAwMBCQMBNxQBB4uPkQUDNgW+CgMBAQMDAQkDAQkHAQUDAQUCBAYEBQcBEQMDBQoEcwMDAQkDAQkHAQUDAQUBEgQHBgEDAQcOBBYEAQMDAQkDAQkHAQUDAQUCBB4EAwMBAwMBBwYBAwEHDgQmBCIEBQcBBwMDBRoEIw8GAQMBAy4EAwMBAwMBBQcBCwMDBTIENgQtFAEDOgQJA4ESAgMDAQ8DBRkGAQMFAxoEEwYBAwEHBTYJOgkDAwFDAwUZBgEDBQMaBBMGAQMBBwVCCUYJAwMBTwMBGwcBBQMBBSoETgkNBwEFAwEFSglSCQMDAVEDBRkGAQMFAxoEEwYBAwEHBVoJXgkJBwEFAwEFYgkqBAMDAQ0DAQMDAQMDAQUHAREDAwVqCW4JAwMBCQMBBwYBAwEHcgl2CWoJFQYBAwEFZgl6CQMDAQMDAQUHAQsDAwV+CYIJAwMBAwMBBQcBBwMDBX4JigkDAwEDAwEFBwEHAwMFegmSCR0GAQMDBY4JlgkRBgEDAwWaCYYJCQcBBQMBBX4JegkHBgEDAQeeCaIJfgkDAwEfAwEJBwEFAwEFVgmqCQMDAQkDAQ0HAQUDAQWuCbIJAwMBHwMBKQYBAwEFtgm6CQMDAQMDAQUHARcDAwW2CcIJDwYBAwEDxgkDAwEDAwEFBwEHAwMFtgnOCQ8GAQMBA9IJDQcBBQMBBcoJ1gkDAwEDAwEFBwEXAwMFugneCQ8GAQMBA+IJAwMBAwMBBQcBBwMDBboJ6gkPBgEDAQPuCQ0HAQUDAQXmCfIJBQcBCwMDBdoJ9gkVBgEDAQW2CboJAwMBAwMBBQcBCwMDBf4JAgoRBgEDAwX6CQYKAwMBCQMBDQcBBQMBBb4JDgoHBgEDAQcKChIKvgkDAwErAwElBgEDAQUWChoKAwMBAwMBDQcBBQMBBR4KIgoJBwEFAwEFIgomCgMDAQkDATcUAQciCioKLgoFA33/AwEBAwMBHwMBGwcBBQMBBTYKOgoNBwEFAwEFVgk+CgMDAQkDAQkHAQUDAQVCCkYKAwMBDQMBKQYBAwEFSgpOCgMDAQMDAQUHARcDAwVKClYKDwYBAwEDWgoDAwEDAwEFBwEHAwMFSgpiCg8GAQMBA2YKDQcBBQMBBV4KagoDAwEDAwEFBwEXAwMFTgpyCg8GAQMBA3YKAwMBAwMBBQcBBwMDBU4KfgoPBgEDAQOCCg0HAQUDAQV6CoYKBQcBCwMDBW4KigoVBgEDAQVKCk4KAwMBAwMBBQcBCwMDBZIKlgoRBgEDAwWOCpoKAwMBCQMBDQcBBQMBBVIKogoHBgEDAQeeCqYKUgoDAwEtAwElBgEDAQWuCqoKAwMBPQMBGwcBBQMBBT4JtgoDAwErAwEbBwEFAwEFKgS+CgkHAQUDAQW6CsIKCQcBBQMBBcYKNgoZBgEDBQPKChMGAQMBBQPOCgMDAV8DAREGAQMBBdIK1goDAwEtAwEbBwEFAwEF2greCgMDAS0DARsHAQUDAQU2CuYKAwMBCQMBCwcBGQMPBxvuCqYJFwYBAxED8goDAwEDAwEDAwEDAwEDAwEDAwELBwEpAzsLE6YJ+gr+CgILFwYBAz0DBgsDAwEDAwEDAwEDAwELBwEdAz8LCgvqCg4LEguyCjEGAQNBAwkvBgEDQwMaCwMDAQMDAQMDAQMDAQsHAR0DRQseC+IKIgsmC7IKMwUBQQcqCxYL9gohAAE5BgEDAQUiCh4KIQABAwEFIQABAwMBAwMBBQcBEQMDBQIEPgQPBgEDAQNCBAMDAQMDAQUHAQsDAwVGBEoELRQBA04ECQNx6QMDATkDBRkGAQMFAwETBgEDAQcFNgk6CQMDATsDBRkGAQMFAwETBgEDAQcFQglGCQMDAQ0DAQMDAQMDAQUHAREDAwVOCVIJAwMBCQMBBwYBAwEHVglaCU4JFQYBAwEFAV4JAwMBAwMBBQcBCwMDBWIJZgkDAwEDAwEFBwEHAwMFYgluCQMDAQMDAQUHAQcDAwVeCXYJHQYBAwMFcgl6CREGAQMDBX4JagkJBwEFAwEFYgleCQcGAQMBB4IJhgliCQMDAQ0DAQMDAQMDAQUHAREDAwWOCZIJAwMBCQMBBwYBAwEHlgmaCY4JFQYBAwEFAZ4JAwMBAwMBBQcBCwMDBaIJpgkDAwEDAwEFBwEHAwMFogmuCQMDAQMDAQUHAQcDAwWeCbYJHQYBAwMFsgm6CREGAQMDBb4JqgkJBwEFAwEFogmeCQcGAQMBB8IJxgmiCQMDAQMDAQsHARkDDwcbzgnKCRcGAQMRA9IJAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCwcBJQNHDRWKCdoJ3gniCeYJFwYBA0kD6gkDAwEDAwEDAwEDAwEDAwEDAwEDAwEDAwELBwEbA0sN7gnyCfYJ+gn+CUoJAwMBAwMBAwMBAwMBAwMBAwMBCwcBGwNNDQc+CQYKCgoOCkoJKwUBNQcSCgIK1gkhAAEDAQUhAAEDAwEPAwUZBgEDBQMBEwYBAwEHBVIEVgQDAwFDAwUZBgEDBQMBEwYBAwEHBV4EYgQDAwFPAwEbBwEFAwEFAgRqBA0HAQUDAQVmBG4EAwMBUQMFGQYBAwUDARMGAQMBBwV2BHoECQcBBQMBBX4EAgQDAwENAwEDAwEDAwEFBwERAwMFhgSKBAMDAQkDAQcGAQMBB44EkgSGBBUGAQMBBYIElgQDAwEDAwEFBwELAwMFmgSeBAMDAQMDAQUHAQcDAwWaBKYEAwMBAwMBBQcBBwMDBZYErgQdBgEDAwWqBLIEEQYBAwMFtgSiBAkHAQUDAQWaBJYEBwYBAwEHugS+BJoEAwMBHwMBCQcBBQMBBXIExgQDAwEJAwENBwEFAwEFygTOBAMDAR8DASkGAQMBBdIE1gQDAwEDAwEFBwEXAwMF0gTeBA8GAQMBA+IEAwMBAwMBBQcBBwMDBdIE6gQPBgEDAQPuBA0HAQUDAQXmBPIEAwMBAwMBBQcBFwMDBdYE+gQPBgEDAQP+BAMDAQMDAQUHAQcDAwXWBAYFDwYBAwEDCgUNBwEFAwEFAgUOBQUHAQsDAwX2BBIFFQYBAwEF0gTWBAMDAQMDAQUHAQsDAwUaBR4FEQYBAwMFFgUiBQMDAQkDAQ0HAQUDAQXaBCoFBwYBAwEHJgUuBdoEAwMBKwMBJQYBAwEFMgU2BQMDAQMDAQ0HAQUDAQU6BT4FCQcBBQMBBT4FQgUDAwEJAwE3FAEHPgVGBUoFBQN9/wMBAQMDAR8DARsHAQUDAQU2CToJDQcBBQMBBXIEPgkDAwEJAwEJBwEFAwEFQglGCQMDAQ0DASkGAQMBBUoJTgkDAwEDAwEFBwEXAwMFSglWCQ8GAQMBA1oJAwMBAwMBBQcBBwMDBUoJYgkPBgEDAQNmCQ0HAQUDAQVeCWoJAwMBAwMBBQcBFwMDBU4JcgkPBgEDAQN2CQMDAQMDAQUHAQcDAwVOCX4JDwYBAwEDggkNBwEFAwEFegmGCQUHAQsDAwVuCYoJFQYBAwEFSglOCQMDAQMDAQUHAQsDAwWSCZYJEQYBAwMFjgmaCQMDAQkDAQ0HAQUDAQVSCaIJBwYBAwEHngmmCVIJAwMBLQMBJQYBAwEFrgmqCQMDAT0DARsHAQUDAQVaBLYJAwMBKwMBGwcBBQMBBQIEvgkJBwEFAwEFugnCCQkHAQUDAQXGCTYJGQYBAwUDygkTBgEDAQUDzgkDAwFfAwERBgEDAQXSCdYJAwMBLQMBGwcBBQMBBdoJ3gkDAwEtAwEbBwEFAwEFNgnmCQMDAQkDAQsHARkDDwcb7gnCBBcGAQMRA/IJAwMBAwMBAwMBAwMBAwMBAwMBCwcBKQM7CxPCBPoJ/gkCChcGAQM9AwYKAwMBAwMBAwMBAwMBCwcBHQM/CwoK6gkOChIKsgkxBgEDQQMJLwYBA0MDGgoDAwEDAwEDAwEDAwELBwEdA0ULHgriCSIKJgqyCSsFATUHKgoWCvYJIQABOQYBAwEFPgU6BQMDAU8DARsHAQUDAQUCBFIFDQcBBQMBBS9WBQMDAVEDBRkGAQMFAwETBgEDAQcFXgViBQkHAQUDAQVmBQIEAwMBDQMBAwMBAwMBBQcBEQMDBW4FcgUDAwEJAwEHBgEDAQd2BXoFbgUVBgEDAQVqBX4FAwMBAwMBBQcBCwMDBYIFhgUDAwEDAwEFBwEHAwMFggWOBQMDAQMDAQUHAQcDAwV+BZYFHQYBAwMFkgWaBREGAQMDBZ4FigUJBwEFAwEFggV+BQcGAQMBB6IFpgWCBTEGAQN5AxMDAwEDAwEDAwEDAwEDAwEDAwELBwEpA3sLrgWqBbIFtgW6BRcGAQN9A74FLwYBA38DwgUDAwEPAwUDAwEPAwUjBgEDgQfGBcoFzgU9BgEDNwPSBScDAXMDNR8GAQM1A1oFBQcBBwM5BdoF3gUnAwE3AzUDAwHpAwEfBgEDNQPqBQUHAQcDOQXmBe4FEQYBAzkF4gXyBQMDAQMDAVsGAQMHA/oFHwYBAzcD/gUHBgEDNwf2BdYFAgYDAwENAwEDAwEDAwEFBwERAwMFCgYOBgMDAQkDAQcGAQMBBxIGFgYKBhUGAQMBBQEaBgMDAQMDAQUHAQsDAwUeBiIGAwMBAwMBBQcBBwMDBR4GKgYDAwEDAwEFBwEHAwMFGgYyBh0GAQMDBS4GNgYRBgEDAwU6BiYGCQcBBQMBBR4GGgYHBgEDAQc+BkIGHgYxBgEDgwMVAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCwcBJQOFDUoGRgZOBlIGVgZaBhcGAQOHA14GLwYBA4kDYgYDAwEPAwUDAwEPAwUjBgEDiwdmBmoGbgY9BgEDjQNyBkMBAe0DAwECAgMZRQcBCgIDGQd2BgYGegZHAAEDAwEOAgMJHwYBAxkDggY/BwEhAxkFfgaGBgMDAT0DARsHAQUDAQUpjgYDAwErAwEbBwEFAwEFAgSWBgMDAQMDAQkHAQUDAQWaBp4GAwMBUwMBJQYBAwEFogamBgkHAQUDAQWSBqoGGQYBAwUDrgYTBgEDAQUDsgYDAwE9AwEbBwEFAwEFKboGAwMBKwMBGwcBBQMBBQIEwgYDAwEJAwEJBwEFAwEFxgbKBgMDAVMDASUGAQMBBc4G0gYJBwEFAwEFvgbWBhkGAQMFA9oGEwYBAwEFA94GAwMBPQMBGwcBBQMBBSnmBgMDASsDARsHAQUDAQUCBO4GAwMBDQMBCQcBBQMBBfIG9gYDAwFTAwElBgEDAQX6Bv4GCQcBBQMBBeoGAgcZBgEDBQMGBxMGAQMBBQMKBwMDAT0DARsHAQUDAQUpEgcDAwErAwEbBwEFAwEFAgQaBwMDAUkDAQkHAQUDAQUeByIHAwMBUwMBJQYBAwEFJgcqBwkHAQUDAQUWBy4HGQYBAwUDMgcTBgEDAQUDNgcDAwFLAwE7BgEDAQW2Bj4HAwMBHwMBGwcBBQMBBUIHRgcnAwE3AxMfBgEDEwNKBwkHAQUDEwVSB04HAwMBSwMBOwYBAwEF4gZaBwMDAR8DARsHAQUDAQVeB2IHJwMBNwMTHwYBAxMDZgcJBwEFAxMFbgdqBwMDAUsDATsGAQMBBQ4HdgcDAwEfAwEbBwEFAwEFegd+BycDATcDEx8GAQMTA4IHCQcBBQMTBYoHhgcDAwFLAwE7BgEDAQU6B5IHAwMBHwMBGwcBBQMBBZYHmgcnAwE3AxMfBgEDEwOeBwkHAQUDEwWmB6IHQQcBXQMLCVYHcgeOB6oHJwMBcwMLAwMBSwMBHwYBAwsDtgcpBgEDCwWyB7oHAwMBAwMBHwYBAwsDwgcFBwEXAxsFsgfGBw8GAQMLA8oHAwMBAwMBHwYBAwsD0gcFBwEHAxsFsgfWBw8GAQMLA9oHDQcBBQMLBc4H3gcDAwEDAwEFBwEXAwMFtgfmBw8GAQMBA+oHAwMBAwMBBQcBBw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MBDwMFIwYBAxcHIZ+hVwYBA20Doz0GAQNjA6UDAwENAwEDAwEDAwEFBwERAwMFqasDAwEJAwEHBgEDAQetr6kVBgEDAQUBsQMDAQMDAQUHAQsDAwWztQMDAQMDAQUHAQcDAwWzuQMDAQMDAQUHAQcDAwWxvR0GAQMDBbu/EQYBAwMFwbcJBwEFAwEFs7EHBgEDAQfDxbMxBgEDbwMXAwMBAwMBAwMBAwMBAwMBAwMBAwMBAwMBCwcBJQNxDcnHy83P0RcGAQNzA9MvBgEDdQPVAwMBDwMFAwMBDwMFIwYBA2MH19nbNQUBRwmn19nbJwMBNwNlAwMBAwMBHwYBA2UD4QUHAREDdwXf4wMDAQ8DBQMDAQ8DBSMGAQMNBx3n6QMDAQ8DBQMDAQ8DBSMGAQMNBx/t7wcGAQMNB+Xr8QMDAQ0DAQMDAQMDAQUHAREDAwX19wMDAQkDAQcGAQMBB/n79RUGAQMBBQH9AwMBAwMBBQcBCwMDBf8CAgMDAQMDAQUHAQcDAwX/CgIDAwEDAwEFBwEHAwMF/RICHQYBAwMFDgIWAhEGAQMDBRoCBgIJBwEFAwEF//0HBgEDAQceAiIC/wMDAQMDAQMDAQMDAQMDAQMDAQsHASkDIQsZJgIqAi4CMgIXBgEDIwM2Ai8GAQMfAzoCAwMBDwMFAwMBDwMFIwYBAw0HPgJCAkYCNQUBRwnzPgJCAkYCAwMBOQMFGQYBAwUDARMGAQMBBwVOAlICAwMBOwMFGQYBAwUDARMGAQMBBwVaAl4CAwMBDQMBAwMBAwMBBQcBEQMDBWYCagIDAwEJAwEHBgEDAQduAnICZgIVBgEDAQUBdgIDAwEDAwEFBwELAwMFegJ+AgMDAQMDAQUHAQcDAwV6AoYCAwMBAwMBBQcBBwMDBXYCjgIdBgEDAwWKApICEQYBAwMFlgKCAgkHAQUDAQV6AnYCBwYBAwEHmgKeAnoCAwMBDQMBAwMBAwMBBQcBEQMDBaYCqgIDAwEJAwEHBgEDAQeuArICpgIVBgEDAQUBtgIDAwEDAwEFBwELAwMFugK+AgMDAQMDAQUHAQcDAwW6AsYCAwMBAwMBBQcBBwMDBbYCzgIdBgEDAwXKAtICEQYBAwMF1gLCAgkHAQUDAQW6ArYCBwYBAwEH2gLeAroCAwMBDQMBCwcBGQMPBxvmAuICFwYBAxED6gIDAwEDAwEDAwEDAwEDAwEDAwELBwEbAykND1YC8gL2AvoCYgIDAwEDAwEDAwEDAwEDAwEDAwEDAwEDAwELBwElAysNF6ICAgMGAwoDDgMXBgEDLQMSAwMDAQMDAQMDAQMDAQMDAQMDAQMDAQMDAQsHARsDLw0WAxoDHgMiAyYDYgIzBQFBByoD/gLuAgMDAQ0DAQMDAQMDAQUHAREDAwUuAzIDAwMBCQMBBwYBAwEHNgM6Ay4DFQYBAwEFAT4DAwMBAwMBBQcBCwMDBUIDRgMDAwEDAwEFBwEHAwMFQgNOAwMDAQMDAQUHAQcDAwU+A1YDHQYBAwMFUgNaAxEGAQMDBV4DSgMJBwEFAwEFQgM+AwcGAQMBB2IDZgNCAwMDAQ0DAQMDAQMDAQUHAREDAwVuA3IDAwMBCQMBBwYBAwEHdgN6A24DFQYBAwEFAX4DAwMBAwMBBQcBCwMDBYIDhgMDAwEDAwEFBwEHAwMFggOOAwMDAQMDAQUHAQcDAwV+A5YDHQYBAwMFkgOaAxEGAQMDBZ4DigMJBwEFAwEFggN+AwcGAQMBB6IDpgOCAwMDAUkDAQsHARkDDwcbrgOqAxcGAQMRA7IDAwMBAwMBAwMBAwMBCwcBHQMxCxFWAroDvgNiAgMDAQMDAQMDAQMDAQMDAQMDAQsHASkDIQsZagPGA8oDzgMXBgEDIwPSAwMDAQMDAQMDAQMDAQMDAQMDAQsHAR0DMwvWA9oD3gPiA2ICMwUBQQfmA8IDtgMDAwEJAwENBwEFAwEFI+oDBQcBEQMDBQHuAw8GAQMBA/IDAwMBAwMBBQcBCwMDBfYD+gMtFAED/gMJA9mCAwMDAQkDAQUHAVkDAwUBAgQPBgEDAQMGBAMDAQMDAQUHAQsDAwUKBA4ELRQBAxIECQPTYgMDAwEJAwENBwEFAwEFAbIFAwMBOQMFGQYBAwUDtgUTBgEDAQcFugW+BQMDATsDBRkGAQMFA7YFEwYBAwEHBcYFygUDAwENAwEDAwEDAwEFBwERAwMF0gXWBQMDAQkDAQcGAQMBB9oF3gXSBRUGAQMBBbYF4gUDAwEDAwEFBwELAwMF5gXqBQMDAQMDAQUHAQcDAwXmBfIFAwMBAwMBBQcBBwMDBeIF+gUdBgEDAwX2Bf4FEQYBAwMFAgbuBQkHAQUDAQXmBeIFBwYBAwEHBgYKBuYFAwMBDQMBAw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VfbW9zYWljAHRwdQBhcml0aAB2ZWN0b3IAbW9kdWxlAGFyaXRoLmNvbnN0YW50AGFyaXRoLmNtcGkAYXJpdGguc2VsZWN0AGFyaXRoLmFkZGkAdHB1Lm1lbXJlZl9zbGljZQBhcml0aC5zdWJpAGFyaXRoLmV4dHVpAGFyaXRoLmFuZGkAbWVtcmVmLmxvYWQAYXJpdGgucmVtc2kAdHB1Lm1lbXJlZl9zcXVlZXplAGFyaXRoLmluZGV4X2Nhc3QAYXJpdGgubXVsaQBhcml0aC54b3JpAHZlY3Rvci5icm9hZGNhc3QAc2NmLnlpZWxkAHZlY3Rvci5sb2FkAGFyaXRoLm1pbnNpAHRwdS5pb3RhAGFyaXRoLmRpdnNpAHRwdS53YWl0X2RtYQBzY2YuaWYAdHB1Lm1lbXJlZl9yZXNoYXBlAHRwdS5tZW1yZWZfYml0Y2FzdAB0cHUuZW5xdWV1ZV9kbWEAdHB1LnZlY3Rvcl9zdG9yZQBzY2YuZm9yAGFyaXRoLm1heHNpAGFyaXRoLnNocnNpAHRwdS5iaXRjYXN0AGFyaXRoLm11bGYAdHB1LmNvbmNhdGVuYXRlAHRwdS50cmFjZV9zdGFydAB0cHUubWF0bXVsAHRwdS50cmFjZV9zdG9wAHZlY3Rvci5tdWx0aV9yZWR1Y3Rpb24AdmVjdG9yLnNoYXBlX2Nhc3QAYXJpdGguc3ViZgBtYXRoLmV4cABhcml0aC5hZGRmAGZ1bmMuZnVuYwB0cHUuaXRlcmF0aW9uX2JvdW5kAGFyaXRoLnRydW5jZgBmdW5jLnJldHVybgBhcml0aC5zaXRvZnAAYXJpdGgub3JpAGFyaXRoLm1heGltdW1mAHZlY3Rvci5leHRyYWN0X3N0cmlkZWRfc2xpY2UAdmFsdWUAb3BlcmFuZFNlZ21lbnRTaXplcwBwcmVkaWNhdGUAZmFzdG1hdGgAc3ltX25hbWUAYXR0ZW5kX2xhdGVudF9wYXJ0X3Byb21wdHMAc3RyaWRlcwBkaW1lbnNpb25zAHByaW9yaXR5AHN0cmljdF9vcmRlcmluZwBsZXZlbABtZXNzYWdlAGRpbWVuc2lvbl9udW1iZXJzAHRyYW5zcG9zZV9saHMAdHJhbnNwb3NlX2xoc19oaW50AHRyYW5zcG9zZV9yaHMAa2luZAByZWR1Y3Rpb25fZGltcwBzdGFibGVfbW9zYWljLnZlcnNpb24AZGltZW5zaW9uX3NlbWFudGljcwBmdW5jdGlvbl90eXBlAGl0ZXJhdGlvbl9ib3VuZHMAc2NhbGFyX3ByZWZldGNoAHNjcmF0Y2hfb3BlcmFuZHMAdHB1LmNvcmVfdHlwZQB3aW5kb3dfcGFyYW1zAGRpbQBvdmVyZmxvd0ZsYWdzAGFkZAB3YWl0X3RhcmdldABuZCxtZC0+bm0AZGltZW5zaW9uAG9mZnNldHMAc2l6ZXMAbm0sbWQtPm5kAA==\22, \22serialization_format\22: 1, \22needs_layout_passes\22: true, \22disable_bounds_checks\22: true, \22disable_semaphore_checks\22: true}, \22scoped_memory_configs\22: [{\22memory_space\22:1, \22offset\22: 0, \22size\22: 16777216}]}", kernel_name = "attend_latent_part_prompts", mhlo.frontend_attributes = {kernel_metadata = "{}"}, operand_layouts = [dense<> : tensor<0xindex>, dense<0> : tensor<1xindex>, dense<[1, 0]> : tensor<2xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>], output_operand_aliases = [#stablehlo.output_operand_alias<output_tuple_indices = [0], operand_index = 5, operand_tuple_indices = []>, #stablehlo.output_operand_alias<output_tuple_indices = [1], operand_index = 6, operand_tuple_indices = []>], result_layouts = [dense<[3, 2, 1, 0]> : tensor<4xindex>, dense<[2, 1, 0]> : tensor<3xindex>]} : (tensor<i32>, tensor<65536xi32>, tensor<6x68xi32>, tensor<128x8x2x640xbf16>, tensor<2560x128x2x640xui16>, tensor<128x8x2x512xbf16>, tensor<128x16x128xf32>) -> (tensor<128x8x2x512xbf16>, tensor<128x16x128xf32>)
  %c_128 = stablehlo.constant dense<0> : tensor<i32>
  %525 = stablehlo.broadcast_in_dim %c_128, dims = [] : (tensor<i32>) -> tensor<128xi32>
  %526 = stablehlo.compare GT, %177, %525, SIGNED : (tensor<128xi32>, tensor<128xi32>) -> tensor<128xi1>
  %527 = stablehlo.broadcast_in_dim %526, dims = [0] : (tensor<128xi1>) -> tensor<128x1xi1>
  %528 = stablehlo.reshape %524#0 : (tensor<128x8x2x512xbf16>) -> tensor<128x16x512xbf16>
  %529 = stablehlo.slice %0 [0:16, 128:256, 0:512] : (tensor<16x256x512xbf16>) -> tensor<16x128x512xbf16>
  %530 = stablehlo.dot_general %529, %528, batching_dims = [0] x [1], contracting_dims = [2] x [2], precision = [DEFAULT, DEFAULT] : (tensor<16x128x512xbf16>, tensor<128x16x512xbf16>) -> tensor<16x128x128xf32>
  %531 = stablehlo.transpose %530, dims = [2, 0, 1] : (tensor<16x128x128xf32>) -> tensor<128x16x128xf32>
  %532 = stablehlo.slice %524#1 [0:128, 0:16, 0:1] : (tensor<128x16x128xf32>) -> tensor<128x16x1xf32>
  %533 = stablehlo.reshape %532 : (tensor<128x16x1xf32>) -> tensor<128x16xf32>
  %cst = stablehlo.constant dense<-3.40282347E+38> : tensor<f32>
  %534 = stablehlo.convert %cst : tensor<f32>
  %535 = stablehlo.broadcast_in_dim %527, dims = [0, 1] : (tensor<128x1xi1>) -> tensor<128x16xi1>
  %536 = stablehlo.broadcast_in_dim %534, dims = [] : (tensor<f32>) -> tensor<128x16xf32>
  %537 = stablehlo.select %535, %533, %536 : tensor<128x16xi1>, tensor<128x16xf32>
  %538 = stablehlo.slice %524#1 [0:128, 0:16, 1:2] : (tensor<128x16x128xf32>) -> tensor<128x16x1xf32>
  %539 = stablehlo.reshape %538 : (tensor<128x16x1xf32>) -> tensor<128x16xf32>
  %c_129 = stablehlo.constant dense<0> : tensor<i32>
  %540 = stablehlo.convert %c_129 : (tensor<i32>) -> tensor<f32>
  %541 = stablehlo.broadcast_in_dim %527, dims = [0, 1] : (tensor<128x1xi1>) -> tensor<128x16xi1>
  %542 = stablehlo.broadcast_in_dim %540, dims = [] : (tensor<f32>) -> tensor<128x16xf32>
  %543 = stablehlo.select %541, %539, %542 : tensor<128x16xi1>, tensor<128x16xf32>
  %544 = stablehlo.broadcast_in_dim %527, dims = [0, 1] : (tensor<128x1xi1>) -> tensor<128x1x1xi1>
  %c_130 = stablehlo.constant dense<0> : tensor<i32>
  %545 = stablehlo.convert %c_130 : (tensor<i32>) -> tensor<f32>
  %546 = stablehlo.broadcast_in_dim %544, dims = [0, 1, 2] : (tensor<128x1x1xi1>) -> tensor<128x16x128xi1>
  %547 = stablehlo.broadcast_in_dim %545, dims = [] : (tensor<f32>) -> tensor<128x16x128xf32>
  %548 = stablehlo.select %546, %531, %547 : tensor<128x16x128xi1>, tensor<128x16x128xf32>
  return %537, %543, %548 : tensor<128x16xf32>, tensor<128x16xf32>, tensor<128x16x128xf32>
}
