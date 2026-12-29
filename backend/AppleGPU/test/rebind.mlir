// RUN: msl_driver.py %s | %filecheck %s

#blocked = #ttg.blocked<{sizePerThread = [1, 2], threadsPerWarp = [1, 32], warpsPerCTA = [4, 1], order = [1, 0]}>
#row = #ttg.slice<{dim = 1, parent = #blocked}>
#col = #ttg.slice<{dim = 0, parent = #blocked}>
#blocked1 = #ttg.blocked<{sizePerThread = [2], threadsPerWarp = [32], warpsPerCTA = [4], order = [0]}>
#blocked2 = #ttg.blocked<{sizePerThread = [1, 4], threadsPerWarp = [8, 4], warpsPerCTA = [4, 1], order = [1, 0]}>
#row2 = #ttg.slice<{dim = 1, parent = #blocked2}>
#col2 = #ttg.slice<{dim = 0, parent = #blocked2}>

module attributes {"ttg.num-ctas" = 1 : i32, "ttg.num-warps" = 4 : i32, ttg.target = "mps:apple_m", "ttg.threads-per-warp" = 32 : i32} {
  // Each thread holds one row and two columns.
  //
  // CHECK-LABEL: kernel void triton_tile
  // CHECK:         int [[M:r[0-9]+_0]] = coord0;
  // CHECK:         int [[N0:r[0-9]+_0]] = coord1;
  // CHECK:         int [[N1:r[0-9]+_1]] = coord2;
  // CHECK:         int [[ROW:e[0-9]+_0]] = [[M]] * {{.*}};
  // CHECK:         int [[OFF0:e[0-9]+_0]] = [[ROW]] + [[N0]];
  // CHECK:         int [[OFF1:e[0-9]+_1]] = [[ROW]] + [[N1]];
  // CHECK:         arg0[[[OFF0]]] = [[OFF0]];
  // CHECK-NEXT:    arg0[[[OFF1]]] = [[OFF1]];
  tt.func public @triton_tile(%o: !tt.ptr<i32>) {
    %stride = arith.constant dense<64> : tensor<4x1xi32, #blocked>
    %m = tt.make_range {end = 4 : i32, start = 0 : i32} : tensor<4xi32, #row>
    %n = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #col>
    %m1 = tt.expand_dims %m {axis = 1 : i32} : tensor<4xi32, #row> -> tensor<4x1xi32, #blocked>
    %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<64xi32, #col> -> tensor<1x64xi32, #blocked>
    %row = arith.muli %m1, %stride : tensor<4x1xi32, #blocked>
    %rowb = tt.broadcast %row : tensor<4x1xi32, #blocked> -> tensor<4x64xi32, #blocked>
    %colb = tt.broadcast %n1 : tensor<1x64xi32, #blocked> -> tensor<4x64xi32, #blocked>
    %off = arith.addi %rowb, %colb : tensor<4x64xi32, #blocked>
    %p = tt.splat %o : !tt.ptr<i32> -> tensor<4x64x!tt.ptr<i32>, #blocked>
    %q = tt.addptr %p, %off : tensor<4x64x!tt.ptr<i32>, #blocked>, tensor<4x64xi32, #blocked>
    tt.store %q, %off : tensor<4x64x!tt.ptr<i32>, #blocked>
    tt.return
  }

  // Every warp holds all 64 columns, so no data moves.
  //
  // CHECK-LABEL: kernel void triton_convert
  // CHECK:         int [[A0:r[0-9]+_0]] = coord0;
  // CHECK-NEXT:    int [[A1:r[0-9]+_1]] = coord1;
  // CHECK-NOT:     int
  // CHECK:         arg0[[[A0]]] = [[A0]];
  // CHECK-NEXT:    arg0[[[A1]]] = [[A1]];
  tt.func public @triton_convert(%o: !tt.ptr<i32>) {
    %a = tt.make_range {end = 64 : i32, start = 0 : i32} : tensor<64xi32, #blocked1>
    %v = ttg.convert_layout %a : tensor<64xi32, #blocked1> -> tensor<64xi32, #col>
    %p = tt.splat %o : !tt.ptr<i32> -> tensor<64x!tt.ptr<i32>, #col>
    %q = tt.addptr %p, %v : tensor<64x!tt.ptr<i32>, #col>, tensor<64xi32, #col>
    tt.store %q, %v : tensor<64x!tt.ptr<i32>, #col>
    tt.return
  }

  // A pointer keeps its row offset through the broadcast, as in the load side
  // of a 2D transpose.
  //
  // CHECK-LABEL: kernel void triton_pointer_rebind
  // CHECK:         int [[M:r[0-9]+_0]] = coord0;
  // CHECK:         int [[N0:r[0-9]+_0]] = coord1;
  // CHECK:         int [[N3:r[0-9]+_3]] = coord4;
  // CHECK:         int [[ROW:e[0-9]+_0]] = [[M]] * {{.*}};
  // CHECK:         int [[OFF0:off[0-9_]+]] = [[ROW]] + [[N0]];
  // CHECK:         int [[OFF3:off[0-9_]+]] = [[ROW]] + [[N3]];
  // CHECK:         = arg0[[[OFF0]]];
  // CHECK:         = arg0[[[OFF3]]];
  tt.func public @triton_pointer_rebind(%x: !tt.ptr<f32>, %y: !tt.ptr<f32>) {
    %stride = arith.constant dense<16> : tensor<32x1xi32, #blocked2>
    %m = tt.make_range {end = 32 : i32, start = 0 : i32} : tensor<32xi32, #row2>
    %n = tt.make_range {end = 16 : i32, start = 0 : i32} : tensor<16xi32, #col2>
    %m1 = tt.expand_dims %m {axis = 1 : i32} : tensor<32xi32, #row2> -> tensor<32x1xi32, #blocked2>
    %n1 = tt.expand_dims %n {axis = 0 : i32} : tensor<16xi32, #col2> -> tensor<1x16xi32, #blocked2>
    %row = arith.muli %m1, %stride : tensor<32x1xi32, #blocked2>
    %p = tt.splat %x : !tt.ptr<f32> -> tensor<32x1x!tt.ptr<f32>, #blocked2>
    %q = tt.addptr %p, %row : tensor<32x1x!tt.ptr<f32>, #blocked2>, tensor<32x1xi32, #blocked2>
    %qb = tt.broadcast %q : tensor<32x1x!tt.ptr<f32>, #blocked2> -> tensor<32x16x!tt.ptr<f32>, #blocked2>
    %nb = tt.broadcast %n1 : tensor<1x16xi32, #blocked2> -> tensor<32x16xi32, #blocked2>
    %r = tt.addptr %qb, %nb : tensor<32x16x!tt.ptr<f32>, #blocked2>, tensor<32x16xi32, #blocked2>
    %v = tt.load %r : tensor<32x16x!tt.ptr<f32>, #blocked2>
    %rowb = tt.broadcast %row : tensor<32x1xi32, #blocked2> -> tensor<32x16xi32, #blocked2>
    %off = arith.addi %rowb, %nb : tensor<32x16xi32, #blocked2>
    %s = tt.splat %y : !tt.ptr<f32> -> tensor<32x16x!tt.ptr<f32>, #blocked2>
    %t = tt.addptr %s, %off : tensor<32x16x!tt.ptr<f32>, #blocked2>, tensor<32x16xi32, #blocked2>
    tt.store %t, %v : tensor<32x16x!tt.ptr<f32>, #blocked2>
    tt.return
  }
}
