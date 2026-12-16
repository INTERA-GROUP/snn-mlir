// Copyright 2026 N Vision Systems And Technologies SL
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Test: the snn.rescale ops and the fan-in sum in front of a neuron fold into the
// neuron's own loop, which reads the accumulators, shifts each branch and sums
// them in order — and nothing is folded when that could change a value.
// RUN: %snn-opt --convert-snn-to-linalg --split-input-file %s | %FileCheck %s

// rescale -> cubalif: one loop, reading the accumulator and shifting it itself.
// CHECK-LABEL: func.func @rescale_into_cubalif
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%[[ACC:.*]] : memref<8xi32>)
// CHECK:         %[[C7:.*]] = arith.constant 7 : i32
// CHECK:         arith.shli %{{.*}}, %[[C7]] : i32
// CHECK-NOT:     linalg.generic
// CHECK:         return
func.func @rescale_into_cubalif(%acc: memref<8xi32>, %cur: memref<8xi32>,
                                %vol: memref<8xi32>, %out: memref<8xi8>) {
  %a = memref.alloca() : memref<8xi32>
  memref.copy %acc, %a : memref<8xi32> to memref<8xi32>
  %r = memref.alloca() : memref<8xi32>
  snn.rescale ins(%a) out(%r) {w_scale = 5 : i64, d_scale = 12 : i64} : memref<8xi32> -> memref<8xi32>
  snn.cubalif ins(%r) state(%cur, %vol) out(%out)
      {d_scale = 12 : i64, cur_decay_int = 3277 : i64, vol_decay_int = 2048 : i64, threshold_int = 4096 : i64}
      : memref<8xi32>, memref<8xi32>, memref<8xi32> -> memref<8xi8>
  return
}

// -----

// A fan-in neuron: two rescaled branches with different shifts, summed, into a
// lif. One loop with both accumulators as inputs, each shifted, then added.
// CHECK-LABEL: func.func @fan_in_into_lif
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{.*}}, %{{.*}} : memref<8xi32>, memref<8xi32>)
// CHECK:         ^bb0(%[[A:[^:]*]]: i32, %[[B:[^:]*]]: i32,
// CHECK:         %[[SA:.*]] = arith.shli %[[A]], %{{.*}} : i32
// CHECK:         %[[SB:.*]] = arith.shli %[[B]], %{{.*}} : i32
// CHECK:         arith.addi %[[SA]], %[[SB]] : i32
// CHECK-NOT:     linalg.generic
// CHECK:         return
func.func @fan_in_into_lif(%x: memref<8xi32>, %y: memref<8xi32>,
                           %vol: memref<8xi32>, %out: memref<8xi8>) {
  %a = memref.alloca() : memref<8xi32>
  memref.copy %x, %a : memref<8xi32> to memref<8xi32>
  %ra = memref.alloca() : memref<8xi32>
  snn.rescale ins(%a) out(%ra) {w_scale = 7 : i64, d_scale = 12 : i64} : memref<8xi32> -> memref<8xi32>
  %b = memref.alloca() : memref<8xi32>
  memref.copy %y, %b : memref<8xi32> to memref<8xi32>
  %rb = memref.alloca() : memref<8xi32>
  snn.rescale ins(%b) out(%rb) {w_scale = 5 : i64, d_scale = 12 : i64} : memref<8xi32> -> memref<8xi32>
  %m = memref.alloca() : memref<8xi32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%ra, %rb : memref<8xi32>, memref<8xi32>) outs(%m : memref<8xi32>) {
  ^bb0(%i0: i32, %i1: i32, %o: i32):
    %s = arith.addi %i0, %i1 : i32
    linalg.yield %s : i32
  }
  snn.lif ins(%m) state(%vol) out(%out)
      {d_scale = 12 : i64, decay_int = 3482 : i64, threshold_int = 4096 : i64}
      : memref<8xi32>, memref<8xi32> -> memref<8xi8>
  return
}

// -----

// A float fan-in sum into a float li: no rescale, the sum folds in with addf,
// in the same order.
// CHECK-LABEL: func.func @float_fan_in_into_li
// CHECK:         linalg.generic
// CHECK-SAME:      ins(%{{.*}}, %{{.*}} : memref<8xf32>, memref<8xf32>)
// CHECK:         ^bb0(%[[A:[^:]*]]: f32, %[[B:[^:]*]]: f32,
// CHECK:         arith.addf %[[A]], %[[B]] : f32
// CHECK-NOT:     linalg.generic
// CHECK:         return
func.func @float_fan_in_into_li(%x: memref<8xf32>, %y: memref<8xf32>,
                                %vol: memref<8xf32>, %out: memref<8xf32>) {
  %a = memref.alloca() : memref<8xf32>
  memref.copy %x, %a : memref<8xf32> to memref<8xf32>
  %b = memref.alloca() : memref<8xf32>
  memref.copy %y, %b : memref<8xf32> to memref<8xf32>
  %m = memref.alloca() : memref<8xf32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%a, %b : memref<8xf32>, memref<8xf32>) outs(%m : memref<8xf32>) {
  ^bb0(%i0: f32, %i1: f32, %o: f32):
    %s = arith.addf %i0, %i1 : f32
    linalg.yield %s : f32
  }
  snn.li ins(%m) state(%vol) out(%out) {decay_float = 9.000000e-01 : f64}
      : memref<8xf32>, memref<8xf32> -> memref<8xf32>
  return
}

// -----

// rescale -> cubali: the voltage-output neurons fold too.
// CHECK-LABEL: func.func @rescale_into_cubali
// CHECK:         linalg.generic
// CHECK:         arith.shli
// CHECK-NOT:     linalg.generic
// CHECK:         return
func.func @rescale_into_cubali(%acc: memref<8xi32>, %cur: memref<8xi32>,
                               %vol: memref<8xi32>, %out: memref<8xi32>) {
  %a = memref.alloca() : memref<8xi32>
  memref.copy %acc, %a : memref<8xi32> to memref<8xi32>
  %r = memref.alloca() : memref<8xi32>
  snn.rescale ins(%a) out(%r) {w_scale = 5 : i64, d_scale = 12 : i64} : memref<8xi32> -> memref<8xi32>
  snn.cubali ins(%r) state(%cur, %vol) out(%out)
      {d_scale = 12 : i64, cur_decay_int = 3277 : i64, vol_decay_int = 2048 : i64}
      : memref<8xi32>, memref<8xi32>, memref<8xi32> -> memref<8xi32>
  return
}

// -----

// Not folded: the accumulator is written between the rescale and the neuron, so
// reading it at the neuron would see the new value.
// CHECK-LABEL: func.func @accumulator_rewritten
// CHECK:         linalg.generic
// CHECK:         arith.shli
// CHECK:         memref.copy
// CHECK:         linalg.generic
func.func @accumulator_rewritten(%acc: memref<8xi32>, %cur: memref<8xi32>,
                                 %vol: memref<8xi32>, %out: memref<8xi8>) {
  %a = memref.alloca() : memref<8xi32>
  memref.copy %acc, %a : memref<8xi32> to memref<8xi32>
  %r = memref.alloca() : memref<8xi32>
  snn.rescale ins(%a) out(%r) {w_scale = 5 : i64, d_scale = 12 : i64} : memref<8xi32> -> memref<8xi32>
  memref.copy %acc, %a : memref<8xi32> to memref<8xi32>
  snn.cubalif ins(%r) state(%cur, %vol) out(%out)
      {d_scale = 12 : i64, cur_decay_int = 3277 : i64, vol_decay_int = 2048 : i64, threshold_int = 4096 : i64}
      : memref<8xi32>, memref<8xi32>, memref<8xi32> -> memref<8xi8>
  return
}

// -----

// Not folded: the accumulator is a function argument, which the caller may
// change between the two reads.
// CHECK-LABEL: func.func @accumulator_not_local
// CHECK:         linalg.generic
// CHECK:         arith.shli
// CHECK:         linalg.generic
func.func @accumulator_not_local(%acc: memref<8xi32>, %cur: memref<8xi32>,
                                 %vol: memref<8xi32>, %out: memref<8xi8>) {
  %r = memref.alloca() : memref<8xi32>
  snn.rescale ins(%acc) out(%r) {w_scale = 5 : i64, d_scale = 12 : i64} : memref<8xi32> -> memref<8xi32>
  snn.cubalif ins(%r) state(%cur, %vol) out(%out)
      {d_scale = 12 : i64, cur_decay_int = 3277 : i64, vol_decay_int = 2048 : i64, threshold_int = 4096 : i64}
      : memref<8xi32>, memref<8xi32>, memref<8xi32> -> memref<8xi8>
  return
}

// -----

// Not folded: the rescaled value is read elsewhere too, so it has to exist.
// CHECK-LABEL: func.func @rescaled_value_escapes
// CHECK:         linalg.generic
// CHECK:         arith.shli
// CHECK:         linalg.generic
// CHECK:         memref.copy
func.func @rescaled_value_escapes(%acc: memref<8xi32>, %cur: memref<8xi32>,
                                  %vol: memref<8xi32>, %out: memref<8xi8>,
                                  %seen: memref<8xi32>) {
  %a = memref.alloca() : memref<8xi32>
  memref.copy %acc, %a : memref<8xi32> to memref<8xi32>
  %r = memref.alloca() : memref<8xi32>
  snn.rescale ins(%a) out(%r) {w_scale = 5 : i64, d_scale = 12 : i64} : memref<8xi32> -> memref<8xi32>
  snn.cubalif ins(%r) state(%cur, %vol) out(%out)
      {d_scale = 12 : i64, cur_decay_int = 3277 : i64, vol_decay_int = 2048 : i64, threshold_int = 4096 : i64}
      : memref<8xi32>, memref<8xi32>, memref<8xi32> -> memref<8xi8>
  memref.copy %r, %seen : memref<8xi32> to memref<8xi32>
  return
}

// -----

// Not folded: a generic in front of the neuron that is not a plain sum.
// CHECK-LABEL: func.func @not_a_sum
// CHECK:         linalg.generic
// CHECK:         arith.subi
// CHECK:         linalg.generic
func.func @not_a_sum(%x: memref<8xi32>, %y: memref<8xi32>,
                     %vol: memref<8xi32>, %out: memref<8xi8>) {
  %a = memref.alloca() : memref<8xi32>
  memref.copy %x, %a : memref<8xi32> to memref<8xi32>
  %b = memref.alloca() : memref<8xi32>
  memref.copy %y, %b : memref<8xi32> to memref<8xi32>
  %m = memref.alloca() : memref<8xi32>
  linalg.generic {indexing_maps = [affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>, affine_map<(d0) -> (d0)>], iterator_types = ["parallel"]}
      ins(%a, %b : memref<8xi32>, memref<8xi32>) outs(%m : memref<8xi32>) {
  ^bb0(%i0: i32, %i1: i32, %o: i32):
    %s = arith.subi %i0, %i1 : i32
    linalg.yield %s : i32
  }
  snn.lif ins(%m) state(%vol) out(%out)
      {d_scale = 12 : i64, decay_int = 3482 : i64, threshold_int = 4096 : i64}
      : memref<8xi32>, memref<8xi32> -> memref<8xi8>
  return
}
