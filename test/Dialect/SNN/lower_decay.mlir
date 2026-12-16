// Copyright 2026 N Vision Systems And Technologies SL
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
// Test: the three forms of the quantized decay product floor(state * decay / 2^d_scale).
// RUN: %snn-opt --convert-snn-to-linalg %s | %FileCheck %s

// 0 <= decay < 2^d_scale: the high word of state * (decay << (32 - d_scale)),
// here 3891 << 20 = 4080009216.
// CHECK-LABEL: func.func @decay_high_word
// CHECK:         linalg.generic
// CHECK:         arith.extsi %{{.*}} : i32 to i64
// CHECK:         %[[K:.*]] = arith.constant 4080009216 : i64
// CHECK:         arith.muli %{{.*}}, %[[K]] : i64
// CHECK:         arith.shrui %{{.*}} : i64
// CHECK:         arith.trunci %{{.*}} : i64 to i32
// CHECK-NOT:     arith.shrsi
func.func @decay_high_word(
    %input:   memref<64xi32>,
    %voltage: memref<64xi32>,
    %output:  memref<64xi8>
) {
  snn.lif ins(%input) state(%voltage) out(%output)
      {d_scale = 12 : i64, decay_int = 3891 : i64, threshold_int = 4096 : i64}
      : memref<64xi32>, memref<64xi32> -> memref<64xi8>
  return
}

// decay == 1.0 (an integrate-and-fire neuron): the state is used as it is.
// CHECK-LABEL: func.func @decay_one
// CHECK:         linalg.generic
// CHECK-NOT:     arith.muli
// CHECK:         arith.addi %{{.*}} : i32
// CHECK:         linalg.yield
func.func @decay_one(
    %input:   memref<64xi32>,
    %voltage: memref<64xi32>,
    %output:  memref<64xi8>
) {
  snn.lif ins(%input) state(%voltage) out(%output)
      {d_scale = 12 : i64, decay_int = 4096 : i64, threshold_int = 4096 : i64}
      : memref<64xi32>, memref<64xi32> -> memref<64xi8>
  return
}

// Any other decay (here above 1.0): the plain 64-bit product and arithmetic shift.
// CHECK-LABEL: func.func @decay_other
// CHECK:         linalg.generic
// CHECK:         arith.extsi %{{.*}} : i32 to i64
// CHECK:         arith.muli %{{.*}} : i64
// CHECK:         arith.shrsi %{{.*}} : i64
// CHECK:         arith.trunci %{{.*}} : i64 to i32
func.func @decay_other(
    %input:   memref<64xi32>,
    %voltage: memref<64xi32>,
    %output:  memref<64xi8>
) {
  snn.lif ins(%input) state(%voltage) out(%output)
      {d_scale = 12 : i64, decay_int = 5000 : i64, threshold_int = 4096 : i64}
      : memref<64xi32>, memref<64xi32> -> memref<64xi8>
  return
}
