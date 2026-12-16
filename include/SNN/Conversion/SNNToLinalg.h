// Copyright 2026 N Vision Systems And Technologies SL
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//===------ SNNToLinalg.h - SNN to Linalg conversion --------===//
#ifndef SNN_CONVERSION_SNNTOLINALG_H
#define SNN_CONVERSION_SNNTOLINALG_H

#include "SNN/SNNInterfaces.h"

#include "mlir/IR/PatternMatch.h"
#include "mlir/Pass/Pass.h"
#include "llvm/ADT/DenseMap.h"
#include "llvm/ADT/SmallVector.h"

#include <memory>
#include <optional>

namespace snn {
  std::unique_ptr<mlir::Pass> createConvertSNNToLinalgPass();
  void registerConvertSNNToLinalgPass();

  // ── Neuron input fusion ───────────────────────────────────────────────────
  //
  // A neuron's input is often produced right in front of it: an snn.rescale
  // shifting a synapse accumulator into the neuron's fixed-point format, and on
  // a fan-in neuron a linalg.generic summing several such branches. Lowered one
  // op at a time that is one loop and one buffer per op; fused, the neuron loop
  // reads the accumulators itself, shifts each branch and sums them. A left
  // shift distributes over the sum, and the sum keeps its order, so the result
  // is the same, bit for bit.

  // One branch of a fused neuron input: the accumulator it reads, the shift
  // that brings it into the neuron's format (0 when it already is), and the
  // absorbed op that read it, whose place the neuron takes.
  struct NeuronInputBranch {
    mlir::Value accumulator;
    int64_t shift = 0;
    mlir::Operation *reader = nullptr;
  };

  // What a neuron reads once the ops in front of it are folded into its loop,
  // and those ops, which the caller erases before lowering the neuron.
  struct NeuronInputFusion {
    llvm::SmallVector<NeuronInputBranch, 2> branches;
    llvm::SmallVector<mlir::Operation *, 3> absorbed;
  };

  using NeuronFusionPlan = llvm::DenseMap<mlir::Operation *, NeuronInputFusion>;

  // The fusion `neuron`'s input shape allows: the input written by an
  // snn.rescale, or by a linalg.generic summing two or more branches in order,
  // each written by an snn.rescale or read as it is. Every absorbed result must
  // be a local buffer read by nothing but the next op in the chain, in the
  // neuron's block. std::nullopt when nothing would be absorbed.
  //
  // This is the shape only: it does not check that the accumulators keep their
  // value until the neuron. --convert-snn-to-linalg checks that itself; a caller
  // that plans its own buffers answers it from what it knows.
  std::optional<NeuronInputFusion> planNeuronInputFusion(NeuronOpInterface neuron);

  // Erase the ops `plan` absorbs. Done before lowering, so no other pattern
  // lowers them.
  void eraseAbsorbedOps(const NeuronFusionPlan &plan);

  // The snn.rescale and neuron patterns of --convert-snn-to-linalg. A neuron
  // listed in `plan` reads its branches in its own loop; its absorbed ops must
  // already be erased.
  void populateSNNNeuronToLinalgPatterns(mlir::RewritePatternSet &patterns,
                                         const NeuronFusionPlan *plan = nullptr);

  // Every pattern of --convert-snn-to-linalg.
  void populateSNNToLinalgPatterns(mlir::RewritePatternSet &patterns,
                                   const NeuronFusionPlan *plan = nullptr);
} // namespace snn

#endif // SNN_CONVERSION_SNNTOLINALG_H
