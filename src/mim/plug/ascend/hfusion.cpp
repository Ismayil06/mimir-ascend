#include <optional>

#include <mlir/Dialect/DLTI/DLTI.h>
#include <mlir/Dialect/Linalg/IR/Linalg.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/MLIRContext.h>

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HFusion/IR/HFusion.h"

#include "mim/plug/ascend/ascend.h"
#include "mim/plug/ascend/emit.h"

namespace mim::plug::ascend {

namespace {

std::optional<mlir::linalg::BinaryFn> linalg_binary(Op op) {
    switch (op) {
        case Op::add: return mlir::linalg::BinaryFn::add;
        case Op::sub: return mlir::linalg::BinaryFn::sub;
        case Op::mul: return mlir::linalg::BinaryFn::mul;
        case Op::div: return mlir::linalg::BinaryFn::div;
        default: return {};
    }
}

/// bishengir lowers only these `linalg.elemwise_unary` functions to HIVM; the rest need `hfusion.elemwise_unary`.
std::optional<mlir::linalg::UnaryFn> linalg_unary(Op op) {
    switch (op) {
        case Op::abs: return mlir::linalg::UnaryFn::abs;
        case Op::exp: return mlir::linalg::UnaryFn::exp;
        case Op::log: return mlir::linalg::UnaryFn::log;
        default: return {};
    }
}

mlir::hfusion::UnaryFn hfusion_unary(Op op) {
    switch (op) {
        case Op::exp2: return mlir::hfusion::UnaryFn::exp2;
        case Op::log2: return mlir::hfusion::UnaryFn::log2;
        case Op::log10: return mlir::hfusion::UnaryFn::log10;
        case Op::sqrt: return mlir::hfusion::UnaryFn::sqrt;
        case Op::sin: return mlir::hfusion::UnaryFn::sin;
        case Op::cos: return mlir::hfusion::UnaryFn::cos;
        case Op::tan: return mlir::hfusion::UnaryFn::tan;
        case Op::tanh: return mlir::hfusion::UnaryFn::tanh;
        case Op::atan: return mlir::hfusion::UnaryFn::atan;
        case Op::erf: return mlir::hfusion::UnaryFn::erf;
        default: llvm_unreachable("hfusion unary operation");
    }
}

class EmitHFusion : public EmitPhase {
public:
    using EmitPhase::EmitPhase;

private:
    Built build(const Kernel& kernel) override {
        auto ctx = mlir::MLIRContext();
        ctx.loadDialect<mlir::func::FuncDialect, mlir::linalg::LinalgDialect, mlir::tensor::TensorDialect,
                        mlir::DLTIDialect, mlir::hacc::HACCDialect, mlir::hfusion::HFusionDialect>();

        auto builder = mlir::OpBuilder(&ctx);
        auto loc     = builder.getUnknownLoc();
        auto module  = mlir::ModuleOp::create(loc);
        builder.setInsertionPointToEnd(module.getBody());

        auto elem   = elem_type(builder, kernel);
        auto tensor = mlir::RankedTensorType::get(dims(kernel), elem);
        auto params = mlir::SmallVector<mlir::Type>(kernel.num_params, tensor);
        auto func   = create_entry(builder, kernel, builder.getFunctionType(params, tensor));
        builder.setInsertionPointToStart(func.addEntryBlock());

        auto values = mlir::SmallVector<mlir::Value>(func.getArguments());
        values.resize(kernel.num_values());

        for (size_t i = 0, e = kernel.nodes.size(); i != e; ++i) {
            auto& node = kernel.nodes[i];
            auto ins   = operands(node, values);
            // Ranges only point at their elements, so these must be lvalues of exactly Value and Type.
            auto outs  = mlir::Value(builder.create<mlir::tensor::EmptyOp>(loc, dims(kernel), elem));
            auto types = mlir::Type(tensor);

            auto result = mlir::Value();
            if (auto fn = linalg_binary(node.op)) {
                auto fun = builder.getNamedAttr("fun", mlir::linalg::BinaryFnAttr::get(&ctx, *fn));
                result   = builder.create<mlir::linalg::ElemwiseBinaryOp>(loc, types, ins, outs, fun).getResult(0);
            } else if (auto fn = linalg_unary(node.op)) {
                auto fun = builder.getNamedAttr("fun", mlir::linalg::UnaryFnAttr::get(&ctx, *fn));
                result   = builder.create<mlir::linalg::ElemwiseUnaryOp>(loc, types, ins, outs, fun).getResult(0);
            } else {
                auto fun = builder.getNamedAttr("fun", mlir::hfusion::UnaryFnAttr::get(&ctx, hfusion_unary(node.op)));
                result   = builder.create<mlir::hfusion::ElemwiseUnaryOp>(loc, types, ins, outs, fun).getResult(0);
            }
            values[kernel.node_id(i)] = result;
        }

        builder.create<mlir::func::ReturnOp>(loc, values[kernel.result]);
        return print_verified(module);
    }
};

} // namespace

void register_hfusion(Flags2Phases& phases) { Phase::hook<ascend::emit_hfusion, EmitHFusion>(phases); }

} // namespace mim::plug::ascend
