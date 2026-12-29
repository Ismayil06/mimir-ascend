#include <charconv>

#include <limits>

#include <mlir/Dialect/Arith/IR/Arith.h>
#include <mlir/Dialect/DLTI/DLTI.h>
#include <mlir/Dialect/Math/IR/Math.h>
#include <mlir/Dialect/MemRef/IR/MemRef.h>
#include <mlir/Dialect/Tensor/IR/Tensor.h>
#include <mlir/IR/MLIRContext.h>

#include <mim/plugin.h>

#include "bishengir/Dialect/HACC/IR/HACC.h"
#include "bishengir/Dialect/HIVM/IR/HIVM.h"
#include "bishengir/Dialect/MemRefExt/IR/MemRefExt.h"

#include "mim/plug/ascend/ascend.h"
#include "mim/plug/ascend/emit.h"

namespace mim::plug::ascend {

namespace {

/// UB_SIZE of Ascend950PR_9579 (dav-c310), read from the bishengir target spec.
constexpr uint64_t ascend950_ub_bytes = 2031616;

/// Parameters the kernel actually reads, in ascending order; each one needs its own GM to UB transfer.
fe::Vector<size_t> loaded_params(const Kernel& kernel) {
    auto loaded = fe::Vector<bool>(kernel.num_params, false);
    for (const auto& node : kernel.nodes) {
        for (auto arg : node.args)
            if (kernel.is_param(arg)) loaded[arg] = true;
    }
    if (kernel.is_param(kernel.result)) loaded[kernel.result] = true;

    auto params = fe::Vector<size_t>();
    for (size_t i = 0; i != kernel.num_params; ++i)
        if (loaded[i]) params.emplace_back(i);
    return params;
}

/// Every loaded parameter and every intermediate result is one `memref.alloc` in the unified buffer.
uint64_t ub_bytes(const Kernel& kernel) {
    auto elems   = kernel.num_elems();
    auto bytes   = kernel.elem_bits / 8;
    auto buffers = static_cast<uint64_t>(loaded_params(kernel).size() + kernel.nodes.size());
    if (elems == 0 || buffers == 0) return 0;
    if (buffers > std::numeric_limits<uint64_t>::max() / elems / bytes)
        fe::throwf("ascend backend tensor is too large for the unified buffer");
    return elems * bytes * buffers;
}

uint64_t parse_ub(std::string_view raw) {
    auto value     = uint64_t{0};
    auto [ptr, ec] = std::from_chars(raw.data(), raw.data() + raw.size(), value);
    if (ec != std::errc{} || ptr != raw.data() + raw.size() || value == 0)
        fe::throwf("ascend backend expected a positive byte count for `ub`, but got `{}`", raw);
    return value;
}

template<class O>
void create(mlir::OpBuilder& builder, mlir::Location loc, mlir::ValueRange src, mlir::Value dst) {
    builder.create<O>(loc, mlir::TypeRange{}, src, mlir::ValueRange(dst));
}

void create_op(mlir::OpBuilder& builder, mlir::Location loc, Op op, mlir::ValueRange src, mlir::Value dst) {
    using namespace mlir::hivm;
    switch (op) {
        case Op::add: return create<VAddOp>(builder, loc, src, dst);
        case Op::sub: return create<VSubOp>(builder, loc, src, dst);
        case Op::mul: return create<VMulOp>(builder, loc, src, dst);
        case Op::div: return create<VDivOp>(builder, loc, src, dst);
        case Op::abs: return create<VAbsOp>(builder, loc, src, dst);
        case Op::exp: return create<VExpOp>(builder, loc, src, dst);
        case Op::exp2: return create<VExp2Op>(builder, loc, src, dst);
        case Op::log: return create<VLnOp>(builder, loc, src, dst);
        case Op::log2: return create<VLog2Op>(builder, loc, src, dst);
        case Op::log10: return create<VLog10Op>(builder, loc, src, dst);
        case Op::sqrt: return create<VSqrtOp>(builder, loc, src, dst);
        case Op::sin: return create<VSinOp>(builder, loc, src, dst);
        case Op::cos: return create<VCosOp>(builder, loc, src, dst);
        case Op::tan: return create<VTanOp>(builder, loc, src, dst);
        case Op::tanh: return create<VTanhOp>(builder, loc, src, dst);
        case Op::atan: return create<VAtanOp>(builder, loc, src, dst);
        case Op::erf: return create<VErfOp>(builder, loc, src, dst);
    }
    llvm_unreachable("operation");
}

class EmitHIVM : public EmitPhase {
public:
    using EmitPhase::EmitPhase;

private:
    void check(const Kernel& kernel) override {
        auto capacity = ascend950_ub_bytes;
        if (auto raw = arg_value(args(), "ub")) capacity = parse_ub(*raw);

        if (auto bytes = ub_bytes(kernel); bytes > capacity)
            fe::throwf("ascend backend requires the kernel to fit in one unified-buffer allocation ({} bytes), but "
                       "this kernel needs {} bytes",
                       capacity, bytes);
    }

    Built build(const Kernel& kernel) override {
        auto ctx = mlir::MLIRContext();
        ctx.loadDialect<mlir::func::FuncDialect, mlir::arith::ArithDialect, mlir::math::MathDialect,
                        mlir::memref::MemRefDialect, mlir::tensor::TensorDialect, mlir::DLTIDialect,
                        bishengir::memref_ext::MemRefExtDialect, mlir::hacc::HACCDialect,
                        mlir::hivm::HIVMDialect>();

        auto builder = mlir::OpBuilder(&ctx);
        auto loc     = builder.getUnknownLoc();
        auto module  = mlir::ModuleOp::create(loc);
        builder.setInsertionPointToEnd(module.getBody());

        auto memref = [&](mlir::hivm::AddressSpace space) {
            return mlir::MemRefType::get(dims(kernel), elem_type(builder, kernel), mlir::AffineMap(),
                                         mlir::hivm::AddressSpaceAttr::get(&ctx, space));
        };
        auto gm = memref(mlir::hivm::AddressSpace::GM);
        auto ub = memref(mlir::hivm::AddressSpace::UB);

        // The MimIR result becomes one extra global-memory argument that the kernel writes.
        auto params = mlir::SmallVector<mlir::Type>(kernel.num_params + 1, gm);
        auto func   = create_entry(builder, kernel, builder.getFunctionType(params, {}));
        builder.setInsertionPointToStart(func.addEntryBlock());

        auto args   = func.getArguments();
        auto values = mlir::SmallVector<mlir::Value>(kernel.num_values());

        for (auto param : loaded_params(kernel)) {
            auto alloc = builder.create<mlir::memref::AllocOp>(loc, ub);
            builder.create<mlir::hivm::LoadOp>(loc, mlir::TypeRange{}, args[param], alloc);
            values[param] = alloc;
        }

        for (size_t i = 0, e = kernel.nodes.size(); i != e; ++i) {
            auto& node = kernel.nodes[i];
            auto alloc = builder.create<mlir::memref::AllocOp>(loc, ub);
            create_op(builder, loc, node.op, operands(node, values), alloc);
            values[kernel.node_id(i)] = alloc;
        }

        builder.create<mlir::hivm::StoreOp>(loc, mlir::TypeRange{}, values[kernel.result], args.back());
        builder.create<mlir::func::ReturnOp>(loc);
        return print_verified(module);
    }
};

} // namespace

void register_hivm(Flags2Phases& phases) { Phase::hook<ascend::emit_hivm, EmitHIVM>(phases); }

} // namespace mim::plug::ascend
