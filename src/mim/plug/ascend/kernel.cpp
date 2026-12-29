#include "mim/plug/ascend/kernel.h"

#include <cctype>

#include <limits>
#include <optional>

#include <mim/lam.h>
#include <mim/tuple.h>

#include <mim/plug/math/math.h>
#include <mim/plug/tensor/tensor.h>

namespace mim::plug::ascend {

namespace {

Lam* entry_of(World& world) {
    Lam* entry = nullptr;
    for (auto external : world.externals().muts()) {
        auto lam = external->isa_mut<Lam>();
        if (!lam) fe::throwf("ascend backend expected an external function, but got `{}`", external);
        if (entry) fe::throwf("ascend backend supports exactly one external function");
        entry = lam;
    }

    if (!entry) fe::throwf("ascend backend requires one external function");
    if (!entry->is_set() || Pi::isa_cn(entry->type()))
        fe::throwf("ascend backend requires a set direct-style external function, but got `{}`", entry);
    return entry;
}

std::string symbol_of(Lam* lam) {
    auto name = lam->sym().view();
    if (name.empty()) fe::throwf("ascend backend requires a named external function");

    for (auto c : name)
        if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '_' || c == '$' || c == '.'))
            fe::throwf("ascend backend cannot emit function name `{}`", name);
    return std::string(name);
}

struct TensorDesc {
    fe::Vector<int64_t> shape;
    uint64_t elem_bits;

    bool operator==(const TensorDesc&) const = default;
};

TensorDesc desc_of(const Def* type) {
    auto tensor = tensor::TensorType::isa(type);
    if (!tensor) fe::throwf("ascend backend expected a tensor type, but got `{}`", type);

    auto rank = Lit::isa<nat_t>(tensor->r);
    if (!rank) fe::throwf("ascend backend requires a static tensor rank, but got `{}`", tensor->r);
    if (*rank == 0) fe::throwf("ascend backend does not support rank-0 tensors, but got `{}`", type);

    auto shape = fe::Vector<int64_t>();
    for (auto dim : tensor->s->projs(*rank)) {
        auto extent = Lit::isa<nat_t>(dim);
        if (!extent) fe::throwf("ascend backend requires static tensor extents, but got `{}`", dim);
        if (*extent > static_cast<nat_t>(std::numeric_limits<int64_t>::max()))
            fe::throwf("ascend backend tensor extent `{}` is too large", *extent);
        shape.emplace_back(static_cast<int64_t>(*extent));
    }

    auto bits = math::isa_f(tensor->T);
    if (bits != 16 && bits != 32)
        fe::throwf("ascend backend only supports F16 or F32 tensor elements, but got `{}`", tensor->T);
    return {std::move(shape), *bits};
}

/// The math axioms here curry the mode, then the precision; only mode `0` maps to the Ascend ops.
bool is_mode0_f16_or_f32(const Def* def) {
    auto args = App::uncurry_args<2>(def);
    auto bits = math::isa_f(def->type()->as<Pi>()->codom());
    return Lit::isa(args[0]) == 0 && (bits == 16 || bits == 32);
}

std::optional<Op> match_binary(const Def* def) {
    auto op = std::optional<Op>();
    if (Axm::isa<math::arith, 1>(math::arith::add, def))
        op = Op::add;
    else if (Axm::isa<math::arith, 1>(math::arith::sub, def))
        op = Op::sub;
    else if (Axm::isa<math::arith, 1>(math::arith::mul, def))
        op = Op::mul;
    else if (Axm::isa<math::arith, 1>(math::arith::div, def))
        op = Op::div;
    if (!op || !is_mode0_f16_or_f32(def)) return {};
    return op;
}

std::optional<Op> match_unary(const Def* def) {
    auto op = std::optional<Op>();
    if (Axm::isa<math::abs, 1>(def))
        op = Op::abs;
    else if (Axm::isa<math::exp, 1>(math::exp::exp, def))
        op = Op::exp;
    else if (Axm::isa<math::exp, 1>(math::exp::exp2, def))
        op = Op::exp2;
    else if (Axm::isa<math::exp, 1>(math::exp::log, def))
        op = Op::log;
    else if (Axm::isa<math::exp, 1>(math::exp::log2, def))
        op = Op::log2;
    else if (Axm::isa<math::exp, 1>(math::exp::log10, def))
        op = Op::log10;
    else if (Axm::isa<math::rt, 1>(math::rt::sq, def))
        op = Op::sqrt;
    else if (Axm::isa<math::tri, 1>(math::tri::sin, def))
        op = Op::sin;
    else if (Axm::isa<math::tri, 1>(math::tri::cos, def))
        op = Op::cos;
    else if (Axm::isa<math::tri, 1>(math::tri::tan, def))
        op = Op::tan;
    else if (Axm::isa<math::tri, 1>(math::tri::tanh, def))
        op = Op::tanh;
    else if (Axm::isa<math::tri, 1>(math::tri::atan, def))
        op = Op::atan;
    else if (Axm::isa<math::er, 1>(math::er::f, def))
        op = Op::erf;
    if (!op || !is_mode0_f16_or_f32(def)) return {};
    return op;
}

class Analyzer {
public:
    explicit Analyzer(World& world)
        : entry_(entry_of(world)) {}

    Kernel run() {
        auto [shape, elem_bits] = desc_of(entry_->codom());
        kernel_.name            = symbol_of(entry_);
        kernel_.shape           = std::move(shape);
        kernel_.elem_bits       = elem_bits;

        auto n = entry_->num_vars();
        if (n == 0) fe::throwf("ascend backend requires at least one tensor parameter");
        for (size_t i = 0; i != n; ++i) {
            auto var = entry_->var(n, i);
            require_type(var->type());
            ids_.emplace(var, i);
        }

        kernel_.num_params = n;
        kernel_.result     = lower(entry_->body());
        return std::move(kernel_);
    }

private:
    void require_type(const Def* type) const {
        if (desc_of(type) != TensorDesc{kernel_.shape, kernel_.elem_bits})
            fe::throwf("ascend backend requires equal input and output tensor types");
    }

    size_t lower(const Def* def) {
        if (auto i = ids_.find(def); i != ids_.end()) return i->second;

        auto node = Kernel::Node();
        if (auto binary = Axm::isa<tensor::binary>(def)) {
            auto operands = binary->uncurry_args<4>();
            auto op       = match_binary(operands[1]);
            if (!op)
                fe::throwf("ascend backend only supports tensor.binary of F16 or F32 math.arith add, sub, mul, or div, "
                           "but got `{}`",
                           operands[1]);
            auto [lhs, rhs] = operands[3]->projs<2>();
            node            = {*op, {lower(lhs), lower(rhs)}};
        } else if (auto unary = Axm::isa<tensor::unary>(def)) {
            auto operands = unary->uncurry_args<4>();
            auto op       = match_unary(operands[1]);
            if (!op)
                fe::throwf("ascend backend only supports tensor.unary of F16 or F32 math abs, exp.(exp, exp2, log, "
                           "log2, log10), rt.sq, tri.(sin, cos, tan, tanh, atan), or er.f, but got `{}`",
                           operands[1]);
            node = {*op, {lower(operands[3])}};
        } else {
            fe::throwf("ascend backend does not support value `{}`", def);
        }

        require_type(def->type());
        auto id = kernel_.node_id(kernel_.nodes.size());
        kernel_.nodes.emplace_back(std::move(node));
        ids_.emplace(def, id);
        return id;
    }

    Lam* entry_;
    Kernel kernel_;
    DefMap<size_t> ids_;
};

} // namespace

uint64_t Kernel::num_elems() const {
    auto elems = uint64_t{1};
    for (auto dim : shape) {
        auto extent = static_cast<uint64_t>(dim);
        if (extent != 0 && elems > std::numeric_limits<uint64_t>::max() / extent)
            fe::throwf("ascend backend tensor has too many elements");
        elems *= extent;
    }
    return elems;
}

Kernel analyze(World& world) { return Analyzer(world).run(); }

} // namespace mim::plug::ascend
