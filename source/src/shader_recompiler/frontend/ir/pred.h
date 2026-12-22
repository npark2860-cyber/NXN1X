// SPDX-License-Identifier: GPL-2.0-or-later

#pragma once

#include <fmt/ranges.h>

namespace Shader::IR {

enum class Pred : u64 {
    P0,
    P1,
    P2,
    P3,
    P4,
    P5,
    P6,
    PT,
    // Ampere uniform predicates (one value a warp), written by the Ampere frontend only.
    UP0,
    UP1,
    UP2,
    UP3,
    UP4,
    UP5,
    UP6,
};

constexpr size_t NUM_USER_PREDS = 7;
constexpr size_t NUM_PREDS = 8;
/// Slots a block keeps for the SSA pass: P0-P6, PT's unused slot, UP0-UP6.
constexpr size_t NUM_SSA_PREDS = 15;

[[nodiscard]] constexpr size_t PredIndex(Pred pred) noexcept {
    return static_cast<size_t>(pred);
}

} // namespace Shader::IR

template <>
struct fmt::formatter<Shader::IR::Pred> {
    constexpr auto parse(format_parse_context& ctx) {
        return ctx.begin();
    }
    template <typename FormatContext>
    auto format(const Shader::IR::Pred& pred, FormatContext& ctx) const {
        if (pred == Shader::IR::Pred::PT) {
            return fmt::format_to(ctx.out(), "PT");
        } else if (pred >= Shader::IR::Pred::UP0) {
            return fmt::format_to(ctx.out(), "UP{}", static_cast<int>(pred) - static_cast<int>(Shader::IR::Pred::UP0));
        } else {
            return fmt::format_to(ctx.out(), "P{}", static_cast<int>(pred));
        }
    }
};
