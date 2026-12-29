// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <array>
#include <catch2/catch_test_macros.hpp>

#include "shader_recompiler/frontend/ampere/lower_to_maxwell.h"
#include "shader_recompiler/frontend/ampere/program_address_map.h"
#include "shader_recompiler/frontend/ampere/program_capture.h"
#include "shader_recompiler/frontend/maxwell/decode.h"
#include "shader_recompiler/shader_info.h"

namespace {
using Shader::Ampere::Instruction;
using Shader::Ampere::LowerToMaxwell;
using Shader::Ampere::ProgramCaptureState;

constexpr Instruction EXIT{{0x0000794d, 0, 0x03800000, 0}};

TEST_CASE("Ampere IMAD register subtraction excludes carry and reserved modes", "[video_core][ampere]") {
    const auto valid = [](u32 mode, u32 multiplier = 3) {
        const Instruction imad{{0x02037224, multiplier, mode, 0x000fca00}};
        return static_cast<bool>(LowerToMaxwell(std::array{imad, EXIT}));
    };
    CHECK(valid(0x078e0a05));
    CHECK(valid(0x078e0805));
    CHECK(valid(0x078e0205));
    CHECK_FALSE(valid(0x078e0e05)); // .X
    CHECK_FALSE(valid(0x078c0a05)); // carry output
    CHECK_FALSE(valid(0x078e1a05));
    CHECK_FALSE(valid(0x078e0a05, 0x103));
}

TEST_CASE("Ampere uniform STG checks size, scope, and register pairs", "[video_core][ampere]") {
    const auto valid = [](u32 mode) {
        const Instruction store{{0x01007986, 0x00000022, mode, 0x000fe200}};
        return static_cast<bool>(LowerToMaxwell(std::array{store, EXIT}));
    };
    CHECK(valid(0x0810e904)); // STRONG.GPU
    CHECK(valid(0x0810a904)); // STRONG.SM
    CHECK_FALSE(valid(0x0810e905)); // odd uniform base
    CHECK_FALSE(valid(0x0c10e904)); // odd register pair
    CHECK_FALSE(valid(0x0810c904)); // unsupported order
    CHECK_FALSE(valid(0x0810eb04)); // unsupported width
    CHECK_FALSE(valid(0x0810e804)); // no extended address
}

TEST_CASE("Ampere geometry exit checks operands before dropping the setup", "[video_core][ampere]") {
    const Instruction mul{{0x05007a20, 0x00c04d00, 0x00410000, 0}};
    std::array code{
        Instruction{{0x734e}}, Instruction{{0x37802, 7 * 16, 0xf00}},
        Instruction{{0x7210, 3, 0x07f1e0ff}}, Instruction{{0x01017210, 0xff, 0x007fe4ff}},
        Instruction{{0x7357}}, mul, EXIT,
        Instruction{{0x00ff7324, 0xff}}, Instruction{{0x7957}}, EXIT};
    const auto lower = [&] { return LowerToMaxwell(code, {.geometry = true}); };
    REQUIRE(static_cast<bool>(lower()));
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(code)));
    code[5].words[0] = 0x01007a20; // R1 still holds setup state.
    CHECK_FALSE(static_cast<bool>(lower()));
    code[5].words[0] = 0x05000a20; // P0 still belongs to setup.
    CHECK_FALSE(static_cast<bool>(lower()));
    code[5] = mul;
    code[5].words[2] = 0; // Invalid FMUL scale.
    CHECK_FALSE(static_cast<bool>(lower()));
}

TEST_CASE("Ampere geometry table branches require the exact exit trailer", "[video_core][ampere]") {
    std::array code{
        Instruction{{0x734e}}, Instruction{{0x37802, 11 * 16, 0xf00}},
        Instruction{{0x7210, 3, 0x07f1e0ff}}, Instruction{{0x01017210, 0xff, 0x007fe4ff}},
        Instruction{{0x7357}}, Instruction{{0x7802, 0, 0xf00}},
        Instruction{{0x17802, 0, 0xf00}}, Instruction{{0x37802, 0, 0xf00}},
        Instruction{{0x0500720c, 0xff, 0x03f03070}},
        Instruction{{0x04007949, 0xffffff60, 0x0383ffff}}, EXIT,
        Instruction{{0x00ff7324, 0xff}}, Instruction{{0x7957}}, EXIT,
        Instruction{{0x7947, 0xfffffff0, 0x0383ffff}}};
    ProgramCaptureState capture;
    for (u32 i = 0; i < code.size(); ++i) {
        CHECK(capture.Observe(code[i], i) == (i + 1 == code.size() ?
            ProgramCaptureState::Result::Complete : ProgramCaptureState::Result::Continue));
    }
    const auto valid = [&] { return static_cast<bool>(LowerToMaxwell(code, {.geometry = true})); };
    REQUIRE(valid());
    for (const auto index : {1, 9, 11, 12, 13, 14}) {
        code[index].words[1] ^= 16;
        CHECK_FALSE(valid());
        code[index].words[1] ^= 16;
    }
    code[9] = Instruction{{0x47802, 0, 0xf00}};
    CHECK_FALSE(valid());

    std::vector<u64> mapped(32);
    const std::array<u32, 7> offsets{0, 0, 0, 0, 0, 0, 1};
    Shader::Ampere::AppendNativeAddressMap(mapped, offsets, Shader::Ampere::GeometryExitSetupInstructions);
    CHECK_FALSE(Shader::Ampere::NativeProgramAddress(mapped, 4 * 16));
    CHECK(Shader::Ampere::NativeProgramAddress(mapped, 5 * 16).has_value());
    CHECK_FALSE(Shader::Ampere::NativeProgramAddress(mapped, 5 * 16 + 1));
    CHECK_FALSE(Shader::Ampere::NativeProgramAddress(mapped, 7 * 16));
}

TEST_CASE("Ampere per-tap gather proves offsets across independent loads", "[video_core][ampere]") {
    std::array code{
        Instruction{{0x00187802, 0x00ffff00, 0xf00}},
        Instruction{{0x00237a02, 0x00c00800, 0xf00}},
        Instruction{{0x00197802, 0x01000001, 0xf00}},
        Instruction{{0x0e187b63, 0x30800a18, 0x041e2f1a}}, EXIT};
    const auto good = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(good));
    const auto start = good.source_instruction_offsets.at(3);
    CHECK(static_cast<u32>(good.instructions.at(start) >> 20) == 0x00ffff00);
    CHECK(static_cast<u32>(good.instructions.at(start + 1) >> 20) == 0x01000001);
    code[1].words[0] = 0x00187a02; // Clobbers the first packed offset.
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(code)));
    code[1] = Instruction{{0x7947, 16, 0x03800000}}; // Bypasses the second definition.
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(code)));
}

TEST_CASE("Ampere USGXT uses both uniform mirrors and the immediate width", "[video_core][ampere]") {
    for (const u32 width : {1U, 2U, 16U, 32U}) {
        const Instruction extend{{0x0704789a, width, 0x08000000, 0x000fe400}};
        const auto result = LowerToMaxwell(std::array{extend, EXIT});
        REQUIRE(static_cast<bool>(result));
        const u64 word = result.instructions.at(result.source_instruction_offsets[0]);
        REQUIRE((word & 0xff) == 220);
        REQUIRE(((word >> 8) & 0xff) == 223);
        REQUIRE(((word >> 20) & 0xffff) == width << 8);
        REQUIRE(((word >> 48) & 1) == 0);
    }
    const Instruction invalid{{0x0704789a, 33, 0x08000000, 0}};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{invalid, EXIT})));
}

TEST_CASE("Ampere FRND.F16 floor stages the immediate as raw half bits", "[video_core][ampere]") {
    const Instruction reg{{0x00077307, 7, 0x00104800, 0}};
    const Instruction imm{{0x00077907, 0x481f, 0x00104800, 0}};
    const auto r = LowerToMaxwell(std::array{reg, imm, EXIT});
    REQUIRE(static_cast<bool>(r));
    const auto first = r.source_instruction_offsets[0];
    const auto second = r.source_instruction_offsets[1];
    REQUIRE(((r.instructions[first] >> 39) & 0xf) == 9);
    REQUIRE(((r.instructions[second] >> 20) & 0xffffffff) == 0x481f);
    REQUIRE((r.instructions[second] & 0xff) == 251);
    REQUIRE((r.instructions[first] ^ r.instructions[second+1]) == (u64{7 ^ 251} << 20));
}

TEST_CASE("Ampere local return PC must match its sole caller", "[video_core][ampere]") {
    std::array<Instruction, 7> code{{
        {{0x00027945, 0x20, 0x03800000, 0}},
        {{0x00007944, 0x20, 0x03c00000, 0}},
        {{0x00027941, 0, 0x03800000, 0}},
        EXIT,
        {{0x001e7802, 0x20, 0xf00, 0}},
        {{0x001f7802, 0, 0xf00, 0}},
        {{0x1e007950, 0xffffff90, 0x03c3ffff, 0}},
    }};
    REQUIRE(static_cast<bool>(LowerToMaxwell(code)));
    code[4].words[1] += 16;
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(code)));
    code[4].words[1] -= 16;
    code[5].words[1] = 1;
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(code)));
}

TEST_CASE("Ampere link MOV survives an independent IMAD before CALL", "[video_core][ampere]") {
    std::array<Instruction, 5> code{{
        {{0x00027802, 0x30, 0xf00, 0}},
        {{0xff007224, 0xff, 0x078e0001, 0}},
        {{0x00007944, 0x10, 0x03c00000, 0}},
        EXIT,
        {{0x02007950, 0xffffffb0, 0x03c3ffff, 0}},
    }};
    REQUIRE(static_cast<bool>(LowerToMaxwell(code)));
    code[1].words[0] = 0xff027224;
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(code)));
}

TEST_CASE("Ampere uniform clamp survives independent carry consumption", "[video_core][ampere][uniform_clamp]") {
    const Instruction less{{0x0600788c, 3, 0x0bf21070, 0x000fe200}};
    const Instruction add{{0x3f087290, 5, 0x087fe43f, 0x000fe400}};
    const Instruction select{{0x06067887, 3, 0x08800000, 0x000fe200}};
    const auto has_clamp = [&](Instruction between) {
        const auto lowered = LowerToMaxwell(std::array{less, between, select, EXIT});
        REQUIRE(static_cast<bool>(lowered));
        return std::any_of(lowered.instructions.begin(), lowered.instructions.end(), [](u64 op) {
            return Shader::Maxwell::Decode(op) == Shader::Maxwell::Opcode::IMNMX_imm;
        });
    };
    CHECK(has_clamp(add));
    auto overwrite = add;
    overwrite.words[0] = 0x3f067290; // Replaces UR6 before USEL.
    CHECK_FALSE(has_clamp(overwrite));
}

TEST_CASE("NVN2 compute accepts validated uniform constant operands", "[video_core][ampere]") {
    // MOV R5, cx[UR10][0xc]. UR10/11 hold the descriptor.
    const Instruction mov{{0x00057b08, 0x0000030a, 0x08001000, 0x000e2200}};
    constexpr Shader::Ampere::LoweringOptions compute{.compute = true};
    const auto valid = LowerToMaxwell(std::array{mov, EXIT}, compute);
    REQUIRE(static_cast<bool>(valid));
    CHECK(valid.instructions.size() > 2);
    for (const u32 bad_operand : {0x30bU, 0x33eU, 0x34aU, 0x40030aU}) {
        auto invalid = mov;
        invalid.words[1] = bad_operand;
        CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{invalid, EXIT}, compute)));
    }
}

TEST_CASE("NVN2 compute preserves address and data pairs in ATOMG.CAS", "[video_core][ampere]") {
    const Instruction cas{{0x020273a9, 0x00000008, 0x001ee109, 0x000ea400}};
    constexpr Shader::Ampere::LoweringOptions compute{.compute = true};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{cas, EXIT})));
    const auto valid = LowerToMaxwell(std::array{cas, EXIT}, compute);
    REQUIRE(static_cast<bool>(valid));
    REQUIRE_FALSE(valid.instructions.empty());
    CHECK(valid.instructions.front() == 0xeef1000000870202ULL);
    for (const u32 bad_mode : {0x001ee10aU, 0x001ee108U, 0x001ee309U}) {
        auto invalid = cas;
        invalid.words[2] = bad_mode;
        CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{invalid, EXIT}, compute)));
    }
    for (const u32 bad_pair : {0x00000009U, 0x08000008U, 0xf7ffff08U}) {
        auto invalid = cas;
        invalid.words[1] = bad_pair;
        CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{invalid, EXIT}, compute)));
    }
    auto high = cas;
    high.words[0] = 0xe2e273a9;
    high.words[1] = 0xe8;
    high.words[2] = 0x001ee1e9;
    const auto shadow = Shader::Ampere::PrepareRegisterPressure(high, 216);
    REQUIRE(shadow.valid);
    CHECK_FALSE(shadow.prefix.empty());
    CHECK_FALSE(shadow.suffix.empty());
    CHECK(shadow.instruction.Bits(16, 8) == shadow.instruction.Bits(24, 8));
    CHECK(shadow.instruction.Bits(24, 8) < 216);
    CHECK(shadow.instruction.Bits(32, 8) < 216);
    CHECK(shadow.instruction.Bits(64, 8) == shadow.instruction.Bits(32, 8) + 1);
}

/// Checks that register SGXT handles out-of-range bit counts before extracting signed or unsigned
/// fields.
TEST_CASE("Ampere register SGXT clamps the full bit count before extraction", "[video_core][ampere]") {
    using Shader::Maxwell::Opcode;
    // SGXT.U32 R16, R21, R16: the destination also holds the bit count.
    for (const u32 predicate : {0U, 7U, 8U}) {
        const Instruction extend{{0x1510021aU | (predicate << 12), 16, 0, 0}};
        const auto lowered = LowerToMaxwell(std::array{extend, EXIT});
        REQUIRE(static_cast<bool>(lowered));
        for (const u32 count : {0U, 1U, 16U, 31U, 32U, 33U, 255U, 256U, 0xffffffffU}) {
            for (const u32 value : {0U, 0x80000001U, 0xffffffffU}) {
                std::array<u32, 256> registers{};
                registers[16] = count;
                registers[21] = value;
                for (const u64 word : lowered.instructions) {
                    const auto opcode = Shader::Maxwell::Decode(word);
                    if (opcode == Opcode::EXIT) break;
                    REQUIRE(((word >> 16) & 15) == predicate);
                    const u32 dest = word & 255;
                    const u32 source = registers[(word >> 8) & 255];
                    switch (opcode) {
                    case Opcode::IMNMX_imm:
                        REQUIRE(((word >> 39) & 15) == 7); // Unsigned minimum, PT.
                        REQUIRE(((word >> 48) & 1) == 0);
                        registers[dest] = std::min(source, static_cast<u32>((word >> 20) & 0x7ffff));
                        break;
                    case Opcode::SHL_imm:
                        registers[dest] = source << ((word >> 20) & 31);
                        break;
                    case Opcode::BFE_reg: {
                        const u32 control = registers[(word >> 20) & 255];
                        const u32 bits = (control >> 8) & 255;
                        REQUIRE((control & 255) == 0);
                        REQUIRE(bits <= 32);
                        REQUIRE(((word >> 48) & 1) == 0);
                        registers[dest] = bits == 32 ? source : source & ((1U << bits) - 1);
                        break;
                    }
                    default:
                        FAIL("Unexpected instruction in register SGXT");
                    }
                }
                const u32 expected = count >= 32 ? value : value & ((1U << count) - 1);
                REQUIRE(registers[16] == expected);
            }
        }
    }
    for (const u32 unsupported : {0x200U, 0x800U}) { // Signed and wrapping forms.
        const Instruction extend{{0x1510721a, 16, unsupported, 0}};
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{extend, EXIT})));
    }
}

/// Checks emitted F2F fields for conversion to double, including source selection and modifiers.
TEST_CASE("Ampere float-to-double conversion preserves its source and modifiers", "[video_core][ampere]") {
    for (const u32 source : {2U, 44U, 255U}) {
        for (const u32 modifiers : {0U, 0x40000000U, 0x80000000U, 0xc0000000U}) {
            const Instruction convert{{0x002c0310, source | modifiers, 0x00201800, 0}};
            const auto lowered = LowerToMaxwell(std::array{convert, EXIT});
            REQUIRE(static_cast<bool>(lowered));
            const u64 word = lowered.instructions.front();
            REQUIRE(Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::F2F_reg);
            REQUIRE((word & 255) == 44);
            REQUIRE(((word >> 16) & 15) == 0); // @P0
            REQUIRE(((word >> 8) & 3) == 3); // F64 destination pair.
            REQUIRE(((word >> 10) & 3) == 2); // F32 source.
            REQUIRE(((word >> 20) & 255) == source);
            REQUIRE(((word >> 49) & 1) == ((modifiers >> 30) & 1));
            REQUIRE(((word >> 45) & 1) == (modifiers >> 31));
        }
    }
    for (const u32 dest : {43U, 254U, 255U}) {
        const Instruction convert{{0x00007310U | (dest << 16), 2, 0x00201800, 0}};
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{convert, EXIT})));
    }
    const Instruction unsupported{{0x002c7310, 2, 0x00201801, 0}};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{unsupported, EXIT})));
}

/// Checks double-to-float rounding and rejects invalid register pairs or conversion modifiers.
TEST_CASE("Ampere double-to-float conversion keeps rounding and aligned source pairs", "[video_core][ampere]") {
    for (const u32 rounding : {0U, 1U, 2U, 3U}) {
        const Instruction convert{{0x00337310, 60, 0x00301000U | (rounding << 14), 0}};
        const auto lowered = LowerToMaxwell(std::array{convert, EXIT});
        REQUIRE(static_cast<bool>(lowered));
        const u64 word = lowered.instructions.front();
        REQUIRE(Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::F2F_reg);
        REQUIRE((word & 255) == 51); // Single-register destinations may be odd.
        REQUIRE(((word >> 20) & 255) == 60);
        REQUIRE(((word >> 8) & 3) == 2);
        REQUIRE(((word >> 10) & 3) == 3);
        REQUIRE(((word >> 39) & 3) == rounding);
    }
    for (const u32 source : {1U, 254U, 255U}) {
        const Instruction convert{{0x00337310, source, 0x00301000, 0}};
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{convert, EXIT})));
    }
}

/// Checks double addition operand order and rejects unsupported register or constant-buffer forms.
TEST_CASE("Ampere double arithmetic retains constant-buffer and register operand order", "[video_core][ampere]") {
    for (const u32 rounding : {0U, 1U, 2U, 3U}) {
        const std::array<Instruction, 4> operations{{
            {{0x2a267a2b, 0x00400200, 44U | (rounding << 14), 0}}, // DFMA R38, R42, c[1][8], R44
            {{0x1014762b, 0x00400200, 20U | (rounding << 14), 0}}, // DFMA R20, R16, R20, c[1][8]
            {{0x2c2e7229, 0, 46U | (rounding << 14), 0}}, // DADD R46, R44, R46
            {{0x26347629, 0x00400600, rounding << 14, 0}}, // DADD R52, R38, c[1][24]
        }};
        for (size_t index = 0; index < operations.size(); ++index) {
            const auto lowered = LowerToMaxwell(std::array{operations[index], EXIT});
            REQUIRE(static_cast<bool>(lowered));
            const u64 word = lowered.instructions.front();
            const std::array opcodes{Shader::Maxwell::Opcode::DFMA_cr, Shader::Maxwell::Opcode::DFMA_rc,
                                     Shader::Maxwell::Opcode::DADD_reg, Shader::Maxwell::Opcode::DADD_cbuf};
            REQUIRE(Shader::Maxwell::Decode(word) == opcodes[index]);
            REQUIRE((word & 255) == operations[index].Bits(16, 8));
            REQUIRE(((word >> 8) & 255) == operations[index].Bits(24, 8));
            REQUIRE(((word >> (index < 2 ? 50 : 39)) & 3) == rounding);
            if (index == 2) {
                REQUIRE(((word >> 20) & 255) == 46);
            } else {
                REQUIRE(((word >> 34) & 31) == 1);
                REQUIRE(((word >> 20) & 0x3fff) == (index == 3 ? 6U : 2U));
                if (index < 2) REQUIRE(((word >> 39) & 255) == operations[index].Bits(64, 8));
            }
        }
    }
}

/// Checks that double multiplication preserves its constant-buffer operand and validates modifiers.
TEST_CASE("Ampere double multiply retains the full constant-buffer operand", "[video_core][ampere]") {
    // DMUL R44, R44, c[1][0], reached after TotK's F2F.F64.F32.
    for (const u32 rounding : {0U, 1U, 2U, 3U}) {
        for (const u32 negate : {0U, 1U, 2U, 3U}) {
            const Instruction multiply{{0x2c2c7a28, 0x00400000U | ((negate & 1) << 31),
                                        (rounding << 14) | ((negate >> 1) << 8), 0}};
            const auto lowered = LowerToMaxwell(std::array{multiply, EXIT});
            REQUIRE(static_cast<bool>(lowered));
            const u64 word = lowered.instructions.front();
            REQUIRE(Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::DMUL_cbuf);
            REQUIRE((word & 255) == 44);
            REQUIRE(((word >> 8) & 255) == 44);
            REQUIRE(((word >> 34) & 31) == 1);
            REQUIRE(((word >> 20) & 0x3fff) == 0);
            REQUIRE(((word >> 39) & 3) == rounding);
            REQUIRE(((word >> 48) & 1) == ((negate ^ (negate >> 1)) & 1));
        }
    }
    const Instruction unaligned{{0x2c2c7a28, 0x00400100, 0, 0}}; // c[1][4]
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{unaligned, EXIT})));
    const Instruction absolute{{0x2c2c7a28, 0x40400000, 0, 0}};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{absolute, EXIT})));
}

/// Checks register-form double multiplication and rejects unsupported modifiers or register pairs.
TEST_CASE("Ampere double multiply lowers register operands", "[video_core][ampere]") {
    // DMUL R12, R36, R0, from a TotK graphics program.
    for (const u32 rounding : {0U, 1U, 2U, 3U}) {
        for (const u32 negate : {0U, 1U, 2U, 3U}) {
            const Instruction multiply{{0x240c7228, (negate & 1) << 31,
                                        (rounding << 14) | ((negate >> 1) << 8), 0}};
            const auto lowered = LowerToMaxwell(std::array{multiply, EXIT});
            REQUIRE(static_cast<bool>(lowered));
            const u64 word = lowered.instructions.front();
            REQUIRE(Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::DMUL_reg);
            REQUIRE((word & 255) == 12);
            REQUIRE(((word >> 8) & 255) == 36);
            REQUIRE(((word >> 20) & 255) == 0);
            REQUIRE(((word >> 39) & 3) == rounding);
            REQUIRE(((word >> 48) & 1) == ((negate ^ (negate >> 1)) & 1));
        }
    }
    for (const u32 second : {1U, 254U, 255U}) { // Odd, reserved or RZ second pairs.
        const Instruction multiply{{0x240c7228, second, 0, 0}};
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{multiply, EXIT})));
    }
    const Instruction absolute_b{{0x240c7228, 0x40000000, 0, 0}};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{absolute_b, EXIT})));
    const Instruction absolute_a{{0x240c7228, 0, 0x200, 0}};
    REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{absolute_a, EXIT})));
}

/// BRA (unconditional) from `index` to `target`, both instruction indices.
Instruction Branch(s64 index, s64 target) {
    const u64 relative = static_cast<u64>((target - index - 1) * 16);
    return Instruction{{0x00007947, static_cast<u32>(relative),
                        0x03800000U | static_cast<u32>((relative >> 32) & 0x3ffff), 0}};
}

/// Checks capture termination at closing self-branches and preserves paths with reachable code or
/// calls.
TEST_CASE("Ampere capture ends at the closing self-branch of a program without an unconditional EXIT", "[video_core][ampere]") {
    // TotK's cutscene video network: a loop left only through @P0 EXIT, then BRA to itself.
    constexpr Instruction PREDICATED_EXIT{{0x0000094d, 0, 0x03800000, 0}};
    const std::array<Instruction, 3> looping{{PREDICATED_EXIT, Branch(1, 0), Branch(2, 2)}};
    ProgramCaptureState capture;
    REQUIRE(capture.Observe(looping[0], 0) == ProgramCaptureState::Result::Continue);
    REQUIRE(capture.Observe(looping[1], 1) == ProgramCaptureState::Result::Continue);
    REQUIRE(capture.Observe(looping[2], 2) == ProgramCaptureState::Result::Complete);
    REQUIRE(static_cast<bool>(LowerToMaxwell(looping)));

    // A self-branch that an earlier branch jumps past is not the end.
    ProgramCaptureState skipped;
    REQUIRE(skipped.Observe(Branch(0, 3), 0) == ProgramCaptureState::Result::Continue);
    REQUIRE(skipped.Observe(Branch(1, 1), 1) == ProgramCaptureState::Result::Continue);

    // BRA.DIV never branches in the lowering, and a condition in bits 87-90 makes the branch
    // conditional: neither ends the program.
    Instruction divergent = Branch(2, 2);
    divergent.words[1] |= 2;
    Instruction conditional = Branch(2, 2);
    conditional.words[2] &= ~0x07800000U; // P0 as the second condition
    for (const Instruction& branch : {divergent, conditional}) {
        ProgramCaptureState not_terminal;
        REQUIRE(not_terminal.Observe(looping[0], 0) == ProgramCaptureState::Result::Continue);
        REQUIRE(not_terminal.Observe(looping[1], 1) == ProgramCaptureState::Result::Continue);
        REQUIRE(not_terminal.Observe(branch, 2) == ProgramCaptureState::Result::Continue);
    }

    // A linked call (CALL.REL.NOINC with the link set up) has a callee that ends at RET, so a
    // self-branch inside it does not end the capture.
    const Instruction call{{0x00007944, 16, 0x03c00000, 0}}; // to instruction 2
    ProgramCaptureState linked;
    REQUIRE(linked.Observe(call, 0) == ProgramCaptureState::Result::Continue);
    REQUIRE(linked.Observe(EXIT, 1) == ProgramCaptureState::Result::Continue);
    REQUIRE(linked.Observe(Branch(2, 2), 2) == ProgramCaptureState::Result::Continue);
}

/// Checks register-form double fused multiply-add and rejects unsupported modifiers or register
/// pairs.
TEST_CASE("Ampere double fused multiply-add lowers register operands", "[video_core][ampere]") {
    // DFMA R26, R34, R26, R12, from TotK's cutscene video network.
    for (const u32 rounding : {0U, 1U, 2U, 3U}) {
        for (const u32 negate : {0U, 1U, 2U, 3U, 4U, 5U, 6U, 7U}) { // -b, -a, -c
            const Instruction fma{{0x221a722b, 0x1aU | ((negate & 1) << 31),
                                   12U | (rounding << 14) | (((negate >> 1) & 1) << 8) |
                                       ((negate >> 2) << 11),
                                   0}};
            const auto lowered = LowerToMaxwell(std::array{fma, EXIT});
            REQUIRE(static_cast<bool>(lowered));
            const u64 word = lowered.instructions.front();
            REQUIRE(Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::DFMA_reg);
            REQUIRE((word & 255) == 26);
            REQUIRE(((word >> 8) & 255) == 34);
            REQUIRE(((word >> 20) & 255) == 26);
            REQUIRE(((word >> 39) & 255) == 12);
            REQUIRE(((word >> 48) & 1) == ((negate ^ (negate >> 1)) & 1));
            REQUIRE(((word >> 49) & 1) == (negate >> 2));
            REQUIRE(((word >> 50) & 3) == rounding);
        }
    }
    // |b|, |a| and |c| have no Maxwell DFMA form; odd or reserved pairs are rejected.
    for (const Instruction rejected : {Instruction{{0x221a722b, 0x4000001a, 12, 0}},
                                       Instruction{{0x221a722b, 0x1a, 12 | 0x200, 0}},
                                       Instruction{{0x221a722b, 0x1a, 12 | 0x400, 0}},
                                       Instruction{{0x221a722b, 0x1b, 12, 0}},
                                       Instruction{{0x221a722b, 0x1a, 13, 0}},
                                       Instruction{{0x221a722b, 0x1a, 254, 0}}}) {
        REQUIRE_FALSE(static_cast<bool>(LowerToMaxwell(std::array{rejected, EXIT})));
    }
}

/// Checks immediate-addend UIMAD lowering, including its operand fields and rejected forms.
TEST_CASE("Ampere UIMAD with an immediate addend lowers to an integer multiply-add", "[video_core][ampere]") {
    // UIMAD UR4, UR4, UR8, 0x3c00, from TotK's cutscene video network.
    for (const u32 sign : {0U, 0x200U}) {
        const Instruction multiply{{0x040474a4, 0x3c00, 0x0f8e0008U | sign, 0}};
        const auto lowered = LowerToMaxwell(std::array{multiply, EXIT});
        REQUIRE(static_cast<bool>(lowered));
        using Shader::Maxwell::Opcode;
        size_t xmads = 0;
        bool addend = false;
        for (const u64 word : lowered.instructions) {
            const Opcode opcode = Shader::Maxwell::Decode(word);
            xmads += opcode == Opcode::XMAD_reg || opcode == Opcode::XMAD_rc ||
                     opcode == Opcode::XMAD_cr || opcode == Opcode::XMAD_imm;
            addend |= opcode == Opcode::MOV32I && ((word >> 20) & 0xffffffffU) == 0x3c00;
        }
        REQUIRE(xmads == 3);
        REQUIRE(addend);
    }
}

// Lowered Maxwell words whose top bits (above `shift`) are `opcode`.
template <typename Program>
size_t CountMaxwell(const Program& lowered, u64 opcode, u32 shift) {
    return static_cast<size_t>(std::count_if(lowered.instructions.begin(),
                                             lowered.instructions.end(),
                                             [&](u64 word) { return (word >> shift) == opcode; }));
}

template <typename Program>
u64 FindMaxwell(const Program& lowered, u64 opcode, u32 shift) {
    const auto it = std::find_if(lowered.instructions.begin(), lowered.instructions.end(),
                                 [&](u64 word) { return (word >> shift) == opcode; });
    return it != lowered.instructions.end() ? *it : 0;
}

TEST_CASE("Ampere BRA.CONV always branches and BRA.DIV never does", "[video_core][ampere]") {
    // BRA.CONV UR6 / BRA.DIV ~URZ to the second EXIT: the mode is in the offset's low two bits.
    const std::array<Instruction, 3> convergent{{
        {{0x06007947, 0x10 | 3, 0x0b800000, 0}},
        EXIT,
        EXIT,
    }};
    ProgramCaptureState capture;
    REQUIRE(capture.Observe(convergent[0], 0) == ProgramCaptureState::Result::Continue);
    const auto taken = LowerToMaxwell(convergent);
    REQUIRE(static_cast<bool>(taken));
    REQUIRE(CountMaxwell(taken, 0xe24, 52) == 1);

    const std::array<Instruction, 3> divergent{{
        {{0xff007947, 0x10 | 2, 0x0b800000, 0}},
        EXIT,
        EXIT,
    }};
    const auto dropped = LowerToMaxwell(divergent);
    REQUIRE(static_cast<bool>(dropped));
    REQUIRE(CountMaxwell(dropped, 0xe24, 52) == 0);
}

TEST_CASE("Ampere TLD.SCR.LZ takes its handle from a uniform register", "[video_core][ampere]") {
    // TLD.SCR.LZ R5, R8, R4, R5, UR4, 0x0, 2D, 0x7 -> Maxwell TLD.B.
    const std::array<Instruction, 2> code{{
        {{0x04087f66, 0x30000405, 0x089e0705, 0x001f4200}},
        EXIT,
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    const u64 tld = FindMaxwell(lowered, 0xdd, 56);
    REQUIRE(tld != 0);
    REQUIRE(((tld >> 28) & 7) == 2); // 2D
    REQUIRE(((tld >> 31) & 0xf) == 7);
}

TEST_CASE("Ampere I2F converts signed 16-bit sources", "[video_core][ampere]") {
    // I2F.S16 R8, R8
    const std::array<Instruction, 2> code{{
        {{0x00087306, 0x00000008, 0x00101400, 0x000fe200}},
        EXIT,
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    const u64 i2f = FindMaxwell(lowered, 0x5cb, 52);
    REQUIRE(((i2f >> 10) & 3) == 1); // 16-bit source
    REQUIRE(((i2f >> 13) & 1) == 1); // signed
}

TEST_CASE("Ampere integer-to-float conversions take immediates", "[video_core][ampere]") {
    // I2F.U32.RP R7, 0x20; I2FP.F32.U32.RZ R4, 0x100; WARPSYNC R7
    const std::array<Instruction, 4> code{{
        {{0x00077906, 0x00000020, 0x00209000, 0x000e2200}},
        {{0x00047845, 0x00000100, 0x0020d000, 0x000fe200}},
        {{0x00007348, 0x00000007, 0x03800000, 0x000fe800}},
        EXIT,
    }};
    REQUIRE(static_cast<bool>(LowerToMaxwell(code)));
}

TEST_CASE("Ampere SUST.P keeps its channel mask", "[video_core][ampere]") {
    // SUST.P.2D.STRONG.SM.R.IGN [R6], R4, 0x0, 0x59
    const std::array<Instruction, 2> code{{
        {{0x06007b9b, 0x60005904, 0x0010a100, 0x000fe200}},
        EXIT,
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(((FindMaxwell(lowered, 0xeb2, 52) >> 20) & 0xf) == 1);
}

TEST_CASE("Ampere system-scoped surface store preserves address, channels and ordering", "[video_core][ampere]") {
    const Instruction store{{0x04007b9b, 0x60804808, 0x00114f00, 0x000fe600}};
    const auto lowered = LowerToMaxwell(std::array{store, EXIT});
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.required_texture_buffer == 2);
    const u64 word = FindMaxwell(lowered, 0xeb2, 52);
    REQUIRE((word & 0xffff) == 0x0408);
    REQUIRE(((word >> 20) & 15) == 15);
    REQUIRE(((word >> 36) & 0x1fff) == 0x48);
    const auto pos = std::find(lowered.instructions.begin(), lowered.instructions.end(), word);
    REQUIRE(pos != lowered.instructions.end());
    REQUIRE(pos != lowered.instructions.begin());
    REQUIRE(pos + 1 != lowered.instructions.end());
    REQUIRE(pos[-1] == 0xef98000000070200ULL);
    REQUIRE(pos[1] == 0xef98000000070200ULL);
}

TEST_CASE("Ampere SHFL with a register lane keeps its mode", "[video_core][ampere]") {
    // SHFL.DOWN PT, R7, R0, R5, 0x1f
    const std::array<Instruction, 2> code{{
        {{0x00077589, 0x08001f05, 0x000e0000, 0x000fe200}},
        EXIT,
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(((FindMaxwell(lowered, 0xef1, 52) >> 30) & 3) == 2);
}

TEST_CASE("Ampere calls find a return address set ahead of them", "[video_core][ampere]") {
    // MOV R9, 0x30; MOV R4, 0x5; CALL.REL.NOINC; EXIT; RET.REL.NODEC R9
    std::array<Instruction, 5> code{{
        {{0x00097802, 0x30, 0x00000f00, 0}},
        {{0x00047802, 0x5, 0x00000f00, 0}},
        {{0x00007944, 0x10, 0x03c00000, 0}},
        EXIT,
        {{0x09007950, 0xffffffb0, 0x03c3ffff, 0}},
    }};
    REQUIRE(static_cast<bool>(LowerToMaxwell(code)));

    // The link register is written again between its MOV and the call.
    code[1] = {{0x00097802, 0x5, 0x00000f00, 0}};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(!static_cast<bool>(lowered));
    REQUIRE(lowered.error == "native call linkage mode");
}

TEST_CASE("Ampere programs go on past an EXIT that a branch jumps over", "[video_core][ampere]") {
    // A call, then a branch over an EXIT to more of the program, with another call there.
    const std::array<Instruction, 8> code{{
        {{0x00047802, 0x20, 0x00000f00, 0}},
        {{0x00007944, 0x50, 0x03c00000, 0}},
        {{0x00007947, 0x10, 0x03800000, 0}},
        EXIT,
        {{0x00047802, 0x60, 0x00000f00, 0}},
        {{0x00007944, 0x10, 0x03c00000, 0}},
        EXIT,
        {{0x04007950, 0xffffff80, 0x03c3ffff, 0}},
    }};
    const auto lowered = LowerToMaxwell(code);
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.source_size == sizeof(code));
}

/// Unreal Engine 5.4's bounds-checked scene read LDG.E.32 R5, [R5 + UR4] with load predicate P0:
/// the destination is zero where P0 is false and the load runs only where it holds, so the zero
/// cannot overwrite the address the load reads.
TEST_CASE("Ampere uniform LDG keeps its load predicate", "[video_core][ampere]") {
    using Shader::Maxwell::Opcode;
    // bits 64-66 = 7 (7 - P0), size 32 (4) at 73-75, uniform base UR4 at 32-37
    const Instruction load{{0x05057981U, 4, 0x081e8100U | (4U << 9) | 7U, 0}};
    const auto lowered = LowerToMaxwell(std::array{load, EXIT});
    REQUIRE(static_cast<bool>(lowered));
    REQUIRE(lowered.predicated_global_loads == 1);
    bool zeroed = false;
    bool loaded = false;
    for (const u64 word : lowered.instructions) {
        const auto opcode = Shader::Maxwell::Decode(word);
        if (opcode == Opcode::EXIT) break;
        const u32 guard = static_cast<u32>((word >> 16) & 15);
        if (opcode == Opcode::MOV32I && (word & 255) == 5) {
            REQUIRE(guard == 8); // !P0
            REQUIRE(((word >> 20) & 0xffffffffULL) == 0);
            REQUIRE_FALSE(loaded);
            zeroed = true;
        } else if (opcode == Opcode::LDG) {
            REQUIRE(guard == 0); // P0
            REQUIRE((word & 255) == 5);
            REQUIRE(((word >> 8) & 255) == 250); // R5 + UR4, formed before the zero
            loaded = true;
        } else {
            REQUIRE(guard == 7); // the address pair, unguarded
        }
    }
    REQUIRE(zeroed);
    REQUIRE(loaded);
}

TEST_CASE("Ampere shifts a constant high word by a register and negates a LEA.HI addend",
          "[video_core][ampere][operand_forms]") {
    using Shader::Maxwell::Decode;
    using Shader::Maxwell::Opcode;
    // SHF.L.U32.HI R1, RZ, R6, c[4][4].
    constexpr Instruction shift{{0xff017619, 0x01000100, 0x00010606, 0x000fc800}};
    const auto sh = LowerToMaxwell(std::array{shift, EXIT});
    REQUIRE(static_cast<bool>(sh));
    REQUIRE(sh.instructions.size() >= 2);
    const u64 load = sh.instructions[0], op = sh.instructions[1];
    REQUIRE(Decode(load) == Opcode::MOV_cbuf);
    CHECK(((load >> 20) & 0x3fff) == 1);
    CHECK(((load >> 34) & 31) == 4);
    REQUIRE(Decode(op) == Opcode::SHF_l_reg);
    CHECK(((op >> 8) & 255) == 255);
    CHECK(((op >> 20) & 255) == 6);
    CHECK(((op >> 39) & 255) == (load & 255));
    auto unsupported = shift;
    unsupported.words[0] &= 0x00ffffff;
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{unsupported, EXIT})));

    // LEA.HI R5, R0, -c[4][0x34], RZ, 8.
    Instruction lea{{0x00057a11, 0x81000d00, 0x078f40ff, 0x020fc800}};
    for (const u32 negate : {1U, 0U}) {
        lea.words[1] = 0x01000d00 | (negate << 31);
        const auto hi = LowerToMaxwell(std::array{lea, EXIT});
        REQUIRE(static_cast<bool>(hi));
        REQUIRE(hi.instructions.size() >= 3);
        const u64 add = hi.instructions[2];
        REQUIRE(Decode(hi.instructions[0]) == Opcode::MOV_cbuf);
        REQUIRE(Decode(add) == Opcode::IADD_reg);
        CHECK(((add >> 20) & 255) == (hi.instructions[0] & 255));
        CHECK(((add >> 48) & 1) == negate);
    }
    lea.words[1] |= 1U << 30;
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{lea, EXIT})));
}

TEST_CASE("Ampere bindless gather keeps the packed offset next to the handle",
          "[video_core][ampere][operand_forms]") {
    using Shader::Maxwell::Opcode;
    Instruction gather{{0x1e087364, 0x38000020, 0x041e1f0a, 0x00014200}};
    const auto g = LowerToMaxwell(std::array{gather, EXIT});
    REQUIRE(static_cast<bool>(g));
    REQUIRE(g.instructions.size() >= 9);
    const auto& words = g.instructions;
    REQUIRE(Shader::Maxwell::Decode(words[4]) == Opcode::TLD4_b);
    CHECK(((words[4] >> 36) & 3) == 1);
    CHECK(((words[4] >> 20) & 255) == 246);
    for (u32 i = 0; i < 4; ++i) {
        CHECK(((words[i] >> 20) & 255) == 30 + i);
        CHECK((words[i] & 255) == (i < 2 ? 250 : 244) + i);
        CHECK((words[5 + i] & 255) == 8 + i);
    }
    const auto saved = Shader::Ampere::PrepareRegisterPressure(gather, 32);
    REQUIRE(saved.valid);
    REQUIRE(saved.instruction.Bits(32, 8) + 2 <= 32);
    gather.words[1] = 0x380000f5; // The offset would overlap the scratch bank.
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{gather, EXIT})));
}

TEST_CASE("Ampere TEX.B preserves native operands under uniform register pressure",
          "[video_core][ampere][tex_pressure]") {
    using Shader::Ampere::LowerToMaxwellWith;
    using Shader::Ampere::NativeRegisterCopy;
    using Shader::Ampere::PrepareRegisterPressure;
    // TEX.B.2D.BIAS R213 (mask W), R210:R211, R130:R131. A single selected component
    // occupies one destination, irrespective of its position in the mask.
    constexpr Instruction tex{{0xd2d57361, 0x38000082, 0x011e08ff, 0x10014200}};
    constexpr Instruction uniform{{0x00027c02, 5, 0x08000f00, 0x000fe200}};
    const auto code = std::array{uniform, tex, EXIT};
    for (const u32 reserved : {212U, 208U, 216U, 180U, 128U}) {
        CAPTURE(reserved);
        const auto saved = PrepareRegisterPressure(tex, reserved);
        REQUIRE(saved.valid);
        const u32 groups = (213 >= reserved) + (210 >= reserved) + (130 >= reserved);
        REQUIRE(saved.prefix.size() == 8 * groups);
        REQUIRE(saved.suffix.size() == 8 * groups);
        const auto reg = [&](u32 field) { return saved.instruction.Bits(field, 8); };
        CHECK(reg(64) == 255);
        for (const u32 field : {16U, 24U, 32U}) {
            const u32 original = tex.Bits(field, 8);
            const u32 width = field == 16 ? 1 : 2;
            CHECK(reg(field) + width <= reserved);
            if (original < reserved) {
                CHECK(reg(field) == original);
                continue;
            }
            for (u32 i = 0; i < width; ++i) {
                const u32 low = reg(field) + i, high = original + i;
                CHECK(std::ranges::count(saved.prefix, NativeRegisterCopy(0, low, 1, high)) == 1);
                CHECK(std::ranges::count(saved.suffix, NativeRegisterCopy(1, high, 0, low)) == 1);
                CHECK(std::ranges::count(saved.prefix, NativeRegisterCopy(2, low, 0, low)) == 1);
                CHECK(std::ranges::count(saved.suffix, NativeRegisterCopy(0, low, 2, low)) == 1);
            }
        }
        if (reserved == 128) continue; // pressure mapping only, beyond the uniform bank
        const auto result = LowerToMaxwellWith(code, 216 - reserved);
        INFO(result.error);
        REQUIRE(static_cast<bool>(result));
        const auto sample = std::ranges::find_if(result.instructions, [](u64 word) {
            return Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::TEX_b;
        });
        REQUIRE(sample != result.instructions.end());
        REQUIRE(sample - result.instructions.begin() >= 4);
        REQUIRE(sample + 1 != result.instructions.end());
        for (u32 i = 0; i < 4; ++i) {
            const u64 copy = *(sample - 4 + i);
            CHECK((copy & 255) == (i < 2 ? 250 : 244) + i);
            CHECK(((copy >> 20) & 255) == reg(i < 2 ? 24 : 32) + i % 2);
        }
        CHECK((*(sample + 1) & 255) == reg(16));
        CHECK(((*(sample + 1) >> 20) & 255) == 250);
    }
}

TEST_CASE("Ampere TEX.B accounts for split and packed register spans",
          "[video_core][ampere][tex_pressure]") {
    using Shader::Ampere::PrepareRegisterPressure;
    // RGBA, split destinations R210 and R214. Distinct quartets are borrowed.
    Instruction tex{{0x08d27361, 0x3800000c, 0x011e0fd6, 0x10014200}};
    auto saved = PrepareRegisterPressure(tex, 208);
    REQUIRE(saved.valid);
    CHECK(saved.instruction.Bits(16, 8) == 206);
    CHECK(saved.instruction.Bits(64, 8) == 202);
    // Splitting a pair at a quartet boundary cannot be remapped as one register.
    tex.words[2] |= 1;
    CHECK_FALSE(PrepareRegisterPressure(tex, 208).valid);
    tex.words[2] |= 1U << 15; // FP16 fits a pair in one register.
    CHECK(PrepareRegisterPressure(tex, 208).valid);
    tex.words[2] |= 255;
    CHECK(PrepareRegisterPressure(tex, 208).valid);
    tex.words[2] &= ~(1U << 15);
    CHECK_FALSE(PrepareRegisterPressure(tex, 208).valid);
    tex.words[0] = 0xd3087361; // coordinate pair crosses a borrowed quartet
    CHECK_FALSE(PrepareRegisterPressure(tex, 208).valid);
    tex.words[0] = 0xff087361; // RZ coordinates
    tex.words[1] = 0x380000d3; // handle and LOD cross a borrowed quartet
    CHECK_FALSE(PrepareRegisterPressure(tex, 208).valid);
    tex.words[1] = 0x380000d2;
    saved = PrepareRegisterPressure(tex, 208);
    REQUIRE(saved.valid);
    CHECK(saved.instruction.Bits(24, 8) == 255);
    CHECK(saved.instruction.Bits(32, 8) == 206);
}

TEST_CASE("Ampere floating comparisons preserve register and immediate sources under pressure",
          "[video_core][ampere][tex_pressure]") {
    using Shader::Ampere::PrepareRegisterPressure;
    constexpr Instruction uniform{{0x00027c02, 5, 0x08000f00, 0x000fe200}};
    constexpr std::array operations{
        Instruction{{0x66bf720a, 0x000000ff, 0x0381b200, 0x040fe200}}, // FSET with RZ
        Instruction{{0xbed3720a, 0x000000c8, 0x0381b200, 0x001fca00}}, // FSET with R200
        Instruction{{0xb4d77809, 0x358637bd, 0x07810000, 0x000fe200}}, // FMNMX
        Instruction{{0x3bed780a, 0x3f000000, 0x0381e000, 0x000fe400}}, // FSET
        Instruction{{0xe2e27809, 0x358637bd, 0x07810000, 0x000fe200}}, // in-place FMNMX
    };
    for (const auto& op : operations) {
        CAPTURE(op.words);
        const auto saved = PrepareRegisterPressure(op, 180);
        REQUIRE(saved.valid);
        CHECK(saved.instruction.Bits(16, 8) < 180);
        CHECK(saved.instruction.Bits(24, 8) < 180);
        if (op.Bits(32, 8) == 200) {
            CHECK(saved.instruction.Bits(32, 8) < 180);
        } else {
            CHECK(saved.instruction.words[1] == op.words[1]);
        }
        if (op.Bits(16, 8) == op.Bits(24, 8)) {
            CHECK(saved.instruction.Bits(16, 8) == saved.instruction.Bits(24, 8));
        }
        const auto lowered = Shader::Ampere::LowerToMaxwellWith(std::array{uniform, op, EXIT}, 36);
        INFO(lowered.error);
        CHECK(static_cast<bool>(lowered));
    }
}

TEST_CASE("Ampere bound image reductions keep the data width and layer", "[video_core][ampere]") {
    // @P0 SURED.D.2D.MAX.U64 [R0], R2, c[0][0x80].
    const Instruction wide{{0x0000059f, 0x60002002, 0x0110e400, 0x0001e200}};
    const auto result = LowerToMaxwell(std::array{wide, EXIT});
    REQUIRE(static_cast<bool>(result));
    REQUIRE(result.required_texture_buffer == 0);
    const auto word = result.instructions.front();
    CHECK(Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::SURED);
    CHECK((word & 0xffff) == 2);
    CHECK(((word >> 16) & 15) == 0);
    CHECK(((word >> 20) & 7) == 2);
    CHECK(((word >> 24) & 7) == 2);
    CHECK(((word >> 33) & 7) == 3);
    CHECK(((word >> 36) & 0x1fff) == 0x20);
    auto invalid = wide;
    invalid.words[1] |= 1;
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{invalid, EXIT})));
    invalid = wide;
    invalid.words[2] ^= 0x200;
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{invalid, EXIT})));

    const Instruction layered{{0x0c00759f, 0x80002a0a, 0x0090e000, 0x0001e400}};
    const auto array = LowerToMaxwell(std::array{layered, EXIT});
    REQUIRE(static_cast<bool>(array));
    CHECK(((array.instructions.front() >> 33) & 7) == 4);
    CHECK(((array.instructions.front() >> 20) & 7) == 0);
}

TEST_CASE("Ampere wrapped high-word shifts and uniform-address atomic OR", "[video_core][ampere]") {
    for (const u32 shift : {0U, 8U, 31U, 32U, 63U}) {
        const Instruction shr{{0xff0d7819, shift, 0x00011e0d, 0x008fc800}};
        const auto result = LowerToMaxwell(std::array{shr, EXIT});
        REQUIRE(static_cast<bool>(result));
        const u64 word = result.instructions.front();
        CHECK(((word >> 8) & 255) == 13);
        CHECK(((word >> 20) & 0x7ffff) == (shift & 31));
    }
    const Instruction global_or{{0xff0079a8, 0x000000ff, 0x0b1ee146, 0x000f6600}};
    const auto result = LowerToMaxwell(std::array{global_or, EXIT});
    REQUIRE(static_cast<bool>(result));
    CHECK(((result.instructions.front() >> 52) & 15U) == 6);
    CHECK(((result.instructions.front() >> 20) & 255U) == 255);
    auto unsupported = global_or;
    unsupported.words[2] ^= 1U << 23;
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{unsupported, EXIT})));
}

TEST_CASE("Ampere predicated REDUX ballots the contributors and restores P6", "[video_core][ampere]") {
    for (const u32 predicate : {0U, 6U, 8U, 14U}) {
        const Instruction reduce{{0x070403c4 | (predicate << 12), 0, 0x4000, 0x000e6200}};
        const auto result = LowerToMaxwell(std::array{reduce, EXIT});
        REQUIRE(static_cast<bool>(result));
        bool ballot{}, restore{};
        for (const u64 word : result.instructions) {
            if ((word >> 52) == 0x50d) {
                CHECK(((word >> 39) & 15) == predicate);
                CHECK(((word >> 45) & 7) == 6);
                ballot = true;
            }
            if (ballot && (word >> 52) == 0x38f) {
                CHECK(((word >> 20) & 127) == 64);
                restore = true;
            }
        }
        CHECK(ballot);
        CHECK(restore);
    }
}

TEST_CASE("NVN2 mesh reads distinguish the output attributes from the task payload",
          "[video_core][ampere]") {
    const Instruction read{{0x12087923, 0x00018000, 0x0000f800, 0x000fe600}};
    const auto output = LowerToMaxwell(std::array{read, EXIT});
    REQUIRE(static_cast<bool>(output));
    auto input_read = read;
    input_read.words[2] &= ~0x8000U;
    const auto input = LowerToMaxwell(std::array{input_read, EXIT});
    REQUIRE(static_cast<bool>(input));
    REQUIRE(input.instructions.size() == output.instructions.size());
    size_t changed = 0;
    for (size_t i = 0; i < input.instructions.size(); ++i) {
        const u64 delta = input.instructions[i] ^ output.instructions[i];
        if (delta == 0) continue;
        CHECK(delta == (u64{1} << 47));
        ++changed;
    }
    CHECK(changed == 1);
    auto map_read = read;
    map_read.words[2] &= ~0x3000U;
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{map_read, EXIT})));
}

TEST_CASE("NVN2 mesh material instructions retain operands under register pressure",
          "[video_core][ampere]") {
    const Instruction match{{0x1c0873a1, 0, 0x000e8000, 0x000e2200}};
    const Instruction multiply{{0x070d84a4, 2, 0x0f8e020d, 0x000fc600}};
    const Instruction gradient{{0x2852736d, 0x28000020, 0x001e0f3c, 0x10014200}};
    const auto matched = LowerToMaxwell(std::array{match, EXIT});
    REQUIRE(static_cast<bool>(matched));
    const auto guarded = LowerToMaxwell(std::array{multiply, EXIT});
    REQUIRE(static_cast<bool>(guarded));
    const auto sampled = LowerToMaxwell(std::array{gradient, EXIT});
    REQUIRE(static_cast<bool>(sampled));
    CHECK(std::ranges::any_of(sampled.instructions, [](u64 word) {
        return (word >> 52) == 0xde7 &&
               Shader::Maxwell::Decode(word) == Shader::Maxwell::Opcode::TXD_b &&
               ((word >> 8) & 255) == 40 && ((word >> 20) & 255) == 32;
    }));
    auto bad = gradient;
    bad.words[1] |= 1U << 8;
    CHECK_FALSE(static_cast<bool>(LowerToMaxwell(std::array{bad, EXIT})));
    auto high = gradient;
    high.words[0] = (high.words[0] & 0xffffU) | 0xe0d00000U;
    high.words[1] = (high.words[1] & ~255U) | 212U;
    const auto preserved = Shader::Ampere::PrepareRegisterPressure(high, 192);
    REQUIRE(preserved.valid);
    CHECK(preserved.instruction.Bits(24, 8) < 192);
    CHECK(preserved.instruction.Bits(32, 8) < 192);
    CHECK(preserved.instruction.Bits(16, 8) < 192);
    CHECK(preserved.instruction.Bits(64, 8) == 60);
}

TEST_CASE("NVN2 material loads use the guard and the complete GPU address",
          "[video_core][ampere]") {
    constexpr u32 literal = static_cast<u32>(Shader::HandleOp::Immediate);
    std::array program{literal, 1U, literal, 0x334002c4U, literal, 0x83U,
                       static_cast<u32>(Shader::HandleOp::NativeWord), literal, 0x12000000U,
                       static_cast<u32>(Shader::HandleOp::Or)};
    const auto unused = [](u32, u32) { return 0U; };
    const auto read = +[](u64 addr) -> u32 {
        CHECK(addr == 0x83334002c4ULL);
        return 0x10a1;
    };
    CHECK(Shader::EvaluateHandleProgram(program, unused, unused, 0, read) == 0x120010a1U);
    CHECK_FALSE(Shader::EvaluateHandleProgram(program, unused, unused).has_value());
    program[1] = 0;
    const auto forbidden = +[](u64) -> u32 { FAIL("bypassed global load"); return 0; };
    CHECK(Shader::EvaluateHandleProgram(program, unused, unused, 0, forbidden) == 0x12000000U);
}

} // namespace
