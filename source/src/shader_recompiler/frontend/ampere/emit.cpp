// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <utility>

#include "shader_recompiler/frontend/ampere/control_flow.h"
#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere {
namespace Emit {

std::optional<ConstantAddress> HostConstant(u32 bank, u32 offset, u32 size) noexcept {
    if (bank >= PUSH_CONSTANT_FIRST_BANK && bank <= PUSH_CONSTANT_LAST_BANK) {
        if (offset + size > PUSH_CONSTANT_SLOT_SIZE) {
            return std::nullopt;
        }
        const u32 slot{bank - PUSH_CONSTANT_FIRST_BANK};
        return ConstantAddress{PUSH_CONSTANT_HOST_BANK, slot * PUSH_CONSTANT_SLOT_SIZE + offset};
    }
    if (bank >= HOST_BANK_COUNT) {
        return std::nullopt;
    }
    return ConstantAddress{bank, offset};
}

IR::U32 Context::R(u32 number) {
    if (is_uniform) {
        if (number > URZ) {
            Refuse("uniform register field above 63");
            return ir.Imm32(0U);
        }
        return UR(number);
    }
    if (number >= RZ) {
        return ir.Imm32(0U);
    }
    outcome.reads.set(Slot::R + number);
    return ir.GetReg(static_cast<IR::Reg>(number));
}

IR::U32 Context::UR(u32 number) {
    if (number >= URZ) {
        return ir.Imm32(0U);
    }
    outcome.reads.set(Slot::UR + number);
    return ir.GetReg(static_cast<IR::Reg>(Flow::UNIFORM_REG_BASE + number));
}

IR::F32 Context::F(u32 number) {
    return ir.BitCast<IR::F32>(R(number));
}

IR::U64 Context::R64(u32 number) {
    if (number == (is_uniform ? URZ : RZ)) {
        return ir.Imm64(u64{0});
    }
    if (number % 2 != 0) {
        Refuse("register pair from an odd register");
    }
    return ir.PackUint2x32(ir.CompositeConstruct(R(number), R(number + 1)));
}

IR::F64 Context::D(u32 number) {
    if (number == (is_uniform ? URZ : RZ)) {
        return ir.Imm64(0.0);
    }
    if (number % 2 != 0) {
        Refuse("register pair from an odd register");
    }
    return ir.PackDouble2x32(ir.CompositeConstruct(R(number), R(number + 1)));
}

IR::U64 Context::UR64(u32 number) {
    if (number >= URZ) {
        return ir.Imm64(u64{0});
    }
    if (number % 2 != 0) {
        Refuse("uniform register pair from an odd register");
    }
    return ir.PackUint2x32(ir.CompositeConstruct(UR(number), UR(number + 1)));
}

IR::U1 Context::P(u32 number, bool is_negated) {
    if (is_uniform) {
        return UP(number, is_negated);
    }
    if (number >= PT) {
        return ir.Imm1(!is_negated);
    }
    outcome.reads.set(Slot::P + number);
    return ir.GetPred(static_cast<IR::Pred>(number), is_negated);
}

IR::U1 Context::UP(u32 number, bool is_negated) {
    if (number >= PT) {
        return ir.Imm1(!is_negated);
    }
    outcome.reads.set(Slot::UP + number);
    return ir.GetPred(static_cast<IR::Pred>(static_cast<u32>(IR::Pred::UP0) + number), is_negated);
}

void Context::SetR(u32 number, const IR::U32& value) {
    if (is_uniform) {
        if (number > URZ) {
            Refuse("uniform register field above 63");
            return;
        }
        SetUR(number, value);
        return;
    }
    if (number >= RZ) {
        return;
    }
    if (register_writes.size() == register_writes.capacity()) {
        Refuse("more register results than the emitter keeps");
        return;
    }
    register_writes.push_back(RegisterWrite{number, Slot::R + number, value});
}

void Context::SetUR(u32 number, const IR::U32& value) {
    if (number >= URZ) {
        return;
    }
    if (register_writes.size() == register_writes.capacity()) {
        Refuse("more register results than the emitter keeps");
        return;
    }
    register_writes.push_back(
        RegisterWrite{Flow::UNIFORM_REG_BASE + number, Slot::UR + number, value});
}

void Context::SetF(u32 number, const IR::F32& value) {
    SetR(number, ir.BitCast<IR::U32>(value));
}

void Context::SetR64(u32 number, const IR::U64& value) {
    if (number == (is_uniform ? URZ : RZ)) {
        return;
    }
    if (number % 2 != 0) {
        Refuse("register pair from an odd register");
        return;
    }
    const IR::Value words{ir.UnpackUint2x32(value)};
    SetR(number, IR::U32{ir.CompositeExtract(words, 0)});
    SetR(number + 1, IR::U32{ir.CompositeExtract(words, 1)});
}

void Context::SetD(u32 number, const IR::F64& value) {
    if (number == (is_uniform ? URZ : RZ)) {
        return;
    }
    if (number % 2 != 0) {
        Refuse("register pair from an odd register");
        return;
    }
    const IR::Value words{ir.UnpackDouble2x32(value)};
    SetR(number, IR::U32{ir.CompositeExtract(words, 0)});
    SetR(number + 1, IR::U32{ir.CompositeExtract(words, 1)});
}

void Context::SetUR64(u32 number, const IR::U64& value) {
    if (number >= URZ) {
        return;
    }
    if (number % 2 != 0) {
        Refuse("uniform register pair from an odd register");
        return;
    }
    const IR::Value words{ir.UnpackUint2x32(value)};
    SetUR(number, IR::U32{ir.CompositeExtract(words, 0)});
    SetUR(number + 1, IR::U32{ir.CompositeExtract(words, 1)});
}

void Context::SetP(u32 number, const IR::U1& value) {
    if (is_uniform) {
        SetUP(number, value);
        return;
    }
    if (number >= PT) {
        return;
    }
    if (predicate_writes.size() == predicate_writes.capacity()) {
        Refuse("more predicate results than the emitter keeps");
        return;
    }
    predicate_writes.push_back(
        PredicateWrite{static_cast<IR::Pred>(number), Slot::P + number, value});
}

void Context::SetUP(u32 number, const IR::U1& value) {
    if (number >= PT) {
        return;
    }
    if (predicate_writes.size() == predicate_writes.capacity()) {
        Refuse("more predicate results than the emitter keeps");
        return;
    }
    const auto pred{static_cast<IR::Pred>(static_cast<u32>(IR::Pred::UP0) + number)};
    predicate_writes.push_back(PredicateWrite{pred, Slot::UP + number, value});
}

void Context::StoreShared(const IR::U32& address, const IR::U32& value) {
    Defer([this, address, value] { ir.WriteShared(32, address, value); });
}

void Context::Defer(std::function<void()> effect) {
    effects.push_back(std::move(effect));
}

Place Context::SecondOfThree() const noexcept {
    switch (Form()) {
    case 1:
        return Place::Register32;
    case 4:
        return Place::Immediate;
    case 5:
        return Place::Constant;
    case 6:
        return Place::Uniform;
    default:
        return Place::Register64;
    }
}

Place Context::ThirdOfThree() const noexcept {
    switch (Form()) {
    case 2:
        return Place::Immediate;
    case 3:
        return Place::Constant;
    case 7:
        return Place::Uniform;
    default:
        return Place::Register64;
    }
}

Place Context::SecondOfTwo() const noexcept {
    switch (Form()) {
    case 1:
        return Place::Register32;
    case 2:
    case 4:
        return Place::Immediate;
    case 6:
    case 7:
        return Place::Uniform;
    default:
        return Place::Constant;
    }
}

std::optional<ConstantAddress> Context::ConstantOperand(u32 size) {
    if (Bit(91)) {
        // c[URn][offset]: the existing path reads it only under its RE4 switch (bindless_alu).
        Refuse("constant buffer operand indexed by a uniform register");
        return std::nullopt;
    }
    const u32 bank{Bits(54, 5)};
    const u32 offset{Bits(38, 16)};
    if (offset % size != 0) {
        Refuse("misaligned constant buffer operand");
        return std::nullopt;
    }
    const std::optional<ConstantAddress> address{HostConstant(bank, offset, size)};
    if (!address) {
        Refuse("constant buffer word the host does not bind");
    }
    return address;
}

IR::U32 Context::Cbuf(const ConstantAddress& address, u32 extra) {
    return ir.GetCbuf(ir.Imm32(address.bank), ir.Imm32(address.offset + extra));
}

IR::U32 Context::At(Place place) {
    switch (place) {
    case Place::Register32:
        RequireClear(40, 22, "bits beside the register operand at 32");
        return R(Bits(32, 8));
    case Place::Register64:
        return R(Bits(64, 8));
    case Place::Immediate:
        return ir.Imm32(Immediate());
    case Place::Uniform:
        // The operand and its magnitude (62) and sign (63) were read back from nvdisasm.
        RequireClear(38, 24, "bits beside a uniform register operand");
        return UR(Bits(32, 6));
    case Place::Constant:
        break;
    }
    // The bank and offset were read back from nvdisasm, its magnitude (62) and sign (63) too.
    RequireClear(59, 3, "bits beside a constant buffer operand");
    const std::optional<ConstantAddress> address{ConstantOperand()};
    if (!address) {
        return ir.Imm32(0U);
    }
    return Cbuf(*address);
}

bool Context::IsNegated(Place place) const noexcept {
    switch (place) {
    case Place::Register32:
    case Place::Constant:
    case Place::Uniform:
        return Bit(63);
    case Place::Register64:
        return Bit(75);
    default:
        return false;
    }
}

bool Context::IsAbsolute(Place place) const noexcept {
    switch (place) {
    case Place::Register32:
    case Place::Constant:
    case Place::Uniform:
        return Bit(62);
    case Place::Register64:
        return Bit(74);
    default:
        return false;
    }
}

void Context::RequirePlain(Place place) noexcept {
    if (place == Place::Register32 || place == Place::Constant || place == Place::Uniform) {
        RequireClear(62, 2, "modifier on the operand at 32");
    }
}

void Context::RequireOnly(u32 known) noexcept {
    if ((Bits(MODIFIER_BASE, MODIFIER_COUNT) & ~known) != 0) {
        Refuse("modifier bit outside the verified set");
    }
}

EmitOutcome Context::Finish() {
    if (IsRefused()) {
        outcome.reads.reset();
        outcome.writes.reset();
        outcome.is_approximate = false;
        outcome.unconfirmed = {};
        return outcome;
    }
    // An effect may queue results of its own; the loop sees them.
    for (size_t index = 0; index < effects.size(); ++index) {
        effects[index]();
    }
    for (const RegisterWrite& write : register_writes) {
        outcome.writes.set(write.slot);
        ir.SetReg(static_cast<IR::Reg>(write.reg), write.value);
    }
    for (const PredicateWrite& write : predicate_writes) {
        outcome.writes.set(write.slot);
        ir.SetPred(write.pred, write.value);
    }
    return outcome;
}

/// Instructions that compute nothing. A transfer is not among them: the flow graph keeps it out
/// of the runs it hands over. What BSSY, BSYNC, BREAK and WARPSYNC do to the order of the lanes is
/// the semantics analysis's to accept or refuse before anything is emitted: once it accepted the
/// program, the lanes run one after the other with the same results, as the existing path runs
/// them (lower_to_maxwell.h, BSSY/BSYNC/BREAK/WARPSYNC).
bool EmitFlow(Context& c) {
    switch (c.Opcode()) {
    case 0x918: // NOP
    case 0x91a: // DEPBAR
    case 0x941: // BSYNC
    case 0x942: // BREAK
    case 0x945: // BSSY
    case 0x948: // WARPSYNC, immediate mask
    case 0x348: // WARPSYNC, register mask
        return true;
    default:
        return false;
    }
}

} // namespace Emit

EmitOutcome EmitInstruction(IR::IREmitter& ir, const Instruction& instruction,
                            const EmitSettings& settings) {
    Emit::Context c{ir, instruction, settings};
    // The families that name whole opcodes go first. Form 0 belongs to no arithmetic row: its low
    // bits only look like one.
    const bool is_whole_opcode{Emit::EmitFlow(c) || Emit::EmitMemory(c) || Emit::EmitGlobal(c) ||
                               Emit::EmitTexture(c) || Emit::EmitImage(c) || Emit::EmitStageIo(c) ||
                               Emit::EmitWarp(c) || Emit::EmitTensor(c) || Emit::EmitUniform(c)};
    const bool is_arithmetic{!is_whole_opcode && c.Form() != 0 &&
                             (Emit::EmitInteger(c) || Emit::EmitFloat(c) || Emit::EmitHalf(c) ||
                              Emit::EmitDouble(c) || Emit::EmitConversion(c))};
    if (!is_whole_opcode && !is_arithmetic) {
        c.Refuse("opcode without an emitter");
    }
    return c.Finish();
}

EmitOutcome EmitInstruction(IR::IREmitter& ir, const Instruction& instruction) {
    static constexpr EmitSettings COMPUTE_WITHOUT_ENVIRONMENT{};
    return EmitInstruction(ir, instruction, COMPUTE_WITHOUT_ENVIRONMENT);
}

} // namespace Shader::Ampere
