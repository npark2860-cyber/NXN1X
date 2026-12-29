// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Global memory: LDG, STG, ATOMG and RED at a 64-bit address. Where each field sits was read back
// from nvdisasm. An accepted form computes what lower_to_maxwell.h makes of it through the Maxwell
// translator (load_store_memory.cpp, atomic_operations_global_memory.cpp), and its address has the
// same IR shape: global_memory_to_storage_buffer_pass finds the storage buffer behind an address by
// that shape (PackUint2x32 of the low and high words, then IAdd of an Imm64 offset).

#include <optional>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere::Emit {
namespace {

// Size codes of a load or a store (73-75), numbered as Maxwell's LDG and STG number theirs.
constexpr u32 SIZE_U8 = 0;
constexpr u32 SIZE_S8 = 1;
constexpr u32 SIZE_U16 = 2;
constexpr u32 SIZE_S16 = 3;
constexpr u32 SIZE_32 = 4;
constexpr u32 SIZE_64 = 5;
constexpr u32 SIZE_128 = 6;

// Memory orders (77-80).
constexpr u32 ORDER_WEAK = 0;
constexpr u32 ORDER_CONSTANT = 4;
constexpr u32 ORDER_STRONG_SM = 5;
constexpr u32 ORDER_STRONG_GPU = 7;

/// The eviction priority (84-86) of an access without a cache hint.
constexpr u32 EVICT_NORMAL = 1;

// Operand types of an atomic (73-76), numbered as Maxwell's ATOM and RED number theirs.
constexpr u32 TYPE_U32 = 0;
constexpr u32 TYPE_S32 = 1;
constexpr u32 TYPE_U64 = 2;
constexpr u32 TYPE_F32 = 3;
constexpr u32 TYPE_F16X2 = 4;
constexpr u32 TYPE_S64 = 5;

// Atomic operations (87-90, RED 87-89), numbered as Maxwell's ATOM and RED number theirs.
constexpr u32 ATOMIC_ADD = 0;
constexpr u32 ATOMIC_MIN = 1;
constexpr u32 ATOMIC_MAX = 2;
constexpr u32 ATOMIC_INC = 3;
constexpr u32 ATOMIC_DEC = 4;
constexpr u32 ATOMIC_AND = 5;
constexpr u32 ATOMIC_OR = 6;
constexpr u32 ATOMIC_XOR = 7;
constexpr u32 ATOMIC_EXCH = 8;

/// The offsets the existing path takes for an atomic: Maxwell's ATOM and RED hold 20 bits.
constexpr s32 ATOMIC_OFFSET_MIN = -0x80000;
constexpr s32 ATOMIC_OFFSET_MAX = 0x7ffff;

// The floating-point atomics as ApplyFpAtomOp emits them; nvdisasm names them F32.FTZ.RN and
// F16x2.RN.
constexpr IR::FpControl F32_ATOMIC_CONTROL{
    .no_contraction = false,
    .rounding = IR::FpRounding::RN,
    .fmz_mode = IR::FmzMode::FTZ,
};
constexpr IR::FpControl F16_ATOMIC_CONTROL{
    .no_contraction = false,
    .rounding = IR::FpRounding::RN,
    .fmz_mode = IR::FmzMode::DontCare,
};

/// The IR atomic an operation on a type becomes.
enum class AtomicKind {
    IAdd,
    SMin,
    UMin,
    SMax,
    UMax,
    Inc,
    Dec,
    And,
    Or,
    Xor,
    Exchange,
    F32Add,
    F16x2Add,
    F16x2Min,
    F16x2Max,
};

/// Registers a load or a store of a size code spans.
u32 RegisterCount(u32 size) {
    if (size == SIZE_128) {
        return 4;
    }
    return size == SIZE_64 ? 2 : 1;
}

/// The signed 24-bit offset of every global address (40-63).
s32 SignedOffset(const Context& c) {
    const u32 field{c.Bits(40, 24)};
    return static_cast<s32>((field ^ 0x800000U) - 0x800000U);
}

/// The offset as Address() in load_store_memory.cpp hands it to Imm64: sign-extended to 64 bits.
IR::U64 OffsetImmediate(Context& c) {
    return c.ir.Imm64(static_cast<u64>(static_cast<s64>(SignedOffset(c))));
}

/// Maxwell's LDG.CG is a coherent load only in a native program's environment (load_store_memory.cpp).
bool IsNativeCoherent(const Context& c) {
    const Environment* const env{c.Settings().env};
    return env != nullptr && env->HasNativeInstructions();
}

/// Fields every global access shares: a 64-bit address (.E, the only one the existing path
/// takes), no eviction hint, and nothing in 92-104, which nvdisasm gives no meaning.
void CheckAccess(Context& c) {
    if (!c.Bit(72)) {
        c.Refuse("global access with a 32-bit address");
    }
    if (c.Bits(84, 3) != EVICT_NORMAL) {
        c.Refuse("global access with an eviction priority hint");
    }
    c.RequireClear(92, 13, "bits 92-104 of a global access");
}

/// [Ra.64 + offset]: the register pair plus the offset, as Address() builds it for .E.
IR::U64 RegisterAddress(Context& c) {
    const u32 base{c.Bits(24, 8)};
    if (base == RZ) {
        c.Refuse("global access at an absolute address");
    }
    return IR::U64{c.ir.IAdd(c.R64(base), OffsetImmediate(c))};
}

/// The carry out of a 32-bit sum: 1 where it wrapped past the addend.
IR::U32 CarryOf(Context& c, const IR::U32& sum, const IR::U32& addend) {
    const IR::U1 wrapped{c.ir.ILessThan(sum, addend, false)};
    return IR::U32{c.ir.Select(wrapped, c.ir.Imm32(1U), c.ir.Imm32(0U))};
}

/// [URn + offset], [Ra.U32 + URn + offset] or [Ra.64 + URn + offset]; `pair_bit` makes Ra a pair.
/// Ra is added word by word, as the lowering's IADD.CC and IADD.X add it: the low word then sums
/// the uniform pair's low word and the high word its high word, which is how the pass pairs the
/// two constant buffer words of a storage buffer address (offsets o and o + 4).
IR::U64 UniformAddress(Context& c, u32 uniform_field, u32 pair_bit) {
    const u32 uniform{c.Bits(uniform_field, 6)};
    const u32 base{c.Bits(24, 8)};
    const bool is_pair{c.Bit(pair_bit)};
    if (uniform == URZ) {
        c.Refuse("global address with URZ as its uniform part");
    }
    if (base == RZ) {
        return IR::U64{c.ir.IAdd(c.UR64(uniform), OffsetImmediate(c))};
    }
    if (uniform % 2 != 0) {
        c.Refuse("uniform register pair from an odd register");
    }
    if (is_pair && base % 2 != 0) {
        c.Refuse("register pair from an odd register");
    }
    const IR::U32 uniform_low{c.UR(uniform)};
    const IR::U32 uniform_high{c.UR(uniform + 1)};
    const IR::U32 low{c.ir.IAdd(uniform_low, c.R(base))};
    const IR::U32 high_sum{is_pair ? IR::U32{c.ir.IAdd(uniform_high, c.R(base + 1))}
                                   : uniform_high};
    const IR::U32 high{c.ir.IAdd(high_sum, CarryOf(c, low, uniform_low))};
    const IR::U64 pointer{c.ir.PackUint2x32(c.ir.CompositeConstruct(low, high))};
    return IR::U64{c.ir.IAdd(pointer, OffsetImmediate(c))};
}

/// desc[URn][Ra.64 + offset] (bit 76 of a uniform form): nvdisasm leaves the uniform pair out of
/// the address, and the lowering reads the address from Ra.64 alone; the pair only names the cache
/// policy of the access. The lowering takes it from an even uniform register and with Ra a pair.
IR::U64 DescriptorAddress(Context& c, u32 descriptor_field) {
    const u32 descriptor{c.Bits(descriptor_field, 6)};
    if (!c.Bit(90)) {
        c.Refuse("memory descriptor with a 32-bit register address");
    }
    if (descriptor == URZ || descriptor % 2 != 0) {
        c.Refuse("memory descriptor outside an even uniform register pair");
    }
    return RegisterAddress(c);
}

/// Fields loads and stores share: the form bit (91) the opcode implies, a memory descriptor (bit
/// 76) only in the uniform form, a size nvdisasm reads, and no modifier besides .E, size,
/// descriptor, order, predicate result, eviction and, in the uniform form, the pair bit (90).
void CheckLoadStore(Context& c, bool is_uniform_form) {
    CheckAccess(c);
    if (c.Bit(91) != is_uniform_form) {
        c.Refuse("global access whose bit 91 disagrees with its opcode");
    }
    if (c.Bit(76) && !is_uniform_form) {
        c.Refuse("register-addressed global access with bit 76");
    }
    if (c.Bits(73, 3) > SIZE_128) {
        c.Refuse("global access of an invalid size");
    }
    c.RequireOnly(Modifier(72, 15) | (is_uniform_form ? Modifier(90) : 0U));
}

/// The words of a wide load, written from `destination` up.
void SetWords(Context& c, u32 destination, const IR::Value& words, u32 count) {
    for (u32 index = 0; index < count; ++index) {
        c.SetR(destination + index, IR::U32{c.ir.CompositeExtract(words, index)});
    }
}

/// The load of a size code into the registers from `destination`, as the Maxwell translator's
/// LDG loads it, coherent where the lowering gives the load Maxwell's CG cache.
void Load(Context& c, u32 size, const IR::U64& address, u32 destination, bool is_coherent) {
    IR::IREmitter& ir{c.ir};
    switch (size) {
    case SIZE_U8:
        c.SetR(destination, ir.LoadGlobalU8(address, is_coherent));
        return;
    case SIZE_S8:
        c.SetR(destination, ir.LoadGlobalS8(address, is_coherent));
        return;
    case SIZE_U16:
        c.SetR(destination, ir.LoadGlobalU16(address, is_coherent));
        return;
    case SIZE_S16:
        c.SetR(destination, ir.LoadGlobalS16(address, is_coherent));
        return;
    case SIZE_32:
        c.SetR(destination, ir.LoadGlobal32(address, is_coherent));
        return;
    case SIZE_64:
        SetWords(c, destination, ir.LoadGlobal64(address, is_coherent), 2);
        return;
    case SIZE_128:
        SetWords(c, destination, ir.LoadGlobal128(address, is_coherent), 4);
        return;
    default:
        return;
    }
}

/// The memory order of a load, and whether it is a coherent load. Without a descriptor the
/// lowering takes CONSTANT and STRONG.SM with Maxwell's default cache. With one it takes the weak
/// order the same way, and STRONG.SM only for a 128-bit load without hints, which it gives the CG
/// cache. It refuses STRONG.GPU: a load other SMs' writes must reach (PTX ld.relaxed.gpu), which is
/// the coherent load Maxwell's LDG.CG makes, so it is emitted as one, unconfirmed.
bool CheckLoadOrder(Context& c, bool is_descriptor) {
    const u32 order{c.Bits(77, 4)};
    if (order == ORDER_STRONG_GPU) {
        if (is_descriptor) {
            c.Refuse("descriptor-addressed global load with STRONG.GPU order");
            return false;
        }
        c.MarkUnconfirmed("global load with STRONG.GPU order, taken as a coherent load");
        return true;
    }
    if (!is_descriptor) {
        if (order != ORDER_CONSTANT && order != ORDER_STRONG_SM) {
            c.Refuse("global load with a memory order other than CONSTANT or STRONG.SM");
        }
        return false;
    }
    if (order == ORDER_WEAK) {
        return false;
    }
    if (order != ORDER_STRONG_SM) {
        c.Refuse("descriptor-addressed global load with an order other than weak or STRONG.SM");
        return false;
    }
    if (c.Bits(73, 3) != SIZE_128 || c.Bits(64, 8) != 0) {
        c.Refuse("descriptor-addressed STRONG.SM global load other than 128 bits without hints");
        return false;
    }
    return IsNativeCoherent(c);
}

/// LDG: 0x381 at [Ra.64 + offset], 0x981 with a uniform register (32-37) in the address or, with
/// bit 76, as the memory descriptor of [Ra.64 + offset].
void Ldg(Context& c) {
    const bool is_uniform_form{c.Opcode() == 0x981};
    const bool is_descriptor{is_uniform_form && c.Bit(76)};
    const u32 size{c.Bits(73, 3)};
    const u32 destination{c.Bits(16, 8)};
    CheckLoadStore(c, is_uniform_form);
    const bool is_coherent{CheckLoadOrder(c, is_descriptor)};
    if (c.Bits(64, 4) != 0) {
        // The existing path gives zero without reading memory when the load predicate is false;
        // IR without a branch would read it.
        c.Refuse("global load with a load predicate");
    }
    // The L2 prefetch size (68-69) is a cache hint; the lowering drops it in the uniform form only.
    if (!is_uniform_form) {
        c.RequireClear(68, 2, "global load with a prefetch size hint");
    }
    c.RequireClear(70, 2, "bits 70-71 of a global load");
    if (c.Bits(81, 3) != PT) {
        c.Refuse("global load with a predicate result");
    }
    if (destination % RegisterCount(size) != 0) {
        c.Refuse("global load into a misaligned register");
    }
    // The register form has no operand at 32; the uniform form's register there is 6 bits wide.
    if (is_uniform_form) {
        c.RequireClear(38, 2, "bits beside the uniform register of a global load");
    } else {
        c.RequireClear(32, 8, "bits 32-39 of a register-addressed global load");
    }
    IR::U64 address;
    if (is_descriptor) {
        address = DescriptorAddress(c, 32);
    } else if (is_uniform_form) {
        address = UniformAddress(c, 32, 90);
    } else {
        address = RegisterAddress(c);
    }
    if (c.IsRefused()) {
        return;
    }
    Load(c, size, address, destination, is_coherent);
}

/// Word `index` of a store's data; the zero register stores zeros of any width.
IR::U32 DataWord(Context& c, u32 data, u32 index) {
    if (data == RZ) {
        return c.ir.Imm32(0U);
    }
    return c.R(data + index);
}

/// The store of a size code from the registers from `data`, as the Maxwell translator's STG
/// writes it. The write waits until the instruction is emitted.
void Store(Context& c, u32 size, const IR::U64& address, u32 data, bool coherent) {
    IR::IREmitter& ir{c.ir};
    const IR::U32 first{DataWord(c, data, 0)};
    switch (size) {
    case SIZE_U8:
        c.Defer([&ir, address, first] { ir.WriteGlobalU8(address, first); });
        return;
    case SIZE_S8:
        c.Defer([&ir, address, first] { ir.WriteGlobalS8(address, first); });
        return;
    case SIZE_U16:
        c.Defer([&ir, address, first] { ir.WriteGlobalU16(address, first); });
        return;
    case SIZE_S16:
        c.Defer([&ir, address, first] { ir.WriteGlobalS16(address, first); });
        return;
    case SIZE_32:
        c.Defer([&ir, address, first, coherent] { ir.WriteGlobal32(address, first, coherent); });
        return;
    case SIZE_64: {
        const IR::U32 second{DataWord(c, data, 1)};
        const IR::Value words{ir.CompositeConstruct(first, second)};
        c.Defer([&ir, address, words] { ir.WriteGlobal64(address, words); });
        return;
    }
    case SIZE_128: {
        const IR::U32 second{DataWord(c, data, 1)};
        const IR::U32 third{DataWord(c, data, 2)};
        const IR::U32 fourth{DataWord(c, data, 3)};
        const IR::Value words{ir.CompositeConstruct(first, second, third, fourth)};
        c.Defer([&ir, address, words] { ir.WriteGlobal128(address, words); });
        return;
    }
    default:
        return;
    }
}

/// STG: 0x386 at [Ra.64 + offset], 0x986 with a uniform register (64-69) in the address or, with
/// bit 76, as the memory descriptor of [Ra.64 + offset]. STRONG.GPU is supported
/// for word stores with a uniform base. Only descriptors accept weak order.
void Stg(Context& c) {
    const bool is_uniform_form{c.Opcode() == 0x986};
    const bool is_descriptor{is_uniform_form && c.Bit(76)};
    const u32 size{c.Bits(73, 3)};
    const u32 order{c.Bits(77, 4)};
    const u32 data{c.Bits(32, 8)};
    CheckLoadStore(c, is_uniform_form);
    const bool coherent = order == ORDER_STRONG_GPU && is_uniform_form && !is_descriptor &&
                          size == SIZE_32;
    if (!coherent && order != (is_descriptor ? ORDER_WEAK : ORDER_STRONG_SM)) {
        c.Refuse(is_descriptor ? "descriptor-addressed global store with an order other than weak"
                               : "global store with a memory order other than STRONG.SM");
    }
    c.RequireClear(16, 8, "destination field of a global store");
    c.RequireClear(81, 3, "bits 81-83 of a global store");
    if (is_uniform_form) {
        c.RequireClear(70, 2, "bits beside the uniform register of a global store");
    } else {
        c.RequireClear(64, 8, "bits 64-71 of a register-addressed global store");
    }
    if (data != RZ && data % RegisterCount(size) != 0) {
        c.Refuse("global store from a misaligned register");
    }
    IR::U64 address;
    if (is_descriptor) {
        address = DescriptorAddress(c, 64);
    } else if (is_uniform_form) {
        address = UniformAddress(c, 64, 90);
    } else {
        address = RegisterAddress(c);
    }
    if (c.IsRefused()) {
        return;
    }
    Store(c, size, address, data, coherent);
}

/// The IR atomic of an operation on a type, as ApplyIntegerAtomOp and ApplyFpAtomOp in
/// atomic_operations_global_memory.cpp pick it. Refused where the Maxwell translator only reads
/// the word (AtomOpNotApplicable), except INC and DEC on U32: there the hardware's own operation
/// (PTX atom.inc/atom.dec .u32, the IR's GlobalAtomicInc/Dec) is emitted, unconfirmed.
std::optional<AtomicKind> SelectAtomic(Context& c, u32 type, u32 operation) {
    const bool is_signed{type == TYPE_S32 || type == TYPE_S64};
    const bool is_integer{type == TYPE_U32 || type == TYPE_S32 || type == TYPE_U64 ||
                          type == TYPE_S64};
    if (type == TYPE_F32) {
        if (operation != ATOMIC_ADD) {
            c.Refuse("global F32 atomic other than ADD");
            return std::nullopt;
        }
        return AtomicKind::F32Add;
    }
    if (type == TYPE_F16X2) {
        switch (operation) {
        case ATOMIC_ADD:
            return AtomicKind::F16x2Add;
        case ATOMIC_MIN:
            return AtomicKind::F16x2Min;
        case ATOMIC_MAX:
            return AtomicKind::F16x2Max;
        default:
            c.Refuse("global F16x2 atomic other than ADD, MIN or MAX");
            return std::nullopt;
        }
    }
    if (!is_integer) {
        c.Refuse("global atomic on an F64 or invalid type");
        return std::nullopt;
    }
    switch (operation) {
    case ATOMIC_ADD:
        if (type == TYPE_S64) {
            // The Maxwell translator stores nothing for it.
            c.Refuse("global atomic ADD on S64");
            return std::nullopt;
        }
        return AtomicKind::IAdd;
    case ATOMIC_MIN:
        return is_signed ? AtomicKind::SMin : AtomicKind::UMin;
    case ATOMIC_MAX:
        return is_signed ? AtomicKind::SMax : AtomicKind::UMax;
    case ATOMIC_INC:
    case ATOMIC_DEC:
        if (type != TYPE_U32) {
            c.Refuse("global atomic INC or DEC on a type other than U32");
            return std::nullopt;
        }
        c.MarkUnconfirmed("global atomic INC or DEC, which the existing path only reads");
        return operation == ATOMIC_INC ? AtomicKind::Inc : AtomicKind::Dec;
    case ATOMIC_AND:
        return AtomicKind::And;
    case ATOMIC_OR:
        return AtomicKind::Or;
    case ATOMIC_XOR:
        return AtomicKind::Xor;
    case ATOMIC_EXCH:
        return AtomicKind::Exchange;
    default:
        c.Refuse("global atomic SAFEADD or an operation nvdisasm calls invalid");
        return std::nullopt;
    }
}

/// The operand of an atomic from `data`, typed as ApplyAtomOp reads it.
IR::Value AtomicOperand(Context& c, u32 type, u32 data) {
    switch (type) {
    case TYPE_U64:
    case TYPE_S64:
        return c.R64(data);
    case TYPE_F32:
        return c.F(data);
    case TYPE_F16X2:
        return c.ir.UnpackFloat2x16(c.R(data));
    default:
        return c.R(data);
    }
}

/// Emits the IR atomic; gives the old value.
IR::Value EmitAtomic(IR::IREmitter& ir, AtomicKind kind, const IR::U64& address,
                     const IR::Value& value) {
    switch (kind) {
    case AtomicKind::IAdd:
        return ir.GlobalAtomicIAdd(address, IR::U32U64{value});
    case AtomicKind::SMin:
        return ir.GlobalAtomicSMin(address, IR::U32U64{value});
    case AtomicKind::UMin:
        return ir.GlobalAtomicUMin(address, IR::U32U64{value});
    case AtomicKind::SMax:
        return ir.GlobalAtomicSMax(address, IR::U32U64{value});
    case AtomicKind::UMax:
        return ir.GlobalAtomicUMax(address, IR::U32U64{value});
    case AtomicKind::Inc:
        return ir.GlobalAtomicInc(address, IR::U32{value});
    case AtomicKind::Dec:
        return ir.GlobalAtomicDec(address, IR::U32{value});
    case AtomicKind::And:
        return ir.GlobalAtomicAnd(address, IR::U32U64{value});
    case AtomicKind::Or:
        return ir.GlobalAtomicOr(address, IR::U32U64{value});
    case AtomicKind::Xor:
        return ir.GlobalAtomicXor(address, IR::U32U64{value});
    case AtomicKind::Exchange:
        return ir.GlobalAtomicExchange(address, IR::U32U64{value});
    case AtomicKind::F32Add:
        return ir.GlobalAtomicF32Add(address, value, F32_ATOMIC_CONTROL);
    case AtomicKind::F16x2Add:
        return ir.GlobalAtomicF16x2Add(address, value, F16_ATOMIC_CONTROL);
    case AtomicKind::F16x2Min:
        return ir.GlobalAtomicF16x2Min(address, value, F16_ATOMIC_CONTROL);
    case AtomicKind::F16x2Max:
        return ir.GlobalAtomicF16x2Max(address, value, F16_ATOMIC_CONTROL);
    }
    return IR::Value{};
}

/// Fields every atomic shares: .E, STRONG.GPU order (the only one the lowering takes), no
/// eviction hint, nothing in 92-104.
void CheckAtomic(Context& c) {
    CheckAccess(c);
    if (c.Bits(77, 4) != ORDER_STRONG_GPU) {
        c.Refuse("global atomic with a memory order other than STRONG.GPU");
    }
}

/// The existing path takes 20-bit atomic offsets, all Maxwell's ATOM and RED hold; a wider one is
/// the same addition as a load's (Address()), so it is emitted unconfirmed.
void CheckAtomicOffset(Context& c) {
    const s32 offset{SignedOffset(c)};
    if (offset < ATOMIC_OFFSET_MIN || offset > ATOMIC_OFFSET_MAX) {
        c.MarkUnconfirmed("global atomic offset wider than 20 bits");
    }
}

/// The atomic waits until the instruction is emitted; its old word goes to `destination`.
void DeferAtomic(Context& c, AtomicKind kind, const IR::U64& address, const IR::Value& value,
                 u32 destination) {
    c.Defer([&c, kind, address, value, destination] {
        c.SetR(destination, IR::U32{EmitAtomic(c.ir, kind, address, value)});
    });
}

/// ATOMG (0x3a8) at [Ra.64 + offset] on a U32 word: the old word to Rd (16-23), the operand from
/// Rb (32-39). nvdisasm gives 64-71 no meaning in this form.
void Atomg(Context& c) {
    CheckAtomic(c);
    if (c.Bits(73, 4) != TYPE_U32) {
        c.Refuse("global atomic on a type other than U32");
    }
    c.RequireClear(64, 8, "bits 64-71 of a register-addressed global atomic");
    c.RequireClear(91, 1, "bit 91 of a register-addressed global atomic");
    if (c.Bits(81, 3) != PT) {
        c.Refuse("global atomic with a predicate result");
    }
    const std::optional<AtomicKind> kind{SelectAtomic(c, TYPE_U32, c.Bits(87, 4))};
    CheckAtomicOffset(c);
    const IR::U64 address{RegisterAddress(c)};
    const IR::U32 value{c.R(c.Bits(32, 8))};
    if (c.IsRefused() || !kind) {
        return;
    }
    DeferAtomic(c, *kind, address, value, c.Bits(16, 8));
}

/// ATOMG (0x9a8) at [URn.64 + offset] (64-69): the form the lowering takes, ADD on a U32 word with
/// RZ as Ra and the pair bit (70) set.
void AtomgUniform(Context& c) {
    CheckAtomic(c);
    if (c.Bits(73, 4) != TYPE_U32) {
        c.Refuse("global atomic on a type other than U32");
    }
    if (c.Bits(87, 4) != ATOMIC_ADD) {
        c.Refuse("uniform-addressed global atomic other than ADD");
    }
    if (c.Bits(24, 8) != RZ) {
        c.Refuse("uniform-addressed global atomic with a register in its address");
    }
    if (!c.Bit(70) || !c.Bit(91)) {
        c.Refuse("uniform-addressed global atomic without bits 70 and 91");
    }
    c.RequireClear(71, 1, "bit 71 of a uniform-addressed global atomic");
    if (c.Bits(81, 3) != PT) {
        c.Refuse("global atomic with a predicate result");
    }
    CheckAtomicOffset(c);
    const IR::U64 address{UniformAddress(c, 64, 70)};
    const IR::U32 value{c.R(c.Bits(32, 8))};
    if (c.IsRefused()) {
        return;
    }
    DeferAtomic(c, AtomicKind::IAdd, address, value, c.Bits(16, 8));
}

/// RED (0x98e): an atomic without a result, the operand from Rb (32-39). At [Ra.64 + offset] the
/// lowering takes U32, S32 and F32 ADD; at [URn.64 + offset] (64-69, bits 90 and 91 set, RZ as
/// Ra) the six types Maxwell's RED has.
void Red(Context& c) {
    const bool is_uniform_form{c.Bit(91)};
    const u32 type{c.Bits(73, 4)};
    const u32 data{c.Bits(32, 8)};
    CheckAtomic(c);
    c.RequireClear(16, 8, "destination field of a global reduction");
    c.RequireClear(81, 3, "bits 81-83 of a global reduction");
    if (is_uniform_form) {
        if (c.Bits(24, 8) != RZ) {
            c.Refuse("uniform-addressed global reduction with a register in its address");
        }
        if (!c.Bit(90)) {
            c.Refuse("uniform-addressed global reduction without bit 90");
        }
        c.RequireClear(70, 2, "bits beside the uniform register of a global reduction");
    } else {
        c.RequireClear(64, 8, "bits 64-71 of a register-addressed global reduction");
        c.RequireClear(90, 1, "bit 90 of a register-addressed global reduction");
        if (type != TYPE_U32 && type != TYPE_S32 && type != TYPE_F32) {
            c.Refuse("register-addressed global reduction on a 64-bit or F16x2 type");
        }
    }
    const std::optional<AtomicKind> kind{SelectAtomic(c, type, c.Bits(87, 3))};
    CheckAtomicOffset(c);
    const IR::U64 address{is_uniform_form ? UniformAddress(c, 64, 90) : RegisterAddress(c)};
    if (c.IsRefused() || !kind) {
        return;
    }
    const IR::Value value{AtomicOperand(c, type, data)};
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    c.Defer([&ir, kind, address, value] {
        static_cast<void>(EmitAtomic(ir, *kind, address, value));
    });
}

/// ATOMG.CAS (0x3a9) at [Ra.64 + offset] on a 32-bit word: Rd (16-23) gets the old word, which
/// becomes Rc (64-71) where it equals Rb (32-39), as PTX atom.cas.b32 defines it. The existing
/// path takes it only under a per-title switch and only with Rc = Rb + 1, so it is unconfirmed.
void AtomgCompareSwap(Context& c) {
    CheckAtomic(c);
    const u32 type{c.Bits(73, 4)};
    if (type != TYPE_U32 && type != TYPE_S32) {
        c.Refuse("global compare-and-swap on a 64-bit or invalid type");
    }
    c.RequireClear(87, 5, "bits 87-91 of a global compare-and-swap");
    if (c.Bits(81, 3) != PT) {
        c.Refuse("global compare-and-swap with a predicate result");
    }
    const IR::U64 address{RegisterAddress(c)};
    const IR::U32 compare{c.R(c.Bits(32, 8))};
    const IR::U32 replacement{c.R(c.Bits(64, 8))};
    const u32 destination{c.Bits(16, 8)};
    if (c.IsRefused()) {
        return;
    }
    c.MarkUnconfirmed("ATOMG.CAS, which the existing path takes only under a per-title switch");
    c.Defer([&c, address, compare, replacement, destination] {
        c.SetR(destination, c.ir.GlobalAtomicCompareExchange(address, compare, replacement));
    });
}

} // Anonymous namespace

bool EmitGlobal(Context& c) {
    switch (c.Opcode()) {
    case 0x381:
    case 0x981:
        Ldg(c);
        return true;
    case 0x386:
    case 0x986:
        Stg(c);
        return true;
    case 0x3a8:
        Atomg(c);
        return true;
    case 0x9a8:
        AtomgUniform(c);
        return true;
    case 0x98e:
        Red(c);
        return true;
    case 0x3a9:
        AtomgCompareSwap(c);
        return true;
    case 0xfae:
        // The semantics analysis refuses programs holding it (AsyncCopyUntracked).
        c.Refuse("asynchronous global-to-shared copy (LDGSTS)");
        return true;
    case 0x9af:
        c.Refuse("asynchronous copy group commit (LDGDEPBAR)");
        return true;
    default:
        return false;
    }
}

} // namespace Shader::Ampere::Emit
