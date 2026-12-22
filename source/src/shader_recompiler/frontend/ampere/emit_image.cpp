// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Surface loads, stores, atomics and reductions: SULD, SUST, SUATOM and SURED. Where each field
// sits was read back from nvdisasm. An accepted form computes what lower_to_maxwell.h makes of it
// through the Maxwell translator (surface_load_store.cpp, surface_atomic_operations.cpp), in the
// same IR: the image instruction and its TextureInstInfo, the coordinates as MakeCoords builds
// them, and the handle texture_pass resolves (an immediate for a bound descriptor, which it reads
// from Environment::TextureBoundBuffer, a value for the others).

#include <array>
#include <bit>
#include <optional>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/emit_impl.h"

namespace Shader::Ampere {
namespace Emit {
namespace {

// Dimension codes (61-63), numbered as Maxwell's surface instructions number theirs.
constexpr u32 DIMENSION_1D = 0;
constexpr u32 DIMENSION_BUFFER = 1;
constexpr u32 DIMENSION_1D_ARRAY = 2;
constexpr u32 DIMENSION_2D = 3;
constexpr u32 DIMENSION_2D_ARRAY = 4;
constexpr u32 DIMENSION_3D = 5;

/// The coordinate registers of each dimension code, as MakeCoords and operands.cpp read them.
constexpr std::array<u32, 6> COORDINATE_COUNT{1, 1, 2, 2, 3, 3};

// Memory orders (77-80).
constexpr u32 ORDER_DEFAULT = 0;
constexpr u32 ORDER_STRONG_SM = 5;
constexpr u32 ORDER_STRONG_GPU = 7;
constexpr u32 ORDER_STRONG_SYS = 10;

/// The eviction priority (84-86) of an access without a cache hint.
constexpr u32 EVICT_NORMAL = 1;

// The channel masks (72-75) nvdisasm names for SULD.P and SUST.P: R, RG and RGBA.
constexpr u32 CHANNELS_R = 1;
constexpr u32 CHANNELS_RG = 3;
constexpr u32 CHANNELS_RGBA = 15;

// The operand types of an atomic (73-75) the existing path takes.
constexpr u32 ATOMIC_TYPE_U32 = 0;
constexpr u32 ATOMIC_TYPE_S32 = 1;

/// SUST.D's format (72-75) the existing path takes: .BA (72) with the B32 size (73-75 = 4).
constexpr u32 FORMAT_BYTE_ADDRESS_B32 = 0b1001;

// Atomic operations (87-90, SURED 87-89), numbered as Maxwell's SUATOM and SURED number theirs.
constexpr u32 ATOMIC_ADD = 0;
constexpr u32 ATOMIC_MIN = 1;
constexpr u32 ATOMIC_MAX = 2;
constexpr u32 ATOMIC_INC = 3;
constexpr u32 ATOMIC_DEC = 4;
constexpr u32 ATOMIC_AND = 5;
constexpr u32 ATOMIC_OR = 6;
constexpr u32 ATOMIC_XOR = 7;
constexpr u32 ATOMIC_EXCH = 8;

/// The native descriptor index (40-53) holds 14 bits; Maxwell's bound offset, which the existing
/// path copies it into, holds 13.
constexpr u32 MAXWELL_BOUND_INDEX_MAX = 0x1fff;

/// Where an instruction finds its descriptor.
enum class HandleKind {
    Register, // Rc at 64-71
    Bound,    // c[bank 54-58][index 40-53]
    Uniform,  // URc at 40-45, bit 91 set
};

/// The bank of a bound descriptor (54-58) and its index (40-53), in words.
u32 BoundBank(const Context& c) {
    return c.Bits(54, 5);
}

u32 BoundIndex(const Context& c) {
    return c.Bits(40, 14);
}

TextureType TypeOf(u32 dimension) {
    switch (dimension) {
    case DIMENSION_1D:
        return TextureType::Color1D;
    case DIMENSION_BUFFER:
        return TextureType::Buffer;
    case DIMENSION_1D_ARRAY:
        return TextureType::ColorArray1D;
    case DIMENSION_2D:
        return TextureType::Color2D;
    case DIMENSION_2D_ARRAY:
        return TextureType::ColorArray2D;
    default:
        return TextureType::Color3D;
    }
}

/// Fields every surface access shares: the IGN clamp (59-60, the only one Maxwell's translator
/// takes), a dimension nvdisasm names, no eviction hint, nothing in 76 or 92-104, which nvdisasm
/// gives no meaning, and bit 91 only where a uniform register holds the handle. The handle's own
/// fields: the bits a register or uniform handle leaves free are clear, a bound bank is one the
/// host binds.
void CheckCommon(Context& c, HandleKind kind) {
    if (c.Bits(59, 2) != 0) {
        c.Refuse("surface access with a clamp mode other than IGN");
    }
    if (c.Bits(61, 3) > DIMENSION_3D) {
        c.Refuse("surface dimension nvdisasm calls invalid");
    }
    if (c.Bits(84, 3) != EVICT_NORMAL) {
        c.Refuse("surface access with an eviction priority hint");
    }
    c.RequireClear(76, 1, "bit 76 of a surface access");
    c.RequireClear(92, 13, "bits 92-104 of a surface access");
    if (c.Bit(91) != (kind == HandleKind::Uniform)) {
        c.Refuse("surface access whose bit 91 disagrees with its opcode");
    }
    switch (kind) {
    case HandleKind::Register:
        c.RequireClear(40, 19, "bits 40-58 of a surface access with a register handle");
        return;
    case HandleKind::Uniform:
        // 46-53 hold an immediate beside the uniform handle that no reference gives a meaning.
        c.RequireClear(46, 13, "bits 46-58 of a surface access with a uniform handle");
        c.RequireClear(64, 8, "bits 64-71 of a surface access with a uniform handle");
        return;
    case HandleKind::Bound:
        c.RequireClear(64, 8, "bits 64-71 of a bound surface access");
        if (BoundBank(c) >= HOST_BANK_COUNT) {
            c.Refuse("bound surface descriptor in a bank the host does not bind");
        }
        if (BoundIndex(c) > MAXWELL_BOUND_INDEX_MAX) {
            c.MarkUnconfirmed("bound surface descriptor index past Maxwell's 13 bits");
        }
        return;
    }
}

/// The handle as the Maxwell translator gives it: the register's value, or the bound offset in
/// bytes as an immediate.
IR::U32 Handle(Context& c, HandleKind kind) {
    switch (kind) {
    case HandleKind::Register: {
        const u32 reg{c.Bits(64, 8)};
        if (reg == RZ) {
            c.Refuse("surface handle in RZ");
        }
        return c.R(reg);
    }
    case HandleKind::Uniform: {
        const u32 reg{c.Bits(40, 6)};
        if (reg == URZ) {
            c.Refuse("surface handle in URZ");
        }
        return c.UR(reg);
    }
    case HandleKind::Bound:
        break;
    }
    return c.Imm(BoundIndex(c) * 4);
}

/// SUST.P's bound descriptor (0xb9b). The lowering takes it as a bound handle where its bank is
/// the program's bound bank; in another bank it loads the descriptor word into a register and
/// stores through that (lower_to_maxwell.h, case 0xb9b). Both name the same word.
IR::U32 BoundStoreHandle(Context& c) {
    const Environment* const env{c.Env("bound surface store without an environment")};
    const u32 bank{BoundBank(c)};
    if (env == nullptr || bank == env->TextureBoundBuffer()) {
        return Handle(c, HandleKind::Bound);
    }
    return c.Cbuf(ConstantAddress{bank, BoundIndex(c) * 4});
}

/// The coordinates as MakeCoords builds them: x alone for 1D and buffers, otherwise a vector
/// whose array layer is the low 16 bits of its register.
IR::Value Coordinates(Context& c) {
    const u32 dimension{c.Bits(61, 3)};
    const u32 first{c.Bits(24, 8)};
    if (dimension > DIMENSION_3D || first + COORDINATE_COUNT[dimension] > RZ) {
        c.Refuse("surface coordinates in or past RZ");
        return c.Imm(0);
    }
    IR::IREmitter& ir{c.ir};
    const auto layer{[&](u32 index) {
        return ir.BitFieldExtract(c.R(first + index), c.Imm(0), c.Imm(16));
    }};
    const IR::U32 x{c.R(first)};
    switch (dimension) {
    case DIMENSION_1D:
    case DIMENSION_BUFFER:
        return x;
    case DIMENSION_1D_ARRAY:
        return ir.CompositeConstruct(x, layer(1));
    case DIMENSION_2D:
        return ir.CompositeConstruct(x, c.R(first + 1));
    case DIMENSION_2D_ARRAY: {
        const IR::U32 y{c.R(first + 1)};
        return ir.CompositeConstruct(x, y, layer(2));
    }
    default: {
        const IR::U32 y{c.R(first + 1)};
        const IR::U32 z{c.R(first + 2)};
        return ir.CompositeConstruct(x, y, z);
    }
    }
}

bool IsChannelMask(u32 channels) {
    return channels == CHANNELS_R || channels == CHANNELS_RG || channels == CHANNELS_RGBA;
}

/// SULD.P: 0x998 with the handle in a register, 0xb97 bound. The texels of the set channels go
/// to consecutive registers from Rd, as Maxwell's SULD writes them. STRONG.SYS gets a device
/// memory barrier on both sides, the MEMBAR.SYS the lowering puts around 0xb97's.
void SurfaceLoad(Context& c, HandleKind kind) {
    const u32 channels{c.Bits(72, 4)};
    const u32 order{c.Bits(77, 4)};
    const u32 destination{c.Bits(16, 8)};
    CheckCommon(c, kind);
    c.RequireClear(32, 8, "bits 32-39 of a surface load");
    c.RequireClear(87, 4, "bits 87-90 of a surface load");
    if (c.Bits(81, 3) != PT) {
        c.Refuse("surface load with a predicate result");
    }
    if (!IsChannelMask(channels)) {
        c.Refuse("surface load with a channel mask nvdisasm calls invalid");
        return;
    }
    if (order != ORDER_DEFAULT && order != ORDER_STRONG_SYS) {
        c.Refuse("surface load with a memory order other than the default or STRONG.SYS");
    }
    if (order == ORDER_STRONG_SYS && kind != HandleKind::Bound) {
        c.MarkUnconfirmed("surface load with STRONG.SYS order and a register handle");
    }
    if (destination == RZ) {
        c.Refuse("surface load into RZ");
    }
    if (destination % static_cast<u32>(std::popcount(channels)) != 0) {
        c.Refuse("surface load into a misaligned register");
    }
    if (c.IsRefused()) {
        return;
    }
    const IR::U32 handle{Handle(c, kind)};
    const IR::Value coords{Coordinates(c)};
    if (c.IsRefused()) {
        return;
    }
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(c.Bits(61, 3)));
    info.image_format.Assign(ImageFormat::Typeless);
    const bool is_fenced{order == ORDER_STRONG_SYS};
    c.Defer([&c, handle, coords, info, channels, destination, is_fenced] {
        if (is_fenced) {
            c.ir.DeviceMemoryBarrier();
        }
        const IR::Value texels{c.ir.ImageRead(handle, coords, info)};
        if (is_fenced) {
            c.ir.DeviceMemoryBarrier();
        }
        u32 reg{destination};
        for (u32 component = 0; component < 4; ++component) {
            if (((channels >> component) & 1) == 0) {
                continue;
            }
            c.SetR(reg, IR::U32{c.ir.CompositeExtract(texels, component)});
            ++reg;
        }
    });
}

/// The data of a store, padded with zeros to four words as MakeColor pads it.
IR::Value StoreData(Context& c, u32 data, u32 count) {
    std::array<IR::U32, 4> words;
    for (u32 index = 0; index < words.size(); ++index) {
        words[index] = index < count ? c.R(data + index) : c.Imm(0);
    }
    return c.ir.CompositeConstruct(words[0], words[1], words[2], words[3]);
}

/// The store waits until the instruction is emitted; a fenced one gets a device memory barrier
/// on both sides, the MEMBAR.GL or MEMBAR.SYS the lowering puts around a STRONG store.
void DeferStore(Context& c, const IR::U32& handle, const IR::Value& coords,
                const IR::Value& color, IR::TextureInstInfo info, bool is_fenced) {
    c.Defer([&ir = c.ir, handle, coords, color, info, is_fenced] {
        if (is_fenced) {
            ir.DeviceMemoryBarrier();
        }
        ir.ImageWrite(handle, coords, color, info);
        if (is_fenced) {
            ir.DeviceMemoryBarrier();
        }
    });
}

/// SUST.P: 0x99c with the handle in a register, 0xb9b bound, 0xf9b in a uniform register. The
/// data comes from Rb (32-39) up, one register a channel.
void SurfaceStore(Context& c, HandleKind kind) {
    const u32 channels{c.Bits(72, 4)};
    const u32 order{c.Bits(77, 4)};
    const u32 data{c.Bits(32, 8)};
    CheckCommon(c, kind);
    c.RequireClear(16, 8, "destination field of a surface store");
    c.RequireClear(81, 3, "bits 81-83 of a surface store");
    c.RequireClear(87, 4, "bits 87-90 of a surface store");
    if (!IsChannelMask(channels)) {
        c.Refuse("surface store with a channel mask nvdisasm calls invalid");
        return;
    }
    const bool is_fenced{order == ORDER_STRONG_SM || order == ORDER_STRONG_SYS};
    if (order != ORDER_DEFAULT && !is_fenced) {
        c.Refuse("surface store with a memory order other than the default or STRONG.SM/SYS");
    }
    if (is_fenced && kind != HandleKind::Bound) {
        c.MarkUnconfirmed("surface store with a STRONG order and a register or uniform handle");
    }
    const u32 count{static_cast<u32>(std::popcount(channels))};
    if (data + count > RZ) {
        c.Refuse("surface store data in or past RZ");
    }
    if (c.IsRefused()) {
        return;
    }
    const IR::U32 handle{kind == HandleKind::Bound ? BoundStoreHandle(c) : Handle(c, kind)};
    const IR::Value coords{Coordinates(c)};
    const IR::Value color{StoreData(c, data, count)};
    if (c.IsRefused()) {
        return;
    }
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(c.Bits(61, 3)));
    info.image_format.Assign(ImageFormat::Typeless);
    DeferStore(c, handle, coords, color, info, is_fenced);
}

/// SUST.D.BA.2D.STRONG.SM B32 (0xb9d), bound: a word at a byte address in x. Maxwell's SUST takes
/// .BA only in this shape, only in a compute program of an environment with native instructions,
/// and marks it byte-addressed and coherent; the lowering adds no barrier.
void SurfaceStoreByteAddress(Context& c) {
    const u32 data{c.Bits(32, 8)};
    CheckCommon(c, HandleKind::Bound);
    c.RequireClear(16, 8, "destination field of a surface store");
    c.RequireClear(81, 3, "bits 81-83 of a surface store");
    c.RequireClear(87, 4, "bits 87-90 of a surface store");
    if (c.Bits(72, 4) != FORMAT_BYTE_ADDRESS_B32) {
        c.Refuse("typed surface store other than .BA with B32");
    }
    if (c.Bits(77, 4) != ORDER_STRONG_SM) {
        c.Refuse("byte-addressed surface store with a memory order other than STRONG.SM");
    }
    if (c.Bits(61, 3) != DIMENSION_2D) {
        c.Refuse("byte-addressed surface store on a dimension other than 2D");
    }
    if (c.GetStage() != Stage::Compute) {
        c.Refuse("byte-addressed surface store outside a compute program");
    }
    const Environment* const env{c.Env("byte-addressed surface store without an environment")};
    if (env != nullptr && !env->HasNativeInstructions()) {
        c.Refuse("byte-addressed surface store in an environment without native instructions");
    }
    if (data == RZ) {
        c.Refuse("surface store data in RZ");
    }
    if (c.IsRefused()) {
        return;
    }
    const IR::U32 handle{Handle(c, HandleKind::Bound)};
    const IR::Value coords{Coordinates(c)};
    const IR::Value color{StoreData(c, data, 1)};
    if (c.IsRefused()) {
        return;
    }
    IR::TextureInstInfo info{};
    info.type.Assign(TextureType::Color2D);
    info.image_format.Assign(ImageFormat::R32_UINT);
    info.image_byte_address.Assign(1);
    info.image_coherent.Assign(1);
    DeferStore(c, handle, coords, color, info, false);
}

/// The IR atomic of an operation, as ApplyAtomicOp in surface_atomic_operations.cpp picks it.
IR::Value ApplyAtomic(IR::IREmitter& ir, u32 operation, bool is_signed, const IR::U32& handle,
                      const IR::Value& coords, const IR::U32& value, IR::TextureInstInfo info) {
    switch (operation) {
    case ATOMIC_ADD:
        return ir.ImageAtomicIAdd(handle, coords, value, info);
    case ATOMIC_MIN:
        return ir.ImageAtomicIMin(handle, coords, value, is_signed, info);
    case ATOMIC_MAX:
        return ir.ImageAtomicIMax(handle, coords, value, is_signed, info);
    case ATOMIC_INC:
        return ir.ImageAtomicInc(handle, coords, value, info);
    case ATOMIC_DEC:
        return ir.ImageAtomicDec(handle, coords, value, info);
    case ATOMIC_AND:
        return ir.ImageAtomicAnd(handle, coords, value, info);
    case ATOMIC_OR:
        return ir.ImageAtomicOr(handle, coords, value, info);
    case ATOMIC_XOR:
        return ir.ImageAtomicXor(handle, coords, value, info);
    default:
        return ir.ImageAtomicExchange(handle, coords, value, info);
    }
}

/// The dimensions the lowering takes for a bound atomic: 0x593 all but 1D_ARRAY, 0x59f buffers,
/// 2D and 3D. The others read their coordinates as every other surface access does.
bool IsLoweredBoundAtomicDimension(u32 opcode, u32 dimension) {
    if (opcode == 0x593) {
        return dimension != DIMENSION_1D_ARRAY;
    }
    return dimension == DIMENSION_BUFFER || dimension == DIMENSION_2D || dimension == DIMENSION_3D;
}

/// Fields an atomic or a reduction shares: STRONG.GPU order on a U32 or S32 word, no .BA.
void CheckAtomic(Context& c, HandleKind kind) {
    const u32 type{c.Bits(73, 3)};
    CheckCommon(c, kind);
    if (c.Bits(77, 4) != ORDER_STRONG_GPU) {
        c.Refuse("surface atomic with a memory order other than STRONG.GPU");
    }
    if (c.Bit(72)) {
        c.Refuse("byte-addressed surface atomic");
    }
    if (type != ATOMIC_TYPE_U32 && type != ATOMIC_TYPE_S32) {
        c.Refuse("surface atomic on a type other than U32 or S32");
    }
    if (kind != HandleKind::Bound) {
        return;
    }
    if (type == ATOMIC_TYPE_S32) {
        c.MarkUnconfirmed("bound surface atomic on S32");
    }
    if (!IsLoweredBoundAtomicDimension(c.Opcode(), c.Bits(61, 3))) {
        c.MarkUnconfirmed("bound surface atomic on a dimension the lowering does not take");
    }
}

/// SUATOM (0x394 register handle, 0x593 bound) and SURED (0x3a0, 0x59f): the operation on the
/// word at the coordinates with Rb (32-39); SUATOM writes the old word to Rd, SURED nothing.
void SurfaceAtomic(Context& c, HandleKind kind, bool is_reduction) {
    const u32 operation{is_reduction ? c.Bits(87, 3) : c.Bits(87, 4)};
    CheckAtomic(c, kind);
    if (is_reduction) {
        c.RequireClear(16, 8, "destination field of a surface reduction");
        c.RequireClear(81, 3, "bits 81-83 of a surface reduction");
        c.RequireClear(90, 1, "bit 90 of a surface reduction");
    } else {
        if (c.Bits(81, 3) != PT) {
            c.Refuse("surface atomic with a predicate result");
        }
        if (operation > ATOMIC_EXCH) {
            c.Refuse("surface atomic operation nvdisasm calls invalid");
        }
    }
    if (c.IsRefused()) {
        return;
    }
    const IR::U32 handle{Handle(c, kind)};
    const IR::Value coords{Coordinates(c)};
    const IR::U32 value{c.R(c.Bits(32, 8))};
    if (c.IsRefused()) {
        return;
    }
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(c.Bits(61, 3)));
    info.image_format.Assign(ImageFormat::R32_UINT);
    const bool is_signed{c.Bits(73, 3) == ATOMIC_TYPE_S32};
    const u32 destination{is_reduction ? RZ : c.Bits(16, 8)};
    c.Defer([&c, operation, is_signed, handle, coords, value, info, destination] {
        const IR::Value old{ApplyAtomic(c.ir, operation, is_signed, handle, coords, value, info)};
        c.SetR(destination, IR::U32{old});
    });
}

} // Anonymous namespace

bool EmitImage(Context& c) {
    switch (c.Opcode()) {
    case 0x998:
        SurfaceLoad(c, HandleKind::Register);
        return true;
    case 0xb97:
        SurfaceLoad(c, HandleKind::Bound);
        return true;
    case 0x99c:
        SurfaceStore(c, HandleKind::Register);
        return true;
    case 0xb9b:
        SurfaceStore(c, HandleKind::Bound);
        return true;
    case 0xf9b:
        SurfaceStore(c, HandleKind::Uniform);
        return true;
    case 0xb9d:
        SurfaceStoreByteAddress(c);
        return true;
    case 0x394:
        SurfaceAtomic(c, HandleKind::Register, false);
        return true;
    case 0x593:
        SurfaceAtomic(c, HandleKind::Bound, false);
        return true;
    case 0x3a0:
        SurfaceAtomic(c, HandleKind::Register, true);
        return true;
    case 0x59f:
        SurfaceAtomic(c, HandleKind::Bound, true);
        return true;
    case 0x396:
    case 0x595:
        c.Refuse("surface compare-and-swap (SUATOM.CAS)");
        return true;
    case 0x99a:
    case 0xb99:
        c.Refuse("typed surface load (SULD.D)");
        return true;
    case 0x99e:
        c.Refuse("typed surface store with a register handle (SUST.D)");
        return true;
    default:
        return false;
    }
}

} // namespace Emit

std::optional<u32> BoundImageBank(const Instruction& instruction) {
    switch (instruction.Bits(0, 12)) {
    case 0xb97:
    case 0xb9d:
    case 0x593:
    case 0x59f:
        return instruction.Bits(54, 5);
    default:
        // SUST.P's bound form (0xb9b) reads a descriptor of another bank through its value, as the
        // lowering does, so it does not tie the program to one bank.
        return std::nullopt;
    }
}

} // namespace Shader::Ampere
