// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// What a stage reads from and writes to the fixed function around it: special registers,
// attributes, interpolation, outputs and the fragment epilogue. Each form computes what the
// existing path (lower_to_maxwell.h, then the Maxwell translator) computes for it, in the same IR
// operations. Where a field sits was read back from nvdisasm; a field it shows nothing for is
// required clear.

#include <array>
#include <optional>

#include "shader_recompiler/environment.h"
#include "shader_recompiler/frontend/ampere/emit_impl.h"
#include "shader_recompiler/frontend/ir/attribute.h"
#include "shader_recompiler/program_header.h"

namespace Shader::Ampere {
namespace Emit {
namespace {

/// Special register numbers: the same as Maxwell's.
enum class SpecialRegister : u32 {
    LaneId = 0,
    InvocationId = 17,
    YDirection = 18,
    ThreadKill = 19,
    InvocationInfo = 29,
    WScaleFactorXY = 30,
    WScaleFactorZ = 31,
    ThreadId = 32,
    ThreadIdX = 33,
    ThreadIdY = 34,
    ThreadIdZ = 35,
    WorkgroupIdX = 37,
    WorkgroupIdY = 38,
    WorkgroupIdZ = 39,
    EqualMask = 56,
    LessMask = 57,
    LessEqualMask = 58,
    GreaterMask = 59,
    GreaterEqualMask = 60,
    VariableRate = 132,
};

/// CS2R's zero register (SRZ).
constexpr u32 ZERO_SPECIAL_REGISTER = 255;
/// SR_TID keeps x low, y from bit 16 in 8 bits and z from bit 26 in 6 bits.
constexpr u32 PACKED_ID_Y_OFFSET = 16;
constexpr u32 PACKED_ID_Y_BITS = 8;
constexpr u32 PACKED_ID_Z_OFFSET = 26;
constexpr u32 PACKED_ID_Z_BITS = 6;
/// SR_VARIABLE_RATE without variable-rate shading: a 1x1 fragment, its width and height in bytes
/// 1 and 2.
constexpr u32 ONE_BY_ONE_FRAGMENT = 0x00010100;
/// The existing path refuses CS2R into R249 and above.
constexpr u32 CS2R_FIRST_REFUSED_REGISTER = 249;

constexpr u32 ATTRIBUTE_SPACE_BYTES = 0x400;
constexpr u32 ATTRIBUTE_WORD_BYTES = 4;
/// a[0x5c]: a per-primitive hint on Ampere, such as the shading rate; nothing on Maxwell.
constexpr u32 PRIMITIVE_HINT_WORD = 0x5c / ATTRIBUTE_WORD_BYTES;
constexpr u32 TESSELLATION_COORDINATE_COUNT = 2;
constexpr u32 COMPONENT_COUNT = 4;
constexpr u32 RENDER_TARGET_COUNT = 8;

/// OUT's kind at 78-79: emit, cut, both, or neither (FINAL).
constexpr u32 OUT_FINAL = 0;
constexpr u32 OUT_EMIT = 1;
constexpr u32 OUT_CUT = 2;
constexpr u32 STREAM_MASK = 3;
/// PIXLD's value at 78-80 that is the sample's index (MY_INDEX).
constexpr u32 PIXEL_SAMPLE_INDEX = 3;
/// ISBERD's size at 74-75 that is a word (.32), and its region at 76-77 that is .ATTR.
constexpr u32 STAGE_BUFFER_WORD = 2;
constexpr u32 STAGE_BUFFER_ATTRIBUTES = 3;

/// Bits 92-104 lie between the modifiers and the scheduling. nvdisasm shows nothing for them in
/// any of these instructions and the corpus has them clear. Bit 91 the form table keeps clear.
void RequireUpperBitsClear(Context& c) {
    c.RequireClear(92, 13, "bits between the modifiers and the scheduling");
}

/// SR_TID: the three thread numbers in one word (move_special_register.cpp).
IR::U32 PackedThreadId(IR::IREmitter& ir) {
    const IR::Value id{ir.LocalInvocationId()};
    const IR::U32 x{ir.CompositeExtract(id, 0)};
    const IR::U32 y{ir.CompositeExtract(id, 1)};
    const IR::U32 z{ir.CompositeExtract(id, 2)};
    const IR::U32 xy{
        ir.BitFieldInsert(x, y, ir.Imm32(PACKED_ID_Y_OFFSET), ir.Imm32(PACKED_ID_Y_BITS))};
    return ir.BitFieldInsert(xy, z, ir.Imm32(PACKED_ID_Z_OFFSET), ir.Imm32(PACKED_ID_Z_BITS));
}

/// What the Maxwell translator reads for a special register (move_special_register.cpp), for the
/// numbers the existing path takes (lower_to_maxwell.h, S2R / S2UR); nothing for the others.
std::optional<IR::U32> ReadSpecialRegister(IR::IREmitter& ir, u32 number) {
    switch (static_cast<SpecialRegister>(number)) {
    case SpecialRegister::LaneId:
        return ir.LaneId();
    case SpecialRegister::InvocationId:
        return ir.InvocationId();
    case SpecialRegister::YDirection:
        return ir.BitCast<IR::U32>(ir.YDirection());
    case SpecialRegister::ThreadKill:
        // A helper invocation is a killed thread that still runs.
        return IR::U32{ir.Select(ir.IsHelperInvocation(), ir.Imm32(~0U), ir.Imm32(0U))};
    case SpecialRegister::InvocationInfo:
        return ir.InvocationInfo();
    case SpecialRegister::WScaleFactorXY:
        return ir.SR_WScaleFactorXY();
    case SpecialRegister::WScaleFactorZ:
        return ir.SR_WScaleFactorZ();
    case SpecialRegister::ThreadId:
        return PackedThreadId(ir);
    case SpecialRegister::ThreadIdX:
        return ir.LocalInvocationIdX();
    case SpecialRegister::ThreadIdY:
        return ir.LocalInvocationIdY();
    case SpecialRegister::ThreadIdZ:
        return ir.LocalInvocationIdZ();
    case SpecialRegister::WorkgroupIdX:
        return ir.WorkgroupIdX();
    case SpecialRegister::WorkgroupIdY:
        return ir.WorkgroupIdY();
    case SpecialRegister::WorkgroupIdZ:
        return ir.WorkgroupIdZ();
    case SpecialRegister::EqualMask:
        return ir.SubgroupEqMask();
    case SpecialRegister::LessMask:
        return ir.SubgroupLtMask();
    case SpecialRegister::LessEqualMask:
        return ir.SubgroupLeMask();
    case SpecialRegister::GreaterMask:
        return ir.SubgroupGtMask();
    case SpecialRegister::GreaterEqualMask:
        return ir.SubgroupGeMask();
    case SpecialRegister::VariableRate:
        // The host has no variable-rate shading.
        return ir.Imm32(ONE_BY_ONE_FRAGMENT);
    default:
        return std::nullopt;
    }
}

/// The fields of S2R, S2UR and CS2R beside the destination and the register number: Ra, the
/// second word and bits 64-71. nvdisasm shows nothing for them and the corpus has them clear.
void RequireSpecialRegisterFieldsClear(Context& c) {
    c.RequireClear(24, 8, "register field at 24 of a special register read");
    c.RequireClear(32, 32, "second word of a special register read");
    c.RequireClear(64, 8, "bits 64-71 of a special register read");
    RequireUpperBitsClear(c);
}

/// The special register at 72 into the destination at 16.
void ReadSpecialRegisterInto(Context& c) {
    const std::optional<IR::U32> value{ReadSpecialRegister(c.ir, c.Bits(72, 8))};
    if (!value) {
        c.Refuse("special register the existing path does not read");
        return;
    }
    c.SetR(c.Bits(16, 8), *value);
}

void S2r(Context& c) {
    RequireSpecialRegisterFieldsClear(c);
    c.RequireOnly(Modifier(72, 8));
    if (c.IsRefused()) {
        return;
    }
    ReadSpecialRegisterInto(c);
}

/// A uniform register holds what every lane has. Of the special registers the existing path
/// reads, only the work group's number is known to be such.
bool IsSameInEveryLane(u32 number) {
    switch (static_cast<SpecialRegister>(number)) {
    case SpecialRegister::WorkgroupIdX:
    case SpecialRegister::WorkgroupIdY:
    case SpecialRegister::WorkgroupIdZ:
        return true;
    default:
        return false;
    }
}

void S2ur(Context& c) {
    RequireSpecialRegisterFieldsClear(c);
    // The destination is UR0-UR63 at 16-21: nvdisasm shows nothing for bits 22 and 23.
    c.RequireClear(22, 2, "bits 22-23 of S2UR");
    c.RequireOnly(Modifier(72, 8));
    if (!IsSameInEveryLane(c.Bits(72, 8))) {
        c.Refuse("S2UR of a special register not known to be the same in every lane");
    }
    if (c.IsRefused()) {
        return;
    }
    c.UseUniformBanks();
    ReadSpecialRegisterInto(c);
}

/// CS2R.64 of SRZ: a register pair of zeros, as the existing path moves them (lower_to_maxwell.h,
/// CS2R SRZ, two MOV32I).
void Cs2r(Context& c) {
    RequireSpecialRegisterFieldsClear(c);
    if (c.Bits(72, 8) != ZERO_SPECIAL_REGISTER) {
        c.Refuse("CS2R of a special register other than SRZ");
    }
    if (!c.Bit(80)) {
        c.Refuse("CS2R.32");
    }
    c.RequireOnly(Modifier(72, 9));
    const u32 dest{c.Bits(16, 8)};
    // A register pair starts at an even register; the corpus has no other.
    if (dest % 2 != 0) {
        c.Refuse("CS2R.64 into an odd register");
    }
    if (dest >= CS2R_FIRST_REFUSED_REGISTER) {
        c.Refuse("CS2R into R249 and above");
    }
    if (c.IsRefused()) {
        return;
    }
    c.SetR(dest, c.Imm(0));
    c.SetR(dest + 1, c.Imm(0));
}

/// Whether IPA scales an attribute by w, as the Maxwell translator decides it
/// (load_store_attribute.cpp): a legacy attribute unless constant; a generic one by the
/// interpolation the program header gives its first component in use, none counting as
/// perspective. Nothing when the header is needed and missing.
std::optional<bool> IsPerspective(Context& c, IR::Attribute attribute, bool is_constant) {
    if (is_constant) {
        return false;
    }
    if (IR::IsLegacyAttribute(attribute)) {
        return true;
    }
    if (!IR::IsGeneric(attribute)) {
        return false;
    }
    Environment* const env{c.Env("IPA of a generic attribute without the program header")};
    if (env == nullptr) {
        return std::nullopt;
    }
    const u32 generic{IR::GenericAttributeIndex(attribute)};
    for (const PixelImap component : env->SPH().ps.GenericInputMap(generic)) {
        if (component != PixelImap::Unused) {
            return component == PixelImap::Perspective;
        }
    }
    return true;
}

/// IPA of a barycentric coordinate (load_store_attribute.cpp): the header's system value map
/// says whether it is screen-linear; otherwise it is scaled by w unless constant.
std::optional<IR::F32> Barycentric(Context& c, IR::Attribute attribute, bool is_constant) {
    Environment* const env{c.Env("IPA of a barycentric coordinate without the program header")};
    if (env == nullptr) {
        return std::nullopt;
    }
    const u32 system_value{static_cast<u32>(attribute) -
                           static_cast<u32>(IR::Attribute::ViewportMask)};
    if (env->SPH().ps.SystemValuesDImap(system_value) == PixelImap::ScreenLinear) {
        const bool is_u{attribute == IR::Attribute::BaryCoordU};
        return c.ir.GetAttribute(is_u ? IR::Attribute::BaryCoordNoPerspU
                                      : IR::Attribute::BaryCoordNoPerspV);
    }
    const IR::F32 value{c.ir.GetAttribute(attribute)};
    if (is_constant) {
        return value;
    }
    return IR::F32{c.ir.FPMul(value, c.ir.GetAttribute(IR::Attribute::PositionW))};
}

/// The base attribute selects interpolation even when the source address is indexed.
std::optional<IR::F32> Interpolated(Context& c, IR::Attribute attribute, bool is_constant,
                                    u32 index) {
    if (attribute == IR::Attribute::BaryCoordU || attribute == IR::Attribute::BaryCoordV) {
        return Barycentric(c, attribute, is_constant);
    }
    const std::optional<bool> is_perspective{IsPerspective(c, attribute, is_constant)};
    if (!is_perspective) {
        return std::nullopt;
    }
    const auto load = [&] {
        if (index == URZ) {
            return c.ir.GetAttribute(attribute);
        }
        // IPA names a word, but both the uniform offset and GetAttributeIndexed use bytes.
        const auto base = c.ir.Imm32(static_cast<u32>(attribute) * ATTRIBUTE_WORD_BYTES);
        return c.ir.GetAttributeIndexed(IR::U32{c.ir.IAdd(c.UR(index), base)});
    };
    const IR::F32 value{load()};
    if (!*is_perspective) {
        return value;
    }
    return IR::F32{c.ir.FPMul(value, c.ir.GetAttribute(IR::Attribute::PositionW))};
}

/// IPA.PASS and IPA.CONSTANT at the pixel's own location (0x326 or uniform-indexed 0x526). The
/// attribute is bits 64-71, a word index as IR::Attribute numbers them.
void Ipa(Context& c) {
    if (c.GetStage() != Stage::Fragment) {
        c.Refuse("IPA outside a fragment program");
    }
    const bool indexed = c.Opcode() == 0x526;
    if (indexed) {
        c.RequireClear(30, 2, "bits 30-31 of the IPA uniform index");
    } else {
        c.RequireClear(24, 8, "register field at 24 of IPA");
    }
    // Only IPA.OFFSET reads the register at 32.
    if (c.Bits(32, 8) != RZ) {
        c.Refuse("IPA with an offset register");
    }
    c.RequireClear(40, 24, "bits beside the offset register of IPA");
    // The existing path reads IPA.CENTROID at the pixel's centre: the host has no per-instruction
    // centroid.
    if (c.Bit(76)) {
        c.Refuse("IPA.CENTROID");
    }
    if (c.Bit(79)) {
        c.Refuse("IPA other than PASS and CONSTANT");
    }
    if (c.Bits(81, 3) != PT) {
        c.Refuse("IPA with a predicate result");
    }
    c.RequireOnly(Modifier(76) | Modifier(78, 2) | Modifier(81, 3));
    RequireUpperBitsClear(c);
    if (c.IsRefused()) {
        return;
    }
    const auto attribute{static_cast<IR::Attribute>(c.Bits(64, 8))};
    const auto value = Interpolated(c, attribute, c.Bit(78), indexed ? c.Bits(24, 6) : URZ);
    if (!value) {
        return;
    }
    c.SetF(c.Bits(16, 8), *value);
}

/// The attribute words an ALD or AST names: the address at 40-49, the size at 74-75.
struct AttributeWords {
    u32 first;
    u32 count;
};

/// Whole words inside the attribute space, as the existing path checks them (lower_to_maxwell.h,
/// ALD / AST).
std::optional<AttributeWords> AttributeWordsOf(Context& c) {
    const u32 address{c.Bits(40, 10)};
    const u32 count{c.Bits(74, 2) + 1};
    if (address % ATTRIBUTE_WORD_BYTES != 0) {
        c.Refuse("misaligned attribute address");
        return std::nullopt;
    }
    if (address + count * ATTRIBUTE_WORD_BYTES > ATTRIBUTE_SPACE_BYTES) {
        c.Refuse("attribute access past the attribute space");
        return std::nullopt;
    }
    return AttributeWords{address / ATTRIBUTE_WORD_BYTES, count};
}

/// The bits of ALD and AST that nvdisasm shows nothing for. Ra (RZ) and bits 76-77 (no .P) the
/// form table fixes; bit 79 is .O.
void RequireAttributeFieldsClear(Context& c) {
    c.RequireClear(50, 14, "bits above the attribute address");
    c.RequireOnly(Modifier(74, 2) | Modifier(79));
    RequireUpperBitsClear(c);
}

/// ALD.O of a[0x2f0] to a[0x2f7] in a tessellation evaluation program reads the tessellation
/// coordinates, the only output the existing path lets an ALD read.
bool IsTessellationCoordinate(Context& c, const AttributeWords& words) {
    const u32 first{static_cast<u32>(IR::Attribute::TessellationEvaluationPointU)};
    return c.GetStage() == Stage::TessellationEval && words.first >= first &&
           words.first + words.count <= first + TESSELLATION_COORDINATE_COUNT;
}

/// ALD: the vertex at 32 (load_store_attribute.cpp, ALD without an index register).
void Ald(Context& c) {
    RequireAttributeFieldsClear(c);
    c.RequireClear(64, 8, "bits 64-71 of ALD");
    const std::optional<AttributeWords> words{AttributeWordsOf(c)};
    if (!words) {
        return;
    }
    if (c.Bit(79) && !IsTessellationCoordinate(c, *words)) {
        c.Refuse("ALD.O other than the tessellation coordinates");
    }
    const u32 dest{c.Bits(16, 8)};
    // A load into RZ does nothing.
    if (c.IsRefused() || dest == RZ) {
        return;
    }
    if (dest + words->count > RZ) {
        c.Refuse("ALD past the last register");
        return;
    }
    const IR::U32 vertex{c.R(c.Bits(32, 8))};
    for (u32 element = 0; element < words->count; ++element) {
        const auto attribute{static_cast<IR::Attribute>(words->first + element)};
        c.SetF(dest + element, c.ir.GetAttribute(attribute, vertex));
    }
}

/// AST: the values from 32 up, the vertex at 64 (load_store_attribute.cpp, AST without an index
/// register).
void Ast(Context& c) {
    RequireAttributeFieldsClear(c);
    // nvdisasm shows nothing for a value there.
    c.RequireClear(16, 8, "field at 16 of AST");
    if (c.Bit(79)) {
        c.Refuse("AST with the output bit");
    }
    const std::optional<AttributeWords> range{AttributeWordsOf(c)};
    if (!range || c.IsRefused()) {
        return;
    }
    // The existing path drops a store of the per-primitive hint: nothing reads it back, and
    // without it every fragment is shaded at full rate.
    if (range->first == PRIMITIVE_HINT_WORD && range->count == 1) {
        return;
    }
    const u32 source{c.Bits(32, 8)};
    if (source != RZ && source + range->count > RZ) {
        c.Refuse("AST past the last register");
        return;
    }
    const IR::U32 vertex{c.R(c.Bits(64, 8))};
    std::array<IR::F32, COMPONENT_COUNT> values{};
    for (u32 element = 0; element < range->count; ++element) {
        // RZ stores zeros.
        values[element] = c.F(source == RZ ? RZ : source + element);
    }
    c.Defer([&c, words = *range, values, vertex] {
        for (u32 element = 0; element < words.count; ++element) {
            const auto attribute{static_cast<IR::Attribute>(words.first + element)};
            c.ir.SetAttribute(attribute, values[element], vertex);
        }
    });
}

/// OUT.EMIT, OUT.CUT and both in a geometry program (lower_to_maxwell.h, OUT;
/// output_geometry.cpp): the stream is the low two bits of the register at 32. The host has no
/// output handle, so the result is zero.
void Out(Context& c) {
    if (c.GetStage() != Stage::Geometry) {
        c.Refuse("OUT outside a geometry program");
    }
    c.RequireClear(40, 24, "bits beside the stream register of OUT");
    c.RequireClear(64, 8, "bits 64-71 of OUT");
    c.RequireOnly(Modifier(78, 2));
    RequireUpperBitsClear(c);
    const u32 kind{c.Bits(78, 2)};
    const u32 dest{c.Bits(16, 8)};
    const u32 stream_register{c.Bits(32, 8)};
    if (kind == OUT_FINAL && (dest != RZ || stream_register != RZ)) {
        c.Refuse("OUT.FINAL with a register");
    }
    // OUT.FINAL has no host operation.
    if (c.IsRefused() || kind == OUT_FINAL) {
        return;
    }
    const IR::U32 stream{c.ir.BitwiseAnd(c.R(stream_register), c.Imm(STREAM_MASK))};
    const bool is_emit{(kind & OUT_EMIT) != 0};
    const bool is_cut{(kind & OUT_CUT) != 0};
    c.Defer([&c, stream, is_emit, is_cut] {
        if (is_emit) {
            c.ir.EmitVertex(stream);
        }
        if (is_cut) {
            c.ir.EndPrimitive(stream);
        }
    });
    c.SetR(dest, c.Imm(0));
}

/// PIXLD.MY_INDEX: the sample's index (lower_to_maxwell.h, PIXLD; pixel_load.cpp).
void Pixld(Context& c) {
    if (c.GetStage() != Stage::Fragment) {
        c.Refuse("PIXLD outside a fragment program");
    }
    // nvdisasm shows no register at 24; the existing path takes R0 and RZ there.
    const u32 unused_register{c.Bits(24, 8)};
    if (unused_register != 0 && unused_register != RZ) {
        c.Refuse("PIXLD with a register at 24");
    }
    c.RequireClear(32, 32, "second word of PIXLD");
    c.RequireClear(64, 8, "bits 64-71 of PIXLD");
    if (c.Bits(78, 3) != PIXEL_SAMPLE_INDEX) {
        c.Refuse("PIXLD of a value other than the sample index");
    }
    if (c.Bits(81, 3) != PT) {
        c.Refuse("PIXLD with a predicate result");
    }
    c.RequireOnly(Modifier(78, 6));
    RequireUpperBitsClear(c);
    const u32 dest{c.Bits(16, 8)};
    // The existing path emits nothing for RZ.
    if (c.IsRefused() || dest == RZ) {
        return;
    }
    c.SetR(dest, c.ir.SampleId());
}

/// ISBERD in a geometry or tessellation program: a vertex's handle is its number there, so the
/// read copies Ra (lower_to_maxwell.h, ISBERD, a Maxwell MOV).
void IsberdHandle(Context& c) {
    c.RequireClear(32, 32, "second word of ISBERD");
    c.RequireClear(64, 8, "bits 64-71 of ISBERD");
    c.RequireOnly(0);
    RequireUpperBitsClear(c);
    const u32 source{c.Bits(24, 8)};
    if (source == RZ) {
        c.Refuse("ISBERD of RZ");
    }
    if (c.IsRefused()) {
        return;
    }
    c.SetR(c.Bits(16, 8), c.R(source));
}

/// ISBERD.32.ATTR in a task or mesh program: the stage buffer's word at Ra plus the offset at
/// 40-63 (lower_to_maxwell.h, ISBERD; internal_stage_buffer_entry_read.cpp, ISBE_nx2).
void IsberdStageBuffer(Context& c) {
    c.RequireClear(32, 8, "field at 32 of ISBERD");
    c.RequireClear(64, 8, "bits 64-71 of ISBERD");
    // The existing path reads a whole word whatever the size.
    if (c.Bits(74, 2) != STAGE_BUFFER_WORD) {
        c.Refuse("ISBERD of less than a word");
    }
    if (c.Bits(76, 2) != STAGE_BUFFER_ATTRIBUTES) {
        c.Refuse("ISBERD outside the attribute region");
    }
    // The existing path drops .SKEW.
    if (c.Bit(78)) {
        c.Refuse("ISBERD.SKEW");
    }
    if (c.Bit(79)) {
        c.Refuse("ISBERD.O");
    }
    c.RequireOnly(Modifier(74, 6));
    RequireUpperBitsClear(c);
    const u32 dest{c.Bits(16, 8)};
    if (dest == RZ) {
        c.Refuse("ISBERD into RZ");
    }
    if (c.IsRefused()) {
        return;
    }
    const IR::U32 base{c.R(c.Bits(24, 8))};
    const IR::U32 address{c.ir.IAdd(base, c.Imm(c.Bits(40, 24)))};
    c.SetR(dest, c.ir.IsbeRead(address));
}

void Isberd(Context& c) {
    switch (c.GetStage()) {
    case Stage::Geometry:
    case Stage::TessellationControl:
    case Stage::TessellationEval:
        IsberdHandle(c);
        return;
    case Stage::Task:
    case Stage::Mesh:
        IsberdStageBuffer(c);
        return;
    default:
        c.Refuse("ISBERD outside the geometry, tessellation, task and mesh stages");
        return;
    }
}

IR::U32 RegisterBits(IR::IREmitter& ir, u32 number) {
    return ir.GetReg(static_cast<IR::Reg>(number));
}

IR::F32 RegisterAsFloat(IR::IREmitter& ir, u32 number) {
    return ir.BitCast<IR::F32>(RegisterBits(ir, number));
}

/// What Maxwell's ExitFragment writes (exit_program.cpp): from R0 up, a register for each
/// component of every render target the header enables any of, the enabled ones as colours;
/// then the sample mask and, one register further, the depth.
void WriteFragmentOutputs(IR::IREmitter& ir, const ProgramHeader& sph) {
    u32 source{0};
    for (u32 render_target = 0; render_target < RENDER_TARGET_COUNT; ++render_target) {
        if (!sph.ps.HasOutputComponents(render_target)) {
            continue;
        }
        const std::array<bool, COMPONENT_COUNT> mask{sph.ps.EnabledOutputComponents(render_target)};
        for (u32 component = 0; component < COMPONENT_COUNT; ++component) {
            if (mask[component]) {
                ir.SetFragColor(render_target, component, RegisterAsFloat(ir, source));
            }
            ++source;
        }
    }
    if (sph.ps.omap.sample_mask != 0) {
        ir.SetSampleMask(RegisterBits(ir, source));
    }
    if (sph.ps.omap.depth != 0) {
        ir.SetFragDepth(RegisterAsFloat(ir, source + 1));
    }
}

} // Anonymous namespace

bool EmitStageIo(Context& c) {
    switch (c.Opcode()) {
    case 0x919:
        S2r(c);
        return true;
    case 0x9c3:
        S2ur(c);
        return true;
    case 0x805:
        Cs2r(c);
        return true;
    case 0x326:
    case 0x526:
        Ipa(c);
        return true;
    case 0x321:
        Ald(c);
        return true;
    case 0x322:
        Ast(c);
        return true;
    case 0x324:
        Out(c);
        return true;
    case 0x925:
        Pixld(c);
        return true;
    case 0x923:
        Isberd(c);
        return true;
    case 0x34e: // LEPC
        c.Refuse("program counter load: the program's guest address is not given");
        return true;
    // encoding_table.inc has only an opcode row for each of these, so the decoder stops them
    // before an emitter: no field of theirs has been checked.
    case 0x924:
        c.Refuse("OUT with an immediate stream, no verified form");
        return true;
    case 0x927:
        c.Refuse("ISBEWR, no verified form");
        return true;
    case 0x3ad:
        c.Refuse("LDTRAM, no verified form");
        return true;
    case 0x80d:
        c.Refuse("CSMTEST, no verified form");
        return true;
    default:
        return false;
    }
}

} // namespace Emit

std::string_view EmitExitEpilogue(IR::IREmitter& ir, const EmitSettings& settings) {
    // Only a fragment program hands registers to the fixed function when it ends.
    if (settings.stage != Stage::Fragment) {
        return {};
    }
    if (settings.env == nullptr) {
        return "fragment epilogue without the program header";
    }
    Emit::WriteFragmentOutputs(ir, settings.env->SPH());
    return {};
}

} // namespace Shader::Ampere
