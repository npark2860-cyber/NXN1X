// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// Texture sampling, fetches, gathers, gradients and queries: TEX, TLD, TLD4, TXD and TXQ. Where
// each field sits was read back from nvdisasm. An accepted form computes what lower_to_maxwell.h
// makes of it through the Maxwell translator (texture_fetch.cpp, texture_fetch_swizzled.cpp,
// texture_load.cpp, texture_load_swizzled.cpp, texture_gather.cpp, texture_gradient.cpp,
// texture_query.cpp), in the same IR: the image instruction and its TextureInstInfo, the
// coordinates as MakeSampleCoordinates and MakeCoords build them, and the handle texture_pass
// resolves (an immediate byte offset for a bound descriptor, which it reads from
// Environment::TextureBoundBuffer, a value for the others).
//
// The values an instruction reads (coordinates, layer, handle, level, offsets, depth reference)
// are one list. With .SCR (60) up to four of them are spread over Ra and Rb (1+1, 2+1, 2+2);
// without it the coordinates are in Ra and the rest from Rb, as operands.cpp counts them.
// Register limits the lowering has only because it keeps R246 and up for its own use, or because
// a Maxwell form needs aligned pairs, are not refused: such operands mark the instruction
// unconfirmed. So do the TLD forms the lowering refuses whose values the operand table, nvdisasm
// and corpus programs agree on.

#include <algorithm>
#include <array>
#include <bit>
#include <optional>

#include <boost/container/static_vector.hpp>

#include "shader_recompiler/frontend/ampere/emit_impl.h"
#include "shader_recompiler/frontend/ir/modifiers.h"

namespace Shader::Ampere {
namespace Emit {
namespace {

// Dimensions (61-63) as nvdisasm names them.
constexpr u32 DIMENSION_1D = 0;
constexpr u32 DIMENSION_2D = 1;
constexpr u32 DIMENSION_3D = 2;
constexpr u32 DIMENSION_CUBE = 3;
constexpr u32 DIMENSION_ARRAY_1D = 4;
constexpr u32 DIMENSION_ARRAY_2D = 5;
constexpr u32 DIMENSION_ARRAY_CUBE = 7;

/// The coordinate values of each dimension, the layer included (operands.cpp, lower_to_maxwell.h
/// general_tex); 6 is not a dimension.
constexpr std::array<u32, 8> COORDINATE_COUNT{1, 2, 3, 3, 2, 3, 0, 4};

// Level modes (87-89) of TEX and TLD as nvdisasm names them. 4 and up add .LC or are invalid.
constexpr u32 LOD_DEFAULT = 0;
constexpr u32 LOD_ZERO = 1;
constexpr u32 LOD_BIAS = 2;
constexpr u32 LOD_LEVEL = 3;

/// TLD4's offset mode (76-77) of one packed offset (.AOFFI); 2 is per-tap offsets (.PTP).
constexpr u32 GATHER_OFFSET_AOFFI = 1;

/// The eviction priority (84-86) of an access without a cache hint.
constexpr u32 EVICT_NORMAL = 1;

/// The native descriptor index (40-53) holds 14 bits; Maxwell's bound offset, which the existing
/// path copies it into, holds 13.
constexpr u32 MAXWELL_BOUND_INDEX_MAX = 0x1fff;

/// .SCR spreads at most this many values over Ra and Rb (operands.cpp).
constexpr u32 MAX_PACKED_VALUES = 4;

/// The lowering keeps R246 and up for its own registers and refuses operands from R245 (TXQ,
/// TLD4) or R246 up.
constexpr u32 FIRST_LOWERING_SCRATCH = 245;

/// The bank the lowering samples with Maxwell's TEXS (lower_to_maxwell.h, case 0xb60).
constexpr u32 TEXS_BANK = 2;

/// Where an instruction finds its descriptor.
enum class HandleKind {
    Bound,    // c[bank 54-58][index 40-53]
    Uniform,  // URn at 40-45, bit 91 set
    Register, // one of the values, after the coordinates
};

/// How the lowering packs F16 results: Maxwell's TEXS and TLDS pack them themselves; the other
/// forms convert each channel with F2F.F16 and merge the halves with ISCADD.
enum class HalfPacking {
    Swizzled,
    Converted,
};

using Channels = boost::container::static_vector<IR::F32, 4>;

TextureType TypeOf(u32 dimension) {
    switch (dimension) {
    case DIMENSION_1D:
        return TextureType::Color1D;
    case DIMENSION_2D:
        return TextureType::Color2D;
    case DIMENSION_3D:
        return TextureType::Color3D;
    case DIMENSION_CUBE:
        return TextureType::ColorCube;
    case DIMENSION_ARRAY_1D:
        return TextureType::ColorArray1D;
    case DIMENSION_ARRAY_2D:
        return TextureType::ColorArray2D;
    default:
        return TextureType::ColorArrayCube;
    }
}

u32 ChannelCount(const Context& c) {
    return static_cast<u32>(std::popcount(c.Bits(72, 4)));
}

void MarkScratch(Context& c, u32 base, u32 count) {
    if (base != RZ && count != 0 && base + count > FIRST_LOWERING_SCRATCH) {
        c.MarkUnconfirmed("texture operands in R245 and up, which the existing path keeps");
    }
}

/// Where Maxwell's TLDS, TXD or TXQ needs a register pair aligned, the lowering refuses an odd
/// one; nvdisasm shows no such limit for the native form.
void MarkOdd(Context& c, u32 reg, bool is_pair) {
    if (is_pair && reg != RZ && reg % 2 != 0) {
        c.MarkUnconfirmed("texture register pair at an odd register, which the existing path "
                          "refuses");
    }
}

/// The lowering copies channels 2 and 3 after channels 0 and 1 and refuses destinations that
/// overlap where it checks them (TXD with a uniform handle, TLD4 ARRAY_2D).
void MarkOverlap(Context& c) {
    const u32 destination{c.Bits(16, 8)};
    const u32 second{c.Bits(64, 8)};
    const u32 count{ChannelCount(c)};
    if (destination == RZ || second == RZ || count <= 2) {
        return;
    }
    if (second < destination + 2 && destination < second + (count - 2)) {
        c.MarkUnconfirmed("texture destinations that overlap, which the existing path refuses");
    }
}

/// Where the values sit: the first `in_a` from Ra (24-31) up, the rest from Rb (32-39) up. A
/// block based at RZ reads zeros, and a run stops at RZ as operands.cpp counts it.
struct ValueLayout {
    u32 ra;
    u32 rb;
    u32 in_a;

    [[nodiscard]] u32 Register(u32 index) const {
        const u32 base{index < in_a ? ra : rb};
        const u32 offset{index < in_a ? index : index - in_a};
        if (base == RZ || base + offset >= RZ) {
            return RZ;
        }
        return base + offset;
    }
};

/// The layout of `count` values whose first `first_block` are the unpacked Ra block.
ValueLayout Layout(Context& c, u32 first_block, u32 count) {
    const u32 ra{c.Bits(24, 8)};
    const u32 rb{c.Bits(32, 8)};
    u32 in_a{first_block};
    if (c.Bit(60)) {
        if (count > MAX_PACKED_VALUES) {
            c.Refuse("more than four texture values spread over Ra and Rb");
        }
        in_a = std::min(count >= 3 ? 2U : 1U, count);
    }
    MarkScratch(c, ra, std::min(in_a, count));
    MarkScratch(c, rb, count > in_a ? count - in_a : 0U);
    return ValueLayout{ra, rb, in_a};
}

/// Fields every texture instruction shares: nothing in 92-104, which nvdisasm gives no meaning;
/// bit 91 only where a uniform register holds the handle; the handle's own fields.
void CheckHandle(Context& c, HandleKind kind) {
    c.RequireClear(92, 13, "bits 92-104 of a texture instruction");
    if (c.Bit(91) != (kind == HandleKind::Uniform)) {
        c.Refuse("texture instruction whose bit 91 disagrees with its opcode");
    }
    switch (kind) {
    case HandleKind::Bound:
        if (c.Bits(54, 5) >= HOST_BANK_COUNT) {
            c.Refuse("bound texture descriptor in a bank the host does not bind");
        }
        if (c.Bits(40, 14) > MAXWELL_BOUND_INDEX_MAX) {
            c.Refuse("bound texture descriptor index past Maxwell's 13 bits");
        }
        return;
    case HandleKind::Uniform:
        c.RequireClear(46, 13, "bits 46-58 of a texture instruction with a uniform handle");
        if (c.Bits(40, 6) == URZ) {
            c.Refuse("texture handle in URZ");
        }
        return;
    case HandleKind::Register:
        c.RequireClear(40, 19, "bits 40-58 of a texture instruction with a register handle");
        return;
    }
}

/// Fields of the sampling forms (TEX, TLD, TLD4, TXD): no sparse predicate result (81-83), no
/// eviction hint (84-86).
void CheckSampleFields(Context& c) {
    if (c.Bits(81, 3) != PT) {
        c.Refuse("texture instruction with a sparse residency predicate");
    }
    if (c.Bits(84, 3) != EVICT_NORMAL) {
        c.Refuse("texture instruction with an eviction priority hint");
    }
    if (c.Bits(72, 4) == 0) {
        c.Refuse("texture instruction without channels");
    }
}

/// The second destination (64-71) takes channels 2 and 3; operands.cpp gives an instruction with
/// Rd = RZ no results at all, so such a second destination has no described meaning.
void CheckDestinations(Context& c) {
    if (c.Bits(16, 8) == RZ && c.Bits(64, 8) != RZ) {
        c.Refuse("texture results at the second destination with Rd = RZ");
    }
    MarkScratch(c, c.Bits(16, 8), std::min(ChannelCount(c), 2U));
    MarkScratch(c, c.Bits(64, 8), ChannelCount(c) > 2 ? ChannelCount(c) - 2 : 0U);
}

/// The descriptor: the bound offset in bytes as an immediate, or the handle's value.
IR::Value Handle(Context& c, HandleKind kind, u32 handle_register) {
    switch (kind) {
    case HandleKind::Bound:
        return c.Imm(c.Bits(40, 14) * 4);
    case HandleKind::Uniform:
        return c.UR(c.Bits(40, 6));
    case HandleKind::Register:
        break;
    }
    return c.R(handle_register);
}

/// The array layer, its low 16 bits as a float: MakeSampleCoordinates converts the register,
/// TEXS's ReadArray extracts the bits first.
IR::F32 SampleLayer(Context& c, u32 reg, bool is_extracted) {
    const IR::U32 value{c.R(reg)};
    if (!is_extracted) {
        return IR::F32{c.ir.ConvertUToF(32, 16, value)};
    }
    return IR::F32{c.ir.ConvertUToF(32, 16, c.ir.BitFieldExtract(value, c.Imm(0), c.Imm(16)))};
}

/// The coordinates of a sample or a gather as MakeSampleCoordinates (or TEXS) builds them; an
/// array's layer is its first value.
IR::Value SampleCoordinates(Context& c, u32 dimension, const ValueLayout& layout,
                            bool is_texs) {
    IR::IREmitter& ir{c.ir};
    const auto value{[&](u32 index) { return c.F(layout.Register(index)); }};
    const auto layer{[&] { return SampleLayer(c, layout.Register(0), is_texs); }};
    switch (dimension) {
    case DIMENSION_1D:
        return value(0);
    case DIMENSION_ARRAY_1D:
        return ir.CompositeConstruct(value(1), layer());
    case DIMENSION_2D:
        return ir.CompositeConstruct(value(0), value(1));
    case DIMENSION_ARRAY_2D:
        return ir.CompositeConstruct(value(1), value(2), layer());
    case DIMENSION_ARRAY_CUBE:
        return ir.CompositeConstruct(value(1), value(2), value(3), layer());
    default:
        return ir.CompositeConstruct(value(0), value(1), value(2));
    }
}

/// TEX's and TLD's offset register: signed four-bit offsets a coordinate
/// (ReadPackedTextureOffset).
IR::Value PackedOffset4(Context& c, u32 dimension, u32 reg) {
    IR::IREmitter& ir{c.ir};
    const IR::U32 offsets{c.R(reg)};
    const auto field{[&](u32 offset) {
        return ir.BitFieldExtract(offsets, c.Imm(offset), c.Imm(4), true);
    }};
    switch (dimension) {
    case DIMENSION_1D:
    case DIMENSION_ARRAY_1D:
        return field(0);
    case DIMENSION_2D:
    case DIMENSION_ARRAY_2D:
        return ir.CompositeConstruct(field(0), field(4));
    default:
        return ir.CompositeConstruct(field(0), field(4), field(8));
    }
}

/// F2F.F16.F32 with its default round to nearest (floating_point_conversion_floating_point.cpp).
IR::F16 ToHalf(Context& c, const IR::F32& value) {
    const IR::FpControl control{
        .no_contraction = false,
        .rounding = IR::FpRounding::RN,
        .fmz_mode = IR::FmzMode::None,
    };
    return IR::F16{c.ir.FPConvert(16, value, control)};
}

/// Two channels in one register, the first in the low half; a missing second is zero.
IR::U32 PackHalves(Context& c, HalfPacking packing, const IR::F32& low,
                   const std::optional<IR::F32>& high) {
    const IR::F32 second{high ? *high : c.ir.Imm32(0.0f)};
    if (packing == HalfPacking::Swizzled) {
        return c.ir.PackHalf2x16(c.ir.CompositeConstruct(low, second));
    }
    return c.ir.PackFloat2x16(c.ir.CompositeConstruct(ToHalf(c, low), ToHalf(c, second)));
}

/// The register a result goes to: the first two at Rd, Rd + 1, the others at the second
/// destination when there is one, else on from Rd. A write at or past RZ is dropped.
u32 ResultRegister(const Context& c, u32 index) {
    const u32 destination{c.Bits(16, 8)};
    const u32 second{c.Bits(64, 8)};
    if (index >= 2 && second != RZ) {
        return second + (index - 2);
    }
    return destination == RZ ? RZ : destination + index;
}

/// Writes the channels as F32 words or, with .F16 (79), two to a register.
void SetChannels(Context& c, const Channels& channels, bool is_half, HalfPacking packing) {
    if (!is_half) {
        for (u32 index = 0; index < channels.size(); ++index) {
            c.SetF(ResultRegister(c, index), channels[index]);
        }
        return;
    }
    // Channels 0 and 1 go to Rd; 2 and 3 to the second destination, else to Rd + 1.
    for (u32 pair = 0; pair * 2 < channels.size(); ++pair) {
        const u32 low{pair * 2};
        const std::optional<IR::F32> high{low + 1 < channels.size()
                                              ? std::optional<IR::F32>{channels[low + 1]}
                                              : std::nullopt};
        const u32 second{c.Bits(64, 8)};
        const u32 target{pair == 0 ? ResultRegister(c, 0)
                                   : (second != RZ ? second : ResultRegister(c, 1))};
        c.SetR(target, PackHalves(c, packing, channels[low], high));
    }
}

/// The channels of a four-component result selected by the mask (72-75).
Channels SelectChannels(Context& c, const IR::Value& result) {
    Channels channels;
    const u32 mask{c.Bits(72, 4)};
    for (u32 element = 0; element < 4; ++element) {
        if (((mask >> element) & 1) != 0) {
            channels.push_back(IR::F32{c.ir.CompositeExtract(result, element)});
        }
    }
    return channels;
}

/// Whether the lowering samples this bound TEX with Maxwell's TEXS, which packs F16 results
/// itself (lower_to_maxwell.h, case 0xb60, the condition before general_tex).
bool IsLoweredAsTexs(const Context& c) {
    const u32 dimension{c.Bits(61, 3)};
    const u32 lod{c.Bits(87, 3)};
    const u32 mask{c.Bits(72, 4)};
    const u32 destination{c.Bits(16, 8)};
    const u32 second{c.Bits(64, 8)};
    const u32 ra{c.Bits(24, 8)};
    const bool is_depth{c.Bit(78)};
    const bool is_split{second != RZ};
    const bool is_ra_pair{ra % 2 == 0 && ra < 249};
    const u32 count{ChannelCount(c)};
    if (!c.Bit(60) || (dimension != DIMENSION_2D && dimension != DIMENSION_ARRAY_2D) ||
        c.Bits(54, 5) != TEXS_BANK || c.Bits(76, 2) != 0 || destination == RZ) {
        return false;
    }
    if (is_split ? count < 3 : (count > 2 || mask == 5 || mask == 6)) {
        return false;
    }
    if (lod > LOD_ZERO && (lod != LOD_LEVEL || dimension != DIMENSION_2D || is_depth)) {
        return false;
    }
    if ((lod == LOD_LEVEL || dimension == DIMENSION_ARRAY_2D) && !is_ra_pair) {
        return false;
    }
    if (count > 1 && (destination % 2 != 0 || destination >= 254)) {
        return false;
    }
    if (is_split && mask == 15 && (second % 2 != 0 || second >= 254)) {
        return false;
    }
    return !is_depth || (dimension == DIMENSION_2D && !is_split && mask == 1 && is_ra_pair);
}

/// The lowering takes a bound ARRAY_2D depth comparison with one channel at level zero apart
/// from general_tex, as a TEX whose results are F32 whatever .F16 says.
bool IsLoweredAsArrayDepthTex(const Context& c, HandleKind kind) {
    return kind == HandleKind::Bound && c.Bits(61, 3) == DIMENSION_ARRAY_2D && c.Bit(78) &&
           c.Bits(87, 3) == LOD_DEFAULT && c.Bits(64, 8) == RZ && c.Bits(72, 4) == 1;
}

/// The lowering's array depth comparison takes .SCR without offsets, its values in aligned pairs,
/// and refuses the rest rather than sampling them as general_tex does.
void MarkArrayDepthTex(Context& c) {
    if (!c.Bit(60) || c.Bit(76)) {
        c.MarkUnconfirmed("TEX ARRAY_2D depth comparison without .SCR or with offsets, which the "
                          "existing path refuses");
    }
    MarkOdd(c, c.Bits(24, 8), true);
    MarkOdd(c, c.Bits(32, 8), true);
}

/// TEX's fields as general_tex takes them, refused by name otherwise.
void CheckTex(Context& c, HandleKind kind) {
    const u32 dimension{c.Bits(61, 3)};
    const u32 lod{c.Bits(87, 3)};
    CheckHandle(c, kind);
    CheckSampleFields(c);
    CheckDestinations(c);
    if (c.Bit(59) != (kind == HandleKind::Register)) {
        c.Refuse("TEX whose .B (59) disagrees with its opcode");
    }
    if (COORDINATE_COUNT[dimension] == 0) {
        c.Refuse("TEX dimension nvdisasm calls invalid");
    }
    if (c.Bit(77)) {
        c.Refuse("TEX.NDV");
    }
    // 4-6 add .LC (and .FDV); the lowering's reading of 6 and 7 as Maxwell's LBA and LLA does not
    // match what nvdisasm shows.
    if (lod > LOD_LEVEL) {
        c.Refuse("TEX with a level clamp or a level mode nvdisasm calls invalid");
    }
    if (c.Bit(80)) {
        c.Refuse("TEX.F16.RZ");
    }
    if (c.Bit(78) && c.Bits(72, 4) != 1) {
        c.Refuse("TEX depth comparison with channels other than R");
    }
    if (c.Bit(76) && (dimension == DIMENSION_CUBE || dimension == DIMENSION_ARRAY_CUBE)) {
        c.Refuse("TEX offsets on a cube");
    }
    if (!IsLoweredAsArrayDepthTex(c, kind)) {
        return;
    }
    if (c.Bit(79)) {
        c.Refuse("TEX.F16 ARRAY_2D depth comparison, which the existing path writes as F32");
    }
    MarkArrayDepthTex(c);
}

/// The sample of TEX's Impl in texture_fetch.cpp; TEXS (texture_fetch_swizzled.cpp) passes no
/// bias where TEX passes zero.
IR::Value SampleTex(Context& c, const IR::Value& handle, const IR::Value& coords,
                    const ValueLayout& layout, u32 next, IR::TextureInstInfo info, bool is_texs) {
    IR::IREmitter& ir{c.ir};
    const u32 lod{c.Bits(87, 3)};
    const bool has_lod_value{lod == LOD_BIAS || lod == LOD_LEVEL};
    const bool is_explicit{lod == LOD_ZERO || lod == LOD_LEVEL};
    const IR::F32 level{has_lod_value ? c.F(layout.Register(next++)) : ir.Imm32(0.0f)};
    const IR::F32 bias{is_texs ? IR::F32{} : level};
    IR::Value offset;
    if (c.Bit(76)) {
        offset = PackedOffset4(c, c.Bits(61, 3), layout.Register(next++));
    }
    if (!c.Bit(78)) {
        if (is_explicit) {
            return ir.ImageSampleExplicitLod(handle, coords, level, offset, info);
        }
        return ir.ImageSampleImplicitLod(handle, coords, bias, offset, {}, info);
    }
    const IR::F32 reference{c.F(layout.Register(next))};
    if (is_explicit) {
        return ir.ImageSampleDrefExplicitLod(handle, coords, reference, level, offset, info);
    }
    return ir.ImageSampleDrefImplicitLod(handle, coords, reference, bias, offset, {}, info);
}

/// TEX: 0xb60 bound, 0xf60 with the handle in a uniform register, 0x361 (TEX.B) with the handle
/// the value after the coordinates. The values: coordinates (an array's layer first), the
/// handle, the level or bias (.LL, .LB), the offsets (.AOFFI, 76), the depth reference (.DC, 78).
void Tex(Context& c, HandleKind kind) {
    CheckTex(c, kind);
    if (c.IsRefused()) {
        return;
    }
    const u32 dimension{c.Bits(61, 3)};
    const u32 lod{c.Bits(87, 3)};
    const u32 coordinates{COORDINATE_COUNT[dimension]};
    const u32 handle_values{kind == HandleKind::Register ? 1U : 0U};
    const u32 count{coordinates + handle_values + (lod == LOD_BIAS || lod == LOD_LEVEL ? 1U : 0U) +
                    c.Bits(76, 1) + c.Bits(78, 1)};
    const ValueLayout layout{Layout(c, coordinates, count)};
    const u32 handle_register{layout.Register(coordinates)};
    if (kind == HandleKind::Register && handle_register == RZ) {
        c.Refuse("TEX.B handle in RZ");
    }
    if (c.IsRefused()) {
        return;
    }
    const bool is_texs{kind == HandleKind::Bound && IsLoweredAsTexs(c)};
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(dimension));
    info.is_depth.Assign(c.Bit(78) ? 1 : 0);
    info.has_bias.Assign(lod == LOD_BIAS ? 1 : 0);
    info.relaxed_precision.Assign(is_texs && c.Bit(79) ? 1 : 0);
    const IR::Value handle{Handle(c, kind, handle_register)};
    const IR::Value coords{SampleCoordinates(c, dimension, layout, is_texs)};
    const IR::Value sample{
        SampleTex(c, handle, coords, layout, coordinates + handle_values, info, is_texs)};
    Channels channels;
    if (c.Bit(78)) {
        // One channel (CheckTex): the comparison result.
        channels.push_back(IR::F32{sample});
    } else {
        channels = SelectChannels(c, sample);
    }
    SetChannels(c, channels, c.Bit(79),
                is_texs ? HalfPacking::Swizzled : HalfPacking::Converted);
}

/// The integer coordinates of a fetch as TLD's MakeCoords and TLDS build them; an ARRAY_2D's layer
/// is its first value, its low 16 bits.
IR::Value FetchCoordinates(Context& c, u32 dimension, const ValueLayout& layout) {
    IR::IREmitter& ir{c.ir};
    const auto value{[&](u32 index) { return c.R(layout.Register(index)); }};
    switch (dimension) {
    case DIMENSION_1D:
        return value(0);
    case DIMENSION_2D:
        return ir.CompositeConstruct(value(0), value(1));
    case DIMENSION_3D:
        return ir.CompositeConstruct(value(0), value(1), value(2));
    default: {
        const IR::U32 layer{ir.BitFieldExtract(value(0), c.Imm(0), c.Imm(16))};
        return ir.CompositeConstruct(value(1), value(2), layer);
    }
    }
}

/// TLD's fields shared by its three opcodes: a dimension TLDS or TLD takes, .LZ or .LL, nothing
/// of .CL (77) or .F16.RZ (80).
void CheckTldCommon(Context& c, HandleKind kind) {
    const u32 dimension{c.Bits(61, 3)};
    const u32 lod{c.Bits(87, 3)};
    CheckHandle(c, kind);
    CheckSampleFields(c);
    CheckDestinations(c);
    if (c.Bit(59) != (kind == HandleKind::Register)) {
        c.Refuse("TLD whose .B (59) disagrees with its opcode");
    }
    if (dimension != DIMENSION_1D && dimension != DIMENSION_2D && dimension != DIMENSION_3D &&
        dimension != DIMENSION_ARRAY_2D) {
        c.Refuse("TLD dimension the existing path does not take");
    }
    if (lod != LOD_ZERO && lod != LOD_LEVEL) {
        c.Refuse("TLD level mode other than .LZ or .LL");
    }
    c.RequireClear(77, 1, "TLD.CL");
    c.RequireClear(80, 1, "TLD.F16.RZ");
}

/// The pairs TLDS and TLD read or write aligned (lower_to_maxwell.h, case 0xb66).
void MarkTldsPairs(Context& c) {
    const u32 dimension{c.Bits(61, 3)};
    const bool is_level{c.Bits(87, 3) == LOD_LEVEL};
    const bool has_offset{c.Bit(76)};
    const bool is_half{c.Bit(79)};
    const bool is_ra_pair{has_offset || dimension == DIMENSION_3D ||
                          dimension == DIMENSION_ARRAY_2D ||
                          (is_level && dimension == DIMENSION_2D)};
    const bool is_rb_pair{is_level && (has_offset || dimension == DIMENSION_ARRAY_2D)};
    MarkOdd(c, c.Bits(24, 8), is_ra_pair);
    MarkOdd(c, c.Bits(32, 8), is_rb_pair);
    MarkOdd(c, c.Bits(16, 8), !is_half && ChannelCount(c) > 1);
    MarkOdd(c, c.Bits(64, 8), !is_half && c.Bits(72, 4) == 15);
}

/// TLD forms the existing path does not take, whose values the operand table lays out and whose
/// order (handle, level, offsets, sample index) is Maxwell TLD's (texture_load.cpp), as corpus
/// programs set them up: without .SCR, .MS, 3D.LL bound, TLD.B.LL, offsets other than bound 2D.
void MarkNewTldForms(Context& c, HandleKind kind) {
    const u32 dimension{c.Bits(61, 3)};
    const bool is_level{c.Bits(87, 3) == LOD_LEVEL};
    const bool has_offset{c.Bit(76)};
    if (!c.Bit(60)) {
        c.MarkUnconfirmed("TLD without .SCR, which the existing path does not take");
    }
    if (c.Bit(78)) {
        c.MarkUnconfirmed("TLD.MS, which the existing path does not take");
    }
    if (is_level && (kind == HandleKind::Register ||
                     (kind == HandleKind::Bound && dimension == DIMENSION_3D))) {
        c.MarkUnconfirmed("TLD.LL form the existing path does not take");
    }
    if (has_offset && (kind != HandleKind::Bound || dimension != DIMENSION_2D)) {
        c.MarkUnconfirmed("TLD offsets other than bound 2D, which the existing path does not take");
    }
}

/// The fetch's own fields where the lowering narrows them for an opcode.
void CheckTldForm(Context& c, HandleKind kind) {
    const u32 dimension{c.Bits(61, 3)};
    const bool is_level{c.Bits(87, 3) == LOD_LEVEL};
    const bool has_offset{c.Bit(76)};
    const bool is_half{c.Bit(79)};
    // .MS only as corpus programs use it: 2D at level zero, the sample index after x and y.
    if (c.Bit(78) && (dimension != DIMENSION_2D || is_level || has_offset || is_half ||
                      kind == HandleKind::Register)) {
        c.Refuse("TLD.MS other than 2D.LZ without offsets or F16 results");
    }
    // The offsets follow the coordinates, so they are in Rb whatever the packing.
    if (has_offset && c.Bits(32, 8) == RZ) {
        c.Refuse("TLD offsets in RZ");
    }
    if (kind != HandleKind::Bound) {
        if (is_half) {
            c.Refuse("TLD.F16 with a uniform or register handle");
        }
        return;
    }
    if (c.Bits(16, 8) == RZ) {
        c.Refuse("bound TLD into RZ");
    }
    // TLDS writes two channels at Rd and the others at the second destination only.
    if ((c.Bits(64, 8) != RZ) != (ChannelCount(c) > 2)) {
        c.Refuse("bound TLD whose second destination does not match its channels");
    }
    if (is_half && (!c.Bit(60) || (has_offset && dimension != DIMENSION_2D) ||
                    (is_level && dimension != DIMENSION_1D && dimension != DIMENSION_2D))) {
        c.Refuse("bound TLD.F16 other than as Maxwell TLDS packs it");
    }
    MarkTldsPairs(c);
}

/// TLD: 0xb66 bound (Maxwell TLDS, or TLD for ARRAY_2D.LL), 0xf66 with the handle in a uniform
/// register and 0x367 (TLD.B) with the handle the value after the coordinates (Maxwell TLD.B). The
/// values: coordinates (an array's layer first), the handle, the level (.LL), the offsets
/// (.AOFFI, 76), the sample index (.MS, 78).
void Tld(Context& c, HandleKind kind) {
    CheckTldCommon(c, kind);
    CheckTldForm(c, kind);
    if (c.IsRefused()) {
        return;
    }
    MarkNewTldForms(c, kind);
    const u32 dimension{c.Bits(61, 3)};
    const bool is_level{c.Bits(87, 3) == LOD_LEVEL};
    const u32 coordinates{COORDINATE_COUNT[dimension]};
    const u32 handle_values{kind == HandleKind::Register ? 1U : 0U};
    const u32 count{coordinates + handle_values + (is_level ? 1U : 0U) + c.Bits(76, 1) +
                    c.Bits(78, 1)};
    const ValueLayout layout{Layout(c, coordinates, count)};
    const u32 handle_register{layout.Register(coordinates)};
    if (kind == HandleKind::Register &&
        (handle_register == RZ || c.Bits(24, 8) == RZ || c.Bits(32, 8) == RZ)) {
        c.Refuse("TLD.B with RZ among its values");
    }
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    u32 next{coordinates + handle_values};
    const IR::Value handle{Handle(c, kind, handle_register)};
    const IR::Value coords{FetchCoordinates(c, dimension, layout)};
    const IR::U32 level{is_level ? c.R(layout.Register(next++)) : c.Imm(0)};
    IR::Value offset;
    if (c.Bit(76)) {
        offset = PackedOffset4(c, dimension, layout.Register(next++));
    }
    IR::U32 sample_index;
    if (c.Bit(78)) {
        sample_index = c.R(layout.Register(next));
    }
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(dimension));
    info.relaxed_precision.Assign(c.Bit(79) ? 1 : 0);
    const IR::Value texel{ir.ImageFetch(handle, coords, offset, level, sample_index, info)};
    SetChannels(c, SelectChannels(c, texel), c.Bit(79), HalfPacking::Swizzled);
}

/// TLD4's fields where the lowering narrows them (lower_to_maxwell.h, cases 0xb63 and 0x364).
void CheckGatherForm(Context& c, HandleKind kind) {
    const bool is_array{c.Bits(61, 3) == DIMENSION_ARRAY_2D};
    const bool has_offset{c.Bits(76, 2) == GATHER_OFFSET_AOFFI};
    const bool is_depth{c.Bit(78)};
    const bool is_half{c.Bit(79)};
    if (kind == HandleKind::Register &&
        (is_array || has_offset || is_depth || is_half || c.Bits(24, 8) == RZ)) {
        c.Refuse("TLD4.B other than 2D without offsets, comparison or F16");
    }
    if (is_depth && (kind != HandleKind::Bound || is_array || has_offset || is_half)) {
        c.Refuse("TLD4.DC other than bound 2D without offsets or F16");
    }
    if (is_half && (kind != HandleKind::Bound || has_offset)) {
        c.Refuse("TLD4.F16 other than bound without offsets");
    }
    if (is_half && (c.Bits(16, 8) == RZ || (ChannelCount(c) > 2 && c.Bits(64, 8) == RZ))) {
        c.Refuse("TLD4.F16 without the registers of its packed taps");
    }
    if (is_array && kind == HandleKind::Bound &&
        (c.Bits(72, 4) != 15 || has_offset || is_half)) {
        c.Refuse("bound TLD4 ARRAY_2D other than four taps without offsets");
    }
    if (is_array && kind == HandleKind::Bound && c.Bits(64, 8) == RZ) {
        c.Refuse("bound TLD4 ARRAY_2D without a second destination");
    }
    if (is_array && kind == HandleKind::Uniform && has_offset && c.Bits(32, 8) >= RZ - 1) {
        c.Refuse("TLD4 array offset outside the register file");
    }
    if (is_array) {
        MarkOverlap(c);
    }
    if (has_offset && c.Bits(32, 8) == RZ) {
        c.Refuse("TLD4 offsets in RZ");
    }
    if (kind == HandleKind::Register && c.Bits(64, 8) != RZ && ChannelCount(c) <= 2) {
        c.Refuse("TLD4.B with a second destination and two taps or fewer");
    }
}

void CheckGather(Context& c, HandleKind kind) {
    const u32 dimension{c.Bits(61, 3)};
    CheckHandle(c, kind);
    CheckSampleFields(c);
    CheckDestinations(c);
    if (c.Bit(59) != (kind == HandleKind::Register)) {
        c.Refuse("TLD4 whose .B (59) disagrees with its opcode");
    }
    if (!c.Bit(60)) {
        c.Refuse("TLD4 without .SCR");
    }
    if (dimension != DIMENSION_2D && dimension != DIMENSION_ARRAY_2D) {
        c.Refuse("TLD4 dimension other than 2D or ARRAY_2D");
    }
    // .PTP needs its offsets as constants the IR cannot prove from here.
    if (c.Bit(77)) {
        c.Refuse("TLD4.PTP or an offset mode nvdisasm calls invalid");
    }
    c.RequireClear(80, 1, "TLD4.F16.RZ");
    c.RequireClear(89, 1, "bit 89 of TLD4");
    CheckGatherForm(c, kind);
}

/// TLD4's offset register: signed six-bit offsets in bytes 0 and 1 (texture_gather.cpp MakeOffset).
IR::Value GatherOffset(Context& c, u32 reg) {
    IR::IREmitter& ir{c.ir};
    const IR::U32 offsets{c.R(reg)};
    return ir.CompositeConstruct(ir.BitFieldExtract(offsets, c.Imm(0), c.Imm(6), true),
                                 ir.BitFieldExtract(offsets, c.Imm(8), c.Imm(6), true));
}

/// TLD4: 0xb63 bound, 0xf63 with the handle in a uniform register, 0x364 (TLD4.B) with the
/// handle the value after the coordinates. The component (87-88) is the channel gathered. The
/// values: coordinates (an array's layer first), the handle, the offsets (.AOFFI), the depth
/// reference (.DC).
void Tld4(Context& c, HandleKind kind) {
    CheckGather(c, kind);
    if (c.IsRefused()) {
        return;
    }
    const u32 dimension{c.Bits(61, 3)};
    const u32 coordinates{COORDINATE_COUNT[dimension]};
    const u32 handle_values{kind == HandleKind::Register ? 1U : 0U};
    const bool has_offset{c.Bits(76, 2) == GATHER_OFFSET_AOFFI};
    const u32 count{coordinates + handle_values + (has_offset ? 1U : 0U) + c.Bits(78, 1)};
    const ValueLayout layout{Layout(c, coordinates, count)};
    const u32 handle_register{layout.Register(coordinates)};
    if (kind == HandleKind::Register && handle_register == RZ) {
        c.Refuse("TLD4.B handle in RZ");
    }
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    u32 next{coordinates + handle_values};
    const IR::Value handle{Handle(c, kind, handle_register)};
    const IR::Value coords{SampleCoordinates(c, dimension, layout, false)};
    IR::Value offset;
    if (has_offset) {
        offset = GatherOffset(c, layout.Register(next++));
    }
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(dimension));
    info.is_depth.Assign(c.Bit(78) ? 1 : 0);
    info.gather_component.Assign(c.Bits(87, 2));
    const IR::Value taps{c.Bit(78) ? ir.ImageGatherDref(handle, coords, offset, {},
                                                        c.F(layout.Register(next)), info)
                                   : ir.ImageGather(handle, coords, offset, {}, info)};
    SetChannels(c, SelectChannels(c, taps), c.Bit(79), HalfPacking::Converted);
}

/// TXD's fields as the lowering takes them (lower_to_maxwell.h, cases 0xb6c and 0xf6c).
void CheckGradient(Context& c, HandleKind kind) {
    const u32 dimension{c.Bits(61, 3)};
    CheckHandle(c, kind);
    CheckSampleFields(c);
    c.RequireClear(59, 2, "TXD.B or TXD.SCR");
    if (dimension != DIMENSION_2D && dimension != DIMENSION_ARRAY_2D) {
        c.Refuse("TXD dimension other than 2D or ARRAY_2D");
    }
    c.RequireClear(76, 5, "TXD offsets or F16 results");
    c.RequireClear(87, 3, "TXD.LC");
    if (c.Bits(16, 8) == RZ) {
        c.Refuse("TXD into RZ");
    }
    // The lowering drops channels 2 and 3 without a second destination, where operands.cpp has
    // them on from Rd; with two channels or fewer it refuses a second destination.
    if ((c.Bits(64, 8) != RZ) != (ChannelCount(c) > 2)) {
        c.Refuse("TXD whose second destination does not match its channels");
    }
    CheckDestinations(c);
    const u32 destination{c.Bits(16, 8)};
    const u32 second{c.Bits(64, 8)};
    const u32 count{ChannelCount(c)};
    MarkOdd(c, destination, count > 1);
    MarkOdd(c, second, count > 3);
    // The bound form moves each channel into place in order; the uniform form refuses overlaps.
    if (kind == HandleKind::Uniform) {
        MarkOverlap(c);
    }
}

/// TXD: 0xb6c bound, 0xf6c with the handle in a uniform register. The coordinates (x, y, and the
/// layer of ARRAY_2D) from Ra (24-31), the four derivatives from Rb (32-39), as Maxwell's TXD
/// reads its coordinate and derivative registers (texture_gradient.cpp).
void Txd(Context& c, HandleKind kind) {
    CheckGradient(c, kind);
    if (c.IsRefused()) {
        return;
    }
    const u32 dimension{c.Bits(61, 3)};
    const u32 coordinates{COORDINATE_COUNT[dimension]};
    const ValueLayout values{c.Bits(24, 8), RZ, coordinates};
    const ValueLayout derivatives{c.Bits(32, 8), RZ, 4};
    MarkScratch(c, values.ra, coordinates);
    MarkScratch(c, derivatives.ra, 4);
    IR::IREmitter& ir{c.ir};
    const IR::Value handle{Handle(c, kind, RZ)};
    const IR::F32 x{c.F(values.Register(0))};
    const IR::F32 y{c.F(values.Register(1))};
    IR::Value coords;
    if (dimension == DIMENSION_ARRAY_2D) {
        const IR::U32 layer{ir.BitFieldExtract(c.R(values.Register(2)), c.Imm(0), c.Imm(16))};
        coords = ir.CompositeConstruct(x, y, ir.ConvertUToF(32, 16, layer));
    } else {
        coords = ir.CompositeConstruct(x, y);
    }
    const IR::Value gradients{ir.CompositeConstruct(
        c.F(derivatives.Register(0)), c.F(derivatives.Register(1)), c.F(derivatives.Register(2)),
        c.F(derivatives.Register(3)))};
    IR::TextureInstInfo info{};
    info.type.Assign(TypeOf(dimension));
    info.num_derivatives.Assign(2);
    const IR::Value sample{ir.ImageGradient(handle, coords, gradients, {}, {}, info)};
    SetChannels(c, SelectChannels(c, sample), false, HalfPacking::Converted);
}

/// TXQ's fields as the lowering takes them (lower_to_maxwell.h, cases 0xb6f, 0x370, 0xf6f): the
/// dimension query (62-63 = 0), nothing in 76-89, where nvdisasm shows no field, a destination.
void CheckQuery(Context& c, HandleKind kind) {
    const u32 destination{c.Bits(16, 8)};
    const bool is_split{c.Bits(64, 8) != RZ};
    CheckHandle(c, kind);
    c.RequireClear(32, 8, "bits 32-39 of TXQ");
    c.RequireClear(60, 4, "TXQ query other than TEX_HEADER_DIMENSION");
    if (c.Bit(59) != (kind == HandleKind::Register)) {
        c.Refuse("TXQ whose .B (59) disagrees with its opcode");
    }
    c.RequireClear(76, 14, "bits 76-89 of TXQ");
    if (c.Bits(72, 4) == 0) {
        c.Refuse("TXQ without channels");
    }
    if (destination == RZ) {
        c.Refuse("TXQ into RZ");
    }
    if (!is_split && ChannelCount(c) > 2) {
        c.Refuse("TXQ with more than two channels and no second destination");
    }
    if (kind == HandleKind::Register && c.Bits(24, 8) == RZ) {
        c.Refuse("TXQ.B handle in RZ");
    }
    MarkOdd(c, destination, !is_split && ChannelCount(c) == 2);
    MarkScratch(c, c.Bits(24, 8), kind == HandleKind::Register ? 2U : 1U);
    MarkScratch(c, destination, std::min(ChannelCount(c), 2U));
    MarkScratch(c, c.Bits(64, 8), ChannelCount(c) > 2 ? ChannelCount(c) - 2 : 0U);
}

/// TXQ.TEX_HEADER_DIMENSION: 0xb6f bound, 0xf6f with the handle in a uniform register, both with
/// the level in Ra; 0x370 (TXQ.B) with the handle in Ra and the level in Ra + 1. The mip count
/// (channel 3) is asked for only when the mask takes it (texture_query.cpp).
void Txq(Context& c, HandleKind kind) {
    CheckQuery(c, kind);
    if (c.IsRefused()) {
        return;
    }
    IR::IREmitter& ir{c.ir};
    const u32 ra{c.Bits(24, 8)};
    const bool is_register{kind == HandleKind::Register};
    const IR::Value handle{Handle(c, kind, ra)};
    const u32 level_register{is_register ? (ra + 1 >= RZ ? RZ : ra + 1) : ra};
    const IR::U32 level{c.R(level_register)};
    const bool needs_mips{((c.Bits(72, 4) >> 3) & 1) != 0};
    const IR::Value query{ir.ImageQueryDimension(handle, level, ir.Imm1(!needs_mips))};
    const u32 mask{c.Bits(72, 4)};
    u32 index{0};
    for (u32 element = 0; element < 4; ++element) {
        if (((mask >> element) & 1) == 0) {
            continue;
        }
        c.SetR(ResultRegister(c, index), IR::U32{ir.CompositeExtract(query, element)});
        ++index;
    }
}

} // Anonymous namespace

bool EmitTexture(Context& c) {
    switch (c.Opcode()) {
    case 0xb60:
        Tex(c, HandleKind::Bound);
        return true;
    case 0xf60:
        Tex(c, HandleKind::Uniform);
        return true;
    case 0x361:
        Tex(c, HandleKind::Register);
        return true;
    case 0xb66:
        Tld(c, HandleKind::Bound);
        return true;
    case 0xf66:
        Tld(c, HandleKind::Uniform);
        return true;
    case 0x367:
        Tld(c, HandleKind::Register);
        return true;
    case 0xb63:
        Tld4(c, HandleKind::Bound);
        return true;
    case 0xf63:
        Tld4(c, HandleKind::Uniform);
        return true;
    case 0x364:
        Tld4(c, HandleKind::Register);
        return true;
    case 0xb6c:
        Txd(c, HandleKind::Bound);
        return true;
    case 0xf6c:
        Txd(c, HandleKind::Uniform);
        return true;
    case 0xb6f:
        Txq(c, HandleKind::Bound);
        return true;
    case 0xf6f:
        Txq(c, HandleKind::Uniform);
        return true;
    case 0x370:
        Txq(c, HandleKind::Register);
        return true;
    case 0xb69:
    case 0xf69:
    case 0x36a:
        // nvdisasm shows TMML without a predicate result or .SCR, while operands.cpp gives it a
        // predicate result at 81 and .SCR packing: the emitted operands could not match it.
        c.Refuse("TMML (level of detail query)");
        return true;
    default:
        return false;
    }
}

} // namespace Emit

std::optional<u32> BoundTextureBank(const Instruction& instruction) {
    switch (instruction.Bits(0, 12)) {
    case 0xb60:
    case 0xb63:
    case 0xb66:
    case 0xb69:
    case 0xb6c:
    case 0xb6f:
        return instruction.Bits(54, 5);
    default:
        return std::nullopt;
    }
}

} // namespace Shader::Ampere
