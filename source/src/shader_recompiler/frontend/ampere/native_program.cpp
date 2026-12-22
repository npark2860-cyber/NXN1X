// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <algorithm>
#include <cstring>
#include <string>

#include <fmt/format.h>

#include "shader_recompiler/frontend/ampere/native_program.h"

namespace Shader::Ampere {
namespace {

// The words in front of the contents, in this order.
enum HeaderWord : size_t {
    WORD_STAGE,
    WORD_CONTROL_BYTES,
    WORD_HEADER_BYTES,
    WORD_BASE_ADDRESS,
    WORD_CODE_BEGIN,
    WORD_INSTRUCTIONS,
    WORD_CONSTANTS_BEGIN,
    WORD_CONSTANTS_BYTES,
    WORD_RULES_VERSION,
    WORD_DERIVED_WORDS,
    HEADER_WORDS,
};
// After the contents: the number of words in front, the version, the magic.
constexpr size_t TRAILER_WORDS{3};
constexpr size_t WORDS_PER_INSTRUCTION{sizeof(Instruction) / sizeof(u64)};
constexpr u64 NO_DERIVED_TARGETS{0};

[[nodiscard]] size_t WordsFor(size_t bytes) noexcept {
    return (bytes + sizeof(u64) - 1) / sizeof(u64);
}

void AppendBytes(std::vector<u64>& words, std::span<const u8> bytes) {
    const size_t begin{words.size()};
    words.resize(begin + WordsFor(bytes.size()), 0);
    if (!bytes.empty()) {
        std::memcpy(words.data() + begin, bytes.data(), bytes.size());
    }
}

[[nodiscard]] Error Refuse(Reason reason, std::string message) {
    return Error{ErrorKind::CorruptInput, reason, Error::NoIndex, {}, std::move(message)};
}

/// Reads the contents front to back and never past their end.
class Reader {
public:
    explicit Reader(std::span<const u64> words_) : words{words_} {}

    [[nodiscard]] u64 Word() noexcept {
        return words[position++];
    }
    /// False when the padding behind the bytes is not zero.
    [[nodiscard]] bool Bytes(std::vector<u8>& bytes, size_t count) {
        bytes.resize(count);
        const size_t padded{WordsFor(count) * sizeof(u64)};
        std::vector<u8> raw(padded);
        if (padded != 0) {
            std::memcpy(raw.data(), words.data() + position, padded);
            std::memcpy(bytes.data(), raw.data(), count);
        }
        position += WordsFor(count);
        return std::all_of(raw.begin() + static_cast<std::ptrdiff_t>(count), raw.end(),
                           [](u8 byte) { return byte == 0; });
    }

private:
    std::span<const u64> words;
    size_t position{};
};

[[nodiscard]] bool FitsU32(u64 value) noexcept {
    return value <= 0xffffffffULL;
}

[[nodiscard]] std::optional<DerivedTargets> ReadDerived(Reader& reader, u64 rules_version,
                                                        u64 derived_words, bool& is_malformed) {
    DerivedTargets derived;
    derived.rules_version = static_cast<u32>(rules_version);
    u64 left{derived_words};
    while (left != 0) {
        if (left < 3) {
            is_malformed = true;
            return std::nullopt;
        }
        DerivedTable table;
        const u64 branch{reader.Word()};
        const u64 table_offset{reader.Word()};
        const u64 targets{reader.Word()};
        left -= 3;
        if (!FitsU32(branch) || !FitsU32(table_offset) || targets > left) {
            is_malformed = true;
            return std::nullopt;
        }
        table.branch = static_cast<u32>(branch);
        table.table_offset = static_cast<u32>(table_offset);
        for (u64 index = 0; index < targets; ++index) {
            const u64 target{reader.Word()};
            if (!FitsU32(target)) {
                is_malformed = true;
                return std::nullopt;
            }
            table.targets.push_back(static_cast<u32>(target));
        }
        left -= targets;
        derived.tables.push_back(std::move(table));
    }
    if (rules_version != TARGET_RULES_VERSION) {
        // Made by other rules: not to be compared with.
        return std::nullopt;
    }
    return derived;
}

} // Anonymous namespace

bool NativeProgram::operator==(const NativeProgram& other) const noexcept {
    return stage == other.stage && control == other.control && header == other.header &&
           base_address == other.base_address && code_begin == other.code_begin &&
           constants_begin == other.constants_begin && constants == other.constants &&
           std::ranges::equal(code, other.code, [](const Instruction& left, const Instruction& right) {
               return left.words == right.words;
           });
}

DerivedTargets DeriveTargets(const Flow::CFG& cfg) {
    DerivedTargets derived;
    for (const Flow::JumpTable& table : cfg.JumpTables()) {
        DerivedTable& kept{derived.tables.emplace_back()};
        kept.branch = table.branch.value;
        kept.table_offset = table.table_offset;
        for (const InstIndex target : table.targets) {
            kept.targets.push_back(target.value);
        }
    }
    return derived;
}

bool HasDirectContainer(std::span<const u64> words) noexcept {
    return words.size() >= HEADER_WORDS + TRAILER_WORDS && words.back() == DIRECT_CONTAINER_MAGIC;
}

std::vector<u64> Serialize(const NativeProgram& program, const DerivedTargets* derived) {
    std::vector<u64> words(HEADER_WORDS, 0);
    words[WORD_STAGE] = static_cast<u64>(program.stage);
    words[WORD_CONTROL_BYTES] = program.control.size();
    words[WORD_HEADER_BYTES] = program.header.size();
    words[WORD_BASE_ADDRESS] = program.base_address;
    words[WORD_CODE_BEGIN] = program.code_begin;
    words[WORD_INSTRUCTIONS] = program.code.size();
    words[WORD_CONSTANTS_BEGIN] = program.constants_begin;
    words[WORD_CONSTANTS_BYTES] = program.constants.size();
    AppendBytes(words, program.control);
    AppendBytes(words, program.header);
    AppendBytes(words, std::span{reinterpret_cast<const u8*>(program.code.data()),
                                 program.code.size() * sizeof(Instruction)});
    AppendBytes(words, program.constants);
    const size_t derived_begin{words.size()};
    if (derived != nullptr) {
        words[WORD_RULES_VERSION] = derived->rules_version;
        for (const DerivedTable& table : derived->tables) {
            words.push_back(table.branch);
            words.push_back(table.table_offset);
            words.push_back(table.targets.size());
            words.insert(words.end(), table.targets.begin(), table.targets.end());
        }
    } else {
        words[WORD_RULES_VERSION] = NO_DERIVED_TARGETS;
    }
    words[WORD_DERIVED_WORDS] = words.size() - derived_begin;
    words.push_back(words.size());
    words.push_back(DIRECT_CONTAINER_VERSION);
    words.push_back(DIRECT_CONTAINER_MAGIC);
    return words;
}

Result<KeptProgram> Parse(std::span<const u64> words) {
    if (!HasDirectContainer(words)) {
        return Refuse(Reason::ContainerMalformed, "no direct container trailer");
    }
    const u64 version{words[words.size() - 2]};
    if (version != DIRECT_CONTAINER_VERSION) {
        return Refuse(Reason::ContainerVersion, fmt::format("format version {}", version));
    }
    const u64 payload_words{words[words.size() - 3]};
    if (payload_words != words.size() - TRAILER_WORDS) {
        return Refuse(Reason::ContainerMalformed, fmt::format("{} words named, {} kept", payload_words,
                                                              words.size() - TRAILER_WORDS));
    }
    const std::span<const u64> payload{words.first(static_cast<size_t>(payload_words))};
    const u64 stage{payload[WORD_STAGE]};
    const u64 control_bytes{payload[WORD_CONTROL_BYTES]};
    const u64 header_bytes{payload[WORD_HEADER_BYTES]};
    const u64 instructions{payload[WORD_INSTRUCTIONS]};
    const u64 constants_bytes{payload[WORD_CONSTANTS_BYTES]};
    const u64 derived_words{payload[WORD_DERIVED_WORDS]};
    const u64 rules_version{payload[WORD_RULES_VERSION]};
    // Each size is checked against the whole before any of them is added to another.
    const u64 limit{payload.size() * sizeof(u64)};
    if (!FitsU32(stage) || !FitsU32(payload[WORD_CODE_BEGIN]) || !FitsU32(payload[WORD_CONSTANTS_BEGIN]) ||
        !FitsU32(rules_version) || control_bytes > limit || header_bytes > limit || instructions > limit ||
        constants_bytes > limit || derived_words > limit) {
        return Refuse(Reason::ContainerMalformed, "a size is larger than the container");
    }
    const u64 content_words{WordsFor(static_cast<size_t>(control_bytes)) + WordsFor(static_cast<size_t>(header_bytes)) +
                            instructions * WORDS_PER_INSTRUCTION + WordsFor(static_cast<size_t>(constants_bytes)) +
                            derived_words};
    if (content_words != payload.size() - HEADER_WORDS) {
        return Refuse(Reason::ContainerMalformed, "the sizes do not add up to the container");
    }
    if (derived_words != 0 && rules_version == NO_DERIVED_TARGETS) {
        return Refuse(Reason::ContainerMalformed, "derived targets without their rules");
    }
    KeptProgram kept;
    NativeProgram& program{kept.program};
    program.stage = static_cast<Stage>(stage);
    program.base_address = payload[WORD_BASE_ADDRESS];
    program.code_begin = static_cast<u32>(payload[WORD_CODE_BEGIN]);
    program.constants_begin = static_cast<u32>(payload[WORD_CONSTANTS_BEGIN]);
    Reader reader{payload.subspan(HEADER_WORDS)};
    bool is_padded_with_zero{reader.Bytes(program.control, static_cast<size_t>(control_bytes))};
    is_padded_with_zero = reader.Bytes(program.header, static_cast<size_t>(header_bytes)) && is_padded_with_zero;
    std::vector<u8> code_bytes;
    is_padded_with_zero =
        reader.Bytes(code_bytes, static_cast<size_t>(instructions) * sizeof(Instruction)) && is_padded_with_zero;
    program.code.resize(static_cast<size_t>(instructions));
    if (!code_bytes.empty()) {
        std::memcpy(program.code.data(), code_bytes.data(), code_bytes.size());
    }
    is_padded_with_zero = reader.Bytes(program.constants, static_cast<size_t>(constants_bytes)) && is_padded_with_zero;
    if (!is_padded_with_zero) {
        return Refuse(Reason::ContainerMalformed, "bytes behind the end of a part");
    }
    if (rules_version != NO_DERIVED_TARGETS) {
        bool is_malformed{};
        kept.derived = ReadDerived(reader, rules_version, derived_words, is_malformed);
        if (is_malformed) {
            return Refuse(Reason::ContainerMalformed, "the derived targets do not fit their words");
        }
    }
    return Result<KeptProgram>{std::move(kept)};
}

} // namespace Shader::Ampere
