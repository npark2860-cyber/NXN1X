// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#pragma once

#include <span>
#include <utility>
#include <vector>

#include <ankerl/unordered_dense.h>
#include <oaknut/code_block.hpp>
#include <oaknut/oaknut.hpp>

#include "common/common_types.h"
#include "common/logging.h"
#include "core/arm/nce/windows_patch_recovery_metadata.h"
#include "core/hle/kernel/code_set.h"
#include "core/hle/kernel/k_typed_address.h"

namespace Core::NCE {

enum class PatchMode : u32 {
    None,
    PostData, ///< Patch section is inserted after .data
    Split,    ///< Patch sections are inserted before .text and after .data
};

using ModuleTextAddress = u64;
using PatchTextAddress = u64;
using EntryTrampolines = ankerl::unordered_dense::map<ModuleTextAddress, PatchTextAddress>;

// NVN path (core/nvn/nvn_gate.cpp; NXN1X docs NVN_HOST_BRIDGE.md 4.1, design decision D-22): a function definition the first pass takes over.
// Its first instruction becomes a branch to the patch section, which jumps on to target (LDR x16, literal; BR x16). The first instruction is
// skipped by every other rewrite of the first pass. When it can run at another address, the patch section also gets the definition's
// original start (that instruction, then a branch back to the next one), whose guest address RelocateAndCopy stores in *orig_out (else 0)
struct EntryHook {
    u32 text_offset; ///< the definition's first instruction, in bytes from the start of .text
    u64 target;      ///< absolute address the patch section jumps to (an entry of the NVN gate block)
    u64* orig_out;   ///< receives the guest address of the original start, or is left alone when there is none
};

class Patcher {
public:
    explicit Patcher();
    ~Patcher();
    bool PatchText(std::span<const u8> program_image, const Kernel::CodeSet::Segment& code,
                   std::span<const EntryHook> hooks = {});
    bool RelocateAndCopy(Common::ProcessAddress load_base, const Kernel::CodeSet::Segment& code,
                         std::vector<u8>& program_image, EntryTrampolines* out_trampolines,
                         WindowsPatchRecoveryTable* out_recovery = nullptr);
    size_t GetSectionSize() const noexcept;
    /// Guest instructions given a branch into a patch section so far (self-test use)
    size_t PatchedSiteCount() const noexcept {
        size_t n = 0;
        for (const auto& m : modules) {
            n += m.m_branch_to_patch_relocations.size() + m.m_branch_to_pre_patch_relocations.size();
        }
        return n;
    }
    size_t GetPreSectionSize() const noexcept;

    [[nodiscard]] PatchMode GetPatchMode() const noexcept {
        return mode;
    }

private:
    using ModuleDestLabel = uintptr_t;
    struct Trampoline {
        ptrdiff_t patch_offset;
        uintptr_t module_offset;
    };

    void WriteSaveContext(oaknut::VectorCodeGenerator& code);
    void LockContext(oaknut::VectorCodeGenerator& code);
    void UnlockContextFromGuestContext(oaknut::VectorCodeGenerator& code);
    void WriteSvcTrampoline(ModuleDestLabel module_dest, u32 svc_id,
                            oaknut::VectorCodeGenerator& code, oaknut::Label& save_ctx);
    void WriteMrsHandler(ModuleDestLabel module_dest, oaknut::XReg dest_reg, oaknut::SystemReg src_reg, oaknut::VectorCodeGenerator& code);
    void WriteMsrHandler(ModuleDestLabel module_dest, oaknut::XReg src_reg, oaknut::VectorCodeGenerator& code);
    void WriteCtrEl0Handler(ModuleDestLabel module_dest, oaknut::XReg dest_reg, oaknut::VectorCodeGenerator& code);
    void WriteCntfrqHandler(ModuleDestLabel module_dest, oaknut::XReg dest_reg, oaknut::VectorCodeGenerator& code);
    void WriteCntpctHandler(ModuleDestLabel module_dest, oaknut::XReg dest_reg, oaknut::VectorCodeGenerator& code);

    void BranchToPatch(uintptr_t module_dest) {
        LOG_DEBUG(Core_ARM, "Patch for offset {:#x}", module_dest);
        curr_patch->m_branch_to_patch_relocations.push_back({c.offset(), module_dest});
    }

    void BranchToPatchPre(uintptr_t module_dest) {
         curr_patch->m_branch_to_pre_patch_relocations.push_back({c_pre.offset(), module_dest});
    }

    void BranchToModule(uintptr_t module_dest) {
        curr_patch->m_branch_to_module_relocations.push_back({c.offset(), module_dest});
        c.dw(0);
    }

    void BranchToModulePre(uintptr_t module_dest) {
        curr_patch->m_branch_to_module_relocations_pre.push_back({c_pre.offset(), module_dest});
        c_pre.dw(0);
    }

    void WriteModulePc(uintptr_t module_dest) {
        curr_patch->m_write_module_pc_relocations.push_back({c.offset(), module_dest});
        c.dx(0);
    }

    void WriteModulePcPre(uintptr_t module_dest) {
        curr_patch->m_write_module_pc_relocations_pre.push_back({c_pre.offset(), module_dest});
        c_pre.dx(0);
    }

private:
    // List of patch instructions we have generated.
    std::vector<u32> m_patch_instructions{};
    std::vector<u32> m_patch_instructions_pre{};

    // Relocation type for relative branch from module to patch.
    struct Relocation {
        ptrdiff_t patch_offset;  ///< Offset in bytes from the start of the patch section.
        uintptr_t module_offset; ///< Offset in bytes from the start of the text section.
    };

    struct ModulePatch {
        struct PendingRecovery {
            WindowsPatchRecoveryRecipe recipe;
            bool pre_buffer;
        };
        std::vector<PendingRecovery> m_windows_recovery;
        std::vector<Trampoline> m_trampolines;
        std::vector<Trampoline> m_trampolines_pre;
        std::vector<Relocation> m_branch_to_patch_relocations{};
        std::vector<Relocation> m_branch_to_pre_patch_relocations{};
        std::vector<Relocation> m_branch_to_module_relocations{};
        std::vector<Relocation> m_branch_to_module_relocations_pre{};
        std::vector<Relocation> m_write_module_pc_relocations{};
        std::vector<Relocation> m_write_module_pc_relocations_pre{};
        std::vector<ModuleTextAddress> m_exclusives{};
        // EntryHook original starts: where each one is in its patch buffer, and where its guest address goes
        struct HookStart {
            ptrdiff_t patch_offset;
            bool pre_buffer;
            u64* out;
        };
        std::vector<HookStart> m_hook_starts{};
        size_t image_size{};
        // Sites no patch area reaches by a branch (rangefb): trapped with BRK #0xF000
        struct BrkFallback {
            uintptr_t module_offset;
            u32 instruction;
        };
        struct BrkRedirectToPatch {
            uintptr_t module_offset;
            ptrdiff_t patch_offset;
            bool pre_buffer;
        };
        struct BrkRedirectToModule {
            ptrdiff_t patch_offset;
            uintptr_t module_offset;
            bool pre_buffer;
        };
        struct BrkRedirectAbsolute {
            uintptr_t module_offset;
            u64 target;
        };
        std::vector<uintptr_t> m_windows_nop_patches{};
        std::vector<BrkFallback> m_windows_brk_fallbacks{};
        std::vector<BrkRedirectToPatch> m_windows_brk_to_patch{};
        std::vector<BrkRedirectToModule> m_windows_brk_to_module{};
        std::vector<BrkRedirectAbsolute> m_windows_brk_absolute{};
    };

    oaknut::VectorCodeGenerator c;
    oaknut::VectorCodeGenerator c_pre;
    oaknut::Label m_save_context{};
    oaknut::Label m_save_context_pre{};
    PatchMode mode{PatchMode::None};
    size_t total_program_size{};
    size_t m_relocate_module_index{};
    std::vector<ModulePatch> modules;
    ModulePatch* curr_patch;
};

} // namespace Core::NCE
