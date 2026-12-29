# SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
# SPDX-License-Identifier: GPL-3.0-or-later

# SPDX-FileCopyrightText: 2018 yuzu Emulator Project
# SPDX-License-Identifier: GPL-2.0-or-later

add_executable(tests
    audio_core/command_processing_time_estimator.cpp
    audio_core/effect_updates.cpp
    common/bit_field.cpp
    common/cityhash.cpp
    common/container_hash.cpp
    common/fibers.cpp
    common/host_memory.cpp
    common/param_package.cpp
    common/npu_resolution.cpp
    common/range_map.cpp
    common/ring_buffer.cpp
    common/scratch_buffer.cpp
    common/undefined_fix.cpp
    common/unique_function.cpp
    core/core_timing.cpp
    core/patch_storage.cpp
    core/profile_manager.cpp
    core/nxn1x_go_compact_profile.cpp
    core/internal_network/network.cpp
    video_core/ampere_i2f.cpp
    video_core/ampere_lowering.cpp
    video_core/ampere_returns.cpp
    video_core/maxwell_texture_operands.cpp
    video_core/texture_layout.cpp
    video_core/memory_tracker.cpp
    video_core/pending_downloads.cpp
    video_core/vulkan_output_policy.cpp
    input_common/calibration_configuration_job.cpp
)

# BucketTree::Visitor uses sized delete, as in the core target.
set_property(SOURCE core/patch_storage.cpp APPEND PROPERTY COMPILE_OPTIONS
    "$<$<CXX_COMPILER_ID:Clang>:-fsized-deallocation>")

create_target_directory_groups(tests)

target_link_libraries(tests PRIVATE common core input_common video_core)
target_link_libraries(tests PRIVATE ${PLATFORM_LIBRARIES} Catch2::Catch2WithMain Threads::Threads)

if (HAS_NCE)
    target_sources(tests PRIVATE core/nce_patcher.cpp)
    target_link_libraries(tests PRIVATE merry::oaknut)
endif()

add_test(NAME tests COMMAND tests)

# The Ampere frontend's tests on their own, with the GPU execution harness (video_core/ampere_exec.*):
# built and run without the rest of the suite.
add_executable(ampere_tests
    common/bit_field.cpp      # holds the allocator's implementation for every test target
    common/undefined_fix.cpp  # frontend symbols the libraries refer to
    video_core/ampere_cfg.cpp
    video_core/ampere_decode.cpp
    video_core/ampere_direct_product.cpp
    video_core/ampere_dual.cpp
    video_core/ampere_emit.cpp
    video_core/ampere_emit_sequences.cpp
    video_core/ampere_exec.cpp
    video_core/ampere_flow.cpp
    video_core/ampere_graphics.cpp
    video_core/ampere_i2f.cpp
    video_core/ampere_lowering.cpp
    video_core/ampere_program.cpp
    video_core/ampere_returns.cpp
    video_core/ampere_semantics.cpp
    video_core/maxwell_baseline.cpp
)
target_link_libraries(ampere_tests PRIVATE common core input_common video_core)
target_link_libraries(ampere_tests PRIVATE ${PLATFORM_LIBRARIES} Catch2::Catch2WithMain Threads::Threads)
if (WIN32)
    # common/display_hdr.cpp calls DXGI, which the common target does not name; the product gets it through its frontend
    target_link_libraries(tests PRIVATE dxgi)
    target_link_libraries(ampere_tests PRIVATE dxgi)
endif()
if (NOT MSVC)
    target_compile_options(ampere_tests PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-conversion>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-variable>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-missing-field-initializers>)
endif()
add_test(NAME ampere_tests COMMAND ampere_tests)

if(WIN32)
    # A status-only ABI fake validates the real boot snapshot without loading the
    # product host or touching the network/profile. Never place it in product bin.
    add_library(nxn1x_go_compact_test_host SHARED common/nxn1x_go_compact_test_host.cpp)
    target_include_directories(nxn1x_go_compact_test_host PRIVATE ${PROJECT_SOURCE_DIR}/src)
    set_target_properties(nxn1x_go_compact_test_host PROPERTIES PREFIX ""
        RUNTIME_OUTPUT_DIRECTORY "${PROJECT_SOURCE_DIR}/../evidence/compact-totk")
    target_compile_definitions(tests PRIVATE
        NXN1X_GO_COMPACT_TEST_HOST_PATH="$<TARGET_FILE:nxn1x_go_compact_test_host>")
    add_dependencies(tests nxn1x_go_compact_test_host)
endif()

# needed for vma
if (NOT MSVC)
    target_compile_options(tests PRIVATE
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-conversion>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-variable>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-unused-parameter>
        $<$<COMPILE_LANGUAGE:C,CXX>:-Wno-missing-field-initializers>)
endif()
