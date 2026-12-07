// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>
#include <filesystem>
#include "common/scope_exit.h"
#include "common/nxn1x_go.h"

// The TOTK fixed 1080p option moved to a mod; this keeps the Compact boot-profile checks that
// tests/core/totk_resolution.cpp made alongside it.
#if defined(_WIN32) && defined(NXN1X_GO_COMPACT_TEST_HOST_PATH)
TEST_CASE("Compact render profile is frozen at boot", "[nxn1x_go]") {
    const bool old_compact = Nxn1xGo::IsCompactRequested();
    SCOPE_EXIT {
        Nxn1xGo::SetGameRunning(false);
        Nxn1xGo::Shutdown();
        Nxn1xGo::SetCompactRequested(old_compact);
    };
    REQUIRE(Nxn1xGo::Initialize(std::filesystem::temp_directory_path() / "nxn1x-go-compact-test-unused",
                              std::filesystem::u8path(NXN1X_GO_COMPACT_TEST_HOST_PATH)));
    for (unsigned bits = 0; bits < 4; ++bits) {
        const bool enabled = bits & 1, compact = bits & 2;
        CAPTURE(enabled, compact);
        REQUIRE(Nxn1xGo::SetGameRunning(false));
        REQUIRE(Nxn1xGo::SetEnabled(enabled));
        Nxn1xGo::SetCompactRequested(compact);
        Nxn1xGo::PrepareGameRenderProfile();
        const bool profile = enabled && compact;
        REQUIRE(Nxn1xGo::UsesCompactRenderProfile() == profile);

        // A loaded session must not change its profile on disconnect, Go OFF, or a
        // future request change. Only the frozen boot profile controls this.
        REQUIRE(Nxn1xGo::SetGameRunning(true));
        REQUIRE_FALSE(Nxn1xGo::IsRemotePlayActive()); // Fake never connects.
        REQUIRE(Nxn1xGo::SetEnabled(false));
        Nxn1xGo::SetCompactRequested(!compact);
        REQUIRE(Nxn1xGo::UsesCompactRenderProfile() == profile);
        REQUIRE(Nxn1xGo::SetGameRunning(false));
        REQUIRE_FALSE(Nxn1xGo::UsesCompactRenderProfile());
    }
}
#endif
