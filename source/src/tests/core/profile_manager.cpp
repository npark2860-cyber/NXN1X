// SPDX-License-Identifier: GPL-3.0-or-later

#include <catch2/catch_test_macros.hpp>

#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

#include "common/fs/path_util.h"
#include "common/scope_exit.h"
#include "common/settings.h"
#include "core/file_sys/savedata_factory.h"
#include "core/hle/service/acc/profile_manager.h"

namespace {
namespace fs = std::filesystem;
namespace FS = Common::FS;

void WriteSlot(const fs::path& slot) {
    fs::create_directories(slot.parent_path());
    std::ofstream out{slot};
    out << "progress";
    out.close();
    REQUIRE(out.good());
}

struct ProfileFixture {
    const fs::path nand =
        fs::current_path() / ("profile-test-" + Common::UUID::MakeRandom().RawString());
    const fs::path old_nand = FS::GetEdenPath(FS::EdenPath::NANDDir);
    const s32 old_user = Settings::values.current_user.GetValue();
    const fs::path database = nand / "system/save/8000000000000010/su/avators/profiles.dat";
    const fs::path saves = nand / "user/save/0000000000000000";

    ProfileFixture() {
        REQUIRE(fs::create_directory(nand));
        FS::SetEdenPath(FS::EdenPath::NANDDir, nand);
        REQUIRE(FS::GetEdenPath(FS::EdenPath::NANDDir) == nand);
    }

    ~ProfileFixture() {
        Settings::values.current_user = old_user;
        std::error_code ec;
        if (fs::is_directory(old_nand, ec)) {
            FS::SetEdenPath(FS::EdenPath::NANDDir, old_nand);
        } else {
            // SetEdenPath refuses the default NAND path on a fresh installation.
            FS::SetAppDirectory({});
        }
        fs::remove_all(nand, ec);
    }

    // Compare the complete byte ranges without printing binary profiles as terminal text.
    std::string ReadDatabase() const {
        std::ifstream file{database, std::ios::binary};
        REQUIRE(file.is_open());
        return {std::istreambuf_iterator<char>{file}, {}};
    }
};

TEST_CASE_METHOD(ProfileFixture, "Profile scan only cleans verified empty directories",
                 "[acc][profile]") {
    Service::Account::ProfileManager manager;
    const auto users = manager.FindExistingProfileStrings();
    REQUIRE(users.size() == 1);
    const auto& root = saves;
    const auto slot = root / users.front() / "game/slot";
    WriteSlot(slot);
    const std::string orphan(32, 'A');
    WriteSlot(root / orphan / "game/slot");
    std::vector<std::string> expected{orphan};

    SECTION("Empty directory trees, system saves and size markers") {
        const auto empty = root / std::string(32, 'B');
        const auto system = root / std::string(32, '0') / "game/slot";
        const auto marker = root / std::string(32, 'C') / FileSys::GetSaveDataSizeFileName();
        fs::create_directories(empty / "game/nested");
        WriteSlot(system);
        WriteSlot(marker);
        CHECK(manager.FindOrphanedProfiles() == expected);
        CHECK_FALSE(fs::exists(empty));
        CHECK(fs::exists(system));
        CHECK(fs::exists(marker));
    }

#ifdef _WIN32
    auto check_locked = [&](const fs::path& path) {
        // Hold an exclusive directory handle without changing filesystem permissions.
        const auto handle = CreateFileW(path.c_str(), FILE_LIST_DIRECTORY, 0, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        REQUIRE(handle != INVALID_HANDLE_VALUE);
        SCOPE_EXIT { CloseHandle(handle); };
        std::error_code ec;
        const fs::directory_iterator probe{path, ec};
        REQUIRE(ec.value() == ERROR_SHARING_VIOLATION);
        CHECK(manager.FindOrphanedProfiles() == expected);
    };
    SECTION("Profile directory cannot be opened") {
        check_locked(root / users.front());
    }
    SECTION("Nested directory cannot be enumerated") {
        check_locked(slot.parent_path());
    }
    SECTION("An unreadable orphan is checked again once the lock is released") {
        const std::string other(32, 'D');
        const auto other_slot = root / other / "game/slot";
        WriteSlot(other_slot);
        check_locked(root / other);
        REQUIRE(fs::exists(other_slot));
        expected.push_back(other);
    }
#endif

    std::string contents;
    std::ifstream{slot} >> contents;
    CHECK(contents == "progress");
    CHECK(fs::exists(root / orphan / "game/slot"));
    CHECK(std::ranges::is_permutation(manager.FindOrphanedProfiles(), expected));
}

TEST_CASE_METHOD(ProfileFixture, "Profile read errors never initialize a replacement account",
                 "[acc][profile]") {
    using Service::Account::ProfileManager;
    ProfileManager original;
    REQUIRE(original.IsProfileDataAvailable());
    const auto first = original.GetLastOpenedUser();
    REQUIRE(first.IsValid());
    const auto second = Common::UUID::MakeRandom();
    REQUIRE(original.CreateNewUser(second, "Second").IsSuccess());
    original.WriteUserSaveFile();
    Settings::values.current_user = 1;
    ProfileManager active;
    REQUIRE(active.GetLastOpenedUser() == second);
    const auto data = ReadDatabase();
    const auto directory = saves / active.FindExistingProfileStrings().at(1);
    WriteSlot(directory / "game/slot");
    const auto empty = saves / std::string(32, 'B');
    REQUIRE(fs::create_directory(empty));

    SECTION("Short read on first access") {
        fs::resize_file(database, data.size() - 1);
        ProfileManager failed;
        CHECK_FALSE(failed.IsProfileDataAvailable());
        CHECK_FALSE(failed.CanSystemRegisterUser());
        CHECK(failed.CreateNewUser(Common::UUID::MakeRandom(), "Replacement").IsError());
        failed.WriteUserSaveFile();
        CHECK(std::ranges::equal(ReadDatabase(), data.substr(0, data.size() - 1)));
        CHECK(Settings::values.current_user.GetValue() == 1);
        CHECK(failed.FindOrphanedProfiles().empty());
        CHECK(fs::exists(empty));
    }
    SECTION("Short reload keeps the selected account and allows a later retry") {
        fs::resize_file(database, 8);
        active.ResetUserSaveFile();
        CHECK_FALSE(active.IsProfileDataAvailable());
        CHECK(active.GetAllUsers() == original.GetAllUsers());
        CHECK(active.GetOpenUsers().front() == second);
        CHECK(active.FindOrphanedProfiles().empty());
        CHECK(fs::exists(empty));
        CHECK_FALSE(active.RemoveUser(first));
        active.WriteUserSaveFile();
        CHECK(std::ranges::equal(ReadDatabase(), data.substr(0, 8)));
        std::ofstream{database, std::ios::binary} << data;
        active.ResetUserSaveFile();
        CHECK(active.IsProfileDataAvailable());
        CHECK(active.GetAllUsers() == original.GetAllUsers());
        CHECK(active.GetOpenUsers().front() == second);
        CHECK(active.GetLastOpenedUser() == second);
        CHECK(active.FindOrphanedProfiles().empty());
        CHECK_FALSE(fs::exists(empty));
    }
    SECTION("A previously loaded database that disappears is not a fresh installation") {
        const auto held = nand / "held.dat";
        fs::rename(database, held);
        active.ResetUserSaveFile();
        CHECK_FALSE(active.IsProfileDataAvailable());
        CHECK_FALSE(fs::exists(database));
        CHECK(active.GetOpenUsers().front() == second);
        fs::rename(held, database);
        active.ResetUserSaveFile();
        CHECK(active.IsProfileDataAvailable());
        CHECK(std::ranges::equal(ReadDatabase(), data));
    }
#ifdef _WIN32
    SECTION("A failed open cannot leave a pending save after unlocking") {
        const auto handle = CreateFileW(database.c_str(), GENERIC_READ, 0, nullptr, OPEN_EXISTING,
                                        FILE_ATTRIBUTE_NORMAL, nullptr);
        REQUIRE(handle != INVALID_HANDLE_VALUE);
        auto unlock = SCOPE_GUARD { CloseHandle(handle); };
        ProfileManager failed;
        CHECK_FALSE(failed.IsProfileDataAvailable());
        CHECK(Settings::values.current_user.GetValue() == 1);
        CHECK(failed.FindOrphanedProfiles().empty());
        CHECK(fs::exists(empty));
        REQUIRE(CloseHandle(handle));
        unlock.Cancel();
        failed.WriteUserSaveFile();
        CHECK(std::ranges::equal(ReadDatabase(), data));
        failed.ResetUserSaveFile();
        REQUIRE(failed.IsProfileDataAvailable());
        CHECK(failed.GetOpenUsers().front() == second);
        CHECK(failed.GetAllUsers() == original.GetAllUsers());
        const auto third = Common::UUID::MakeRandom();
        REQUIRE(failed.CreateNewUser(third, "Third").IsSuccess());
        failed.WriteUserSaveFile();
        CHECK(ProfileManager{}.UserExists(third));
    }
    SECTION("A locked save root neither removes directories nor invents an orphan") {
        const auto handle = CreateFileW(saves.c_str(), FILE_LIST_DIRECTORY, 0, nullptr, OPEN_EXISTING,
                                        FILE_FLAG_BACKUP_SEMANTICS, nullptr);
        REQUIRE(handle != INVALID_HANDLE_VALUE);
        SCOPE_EXIT { CloseHandle(handle); };
        std::error_code ec;
        const fs::directory_iterator probe{saves, ec};
        REQUIRE(ec.value() == ERROR_SHARING_VIOLATION);
        CHECK(active.FindOrphanedProfiles().empty());
        CHECK(fs::exists(empty));
        CHECK(std::ranges::equal(ReadDatabase(), data));
    }
#endif
}

#ifdef _WIN32
TEST_CASE_METHOD(ProfileFixture, "Profile scanning survives an inaccessible system directory",
                 "[acc][profile]") {
    Service::Account::ProfileManager manager;
    const auto system = saves / std::string(32, '0');
    REQUIRE(fs::create_directories(system));
    const std::string orphan(32, 'F');
    WriteSlot(saves / orphan / "slot");
    // A pending deletion on an empty test directory makes status fail with access denied.
    constexpr DWORD share = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;
    const auto pending = CreateFileW(system.c_str(), DELETE, share, nullptr, OPEN_EXISTING,
                                     FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_DELETE_ON_CLOSE, nullptr);
    REQUIRE(pending != INVALID_HANDLE_VALUE);
    const auto hold = CreateFileW(system.c_str(), FILE_LIST_DIRECTORY, share, nullptr, OPEN_EXISTING,
                                  FILE_FLAG_BACKUP_SEMANTICS, nullptr);
    REQUIRE(CloseHandle(pending));
    REQUIRE(hold != INVALID_HANDLE_VALUE);
    SCOPE_EXIT { CloseHandle(hold); };
    std::error_code ec;
    CHECK_FALSE(fs::exists(system, ec));
    REQUIRE(ec.value() == ERROR_ACCESS_DENIED);
    CHECK_NOTHROW(manager.FindGoodProfiles());
    CHECK(manager.FindOrphanedProfiles() == std::vector<std::string>{orphan});
    CHECK(fs::exists(saves / orphan / "slot"));
}
#endif
} // namespace
