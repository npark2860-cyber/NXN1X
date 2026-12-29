// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

// SPDX-FileCopyrightText: Copyright 2018 yuzu Emulator Project
// SPDX-License-Identifier: GPL-2.0-or-later

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <vector>

#include <boost/algorithm/string/case_conv.hpp>
#include <boost/algorithm/string/find.hpp>
#include <fmt/ranges.h>

#include "common/fs/file.h"
#include "common/fs/fs.h"
#include "common/fs/fs_types.h"
#include "common/fs/path_util.h"
#include "common/fs/symlink.h"
#include "common/settings.h"
#include "common/string_util.h"
#include "core/file_sys/savedata_factory.h"
#include "core/hle/service/acc/errors.h"
#include "core/hle/service/acc/profile_manager.h"

namespace Service::Account {

namespace FS = Common::FS;
namespace fs = std::filesystem;
using Common::UUID;

struct UserRaw {
    UUID uuid{};
    UUID uuid2{};
    u64 timestamp{};
    ProfileUsername username{};
    UserData extra_data{};
};
static_assert(sizeof(UserRaw) == 0xC8, "UserRaw has incorrect size.");

struct ProfileDataRaw {
    INSERT_PADDING_BYTES(0x10);
    std::array<UserRaw, MAX_USERS> users{};
};

static_assert(sizeof(ProfileDataRaw) == 0x650, "ProfileDataRaw has incorrect size.");

// TODO(ogniK): Get actual error codes
constexpr Result ERROR_TOO_MANY_USERS(ErrorModule::Account, u32(-1));
constexpr Result ERROR_USER_ALREADY_EXISTS(ErrorModule::Account, u32(-2));
constexpr Result ERROR_ARGUMENT_IS_NULL(ErrorModule::Account, 20);

constexpr char ACC_SAVE_AVATORS_BASE_PATH[] = "system/save/8000000000000010/su/avators";

ProfileManager::ProfileManager() {
    ResetUserSaveFile();
}

ProfileManager::~ProfileManager() = default;

/// After a users creation it needs to be "registered" to the system. AddToProfiles handles the
/// internal management of the users profiles
std::optional<std::size_t> ProfileManager::AddToProfiles(const ProfileInfo& profile) {
    if (user_count >= MAX_USERS) {
        return std::nullopt;
    }
    profiles[user_count] = profile;
    return user_count++;
}

/// Deletes a specific profile based on it's profile index
bool ProfileManager::RemoveProfileAtIndex(std::size_t index) {
    if (!IsProfileDataAvailable() || index >= MAX_USERS || index >= user_count) {
        return false;
    }

    profiles[index] = ProfileInfo{};
    std::stable_partition(profiles.begin(), profiles.end(),
                          [](const ProfileInfo& profile) { return profile.user_uuid.IsValid(); });

    is_save_needed = true;
    WriteUserSaveFile();

    return true;
}

/// Helper function to register a user to the system
Result ProfileManager::AddUser(const ProfileInfo& user) {
    if (!IsProfileDataAvailable()) {
        return ResultAccountUpdateFailed;
    }
    if (!AddToProfiles(user)) {
        return ERROR_TOO_MANY_USERS;
    }
    return ResultSuccess;
}

/// Create a new user on the system. If the uuid of the user already exists, the user is not
/// created.
Result ProfileManager::CreateNewUser(UUID uuid, const ProfileUsername& username) {
    if (!IsProfileDataAvailable()) {
        return ResultAccountUpdateFailed;
    }
    if (user_count == MAX_USERS) {
        return ERROR_TOO_MANY_USERS;
    }
    if (uuid.IsInvalid()) {
        return ERROR_ARGUMENT_IS_NULL;
    }
    if (username[0] == 0x0) {
        return ERROR_ARGUMENT_IS_NULL;
    }
    if (std::any_of(profiles.begin(), profiles.end(),
                    [&uuid](const ProfileInfo& profile) { return uuid == profile.user_uuid; })) {
        return ERROR_USER_ALREADY_EXISTS;
    }

    is_save_needed = true;

    return AddUser({
        .user_uuid = uuid,
        .username = username,
        .creation_time = 0,
        .data = {},
        .is_open = false,
    });
}

/// Creates a new user on the system. This function allows a much simpler method of registration
/// specifically by allowing an std::string for the username. This is required specifically since
/// we're loading a string straight from the config
Result ProfileManager::CreateNewUser(UUID uuid, const std::string& username) {
    ProfileUsername username_output{};

    if (username.size() > username_output.size()) {
        std::copy_n(username.begin(), username_output.size(), username_output.begin());
    } else {
        std::copy(username.begin(), username.end(), username_output.begin());
    }
    return CreateNewUser(uuid, username_output);
}

std::optional<UUID> ProfileManager::GetUser(std::size_t index) const {
    if (index >= MAX_USERS) {
        return std::nullopt;
    }

    return profiles[index].user_uuid;
}

/// Returns a users profile index based on their user id.
std::optional<std::size_t> ProfileManager::GetUserIndex(const UUID& uuid) const {
    if (uuid.IsInvalid()) {
        return std::nullopt;
    }

    const auto iter = std::find_if(profiles.begin(), profiles.end(),
                                   [&uuid](const ProfileInfo& p) { return p.user_uuid == uuid; });
    if (iter == profiles.end()) {
        return std::nullopt;
    }

    return static_cast<std::size_t>(std::distance(profiles.begin(), iter));
}

/// Returns a users profile index based on their profile
std::optional<std::size_t> ProfileManager::GetUserIndex(const ProfileInfo& user) const {
    return GetUserIndex(user.user_uuid);
}

/// Returns the first user profile seen based on username (which does not enforce uniqueness)
std::optional<std::size_t> ProfileManager::GetUserIndex(const std::string& username) const {
    const auto iter =
        std::find_if(profiles.begin(), profiles.end(), [&username](const ProfileInfo& p) {
            const std::string profile_username = Common::StringFromFixedZeroTerminatedBuffer(
                reinterpret_cast<const char*>(p.username.data()), p.username.size());

            return username.compare(profile_username) == 0;
        });
    if (iter == profiles.end()) {
        return std::nullopt;
    }

    return static_cast<std::size_t>(std::distance(profiles.begin(), iter));
}

/// Returns the data structure used by the switch when GetProfileBase is called on acc:*
bool ProfileManager::GetProfileBase(std::optional<std::size_t> index, ProfileBase& profile) const {
    if (!index || index >= MAX_USERS) {
        return false;
    }
    const auto& prof_info = profiles[*index];
    profile.user_uuid = prof_info.user_uuid;
    profile.username = prof_info.username;
    profile.timestamp = prof_info.creation_time;
    return true;
}

/// Returns the data structure used by the switch when GetProfileBase is called on acc:*
bool ProfileManager::GetProfileBase(UUID uuid, ProfileBase& profile) const {
    const auto idx = GetUserIndex(uuid);
    return GetProfileBase(idx, profile);
}

/// Returns the data structure used by the switch when GetProfileBase is called on acc:*
bool ProfileManager::GetProfileBase(const ProfileInfo& user, ProfileBase& profile) const {
    return GetProfileBase(user.user_uuid, profile);
}

/// Returns the current user count on the system. We keep a variable which tracks the count so we
/// don't have to loop the internal profile array every call.

std::size_t ProfileManager::GetUserCount() const {
    return user_count;
}

/// Lists the current "opened" users on the system. Users are typically not open until they sign
/// into something or pick a profile. As of right now users should all be open until qlaunch is
/// booting

std::size_t ProfileManager::GetOpenUserCount() const {
    return std::count_if(profiles.begin(), profiles.end(),
                         [](const ProfileInfo& p) { return p.is_open; });
}

/// Checks if a user id exists in our profile manager
bool ProfileManager::UserExists(UUID uuid) const {
    return GetUserIndex(uuid).has_value();
}

bool ProfileManager::UserExistsIndex(std::size_t index) const {
    if (index >= MAX_USERS) {
        return false;
    }
    return profiles[index].user_uuid.IsValid();
}

/// Opens a specific user
void ProfileManager::OpenUser(UUID uuid) {
    const auto idx = GetUserIndex(uuid);
    if (!idx) {
        return;
    }

    profiles[*idx].is_open = true;
    last_opened_user = uuid;
}

/// Closes a specific user
void ProfileManager::CloseUser(UUID uuid) {
    const auto idx = GetUserIndex(uuid);
    if (!idx) {
        return;
    }

    profiles[*idx].is_open = false;
}

/// Gets all valid user ids on the system
UserIDArray ProfileManager::GetAllUsers() const {
    UserIDArray output{};
    std::ranges::transform(profiles, output.begin(), [](const ProfileInfo& p) {
        return p.user_uuid;
    });
    return output;
}

/// Get all the open users on the system and zero out the rest of the data. This is specifically
/// needed for GetOpenUsers and we need to ensure the rest of the output buffer is zero'd out
UserIDArray ProfileManager::GetOpenUsers() const {
    UserIDArray output{};
    std::ranges::transform(profiles, output.begin(), [](const ProfileInfo& p) {
        if (p.is_open)
            return p.user_uuid;
        return Common::InvalidUUID;
    });
    std::stable_partition(output.begin(), output.end(),
                          [](const UUID& uuid) { return uuid.IsValid(); });
    return output;
}

/// Returns the last user which was opened
UUID ProfileManager::GetLastOpenedUser() const {
    return last_opened_user;
}

/// Gets the list of stored opened users.
UserIDArray ProfileManager::GetStoredOpenedUsers() const {
    UserIDArray output{};
    std::ranges::transform(stored_opened_profiles, output.begin(), [](const ProfileInfo& p) {
        if (p.is_open)
            return p.user_uuid;
        return Common::InvalidUUID;
    });
    std::stable_partition(output.begin(), output.end(),
                          [](const UUID& uuid) { return uuid.IsValid(); });
    return output;
}

/// Captures the opened users, which can be queried across process launches with
/// ListOpenContextStoredUsers.
void ProfileManager::StoreOpenedUsers() {
    size_t profile_index{};
    stored_opened_profiles = {};
    std::for_each(profiles.begin(), profiles.end(), [&](const auto& profile) {
        if (profile.is_open) {
            stored_opened_profiles[profile_index++] = profile;
        }
    });
}

/// Return the users profile base and the unknown arbitrary data.
bool ProfileManager::GetProfileBaseAndData(std::optional<std::size_t> index, ProfileBase& profile,
                                           UserData& data) const {
    if (GetProfileBase(index, profile)) {
        data = profiles[*index].data;
        return true;
    }
    return false;
}

/// Return the users profile base and the unknown arbitrary data.
bool ProfileManager::GetProfileBaseAndData(UUID uuid, ProfileBase& profile, UserData& data) const {
    const auto idx = GetUserIndex(uuid);
    return GetProfileBaseAndData(idx, profile, data);
}

/// Return the users profile base and the unknown arbitrary data.
bool ProfileManager::GetProfileBaseAndData(const ProfileInfo& user, ProfileBase& profile,
                                           UserData& data) const {
    return GetProfileBaseAndData(user.user_uuid, profile, data);
}

/// Returns if the system is allowing user registrations or not
bool ProfileManager::CanSystemRegisterUser() const {
    return IsProfileDataAvailable();
}

bool ProfileManager::RemoveUser(UUID uuid) {
    const auto index = GetUserIndex(uuid);
    if (!index) {
        return false;
    }

    return RemoveProfileAtIndex(*index);
}

bool ProfileManager::SetProfileBase(UUID uuid, const ProfileBase& profile_new) {
    const auto index = GetUserIndex(uuid);
    if (!IsProfileDataAvailable() || !index || profile_new.user_uuid.IsInvalid()) {
        return false;
    }

    auto& profile = profiles[*index];
    profile.user_uuid = profile_new.user_uuid;
    profile.username = profile_new.username;
    profile.creation_time = profile_new.timestamp;

    is_save_needed = true;
    WriteUserSaveFile();

    return true;
}

bool ProfileManager::SetProfileBaseAndData(Common::UUID uuid, const ProfileBase& profile_new,
                                           const UserData& data_new) {
    const auto index = GetUserIndex(uuid);
    if (index.has_value() && SetProfileBase(uuid, profile_new)) {
        profiles[*index].data = data_new;
        is_save_needed = true;
        WriteUserSaveFile();
        return true;
    } else {
        LOG_ERROR(Service_ACC, "Failed to set profile base and data for user with UUID: {}",
                  uuid.RawString());
    }
    return false;
}

static fs::path ProfilePath() {
    return FS::GetEdenPath(FS::EdenPath::NANDDir) / ACC_SAVE_AVATORS_BASE_PATH / "profiles.dat";
}

bool ProfileManager::IsProfileDataAvailable() const {
    return profile_state != ProfileState::Unavailable && profile_path == ProfilePath();
}

void ProfileManager::ResetUserSaveFile() {
    const auto path = ProfilePath();
    const bool new_path = path != profile_path;
    if (new_path) {
        // The frontend can select a different NAND after construction.
        profile_path = path;
        profiles = {};
        stored_opened_profiles = {};
        last_opened_user = {};
        user_count = 0;
    }
    profile_state = ProfileState::Unavailable;
    is_save_needed = false;

    std::error_code ec;
    const auto status = fs::symlink_status(path, ec);
    const bool missing = status.type() == fs::file_type::not_found &&
                         (!ec || ec == std::errc::no_such_file_or_directory);
    if (missing && new_path) {
        profile_state = ProfileState::Creating;
    } else {
        if (ec || !fs::is_regular_file(path, ec)) {
            LOG_WARNING(Service_ACC, "Cannot access profiles.dat at {}, preserving accounts",
                        FS::PathToUTF8String(path));
            return;
        }
        const FS::IOFile save(path, FS::FileAccessMode::Read, FS::FileType::BinaryFile);
        ProfileDataRaw data{};
        if (!save.IsOpen() || !save.ReadObject(data)) {
            LOG_WARNING(Service_ACC, "Cannot read complete profiles.dat, preserving accounts");
            return;
        }

        // Commit only a complete read. A failed reload keeps the selected and open users.
        profiles = {};
        user_count = 0;
        profile_state = ProfileState::Loaded;
        for (const auto& user : data.users) {
            if (user.uuid.IsValid()) {
                AddUser({
                    .user_uuid = user.uuid,
                    .username = user.username,
                    .creation_time = user.timestamp,
                    .data = user.extra_data,
                });
            }
        }
    }

    // Only initialize a missing first-use file or a completely read, empty database.
    // Close the read handle before attempting to publish the default account.
    if (user_count == 0) {
        CreateNewUser(UUID::MakeRandom(), "Eden");
        WriteUserSaveFile();
        if (is_save_needed) {
            profiles = {};
            user_count = 0;
            profile_state = ProfileState::Unavailable;
            return;
        }
    }

    auto current = Settings::values.current_user.GetValue();
    if (!UserExistsIndex(current)) {
        current = 0;
        Settings::values.current_user = 0;
    }
    OpenUser(*GetUser(current));
}

void ProfileManager::WriteUserSaveFile() {
    if (!IsProfileDataAvailable() || !is_save_needed) {
        return;
    }

    ProfileDataRaw raw{};

    for (std::size_t i = 0; i < MAX_USERS; ++i) {
        raw.users[i] = {
            .uuid = profiles[i].user_uuid,
            .uuid2 = profiles[i].user_uuid,
            .timestamp = profiles[i].creation_time,
            .username = profiles[i].username,
            .extra_data = profiles[i].data,
        };
    }

    if (!FS::CreateParentDirs(profile_path)) {
        LOG_WARNING(Service_ACC, "Cannot create the profiles.dat directory");
        return;
    }

    // Finish and flush a sibling file before touching the previous database.
    auto temp = profile_path;
    temp += "." + UUID::MakeRandom().RawString() + ".tmp";
    FS::IOFile save(temp, FS::FileAccessMode::Write, FS::FileType::BinaryFile);
    if (!save.IsOpen()) {
        return;
    }
    const bool written = save.WriteObject(raw) && save.Commit();
    save.Close();
    std::error_code ec;
    if (written) {
        if (profile_state == ProfileState::Creating) {
            // Another manager may have initialized the same NAND in the meantime.
            fs::copy_file(temp, profile_path, fs::copy_options::none, ec);
        } else {
            fs::rename(temp, profile_path, ec);
        }
    }
    if (!written || ec || profile_state == ProfileState::Creating) {
        FS::RemoveFile(temp);
    }
    if (!written || ec) {
        LOG_WARNING(Service_ACC, "Failed to save profiles.dat, preserving existing file");
        return;
    }
    profile_state = ProfileState::Loaded;
    is_save_needed = false;
}

std::vector<UUID> ProfileManager::FindExistingProfileUUIDs()
{
    std::vector<UUID> uuids;
    for (const ProfileInfo& p : profiles) {
        auto uuid = p.user_uuid;
        if (!uuid.IsInvalid()) {
            uuids.emplace_back(uuid);
        }
    }

    return uuids;
}

std::vector<std::string> ProfileManager::FindExistingProfileStrings()
{
    std::vector<UUID> uuids = FindExistingProfileUUIDs();
    std::vector<std::string> uuid_strings;

    for (const UUID &uuid : uuids) {
        auto user_id = uuid.AsU128();
        uuid_strings.emplace_back(fmt::format("{:016X}{:016X}", user_id[1], user_id[0]));
    }

    return uuid_strings;
}

std::vector<std::string> ProfileManager::FindGoodProfiles()
{
    std::vector<std::string> good_uuids;

    const auto path = Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir)
                      / "user/save/0000000000000000";

    // some exceptions, e.g. the "system" profile
    static constexpr const std::array<const char* const, 1> EXCEPTION_UUIDS
        = {"00000000000000000000000000000000"};

    for (const char *const uuid : EXCEPTION_UUIDS) {
        std::error_code ec;
        if (fs::exists(path / uuid, ec) || ec) {
            // An inaccessible system directory must never be reported as an orphan.
            good_uuids.emplace_back(uuid);
        }
        if (ec) {
            LOG_WARNING(Service_ACC, "Cannot inspect system save directory: {}", ec.message());
        }
    }

    auto existing = FindExistingProfileStrings();
    good_uuids.insert(good_uuids.end(), existing.begin(), existing.end());

    return good_uuids;
}

std::vector<std::string> ProfileManager::FindOrphanedProfiles()
{
    if (!IsProfileDataAvailable()) {
        return {};
    }
    const auto good_uuids = FindGoodProfiles();

    // TODO: fetch save_id programmatically
    const auto path = Common::FS::GetEdenPath(Common::FS::EdenPath::NANDDir)
                      / "user/save/0000000000000000";

    std::vector<std::string> orphaned_profiles;

    const auto check_uuid = [&](const fs::path& profile) {
        const auto uuid = profile.stem().string();
        const auto upper_uuid = boost::to_upper_copy(uuid);
        if (std::find(good_uuids.begin(), good_uuids.end(), upper_uuid) == good_uuids.end()) {
            orphaned_profiles.emplace_back(uuid);
        }
    };

    const auto inspect_profile = [&](const fs::path& profile) {
        std::vector<fs::path> directories{profile};
        try {
            if (FS::IsSymlink(profile)) {
                check_uuid(profile);
                return;
            }
            for (const auto& child : fs::recursive_directory_iterator(profile)) {
                // Preserve the existing exception for save size metadata.
                if (child.path().filename() == FileSys::GetSaveDataSizeFileName()) {
                    return;
                }
                if (!child.is_directory() || FS::IsSymlink(child.path())) {
                    check_uuid(profile);
                    return;
                }
                directories.push_back(child.path());
            }
        } catch (const std::runtime_error& e) {
            // Both std::filesystem and the Boost symlink check can fail during a scan.
            LOG_WARNING(Service_ACC, "Cannot inspect save directory {}, preserving it: {}",
                        FS::PathToUTF8String(profile), e.what());
            return;
        }

        // Only a complete scan can reach cleanup. Never recursively remove a tree:
        // a save may have appeared since we visited it.
        for (auto it = directories.rbegin(); it != directories.rend(); ++it) {
            if (!FS::RemoveDir(*it)) {
                break;
            }
        }
    };

    // Handle errors at every level, including opening and advancing the parent iterator.
    std::error_code ec;
    for (fs::directory_iterator it(path, ec), end; !ec && it != end; it.increment(ec)) {
        std::error_code status_error;
        if (it->is_directory(status_error)) {
            inspect_profile(it->path());
        } else if (status_error) {
            LOG_WARNING(Service_ACC, "Cannot inspect save entry {}: {}",
                        FS::PathToUTF8String(it->path()), status_error.message());
        }
    }
    if (ec && ec != std::errc::no_such_file_or_directory) {
        LOG_WARNING(Service_ACC, "Cannot enumerate save directories: {}", ec.message());
    }
    return orphaned_profiles;
}

void ProfileManager::SetUserPosition(u64 position, Common::UUID uuid) {
    auto idxOpt = GetUserIndex(uuid);
    if (!IsProfileDataAvailable() || !idxOpt)
        return;

    size_t oldIdx = *idxOpt;
    if (position >= user_count || position == oldIdx)
        return;

    ProfileInfo moving = profiles[oldIdx];

    if (position < oldIdx) {
        for (size_t i = oldIdx; i > position; --i)
            profiles[i] = profiles[i - 1];
    } else {
        for (size_t i = oldIdx; i < position; ++i)
            profiles[i] = profiles[i + 1];
    }

    profiles[position] = std::move(moving);

    is_save_needed = true;
    WriteUserSaveFile();
}


}; // namespace Service::Account
