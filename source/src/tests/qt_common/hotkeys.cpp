// SPDX-License-Identifier: GPL-3.0-or-later
#include <algorithm>
#include <QCoreApplication>
#include <QFile>
#include <QTemporaryDir>
#include <catch2/catch_test_macros.hpp>
#include "common/fs/path_util.h"
#include "common/scope_exit.h"
#include "qt_common/config/qt_config.h"
#include "qt_common/config/uisettings.h"

TEST_CASE("Docked mode hotkeys migrate and survive reordered configuration saves",
          "[qt][hotkeys]") {
    int argc = 1;
    char name[] = "hotkey-config-test";
    char* argv[] = {name, nullptr};
    QCoreApplication app(argc, argv);
    // Keep fixtures within the build workspace (also valid in restricted Windows runs).
    QTemporaryDir temporary(QDir::currentPath() + QStringLiteral("/nxn1x-hotkey-test-XXXXXX"));
    REQUIRE(temporary.isValid());
    const auto config_dir = std::filesystem::path{temporary.path().toStdWString()};
    INFO(Common::FS::PathToUTF8String(config_dir));
    REQUIRE(std::filesystem::is_directory(config_dir));
    const auto old_dir = Common::FS::GetEdenPath(Common::FS::EdenPath::ConfigDir);
    Common::FS::SetEdenPath(Common::FS::EdenPath::ConfigDir, config_dir);
    SCOPE_EXIT { Common::FS::SetEdenPath(Common::FS::EdenPath::ConfigDir, old_dir); };

    const auto shortcut = [](const std::string& action) -> UISettings::ContextualShortcut& {
        auto& shortcuts = UISettings::values.shortcuts;
        auto found = std::ranges::find_if(shortcuts, [&](const auto& item) {
            return item.group == "Main Window" && item.name == action;
        });
        REQUIRE(found != shortcuts.end());
        return found->shortcut;
    };
    {
        QtConfig config("fresh");
        REQUIRE(std::ranges::none_of(UISettings::values.shortcuts, [](const auto& item) {
            return item.name == "Toggle LSFG Frame Generation";
        }));
        REQUIRE(shortcut("Change Docked Mode").keyseq == "Shift+F10");
        REQUIRE(shortcut("Change Docked Mode").controller_keyseq == "Home+X");
        REQUIRE(shortcut("Toggle Joy-Con 2 Mouse Capture").keyseq == "Ctrl+Shift+M");
        REQUIRE_FALSE(UISettings::values.hide_mouse.GetValue());
        REQUIRE_FALSE(UISettings::values.joycon_mouse.GetValue());
        config.ReloadAllValues();
        REQUIRE(UISettings::values.shortcuts.size() == UISettings::default_hotkeys.size());
    }

    // Emulate a pre-FG configuration with the old dock key explicitly persisted.
    {
        QFile ini(temporary.filePath(QStringLiteral("migration.ini")));
        INFO(ini.errorString().toStdString());
        REQUIRE(ini.open(QIODevice::WriteOnly));
        REQUIRE(ini.write("[UI]\n"
               "Shortcuts\\Main%20Window\\Change%20Docked%20Mode\\KeySeq=F10\n"
               "Shortcuts\\Main%20Window\\Change%20Docked%20Mode\\KeySeq\\default=false\n"
               "Shortcuts\\Main%20Window\\Capture%20Screenshot\\KeySeq=Alt+P\n"
               "Shortcuts\\Main%20Window\\Capture%20Screenshot\\KeySeq\\default=false\n") > 0);
    }
    {
        QtConfig config("migration");
        INFO(config.GetConfigFilePath());
        REQUIRE(config.GetConfigFilePath() == Common::FS::PathToUTF8String(config_dir / "migration.ini"));
        REQUIRE(shortcut("Change Docked Mode").keyseq == "Shift+F10");
        REQUIRE(shortcut("Capture Screenshot").keyseq == "Alt+P");

        // The registry may reorder shortcuts. A custom key equal to a different
        // action's default must not be marked as this action's default on save.
        std::ranges::reverse(UISettings::values.shortcuts);
        shortcut("Change Docked Mode").keyseq = "Ctrl+M";
        config.SaveAllValues();
    }
    {
        QtConfig config("migration");
        REQUIRE(shortcut("Change Docked Mode").keyseq == "Ctrl+M");
        REQUIRE(shortcut("Capture Screenshot").keyseq == "Alt+P");
        REQUIRE(UISettings::values.shortcuts.size() == UISettings::default_hotkeys.size());
    }

    // Old default flags must not override a saved preference or take a user's existing key.
    {
        QFile ini(temporary.filePath(QStringLiteral("mouse.ini")));
        REQUIRE(ini.open(QIODevice::WriteOnly));
        REQUIRE(ini.write("[UI]\n"
                          "hideInactiveMouse\\default=true\n"
                          "hideInactiveMouse=true\n"
                          "Shortcuts\\Main%20Window\\Capture%20Screenshot\\KeySeq=Ctrl+Shift+M\n"
                          "Shortcuts\\Main%20Window\\Capture%20Screenshot\\KeySeq\\default=false\n") > 0);
    }
    {
        QtConfig config("mouse");
        REQUIRE(UISettings::values.hide_mouse.GetValue());
        REQUIRE(shortcut("Capture Screenshot").keyseq == "Ctrl+Shift+M");
        REQUIRE(shortcut("Toggle Joy-Con 2 Mouse Capture").keyseq.empty());
        UISettings::values.joycon_mouse = true;
        shortcut("Toggle Joy-Con 2 Mouse Capture").keyseq = "Alt+M";
        config.SaveAllValues();
    }
    {
        QtConfig config("mouse");
        REQUIRE(UISettings::values.hide_mouse.GetValue());
        REQUIRE(UISettings::values.joycon_mouse.GetValue());
        REQUIRE(shortcut("Capture Screenshot").keyseq == "Ctrl+Shift+M");
        REQUIRE(shortcut("Toggle Joy-Con 2 Mouse Capture").keyseq == "Alt+M");
    }
}

TEST_CASE("Per-game settings resolve to the same INI from UTF-16 and UTF-8 paths",
          "[qt][config]") {
    namespace FS = Common::FS;
    using Type = Config::ConfigType;
    QTemporaryDir temporary(QDir::currentPath() + QStringLiteral("/nxn1x-path-test-XXXXXX"));
    REQUIRE(temporary.isValid());
    const std::filesystem::path dir{temporary.path().toStdU16String()};
    const auto old_dir = FS::GetEdenPath(FS::EdenPath::ConfigDir);
    const bool was_global = Settings::IsConfiguringGlobal();
    FS::SetEdenPath(FS::EdenPath::ConfigDir, dir);
    Settings::SetConfiguringGlobal(false);
    SCOPE_EXIT {
        Settings::SetConfiguringGlobal(was_global);
        FS::SetEdenPath(FS::EdenPath::ConfigDir, old_dir);
    };

    REQUIRE(Config::GetConfigPath(Type::GlobalConfig, "qt-config") == dir / "qt-config.ini");
    QtConfig profile("player", Type::InputProfile);
    REQUIRE(profile.GetConfigFilePath() == FS::PathToUTF8String(dir / "input" / "player.ini"));

    const std::filesystem::path game{u"games/한글 テスト.v1.nro"};
    const auto utf8_game = std::filesystem::path{FS::ToU8String(FS::PathToUTF8String(game))};
    const auto check_path = [&](u64 id, const std::filesystem::path& filename) {
        const auto name = Config::GetPerGameConfigName(id, game);
        const auto expected = dir / "custom" / filename;
        REQUIRE(Config::GetPerGameConfigName(id, utf8_game) == name);
        REQUIRE(Config::GetConfigPath(Type::PerGameConfig, name) == expected);
        {
            QtConfig config(name, Type::PerGameConfig);
            REQUIRE(config.GetConfigFilePath() == FS::PathToUTF8String(expected));
            config.SaveAllValues();
        }
        REQUIRE(std::filesystem::is_regular_file(expected));
        REQUIRE(std::filesystem::file_size(expected) > 0);
    };
    check_path(0, u8"한글 テスト.v1.nro.ini");
    check_path(0x01004A4010FEA000ULL, "01004A4010FEA000.ini");
    check_path(0x0400FD8022DAA000ULL, "0400FD8022DAA000.ini");
}
