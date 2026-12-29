import pathlib
import subprocess
import tempfile
import unittest


SRC = pathlib.Path(__file__).resolve().parents[2] / "source/src"
FS = SRC / "core/file_sys"
CLANGXX = pathlib.Path(r"C:\msys64\clangarm64\bin\clang++.exe")


class PackageUpdateTests(unittest.TestCase):
    @unittest.skipUnless(CLANGXX.is_file(), "ARM64 clang++ not installed")
    def test_indexed_program_registration_and_version(self) -> None:
        # Exercise the production record loop and provider callback with in-memory
        # records. The inputs are the decoded NCA headers and CNMT / NACP values.
        package = (FS / "submission_package.cpp").read_text(encoding="utf-8")
        cache = (FS / "registered_cache.cpp").read_text(encoding="utf-8")
        start = package.index("if (next_nca->GetStatus() !=", package.index("void NSP::ReadNCAs("))
        register = package[start : package.index("\n            }\n\n            break;", start)]
        start = cache.index("bool added_entries = false;", cache.index("bool ForEachContainerEntry("))
        emit = cache[start : cache.index("\n}", start)]

        harness = r"""
#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <tuple>
#include <vector>
#include "core/file_sys/common_funcs.h"

using namespace FileSys;
namespace Loader { enum class ResultStatus { Success, ErrorMissingBKTRBaseRomFS }; }
enum class TitleType { Application, Update, AOC };
enum class ContentRecordType { Program, Control, Data };
struct Metadata {
    u64 id;
    TitleType type;
    u64 GetTitleID() const { return id; }
    TitleType GetType() const { return type; }
};
struct Record {
    u64 id;
    ContentRecordType type;
    int file;
    u64 GetTitleId() const { return id; }
    const Record* GetBaseFile() const { return this; }
    Loader::ResultStatus GetStatus() const {
        return type == ContentRecordType::Program && (id & 0x800)
            ? Loader::ResultStatus::ErrorMissingBKTRBaseRomFS : Loader::ResultStatus::Success;
    }
};
using Records = std::map<u64, std::map<std::pair<TitleType, ContentRecordType>, std::shared_ptr<Record>>>;
void Register(Records& ncas, Metadata cnmt, const std::vector<Record>& records) {
    for (const auto& rec : records) {
        auto next_nca = std::make_shared<Record>(rec);
        @REGISTER@
    }
}
bool Emit(const Records& ncas, std::map<u64, u32> versions,
          std::map<u64, std::string> version_strings, auto on_entry) {
    const std::optional<u64> base_program_id;
    const bool only_content = false;
    @EMIT@
}

#define CHECK(test) if (!(test)) { std::fprintf(stderr, "Failed: %s\n", #test); return 1; }
int main() {
    using enum ContentRecordType;
    for (u64 child : {0x2801, 0x2001}) {
        for (bool reverse : {false, true}) {
            Records ncas;
            std::vector<Record> programs{{0x2800, Program, 1}, {child, Program, 2}};
            if (reverse) std::reverse(programs.begin(), programs.end());
            Register(ncas, {0x2800, TitleType::Update}, programs);
            Register(ncas, {0x2800, TitleType::Update},
                     {{child, Program, 3}, {0x2800, Program, 4}, {0x2000, Control, 5}});
            Register(ncas, {0x2000, TitleType::Application}, {{0x2001, Program, 6}});
            Register(ncas, {0x3001, TitleType::AOC}, {{0x3001, Data, 7}});
            Register(ncas, {0x6800, TitleType::Update}, {{0x6801, Program, 8}});
            using Row = std::tuple<int, u32, std::string>;
            std::map<std::pair<u64, ContentRecordType>, Row> rows;
            auto save = [&](TitleType, ContentRecordType type, u64 id, const Record* file,
                            u32 version, const std::string& label) {
                rows[{id, type}] = {file->file, version, label};
            };
            CHECK(Emit(ncas, {{0x2800, 11}, {0x6800, 22}}, {{0x2800, "A"}, {0x6800, "B"}}, save));
            CHECK((rows[{0x2800, Program}] == Row{1, 11, "A"}));
            CHECK((rows[{0x2801, Program}] == Row{2, 11, "A"}));
            CHECK((rows[{0x2800, Control}] == Row{5, 11, "A"}));
            CHECK((rows[{0x2001, Program}] == Row{6, 0, ""}));
            CHECK((rows[{0x3001, Data}] == Row{7, 0, ""}));
            CHECK((rows[{0x6801, Program}] == Row{8, 22, "B"}));
            CHECK(rows.size() == 6);
            rows.clear();
            CHECK(Emit(ncas, {{0x2800, 11}, {0x2801, 33}}, {{0x2801, "C"}}, save));
            CHECK((rows[{0x2801, Program}] == Row{2, 33, "C"}));
            CHECK((rows[{0x6801, Program}] == Row{8, 0, ""}));
            rows.clear();
            CHECK(Emit(ncas, {{0x2800, 11}}, {{0x2800, "A"}, {0x2801, "C"}}, save));
            CHECK((rows[{0x2801, Program}] == Row{2, 11, "C"}));
        }
    }
}
"""
        fixture = harness.replace("@REGISTER@", register)
        with tempfile.TemporaryDirectory() as tmp:
            src = pathlib.Path(tmp) / "package_updates.cpp"
            exe = src.with_suffix(".exe")
            src.write_text(fixture.replace("@EMIT@", emit), encoding="utf-8")
            subprocess.run(
                [str(CLANGXX), "-std=c++20", "-static", "-I", str(SRC), str(src), "-o", str(exe)],
                check=True,
                timeout=60,
            )
            result = subprocess.run([str(exe)], capture_output=True, text=True, timeout=10)
            self.assertEqual(result.returncode, 0, result.stderr)


if __name__ == "__main__":
    unittest.main()
