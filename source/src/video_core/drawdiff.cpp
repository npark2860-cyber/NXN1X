// SPDX-License-Identifier: GPL-3.0-or-later

#include "video_core/drawdiff.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <vector>

#include <fmt/format.h>
#include <nlohmann/json.hpp>

#include "common/cityhash.h"
#include "common/fs/path_util.h"
#include "common/logging.h"
#include "common/settings.h"

namespace {
using Json = nlohmann::json;
namespace fs = std::filesystem;

Json Number(int64_t value) {
    return value == DD_UNKNOWN ? Json(nullptr) : Json(value);
}

Json Size(int64_t value) {
    return value == DD_WHOLE ? Json("whole") : Number(value);
}

std::string Hex(uint64_t value) {
    return fmt::format("{:016x}", value);
}

std::string Binding(unsigned stage, unsigned slot) {
    return fmt::format("{}:{}", stage, slot);
}

fs::path EnvPath(const char* name) {
#ifdef _WIN32
    const std::wstring wide_name(name, name + std::strlen(name));
    const auto value = _wgetenv(wide_name.c_str());
#else
    const auto value = std::getenv(name);
#endif
    return value ? fs::path(value) : fs::path{};
}

bool Unsigned(std::string_view value, uint64_t& out) {
    if (value.empty()) {
        return false;
    }
    const auto [end, error] = std::from_chars(value.data(), value.data() + value.size(), out);
    return error == std::errc{} && end == value.data() + value.size();
}

struct Frame {
    uint64_t issued{};
    uint64_t written{};
    bool announced{};
    bool sealed{};
    std::map<uint64_t, std::string> ready;
};

struct Capture {
    std::mutex mutex;
    bool initialized{};
    bool enabled{};
    bool armed{};
    bool closing{};
    bool complete{};
    bool finished{};
    uint64_t generation{};
    uint64_t start{};
    uint64_t count{};
    uint64_t frame_count{};
    uint64_t draw_count{};
    fs::path trigger;
    std::ofstream file;
    std::map<uint64_t, Frame> frames;
    std::set<uint64_t> reports;

    void Configure(dd_path path) {
        if (initialized) {
            return;
        }
        initialized = true;
        const char* setting = std::getenv("NXN1X_DRAWDIFF");
        const char* filter = std::getenv("NXN1X_DRAWDIFF_PATH");
        if (!setting || !*setting || std::string_view(setting) == "0" ||
            (filter && *filter && std::string_view(filter) != (path == DD_NVN ? "nvn" : "emu"))) {
            return;
        }
        const std::string_view window(setting);
        const auto colon = window.find(':');
        const auto first = window.substr(0, colon);
        if (colon == window.npos || !Unsigned(window.substr(colon + 1), count) || !count ||
            (first != "trigger" && !Unsigned(first, start)) ||
            start > std::numeric_limits<uint64_t>::max() - (count - 1)) {
            LOG_ERROR(Render_Vulkan, "DrawDiff: invalid frame window '{}'", window);
            return;
        }
        armed = first == "trigger";
        if (armed) {
            trigger = EnvPath("NXN1X_DRAWDIFF_TRIGGER");
            if (trigger.empty()) {
                LOG_ERROR(Render_Vulkan, "DrawDiff: trigger window needs NXN1X_DRAWDIFF_TRIGGER");
                return;
            }
        }
        enabled = true;
    }

    bool Open(dd_path path) {
        fs::path dir = EnvPath("NXN1X_DRAWDIFF_DIR");
        if (dir.empty()) {
            dir = Common::FS::GetEdenPath(Common::FS::EdenPath::LogDir);
        }
        std::error_code ec;
        fs::create_directories(dir, ec);
        const char* label = path == DD_NVN ? "nvn" : "emu";
        const auto filename = dir / fmt::format("drawdiff_{}.jsonl", label);
        file.open(filename, std::ios::binary | std::ios::trunc);
        if (!file) {
            LOG_ERROR(Render_Vulkan, "DrawDiff: cannot open the {} capture file", label);
            finished = true;
            return false;
        }
        const auto title = Settings::GetCurrentProgramID();
        const Json header{{"kind", "header"}, {"version", 1}, {"path", label}, {"start", start},
                          {"count", count}, {"title", title ? Json(Hex(title)) : Json(nullptr)}};
        file << header.dump() << '\n';
        return true;
    }

    // Frames may turn over while a worker is serializing an earlier draw.
    void Drain() {
        while (!frames.empty()) {
            auto it = frames.begin();
            auto& f = it->second;
            if (!f.announced) {
                file << Json{{"kind", "frame"}, {"frame", it->first}}.dump() << '\n';
                f.announced = true;
                ++frame_count;
            }
            while (!f.ready.empty() && f.ready.begin()->first == f.written) {
                file << f.ready.begin()->second << '\n';
                f.ready.erase(f.ready.begin());
                ++f.written;
                ++draw_count;
            }
            if (!f.sealed || f.written != f.issued) {
                break;
            }
            frames.erase(it);
            file.flush();
        }
        if (closing && frames.empty() && file.is_open()) {
            const char* status = complete && frame_count == count ? "complete" : "ended_early";
            file << Json{{"kind", "end"}, {"status", status}, {"frames", frame_count},
                         {"draws", draw_count}}.dump() << '\n';
            file.close();
            if (file.fail()) {
                LOG_ERROR(Render_Vulkan, "DrawDiff: capture could not be saved completely");
            }
            finished = true;
        }
        if (file.fail() && !finished) {
            LOG_ERROR(Render_Vulkan, "DrawDiff: capture write failed");
            finished = true;
            file.close();
        }
    }
};

std::array<Capture, 2>& Captures() {
    static std::array<Capture, 2> captures;
    return captures;
}

void EraseReportWords(std::set<uint64_t>& reports, uint64_t address, uint64_t size) {
    auto it = reports.lower_bound(address >= 3 ? address - 3 : 0);
    while (it != reports.end() && (*it < address || *it - address < size)) {
        it = reports.erase(it);
    }
}
} // namespace

struct dd_record {
    Capture* capture;
    uint64_t generation, frame, seq;
    dd_draw draw;
    Json json = Json::object();
    uint64_t index_count{};
    std::optional<uint32_t> min_index, max_index;
    bool bad_indices{};
};

int dd_configured(dd_path path) {
    auto& c = Captures()[path];
    std::scoped_lock lock(c.mutex);
    c.Configure(path);
    return c.enabled && !c.finished;
}

int dd_frame_begin(dd_path path, uint64_t frame) {
    auto& c = Captures()[path];
    std::scoped_lock lock(c.mutex);
    c.Configure(path);
    if (!c.enabled || c.finished || c.closing) {
        return 0;
    }
    if (c.armed) {
        std::error_code ec;
        if (!fs::is_regular_file(c.trigger, ec)) {
            return 0;
        }
        c.start = frame;
        c.armed = false;
    }
    if (frame < c.start) {
        return 0;
    }
    const bool active = frame - c.start < c.count;
    if (!c.file.is_open() && (!active || !c.Open(path))) {
        return 0;
    }
    if (!c.frames.empty() && c.frames.rbegin()->first < frame) {
        c.frames.rbegin()->second.sealed = true;
    }
    if (active) {
        c.frames.try_emplace(frame);
    } else {
        c.closing = true;
        c.complete = true;
    }
    c.Drain();
    return active && !c.finished;
}

void dd_session_end(dd_path path) {
    auto& c = Captures()[path];
    std::scoped_lock lock(c.mutex);
    if (c.file.is_open()) {
        if (!c.frames.empty()) {
            c.frames.rbegin()->second.sealed = true;
        }
        c.closing = true;
        c.Drain();
        // A producer that shut down with draws outstanding has left a partial capture.
        if (c.file.is_open()) {
            c.file.close();
        }
    }
    c.file.clear();
    c.frames.clear();
    c.reports.clear();
    c.trigger.clear();
    c.initialized = c.enabled = c.armed = c.closing = c.complete = c.finished = false;
    c.start = c.count = c.frame_count = c.draw_count = 0;
    ++c.generation;
}

dd_record* dd_begin(dd_path path, uint64_t frame, const dd_draw* draw, const uint64_t hashes[6]) {
    auto& c = Captures()[path];
    std::scoped_lock lock(c.mutex);
    auto it = c.frames.find(frame);
    if (it == c.frames.end() || it->second.sealed || c.finished || !draw) {
        return nullptr;
    }
    auto r = std::make_unique<dd_record>();
    r->capture = &c;
    r->generation = c.generation;
    r->frame = frame;
    r->seq = it->second.issued++;
    r->draw = *draw;
    auto& j = r->json;
    j["kind"] = "draw";
    j["frame"] = frame;
    j["seq"] = r->seq;
    j["shaders"] = Json::array();
    for (unsigned i = 0; i < 6; ++i) {
        j["shaders"].push_back(Hex(hashes ? hashes[i] : 0));
    }
    j["draw"] = {{"indexed", draw->indexed != 0}, {"indirect", draw->indirect != 0},
                 {"args_known", draw->args_known != 0}, {"count", Number(draw->count)},
                 {"instances", Number(draw->instances)}, {"first_index", Number(draw->first_index)},
                 {"first_vertex", Number(draw->first_vertex)}, {"base_vertex", Number(draw->base_vertex)},
                 {"base_instance", Number(draw->base_instance)},
                 {"index_bits", draw->indexed ? Number(draw->index_bits) : Json(0)},
                 {"topology", Number(draw->topology)}, {"restart", Number(draw->restart)}};
    for (const char* key : {"guest_shaders", "attributes", "streams", "cbufs", "queries",
                            "textures", "targets", "state", "blends", "viewports", "scissors"}) {
        j[key] = Json::object();
    }
    j["indices"] = {{"first", Json::array()}};
    j["query_complete"] = false;
    j["notes"] = Json::array();
    return r.release();
}

void dd_note(dd_record* r, const char* unavailable) {
    if (r && unavailable) {
        auto& notes = r->json["notes"];
        if (std::find(notes.begin(), notes.end(), unavailable) == notes.end()) {
            notes.push_back(unavailable);
        }
    }
}

void dd_bindings_unavailable(dd_record* r, const char* reason) {
    if (r) {
        r->json["bindings_known"] = false;
        dd_note(r, reason);
    }
}

void dd_guest_shader(dd_record* r, unsigned stage, uint64_t key) {
    if (r && key) {
        r->json["guest_shaders"][std::to_string(stage)] = Hex(key);
    }
}

void dd_indices(dd_record* r, const void* data, size_t bytes, unsigned bits, int restart,
                uint32_t restart_value) {
    if (!r) {
        return;
    }
    if ((!data && bytes) || (bits != 8 && bits != 16 && bits != 32) ||
        bits != r->draw.index_bits || bytes % (bits / 8) != 0) {
        r->bad_indices = true;
        return;
    }
    const auto* p = static_cast<const uint8_t*>(data);
    auto& first = r->json["indices"]["first"];
    for (size_t i = 0; i < bytes; i += bits / 8) {
        uint32_t value = p[i];
        if (bits >= 16) {
            value |= uint32_t{p[i + 1]} << 8;
        }
        if (bits == 32) {
            value |= uint32_t{p[i + 2]} << 16 | uint32_t{p[i + 3]} << 24;
        }
        if (first.size() < 8) {
            first.push_back(value);
        }
        ++r->index_count;
        if (restart && value == restart_value) {
            continue;
        }
        r->min_index = std::min(r->min_index.value_or(value), value);
        r->max_index = std::max(r->max_index.value_or(value), value);
    }
}

void dd_attribute(dd_record* r, unsigned location, unsigned stream, int64_t format,
                  int64_t offset, int64_t bytes) {
    if (r) {
        r->json["attributes"][std::to_string(location)] = {
            {"stream", stream}, {"format", Number(format)}, {"offset", Number(offset)}, {"bytes", Number(bytes)}};
    }
}

void dd_stream(dd_record* r, unsigned slot, int64_t stride, int64_t divisor, int64_t guest,
               int64_t bound) {
    if (r) {
        r->json["streams"][std::to_string(slot)] = {
            {"stride", Number(stride)}, {"divisor", Number(divisor)}, {"guest_size", Size(guest)},
            {"bound_size", Size(bound)}, {"per_instance", divisor >= 0 ? Json(divisor > 0) : Json(nullptr)}};
    }
}

void dd_stream_rate(dd_record* r, unsigned slot, int per_instance) {
    if (r) {
        r->json["streams"].at(std::to_string(slot))["per_instance"] = per_instance != 0;
    }
}

void dd_cbuf(dd_record* r, unsigned stage, unsigned bank, int64_t size, const void* data,
             size_t bytes, const char* source) {
    if (!r) {
        return;
    }
    bytes = data ? bytes : 0;
    if (size >= 0) {
        bytes = std::min<uint64_t>(bytes, static_cast<uint64_t>(size));
    }
    const auto* p = static_cast<const uint8_t*>(data);
    const size_t prefix = std::min<size_t>(bytes, 32);
    constexpr char digits[] = "0123456789abcdef";
    std::string head;
    head.reserve(prefix * 2);
    for (size_t i = 0; i < prefix; ++i) {
        head += digits[p[i] >> 4];
        head += digits[p[i] & 15];
    }
    const bool complete = size >= 0 && bytes == static_cast<uint64_t>(size);
    Json hash = nullptr;
    if (complete) {
        hash = Hex(Common::CityHash64(data ? static_cast<const char*>(data) : "", bytes));
    }
    r->json["cbufs"][Binding(stage, bank)] = {
        {"bound_size", Size(size)}, {"bytes", bytes}, {"hash", hash}, {"head", std::move(head)},
        {"source", source ? Json(source) : Json(nullptr)}, {"complete", complete}};
}

void dd_query(dd_record* r, unsigned stage, unsigned bank, int64_t offset, int64_t value) {
    if (r) {
        r->json["queries"][fmt::format("{}:{}:{}", stage, bank, offset)] = Number(value);
    }
}

void dd_query_coverage(dd_record* r, int complete) {
    if (r) {
        r->json["query_complete"] = complete != 0;
    }
}

void dd_report_address(dd_path path, uint64_t address) {
    if (address > UINT64_MAX - 3) {
        return;
    }
    auto& c = Captures()[path];
    std::scoped_lock lock(c.mutex);
    if (c.enabled && !c.finished && !c.closing) {
        c.reports.insert(address);
    }
}

void dd_report_overwrite(dd_path path, uint64_t address, uint64_t size) {
    if (!size) {
        return;
    }
    auto& c = Captures()[path];
    std::scoped_lock lock(c.mutex);
    EraseReportWords(c.reports, address, size);
}

void dd_report_copy(dd_path path, uint64_t src, uint64_t dst, uint64_t size) {
    if (size == 0 || src == dst) {
        return;
    }
    auto& c = Captures()[path];
    std::scoped_lock lock(c.mutex);
    if (c.reports.empty()) {
        return;
    }
    std::vector<uint64_t> copies;
    for (auto it = c.reports.lower_bound(src); it != c.reports.end(); ++it) {
        const uint64_t offset = *it - src;
        if (offset >= size || size - offset < 4 || dst > UINT64_MAX - 3 ||
            offset > UINT64_MAX - 3 - dst) {
            break;
        }
        copies.push_back(dst + offset);
    }
    EraseReportWords(c.reports, dst, size);
    c.reports.insert(copies.begin(), copies.end());
}

void dd_queries_for_buffer(dd_record* r, unsigned stage, unsigned bank, uint64_t address,
                           uint64_t size, const void* data, size_t bytes) {
    if (!r) {
        return;
    }
    auto& c = *r->capture;
    std::scoped_lock lock(c.mutex);
    if (r->generation != c.generation) {
        return;
    }
    for (auto it = c.reports.lower_bound(address); it != c.reports.end(); ++it) {
        const uint64_t offset = *it - address;
        if (offset >= size || size - offset < 4) {
            break;
        }
        int64_t value = DD_UNKNOWN;
        if (data && offset <= bytes && bytes - offset >= 4) {
            const auto* p = static_cast<const uint8_t*>(data) + offset;
            value = uint32_t{p[0]} | uint32_t{p[1]} << 8 | uint32_t{p[2]} << 16 |
                    uint32_t{p[3]} << 24;
        }
        dd_query(r, stage, bank, static_cast<int64_t>(offset), value);
    }
}

void dd_texture(dd_record* r, unsigned stage, unsigned binding, uint64_t handle, int64_t sampler,
                int64_t width, int64_t height, int64_t depth, int64_t format, int64_t levels,
                int64_t layers, int64_t target) {
    if (r) {
        r->json["textures"][Binding(stage, binding)] = {
            {"handle", Hex(handle)}, {"sampler", Number(sampler)}, {"width", Number(width)},
            {"height", Number(height)}, {"depth", Number(depth)}, {"format", Number(format)},
            {"levels", Number(levels)}, {"layers", Number(layers)}, {"target", Number(target)},
            {"hash", nullptr}, {"hashed_bytes", nullptr}};
    }
}

void dd_texture_bytes(dd_record* r, unsigned stage, unsigned binding, const void* data,
                      size_t bytes) {
    if (r && data && bytes && bytes <= DD_MAX_TEXTURE_HASH_BYTES) {
        auto& texture = r->json["textures"].at(Binding(stage, binding));
        texture["hash"] = Hex(Common::CityHash64(static_cast<const char*>(data), bytes));
        texture["hashed_bytes"] = bytes;
    }
}

void dd_target(dd_record* r, int slot, int64_t width, int64_t height, int64_t format) {
    if (r) {
        r->json["targets"][std::to_string(slot)] = {
            {"width", Number(width)}, {"height", Number(height)}, {"format", Number(format)}};
    }
}

void dd_state(dd_record* r, const char* name, int64_t value) {
    if (r && name) {
        r->json["state"][name] = Number(value);
    }
}

void dd_blend(dd_record* r, unsigned slot, int64_t enable, int64_t sc, int64_t dc, int64_t co,
              int64_t sa, int64_t da, int64_t ao, int64_t mask) {
    if (r) {
        r->json["blends"][std::to_string(slot)] = {
            {"enable", Number(enable)}, {"src_color", Number(sc)}, {"dst_color", Number(dc)},
            {"color_op", Number(co)}, {"src_alpha", Number(sa)}, {"dst_alpha", Number(da)},
            {"alpha_op", Number(ao)}, {"write_mask", Number(mask)}};
    }
}

void dd_viewport(dd_record* r, unsigned slot, double x, double y, double width, double height,
                 double min_depth, double max_depth) {
    if (r) {
        r->json["viewports"][std::to_string(slot)] =
            Json::array({x, y, width, height, min_depth, max_depth});
    }
}

void dd_scissor(dd_record* r, unsigned slot, int64_t x, int64_t y, int64_t width, int64_t height) {
    if (r) {
        r->json["scissors"][std::to_string(slot)] =
            Json::array({Number(x), Number(y), Number(width), Number(height)});
    }
}

namespace {
int64_t Field(const Json& object, const char* key) {
    const auto& value = object.at(key);
    return value.is_number_integer() ? value.get<int64_t>() : DD_UNKNOWN;
}

// Checks the entire last attribute element. For an incomplete index read only a
// witnessed overflow is conclusive. Instance attributes advance independently.
Json OutOfBounds(const dd_record& r, const Json& stream, unsigned slot, int64_t limit,
                 bool indices_complete) {
    const auto& d = r.draw;
    if (!d.args_known) {
        return nullptr;
    }
    if (d.count == 0 || d.instances == 0) {
        return false;
    }
    const int64_t stride = Field(stream, "stride");
    const int64_t divisor = Field(stream, "divisor");
    if (limit < 0 || stride < 0 || divisor < 0 || d.instances < 0 || d.count < 0) {
        return nullptr;
    }
    if (d.indexed && indices_complete && !r.max_index) {
        return false;
    }
    int64_t low, high;
    if (stream.at("per_instance") == true) {
        if (d.base_instance < 0) {
            return nullptr;
        }
        low = d.base_instance;
        high = low + (divisor ? (d.instances - 1) / divisor : 0);
    } else if (d.indexed) {
        if (!r.min_index || d.base_vertex == DD_UNKNOWN) {
            return nullptr;
        }
        low = d.base_vertex + *r.min_index;
        high = d.base_vertex + *r.max_index;
    } else {
        if (d.first_vertex < 0) {
            return nullptr;
        }
        low = d.first_vertex;
        high = low + d.count - 1;
    }
    if (low < 0) {
        return true;
    }
    bool seen = false;
    bool unknown = false;
    for (const auto& a : r.json.at("attributes")) {
        if (a.at("stream") != slot) {
            continue;
        }
        seen = true;
        const int64_t offset = Field(a, "offset");
        const int64_t width = Field(a, "bytes");
        if (offset < 0 || width <= 0) {
            unknown = true;
            continue;
        }
        if (offset > limit || width > limit - offset ||
            (stride && high > (limit - offset - width) / stride)) {
            return true;
        }
    }
    return seen && !unknown && (!d.indexed || indices_complete) ? Json(false) : Json(nullptr);
}
} // namespace

void dd_end(dd_record* raw) {
    std::unique_ptr<dd_record> r(raw);
    if (!r) {
        return;
    }
    const bool complete = r->draw.args_known && !r->bad_indices &&
        (!r->draw.indexed || (r->draw.count >= 0 && r->index_count == static_cast<uint64_t>(r->draw.count)));
    auto& indices = r->json["indices"];
    indices["read"] = r->index_count;
    indices["min"] = r->min_index ? Json(*r->min_index) : Json(nullptr);
    indices["max"] = r->max_index ? Json(*r->max_index) : Json(nullptr);
    indices["complete"] = complete;
    for (auto& [key, stream] : r->json["streams"].items()) {
        unsigned slot{};
        std::from_chars(key.data(), key.data() + key.size(), slot);
        stream["oob"] = OutOfBounds(*r, stream, slot, Field(stream, "guest_size"), complete);
        stream["bound_oob"] = OutOfBounds(*r, stream, slot, Field(stream, "bound_size"), complete);
    }
    auto line = r->json.dump();
    auto& c = *r->capture;
    std::scoped_lock lock(c.mutex);
    if (c.generation != r->generation || c.finished) {
        return;
    }
    auto it = c.frames.find(r->frame);
    if (it != c.frames.end()) {
        it->second.ready.emplace(r->seq, std::move(line));
        c.Drain();
    }
}
