// SPDX-FileCopyrightText: Copyright 2026 Eden Emulator Project
// SPDX-License-Identifier: GPL-3.0-or-later

#include <chrono>
#include <cstring>
#include <thread>
#include <vector>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <wlanapi.h>
#ifdef _MSC_VER
#pragma comment(lib, "wlanapi.lib")
#endif
#elif defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/time.h>
#include <sys/socket.h>
#include <net/if.h>
#include <net/ethernet.h>
#include <net80211/ieee80211_ioctl.h>
#endif

#include "common/logging.h"
#include "core/internal_network/network_interface.h"
#include "core/internal_network/wifi_scanner.h"

using namespace std::chrono_literals;

namespace Network {
#ifdef _WIN32
static u8 QualityToPercent(DWORD q) {
    return u8(q);
}

std::vector<Network::ScanData> ScanWifiNetworks(std::chrono::milliseconds deadline) {
    std::vector<Network::ScanData> out;

    HANDLE hClient{};
    DWORD ver{};
    if (WlanOpenHandle(2, nullptr, &ver, &hClient) != ERROR_SUCCESS)
        return out;

    PWLAN_INTERFACE_INFO_LIST ifs{};
    if (WlanEnumInterfaces(hClient, nullptr, &ifs) != ERROR_SUCCESS || ifs->dwNumberOfItems == 0) {
        WlanCloseHandle(hClient, nullptr);
        return out;
    }

    // fire a scan on every adapter
    for (DWORD i = 0; i < ifs->dwNumberOfItems; ++i)
        WlanScan(hClient, &ifs->InterfaceInfo[i].InterfaceGuid, nullptr, nullptr, nullptr);

    const auto start = std::chrono::steady_clock::now();
    bool have = false;

    while (!have && std::chrono::steady_clock::now() - start < deadline) {
        std::this_thread::sleep_for(100ms);
        out.clear();

        for (DWORD i = 0; i < ifs->dwNumberOfItems; ++i) {
            PWLAN_AVAILABLE_NETWORK_LIST list{};
            if (WlanGetAvailableNetworkList(hClient, &ifs->InterfaceInfo[i].InterfaceGuid,
                                            WLAN_AVAILABLE_NETWORK_INCLUDE_ALL_ADHOC_PROFILES,
                                            nullptr, &list) != ERROR_SUCCESS)
                continue;

            for (DWORD n = 0; n < list->dwNumberOfItems; ++n) {
                const auto& nw = list->Network[n];
                Network::ScanData sd{};
                sd.ssid_len = static_cast<u8>(nw.dot11Ssid.uSSIDLength);
                std::memcpy(sd.ssid, nw.dot11Ssid.ucSSID, sd.ssid_len);
                sd.quality = QualityToPercent(nw.wlanSignalQuality);
                if (nw.bNetworkConnectable)
                    sd.flags |= 1;
                if (nw.bSecurityEnabled)
                    sd.flags |= 2;
                out.emplace_back(sd);

                char tmp[0x22]{};
                std::memcpy(tmp, sd.ssid, sd.ssid_len);
                LOG_INFO(Network, "[WifiScan] +%u \"%s\" quality=%u flags=0x%X", sd.ssid_len, tmp,
                         sd.quality, sd.flags);
            }
            WlanFreeMemory(list);
        }
        have = !out.empty();
    }

    WlanFreeMemory(ifs);
    WlanCloseHandle(hClient, nullptr);
    return out;
}
#elif defined(__FreeBSD__)
std::vector<Network::ScanData> ScanWifiNetworks(std::chrono::milliseconds deadline) {
    return {}; // disabled, pretend no results
}
#else
std::vector<Network::ScanData> ScanWifiNetworks(std::chrono::milliseconds deadline) {
    return {}; // disabled, pretend no results
}
#endif

} // namespace Network
