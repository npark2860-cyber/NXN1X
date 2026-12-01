// Link with nvnh_policy.c (or its release object) to check the runtime title gate.
#include "../../nxn1x/nvnh_policy.h"
#include <stdio.h>
#include <stdlib.h>

int dm_sdk_ounce(void) { return 0; }
void dm_log_line(const char *fmt, ...) { (void)fmt; }

static int expect_option(nvnh_opt_t option, int expected) {
    const int actual = nvnh_opt(option);
    if (actual == expected) return 0;
    fprintf(stderr, "Title %016llx, channel %d, %s: expected %d, got %d\n",
            (unsigned long long)nvnh_title_id(), nvnh_channel(), nvnh_opt_name(option), expected, actual);
    return 1;
}

int main(void) {
    const uint64_t oot = UINT64_C(0x0400486024DEC000);
    const uint64_t other[] = {
        UINT64_C(0x0400D4201C6EA000), UINT64_C(0x040000B0196AA000),
        UINT64_C(0x01007EF00011E000), UINT64_C(0x0400000000000000), 0,
    };
    const char *option = "NXN1X_OOT_OCC_UNKNOWN_VISIBLE";
    int failed = 0;
    if (_putenv_s(option, "")) return 1;
    if (_putenv_s("NXN1X_OOT_JOIN_REPLAY_PRESENT", "")) return 1;
    nvnh_policy_select(oot, NVNH_CH_AUTO);
    failed |= expect_option(NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 1);
    failed |= expect_option(NVNH_OPT_OOT_EAGER_POOLS, 1);
    failed |= expect_option(NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, 1);
    if (_putenv_s(option, "0")) return 1;
    nvnh_policy_refresh_env();
    failed |= expect_option(NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 0);
    failed |= expect_option(NVNH_OPT_OOT_EAGER_POOLS, 1);
    if (_putenv_s(option, "1")) return 1;
    if (_putenv_s("NXN1X_OOT_JOIN_REPLAY_PRESENT", "1")) return 1;
    nvnh_policy_select(oot, NVNH_CH_SWITCH1);
    failed |= expect_option(NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 0);
    failed |= expect_option(NVNH_OPT_OOT_EAGER_POOLS, 0);
    failed |= expect_option(NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, 0);
    for (unsigned i = 0; i < sizeof other / sizeof *other; i++) {
        nvnh_policy_select(other[i], NVNH_CH_SWITCH2);
        nvnh_set_opt(NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 1);
        nvnh_set_opt(NVNH_OPT_OOT_EAGER_POOLS, 1);
        failed |= expect_option(NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 0);
        failed |= expect_option(NVNH_OPT_OOT_EAGER_POOLS, 0);
        failed |= expect_option(NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, 0);
    }
    nvnh_policy_select(oot, NVNH_CH_SWITCH2);
    failed |= expect_option(NVNH_OPT_OOT_OCC_UNKNOWN_VISIBLE, 1);
    failed |= expect_option(NVNH_OPT_OOT_EAGER_POOLS, 1);
    failed |= expect_option(NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, 1);
    if (_putenv_s("NXN1X_OOT_JOIN_REPLAY_PRESENT", "0")) return 1;
    nvnh_policy_refresh_env();
    failed |= expect_option(NVNH_OPT_OOT_JOIN_REPLAY_PRESENT, 0);
    failed |= expect_option(NVNH_OPT_OOT_EAGER_POOLS, 1);
    return failed;
}
