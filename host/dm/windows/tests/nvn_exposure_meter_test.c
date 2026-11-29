#include "../nvn_exposure_meter.h"
#include <assert.h>

int main(void) {
    uint64_t deadline = 1;
    assert(nvn_meter_config(NULL, NULL, NULL, NULL, &deadline) == (NVN_METER_FIX | NVN_METER_HOLD));
    assert(deadline == 0);
    assert(!nvn_meter_config("0", "1", NULL, "0", &deadline));
    assert(nvn_meter_config("1", "0", NULL, "0", &deadline) == NVN_METER_FIX);
    assert(nvn_meter_config("0", "0", "1", "300", &deadline) == (NVN_METER_TRACE | NVN_METER_WAIT));
    assert(deadline == 300000);
    assert(nvn_meter_config(NULL, NULL, NULL, "4000", &deadline) ==
           (NVN_METER_FIX | NVN_METER_HOLD | NVN_METER_WAIT));
    assert(deadline == 4000000);

    const char *const invalid[] = {"", "0", "4001", "300us", "-4294967295", "429496729600", " 300"};
    for (unsigned i = 0; i < sizeof invalid / sizeof *invalid; ++i) {
        assert(nvn_meter_config("0", NULL, NULL, invalid[i], &deadline) == 0);
        assert(deadline == 0);
    }

    assert(nvn_meter_shader(UINT64_C(0x6e28359aa3558f61)) == 1);
    assert(nvn_meter_shader(UINT64_C(0x77c4bfc0d562c310)) == 2);
    assert(!nvn_meter_shader(UINT64_C(0x6e28359aa3558f60)));
    assert(nvn_meter_extent(0x1000, 0x1040, 0x1040, 4));
    assert(!nvn_meter_extent(0x1000, 0x00c0, 0x00c0, 4));
    assert(!nvn_meter_extent(0x1000, 0x1040, 0x103c, 4));
    assert(!nvn_meter_extent(0x1001, 0x1040, 0x1040, 4));
    assert(!nvn_meter_extent(0x1000, 0x1040, 0x1040, 2));
    assert(nvn_meter_recent(UINT64_MAX, UINT64_MAX - 1));
    assert(!nvn_meter_recent(UINT64_MAX, UINT64_MAX - 2));
    assert(!nvn_meter_recent(0, UINT64_MAX));
    return 0;
}
