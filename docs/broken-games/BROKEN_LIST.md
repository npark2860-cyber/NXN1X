# Games that do not work yet (2026-12-01)

One row per game and problem. When a problem is fixed, move its row to "Fixed, waiting for a check" or delete it once NPARK has confirmed it.

- **Common / Game:** whether the cause or the fix is on the path every game takes (common) or limited to one game (policy table, Ocarina gate, nso.cpp patch).
- **Since:** the first version that showed the problem, where known.

## Open

| Game (title id) | Symptom | Since | Cause (fact / guess) | Common / Game | Log or request |
|---|---|---|---|---|---|
| Catherine: Full Body (0100BC4010896000) | Black screen, 30 fps, no RED | ? | Unknown. It plays CRI USM movies (CPU decode); not occlusion (black on s3 too) | ? | logs_regress\catherine_011023.txt |
| FF XII The Zodiac Age (0100EB100AB42000) | Endless loading, 30 fps presented | first run on NXN1X (12-01); ran under SnapRyu on Adreno (NPARK), no log of that left | Unknown. Fact: 1,367 '[RED] BeginRecording re-entered' in 64 s, which nxnative also sees and found harmless; depth mode near=0 handled; not s3 (DM_VK_OCC2=0 also loads forever); emulation mode loads. nxnative plays it (Mac, iPhone) | ? | logs_regress\ff12_011920.txt |
| Bayonetta 2 (01007960049A0000) | Some objects drawn as black rectangles (dev build 01:06; fine before, per NPARK) | dev build after 2.5.1? | Unknown. Fact: no samples-passed reports (s3 not involved); one '[RED] unsupported NVN resolve format or sample counts' (an MSAA resolve skipped: old rule, in 2.0 too); 200 '[alias] stale read': 1280x720 D24S8 sampled after 1280x720 RGBA8 rendered over its memory | ? | logs_regressayo2_012915.txt |
| FF Resonance (0100B8A026F14000) | Some draws skipped: colour slot 1 holds the D24S8 depth image ("Eden graphics pipeline not made") | after 2.1 | Fact: 0 in the 2.0 and 2.1 logs, 46 in 2.5.1. Cause unknown | common | logs_regress\resonance_003346.txt |
| Splatoon Raiders (0400380020056000) | Cutscene: fog and silhouettes only, scene colour empty | - | Guess: R11G11B10F scene colour read from a host image nothing rendered into (328 "stale read pair" lines, dynamic resolution) | common | docs\splatraiders\ASTRA_SPLATRAIDERS_BLACK_REQUEST.md |
| Orbitals Deluxe Edition (040032B023CA4000) | NVN mode freezes at the Unreal logo; emulation mode runs | - | Unknown; an NVN-side wait suspected | ? | docs\orbitals\ASTRA_ORBITALS_HANG_REQUEST.md |
| Super Mario Odyssey (0100000000010000) | In-game help (OfflineWeb applet) screen freezes | - | Unknown; the applet presents nothing | common | logs_regress\odyssey_0022.txt |
| Welcome Tour (Switch 2) | NVN mode aborts at Start | - | NVN2 ray tracing API not implemented | common | memory: welcome-tour |
| OoT (0400486024DEC000) | Sheath/shield trail when moving sideways | - | Unknown; sent to Astra | Game | docs\actor-port\ASTRA_SHEATH_REQUEST.md |
| Yoshi (0400245021D2C000) | Force-closed about 52 s in, as a movie starts | build 12-05 09:05 (dev) | Fact: the last lines are the first h264 frame decoded (d3d11va) and imported as NVN image 0x9 (1920x1080 RGBA8 block-linear), then 'Unmapped InvalidateNCE for 4096 bytes @ 0x0' as the last line; no crash dump line. Cause unknown | ? | logs_regress\yoshi_0915_crash.txt |
| Yoshi (0400245021D2C000) | NVN mode 25-50 fps; the same scene is fast in some runs and slow in others | 12-06 dev (hybrid pool mode, uncommitted) | Fact: in the slow state Yoshi's own draws (shadow e9e56fa1, depth d23f6282, e1279d2d, 9e077214, 1c4f3f3c) take 4-8 ms per 16 draws vs 0.12-0.15 ms for identical work in fast frames; other draws only ~2x slower. Ruled out: skipped draws, imported vertex/index/uniform reads, GPU clocks, memory budget, disk cache, diagnostics. Cause unknown; paused 12-06 | Game (policy) | logs_regress\0400245021D2C000_nvnProbe_005439.txt |
| Resort | Shadows too dark | from the start | Unknown | ? | logs_resort\ |
| Mario Kart World | Shadow tremble | - | Unknown | ? | memory: mario-kart-world |

## Fixed, waiting for a check

| Game | Problem | Fix (build) | Common / Game | To check |
|---|---|---|---|---|
| FF Resonance | Broken picture and stutter since 2.1 | occs3all1201: s3 occlusion for every title | common | NPARK: Resonance normal on s3 (01:05). Regression list still to run |
| FF Resonance | FATAL "host-lent control blocks reached 256 MB" | ctlreclaim1201 | common | confirmed 00:49 |
| Pokemon Legends Arceus (01001F5010DFA000) | Crash at ~17 s since 2.5.1 | s55fit1201 | common | confirmed 01:02; Tennis confirmed |
| Super Mario Odyssey | Crash (null controller) when the help applet opens | npadnull1201 | common | not run yet |

## Regression list for common changes

Run each with RUN_REGRESS.cmd, a few minutes from boot: DK Bananza, Bayonetta 3, Xenoblade 3, Age of Imprisonment, Ocarina of Time, Mario Tennis Fever, plus games with no policy entry: FF Resonance, Pokemon Legends Arceus, Super Mario Odyssey, Catherine.
