# AGENTS.md — NXN1X Single-Executable Modular Architecture Contract

```text
ARCHITECTURE CONTRACT — NXN1X

1. Single Executable, Pluggable Generation Modules:
   NXN1X builds as a single `NXN1X.exe` hosting two isolated NVN/GPU-memory/replay
   backend DLLs (`nxn1x_nvn_sw1.dll` from `modules/nvn_sw1/dm`, `nxn1x_nvn_sw2.dll`
   from `modules/nvn_sw2/dm`) plus explicit `PlatformPolicy` rules in `source/src/`.
2. Preserve the verified Switch 2 backend baseline (`modules/nvn_sw2/dm`, SHA `054bb87`).
   Do not modify, add, or delete files inside `modules/nvn_sw2/dm` during Switch 1 work.
3. Never cross-include headers, `.inc` files, or sources between `modules/nvn_sw1/`
   and `modules/nvn_sw2/`. Only the active title's backend DLL may be loaded at runtime.
4. Preserve NCE direct execution and existing VEH/memory fault contracts.
   Do not add blocking locks or heap allocations inside VEH fault hooks.
5. Switch 1 (`modules/nvn_sw1/dm`, `NXN1X 2.5` `68d5e99` baseline) treats 2X scaling
   as a core baseline feature. Preserve 2X and DLSS-G behavior during Switch 1 work.
6. Separate Switch 1 and Switch 2 pipeline disk cache filenames so Switch 1 changes
   never invalidate or pollute Switch 2 caches.
7. Do not disable checks or regenerate `baselines/nvn_sw2_files.sha256` to mask drift.
8. Verify `G0` (freeze & module boundary checks), `G1` (build of `NXN1X.exe`,
   `nxn1x_nvn_sw1.dll`, `nxn1x_nvn_sw2.dll`), and `G2` (unit & symbol binding tests)
   before completion. Keep hardware validation `PENDING` until tested on RTX SPARK.
```
