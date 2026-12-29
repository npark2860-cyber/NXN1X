<p align="center"><img src="docs/images/nxn1x.png" alt="NXN1X" width="200"></p>

# NXN1X 3.0.1

[Windows ARM64 다운로드](https://github.com/npark2860-cyber/NXN1X/releases/tag/v3.0.1)

Windows ARM64용 Nintendo Switch / Switch 2 에뮬레이터입니다. NVIDIA N1X(RTX Spark) 노트북에서 게임을 네이티브 코드 실행(NCE)과 NVN 호스트 레이어로 돌립니다.

*English below.*

## 무엇인가

- **뼈대: SnapRYU 2.0.** NXN1X 2.5는 SnapRYU 2.0을 뼈대로 만들었습니다. SnapRYU 2.0은 이름만 남았고 Ryujinx 기반이 아닙니다. 다만 대상 기기가 다르고(SnapRYU: Snapdragon X Elite / Adreno, NXN1X: NVIDIA N1X), NCE 실행 경로(명령 처리, x18/FPCR, 패처)는 NXN1X가 따로 고친 별개 구현입니다.
- **에뮬레이터 코어: Eden**(yuzu 계열). 게임 로더, HLE 서비스, 셰이더 변환기, Vulkan 렌더러가 여기서 왔습니다.
- **NVN 호스트 레이어**는 nxnative에서 파생했습니다. 기종별 [NVN 모듈](modules/)이 게임의 그래픽 호출을 Windows Vulkan으로 재생합니다.

## 왜 N1X용인가

NVIDIA N1X(RTX Spark) 노트북은 Windows ARM64에 NVIDIA GPU를 단 새 조합입니다. 기존 에뮬레이터는 이 기기에서 잘 맞지 않습니다.

- x64용 에뮬레이터는 Windows의 x64 에뮬레이션 계층 위에서 돌아 느립니다.
- ARM64용 작업은 대부분 Snapdragon/Adreno(Turnip 드라이버) 기준이라, N1X의 NVIDIA 드라이버와 코드 경로가 맞지 않습니다.
- N1X에서만 드러나는 문제도 있습니다. 예: 외부에서 가져온(imported) 메모리에서 정점을 읽으면 매우 느림(정점 미러로 해결), P코어/E코어가 섞인 CPU, Adreno 기준으로 잡혀 있던 기본값들.

NXN1X는 이 기기를 기준으로 NCE(게임 ARM64 코드를 직접 실행)와 NVN 호스트 레이어(게임의 그래픽 호출을 NVIDIA Vulkan으로 재생), DLSS를 맞춘 에뮬레이터입니다.

## 주요 기능

| 영역 | 내용 |
|---|---|
| CPU | Windows NCE: 게임 ARM64 코드를 직접 실행. x18·FPCR 처리, 패처, 크래시 링 |
| GPU | NVN 호스트 레이어 → Vulkan 리플레이, Eden 파이프라인. Switch 2(NVN2)의 Ampere 셰이더를 Maxwell IR로 낮춰 변환 |
| 업스케일 | NVIDIA DLSS SR (Streamline), 게임의 NVN2 DLSS 호출을 실제 DLSS로 처리 |
| 뉴럴 렌더링 | NVIDIA DLSS 5 (3D-Guided Neural Rendering, NGX Feature 18; `Shift+F7` 실행 중 토글, 3D Depth/MV + Synthetic Feeder 폴백) |
| 프레임 생성 | DLSS-G, 광학 보간(F10으로 실행 중 토글) |
| 게임 파일 | NUP(SPEC v1), NSP/XCI/NCA, 덤프 폴더(`exefs/` + `romfs/`), 폴더 → NUP 변환기 [`make_nup.py`](modules/nvn_sw2/scripts/make_nup.py) |
| 기본 해상도 | Switch 2 게임은 1x (게임별 설정이 우선) |

## 3.0 설정 안내

설정 창에서 **Switch 1** 또는 **Switch 2**를 선택하면 해당 기종에서 쓸 수 있는 옵션이 표시됩니다. 공통값은 두 기종이 공유합니다. 게임 하나에만 다른 값을 적용하려면 게임 속성에서 전역 설정 상속을 해제하세요.

- **화면 · 성능**에서 해상도와 프레임 목표를 확인합니다. Switch 1의 내부 렌더링 배율과 Switch 2의 독 모드 그래픽 비율은 별개입니다.
- **키 · 컨트롤러**에서 플레이어별 장치와 버튼을 지정합니다. **마우스**에서 포인터와 우스틱 패닝을 선택합니다.
- **화면 · 성능**에서 DLSS-G 출력 목표를 60 FPS로 지정하면 보간이 준비됐을 때 원본을 30 FPS로 제한합니다. 실제 프레임 수는 장면과 기기 부하에 따라 달라집니다.

## 게임 상태 (2026-11-22)

자세한 내용과 알려진 문제는 [기술 문서](docs/NXN1X_2.0_TECHNICAL.md) 5장과 8장에 있습니다.

- **Fire Emblem Fortune's Weave**: 부팅·진행 가능. 튜토리얼 광장이 실기보다 어두움. 프레임 생성을 켠 채 시작하면 device lost(끄고 시작하면 정상).
- **Xenoblade Chronicles DE / 2 (Switch 2 Edition)**: 타이틀·인트로 영상 정상(DLSS 범위 수정).
- **Zelda: Ocarina of Time (Switch 2)**, **Donkey Kong Bananza**, **Mario Kart World**, **Hyrule Warriors: AoI**: 기술 문서 참고.

## 빌드

저장소 루트에서 [빌드 스크립트](tools/build_nx2.py)를 실행합니다. Python 3, MSYS2 clangarm64, CMake, Ninja와 로컬 의존성 캐시(`tools/cpm/`, `build/sl-sdk/`)가 필요합니다. 처음 구성할 때는 `all`, 이후 증분 빌드에는 `build`를 사용합니다.

```powershell
$env:PATH="C:\msys64\clangarm64\bin;C:\msys64\usr\bin;$env:PATH"
python -B tools/build_nx2.py all --jobs 4 --targets yuzu
```

결과: `build\release\bin\NXN1X.exe`. 설정과 로그는 `%APPDATA%\NXN1X\` (로그: `log\nxn1x_log.txt`).

## 코드 위치

[NXN1X 진입점](source/src/yuzu/main.cpp)에서 시작합니다. 게임이 NVN을 사용하면 [NVN 초기화](source/src/core/nvn/nvn_layer.cpp)에서 기종을 확인하고 [`SelectAndLoad`](source/src/nvn_host/nvn_backend_loader.cpp)가 해당 DLL을 선택합니다. 실행 파일은 하나입니다.

| 찾는 기능 | 기준 위치 |
|---|---|
| 전역 설정 · 게임 속성 · 화면 구성 | [전역](source/src/yuzu/configuration/configure_dialog.cpp) · [게임별](source/src/yuzu/configuration/configure_per_game.cpp) · [화면](source/src/yuzu/configuration/settings_view.cpp) |
| 기종별 정책과 빌드 산출물 | [부팅 정책](source/src/core/platform_policy/) · [모듈 목록](config/core_manifest.json) |
| Switch 1 NVN | [nvn_sw1/dm](modules/nvn_sw1/dm/) → `nxn1x_nvn_sw1.dll` |
| Switch 2 NVN · Ampere 번역 | [nvn_sw2/dm](modules/nvn_sw2/dm/) → `nxn1x_nvn_sw2.dll` · [Ampere](source/src/shader_recompiler/frontend/ampere/) |
| 빌드 · 분리 검증 | [빌드](tools/build_nx2.py) · [검사 도구](tools/architecture/) · [회귀 테스트](tests/architecture/) |
| 그래픽 진단 | [DLSS Map](tools/Run-DlssMap.ps1) · [DrawDiff](tools/Run-DrawDiff.ps1) · [실행과 로그 수집](tools/TraceCapture.ps1) |

두 모듈에서 이름이 같은 파일은 각 기종이 독립적으로 사용합니다. 수정할 때는 대상 기종의 폴더를 먼저 확인하세요.

## 문서

- [3.0.1 핫픽스 (2026-12-30)](docs/RELEASE_2026-12-30_3.0.1.md) — 계정과 세이브 보호, 업데이트 인식, 종료 오류 수정
- [3.0 변경 사항 (2026-12-29)](docs/RELEASE_2026-12-29_3.0.md) — 기종별 설정, 키와 마우스 입력, 보간 목표, 야생의 숨결 Switch 2판 지원

- [Windows 실험 스위치 표](docs/EXPERIMENT_SWITCHES_WINDOWS.md)
- [Windows 코드 정리 내역과 검증 결과](docs/PLATFORM_CLEANUP_2026-11-27.md)
- [NXN1X 2.0 기술 문서 (한국어)](docs/NXN1X_2.0_TECHNICAL.md) / [English](docs/NXN1X_2.0_TECHNICAL_EN.md)
- [2.0 변경 사항 (2026-11-22)](docs/RELEASE_2026-11-22.md)
- [2.1 변경 사항 (2026-11-24)](docs/RELEASE_2026-11-24.md): 오카리나 흰 번쩍임(ubosnap), 조명·그림자 떨림(expage), 오프닝·플레이 버벅임(eventfd)
- [2.5 변경 사항 (2026-11-29)](docs/RELEASE_2026-11-29.md): 오카리나 조명, 2X 30→60 DLSS-G 보간(제노블레이드 3, 젤다 왕국의 눈물, 베요네타 3), 제노블레이드 3 2X 벽, 마리오 파티 잼버리 무비, F10 보간
- [2.5.1 핫픽스 (2026-11-29)](docs/RELEASE_2026-11-29_2.5.1.md): Switch 2 마우스 모드(레드 데드 리뎀션 조준), 마리오 테니스 피버 벽, 대재앙의 시대 2X 가로줄
- [2.6 변경 사항 (2026-12-02)](docs/RELEASE_2026-12-02_2.6.md): Switch 1/2 NVN 백엔드 DLL 분리, 파이어 엠블렘 만자천홍 60 FPS, 마리오 원더 S2 지연 acquire, Switch 1 호환성 및 정상 종료 개선
- [2.6.1 변경 사항 (2026-12-03)](docs/RELEASE_2026-12-03_2.6.1.md): 메트로이드 프라임 4 텍스처·타이틀 무비·폴더 실행, 오카리나 S2 DLSS 카메라 컷과 링크 칼집·팔다리 모션
- [2.7 변경 사항 (2026-12-07)](docs/RELEASE_2026-12-07_2.7.md): NVIDIA DLSS 5 뉴럴 렌더링, 요시와 신비한 책·커비 에어 라이더스·커비 디스커버리 S2 수정, Ampere LDG predicate 보존, NXN1X Go SDR 전환 및 명칭 정리
- [2.8 변경 사항 (2026-12-22)](docs/RELEASE_2026-12-22_2.8.md) — Ampere 직접 번역, 동키콩 바난자 DLSS SR, 마리오 카트 월드 모션 및 종료 오류 수정
- 설계 문서: [`design/`](design/)

## 라이선스

GPL-3.0-or-later. 부분별 라이선스는 [NOTICE.md](NOTICE.md)를 보세요. Nintendo 키·펌웨어·게임 파일은 포함하지 않으며 배포하지 않습니다. 직접 합법적으로 덤프한 파일을 사용하세요.

---

<p align="center"><img src="docs/images/nxn1x.png" alt="NXN1X" width="200"></p>

# NXN1X 3.0.1 (English)

[Download for Windows ARM64](https://github.com/npark2860-cyber/NXN1X/releases/tag/v3.0.1)

A Nintendo Switch / Switch 2 emulator for Windows ARM64. It runs games on an NVIDIA N1X (RTX Spark) laptop with native code execution (NCE) and an NVN host layer.

## What it is

- **Skeleton: SnapRYU 2.0.** NXN1X 2.5 is built on the SnapRYU 2.0 skeleton. SnapRYU 2.0 keeps only the name and is not Ryujinx-based. The target device differs (SnapRYU: Snapdragon X Elite / Adreno; NXN1X: NVIDIA N1X), and the NCE execution path (instruction handling, x18/FPCR, patcher) is NXN1X's own separate implementation.
- **Emulator core: Eden** (yuzu lineage): loaders, HLE services, shader recompiler, Vulkan renderer.
- **NVN host layer** derives from nxnative. The [NVN modules](modules/) replay the game's graphics calls on Windows Vulkan.

## Why N1X

NVIDIA N1X (RTX Spark) laptops are a new combination: Windows ARM64 with an NVIDIA GPU. Existing emulators do not fit them well.

- x64 emulators run through Windows' x64 emulation layer and are slow.
- Most ARM64 work targets Snapdragon/Adreno (the Turnip driver), so its drivers and code paths do not match the N1X's NVIDIA driver.
- Some problems show up only on the N1X: vertex reads from imported memory are very slow (fixed with a vertex mirror), the CPU mixes P-cores and E-cores, and defaults were tuned for Adreno.

NXN1X is built around this device: NCE (game ARM64 code runs directly), an NVN host layer (the game's graphics calls replayed on NVIDIA Vulkan), and DLSS.

## Features

| Area | What |
|---|---|
| CPU | Windows NCE: game ARM64 code runs natively; x18 / FPCR handling, patcher, crash ring |
| GPU | NVN host layer → Vulkan replay with Eden pipelines; Switch 2 (NVN2) Ampere shaders lowered to Maxwell IR |
| Upscaling | NVIDIA DLSS SR through Streamline; the game's NVN2 DLSS calls run real DLSS |
| Neural rendering | NVIDIA DLSS 5 (3D-Guided Neural Rendering, NGX Feature 18; `Shift+F7` live toggle, 3D Depth/MV + Synthetic Feeder fallback) |
| Frame generation | DLSS-G and optical interpolation (F10 toggles it while running) |
| Game files | NUP (SPEC v1), NSP/XCI/NCA, dump folders (`exefs/` + `romfs/`), folder → NUP packer [`make_nup.py`](modules/nvn_sw2/scripts/make_nup.py) |
| Default resolution | Switch 2 games at 1x (a per-game setting wins) |

## Settings in 3.0

Select **Switch 1** or **Switch 2** in Settings to see the options available for each system. Global values are shared. To override a setting for one game, open its properties and turn off inheritance for that setting.

- **Display & performance** shows resolution and frame rate targets. Switch 1 internal rendering scale and Switch 2 docked graphics scale are separate controls.
- **Keys & controllers** lets you assign devices and buttons per player. Choose pointer or right-stick panning under **Mouse**.
- In **Display & performance**, a 60 FPS DLSS-G target caps the source at 30 FPS once generation is ready. Actual frame rates depend on the scene and device load.

## Game status (2026-11-22)

See sections 5 and 8 of the [technical document](docs/NXN1X_2.0_TECHNICAL_EN.md).

- **Fire Emblem Fortune's Weave**: boots and plays. The tutorial square is darker than on the console. Starting with frame generation on loses the device (fine when started with it off).
- **Xenoblade Chronicles DE / 2 (Switch 2 Edition)**: title and intro movies correct (DLSS range fix).
- **Zelda: Ocarina of Time (Switch 2)**, **Donkey Kong Bananza**, **Mario Kart World**, **Hyrule Warriors: AoI**: see the technical document.

## Build

Run the [build script](tools/build_nx2.py) from the repository root. It requires Python 3, MSYS2 clangarm64, CMake, Ninja and local dependencies in `tools/cpm/` and `build/sl-sdk/`. Use `all` for initial configuration and compilation, then `build` for incremental builds.

```powershell
$env:PATH="C:\msys64\clangarm64\bin;C:\msys64\usr\bin;$env:PATH"
python -B tools/build_nx2.py all --jobs 4 --targets yuzu
```

Output: `build\release\bin\NXN1X.exe`. Settings and logs: `%APPDATA%\NXN1X\` (log: `log\nxn1x_log.txt`).

## Code map

The [Qt entry point](source/src/yuzu/main.cpp) starts the application. For NVN games, [NVN initialization](source/src/core/nvn/nvn_layer.cpp) passes the platform to [`SelectAndLoad`](source/src/nvn_host/nvn_backend_loader.cpp), which loads the corresponding DLL. The [manifest](config/core_manifest.json) lists the executable and both modules.

| Area | Location |
|---|---|
| Settings | [Global](source/src/yuzu/configuration/configure_dialog.cpp) · [Per game](source/src/yuzu/configuration/configure_per_game.cpp) · [Layout](source/src/yuzu/configuration/settings_view.cpp) |
| Platform selection | [Boot policies](source/src/core/platform_policy/) |
| Switch 1 NVN | [nvn_sw1/dm](modules/nvn_sw1/dm/) → `nxn1x_nvn_sw1.dll` |
| Switch 2 NVN and Ampere | [nvn_sw2/dm](modules/nvn_sw2/dm/) → `nxn1x_nvn_sw2.dll` · [Ampere](source/src/shader_recompiler/frontend/ampere/) |
| Build and isolation checks | [Build script](tools/build_nx2.py) · [Checks](tools/architecture/) · [Tests](tests/architecture/) |
| Graphics diagnostics | [DLSS Map](tools/Run-DlssMap.ps1) · [DrawDiff](tools/Run-DrawDiff.ps1) · [Process and log handling](tools/TraceCapture.ps1) |

The two modules maintain their own implementations. Check the target platform before editing files with matching names.

## Documents

- [3.0.1 hotfix (2026-12-30)](docs/RELEASE_2026-12-30_3.0.1.md) — Account and save protection, update detection and shutdown fixes
- [3.0 changes (2026-12-29)](docs/RELEASE_2026-12-29_3.0.md) — Settings by system, keyboard and mouse input, frame targets and Breath of the Wild Switch 2 support

- [Windows experiment switches (Korean)](docs/EXPERIMENT_SWITCHES_WINDOWS.md)
- [Windows cleanup and verification (Korean)](docs/PLATFORM_CLEANUP_2026-11-27.md)
- [NXN1X 2.0 technical document (English)](docs/NXN1X_2.0_TECHNICAL_EN.md) / [한국어](docs/NXN1X_2.0_TECHNICAL.md)
- [2.0 changes (2026-11-22)](docs/RELEASE_2026-11-22.md)
- [2.1 changes (2026-11-24)](docs/RELEASE_2026-11-24.md): Ocarina white flash (ubosnap), lighting and shadow trembling (expage), opening and play stutter (eventfd)
- [2.5 changes (2026-11-29)](docs/RELEASE_2026-11-29.md): Ocarina lighting, 2X 30-to-60 DLSS-G frame generation (Xenoblade 3, Tears of the Kingdom, Bayonetta 3), Xenoblade 3 2X walls, Mario Party Jamboree movie, F10 frame generation
- [2.5.1 hotfix (2026-11-29)](docs/RELEASE_2026-11-29_2.5.1.md): Switch 2 mouse mode (Red Dead Redemption aiming), Mario Tennis Fever walls, Age of Calamity 2X lines
- [2.6 changes (2026-12-02)](docs/RELEASE_2026-12-02_2.6.md): modular Switch 1/2 NVN backend DLLs, Fire Emblem Fortune's Weave 60 FPS patch, Mario Wonder S2 deferred acquire, Switch 1 fixes and clean shutdown
- [2.6.1 changes (2026-12-03)](docs/RELEASE_2026-12-03_2.6.1.md): Metroid Prime 4 textures, title movie and folder boot, Ocarina S2 DLSS camera cuts and Link's sheath/limb motion
- [2.7 changes (2026-12-07)](docs/RELEASE_2026-12-07_2.7.md): NVIDIA DLSS 5 Neural Rendering, Yoshi and the Mysterious Book / Kirby Air Riders / Kirby Forgotten Land S2 fixes, Ampere LDG load predicates, NXN1X Go SDR fallback and naming cleanup
- [2.8 changes (2026-12-22)](docs/RELEASE_2026-12-22_2.8.md) — Direct Ampere translation, Donkey Kong Bananza DLSS SR, Mario Kart World motion and shutdown fixes
- Design documents: [`design/`](design/)

## License

GPL-3.0-or-later. Per-component licenses are in [NOTICE.md](NOTICE.md). No Nintendo keys, firmware or game files are included or distributed; use your own legally obtained dumps.
