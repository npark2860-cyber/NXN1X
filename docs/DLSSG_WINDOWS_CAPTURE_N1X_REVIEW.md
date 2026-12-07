# N1X에서 Windows 캡처로 DLSS-G 보간 프레임을 읽을 수 있는가

실측 2026-12-04 KST · 보고 2026-12-05 KST · NXN1X `public-2.5` · 기준 HEAD `51807b3f2926`

## 판정

**N1X에서 기존 Streamline과 Windows Graphics Capture(WGC)만으로 DLSS-G가 만든 중간 프레임의 픽셀을 읽었다.** 일반 창은 Vulkan FIFO에서, Go 전용 모드는 게임 창에 DWM cloak를 먼저 적용하고 Present를 계속한 조건에서 확인했다. 측정에는 두 모드의 창·표시 동작을 재현한 독립 ARM64 검사기와 NXN1X 배포 DLL을 사용했다. 현재 제품의 Go 송신 입력은 보간 앞에 있다.

| 대상 | 판정 | 확인한 조건 |
| --- | --- | --- |
| 일반 모드 | **PASS** | 화면에 표시한 일반 창, Vulkan FIFO, 게임 HWND를 대상으로 한 WGC에서 SDR·HDR 모두 연속한 두 원본 사이의 중간 위치에서 이동 막대를 확인했다. |
| Go 전용 모드에서 PC에 게임 그림을 표시하지 않는 구성 | **PASS** | 처음부터 게임 HWND에 DWM cloak를 적용하고 논리적 표시 상태와 Vulkan Present를 유지했다. 같은 프로세스의 별도 조작 창이 포커스를 가진 상태에서 게임 HWND의 WGC로 SDR·HDR 보간 프레임을 읽었다. |
| 처음부터 `ShowWindow`로 표시하지 않은 게임 HWND | **FAIL** | Present 96회가 성공하고 Streamline이 192장의 표시를 보고했지만 `CreateForWindow`가 `0x80070057`을 반환했다. 캡처 프레임은 0장이었다. |
| 현재 제품 경로 및 Android 송신 | **NOT RUN** | 실측은 합성 원본 → 배포본 Streamline → Windows 캡처의 픽셀 판독까지다. NXN1X 실게임과 폰까지의 연속 경로는 별도 검증 대상이다. |

## 일반 모드와 Go 전용 모드의 10초 실측

각 시험에서 워밍업 후 원본 300장을 약 30 fps로 Present했다. `SDK 표시`는 `slDLSSGGetState`가 보고한 장수의 합이다. 원본·중간은 **Windows가 전달한 순서대로 픽셀을 분류한 장수**다. `원본→중간→원본`은 중간 위치가 양옆의 서로 다른 원본 사이에 있는 것을 세 장 연속으로 확인한 구간 수다.

| 창과 출력 | Present | SDK 표시 | 캡처 원본 | 캡처 중간 | 원본→중간→원본 | 시각은 같고 픽셀이 바뀐 횟수 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 일반 창 · FIFO · SDR | 300 | 598 | 300 | 295 | 293 | 155 |
| 일반 창 · FIFO · HDR10/FP16 | 300 | 600 | 300 | 299 | 299 | 133 |
| Go · DWM cloak · Immediate · SDR | 300 | 600 | 300 | 300 | 299 | 0 |
| Go · DWM cloak · Immediate · HDR10/FP16 | 300 | 600 | 300 | 300 | 299 | 0 |

일반 창은 제목 표시줄이 있는 `WS_OVERLAPPEDWINDOW`로 만들고, DWM 프레임 경계와 클라이언트 원점으로 게임 영역을 맞췄다. Go 검사는 게임 창을 숨긴 첫 순간부터 같은 프로세스의 조작 창과 별개로 다뤘다. 게임 창의 검은 대기 화면을 먼저 표시하는 단계도 없었다.

일반 HDR에서는 막대 중심이 `975.50 → 963.50 → 951.50 px`, Go HDR에서는 `999.50 → 987.50 → 975.50 px` 순서로 측정됐다. 두 경우 모두 앱이 그리지 않은 중간 위치가 WGC 프레임에 있었다. 네 시험 모두 픽셀 미분류·캡처 크기 불일치·시간 역행은 0건이었다. Go에서는 원본 300회 모두 같은 프로세스의 조작 창이 포커스를 유지했고 게임 창이 포커스를 받은 횟수는 0회였다. Go의 서로 다른 WGC 시각 간격 중앙값은 SDR·HDR 모두 16.67 ms였다.

### 일반 모드에서 캡처 방식에 따라 달라진 결과

다음은 동일한 1280×720 이동 막대의 별도 약 3.2초 시험이다. 원본 96회 Present가 기준이다. 표의 중간 위치 수는 동일한 Windows 시각을 한 번만 집계한 값이다. 위의 10초 표는 같은 시각에 들어온 서로 다른 픽셀도 포함한다.

| 표시와 캡처 | 보간된 픽셀에서 확인한 결과 |
| --- | --- |
| 제목 표시줄이 있는 창, FIFO, 게임 HWND WGC | SDR에서 중간 위치 92장, 앞뒤 원본으로 확인한 구간 56개. HDR FP16에서는 각각 95장과 29개였다. |
| 제목 표시줄이 있는 창, Immediate, 게임 HWND WGC | 두 차례 모두 중간 위치는 0장이었다. 원본 96회에 대해 Streamline이 각각 192장과 191장을 보고했다. 마지막 시험에서 WGC 97장 모두 원본 위치였다. |
| 테두리 없는 창, Immediate, 모니터 WGC | Streamline 192장, 서로 다른 캡처 시각 119개, 관측 중간 위치 0장이었다. |
| 테두리 없는 창, DXGI Desktop Duplication | Immediate에서는 중간 위치 2장, FIFO에서는 95장이었다. FIFO에서는 원본 위치가 여러 번 잡혀 전체 표본이 271개였다. 화면 갱신 수만으로 게임의 고유 프레임 수를 계산할 수 없다. |
| 검출기 대조군, DLSS-G 끔 | 30 fps 원본만 표시한 시험에서 중간 위치는 0장이었다. 매 16.67 ms마다 중간 위치까지 직접 그린 60 fps 대조군에서는 원본 위치 96장, 중간 위치 96장을 검출했다. |

이 N1X에서는 일반 창의 **FIFO + 창 WGC**가 두 색 모드에서 재현됐다. Immediate의 결과를 모든 창이나 드라이버에 일반화할 수 없다. 창 또는 모니터 전체를 캡처한다는 사실과 SDK 표시 카운터만으로 보간 픽셀이 들어왔다고 판정해서는 안 된다.

### Go 전용 모드에서 창을 숨기는 방법

검증한 순서는 `게임 HWND를 숨긴 상태로 생성 → DWMWA_CLOAK = TRUE → DwmFlush → DWMWA_CLOAKED 확인 → ShowWindow(SW_SHOWNOACTIVATE) → 게임 HWND로 CreateForWindow → Present 유지`다. Windows가 보고한 게임 창 상태는 `IsWindowVisible=1`, `DWMWA_CLOAKED=1`이었다. 바탕화면에는 별도의 조작 창을 표시했다. WGC가 읽은 대상은 가려 둔 게임 HWND였다. [Microsoft DWM 창 속성](https://learn.microsoft.com/en-us/windows/win32/api/dwmapi/ne-dwmapi-dwmwindowattribute) · [Microsoft 창 캡처 API](https://learn.microsoft.com/en-us/windows/win32/api/windows.graphics.capture.interop/nf-windows-graphics-capture-interop-igraphicscaptureiteminterop-createforwindow)

- **계속 숨긴 HWND**에서의 캡처 실패는 Streamline 미동작과 분리해서 확인했다. 같은 프로세스의 조작 창이 포커스를 가진 시험에서 SDK는 원본 96회 모두에 2장을 보고했고 WGC는 항목 생성 단계에서 실패했다.
- **캡처 세션을 먼저 시작한 뒤 SW_HIDE**한 시험도 따로 수행했다. 가려지기 전에 들어온 프레임을 비운 뒤 조작 창에 포커스를 유지했다. 이후 원본 96회 Present와 Streamline 192장 보고 동안 WGC가 전달한 프레임은 0장이었다.
- **포커스에 따라 생성 여부가 달라졌다.** 표시한 창이 포커스를 얻지 못한 초기 시험에서는 SDK와 WGC 모두 원본당 1장이었고, Streamline 로그의 사유는 `DLSS-G disabled: window not focused`였다. 반면 DWM cloak 시험에서는 조작 창이 같은 프로세스의 포커스를 보유한 상태로 보간됐다. 다른 앱이 계속 포커스를 보유하는 상황에서의 Go 보간은 보장하지 않는다.
- 게임 창을 가상 데스크톱의 오른쪽 경계 밖으로 옮긴 별도 시험에서는 중간 위치가 없었고, 측정 끝에 포커스가 다른 프로세스로 이동했다. 위치와 포커스의 효과를 분리할 수 없어 이 결과를 대체 방식의 판정에 쓰지 않았다.

## HDR와 시간 정보

**HDR 시험은 실제 HDR 표시 환경에서 수행했다.** 물리 출력은 3840×2400 60 Hz, DXGI 색공간은 `RGB_FULL_G2084_NONE_P2020`였다. Vulkan 스왑체인은 `A2B10G10R10_UNORM_PACK32 + HDR10_ST2084`, WGC 프레임 풀은 `R16G16B16A16_FLOAT`였다. FP16 캡처의 녹색 채널에서 이동 막대를 판독했다. 이 결과는 HDR 모드에서 보간 픽셀을 확보했다는 증거다. 기존 설계서에는 RGB10/PQ 입력에서 D3D11 컴퓨트로 P010 평면을 쓰고 HEVC Main10을 인코딩한 별도 N1X 시험이 기록돼 있다. WGC 입력은 FP16 선형 scRGB이므로 BT.2020 원색과 PQ로 변환한 뒤 제한 범위 P010을 만들어야 한다. 이번 WGC 프레임부터 그 인코더까지의 연결, 절대 휘도·색 정확성, HDR 메타데이터, 폰 재생은 `NOT RUN`이다. [기존 설계의 P010 실측](<C:/Users/angel/Downloads/NXN1X Go HDR 스트리밍 설계.md:103>) · [Microsoft HDR 화면 캡처 안내](https://learn.microsoft.com/en-us/windows/uwp/audio-video-camera/screen-capture)

**동일한 WGC 시각에 내용이 다른 프레임이 전달됐다.** 예를 들어 일반 HDR 10초 시험에서는 전달받은 599장 중 133회에 걸쳐 바로 앞 프레임과 `SystemRelativeTime`이 같았지만 막대 위치가 달랐다. 시각을 키로 한 중복 제거는 이 프레임들을 잃는다. 제품에서 인코더에 넘길 때는 도착 순서를 보존하고, 중복 시각을 처리해 송신 PTS를 단조 증가시키는 경로를 검증해야 한다. 캡처 시각을 추론한 물리 표시 시각과 동일하게 취급할 수 없다.

## 측정 환경과 방법

- **환경** — NVIDIA RTX Spark N1X, vendor/device `10DE:2E03`, Windows 26H1 빌드 28000.3501, 드라이버 32.0.16.2147. Release 배포 디렉터리의 `sl.interposer.dll` 및 `sl.dlss_g.dll`은 2.14.16.0, `nvngx_dlssg.dll`은 310.9.16.0이다. 임시 네이티브 ARM64 검사기는 Streamline을 동적으로 로드했다. 기존 `nvngx_dlssg.dll`은 그대로 사용했다. PE import를 `llvm-readobj --coff-imports`로 검사했고 새 NGX SDK 헤더·링크 라이브러리 또는 가상 모니터를 추가하지 않았다.
- **입력과 기준** — 독립 Vulkan 창의 게임 영역은 1280×720이다. 폭 96 px 막대의 원본 중심은 `207.5 + 24k` px이며 원본마다 24 px씩 왕복 이동했다. 깊이, 현재→이전 모션 벡터, 카메라 상수, 프레임 토큰을 제공하고 기존 Streamline에서 2배 DLSS-G와 Reflex를 사용했다. 기대 중간 위치는 양옆 원본의 중점이다. [NVIDIA Streamline DLSS-G 가이드](https://github.com/NVIDIA-RTX/Streamline/blob/main/docs/ProgrammingGuideDLSS_G.md)
- **픽셀 판독** — WGC `CreateFreeThreaded`의 4개 슬롯에서 프레임을 읽었다. 주 시험의 `MinUpdateInterval`은 기본 16 ms에서 1 ms로 요청했으며 읽어 되돌려 받은 값도 1 ms였다. 이는 요청 간격이며 실제 캡처 주기는 별도 측정했다. 게임 영역 중앙 한 행을 GPU에서 CPU로 읽고 밝은 막대의 폭·연속성·중심을 검사했다. 중심이 원본 또는 중간 격자에서 ±3.5 px 이내여야 해당 종류로 판정했다. 세 장 검증에는 양옆 원본의 간격이 24±4 px이고 중간이 두 원본 중점에서 ±3.5 px 이내인 조건을 추가했다. [WGC 프레임 풀](https://learn.microsoft.com/en-us/uwp/api/windows.graphics.capture.direct3d11captureframepool.createfreethreaded) · [WGC 캡처 간격](https://learn.microsoft.com/en-us/uwp/api/windows.graphics.capture.graphicscapturesession.minupdateinterval)
- **모니터 대조** — `CreateForMonitor`와 DXGI `DuplicateOutput`은 시험 창이 있는 모니터를 대상으로 했다. CPU로 복사한 데이터는 게임 창에 속하는지 확인한 중앙 한 행이었다. 화면 이미지·게임 파일은 결과물에 저장하지 않았다. [Microsoft Desktop Duplication](https://learn.microsoft.com/en-us/windows/win32/direct3ddxgi/desktop-dup-api)
- **실행 예** — 임시 측정기의 최종 실행 인자는 일반 SDR `normal on wgc fast long`, 일반 HDR `normal on wgc fast hdr long`, Go HDR `cloaked on wgc immediate fast hdr long`이었다. `long`은 워밍업 뒤 300 원본, `fast`는 WGC 최소 갱신 간격 1 ms를 뜻한다. 최종 측정기 SHA-256은 `79E4E2EE1DAA9931D4ADC811FD637B9C1E6B3032A7510BA5A92A0DA9E275EFC0`이다.

## 현재 NXN1X 코드에 대한 의미

- **일반 모드** — 현재 `go_capture->Single`은 DLSS-G 티켓 설정과 Present보다 먼저 원본 `Frame::image`를 복사한다. 이번에 확인한 경로는 게임을 표시하는 HWND에서 WGC가 전달한 실제 프레임을 Go 송신 입력으로 쓰는 방식이다. 실제 제출 모드는 사용자 설정과 속도 제한에 따라 달라진다. 이번 시험이 다루지 않은 Mailbox·FIFO Relaxed와 Qt 단일 창·분리 창의 HWND 및 게임 영역은 제품에서 별도로 확인해야 한다. [현재 캡처 시점](<C:/Users/angel/Documents/nxn1x/source/src/video_core/renderer_vulkan/renderer_vulkan.cpp:614>) · [복사 대상](<C:/Users/angel/Documents/nxn1x/source/src/video_core/renderer_vulkan/vk_nxn1x_go_capture.cpp:256>) · [Present 모드 선택](<C:/Users/angel/Documents/nxn1x/source/src/video_core/renderer_vulkan/vk_swapchain.cpp:137>) · [Qt 창 전환](<C:/Users/angel/Documents/nxn1x/source/src/yuzu/main_window.cpp:3530>)
- **Go 전용 모드** — 현재는 `!compact`가 DLSS-G 티켓을 막고 `DiscardRenderedFrame`이 게임 Present를 건너뛴다. UI도 게임 창에 `hide()`를 호출한다. 검증된 DWM 방식에는 게임 HWND·스왑체인·티켓·Present를 유지하면서 조작 창만 보이는 구성이 필요하다. 현재 compact 합성 대상은 8비트 SDR이고 HDR 라우팅도 건너뛴다. HDR Go에는 이 표시 조건까지 연결해야 한다. 실측은 조작 창과 별도인 최상위 게임 HWND에서 수행했다. 게임 위젯이 조작 UI와 같은 최상위 HWND에 들어 있는 구성에는 그 HWND 전체를 cloak하는 방식을 그대로 쓸 수 없다. [compact 포맷](<C:/Users/angel/Documents/nxn1x/source/src/video_core/renderer_vulkan/renderer_vulkan.cpp:420>) · [compact HDR 분기](<C:/Users/angel/Documents/nxn1x/source/src/video_core/renderer_vulkan/renderer_vulkan.cpp:534>) · [티켓 조건](<C:/Users/angel/Documents/nxn1x/source/src/video_core/renderer_vulkan/renderer_vulkan.cpp:638>) · [Discard/Present 분기](<C:/Users/angel/Documents/nxn1x/source/src/video_core/renderer_vulkan/renderer_vulkan.cpp:658>) · [조작 창 전환](<C:/Users/angel/Documents/nxn1x/source/src/yuzu/main_window.cpp:1580>)
- **Switch 1·2 분리 경계 — PASS**. 검수 과정에서 제품 소스와 양 코어의 의존성 변경은 0건이었다. `python -B tools/architecture/check_core_dependencies.py`가 소스 경계를 통과했고, `python -B tests/architecture/test_dll_symbol_binding.py -v`의 기존 빌드 PE 검사도 2/2 통과했다. 이번에 실측한 캡처 지점은 Windows 호스트의 게임 HWND다. 제품에 연결할 때는 해당 코어가 이미 만든 프레임만 소비하고 Switch 2의 NVN 티켓을 Switch 1에 이식하지 않는 조건이다.
- **기존 제품 실행 로그** — 12월 4일 23:55 KST 로그의 `AfterPresent`에는 `FG=off stage=geometry-or-ticket`가 12회, 직전 로그에는 146회 있었다. 두 기록에서 `source=SDK shown=`은 0회였다. 이 샘플은 실제 게임이 보간한 원본·중간 쌍의 대조 자료로 사용할 수 없다. [제품 로그의 첫 해당 구간](<C:/Users/angel/AppData/Roaming/NXN1X/log/nxn1x_log.txt:10808>) · [직전 로그의 첫 해당 구간](<C:/Users/angel/AppData/Roaming/NXN1X/log/nxn1x_log.txt.old.txt:9337>)
- **실게임과 종단 검증 — NOT RUN**. 실제 타이틀의 DLSS-G 입력·프레임별 원본을 이번 픽셀 시험과 대조한 기록은 없다. Qt 전체화면·크기 변경·최소화 후 복귀, 장시간 송신 지연, Android 수신·재생도 미측정이다. 저장소 산출물은 이 보고서 한 파일이다.

<details>
<summary>일반 HDR와 Go HDR의 측정기 원문</summary>

`RAW`는 Windows가 준 모든 프레임이다. `CAP`의 `unique`와 그 뒤의 위치별 개수는 동일한 Windows 시각을 하나로 집계한 대조값이다.

```text
[일반 창 · FIFO · HDR]
WINDOW before-measure visible=1 iconic=0 cloak=0 cloakhr=00000000 rect=1280,780,2592,1588 intersects_monitor=1
PRESENT measure=1 accepted=300 ok=300 sdk_count2=300 sdk_sum=600 sdk_zero=0 sdk_gt2=0 status_or=0 timeouts=0 duration_ms=9999.78 totalOriginals=340
RAW original=300 midpoint=299 unknown=0 sameTimestampSamePixels=0 sameTimestampChangedMarker=133 outOfOrderTime=0 rawBrackets=299
CAP stage=started mapped=599 unique=466 original=168 midpoint=298 other=0 badmarker=0 brackets=101 repeatedTs=133 sizeMismatch=0 errors=0 medianDtMs=17.35

[Go · DWM cloak · Immediate · HDR]
WINDOW before-measure visible=1 iconic=0 cloak=1 cloakhr=00000000 rect=1280,780,2560,1500 intersects_monitor=1
PRESENT measure=1 accepted=300 ok=300 sdk_count2=300 sdk_sum=600 sdk_zero=0 sdk_gt2=0 status_or=0 timeouts=0 duration_ms=10000.05 totalOriginals=340
RAW original=300 midpoint=300 unknown=0 sameTimestampSamePixels=0 sameTimestampChangedMarker=0 outOfOrderTime=0 rawBrackets=299
CAP stage=started mapped=600 unique=600 original=300 midpoint=300 other=0 badmarker=0 brackets=299 repeatedTs=0 sizeMismatch=0 errors=0 medianDtMs=16.67
```

</details>
