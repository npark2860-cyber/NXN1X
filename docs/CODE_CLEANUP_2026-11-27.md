# NXN1X 함수·스위치 정리 기록

2026-11-27 · Windows ARM64 · 기준 커밋 `77833f6`

Windows ARM64 NCE에서 제거한 플랫폼 코드와 패처 변경도 기록했다. [NCE 정리 기록](NCE_CLEANUP_2026-11-27.md)

오디오에서는 버전별로 달라지는 비용을 한눈에 볼 수 있게 했고, Maxwell 셰이더에서는 같은 명령 비트를 해석하는 코드를 한곳에 모았다. 런타임 스위치 8개는 값을 읽는 규칙을 공유한다. 실행 도중 설정을 바꾸면 언제 반영되는지는 각 소비자가 계속 결정한다.

원래 함수나 스위치 이름으로 검색하면 이전 파일과 줄, 통합 여부, 남은 구현을 찾을 수 있다. 위치는 이 작업 시점 기준이다. [중복 항목 전체 기록](audits/CODE_DUPLICATES_2026-11-27.tsv)

## 1. 오디오 명령 처리 시간

`CommandBuffer`는 명령을 쓸 때 `time_estimator->Estimate(cmd)`를 호출한다. 같은 명령 타입끼리 다섯 버전의 구현을 비교했다. V4의 30개 중 28개는 V3와 본문이 같았고, V5의 30개 중 27개는 V4에서 쓰는 본문과 같았다. 이 55개를 상속으로 연결했다. 새 버전의 비용이 바뀌면 그 명령의 오버로드만 추가하면 된다. `using ...::Estimate`는 파생 타입에서도 다른 명령의 오버로드를 보이게 한다. [호출부](../source/src/audio_core/renderer/command/command_buffer.cpp#L54) · [버전 선언](../source/src/audio_core/renderer/command/command_processing_time_estimator.h#L130)

| 버전 | 직접 정의하는 비용 |
|---|---|
| V3 | 30개 명령의 V3 기준값 |
| V4 | `MultiTapBiquadFilterCommand`, `CaptureCommand` |
| V5 | `LightLimiterVersion1Command`, `LightLimiterVersion2Command`, `CompressorCommand` |

V1과 V2 사이에서 본문이 같은 5개 명령, V2와 V3 사이에서 같은 3개 명령은 모두 해당 버전에서 비용 0을 반환한다. V1~V3는 각 버전의 비용표에서 그 값을 명시한다.

V5 리미터의 160샘플 경로에는 통계가 꺼진 분기 안에서 같은 통계 플래그가 켜졌는지 다시 검사하는 곳이 두 군데 있었다. 이전 3330행과 3365행에 있던 이 두 검사를 정리했다. 예를 들어 활성 리미터의 2채널 입력은 통계가 꺼지면 모드 0·1 모두 `931`이다. 통계를 켜면 각각 `24666`, `29954`다. 네 값을 회귀 테스트에 고정했다. [비용 계산](../source/src/audio_core/renderer/command/command_processing_time_estimator.cpp#L1741) · [회귀 테스트](../source/src/tests/audio_core/command_processing_time_estimator.cpp)

기존 V4·V5 지원 판정은 모두 REV10 태그를 사용했다. V5의 판정은 이제 V4 판정을 호출한다. 시스템은 두 조건을 충족할 때 먼저 V5를 고른다. [태그 값](../source/src/audio_core/common/feature_support.h#L105) · [판정 함수](../source/src/audio_core/renderer/behavior/behavior_info.cpp#L106) · [선택 순서](../source/src/audio_core/renderer/system.cpp#L377)

<details>
<summary>오디오 명령 30개 전체의 이전 위치와 현재 구현</summary>

각 칸은 `기존 줄 → 현재 구현 버전 · 현재 줄`이다. 명령 이름의 공통 접미사 `Command`를 생략했다. 두 줄 번호는 모두 같은 파일 기준이다. [처리 시간 구현](../source/src/audio_core/renderer/command/command_processing_time_estimator.cpp)

| 명령 | V4 | V5 |
|---|---|---|
| PcmInt16DataSourceVersion1 | 1641 → V3 · 760 | 2543 → V3 · 760 |
| PcmInt16DataSourceVersion2 | 1662 → V3 · 781 | 2564 → V3 · 781 |
| PcmFloatDataSourceVersion1 | 1729 → V3 · 848 | 2631 → V3 · 848 |
| PcmFloatDataSourceVersion2 | 1750 → V3 · 869 | 2652 → V3 · 869 |
| AdpcmDataSourceVersion1 | 1817 → V3 · 936 | 2719 → V3 · 936 |
| AdpcmDataSourceVersion2 | 1838 → V3 · 957 | 2740 → V3 · 957 |
| Volume | 1905 → V3 · 1024 | 2807 → V3 · 1024 |
| VolumeRamp | 1918 → V3 · 1037 | 2820 → V3 · 1037 |
| BiquadFilter | 1931 → V3 · 1050 | 2833 → V3 · 1050 |
| Mix | 1944 → V3 · 1063 | 2846 → V3 · 1063 |
| MixRamp | 1957 → V3 · 1076 | 2859 → V3 · 1076 |
| MixRampGrouped | 1970 → V3 · 1089 | 2872 → V3 · 1089 |
| DepopPrepare | 1991 → V3 · 1110 | 2893 → V3 · 1110 |
| DepopForMixBuffers | 1996 → V3 · 1115 | 2898 → V3 · 1115 |
| Delay | 2009 → V3 · 1128 | 2911 → V3 · 1128 |
| Upsample | 2077 → V3 · 1196 | 2979 → V3 · 1196 |
| DownMix6chTo2ch | 2090 → V3 · 1209 | 2992 → V3 · 1209 |
| Aux | 2103 → V3 · 1222 | 3005 → V3 · 1222 |
| DeviceSink | 2121 → V3 · 1240 | 3023 → V3 · 1240 |
| CircularBufferSink | 2149 → V3 · 1268 | 3051 → V3 · 1268 |
| Reverb | 2162 → V3 · 1281 | 3064 → V3 · 1281 |
| I3dl2Reverb | 2230 → V3 · 1349 | 3132 → V3 · 1349 |
| Performance | 2298 → V3 · 1417 | 3200 → V3 · 1417 |
| ClearMixBuffer | 2311 → V3 · 1430 | 3213 → V3 · 1430 |
| CopyMixBuffer | 2324 → V3 · 1443 | 3226 → V3 · 1443 |
| LightLimiterVersion1 | 2337 → V3 · 1456 | 3239 → V5 · 1672 |
| LightLimiterVersion2 | 2406 → V3 · 1525 | 3308 → V5 · 1741 |
| MultiTapBiquadFilter | 2507 → V4 · 1641 | 3493 → V4 · 1641 |
| Capture | 2520 → V4 · 1654 | 3506 → V4 · 1654 |
| Compressor | 2538 → V3 · 1636 | 3524 → V5 · 1893 |

</details>

## 2. Maxwell 텍스처 명령

명령어에 들어가는 3비트 차원 값 0~7에 명시적인 열거값을 부여했다. 다섯 명령은 같은 디코더를 사용하며, 3D 배열을 뜻하는 `5`에서 기존 예외를 발생시킨다. 좌표의 타입, 배열 레이어, 오프셋의 비트 폭은 명령마다 따로 비교했다. 아래 번호는 각 `texture_*.cpp`의 수정 전 정의 시작 줄이다. [공통 구현](../source/src/shader_recompiler/frontend/maxwell/translate/impl/texture_operand.h) · [비트 인코딩 테스트](../source/src/tests/video_core/maxwell_texture_operands.cpp)

| 새 정의 | 이전 이름 | fetch / TEX | gather / TLD4 | gradient / TXD | load / TLD | mipmap_level / TMML |
|---|---|---:|---:|---:|---:|---:|
| `TextureDim` | `TextureType` | 23 | 11 | 11 | 11 | 11 |
| `DecodeTextureType` | `GetType` | 34 | 22 | 22 | 22 | 22 |
| `MakeSampleCoordinates` | `MakeCoords` | 56 | 58 | — | — | — |
| `ReadPackedTextureOffset` | `MakeOffset` | 97 | — | — | 68 | — |

새 명령을 연결할 때는 소비할 레지스터와 추출할 비트부터 비교하면 된다. TEX와 TLD는 4비트 간격으로 부호 있는 4비트 오프셋을 읽는다. TLD4는 8비트 간격으로 6비트씩 읽고, TLD는 정수 좌표를 사용한다. TMML은 결과에 배열 레이어를 싣지 않으며 TXD는 기울기 피연산자를 별도로 조립한다. 이 차이들은 각 명령 파일에서 확인할 수 있다. [TLD4](../source/src/shader_recompiler/frontend/maxwell/translate/impl/texture_gather.cpp) · [TLD](../source/src/shader_recompiler/frontend/maxwell/translate/impl/texture_load.cpp) · [TMML](../source/src/shader_recompiler/frontend/maxwell/translate/impl/texture_mipmap_level.cpp) · [TXD](../source/src/shader_recompiler/frontend/maxwell/translate/impl/texture_gradient.cpp)

## 3. 런타임 스위치

사용자가 지정하는 8개 이름과 값의 의미를 유지했다. 표의 ‘설정 유무’는 `getenv`가 포인터를 돌려주면 켜지는 동작이다. 따라서 문자열 `0`도 켜짐이다. 원래 직접 읽기 16곳, 현재의 공통 읽기 위치, 추가 이름 참조는 TSV에서 전체 이름으로 찾을 수 있다.

| 스위치 | 공통 읽기 함수 | 값과 적용 시점 |
|---|---|---|
| `EDEN_NX2_AUTO_STUB` | `AutoStubSwitchSet` | 설정 유무. `StubAllowed`와 `ReportUnimplementedFunction`이 각각 처음 읽는다. 허용 조건은 사용자 설정, 환경변수, `nx2:` 서비스, Switch 2 호출 프로세스 중 하나다. |
| `EDEN_NX2_IPC_TRACE` | `IpcTraceSwitchSet` | 설정 유무. IPC와 TIPC가 각자의 첫 디스패치에서 읽고, 각 프로토콜의 형식으로 기록한다. |
| `EDEN_NX2_TRACE_DST` | `CopyTrace::ReadDestinationBase` | 16진수 GPU 시작 주소. 0이면 꺼진다. Fermi 2D와 Maxwell DMA가 각자의 첫 전송에서 읽는다. 범위는 시작 주소 이상, 시작 주소 + 32 MiB 미만이다. |
| `EDEN_NX2_RT_TRACE` | `CopyTrace::RenderTargetTraceRequested` | 설정 유무. 2D 전송과 DMA 전송이 각각 처음 읽고, 로그 횟수도 따로 집계한다. |
| `EDEN_NX2_READ_CHECK` | `AsyncReadback::ReadCheckIntervalFromEnv` | 10진수 `strtoull`로 읽는 검사 간격. 미설정·0·숫자로 시작하지 않는 문자열은 0, `12x`는 12다. 정적 초기화와 GPU 생성 때 읽는다. |
| `EDEN_NX2_DMA_READ_VERIFY` | `AsyncReadback::DmaReadVerifySwitchSet` | 설정 유무. 정적 초기화와 GPU 생성 때 원자 변수에 반영한다. |
| `EDEN_NX2_LIST_HLE_VERIFY` | `Nx2ListGrid::VerifySwitchSet` | 설정 유무. 정적 초기화와 GPU 생성 때 목록 검증 설정에 반영한다. |
| `EDEN_DEPTH_EQUAL_RELAX` | `ReadDepthEqualRelaxMode` | 진단 빌드의 `atoi` 값. 1·2는 깊이 비교를 각각 `LESS_OR_EQUAL`·`GREATER_OR_EQUAL`로 바꾸고, 3은 스토리지 쓰기 경로에 쓰인다. 두 API는 각자의 첫 호출에서 읽는다. 일반 릴리스는 모드 0이다. |

GPU를 만들기 전에 읽은 값과 만든 뒤 다시 읽는 값은 서로 다를 수 있다. 새 옵션을 추가할 때도 읽기 함수와 호출 시점을 구분하면 프런트엔드가 나중에 적용하는 값까지 처리할 수 있다. 깊이 비교 옵션은 진단용 파이프라인 설정 목록에서도 이름을 사용한다. [GPU 초기화](../source/src/video_core/video_core.cpp#L55) · [서비스 판정](../source/src/core/hle/service/service.cpp#L71) · [복사 엔진](../source/src/video_core/engines/copy_trace.h) · [Vulkan 깊이 비교](../source/src/video_core/renderer_vulkan/maxwell_to_vk.cpp#L617) · [진단 설정 목록](../source/src/video_core/vulkan_common/vulkan_device.cpp#L77)

호스트의 환경변수 목록 362행과 플레이어 설정 목록 21행은 각 파일 안에서 키가 모두 고유했다. 비슷한 이름 12쌍도 소비자를 확인해 TSV의 `N01`~`N12`에 기록했다. 예를 들어 `DM_VK_SWAPCHAIN_WAIT=0`은 스왑체인 재생성 전의 대기를 제어하고, `NXN1X_SWAPCHAIN_WAIT=flush`는 진단 빌드에서 이미지를 획득할 때의 플러시를 제어한다. [호스트 환경변수 목록](../host/docs/env_switches.tsv) · [플레이어 설정](../host/dm/games/settings.tsv) · [재생성 경로](../source/src/video_core/renderer_vulkan/vk_present_manager.cpp#L567) · [이미지 획득 경로](../source/src/video_core/renderer_vulkan/vk_swapchain.cpp#L64)

작업 폴더 최상위의 로컬 `.cmd` 실행기 20개도 확인했다. `DM_`, `EDEN_`, `NXN1X_`로 시작하는 직접 `set` 대입 161개, 이름 21개가 있었고 한 실행기 안에서 같은 이름을 두 번 대입한 사례는 없었다. `ctl.txt`는 실행 도중 값을 순서대로 바꾸는 명령 기록이라서 같은 이름이 여러 줄에 등장한다. [명령 파일 읽기](../host/dm/windows/gfx_vk_exec.c#L776)

## 4. 점검 범위와 남은 후보

`source/src`와 `host/dm` 아래의 C·C++·Objective-C 계열 구현과 헤더를 조사했다. 외부 라이브러리, Dynarmic, 생성된 SPIR-V·일부 벤더 헤더, 테스트 트리와 빌드 산출물은 집계에서 제외했다. 작업 전부터 수정돼 있던 호스트 그래픽 파일 세 개는 당시 작업 트리를 기준으로 집계했다. 해당 파일은 이번 정리의 수정 대상에 포함되지 않는다.

| 같은 기준으로 다시 집계한 항목 | 정리 전 | 정리 후 |
|---|---:|---:|
| 조사한 파일 | 3,109 | 3,111 |
| 같은 본문을 가진 함수 후보 그룹 | 270 | 239 |
| 같은 본문을 가진 C/C++ `switch` 후보 그룹 | 90 | 35 |
| 이름을 직접 지정해 두 곳 이상에서 읽는 환경변수 | 111 | 103 |

함수는 본문 24토큰 이상, `switch`는 12토큰 이상에서 주석과 공백을 제외한 토큰열을 비교했다. 중괄호 안의 이름과 상수는 그대로 비교했다. 함수 시그니처, 분기의 입력식, 컴파일 조건, 링크 대상, 지역 정적 상태는 이 집계만으로 판별할 수 없다. 짧은 래퍼, 매크로로 생성된 코드, 이름을 간접 전달한 환경변수 읽기도 빠질 수 있다. 후속 검토 시 원래 호출부와 입력부터 확인할 수 있도록 남은 후보의 위치도 기록했다.

TSV에서 `F`는 함수, `S`는 `switch`, `E-`는 환경변수 이름이다. `A`·`T`는 실제로 통합한 오디오·셰이더 정의의 전체 목록이고, `B`·`P`는 정리한 분기와 공통 판정이다. 하나의 `switch`가 통합된 함수 안에 있으면 양쪽 목록에서 검색할 수 있다. 줄 수나 그룹 수를 합쳐 제거한 함수 개수로 해석할 수 없는 이유다.

| 본문이 같아도 별도로 둔 사례 | 근거 |
|---|---|
| Qt와 SDL의 입력 설정 | 각 프런트엔드의 기본 키 테이블이 Qt 키와 SDL 스캔 코드로 다르다. |
| `nvnh_posix.c`와 `posix_win.c` | 임베드된 NVN 라이브러리와 독립 호스트의 링크 구성이 다르다. |
| NCE의 `TebSlotIndex`와 `S55SlotIndex` | 각 지역 정적 변수가 서로 다른 Windows TLS 슬롯을 소유한다. 하나는 실행 파라미터, 다른 하나는 NVN 호출 상태를 저장한다. |

각 사례는 호출자와 빌드 파일에서 확인할 수 있다. [Qt 입력 설정](../source/src/qt_common/config/qt_config.cpp#L14) · [SDL 입력 설정](../source/src/yuzu_cmd/sdl_config.cpp#L15) · [NVN 링크 구성](../source/src/nvn_host/CMakeLists.txt) · [TLS 슬롯](../source/src/core/arm/nce/current_nce_context.h#L46)

## 5. 검증 결과

| 검사 | 관찰한 결과 |
|---|---|
| 프로젝트 테스트 | 기존 114개 통과. 변경 후 117개 모두 통과. 새 테스트는 오디오 버전별 비용, 리미터의 통계 꺼짐, Maxwell 3비트 차원 인코딩을 다룬다. |
| 오디오 전후 비교 | 5개 버전 × 30개 명령 × 4,320개 입력 조합의 반환값 648,000개가 바이트 단위로 일치했다. 샘플 수 96·160·240과 유효 범위를 벗어난 채널 및 모드도 포함한다. |
| 셰이더 전후 비교 | 직접·바인드리스 경로 10개 × 차원 8개 × 플래그 조합 16개. 496건의 변환 결과와 784건의 예외 경로에서 명령 플래그·중간 코드·오류 메시지가 일치했다. 덤프에 표시되는 프로세스 메모리 주소만 비교에서 제외했다. |
| 환경변수 재적용 | 읽기 간격·DMA 검증·목록 검증·깊이 비교를 대상으로 진단 켬/끔, 초기값 8종, 첫 호출 순서 2종을 조합했다. 실행 중 값을 바꾸고 다시 읽는 32개 실행에서 전후 출력이 일치했다. |
| 서비스·복사 엔진 스위치 | 실제 소스에서 추출한 네 스위치의 판정식에 서비스 이름, 설정, 호출자 종류와 GPU 주소를 넣었다. 초기값 8종과 호출 순서 2종에서 값을 중간에 바꿔도 각 호출부의 캐시와 32 MiB 범위 경계 판정 결과가 전후 일치했다. |
| 제품 빌드 | 프로젝트 빌드 도구의 `build --jobs 4 --targets yuzu`로 Windows ARM64 릴리스 `NXN1X.exe`를 링크했다. 릴리스 구성에서 `YUZU_TESTS=OFF`이므로 단위 테스트는 프로젝트 CMake 목록의 소스를 릴리스 라이브러리 및 Catch2에 따로 링크해 실행했다. |

프로젝트의 일반 테스트 구성에서는 `YUZU_TESTS=ON`으로 설정한 빌드 디렉터리에 `cmake --build <빌드 디렉터리> --target tests`를 실행한 뒤 `ctest --test-dir <빌드 디렉터리> -R "^tests$" --output-on-failure`로 세 회귀 테스트를 포함한 전체 묶음을 실행할 수 있다. [테스트 타깃](../source/src/tests/CMakeLists.txt)

### 실제 게임 실행

두 게임을 Windows ARM64의 NCE·NVN 경로에서 각각 전용 포터블 프로필로 구동했다. 첫 프레임 조합 로그가 나온 뒤 Vulkan 표시 호출(`vkQueuePresentKHR`)의 프레임 번호가 120 이상이 되는지 확인했다. 아래 번호는 그 조건을 확인한 시점의 값이다. 두 게임 모두 기존 실행 파일과 최종 빌드에서 검사 중 `VK_ERROR_DEVICE_LOST`가 발생하지 않았다.

| 게임 | 기존 실행 파일 | 최종 빌드 | 창 닫기 요청 후 |
|---|---:|---:|---|
| 오카리나 | 표시 번호 120 | 표시 번호 160 | 두 실행 파일 모두 40초 안에 프로세스가 종료되지 않아 검사 전용 인스턴스를 종료했다. |
| 제노블레이드 2 | 표시 번호 160 | 표시 번호 120 | 두 실행 파일 모두 40초 안에 종료했다. |

비교에 사용한 기존 실행 파일은 작업 전에 보관한 로컬 빌드다. 이 파일과 기준 커밋이 정확히 일치하는지는 확인할 수 없었다. 위 게임 검사의 범위는 부팅, 초기 프레임 표시와 종료 요청까지다. 세이브 로드, 입력을 동반한 장시간 플레이와 다른 플랫폼은 이번 검증 범위 밖이다. 최종 실행 파일의 SHA-256은 `3693b7e14ce50e6eda26468f408ca790ac68eaf0e4757b4b30686cca1524f4e9`, 기존 실행 파일은 `0050917c28185072bf64b743feebc0f6de0f32bd74e456106a6e5b9da8045df2`다.

오디오 반환값 파일의 SHA-256은 `30d4c85e3c28b667cadc412b84c862f571b9e0171921400a90ce7d422f517d04`, 주소를 제외한 셰이더 덤프는 `65a371cbabe58a968fb82573af9ea6165bcff217955ba3d84bb55a50d6b09942`였다. 환경 재적용 검사 출력의 SHA-256은 `1266d12e6b682d9120fc33e45b02b05e04e0ed4856e84915e459887c656154f8`였다.
