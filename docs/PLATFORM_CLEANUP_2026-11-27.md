# NXN1X Windows ARM64 코드 정리

Windows Release가 컴파일하는 원본 파일 1,393개를 변경 전후에 대조했다. 기존 파일은 모두 빌드에 남았고, 새로 분리한 Qt 입력 매핑 구현 하나가 추가됐다. [삭제·통합·남은 후보 전체 기록](audits/PLATFORM_CLEANUP_2026-11-27.tsv)

## 삭제한 파일 600개

| 대상 | 파일 수 | 확인한 내용 |
|---|---:|---|
| Eden Android 앱 | 555 | 휴대폰에서 에뮬레이터를 직접 실행하던 Gradle 앱, Kotlin 화면, JNI와 리소스 |
| Android 전용 호스트 코드 | 18 | Android 게임패드 드라이버, 파일 접근, Oboe 오디오 출력 및 Freedreno 진단 등 |
| Android 빌드·도구 | 5 | APK 빌드, 전용 의존성 패치와 번역 도구·문서 |
| Linux 배포·도구 | 7 | 데스크톱 항목, MIME·AppStream 메타데이터, udev 규칙, libiw 검색 및 교차 빌드 자료 |
| 예전 소스 백업 | 15 | 각 백업에 대응하는 실제 소스 파일의 위치를 기록하고 15개 모두 존재하는 것을 확인 |

공유 소스와 CMake에서도 해당 호스트 전용 예약 스케줄링, 파일 접근, 무선망 검색, 창과 Vulkan 표면 생성 분기를 정리했다. Linux 또는 Android 호스트를 구성하면 CMake가 대상 미지원 사유를 표시한다. [호스트 대상 판정](../source/CMakeLists.txt#L10)

Windows의 컨트롤러 등록에는 SDL·Joy-Con·Cemuhook UDP 경로가 남아 있다. 휴대폰에서 입력과 영상을 주고받는 GO MODE는 SnapRYU에서 이어 온 Windows 기능이다. 도구 메뉴는 `NXN1X_GO_MODE=1`로 표시되며, 실제 연결은 실행 파일 옆 호스트 DLL이 담당한다. [Windows 입력 등록](../source/src/input_common/main.cpp#L81) · [GO MODE 메뉴](../source/src/yuzu/main_window.cpp#L441) · [통신 모듈 로드 경로](../source/src/yuzu/snap_go_dialog.cpp#L117)

### GO MODE의 휴대폰 연결

기존 NXN1X 2.0·2.1 배포 ZIP과 작업 시작 당시 Windows Release에는 `nxn1x_go_host.dll`이 빠져 있었다. 연결 창은 이 모듈에서 PC의 주소를 읽고, 사용할 주소가 선택되면 **휴대폰 연결 켜기**를 활성화한다. 현재 로컬 Release에는 SnapRYU 1.1 공식 Windows ARM64 패키지의 호환 모듈과 고지문을 복구했다. 호스트의 SHA-256은 `a5562c44a9ca4cc92c3cdfdb81af8e63001c95b4ec746d9e6cb9c8142e91fa4c`다. [주소 조회](../source/src/common/nxn1x_go.cpp#L214) · [연결 버튼 판정](../source/src/yuzu/snap_go_dialog.cpp#L229) · [공식 배포본](https://github.com/npark2860-cyber/SnapRYU/releases/tag/v1.1)

현재 빌드에서는 실행 폴더의 `NXN1X-Go.cmd`를 열고 **도구 → Go 모드 → 휴대폰 연결 켜기 → 페어링 QR 표시**를 선택한다. 휴대폰은 PC와 같은 네트워크에서 Go 앱으로 QR을 스캔한다. PC 주소가 여러 개면 먼저 휴대폰과 통신할 어댑터의 주소를 선택한다. [Android용 공식 Go 앱이 포함된 배포 페이지](https://github.com/npark2860-cyber/SnapRYU/releases/tag/v1.0-b110)

새 빌드 폴더에서는 공식 ZIP을 받은 뒤 저장소 루트에서 `python tools/install_go_host.py "SnapRYU-1.1-Windows-ARM64.zip"`를 실행하면 동일한 구성이 복구된다. 다른 설치 폴더는 `--bin-dir`로 지정한다. [복구 도구](../tools/install_go_host.py)

Windows가 참조하는 ADPF 호환 함수, 과거 설정을 읽는 `AudioEngine::Oboe` 열거값과 게스트 ABI는 유지했다. Windows 셰이더 도구는 `vk_android_spv.py`의 SPIR-V 변환을 재사용하고, Windows 오버레이는 `android_profile.h`의 레이아웃을 사용한다. [ADPF 호출](../source/src/core/hle/service/vi/conductor.cpp) · [오디오 설정 열거형](../source/src/common/settings_enums.h#L95) · [Windows 셰이더 도구](../host/dm/windows/tools/shader_vk.py#L285) · [오버레이 레이아웃](../host/dm/windows/vkgen/overlay_layout.h#L11)

## 하나로 합친 구현

| 영역 | 이전 위치 | 남긴 구현과 동작 |
|---|---|---|
| NCE 패처·NSO 로더 | `patcher.h`, `patcher.cpp`, `nso.cpp`의 `PreText` 참조 10곳 | 빈 모듈 그룹에서 128 MiB까지는 `PostData`, 초과하면 `Split`을 사용한다. 기존 그룹에서 상대 분기 범위를 넘으면 새 패처로 다시 시도한다. 앞쪽 패치 복사는 `Split`에서만 수행한다. [모드 결정](../source/src/core/arm/nce/patcher.cpp#L252) |
| 오디오 효과 6종 | Delay, I3DL2, Reverb, BiquadFilter, BufferMixer, LightLimiter의 V1·V2 갱신 함수 | Delay·I3DL2·Reverb는 채널 수와 작업 버퍼를 처리하는 같은 본문을 쓴다. BiquadFilter·BufferMixer는 작업 버퍼가 필요 없는 공통 갱신을 쓴다. LightLimiter는 리미터 전용 처리에서 두 버전이 만난다. 각 버전이 읽고 복사하는 구조체 크기를 유지했다. [공통 갱신](../source/src/audio_core/renderer/effect/effect_info_base.h#L407) · [리미터](../source/src/audio_core/renderer/effect/light_limiter.cpp#L8) |
| 오디오 메모리 풀 | `FindMemoryPool` 두 오버로드의 배열 순회 | 범위와 주소를 받는 오버로드 한 곳에서 첫 일치 또는 빈 결과를 반환한다. [풀 검색](../source/src/audio_core/renderer/memory/pool_mapper.cpp#L27) |
| HID 컨트롤러·모션 | `HIDCore`, `NPad`, `SixAxis`의 읽기·쓰기 조회 5쌍 | 읽기 전용 조회에 ID 선택과 기본값을 남겼다. 쓰기 가능한 객체도 같은 컨트롤러·센서를 얻는다. [HID](../source/src/hid_core/hid_core.cpp#L40) · [NPad](../source/src/hid_core/resources/npad/npad.cpp#L1159) · [SixAxis](../source/src/hid_core/resources/six_axis/six_axis.cpp#L354) |
| Npad 스타일 | 두 함수의 리비전별 마스크와 오류 검사 | 일반 ARUID의 마스크는 `GetAvailableStyleset`에서 계산한다. 시스템 ARUID가 받던 전용 스타일 목록은 기존 함수에서 반환한다. [스타일 선택](../source/src/hid_core/resources/npad/npad_resource.cpp#L260) |
| Qt 입력 설정 | 플레이어·링콘·터치 설정의 키 이름, 플레이어·링콘의 축 표시 및 매핑 갱신 | 플레이어 구현에서 공통 동작을 옮겼다. 버튼 설명은 각 화면의 기존 포매터를 호출해 터보·반전 표기를 유지했다. [공통 입력 매핑](../source/src/yuzu/configuration/input_mapping_text.cpp#L14) |
| Vulkan 이미지 전환 | 블릿과 화면 출력의 `TransitionImageLayout` | 화면 출력 유틸리티의 구현을 두 경로가 호출한다. 접근 마스크와 기본 인수를 유지했다. [화면 출력 유틸리티](../source/src/video_core/renderer_vulkan/present/util.cpp#L50) |
| GPU 환경 변수 | `DM_VK_COPYBACK_FULL`을 직접 읽던 5곳 | 변수 존재 여부는 `full_copyback_requested`에서 판독한다. 복사 루틴의 첫 조회 캐시와 동기화 시 재조회는 호출자에 남겼다. 문자열 `0`도 켜짐이다. [판독 함수](../host/dm/windows/gfx_vk_core.c#L2966) |

전체 기록에서 `파일 삭제`를 선택하면 삭제한 경로와 각 백업의 현행 원본을, `구현 통합`을 선택하면 통합 전 진입점·판독식 42곳과 남긴 구현을 볼 수 있다. `변경 구간`에는 작업 직전 소스와 완료 시점 소스의 행 번호가 있다. [전체 기록](audits/PLATFORM_CLEANUP_2026-11-27.tsv)

## 남은 중복 후보

| 정적 비교 항목 | 정리 전 | 정리 후 |
|---|---:|---:|
| 비교한 자체 C·C++ 계열 소스와 헤더 | 3,110 | 3,081 |
| 같은 함수 본문 그룹 | 238 | 226 |
| 같은 switch 본문 그룹 | 33 | 28 |
| 두 곳 이상에서 직접 읽는 환경 변수 이름 | 103 | 102 |

주석·공백을 제외하고 함수 본문은 24토큰, switch 본문은 12토큰부터 비교했다. 전체 기록의 `후속 검토` 612행에 남은 함수·switch의 파일과 행을 실었다. 예를 들어 Qt와 SDL은 키 코드 체계가 다르고, 오디오 Aux와 Capture는 읽는 버퍼 주소가 다르다. 같은 문자열이나 비슷한 분기만 보고 호출자를 합치면 기능이 달라질 수 있다. [변경 전 조사](audits/CLEANUP_REMAINING_2026-11-27.tsv) · [변경 후 위치](audits/PLATFORM_CLEANUP_2026-11-27.tsv)

## 검증 결과

| 검증 | 결과 |
|---|---|
| Windows ARM64 Release | `tools/build_nx2.py build --jobs 4 --targets yuzu` 성공. 최종 실행 파일의 SHA-256은 `c9c7cadc4af190b2085a488fbdde625f1cda56649d2921e12b09b90c0c7dce3a` |
| 회귀 테스트 | 변경 전 119개, 변경 후 기존 119개와 신규 3개 모두 통과. 배포 설정의 `YUZU_TESTS=OFF`를 유지하고 같은 Release 라이브러리에 테스트 실행 파일을 별도 연결했다. 로컬 UDP 송수신도 포함했다. [오디오 입력 형식·오류 검사](../source/src/tests/audio_core/effect_updates.cpp) · [NCE 경계·재시도 검사](../source/src/tests/core/nce_patcher.cpp#L84) |
| 오디오 전후 비교 | 효과 6종 × 입력 2버전 × 매핑 조건 2개 × 연속 갱신 24회. 576회에서 파라미터 바이트, 사용 상태, 오류값과 주소가 일치 |
| 입력 설정 전후 비교 | 키 이름 6건, 두 버튼 포매터로 비교한 축 표시 288건, 매핑 변경 3건의 출력 297건 일치 |
| 자체 검사 | 아래 두 게임 모두 NCE 게스트 복귀 4/4, 패처 2/2, Vulkan 빈 제출 완료 |
| GO MODE | 같은 Release 설정 창에서 DLL이 없을 때 주소 0개·체크박스 비활성, 복구했을 때 주소 1개·체크박스 활성·연결 대기·QR 표시를 확인했다. 통신 모듈이 만든 QR은 49×49였다. 임시 프로필에서 확인 뒤 대기와 QR을 종료했다. 실물 휴대폰에서의 스캔·영상·입력은 미확인 |
| 오카리나 | 전후 모두 2560×1440 첫 프레임과 Vulkan 화면 제출 120회 이상 확인. GPU 장치 손실 기록 없음. 창 닫기 후 40초 안에 프로세스가 종료되지 않아 두 버전 모두 테스트 프로세스를 종료함 |
| 제노블레이드 2 | 전후 모두 3840×2160 첫 프레임과 Vulkan 화면 제출 120회 이상 확인. GPU 장치 손실 기록 없이 정상 종료 |

게임 확인 범위는 부팅, 첫 화면, 연속 제출과 창 닫기까지다. 실제 패드 조작, 오디오 청취, 장시간 플레이는 별도 실기 검증이 필요하다.

## 실험 스위치

Windows 실행 스크립트와 저장소의 `ctl.txt`가 사용하는 항목을 포함해 68개 스위치의 기본 동작, 설정값, 반영 시점과 소스 위치를 정리했다. 필터 가능한 전체 색인에는 Windows 빌드가 참조하는 소스에서 찾은 프로젝트 환경 변수 554개와 판독 위치 617곳을 실었다. [실험 스위치 표](EXPERIMENT_SWITCHES_WINDOWS.md) · [전체 환경 변수 색인](audits/EXPERIMENT_SWITCHES_WINDOWS_2026-11-27.tsv)
