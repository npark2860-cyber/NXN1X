# Windows 실험 스위치

Windows ARM64 실행기에서 쓰는 설정과 렌더링·입력·NCE 진단 설정을 정리했다. 기본값은 환경 변수를 설정하지 않고 실행했을 때의 동작이다. 타이틀, GPU 또는 사용자 그래픽 설정에 따라 바뀌는 값은 표에 조건을 적었다.

아래 68개는 값과 판독 시점을 구현에서 확인했다. 저장소 루트의 실행 스크립트에 등장하는 21개와 실험 기록 파일 ctl.txt에 등장하는 27개를 모두 포함한다. Release 컴파일 목록과 Ninja가 기록한 포함 헤더에서 찾은 프로젝트 환경 변수 554개는 판독 위치별로 검색할 수 있다. 전체 색인에서 기본값·값·시점이 빈 칸이면 해당 위치와 판독식만 확인한 항목이다. 조건부 진단 코드도 소스 검색에 포함된다. [Windows 환경 변수 전체 색인](audits/EXPERIMENT_SWITCHES_WINDOWS_2026-11-27.tsv)

## 값을 적용하는 방법

한 번만 읽는 설정은 게임을 시작하기 전에 지정한다. PowerShell에서 예를 들어 `$env:DM_VK_PARALLEL = "2"`로 설정하고 같은 창에서 실행한다. 다음 실행을 기본값으로 돌리려면 `Remove-Item Env:DM_VK_PARALLEL`로 환경 변수를 해제한다.

실행 중 바꿀 수 있는 항목은 `DM_CTL`이 가리키는 파일 끝에 `env NXN1X_VB_MIRROR=0`처럼 한 줄을 추가하고 줄바꿈까지 저장한다. Windows 판독기는 GPU 제출 때 새로 완성된 줄을 순서대로 읽는다. 처음 한 번만 캐시하는 옵션에는 다음 실행 때 값을 지정한다. [gfx_vk_exec.c 780](../host/dm/windows/gfx_vk_exec.c#L780)

GO MODE는 실행 폴더의 `NXN1X-Go.cmd`로 시작할 수 있다. 연결 체크박스가 비활성이라면 실행 파일 옆 호스트 DLL과 선택한 PC 주소를 확인한다. [휴대폰 연결과 호스트 복구](PLATFORM_CLEANUP_2026-11-27.md#go-mode의-휴대폰-연결)

## 실행·기록

| 스위치 | 기본 동작 | 설정값 | 반영 시점 | 용도와 근거 |
|---|---|---|---|---|
| `DM_CTL` | 파일 제어 꺼짐 | 제어 파일 경로 | 첫 GPU 제출에서 경로 고정, 이후 약 100ms 간격 확인 | 완성된 줄의 `env 이름=값`을 순서대로 적용. [gfx_vk_exec.c 786](../host/dm/windows/gfx_vk_exec.c#L786) |
| `DM_CTL_FROM_END` | 처음부터 | 0 처음부터, 1 기존 줄 건너뜀 | 제어 파일을 처음 읽을 때 | 이전 실행의 명령을 다시 적용할지 선택. [gfx_vk_exec.c 797](../host/dm/windows/gfx_vk_exec.c#L797) |
| `DM_NVN_TSV` | 파일 기록 꺼짐 | 출력 TSV 경로 | NVN 기록 초기화 | NVN 호출 통계를 파일로 기록. [hle_nvn.c 64](../host/dm/gfx/nvn/hle_nvn.c#L64) |
| `NXN1X_THREADCPU` | 끔 | 1 켬, 0 끔 | 스레드 CPU 계측 첫 조회 | 게스트 스레드의 실행·대기 시간 기록. [sv1.cpp 520](../source/src/core/nvn/sv1.cpp#L520) |
| `NXN1X_NCE_SELFTEST` | 끔 | 1 켬, 0 끔 | NCE 초기화 | 게스트 복귀와 패처 자체 검사 실행. [arm_nce_windows.cpp 2142](../source/src/core/arm/nce/arm_nce_windows.cpp#L2142) |
| `EDEN_NCE_STATS` | 끔 | 1 켬, 0 끔 | 통계 첫 조회에 고정 | NCE에서 게스트 실행을 빠져나온 원인과 트랩 통계. [windows_nce_stats.h 62](../source/src/core/arm/nce/windows_nce_stats.h#L62) |
| `NXN1X_NVN_GATE_TRACE` | 끔 | 1 켬, 0 끔 | NVN 게이트 구성 | NVN 진입과 함수 이름 조회를 기록. [nvn_gate.cpp 432](../source/src/core/nvn/nvn_gate.cpp#L432) |
| `NXN1X_NVN_VK_SELFTEST` | 끔 | 1 켬, 0 끔 | Vulkan 장치 연결 | 게임 실행 전 NVN 초기화와 빈 GPU 제출 검사. [nvn_bridge_device.cpp 170](../source/src/video_core/renderer_vulkan/nvn_bridge_device.cpp#L170) |
| `DM_REALTIME_PATCH` | 대상 빌드에서 켬 | 1 켬, 0 끔 | NSO 로드 | 지원하는 타이틀 빌드에 실시간 진행률 패치 적용. [nso.cpp 402](../source/src/core/loader/nso.cpp#L402) |
| `NXN1X_GO_MODE` | 도구 메뉴에서 숨김 | 1로 시작하는 값은 표시, 미설정·0은 숨김 | 메인 창 초기화 때 한 번 | 도구 메뉴의 GO MODE, 페어링 화면과 상태 조회 활성화. 기기 연결에는 호스트 DLL 필요. [main_window.cpp 441](../source/src/yuzu/main_window.cpp#L441) |
| `NXN1X_DLSSMAP` | 끔 | 1 켬, 0 끔 | 첫 프레젠트에서 한 번 | DLSS 정보 기록기(기록 전용). 프레젠트마다 한 줄을 남기고 캡처를 기다림. 모듈별 파일 [sw1](../modules/nvn_sw1/dm/windows/gfx_vk_dlssmap.inc), [sw2](../modules/nvn_sw2/dm/windows/gfx_vk_dlssmap.inc). 사용법은 [DLSSMAP.md](DLSSMAP.md) |
| `NXN1X_DLSSMAP_DIR` | 없음 (기록 안 함) | 기록 폴더 경로 | 첫 프레젠트에서 한 번 | `dlssmap.jsonl`, `blobs.bin`, `samples.bin`, `status.txt`가 놓이는 곳. `RUN_DLSSMAP.cmd`가 설정 |
| `NXN1X_DLSSMAP_TRIGGER` | `<기록 폴더>/capture.trigger` | 트리거 파일 경로 | 첫 프레젠트에서 경로 고정, 이후 6프레젠트마다 확인 | 이 파일이 생기면 수동 캡처 세트를 시작하고 파일을 지움 |

## 메모리·GPU

| 스위치 | 기본 동작 | 설정값 | 반영 시점 | 용도와 근거 |
|---|---|---|---|---|
| `NXN1X_POOL_MODE` | import | import, copy, hybrid, auto | 풀 모드 첫 조회에 고정 | 게스트 메모리를 가져오거나 복사. auto는 N1X에서 copy 선택. [gfx_vk_core.c 1506](../host/dm/windows/gfx_vk_core.c#L1506) |
| `NXN1X_POOL_SELFTEST` | 끔 | 1 켬, 0 끔 | NVN Vulkan 자체 검사 중 | 메모리 풀 복사 경로 검사. 자체 검사 진입도 필요. [gfx_vk_core.c 220](../host/dm/windows/gfx_vk_core.c#L220) |
| `DM_NVN_GPU_OWN_AFTER_CPU` | 끔 | 1 켬, 0 끔 | 첫 조회에 고정 | CPU가 쓴 뒤 GPU가 만든 텍스처의 소유권 처리 비교. [hle_nvn.c 608](../host/dm/gfx/nvn/hle_nvn.c#L608) |
| `DM_NVN_CTL_RECLAIM` | 1 | 0 끔 | 첫 조회에 고정 | 게임 콜백이 답한 블록 위로 게임이 컨트롤 메모리를 다시 주면, 호스트가 빌려준 컨트롤 블록을 다시 씀(0: 예전처럼 회수 안 함, 256 MB에서 FATAL). [hle_nvn.c 1896](../host/dm/gfx/nvn/hle_nvn.c#L1896) |
| `DM_S55_FIT` | 1 | 0 끔 | 첫 조회에 고정 | s55order로 기다리던 레코드가 게임이 준 새 청크에 안 들어가면 그 레코드부터 호스트 세그먼트로 보냄(0: 2.5.1처럼 콜백을 다시 요청, 아르세우스 1 KB 청크에서 무한 콜백). [hle_nvn.c 1763](../host/dm/gfx/nvn/hle_nvn.c#L1763) |
| `DM_VK_GPUW_CPU_AFTER` | 켬 | 1 켬, 0 끔 | 첫 조회에 고정 | GPU가 쓴 범위를 CPU가 나중에 다시 쓰면 CPU 소유로 판정. [gfx_vk_tex.c 2678](../host/dm/windows/gfx_vk_tex.c#L2678) |
| `DM_VK_GPUW_RANGE` | 켬 | 1 켬, 0 끔 | 첫 조회에 고정 | GPU가 쓴 메모리 범위 추적. [gfx_vk_tex.c 2677](../host/dm/windows/gfx_vk_tex.c#L2677) |
| `DM_VK_COPYBACK_FULL` | 끔 | 변수 해제 시 끔. 0을 포함해 값을 설정하면 켬 | 복사 루틴은 첫 조회에 고정. 동기화 경로는 재조회 | 전체 풀 되읽기와 범위별 되읽기 비교. 실행 전 설정. [gfx_vk_core.c 2967](../host/dm/windows/gfx_vk_core.c#L2967) |
| `DM_VK_S56` | 왕국의 눈물·제노블레이드 3 켬, 그 외 기본 끔 | 1 켬, 0 끔 | 프로필 키 첫 조회 | 렌더 타깃을 게스트 메모리에 되써서 게스트가 결과를 읽게 함. [nvnh_rt.c 105](../host/dm/nxn1x/nvnh_rt.c#L105) |
| `NXN1X_VB_MIRROR` | 켬 | 1 켬, 0 끔 | 제출 시 환경 변경 반영 | 버텍스·인덱스를 장치 로컬 미러에서 읽기. [gfx_vk_exec.c 832](../host/dm/windows/gfx_vk_exec.c#L832) |
| `NXN1X_IDX_MIRROR` | 끔 | 1 켬, 0 끔 | 제출 시 환경 변경 반영 | 인덱스를 CPU로 복사한 버퍼에 바인딩. [gfx_vk_exec.c 831](../host/dm/windows/gfx_vk_exec.c#L831) |
| `NXN1X_VTX_MIRROR` | 끔 | 1 켬, 0 끔 | 제출 시 환경 변경 반영 | 버텍스 스트림을 드라이버가 할당한 링 버퍼에 복사. [gfx_vk_exec.c 834](../host/dm/windows/gfx_vk_exec.c#L834) |
| `NXN1X_VTX_PULL` | 끔 | 1 켬, 0 끔 | 환경 변경 후 다음 화면 제출 | 셰이더에서 버텍스 데이터를 가져오는 경로 비교. [gfx_vk_exec.c 833](../host/dm/windows/gfx_vk_exec.c#L833) |

## 리플레이·가시성

| 스위치 | 기본 동작 | 설정값 | 반영 시점 | 용도와 근거 |
|---|---|---|---|---|
| `DM_VK_ASYNC` | 오카리나·동키콩 바난자 1, 그 외 0 | 0 게임 스레드, 1 별도 스레드 | 실행 중 프레임 경계 | NVN 명령을 재생할 스레드 선택. [hle_nvn.c 2158](../host/dm/gfx/nvn/hle_nvn.c#L2158) |
| `DM_VK_PARALLEL` | 동키콩 바난자 4, 오카리나 2, 그 외 0 | 0 끔, 1~6 워커 수 | 워커 생성 시 | Vulkan 명령 버퍼의 병렬 기록. [gfx_vk_core.c 4049](../host/dm/windows/gfx_vk_core.c#L4049) |
| `DM_VK_PARALLEL_SELFTEST` | 끔 | 0 끔, 1 기본, 2 부하 검사 | 병렬 워커 생성 시 | 병렬 기록 경로 자체 검사. [gfx_vk_core.c 4051](../host/dm/windows/gfx_vk_core.c#L4051) |
| `DM_VK_PASS_TIMES` | 봉인전기 켬, 그 외 끔 | 1 켬, 0 끔 | Vulkan 쿼리 풀 생성 시 | 렌더 패스별 GPU 타임스탬프 수집. [gfx_vk_core.c 3664](../host/dm/windows/gfx_vk_core.c#L3664) |
| `DM_VK_REPLAYDIAG` | 끔 | 1 켬, 0 끔 | 첫 조회에 고정 | GPU 리플레이 진단 기록. [hle_nvn.c 2074](../host/dm/gfx/nvn/hle_nvn.c#L2074) |
| `DM_VK_OCC2` | s3 (모든 게임, occs3all 12-01) | 0, s1, s2, s3 | 오클루전 쿼리 초기화 | 가시성 쿼리 구현 단계 선택. 필요한 GPU 기능이 없으면 기존 경로 사용. [gfx_vk_core.c 5558](../host/dm/windows/gfx_vk_core.c#L5558) |
| `DM_VK_OCCDIAG` | 끔 | 1 켬, 0 끔 | 제출 시 환경 변경 반영 | 오클루전 계측을 600회 화면 제출마다 기록. [gfx_vk_exec.c 846](../host/dm/windows/gfx_vk_exec.c#L846) |
| `DM_VK_RC_OCC` | 켬 | 1 실제 값, 0 미확정 처리 | 제출 시 환경 변경 반영 | 조건부 그리기가 실제 가시성 결과를 사용하도록 지정. [gfx_vk_exec.c 845](../host/dm/windows/gfx_vk_exec.c#L845) |
| `DM_VK_S63` | 0 | 0 기본, 1 연속 배리어 생략, 2 소스 접근을 쓰기로 제한, 3 둘 다 | GPU 제출에서 환경 변경 반영 | 전체 메모리 배리어의 중복과 접근 마스크 비교. [gfx_vk_exec.c 879](../host/dm/windows/gfx_vk_exec.c#L879) |
| `DM_VK_S64` | 타이틀 배리어 정책이 2면 2, 그 외 0 | 0 끔, 1 배리어 연기, 2 텍스처 무효화를 조건부로 연기 | GPU 제출에서 환경 변경 반영 | 같은 렌더 패스를 유지할 수 있는 배리어 정책 비교. [gfx_vk_exec.c 881](../host/dm/windows/gfx_vk_exec.c#L881) |
| `DM_VK_PARALLEL_DRY` | 워커가 있으면 사전 분석 사용, 그 외 끔 | 1 사전 분석 켬, 0 자동 | 명령 목록 처리 때 환경 변경 반영 | 워커가 없을 때도 명령 목록 분할과 판정 결과 검사. [gfx_vk_exec.c 6837](../host/dm/windows/gfx_vk_exec.c#L6837) |
| `DM_VK_PARALLEL_SERIALSEG` | 끔 | 1 강제, 0 자동 | 명령 목록 처리 때 환경 변경 반영 | 분할한 구간을 리플레이 스레드에서 직렬 처리. 워커 수 설정보다 우선. [gfx_vk_exec.c 6837](../host/dm/windows/gfx_vk_exec.c#L6837) |

## 오카리나·화면

| 스위치 | 기본 동작 | 설정값 | 반영 시점 | 용도와 근거 |
|---|---|---|---|---|
| `DM_VK_OOT_DLSS` | 오카리나·NVIDIA·DLSS SR 설정이 모두 맞으면 켬 | 1 켬, 0 끔 | 게스트 지터 패치는 NSO 로드, 렌더러는 설정 변경 시 | 게임 업스케일 경로를 DLSS SR로 대체. 두 경로를 함께 시험할 때는 재시작. [gfx_vk_exec.c 5065](../host/dm/windows/gfx_vk_exec.c#L5065) · [nso.cpp 569](../source/src/core/loader/nso.cpp#L569) |
| `DM_VK_OOT_ACTOR` | 켬 (DLSS가 도는 오카리나에서만) | 0 끔 | 실시간 (DM_CTL) | 롱샷 액터 모션 통째 포팅: 스킨 그리기를 이번·이전 프레임 뼈로 다시 그려 자기 모션을 넣고, 숨은 메시(색 없이 깊이만 3프레임)의 깊이 그리기를 뺌. 0이면 둘 다 끔(카메라 모션만). [gfx_vk_ootdl_actor.inc 65](../host/dm/windows/gfx_vk_ootdl_actor.inc#L65) · [gfx_vk_ootdl_longshot.cpp](../host/dm/windows/gfx_vk_ootdl_longshot.cpp) |
| `DM_VK_CS_SKIP` | 켬 (모든 게임) | 0 끔 | 시작 시 한 번 | 롱샷 방식 compute 디스패치: 파이프라인이 아직 빌드 중이면 처음 한 번만 최대 500ms 기다리고 그 디스패치와 이후 디스패치를 뺌(로그 "csskip:"). 0이면 빌드가 끝날 때까지 기다림(이전 동작). [gfx_vk_eden.inc 496](../host/dm/windows/gfx_vk_eden.inc#L496) |
| `DM_VK_OOT_DLSS_DEBUG` | 끔 | motion: 모션 보기 | 실시간 (DM_CTL) | 진단. OoT DLSS 입력 색 대신 모션 벡터를 보여 줌(빨강 = 좌우, 초록 = 위아래, 16px에서 최대, 파랑 = 깊이). 롱샷 RX_VK_DLSS_DEBUG=motion 그대로. MOTION_VIEW.cmd로 켜고 끔. [gfx_vk_exec.c 6388](../host/dm/windows/gfx_vk_exec.c#L6388) |
| `DM_VK_OOT_ACTOR_DIAG` | 끔 | 1 켬 | 실시간 (DM_CTL) | 진단. 칼집(1c2e997a2edb685c)과 방패(02f3286e93dfbe3b) 그리기를 30패스마다 한 줄씩 기록: 장면 여부, 이전 포즈 짝, 다시 그렸는지, 원점, 위치, 뼈 이동량. [gfx_vk_ootdl_actor.inc 429](../host/dm/windows/gfx_vk_ootdl_actor.inc#L429) |
| `DM_VK_OOT_ACTOR_TOL` | 64 | 깊이 float 단계 수 | 실시간 (DM_CTL) | 진단. 액터 모션이 다시 그린 픽셀을 그 그리기 것으로 보는 장면 깊이와의 차이(롱샷 RX_VK_DLSS_ACTOR_TOL). 크게 하면 깊이 비교에서 버려지는지 확인 가능. [gfx_vk_ootdl_actor.inc 237](../host/dm/windows/gfx_vk_ootdl_actor.inc#L237) |
| `DM_VK_OOTDLSS_SURVEY` | 끔 | 1 켬, 0 끔 | 첫 조회에 고정 | 업스케일 패스와 리소스 조사. [gfx_vk_exec.c 1760](../host/dm/windows/gfx_vk_exec.c#L1760) |
| `DM_VK_OOT_DESC_DIAG` | 끔 | 1 켬, 0 끔 | 제출 시 환경 변경 반영 | Castle Town의 텍스처·샘플러 선택 기록. [gfx_vk_exec.c 848](../host/dm/windows/gfx_vk_exec.c#L848) |
| `DM_VK_EXPOSURE_METER` | 대상 타이틀에서 켬 | 정확히 1 켬, 0 끔 | 대상 타이틀에서 최초 1회 | 노출 측정값의 0 보정. [gfx_vk_core.c 6546](../host/dm/windows/gfx_vk_core.c#L6546) · [nvn_exposure_meter.h 74](../host/dm/windows/nvn_exposure_meter.h#L74) |
| `DM_VK_EXPOSURE_HOLD` | 노출 보정이 켜지면 켬 | 정확히 1 켬, 0 끔 | 노출 처리 최초 1회 | 노출 측정값 유지. [gfx_vk_core.c 6546](../host/dm/windows/gfx_vk_core.c#L6546) · [nvn_exposure_meter.h 74](../host/dm/windows/nvn_exposure_meter.h#L74) |
| `DM_VK_EXPOSURE_TRACE` | 끔 | 정확히 1 켬, 0 끔 | 노출 처리 최초 1회 | 노출 측정 추적. [gfx_vk_core.c 6547](../host/dm/windows/gfx_vk_core.c#L6547) · [nvn_exposure_meter.h 74](../host/dm/windows/nvn_exposure_meter.h#L74) |
| `DM_VK_EXPOSURE_WAIT_US` | 0 | 0 끔, 1~4000 마이크로초 | 노출 처리 최초 1회 | GPU 노출 샘플을 기다리는 시간. 범위 밖은 끔. [gfx_vk_core.c 6547](../host/dm/windows/gfx_vk_core.c#L6547) · [nvn_exposure_meter.h 74](../host/dm/windows/nvn_exposure_meter.h#L74) |
| `DM_VK_OOT_FLASH_TRACE` | 포터블 추적 표식이 있으면 켬 | 정확히 1 켬. 0이어도 표식이 있으면 켬 | 첫 조회에 고정 | 화면 번쩍임이 발생하는 합성 단계를 추적. [gfx_vk_core.c 4536](../host/dm/windows/gfx_vk_core.c#L4536) |
| `DM_VK_OOT_FLASH_FILE` | 포터블 추적 시 자동 로그 | 출력 파일 경로 | 추적 로그를 처음 열 때 | 프레임별 추적 결과를 별도 파일에 기록. [nvn_oot_flash_log.inc 60](../host/dm/windows/nvn_oot_flash_log.inc#L60) |
| `DM_VK_OOT_BILERP` | 오카리나 자동, 게임의 자체 경로가 작동하면 대체 중지 | 1 강제, 0 끔, 해제 시 자동 | 업스케일 처리 때 환경 변경 반영 | 게임 업스케일러와 이중선형 보간 결과 비교. [gfx_vk_exec.c 6011](../host/dm/windows/gfx_vk_exec.c#L6011) |

## Switch 2 진단

| 스위치 | 기본 동작 | 설정값 | 반영 시점 | 용도와 근거 |
|---|---|---|---|---|
| `EDEN_NX2_AUTO_STUB` | 환경변수 강제 허용 꺼짐 | 변수 있음 켬, 해제 끔 | 서비스의 각 경로 첫 조회 | 미구현 서비스 자동 응답 허용. 기존 설정·타이틀 조건도 적용. [service.cpp 72](../source/src/core/hle/service/service.cpp#L72) |
| `EDEN_NX2_IPC_TRACE` | 끔 | 변수 있음 켬, 해제 끔 | IPC·TIPC 각각 첫 호출 | 서비스 명령과 결과 추적. [service.cpp 76](../source/src/core/hle/service/service.cpp#L76) |
| `EDEN_NX2_TRACE_DST` | 0 | 16진수 GPU 시작 주소, 0 끔 | 2D·DMA 엔진 각각 첫 전송 | 지정 주소에서 시작하는 32 MiB 범위의 쓰기 추적. [copy_trace.h 13](../source/src/video_core/engines/copy_trace.h#L13) |
| `EDEN_NX2_RT_TRACE` | 끔 | 변수 있음 켬, 해제 끔 | 2D·DMA 엔진 각각 첫 전송 | 렌더 타깃 복사 추적. [copy_trace.h 23](../source/src/video_core/engines/copy_trace.h#L23) |
| `EDEN_NX2_READ_CHECK` | 0 | 10진수 검사 간격, 0 끔 | 정적 초기화와 GPU 생성 | GPU 되읽기 검사 간격 지정. [nx2_async_readback.h 37](../source/src/video_core/nx2_async_readback.h#L37) |
| `EDEN_NX2_DMA_READ_VERIFY` | 끔 | 변수 있음 켬, 해제 끔 | 정적 초기화와 GPU 생성 | DMA 되읽기 검증. [nx2_async_readback.h 41](../source/src/video_core/nx2_async_readback.h#L41) |
| `EDEN_NX2_LIST_HLE_VERIFY` | 끔 | 변수 있음 켬, 해제 끔 | 정적 초기화와 GPU 생성 | 목록의 HLE 처리 결과 검증. [nx2_list_grid.h 69](../source/src/video_core/nx2_list_grid.h#L69) |
| `EDEN_DEPTH_EQUAL_RELAX` | 0 | 진단 빌드에서 0 원래 비교, 1 ≤, 2 ≥, 3 스토리지 쓰기 경로 | 각 판정 함수 첫 조회 | 깊이 비교 조건을 변경해 렌더링 차이를 확인. [maxwell_to_vk.cpp 618](../source/src/video_core/renderer_vulkan/maxwell_to_vk.cpp#L618) |

## 패스·셰이더 추적

| 스위치 | 기본 동작 | 설정값 | 반영 시점 | 용도와 근거 |
|---|---|---|---|---|
| `DM_VK_TRACE_PASS` | −1 끔 | 0 이상 패스 번호, −2 패스·디스패치 목록, −1 끔 | GPU 제출에서 환경 변경 반영 | 특정 패스의 그리기 호출 또는 제출의 패스 목록 기록. [gfx_vk_exec.c 853](../host/dm/windows/gfx_vk_exec.c#L853) |
| `DM_VK_TRACE_SIZE` | 끔 | 너비x높이, 선택적으로 :포맷[:포맷] 및 #건너뛸횟수 | 환경 변경 뒤 일치하는 패스 | 크기와 포맷이 맞는 패스를 한 번 추적. [gfx_vk_exec.c 876](../host/dm/windows/gfx_vk_exec.c#L876) |
| `DM_VK_TRACE_FRAME` | 끔 | 너비x높이[:포맷[:포맷]], 0 끔 | 환경 변경 뒤 대상 제출 | 한 제출 안에서 조건을 만족하는 패스들의 그리기를 추적. [gfx_vk_exec.c 875](../host/dm/windows/gfx_vk_exec.c#L875) |
| `DM_VK_TRACE_CS` | 끔 | 쉼표로 구분한 16진 셰이더 키 | 계산 디스패치에서 환경 변경 반영 | 전체 키 또는 하위 32비트가 일치하는 계산 셰이더의 그룹과 바인딩 기록. [gfx_vk_exec.c 4851](../host/dm/windows/gfx_vk_exec.c#L4851) |
| `DM_VK_TRACE_CSIMG` | 끔 | 0 끔, 1 선별, 2 모든 키 | 계산 디스패치에서 환경 변경 반영 | NVN2 계산 셰이더의 이미지 바인딩을 키별 최대 세 번 기록. [gfx_vk_exec.c 5012](../host/dm/windows/gfx_vk_exec.c#L5012) |
| `DM_VK_TRACE_DISPATCH` | 끔 | 16진 계산 셰이더 키[#횟수], 기본 1회 | 계산 디스패치에서 새 값 확인 | 지정한 키에 맞는 디스패치에서 상세 추적 활성화. [gfx_vk_exec.c 5501](../host/dm/windows/gfx_vk_exec.c#L5501) |
| `DM_VK_SKIP_FS` | 끔 | 16진 셰이더 키[@패스]를 쉼표로 지정, 최대 8개 | GPU 제출에서 환경 변경 반영 | 해당 셰이더를 쓰는 그리기를 건너뛰어 화면에 기여하는 부분 확인. [gfx_vk_exec.c 854](../host/dm/windows/gfx_vk_exec.c#L854) |
| `DM_VK_X_TEXFS` | 끔 | 16진 프래그먼트 키[:16진 바인딩 마스크], 생략 시 모든 바인딩 | GPU 제출에서 환경 변경 반영 | 선택한 텍스처를 더미 뷰로 바꿔 해당 셰이더의 입력 비교. [gfx_vk_exec.c 892](../host/dm/windows/gfx_vk_exec.c#L892) |
| `DM_VK_X_SC1` | 끔 | 1 켬, 0 끔 | GPU 제출에서 환경 변경 반영 | 그리기 가위 영역을 첫 픽셀 하나로 줄여 비용 비교. [gfx_vk_exec.c 886](../host/dm/windows/gfx_vk_exec.c#L886) |
| `DM_VK_DEPTH_EQ` | 0 | 양수는 깊이 바이어스 단위, 0 끔 | GPU 제출에서 지정된 값 반영, 끌 때 0 사용 | 쓰기 없는 EQUAL 깊이 테스트의 비교 방향과 바이어스 실험. [gfx_vk_exec.c 888](../host/dm/windows/gfx_vk_exec.c#L888) |
| `DM_VK_OPLOG` | 끔 | 너비x높이, 0 끔 | GPU 제출에서 환경 변경 반영 | 해당 크기의 다음 렌더 타깃 설정 구간을 최대 여덟 번 골라 명령별 횟수 기록. [gfx_vk_exec.c 858](../host/dm/windows/gfx_vk_exec.c#L858) |

## 덤프·메모리 관찰

| 스위치 | 기본 동작 | 설정값 | 반영 시점 | 용도와 근거 |
|---|---|---|---|---|
| `DM_VK_PASSDUMP` | 끔 | 1 다음 제출 캡처, 0 대기 | 덤프가 비활성일 때 제출 경계에서 한 번 소비 | 렌더 패스의 출력 기록. 시작 후 스위치를 0으로 되돌림. [gfx_vk_exec.c 2398](../host/dm/windows/gfx_vk_exec.c#L2398) |
| `DM_VK_PASSDUMP_SKIP` | 0 | 앞에서 건너뛸 패스 수 또는 시작 크기 너비x높이 | PASSDUMP를 시작할 때 | 패스 덤프의 시작 위치 지정. [gfx_vk_exec.c 2400](../host/dm/windows/gfx_vk_exec.c#L2400) |
| `DM_VK_PASSDUMP_SIZE` | 크기 필터 없음 | 쉼표로 구분한 너비x높이 목록, 0 필터 해제, ndsr 계열 전용 모드 | PASSDUMP를 시작할 때 | 덤프할 출력 크기 또는 NDSR 통계 대상으로 제한. [gfx_vk_exec.c 2402](../host/dm/windows/gfx_vk_exec.c#L2402) |
| `DM_VK_TEXDUMP` | 끔 | 16진 풀주소+16진 오프셋 | PASSDUMP를 시작할 때 | 실제로 사용된 텍스처 중 위치가 일치하는 이미지를 덤프. [gfx_vk_exec.c 2403](../host/dm/windows/gfx_vk_exec.c#L2403) |
| `DM_VK_WATCH` | 끔 | 16진 풀 오프셋[#횟수], 기본 20회, 0 끔 | GPU 제출에서 새 값 반영 | 해당 위치의 이미지가 렌더 타깃·샘플·복사에 쓰일 때 기록. [gfx_vk_exec.c 859](../host/dm/windows/gfx_vk_exec.c#L859) |
| `DM_VK_HWWATCH` | 끔 | 16진 주소 하나 또는 두 개를 쉼표로 지정, 선택적으로 #횟수, 기본 16회, 0 끔 | GPU 제출에서 값이 바뀔 때 | Windows 하드웨어 감시점으로 게스트 주소의 접근 추적. [gfx_vk_exec.c 870](../host/dm/windows/gfx_vk_exec.c#L870) |

오카리나·동키콩의 리플레이 기본값과 타이틀별 GPU 되쓰기는 호스트의 타이틀 표에서 확인할 수 있다. 이전 배포 문서의 수치와 차이가 있는 항목에는 현재 코드값을 썼다. [nvnh_rt.c 49](../host/dm/nxn1x/nvnh_rt.c#L49) · [nvnh_rt.c 65](../host/dm/nxn1x/nvnh_rt.c#L65)
