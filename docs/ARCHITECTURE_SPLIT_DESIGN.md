# NXN1X 단일 실행 파일 모듈화 설계서 (`NXN1X.exe` + `nxn1x_nvn_sw1.dll` / `nxn1x_nvn_sw2.dll`)

- 작성일: 2026-12-01
- 대상: NXN1X / Windows ARM64 / NVIDIA RTX SPARK

## 1. 아키텍처 핵심 원칙

1. **단일 실행 파일 (`build/release/bin/NXN1X.exe`):** UI, 타이틀 로더, 오디오, 입력, NCE 실행기, Eden 셰이더/Vulkan 기반은 단일 실행 파일로 유지한다.
2. **기종별 백엔드 완전 격리 (`modules/nvn_sw1/dm`, `modules/nvn_sw2/dm`):**
   - `nxn1x_nvn_sw1.dll`: `NXN1X 2.5`(`68d5e99`) 기준 NVN1·2X 스케일링·DLSS-G·GPU 메모리/Replay 백엔드. 단독 재빌드(`--targets nxn1x_nvn_sw1`) 가능.
   - `nxn1x_nvn_sw2.dll`: `054bb87` 기준 검증된 Switch 2 NVN2 백엔드. `baselines/nvn_sw2_files.sha256`로 1,665개 파일 무수정 동결.
3. **동적 모듈 바인딩 (`NvnBackendLoader`):** 타이틀 부팅 시 `main.npdm` ACID 판별로 결정된 기종에 해당하는 단일 DLL만 `LoadLibraryW`로 로드하여 57개 심볼 디스패치 테이블을 바인딩한다. 반대 기종의 DLL은 프로세스 주소 공간에 로드되지 않는다.
4. **기종 정책 및 파이프라인 캐시 분리:**
   - `source/src/core/platform_policy/`에서 기종별 게스트 메모리 레이아웃(4~8 GiB vs 12 GiB) 및 카운터 주파수(`CNTFRQ` vs `Switch2CNTFRQ`)를 캡슐화한다.
   - Switch 2는 기존 `*.v24.bin` 파이프라인 캐시를 그대로 유지하고, Switch 1은 `*.sw1.v24.bin`을 사용하여 상호 캐시 오염을 차단한다.
