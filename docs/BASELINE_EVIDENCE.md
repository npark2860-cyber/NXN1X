# NXN1X 모듈 분리 기준선 근거 (Baseline Evidence)

- 작성일: 2026-12-01
- 빌드 산출물: `build/release/bin/NXN1X.exe` + `nxn1x_nvn_sw1.dll` + `nxn1x_nvn_sw2.dll`

## 1. Switch 2 동결 모듈 (`modules/nvn_sw2/dm` → `nxn1x_nvn_sw2.dll`)

- **동결 커밋 (`SW2_FROZEN_SHA`):** `054bb87a3b74a35527c179f7f3bd77f310d76de7`
- **동결 파일 수:** `modules/nvn_sw2/dm/` 하위 **1,665개** (`baselines/nvn_sw2_files.sha256`)
- **보존 내역:** `2.5.1` 및 `11-30 ~ 12-01` Switch 2 검증 작업(OoT 액터 모션/Longshot, 컨트롤 블록 회수, 오클루전 `s3`, `s55` 순서 및 크기 보정)을 소스 수정 0바이트로 동결한다.

## 2. Switch 1 복원 모듈 (`modules/nvn_sw1/dm` → `nxn1x_nvn_sw1.dll`)

- **출발 커밋 (`SW1_BASELINE_SHA`):** `68d5e99185d086276e73eb43aa144fad468bf8b0` (`NXN1X 2.5`, 1,656개 파일)
- **선정 근거:**
  1. Switch 1의 핵심 기본 기능인 **2X 해상도 스케일링**, 제노블레이드 3 2X 벽 수정, 제노블레이드 3·왕국의 눈물·베요네타 3의 2X 30→60 DLSS-G 보간, 마리오 파티 잼버리 무비 지원이 완비된 기준본이다.
  2. `2.5.1` 이후 공통 호스트 변경으로 유입된 Switch 1 회귀(Arceus `s55` 크래시, 이후 dev 빌드의 베요네타 2 검은 사각형 등)가 배제된다.
  3. Switch 1 작업 시 `python tools/build_nx2.py build --targets nxn1x_nvn_sw1`로 `nxn1x_nvn_sw1.dll`만 수 초 내에 단독 빌드할 수 있으며 `nxn1x_nvn_sw2.dll`에는 일절 영향을 주지 않는다.
