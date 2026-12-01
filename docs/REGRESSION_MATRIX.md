# NXN1X 기종별 회귀 검사 매트릭스 (Regression Matrix)

- 모든 실기 검증(`G3`, `G4`)은 RTX SPARK 실기에서 동일 타이틀 버전·업데이트·드라이버·재현 구간으로 확인한다.
- 빌드 통과(`G1`)나 정적/단위 검사 통과(`G0`, `G2`)만으로 실기 상태를 `PASS`로 표기하지 않으며, 실기 확인 전 항목은 반드시 `PENDING`으로 유지한다.

## 1. 검증 게이트 요약

| 게이트 | 대상 | 현재 상태 | 검증 수단 |
|---|---|---|---|
| `G0` — 소스 격리 및 동결 | `engines/switch1`, `engines/switch2`, `config/`, `baselines/` | 구현 대상 | `check_frozen_core.py`, `check_allowed_paths.py`, `check_core_dependencies.py`, `check_common_versions.py` |
| `G1` — 독립 빌드 | `build/switch1`, `build/switch2` | 실행 대상 | `tools/build_core.py`, `verify_core_build.py` (Streamline DLL·zbic·독립 아티팩트 포함) |
| `G2` — 정적/단위 검사 | 아키텍처 가드레일(양성·음성), 경로 격리, 타이틀 판별 | 실행 대상 | `pytest` / `unittest` (`tests/architecture/`) |
| `G3` — 실기 동작 | 아래 기종별 대표 타이틀 | `PENDING` | 사용자 RTX SPARK 구동 확인 |
| `G4` — 실기 성능 | 기준 해상도(SW1 2X / SW2 1X) frametime·메모리 | `PENDING` | 사용자 RTX SPARK 구동 및 로그 확인 |

## 2. Switch 2 동결 코어 (`engines/switch2`) 실기 회귀 매트릭스

| 분야 | 대표 타이틀 | 확인 항목 | 상태 |
|---|---|---|---|
| 기본 부팅 / 성능 | Donkey Kong Bananza (`040074A01BF12000`) | 부팅, 지형 렌더링, 60 FPS 유지 | `PENDING` |
| 기본 부팅 / 비동기 Replay | Mario Kart World (`0400C3F00006E000`) | 첫 레이스 진입 시 스톨 없음, 정상 주행 | `PENDING` |
| 조명 / 오클루전 / 모션 | Zelda: Ocarina of Time SW2 (`0400486024DEC000`) | 코키리 숲 조명/깜박임, DLSS 액터 모션 | `PENDING` |
| 조건부 렌더링 / `s55` | Mario Tennis Fever (`0400D4201C6EA000`) | 캐릭터 실루엣 정상, 명령 메모리 확장 시 벽 누락 없음 | `PENDING` |
| 마우스 센서 / 오클루전 | Red Dead Redemption SW2 (`040000B0196AA000`) | 원경 NPC 표시(`s3`), JCMS 마우스 조준 | `PENDING` |

## 3. Switch 1 복원 코어 (`engines/switch1` — 2.5 기준본) 실기 회귀 매트릭스

| 분야 | 대표 타이틀 | 확인 항목 | 상태 |
|---|---|---|---|
| 2X 기본 / Copy 풀 / DLSS-G | Bayonetta 3 (`01004A4010FEA000`) | 2X 렌더링, depth/storage 일관성, 30→60 보간 | `PENDING` |
| 2X Persist / DLSS-G | Xenoblade Chronicles 3 (`010074F013262000`) | 2X 4K 벽/지형 정상 표시, 세이브 썸네일, 30→60 보간 | `PENDING` |
| 2X Strict / 조건부 Clear | Zelda: Tears of the Kingdom (`0100F2C0115B6000`) | 2X 지형 타일 write-back, 조건부 clear, 30→60 보간 | `PENDING` |
| 1X/2X 기본 | Zelda: Breath of the Wild (`01007EF00011E000`) | `Z4_LINEAR_WB`, 기본 필드 렌더링 | `PENDING` |
| `2.5.1` 회귀 해소 확인 | Pokemon Legends Arceus (`01001F5010DFA000`) | 부팅 후 ~17초 구간 크래시 재발 여부 | `PENDING` |
| post-`2.5.1` 회귀 해소 확인 | Bayonetta 2 (`01007960049A0000`) | 오브젝트 검은 사각형 현상 해소 여부 | `PENDING` |
| 추가 복원 후보 | FF Resonance (`0100B8A026F14000`), 대재앙의 시대 (`01002B00111A2000`) | Phase 2 선별 패치 대상 확인 | `PENDING` |
