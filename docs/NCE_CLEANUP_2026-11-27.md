# Windows ARM64 NCE 정리

NXN1X는 Windows ARM64에서 NCE를 사용한다. CMake가 이 조합에서만 `HAS_NCE`를 설정하도록 바꾸고, Android·Linux에서만 사용하던 실행기와 시그널 처리 코드를 삭제했다. 비교 기준은 `77833f6`이다. 중복 함수와 분기마다 원래 파일·행과 현재 위치를 기록했다. [빌드 조건](../source/CMakeLists.txt#L301) · [변경 대조표](audits/NCE_CLEANUP_2026-11-27.tsv)

## 제거한 코드

| 삭제한 파일 | 기존 역할 |
|---|---|
| `arm_nce.cpp` | POSIX 시그널로 게스트 실행, 예외 처리, 스레드 중단을 구현 |
| `arm_nce.s` | POSIX 실행기의 AArch64 진입·복귀와 시그널 전달 |
| `interpreter_visitor.cpp`, `interpreter_visitor.h` | POSIX 예외 처리기에서 게스트 메모리 접근 명령을 해석 |
| `visitor_base.h` | 위 인터프리터만 상속하던 명령어 방문자 |

파일 경로는 모두 `source/src/core/arm/nce/` 아래다. 5개 파일은 총 4,366줄이었다. 패처·컨텍스트·NSO/NRO 로더의 플랫폼 조건 61곳도 정리했다. Android 전용 타이머 보정과 POSIX 게스트 메모리에 NCE 실행 권한을 부여하던 경로를 제거했다. NCE가 없는 구성에서는 이전 설정 파일이 NCE를 선택하더라도 실행 상태가 꺼진다. 공용 커널과 화면 합성기가 참조하는 NVN 인터페이스는 그 구성에서도 링크할 수 있다.

Windows는 `WindowsNceEnterGuest`에서 레지스터를 복원한다. 패처가 매번 두 패치 버퍼에 쓰던 `WriteLoadContext`에는 Windows 호출자가 없었다. 생성 함수와 두 레이블, 전달만 하던 매개변수, POSIX 복귀 시에만 쓰던 `UnlockContext`를 제거했다. SVC에서 사용하는 컨텍스트 저장 함수는 두 버퍼 모두에 직접 호출한다. 호스트 컨텍스트에는 예약 공간을 두어 어셈블리가 사용하는 SP와 FPCR 오프셋을 유지했다. 분할 패처에서 계산 결과를 쓰지 않던 분기 거리 계산도 제거했다. [패처](../source/src/core/arm/nce/patcher.cpp) · [컨텍스트 레이아웃 검사](../source/src/core/arm/nce/guest_context.h)

패처가 모듈 ID를 저장한 뒤 읽는 경로가 없어 `SetModuleID`, 멤버, 캐시 키와 해시, NSO 로더의 호출 두 곳 및 동적 NRO 패처의 전달 인자를 제거했다. RO 서비스는 계속 모듈 ID로 중복 로드를 검사한다. 스레드 중단 코드에서는 읽는 곳이 없던 전달용 스택 경계 복사본과 접근자 두 개를 제거했다. 실제 스택 판정에 쓰이는 경계값과 중단 처리에 넘기는 TEB 스냅샷은 각각 기존 소유자가 관리한다. [RO의 중복 로드 검사](../source/src/core/hle/service/ro/ro.cpp#L267) · [스레드 중단 구현](../source/src/core/arm/nce/windows_cross_thread_break.h)

## 통합한 함수와 분기

| 기존 구현 | 현재 구현 |
|---|---|
| 쓰기 폴트와 x18 FPCR 진단의 `Sample` 2개 | `Diagnostics::ShouldLogSample`. 처음 4회와 이후 2의 거듭제곱에서 기록하며, 입력 0도 기존처럼 참이다. |
| 통계의 `SteadyNanos`, 스레드 중단의 `SteadyNs`, 읽기 폴트의 동일한 시간 환산식 | `Diagnostics::SteadyClockNanoseconds`. 통계의 활성화 조건과 읽기 폴트의 시간 제한은 각 호출부가 결정한다. |
| exclusive·LSE·비트필드 명령의 5비트 레지스터 치환과 SP 기반 명령의 치환식 | `ReplaceRegisterField`. 호출자가 바꿀 피연산자를 선택하며 exclusive 명령의 순서 비트 처리는 그대로 적용한다. |
| 분류기·exclusive·LSE에서 각각 검사한 CASP 마스크 | `IsCaspInstruction`. exclusive와 LSE가 이 결과를 서로 다른 용도로 사용한다. |
| LSE 패치 계획에서 CASP 여부에 따라 반복하던 동일한 Rs·Rt 치환 | 피연산자 치환을 한 번만 수행한다. 레지스터 쌍의 할당 규칙은 CASP 계획에 남는다. |

NCE 디렉터리의 C++ `switch`는 22개에서 11개로 줄었다. 주석과 공백을 제외한 토큰이 일치한 두 쌍은 삭제한 인터프리터의 정수 및 벡터 메모리 처리에 있었다. 남은 11개에서는 같은 전체 `switch`가 없었다. 같은 디렉터리에서 문자열로 직접 읽는 환경 변수는 전후 모두 10종이며 각 이름을 읽는 곳은 하나씩이다. [전체 대조표](audits/NCE_CLEANUP_2026-11-27.tsv) · [공용 명령어 연산](../source/src/core/arm/nce/instructions.h) · [공용 진단 함수](../source/src/core/arm/nce/diagnostics.h)

## 검증

| 검사 | 결과 |
|---|---|
| 제품 빌드 | Windows ARM64 Release `NXN1X.exe` 링크 성공. 최종 실행 파일 SHA-256은 `599b95d4815a350d62675262813627483589421e850a74910a59973e6075fd94`이다. |
| 단위·회귀 테스트 | 변경 전 117개, 변경 후 119개 통과. 제품 빌드의 테스트 옵션이 꺼져 있어 CMake에 등록한 테스트 소스를 같은 Release 라이브러리와 별도로 연결해 실행했다. |
| SVC 복귀 주소 | 일반 모듈과 128MiB를 넘는 분할 모듈에서 게스트 SVC의 분기 목적지, 등록한 복귀 지점, 다음 게스트 명령 주소를 검사했다. 새 테스트 두 개는 기존 패처와 정리한 패처에서 모두 통과했다. |
| x18 명령 처리 | 8가지 명령 패턴에 소스·베이스·목적 레지스터 32개씩을 조합한 262,144건에서 패치 가능 여부, 치환한 명령어, 임시 레지스터, 읽기·쓰기 판정의 비교 결과가 바이트 단위로 일치했다. |
| 로그 표본 추출 | 0부터 65,535까지의 값, 64비트에서 표현되는 2의 거듭제곱과 그 앞뒤 값, 최댓값에서 기존 기록 조건과 일치했다. |
| 플랫폼 선택 | 실제 CMake 조건을 Windows ARM64, Windows x64, Android ARM64, Linux ARM64 조합으로 평가했다. Windows ARM64에서만 NCE 컴파일 정의가 생겼다. |
| 빌드 조건 | NCE와 RO의 C++ 번역 단위 9개가 진단 설정 켬·끔에서 각각 구문 검사를 통과했다. Windows ARM64에서 NCE와 NVN 호스트를 끈 상태로 공용 코드 10개도 검사했다. 기존 설정값을 강제로 선택한 실행 검사에서도 NCE 활성 상태는 꺼져 있었다. |

두 게임은 같은 설정의 격리된 프로필에서 변경 전후로 각각 부팅했다. 네 실행 모두 NCE 복귀 자체 검사 4개와 패처 자체 검사 2개를 통과했다. 아래 번호는 첫 프레임 합성 후 로그에서 마지막으로 확인한 Vulkan present 번호다. 성능 측정값이 아니다. [SVC 회귀 테스트](../source/src/tests/core/nce_patcher.cpp)

| 타이틀 | 변경 전 | 변경 후 | 창 닫기 요청 결과 |
|---|---|---|---|
| 오카리나 | 2560×1440, present 160 | 2560×1440, present 160 | 두 실행 모두 40초 안에 종료하지 않아 테스트 프로세스를 종료했다. |
| 제노블레이드 2 | 3840×2160, present 120 | 3840×2160, present 120 | 두 실행 모두 정상 종료했다. |

두 타이틀 모두 검사 구간에 Vulkan 장치 손실이 없었다. 게임 검증 범위는 초기 화면 출력과 종료 요청까지다. 장시간 플레이와 RO를 통한 동적 NRO 로드·언로드 전체 과정은 별도로 확인하지 않았다.
