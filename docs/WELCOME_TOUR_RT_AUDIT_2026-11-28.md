# 웰컴 투어: nxnative RT 통합(8d62601) 대비 NXN1X 상태

- 작성: 2026-11-28 01:25
- 기준: nxnative `8d62601` "nvn/raytracing: run Welcome Tour's native ray modules on Metal"
- 대조 대상: NXN1X 현재 트리(빌드 01:12)
- 상태 구분
  - 구현: 실기와 같은 결과
  - 임시: 값만 돌려주고 실제 동작 없음
  - 누락: 미구현 스텁(0 반환)
  - Metal 의존: nxnative 구현이 Metal 전용이라 Vulkan으로 새로 연결해야 함

## 0. 먼저 알아둘 것 (nxnative 게임 기록에서)

- RT를 쓰는 곳은 **풍선 사냥(Balloon Hunt, Area I)과 스턴트 드라이빙(Area K) 두 미니게임뿐**이다.
  - 머티리얼 2,195개 중 RT 옵션이 켜진 것은 25개다.
  - Area A(시작 지역)와 로비에는 RT가 없다.
- 그러므로 NVN 모드에서 스타트 직후 나는 지금의 강종(GPU device lost)은 RT 미구현 때문이 아니다.
  - 로그에서도 `BuildAccelerationStructures`와 `DispatchRays`가 한 번도 호출되지 않았다.
  - 이 강종은 따로 잡는다(4장).
- RT 셰이더는 일반 셰이더와 따로 있다.
  - `multi_bounce_opaque`, `visibility_buffer_opaque`의 raygen/closest/miss 모듈 12개다.
  - 실기에서는 NVIDIA RTCore(`subsdk4`)가 링크한다. nxnative는 이 모듈들을 오프라인으로 Metal 라이브러리로 번역한다.

## 1. API (CPU 쪽)

| 함수 | NXN1X | 비고 |
|---|---|---|
| `nvnDeviceCalculateAccelerationStructureMemoryRequirements` | 임시 | 출력 3개를 기록(01:10). 크기는 추정값. 실제 Vulkan 빌드가 붙으면 `vkGetAccelerationStructureBuildSizesKHR` 값으로 바꾼다. |
| `nvnProgramGetShaderGroupHandle` | 임시 | 12바이트 값 전달, 16바이트 토큰. 실제 RT 프로그램이나 SBT와 연결되지 않음. |
| `nvnQueueBuilderGetRayTracingMemorySize` | 구현 | `int*` 출력, 설정 여부 반환(01:10에 고침). |
| `nvnQueueBuilderSetRayTracingMemorySize` | 구현 | |
| `nvnProgramBuilderSetRayTracingModules` / `Get...ModuleCount` / `Get...ModuleData` | 누락 | builder에 저장해야 함. |
| `nvnProgramBuilderSet/GetMaxTraceRecursionDepth` | 누락 | SDK 기본값 2. |
| `nvnProgramBuilderSet/GetMaxCallableRecursionDepth` | 누락 | SDK 기본값 2. |
| `nvnProgramBuilderSet/GetProgramRayTracingFlags` | 누락 | SDK 기본값 0. |
| `nvnProgramBuilderSetDefaults` / `GetDevice` / `GetShaderCount` / `GetShaders` | 확인 필요 | nxnative는 이 커밋에서 getter를 추가함. |
| `nvnProgramInitializeFromBuilder`(RT 모듈 있음) | 임시 | RT 모듈을 무시하고 일반 프로그램으로 성공을 돌려줌. nxnative에서는 이 상태로 이후 큐 스냅샷이 "cannot retain a program without an initialization serial"로 멈췄다. |
| `nvnCommandBufferBuildAccelerationStructures` | 누락 | descriptor는 기록 시 포인터를 보관하고 제출 시 복사한다. 지오메트리와 인스턴스는 GPU 순서대로 읽는다. |
| `nvnCommandBufferCopyAccelerationStructure` / `Compact...` | 누락 | |
| `nvnCommandBufferBindAccelerationStructure(s)` | 누락 | |
| `nvnCommandBufferDispatchRays` | 누락 | table description(24바이트 ×3)은 기록 시 복사한다. |
| `nvnCommandBufferDispatchRaysIndirect` | 누락 | nxnative도 미지원. |
| `nvnDeviceRegisterFastClearStencil` | 누락 | nxnative는 1을 돌려줌(압축 힌트). 바로 넣을 수 있다. |

## 2. 셰이더 번역 (공통 수정)

nxnative는 Ryujinx 번역기를 쓴다. NXN1X는 Eden 재컴파일러에 Ampere를 Maxwell로 낮추는 단계(`frontend/ampere/lower_to_maxwell.h`)를 거친다. 그래서 코드를 그대로 옮기지 않고 수정 내용을 옮겨야 한다.

| nxnative 수정 | NXN1X | 비고 |
|---|---|---|
| RT 모듈 디코딩(정렬된 진입점, `returnToDriver`, continuation) | 누락 | RT 전용. `RayTracingDriver.cs`, `RayTracingControlFlow.cs`, `NativeFunctionState.cs`. |
| 논리 ID 재배치: MOV와 **UMOV(0x882)** | 누락 | RT 전용. 빠지면 continuation 번호가 틀어진다(fault 5). |
| SPIR-V ray query (`RayQuery.cs`) | 누락 | 일반 셰이더의 ray query. |
| 인덱스드 Ampere patch output(`AST.P`, 헐 셰이더 테셀레이션 계수) | 확인 필요 | 일반 셰이더. 웰컴 투어 헐 셰이더 `0b9e5d475e9afd21`. 틀리면 테셀레이션 계수가 깨진다. |
| jump가 정의를 건너뛴 조건 읽기(goto 제거) | 확인 필요 | 일반 셰이더 제어 흐름. |
| AST optimizer의 호출, 부수효과 전파 | 확인 필요 | 일반 compute IR에서도 재현됨. |

## 3. Metal 의존 부분 (Vulkan으로 새로 연결)

- AS 빌드: `accel.metal`, `nvn_accel.inc`의 Metal AS 빌드를 `VK_KHR_acceleration_structure`로 바꾼다. N1X 드라이버 지원 여부부터 확인한다.
- RT 실행: 오프라인 Metal RT 라이브러리 대신, 번역한 RT 모듈로 다음 둘 중 하나를 만든다.
  - SPIR-V RT 파이프라인(`VK_KHR_ray_tracing_pipeline`)
  - ray query compute
- SBT 핸들: 게스트 토큰을 실제 Vulkan shader group handle(`vkGetRayTracingShaderGroupHandlesKHR`)과 연결한다.

## 4. 지금의 강종(Area A 진입, GPU device lost)

- 증상: 스타트 후 다음 장면을 불러오다가 GPU 작업 하나가 2.6초 동안 안 끝나고 device lost가 난다.
- 체크포인트: N1X 드라이버가 하나도 돌려주지 않는다.
- 마지막 제출(7317~7320)의 3840x2160 패스 셰이더
  - FS `37d03165204e4443` / VS `07961b24e86eca93`
  - FS `0bee82a27131d5db` / VS `c125af66c1541aaf`
  - FS `a41ed13c65de6eed` / VS `edd1d119cc492fa1`
- 다음 단계
  1. `DM_VK_SKIP_FS`로 위 셰이더를 꺼서 범인을 특정한다.
  2. 그 셰이더의 입력을 drawdiff로 에뮬과 비교한다.
  3. 2장의 "확인 필요" 공통 셰이더 수정(patch output, goto 조건)과 대조한다.

## 5. 순서 제안

1. 4장의 강종부터 잡는다. Area A에서 막혀서 RT 미니게임까지 갈 수 없다.
2. 바로 넣을 수 있는 것을 넣는다. `RegisterFastClearStencil`, ProgramBuilder RT setter/getter는 builder에 저장만 하면 된다.
3. RT 본체는 별도 작업으로 진행한다.
   - 대상: `InitializeFromBuilder` RT 프로그램, AS 빌드, `DispatchRays`, UMOV 재배치를 포함한 RT 셰이더 번역
   - N1X Vulkan RT 확장 지원 확인이 먼저다.
   - 풍선 사냥과 스턴트 드라이빙에서만 필요하다.
