# NXN1X: 녹화 끝·연결·호출을 컨트롤 메모리로 (리조트 강종 근본수정 설계)

작성 2026-11-30. 대상: host/dm/gfx/nvn/hle_nvn.c, host/dm/windows/gfx_vk_exec.c, gfx_null_win.c, nvn_capture.c, nvn_geometry.inc, tests/t_nvn.c

## 1. 확인된 원인
- Nintendo Switch Sports Resort(04008E001F098000)는 모델마다 셰이프 x 패스를 임시로 녹화하고 `GetCommandMemoryUsed`를 4바이트로 정렬해 더한 값으로 MatBlock의 크기를 정한다(main+0x114660 → 0x1fa4b0 → 0x2737bc).
- 풀 덤프에서 확인한 값(Npc_IntegrationSwimingMale01): 셰이프 28개 x 7패스 = 녹화 196번, 합 0x32c0, MatBlock 0x40c4 → 4K로 올려 0x5000. 그 결과 RESTBL 예산(0x339488 + 0x1008)보다 8바이트가 모자란다.
- NXN1X는 녹화마다 8바이트 END를 커맨드 메모리에 쓰고 Used에 센다. 이 196 x 8 = 0x620을 빼면 0x3aa4 → 0x4000이 되어 예산 안에 들어간다(0x1490 남음).
- 같은 계열의 문제: 세그먼트를 넘어갈 때 쓰는 JUMP(16바이트)와 CallCommands/CopyCommands가 쓰는 CALL(16바이트)도 커맨드 메모리를 쓰고 Used에 셈한다. 실제 NVN에서는 이 셋 모두 컨트롤 메모리에 있다.
- 선행 사례: nxnative f02d0474(PR #1609, issue #1580). 원더 S2(NpcCommonerA 0x5424/0x5000, PlayerPeachElpWM 0x400c/0x4000)와 Drag x Drive에서 같은 증상이 보고되었다. NXN1X의 원더 전용 힙 마진 패치(NXN1X_WONDER_HEAP_MARGIN)도 같은 원인을 감싼 것일 가능성이 높다.

## 2. 원칙 (NVN과 같게)
- 커맨드 메모리에는 레코드만 둔다. Used = 실제로 쓴 레코드 바이트. 빈 녹화는 0.
- 녹화의 순서·끝·연결은 게임의 컨트롤 메모리에 있는 8바이트 항목 목록(ctl list)에 둔다. 항목 종류는 PIECE(주소 + 길이)와 LINK(다음 컨트롤 블록)이고, 마지막 항목에 LAST 표시를 한다. 핸들은 목록의 첫 항목 주소이다.
- `GetControlMemoryUsed/Free`는 실제 항목 수를 센다. 게임이 준 컨트롤 메모리가 부족하면 게임 콜백(OUT_OF_CONTROL_MEMORY)을 부르고(s55 게이트 경유), 그래도 없으면 호스트가 64KB 블록을 빌려준다.
- CallCommands: 호출되는 쪽의 PIECE들을 호출하는 쪽 목록으로 복사한다. 커맨드 메모리는 쓰지 않는다.
- CopyCommands: 레코드를 호출하는 쪽의 커맨드 메모리로 복사한다(드라이버와 같음. 골프 슈퍼 러시 사례).
- 세그먼트를 넘어갈 때: 지금까지 쓴 부분이 PIECE 하나가 되고, 새 세그먼트에서 다음 PIECE가 시작된다. JUMP는 쓰지 않는다.

## 3. 재생 쪽 (Windows Vulkan 백엔드는 지금처럼 제자리에서 걷기)
nxnative는 제출할 때 평탄한 복사본을 만든다(nq_flatten). NXN1X는 복사하지 않고 제자리에서 걷도록 바꾼다. 레코드 주소를 키로 쓰는 캐시, DK r127 prescan, 병렬 재생 seg_flow를 깨지 않기 위해서이다.
- 제출(nvnQueueSubmitCommands, s46 잡 포함): 핸들의 컨트롤 목록을 따라가며 호스트 버퍼에 `OP_PIECE{addr,len}` 레코드를 만들고 맨 끝에 OP_END를 둔다. 잡의 리스트는 이 호스트 버퍼 하나이다. 목록은 제출하는 순간 읽는다. 게임은 제출 뒤 곧바로 컨트롤 메모리를 다시 쓸 수 있기 때문이다.
- 걷는 함수들(exec_ops, ind_prescan, o3p_walk, cbk_next, vk_cbar_next_dispatch, x_read 앞보기 2곳, seg 병렬 dry pass, gfx_null_win, s46_mark, nvn_capture, nvn_geometry): `OP_PIECE`는 [addr, addr+len) 안의 레코드를 걷는 것으로 처리한다(지금 OP_CALL을 재귀로 처리하는 것과 같은 모양이고, 끝 = 조각의 끝). 공통 함수 하나로 묶는다: 레코드가 조각 안에 다 들어가는지, 헤더가 레코드로 성립하는지 확인한다(nxnative nvn_piece_record). 들어가지 않으면 그 조각을 끝내고 [RED] 한 줄을 남긴다. 이것이 지금의 dm_nvn_call_check(hrec 머리 비교)와 jumpchk를 대신한다.
- OP_END/OP_JUMP/OP_CALL은 호스트가 만든 리스트와 이전 캡처를 위해 걷는 쪽에 남겨 둔다(게임 커맨드 메모리에는 더 이상 쓰지 않음).

## 4. hle_nvn.c 쪽 바꿀 것
- nxnative의 ctl_set / ctl_put / ctl_push / ctl_flush / ctl_chunk_close / ctl_next / nvn_piece_record / ctlseg_take를 가져온다(기존 함수와 겹치면 기존 것을 다시 쓴다).
- cmd_alloc_keep: OP_RESERVE(16, JUMP 자리)를 없앤다. 새 세그먼트는 조각을 닫기만 한다(cmd_new_segment).
- BeginRecording/EndRecording: END를 쓰지 않는다. 핸들은 ctl list이다. 빈 녹화는 빈 PIECE 하나로 둔다.
- hostseg: 호스트 세그먼트의 회수 기준이던 "JUMP가 걸린 게스트 범위(org_lo/hi, home_end)"를 hostseg_written(nxnative)으로 바꾼다.
- s55 / s55order: Used/Free를 계산할 때 JUMP 16바이트 보정을 없앤다. 컨트롤 메모리 콜백도 같은 게이트로 지연시킨다.
- hrec, cbev, ubosnap_take, ubosnap_begun/ended: 핸들(= 목록) 기준으로 다시 맞춘다. hrec 머리 비교는 조각 검사로 바뀌므로 필요 없는 부분은 지운다.
- nvnDeviceGetInteger 0x14/0x16(컨트롤 메모리 정렬 8, 최소 256)을 확인한다.

## 5. 위험과 대책
- 범위가 넓다(모든 게임의 녹화와 재생). 대책: 한 번에 구현하고, t_nvn에 nxnative 체크를 가져와 오프라인으로 먼저 검증한다(녹화당 END 없음, 빈 녹화, 세그먼트 분할, 덮어쓴 뒤 호출, 3블록 연결, CopyCommands 복사).
- 컨트롤 메모리를 적게 주는 게임: 콜백 + 호스트 블록으로 대비한다(nxnative에서 Cuphead로 측정함).
- 호출된 녹화를 제출 전에 다시 녹화하는 게임(어드밴스워즈 사례): 조각 검사가 맞지 않는 레코드를 건너뛴다(nxnative와 같음).
- 성능: 제출할 때 목록을 한 번 걷는 비용(조각 수만큼, 레코드 수는 아님). CALL을 재귀로 처리하던 것과 거의 같다.
- 스위치: 알려진 원인의 수정이므로 기본으로 켠다. 되돌릴 스위치는 두지 않는다(NPARK 규칙). 문제가 생기면 소스 _backup으로 되돌린다.

## 6. 확인 계획 (NPARK 실행, 빌드 1번)
1. 리조트 첫 실행: 크래시가 없는지, `[RED] BufferInitialize without pool storage`가 없는지.
2. 원더 S2: 힙 마진 패치를 끈 채로 같은 지점을 지나는지(지나면 패치를 지운다).
3. 회귀 한 바퀴: DK 200층, OoT, Bayo3, XC3, HWAoI, 마리오 테니스 피버(s55order 사례). 화면, fps, `[RED]` 줄 확인.
