# HEART (`classic-v0`) RL 프로젝트 미팅 요약 및 진행 결과

> **목표**: `funny-rl/Heart` 공식 리더보드 제약(**직렬화 크기 ≤ 8 MiB**, **의사결정당 연산량 ≤ 5,000,000 FLOPs**) 안에서 4인 카드 게임 HEART(`classic-v0`) 최강 AI 에이전트 개발 및 공식 1위(`hyunwoo-jung`) 추월.

---

## 1. 한눈에 보는 진행 요약 (v1 → v5)

| 세대 | 모델/전략 | 스크립트 | 크기 (Bytes) | FLOPs / 결정 | 주요 특징 |
|:---:|:---|:---|---:|---:|:---|
| **v1** | PPO + Self-Play | `train_ppo.py` | 719,244 | 667,981 | MLP 기반 기본 PPO & Self-Play |
| **v2** | Set Transformer + Dual Critic | `train_v2.py` | 1,799,220 | 4,239,392 | 13장 카드 Slot Self-Attention + 비대칭 Dual Critic (`V_local` + `V_omni`) |
| **v3** | Trick-History RetNet + SwiGLU | `train_v3.py` | 1,917,956 | 4,643,326 | 트릭 히스토리 Multi-Scale Retention + SwiGLU FFN |
| **v4** | **Omni-OPD → PPO (`my-opd-long`)** | `train_opd.py` | 1,799,264 | 4,239,392 | **우리 최고 성적(#2, 5.995)**. 4인 손패를 다 보는 Omniscient Teacher의 On-Policy Distillation + 트릭 진행도 가중치 + 3-Phase OPD→PPO + Early Stopping |
| **v5** | **17-Token Looped MQA (`my-looped-opd`)** | `train_looped_opd.py` | **827,416** | 4,753,848 | Active-Phase 단일 백본, 17토큰(카드13+플레이어4) 그래프, MQA+Sink+Gated Attn+SwiGLU+GLM Damping (`L=4` 루프), Gen-2 Teacher + Live Self-Play. **크기 54% 절감 & 최소 꼴찌율(`10.2%`)** |

---

## 2. 공식 10인 리그 최신 벤치마크 결과

- 평가 조건: `heart.run_league(..., lineups=256, rounds=4, seed=0)` (각 에이전트 약 400매치 이상)

| Rank | Name | Penalty/Deal ↓ | Win % ↑ | Last % ↓ | Elo ↑ | Matches |
|---:|:---|---:|---:|---:|---:|---:|
| 1 | `hyunwoo-jung` (공개 1위) | **5.569 ± 0.124** | 47.2% | 4.5% | 1657.2 ± 6.0 | 396 |
| **2** | **`my-opd-long` (우리 v4 최고 모델)** | **5.995 ± 0.148** | **44.5%** | 11.2% | **1605.6 ± 8.1** | 456 |
| 2 | `my-opd-v2` (우리 v4 단기 모델) | 6.139 ± 0.145 | 36.6% | 13.6% | 1589.9 ± 10.3 | 404 |
| **2** | **`looped-mqa-opd-v5` (우리 v5 경량 모델)** | **6.270 ± 0.152** | 34.7% | **10.2%** | 1588.8 ± 11.1 | 412 |
| 2 | `calmdown-zye` (공개 2위) | 6.390 ± 0.150 | 29.7% | 13.3% | 1561.0 ± 7.9 | 384 |
| 2 | `my-v2-large` (우리 v2) | 6.429 ± 0.167 | 34.2% | 12.2% | 1576.9 ± 10.4 | 400 |
| 7 | `custom-heuristic` | 8.146 ± 0.172 | 10.2% | 33.8% | 1417.9 ± 8.3 | 400 |
| 8 | `rule-hard` | 9.233 ± 0.148 | 6.3% | 48.4% | 1340.9 ± 6.0 | 444 |
| 9 | `rule-medium` | 9.541 ± 0.181 | 4.6% | 51.6% | 1325.0 ± 9.5 | 372 |
| 9 | `rule-easy` | 9.618 ± 0.169 | 7.2% | 51.9% | 1336.6 ± 5.0 | 428 |

### 핵심 인사이트
1. **공개 2위(`calmdown-zye`) 및 룰 기반 AI를 큰 격차로 추월**: `my-opd-long`(`5.995`, Elo `1605.6`)은 `calmdown-zye`(`6.390`, Elo `1561.0`)보다 딜당 `0.395`점 낮은 실점을 기록했습니다.
2. **OPD(On-Policy Distillation)의 결정적 효과**:
   - `PASS` 페이즈에서 Teacher의 특권 정보(`omni_feat`)를 마스킹하여 비학습성 정보 누수를 차단하고,
   - `PLAY` 페이즈에서는 트릭이 진행될수록(`0.4 + 0.6 * trick_index / 12`) Teacher 모방 가중치를 높이는 **Trick-Progressive OPD**를 적용해 `6.429` → `5.995`까지 도약했습니다.
3. **`hyunwoo-jung`(`5.569`)과의 잔여 격차 분석**:
   - 1위 승률(`Win %`)은 `44.5%` vs `47.2%`로 거의 대등하지만, **꼴찌율(`Last %`: `11.2%` vs `4.5%`)**에서 실점 차이가 발생합니다.
   - `v5`(`looped-mqa-opd-v5`)는 `827 KB` 크기로 `Last %`를 `10.2%`까지 낮췄으나 `dim=48` 병목으로 `Win %`가 `34.7%`에 머물렀습니다.
4. **다음 개선 방향**: `v5` 구조의 폭을 `dim=56, ffn=128, loops=3` (`~4.69M` FLOPs)으로 키우고, Phase 3 PPO에서도 약한 OPD 정규화(`opd_w=0.15`)를 유지해 `Win %`와 `Last %`를 동시에 잡는 실험이 유력합니다.

---

## 3. 바로 가져가서 직접 플레이해보기 (팀원용 Quickstart)

### 3.1 설치 (Python 3.10 ~ 3.12)
```bash
git clone https://github.com/egus05/HEART.git
cd HEART
python -m pip install -e .
```

### 3.2 브라우저에서 AI와 직접 대결하기
레포 루트에서 아래 명령을 실행한 뒤 터미널에 출력되는 URL(`http://127.0.0.1:8080`)을 브라우저로 열면 바로 플레이할 수 있습니다.

```bash
# 기본: 우리 최고 모델(my-opd-long) 3명과 대결
python play_vs_ai.py

# 원하는 AI 조합으로 대결 (v4 최고 vs v5 경량 vs 공개 1위)
python play_vs_ai.py --seats my-opd-long my-looped-opd hyunwoo-jung --port 8080

# 내 좌석 번호(0~3) 및 시드 지정
python play_vs_ai.py --seats my-opd-long --human-seat 2 --seed 42

# 사용 가능한 제출 모델 목록 확인
python play_vs_ai.py --list
```

### 3.3 전체 리그 벤치마크 & CI 검증 재현
```bash
# 공식 리그 벤치마크 실행
python eval_league.py --lineups 256 --rounds 4 --seed 0

# 전체 제출물(submissions/*) 크기/FLOPs/서명 CI 검증
python submissions/validate.py
```

---

## 4. 주요 파일 안내
- [play_vs_ai.py](play_vs_ai.py) — 브라우저 대결 실행 스크립트 (모든 `submissions/*/entry.bin` 지원)
- [eval_league.py](eval_league.py) — 공식 리그 순위표 측정 스크립트
- [train_opd.py](train_opd.py) — 현재 팀 최고 성능(`5.995`) Omni-OPD → PPO 학습 코드
- [train_looped_opd.py](train_looped_opd.py) — v5 17-토큰 Looped MQA/SwiGLU Transformer 학습 코드
- [AGENT_DESIGN.md](AGENT_DESIGN.md) — 초기~v2 아키텍처 상세 설계 노트
- `submissions/` — 학습된 에이전트 바이너리(`entry.bin`) 및 메타데이터(`entry.toml`, `validation.json`)
