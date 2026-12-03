# HEART (`classic-v0`) 강화학습 에이전트 설계 및 실험 진행 보고서

본 문서는 JAX 기반 하트(Hearts) 환경인 **HEART (`classic-v0`)**에서 개발 중인 강화학습 에이전트(**v1: [`train_ppo.py`](./train_ppo.py)**, **v2: [`train_v2.py`](./train_v2.py)**)의 상태·행동·보상 설계, 아키텍처 진화 과정, 안정화 기법 및 최신 GitHub 리더보드 모델과의 공식 리그 평가 결과를 종합 정리한 문서입니다.

---

## 1. 핵심 설계 철학 (3대 원칙)

1. **좌석 불변성 (Seat-Relative Canonicalization)**
   * 리더보드 평가는 4개 좌석(`P0 ~ P3`)을 순환하며 진행됩니다.
   * 어느 좌석에 앉더라도 항상 **`[나(0), 왼쪽(+1), 맞은편(+2), 오른쪽(+3)]`** 기준의 상대 좌표계로 모든 플레이어 피처(점수, 보이드, 남은 패 수, 선턴 위치 등)를 회전시켜 4좌석 모두에서 동일한 성능을 보장합니다.
2. **슬롯 등변성 & 카드 간 상호작용 (Slot-Equivariance → Slot Self-Attention)**
   * 플레이 페이즈의 행동 공간인 내 손패 13슬롯(`0 ~ 12`)에 대해, 모든 슬롯이 동일한 가중치를 공유하며 v2에서는 **Multi-Head Self-Attention(Set Transformer)**을 통해 손패 내 카드 쌍 간의 시너지(`Q♠` 보호 커버, 문샷 조합 등)를 직접 모델링합니다.
3. **무(無) 인위적 보상 셰이핑 & CTDE (Centralized Training, Decentralized Execution)**
   * 임의의 중간 보상 없이 환경의 실제 딜 종료 점수($r = -\text{Penalty}/26.0$)와 할인율 $\gamma = 1.0$을 그대로 사용하여 자발적인 **슈팅 더 문(Shooting the Moon)** 전술 창발을 유도합니다.
   * 훈련 시에만 시뮬레이터 내부 상태(`state`)에서 상대방의 실제 손패를 들여다보는 **전지적 중앙 Critic**을 활용하고, 제출(`jax.export`) 시에는 오직 부분 관측만 사용하는 Actor만 내보내 **제출 시 Critic FLOPs = 0**을 달성합니다.

---

## 2. 상태 공간 설계 (State & Feature Engineering)

### 2.1 Actor 입력 (부분 관측 전용: `378` + `13×18` + `286×4`)

#### ① 글로벌 상태 피처 (`global_feat`: `378`차원)
| 분류 | 세부 피처명 | 차원 | 산출 방식 및 도메인 의미 |
| :--- | :--- | :---: | :--- |
| **카드 상태 맵**<br>(6채널 × 52장 = `312`) | `my_hand` / `on_table` / `played_history` / `unseen` / `still_out_passed` / `rcvd_mask` | 312 | 내 패, 현재 바닥, 소모된 카드, 미공개 상대 카드, 내가 패스 후 아직 미소모된 카드, 패스받은 카드 Multi-hot |
| **보이드 상태** (`16`) | `rel_voids` | 16 | `4명(나, 좌, 맞, 우) × 4무늬`. 과거 트릭(`trick_history`) + **현재 트릭(`current_trick`)**의 리드 무늬 불일치 마킹 + 내 손패 무늬별 0장 확정 마킹 |
| **진행 & 현재 트릭** (`18`) | 스칼라 6종 + `pos_onehot(4)` + `led_suit_onehot(4)` + `rel_leader(4)` | 18 | 트릭 번호, 하트 브레이크, 패스 페이즈, 바닥 최고 랭크, 바닥 벌점, 문샷 저지 여부(2인 이상 벌점 획득), 내 차례, 리드 무늬, 선턴 상대 좌석 |
| **점수, `Q♠` & 문샷** (`20`) | `rel_penalties(4)` + `rel_match_scores(4)` + `rel_hand_sizes(4)` + `qs_status(4)` + `moon_threat_rel(4)` | 20 | 상대 좌석별 딜 벌점/매치 누적 점수/남은 장수, `Q♠` 위치 4상태, 독식자 문샷 위협도 |
| **패스 & 잔여 무늬** (`12`) | `pass_dir_onehot(4)` + `my_suit_counts(4)` + `unseen_suit_counts(4)` | 12 | 패스 방향(`[L, R, A, H]`), 내 손패 및 미공개 카드의 무늬별 잔여 장수 비율 |

#### ② 슬롯별 카드 피처 (`13슬롯 × 18`차원)
* 무늬 One-hot(`4`), 랭크 정규화(`1`), 특별 카드(`Q♠`, `2♣`, `♥`, 벌점 카드, 위험 스페이드 `Q/K/A♠` — `5`), 현재 트릭 역할(`matches_led`, `beats_curr`, `ducks_curr` — `3`), 카드 카운팅(`unseen_lower`, `unseen_higher`, `my_same_suit_cnt` — `3`), 슬롯 유효성 및 합법 마스크(`2`).

#### ③ 패스 3장 조합 피처 (`286조합 × 4`차원)
* 마이너 무늬(`♦`/`♣`, 단 `2♣` 미보유 시) 보이드 생성 여부(`1`), 아무 무늬 보이드 생성 여부(`1`), 방어용 낮은 스페이드(`2~J♠`) 소모 비율(`1`), 3장 랭크 합 정규화(`1`).

### 2.2 Critic 전용 추가 입력 (훈련 전용 Omniscient Feature: `312`차원, `train_v2.py`)
* `state.match.game.hands`: 상대 3명(`[좌, 맞, 우]`)의 실제 손패 (`3 × 52 = 156`차원)
* `state.match.cards_received`: 상대 3명이 패스받은 실제 카드 (`3 × 52 = 156`차원)
* **절대 Actor 입력에 포함되지 않으며, `entry.bin` 내보내기 시 완전히 제외됨.**

---

## 3. 모델 아키텍처 및 알고리즘 진화 (v1 → v2)

| 항목 | v1 ([`train_ppo.py`](./train_ppo.py)) | v2 통합 플래그십 ([`train_v2.py`](./train_v2.py)) |
| :--- | :--- | :--- |
| **Actor 트렁크** | Global MLP (`378 → 192 → 192`) | Global MLP (`378 → 256 → 192`) |
| **플레이 / 패스 헤드** | Shared MLP + Mean Pooling (`158K` params) | **Slot Self-Attention (4-Head Set Transformer)** + Masked Pool (`249K` params) |
| **제출 연산량 (FLOPs)** | `667,981` FLOPs (제한의 13%) | **`2,416,220` FLOPs** (제한 `5,000,000`의 48%) |
| **Critic 구조** | 부분 관측 단일 Critic | **Asymmetric Dual Critic (`0.5 V_local + 0.5 V_omni`, `339K` params, 추론 시 0 FLOPs)** |
| **초기화 및 안정화** | BC 40스텝 + Cosine LR | **BC 40스텝 + Critic 워밍업(20 iter Actor 동결) + BC KL 앵커(`0.1→0`, 200 iter) + KL 조기중단(`>0.02`) + 적응형 엔트로피(`<0.3 nat → 2×`) + 패스/플레이 분리 정규화(패스 가중치 `1.5×`)** |
| **상대 풀 (Opponent Pool)** | `rule-hard`(50%) + `custom-heuristic`(25%) + 단일 스냅샷 Self-Play(25%) | **`rule-hard`(37.5%) + `rule-medium`(12.5%) + `rule-easy`(12.5%) + `custom-heuristic`(12.5%) + Multi-Snapshot 링 버퍼(최대 6개) Self-Play(25%)** |
| **체크포인트 선정 기준** | 학습 롤아웃 EMA | **50 iter마다 결정론적 Greedy(`argmax`) 평가(1,280딜) 기준 최저 벌점 저장** |

---

## 4. 단계별 실험 및 공식 리그 평가 결과

### 4.1 v2 학습 중 Greedy(`argmax`) 성능 수렴 및 자발적 문샷 창발 (`vs rule-hard 3인`, 1,280딜)
| Iteration | Greedy `vsHard` 벌점 | 문샷 성공률 (`Moon %`) | 비고 |
| :---: | :---: | :---: | :--- |
| **Iter 50** | 5.584점 | 0.39% | Critic 워밍업(20 iter) 종료 직후 |
| **Iter 200** | 5.040점 | 0.47% | BC KL 앵커 감쇠 완료 시점 |
| **Iter 400** | 4.436점 | 1.17% | 4점대 중반 진입, 문샷 빈도 증가 시작 |
| **Iter 650** | 4.247점 | 1.56% | 안정적 하락 지속 |
| **Iter 900 (`*BEST*`)** | **4.145점** | **2.89%** | **최저 벌점 기록 (Iter 950 문샷률 3.75% 도달)** |

> 보상 셰이핑 없이 순수 딜 벌점($r = -\text{Penalty}/26$)만으로 학습했음에도, Slot Self-Attention과 Dual Critic 조합에서 **`rule-hard` 3인을 상대로 약 3% 확률로 슈팅 더 문을 성공시키는 고차원 전략이 자발적으로 창발**했습니다.

---

### 4.2 최신 GitHub 리더보드 모델 포함 8개 엔트리 공식 리그 결과 (`2026-11-20` 기준)

공식 GitHub 저장소(`https://github.com/funny-rl/Heart`) 최신 버전(`hyunwoo-jung` 신규 1위 + `calmdown-zye` CTDE MARL 업데이트 반영)과 우리 모델 3단계 버전을 모두 합쳐 [`eval_league.py`](./eval_league.py) (`lineups=256, rounds=4, seed=0`)로 측정한 결과입니다.

| 순위 (`Rank`) | 모델 이름 (`Name`) | 딜당 평균 벌점 (`Penalty/Deal`) | 매치 승률 (`Win %`) | 꼴찌 비율 (`Last %`) | `Elo` 레이팅 | 크기 / 연산량 (`FLOPs`) |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| 🥇 **1위** | `hyunwoo-jung` (최신 GitHub 1위) | **5.300 ± 0.112** | **50.9%** | **5.5%** | **1659.6 ± 5.6** | 890 KB / `4,660,256` |
| 🥈 **공동 2위** | **`my-v2-agent` (우리 v2: Set Transformer + Dual Critic)** | **6.036 ± 0.158** | **41.0%** | 10.3% | **1602.8 ± 12.1** | 1,093 KB / `2,416,220` |
| 🥈 공동 2위 | **`my-ppo-sp-agent` (우리 v1: BC + Self-Play)** | 6.097 ± 0.145 | 38.4% | 10.1% | 1596.8 ± 10.4 | 719 KB / `667,981` |
| 4위 | `calmdown-zye` (최신 GitHub 2위, CTDE MARL) | 6.576 ± 0.167 | 28.0% | 8.9% | 1571.2 ± 5.4 | 643 KB / `887,319` |
| 5위 | **`my-ppo-agent` (초기 규칙전용 PPO)** | 6.983 ± 0.162 | 29.1% | 15.4% | 1547.0 ± 8.6 | 719 KB / `667,981` |
| 6위 | `rule-hard` | 8.974 ± 0.138 | 7.0% | 44.2% | 1359.8 ± 8.5 | - |
| 공동 7위 | `rule-easy` | 9.327 ± 0.156 | 7.8% | 51.1% | 1339.0 ± 6.8 | - |
| 공동 7위 | `rule-medium` | 9.400 ± 0.152 | 5.2% | 51.2% | 1323.9 ± 6.3 | - |

#### 단계별 Ablation 성과 요약
1. **규칙 전용 PPO (`my-ppo-agent`) → BC + 혼합 상대 Self-Play (`my-ppo-sp-agent`)**: 벌점 **`-0.886점`** 단축 (`6.983 → 6.097`), 승률 **`+9.3%p`**, Elo **`+49.8`** 상승.
2. **Mean Pooling → Slot Self-Attention + Dual Critic + 안정화 (`my-v2-agent`)**: 벌점 추가 개선 (`6.036`), 매치 승률 **`41.0%` (+2.6%p)**, Elo **`1602.8`** 달성.
3. **최신 공개 2위(`calmdown-zye`, CTDE MARL) 대비**: 우리 `my-v2-agent`가 **`-0.540점`**, 승률 **`+13.0%p`**, Elo **`+31.6`** 차이로 확실히 앞서며 **공개 리더보드 기준 즉시 2위권** 확보.

---

## 5. 다음 단계 로드맵 (공개 1위 `hyunwoo-jung` 돌파 전략)

현재 1위 `hyunwoo-jung` (`5.300점`, `4.66M FLOPs`)과의 격차(`0.736점`)를 뒤집기 위한 3가지 핵심 과제입니다:

1. **공개 상위 엔트리를 리그 상대 풀에 편입 (제안서 2단계 리그 학습)**:
   * `train_v2.py`의 상대 풀에 `hyunwoo-jung`과 최신 `calmdown-zye`의 `entry.bin`을 스파링 상대로 직접 추가하여 상위권 메타(강력한 문샷 방어 및 후반 엔드게임 수싸움)에 적응.
2. **Actor 용량 확장 (`2.42M → 4.2M~4.6M FLOPs`)**:
   * `5,000,000 FLOPs` 예산의 90% 수준까지 활용하여 Slot Self-Attention을 **2-Layer (`slot_dim=96` 또는 `hidden_dim=320`)**로 확장.
3. **학습 스케일업**:
   * `total_envs=512`, `iterations=2,000 ~ 3,000`으로 학습량을 2~4배 늘리고 다중 시드(Seed) 검증 수행.

---

## 6. 주요 파일 및 실행 명령어

* **핵심 코드**: [`train_ppo.py`](./train_ppo.py) (v1) · [`train_v2.py`](./train_v2.py) (v2 통합 플래그십) · [`eval_league.py`](./eval_league.py) (전체 제출물 공식 리그 평가)
* **검증 통과 제출물**: [`submissions/my-v2-agent/`](./submissions/my-v2-agent) · [`submissions/my-ppo-sp-agent/`](./submissions/my-ppo-sp-agent) · [`submissions/my-ppo-agent/`](./submissions/my-ppo-agent)

```bash
# WSL Ubuntu 활성화
wsl -d Ubuntu-22.04
conda activate heart
cd ~/Heart-main
export XLA_PYTHON_CLIENT_PREALLOCATE=false

# 1. v2 통합 본 학습 실행
python -u train_v2.py \
  --bc-steps 40 --critic-warmup 20 --critic-mode dual \
  --iterations 1000 --total-envs 256 \
  --output-dir submissions/my-v2-agent --name "slot-attn-v2" --eval-league

# 2. 현재 submissions/ 폴더의 모든 모델 + 규칙 봇 공식 리그 평가
python -u eval_league.py --lineups 256 --rounds 4 --seed 0

# 3. 공식 CI 제출 규격 검증
python submissions/validate.py
```
