# football-analytics

**Off-ball defending from tracking data: press quality and defensive positioning**

> 트래킹 데이터로 공을 갖지 않은 수비수의 기여를 평가하는 개인 연구 프로젝트. exPress의 압박 탈환 모델(xP)과 Spearman(2018)의 OBSO를 바탕으로, **압박의 질**과 **수비 위치 선정**을 선수별 점수 두 개로 따로 매긴다.

## 개요

### 왜 이 연구를 하는가

수비 기록은 대부분 공에 닿은 순간만 남는다. 태클, 가로채기, 압박 횟수 같은 기록이다. 하지만 압박이 성공하는 데는 압박하는 선수 옆에서 패스 길을 막고 있던 동료가 똑같이 중요하다. 상대가 우리 진영으로 올라왔을 때 실점 위험을 줄이는 것도 결국 공이 오기 전에 서 있는 위치다. 이런 기여는 기록에 남지 않는다.

exPress는 StatsBomb 360 데이터로 "압박 후 5초 안에 공을 되찾을 확률(xP)"을 예측해 압박을 평가했다. 선수 위치가 압박 성공에 미치는 영향을 정면으로 다룬 의미 있는 출발점이지만, 논문이 스스로 밝힌 한계도 있다.

- 360 데이터는 중계 카메라에 잡힌 선수만 담고 있어 일부 압박 장면이 불완전하다. 저자들도 트래킹 데이터로 보완할 것을 제안한다(4.1절, 6절).
- 위치를 옮겨 보는 반사실 예시는 영상을 보며 사람이 정한 위치로 만들었다(5.1절). 모든 압박에 자동으로 적용되는 비교 기준은 아니다.
- 선수 평가는 압박한 선수의 xP Difference(실제 결과 − 기대값)로 이뤄진다(5.3절). 압박 선수 옆에서 패스 길을 막은 동료의 기여는 따로 계산하지 않는다.
- 입력이 공과의 관계나 패스 길 위 상대 배치를 직접 표현하지 않는다는 점을 저자들도 향후 과제로 꼽았다(6절).

이 연구는 그 모델을 트래킹 데이터로 옮겨, 압박 선수가 아닌 **동료 수비수의 위치**가 탈환 확률을 얼마나 바꿨는지 계산한다. 같은 반사실 방법을 수비용으로 뒤집은 OBSO에 적용해, 상대 공격 전체에서 수비수의 위치가 실점 위험을 얼마나 줄였는지도 계산한다.

### 두 점수

| | 압박의 질 | 수비 위치 선정 |
|---|---|---|
| 질문 | 압박 순간, 이 선수의 위치가 탈환 확률을 높였나? | 상대가 공을 가진 동안, 이 선수의 위치가 실점 위험을 줄였나? |
| 장면 | 상대가 우리 수비 1/3에 들어오기 전의 압박 20,400건 (트래킹 규칙으로 감지한 30,902건 중) | 상대 공격 전체, 1초마다 21.6만 장면 |
| 가치 모델 | xP: 5초 안 탈환 확률 (exPress 피처 + 6초 맥락) | 수비 OBSO: 공이 갈 곳 × 상대가 먼저 잡을 확률 × 그 지점의 xG |
| 기여 | xP(실제) − xP(이 선수를 고스트 위치로 옮긴 경우), × 구역 가치(골 단위) | 위험도(고스트) − 위험도(실제), 섀플리 값 |
| 결과물 | 10점 평점 하나 | 10점 평점 하나 |

- **고스트**는 "그 팀의 대형과 공 위치가 주어졌을 때 그 역할의 선수가 평소 서는 위치"이다. 경기마다 선수별로 `팀 중심 + a + B·공 위치`를 최소제곱으로 맞춘다. 실제 위치와 고스트의 차이가 위치 선정의 효과이다.
- 두 점수는 **가중치로 합치지 않는다.** 서로 다른 능력이고, 선수 단위 상관도 0.14로 낮다.
- 두 점수 모두 같은 라인(수비/미드/공격) · 같은 구역의 평균을 뺀다. 자기 박스 앞에서 오래 수비한 팀의 수비수가 유리해지는 편향을 없애기 위해서다. 라인은 로스터 표기를 따르되, 그 전·후반에 실제로 수비 라인에 선 선수(가장 깊은 5명 안, 맨 뒤 선수와 7 m 이내)는 수비수로 본다. 윙백으로 내려선 윙어가 공격수 평균과 비교되지 않게 하기 위해서다.

### 데이터

데이터마다 한 가지 역할만 맡는다. 데이터는 저장소에 넣지 않는다(각 라이선스 참고).

| 데이터 | 형태 | 역할 |
|---|---|---|
| StatsBomb 360: Euro 2020·2024, Leverkusen 23/24 | 이벤트 + 프리즈 프레임 | xP 학습 (36,259건) |
| StatsBomb 360: 월드컵 2022 | 이벤트 + 프리즈 프레임 | xP 시험 (14,504건, exPress와 같은 시험셋). 분석가가 태깅한 압박 1.2만 건은 PFF 트래킹 위에 올려 xP를 트래킹에서도 시험 |
| PFF FC 월드컵 2022 공개 데이터 64경기 | 방송 기반 트래킹(5 Hz로 사용) + 이벤트 | 두 점수를 실제로 매기는 데이터. 슈팅 xG와 구역 가치도 여기서 맞춤 |
| DFL 공개 데이터 7경기 (Bassek et al. 2025) | 22명 전원 실측 트래킹 | OBSO 파라미터 검토 |
| PFF 분석가 등급 | 플레이별 −2 ~ +2 | **사용 안 함.** 패스·슈팅까지 합친 경기 전체 평가라 이 연구의 목적과 맞지 않는다 |

PFF 트래킹은 중계 영상에서 뽑은 것이라 화면 밖 선수 위치는 PFF의 추정값이다(한 경기 확인 기준 약 69%). 추정 위치를 빼면 오히려 신뢰도가 떨어져(0.49 → 0.41) 그대로 쓴다.

### 파이프라인

![파이프라인: 데이터 → 준비 → 모델 → 두 점수 → 검증](docs/pipeline.svg)

| 단계 | 스크립트 | 하는 일 | 출력 |
|---|---|---|---|
| 1 | `01_statsbomb_presses.py` | 360 압박 이벤트와 exPress 라벨(5초 안 탈환) | `data/sb360_pressures.pkl` |
| 2 | `02_since_loss.py` | 압박 팀이 마지막으로 공을 만진 뒤 지난 시간(펩의 6초 규칙) | `data/sb360_since.pkl` |
| 3 | `03_pff_presses.py` | 트래킹 규칙으로 압박 감지: 4.6 m 안으로 다가서는 순간 | `results/presses/` |
| 4 | `04_sync_statsbomb_pff.py` | StatsBomb 시계를 PFF 영상 시간에 맞추고, 압박 선수를 이름으로 연결 | `data/sb_presses_on_pff.pkl` |
| 5 | `05_statsbomb_presses_on_pff.py` | 분석가 압박을 트래킹 프레임에 고정(±1초, 5 m 이내) | `results/xp/presses_sb.pkl` |
| 6 | `06_train_xp.py` | xP 4종 × 시드 3개 학습, 360과 PFF에서 시험, DeLong 검정 | `results/xp/` |
| 7 | `07_press_score.py` | 압박 점수: 고스트 반사실 기여 × 구역 가치 | `results/press/` |
| 8 | `08_fit_obso.py` | DFL 패스로 OBSO 파라미터를 맞춰 논문 값과 비교 | `results/positioning/obso_params.json` |
| 9 | `09_positioning_score.py` | 수비 위치 점수: 상대 공격 1초마다 OBSO, 한 명씩·섀플리 기여 | `results/positioning/paper/` |
| 10 | `10_evaluate.py` | 경기 간 신뢰도, 섀플리 vs 한 명씩, 위험도의 슈팅 예측 | `results/eval.json` |
| 11 | `11_ratings.py` | 경험적 베이즈 축소 후 10점 평점 두 개 | `results/ratings/` |
| 12 | `12_team_validation.py` | 팀 점수가 다른 경기의 허용 xG를 예측하는지 | `results/team_validation.json` |
| 13 | `13_role_checks.py` | 포지션별 점검: 누가 압박하나, 섀플리가 어디서 달라지나, 신뢰도 표본, 라인별 두 점수 상관 | `results/role_checks.json` |

### 결과

**xP (5초 안 탈환 확률), AUC, 시드 3개 평균**

| 모델 | 360 월드컵 (14,504) | PFF 트래킹 위 분석가 압박 (12,037) |
|---|---|---|
| base (exPress 피처, 현재 장면만) | 0.595 | 0.609 |
| + 6초 맥락 (`base_t`) | 0.601 | 0.614 |
| + 패스길 (`lanes_soft`) | 0.609 | 0.618 |
| + 패스길 + 6초 (`lanes_soft_t`) | **0.614** | **0.623** |

- exPress 논문은 직전 행동 3개까지 쓴 XGBoost로 0.607이다. 이 연구는 트래킹으로 옮길 수 있도록 현재 장면만 쓴다.
- 6초 맥락의 이득은 작지만 일관된다: +0.005~0.006, DeLong p = 1e-4 (360), 6e-4 (PFF).
- 압박 점수에는 `base_t`를 쓴다. 패스길 모델은 예측은 더 잘하지만, 선수 한 명을 옮겼을 때의 반응이 장면마다 흔들려 기여의 신뢰도가 낮았다(0.17 vs 0.35, 라인 보정 변경 전 기준).

**두 점수**

| | 압박의 질 | 수비 위치 선정 |
|---|---|---|
| 경기 간 신뢰도 (Spearman-Brown, 4경기 이상 뛴 125명) | 0.36 [0.21, 0.49] | **0.50** [0.36, 0.61] (한 명씩 0.39, 섀플리 우위 +0.10 [0.03, 0.19], 199/200 분할) |
| 가치 모델의 예측력 | xP AUC 0.601 (점수에 쓴 base_t; 가장 높은 모델 0.614) | 위험도 → 10초 안 상대 슈팅 AUC **0.81** (구역 안 0.55–0.68) |
| 팀 단위 외부 검증 (다른 경기 허용 xG와의 ρ) | −0.08, 관계 없음 | 위험도 +0.31 [0.10, 0.46]; 선수 점수 합 −0.15 [−0.30, 0.03] |
| 평가 선수 (180분 이상) | 317명 | 314명 |

구역 가치(압박 성공 − 실패 후 15초 순 xG, 골 단위)는 U자 모양이다. 양쪽 박스 근처가 가장 크다(0.011, 0.016), 중원은 0.006–0.008.

**팀 단위 외부 검증.** 한 팀의 한 경기를 빼고, 그 팀의 다른 경기 평균으로 빠진 경기의 허용 xG를 예측했다(128 팀-경기).
- OBSO 위험도는 과거 허용 xG(0.24)보다 잘 맞히고, 그걸 통제해도 +0.20 [0.07, 0.34]이 남는다. 수비 OBSO가 실제 결과와 연결된다는 근거다.
- 선수 점수를 팀으로 합친 값은 방향은 맞지만 유의하지 않다. 고스트가 "그 팀 대형 안의 평범한 위치"라서 팀 전체의 수비 수준은 고스트에 흡수되고, 점수는 팀 안에서의 배치 차이만 잰다.

**포지션별 점검** (`13_role_checks.py`)
- **센터백은 거의 압박하지 않는다.** 우리 1/3 밖 압박이 90분당 센터백 3.4회, 풀백 8.3회, 미드필더 19.1회, 공격수 20.9회다. 센터백 압박의 61%는 우리 1/3이나 박스 안이다. 압박 점수는 압박한 선수가 아니라 옆 동료를 평가하므로, 센터백도 뒤를 받치는 동료로 기여 행을 받는다(45,462행, 기여 0 비율 55%; 풀백 37,020행, 61%).
- **섀플리는 주로 박스 안에서 값을 바꾼다.** 센터백의 장면당 기여는 공이 우리 박스에 있을 때 한 명씩 9.0 → 섀플리 11.0(+22%), 우리 1/3에서 +7%, 하프라인 근처에서는 거의 같다(단위 1/10,000골). 두 센터백이 골문 앞 같은 칸들을 함께 막을 때 한 명씩 옮기면 둘 다 0이 되던 몫이 나뉜다. 미드필더와 공격수는 섀플리 쪽이 약 30% 낮다.
- **신뢰도 표본.** 45분 이상 4경기 이상 뛴 125명, 평균 4.7경기(짝수로 나누면 4.4경기)다. 같은 경기당 잡음을 가정한 Spearman-Brown 추정으로 리그 한 시즌(34경기)이면 압박 0.81, 위치 0.88이다. 실제 확인은 향후 과제다.
- **라인 안에서 두 평점의 상관.** 수비 0.26, 미드 0.00, 공격 0.02다. 미드필더도 두 능력을 함께 갖는 경우가 드물다(키미히 8.0 / 7.5는 예외).

**평점 상위 5명** (평균 6.8, 표준편차 0.6은 임시 척도)

| 압박의 질 | 수비 위치 선정 |
|---|---|
| Sergio Busquets (ESP) 8.6 | Joe Rodon (WAL) 8.7 |
| Tyler Adams (USA) 8.4 | Antonio Rüdiger (GER) 8.4 |
| Pedri (ESP) 8.1 | Jorge Sánchez (MEX) 8.4 |
| Joshua Kimmich (GER) 8.0 | Kyle Walker (ENG) 8.3 |
| Álvaro Morata (ESP) 8.0 | Steven Vitória (CAN) 8.3 |

### 설계 결정과 근거

- **압박은 양이 아니라 질로 본다.** 압박 횟수는 신뢰도가 0.92로 높지만 많이 뛴 것만 잰다. 점수는 압박 장면당 평균 기여다.
- **압박 점수는 상대 빌드업을 끊으러 가는 압박만 본다.** 상대가 우리 수비 1/3(하프라인 뒤 17.5 m 너머)에 들어온 뒤의 압박은 뺀다. 전체 압박의 34%다. 내려앉은 수비는 수비 위치 점수가 상대 공격 전체에서 이미 평가하므로 이중으로 세지 않는다. 빼기 전보다 신뢰도도 조금 오른다(0.34 → 0.36). 상대 진영 압박만 남기면 정의는 더 엄격하지만 신뢰도가 0.24로 떨어져 택하지 않았다.
- **섀플리 기여.** 한 명씩 옮기면 두 수비수가 같은 공간을 나눠 막을 때 둘 다 기여가 0이 된다. 무작위 순서 16개로 섀플리 값을 근사했고, 신뢰도가 0.39에서 0.50으로 올랐다.
- **OBSO는 상대 공격 전체에 적용한다.** 압박 순간만 쓰면 내려앉은 수비를 평가하지 못한다. 신뢰도는 비슷하고(0.54 → 0.53), 슈팅 예측은 0.79에서 0.81로 올랐다.
- **OBSO 파라미터는 논문 값을 유지한다.** DFL 패스로 맞춘 값은 공을 누가 잡는지는 더 잘 맞혔지만(검증 NLL 1.03 → 0.57), 실제 상대 슈팅 예측은 논문 값이 조금 나았다(0.811 vs 0.806). 목적이 실점 위험이라 슈팅 예측으로 골랐다.
- **6초 맥락은 피처로만 넣는다.** 라벨은 exPress와 같은 5초 안 탈환이고, 6초 규칙은 압박 직전 상황(공을 잃은 지 얼마나 됐나)을 설명하는 입력이다.
- **선택은 내부 기준으로만 했다.** 경기 간 신뢰도, xP AUC, 위험도의 슈팅 AUC다. PFF 분석가 등급은 경기 전체 평가라 기준에서 뺐다.

### 한계

- 압박 점수의 신뢰도(0.36)는 아직 낮고, 팀 실점 위험과의 연결도 보이지 않는다. 개별 선수를 단정하기엔 약하다.
- PFF 트래킹 위치의 상당 부분이 화면 밖 추정값이다.
- 평점 척도(6.8 / 0.6)는 임시값이다.
- 라인 판정 규칙(5명, 7 m)은 단순한 기준이다. 로스터 표기로 공격수인 미토마는 독일·스페인전 후반에 윙백으로 섰는데, 처음에는 공격수 평균과 비교돼 수비 위치 1위(8.8)로 나왔다. 수비 라인 판정을 넣은 뒤에는 6.4(244위)다. 비교 기준이 평점을 크게 바꿀 수 있다는 사례다.
- 월드컵 한 대회라 선수당 경기 수가 3–7경기로 적다.
- 두 점수는 점유율이나 상대 수준으로 보정하지 않는다. 점유율과의 팀-경기 상관은 수비 위치 +0.32, 압박 +0.16이다. 강팀의 선수가 압박과 수비를 잘하는 것도 실력의 일부라고 보고 그대로 두었다. 다만 같은 팀 안에서도 점유율이 높은 경기에 수비 위치 점수가 높아(+0.24), 약한 상대를 만난 이득이 일부 섞여 있을 수 있다.
- 팀 단위 평가(팀 수비 조직력, 압박 시퀀스)는 하지 않는다. 32팀이 3–7경기씩, 조 편성에 따라 고르지 않은 상대를 만나는 토너먼트에서는 팀 점수의 신뢰도와 상대 수준 보정을 믿을 만하게 추정하기 어렵다. 모든 팀이 서로 만나는 리그 한 시즌 데이터에서 할 향후 과제로 남긴다.

### 저장소 구성

```
src/opress/      라이브러리: 데이터 로더(pff, dfl, sb360), 압박 감지(press), 피처(features, context),
                 xP 모델(model), 고스트(ghosts, marking), 수비 OBSO(obso), 구역·xG(zones), 점수(scores)
scripts/         01–13 파이프라인 단계
tests/           합성 데이터 테스트 (다운로드 없이 실행)
results/         요약 결과 (json, 평점 csv). 중간 산출물(pkl)은 버전 관리하지 않음
trajectory/      1단계(중간보고까지): Metrica 데이터, ST-GNN(GCN + TCN) 궤적 예측
```

`trajectory/`는 중간보고까지의 1단계다. 22명 궤적을 그래프로 예측해 "평범한 움직임"을 만들고, 그걸로 공간 창출 가치를 재려는 계획이었다. 실명 선수가 있는 데이터로 옮기면서 주제를 압박과 수비 위치로 좁혔다. 1단계의 "평범한 움직임과 실제의 차이"라는 아이디어가 지금의 고스트로 이어졌다. ST-GNN 고스트도 시험했으나, 2초 뒤 위치를 예측하는 모델이라 실제 위치와 너무 가까워(중앙값 1.4 m) 위치 선정 대신 마지막 2초의 움직임을 재게 되어 최종 점수에는 쓰지 않았다.

### 실행

```bash
pip install -e '.[dfl]'
# 데이터 준비
#   PFF FC 월드컵 2022 공개 데이터 -> data/pff/FIFA World Cup 2022/ (Metadata, Rosters, Event Data, Tracking Data, players.csv)
#   StatsBomb open data, DFL(kloppy)은 스크립트가 내려받음
python scripts/01_statsbomb_presses.py
python scripts/02_since_loss.py
python scripts/03_pff_presses.py
python scripts/04_sync_statsbomb_pff.py
python scripts/05_statsbomb_presses_on_pff.py
python scripts/06_train_xp.py
python scripts/07_press_score.py           # 맨마킹 고스트 DB를 처음 한 번 만든다
python scripts/08_fit_obso.py
python scripts/09_positioning_score.py     # 가장 오래 걸린다 (64경기 × 섀플리)
python scripts/10_evaluate.py
python scripts/11_ratings.py
python scripts/12_team_validation.py
python scripts/13_role_checks.py
pytest
```

XGBoost는 macOS에서 libomp 문제로 sklearn `HistGradientBoostingClassifier`로 대체했다. 결과는 시드 3개의 평균이다.

### 참고 문헌

- exPress: 압박 후 탈환 확률 모델 (MIT Sloan Sports Analytics Conference). 라벨 정의와 기본 피처, 시험셋을 따랐다.
- W. Spearman (2018). Beyond Expected Goals. MIT Sloan Sports Analytics Conference. OBSO 구조와 pitch control, 파라미터.
- Bassek et al. (2025). DFL 공개 트래킹·이벤트 데이터.
- PFF FC FIFA World Cup 2022 공개 데이터, StatsBomb Open Data.

## English summary

Two separate player scores for off-ball defending, computed on the 64 PFF FC World Cup 2022 tracking matches:

- **Press quality.** For each tracking-detected press, every off-ball teammate is moved to a *ghost* position (where a player in that role ordinarily stands given team shape and ball), and the drop in xP (probability of regaining the ball within 5 s, the exPress label) is the player's credit, weighted by the goal value of a regain in that zone. xP is a gradient-boosting model trained on StatsBomb 360 (Euro 2020/2024, Leverkusen 23/24), tested on the 360 World Cup 2022 set (AUC 0.601 for the model used, 0.614 best) and on 12,037 analyst-tagged presses placed on PFF tracking (0.623 best). A "6-second rule" context feature (time since the pressing team lost the ball) adds a small but significant +0.005 AUC.
- **Defensive positioning.** Spearman's OBSO turned around: every second of the opponent's possession, danger = sum over the pitch of where the ball goes next × attacking pitch control × location xG. A defender's credit is his Shapley share of the danger increase when defenders are moved to their ghosts. Danger predicts an opponent shot within 10 s with AUC 0.81.

Both scores are adjusted by line × zone means and reported as two separate 10-point ratings (empirical-Bayes shrinkage); they are never combined. The press score counts only presses made before the opponent reaches the defending team's third (20,400 of 30,902). Cross-match reliability is 0.36 (press) and 0.50 (positioning; 0.39 with one-at-a-time credit). Lines follow the roster, except that a player who stood in the back line in that half counts as a defender. In a leave-one-match-out team check, a team's mean OBSO danger predicts the xG it concedes in another match (ρ 0.31, still 0.20 after controlling for past xG conceded); summed player credits point the right way but are not significant, because the ghost already absorbs the team's overall shape. PFF analyst grades are not used for validation: they grade the whole match, not pressing or positioning. Role checks (step 13): centre-backs press 3.4 times per 90 outside their own third (forwards 20.9), so the press score credits them as cover rather than as pressers; Shapley changes centre-back credit mainly when the ball is in their own box (+22%), where two centre-backs cover the same cells; reliability uses the 125 players with four or more matches of 45+ minutes.

`trajectory/` holds the first phase of the project (ST-GNN trajectory prediction on Metrica data, reported at the midterm).
