# Grokking 실험 (보류 중, branch `exp/grokking`)

질문: 작은 Transformer를 강한 weight decay로 아주 오래(full batch) 학습하면 주식 데이터에서도 지연 일반화(grokking, Power et al. 2022)가 나타나는가?

상태: **보류(paused)**. 소유자 결정으로 초기화·lr 쪽(초기 val 봉우리 줄이기, `exp/init-peak`)을 먼저 한다. 4종목 100k 체크포인트 run 3개는 30k step 체크포인트에서 멈췄고 `--resume`으로 이어 돌릴 수 있다. 16종목·64종목 run과 `ret` 나머지 격자는 돌리지 못했다.

## 설정

- 코드: `scripts/grokking.py` (테스트 `tests/test_grokking.py`). 실행 스크립트: `runs/grok/queue_*.sh`. 결과 JSON/PNG: `runs/grok/*.json`, `runs/grok/plots/*.png` (git 제외, 이 보고서만 커밋).
- 대조군 modadd: (a+b) mod 97, 입력 [a, b, =], 1층 d128 4 head, AdamW lr 1e-3 (betas 0.9/0.98), warmup 100 step, full batch, dropout 없음.
- 주식: fold 2 (train 끝 13391, val 13391-16263, test 16263-19128 bar), 종목별 하루 1표본(그날 마지막 bar), 입력은 직전 16 bar의 pooled 특징(`feats_64_0_earnown`, 종목 dummy 포함), 2층 d32 4 head (파라미터 약 2.9만), bf16, full batch. train은 val 시작 전 2년(4종목 2020표본), purge = 목표 horizon 7 bar. val은 log 간격 120회 평가, test는 best-val 시점과 마지막 시점에만 본다.
  - `vol`: 다음 7 bar log-RV (표준화, MSE). `sig`: 변동성 비례 삼중 장벽 k=0.5, h=7 (하락/없음/상승 약 29/37/34%, CE). `ret`: log(close[t+7]/close[t]) / train std (MSE, 0 예측 대비 skill과 방향 정확도). `ret`은 나중에 추가해서 100k run이 중간에 멈췄다.
- "암기" 시점 = train R² ≥ 0.9 (vol, ret) 또는 train 정확도 ≥ 0.95 (sig)인 첫 평가 step.
- GPU를 다른 작업과 나눠 쓰고 열 제한이 걸려 step당 약 10-40 ms였다. 그래서 모델을 W16 d32로 줄였고 CUDA graph로 step을 캡처했다(eager와 결과가 float 잡음 안에서 같음: step 1000 train loss 0.0114 vs 0.0099).

## 1. 대조군: modular addition은 grokking을 재현한다 (확인됨)

| run | 암기 step (train acc ≥ 0.99) | 일반화 step (val acc ≥ 0.99) | 간격 | 마지막 val acc |
|---|---|---|---|---|
| frac 0.3, wd 1.0 | 152 | **26,886** | 26,734 | 1.000 |
| frac 0.5, wd 1.0 | 207 | **2,647** | 2,440 | 1.000 |
| frac 0.3, wd 0 (대조) | 146 | 없음 (30k까지) | - | 0.294 |

암기 뒤 val 정확도는 약 0.29에 머문다(교환법칙으로 (b,a)가 train에 있는 쌍만 맞힘, 비율 ≈ train 비율). 그러다 wd 1.0에서만 뒤늦게 1.0으로 뛴다. 그림: `runs/grok/plots/ma_f30_wd1.png`, `ma_f50_wd1.png`, `ma_f30_wd0.png`.

## 2. 주식: 지연 일반화는 없다 (4종목 결과)

| run | step | 암기 step | 초기 best val (step) | 암기 뒤 val 최고점 (step) | 후반 best val (step) | 마지막 val | test@best | test@final |
|---|---|---|---|---|---|---|---|---|
| vol wd 1.0 | 100k | 186 | **0.6229 (86)** | 1.0452 (720) | 0.7219 (23,429) | 0.7252 | 0.6763 | 0.8137 |
| vol wd 0.1 | 50k | 178 | **0.6216 (86)** | 1.0705 (530) | 0.7051 (45,654) | 0.7087 | 0.6747 | 0.7341 |
| vol wd 0 | 30k | 181 | **0.6206 (83)** | 1.0879 (430) | 0.7582 (30,000) | 0.7582 | 0.6756 | 0.7738 |
| sig wd 1.0 | 100k | 139 | **1.1139 (53)** | 4.0979 (403) | 1.1620 (25,809) | 2.8140 | 1.1005 / acc 0.380 | 2.6357 |
| sig wd 0.1 | 50k | 136 | **1.1141 (55)** | 10.553 (2,725) | 2.8085 (149) | 6.3018 | 1.1028 / acc 0.379 | 5.5410 |
| sig wd 0 | 30k | 139 | **1.1142 (54)** | 14.665 (30,000) | 2.8582 (152) | 14.665 | 1.1021 / acc 0.379 | 13.179 |

(val/test loss는 표준화 MSE 또는 CE. 그림: `runs/grok/plots/vol_s4_wd1.png`, `sig_s4_wd1.png` 등.)

- **vol**: 약 150-190 step에 train을 외운다. 그 뒤 val이 1.05 정도로 치솟았다가 0.70-0.76까지 **일부 회복**하지만, 100k step까지 어느 wd에서도 초기 최소(0.62, step 83-86)로 돌아가지 않는다. 회복은 wd 0에서도 일어난다(1.088 → 0.758). 따라서 weight decay가 만든 grokking이 아니라, 암기 직후 과적합 봉우리가 가라앉는 현상(이중 하강과 비슷한 모양, 추정)이다. wd 0.1/1.0의 후반 값(0.705/0.722)이 wd 0(0.758)보다 조금 낫지만 초기 최소보다 13-16% 나쁘다.
- **sig**: val CE는 암기 뒤 폭발하고 회복하지 않는다(wd가 클수록 덜 나빠질 뿐). val 정확도 후반 최고(wd 1.0: 0.403 @5,489)와 초기 최고(0.396 @58)의 차이 0.007은 표준오차(약 0.012, val 1644표본)보다 작다.
- 초기 best 시점이 모두 50-90 step이라, 이 설정에서 일반화는 "암기 전"에만 일어난다.

## 3. 기존 모델과 비교 (test, fold 2, 4종목, 일봉 결정 시점 1636행, h7 log-RV MSE, 원 단위)

| 모델 | test MSE |
|---|---|
| grokking vol wd 1.0 @best (step 86) | 0.3203 |
| grokking vol wd 1.0 @final (100k) | 0.3854 |
| grokking vol wd 0 @best / @final | 0.3200 / 0.3665 |
| HGB, 같은 2년 train 행 | 0.3067 |
| train 평균 | 0.5613 |
| HAR-X (64종목 전체 train, 기존 run `uni_earn__harx`) | 0.2976 |
| TF 5 seed 앙상블 (기존 최선, `g_base_sens__tf`) | 0.2907 |
| HGB 통합 (기존, `uni_earn__hgb`) | **0.2740** |

sig(같은 test 행, CE / 정확도): grokking @best 1.1005 / 0.380, @final 2.6357 / 0.359, 같은 행 HGB 1.784 / 0.377, train 사전확률 1.1227 / 0.319. 늦게 학습한 모델은 모든 비교에서 초기 best보다 나쁘다. 기존 데이터 전체 기준선이 더 좋은 것은 train 데이터가 훨씬 많기 때문이기도 하다(같은 2년 행만 쓴 HGB도 grokking 모델보다 낫다).

## 결론 (현재까지)

- modular addition에서는 grokking이 분명히 재현된다(26.9k / 2.6k step). 주식 4종목 vol/sig에서는 100k step(wd 1.0)까지 **지연 일반화가 없다**. 암기 뒤 val이 일부 회복되는 현상은 wd 0에서도 생기고 초기 최소를 넘지 못한다.
- 이유(추정): modadd는 train 표본이 규칙(군 구조)을 완전히 결정하고 잡음이 없어, weight decay가 "외운 해"에서 "짧은 규칙 해"로 옮겨 갈 수 있다. 주식 목표는 잡음이 대부분이라 외운 해와 경쟁할 깨끗한 일반화 해가 없고, 남는 신호(vol의 지속성)는 암기 전 50-90 step에 이미 학습된다.
- 남은 것: 16종목·64종목(전체 train) run, `ret` 격자, 300k step 연장. 아래 명령으로 이어서 돌릴 수 있다.

## 이어서 돌리기

체크포인트(`checkpoints/grok/<name>/last.pt`, `best.pt`, git 제외)가 있는 run: `vol_s4_wd1_ck`, `sig_s4_wd1_ck`, `ret_s4_wd1` (각 30k step에서 정지). 같은 인자에 `--resume`과 더 큰 `--steps`를 준다(인자·데이터 fingerprint가 다르면 바로 실패한다).

```sh
PY=C:/Users/never/GitHub/Sample_Chart_Model/.venv-gpu/Scripts/python.exe
$PY -X utf8 scripts/grokking.py stock --target vol --set s4 --years 2 --wd 1.0 --steps 300000 --ckpt-every 10000 --name vol_s4_wd1_ck --resume vol_s4_wd1_ck
$PY -X utf8 scripts/grokking.py stock --target sig --set s4 --years 2 --wd 1.0 --steps 300000 --ckpt-every 10000 --name sig_s4_wd1_ck --resume sig_s4_wd1_ck
$PY -X utf8 scripts/grokking.py stock --target ret --set s4 --years 2 --wd 1.0 --steps 300000 --ckpt-every 10000 --name ret_s4_wd1 --resume ret_s4_wd1
$PY -X utf8 scripts/grokking.py report      # PNG + runs/grok/report_auto.md
```

재개 검증: CPU 테스트에서 200 step + 저장 + 400까지 재개 = 끊지 않은 400 step(minibatch, RNG·순열 복원 포함). GPU(CUDA graph + bf16)에서 300 → 600 재개의 train/val/test loss가 끊지 않은 run과 비트 단위로 같았다.
