# Classifier V2 탐색 파이프라인

## 목적

V1 분류기는 사전 시간창의 14채널을 네 구간으로 나눈 56개 특징과
`LogisticRegression(C=0.5)`을 사용했다. V2는 같은 movement-QC epoch를 사용하되,
ERP 가설에 맞는 저차원 특징과 강한 규제를 별도 산출물로 비교한다. V1 결과는
수정하거나 덮어쓰지 않는다.

V2는 `observed-v001` 결과를 확인한 뒤 설계했으므로 모두 **post-hoc exploratory**다.
독립 참가자 자료 없이 confirmatory 성능으로 보고하지 않는다.

## 모델

| 모델 | 특징 | 새 참가자 calibration | C |
|---|---|---|---|
| `roi_mean_uncalibrated` | 사전 ROI와 전체 시간창 평균 1개 | 없음 | 0.001 고정 |
| `roi_mean_batch_centered` | ROI 평균 1개 | 라벨 없는 session 평균 제거 | 0.001 고정 |
| `roi_time_bins_batch_zscore_nested` | ROI 평균 4개 시간 bin | 라벨 없는 session z-score | inner LOSO |
| `all_channel_bins_batch_zscore_nested` | 14채널 x 4개 시간 bin | 라벨 없는 session z-score | inner LOSO |

주 모델은 `roi_mean_uncalibrated`다. N400은 `P7/P8/O1/O2`, 300-500 ms이고
P600은 같은 ROI의 500-800 ms다. 이는 `config/analysis.observed.toml`에서 읽는다.

## 검증 계약

- 바깥 평가는 참가자 한 명 전체를 제외하는 LOSO다.
- 조정 가능한 모델의 `C`는 바깥 학습 참가자 안에서 inner LOSO로 선택한다.
- 주 지표는 참가자별 balanced accuracy의 단순 평균인 macro participant BA다.
- 인구 일반화 검정은 참가자 BA와 0.5 차이의 exact sign-flip을 사용한다.
- 자극 검정은 동일 item의 factorial pair를 모든 참가자에서 함께 뒤집는다.
- 별도 stress test는 한 참가자와 item fold 하나를 학습에서 동시에 제외한다.
- 모든 참가자가 동일한 자극 순서를 본 한계는 그대로 명시한다.

trial을 임의로 train/test에 섞는 평가는 만들지 않는다. 같은 참가자의 EEG 특성이
양쪽에 들어가면 성능이 과대평가될 수 있기 때문이다.

## Pseudo-trial

무보정 주 모델과 batch-centered ROI 모델 각각에서 같은 참가자와 class의 5개 또는
10개 trial을 겹치지 않게 평균한 뒤 LOSO를 반복한다. batch-centered 결과는 라벨 없는
전체 session을 calibration에 사용할 수 있는 경우에만 적용한다. 한 반복 안에서는 원
trial을 한 번만 쓰지만 반복 사이에는 다시 사용한다. 따라서 반복 점수를 독립 표본이나
추가 참가자로 세지 않는다.

## 실행

전체 관측자료 파이프라인에는 V2가 포함되어 있다.

```bash
./scripts/run_observed_analysis.command observed-v002 video-v001
```

기존 분석 ID에 V2만 추가할 때는 다음을 실행한다.

```bash
.venv/bin/brainviz-classifier-v2 \
  --config config/analysis.observed.toml \
  --model-ready-tsv \
    data/derivatives/model-ready-observed/observed-v001/all_epochs_with_qc.tsv \
  --output-root data/derivatives/results-observed/observed-v001 \
  --data-kind observed \
  --permutations 1000 \
  --pseudotrial-repeats 200
```

## 산출물

- `classifier_v2_metrics.json`: 전체 규칙, 모델, 검정, null 분포
- `classifier_v2_fold_metrics.tsv`: 참가자별 성능
- `classifier_v2_predictions.tsv`: trial별 out-of-fold 예측
- `classifier_v2_summary.md`: 발표 및 검토용 요약
- `classifier_v2_benchmark.png/.svg`: 모델, 일반화, pseudo-trial 비교

성능이 높은 후보만 골라 주 결과로 바꾸지 않는다. 모든 후보와 참가자별 fold를 함께
보존하고, 최종 연구 결론은 ERP와 참가자 수준 추론을 우선한다.
