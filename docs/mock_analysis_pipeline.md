# 모의 XDF 및 결과 보고서 파이프라인

## 목적

P002, P005, P006의 EEG XDF가 없는 상태에서 전처리·통계·시각화 코드가 끝까지
작동하는지 검증하기 위한 **합성 시험 자료**다. 모의 XDF는 실제 EEG의 복구본,
대체값, 결측치 대치값이 아니다.

```text
실제 PsychoPy events TSV의 marker 시점
  + 완전히 합성한 19채널 EPOC X 호환 신호
  -> data/mock/sourcedata/*.xdf
  -> 고정 MNE 전처리
  -> data/mock/derivatives/preprocessing
  -> 통계·QC·분류·슬라이드 그림
  -> data/mock/derivatives/results
```

## 분리 원칙

- 실제 원본: `data/sourcedata/`
- 실제 derivative: `data/derivatives/`
- 모의 XDF와 모든 산출물: `data/mock/`
- 모의 XDF header, manifest, 모든 그림 상단에 `SYNTHETIC MOCK`을 기록한다.
- 생성기와 보고서는 경로에 이름이 정확히 `mock`인 디렉터리가 없으면 실행을 거부한다.
- 모의 참가자를 실제 참가자와 합쳐 표, 통계, 모델을 만들면 안 된다.
- 논문·발표의 연구 결과에는 모의 수치나 그림을 사용하지 않는다. 현재 그림은 레이아웃과
  분석 파이프라인 검증용이다.

marker 시점은 각 참가자의 기록된 events TSV에서 가져오지만 EEG 값은 어떤 실제 EEG도
복제·보간·학습하지 않고 고정 seed로 합성한다. 합성 신호에는 조건별 N400/P600 형태와
조건 균형을 유지한 artifact가 주입되어, 알려진 효과와 제거 trial을 회수하는지 확인한다.

## 실행

분석 의존성을 설치한 뒤 전용 명령 하나를 실행한다.

```bash
cd emotiv-n400-study
.venv/bin/python -m pip install -e '.[analysis,dev]'
./scripts/run_mock_analysis.command
```

이 명령은 다음을 순서대로 수행한다.

1. P002/P005/P006 모의 XDF와 생성 manifest 작성
2. 각 XDF를 실제 자료와 같은 설정으로 전처리
3. 참가자 수준 기술통계와 효과크기 산출
4. split-half 신뢰도와 leave-one-participant-out 분류 평가
5. 250회 참가자 내부 label permutation으로 분류 null 분포 산출
6. 3200x1800 PNG와 편집 가능한 SVG 슬라이드 자산 생성

## 주요 산출물

```text
data/mock/mock_xdf_manifest.json
data/mock/derivatives/results/
  metrics_summary.json
  slide_asset_manifest.json
  participant_condition_metrics.tsv
  participant_contrasts.tsv
  participant_qc_metrics.tsv
  participant_forest_intervals.tsv
  channel_baseline_noise.tsv
  classifier_fold_metrics.tsv
  01_pipeline_provenance_qc.png/.svg
  02_erp_n400.png/.svg
  03_erp_p600.png/.svg
  04_factorial_condition_effects.png/.svg
  05_participant_effect_forest.png/.svg
  06_effect_topographies.png/.svg
  07_spectral_quality_reliability.png/.svg
  08_classifier_validation.png/.svg
  09_validation_summary.png/.svg
```

## 통계 및 모델 원칙

- 효과의 분석 단위는 trial이 아니라 참가자다.
- 평균과 SD 외에 participant bootstrap CI, t interval, Cohen `dz`, small-sample
  Hedges 보정값, exact two-sided sign-flip `p`, 부호 일치도, leave-one-out 범위를 기록한다.
- 참가자별 forest interval은 각 조건 안에서 trial을 재표집한다.
- 분류기는 사전 고정된 시간창의 `14 channels x 4 temporal bins`만 사용한다.
- 표준화와 모델 학습은 fold의 훈련 참가자 안에서만 수행하며, 매 fold에서 한 참가자 전체를
  평가 자료로 남긴다.
- 모의 자료의 높은 회수율과 분류 성능은 코드 검증 결과일 뿐 연구 가설을 지지하지 않는다.
