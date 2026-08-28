# EEG 분석 파이프라인

## 1. 분석 범위

이 파이프라인은 EPOC X와 PsychoPy marker가 함께 든 XDF를 수정하지 않고 다음 derivative를 생성합니다.

```text
XDF
  -> EEG/marker stream 명시적 선택
  -> 14개 EPOC X 전극 추출 및 uV -> V 변환
  -> MNE RawArray + standard 10-20 montage
  -> 0.1-30 Hz zero-phase FIR filter
  -> average reference
  -> target/predicate epoch
  -> 고정 peak-to-peak/flat artifact rejection
  -> trial amplitude, condition ERP, participant QC
  -> cohort descriptive contrasts와 leave-one-participant-out 결과
```

원본은 `data/sourcedata/`, 모든 결과는 `data/derivatives/`에 두며 둘 다 Git에서 제외됩니다.

## 2. 분석 anchor

현재 한 segment는 450 ms 제시되고 100 ms 공백 뒤 다음 segment가 시작합니다. 따라서 표적어 onset 후 550 ms부터 다음 단어 ERP가 겹칩니다.

| 분석 | anchor | 시간창 | 기본 ROI |
|---|---|---:|---|
| N400 | `TARGET_ONSET` | 300-500 ms | P7, P8, O1, O2 |
| P600 | 각 trial의 마지막 segment onset | 500-800 ms | P7, P8, O1, O2 |

P600을 표적 명사 onset의 500-800 ms에서 측정하면 다음 segment onset과 겹치므로 기본 분석에서 사용하지 않습니다. 마지막 segment는 현재 자극에서 술어이며, XDF에 기록된 모든 `WORD_ONSET`/`TARGET_ONSET` 중 가장 큰 `segment_position`으로 확정합니다.

EPOC X에는 Cz/Pz가 없으므로 centro-parietal ERP를 직접 측정할 수 없습니다. 기본 ROI는 사용 가능한 후방 전극으로 제한한 장비 적응형 ROI이며, 최종 보고서에서 이 제약을 명시해야 합니다.

## 3. 조건 contrast

현재 stimulus manifest는 다음 2x2 정의를 사용합니다.

| 조건 | semantic fit | grammar |
|---|---|---|
| SET_A | low | normal |
| SET_B | low | violation |
| SET_C | high | violation |
| SET_D | high | normal |

참가자별 기술 contrast는 다음과 같습니다.

```text
semantic = mean(A, B) - mean(C, D)
grammar = mean(B, C) - mean(A, D)
interaction = (B - A) - (C - D)
```

N400은 음전위가 위로 표시되며, `semantic`이 음수일 때 low-fit 조건이 더 음성이라는 뜻입니다. 코호트 CLI는 소표본에서 자동 유의성 검정을 하지 않고 개인값, 평균, 표준편차, 부호 일치도와 leave-one-participant-out 평균만 기록합니다.

## 4. 현재 고정 설정

모든 값은 `config/analysis.toml`에 있습니다.

- sampling rate: 128 Hz; 상향 resampling하지 않음
- filter: 0.1-30 Hz, zero-phase FIR
- reference: 14채널 average reference
- epoch: -200~1000 ms
- baseline: -200~0 ms
- epoch reject: EEG peak-to-peak 250 uV 초과
- flat reject: peak-to-peak 0.5 uV 미만

`250 uV` artifact 기준과 후방 ROI는 현재 데이터의 조건 효과를 검정하기 전에 만든 **잠정 분석 규칙**입니다. 남은 참가자 수집 중 임계값을 참가자별로 바꾸면 안 됩니다. 최종 분석 규칙을 변경한다면 이유와 변경 시점을 기록하고, 기존 설정 결과도 sensitivity analysis로 보존합니다.

EOG 채널이 없고 EEG가 14채널이므로 ICA를 자동 적용하지 않습니다. 눈·근육 artifact는 현재 고정 peak-to-peak 기준과 참가자 QC를 통해 다룹니다. 불량 전극을 수집 기록으로 사전에 확정한 경우에만 `--bad-channel P7`처럼 지정합니다.

영상의 movement 기록은 연습 뒤 본실험 시작 Space 소리를 0으로 두며 XDF의
`BLOCK_START`에 정렬합니다. `start,end` CSV 입력, P001 휴식 anchor 보정, 원본을
수정하지 않는 학습 제외 마스크는 [영상 주석 파이프라인](video_annotation_pipeline.md)에
정리되어 있습니다. 과거 `RUN_START`/`DISPLAY_READY` 후보 결과는 최종 분석에 사용하지
않습니다.

## 5. 실행

분석 의존성을 한 번 설치합니다.

```bash
cd emotiv-n400-study
.venv/bin/python -m pip install -e '.[analysis,dev]'
```

모든 participant XDF를 전처리합니다. 기본 스크립트는 이미 처리된 run을 건너뛰므로 새 XDF만 추가한 뒤 그대로 다시 실행할 수 있습니다. 기존 derivative를 의도적으로 다시 만들 때만 `--overwrite`를 사용합니다.

```bash
./scripts/run_preprocessing.command
./scripts/run_preprocessing.command --overwrite
```

그다음 코호트 보고서를 생성합니다.

```bash
./scripts/run_cohort_analysis.command
```

프로토콜 이탈 참가자를 제외한 sensitivity 결과도 별도로 만들 수 있습니다.

```bash
.venv/bin/brainviz-cohort \
  --config config/analysis.toml \
  --output-root data/derivatives/group_without_P001 \
  --exclude P001
```

observer timer 기준이 확정된 뒤 movement 중첩 epoch를 제외한 sensitivity 보고서를 생성할 수 있습니다.

```bash
.venv/bin/brainviz-cohort \
  --config config/analysis.toml \
  --output-root data/derivatives/group_observer_sensitivity \
  --exclude-observer-overlap block_start
```

영상 CSV가 확정된 뒤 전처리와 학습용 epoch 표를 한 번에 만들려면 다음을 실행합니다.

```bash
./scripts/run_model_ready_pipeline.command analysis-v001 video-v001
```

## 6. 참가자별 출력

```text
data/derivatives/preprocessing/sub-P003/ses-S001/eeg/
  *_desc-filtered_raw.fif
  *_anchor-target_epo.fif
  *_anchor-target_ave.fif
  *_anchor-predicate_epo.fif
  *_anchor-predicate_ave.fif
  *_trial_features.tsv
  *_erp_waveforms.tsv
  *_preprocessing_qc.json
  *_preprocessing_qc.png
  *_observer_epoch_overlaps.tsv  # observer 기록이 있을 때만
```

QC JSON에는 원본 XDF, 분석 설정, stimulus manifest의 SHA-256을 기록하므로 어떤 입력과 설정으로 derivative를 만들었는지 확인할 수 있습니다.

## 7. 현재 자료 상태

- P001: XDF와 120 main trial 존재. 휴식 진행 방식이 현재 자동 20초 방식과 다르므로 protocol deviation으로 기록
- P002: events TSV만 있고 XDF가 없어 EEG 분석에서 제외
- P003: XDF와 120 main trial 존재
- P004: XDF와 120 main trial 존재; P003보다 artifact 비율이 높음

P001 포함 결과를 기본 기술 보고서에 표시하되, P001 제외 sensitivity 결과도 함께 보존합니다. 최종 참가자 포함/제외는 조건별 ERP를 보고 정하지 않고, XDF 완전성 및 사전에 고정한 artifact 기준으로 결정합니다.

## 8. 아직 포함하지 않는 단계

LLM surprisal과 semantic-fit 계산은 모델·tokenizer·점수 정의를 먼저 확정해야 하므로 현재 전처리 코드에 임의 구현하지 않았습니다. 추후 stimulus metric 표를 `trial_id`로 `_trial_features.tsv`에 결합하고, 참가자와 item을 구분한 단순 trial-level 모델에서 사용합니다. 현재 소표본에는 raw EEG 딥러닝이나 고차원 layer-wise encoding을 적용하지 않습니다.
