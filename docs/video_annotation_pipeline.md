# 영상 움직임 주석과 학습 입력 파이프라인

## 1. 시간 기준

영상의 `00:00:000`은 연습 종료 뒤 참가자가 본실험을 시작하기 위해 누른
Space 키 소리입니다. 이 시점은 실험 marker의 `BLOCK_START`와 대응합니다.

영상 파일을 자르거나 시간을 다시 쓰지 않습니다. CSV에는 Space 소리를 0으로 한
상대 시각을 기록하고, 파이프라인이 원본 task event의 XDF 시각으로 변환합니다.

```text
xdf_time = BLOCK_START_xdf + aligned_video_time
```

## 2. 연구자 입력 형식

참가자마다 원본 영상 전체를 확인해 움직임의 시작과 종료를 기록합니다. 기존 현장
메모는 구간을 찾는 지도일 뿐이며, 최종 시각은 영상으로 다시 판정합니다.

```csv
start,end
00:17:000,00:18:250
00:28:000,00:40:000
```

- header는 정확히 `start,end`입니다.
- 시각은 `MM:SS:MS`이고 마지막 값은 밀리초입니다. 세 자리 표기를 권장합니다.
- 점 사건도 같은 시각을 start와 end에 넣을 수 있지만, 지속되는 움직임은 실제
  시작과 종료를 기록합니다.
- 움직임이 없더라도 전체 영상 검토를 완료했다는 의미로 header만 있는 CSV를
  제공해야 합니다. 파일이 없으면 파이프라인은 실행을 중단합니다.
- 타이머는 휴식 중에도 정지하지 않습니다. 모든 시각은 하나의 연속 영상 시간축입니다.

원본 주석은 분석 버전별로 보존합니다.

```text
data/sourcedata/sub-P004/ses-S001/beh/video_annotations/video-v001/
  sub-P004_ses-S001_task-sentence_run-001_movement.csv
```

수정이 필요하면 기존 파일을 바꾸지 않고 `video-v002/`를 만듭니다. 템플릿은
`templates/video_annotations/movement.csv`에 있습니다.

## 3. P001 휴식 보정

P001은 같은 영상 시간축에서 각 휴식 시작과 종료도 별도 CSV로 기록합니다.

```text
data/sourcedata/sub-P001/ses-S001/beh/video_annotations/video-v001/
  sub-P001_ses-S001_task-sentence_run-001_movement.csv
  sub-P001_ses-S001_task-sentence_run-001_rest.csv
```

휴식 CSV도 `start,end` 형식입니다. 파이프라인은 영상 휴식 경계와 XDF의
`REST_START`/`REST_END`를 순서대로 대응시켜 구간별 시간 보정을 수행합니다.
두 자료의 휴식 개수와 순서가 모두 일치할 때만 piecewise 정렬에 사용합니다. 휴식
CSV는 EEG를 삭제하기 위한 입력이 아니라 영상과 XDF 시간축의 중간 동기화 지점입니다.

결합형 CSV에 휴식 일부만 기록된 경우에는 어느 XDF 휴식과 대응하는지 추측하지
않습니다. 해당 휴식 행 전체를 import report에 격리하고 `BLOCK_START` 단일 기준으로
움직임만 정렬합니다. 따라서 최종 분석 전에 누락 휴식을 영상에서 보완한 새 annotation
version을 만드는 것이 권장됩니다.

P003/P004도 휴식 경계를 코딩하면 같은 보정을 적용할 수 있습니다. 휴식 CSV가 없으면
Space/`BLOCK_START` 기준의 단일 offset 정렬을 사용합니다.

## 4. 움직임 처리 규칙

원본 XDF, 전처리 FIF, 기존 trial feature는 수정하지 않습니다. 각 ERP epoch에 다음
열을 추가한 새 파생 표를 만듭니다.

```text
automatic_qc_retained
movement_overlap
movement_source_rows
rest_overlap
model_eligible
model_exclusion_reason
```

움직임 구간에는 `config/analysis.toml`의 전후 padding과 정렬 불확실성을 적용합니다.
epoch가 해당 구간과 조금이라도 겹치면 `movement_overlap=True`가 됩니다.

```text
model_eligible = automatic QC 통과
                 AND 움직임 구간과 겹치지 않음
                 AND 휴식 구간과 겹치지 않음
```

EEG 값을 보간하거나 움직임 행을 원본에서 삭제하지 않습니다. 전체 감사표와 실제
학습용 표를 모두 출력하므로 제외 이유와 조건별 잔존 trial 수를 확인할 수 있습니다.

## 5. 실행

연구자가 움직임을 1·2열, 휴식 시작·종료를 3·4열에 함께 기록한 CSV를 받은
경우에는 다음 단일 명령을 사용합니다. 입력 원본은 분석 버전 디렉터리에 그대로
복사되고, 검증된 movement/rest CSV와 가져오기 보고서가 별도로 생성됩니다.

```bash
./scripts/run_annotation_analysis.command analysis-v001 video-v001 \
  ~/Downloads/P001.csv ~/Downloads/P002.csv \
  ~/Downloads/P003.csv ~/Downloads/P004.csv
```

종료가 시작보다 빠르거나 본실험 범위를 벗어난 행은 값을 추측해 고치지 않고
`*_annotation_import.json`에 격리합니다. `MM:SS` 값은 밀리초가 생략된 것으로 보고
`MM:SS:000`으로만 보완합니다. 1~3자리 마지막 필드는 기존 규칙과 동일하게 문자
그대로 밀리초로 해석합니다.

위 명령은 주석 가져오기, EEG 전처리, 움직임 제외 학습 표, 움직임 제외 코호트
기술 결과까지 순서대로 생성합니다.

기존처럼 이미 배치된 분리형 CSV만 분석할 때는 아래 명령을 사용합니다.

첫 번째 인자는 새 분석 결과 ID이고, 두 번째는 사용할 영상 주석 버전입니다.

```bash
./scripts/run_model_ready_pipeline.command analysis-v001 video-v001
```

이 명령은 새 XDF만 전처리한 뒤 P001-P004의 주석을 검사하고 다음 파일을 만듭니다.

```text
data/derivatives/model-ready/analysis-v001/
  all_epochs_with_qc.tsv
  model_ready_epochs.tsv
  aligned_video_intervals.tsv
  participant_retention.tsv
  manifest.json
```

기존 `analysis-v001` 디렉터리가 있으면 덮어쓰지 않고 실패합니다. 같은 입력으로 다시
실행해야 하면 새 분석 ID를 사용합니다. `manifest.json`에는 입력 파일 경로와 SHA-256,
정렬 anchor, 제외 수, EEG가 없는 참가자를 기록합니다.

현재 P002는 task events만 있고 XDF/전처리 feature가 없으므로 `missing EEG`로 보고되며
학습 표에는 포함되지 않습니다. P002 XDF를 확보하기 전에는 영상 주석으로 EEG를
대체할 수 없습니다.

## 6. 모델 사용 원칙

`model_ready_epochs.tsv`는 학습 입력으로 바로 읽을 수 있지만, 참가자·trial·condition
식별 열을 유지합니다. 이후 train/test 분리는 동일 참가자의 trial이 양쪽에 섞이지
않도록 participant 단위로 수행합니다. P001/P003/P004만 있는 현재 결과는 탐색 분석이며,
raw EEG 딥러닝의 근거로 사용하지 않습니다.
