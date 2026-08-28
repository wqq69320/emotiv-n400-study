# BrainViz N400/P600 EEG Study

한국어 문장 처리에서 **lexical surprisal**과 **semantic fit**이 N400/P600에 미치는 영향을 EMOTIV EEG로 조사하기 위한 연구 저장소입니다. Emotiv Insight 2.0과 EPOC X 장비 프로필을 지원합니다.

## 포함 범위

- PsychoPy RSVP 자극 제시와 flip-locked LSL marker
- EmotivPRO EEG와 marker를 함께 기록하는 LabRecorder/XDF 수집 체인
- XDF 구조·채널·timestamp·marker 품질 검사와 제한적 framing 복구
- MNE 기반 EPOC X 전처리, N400/P600 epoch 및 고정 artifact 기준
- 영상 움직임 구간을 원본 수정 없이 적용하는 model-ready trial 생성
- 참가자 단위 ERP 추론, LOSO 분류 및 frozen-LM surprisal 분석
- 모의 XDF, 자동 테스트, 버전형 표·그림·manifest 산출

## 전체 연구 파이프라인

<p align="center">
  <img src="docs/figures/research_pipeline.svg" alt="BrainViz EEG language-study end-to-end research pipeline" width="100%">
</p>

자극 설계와 EPOC X 수집부터 XDF 동기화, 영상 움직임 제외, ERP·분류·LLM surprisal 분석,
참가자 단위 추론과 버전 고정 산출물까지 같은 provenance chain으로 연결합니다. 원본 XDF와
영상은 덮어쓰지 않습니다. [TikZ 원본](docs/figures/research_pipeline.tex),
[PDF](docs/figures/research_pipeline.pdf), [고해상도 PNG](docs/figures/research_pipeline.png)를
함께 유지하며 다음 명령으로 세 형식을 다시 생성합니다.

```bash
./scripts/build_research_pipeline.command
```

분석의 공통 시간축은 XDF의 각 stream에 저장된 `time_stamps`입니다. EEG 배열 첫 열의 EMOTIV `Timestamp`는 별도 epoch clock이므로 stream 간 직접 정렬에 사용하지 않습니다.

자세한 근거와 설정값은 [수집·시간 정렬](docs/acquisition_pipeline.md),
[EEG 분석](docs/analysis_pipeline.md), [영상 주석](docs/video_annotation_pipeline.md),
[Classifier V2](docs/classifier_v2.md), [surprisal 분석](docs/surprisal_analysis.md)에 있습니다.

## 빠른 시작

1. 지원되는 EMOTIV headset을 연결하고 EmotivPRO에서 신호 품질을 확인한 뒤 EEG LSL outlet을 켭니다.
2. LabRecorder를 연구 설정으로 엽니다.

```bash
./scripts/open_labrecorder.command
```

LabRecorder와 로컬 LSL 기록 체인만 먼저 검사하려면 합성 256 Hz EEG smoke test를 실행합니다.

```bash
.venv/bin/brainviz-lsl-smoke \
  data/derivatives/smoke/lsl-smoke.xdf \
  --json-out data/derivatives/smoke/lsl-smoke_qc.json
```

이 명령은 실제 EPOC 신호 품질이나 화면 광자 도달 시점을 검증하지 않습니다. 소프트웨어 기록 경로만 검증합니다.

3. live 환경을 검사합니다.

```bash
./scripts/psychopy-python -m brainviz_study.environment --live
```

4. 본 실험보다 먼저 화면 marker 시험을 기록합니다.

```bash
./scripts/run_timing_validation.command \
  --participant PILOT001 --session S001 --run 1
```

5. timing XDF가 생성되면 Insight 프로필로 QC를 실행합니다. `--headset auto`도 실제 채널명으로 같은 프로필을 선택합니다.

```bash
.venv/bin/brainviz-xdf-qc /path/to/timing.xdf \
  --headset insight \
  --protocol timing \
  --json-out data/derivatives/timing_qc.json
```

6. 헤드셋을 착용하기 전 참가자 화면만 리허설합니다. `SPACE`로 진행하고 `ESC`로 중단합니다.

```bash
./scripts/run_screen_rehearsal.command
```

7. 장비 시험이 통과한 뒤 고정 문장 순서로 본실험을 실행합니다.

```bash
./scripts/run_experiment.command \
  --config config/experiment.fixed.toml \
  --participant PILOT001 --session S001 --run 1 --list-id FIXED
```

## 개발 환경

오프라인 XDF 코드와 테스트는 일반 Python 환경에서 실행합니다. PsychoPy는 앱 내장 Python 3.11을 사용하므로 프로젝트 가상환경에 설치하지 않습니다.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[live,dev]'
pytest
```

## EEG 분석

분석 설정은 `config/analysis.toml`에 고정되어 있습니다. 모든 participant XDF에서 전처리 derivative와 코호트 기술 보고서를 만들려면 다음을 실행합니다.

```bash
.venv/bin/python -m pip install -e '.[analysis,dev]'
./scripts/run_preprocessing.command
./scripts/run_cohort_analysis.command
```

N400은 표적어 onset 300-500 ms, P600은 마지막 술어 onset 500-800 ms를 기본으로 합니다. 표적어 onset 후 550 ms에 다음 단어가 시작되므로 표적어 기준 P600은 기본 분석에 사용하지 않습니다. 전체 기준과 출력 파일은 [EEG 분석 파이프라인](docs/analysis_pipeline.md)에 있습니다.

기존 분류 결과를 보존하면서 ROI 축소, nested LOSO, item stress test와 pseudo-trial을
평가하는 방법은 [Classifier V2 탐색 파이프라인](docs/classifier_v2.md)에 있습니다.
ERP, V1/V2 분류, 참가자별 결과를 발표용 그림·표·한글 결과문과 SHA-256 manifest로
묶는 방법은 [최종 결과 패키지](docs/final_results_package.md)에 있습니다.
고정 base LM으로 120개 자극을 점수화하고 보존된 N400과 결합하는 계약과 해석 경계는
[Surprisal 추가 분석](docs/surprisal_analysis.md)에 있습니다.

```bash
.venv/bin/python -m pip install -e '.[analysis,llm,dev]'
./scripts/run_surprisal_analysis.command
```

실제 참가자 자료 없이 결과 코드를 검증하려면 격리된 모의 파이프라인을 사용합니다.
모의 XDF와 산출물은 모두 `data/mock/` 아래에만 생성되며 실제 분석에 포함할 수 없습니다.
사용법과 해석 경계는
[모의 분석 파이프라인](docs/mock_analysis_pipeline.md)에 있습니다.

```bash
./scripts/run_mock_analysis.command
```

영상 코딩 CSV까지 받은 뒤 원본을 덮어쓰지 않는 학습 입력 표를 만들려면 다음을
실행합니다. 파일 배치와 시간 정렬 방법은
[영상 주석 파이프라인](docs/video_annotation_pipeline.md)에 있습니다.

```bash
./scripts/run_model_ready_pipeline.command analysis-v001 video-v001
```

## 데이터 원칙

- 참가자 실명, 이메일, 학번을 식별자로 사용하지 않습니다.
- 원본 XDF와 행동 로그는 `data/sourcedata/`에 두며 Git에서 제외됩니다.
- 원본은 수정하지 않고 QC와 전처리 결과는 `data/derivatives/`에 생성합니다.
- 한 trial의 조건, 표적 위치, LLM 점수는 사전 고정된 stimulus manifest에서 가져옵니다.
- 모든 참가자는 `presentation_order`가 같은 고정 순서를 사용하며 runtime에서 재셔플하지 않습니다.

## 공개 저장소 데이터 범위

인간 참가자의 XDF, 영상, 수동 움직임 주석, 로컬 운영 기록과 생성된 derivative는 이
저장소에 포함하지 않습니다. 공개 저장소에는 소프트웨어, 비식별 자극 manifest, 빈 주석
템플릿과 재현 문서만 포함합니다.
