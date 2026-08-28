# 수집 및 시간 정렬 설계

## 1. 단일 Mac 파이프라인

```text
Insight 2.0
  -> EMOTIV Launcher / CortexService
  -> EmotivPRO EEG LSL outlet (double64, Sample)
  -> LabRecorder

PsychoPy RSVP task
  -> win.callOnFlip(marker_callback)
  -> BrainVizMarkers LSL outlet (string JSON)
  -> LabRecorder

LabRecorder
  -> EEG + marker를 하나의 XDF로 저장
```

한 Mac에서 모든 프로세스를 실행하면 컴퓨터 간 clock offset은 제거되지만, 화면 표시 지연과 EPOC 무선/처리 지연 자체가 사라지는 것은 아닙니다.

## 2. 어떤 시간을 기준으로 삼는가

시간에는 서로 다른 네 층이 있습니다.

| 층 | 의미 | 용도 |
|---|---|---|
| 물리적 화면 onset | 픽셀이 실제로 바뀐 시점 | photodiode 검증의 기준 |
| PsychoPy flip marker | `win.flip()` 직후 LSL marker를 보낸 시점 | ERP epoch event |
| XDF `time_stamps` | pyxdf가 clock sync/dejitter한 stream별 시간 | EEG-marker 공통 분석 축 |
| EMOTIV payload `Timestamp` | EEG 행 첫 열의 Unix epoch 값 | 장비 진단 및 보조 비교만 수행 |

분석에서는 XDF의 `time_stamps`만으로 EEG와 marker를 정렬합니다. payload `Timestamp`와 XDF time은 clock origin이 다르므로 직접 빼거나 merge하지 않습니다.

`pyxdf.load_xdf()`의 clock synchronization과 dejitter를 켠 상태가 기본입니다. LSL의 clock correction 원리는 [공식 time synchronization 문서](https://github.com/sccn/labstreaminglayer/blob/master/docs/info/time_synchronization.rst)를 따릅니다.

## 3. marker 생성 위치

화면에 자극을 그린 뒤 marker를 먼저 보내면 실제 화면 갱신보다 marker가 앞설 수 있습니다. 이 저장소는 다음 순서를 고정합니다.

```python
stimulus.draw()
window.callOnFlip(send_marker, event_payload)
flip_time = window.flip()
```

PsychoPy의 `callOnFlip()`은 다음 flip 직후 callback을 실행합니다: [PsychoPy Window API](https://psychopy.org/api/visual/window.html).

marker sample은 JSON 문자열 하나이며 `event_id`, `code`, `run_id`, `trial`, `item_id`, `condition`, `segment_position`을 포함합니다. 분석용 핵심 onset은 `TARGET_ONSET`입니다.

## 4. Emotiv 지연을 해석하는 방법

EMOTIV 문서에 따르면 headset 측정부터 Cortex 처리까지의 실시간 도착 지연은 무선 상태에 따라 약 80–140 ms이고, 자체 recording은 종료 후 timestamp correction을 수행합니다. 해당 보정은 EmotivPRO 내부 recording/export 설명이며, 실시간 LSL XDF의 물리적 latency를 보증하는 문장으로 해석하면 안 됩니다: [EMOTIV timestamp correction](https://emotiv.gitbook.io/emotivpro-v3/managing-your-eeg-data-recordings/timestamp-correction).

따라서 다음 두 주장을 분리합니다.

- **software alignment:** XDF 안에서 marker와 EEG sample이 일관된 공통 축에 있음
- **physical onset accuracy:** 화면 픽셀 변화와 EEG에 부여된 시간이 실제로 얼마나 차이 나는지 확인됨

첫 번째는 XDF QC로 검사하고, 두 번째는 photodiode 또는 고속 카메라 pilot로 별도 측정합니다.

## 5. 운영 순서

1. Mac 전원 연결, 알림/자동 밝기/True Tone/화면 잠자기 비활성화
2. Insight 전원을 켜고 Launcher에서 연결 확인
3. EmotivPRO에서 Insight 5채널과 128 SPS 상태 확인
4. EmotivPRO에서 접촉 품질과 EEG를 확인하고 EEG LSL outlet 시작
5. `./scripts/open_labrecorder.command` 실행
6. experiment 또는 timing validation 실행
7. 프로그램 preflight가 EEG stream을 찾고 marker outlet을 생성
8. 프로그램이 LabRecorder RCS로 stream update/select, 파일명 설정, recording 시작
9. 새 XDF 파일이 실제로 생성됐는지 확인한 뒤에만 참가자 안내 화면으로 진행
10. 정상 종료 시 `RUN_END` 뒤 0.5초 post-roll을 기록하고 LabRecorder stop
11. XDF가 완전히 닫힌 뒤 파일이 비어 있지 않은지 확인
12. 생성된 XDF에 즉시 `brainviz-xdf-qc --headset insight` 실행

EPOC X의 연결 방식과 sampling rate는 코호트 시작 전에 고정합니다. 현재 코호트는 기존 참가자와 동일한 Bluetooth 128 SPS를 유지하고 QC에 `--headset epoc-x --require-srate 128`을 지정합니다. USB receiver와 256 SPS를 쓰는 별도 코호트에서는 해당 설정을 전 참가자에게 동일하게 적용합니다. marker 생성과 XDF 정렬 방식은 같습니다.

`open_labrecorder.command`는 macOS `open -n ... --args`로 새 인스턴스를 강제하고 RCS 포트가 실제로 열린 뒤에만 성공합니다. 기존 LabRecorder 인스턴스를 재사용하면 다른 RCS 설정이 남을 수 있으므로 자동으로 재사용하지 않습니다.

LabRecorder 1.17의 RCS `OK`는 명령 수신 확인일 뿐 실제 녹화 시작의 보장이 아닙니다. 프로그램은 시작 직후 새 XDF의 **존재**를 확인합니다. 이 버전의 LabRecorder는 기록 중 파일 크기가 0으로 보이다가 Stop에서 내용을 flush할 수 있으므로, 시작 단계에서는 파일 존재를, 종료 단계에서는 0바이트 초과를 각각 검사합니다.

## 6. 파일 배치

```text
data/sourcedata/sub-P001/ses-S001/eeg/
  sub-P001_ses-S001_task-sentence_run-001_eeg.xdf
  sub-P001_ses-S001_task-sentence_run-001_events.tsv

data/derivatives/qc/
  sub-P001_ses-S001_task-sentence_run-001_qc.json
```

XDF는 원본이며 수정하지 않습니다. 참가자 ID는 비식별 BIDS label만 허용합니다.
