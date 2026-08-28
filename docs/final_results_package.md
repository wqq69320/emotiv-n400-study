# 최종 결과 패키지

## 목적

관측자료의 원 분석 산출물은 `data/derivatives/results-observed/<analysis-id>/`에
그대로 보존한다. 발표와 결과 검토에는 V1/V2 혼동을 막고 출처를 추적할 수 있는 별도
최종 패키지를 사용한다.

```text
data/derivatives/final-observed/<analysis-id>/
  README.md
  RESULTS_KO.md
  FIGURE_CAPTIONS_KO.md
  PLOT_ONLY_INDEX_KO.md
  PRESENTATION_GUIDE_KO.md
  figures/
    main/
    supplementary/
    plots/
      core/
      supplementary/
      surprisal/
  tables/
    surprisal/
  machine-readable/
    surprisal/
  final_package_manifest.json
  SHA256SUMS.txt
```

## 결과 위계

1. N400 의미 적합성 ERP가 주 결과다.
2. P600 문법 ERP는 부 결과다.
3. Classifier V2는 post-hoc 탐색 분석이다.
4. V1 분류는 기준선이며 보조 그림으로만 유지한다.
5. pseudo-trial은 조건 수준 평균화 결과이며 단일 trial 성능으로 보고하지 않는다.

`09_validation_summary`는 V2 이전 분류 결과를 사용하므로 원 결과 디렉터리에는 보존하되
최종 패키지에서 제외한다. 최종 요약에는 `06_evidence_overview`를 사용한다.

`figures/plots/`에는 슬라이드 배경, 설명 카드, 복합 패널을 제외하고 원자료에서 다시 그린
독립 plot을 저장한다. PNG는 300 dpi 발표 삽입용이고 SVG는 크기와 텍스트를 편집할 때
사용한다. 파일별 내용은 `PLOT_ONLY_INDEX_KO.md`에서 확인한다.

## 생성

전체 관측자료 파이프라인을 실행하면 마지막 단계에서 자동 생성된다.

```bash
./scripts/run_observed_analysis.command observed-v002 video-v001
```

기존 분석 ID의 결과를 패키징할 때는 다음 명령을 사용한다.

```bash
.venv/bin/brainviz-final-package \
  --project-root "$PWD" \
  --analysis-id observed-v001 \
  --surprisal-analysis-id surprisal-v001
```

`--surprisal-analysis-id`는 선택 사항이다. 지정하면 별도 version의 post-hoc surprisal
결과를 `figures/plots/surprisal`, `tables/surprisal`,
`machine-readable/surprisal` 아래에 복사하며 기존 ERP·분류 namespace는 바꾸지 않는다.

같은 디렉터리를 다시 만들 때만 `--overwrite`를 사용한다. 이 옵션은
`brainviz.final_results_package.v1` manifest가 있는 디렉터리만 교체한다.

## 무결성 확인

```bash
cd data/derivatives/final-observed/observed-v001
shasum -a 256 -c SHA256SUMS.txt
```

모든 파일이 `OK`여야 한다. `final_package_manifest.json`은 사용한 입력 파일과 생성된
산출물의 SHA-256, 크기, 분석 ID를 기록한다.
