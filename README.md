# SecuClean

**Security Data Refinement & Intrusion Detection** · 과제 제출용 연구 및 소프트웨어 저장소

SecuClean은 보안 데이터의 시간 중복 및 품질 문제를 진단하고, 데이터 누수 위험을 줄이는 분할과 모델 비교·추천을 지원하는 연구용 도구입니다. 이 저장소는 CIC IIoT 2025 DataSense 기반 초기 연구 노트북(01–07)과 최종 제출 프로그램(v2.1)을 구분하여 제공합니다.

## 1. 저장소 구성

| 경로 | 설명 |
|---|---|
| `notebooks/` | 초기 연구 과정 7단계 (Google Colab) |
| `results/` | 초기 연구 단계 02–07의 저장된 CSV 및 그래프 |
| `SecuClean_App/` | 최종 제출 프로그램 v2.1 원본 소스, BAT, 테스트 |
| `data/raw/` | 원본 데이터 배치 위치 (데이터 미포함) |
| `docs/` | 제출 및 재현 관련 안내 |

## 2. 최종 프로그램 실행 (Windows)

Windows 10/11 x64, Python 3.12 x64 및 인터넷 연결이 필요합니다. RAM 8GB 이상을 권장합니다.

1. 저장소를 다운로드하고 압축을 해제합니다.
2. `SecuClean_App/01_SETUP.bat`을 실행합니다.
3. 설치 완료 후 `SecuClean_App/02_RUN.bat`을 실행합니다.
4. 브라우저가 자동으로 열리지 않으면 콘솔에 표시되는 localhost 주소를 입력합니다.
5. 오류 발생 시 `SecuClean_App/03_CHECK.bat`을 실행합니다.

자세한 설명: [v2.1 사용자 설명서](SecuClean_App/README.txt).

### v2.1 주요 기능

- CSV/폴더/ZIP 데이터 스캔 및 컬럼 매핑
- 품질·시간 중복 진단, 수집 그룹 추정 및 누수 방지 분할
- 무작위 분할과 누수 방지 분할의 성능 비교
- Train 내부 검증 기반 피처 선택
- LR, DT, RF, ET, XGB, LGBM, CatBoost, MLP 모델 비교 및 공격·지표별 추천
- 선택 모델 학습, 최종 Test 평가, CSV 기반 오프라인 탐지 및 보고서 내보내기

v2.1은 실시간 패킷 캡처 기능을 포함하지 않습니다. 초기 노트북의 TRAW/SAFH 실험과 최종 앱의 알고리즘은 동일한 구현이라고 가정하지 않습니다.

## 3. 초기 연구 노트북 실행

Google Colab에서 `notebooks/`의 파일을 01→07 순서로 실행합니다. Google Drive에 `MyDrive/SecuClean/data/raw/all_attack_benign_samples.zip`을 배치합니다. 다른 경로를 사용하는 경우 각 노트북의 `PROJECT_DIR`, `ZIP_PATH`를 수정합니다.

| 단계 | 내용 |
|---|---|
| 01 | 데이터셋 구조 및 집계 방식 확인 |
| 02 | 품질 및 시간 중복 진단 |
| 03 | TRAW: 시간 중복 기반 가중치 보정 |
| 04 | SAFH: 특징 의미 기반 정제 |
| 05 | TLP: 시간 블록 기반 데이터 분할 및 중첩 감사 |
| 06 | 정제 정책별 LR/HGB 모델 비교 |
| 07 | Validation 기반 후속 정제 정책 안전성 검증 |

03의 `temporal_weight_manifest.csv.gz`가 05의 입력이며, 05의 `split_manifest.csv.gz` 및 04의 `stage04_rates`가 06–07의 입력입니다. 중간 산출물은 노트북 실행으로 생성합니다. 제공된 `results/`는 확인용 저장 결과이며 중간 산출물을 대체하지 않습니다.

## 4. 데이터 및 연구 결과

원본 데이터는 [Canadian Institute for Cybersecurity 데이터셋 목록](https://www.unb.ca/cic/datasets/index.html)에서 CIC IIoT 2025 DataSense를 확인하고 제공 조건에 따라 별도로 확보합니다. 원본 데이터나 대형 중간 파일은 저장소에 포함하지 않습니다.

초기 연구 결과는 `results/stage02_results`부터 `results/stage07_results`까지 확인할 수 있습니다. 시간 중첩은 동일 패킷 복제를 증명하지 않으며, 시간 중첩 제거가 모든 종류의 누수 제거 또는 외부 환경 일반화를 보장하지 않습니다. Stage07은 후속 탐색적 Validation 실험입니다.

## 5. 검증 및 한계

- 최종 앱의 테스트 코드는 `SecuClean_App/tests/`에 포함됩니다. 설치 후 해당 폴더 상위에서 `.venv\Scripts\python.exe -m pip install pytest` 및 `.venv\Scripts\python.exe -m pytest -q tests`로 실행할 수 있습니다.
- 실데이터 비교 테스트는 `SECUCLEAN_DATA` 경로가 필요합니다. 테스트가 참조하는 팀 노트북 03/09는 현재 확보된 초기 연구 노트북과 별개이며, 해당 원본은 이 제출 패키지에 포함되지 않았습니다.
- v2.1 원본 requirements 및 모델 코드는 그대로 보존했습니다. 이 패키지 제작 과정에서는 앱 재실행, 의존성 설치, 전체 노트북 재실행을 수행하지 않았습니다.
- 연구 결과에 포함된 MAC 형식의 식별자는 공유용으로 해시 기반 가명 처리했습니다. 노트북 셀 출력은 제거했으며, 소스는 변경하지 않았습니다.
- 과제 제출용이며, 제3자 데이터·라이브러리의 권리는 각 제공자의 조건을 따릅니다.
