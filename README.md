# 통학길 도로 파손 신고 도우미

체코·일본의 도로 사진(RDD2020)으로 포트홀과 균열을 분류하고, 시민이 신고 초안을 준비하도록 돕는 프로젝트다. 포트홀을 양성으로 두고 재현율을 1순위 지표로 본다.

## 파일

| 파일 | 하는 일 |
| --- | --- |
| `prepare.py` | RDD2020 공식 학습 자료를 받아 체코·일본 사진을 고르고 Train / Valid / Test로 나눈다(시드 42) |
| `features.py` | 사진에서 밝기·윤곽 특징(192개)과 후속 실험용 특징(836개)을 계산한다 |
| `main.py` | 기준선 2개와 모델 4개를 Valid로 비교하고, 과적합·임계값·순열 중요도를 출력한다 |
| `analysis.py` | ai_log 12월 4일 재검토 수치와 후속 SVM 가중치 교차검증을 Train·Valid만으로 다시 계산한다 |
| `scoreboard.csv` | Valid 931장 순위표(`main.py`가 다시 만든다) |
| `ai_log.md` | AI 활용 기록 |
| `CLAUDE.md` | 프로젝트 규칙 |

## 실행

Python 3.11에서 실행한다.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python main.py --terminal
```

첫 실행은 [공식 RDD2020 학습 자료](https://doi.org/10.17632/5ty2wb6gvg.1)(약 1.47GB)를 `data/`에 내려받고 분할한다. 이미 받은 자료가 있으면 `ROAD_DATA=자료폴더` 환경 변수로 지정한다. `--terminal`은 그래프 없이 결과를 터미널에만 출력한다.

후속 실험(836개 특징 SVM 5:5·7:3, 국가별 결과)까지 보려면 `--extended`를 붙인다.

```bash
.venv/bin/python main.py --terminal --extended
```

그래프는 `--terminal` 없이 실행하면 Matplotlib 창으로 보이고, `--save 그림.png`로 저장할 수 있다.

```bash
.venv/bin/python main.py --save results.png
```

직접 찍은 사진은 `--photo`로 분류 후보를 확인하고, 위치를 직접 확인한 뒤 `--location`을 주면 신고 초안 문구를 출력한다.

```bash
.venv/bin/python main.py --terminal --photo 사진.jpg --location "확인한 위치"
```

ai_log 12월 4일 행의 수치(같은 재현율의 정밀도, PR-AUC, 부트스트랩 구간, 교차검증 임계값을 쓴 재현율 0.492, 깊이별 PR-AUC)와 SVM 가중치 교차검증은 다음 명령으로 다시 계산한다. 교차검증 결과는 5:5(F2 0.512)가 7:3(0.504)보다 조금 높다.

```bash
.venv/bin/python analysis.py
```

## 결과와 Test

`main.py`를 실행하면 보고서의 Valid 숫자(순위표, 깊이별 F2, 임계값 13/120, 후속 SVM)가 그대로 나온다. 최종 Test는 랜덤 포레스트(임계값 13/120)로 한 번만 평가했고, 그 혼동행렬(균열 736 정답·69 오탐, 포트홀 46 발견·32 누락)은 `main.py`의 `ARCHIVED_TEST`에 기록해 출력만 한다. 코드는 Test 사진을 다시 읽지 않는다.

원본 데이터와 가상환경은 Git에 올리지 않는다.
