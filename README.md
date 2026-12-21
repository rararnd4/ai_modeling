# 통학길 도로 파손 신고 도우미

체코·일본의 도로 사진으로 포트홀과 균열을 분류하고 시민의 신고 초안 작성을 돕는 프로젝트다. 제출용 보고서는 학교 양식을 따른 [최종보고서](최종보고서.md)이고, [보고서.md](보고서.md)는 차시별 작업 초안이다.

## 실행

저장된 1~4차시 결과를 바로 보려면 프로젝트 폴더에서 아래 명령을 실행한다. Train 목록 또는 Valid 결과 JSON이 바뀌면 그래프와 설명을 새 수치로 만들고 `results/versions/`에 보관한다. 보조 분석(`results/valid_analysis.json`)이 기대는 분할·결과 JSON·모델 파일·코드가 바뀌었으면 Train·Valid로 보조 분석을 먼저 다시 계산한다. 같은 결과는 기존 버전을 사용한다. 이전 버전은 화면 아래 목록에서 열 수 있다. 결과를 보는 동안 데이터 다운로드와 Test 평가는 실행되지 않고, 모델 학습은 보조 분석을 다시 계산할 때만 Train·Valid로 실행된다.

```bash
.venv/bin/python run_project.py
```

1~4차시 실험을 다시 만들거나 새로 받은 프로젝트를 준비할 때는 `compare`를 사용한다. 이미 가상환경이 있으면 첫 두 명령을 생략할 수 있다.

```bash
python3.11 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python run_project.py compare
.venv/bin/python check_1_4.py
```

`compare`는 Valid 보조 분석(`experiments.py analyze`: 같은 재현율 비교, 부트스트랩, Train 교차검증 임계값, 깊이별 PR-AUC)까지 만든다. 자료가 없으면 [공식 RDD2020 학습 자료](https://doi.org/10.17632/5ty2wb6gvg.1)를 받는다. `check_1_4.py`는 저장된 결과를 검증하고 3·4차시에 보여줄 순위표와 해석을 출력한다. 학생 답을 입력하려면 `.venv/bin/python check_1_4.py --fill-student`를 실행한다.

```bash
.venv/bin/python visualize_sessions.py
.venv/bin/python visualize_results.py
```

두 시각화 코드는 `figures/`에 그림을 저장한다. 최종 Test는 별도 승인 단계다. 원본 데이터와 가상환경, 생성 모델은 Git에서 제외한다.
