# Telco Customer Churn 특성 공학 실험

통신사 고객 7,043명의 이탈 여부를 Logistic Regression과 Random Forest로 예측한다. 지정 전처리 4개 조합, Exp-1 기준 단일 조건 변경, 파생 변수 및 특성 선택 효과를 비교한다.

## 실행

Python 3.12 환경에서 실행한다.

```bash
python -m pip install -r requirements.txt
python run.py
```

기본 실행은 IBM 공개 CSV를 `data/telco-churn.csv`로 내려받는다. Kaggle에서 받은 CSV가 있다면 `python run.py --data /path/to/WA_Fn-UseC_-Telco-Customer-Churn.csv`로 실행할 수 있다. 두 CSV를 파싱한 결과는 7,043행 × 21열에서 모두 일치했다.

- [Kaggle 데이터셋](https://www.kaggle.com/blastchar/telco-customer-churn)
- [IBM 공개 CSV](https://github.com/IBM/telco-customer-churn-on-icp4d/blob/master/data/Telco-Customer-Churn.csv)
- IBM CSV SHA-256: `16320c9c1ec72448db59aa0a26a0b95401046bef5d02fd3aeb906448e3055e91`

## 결과 확인

시드 42의 층화 80:20 분할, 학습 데이터 내 5-fold 층화 교차검증을 사용한다. 기본 네 조합과 튜닝 모델은 동일한 테스트셋으로 평가한다.

- `results/scores.csv` 실험별 학습 폴드 평균 AUC, 검증 폴드 평균 지표, 지정 조합의 테스트 지표
- `results/summary.json` 데이터 요약, 변수 선택 결과, GridSearchCV 설정과 점수
- `results/eda.png` 가입 기간, 누적 청구액, 상관관계, 라벨 분포
- `results/importance.png` 및 `results/importance.csv` 튜닝된 Random Forest의 순열 중요도
