"""보고서의 보조 분석을 Train·Valid만으로 다시 계산한다. Test는 읽지 않는다.

python analysis.py

1. 같은 재현율에서 랜덤 포레스트와 SVM의 정밀도, PR-AUC 비교
2. 부트스트랩으로 두 모델의 Valid 재현율 차이 95% 구간
3. Train 그룹 5겹 교차검증으로 정한 임계값을 Valid에 적용했을 때의 재현율
4. 랜덤 포레스트 깊이별 Valid PR-AUC
5. 836개 특징 SVM: Train 그룹 5겹 교차검증으로 두 점수의 가중치 비교, Valid 임계값 탐색
"""
import json

import numpy as np
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import detail, extract_features
from main import SEED, best_cut, evaluate, forest, load
from prepare import DATA, ensure_data


def groups(part):
    # 나라와 그룹 번호를 묶어 교차검증에서 비슷한 장면이 나뉘지 않게 한다.
    rows = json.loads((DATA / "split" / f"{part}.json").read_text(encoding="utf-8"))
    return np.array([f"{r['country']}_{r['group']}" for r in rows])


def oof_scores(make_model, x, y, g, score):
    out = np.zeros(len(y))
    folds = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=SEED)
    for train_idx, test_idx in folds.split(x, y, g):
        model = make_model().fit(x[train_idx], y[train_idx])
        out[test_idx] = score(model, x[test_idx])
    return out


def rbf(gamma):
    return make_pipeline(StandardScaler(), SVC(C=10, gamma=gamma, class_weight="balanced",
                                               random_state=SEED))


def main():
    ensure_data()
    train, y, _ = load("train")
    valid, z, _ = load("valid")
    g = groups("train")
    x, v = extract_features(train), extract_features(valid)

    rf = forest().fit(x, y)
    svm = make_pipeline(StandardScaler(), SVC(probability=True, class_weight="balanced",
                                              random_state=SEED)).fit(x, y)
    rf_s, svm_s = rf.predict_proba(v)[:, 1], svm.predict_proba(v)[:, 1]
    rf_cut, svm_cut = best_cut(z, rf_s), best_cut(z, svm_s)
    rf_row, svm_row = evaluate(z, rf_s, rf_cut), evaluate(z, svm_s, svm_cut)

    print("\n1. Valid F2 최대 임계값에서 비교")
    print(f"RF  임계값 {rf_cut:.4f} 재현율 {rf_row['recall']:.3f} 정밀도 {rf_row['precision']:.3f}"
          f" PR-AUC {average_precision_score(z, rf_s):.3f}")
    print(f"SVM 임계값 {svm_cut:.4f} 재현율 {svm_row['recall']:.3f} 정밀도 {svm_row['precision']:.3f}"
          f" PR-AUC {average_precision_score(z, svm_s):.3f}")
    print(f"찾은 포트홀 차이 {rf_row['tp'] - svm_row['tp']}장")

    rng = np.random.default_rng(SEED)
    rf_hit, svm_hit = rf_s >= rf_cut, svm_s >= svm_cut
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(z), len(z))
        pos = z[idx] == 1
        if pos.any():
            diffs.append(rf_hit[idx][pos].mean() - svm_hit[idx][pos].mean())
    low, high = np.percentile(diffs, [2.5, 97.5])
    print(f"\n2. 부트스트랩 2000회 · RF−SVM 재현율 차이 95% 구간 {low:+.3f} ~ {high:+.3f}")

    oof = oof_scores(forest, x, y, g, lambda m, a: m.predict_proba(a)[:, 1])
    cv_cut = best_cut(y, oof)
    print(f"\n3. Train 교차검증 임계값 {cv_cut:.4f} → RF Valid 재현율 "
          f"{evaluate(z, rf_s, cv_cut)['recall']:.3f}")

    print("\n4. 깊이별 Valid PR-AUC")
    for depth in (2, 4, 8, 16, None):
        model = rf if depth is None else forest(depth).fit(x, y)
        print(depth or "전체", f"{average_precision_score(z, model.predict_proba(v)[:, 1]):.3f}")

    print("\n5. 836개 특징 SVM", flush=True)
    xd = np.array([detail(p) for p in train])
    vd = np.array([detail(p) for p in valid])
    gammas = (1/836, 2/836)
    oofs = [oof_scores(lambda gm=gm: rbf(gm), xd, y, g, lambda m, a: m.decision_function(a))
            for gm in gammas]
    for w in (.5, .6, .7, .8):
        s = w*oofs[0] + (1-w)*oofs[1]
        cut = best_cut(y, s)
        row = evaluate(y, s, cut)
        print(f"Train 교차검증 가중치 {w:.1f}:{1-w:.1f} F2 {row['f2']:.3f} PR-AUC "
              f"{average_precision_score(y, s):.3f}")
    a, b = (rbf(gm).fit(xd, y).decision_function(vd) for gm in gammas)
    for w in (.5, .7):
        s = w*a + (1-w)*b
        print(f"Valid {w:.1f}:{1-w:.1f} F2 최대 임계값 {best_cut(z, s):.3f}")
        for cut in (-.06, -.232, -.274):
            row = evaluate(z, s, cut)
            print(f"  임계값 {cut:+.3f} 발견 {row['tp']} 오탐 {row['fp']} 재현율 {row['recall']:.3f}"
                  f" 정밀도 {row['precision']:.3f} F2 {row['f2']:.3f}")


if __name__ == "__main__":
    main()
