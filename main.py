"""Python 3.11 | python -m pip install -r requirements.txt | python main.py
첫 실행은 RDD2020을 내려받습니다. 기존 자료는 ROAD_DATA 환경 변수로 지정합니다.
그래프 없이 실행하려면 python main.py --terminal 을 사용하세요.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from features import detail, extract_features
from prepare import DATA, ensure_data

SEED = 42
# 2026-12-21 최초 최종 평가 기록 (보고서 그림 5). Test를 다시 열지 않는다.
ARCHIVED_TEST = np.array([[736, 69], [32, 46]])


def load(part):
    if part not in ("train", "valid"):
        raise ValueError("Train과 Valid만 분석합니다.")
    rows = json.loads((DATA / "split" / f"{part}.json").read_text(encoding="utf-8"))
    paths = [DATA / r["path"] for r in rows]
    y = np.array([int(r["label"] == "pothole") for r in rows])
    print(f"{part} {len(y)}장 중 포트홀 {sum(y)}장 · 특징 추출 중", flush=True)
    return paths, y, np.array([r["country"] for r in rows])


def best_cut(y, scores):
    p, r, cuts = precision_recall_curve(y, scores)
    f2 = np.divide(5*p*r, 4*p+r, out=np.zeros_like(p), where=4*p+r > 0)
    i = max(range(len(cuts)), key=lambda j: (f2[j], p[j], cuts[j]))
    return float(cuts[i])


def counts(matrix):
    tn, fp, fn, tp = map(int, matrix.ravel())
    return dict(precision=tp/max(1, tp+fp), recall=tp/max(1, tp+fn),
                f1=2*tp/max(1, 2*tp+fp+fn), f2=5*tp/max(1, 5*tp+fp+4*fn),
                tp=tp, fp=fp, fn=fn, tn=tn)


def evaluate(y, scores, cut=.5):
    return counts(confusion_matrix(y, scores >= cut, labels=[0, 1]))


def display(name, row):
    auc = f" {row['auc']:6.3f}" if 'auc' in row else ''
    print(f"{name:17} " + " ".join(f"{row[k]:6.3f}" for k in ("precision","recall","f1","f2"))
          + f"  {row['tp']:3} {row['fp']:3} {row['fn']:3} {row['tn']:4}{auc}")


def forest(depth=None):
    return RandomForestClassifier(n_estimators=120, max_depth=depth, class_weight="balanced",
                                  random_state=SEED, n_jobs=2)


def compare(x, y, v, z):
    # 평균 윤곽 규칙은 Train에서만 기준값을 결정한다.
    edge = x[:, 64:].mean(axis=1)
    cutoff = -best_cut(y, -edge)
    print(f"Train 평균 윤곽 기준 ≤ {cutoff:.6f} | 중앙값 균열 {np.median(edge[y==0]):.4f}"
          f" · 포트홀 {np.median(edge[y==1]):.4f}")
    scores = {"majority": np.full(len(z), int(y.mean() > .5)),
              "human_rule": (v[:, 64:].mean(axis=1) <= cutoff).astype(float)}
    params = dict(class_weight="balanced", random_state=SEED)
    models = {
        "logistic": make_pipeline(StandardScaler(), LogisticRegression(max_iter=1500, **params)),
        "forest": forest(),
        "svm": make_pipeline(StandardScaler(), SVC(probability=True, **params)),
        "boosting": HistGradientBoostingClassifier(max_iter=100, **params),
    }
    rows = []
    for name in [*scores, *models]:
        if name in models:
            scores[name] = models[name].fit(x, y).predict_proba(v)[:, 1]
        s = scores[name]
        rows.append(dict(model=name, auc=roc_auc_score(z, s), **evaluate(z, s)))
    rows.sort(key=lambda row: -row["recall"])
    print("\nValid · 초기 순위표 (모델 임계값 0.5)\nModel              Prec Recall     F1     F2   TP  FP  FN   TN    AUC")
    with open("scoreboard.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["rank", *rows[0]])
        writer.writeheader()
        for rank, row in enumerate(rows, 1):
            writer.writerow(dict(rank=rank, **row))
            display(row["model"], row)
    print("\nValid · 모델별 F2 최대 지점")
    for name in models:
        s = scores[name]
        cut = best_cut(z, s)
        display(f"{name} {cut:.4f}", evaluate(z, s, cut))
    return rows, models["forest"], scores["forest"], edge, cutoff


def diagnostics(x, y, v, z, rf, scores):
    print("\n랜덤 포레스트 깊이 | Train F2 · Valid F2 · Valid AP")
    depth_rows = []
    for depth in (2, 4, 8, 16, None):
        model = rf if depth is None else forest(depth).fit(x, y)
        s = model.predict_proba(v)[:, 1]
        values = (evaluate(y, model.predict_proba(x)[:, 1])["f2"],
                  evaluate(z, s)["f2"], average_precision_score(z, s))
        print(depth or "전체", *(f"{n:.3f}" for n in values))
        depth_rows.append(values)
    cut = 13/120
    base = evaluate(z, scores, cut)
    rng = np.random.default_rng(SEED)
    print("Valid 순열 중요도 · 평균 F2 감소량")
    for i, label in enumerate(("밝기", "가로 윤곽", "세로 윤곽")):
        cols = slice(64*i, 64*(i+1))
        changes = []
        for _ in range(5):
            shuffled = v.copy()
            shuffled[:, cols] = v[rng.permutation(len(v)), cols]
            changes.append(base["f2"] - evaluate(z, rf.predict_proba(shuffled)[:, 1], cut)["f2"])
        print(label, f"{np.mean(changes):.3f}")
    print(f"Valid K=1 정답 {base['tn']+base['tp']}/{len(z)} · 무작위 대비 "
          f"{base['precision']/z.mean():.2f}배")
    print("\n기존 Test 기록 · 랜덤 포레스트 13/120 · 재평가하지 않음")
    display("Archived RF", counts(ARCHIVED_TEST))
    return np.array(depth_rows)


def extended(train, y, valid, z, countries, photo):
    print("\n후속 실험 · Pillow 836개 특징 · 기존 가중치와 임계값 고정", flush=True)
    x = np.array([detail(p) for p in train])
    v = np.array([detail(p) for p in valid + ([photo] if photo else [])])
    results = []
    for gamma in (1/836, 2/836):
        model = make_pipeline(StandardScaler(), SVC(C=10, gamma=gamma, class_weight="balanced",
                                                    random_state=SEED))
        results.append(model.fit(x, y).decision_function(v))
    a, b = results
    for weight, cut in ((.5, -.06), (.5, -.274), (.7, -.232)):
        s = weight*a + (1-weight)*b
        display(f"SVM {weight:.1f} {cut}", evaluate(z, s[:len(z)], cut))
    for country in np.unique(countries):
        mask = countries == country
        display(country, evaluate(z[mask], s[:len(z)][mask], cut))
    if evaluate(z, s[:len(z)], cut)["precision"] < .70:
        print("7:3 설정은 이 실행에서 정밀도 70% 조건에 미달합니다.")
    return s


def plot(y, z, edge, cutoff, rows, depth, scores, destination):
    import matplotlib.pyplot as plt
    from matplotlib import font_manager

    fonts = {f.name for f in font_manager.fontManager.ttflist}
    korean = next((name for name in ("AppleGothic", "Malgun Gothic", "NanumGothic",
                                      "Noto Sans CJK KR") if name in fonts), None)
    def tr(ko, en):
        return ko if korean else en

    ink, blue, orange = "#17344a", "#087e83", "#c45127"
    plt.rcParams.update({"font.family": korean or "DejaVu Sans", "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.edgecolor": "#afc1ca", "text.color": ink, "axes.titlepad": 12,
                         "axes.titleweight": "bold", "legend.frameon": False, "font.size": 10})
    fig, grid = plt.subplots(2, 3, figsize=(13, 7.6), layout="constrained")
    fig.set_constrained_layout_pads(w_pad=.18, h_pad=.18)
    fig.suptitle(tr("도로 파손 분류   /   RDD2020     •     체코와 일본",
                    "Road damage classification   /   RDD2020     •     Czechia and Japan"),
                 size=17, weight="bold")
    a, b, c, d, e, f = grid.flat
    labels = [tr("균열", "Crack"), tr("포트홀", "Pothole")]
    bars = a.bar(labels, np.bincount(y), color=[blue, orange], width=.58)
    a.bar_label(bars, labels=[f"{n:,}  ({n/len(y):.1%})" for n in np.bincount(y)], padding=4)
    a.set(ylim=(0, max(np.bincount(y))*1.2), title=tr("01   학습 사진 분포", "01   Train counts"))
    bins = np.histogram_bin_edges(edge, bins=38)
    for i, color in enumerate((blue, orange)):
        b.hist(edge[y == i], bins=bins, density=True, color=color, alpha=.62, label=labels[i])
    b.axvline(cutoff, ls="--", color=ink, label=f"{cutoff:.4f}")
    b.legend(fontsize=8)
    b.set(title=tr("02   평균 윤곽 강도 · Train", "02   Mean edge · Train"),
          ylabel=tr("밀도", "Density"))
    bars = c.barh([r["model"] for r in rows], [r["recall"] for r in rows],
                  color=[orange if r["model"]=="forest" else blue for r in rows])
    c.bar_label(bars, fmt="%.3f", padding=3)
    c.invert_yaxis()
    c.set(xlim=(0,.64), title=tr("03   초기 재현율 · Valid", "03   Initial recall · Valid"))
    for i, color in enumerate((blue, orange)):
        d.plot(["2","4","8","16",tr("무제한","All")], depth[:, i], "o-", lw=2,
               label=["Train","Valid"][i], color=color)
    d.set(ylim=(0,1.08), title=tr("04   나무 깊이와 F2 · 기준 0.5", "04   Depth vs F2 · cut 0.5"))
    d.legend()
    cuts = np.unique(np.r_[np.arange(0, .61, .01), 13/120])
    curve = [evaluate(z, scores, t) for t in cuts]
    for key, color in zip(("precision","recall","f2"), (blue, orange, ink)):
        e.plot(cuts, [r[key] for r in curve], color=color, label=key)
    e.axvline(13/120, ls=":", color=ink, label="13/120")
    e.set(title=tr("05   임계값 변화 · Valid RF", "05   Threshold · Valid RF"), ylim=(0,1.05))
    e.legend(fontsize=8, loc="upper right", ncol=2)
    f.imshow(ARCHIVED_TEST, cmap="Blues")
    for (i,j), n in np.ndenumerate(ARCHIVED_TEST):
        f.text(j, i, str(n), ha="center", va="center", fontsize=16, color="white" if n>350 else ink)
    f.set(xticks=[0,1], yticks=[0,1], xticklabels=labels, yticklabels=labels,
          xlabel=tr("예측", "Predicted"), ylabel=tr("실제", "Actual"),
          title=tr("06   기존 Test 기록 · RF 13/120", "06   Archived Test · RF 13/120"))
    if destination:
        fig.savefig(destination, dpi=160)
    else:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    output = parser.add_mutually_exclusive_group()
    output.add_argument("--terminal", action="store_true", help="터미널에만 출력")
    output.add_argument("--save", type=Path, help="창 대신 그림을 저장할 PNG 경로")
    parser.add_argument("--extended", action="store_true", help="836개 특징 SVM도 비교")
    parser.add_argument("--photo", type=Path, help="직접 촬영한 도로 파손 사진")
    parser.add_argument("--location", help="확인한 발견 위치")
    parser.add_argument("--damage", choices=["균열","포트홀","확인 필요"], help="직접 확인한 유형")
    args = parser.parse_args()
    if args.photo and not args.photo.is_file():
        parser.error("사진 경로를 확인하세요.")
    if (args.location or args.damage) and not args.photo:
        parser.error("--photo로 사진을 지정하세요.")
    ensure_data()
    train, y, _ = load("train")
    valid, z, countries = load("valid")
    x, v = extract_features(train), extract_features(valid)
    rows, rf, scores, edge, cutoff = compare(x, y, v, z)
    depth = diagnostics(x, y, v, z, rf, scores)
    if args.extended:
        extra = extended(train, y, valid, z, countries, args.photo)
    if args.photo:
        if args.extended:
            score, cut = extra[-1], -.232
        else:
            score, cut = rf.predict_proba(extract_features([args.photo]))[0, 1], 13/120
        kind = "포트홀" if score >= cut else "균열"
        print(f"사진 분류 후보 {kind} · 점수 {score:.4f} · 기준 {cut:.4f}")
        print("파손 사진 전용입니다. 정상 도로 판별은 지원하지 않습니다.")
        if args.location and args.location.strip():
            print("신고 초안 · 위치와 유형 확인 후 사진을 직접 첨부하세요.")
            print(f"{args.location.strip()}에서 도로 파손({args.damage or kind})을 발견했습니다. "
                  "현장 확인과 필요한 조치를 부탁드립니다.")
    if not args.terminal:
        plot(y, z, edge, cutoff, rows, depth, scores, args.save)


if __name__ == "__main__":
    main()
