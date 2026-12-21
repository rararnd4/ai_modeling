"""Arya et al., RDD2020 v1, https://doi.org/10.17632/5ty2wb6gvg.1 (CC BY-NC 3.0)."""
import os
import shutil
import subprocess
import sys
from urllib.request import urlopen
from collections import Counter
from hashlib import file_digest, sha256
import json
from pathlib import Path
import re
import tarfile
import xml.etree.ElementTree as ET

from sklearn.model_selection import StratifiedGroupKFold


ROOT = Path(__file__).resolve().parent
DATA = Path(os.environ.get("ROAD_DATA", ROOT / "data")).expanduser()
ARCHIVE = DATA / "train.tar.gz"
SHA256 = "e06f74463b2d7410fa7e02f478818025be9b051087f80e0c51631abb32c0af55"
CLASSES = ["crack", "pothole"]
CRACK_CODES = {"D00", "D10", "D20"}
COUNTRIES = ("Czech", "Japan")
SPLITS = ("train", "valid", "test")


def read_sources():
    # 공식 train 아카이브에서 선택한 나라의 XML과 JPG만 골라 읽는다.
    annotations, image_hashes = {}, {}
    out = DATA / "images"
    out.mkdir(exist_ok=True)
    pattern = re.compile(r"(Czech|Japan)_\d+\.(jpg|xml)")
    with tarfile.open(ARCHIVE, "r|gz") as archive:
        for member in archive:
            path = Path(member.name)
            if not member.isfile():
                continue
            match = pattern.fullmatch(path.name)
            if match is None or match[1] not in path.parts:
                continue
            with archive.extractfile(member) as source:
                content = source.read()
            if match[2] == "xml":
                root = ET.fromstring(content)
                annotations[path.stem] = {
                    item.text.strip().upper() for item in root.findall("./object/name") if item.text
                }
            else:
                image_hashes[path.stem] = sha256(content).hexdigest()
                (out / f"{path.stem}.jpg").write_bytes(content)
    return annotations, image_hashes


def make_rows(annotations, image_hashes):
    rows = {country: [] for country in COUNTRIES}
    excluded = {country: Counter() for country in COUNTRIES}
    seen = {}
    for key, codes in sorted(annotations.items()):
        country, serial = key.rsplit("_", 1)
        if key not in image_hashes:
            excluded[country]["no image"] += 1
            continue
        if codes == {"D40"}:
            label = "pothole"
        elif codes and codes <= CRACK_CODES:
            label = "crack"
        else:
            excluded[country]["empty, mixed or other code"] += 1
            continue
        digest = image_hashes[key]
        if digest in seen:
            if seen[digest] != label:
                raise ValueError("완전히 같은 이미지에 서로 다른 정답이 있습니다.")
            excluded[country]["exact duplicate"] += 1
            continue
        seen[digest] = label
        # 인접한 번호를 묶어 유사 장면이 여러 집합에 들어갈 가능성을 낮춘다.
        group = int(serial) // 50
        rows[country].append({
            "path": f"images/{key}.jpg", "label": label, "country": country, "group": group,
        })
    return rows, excluded


def split_country(rows):
    labels = [row["label"] for row in rows]
    groups = [row["group"] for row in rows]
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    folds = [part for _, part in splitter.split(rows, labels, groups)]
    partitions = [sorted([*folds[0], *folds[1], *folds[2]]), folds[3], folds[4]]
    result = {name: [rows[index] for index in indexes] for name, indexes in zip(SPLITS, partitions)}
    group_sets = [{row["group"] for row in split} for split in result.values()]
    if sum(map(len, group_sets)) != len(set().union(*group_sets)):
        raise ValueError("같은 나라의 사진 그룹이 여러 집합에 들어갔습니다.")
    return result


ARCHIVE_SIZE = 1_472_626_254
ARCHIVE_URL = (
    "https://data.mendeley.com/public-files/datasets/5ty2wb6gvg/files/"
    "0c2a01c2-b01d-41b4-908e-67fe5bfe7f91/file_downloaded"
)

def download_archive():
    if ARCHIVE.exists():
        if ARCHIVE.stat().st_size != ARCHIVE_SIZE:
            raise ValueError("기존 data/train.tar.gz가 공식 파일 크기와 다릅니다. 원본 파일을 확인하세요.")
        return
    ARCHIVE.parent.mkdir(parents=True, exist_ok=True)
    partial = ARCHIVE.with_suffix(".gz.part")
    print("RDD2020 공식 학습 자료를 다운로드합니다(약 1.47GB).", flush=True)
    system_curl = Path("/usr/bin/curl")
    curl = str(system_curl) if sys.platform == "darwin" and system_curl.is_file() else shutil.which("curl")
    if curl:
        # macOS 시스템 curl은 Python과 다른 시스템 인증서 저장소를 사용할 수 있다.
        result = subprocess.run(
            [curl, "--fail", "--location", "--retry", "2", "--connect-timeout", "30",
             "--output", str(partial), ARCHIVE_URL],
            check=False,
        )
        if result.returncode in {51, 60, 77}:
            raise ValueError(
                "시스템 curl도 서버 인증서를 확인하지 못했습니다. "
                "브라우저에서 공식 RDD2020 학습 압축 파일을 받아 data/train.tar.gz에 두세요."
            )
        result.check_returncode()
    else:
        with urlopen(ARCHIVE_URL, timeout=90) as response, partial.open("wb") as output:
            shutil.copyfileobj(response, output)
    if partial.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("다운로드가 완료되지 않았습니다. 같은 명령을 다시 실행하세요.")
    partial.replace(ARCHIVE)


def ensure_data():
    if not all((DATA / "split" / f"{part}.json").is_file() for part in ("train", "valid")):
        main()


def main():
    try:
        download_archive()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise SystemExit(f"다운로드 오류 {exc}\nhttps://doi.org/10.17632/5ty2wb6gvg.1 에서 "
                         f"train.tar.gz를 받아 {ARCHIVE} 에 놓고 다시 실행하세요.") from exc
    with ARCHIVE.open("rb") as source:
        if file_digest(source, "sha256").hexdigest() != SHA256:
            raise ValueError("공식 train.tar.gz의 SHA-256과 일치하지 않습니다.")
    annotations, hashes = read_sources()
    rows, excluded = make_rows(annotations, hashes)
    raw_counts = Counter(key.rsplit("_", 1)[0] for key in hashes)
    annotation_counts = Counter(key.rsplit("_", 1)[0] for key in annotations)
    combined = {name: [] for name in SPLITS}
    for country in COUNTRIES:
        labels = Counter(row["label"] for row in rows[country])
        print(f"{country} JPG {raw_counts[country]}장, XML {annotation_counts[country]}개")
        print(f"선택: {dict(labels)}, 제외: {dict(excluded[country])}")
        for name, split in split_country(rows[country]).items():
            combined[name].extend(split)
            print(f"{country} {name}: {len(split)}장")

    split_dir = DATA / "split"
    split_dir.mkdir(exist_ok=True)
    for name, split in combined.items():
        if {row["label"] for row in split} != set(CLASSES):
            raise ValueError(f"{name}에 두 파손 유형이 모두 필요합니다.")
        (split_dir / f"{name}.json").write_text(json.dumps(split, indent=2) + "\n", encoding="utf-8")
        print(f"{name}: {len(split)}장")
        if name == "train":
            print("Train 품목별:", dict(Counter(row["label"] for row in split)))


if __name__ == "__main__":
    main()
