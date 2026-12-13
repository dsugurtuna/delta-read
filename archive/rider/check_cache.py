"""Optional read-only comparison of an existing Colab cache with the replay."""

import hashlib
import json
import sys
from pathlib import Path

from rider_pairs import DATA, Series, read, status


def verify(root, reader):
    source = {r["series_uid"]: Series(**r) for r in read(DATA / "headers.csv")}
    result = {}
    for rec in read(DATA / "selection.csv"):
        pid = rec["patient"]
        folder = Path(root) / (pid + "_" + rec["slot"])
        ids = reader.GetGDCMSeriesIDs(str(folder)) if folder.is_dir() else ()
        ids = tuple(ids or ())
        if len(ids) != 1:
            raise ValueError(f"{folder.name}: found {len(ids)} series, expected one")
        uid = ids[0]
        entry = source.get(uid)
        if entry is None or entry.patient != pid:
            raise ValueError(f"{folder.name}: unreviewed UID {uid}")
        files = reader.GetGDCMSeriesFileNames(str(folder), uid)
        if len(files) != int(entry.images) or len(set(files)) != len(files):
            raise ValueError(f"{folder.name}: check missing or repeated files")
        result.setdefault(pid, []).append((entry, files, uid == rec["series_uid"]))
    return result


def decoded(sitk, files):
    reader = sitk.ImageSeriesReader()
    reader.SetFileNames(files)
    img = reader.Execute()
    # Equal decoded arrays are a duplicate warning even across different UIDs.
    v = sitk.GetArrayViewFromImage(img)
    digest = hashlib.sha256(str(v.shape).encode())
    for plane in v:
        digest.update(plane.astype("<f4", copy=False).tobytes())
    return digest.hexdigest()


def main():
    import SimpleITK as sitk

    root = sys.argv[1] if len(sys.argv) > 1 else "/content/data/rider_cache"
    for pid, slots in verify(root, sitk.ImageSeriesReader).items():
        hashes = [decoded(sitk, files) for _, files, _ in slots]
        print(
            json.dumps(
                {
                    "patient": pid,
                    "series": [s.series_uid for s, _, _ in slots],
                    "replay_matches": all(ok for _, _, ok in slots),
                    "decoded_sha256": hashes,
                    "identical_decoded_arrays": hashes[0] == hashes[1],
                    "metadata_status": status(slots[0][0], slots[1][0]),
                }
            )
        )


if __name__ == "__main__":
    main()
