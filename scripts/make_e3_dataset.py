"""Build nnU-Net dataset 202 for experiment E3 (DECISIONS.md, node E3).

Per patient:
  1. Brain mask = union of the HD-BET masks of the two FLAIR scans, dilated by a 3 mm ball.
  2. Each scan normalised with statistics from inside the mask: z = (I - median) / (1.4826 * MAD), median and MAD
     of the voxels in the mask, applied to the whole image (nothing is set to 0; amendment E3.1: a lesion of one
     patient lies below the lowest slice of the brain mask).
  3. Channels: z(time01), z(time02), z(time02) - z(time01). Label: consensus (as dataset 201).
nnU-Net is told not to normalise again (channel names "noNorm"); the split is copied from dataset 201, so the folds
hold the same patients. Reported check (not used for any choice): the share of consensus lesion voxels inside the mask.

HD-BET masks are made beforehand (see DECISIONS.md E3):
    HOME=$DELTAMS/.cache/home hd-bet -i data/derived/hdbet_in -o data/derived/hdbet_out --disable_tta \
        --save_bet_mask --no_bet_image
Usage: python scripts/make_e3_dataset.py
"""

import json
import os
import shutil
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "data/msseg2"
MASKS = ROOT / "data/derived/hdbet_out"
DS = "Dataset202_MSSEG2_brainnorm_diff"
RAW = Path(os.environ["nnUNet_raw"]) / DS
PRE201 = Path(os.environ["nnUNet_preprocessed"]) / "Dataset201_MSSEG2"
PRE = Path(os.environ["nnUNet_preprocessed"]) / DS
DILATE_MM = 3.0


def ball(radius_mm, zooms):
    r = [int(np.ceil(radius_mm / z)) for z in zooms]
    g = np.ogrid[tuple(slice(-k, k + 1) for k in r)]
    return sum((gi * z / radius_mm) ** 2 for gi, z in zip(g, zooms)) <= 1.0


def robust_z(img, mask):
    v = img[mask]
    med = np.median(v)
    mad = 1.4826 * np.median(np.abs(v - med))
    return ((img - med) / mad).astype(np.float32)


def build(p):
    case = f"MSSEG2_{p}"
    i1 = nib.load(str(SRC / p / "flair_time01_on_middle_space.nii.gz"))
    i2 = nib.load(str(SRC / p / "flair_time02_on_middle_space.nii.gz"))
    gt_img = nib.load(str(SRC / p / "ground_truth.nii.gz"))
    zooms = i1.header.get_zooms()[:3]
    m1 = np.asanyarray(nib.load(str(MASKS / f"{p}_t1_bet.nii.gz")).dataobj) > 0
    m2 = np.asanyarray(nib.load(str(MASKS / f"{p}_t2_bet.nii.gz")).dataobj) > 0
    if m1.shape != i1.shape or m2.shape != i1.shape:
        raise ValueError(f"{p}: mask shape differs from image")
    mask = ndimage.binary_dilation(m1 | m2, ball(DILATE_MM, zooms))
    a1 = np.asanyarray(i1.dataobj).astype(np.float32)
    a2 = np.asanyarray(i2.dataobj).astype(np.float32)
    z1, z2 = robust_z(a1, mask), robust_z(a2, mask)
    hdr = i1.header.copy()
    hdr.set_data_dtype(np.float32)
    for ch, arr in enumerate([z1, z2, z2 - z1]):
        nib.save(nib.Nifti1Image(arr, i1.affine, hdr), str(RAW / "imagesTr" / f"{case}_{ch:04d}.nii.gz"))
    dst = RAW / "labelsTr" / f"{case}.nii.gz"
    if dst.is_symlink() or dst.exists():
        dst.unlink()
    dst.symlink_to((SRC / p / "ground_truth.nii.gz").resolve())
    gt = np.asanyarray(gt_img.dataobj) > 0.5
    return {"patient": p, "mask_ml": float(mask.sum() * np.prod(zooms) / 1000),
            "mask_frac_of_volume": float(mask.mean()),
            "lesion_voxels": int(gt.sum()), "lesion_voxels_in_mask": int((gt & mask).sum()),
            "hdbet_t1_t2_dice": float(2 * (m1 & m2).sum() / (m1.sum() + m2.sum()))}


def main():
    os.umask(0o077)
    for sub in ("imagesTr", "labelsTr"):
        (RAW / sub).mkdir(parents=True, exist_ok=True)
    patients = sorted(d.name for d in SRC.iterdir() if d.is_dir())
    with ProcessPoolExecutor(8) as ex:
        rows = list(ex.map(build, patients))
    (RAW / "dataset.json").write_text(json.dumps({
        "channel_names": {"0": "noNorm", "1": "noNorm", "2": "noNorm"},
        "labels": {"background": 0, "new_lesion": 1},
        "numTraining": len(patients),
        "file_ending": ".nii.gz",
        "name": "MSSEG2 new lesions: brain-mask robust z-score (t1, t2, t2 - t1), consensus v3",
    }, indent=2))
    PRE.mkdir(parents=True, exist_ok=True)
    shutil.copy(PRE201 / "splits_final.json", PRE / "splits_final.json")
    df = pd.DataFrame(rows)
    out = ROOT / "results/E3"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "dataset202_check.csv", index=False)
    les = df[df.lesion_voxels > 0]
    print(df.describe().round(3).to_string())
    print(f"lesion voxels inside mask: {les.lesion_voxels_in_mask.sum()} / {les.lesion_voxels.sum()}; "
          f"patients with any lesion voxel outside: {(les.lesion_voxels_in_mask < les.lesion_voxels).sum()}")


if __name__ == "__main__":
    main()
