
from pathlib import Path
import numpy as np
import nibabel as nib
import matplotlib.pyplot as plt
from scipy import ndimage

BASE = Path(r"D:\RESEARCH HONORS\DATASETS\PDAC_91")

CT_DIR = BASE / "Volumes"
P_DIR = BASE / "Pancreas_Masks"
T_DIR = BASE / "Tumor_Masks"

OUT = Path(
    r"D:\RESEARCH HONORS\Implementation\results\pdac91_audit"
    r"\priority_case_review"
)
OUT.mkdir(parents=True, exist_ok=True)

CASES = [
    "pancreas_053",
    "pancreas_185",
    "pancreas_306",
    "C3L_03350"
]


def find_file(folder, case_id, suffix=""):
    for path in folder.glob("*.nii.gz"):
        name = path.name[:-7]
        name = name.replace("-", "_")

        if name == case_id + suffix:
            return path

    raise FileNotFoundError(
        f"Cannot find {case_id}{suffix} in {folder}"
    )


for case in CASES:

    print("Reviewing:", case)

    ct_img = nib.load(str(find_file(CT_DIR, case)))
    p_img = nib.load(
        str(find_file(P_DIR, case, "_pancreas"))
    )
    t_img = nib.load(
        str(find_file(T_DIR, case, "_tumor"))
    )

    ct = np.asarray(ct_img.dataobj)
    pancreas = np.asarray(p_img.dataobj) > 0
    tumor = np.asarray(t_img.dataobj) > 0

    orientation = nib.aff2axcodes(ct_img.affine)

    axes = [
        i for i, code in enumerate(orientation)
        if code in ("S", "I")
    ]

    if not axes:
        raise ValueError(
            f"Cannot identify axial axis for {case}"
        )

    axis = axes[0]

    counts = tumor.sum(
        axis=tuple(i for i in range(3) if i != axis)
    )

    occupied = np.flatnonzero(counts > 0)

    if len(occupied) == 0:
        print("Empty tumor mask:", case)
        continue

    first = int(occupied[0])
    last = int(occupied[-1])

    slices = sorted(set(
        int(round(first + p * (last - first)))
        for p in np.linspace(0, 1, 7)
    ))

    fig, axes_plot = plt.subplots(
        1, len(slices),
        figsize=(5 * len(slices), 6)
    )

    for ax, z in zip(axes_plot, slices):

        image = np.take(ct, z, axis=axis).T
        p = np.take(pancreas, z, axis=axis).T
        t = np.take(tumor, z, axis=axis).T

        ax.imshow(
            np.clip(image, -160, 240),
            cmap="gray",
            origin="lower",
            vmin=-160,
            vmax=240
        )

        if p.any():
            ax.contour(
                p,
                levels=[0.5],
                colors=["lime"],
                linewidths=1.0
            )

        if t.any():
            ax.contour(
                t,
                levels=[0.5],
                colors=["red"],
                linewidths=1.2
            )

        ax.set_title(f"Slice {z}")
        ax.axis("off")

    overlap = np.count_nonzero(tumor & pancreas)
    fraction = overlap / tumor.sum()

    fig.suptitle(
        f"{case} | Tumor inside pancreas: {fraction:.1%}\n"
        "Green: pancreas | Red: tumor",
        fontsize=15
    )

    fig.tight_layout()

    output = OUT / f"{case}_priority_review.png"

    fig.savefig(
        output,
        dpi=180,
        bbox_inches="tight"
    )

    plt.close(fig)

    print("Saved:", output)

print("\nPriority review completed.")
