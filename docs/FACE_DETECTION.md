# Face detection notes

The settings named here are in `FaceDetectionConfig` (`src/detection/FaceDetector.h`).

## Steps

1. **Resize.** If the longer side is over 800 px, the photo is scanned at 800 px and the boxes are scaled back.
2. **Three views.** The photo is scanned upright and rotated by -20° and +20°.
3. **Image pyramid.** Each view is shrunk by 0.92 per level until it is smaller than the 32 × 32 window.
4. **Window score.** Each window is compared with three hand-made face templates (evenly lit, lit from the left, lit from the right) using ZNCC. This is combined with a check that the eyes are darker than the forehead and cheeks, the nose is brighter than the eyes, and so on (Sinha). Copies of the templates rotated by ±10° are tried when an upright template already scores 0.35 or more.
5. **Skin colour.** In colour photos, windows with too little skin colour are dropped. This is skipped for grayscale photos.
6. **Face space.** The window score is reduced when the window is far from the PCA face space.
7. **Merging.** Overlapping windows are grouped and averaged into one box. A group needs at least 2 windows. Small boxes inside a larger one are removed.
8. **Eyes and symmetry.** Boxes without a possible pair of eyes, or with very different left and right halves, get a lower score.
9. **Weak faces.** A group just under the threshold is kept if it appears on many pyramid levels and passes the eye and face checks.
10. **Face or background.** Each box is scored by two models, and is dropped if it does not look enough like a face.
11. **Output box.** The square window is changed to a taller box that covers hairline to chin.

## Formulas

ZNCC between window W and template T, with weights w:

```text
ZNCC = sum w (W - mean(W)) (T - mean(T)) / (std(W) * std(T))
```

Distance from the face space, for a 20 × 20 patch x (D = 400) and K = 40 eigenfaces:

```text
phi  = x - mean face
w_k  = u_k . phi
eps2 = |phi|^2 - sum w_k^2
d(x) = sum w_k^2 / lambda_k + eps2 / rho
```

rho is the average of the eigenvalues that were left out.

Face or background score:

```text
LLR = n_nonface(x) - n_face(x)
```

n is the negative log-likelihood per dimension. An upright box needs LLR >= 0.25 and a box from a rotated view needs LLR >= 0.50.

## Models

| File | Trained on |
|---|---|
| `models/face_space.bin` | FER2013 training faces |
| `models/nonface_space.bin` | windows from 18 photos without faces that passed step 4, and off-centre pieces of FER2013 training faces. 12 clusters with 8 components each |

## Test photos

| Folder or file | Contents |
|---|---|
| `data/face_detection/ground_truth.txt` | 13 development photos with 21 marked faces |
| `data/face_detection/heldout/` | 4 photos with 3 marked faces, not used for tuning |

Each line in a ground truth file is `x y w h`, with `hard` added for difficult faces.

## Results

A detection is correct when its IoU with the marked face is at least 0.35.

| Photos | Correct | False | Missed | Precision | Recall | F1 | Mean IoU |
|---|---|---|---|---|---|---|---|
| Development | 19 | 2 | 2 | 0.905 | 0.905 | 0.905 | 0.685 |
| Held-out | 2 | 3 | 1 | 0.400 | 0.667 | 0.500 | 0.482 |

The thresholds were chosen on the development photos, so the held-out row is the fairer one, but 4 photos are too few to say much.

## Known problems

- Faces tilted more than about 30° and profile faces are missed.
- Animal faces can be detected as human. The cat photo in the held-out set gives two false detections.
- A photo takes about 2 seconds, because it is scanned three times.

## References

- N. A. Tawhid, N. U. Laskar and H. Ali, "A Vision-based Facial Expression Recognition and Adaptation System from Video Stream", IJMLC, Vol. 2, No. 5, 2012.
- M. Turk and A. Pentland, "Eigenfaces for Recognition", Journal of Cognitive Neuroscience, 1991.
- B. Moghaddam and A. Pentland, "Probabilistic Visual Learning for Object Representation", IEEE TPAMI, 1997.
- K.-K. Sung and T. Poggio, "Example-Based Learning for View-Based Human Face Detection", IEEE TPAMI, 1998.
