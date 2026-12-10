# Metrics

The model predicts 19 semantic classes. Label value 255 is ignored. Training uses
1,600 images; validation uses 406 images across fog, night, rain, and snow.

## mIoU

Confusion matrices are pooled over valid validation pixels. IoU is calculated for
each class and averaged over classes with a nonzero union. Scores for each weather
condition use the same calculation on that condition's images.

Validation inputs preserve aspect ratio within 640 × 1280 pixels. Logits are resized
to the original annotation size before taking the predicted class.

## Boundary band mIoU

This is mIoU within a band around ground truth label boundaries. The radius is
`max(1, round(0.002 * sqrt(H**2 + W**2)))` at the original annotation size. The band
comes from ground truth alone, so this metric differs from symmetric Boundary IoU.

## Boundary F1

Class edges come from horizontal and vertical label changes. Predicted and ground
truth edges are matched within a square tolerance using the same radius as the
boundary band. Transitions to ignored pixels and the outer image border are excluded.

Matched and total edge counts are pooled across images for each class. Precision,
recall, and F1 are calculated from those counts, then F1 is averaged over classes
with any predicted or ground truth edge. Matching uses proximity rather than a
one to one assignment.

## Training boundaries

The loss uses label boundaries dilated by 2 pixels. The boundary KL variant uses a
teacher confidence threshold of 0.90 inside this band and 0.70 outside, with a boundary
weight of 2. Edge CE uses the same weight for supervised cross entropy and no KL loss.
Both weighted losses are normalized by the number of valid pixels.

## Comparing runs

The six main variants use seeds 42, 43, and 44. Tables show mean and sample standard
deviation; paired changes are percentage points. The gate and weight controls use
seed 42 only. These summaries do not establish statistical significance.

All saved scores use validation. Best checkpoints are selected by validation mIoU.
The final two Edge CE runs were added after reviewing earlier results and are not
an independent test.

## Inference timing

The training notebooks measure a forward pass on a Tesla T4 with a batch of one,
FP16 autocast, and a 640 × 1280 input already on the GPU. The timing excludes image
loading, preprocessing, transfer, resizing to the original annotation size, and saving
predictions. All variants use the same model during inference.
