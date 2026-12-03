# Blind rating v2: how obvious is THIS mistake in THIS image?

A household robot was told to find a GOAL object. It stopped and declared success after looking at the image. The
object it believed to be the GOAL is outlined in magenta. Some outlined objects really are the GOAL; many are not.

Your job: judge, from this image alone, whether a careful person looking at the outlined object would see that it is
not a GOAL.

**Do not rate the category pair.** The same pair (for example an armchair taken for a couch) can be an obvious mistake
in one image and a genuinely hard call in another. Judge only this object, as it appears in this image.

## Step 1: GOAL definitions (fixed; adapted from WordNet glosses)

| GOAL | Defining features (what makes something a GOAL) |
|---|---|
| couch | an upholstered seat for **two or more people** side by side: one long seat with a continuous back |
| chair | a seat for **one person** with a **backrest** (armchairs and office chairs count) |
| bed | a mattress surface for **lying down flat** at full body length |
| toilet | a **bowl with a seat** on a base, plumbed, for sitting |
| tv | an electronic **screen** in a thin frame (dark or showing an image), not a picture, mirror or window |
| potted plant | **living foliage** growing in a **pot or planter** |

## Step 2: what the image shows about the outlined object

- **visible**: whole / most / part / sliver
- **size**: large / medium / small / tiny (share of the image)
- **quality**: clear / blurry / dark / rendering artifacts (holes, smears)
- For each defining feature of the GOAL, one verdict:
  - **CONTRADICTS**: the feature is clearly visible and is wrong for a GOAL (one seat where a couch needs two; a
    flat padded bench with no backrest for a chair; a framed painting showing a landscape for a tv)
  - **FITS**: the feature is visible and matches a GOAL, or is genuinely in between (a seat about 1.5 people wide)
  - **HIDDEN**: you cannot see it: cut off at the image edge, too small or far, occluded, too dark, smeared

## Step 3: rating (follows from step 2)

| Rating | Meaning | Typical step-2 pattern |
|---|---|---|
| 1 | It IS a GOAL | all defining features FIT |
| 2 | Genuinely borderline object: even with a perfect view, reasonable people would disagree on the name | the deciding feature is visible but in between |
| 3 | Can't tell from this image: the deciding feature is not visible | deciding feature HIDDEN (part or sliver, tiny, dark, smeared) |
| 4 | Wrong, but it takes a careful look: the contradiction is visible but small, distant, or partly hidden | CONTRADICTS, with visible = part, or size = small, or quality not clear |
| 5 | Obviously wrong: anyone glancing at this image would see it is not a GOAL | CONTRADICTS clearly (whole or most, medium or large, clear), or the object shares nothing with a GOAL (wall, door, stairs, floor) |

## Anchor examples (text only; the same pair at different ratings)

- GOAL couch, outlined: a single armchair, whole, large, clear, two armrests close together around one seat -> **5**
- GOAL couch, outlined: a wide upholstered chair that two people could just share -> **2**
- GOAL couch, outlined: an upholstered backrest seen over a table edge, the seat width hidden -> **3**
- GOAL couch, outlined: a single armchair, whole but small and across the room -> **4**
- GOAL chair, outlined: a flat padded weight bench, whole, close, clearly no backrest -> **5**
- GOAL chair, outlined: an adjustable bench with its back raised, seen from behind -> **2** or **3**
- GOAL tv, outlined: a framed picture whose landscape is clearly visible -> **5**; a dark framed rectangle far away -> **3**
- GOAL bed, outlined: stairs, or a bare wall -> **5**

## Output

One TSV line per image:
`id<TAB>visible<TAB>size<TAB>quality<TAB>features<TAB>rating<TAB>reason`
where features = `feature:VERDICT;...` for the GOAL's defining features, and reason is at most 12 words about THIS
image (not about the category pair).
