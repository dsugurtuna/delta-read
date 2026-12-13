# Pairing CT reconstructions in RIDER Lung CT

This small research tool distinguishes a change of reconstruction kernel within a scan from a repeat scan under the same kernel. It produces an explicit list of series UIDs before model inference. It does not train a model, send data anywhere or silently pick two tied series.

## Reproduce the result

```sh
python3 -m unittest -v
python3 rider_pairs.py
```

The offline replay uses Python 3.9+ and its standard library. See [replay.json](replay.json) for the expected output. One optional command reads a previous Colab cache with SimpleITK and NumPy installed.

```sh
python3 check_cache.py /content/data/rider_cache
```

That command uses each folder's actual SeriesInstanceUID, checks the expected file count and hashes the decoded 3D arrays in GDCM order before resampling. It flags changes from the replay. It aborts on missing, ambiguous or unreviewed series. An identical hash flags identical decoded arrays. It does not establish that DICOM files or all tags match. The original Colab cache was unavailable during development. Cache discovery was tested with a stand-in reader.

## What the public records show

The previous rule retained CT series with at least 120 images and took the two largest per patient. Across the 32 patients, 15 have multiple possible unordered pairs under this rule. Keeping only series released in 2024 leaves 8 such cases. Under either filter, three patients have different recorded study dates for every possible top pair. De-identified dates cannot establish a true biological interval.

The five-patient replay uses the order returned by NBIA at inspection. The historical cache did not log its UIDs in the report. Two same-kernel pairs appear in reverse time order. One pair crosses dates. Two cross releases, including a possible reissue with matching geometry. None of the historical model outputs is assigned retrospectively to a new series.

**Four of the five patients** contribute candidate repeat comparisons for each kernel. Only two also pass the within-scan geometry screen at both time points. A pair is a candidate until all slices, orientation, positioning, reconstruction settings, masks and pixel provenance have been checked.

| Public ID suffix | First STANDARD / LUNG | Second STANDARD / LUNG | Recorded interval | Within-scan kernel screen |
|---|---|---|---|---|
| 4940 | withheld | withheld | multiple dates and times | ambiguous |
| 6081 | 100 / 101 | 104 / 105 | 774 s | incompatible geometry |
| 4383 | 4 / 100 | 8 / 103 | 396 s | passes twice |
| 6276 | 4 / 100 | 8 / 103 | 500 s | incompatible geometry |
| 1628 | 4 / 5 | 4 / 5 | 348 s | passes twice, across two studies |

For example, [the 4383 study in IDC](https://viewer.imaging.datacommons.cancer.gov/v3/viewer/?StudyInstanceUIDs=1.3.6.1.4.1.14519.5.2.1.329008391748373066253974040348317383116) contains two acquisition times in one study. For 1628, repeated series numbers describe distinct acquisitions in different studies. The full UIDs in the manifest resolve both cases.

## Use with measurements

Supply a JSON object mapping each candidate SeriesInstanceUID to its nonnegative predicted volume in mL for one fixed pipeline. Use a separate file for each model.

```sh
python3 rider_pairs.py --volumes predictions.json
```

Each contrast is the volume at `to_uid` minus the volume at `from_uid`. Repeat contrasts are later minus earlier. Kernel contrasts are LUNG minus STANDARD. The interaction measures how much the apparent change over time depends on the kernel. It equals the second kernel contrast minus the first. A constant kernel offset can coexist with a zero interaction. The test volumes are synthetic and carry no model results.

## Evidence and scope

* [TCIA v3 digest](https://www.cancerimagingarchive.net/wp-content/uploads/RIDER-Lung-CT_v3_20240625-nbia-digest.xlsx), SHA-256 `6f3ccc78ce06e28e8dcb60c27b5f46d8dd5f6fa3e12e2834150ee4ac09944f0b`. The reduced inventory retains all 561 CT series from 936 rows. SEG series were excluded. The release field is the year of Date Released. UID prefixes do not determine eligibility.
* The selection file records a replay of the five public NBIA getSeries calls, filtered by CT modality and ranked by descending ImageCount with ties preserved. Rows were inspected on 2026-12-13. Response order can change.
* The pilot includes 25 selected series. UID, study, release, count and number were cross-checked with the digest. DICOM tags were transcribed from the IDC OHIF Tag Browser, instance 1. Spacing is stored once because the two in-plane values matched. Acquisition date and time were unavailable for the two older instances. Open each study by substituting its StudyInstanceUID into the IDC link above. Select the CT series and verify SeriesInstanceUID in the DICOM Tag Browser. These are first-instance observations. A full-stack check is still required.
* This is a conservative screen for the supplied data. It requires two acquisition timestamps on one recorded day within 900 seconds, both kernels at 1.25 mm, and one series per cell from the 2024 release. Kernel contrasts additionally require the same study, acquisition timestamp, count, first position, in-plane spacing and reconstruction diameter. Repeat comparisons flag pixel-spacing changes. The 32-person inventory contains fewer fields than the five-person pilot and cannot serve as a validated pairing list.

## Attribution

Zhao B, Schwartz LH, Kris MG, Riely GJ. Coffee-break lung CT collection with scan images reconstructed at multiple imaging parameters, version 3. The Cancer Imaging Archive. [Dataset DOI](https://doi.org/10.7937/k9/tcia.2015.u1x8a5nr) · [Collection](https://www.cancerimagingarchive.net/collection/rider-lung-ct/) · [Data descriptor](https://doi.org/10.1038/s41597-024-04085-3).

Public metadata excerpts were selected, reformatted and annotated under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). DICOM tags were viewed through the [NCI Imaging Data Commons](https://portal.imaging.datacommons.cancer.gov/). No medical images, model weights or raw predictions are distributed. This is an independent research prototype.
