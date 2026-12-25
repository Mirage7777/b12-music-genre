# Does a Frozen Language Model Improve Music Genre Classification?

Yufang Li · Natural Language Processing, Fall 2026 · CUHK-Shenzhen · [Project B12](https://nlp-course-cuhksz.github.io/final-project.html)

For a fixed set of eight genres, is running a language model worth the cost once we have a frozen music encoder? With the same six segment vectors per track and similar trainable parameter counts, Qwen cross-attention trails learned pooling by 0.23 macro-F1 points on MERT and leads by 0.73 on MAEST. The MAEST difference has a paired 97.5% artist interval of [−0.79, +2.77]. The same test artists appeared in the later MAEST comparison, so an independent sample is needed.

## 1. Rebuild the results offline

Extract this directory and run the commands from the directory containing this README. The first command uses the standard library only. It verifies the split, recomputes scores from saved predictions and checks validation epoch selection against the histories. Use a normal Python interpreter with assertions enabled.

```sh
python reproduce.py
```

For the paired bootstrap and figures use a separate analysis environment. The verified setup used Python 3.13.5 on Windows. The eight editable SVGs and eight PDFs are generated in the sibling directory `../Figures`. Arial was used for the paper. DejaVu Sans is the fallback.

```sh
python -m pip install -r requirements.txt
python reproduce.py --bootstrap
python draw.py
```

Test macro-F1 and accuracy are on a 0–100 scale. The mean and sample standard deviation are across five separately scored seeds. Rounding occurs after aggregation. Accuracy at a half hundredth is rounded up in the PDF.

| Encoder | Head | Validation F1 | Test F1 ± SD | Test accuracy | Mean training seconds |
| --- | --- | ---: | ---: | ---: | ---: |
| MERT | E5b, learned pooling | 61.71 | 56.83 ± 1.04 | 57.25 | 12.8 |
| MERT | C2, soft prompt | 62.15 | 54.62 ± 2.34 | 55.13 | 572.5 |
| MERT | D2, cross-attention | 61.50 | 56.60 ± 1.48 | 57.13 | 600.0 |
| MAEST | E5b | 62.86 | 58.52 ± 0.32 | 58.73 | 11.7 |
| MAEST | C2 | 62.94 | 57.97 ± 1.24 | 58.00 | 425.5 |
| MAEST | D2 | 62.95 | 59.25 ± 0.20 | 59.50 | 464.7 |

For the compressed-input comparison, use seed 17 for all four arms. B reads numbers as decimal text and scores 22.55474. Soft prompt C scores 34.57801. Cross-attention D scores 39.02085. Direct MLP A scores 38.57403. B trained only once at each size. The 16.47-point D–B gain includes a change in trainable capacity. Both D and A correctly classify 314 of the same 800 tracks. The five-seed A and D averages are 39.45 and 38.74.

## 2. Recreate predictions from audio and the 46 supplied heads

This route uses a CUDA GPU with bfloat16 support. The reference run used one GeForce RTX 5060 Ti, Python 3.12.16, PyTorch 2.11.0+cu128 and Transformers 4.48.3. Use a separate environment from the analysis tools. The model acquisition script requires internet access. The inference scripts use verified local weights.

```sh
python -m pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-gpu.txt
python base_models.py
```

Obtain [FMA-small and its official metadata](https://github.com/mdeff/fma#data). Unpack the audio archive so `fma_small/000/000002.mp3` is an example path. Another root can be passed to `--audio`. Only the 800 specified test files are read by the next three commands.

```sh
python extract.py --audio fma_small --split test
python replay.py
python replay_original.py --audio fma_small
```

The first command writes `features/MAEST_test.npz` and `features/MERT_test.npz`. The second writes `replayed.csv` and compares 24,000 individual labels against `data/test.csv`. The third extracts MERT block 12, applies the supplied training-only PCA transform and checks 12,800 labels against `data/original_test.csv`. Pass no `--audio` on later runs of `replay_original.py` to reuse its verified local cache. The full and compressed protocols have different arm names.

- `heads.py` contains the exact Chinese instruction, option order, numeric serialization, task vectors, input projection, low-rank gated attention and segment pooling. See `QUESTION`, `QwenMusicHead`, `MusicCrossAttention` and `SegmentPool`.
- `maest.py` implements the MAEST front end and seven attention blocks. `extract.py` keeps the 279-patch mean and applies a fixed training RMS ratio of 0.13233102078427114. The MERT path uses the mean over valid frames from block 6. It masks padding.
- `model_files.json` pins the three revisions and hashes every required model file. The MERT loader uses the verified local model implementation. Use the exact audio archive, PCM decoder, GPU and kernels for a bitwise replay. The MERT experiment used cuDNN TF32 convolutions. The MAEST experiment disabled them. A precision change can flip close decisions after bfloat16 projection. The MERT checkpoint does not require the optional CQT path.
- `weights/manifest.csv` records the chosen epoch, seed, parameter count and SHA-256 of each compact state. Loading uses `weights_only=True`. No optimizer state or base-model weights are bundled.

| Frozen model | Revision |
| --- | --- |
| [Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) | `7ae557604adf67be50417f59c2c2f167def9a775` |
| [MERT-v1-95M](https://huggingface.co/m-a-p/MERT-v1-95M) | `12af15fef9d0ac838c3f475bfbbf26d2060dd4f5` |
| [discogs-maest-5s-pw-129e](https://huggingface.co/mtg-upf/discogs-maest-5s-pw-129e) | `0d6285c11f212ae2501eac8ab3428f6edcb67ad5` |

## 3. Optional training of a matched-input head

```sh
python extract.py --audio fma_small --split training
python extract.py --audio fma_small --split validation
python train.py --encoder MERT --head E5b --seed 17
```

The training entry point accepts `MERT` or `MAEST`, head `E5b`, `C2` or `D2` and seed 17, 42, 73, 101 or 137. It writes new runs to `refitted/`. The supplied reference weights are untouched. Training uses the same input order, batches of 32 in groups of eight, ten epochs at most, validation macro-F1, patience three and the earliest best epoch. Training time excludes encoder extraction and validation. Only the full-feature heads have this refitting entry point. The compressed experiment and auxiliary probes provide checkpoints or prediction-level verification as indicated below.

## 4. Test text retention

Download the official [ARC-Easy test Parquet](https://huggingface.co/datasets/allenai/ai2_arc/resolve/main/ARC-Easy/test-00000-of-00001.parquet) to `arc.parquet`. Run the first line with the analysis dependencies. Run the second line with the GPU environment prepared in section 2.

```sh
python prepare_arc.py arc.parquet questions.json
python retention.py --questions questions.json --out arc_run --batch 48
```

The converter checks the input file hash and retains 2,268 of 2,376 questions whose choices are ordered A, B, C, D. No music or audio adapter is active. The experiment isolates the eight learned task vectors by placing them before the text-only question. Compare `arc_run/predictions.csv` with `data/arc.csv`. Base and bypass agree on every item and get 1,521 right (67.06%). The MAEST Cross prefix averages 58.80%. This tests a prompt intervention on one multiple-choice dataset. Bypass is an identity check on a frozen model.

## 5. Map claims to evidence

| Claim | Files under `data/` | Procedure |
| --- | --- | --- |
| Artist-disjoint split | `split.csv` and `exclusions.csv` | Official FMA-small train/validation/test, six failed decodes and nine training duplicates removed. Check track, artist, MP3 and PCM hashes. Retain the three duplicate test pairs in the main result. `keep_unique` selects a sensitivity analysis. |
| Table 1 and Figure 1 | `test.csv`, `validation.csv`, `history.csv`, `timing.csv`, `gaps.csv` | Each bootstrap draw samples 202 whole artists with replacement, paired across the six models and five seeds. Recompute macro-F1 per seed, average then subtract. Use NumPy RNG 17 and 100,000 draws. The 1.25th and 98.75th percentiles cover two comparisons per encoder under Bonferroni adjustment. The joint-seed intervals are supplementary stored estimates. |
| Figure 2 | `../heads.py` and `../maest.py` | E5b has width 159, C2 has width 71 and D2 has rank 35 after block 23 of 24. Only the two language paths have the eight learned task vectors. |
| Figure 3 and original inputs | `original_validation.csv`, `original_runs.csv`, `original_test.csv`, `transform.npz`, `windows.csv` | Nested subsets of 640, 1,920 and 6,385 training tracks. Refit the original preprocessing per subset. The saved transform is for full training data. Duration tags T1–T5 denote 1, 2.5, 5, 10 and 30 seconds. |
| Other comparisons | `mean_test.csv`, `linear.csv`, `layers.csv`, `positions.csv` | Mean pooling and the MERT probe, layer and injection-depth controls. P0–P3 denote blocks 23, 21, 19 and 13. |
| Figure 4 and examples | `test.csv` | Omit one artist at a time. Artist 3222 is Garmisch and 77 is Big Blood. FMA 010250 and 012061 were chosen after viewing predictions. |
| Answer mapping | `remapping.csv`, `mapping_gaps.csv` | P is released Qwen, R1001–R1003 are frozen random initializations. Decode each letter using its circular shift k from 0 to 7. Use validation only. |
| Transfer | `transfer.csv`, `transfer_gaps.csv` | Keep eight output labels. Average F1 over true labels present in each panel. Jamendo has six genres and 200 different artists per genre. GTZAN has Hip-Hop, Pop and Rock with 55, 83 and 100 tracks. MagnaTagATune has 100 Electronic, 99 Folk, 100 Pop and 100 Rock clips. No cross-panel average. |
| Table 2 | `arc.csv`, `arc_protocol.json` | Original per-question answer letters, prefix tensor digests and environment. |

Genre IDs 0–7 correspond to A–H in this order. Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop and Rock. The evaluation script uses an F1 of zero for an undefined class score. Timing, probe selection and supplemental interval endpoints come from the supplied logs. The auxiliary transfer, window and remapping studies are reproduced from stored predictions.

## Attribution and scope

FMA metadata and IDs derive from [Defferrard et al.](https://github.com/mdeff/fma). The tracks retain their individual licenses. The code package contains no songs, lyrics or ARC question text. The question identifiers and answer keys come from [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc) under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). The derived answer table retains that license. Consult the [Jamendo](https://github.com/MTG/mtg-jamendo-dataset), [GTZAN](https://marsyas.info/downloads/datasets.html) and [MagnaTagATune](https://mirg.city.ac.uk/codeapps/the-magnatagatune-dataset) sources and the original model cards for their own terms. See the companion report for references, limitations and the student contribution.

**Generative AI use.** OpenAI Codex helped prepare data, implement the methods and run experiments.
