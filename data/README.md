# Data

Each file holds one cohort of 600 questions. The first axis of every array is the task, in the order ARC-Challenge, CommonsenseQA, OpenBookQA, with 200 questions per task.

| File | Model | Passes | Questions |
| --- | --- | --- | --- |
| `huginn.npz` | Huginn, `tomg-group-umd/huginn-0125` | 128 | earlier questions |
| `ouro.npz` | Ouro, `ByteDance/Ouro-2.6B` | 4 | the same questions as `huginn.npz` |
| `ouro-new-questions.npz` | Ouro, `ByteDance/Ouro-2.6B` | 4 | questions not used earlier in the study |

For example, the accuracy after each pass, with answers from the byte score:

```python
import numpy as np
from revision_risk import normalize

data = np.load("data/ouro-new-questions.npz")
scores = normalize(data["sum"], data["byte_length"])  # tasks x questions x passes x choices
correct = scores.argmax(axis=-1) == data["gold"][..., None]
print(100 * correct.mean(axis=(0, 1)).round(3))
# [38.7 46.8 54.3 57.2]
```

## Scores

| Field | Shape | Meaning |
| --- | --- | --- |
| `sum` | 3 x 200 x passes x 5 | Summed log-likelihood of each choice, `-inf` where a question has fewer choices |
| `token_length`, `byte_length`, `character_length` | 3 x 200 x 5 | Length of each choice including its leading space, 0 where there is none |
| `gold` | 3 x 200 | Index of the correct choice |
| `n_choices` | 3 x 200 | Number of choices |
| `source_index` | 3 x 200 | Row of the question in the Hugging Face split |
| `tasks`, `split` | 3 | Task names and the splits they come from |

Bytes and characters differ only for nine choices in four ARC questions, which contain a degree sign. Huginn's scores are stored in single precision.

## Exit signals

These are the models' own signals for stopping, read on the question prompt before any choice is scored. `release` in `revision_risk.py` takes the highest values first, so negate the signals that stop when low.

| Field | Shape | Meaning | Stops when |
| --- | --- | --- | --- |
| `exit_kl`, `exit_minp_kl` | 3 x 200 x 128 | KL divergence between the next-token distributions of this pass and the one before, and its min-p variant (Huginn) | low |
| `exit_latent_change`, `exit_cosine_distance` | 3 x 200 x 128 | Relative change of the hidden state since the pass before, and the cosine distance between the two (Huginn) | low |
| `exit_entropy_change` | 3 x 200 x 128 | Change in the entropy of the next token since the pass before (Huginn) | low |
| `exit_argmax_run` | 3 x 200 x 128 | For how many passes in a row the most likely next token has not changed (Huginn) | high |
| `exit_gate_instantaneous` | 3 x 200 x 4 | Learned probability of stopping at this pass if not before, at the last prompt token (Ouro) | high |
| `exit_gate_cumulative` | 3 x 200 x 4 | Probability of having stopped by this pass, at the last prompt token (Ouro) | high |
| `exit_gate_prompt_mean` | 3 x 200 x 4 | The cumulative probability averaged over the prompt (Ouro) | high |
| `exit_hidden_displacement` | 3 x 200 x 4 | Relative change of the hidden state since the pass before, at the last prompt token (Ouro) | low |

Huginn's signals follow the exit criteria in its released code. At pass 1 its KL and entropy signals compare with the starting values in that code. The signals that measure a change of the hidden state are NaN at pass 1. Ouro has to stop at pass 4, so its two cumulative probabilities are 1 there, up to rounding. The instantaneous one still holds the gate's own output.

## Which questions

The questions have two to five choices and a lettered answer key, and are counted in the order of the split after that filter. `score.py` fixes the dataset versions.

| Task | Earlier questions | New questions |
| --- | --- | --- |
| ARC-Challenge | test, 256 to 455 | test, 456 to 655 |
| CommonsenseQA | validation, 256 to 455 | validation, 456 to 655 |
| OpenBookQA | test, 256 to 455 | validation, 0 to 199 |

So `score.py --start 256` starts with the earlier questions. To see a question's text, look up its `source_index` in the original dataset. The question in the figure of the main README, for example, is row 518 of the CommonsenseQA validation split. The datasets are [ARC](https://huggingface.co/datasets/allenai/ai2_arc) (CC BY-SA 4.0), [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) (MIT) and [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa) (no license stated there, Apache 2.0 in the [authors' repository](https://github.com/allenai/OpenBookQA)).

## Source and license

The scores and Huginn's exit signals come from Supplementary Data S1 of the paper, rearranged into one file per cohort. Ouro's exit signals are published here for the first time. The gate values in S1 belong to a different prompt that lists the choices by letter.

`score.py` computes the scores only. The scripts that collected the exit signals are in S1, `lm_orbit_readout.py` for Huginn and `collect_ouro_gates.py` for Ouro.

The scores, lengths and exit signals are under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The answer keys and row numbers come from the three datasets and stay under the licenses listed above. Please cite the paper if you use the data.
