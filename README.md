# Revision risk

Code and data for [Question Selection and Answer Scoring Shape Revision Risk in Recurrent Language Models](https://doi.org/10.3390/app16199857), by Ruian Lei, Yazhou Ren and Zenglin Xu (Applied Sciences, 2026).

[Huginn](https://huggingface.co/tomg-group-umd/huginn-0125) and [Ouro](https://huggingface.co/ByteDance/Ouro-2.6B) are language models that run the same layers several times before they answer. You can stop them early to save computation, but the answer might have changed with another pass. Revision risk is the share of early answers that change at a later pass, even if they change back. In our main comparison, we answered half of the questions early. Picking the ones where the best choice had a clear lead cut this risk at least in half compared with picking at random, as long as the lead and the answer came from the same score.

![Ouro's scores for one question at each pass, and the revision risk over 600 questions](paper/overview.png)

The question on the left is from CommonsenseQA. Answer choices differ in length, so it is common to divide the log-likelihood of each choice by its number of tokens (the token score) or its number of bytes (the byte score). After two of Ouro's four passes, *boredom* is far ahead by the token score, and the question looks safe to answer early. By the byte score, which favors the longer word here, *inspiration* is slightly ahead until *boredom* overtakes it at the next pass. If the token score picks the question and the byte score gives the answer, we answer *inspiration* one pass too soon.

The right side covers 600 questions, 200 from each of three benchmarks. We ran all four passes on every question and checked what happens if Ouro answers 100 of each 200 early, the ones where the best choice is furthest ahead of the second best. When one score picks the questions and gives the answers, 13% to 14% of the early answers change later. When the two scores are mixed it is 20% to 26%, and when chance picks the questions it is 27% to 28%.

Mixing is easy to do without noticing. The benchmark decides how answers are scored, while a model may have its own stopping signal, like Ouro's learned exit gate, which does not use this score. Comparisons can also miss the problem. If each score picks questions for its own answers, the token score looks as good as the byte score (13.00% and 13.67%). With byte answers for both, it is little better than chance (25.67% against 28.33%). So when you compare ways to pick questions, always score the answers the way your benchmark does.

Accuracy changed little. On an earlier set of 600 questions, the paper found no clear difference between mixing the scores and using one for both (Section 3.5). On the 600 questions above, accuracy was 1.33 points lower with mixing (95% interval 0 to 2.33, averaged over the two ways to mix, with the other half answered after the last pass). This last estimate is not in the paper.

## Quick start

```bash
git clone https://github.com/ryannL057/revision-risk.git
cd revision-risk
pip install -r requirements.txt
python reproduce.py
```

The scores of both models are in `data/`, so this needs no GPU and takes about a second:

```text
Revision risk (%) when half of the questions are answered early

answers      questions              Huginn,              Ouro,              Ouro,
from         picked by    earlier questions  earlier questions      new questions

byte score   byte score                2.33              13.33              13.67
token score  token score               2.00              10.33              13.00

byte score   token score              11.67              23.33              25.67
token score  byte score               12.67              22.33              19.67

byte score   chance                   14.17              29.50              28.33
token score  chance                   14.17              26.83              26.50
```

Each column covers 200 questions from each of ARC-Challenge, CommonsenseQA and OpenBookQA. Huginn answers early after pass 16 of 128, Ouro after pass 2 of 4. The new questions were not used earlier in the study, but we decided on this table after their scores were in, so read it as descriptive. Table 3 of the paper lists the planned tests.

`python reproduce.py --full` writes Tables 4 to 7 and Figures 1 to 3 to `output/` in about 15 seconds and checks 1,451 numbers against the paper's results. One count differs because the paper has it wrong. [`paper/errata.md`](paper/errata.md) lists it with three other corrections. The main results stay the same.

## Use it on your own model

[`revision_risk.py`](revision_risk.py) is a single file that needs only NumPy, so you can copy it into your project. Give it the summed log-likelihood of every choice after every pass, or at every exit layer, and the lengths of the choices. If a question has fewer choices, give the missing ones length 0.

```python
import numpy as np
from revision_risk import crossed_risks, normalize

data = np.load("data/ouro-new-questions.npz")
total = data["sum"][0]  # ARC-Challenge: 200 questions x 4 passes x 5 choices
by_byte = normalize(total, data["byte_length"][0])
by_token = normalize(total, data["token_length"][0])

print(100 * crossed_risks([by_byte, by_token], anchor=2))
# [[15. 22.]
#  [20. 15.]]
```

The rows take the answers from the byte score and from the token score. The columns pick the questions by the byte score and by the token score. `anchor` is the pass of the early answer, counted from 1. To compare the early answer with the last one only, add `final_only=True`.

You can also let a stopping signal of your own pick the questions. This is Ouro's learned exit gate, read on the question before any choice is scored, with answers from the byte score:

```python
from revision_risk import release, revised, risk

gate = data["exit_gate_cumulative"][0][:, 1]  # its value at pass 2
print(100 * risk(revised(by_byte, anchor=2), release(gate)))
# 20.0
```

So 20% of these early answers change later, against 15% when the byte score picks the questions. `release` picks the half with the highest values, so negate a signal that is low when the model should stop. For bootstrap intervals, see the docstring of `crossed_risks`.

Our lengths include the space before each choice. [lm-evaluation-harness](https://github.com/EleutherAI/lm-evaluation-harness) leaves it out when it divides by characters (`acc_norm`) or bytes (`acc_bytes`). If the byte lengths leave it out too, the risks in the table move by at most 2.83 points.

## Run the models

`score.py` runs Ouro-2.6B or Huginn on the three benchmarks and saves the score of every choice after every pass. The prompt is `Question: ...` and `Answer:` on the next line, without examples, and each choice is scored as its continuation. Install a [PyTorch build](https://pytorch.org/get-started/locally/) that fits your GPU first.

```bash
pip install -r requirements-model.txt
python score.py --model ouro --task arc --questions 20 --output output/ouro-arc.npz
python revision_risk.py output/ouro-arc.npz --anchor 2
```

On an RTX 4090, either model scores these 20 questions in less than a minute. GPU memory peaks at about 6 GB for Ouro and 8 GB for Huginn. The first run also downloads the model, 5 GB for Ouro and 16 GB for Huginn.

We recomputed every score in `data/` on that GPU with PyTorch 2.10 and got the same values to the last stored digit. Expect small differences in other setups, because the models run in 16-bit precision.

## Files

- `revision_risk.py`: the method
- `score.py`: runs Ouro and Huginn
- `reproduce.py`, `analysis/`: the paper's tables and figures
- `data/`: scores, lengths and exit signals, [described here](data/README.md)
- `paper/`: the figure above, the corrections, and the paper's results as exported by the original analysis
- `tests/`: small cases checked by hand (`pip install pytest`, then `python -m pytest`)

The supplementary analyses and protocols are in Supplementary Data S1 on the [journal page](https://www.mdpi.com/2076-3417/16/19/9857).

## Citation

```bibtex
@article{lei2026revisionrisk,
  title   = {Question Selection and Answer Scoring Shape Revision Risk in Recurrent Language Models},
  author  = {Lei, Ruian and Ren, Yazhou and Xu, Zenglin},
  journal = {Applied Sciences},
  volume  = {16},
  number  = {19},
  pages   = {9857},
  year    = {2026},
  doi     = {10.3390/app16199857}
}
```

## License

The code is under the [MIT license](LICENSE). Everything in `data/` and `paper/` is under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/), except for the benchmark questions, answer keys and row numbers. They keep the licenses of their datasets, [listed here](data/README.md#which-questions). Many thanks to the authors of Huginn and Ouro, and to those of [ARC](https://huggingface.co/datasets/allenai/ai2_arc), [CommonsenseQA](https://huggingface.co/datasets/tau/commonsense_qa) and [OpenBookQA](https://huggingface.co/datasets/allenai/openbookqa), whose questions we use.
