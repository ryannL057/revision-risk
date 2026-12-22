# Corrections to the paper

We found these while preparing the code. This page is our own note and not a correction issued by the journal. The main results stay the same.

## Section 3.3: character and byte lengths

The paper says that the character and byte lengths of the scored choices are the same in all three cohorts. Nine choices in four ARC questions contain a degree sign, which takes two bytes. The risks in Table 6 are the same with character and with byte lengths. The caption of Figure 2 repeats the statement, and the corners of its byte grids still agree with Table 6.

## Section 3.3: Huginn's default exit thresholds

The paper says that Huginn's default thresholds released at most 2 questions per task at step 16, so that only release by quota can be compared. Counting the questions that meet each threshold at step 16, this holds for five of the six exit criteria. The sixth, argmax stability, asks that the most likely next token has not changed for 5 steps in a row, and 334 of the 600 questions meet it. So this criterion can be compared at its own threshold as well. Averaged over the three tasks, like the other risks in the paper, the revision risk of these questions is 13.11%. If the byte margin picks as many questions in each task, the risk is 3.32%. This agrees with Table 7, where Huginn's own signals carry more risk than the byte margin.

## Section 3.6: cases with equal token counts

The paper says that in 310 of the 1,800 cases all choices have the same number of tokens. The correct count is 332. The original check compared lengths recovered from rounded scores and missed 22 Huginn questions.

## Section 3.6: ties in the two-point test

The paper says that the two-point test certifies 910 cases. The test asks for one choice strictly ahead of the others, and in three Huginn questions from OpenBookQA two choices tie for first. That leaves 907 cases, or 48.7% to 53.3% per cohort. In 266 of them, not 267, the winner still changes between token and character means. All choices of the three tied questions are one token long, so no exponent changes their answers either.

`python reproduce.py --full` writes the numbers behind the last three corrections to `output/tables.md`.
