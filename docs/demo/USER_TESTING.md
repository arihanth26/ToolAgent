# Demo readiness and user testing

## Before the demo is shown to anyone

- The site deploys from `main` only (`.github/workflows/pages.yml`). Merging this branch publishes it.
- The site runs no model. It shows recorded GPU outputs and an in-browser rule-based sandbox, and says so.
- Read the [benchmark audit](../../reports/evaluation/AUDIT.md) first. Quote the base comparison without the
  keyword-graded cases.
- Open the site once on a phone and once on a laptop. Check that every tab loads and no table is cut off.

## User test (about 10 minutes per person, 3 to 5 people)

Pick a mix: one or two engineers, one person who hires or interviews, one person outside software.

Say only: "This is a project of mine. Please look around and say what you are thinking." Do not explain it.

| # | Task | What it tests | Passes if |
|---|---|---|---|
| 1 | After 30 seconds: "What does this project do?" | Clarity of the first screen | They say it is an agent that calls tools for engineering tasks |
| 2 | "Is what you see a live model?" | Honesty of labelling | They say no, or find the label that says so |
| 3 | "Which model is best, and by how much?" | Results readability | They find the final table and name SFT + GRPO |
| 4 | "Show me one thing the agent got wrong." | Failure visibility | They reach a failed case unaided |
| 5 | "How was this kept from fooling itself?" | Evaluation rigour | They find the protocol or the audit |

Then ask: "What would you remove?" and "What did you expect that was missing?"

## Record

| Person (role, not name) | Task 1 | 2 | 3 | 4 | 5 | Where they got stuck | Their words |
|---|---|---|---|---|---|---|---|
| | | | | | | | |

Fix anything that two or more people stumble on. Do not report this as user research beyond the number of people asked.
