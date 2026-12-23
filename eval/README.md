# Evals

Latest scores: [RESULTS.md](RESULTS.md). Raw outputs, including every generated question: `results/`.

| Eval | What it checks | Test data | Scored by |
|---|---|---|---|
| Retrieval | Is the right passage in the top 1, 3 or 6? | 38 questions with known evidence, `golden.json` | Code |
| Context | Do the top 3 passages answer the question? | 44 of the textbook's own exercises, `textbook_questions.json` | Gemini, not told which system it is grading |
| Decline | Does it refuse topics the book does not cover? | 24 covered and 24 uncovered topics, half of them held out, `topics.json` | Code |
| Quizzes | Are quotes real, answers right and questions clear? | One 6-question quiz per chapter | Code for quotes, a separate review for the rest |
| Planted answers | Does the checker notice a wrong answer key? | The same quizzes, with a wrong option marked as the answer | Code |

The exercises are a fairer test than `golden.json`, which was written while building this project: the
textbook's authors wrote them, and the app does not index them. Exercises that need a diagram, a table
or only arithmetic were left out, and lists were cut to one item.

## Run them

```bash
python -m eval.retrieval_eval   # no API key, a minute or two
python -m eval.llm_eval         # needs GOOGLE_API_KEY, about 20 minutes on the free tier
python -m eval.report           # rewrites RESULTS.md
```

`llm_eval` saves as it goes, so run it again to resume. `--fresh` starts over. The free tier allows only
20 requests a day on the main model, so the published run used the light model for everything
(`GEMINI_MODEL=gemini-flash-lite-latest`), called through Gemini's OpenAI-compatible endpoint.

The before-and-after table for off-topic requests comes from a one-off side-by-side run on
`gemini-3.1-flash-lite`, saved in `results/decline_compare.json`. `llm_eval decline` tests only the
current code.

If you make new quizzes, `results/review.json` no longer matches them: review the new ones or delete it.
