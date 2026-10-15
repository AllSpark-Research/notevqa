# IVR-12 Scorer

12-dimensional rubric for scoring **interleaved** (text + image) answers, from
*NoteVQA* §IVR-12.

- **Content (C, 5 dims, weight 0.5):** intent, accuracy, source_fidelity,
  completeness, neutrality_safety
- **Presentation (P, 3 dims, weight 0.2):** reading_experience, formatting,
  conciseness
- **Image (I, 4 dims, weight 0.3):** relevance, necessity_position, quality,
  non_redundancy
- **Gates (3 × PASS/FAIL):** timeliness, safety_redlines, refusal_correctness

`IVR = 0.5·mean(C) + 0.2·mean(P) + 0.3·mean(I)`, zeroed when any gate fails.
Image dimensions and gates use a multimodal judge; content/presentation are
text-only.

## Usage

```bash
# Judge endpoint (OpenAI-compatible); defaults to http://localhost:21234
export JUDGE_BASE_URL=http://localhost:8000/v1
export JUDGE_MODEL=your-multimodal-judge

python ivr12_score.py --source gold   # score human-audited references
python ivr12_score.py --help          # full argument list
```
