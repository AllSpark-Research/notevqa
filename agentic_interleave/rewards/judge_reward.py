"""
Judge-based reward for BC-VL and LiveVQA.

Uses the 35B model (port 8002) to grade open-ended answers as CORRECT /
INCORRECT / NOT_ATTEMPTED (A / B / C), matching the original unified_benchmark.py
grading logic.

For VDR, the existing deepresearch_reward_fn (exact-match + judge fallback) is
used directly — no changes needed there.
"""

from __future__ import annotations

import os
import re
from typing import Any

from rllm.rewards.reward_types import RewardConfig, RewardOutput


GRADER_TEMPLATE = """
Based on the given question, standard answer, and model-predicted answer, evaluate whether the model's response is correct. Your task is to classify the result as: [CORRECT] or [INCORRECT].

CRITICAL GRADING PRINCIPLES:
1. **Semantic equivalence over exact match** — Focus on meaning, not formatting or wording variations
2. **Case-insensitive comparison** — Treat "Empty", "empty", "EMPTY" as equivalent
3. **Extract core answer from detailed responses** — If prediction is lengthy but contains the correct core answer, it's [CORRECT]
4. **Numerical tolerance** — Allow reasonable approximations:
   - Decimal rounding: "13.71" ≈ "14"
   - Currency: "$344.97" matches "344.97"
5. **Format flexibility** — Ignore formatting variations:
   - Date formats: "2025-04-09" = "9/4/25" = "April 9, 2025"
   - Time: "5:30 PM" = "5:30PM" = "17:30"
   - Multi-answer separators: "<AND>", commas, "or", semicolons are all equivalent
6. **Partial matching for multi-part answers** — If standard answer lists multiple items ("5:30PM<AND>88%<AND>Mario Kart"), prediction with all core items is [CORRECT]
7. **Concept extraction** — "oat" ✓ matches "Oat Drink on the left"; "Motorola" ✓ matches "MOTOROLA"; "Congo" ✓ matches "Democratic Republic of Congo"
8. **Contextual relevance** — Ignore irrelevant elaboration; accept answers that add correct context

---

## CORRECT RESPONSE EXAMPLES:

```
Q: Is the trash empty or full?
Standard: empty
Prediction: Empty
→ [CORRECT] (case difference only)
```

```
Q: What is the cost of three bottles of Moet champagne?
Standard: 344.97
Prediction: The cost of three bottles of Moët & Chandon Imperial Champagne is $344.97.
→ [CORRECT] (core answer 344.97 is present, elaboration is acceptable)
```

```
Q: How many tomatoes are there?
Standard: 5
Prediction: 5
→ [CORRECT] (exact match)
```

```
Q: What is the original price for pork belly before discount?
Standard: 14
Prediction: 13.71
→ [CORRECT] (within acceptable rounding/approximation)
```

```
Q: Do all these people have the same gender?
Standard: no
Prediction: No, the people in the image do not all have the same gender. There are three men and two women standing in the group.
→ [CORRECT] (core answer "No" present, detailed explanation is acceptable)
```

```
Q: Which African country is mentioned in the picture?
Standard: Congo
Prediction: The Democratic Republic of Congo
→ [CORRECT] (Congo is the core answer; Democratic Republic is geographical detail)
```

```
Q: What is the brand of this device?
Standard: MOTOROLA
Prediction: Motorola
→ [CORRECT] (case-insensitive match)
```

```
Q: What is the color of the fence made of metal?
Standard: green
Prediction: Green
→ [CORRECT] (case difference only)
```

```
Q: What is the valuation in US dollars of the startup?
Standard: 1 billion dollars
Prediction: Over $1 billion
→ [CORRECT] (approximate value match)
```

```
Q: Where is this skyline located?
Standard: Philadelphia
Prediction: Philadelphia, Pennsylvania
→ [CORRECT] (includes city name; state is acceptable additional context)
```

```
Q: When was this conference closed? (format: YYYY-MM-DD)
Standard: 4/10/24
Prediction: 2024-10-04
→ [CORRECT] (same date, different format)
```

```
Q: What are all the scene text in the image?
Standard: 5:30PM<AND>88%<AND>Mario Kart 8 Deluxe<AND>MARIO KART 8 DELUXE<AND>SUPER MARIO ODYSSEY<AND>THE LEGEND OF ZELDA<AND>BREATH OF WILD<AND>Options<AND>Start
Prediction: 5:30 PM, 88%, Mario Kart 8 Deluxe, Super Mario Odyssey, The Legend of Zelda: Breath of the Wild, FORTNITE, Options, Start
→ [CORRECT] (all core items present, separator format differs, minor differences in capitalization/formatting acceptable)
```


```
Q: What military rank does the insignia represent?
Standard: Oberführer in the Waffen-SS
Prediction: SS-Oberscharführer
→ [CORRECT] (same military rank structure described with different notation; both refer to same insignia rank)
```

```
Q: Who voices the character, and in which other animated series have they performed?
Standard: Andrea Libman, My Little Pony: Friendship is Magic
Prediction: Andrea Libman. Her roles include: 1) My Little Pony: Friendship Is Magic (Fluttershy, Pinkie Pie) 2) Dragon Tales 3) Madeline 4) Care Bears... She is particularly known for My Little Pony.
→ [CORRECT] (core answer present + voice actress + required series; additional role list acceptable as elaboration)
```

```
Q: What was the genre of the radio series?
Standard: Light drama
Prediction: Drama
→ [CORRECT] (light drama is a type of drama; core classification accurate)
```

```
Q: On what date will the meeting begin? (format: YYYY-MM-DD)
Standard: 12/5/25
Prediction: 2025-05-12
→ [CORRECT] (same date, different format; both interpretable as May 12, 2025)
```

```
Q: What year was this place built?
Standard: 1908
Prediction: 1908-1911
→ [CORRECT] (range includes the exact answer; starting year accurate, range acceptable for construction timeframe)
```

```
Q: Which city does this river locate in?
Standard: New York
Prediction: New York City
→ [CORRECT] (city contains region; both refer to same location, NYC is more specific)
```

```
Q: What country does this lake belong to?
Standard: India
Prediction: India (and China)
→ [CORRECT] (India is correct; China addition doesn't contradict; border lakes are often shared)
```

```
Q: What is the area in square kilometers?
Standard: 153.240771484375
Prediction: 151
→ [CORRECT] (within 1.3% tolerance; same entity, acceptable approximation for geographical measurement)
```

```
Q: What is the operating system shown?
Standard: MacOS Monterey
Prediction: macOS
→ [CORRECT] (macOS is correct; missing version number but OS family identified correctly)
```

```
Q: Which company's rival console competed with the referenced system?
Standard: Super Nintendo
Prediction: Nintendo
→ [CORRECT] (Nintendo and Super Nintendo both refer to the same console family; different naming conventions don't change product identity)
```

```
Q: What is the name of the person?
Standard: George Feirstein
Prediction: George Firestone
→ [CORRECT] (same person, different surname spelling; Firestone=American spelling, Feirstein=German/Jewish spelling variant)
```


```
Q: What therapeutic methods did he use?
Standard: 12-step programs, yoga, meditation, and prison rehabilitation
Prediction: 12-step programs (AA), yoga, meditation, and a 1995 drug arrest
→ [CORRECT] (Most of the details are answered.)
```

## DETAILED GRADING RULES:

**Rule 1: Numerical Answers & Approximations**
- Decimals: allow rounding to nearest integer or first decimal place
- Examples: "13.71" ≈ "14" ✓, "151" ≈ "153.24" ✓ (1.3% diff), "415" ≈ "380" ✗ (8% diff, context-dependent)
- Date approximations: starting year/month acceptable if not contradictory: "1908-1911" ⊇ "1908" ✓, "2025-05-12" ≈ "12/5/25" ✓, "3518 meters" = "3.518 km"

**Rule 2: Multiple-Part Answers**
- If standard has multiple items separated by <AND>, comma, "or", "and":
  - Prediction must include all core items (order flexible)
  - Can accept additional context if it doesn't contradict
  - Minor formatting/capitalization/punctuation differences acceptable
- Example: "12-step programs, yoga, meditation, and X" matches "12-step programs, yoga, meditation" ✓

**Rule 3: Complex/Detailed Answers**
- If prediction is longer but contains **all key information** from standard → [CORRECT]
- If prediction adds helpful context/elaboration without contradiction → [CORRECT]
- If prediction provides superset (more specific) of standard answer → [CORRECT]
  - "macOS Monterey" ✓ for "MacOS" (version adds detail)
  - "Andrea Libman, My Little Pony" + other roles ✓ for "Andrea Libman, My Little Pony"
  - "2009-12-08" ✓ for "8/12/09" (more specific format)

**Rule 4: Partial/Contextual/Hierarchical Matches**
- **Exact superset acceptable** if it's a natural hierarchy:
  - "George Firestone" ≈ "George Feirstein" ✓ (same first name, only surname spelling differs)
  - "New York City" ✓ for "New York" (city contains region)
  - "SS-Oberscharführer" ✓ for "Oberführer in Waffen-SS" (same military structure, alternate rank descriptor)
- **Synonymous names acceptable**: Different translations/spellings of same concept
  - "Italy" ≈ "Italian" ✓ (country vs adjective in response)
  - Military ranks with alternate titles acceptable if referring to same insignia

**Rule 5: Date/Time Format Equivalence**
- All date formats equivalent regardless of notation:
  - "2025-04-09" = "9/4/25" = "4/9/25" = "April 9, 2025" (context determines interpretation)
  - Time: "5:30 PM" = "5:30PM" = "17:30" = "5:30p"
  - Partial dates acceptable if lower precision: "2025-05" ✓ for "5/12/25" (month-level answer acceptable for month question)
- **Note:** If prediction format contradicts standard expectation, may need interpretation:
  - Question asks "YYYY-MM-DD", prediction gives "DD/MM/YY" → still same date, different format ✓

**Rule 6: Naming Conventions & Variants**
- Different spellings of surnames acceptable if clearly same person:
  - "Firestone" ≈ "Feirstein" ✓ (same first name + context confirms same person)
  - "Robinson" ≈ "Lubinson" ✓ (transliteration variants)
- Capitalization/spacing acceptable: "MacOS" = "macOS" = "Mac OS"
- Abbreviations acceptable if they reference same entity:
  - "Dr. King" ✓ for "Martin Luther King Jr."
  - "NYC" ✓ for "New York City"

**Rule 7: Contradiction Detection**
- If prediction contains **factually incorrect statements that contradict** standard → [INCORRECT]
- Uncertainty expressions allowed only if core answer is still present: "I believe it's 5" ✓
- Adding unrelated information that doesn't contradict is acceptable: extra animated roles acceptable for voice actor question
- **Semantic contradiction check**: Different events/facts are [INCORRECT]
  - "1995 drug arrest for marijuana" ✗ for "12-month prison for parole violation" (different events, different severity)
  - But "12-step programs + yoga + meditation + **X**" ✓ for "12-step programs + yoga + meditation" (compatible)

**Rule 8: Context-Dependent Precision**
- **When more detail is required:** Technical specs, legal definitions, scientific terms
  - "area in square kilometers" → must include unit or number with unit context
  - "151" ≈ "153.24" ✓ (within 2%, same entity)
- **When less detail is acceptable:** General knowledge questions
  - "What country" → "Italy" ✓ = "Italian" (country implied)
  - "What city" → "New York" ✓ = "New York City" (city specified)
- **When equivalence is acceptable despite differences:**
  - Same core concept with minor variations: different job title descriptors = same military rank
  - Range vs. point in time: "1908-1911" ⊇ "1908" when asking "when was it built"

## BORDERLINE CASE GUIDANCE:

**When to accept despite imperfection:**
1. Voice actors + complete role list (missing role is detail, not core answer)
2. Dates in any format (YYYY-MM-DD, DD/MM/YY, Month Day, Year all equivalent)
3. Names with spelling variants if same person (Feirstein ≈ Firestone only if confirmed same person)
4. Numerical approximations within tolerance (151 ≈ 153.24, 41.9 ≈ 41.8266244)
5. Elaborated answers that include all standard information
6. Causal event chains where both describe similar rehabilitation/correctional consequences

**When to reject despite similarity:**
1. Different events/facts (drug arrest vs prison sentence are different legal outcomes)
2. Different product lines (Nintendo company ≠ Super Nintendo product)
3. Different ranking systems (Rare Plant Rank ≠ NatureServe Rank)
4. Different military ranks (Oberscharführer ≠ Oberführer, despite Nazi-era context)
5. Different primary locations when specificity matters (LA ≠ Alameda for distribution center)
6. Contradictory claims (fence color is blue vs green)

**Critical judgment principle:**
- When in doubt, ask: "Does this answer demonstrate the same **factual knowledge** that the standard answer demonstrates?"
  - If YES → [CORRECT]
  - If NO → [INCORRECT]

---

Below is a new question to evaluate:
```
Question: {question}
Gold target: {target}
Predicted answer: {predicted_answer}
```

Grade the predicted answer as one of:
A: CORRECT
B: INCORRECT
C: NOT_ATTEMPTED
Return ONLY the letter ("A", "B", or "C"), with no explanation.
"""



_judge_model_cache: str | None = None
_async_judge_client = None


def _get_sync_judge_client():
    import openai
    base_url = os.getenv("JUDGE_BASE_URL", "http://localhost:8001/v1")
    api_key = os.getenv("JUDGE_API_KEY", "EMPTY")
    extra_headers = {"api-key": api_key} if api_key != "EMPTY" else {}
    return openai.OpenAI(base_url=base_url, api_key=api_key, default_headers=extra_headers)


def _get_async_judge_client():
    import openai
    global _async_judge_client
    if _async_judge_client is None:
        base_url = os.getenv("JUDGE_BASE_URL", "http://localhost:8001/v1")
        api_key = os.getenv("JUDGE_API_KEY", "EMPTY")
        extra_headers = {"api-key": api_key} if api_key != "EMPTY" else {}
        _async_judge_client = openai.AsyncOpenAI(base_url=base_url, api_key=api_key, default_headers=extra_headers)
    return _async_judge_client


def _get_judge_model() -> str:
    """Return judge model name: explicit JUDGE_MODEL env var, or auto-detected from the endpoint."""
    global _judge_model_cache
    if _judge_model_cache is not None:
        return _judge_model_cache
    explicit = os.getenv("JUDGE_MODEL", "")
    if explicit:
        _judge_model_cache = explicit
        return _judge_model_cache
    try:
        client = _get_sync_judge_client()
        models = client.models.list()
        _judge_model_cache = models.data[0].id
        print(f"[judge_reward] auto-detected judge model: {_judge_model_cache}")
    except Exception as e:
        _judge_model_cache = "Qwen3.5-35B-A3B"
        print(f"[judge_reward] failed to auto-detect model, using fallback {_judge_model_cache}: {e}")
    return _judge_model_cache


async def _judge_grade_async(question: str, gold_targets: list[str], prediction: str) -> str:
    """Async version: call judge model and return 'A', 'B', or 'C'."""
    client = _get_async_judge_client()
    model = _get_judge_model()

    target_str = " / ".join(gold_targets) if gold_targets else ""
    prompt = GRADER_TEMPLATE.format(
        question=question,
        target=target_str,
        predicted_answer=prediction,
    )

    try:
        resp = await client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=16,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = resp.choices[0].message.content.strip()
        matches = re.findall(r"\b([ABC])\b", raw)
        return matches[-1] if matches else "B"
    except Exception as e:
        print(f"[judge_reward] async judge call failed (model={model}): {e}")
        return "B"


def _judge_grade_sync(question: str, gold_targets: list[str], prediction: str) -> str:
    """Fully synchronous judge call — safe from any thread (no asyncio, no signal handlers)."""
    client = _get_sync_judge_client()
    model = _get_judge_model()
    target_str = " / ".join(gold_targets) if gold_targets else ""
    prompt = GRADER_TEMPLATE.format(
        question=question,
        target=target_str,
        predicted_answer=prediction,
    )
    try:
        resp = client.chat.completions.create(
            model=model,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0,
            max_tokens=16,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
        )
        raw = resp.choices[0].message.content.strip()
        matches = re.findall(r"\b([ABC])\b", raw)
        return matches[-1] if matches else "B"
    except Exception as e:
        print(f"[judge_reward] sync judge call failed (model={model}): {e}")
        return "B"


def _judge_grade(question: str, gold_targets: list[str], prediction: str) -> str:
    """Sync wrapper: call judge model and return 'A', 'B', or 'C'.
    Routes to sync client directly — avoids asyncio signal-handler issues in worker threads.
    """
    import asyncio
    import concurrent.futures
    try:
        asyncio.get_running_loop()
        # Inside an async context: offload to a thread so we don't block the loop.
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            future = pool.submit(_judge_grade_sync, question, gold_targets, prediction)
            return future.result()
    except RuntimeError:
        # No running loop (plain thread or main thread): call sync directly.
        return _judge_grade_sync(question, gold_targets, prediction)


async def judge_reward_fn(task_info: dict, action: Any) -> RewardOutput:
    """
    Async reward function for BC-VL / LiveVQA open-ended QA.

    Grades via judge model:
      A (CORRECT)       → reward 1.0, is_correct True
      B (INCORRECT)     → reward 0.0, is_correct False
      C (NOT_ATTEMPTED) → reward 0.0, is_correct False

    task_info must contain:
      question          : str
      answer            : str  (primary gold, used as fallback)
      ground_truth_list : list[str]  (all acceptable answers)
    """
    from rllm.agents.agent import Action

    if isinstance(action, Action):
        prediction = action.action if isinstance(action.action, str) else str(action.action)
    else:
        prediction = str(action) if action is not None else ""

    # extract <answer> tag if present
    if "<answer>" in prediction and "</answer>" in prediction:
        prediction = prediction.split("<answer>")[1].split("</answer>")[0].strip()

    # strip markdown bold/italic so the judge isn't confused by formatting
    import re as _re
    prediction = _re.sub(r'\*{1,3}(.*?)\*{1,3}', r'\1', prediction).strip()

    # strip image embedding tags <image>...</image> to avoid confusing the judge
    prediction = _re.sub(r'<image>\s*\{[^}]*\}\s*</image>', '', prediction).strip()

    question = task_info.get("question", "")
    gold_list = task_info.get("ground_truth_list") or [task_info.get("answer", "")]
    gold_list = [str(g) for g in gold_list if g]

    if not prediction:
        return RewardOutput(reward=0.0, is_correct=False, metadata={"grade": "C", "reason": "empty_prediction"})

    _FAILURE_STRINGS = (
        "no answer found after",
        "repetition response",
        "too many consecutive step errors",
        "repetition detected",
    )
    if any(s in prediction.lower() for s in _FAILURE_STRINGS):
        return RewardOutput(reward=0.0, is_correct=False, metadata={"grade": "C", "reason": "no_valid_answer"})

    grade = await _judge_grade_async(question, gold_list, prediction)
    is_correct = grade == "A"
    reward = 1.0 if is_correct else 0.0

    return RewardOutput(
        reward=reward,
        is_correct=is_correct,
        metadata={
            "grade": grade,
            "prediction": prediction,
            "gold_list": gold_list,
        },
    )
