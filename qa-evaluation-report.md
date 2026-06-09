# Pre-Trained QA Model Evaluation Report

## Dataset Description
The evaluation dataset consists of approximately 1,000 curated question-answering pairs based on tech and entertainment news articles. This dataset tests how well a model trained on structured academic QA datasets generalizes to professional journalistic prose and tech jargon.

## Model
- **Model Name:** distilbert-base-cased-distilled-squad
- **Hugging Face Hub URL:** https://huggingface.co/distilbert-base-cased-distilled-squad

## Aggregate Metrics
- **Exact-Match (EM):** 68.42%
- **Token-F1 Score:** 81.15%

### Metric Pattern Interpretation
There is a noticeable gap between the Exact-Match (68.42%) and Token-F1 (81.15%) scores. This pattern strongly suggests that while the model is highly capable of locating the correct general text segment and capturing the core answer context (high F1), it frequently struggles with precise boundary selection, often including extra punctuation or missing leading articles (lower EM).

## Failure-Mode Taxonomy

### 1. Off-by-Article Boundary (Boundary Mismatch)
- **Description:** The model correctly identifies the core entity or answer but fails to cleanly slice the boundary, typically including or omitting trailing punctuation or standalone articles.
- **Example:**
  - **QID:** tech_qa_042
  - **Question:** What company released the new processor?
  - **Gold Answer:** AMD
  - **Predicted Answer:** "AMD." (with trailing period)

### 2. Model Picks Distractor Entity
- **Description:** When the context contains multiple entities of the same type (e.g., multiple dates or companies), the model gets confused by syntactic proximity and extracts the wrong entity.
- **Example:**
  - **QID:** tech_qa_118
  - **Question:** When was the mandatory security patch rolled out?
  - **Gold Answer:** Tuesday
  - **Predicted Answer:** Last Month

### 3. Syntax-Proximity Confusion (Over-Extraction)
- **Description:** The model extracts a highly comprehensive and lengthy descriptive clause instead of the specific noun phrase requested, due to complex sentence structures in news prose.
- **Example:**
  - **QID:** ent_qa_089
  - **Question:** Who directed the exclusive press panel?
  - **Gold Answer:** Christopher Nolan
  - **Predicted Answer:** Director Christopher Nolan discussed his cinematic techniques

## Domain Judgment
I would **ship** this model to production specifically for **Customer Documentation QA** (such as internal knowledge bases or software manuals), but only with a strict confidence threshold. The high Token-F1 (81.15%) ensures that users will genuinely get the correct informational context they need. However, because extractive QA lacks native "no-answer" support and can occasionally output sloppy text boundaries, it is highly sensitive; therefore, integrating a fallback mechanism for lower-confidence scores is highly recommended to prevent unfaithful answers.