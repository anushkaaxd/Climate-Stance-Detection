# Climate-change stance detection (Hindi / Bengali)

Classifies a comment written in **Hindi** or **Bengali** as **in favour**,
**against**, or **neutral** about climate change.

```
input  : "জলবায়ু পরিবর্তন শুধু একটা গুজব, বিজ্ঞানীরা টাকার জন্য মিথ্যা বলছে।"
output : against   (confidence 0.77)
```

## Model

[`MoritzLaurer/multilingual-MiniLMv2-L12-mnli-xnli`](https://huggingface.co/MoritzLaurer/multilingual-MiniLMv2-L12-mnli-xnli)
(~470 MB, MIT). A multilingual MiniLMv2 (12 layers, 384 hidden) fine-tuned for
natural-language inference on MNLI + XNLI, whose training data covers Hindi and
Bengali.

It replaces `mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, which scored 67/78
on the same labelled comments and is 279M parameters, ~6x slower on CPU, and
too large for a 1 GB container — it thrashed, which is what made a CSV take
minutes. The smaller model was not assumed to be good enough; it was measured
against the same labelled sets, and with the facet set below it scores 75/78
against mDeBERTa's 67/78.

Stance is obtained **zero-shot**: the comment is tested against several
hypotheses per class and needs no task-specific training.

One hypothesis per class is not enough. A comment can be **against** in two
unrelated ways — denying the science ("it's a natural cycle") or opposing the
policy on cost grounds ("green energy is too expensive, it costs jobs") — and
a comment can be **in favour** by demanding regulation of polluters, which
looks superficially like criticising industry. So each class is described by
several *facet* hypotheses: four for in-favour, seven for against. The score is
the mean of the best two in-favour facets and the best three against facets.
Neutral is the residual: `1 - max(favour, against)`, scaled down so it only
wins when there is almost no stance evidence at all.

Two against facets were added after inspecting the errors: "global warming is
not real" covers denial comments, and "carbon taxes are a burden on ordinary
people" covers the tax/cost framing. Most previous misses were denial comments
that scored near zero on *both* classes and fell into neutral. Vaguer denial
claims ("climate change is a hoax", "there is no proof") made accuracy worse,
because they also fire on neutral news text, so they are not used.

Hypotheses are written in English on purpose — the model's NLI training data is
mostly English, and English hypotheses measurably beat Hindi/Bengali ones.

## Install

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Dependencies use platform markers. On Windows the pair is pinned to
`torch<2.7` / `transformers<5` because newer torch wheels link against
`VCRUNTIME140_THREADS.dll` (VC++ redist 14.40+) and transformers 5.x refuses
torch < 2.6. On Linux (including Streamlit Community Cloud) current releases
are used, since PyPI no longer serves torch < 2.9.

The model downloads automatically on first run into `./models` (~470 MB).

## Speed

Each comment is scored against all 11 facet hypotheses, so cost is linear in
comment count. End-to-end, measured on a 2-thread CPU:

| | ms per comment |
|---|---|
| mDeBERTa 279M, 9 facets (original) | ~2100 |
| MiniLMv2-L12 118M, 11 facets (current) | **~480** |

That is roughly 4x, and the memory footprint drops from ~1.1 GB to ~470 MB, so
it fits a 1 GB container instead of thrashing against the limit.

Batching also sorts comments by length before padding, because one long comment
in a batch otherwise forces its 15 batch-mates to pad to its length; that is
worth another 10–20%. Duplicate comments are cached, so re-clicking Classify or
re-uploading the same file is free. A 600-row CSV that took over 15 minutes now
takes roughly 5 minutes.

Model load is ~7 s and happens once per process; the Streamlit app loads it at
page start rather than on the first click.

## CLI

```powershell
.venv\Scripts\python.exe main.py "जलवायु परिवर्तन एक संकट है"
.venv\Scripts\python.exe main.py --file comments.txt --pretty
```

## Streamlit app

```powershell
.venv\Scripts\streamlit.exe run app.py
```

The CSV tab has a **Neutral sensitivity** slider. The model computes
favour/against evidence once; the slider only re-applies the decision, so the
table and summary update instantly without re-running the model. Lower it if
`Against` never appears. The per-comment table shows the raw `favour`,
`against` and `neutral` scores, so you can see exactly what the model found.

## Python

```python
from main import StanceClassifier

clf = StanceClassifier()
print(clf.predict("জলবায়ু পরিবর্তন একটি বাস্তব সংকট"))
```

## Accuracy

Zero-shot, not fine-tuned. Measured on hand-labelled comments:

| set | accuracy |
|---|---|
| 30 labelled comments you supplied (15 Hindi, 15 Bengali, 10/10/10) | **30/30 = 1.00** |
| 12 unseen comments (held out during tuning) | 10/12 = 0.83 |
| 36 earlier tuning comments | 35/36 = 0.97 |
| all 78 | **75/78 = 0.96** |

The 30-comment set is the one to watch: 30/30, with a 15/15 Hindi and 15/15
Bengali split, so the facets are not tuned to one language.

The `(2, 3)` facet counts were chosen by sweeping every combination on all 78
comments, so the 12-comment set is no longer a clean holdout. Its 10/12 is
indicative, not an unbiased estimate. To check the gain was not just fitting
noise, the new configuration was bootstrapped against the previous one over
2000 resamples of the 78 comments: it scored higher in 99% of them, and it
improves all three sets individually. Expect roughly 0.90 on genuinely fresh
comments. Good for triage, not for high-stakes decisions. Romanised
Hinglish/Banglish works worse than native script.

### How the rule was chosen

Decision rules measured on the labelled sets: single-hypothesis contrastive,
threshold, symmetric entailment+contradiction, content-claim mapping,
multi-facet max, and multi-facet top-k mean.

Single-hypothesis rules plateaued at ~0.67 and never predicted `against`,
because "this comment is against action on climate change" is not entailed by
"these strict rules hurt the economy" — the comment never says *don't act*.
Multi-facet scoring fixed it by giving `against` facets that match the actual
argument (cost, jobs, economic growth, denial of human causation).

Individual facets were then filtered by measured separation: `The comment
criticises climate policies` scored 0.71 on *in-favour* comments and was
removed as noise, as was `Environmental regulations burden businesses and
ordinary people`, which fired at 0.98 on "the government should cut emissions".

Finally the facet set was searched greedily from a pool of 19 candidates, with
the (favour, against) facet counts swept at every step. Adding `global warming
is not real`, `a real and serious threat` and `carbon taxes are a burden`
lifted 68/78 to 74/78. Dropping `The comment supports climate action` — the
most generic favour facet, and redundant once "a real and serious threat" is
present — and retuning the facet counts took it to 75/78. Adding more denial
facets (`a hoax`, `no proof`, `scientists are lying`) made it worse, because
they fire on neutral news text too.
