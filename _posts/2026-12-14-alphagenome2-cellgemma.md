---
layout: post
title: "AlphaGenome 2 and CellGemma: two ways to put cellular context into a model"
date: 2026-12-14 00:00:00
description: "A machine learning view of AlphaGenome 2 (a DNA sequence model conditioned on cell state) and CellGemma (a Gemma 4 language model that predicts cellular responses to perturbations), focusing on conditioning, cell representations, residual prediction, training pipelines and evaluation."
tags: ["AlphaGenome", "CellGemma", "sequence-to-function", "virtual cell", "perturbation prediction"]
categories: [predictive models, multi-scale]
---

In November and December 2026, Google DeepMind released two models that look very different on the surface:

* **AlphaGenome 2** (November 11, 2026): a DNA sequence model that reads 1 Mb of genome and predicts regulatory activity and variant effects **in a specified cell state**;
* **CellGemma** (December 1, 2026): an open model built on **Gemma 4** that reads a cell's gene expression and a perturbation, such as a drug, a CRISPR knockdown or a cytokine, and predicts **how that cell's transcription changes**.

One is a convolution–transformer U-Net over nucleotides. The other is a decoder-only language model over gene tokens. But they answer two halves of the same question:

```text
AlphaGenome 2:  given a cell state,   what does this DNA sequence do?
CellGemma:      given a cell state,   what does this perturbation do?
```

Both models are built around one idea that is becoming central in biological machine learning: <span style="color: blue;">cellular context should be an input to the model, not a fixed set of output heads.</span> I saw the same idea in my [SpliceAI2 post]({% post_url 2026-11-17-spliceai2-splicing-models-techniques %}), where tissue-specific splicing was predicted by conditioning on the expression of 147 RNA-binding proteins.

This post helps to learn both models from a machine learning perspective: how they represent cells, how they inject context, what they predict, how they are trained and evaluated, and what they still cannot do. At the end I compare their design choices and discuss how they could be combined.

A note on sources. For CellGemma, I rely on the model card, the Google Cloud documentation and the official Google blog. For AlphaGenome 2, I could read the DeepMind blog, but not the bioRxiv preprint itself. Architecture and training details below therefore come partly from secondary write-ups of the preprint, and I mark them as such. Numbers are the developers' own and have not yet been independently reproduced.

---

## 1. Two conditional prediction problems

Let $x \in \{A,C,G,T\}^L$ be a DNA sequence, $c$ a description of a cell state, and $\pi$ a perturbation.

**AlphaGenome 2** learns a **sequence-to-function** map conditioned on cell state:

$$
\hat{Y}_c = f_\theta(x, \, c) \in \mathbb{R}^{L' \times T}
$$

where $\hat{Y}_c$ are genomic tracks (RNA coverage, chromatin accessibility, histone marks, methylation, splicing, contact maps) in cell state $c$. A variant effect in that state is

$$
\Delta_c(v) = s\big(f_\theta(x^{\text{alt}}, c)\big) - s\big(f_\theta(x^{\text{ref}}, c)\big)
$$

for some scoring function $s$ (for example, expression of a gene or accessibility near the variant).

**CellGemma** learns a **state-to-state** map conditioned on a perturbation:

$$
\hat{z}^{\text{post}} = g_\phi(z^{\text{pre}}, \, \pi)
$$

where $z^{\text{pre}}$ is the expression profile of a cell (or pseudobulk) before the perturbation and $\hat{z}^{\text{post}}$ is the predicted profile after.

The two problems are orthogonal:

| | input that varies | context | output |
| --- | --- | --- | --- |
| AlphaGenome 2 | DNA sequence (cis) | cell state | regulatory tracks |
| CellGemma | perturbation (trans) | cell state | expression change |

In both cases, the cell state $c$ or $z^{\text{pre}}$ is the **context**, and the key technical question is how to represent it.

---

## 2. AlphaGenome 2: from many heads to one conditional model

### 2.1 The limitation of AlphaGenome 1

The original AlphaGenome (published in *Nature* in 2026) took 1 Mb of DNA and predicted **thousands of tracks in parallel**: a fixed catalog of bulk tissues and cell lines, for many assays. In machine learning terms, it was a giant **multitask model with one output head per (assay, biosample) pair**:

$$
\hat{Y} = f_\theta(x) \in \mathbb{R}^{L' \times T_{\text{all}}}
$$

The DeepMind blog describes the limitation directly: this parallel design "spread the model's capacity thin" and made it hard to capture subtle differences between closely related cell types. There are three further problems with fixed heads:

* a new cell type requires a new head and new training;
* single-cell data, which define thousands of fine-grained cell states, do not fit a fixed catalog;
* the model has no notion that two cell types are *similar*; each head is independent.

### 2.2 Condition as input

AlphaGenome 2 changes the interface. It predicts **one condition per call**:

$$
\hat{Y}_c = f_\theta(x, \, e_c), \qquad e_c \in \mathbb{R}^{d}
$$

where $e_c$ is an embedding of the condition: a tissue, cell type, cell line or cell state. According to one secondary report, $d = 256$.

This is the same move that language models made when they replaced task-specific heads with prompts. The output space is now shared across conditions, and <span style="color: blue;">similar cell states can share parameters through nearby embeddings</span>. The cost is computational: to score a variant in 500 conditions, the model must run 500 forward passes instead of one. Secondary reports note that AlphaGenome 2 is more expensive per condition than AlphaGenome 1 for this reason.

### 2.3 Conditioning at every stage

The DeepMind blog says the condition is used "at every stage" of the architecture. Secondary write-ups describe the backbone as a **U-Net-style** model similar to AlphaGenome 1:

```text
1 Mb DNA (+ species)
      ↓
convolutional encoder (downsampling)
      ↓
transformer tower at coarse resolution   ← condition embedding
      ↓
decoder with skip connections (upsampling)
      ↓
output heads at 1 bp / 128 bp / 2,048 bp resolution
```

One write-up reports an **11-block transformer** and **FiLM** modulation. Another describes "adaptive normalization layers". Both mean the same family of mechanisms: the condition embedding produces per-channel scale and shift parameters,

$$
\mathrm{FiLM}(h; \, e_c) = \gamma(e_c) \odot h + \beta(e_c)
$$

or, in the adaptive-norm form,

$$
\mathrm{AdaNorm}(h; \, e_c) = \gamma(e_c) \odot \frac{h - \mu(h)}{\sigma(h)} + \beta(e_c)
$$

which is the same conditioning used in diffusion transformers (adaLN) and in the SpliceAI2 tissue model (bi-FiLM).

An important reported finding is that conditioning the **encoder and transformer**, and not only the decoder, gave the largest gains. This makes biological sense. If the condition only enters at the output, the model must compute one sequence representation that serves every cell type and then read it out differently. If the condition enters early, the model can <span style="color: blue;">read the same DNA differently in different cells</span>, for example attending to an enhancer that is active in macrophages and ignoring it in T cells.

### 2.4 Outputs

According to secondary reports, outputs include:

* RNA coverage, CAGE, chromatin accessibility and **CpG methylation** at 1 bp resolution (methylation is new in AlphaGenome 2);
* histone marks and transcription factor binding at 128 bp;
* contact maps at 2,048 bp;
* splicing outputs, with splice sites now condition-specific;
* gene-level expression.

The API also labels each predicted track as `observed`, `imputed_supported` or `imputed_exploratory`. This is a useful honesty device: a conditional model can produce *any* assay for *any* condition, but only some (assay, condition) pairs were actually measured in training.

---

## 3. AlphaGenome 2: the condition space and the cell encoder

### 3.1 Two ways to specify a condition

A condition can be given in two ways:

1. **From a reference catalog**, using an ontology identifier such as an UBERON tissue plus a Cell Ontology cell type (for example, CD14+ monocytes in blood). Each catalog entry has a learned embedding.
2. **From the user's own single-cell data.** A set of single-cell RNA-seq profiles, passed as raw UMI counts, is compressed by a **cell encoder** into a point in the same condition space.

The second option is the important one. It turns the condition from a **lookup** into a **function of data**:

$$
e_c = \mathrm{Adapter}\big(\mathrm{Enc}_{\psi}(\{z_1, \dots, z_n\})\big)
$$

where $z_i$ are expression profiles of $n$ cells in the state of interest. The blog says a few dozen cells are enough. The API documentation recommends at least 16 and accepts up to 256 per call.

### 3.2 An scVI-like encoder

Secondary reports describe the encoder as inspired by **scVI**, the variational autoencoder for single-cell RNA-seq. scVI models counts with a negative binomial likelihood and learns a latent representation that accounts for library size and batch effects:

$$
q_\psi(u_i \mid z_i), \qquad p(z_{ig} \mid u_i, \ell_i) = \mathrm{NB}\big(\ell_i \, \rho_g(u_i), \, \theta_g\big)
$$

The encoder was trained on **more than 100 million** human single-cell profiles. The blog states both "more than 100 million" and "over 107 million" in different places.

### 3.3 Aligning two embedding spaces

The training pipeline reported in secondary sources has four stages:

```text
1. pretraining on bulk and pseudobulk tracks (catalog conditions)
2. condition refinement (tuning embeddings and conditioning layers)
3. teacher–student distillation
4. post-training of the expression encoder into the condition space
```

Stage 4 is the interesting one. The sequence model is trained with catalog embeddings. The expression encoder is trained separately on single-cell data. Post-training then **learns a map between the two spaces**, so that an encoded set of cells lands where the sequence model expects a condition embedding. This is the same design pattern as connecting a vision encoder to a language model through a projection layer: <span style="color: blue;">two pretrained models joined by a learned adapter</span>.

The payoff is **zero-shot conditioning**. A cell state never seen in training, such as activated T cells after mRNA vaccination, can be encoded from a few dozen cells and used to condition the sequence model without retraining. The blog reports that this matches or beats models trained or fine-tuned directly on those datasets.

### 3.4 Cross-modality imputation

Because the condition is derived from **one** modality (scRNA-seq) but the model predicts **many** (accessibility, histone marks, methylation), AlphaGenome 2 can impute assays that were never measured in that cell state. One report gives an advantage over the Avocado imputation baseline on 166 of 181 tracks. This is a direct consequence of the conditional design: the condition embedding is a shared bottleneck across all assays.

### 3.5 Training data and compute

From secondary reports:

* bulk data from ENCODE, GTEx and recount3, as in AlphaGenome 1;
* **3,977** single-cell RNA and ATAC pseudobulk tracks from **36** human and mouse studies;
* 68 tissues;
* methylation profiles for about 185 human reference conditions;
* (single source) pretraining for 100,000 steps on 2,048 TPU v4 chips in JAX, and distillation of eight teacher models into one student.

Distillation matters for a conditional model. Since every condition needs its own forward pass, a smaller and faster student directly reduces the cost of scanning many variants across many cell states.

---

## 4. AlphaGenome 2: results

The table collects the headline numbers, as reported by DeepMind and summarized by secondary sources. Metrics differ between benchmarks.

| Benchmark | Metric | AlphaGenome 2 | Comparison |
| --- | --- | --- | --- |
| TenK10K, 28 immune cell types: causal variants | recall at 90% precision | **30%** | 16% (AG1 fine-tuned on single-cell) |
| TenK10K: direction of effect | recall at 90% precision | **43%** | 23% (AG1 fine-tuned on single-cell) |
| GTEx eQTLs, 49 tissues | recall at 90% precision | **26%** | 17% (AG1) |
| CRISPRi enhancer–gene links, held-out cell lines | auPRC | **0.78** | 0.73 (AG1), 0.61 (Borzoi ensemble), 0.57 (ENCODE-rE2G) |
| Distal enhancer–gene links (100–2,500 kb) | auPRC | **0.62** | 0.48 (AG1) |
| GTEx expression across tissues | median Pearson r | **0.71** | 0.61 (AG1) |
| Cell-type expression variance explained | fraction | **34%** | 23% (AG1 fine-tuned on single-cell) |

Three observations:

* the largest gains are in **cell-type-resolved** tasks (TenK10K), which is exactly what the conditional design targets;
* **distal** enhancer–gene linking improves substantially, suggesting that conditioning early lets the transformer use long-range context in a cell-specific way;
* even at 90% precision, the model recovers **only a minority** of causal variants. The problem is far from solved.

The case studies follow the same theme. In inflammatory bowel disease, a distal variant that increases *ETS2* expression specifically in gut macrophages had been characterized experimentally over many months; AlphaGenome 2 reproduces the direction and cell-type specificity computationally. In a COVID-19 mRNA vaccine dataset that the model never saw, it separates activated from resting T cells, and predicts that a variant linked to severe COVID-19 disrupts gene activity more strongly in the activated state.

---

## 5. CellGemma: a language model over cells

### 5.1 From C2S-Scale to CellGemma

CellGemma builds on the **Cell2Sentence** idea, developed with Yale and scaled in 2025 as **C2S-Scale**, a 27B-parameter Gemma-based model. The idea is simple:

```text
cell expression vector  →  rank genes by expression  →  "cell sentence" of gene names
```

A cell becomes a sequence of gene symbols ordered from most to least expressed. Once cells are text, a language model can be trained on them with ordinary next-token prediction, mixed with natural language about biology.

CellGemma is **one-sixth the size** of C2S-Scale and focuses on one task: predicting transcriptional responses to perturbations.

### 5.2 Base model: Gemma 4 E4B

CellGemma uses the Gemma 4 E4B architecture:

| Property | Value |
| --- | --- |
| Layers | 42, dense decoder-only |
| Parameters | 8B total including embeddings, **4.5B effective** |
| Context | 16K tokens |
| Attention | hybrid: local 512-token sliding window + global layers |
| Vocabulary | 282K tokens, including about 20K gene tokens |
| Weights | about 14.4 GiB in bfloat16; runs on one 24 GB+ GPU |
| License | Apache 2.0 (`google/cellgemma-e4b`) |

"Effective" refers to **Per-Layer Embeddings (PLE)**: each decoder layer has its own small embedding per token. These tables are large in parameter count but are used only for lookup, so they add memory but very little compute.

### 5.3 One gene, one token

A key change from earlier cell-sentence models is the tokenizer. CellGemma adds **19,881 human protein-coding gene symbols** as dedicated tokens. In a standard tokenizer, a symbol like `SERPINE1` splits into several subword pieces. This has three costs:

* longer sequences (a 1,000-gene cell becomes several thousand tokens);
* gene identity is spread across tokens, so the model must reassemble it;
* similar-looking symbols share subwords without sharing biology.

With one token per gene, <span style="color: blue;">each gene has its own embedding vector</span>, comparable to a word embedding in NLP. The model card notes that gene symbols must be uppercase HGNC symbols; lowercase symbols fall back to subwords and degrade predictions.

---

## 6. CellGemma: anatomy of a prompt

CellGemma is **non-conversational**. It uses a fixed prompt format:

```text
<preamble: "Examine how the single-cell sample, captured in 'Source:', responds
            transcriptionally to the perturbation under the stated experimental conditions.">

<perturbation block>

Source: GENE_1 GENE_2 ... GENE_1000          ← control cell, top 1,000 genes by expression
Mean Global prediction: GENE_1 ... GENE_1000 ← mean-shift baseline, top 1,000 genes
Target:
```

### 6.1 Encoding the cell

The `Source` cell is pseudobulked, restricted to protein-coding genes, library-size normalized, log1p-transformed, and represented by its **top 1,000 expressed genes in descending order**. Formally, if $z \in \mathbb{R}^G$ is the expression vector,

$$
\text{sentence}(z) = \big(g_{(1)}, g_{(2)}, \dots, g_{(1000)}\big), \qquad z_{g_{(1)}} \ge z_{g_{(2)}} \ge \dots
$$

Rank encoding discards absolute magnitudes. This is a deliberate trade: it makes the input robust to normalization and sequencing depth, and it fits naturally into a token sequence.

### 6.2 Encoding the perturbation

Different perturbation types are written in different ways:

* **small molecules**: drug name, **canonical SMILES** (RDKit canonical isomeric form) and concentration with units;
* **CRISPR knockdowns**: not the bare gene symbol, but a **knowledge-graph sentence** describing the gene's functional relations (from `kg_sentences.json`);
* **combinatorial CRISPR**: several knockdown entries, each with its own sentence;
* **cytokines**: the gene symbol plus its knowledge-graph sentence;
* **clinical therapies**: plain text, for example "anti-PD-1".

The knowledge-graph sentences are a form of **retrieval-augmented conditioning**. A gene that was never knocked down in training can still be described by its relations to genes that were. The model card reports that bare symbols give noticeably worse agreement than knowledge-graph sentences, and that non-canonical SMILES can collapse predictions into a generic ribosomal response. <span style="color: blue;">The input format is part of the model.</span>

---

## 7. CellGemma: predicting residuals, not responses

### 7.1 The mean-shift baseline

The most important design choice in CellGemma is what it predicts. In perturbation benchmarks, a surprisingly strong baseline is the **mean shift**: add the average perturbation effect of the dataset to the control cell. For gene $g$,

$$
b_g = \max\!\big(0, \; z_g^{\text{ctrl}} + \bar{\delta}_g\big), \qquad \bar{\delta}_g = \text{dataset-wide mean change of gene } g
$$

Many published perturbation models fail to beat this baseline, because most of the variance in perturbation data is a shared stress or proliferation response rather than a perturbation-specific effect.

CellGemma takes this baseline as **input** (the `Mean Global prediction` line) and predicts only the **residual**:

$$
\hat{z}^{\text{post}} = b + \hat{r}, \qquad \hat{r} = \text{perturbation-specific deviation}
$$

This is the same principle as residual learning in ResNets, and as DeltaSplice's reference-informed mode in splicing: <span style="color: blue;">give the model the easy part, and train it on the hard part</span>.

### 7.2 Output as a ranked list of signed genes

The language model outputs a sequence of signed gene tokens:

```text
+GENE_a  +GENE_b  -GENE_c  +GENE_d  -GENE_e  ...
```

Genes earlier in the list have larger predicted residual changes, and the sign gives the direction. Generation uses temperature 0.7 and up to 8,192 new tokens. Long generations produce 10–19% duplicate genes and occasional sign conflicts; the recommended post-processing is to keep the first occurrence of each gene.

This output is a **ranking, not a vector**. It fits the token interface and the rank-based input, but it cannot express magnitudes directly.

### 7.3 ExpressionDecoder: from ranks back to numbers

To recover numerical expression, CellGemma uses a second stage: small **dataset-specific MLPs** called ExpressionDecoders. Thirteen pretrained decoders are released (Tahoe, L1000, EmeraldBay, SciPlex, several Perturb-seq cell lines, the Virtual Cell Challenge, Norman, Parse, Dong, TISCH).

From the released code, for each listed gene the decoder input is 13 numbers:

* whether it is up or down;
* its rank within its sign list;
* the lengths of the up and down lists;
* an 8-dimensional task one-hot;
* the baseline value $b_g$.

The MLP outputs a scalar $u_g$, which is turned into a residual

$$
\hat{r}_g =
\begin{cases}
u_g, & u_g > 0 \\
z_g^{\text{ctrl}} \left( e^{u_g / z_g^{\text{ctrl}}} - 1 \right), & u_g \le 0
\end{cases}
$$

so that decreases are smoothly bounded by the control level. Genes not in the list keep $\hat{r}_g = 0$, which means they stay at the mean-shift baseline.

This two-stage design separates a **shared, assay-independent model** (the language model, which reasons about which genes change) from **assay-specific calibration** (the decoder, which knows the scale of a given technology). The cost is that decoders do not transfer across assays with different normalization or technology; a new assay needs a new decoder.

### 7.4 Training

From the primary sources:

* **pretraining** on single-cell atlases (CZ CELLxGENE, Human Cell Atlas, scBaseCount across 24 species) and literature-derived gene summaries, more than **564 million cell states** in total, on tasks such as cell type annotation;
* **fine-tuning** on perturbation datasets: small molecules (Tahoe-100M, SciPlex 3, EmeraldBay, LINCS L1000), genetic perturbations (Norman CRISPRa, Replogle/Nadig Perturb-seq, Virtual Cell Challenge), and cytokines and clinical cohorts (Parse 10M PBMC, Dong PBMC, TISCH2).

A single checkpoint covers all datasets and perturbation types. The details of the pretraining objective and hyperparameters are in the technical report, which I was not able to read for this post.

---

## 8. CellGemma: evaluation and validation

### 8.1 32 generalization splits

CellGemma is evaluated on **32 held-out splits** across 10 perturbation benchmarks. The split types are what make the benchmark meaningful: unseen perturbation, unseen mechanism of action, unseen cell line, unseen cell type, unseen donor, unseen combination (Norman: both genes seen, one seen, none seen), and within- versus cross-study (TISCH).

Across all splits, CellGemma recovers **48.9% of achievable biological signal** (based on Pearson correlation of the predicted vs measured change), compared with **32.7%** for the mean-shift baseline. That is the "nearly 50% more signal" in the announcement. According to the blog, it is the only model in the study that beats the population average on all 32 evaluations.

Selected rows (Pearson Δ, CellGemma vs mean shift):

| Dataset | Split | CellGemma | Mean shift |
| --- | --- | --- | --- |
| Tahoe-100M | unseen perturbation | **0.56** | 0.26 |
| Tahoe-100M | unseen mechanism | **0.56** | 0.30 |
| Tahoe-100M | unseen cell line | **0.73** | 0.59 |
| Norman | both genes seen | **0.74** | 0.53 |
| Norman | both genes unseen | **0.55** | 0.48 |
| TISCH | cross-study | **0.28** | 0.05 |
| L1000 | unseen cell line | 0.15 | 0.13 |
| Virtual Cell Challenge | unseen perturbation | 0.16 | 0.11 |

The pattern is informative. CellGemma does best where **perturbation identity** carries signal it can generalize (unseen drugs or mechanisms in Tahoe). It does worst where the baseline already captures almost everything, or where the data are bulk (L1000) or very noisy.

### 8.2 Laboratory validation: priming tumors for CAR T cells

The release includes a preclinical example. CAR T cells against GPNMB fail when tumor cells express little or no GPNMB. The team ran **over a million virtual experiments**, a genome-wide knockdown screen over about 20,000 genes and a chemical screen over 15,000 drugs, to find interventions that increase GPNMB expression. Drugs prioritized by combining the two screens were tested in thyroid cancer cell lines with low GPNMB. Several increased GPNMB protein, and pretreated tumor cells were eliminated by GPNMB CAR T cells, while CAR T cells alone could not do so.

This is the intended use of a perturbation model: <span style="color: blue;">a cheap first-pass screen that narrows a huge intervention space to a few experiments</span>.

### 8.3 Practical numbers

On a single RTX PRO 6000 with vLLM, a single request runs at about 65 tokens/s, so a full 8,192-token generation takes about two minutes. Batching 32 cells gives about 1,650 tokens/s in aggregate. A prompt with two 1,000-gene lists is about 4,100 tokens. A virtual screen of millions of (cell, perturbation) pairs is feasible on a workstation, but not instant.

---

## 9. The shared design space

Placed side by side, the two models make different choices along the same axes.

| Axis | AlphaGenome 2 | CellGemma |
| --- | --- | --- |
| Modality of input | DNA sequence (1 Mb) | ranked gene tokens + text |
| Backbone | conv encoder + transformer U-Net | Gemma 4 decoder-only LM |
| Cell state representation | continuous embedding (catalog or encoder) | top-1,000 gene sentence |
| How context enters | FiLM / adaptive norm at every stage | tokens in the prompt (attention) |
| What varies per query | the sequence (variant) | the perturbation |
| Output | continuous tracks at bp resolution | ranked signed genes → decoder |
| Baseline / reference | reference allele (variant = alt − ref) | mean-shift baseline as input |
| Assay-specific parts | output heads per assay | ExpressionDecoder per dataset |
| Zero-shot to new states | yes, via cell encoder | yes, via source cell in prompt |
| Access | API (non-commercial) | open weights (Apache 2.0) |

From this, I see five common techniques.

### 9.1 Context as an input

Both models replace fixed per-context parameters with a **context input**. AlphaGenome 2 moves from thousands of output tracks to one conditional head. CellGemma moves from per-cell-line models to a single checkpoint that reads the cell in its prompt. SpliceAI2's tissue model does the same with an RBP signature. The common gain is **generalization to new contexts** and **parameter sharing across related contexts**.

### 9.2 Two kinds of conditioning

The models differ in **how** context enters:

* **modulation** (AlphaGenome 2): the context vector scales and shifts every hidden layer. This is efficient and continuous, but the context must first be compressed into a fixed-size vector;
* **in-context tokens** (CellGemma): the context is a long token sequence, and the model attends to it. This is flexible and can include heterogeneous information (SMILES, knowledge-graph sentences, gene lists), but it costs context length and compute.

This mirrors a long-standing choice in generative models: class-conditional FiLM versus cross-attention to a text prompt.

### 9.3 Predict the difference, not the value

Both models are evaluated on **differences**: variant effects in AlphaGenome 2, perturbation effects in CellGemma. CellGemma goes further by making the baseline an input and training on residuals. For any task where the signal of interest is a small deviation from a large shared component, <span style="color: blue;">explicitly removing the shared component is one of the most effective inductive biases</span>.

### 9.4 Foundation model plus small adapters

Both models combine a large shared backbone with small specialized parts: AlphaGenome 2 joins a sequence model and a single-cell encoder through an adapter; CellGemma joins a language model with dataset-specific decoders. This keeps the expensive part general and the cheap part specific.

### 9.5 Honest evaluation through hard splits

Both releases emphasize **out-of-distribution** evaluation: held-out cell states and unseen single-cell datasets for AlphaGenome 2; unseen perturbations, mechanisms, cell lines and donors for CellGemma. CellGemma's choice to report against the mean-shift baseline on every split is especially valuable, because many earlier perturbation models looked strong only until compared with it.

---

## 10. Putting the two together

The two models are naturally composable:

```text
control cell z_pre ──CellGemma(π)──► perturbed state z_post
                                          │
                                          ▼
                              cell encoder → condition e_post
                                          │
                                          ▼
          DNA x (ref / alt) ──AlphaGenome 2(x, e_post)──► variant effects in the perturbed state
```

This would answer questions that neither model can answer alone: *Does this non-coding variant matter only after interferon stimulation? Does a drug unmask a regulatory variant by opening the chromatin around it?* The blog's COVID-19 example, where a variant has a stronger effect in activated T cells, is a hint of what such a pipeline could do systematically.

It is also relevant to RNA processing. AlphaGenome 2 predicts condition-specific splice sites, and CellGemma predicts changes in splicing factor expression after perturbations. Chained together, they could suggest perturbations that shift splicing in a desired direction, which would connect back to the RBP-conditioned splicing model in SpliceAI2.

There are obvious caveats. Errors compound across models, CellGemma outputs ranks while the AlphaGenome 2 encoder expects counts, and neither model was trained for this use.

---

## 11. Limitations and cautions

**AlphaGenome 2**

* At high precision it recovers only a minority of causal eQTL and GWAS variants.
* Effects outside accessible chromatin, at very distal elements, or acting post-transcriptionally are underestimated.
* Transient, stimulated and disease states are underrepresented in training, and fine neuronal subtypes are hard to separate.
* Condition embeddings come from steady-state data, so predicting dynamic transitions is not established.
* One forward pass per condition makes broad scans expensive.
* The model is available through an API only; weights were not released with the preprint.

**CellGemma**

* Rank-based input and output discard magnitude information; the output carries no calibrated confidence.
* Predictions are sensitive to input format: case of gene symbols, SMILES canonicalization, knowledge-graph sentences, exact preamble and special tokens.
* Dose response is coarse, and out-of-range concentrations still produce plausible-looking gene lists.
* Training data are concentrated in cancer cell lines and immune cells; ExpressionDecoders do not transfer across assays.
* Performance on the hardest splits (bulk L1000 unseen cell lines, Virtual Cell Challenge) is close to the baseline.

Both are research tools, explicitly not validated for clinical use.

---

## 12. Conclusion

AlphaGenome 2 and CellGemma come from very different architectural traditions, a convolution–transformer U-Net over DNA and a decoder-only language model over gene tokens, but they share a common message:

```text
cell state as an input, not an output head
conditioning everywhere (FiLM / adaptive norm) or in context (prompt tokens)
encoders that map raw single-cell data into a condition space
prediction of differences: variant effects, residuals over a mean-shift baseline
large shared backbones with small assay- or dataset-specific adapters
evaluation on held-out cell states, perturbations and studies
```

AlphaGenome 2 makes the genome readable **through the eyes of a specific cell**. CellGemma makes the cell's response to an intervention **queryable as text**. Together they point toward a larger goal that many groups are pursuing: a "virtual cell" in which we can ask, for any cell state, what a sequence change or a perturbation would do, and then test only the most promising answers in the lab.

---

## References

1. Google DeepMind. AlphaGenome 2: deciphering how cells read DNA to better understand disease. Blog post, November 2026. [Link](https://deepmind.google/blog/alphagenome-2-deciphering-how-cells-read-dna-to-better-understand-disease/)

2. AlphaGenome 2 predicts regulatory activity and variant effects across cell states. *bioRxiv*, 2026. doi:10.64898/2026.11.11.765857.

3. Avsec, Ž. et al. Advancing regulatory variant effect prediction with AlphaGenome. *Nature*, 2026.

4. Google. CellGemma blog post, December 2026. [Link](https://blog.google/innovation-and-ai/models-and-research/google-deepmind/cellgemma/)

5. Google DeepMind. CellGemma model card. [Link](https://gemma.ai/models/cellgemma/model-card/)

6. Google Cloud. CellGemma documentation. [Link](https://docs.cloud.google.com/gemini/platform/models/open-models/cellgemma)

7. Google DeepMind. Predicting transcriptional responses to diverse perturbations with CellGemma. Technical report, 2026.

8. Rizvi, S. A. et al. Scaling large language models for next-generation single-cell analysis (C2S-Scale). *bioRxiv*, 2025.

9. Lopez, R. et al. Deep generative modeling for single-cell transcriptomics (scVI). *Nature Methods*, 2018.

10. Perez, E. et al. FiLM: visual reasoning with a general conditioning layer. *AAAI*, 2018.

11. Secondary technical write-ups of AlphaGenome 2: [CBIRT](https://cbirt.net/alphagenome-2-variant-effects-cell-states/), [AgentsPulse](https://agentspulse.github.io/tutorials/alphagenome-2/), [DataStudios](https://www.datastudios.org/post/google-deepmind-alphagenome-2-cell-type-dna-model-api-non-commercial-research).
