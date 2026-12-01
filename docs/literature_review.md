# Literature review and research motivation

This review follows slides 4–5 of the supplied research-progress presentation. Each paper is discussed using the same questions: **what they did**, **what remains unresolved for our project**, and **why it matters to our experiments**. Core method descriptions and paper identities were checked against the linked publication abstracts. Project-specific limitations below are our interpretation, not claims that the authors made an error.

## 1. Bird sound models and competition context

### AudioProtoPNet

**Reference:** Heinrich et al., *AudioProtoPNet: An interpretable deep learning model for bird sound classification*. [Paper](https://arxiv.org/abs/2404.10420).

**What they did.** Used a ConvNeXt feature extractor and a prototype classifier for multi-label bird recognition. Matching an input against learned vocalization patterns provides a basis for explaining predictions.

**Gap / limitation for us.** Its evaluation does not establish how our modifications behave on our focal recordings and soundscapes. Adaptation needs to be tested rather than assumed beneficial.

**Why it matters to us.** Supplies the frozen backbone and known-species prototypes. Its published outputs serve as a reference. We change smaller classifier components while keeping the encoder fixed.

### Perch 2.0

**Reference:** van Merriënboer et al., *Perch 2.0: The Bittern Lesson for Bioacoustics*. [Paper](https://arxiv.org/abs/2508.04665).

**What they did.** Expanded bioacoustic pretraining to multiple animal taxa, providing species scores and transferable embeddings. The method includes self-distillation with a prototype-learning classifier.

**Gap / limitation for us.** Its general benchmark performance does not determine whether an APN-head change improves our evaluation. Comparison requires matched recordings and species coverage.

**Why it matters to us.** Perch is an external focal reference. It is not a teacher for the final SE or Slot Attention models. Its pretraining method and its role in our project are separate facts.

### Can Tokens Compete?

**Reference:** Miyaguchi, Gustineli and Cheung (2026), *Can Tokens Compete? Token Representations against Supervised CNN Backbones for BirdCLEF+ 2026*. [Paper](https://arxiv.org/abs/2607.14474).

**What they did.** Built a soundscape ensemble using Perch v2, HGNetV2-B0 and a non-bird prototype head, reporting a private leaderboard score of 0.936. They also studied token representations against specialist encoders.

**Gap / limitation for us.** An ensemble score does not isolate which APN-head modification helps. Its competition evaluation differs from our bird-only focal evaluation.

**Why it matters to us.** Provides task context and motivates explicit reporting of classes, splits and individual changes. We do not treat 0.936 as directly comparable with our focal AUC.

## 2. Methods behind our experiments

### Self-training with Noisy Student

**Reference:** Xie et al. (CVPR 2020), *Self-training with Noisy Student improves ImageNet classification*. [Paper](https://arxiv.org/abs/1911.04252).

**What they did.** Generated teacher pseudo-labels, trained a student using labeled and pseudo-labeled examples with injected noise, and iterated the process.

**Gap / limitation for us.** Pseudo-labels may propagate errors. Confidence and agreement do not guarantee correctness on domain-shifted audio.

**Why it matters to us.** Motivates v1's unlabeled-soundscape experiments: confidence weights, local/global agreement weights and prototype updates. The two heads share a backbone and are not independent sources of evidence.

### Squeeze-and-Excitation Networks

**Reference:** Hu et al. (CVPR 2018), *Squeeze-and-Excitation Networks*. [Paper](https://arxiv.org/abs/1709.01507).

**What they did.** Learned feature-channel dependencies and used them to recalibrate channel responses.

**Gap / limitation for us.** Image-network results do not establish benefit after a frozen audio encoder or before cosine prototype matching.

**Why it matters to us.** The v3 SE gate averages patches, produces channel weights and multiplies them into the original feature map before prototype matching. It is a final architecture family. Our ROC-AUC evidence is documented in [v3 results](v3_se_and_slot_attention.md), separately from the original paper's findings.

### Object-Centric Learning with Slot Attention

**Reference:** Locatello et al. (NeurIPS 2020), *Object-Centric Learning with Slot Attention*. [Paper](https://arxiv.org/abs/2006.15055).

**What they did.** Formed task-dependent slots through repeated competitive attention over perceptual features, studying object discovery and property prediction.

**Gap / limitation for us.** Audio slots need not correspond to distinct birds or background sources. Low slot usage in BGS is our observation, not a finding attributed to this paper.

**Why it matters to us.** BGS builds background representations that compete with class-prototype matches. SLOT classifies slot representations with matching and reconstruction losses. Neither improved recorded ROC-AUC over V0 in our run.

## 3. How the literature led to the research sequence

| Stage | Question motivated by prior work | Our experiment | What led to the next stage |
|---|---|---|---|
| **EDA** | How different are the available audio domains? | Audit labels, support, sources, sessions and acoustic properties. | Limited labeled soundscapes and domain differences inform the experiment design. |
| **v1** | Can unlabeled audio improve an APN-style model? | Compare human-only training, confidence-weighted pseudo-labels, agreement weighting and prototype updates. | Small reported gains did not close the soundscape gap; test coverage was limited. |
| **v2** | Which changes preserve useful pretrained information? | Grouped cross-validation and V0–V6 ablations of capacity, freezing, adaptation and augmentation. | Focal and soundscape performance diverged, motivating targeted focal experiments. |
| **v3** | Can feature reweighting or dynamic slots improve focal recognition? | SE, BGS and SLOT with internal and published references, using ROC-AUC. | SE improved reported AUC; slot specialization and external paired comparisons remain open questions. |

## 4. Supporting methods

The implementation also cites [Asymmetric Loss for Multi-Label Classification](https://arxiv.org/abs/2009.14119) for the masked classification loss, and [Parameter-Efficient Transfer Learning for NLP](https://arxiv.org/abs/1902.00751) as motivation for small adaptation modules. The residual feature adapter is a project implementation, not an exact reproduction of the NLP architecture.

## 5. Scope of the contribution

The project applies established methods and examines their behavior in a specific bioacoustic prototype classifier. It does not claim to invent self-training, SE or Slot Attention. Focal ROC-AUC gains do not establish soundscape improvements, semantic interpretability of every prototype, or competition leaderboard superiority.

Recorded scores come from the supplied project materials; the literature supplies motivation and method context. The early v1 code predates the reported fixes, as explained in [v1 provenance](v1_self_labeling.md). Paired significance against published external baselines remains to be established using real aligned predictions. The final architecture families remain **SE and Slot Attention**, and the reported metric remains **ROC-AUC**.
