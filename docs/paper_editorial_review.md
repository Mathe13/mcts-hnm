# Paper review against saved experimental results

Updated on 2026-12-01 from repository revision `b840790`. This is an editorial and numerical review of existing observations. It does not rerun training, alter raw results, or add independent experimental replications. The manuscript remains in English. Its abstract names both regimes in the opening sentence: frozen embeddings in Tier 1 and end-to-end ResNet-18 fine-tuning in Tier 2. The frozen apple comparison is identified separately.

## Original GiantHunter publication

The reference now identifies the published article by Fuchuan Qu, Cheng Peng, Jiaojiao Guan, Donglin Wang, Yanni Sun, and Jiayu Shang: [GiantHunter: accurate detection of giant virus in metagenomic data using reinforcement-learning and Monte Carlo tree search](https://academic.oup.com/bioinformatics/article/41/Supplement_1/i30/8199392), *Bioinformatics* 41, Supplement 1, i30–i39, DOI `10.1093/bioinformatics/btaf239`. The previous entry had incorrect authors, title, issue, and pagination. The citation key is preserved.

The publisher page did not return full text through the web reader. The published article was checked using its [Europe PMC full-text XML](https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12261416/fullTextXML), including its bibliographic front matter, methods, and tables. The arXiv preprint was also consulted, but the published version takes precedence.

The manuscript distinguishes the original sampler ablation, the original tool-level inference comparison, and the current CIFAR-100 experiments. Section references and equation references identify the sampling rules inherited from GiantHunter. Min-Max normalization, Dual-Stream batching, and entropy-quantile subdivision are identified as additional choices. No genomic effect size or runtime gain is transferred to the visual experiments.

## Evidence and numerical checks

The earlier verification file covers 90 binary sampler records, 10 hierarchy records, and 20 multiclass records selected by their campaign run IDs, plus a 16-cell sensitivity grid. The present review checks those numerical summaries against saved outcomes and verifies the 464 raw-result hashes in `paper/result_verification.json`. Historical runs outside those campaign selections remain excluded from the principal estimates.

Tier 2 contains 60 fine-tuning records, covering apple, beaver, and rocket, and 20 frozen-backbone records on apple. Each setting has seeds 42–46 and nine retained positive training images. Training histories, update counts, and validation-selected steps agree within all 80 records. The numerical entries of the three existing Tier-2 tables reproduce from the saved records.

The new `paper/conservative_review_verification.json` retains Tier-2 means and sample SDs, paired differences, unadjusted paired-t intervals, exact signed-rank probabilities, nominal pooled tests, and input hashes. Classwise exact signed-rank probabilities were independently checked by enumerating the 32 sign assignments. This verifies the arithmetic under the test's assumptions; it does not establish those assumptions or create more observations.

## Changes to interpretation

| Finding | Revision |
| --- | --- |
| The repository contains a versioned study roadmap, specifications, implementation tasks, and verification reports. | The paper states its hypotheses directly; development-history details remain in the repository specifications. |
| Tier-1's 12-test correction family compares methods against Enhanced. | The discussion no longer treats it as testing every contrast required for superiority of Strict over Uniform and OHEM. |
| Tier-2 pooled tests treat 15 class–seed pairs as observations. | The paper identifies them as nominal, exploratory tests conditional on unverified independence/exchangeability assumptions. Correction is local to three comparisons within a metric and protocol. |
| Validation-selected AUPRC contrasts do not reject. | The abstract and conclusion no longer claim that differences vanish, peaks are equal, or the samplers are equivalent. |
| The frozen comparison changes augmentation, evaluation cadence, and GPU hardware. | It is described as a protocol comparison. It does not identify the causal effect of backbone adaptation. |
| Some sampler rankings change with target, metric, and checkpoint. | H2 and H3 receive qualified descriptions; the paper does not claim an established stable ordering. |
| Suggested explanations invoked regularization and adaptation-induced variance. | Those claims are removed. The available records do not isolate those mechanisms or a benefit under smaller validation sets. |

The new classwise Tier-2 AUPRC table reports mean paired differences, sample SDs, unadjusted paired-t intervals, and exact two-sided signed-rank tests. None of those exact tests is below 0.05. Five nonzero pairs cannot yield a two-sided exact signed-rank p-value below 0.0625. Some unadjusted t intervals exclude zero, so the paper states the inferential assumptions instead of treating either procedure as an unconditional verdict.

The frozen-backbone table now includes sample SDs. Its Strict final AUPRC is 0.729 ± 0.021 and its validation-selected AUPRC is 0.763 ± 0.016. Both are conditional on this target, protocol, split, and five seeds.

## Reproducibility limitations

The historical manifest has 118 source entries: 115 match, the confusion matrix and its sidecar are missing, and `paper_metadata.yaml` differs. That metadata file had already changed in `9c867c0` through an author-email update. This review also replaces its unsupported old abstract and copies the author names already present in the manuscript; no email address is invented for the second author. The historical manifest is preserved as an export record.

The exported Ward dendrogram is omitted from the revised PDF because its source matrix cannot be checked. The saved numerical hierarchy comparison remains reported, with the topology confound disclosed. A historical figure is not treated as proof of the missing source data.

Fine-tuning records identify `9c867c0`, which lacks the Tier-2 training module. The notebook supports injecting an embedded module into an older checkout. Frozen records identify `6911b5f`; neither campaign stores an executed-module hash or working-tree diff. The saved revision therefore cannot fully authenticate the training source. Pilot per-run outcomes are absent from the committed Tier-2 campaign files. cuDNN benchmarking is enabled, so seeds do not ensure bitwise reproducibility.

The paper's seed-based intervals condition on one fixed split. They do not measure uncertainty over repeated splits or over a population of target classes. No new training or missing-data reconstruction was performed.

## Artifact maintenance

The source and PDF are revised together. `paper_metadata.yaml` now agrees with the manuscript's abstract and author names. Raw results, the historical manifest, and the earlier verification JSON are unchanged.

The rendered running header says “Working manuscript”; the template's “Under Review” label is not retained as an unverified submission-status claim.

The existing Tier-2 exporters were checked before the editorial table changes. The frozen exporter still produces means without SDs, and the pooled exporter uses the older caption. Their output would overwrite these editorial improvements; the comments in the revised tables identify that boundary. The classwise table is a publication reanalysis with its unrounded inputs and calculations retained in the new verification JSON. No training or exporter behavior is changed by this paper-only revision.

## Validation

The selected publication, provenance, Tier-2, and metadata checks passed: 28 tests, with two numerical-precision warnings from synthetic constant-difference fixtures. The revised LaTeX builds with BibTeX; the final log has no undefined references or overflowing boxes. The frozen and classwise tables were visually inspected in the rendered PDF. Text inspection found no suspicious invisible Unicode; the deterministic cleanup pass made no changes.

## Reinforcement-learning terminology

A subsequent terminology clarification attributes the RL framing to GiantHunter Sections 2.1–2.2 and describes this implementation as adaptive, non-stationary hierarchical bandit-inspired sampling. Binary loss feedback and exponential smoothing are tied to the original Equations (2) and (3); the multiclass reward is identified as an extension. The manuscript distinguishes immediate difficulty estimates from a learned long-term return, and the class hierarchy from simulated future training trajectories. Bandit methods provide a connection to RL, without establishing a formal stationary-bandit or Markov-decision-process formulation for this implementation.

The abstract and conclusion state the limited scope, the metadata abstract is synchronized, and the unqualified RL keyword is replaced with Adaptive Sampling. Supervised classifier fine-tuning in Tier 2 is distinguished from learning a sampler policy that maximizes future training benefit. This clarification changes terminology and interpretation, with the numerical results, equations, and experimental records preserved.

Follow-up validation: the metadata loader test passed, LaTeX/BibTeX compiled without undefined references or overflowing boxes, and direct comparisons confirmed that the Results section, displayed equations, existing labels, tables, and experimental records were preserved.

## Submission version

The submission now uses the unmodified public PRIMEarxiv style: single column, 10-point Times body text and the style's original geometry and spacing. The style was obtained from a public mirror because a direct Overleaf package download was unavailable. Recompiling the example source shown on the suggested Overleaf page reproduced the official PDF's three pages and whitespace-normalized text; inspected font families and paragraph coordinates matched. The style source and hash are recorded in `paper/submission_verification.json`.

`paper/main.pdf` has seven content pages followed by one reference-only page, without appendices. The prior manuscript is retained as `paper/full_report.tex` and `paper/full_report.pdf`, using the preserved local style under the name `PRIMEarxiv-report.sty`. Its source differs only in that package name.

Four new tables retain every principal sampler, all three binary retention settings, all multiclass composition controls, all three fine-tuning targets, the frozen apple comparison, the full mechanism factorial, the Ward comparison, and all four checkpoint/threshold protocols. AUPRC is the Tier-2 table metric; F1 remains in the Tier-1 binary, ablation, and evaluation-protocol tables. Multiclass reporting retains Top-1 and worst-ten-class recall. FPR@95, Macro-F1, separate statistical tables, and secondary diagnostics remain in the complete report. Sensitivity and cost findings remain in the article, with sensitivity and method figures. Inferential caveats and adverse results remain explicit.

Validation checked 90 metric cells against the original verified tables, including the exact fraction-to-percentage conversion for ablation F1. All four displayed equations are preserved. The original tables, raw records, and earlier numerical verification files are unchanged. Both manuscript versions compile without undefined references or overflowing boxes. The submission pages were visually inspected; metadata and manuscript-syntax checks passed (two tests). The abstract and keywords in `paper_metadata.yaml` match the short article. Existing exporters do not generate the four new editorial tables.
