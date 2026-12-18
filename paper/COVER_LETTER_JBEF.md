Dear Editors of the *Journal of Behavioral and Experimental Finance*,

Please find enclosed our manuscript entitled **"Weights Store Competence, Residual Streams Carry State: Bidirectional Control, Diversity Collapse, and Drawdown Sensitivity of Financial Biases in Sparse MoE Language Models"** for consideration as a Full-Length Article in the *Journal of Behavioral and Experimental Finance*.

**Why this paper fits *JBEF*:**
Large language models (LLMs) are rapidly becoming both retail wealth-advisory tools and synthetic agents in experimental finance. Yet two urgent behavioral-finance questions remain unresolved: (1) how to suppress inherited investor biases such as the disposition effect without impairing basic economic dominance (FOSD) or retraining models from scratch, and (2) why static behavioral fine-tuning (such as *Nature* 2025's *Centaur*) fails to capture cross-investor heterogeneity and path-dependent drawdown risk aversion.

Grounded in Prospect Theory, realization utility, experience effects, and neurofinance, this paper proposes and tests an architectural separation—*weights store stable competence, whereas the residual stream carries dynamic cognitive state*—on a frontier 55.98B sparse MoE LLM (`Qwen/Qwen4-35B-A3B`). Across a strictly leak-free out-of-distribution behavioral finance suite, causal 4-stream ablations, and 20 matched 60-period Monte Carlo trajectories, we report four empirically grounded findings:
1. A lightweight residual-stream steering vector (1.3 MB) extracted solely from static lotteries bidirectionally modulates OOD stock-holding disposition effects (+58% / -73%) while strictly Pareto-dominating router-frozen LoRA weight negation (which collapses FOSD accuracy to chance, 0.52). Classic linguistic framing remains largely orthogonal.
2. Positive static Behavioral LoRA matches population-average human choices ($W_1 = 0.0816$) only by driving 25-persona homogenization (PC1 variance share) from 0.569 to 0.897—documenting a *Static SFT Diversity Trap*.
3. Causal 4-stream Hyper-Connection ablations demonstrate that steering Stream 1 alone (320 KB) achieves statistically significant reverse debiasing (-63%, $p = 0.0175$) with statistically zero FOSD ($p = 0.693$) or fluency degradation.
4. Coupling realized portfolio drawdowns to live steering strength induces significant portfolio-level flight-to-safety across 20 matched paths (deep-drawdown equity allocation drops from 0.637 to 0.200; overall allocation and max drawdown $p = 0.0001$), carefully distinguished from single-stock disposition-effect holding of losers.

All claims are strictly bounded to our single-architecture white-box study, and all code, adapter weights, steering vectors, causal ablation logs, and replication data are publicly available at:
https://github.com/JimmyWangJimmy/open-source-qwen4-behavioral-steering

This manuscript is original, has not been published elsewhere, and is not under consideration by any other journal. There are no conflicts of interest to declare.

Thank you for your time and consideration.

Sincerely,  
**Jiaming Wang**  
School of Economics and Management / Shenzhen International Graduate School  
Tsinghua University  
Email: jiamingwang@tsinghua.edu.cn
