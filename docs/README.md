# Lexical Parroting, Spectral Filtering, or Dynamical Semantics? Disentangling In-Context Mechanisms in Time Series Foundation Models

> **Project Positioning:** A mechanistic interpretability research blueprint targeting ICML / NeurIPS / ICLR main tracks (or TMLR Featured Certification). Approaching from the intersection of Information Retrieval (IR) and Transformer/SSM sequence circuits, this work formalizes and answers a foundational question: **During in-context learning (ICL), do Time Series Foundation Models (TSFMs) perform surface-level Patch N-gram prefix matching, parametric vocabulary lookup, linear spectral state filtering, or genuine semantic inference over underlying Data-Generating Processes (DGPs)?**

---

## 1. Four-Act Storyline

We structure the narrative as a four-act progression: **Counter-intuitive Paradox $\rightarrow$ Dual-Pathway IR Theory $\rightarrow$ Causal Sculpting via Controlled Pretraining $\rightarrow$ Semantic Ceiling Probing & Training-Free Mitigation**.

1. **Act I: The Copy Paradox & Architectural Divergence**
   Recent consensus holds that zero-shot TSFMs rely heavily on "Context Parroting" analogous to Induction Heads in Large Language Models (LLMs). Yet on the simplest periodic task—continuing a noiseless sinusoid—when a tone completes an integer number of cycles per 32-sample patch (Copy Bands, $\Delta = 0$), forecasting reduces to trivial single-token repetition `[A] [A]...[A] -> [A]`. Paradoxically, attention-based TSFMs such as TimesFM 2.5 and Timestral fail disproportionately on these exact copy bands while succeeding on fractional frequencies (Rotation Bands, $\Delta \neq 0$) that require cross-patch phase rotation. Meanwhile, `ci-proto`, a newly released TSFM sharing the exact same 32-sample non-overlapping patch grid and residual MLP tokenizer—but replacing causal Softmax Self-Attention with a Mamba-3 linear state-space recurrence—exhibits virtually no copy-band generalization gap. This directly inverts the classic NLP intuition that "Transformers outperform State Space Models (SSMs) at copying."
2. **Act II: Dual-Pathway Lexical Retrieval & The Zero-IDF Short-Circuit**
   Treating 32-sample patches as continuous-valued tokens, we show that attention-based TSFMs do not infer continuous phase-rotation dynamics; rather, they rely on a **cascaded dual-pathway retrieval mechanism**:
   * **Primary Pathway (In-Context N-gram KV Retrieval):** When context patches exhibit high mutual discriminability (positive continuous Inverse Document Frequency, $\widetilde{\text{IDF}} > 0$, e.g., a 4-gram cycle `[A] [B] [C] [D]...`), RoPE self-attention performs prefix matching to copy the historical successor patch. Stretching the patch-level rotation period so the context falls short of a full token cycle ($L \le M$), or superposing two tones to delay surface alignment until their least common multiple ($L \le \text{LCM}(M_1, M_2)$), induces sharp, step-like **Context Recall Cliffs**.
   * **Fallback Pathway (Parametric Vocabulary Lookup):** When the input degenerates into an identical sequence `[A] [A]...[A]`, $\widetilde{\text{IDF}} = 0$. Because Softmax constrains attention weights over valid tokens to sum to unity on the probability simplex, cross-position self-attention algebraically short-circuits into a length-invariant single-token feedforward map $f_\Theta([\text{A}])$. Stripped of in-context retrieval, the model exposes the optimization schedules and SNR-driven Wiener shrinkage baked into its weights from red-spectrum pretraining corpora. Only frequencies aligned with integer sub-multiples of the patch grid ($32/b \in \{32, 16, 8, 4\} \iff b \in \{1, 2, 4, 8\}$, common calendar/grid periods) survive as "in-vocabulary" tokens, whereas non-divisible periods (e.g., $b = 7$, or $32/7 \approx 4.57$ samples/cycle) fall into Out-of-Vocabulary (OOV) notches.
   * **Contrasting Circuit (Complex Linear SSM):** Mamba-3 lacks probability-simplex normalization across time. Under identical inputs, its unnormalized linear recurrence accumulates energy along a geometric series toward a steady-state fixed point, while its complexified eigenvalues treat $\Delta = 0$ as the smooth continuous limit $R(\Delta) \to I$ of a 2D rotation operator—completely avoiding the pathway-switching cliff.
3. **Act III: Causal Sculpting from Scratch via Controlled Pretraining**
   Using a lightweight, fully controlled pretraining pipeline (GLU Patch Encoder + 2-layer RoPE Transformer vs. 2-layer Complex Linear SSM), we sample tones continuously over $b \sim \mathcal{U}(0.25, 15.5)$ while carving out zero-power spectral notches (e.g., zeroing power in $b \in [6.75, 7.5]$, spanning both the copy band $b=7.0$ and rotation band $b=7.25$). We causally demonstrate that the RoPE Transformer generalizes zero-shot to the unseen OOV rotation band $b=7.25$ via its induction circuit, yet suffers a surgical notch at the equally unseen copy band $b=7.0$—and that swapping the corpus notch relocates the copy failure to $b=8.0$ on command, whereas the SSM backbone bridges both notches smoothly.
4. **Act IV: Probing the Semantic Ceiling & Training-Free De-alignment**
   Using constant-envelope Circle Map phase-modulated signals—where $>99\%$ of spectral power remains locked onto a fixed carrier while latent phase-transition harmonics $m \in \{0, 1, 2, 3\}$ vary—we test whether either architecture achieves true DGP semantic inference beyond linear spectral filtering. Finally, we demonstrate "patch-alignment backfire" on real quasi-periodic series (clinical ECG and periodic event-stream counts) when their dominant period hits 32 samples, and introduce a 5-line, training-free **Inference-Time De-alignment Wrapper** that eliminates copy notches via slight proportional resampling.

---

## 2. Core Hypotheses & Three-Tier Capability Taxonomy

### 2.1 Three Falsifiable Hypotheses

* **Hypothesis H1 (Dual-Pathway Lexical Retrieval in Attention TSFMs):** Patch-based RoPE Softmax-Attention TSFMs primarily execute **surface patch-level N-gram key-value retrieval** during zero-shot forecasting rather than Bayesian parameter identification of the underlying differential/difference equation. When the context query has positive discriminability ($\widetilde{\text{IDF}} > 0$) and a historical match exists, the model routes through in-context copying; when identical tokens drive $\widetilde{\text{IDF}} \to 0$, Softmax simplex normalization short-circuits cross-patch attention, forcing fallback to a single-patch parametric lookup governed by pretraining spectral power and SNR shrinkage.
* **Hypothesis H2 (Continuous Linear Filtering in Complex SSM TSFMs):** Mamba-3 TSFMs (e.g., `ci-proto`) eliminate pure-tone copy-band notches not because finite state memory forces universal Bayesian semantic compression, but because unnormalized exponential-trapezoidal recurrences with complex rotational states natively instantiate **first-order parameterized linear oscillator banks**, making $\Delta = 0$ a continuous limit of $R(\Delta)$. Conversely, on non-rotational, high-entropy discrete cycles of arbitrary random OOV motifs with large period $K$, fixed-state linear mixing will suffer memory crowding and waveform blurring earlier than exact KV-cached Attention, yielding a **Double Dissociation**.
* **Hypothesis H3 (Absence of Non-Linear DGP Semantic Inference):** The true dividing line between lexical waveform matching, spectral filtering ("Fourier BM25"), and DGP semantic inference lies in **iso-spectral nonlinear phase transitions**. Faced with non-repeating patch trajectories whose instantaneous angular velocity varies nonlinearly with latent phase, both current Attention and linear SSM TSFMs fail to infer the nonlinear transition operator in-context, degrading to local constant-frequency extrapolation or nearest-neighbor interpolation.

### 2.2 Three-Tier IR-to-Time-Series Capability Taxonomy

The table below maps classical Information Retrieval paradigms onto mechanistic time-series forecasting regimes (architectural placements reflect working hypotheses grounded in our theoretical and preliminary empirical findings):

| IR Retrieval Paradigm | Time-Series Representation & Matching Target | Core Invariances | Falsifiable Failure Fingerprint | Expected Architectural Regime |
| :--- | :--- | :--- | :--- | :--- |
| **Level 1: Surface N-gram Prefix Match** (Order-sensitive lexical matching) | Normalized time-domain patch vector (isometric to local complex DFT: locks amplitude & phase) | Global affine scaling $(\mu, \sigma)$ only | 1) `1-gram` identical sequence triggers $\widetilde{\text{IDF}}=0$ short-circuit to parametric weights; 2) Slow rotation exhibits $L > M$ recall cliff; 3) Two-tone sum exhibits $L > \text{LCM}(M_1, M_2)$ alignment cliff | **Softmax Attention TSFMs** (e.g., TimesFM 2.5, Timestral) dominant ICL pathway |
| **Level 2: Spectral BM25 / Linear State Filter** (Frequency bag-of-words / constant-rate phasor bank) | Local power spectral density $|\hat{X}(\omega)|^2$ & constant-velocity complex phasors $z_t = \rho e^{i\omega t} z_0$ | Cross-patch phase shifts, $\Delta \to 0$ limit, and multi-tone incommensurate linear superpositions | Degrades to local constant-rate linear rotation under iso-spectral signals with cross-frequency phase coupling or state-dependent angular velocity (Chirp or Circle Map $m \ge 1$) | **Complex Linear SSM TSFMs** (e.g., Mamba-3 based `ci-proto`) expected ceiling |
| **Level 3: Semantic Search & Operator Rollout** (Latent DGP identification) | Latent state space & nonlinear transition operator $\mathcal{T}_\theta: s_t \mapsto s_{t+1}$ via $p(\theta \mid x_{1:T})$ | Unvisited phase-space regions, non-repeating surface trajectories, and out-of-hull impulses | Degrades smoothly only below information-theoretic identifiability thresholds or network approximation capacity | Analytical / task-aware solvers; likely unreached by current zero-shot TSFMs |

---

## 3. Preliminary Evidence & Cross-Disciplinary Literature Review

### 3.1 Three Pillars of Preliminary Empirical Evidence

**Pillar A: "Copying is Harder than Rotation" & Internal Ring Geometry (Workshop Findings)**
Evaluating 32-step continuations from 512-step contexts (sixteen 32-sample patches) across 60 frequency bands $b \in \{0.25, 0.5, \dots, 15\}$ and 16 uniform initial phases reveals a striking inversion. Integer bands ($\Delta = 0$) require merely copying the last input patch, whereas fractional bands ($\Delta \neq 0$) require phase rotation. Yet TimesFM 2.5 fails ($\text{NMSE} > 0.5$) on 9 of 15 copy bands (median NMSE $0.674$) versus only 2 of 45 rotation bands (median NMSE $0.072$); Timestral fails *exclusively* on copy bands (performing worse than both $b \pm 0.25$ rotation neighbors on 14 of 15 integer bands), while Chronos-Bolt degrades broadly toward higher frequencies. Orthogonal spectral decomposition ($E_{\text{total}} = E_{\text{gain}} + E_{\text{phase}} + E_{\text{aniso}} + E_{\text{out}}$) shows that errors concentrate overwhelmingly in-band ($E_{\text{in}} > E_{\text{out}}$ on 100% of bands with $\text{NMSE} \ge 0.05$). Across 6 of TimesFM's 11 failing bands, a single per-band complex scalar gain $\hat{\kappa}_b$ removes $79\%$ to $97\%$ of held-out in-band error. Probing TimesFM's final-layer last-token state $p_{20}$ shows that while input tokenizer states $p_0$ trace exact 2D phase rings ($R^2 > 0.994$), $p_{20}$ rings distort on failing bands—yet a cross-block linear Ridge reader still recovers target phasors better than both the model and a shuffled-target control on 10 of 11 failing bands, and the forecast head maintains near-unit local diagonal sensitivity to radial and tangential perturbations. Crucially, in a controlled out-of-distribution grid decoupling frequency $b$ from artificial per-patch phase jumps $\Delta$, injecting non-zero phase jumps $\Delta \neq 0$ at integer bands $b \in \mathbb{Z}$ *reduces* Timestral's error to $0.061$—strong evidence that breaking token identity (`[A] [A]...` $\to$ `[A] [B] [C] [D]...`) re-engages in-context retrieval even at the cost of physical waveform discontinuities.

**Pillar B: Disentangling Signal Power Schedules, Wiener Shrinkage, and Latent Map Complexity (Companion Blogpost Findings)**
Holding a 2-layer RoPE Patched Transformer (GLU patch encoder, RoPE causal backbone, linear patch head, plain SGD) completely fixed and manipulating only the synthetic DGP isolates three distinct mechanisms routinely conflated under "frequency bias":
* **Signal Power Governs Optimization Schedules:** Randomly permuting an $8$-tier ($128\times$) power ladder across 32 noiseless tones reveals that learning speed tracks allocated band power via an inverse power law $t \propto P^{-1.083}$ ($R^2 = 0.999$), correlating at $\rho = -0.992$ with log-power versus $-0.090$ with frequency position.
* **Red Spectra + Broadband Noise Bake Wiener Shrinkage into Weights:** Real forecasting benchmarks (Monash Traffic, Electricity, Solar, M4 Hourly) follow steep red spectra with strongest-to-weakest band power ratios spanning $497\times$ to $42,783\times$. Adding flat broadband white noise imposes low SNR on weak bands, stretching Transformer convergence by $7.1\times$ and baking an SNR-governed linear Wiener shrinkage floor $s_b \approx \frac{N\gamma_b}{1 + N\gamma_b}$ directly into model parameters—**an attenuation that persists even when probed on completely noiseless contexts**. This explains why falling back to parametric weights on copy bands exposes sharp amplitude collapse (`collapse` bands) or uncalibrated phase/gain offsets (`calibration` bands) at low-prior frequencies.
* **Latent Map Complexity Independently Triggers Classical Spectral Bias:** Driving oscillator phases via a constant-envelope Circle Map $\theta(t+1) = \theta(t) + \omega + \sum_{j=1}^m \gamma_j \sin(j\theta(t) + \phi_j)$ varies latent transition harmonic order $m \in \{0, 1, 2, 3\}$ while keeping total signal power constant and off-carrier spectral leakage below $1\%$. Higher $m$ monotonically slows learning and raises asymptotic error, providing an exact iso-spectral testbed to separate spectral matching from DGP rule inference.

**Pillar C: Natural Controlled Architectural Contrast with Mamba-3 (`ci-proto`)**
`ci-proto` pioneers pure linear recurrences (Mamba-3) along the time axis for TSFMs, achieving Pareto-optimal accuracy and speed on `fev-bench`. Preliminary pure-tone sweeps show that `ci-proto` exhibits no copy-band notch gap. Because `ci-proto` matches TimesFM 2.5 and Timestral across nearly every peripheral design choice in univariate mode (where its cross-variate self-attention reduces to an identity pass), it isolates the temporal sequence mixer as the primary causal variable:

| Model | Patch Size $P$ & Tokenizer | Normalization | Temporal Sequence Mixer (Core Variable) | Output Head & Loss | Pure-Tone Behavioral Signature |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **TimesFM 2.5** | $P=32$, Shared Residual MLP | Global mean-std | 20-layer Decoder-Only **RoPE Softmax Self-Attention** | Linear point / quantile head | Succeeds on most rotation bands; fails on 9/15 integer copy bands (sharp notches) |
| **Timestral** | $P=32$, Residual MLP | Global `arcsinh` | Causal **RoPE Self-Attention** + DHF Forecast-Token attention | Linear quantile head | Succeeds on 45/45 rotation bands; fails *only* on integer copy bands (14/15 worse than neighbors) |
| **Chronos-Bolt** | $P=16$, MLP block embedding | Instance mean scaling | T5 Encoder-Decoder (log-bucketed relative bias **Softmax Attention**) | Direct multi-step quantile head | Broad high-frequency attenuation; severe amplitude collapse above $b \approx 9.5$ |
| **ci-proto** | $P=32$, Shared Residual MLP (+ mask) | Global `arcsinh` | **Mamba-3 Linear Recurrence** (complex rotational states + exponential-trapezoidal discretization) | 9-quantile linear head (Pinball loss) | Flat, near-zero error across both copy and rotation bands in preliminary sweeps |

### 3.2 Literature Connections: LLM Circuits & TSFM Interpretability

#### A. Mechanistic Circuits in LLMs and Sequence Models
* **Induction Heads & Prefix Matching (Olsson et al., 2022):** In-context pattern completion `[A][B]...[A] -> [B]` in two-layer causal Transformers emerges via composition between a *previous-token head* (shifting token $j$'s representation into position $j+1$'s key) and an *induction head* (matching query `[A]` against shifted keys to copy value `[B]`), operating independently of memorized unigram/bigram corpus statistics.
* **Copying Theorems & The Hidden Unique-Anchor Assumption (Jelassi et al., 2024):** *Repeat After Me* proves that two-layer Transformers copy exponentially long strings using logarithmic parameters via position-hashed N-gram matching, whereas fixed-dimensional Generalized SSMs are bottlenecked by finite state memory capacity. Crucially, however, Section 2.2 of Jelassi et al. relies on an explicit precondition: **no repeated N-grams occur within the string so that prefix anchors remain uniquely identifiable**. Our work uncovers the exact dual pathology in continuous patched signals: when signal periodicity locks onto the patch size, the context collapses into a maximally repeated `1-gram` (`[A][A]...[A]`), destroying anchor uniqueness and causing Softmax Attention to fail precisely where linear SSMs thrive.
* **Mamba-3 Complexification & Exponential-Trapezoidal Discretization (Lahoti et al., 2026):** While Mamba-1/2 rely on first-order Euler discretization and strictly real positive eigenvalues (unable to track oscillatory phase rotation natively), Mamba-3 (ICLR 2026) introduces (i) **complexified state spaces** implemented via data-dependent RoPE equivalences that equip hidden states with 2D oscillatory rotation dynamics, and (ii) **second-order exponential-trapezoidal discretization**, coupling $\mathbf{x}_{t-1}$ and $\mathbf{x}_t$ directly inside each recurrence step with $\mathcal{O}(\Delta_t^3)$ local truncation error.

#### B. Memorization, Parroting, and Inductive Biases in TSFMs
* **Context Parroting Baseline (Zhang & Gilpin, 2026):** Demonstrates across 135 chaotic dynamical systems that searching the context for the nearest Euclidean motif to the final window and copying its continuation outperforms Chronos, TimesFM, and Moirai, with context-scaling exponents governed by fractal attractor dimension. Unlike sliding-window Simplex Projection, however, patched TSFMs parrot over *discretized non-overlapping tokens* via Softmax Attention—giving rise to the grid-locked Zero-IDF short-circuit we identify.
* **Sharp Parroting Heads in TSFMs (Bao et al., 2026):** Identifies low-entropy "sharp attention heads" and induction heads in Chronos and related TSFMs that execute narrow-bandwidth kernel regression (motif copying) and enforce seasonal lags.
* **Pretraining Memorization Attribution (Han et al., 2026, *TimeCanary*):** Injects randomized sinusoidal canary mixtures into training data and detects statistically significant training-data memorization in TimesFM 2.5 (200M) and Toto 2.0 (paired attribution rate $0.956$), confirming that TSFM MLP weights store a lossy dictionary of pretraining spectral/waveform priors.
* **Patch Tokenizer Spectral Biases & Fundamental Blind Spots (Yu et al., 2025; Potosnak et al., 2025; Ghoroghchian et al., 2026):** Yu et al. prove that continuous MLP patch encoders map nearby frequencies into shared low-rank subspaces and distant frequencies into nearly orthogonal subspaces; Potosnak et al. and Ghoroghchian et al. (*Foundations without Fundamentals*) catalog zero-shot compositional and unit-test failures where naive fine-tuning induces catastrophic trade-offs. Meanwhile, *ForecastPFN* (Dooley et al., 2023) frames synthetic pretraining as approximate Bayesian posterior predictive inference—a claim our $\text{LCM}$ and Circle Map experiments directly test on production TSFMs.

---

## 4. Theoretical Framework & Sketch Proofs

### 4.1 Formalizing IR Primitives in Patched TSFMs: Query, Document, and Continuous $\widetilde{\text{IDF}}$

Partition a univariate context $x_{0:LP-1} \in \mathbb{R}^{LP}$ into $L$ non-overlapping patches of length $P$:
$$\mathbf{p}_t = \big(x_{(t-1)P}, \dots, x_{tP-1}\big)^\top \in \mathbb{R}^P, \qquad t \in \{1, \dots, L\},$$
mapped via global affine/arcsinh normalization and patch encoder $\mathcal{E}: \mathbb{R}^P \to \mathbb{R}^D$ to initial states $\mathbf{h}_t^{(0)} = \mathcal{E}(\tilde{\mathbf{p}}_t)$.

When forecasting $\hat{\mathbf{p}}_{L+1}$, an $n$-gram in-context induction circuit ($n \ge 1$) dynamically treats **the current context itself as a retrieval corpus $\mathcal{C}_{\text{ctx}}$**:

| IR Primitive | In-Context Retrieval Pathway | Parametric Fallback Pathway |
| :--- | :--- | :--- |
| **Corpus ($\mathcal{C}$)** | Historical context windows possessing an observed continuation: $\mathcal{C}_{\text{ctx}} = \{d_j\}_{j=n}^{L-1}$, size $N_{\text{doc}} = L - n$ | Pretraining priors compressed into MLP and forecast-head weights $\Theta$ ($\mathcal{C}_{\text{train}}$) |
| **Query ($q$)** | Final $n$-patch suffix $\mathbf{p}_{L-n+1:L}$ immediately preceding the forecast origin ($n=1 \implies \mathbf{p}_L$) | Final-position hidden vector $\mathbf{h}_L$ carrying strictly local single-patch geometry after attention short-circuiting |
| **Document Key ($k_j$)** | Historical $n$-gram prefix $\mathbf{p}_{j-n+1:j}$ at lag $j \in \{n, \dots, L-1\}$ (routed into position $j+1$'s Key via previous-token heads) | First-layer MLP weight rows acting as prototype waveform detectors |
| **Posting Payload ($v_j$)** | Observed historical continuation patch $\mathbf{p}_{j+1}$ (stored in position $j+1$'s Value vector) | Default next-patch waveform template projected by MLP second layer and linear output head |

Let $\tilde{\mathbf{q}}$ and $\tilde{\mathbf{k}}_j$ denote unit-norm query and historical document key embeddings, and define the Gaussian kernel match score with temperature $\tau > 0$:
$$m_j(\mathbf{q}) = \exp\!\left(-\frac{\|\tilde{\mathbf{q}} - \tilde{\mathbf{k}}_j\|_2^2}{2\tau}\right) \in (0, 1],$$
where $m_j(\mathbf{q}) = 1$ iff $\tilde{\mathbf{k}}_j = \tilde{\mathbf{q}}$. We define **Continuous In-Context Document Frequency ($\widetilde{\text{DF}}$)** and **Continuous In-Context Inverse Document Frequency ($\widetilde{\text{IDF}}$)** as:
$$\widetilde{\text{DF}}(\mathbf{q}; \mathcal{C}_{\text{ctx}}) = \sum_{j=n}^{L-1} m_j(\mathbf{q}) \in (0, N_{\text{doc}}], \qquad \widetilde{\text{IDF}}(\mathbf{q}; \mathcal{C}_{\text{ctx}}) = \log \frac{N_{\text{doc}}}{\widetilde{\text{DF}}(\mathbf{q}; \mathcal{C}_{\text{ctx}})} \ge 0.$$

This immediately partitions model behavior into three regimes:
1. **High-Discriminability Retrieval (Rotation Bands, e.g., $b = k + 0.25$, period $M = 4$):** Roughly $N_{\text{doc}}/4$ in-phase historical patches satisfy $m_j \approx 1$ while orthogonal/anti-phase patches yield $m_j \ll 1$, giving **$\widetilde{\text{IDF}} \approx \log 4 > 0$** and sharp Softmax retrieval of the target phase.
2. **Zero-Recall Miss (Insufficient Context Window, $L \le M$):** No historical patch matches $\tilde{\mathbf{q}}$, so $m_j \ll 1, \forall j$ (**$\text{Recall}@L = 0$**), yielding high error until $L = M + 1$ triggers a step-function **Context Recall Cliff**.
3. **Zero-IDF Collapse (Copy Bands, $b \in \mathbb{Z}, \Delta = 0$):** Every patch is identical ($\mathbf{p}_1 = \dots = \mathbf{p}_L = \mathbf{a}$), forcing $m_j(\mathbf{q}) \equiv 1$ across all documents, $\widetilde{\text{DF}} = N_{\text{doc}}$, and **$\widetilde{\text{IDF}} = \log 1 = 0$**—equivalent to querying a stopword that appears identically in every document of a corpus.

---

### 4.2 Proposition 1 (Sketch Proof): Value-Simplex Short-Circuit of RoPE Causal Attention

Even when token contents are identical ($\widetilde{\text{IDF}} = 0$), Rotary Position Embeddings (RoPE) assign non-uniform, distance-dependent attention logits across historical lags $t - j$. Why does RoPE fail to rescue cross-patch inference? Because RoPE rotates only Queries and Keys while leaving Values untouched, probability-simplex normalization collapses the output identically at every layer.

**Proposition 1 (Value-Simplex Short-Circuit):** *Consider a patched causal Transformer composed of a shared patch encoder $\mathcal{E}$, $N$ decoder blocks (each with Pre-RMSNorm/LayerNorm, multi-head causal RoPE self-attention where positional rotations act exclusively on $Q$ and $K$, residual connections, and position-wise MLP/GLU layers), and a forecast head $\mathcal{H}$. Given an input sequence of $L \ge 1$ identical valid patches $\mathbf{p}_1 = \dots = \mathbf{p}_L \equiv \mathbf{a} \in \mathbb{R}^P$ under fixed normalization statistics $(\mu, \sigma)$ and strict causal masking over valid tokens $1 \dots t$ (no unmasked BOS/sink bias tokens), the hidden state at every layer $\ell \in \{0, \dots, N\}$ and position $t \in \{1, \dots, L\}$ is strictly invariant to context length $L$:*
$$\mathbf{h}_t^{(\ell)}(\mathbf{a}^{\times L}) \equiv \mathbf{h}_1^{(\ell)}(\mathbf{a}^{\times 1}).$$
*Consequently, the $L$-patch forecast $\hat{\mathbf{y}}(\mathbf{a}^{\times L})$ reduces algebraically to the single-patch feedforward parametric map $\hat{\mathbf{y}}(\mathbf{a}^{\times 1}) = f_\Theta(\mathbf{a})$.*

**Proof Sketch (by induction on depth $\ell$):**
1. **Base Case ($\ell = 0$):** With shared normalization $(\mu, \sigma)$ and no absolute positional embedding added to token representations, $\mathbf{h}_t^{(0)} = \mathcal{E}((\mathbf{a} - \mu)/\sigma) \equiv \mathbf{h}^{(0)}$ for all $t \in \{1, \dots, L\}$ and any $L \ge 1$.
2. **Inductive Step:** Assume $\mathbf{h}_1^{(\ell-1)} = \dots = \mathbf{h}_L^{(\ell-1)} \equiv \mathbf{h}^{(\ell-1)}$. Let $\bar{\mathbf{h}} = \text{Norm}(\mathbf{h}^{(\ell-1)})$. For any head, position $t$'s query and position $j$'s key/value are:
   $$\mathbf{q}_t = R_t W_Q \bar{\mathbf{h}}, \qquad \mathbf{k}_j = R_j W_K \bar{\mathbf{h}}, \qquad \mathbf{v}_j = W_V \bar{\mathbf{h}} \equiv \mathbf{v}, \quad \forall j \in \{1, \dots, t\}.$$
   Although the RoPE inner product $s_{t,j} = \langle R_t W_Q \bar{\mathbf{h}}, R_j W_K \bar{\mathbf{h}} \rangle / \sqrt{d_h} = g(t - j)$ varies nontrivially with relative lag $t - j$, generating non-uniform Softmax weights $\alpha_{t,j} = \frac{\exp(s_{t,j})}{\sum_{r=1}^t \exp(s_{t,r})}$, the position-invariant value vector $\mathbf{v}$ factors out of the convex combination:
   $$\mathbf{o}_t = \sum_{j=1}^t \alpha_{t,j} \mathbf{v}_j = \mathbf{v} \underbrace{\sum_{j=1}^t \alpha_{t,j}}_{= 1} = \mathbf{v}, \qquad \forall t \in \{1, \dots, L\}.$$
   For $L = 1$ ($t = 1$), $\alpha_{1,1} = 1$ yields the exact same vector $\mathbf{v}$. Applying output projection $W_O$, residual addition, and the position-wise MLP yields $\mathbf{h}_t^{(\ell)} \equiv \mathbf{h}_1^{(\ell)}(\mathbf{a}^{\times 1})$ for all $t$ and $L$. $\square$

> **Implementation Caveat:** In deployed open-source checkpoints, minor deviations between raw $L=1$ and $L=16$ calls can arise from (1) Bessel's $1/(LP-1)$ sample variance degree-of-freedom factor ($\sim 1.5\%$ shift between $32$ and $512$ samples) or (2) left-padding mask conventions / dedicated DHF forecast query tokens (as in Timestral, where $\sum_{j=1}^L \alpha_{\text{forecast}, j} \mathbf{v} = \mathbf{v}$ still erases all inter-patch transition dynamics if padding is properly masked). Experiment 1 controls for both by pairing fixed-$(\mu,\sigma)$ $L=1$ vs. $L=16$ runs with **Diagonal-Only Attention Masking** at fixed $L=16$.

---

### 4.3 Proposition 2 (Sketch Proof): Fixed-Point Charging and $\Delta \to 0$ Continuity in Mamba-3

Why does replacing Softmax Attention with Mamba-3 (`ci-proto`) eliminate copy-band notches under the same $P=32$ patch layout?

**Proof Sketch:**
Mamba-3 updates complexified hidden states via an unnormalized exponential-trapezoidal linear recurrence:
$$\mathbf{s}_t = A_t \mathbf{s}_{t-1} + \beta_t B_{t-1} \mathbf{x}_{t-1} + \gamma_t B_t \mathbf{x}_t, \qquad \mathbf{y}_t = \text{Re}(C_t^\top \mathbf{s}_t),$$
with complex diagonal (or $2 \times 2$ block-rotational) transition eigenvalues $A_t = \text{diag}(\rho_{t,1} e^{i\theta_{t,1}}, \dots, \rho_{t,N} e^{i\theta_{t,N}})$, $\rho_{t,r} \in (0, 1)$.
1. **Steady-State Fixed-Point Charging (Breaking $L=1$ Degeneracy):** Under constant input $\mathbf{x}_1 = \dots = \mathbf{x}_L \equiv \mathbf{x}$, step parameters stabilize for $t \ge 2$ ($A_t \equiv A$, effective drive $\tilde{\mathbf{u}} = (\beta B + \gamma B)\mathbf{x}$). Initialized from $\mathbf{s}_0 = \mathbf{0}$, the state evolves along a geometric series:
   $$\mathbf{s}_L = (I - A)^{-1}\tilde{\mathbf{u}} - A^{L-1}\Big((I - A)^{-1}\tilde{\mathbf{u}} - \mathbf{u}_1\Big),$$
   converging exponentially at rate $\mathcal{O}(\|A\|^L)$ toward the steady-state fixed point $\mathbf{s}^* = (I - A)^{-1}\tilde{\mathbf{u}}$. Channels parameterized as leaky integrators ($\theta_r \approx 0$, effective step gain $\approx 1 - \rho_r$) act at steady state as **isotropic identity pass-through filters across arbitrary directions $\mathbf{x} \in \mathbb{R}^D$**, requiring zero band-specific MLP memorization at $b = 7$.
2. **Operator Continuity as $\Delta \to 0$:** For a rotating tone advancing by $\Delta$ per patch ($\mathbf{x}_t = e^{it\Delta}\mathbf{x}_0$), resonant complex channels with $\theta_r \approx \Delta$ coherently accumulate phase-aligned history and advance phase by $e^{i\Delta}$ at readout. Taking $\Delta \to 0$ smoothly deforms $e^{i\Delta} \to 1$ into the steady-state integrator above, covering rotation and copying with a **single continuous dynamical circuit** rather than switching discontinuously between multi-token KV lookup and single-token MLP memorization.

---

### 4.4 Proposition 3 (Sketch Proof): Spectral Notch Formation in the Parametric Fallback Pathway

Once Proposition 1 traps an attention TSFM on integer bands $b \in \{1, \dots, 15\}$ inside the single-patch map $f_\Theta(\mathbf{a}_b)$, forecast accuracy depends entirely on how pretraining shaped $\Theta$ over the 2D harmonic subspace $\mathcal{S}_b = \text{span}\{\cos(2\pi b \tau/32), \sin(2\pi b \tau/32)\}$. Because integer harmonic bases are mutually orthogonal over a 32-sample window ($\Phi_{b_1}^\top \Phi_{b_2} = \mathbf{0}$ for $b_1 \neq b_2 \in \mathbb{Z}$), our companion blogpost's two parametric learning laws apply directly per subspace:
1. **Power-Governed Optimization Progress:** Under squared/quantile error, gradient norm and Hessian curvature along $\mathcal{S}_b$ scale linearly with pretraining band power $P_b$, driving error decay along $\exp(-\eta P_b T_{\text{train}})$.
2. **SNR-Governed Wiener Shrinkage Floor:** Broadband pretraining noise $\sigma^2$ sets a per-patch SNR $\gamma_b = P \cdot P_b / (2\sigma^2)$ (devoid of cross-patch coherent pooling $N=L$ once attention short-circuits!), baking an optimal linear shrinkage factor $s_b \approx \frac{\gamma_b}{1 + \gamma_b}$ into $\Theta$ even on clean test inputs.

In real calendar series and standard synthetic kernels, discrete periods $T_{\text{period}} = 32 / b$ concentrate power heavily at integer divisors of 32: $T_{\text{period}} \in \{32, 16, 8, 4\}$—matching the exact four integer copy bands **$b \in \{1, 2, 4, 8\}$** where TimesFM 2.5 and Timestral jointly succeed! Non-divisor bands ($b \in \{5, 6, 7, 10, 11, 13, 14, 15\}$, e.g., $32/7 \approx 4.571$ samples/cycle) sit in deep pretraining spectral troughs, manifesting on clean probes either as unfinished optimization schedules (`calibration` bands with coherent phase/gain distortion $\hat{\kappa}_b$) or low-SNR Wiener attenuation (`collapse` bands with $|\hat{\kappa}_b| \to 0$).

---

## 5. Master Experiment Checklist & Expected Outcomes

All experiments below include both expected outcomes under our hypotheses and explicit falsification criteria. Experiments 1–4 and 6 require **inference only**; Experiment 5A uses the fast 2-layer training setup (~32k SGD steps).

### Experiment 1: Single-Token Equivalence & Diagonal-Only Attention Masking (Testing Prop. 1)
* **Design:**
  1. Across all 60 pure-tone bands (fixing global normalization $\mu=0, \sigma=1$), compare forecasts and fitted complex gains $\hat{\kappa}_b$ between **single-patch inputs ($L=1$, 32 samples)** and **full 16-patch contexts ($L=16$, 512 samples)**.
  2. Holding context length fixed at $L=16$ to rule out padding artifacts, replace every layer's causal attention mask via forward hooks with a **Diagonal-Only Mask** (forcing $\alpha_{t,t} = 1$, blocking all cross-patch value routing).
* **Models:** TimesFM 2.5, Timestral, `ci-proto` (charging control).
* **Expected Outcome:**
  * *TimesFM 2.5 / Timestral:* On rotation bands (e.g., $b = 7.25$), $L=1$ or Diagonal-Only Masking causes NMSE to jump from $< 0.05$ to $\ge 0.8$. On all 15 copy bands (both working $b=8$ and failing $b=7$), $L=1$, Diagonal-Only $L=16$, and standard $L=16$ produce nearly identical waveforms and complex gains $\hat{\kappa}_b$ (high forecast-to-forecast $R^2 > 0.95$).
  * *`ci-proto`:* At integer bands like $b = 7$, $L=1$ incurs noticeably higher error than $L=16$, decaying exponentially along $L \in \{1, 2, 4, 8, 16\}$ as the SSM recurrent state charges toward its fixed point.
* **Falsification Criterion:** If Diagonal-Only Masking destroys $b=8$ accuracy in TimesFM 2.5 or significantly alters $\hat{\kappa}_7$, cross-patch attention is actively computing nontrivial features on copy bands, refuting Proposition 1.

### Experiment 2: Architectural Double Dissociation on Random OOV Non-Sinusoidal Motifs
* **Design:** Sample $K$ independent, smooth, zero-mean unit-power 32-sample random waveforms $\{[\text{R}_1], \dots, [\text{R}_K]\}$ at test time via Gaussian Process / cubic-spline draws (guaranteed 100% unseen as fixed templates during pretraining). Construct periodic token cycles $[\text{R}_1]\dots[\text{R}_K][\text{R}_1]\dots[\text{R}_K]$ of context length $L = 3K$ and sweep cycle period $K \in \{1, 2, 4, 8, 16, 32\}$ across 64 random seeds per $K$.
* **Models:** TimesFM 2.5, Timestral, Chronos-Bolt, `ci-proto` (optionally Moirai 2.0).
* **Expected Outcome (Crossing Curves):**
  * **$K = 1$ (`[R_1] × L -> [R_1]`, Zero-IDF Steady-State Copy):** Attention TSFMs short-circuit to parametric priors and fail to preserve arbitrary high-frequency OOV motif details, whereas `ci-proto` achieves low NMSE via isotropic steady-state integration.
  * **$K = 2, 4$ (High-IDF Short Motif Cycles):** Attention TSFMs experience a dramatic error drop relative to $K=1$, accurately copying never-before-seen random waveforms (simultaneously refuting the naive hypothesis that TSFMs are merely static training-set lookup tables).
  * **$K = 16, 32$ (High-Entropy Symbolic Sequence Copying, Jelassi et al. Regime):** Because transitions $[\text{R}_i] \to [\text{R}_{i+1}]$ are arbitrary high-rank jumps rather than 2D rotations, `ci-proto`'s fixed-dimensional linear state suffers memory crowding and waveform smoothing as $K$ grows, whereas exact KV-cached Attention maintains sharp motif retrieval.
* **Falsification Criterion:** Failure of Attention TSFMs at $K=2, 4$ on random motifs (implying inability to parrot OOV shapes) or absence of any degradation in `ci-proto` at large $K$.

### Experiment 3: Slow-Rotation Context Recall Cliffs ($L = M + 1$)
* **Design:** Evaluate pure tones near an OOV integer band with controlled slow patch-rotation period $M$: $b = 7 + 1/M$ for $M \in \{6, 8, 10, 12\}$, so the patch sequence repeats exactly every $M$ patches. Sweep context length $L \in \{2, 3, \dots, 20\}$ patches against the task-aware analytical reference.
* **Models:** TimesFM 2.5, Timestral, `ci-proto`.
* **Expected Outcome:**
  * Even at $L = 3$ (96 samples, $>21$ full noiseless sinusoidal cycles), the signal frequency and phase are mathematically overdetermined (analytical reference error $\approx 0$).
  * Attention TSFMs remain trapped at high error across $L \le M$ ($\text{Recall}@L = 0$) and exhibit a **step-function cliff drop in NMSE precisely at $L = M + 1$** (or $M + 2$ for 2-gram heads), shifting rightward in lockstep with $M$.
  * `ci-proto` locks onto the constant angular advance within a few patches ($L \approx 3\text{--}5 \ll M$), independent of global token-cycle closure $M$.
* **Falsification Criterion:** Smooth convergence of TimesFM 2.5 / Timestral at $L = 3 \ll M$ across all $M$ would prove genuine sub-patch continuous frequency/phase inference rather than patch N-gram matching.

### Experiment 4: Two-Tone Superposition $\text{LCM}(M_1, M_2)$ Cliff (Lexical Waveform vs. Spectral BM25)
* **Design:** Superpose two equal-power tones $x(t) = \cos(2\pi b_1 t/32 + \phi_1) + \cos(2\pi b_2 t/32 + \phi_2)$ that are individually easy to forecast: Pair A uses $b_1 = 2 + 1/3$ ($M_1 = 3$) and $b_2 = 3 + 1/5$ ($M_2 = 5$, $\text{LCM} = 15$); Pair B uses $(M_1, M_2) = (4, 5)$ ($\text{LCM} = 20$). Sweep context length $L \in \{4, 5, \dots, 25\}$ patches.
* **Models:** TimesFM 2.5, Timestral, `ci-proto`.
* **Expected Outcome:**
  * **Surface Patch N-gram Retrievers (Attention TSFMs):** Although both individual component cycles complete by $L = 6$, the composite time-domain patch sequence repeats only every $\text{LCM}(M_1, M_2)$ patches. Error remains elevated across $L = 6 \dots 15$ (Pair A) and drops sharply only at **$L = \text{LCM}(M_1, M_2) + 1 = 16$** (and $L = 21$ for Pair B).
  * **Multi-Channel Linear Oscillator Banks (`ci-proto`):** Parallel complex SSM channels lock onto $b_1$ and $b_2$ independently and sum linearly at readout, converging at $L \ll \text{LCM}(M_1, M_2)$.
* **Falsification Criterion:** Convergence of Attention TSFMs at $L \approx 6\text{--}8 \ll \text{LCM}(M_1, M_2)$ would demonstrate frequency-decomposed subspace attention ("Spectral BM25") rather than whole-patch lexical matching.

### Experiment 5: Causal Notch Sculpting from Scratch & Circle Map Semantic Ceiling
* **Design A (2-Layer Controlled Pretraining):** Using our companion blogpost's lightweight training pipeline ($P=32, D=128$, GLU patch encoder, linear head), train matched 2-layer backbones (**Model-Attn**: 2-layer RoPE Causal Attention vs. **Model-SSM**: 2-layer complex diagonal recurrence / Mamba-3 block) on continuous random tones $b \sim \mathcal{U}(0.25, 15.5)$ plus white noise under two spectral notch treatments:
  * **Arm-Notch7:** Zero training power on $b \in [6.75, 7.5]$;
  * **Arm-Notch8:** High power near $b = 7$, zero training power on $b \in [7.75, 8.5]$.
* **Design B (Iso-Spectral Circle Map Probing):** Feed pretrained TSFMs (TimesFM 2.5, Timestral, `ci-proto`) constant-envelope phase-modulated series $\theta(t+1) = \theta(t) + \omega + \sum_{j=1}^m \gamma_j \sin(j\theta(t) + \phi_j)$ across harmonic orders $m \in \{0, 1, 2, 3\}$ and modulation depths $\beta \in \{0.1, 0.25, 0.4\}$, choosing carrier rates where surface patches do not repeat within 16 patches and scoring forecasts over phase regions with steep instantaneous acceleration.
* **Expected Outcome:**
  * In Design A, **Model-Attn** generalizes zero-shot to the unseen OOV rotation band $b = 7.25$ in Arm-Notch7 via its induction circuit, but develops a surgical failure spike at $b = 7.0$—which relocates cleanly to $b = 8.0$ under Arm-Notch8. **Model-SSM** exhibits no copy notch in either arm.
  * In Design B, despite $>99\%$ of spectral power staying fixed on the carrier, error rises monotonically with $m$ and $\beta$ across *all* pretrained models (including `ci-proto`), tracking a local constant-frequency ($m=0$) linear predictor baseline and confirming that current TSFMs stop at Level 2 rather than Level 3 DGP semantic inference.
* **Falsification Criterion:** If `ci-proto` or TimesFM 2.5 significantly outperforms local constant-rate linear extrapolation on non-repeating $m \ge 2$ trajectories over unvisited phase intervals.

### Experiment 6: Real-World "Patch-Alignment Backfire" & Training-Free De-alignment Wrapper
* **Design:**
  1. Take real quasi-periodic signals rich in higher harmonics: clean sinus-rhythm clinical ECG records (MIT-BIH) and periodic server/network event-stream count series.
  2. Resample each continuous record so that one natural dominant cycle spans $s \in \{28, 30, \mathbf{32}, 34, 36\}$ samples. At $s = 32$, the fundamental ($b=1$) and every harmonic ($b = 2, 3, \dots, 15$) lock simultaneously onto integer Copy Bands!
  3. Evaluate a 5-line training-free **Inference-Time De-alignment Wrapper**: when context patch similarity indicates low $\widetilde{\text{IDF}}$ (near-identical adjacent patches), resample the context by $\alpha = 30/32$ (shifting all integer harmonics into high-IDF rotation bands), run the frozen TSFM, and resample the forecast back by $32/30$.
* **Models:** TimesFM 2.5, Timestral.
* **Expected Outcome:**
  * Resampling real ECG or event-stream cycles to exactly $s = 32$ samples counter-intuitively degrades waveform fidelity (blunting sharp QRS R-peaks / event spikes whose harmonics hit failing notches $b = 5, 6, 7, 10\dots$) relative to unaligned $s = 30$ or $s = 34$ grids.
  * The training-free De-alignment Wrapper eliminates both synthetic pure-tone copy notches and real-world $s = 32$ alignment distortion without modifying a single model weight.
* **Falsification Criterion:** If natural cycle-to-cycle jitter in real ECG/event streams already provides sufficient cross-patch phase diversity at $s = 32$ to prevent attention short-circuiting, we will characterize the exact jitter threshold $\sigma_{\text{jitter}}$ below which alignment backfire activates.

---

## 6. Inline References

* **Aksu, T., Woo, G., Liu, J., Liu, C., et al. (2024).** *GIFT-Eval: A Benchmark for General Time Series Forecasting Model Evaluation.* arXiv:2410.10393.
* **Amazon (2024).** *Chronos-Bolt Base Model Card.* HuggingFace (`amazon/chronos-bolt-base`).
* **Ansari, A. F., Stella, L., Turkmen, C., Zhang, X., et al. (2024).** *Chronos: Learning the Language of Time Series.* Transactions on Machine Learning Research (TMLR), arXiv:2403.07815.
* **Bao, A., Vattikuti, V. H., Lai, J., & Gilpin, W. (2026).** *Universal Redundancies in Time Series Foundation Models.* arXiv:2602.01605.
* **Belinkov, Y. (2022).** *Probing Classifiers: Promises, Shortcomings, and Advances.* Computational Linguistics, 48(1), 207–219.
* **Berndt, T., Yang, L., Nardi, F., Lim, Y. H., Shears, A. J., & Walker, B. (2026).** *Time Flies When You Parallelise: Pareto-efficient Time Series Foundation Models with Linear Recurrences (`ci-proto`).* NeurIPS 2026 Workshop on Foundation Models for Temporal Systems / arXiv:2611.16934.
* **Das, A., Kong, W., Sen, R., & Zhou, Y. (2024).** *A Decoder-Only Foundation Model for Time-Series Forecasting (TimesFM).* Proceedings of the 41st International Conference on Machine Learning (ICML), PMLR 235, 10148–10167, arXiv:2310.10688.
* **Dooley, S., Khurana, G. S., Mohapatra, C., Naidu, S. V., & White, C. (2023).** *ForecastPFN: Synthetically-Trained Zero-Shot Forecasting.* Advances in Neural Information Processing Systems (NeurIPS) 36, 2403–2426.
* **Ghoroghchian, N., Zhang, H., Han, S., Labach, A., & Stein, G. (2026).** *Foundations without Fundamentals: Zero-Shot Blind Spots in Time Series FMs.* arXiv:2610.02058.
* **Google Research (2025).** *TimesFM 2.5 (200M) Model Card.* HuggingFace (`google/timesfm-2.5-200m-pytorch`).
* **Han, W., Qu, L., Du, Z., Li, H. H., & Chen, Y. (2026).** *TimeCanary: Randomized Training Data Attribution for Time Series Foundation Models.* arXiv:2612.00890.
* **Hewitt, J., & Liang, P. (2019).** *Designing and Interpreting Probes with Control Tasks.* Proceedings of EMNLP-IJCNLP 2019, 2733–2743.
* **Jelassi, S., Brandfonbrener, D., Kakade, S. M., & Malach, E. (2024).** *Repeat After Me: Transformers are Better than State Space Models at Copying.* Proceedings of ICML 2024 / arXiv:2402.01032.
* **Lahoti, A., Li, K. Y., Chen, B., Wang, C., et al. (2026).** *Mamba-3: Improved Sequence Modeling using State Space Principles.* International Conference on Learning Representations (ICLR 2026), arXiv:2603.15569.
* **Nie, Y., Nguyen, N. H., Sinthong, P., & Kalagnanam, J. (2023).** *A Time Series is Worth 64 Words: Long-term Forecasting with Transformers (PatchTST).* International Conference on Learning Representations (ICLR 2023).
* **Olsson, C., Elhage, N., Nanda, N., Joseph, N., et al. (2022).** *In-context Learning and Induction Heads.* Transformer Circuits Thread / arXiv:2209.11895.
* **Petralia, A., Gavaudan, A., Joosen, A., Goffinet, E., Kurle, R., El Ouahidi, Y., Bendou, Y., et al. (2026).** *Timestral.* arXiv:2610.37585.
* **Piao, X., Chen, Z., Murayama, T., Matsubara, Y., & Sakurai, Y. (2024).** *Fredformer: Frequency Debiased Transformer for Time Series Forecasting.* Proceedings of ACM SIGKDD 2024, 2400–2410.
* **Potosnak, W., Challu, C., Goswami, M., Olivares, K. G., et al. (2025).** *Investigating Compositional Reasoning in Time Series Foundation Models.* arXiv:2502.06037.
* **Rahaman, N., Baratin, A., Arpit, D., Draxler, F., Lin, M., Hamprecht, F. A., Bengio, Y., & Courville, A. (2019).** *On the Spectral Bias of Neural Networks.* Proceedings of ICML 2019, PMLR 97, 5301–5310.
* **Shchur, O., Ansari, A. F., Turkmen, C., Stella, L., et al. (2026).** *fev-bench: A Realistic Benchmark for Time Series Forecasting.* Advances in Neural Information Processing Systems (NeurIPS), Evaluations and Datasets Track.
* **Wiliński, M., Goswami, M., Potosnak, W., Żukowska, N., & Dubrawski, A. (2025).** *Exploring Representations and Interventions in Time Series Foundation Models.* Proceedings of ICML 2025, PMLR 267, 66861–66886.
* **Yu, A., Maddix, D. C., Han, B., Zhang, X., Ansari, A. F., Shchur, O., Faloutsos, C., Wilson, A. G., Mahoney, M. W., & Wang, Y. (2025).** *Understanding the Implicit Biases of Design Choices for Time Series Foundation Models.* arXiv:2510.19236.
* **Zhang, Y., & Gilpin, W. (2026).** *Context Parroting: A Simple but Tough-to-Beat Baseline for Foundation Models in Scientific Machine Learning.* International Conference on Learning Representations (ICLR 2026), arXiv:2505.11349.
* **Author's Prior / Companion Works:**
  * *Time Series Foundation Models Struggle to Copy a Sine Wave* (AAAI Workshop Preliminary Study).
  * *What Do We Actually Mean by Frequency Bias in Neural Forecasting?* (ICLR Blogposts 2027).
