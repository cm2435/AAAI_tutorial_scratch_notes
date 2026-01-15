# Module 2: The Rise of the LLM Agent

**Presenters:** @Charlie (Training)  
**Duration:** ~60 minutes (30 + 30)  
**Time Slot:** 3:00 pm - 4:00 pm

---

## Overview

This module defines a modern AI agent as a system comprising an LLM core augmented with three critical components: **memory**, **planning/reasoning**, and **tools**. It explores prompting techniques that unlock agentic behavior and covers how LLMs can be equipped with tools via API calls.

---

# Part A: Training-Free Approaches (@Charlie)

**Duration:** ~30 minutes  
**Reference:** Lilian Weng's Agent Foundations

---

## 1. Anatomy of an Agent

### Slide 1: LLM Agent Overview Diagram

**Content:**
- Agent = LLM core + Memory + Planning + Tools
- Three types of memory: working, episodic/semantic, procedural
- Action space: internal reasoning vs external tool use
- Decision cycle: observe → think → act → update

**Visual:**
- Lilian Weng's agent diagram (widely recognized, accessible)
- Or: CoALA framework diagram (Figure 1) — clean boxes showing memory modules, action space, decision procedure

**Layout & Flow:** ⏱️ 60 sec
1. [0-5s] Title appears: "Anatomy of an LLM Agent"
2. [5-20s] Diagram fades in (center, large) — pause to let audience absorb
3. [20-40s] Highlight each component as you mention it: Planning → Action → Memory
4. [40-55s] "This is our roadmap — we'll fill in each box"
5. [55-60s] Transition: "Let's start with Planning..."

**Citations:**
- Sumers, Yao et al., "Cognitive Architectures for Language Agents" (CoALA), TMLR 2024 — *the* definitive framework paper
- Lilian Weng, "LLM Powered Autonomous Agents" (2023) — accessible blog, good for audience to read later

**Notes:**
- This slide is the "map" — everything else fills in the boxes
- CoALA traces lineage to classic cognitive architectures (SOAR, ACT-R) — mention briefly for credibility 

---

### 1.1 Planning

#### Slide 2: Chain-of-Thought (CoT)

**Content:**
- Core idea: elicit intermediate reasoning steps before final answer
- Zero-shot variant: just add "Let's think step by step"
- Why it works: decomposes hard problems, surfaces implicit knowledge
- Modern approach: SFT on reasoning traces (textbook math, code solutions) → then RL for refinement

**Visual:**
- Side-by-side comparison: standard prompting vs CoT prompting on a math problem
- Show the reasoning trace that appears with CoT

**Layout & Flow:** ⏱️ 60 sec
1. [0-10s] LEFT panel: Standard prompt + answer (wrong or shallow)
2. [10-25s] RIGHT panel fades in: CoT prompt + reasoning trace + correct answer
3. [25-40s] Bullet points appear: "Why it works" — decomposes problems, surfaces knowledge
4. [40-55s] Quick mention: "Modern models bake this in via SFT on reasoning traces"
5. [55-60s] Transition: "But can models catch their own mistakes?"

**Citations:**
- Wei et al., "Chain-of-Thought Prompting Elicits Reasoning in Large Language Models", NeurIPS 2022 — *the* foundational paper
- Kojima et al., "Zero-Shot CoT", NeurIPS 2022 — "Let's think step by step"
- Qwen Team, "Qwen2.5-Math Technical Report", 2024 — shows SFT on math reasoning traces as warm-start before RL

**Notes:**
- Most audience will know this — move quickly
- Key insight for Part B: modern reasoning models start with SFT on reasoning traces, then apply RL 

---

#### Slide 3: Reflection

**Content:**
- DeepSeek-R1 "aha!" moment — model learns to pause, re-evaluate, and correct reasoning mid-stream
- Emergent behaviors: self-verification, backtracking, "wait, let me reconsider..."
- Key tension: Can LLMs *really* self-correct?
  - Huang et al. (ICLR 2024): intrinsic self-correction often fails without external signal
  - DeepSeek-R1: RL on verifiable tasks makes it work — the reward signal is the "external" feedback

**Visual:**
- Screenshot of DeepSeek-R1 trace showing the "aha" moment (model catches own error mid-reasoning)

**Layout & Flow:** ⏱️ 90 sec
1. [0-15s] Title + hook: "Can models catch their own mistakes?"
2. [15-40s] DeepSeek trace screenshot (center, large) — highlight the "wait, let me reconsider" moment
3. [40-60s] Two-column comparison appears below:
   - LEFT: "Prompting alone? ❌" (Huang et al.)
   - RIGHT: "RL training? ✓" (DeepSeek-R1)
4. [60-80s] Key insight: "The reward signal is the external feedback that makes it work"
5. [80-90s] Transition: "So how do we break down complex problems?"

**Citations:**
- DeepSeek-AI et al., "DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning", Nature 2025 — https://arxiv.org/abs/2501.12948
- Huang et al., "Large Language Models Cannot Self-Correct Reasoning Yet", ICLR 2024 — important counterpoint

**Notes:**
- Hot topic — worth the extra time
- This sets up Part B (Training) — reflection at scale requires learning, not just prompting 

---

#### Slide 4: Subgoal Decomposition

**Content:**
- Core idea: break complex tasks into smaller, solvable subgoals
- Two-stage approach (Least-to-Most): decompose first, then solve each subproblem
- Tree search over subgoals: AlphaProof decomposes proofs into lemmas, searches over proof strategies
- Key insight: decompose only when needed (ADaPT) — avoid over-decomposition overhead

**Visual:**
- AlphaProof-style tree: problem at root → candidate lemmas/subgoals → MCTS explores branches
- Or: Least-to-Most example showing decomposition then sequential solving

**Layout & Flow:** ⏱️ 75 sec
1. [0-10s] Title: "Breaking Down Complex Problems"
2. [10-30s] Tree diagram animates in: root problem → branches to subgoals → leaves are solutions
3. [30-45s] Highlight AlphaProof: "This is how DeepMind solved IMO problems"
4. [45-60s] Stat callout appears: "99% on SCAN vs 16% with plain CoT"
5. [60-75s] Caveat: "But don't over-decompose — ADaPT: decompose only when stuck"

**Citations:**
- Zhou et al., "Least-to-Most Prompting", ICLR 2023 — foundational decompose-then-solve (99% on SCAN vs 16% CoT)
- DeepMind, "AlphaProof and AlphaGeometry 2", 2024 — tree search over proof subgoals, IMO silver-medal level
- Feng et al., "AlphaZero-like Tree-Search can Guide LLM Decoding and Training", 2024 — https://arxiv.org/abs/2309.17179

**Notes:**
- This connects prompting techniques to search — bridge to RL/planning
- AlphaProof insight: decomposition + search + learned value function = powerful combination 

---

### 1.2 Action

#### Slide 5: Tool Calling

**Content:**
- Evolution: regex parsing → JSON mode → native function calling APIs
- ReAct pattern: interleave reasoning ("I need to search for X") with action (call search tool)
- How it works under the hood: constrained decoding via FSM — grammar restricts valid next tokens
- Caveat: structured output can hurt reasoning! (Tam et al., 2024 — controversial but worth noting)

**Visual:**
- TOP: ReAct trace example (Thought → Action → Observation loop)
- BOTTOM: FSM diagram showing how JSON schema constrains token generation

**Layout & Flow:** ⏱️ 75 sec
1. [0-15s] ReAct trace appears (top half): Thought → Action → Observation → Thought...
2. [15-35s] "How does the model output valid JSON?" — FSM diagram fades in below
3. [35-50s] Animate: JSON schema → FSM states → valid tokens highlighted at each step
4. [50-65s] ⚠️ Caveat box: "But structured output can hurt reasoning (controversial)"
5. [65-75s] Transition: "What if actions were code instead of JSON?"

**Citations:**
- Yao et al., "ReAct: Synergizing Reasoning and Acting in Language Models", ICLR 2023 — the canonical reasoning + tool use pattern
- Willard & Louf, "Efficient Guided Generation for Large Language Models" (Outlines), 2023 — FSM-based constrained decoding
- Tam et al., "Structured Output Degrades Performance", 2024 — caveat about JSON constraints (controversial)

**Notes:**
- Practical and relevant — audience building agents will care
- Key tension: structured outputs (reliable parsing) vs free-form reasoning (better thinking) 

---

#### Slide 6: Program Synthesis

**Content:**
- Code as the universal action space — Python can express almost any tool call
- CodeAct paradigm: represent ALL actions as executable code with interpreter feedback
- Key advantage: real-time execution → immediate error signals → self-correction loop
- Contrast: Agentless (Xia et al., 2024) shows non-agentic approaches can be competitive — know when you need agents

**Visual:**
- CodeAct loop diagram: LLM generates Python → interpreter executes → output/error fed back → iterate

**Layout & Flow:** ⏱️ 75 sec
1. [0-15s] Title: "Code as the Universal Action Space"
2. [15-35s] CodeAct loop animates: LLM → code → interpreter → feedback → LLM (circular)
3. [35-50s] Highlight key advantage: "Immediate error signals enable self-correction"
4. [50-65s] Counterpoint box: "But Agentless shows you don't always need agents"
5. [65-75s] Transition: "What about coordinating multiple agents?"

**Citations:**
- Wang et al., "CodeAct: Executable Code Actions Elicit Better LLM Agents", 2024 — unified code action space
- Yang et al., "SWE-Agent: Agent-Computer Interfaces Enable Automated Software Engineering", 2024 — landmark agent interface paper
- Xia et al., "Agentless: Demystifying LLM-based Software Engineering Agents", FSE 2025 — important counterpoint

**Notes:**
- Key insight: code is a better action representation than JSON schemas for complex tasks
- Historical callback if time: Codex (Chen et al., 2021) started this whole field 

---

#### Slide 7: Agents as Tools (Hierarchical Multi-Agent)

**Content:**
- Pattern: orchestrator agent delegates to specialist sub-agents
- Hierarchy: planning agent → role-design agents → execution agents
- Practical frameworks: MetaGPT (roles as SOPs), AutoGen (conversational), CrewAI (role-based crews)
- Key benefit: separation of concerns — each agent is simpler, testable, replaceable

**Visual:**
- LEFT: Hierarchical diagram — Orchestrator at top → specialized agents (coder, reviewer, tester) below
- RIGHT (top): HuggingGPT architecture showing LLM controller dispatching to specialist models
- RIGHT (bottom): Framework landscape map — OpenAI Agents SDK, AutoGen, CrewAI, LangGraph, PydanticAI

**Layout & Flow:** ⏱️ 60 sec
1. [0-15s] LEFT: Hierarchical tree animates top-down (orchestrator → sub-agents)
2. [15-30s] RIGHT top: HuggingGPT diagram fades in — "LLM as controller"
3. [30-45s] Point to pattern: "Separation of concerns — each agent is simpler"
4. [45-55s] RIGHT bottom: Framework logos appear — "Many frameworks implement this"
5. [55-60s] Transition: "Now let's talk about how agents remember..."

**Citations:**
- Hong et al., "MetaGPT: Meta Programming for Multi-Agent Collaborative Framework", ICLR 2024 — integrates human workflows into agent roles
- Shen et al., "HuggingGPT: Solving AI Tasks with ChatGPT and its Friends in Hugging Face", NeurIPS 2023 — foundational orchestrator pattern

**Notes:**
- Bridge to Module 3 (multi-agent systems)
- Practical note: most production systems use some form of this pattern (e.g., Cursor, Devin) 

---

### 1.3 Memory

#### Slide 8: Episodic vs Semantic Memory

**Content:**
- Episodic memory: "what happened" — specific events, task traces, conversation history
- Semantic memory: "what I know" — facts, concepts, distilled knowledge
- Procedural memory: "how to do things" — skills, routines, learned behaviors
- Key insight: effective agents need both — episodes for context, semantics for generalization

**Visual:**
- CoALA memory diagram (from Slide 1 paper) — shows working memory + long-term memory (episodic/semantic/procedural)
- Callback: "Remember this diagram from Slide 1? Now we're zooming into the memory box"

**Layout & Flow:** ⏱️ 60 sec
1. [0-10s] CoALA diagram returns — memory box highlighted/zoomed
2. [10-25s] Three columns animate in: Episodic | Semantic | Procedural
3. [25-40s] Examples under each: "diary entries" | "knowledge graph" | "skills library"
4. [40-55s] Key insight: "Most frameworks only do semantic (RAG) — opportunity here"
5. [55-60s] Transition: "But how do we actually manage all this memory?"

**Citations:**
- Sumers, Yao et al., "Cognitive Architectures for Language Agents" (CoALA), TMLR 2024 — memory taxonomy
- Park et al., "Generative Agents", UIST 2023 — pioneered episodic + reflective memory for believable agents
- Tulving, "Episodic and Semantic Memory", 1972 — foundational cognitive science distinction

**Notes:**
- Use same visual framework as Slide 1 for coherence
- Practical gap: most frameworks only do semantic (RAG) — episodic is underexplored 

---

#### Slide 9: Memory Management

**Content:**
- Retrieval challenge: what to remember, when to retrieve, how to rank
- Graph-based approaches: HippoRAG (PageRank), GraphRAG (community detection)
- Policy-based: MemGPT treats memory like an OS — explicit read/write/evict operations
- Emerging: recursive summarization — compress old context, expand on demand (Anthropic's approach)

**Visual:**
- Comparison table: Flat RAG | Graph-based | Hierarchical | Recursive

**Layout & Flow:** ⏱️ 90 sec
1. [0-15s] Title: "How Do Agents Manage Memory?"
2. [15-35s] Comparison table builds row by row:
   - Row 1: Flat RAG (fast, simple, fuzzy)
   - Row 2: Graph-based (HippoRAG, GraphRAG)
   - Row 3: Hierarchical (MemGPT)
   - Row 4: Recursive (compression)
3. [35-60s] Deep dive on one: MemGPT diagram — memory as OS with read/write/evict
4. [60-80s] Key tradeoff: "Speed vs structure vs compression"
5. [80-90s] Transition: "That covers the anatomy — now let's discuss what's still hard..."

**Citations:**
- Gutiérrez et al., "HippoRAG: Neurobiologically Inspired Long-Term Memory for LLMs", 2024 — PageRank-style retrieval
- Packer et al., "MemGPT: Towards LLMs as Operating Systems", 2024 — hierarchical memory with explicit management
- Chevalier et al., "Adapting Language Models to Compress Contexts", EMNLP 2023 — recursive context compression

**Notes:**
- Practical techniques slide — worth the extra time
- Reality check: most production systems still use basic RAG — these are research frontiers 

---

## 2. Open Problems

### 2.1 Planning Challenges

#### Slide 10: Planning Under Uncertainty

**Content:**
- Real-world agents face partial observability — you don't see the full state
- Approaches to uncertainty:
  - Belief states (POMDP): maintain distribution over possible states, update with observations
  - Optimistic exploration (UCB/bandits): "optimism in the face of uncertainty" — try uncertain options
  - World models: learn to predict what you can't see (CoBel-World, WorldCoder)
- Critical reality check: "LLMs Still Can't Plan" (Valmeekam et al.) — o1 still struggles on PlanBench

**Visual:**
- Three-panel comparison: Belief states | Optimistic exploration | World models

**Layout & Flow:** ⏱️ 90 sec
1. [0-15s] Title: "Open Problem: Planning Under Uncertainty" (use ⚠️ or 🔬 icon)
2. [15-40s] Three panels animate in left-to-right:
   - Panel 1: POMDP belief state diagram
   - Panel 2: UCB exploration (bandit arms with confidence intervals)
   - Panel 3: World model prediction loop
3. [40-60s] Brief explanation of each: "Different uncertainty → different technique"
4. [60-80s] ⚠️ Reality check callout: "LLMs Still Can't Plan — o1 struggles on PlanBench"
5. [80-90s] Transition: "Another hard problem: how do agents keep learning?"

**Citations:**
- Zhou et al., "Language Agent Tree Search (LATS)", ICML 2024 — unifies reasoning, acting, planning via tree search
- Auer et al., "Finite-time Analysis of the Multiarmed Bandit Problem", 2002 — UCB foundation for optimistic exploration
- Kaelbling, Littman, Cassandra, "Planning and Acting in Partially Observable Stochastic Domains", 1998 — foundational POMDP paper

**Notes:**
- Be honest about limitations — this is an open problem
- Key framing: different uncertainty → different technique (epistemic vs aleatoric)

---

#### Slide 11: Continual Learning

**Content:**
- Core problem: learn new tasks without forgetting old ones (catastrophic forgetting)
- Two axes: horizontal (temporal — new data over time) vs vertical (new tasks/domains)
- Key tension: stability (preserve old knowledge) vs plasticity (learn new things)
- Approaches: experience replay, elastic weight consolidation, experiential learning from interaction

**Visual:**
- Stability-plasticity tradeoff diagram (two-axis plot or balance scale)

**Layout & Flow:** ⏱️ 60 sec
1. [0-10s] Title: "Open Problem: Continual Learning"
2. [10-25s] Balance scale visual: Stability ⚖️ Plasticity — animate tilting
3. [25-40s] Bullet points appear: experience replay, EWC, experiential learning
4. [40-55s] Reality check: "Most LLMs just retrain from scratch — this is unsolved"
5. [55-60s] Transition: "Related question: how do we align agent behavior?"

**Citations:**
- Zheng et al., "Lifelong Learning of Large Language Model based Agents: A Roadmap", 2025 — first systematic survey for LLM agents
- Kirkpatrick et al., "Overcoming Catastrophic Forgetting in Neural Networks" (EWC), PNAS 2017 — foundational technique
- Silver et al., "Reward is Enough", Artificial Intelligence 2021 — experiential learning from rewards drives general intelligence

**Notes:**
- Frame as unsolved problem
- Silver's hypothesis: agents that maximize reward will naturally develop continual learning capabilities

---

#### Slide 12: Alignment and Preference Modelling

**Content:**
- Goal: make agents behave according to human preferences (helpful, harmless, honest)
- Evolution: RLHF → DPO (no reward model needed) → GRPO (group relative optimization of constitutional rules)
- Key insight: verifiable rewards (math, code) enable training without human labels (RLVR)
- Caveat: RLHF/DPO can reduce output diversity — alignment has costs

**Visual:**
- Three-column comparison: RLHF (4 stages) | DPO (direct) | GRPO (rubrics)

**Layout & Flow:** ⏱️ 75 sec
1. [0-15s] Title: "How Do We Align Agent Behavior?"
2. [15-35s] Three columns animate in sequence:
   - RLHF: SFT → Reward Model → PPO → Evaluate (complex pipeline)
   - DPO: Direct optimization from preferences (simpler)
   - GRPO: Constitutional rules / rubrics (newest)
3. [35-50s] Highlight GRPO: "This is key to DeepSeek-R1's success"
4. [50-65s] Key insight: "Verifiable rewards (math, code) = no human labels needed"
5. [65-75s] Transition: "One more open problem, then we'll get practical..."

**Citations:**
- Rafailov et al., "Direct Preference Optimization" (DPO), NeurIPS 2023 — bypasses reward modeling entirely
- ARCANE: https://arxiv.org/abs/2512.06196 — constitutional AI with rubrics

**Notes:**
- Important for Part B transition — sets up training approaches
- GRPO is key to DeepSeek-R1's success — mention as bridge to your training section

---

### 2.2 Architecture Challenges

#### Slide 13: Scaffold Design & Eval Loops

**Content:**
- Scaffold = the code/infrastructure around the LLM that enables agentic behavior
- Key insight: you can't improve what you can't measure — need principled eval loops
- The hill-climbing problem: how do you know if a scaffold change actually helps?
- Causal evals: isolate variables, measure what matters, avoid Goodhart's law

**Visual:**
- Eval loop diagram: scaffold change → run evals → measure causal impact → iterate

**Layout & Flow:** ⏱️ 75 sec
1. [0-15s] Title: "Before You Train, Learn to Eval"
2. [15-35s] Eval loop diagram animates clockwise:
   Change scaffold → Run evals → Measure impact → Iterate
3. [35-50s] Key message box: "Most teams underinvest in evals — this is the bottleneck"
4. [50-65s] Hamel's advice: "Pick evals that causally relate to what you care about"
5. [65-75s] **TRANSITION SLIDE**: "Now let's look at how to *train* agents..." → Part B

**Citations:**
- Hamel Husain, "Your AI Product Needs Evals", 2024 — practical guide to building causal evals for LLM systems
- Husain & Thomas, "What We Learned from a Year of Building with LLMs", 2024 — evals as the bottleneck for improvement
- Suzgun & Kalai, "Meta-Prompting", 2024 — scaffold architecture patterns

**Notes:**
- End Part A with actionable advice
- Key message: most teams underinvest in evals — this is the bottleneck
- Strong transition to Part B: "training-free gets you far, but training gets you further"

---

# Part B: Training Approaches (@Charlie)

**Duration:** ~30 minutes

---

## 3. Building a Training Loop

### Slide 14: Motivation

**Content:**
- "So you have an idea! How do we implement it?"
- Framing the problem

**Visual:**
- 

**Citations:**
- 

**Notes:**
- 

---

### Slide 15: Core RL Concepts

**Content:**
- Policy model
- Reference model
- Reward calculation service
- Experience buffer

**Visual:**
- 

**Citations:**
- TorchForge Zero-to-Forge Tutorial: https://meta-pytorch.org/torchforge/main/tutorials/zero-to-forge/1_RL_and_Forge_Fundamentals.html

**Notes:**
- 

---

### Slide 16: Case Study — Lean for IMO Problems

**Content:**
- Training a model to write Lean proofs
- miniF2F dataset
- Post-training focus

**Visual:**
- 

**Citations:**
- 

**Notes:**
- Clarification: this is for post-training

---

## 4. Infrastructure & Scaling

### 4.1 Memory & Compute

#### Slide 17: Memory Requirements

**Content:**
- Memory consumption at different scales:
  - 7B parameters
  - 32B parameters
  - 70B parameters

**Visual:**
- Table/chart showing memory requirements

**Citations:**
- 

**Notes:**
- 

---

#### Slide 18: Memory Reduction Techniques

**Content:**
- LoRA (Low-Rank Adaptation)
- Mixed precision training (FP4, FP8)
- DeepSpeed ZeRO stages 1-3 for offloading
- New optimizers

**Visual:**
- 

**Citations:**
- 

**Notes:**
- ⚠️ Flag: FP4/FP8 quantized training is unstable

---

### 4.2 Distributed Training

#### Slide 19: Parallelism Strategies

**Content:**
- DDP (Distributed Data Parallel)
- FSDP (Fully Sharded Data Parallel)
- TP (Tensor Parallelism)
- PP (Pipeline Parallelism)

**Visual:**
- Diagram showing different parallelism approaches

**Citations:**
- 

**Notes:**
- Practical note: Realistically you won't need to go beyond TP for most use cases

---

### 4.3 Cluster Management

#### Slide 20: HPC Infrastructure

**Content:**
- SLURM job scheduling
- InfiniBand networking

**Visual:**
- 

**Citations:**
- 

**Notes:**
- 

---

## 5. Rollout Infrastructure

#### Slide 21: Multi-Step Rollouts

**Content:**
- Setting up rollouts that can be multi-step
- Storing experiences
- Framework challenges

**Visual:**
- 

**Citations:**
- 

**Notes:**
- Pain point: TRL historically had poor efficiency/support for multi-step tool calling
- VLLM typically used for rollouts

---

#### Slide 22: Sandboxing for Rollouts
**Content:**
- Problem: Episodic contamination
- Need for ephemeral sandboxes
- Requirements:
  - Command execution
  - High concurrency
  - Elastic scaling

**Visual:**
- 

**Citations:**
- 

**Notes:**
- Solutions:
  - Self-rolled Docker
  - Modal
  - E2B (preferred)

---

#### Slide 26: Fault Tolerance

**Content:**
- Handling hardware failures
- Networking issues
- Techniques:
  - Async model snapshotting
  - Validation sweeps every N episodes
  - TorchTitan replication "stickiness"

**Visual:**
- 

**Citations:**
- 

**Notes:**
- 

---

## 6. Reward & Optimization

#### Slide 24: Reward Modelling

**Content:**
- Reward models
- Rubrics
- Issues:
  - Rate limiting
  - When to do backprop / calculate rewards
  - Off-policy staleness

**Visual:**
- 

**Citations:**
- 

**Notes:**
- Fix for staleness: importance sampling

---

#### Slide 25: Performance Profiling (Aside)

**Content:**
- Profiling tools: Inngest / telemetry for wall-time tracing
- Key insight: Speedups come from removing bubbles, not faster compute-bound ops
- Hardware profiling: CUDA graphs with NSight
- Acceleration: torch.compile, Unsloth, CUTLASS kernels

**Visual:**
- 

**Citations:**
- 

**Notes:**
- 

---

## 7. Putting It Together

#### Slide 26: Full Stack Overview

**Content:**
- E2B for sandboxing
- TorchForge for training
- VLLM for rollouts
- Rubrics for rewards

**Visual:**
- Architecture diagram

**Citations:**
- 

**Notes:**
- 

---

#### Slide 27: Model Management

**Content:**
- HuggingFace Hub (private org!)
- Validation: use SGLang or VLLM for rollouts
- Compute benchmark scores

**Visual:**
- 

**Citations:**
- 

**Notes:**
- 

---

# References

| Paper/Resource | Link |
|----------------|------|
| Language Agent Tree Search | https://arxiv.org/abs/2310.04406 |
| (Untitled) | https://arxiv.org/abs/2510.02557 |
| AlphaZero-like Tree Search for LLMs | https://arxiv.org/abs/2512.24601 |
| On-Policy Distillation | https://thinkingmachines.ai/blog/on-policy-distillation/ |
| TorchForge Tutorial | https://meta-pytorch.org/torchforge/main/tutorials/zero-to-forge/1_RL_and_Forge_Fundamentals.html |
| Planning Doc | https://docs.google.com/document/d/1oCn2zv6H6EMtll9_T6HYbIUmAPluWMyMzVIAFADi434 |

---

# Slide Count Summary

| Section | Slides | Owner |
|---------|--------|-------|
| Part A: Anatomy of an Agent | 1-9 | Charlie |
| Part A: Open Problems | 10-13 | Charlie |
| Part B: Training Loop Intro | 14-16 | Charlie |
| Part B: Infrastructure | 17-20 | Charlie |
| Part B: Rollouts | 21-23 | Charlie |
| Part B: Reward & Optimization | 24-25 | Charlie |
| Part B: Synthesis | 26-27 | Charlie |
| **Total** | **27 slides** | |

---

## Timing Estimate

| Part | Slides | Est. Time |
|------|--------|-----------|
| Part A | 13 | ~18-22 min |
| Part B | 14 | ~20-25 min |
| Buffer (transitions, Q&A) | — | ~5-8 min |
| **Total** | **27** | **~50-55 min** |

---

*Version 0.3 — 2026.01.15*
