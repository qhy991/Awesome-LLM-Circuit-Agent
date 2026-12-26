<div align="center">

# ![Awesome LLM Circuit Agent](assets/banner.svg)

LLM agents for **digital and analog circuit design**, from RTL generation to verification and transistor sizing.

[![Awesome](https://awesome.re/badge.svg)](https://awesome.re)
[![PRs welcome](https://img.shields.io/badge/PRs-welcome-347d63.svg)](#-contributing)

**[Digital RTL](#-digital-circuit-design-rtl) · [Analog](#-analog-circuit-design) · [Benchmarks](#-datasets--benchmarks) · [Maps](#-landscape-map) · [Contribute](#-contributing)**

</div>

## 📘 [When Does a Passing Circuit Stay Valid?](survey/main.pdf)

**A Survey and Empirical Reanalysis of LLM Agents for Circuit Design**<br>
Haiyan Qin · Beihang University · Preprint · 26 December 2026

Can an initial check tell you which circuit design agent to choose? Across 20 comparisons from 18 studies, stricter checks reduced reported passes in 19. In 13 of 14 comparisons with a single initial leader, the same system still won. In five of six ties for first place, the choice among tied systems affected how many designs passed.

**[Read the paper](survey/main.pdf) · [Download PDF](https://raw.githubusercontent.com/qhy991/Awesome-LLM-Circuit-Agent/main/survey/main.pdf) · [Explore the decision catalogue](survey/data/decisions.csv) · [Source and reproduction guide](survey/)**

## 📖 Table of Contents

| Area | Browse by task |
| :--- | :--- |
| **Digital** | [Generate RTL](#-code-generation--synthesis) · [Verify](#-verification--testing) · [Optimize PPA](#-optimization-ppa-aware) |
| **Methods** | [Reinforcement learning](#-reinforcement-learning-approaches) · [Multi-agent workflows](#-multi-agent-systems--workflows) · [Graph reasoning](#-reasoning--graph-based) |
| **Analog** | [Topology](#-topology--schematic-generation) · [Sizing](#-sizing--optimization) · [Workflows](#-workflows--multi-agent) · [Applications](#-specialized-applications) |
| **Study** | [Datasets](#-datasets--benchmarks) · [Analog Mind](#-analog-mind-series-behzad-razavi) · [Learning resources](#-resources--learning) |

## 🗺 Landscape Map

<details>
<summary><b>Selected milestones</b></summary>

<!-- LANDSCAPE-TIMELINE-REPORT:BEGIN -->

```mermaid
timeline
    title LLM Circuit Agent Field Timeline (Curated)
    2023-05 : Chip-Chat (Conversational HW Design)
    2023-07 : VeriGen
    2023-10 : VerilogEval
    2024-01 : RTLLM
    2024-07 : CodeV
             : Multi-modal Verilog Benchmark
             : LaMAGIC (Analog Topology)
    2025-04 : TuRTLe
             : ReasoningV
    2025-07 : ChipSeek-R1
    2025-08 : VeriRL
             : AnalogCoder-Pro
    2025-10 : EEschematic
             : VeriGRAG
    2025-11 : EARL
             : HeaRT (Analog AMS)
    2025-12 : ChipMind
             : AnalogSAGE
    2026-01 : ChipBench
             : VLM-CAD
    2026-03 : Design Conductor
             : FormalRTL
    2026-04 : AnalogMaster
             : Dr. RTL
    2026-05 : CPPL
             : A3D
             : RFAmpDesigner
```

<!-- LANDSCAPE-TIMELINE-REPORT:END -->

</details>

<details>
<summary><b>Full timeline (all curated entries)</b></summary>

<!-- LANDSCAPE-TIMELINE-FULL:BEGIN -->

```mermaid
timeline
    title LLM Circuit Agent Full Timeline (All Curated Entries)
    2023-05 : Chip-Chat
    2023-07 : VeriGen
             : Verilog_GitHub Dataset
    2023-10 : VerilogEval
    2023-12 : Improving Large Language Model Hardware Generating Quality through
    2024-01 : RTLLM
    2024-03 : Data is all you need
             : Learning-driven Physically-aware Large-scale Circuit Gate Sizing
    2024-04 : RTL-Repair
             : DE-HNN
    2024-06 : LLM-Enhanced Bayesian Optimization for Efficient Analog Layout Constraint
    2024-07 : CodeV
             : Large Language Model for Verilog Generation with Code-Structure-Guided
             : LaMAGIC
             : RoSE-Opt
             : AICircuit
             : Natural language is not enough
             : PyraNet-Verilog Dataset
    2024-11 : Schemato -- An LLM for Netlist-to-Schematic Conversion
    2024-12 : DocEDA
    2025-01 : MetRex
    2025-02 : CIRCUIT
             : Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit
    2025-03 : RTL-LLM
             : Improving LLM-Based Verilog Code Generation with Data Augmentation
             : LIMCA
             : VHDL GitHub Deduplicated
             : Chisel-Verilog Pairs
    2025-04 : SymRTLO
             : VFlow
             : ReasoningV
             : Towards Optimal Circuit Generation
             : TuRTLe
             : ReasoningV-5K Dataset
    2025-05 : VeriSynth
             : RTL++
             : Abstractions-of-Thought
             : FALCON
             : PyMTL-Verilog Pairs
    2025-06 : BugGen
             : ORFS-agent
             : AutoCircuit-RL
             : CIRCUITSYNTH-RL
             : SpiceMixer
             : A Large Language Model-based Multi-Agent Framework for Analog
    2025-07 : ChipSeek-R1
             : DiffCkt
             : AnalogTester
    2025-08 : VERIRL
             : ASIC-Agent
             : CRADLE
             : White-Box Reasoning
             : AnalogCoder-Pro
    2025-09 : LocalV
             : SPARC-RTL
             : RTLSeek
             : VeriReason
             : EEsizer
             : TopoSizing
             : Pluto
             : Refining Specs For LLM-Based RTL Agile Design
    2025-10 : VeriGRAG
             : DeepV
             : LLM-VeriPPA
             : REvolution
             : EEschematic
    2025-11 : PrefixGPT
             : QiMeng-CRUX
             : R3A
             : TB or Not TB
             : Automating Hardware Design and Verification from Architectural Papers
             : Think with Self-Decoupling and Self-Verification
             : CorrectHDL
             : EARL
             : HeaRT
             : AnaFlow
    2025-12 : AutoFSM
             : When Forgetting Builds Reliability
             : Mitigating Hallucinations and Omissions in LLMs for Invertible
             : Duet
             : Architect in the Loop Agentic Hardware Design and
             : David vs. Goliath
             : ChipMind
             : AnalogSAGE
             : NotSoTiny
             : Large Language Model for Verilog Code Generation
    2026-01 : GRPO with State Mutations
             : Automated QoR improvement in OpenROAD with coding agents
             : Veri-Sure
             : VLM-CAD
             : ChipBench
             : Bench4HLS
             : A New Benchmark for the Appropriate Evaluation of
    2026-02 : MING
             : ACE-RTL
             : FormalRTL
             : TriGen
             : SiliconMind-V1
             : ArchAgent
             : CktEvo
             : VeriInteresting
    2026-03 : Agent Factories for High Level Synthesis
             : IncreRTL
             : UCAgent
             : QiMeng-CodeV-SVA
             : AutoVeriFix+
             : SpecLoop
             : POET
             : CODMAS
             : Retrieve, Schedule, Reflect
             : LUMINA
             : Design Conductor
             : FluxEDA
             : Exploring the Agentic Frontier of Verilog Code Generation
             : Wrong Code, Right Structure
             : AnalogAgent
             : Causal AI For AMS Circuit Design
             : HWE-Bench
             : Synthesis-in-the-Loop Evaluation of LLMs for RTL Generation · Quality,
             : VERIBENCH
             : Energy Efficient Software Hardware CoDesign for Machine Learning ·
             : SCALE-Sim TPU
             : AI+HW 2035
             : ChatNeuroSim
             : BrainWave NPU Microarchitecture Analysis
             : EEschematic Presentation
             : ASIC Technology Lecture
             : Digital System Design PDF
             : Springer Book
    2026-04 : SafeTune
             : Exploring LLM-based Verilog Code Generation with Data-Efficient Fine-Tuning
             : HAVEN
             : From Language to Logic
             : ChatSVA
             : Automated SVA Generation with LLMs
             : From Indiscriminate to Targeted
             : How Can Reinforcement Learning Achieve Expert-level Placement?
             : RAG-Enhanced Kernel-Based Heuristic Synthesis (RKHS) · A Structured Methodology
             : TimingLLM
             : Autonomous Evolution of EDA Tools
             : Dr. RTL
             : Agentic Architect
             : VeriGraphi
             : Self-Calibrating LLM-Based Analog Circuit Sizing with Interpretable Design
             : AnalogMaster
             : RuC
    2026-05 : CPPL
             : UVmarvel
             : PipeRTL
             : A3D
             : Design Conductor 2.0
             : CircuitFormer
             : RFAmpDesigner
             : AssertLLM2
             : Bridging the Last Mile of Circuit Design
             : AMSnet-q
    2026-06 : LLM4RTL
             : EstRTL
             : Programming Domain-Specific FPGA Hardblocks from HLS · An RTL
             : CASS-RTL
             : VeriPilot
             : Shift-Left High-Level Synthesis Verification via Knowledge-Augmented LLM Agent
             : AUTOGATE
             : LongRTL
             : RTLScout
             : StepPRM-RTL
             : HORIZON
             : CHIA
             : PANDA
             : MultModLM
             : PDAgent-Bench
             : VHDLSuite
             : Croc
    2026-07 : RTLCurator
             : CircuitWeave
             : VClare
             : VeriRefine
             : Open-Source LLM-Driven Formal Verification
             : CircuitProver
             : MechMem-RTL
             : Rtl2lean
             : ARES
             : Can AI Agents Really Complete RTL-to-GDS? Lessons from
             : Towards Reliable AI-Assisted Analog Design
             : SABLE
             : Benchmarking LLMs for Verilog Design Flows
             : WaveformQA
             : ChipVerilog
             : LLM for EDA in Front-End Design
    2026-08 : RTLGuard
             : EAHC
             : SeqFeed
             : HINT
             : NoTB
             : Spec-Driven Hardware Evolution
             : LLM-Assisted Detection and Repair of Hardware Security Vulnerabilities
             : GoalEvolve
             : SynAct
             : Hierarchical IR Hardware Workflow
             : Beacon
             : Why Do Prefetchers Fail? Let Agents Answer
             : ArchAgent v2
             : LACE
             : Rethinking Agentic Kernel Generation for Emerging Accelerators
             : LLM-SPICEMixer
             : GateTruth
             : What Actually Runs on the Apple Neural Engine
             : LLMs in Digital EDA
    2026-09 : SpecLens
             : AHRR
             : HLSFactory-Agent
             : AgenticSizing
             : GRADE-RTL
             : VeriBugBench
             : HLS-Eval Agentic
    2026-10 : Who Plans, Who Edits?
             : ArchAgent Heterogeneous Systems
             : AI Hardware Design League
             : Hardware MCP Agent Benchmark
             : RTL Failure and Generalization
             : MCTS-SFT
             : CorrectRTL
             : Evidence-Guided RTL Repair
             : Independent Data-Integrity Verification
             : Back to the Future
             : Formulaic
             : SparseCraft
             : LAMP
             : RFChipAgent
             : VHDL-REPOBENCH
             : Executable HLS Repair Benchmark
             : LLM-Integrated Hardware Verification Survey
             : Pareto-Optimal RTL Generation
             : LLM CPU FPGA Loop
             : Rebuilding the Chip Design Toolchain
    2026-11 : AnalogLayoutWorld
             : Evaluating AI Agents for Industrial-Level Chip Floorplanning
             : RTLREX
             : Inference-Time Scaling in Agentic Hardware Verification Workflows
             : Agentic Python UVM Testbench Synthesis
             : Agentic AI Meets Formal Verification
             : Autonomous RTL and Synthesis Optimization
             : ChipOmni
             : PVTSizing 2.0
             : REFORGE
             : SecID
             : From FIPS to FPGA
             : DS2Agent
             : AMSchem
             : CASCoDe
             : OpenLayout
             : ICLayout-Bench
             : IC-Atlas
             : CLAD
    2026-12 : OptiLean
             : VeriPower
             : GENIE
```

<!-- LANDSCAPE-TIMELINE-FULL:END -->

</details>

<details>
<summary><b>Category map</b></summary>

<!-- LANDSCAPE-CATEGORY-MAP:BEGIN -->

```mermaid
flowchart TB
    subgraph digital_codegen["Digital · RTL Code Generation"]
        direction TB
        chip_chat["Chip-Chat<br/><i>Conversational LLM, Tapeout</i>"]
        verigen["VeriGen<br/><i>Finetuning</i>"]
        codev["CodeV<br/><i>Summarization</i>"]
        data_is_all_you_need["Data is all you need<br/><i>Finetuning</i>"]
        autofsm["AutoFSM<br/><i>FSM, Multi-Agent, IR</i>"]
        deepv["DeepV<br/><i>RAG</i>"]
        localv["LocalV<br/><i>Verilog, IP-level</i>"]
        mitigating_hallucinations_and_omissions["Mitigating Hallucinations and Omissions in LLMs for Invertible<br/><i>Hallucination Mitigation, LCT, Autoencoder</i>"]
        prefixgpt["PrefixGPT<br/><i>Prefix Adder, Transformer</i>"]
        qimeng_crux["QiMeng-CRUX<br/><i>NL2Verilog, CRUX</i>"]
        rtl_llm["RTL-LLM<br/><i>Multi-Language</i>"]
        sparc_rtl["SPARC-RTL<br/><i>Prompt Engineering</i>"]
        verigrag["VeriGRAG<br/><i>Structure-Aware</i>"]
        when_forgetting_builds_reliability["When Forgetting Builds Reliability<br/><i>LLM Unlearning, Hardware Code Generation</i>"]
        ace_rtl["ACE-RTL<br/><i>Agentic Context Evolution</i>"]
        agent_factories_for_high_level_synthesis["Agent Factories for High Level Synthesis<br/><i>HLS, Coding Agents, Multi-Agent</i>"]
        cass_rtl["CASS-RTL<br/><i>RTL Generation, Inference-time Steering</i>"]
        cppl["CPPL<br/><i>RTL Generation, Compiler-Mediated, CIRCT</i>"]
        circuitweave["CircuitWeave<br/><i>Multimodal RTL Generation</i>"]
        correctrtl["CorrectRTL<br/><i>Decomposition and Assertion-Guided Correction</i>"]
        eahc["EAHC<br/><i>Execution-Anchored Candidate Reranking</i>"]
        estrtl["EstRTL<br/><i>RTL Generation, Functional Estimation</i>"]
        exploring_llm_based_verilog_code_generat["Exploring LLM-based Verilog Code Generation with Data-Efficient Fine-Tuning<br/><i>Verilog Generation</i>"]
        genie_fpga["GENIE<br/><i>Agentic FPGA Accelerator Generation</i>"]
        hint["HINT<br/><i>Hardware-Intent IR, Pre-RTL Checking</i>"]
        incrertl["IncreRTL<br/><i>Incremental RTL, Requirement Evolution</i>"]
        llm4rtl["LLM4RTL<br/><i>RTL Generation, Tool-Augmented LLM</i>"]
        mcts_sft_verilog["MCTS-SFT<br/><i>Verifier-Guided Verilog Training Traces</i>"]
        ming["MING<br/><i>HLS, MLIR, CNN</i>"]
        programming_domain_specific_fpga_hardblo["Programming Domain-Specific FPGA Hardblocks from HLS · An RTL<br/><i>HLS, FPGA Hardblocks, RTL Blackbox</i>"]
        rtlcurator["RTLCurator<br/><i>RTL Generation, Data Curation</i>"]
        rtlguard["RTLGuard<br/><i>Backdoor Defense for RTL Generation</i>"]
        rtlrex["RTLREX<br/><i>Exact RTL recovery</i>"]
        safetune["SafeTune<br/><i>RTL Code Generation, Fine-Tuning Security</i>"]
        seqfeed["SeqFeed<br/><i>Sequential Behavior Feedback</i>"]
        speclens["SpecLens<br/><i>Specification-Derived Verilog Generation</i>"]
        vclare["VClare<br/><i>Verilog Generation, Specification Repair</i>"]
        verirefine["VeriRefine<br/><i>RTL Generation, Spec Refinement, ASTF</i>"]
    end
    subgraph digital_verification["Digital · Verification & Testing"]
        direction TB
        rtl_repair["RTL-Repair<br/><i>RTL Repair, Symbolic</i>"]
        automating_hardware_design_and_verificat["Automating Hardware Design and Verification from Architectural Papers<br/><i>Neural-Symbolic</i>"]
        buggen["BugGen<br/><i>Bug Synthesis, Multi-Agent</i>"]
        correcthdl["CorrectHDL<br/><i>HLS, RAG</i>"]
        duet["Duet<br/><i>Design Understanding, Experimentation</i>"]
        r3a["R3A<br/><i>RTL Repair, Multi-Agent</i>"]
        tb_or_not_tb["TB or Not TB<br/><i>Stimulus Gen, DPO</i>"]
        think_with_self_decoupling_and_self_veri["Think with Self-Decoupling and Self-Verification<br/><i>Self-Verification</i>"]
        verisynth["VeriSynth<br/><i>Formal Verification</i>"]
        agentic_ai_formal_verification["Agentic AI Meets Formal Verification<br/><i>Formal verification, specifications</i>"]
        agentic_python_uvm_testbench_synthesis["Agentic Python UVM Testbench Synthesis<br/><i>UVM synthesis, compiler feedback</i>"]
        autoverifix["AutoVeriFix+<br/><i>RTL Fixing, Concolic Testing</i>"]
        automated_sva_generation_with_llms["Automated SVA Generation with LLMs<br/><i>SVA Generation, Hardware Verification</i>"]
        bttf_verification["Back to the Future<br/><i>Agentic Waveform and RTL Debugging</i>"]
        clad_ic3["CLAD<br/><i>Formal Verification, Model Checking</i>"]
        chatsva["ChatSVA<br/><i>SVA Generation, Hardware Verification</i>"]
        circuitprover["CircuitProver<br/><i>Formal Verification, Lean 4</i>"]
        evidence_guided_rtl_repair["Evidence-Guided RTL Repair<br/><i>Repository-Level RTL Repair</i>"]
        formalrtl["FormalRTL<br/><i>Verified RTL Synthesis, Formal Equivalence</i>"]
        fips_to_fpga_agents["From FIPS to FPGA<br/><i>Post-quantum hardware verification gaps</i>"]
        from_indiscriminate_to_targeted["From Indiscriminate to Targeted<br/><i>RTL Verification, Assertion Generation</i>"]
        from_language_to_logic["From Language to Logic<br/><i>SVA Generation, Formal Verification</i>"]
        grpo_with_state_mutations["GRPO with State Mutations<br/><i>Test Plan Generation, GRPO, RL</i>"]
        haven["HAVEN<br/><i>UVM Testbench Generation</i>"]
        coverage_integrity_agent["Independent Data-Integrity Verification<br/><i>Functional Coverage Closure, Scoreboard</i>"]
        inference_time_scaling_agentic_hardware_verification["Inference-Time Scaling in Agentic Hardware Verification Workflows<br/><i>Agentic UVM verification</i>"]
        llm_assisted_detection_and_repair_of_har["LLM-Assisted Detection and Repair of Hardware Security Vulnerabilities<br/><i>Hardware Security, CWE Detection</i>"]
        mechmem_rtl["MechMem-RTL<br/><i>RTL Repair, Mechanism Memory</i>"]
        notb["NoTB<br/><i>Cross-Model Formal Consensus</i>"]
        open_source_llm_driven_formal_verificati["Open-Source LLM-Driven Formal Verification<br/><i>Formal Verification, RTL Repair</i>"]
        optilean["OptiLean<br/><i>Lean-gated hardware optimization</i>"]
        qimeng_codev_sva["QiMeng-CodeV-SVA<br/><i>Assertion Generation, NL2SVA</i>"]
        reforge["REFORGE<br/><i>RTL bug repair</i>"]
        rtl2lean["Rtl2lean<br/><i>Formal Verification, RTL-to-Lean</i>"]
        secid["SecID<br/><i>Threat-aware RTL asset identification</i>"]
        shift_left_high_level_synthesis_verifica["Shift-Left High-Level Synthesis Verification via Knowledge-Augmented LLM Agent<br/><i>HLS Verification, Shift-Left</i>"]
        spec_driven_hardware_evolution["Spec-Driven Hardware Evolution<br/><i>Executable Contracts, Proof-Guided RTL Update</i>"]
        specloop["SpecLoop<br/><i>RTL-to-Specification, Formal Verification</i>"]
        ucagent["UCAgent<br/><i>Functional Verification, Block-Level</i>"]
        uvmarvel["UVmarvel<br/><i>UVM Verification, Subsystem-level RTL</i>"]
        veripilot["VeriPilot<br/><i>RTL Debugging, Golden Model, CDFG</i>"]
    end
    subgraph digital_optimization["Digital · PPA Optimization"]
        direction TB
        improving_large_language_model_hardware["Improving Large Language Model Hardware Generating Quality through<br/><i>Post-LLM Search</i>"]
        chipseek_r1["ChipSeek-R1<br/><i>RL, PPA</i>"]
        llm_verippa["LLM-VeriPPA<br/><i>PPA Optimization</i>"]
        orfs_agent["ORFS-agent<br/><i>Physical Design</i>"]
        symrtlo["SymRTLO<br/><i>Symbolic Reasoning</i>"]
        ares["ARES<br/><i>RTL Optimization, PPA, Cost-Aware Agents</i>"]
        autogate["AUTOGATE<br/><i>RTL Optimization, Clock Gating, Power</i>"]
        automated_qor_improvement_in_openroad_wi["Automated QoR improvement in OpenROAD with coding agents<br/><i>OpenROAD, Coding Agents, PPA</i>"]
        autonomous_evolution_of_eda_tools["Autonomous Evolution of EDA Tools<br/><i>EDA Tools, Multi-Agent, Self-Evolution</i>"]
        autonomous_rtl_synthesis_optimization["Autonomous RTL and Synthesis Optimization<br/><i>Self-improving RTL agents</i>"]
        codmas["CODMAS<br/><i>RTL Optimization, Multi-Agent, PPA</i>"]
        dr_rtl["Dr. RTL<br/><i>RTL Optimization, Agentic Workflow</i>"]
        goalevolve["GoalEvolve<br/><i>Goal-Driven Physical Design Evolution</i>"]
        how_can_reinforcement_learning_achieve_e["How Can Reinforcement Learning Achieve Expert-level Placement?<br/><i>Chip Placement, Reinforcement Learning</i>"]
        lumina["LUMINA<br/><i>GPU DSE, Bottleneck Analysis, LLM-guided</i>"]
        longrtl["LongRTL<br/><i>RTL Optimization, Long Context, Graph-RAG</i>"]
        poet["POET<br/><i>PPA Optimization, Power-Oriented</i>"]
        pipertl["PipeRTL<br/><i>RTL Optimization, Pipeline Optimization</i>"]
        rag_enhanced_kernel_based_heuristic_synt["RAG-Enhanced Kernel-Based Heuristic Synthesis (RKHS) · A Structured Methodology<br/><i>HLS Scheduling, Heuristic Synthesis, RAG</i>"]
        rtlscout["RTLScout<br/><i>RTL Optimization, Agentic Workflow, PPA</i>"]
        eda_toolchain_rebuilding["Rebuilding the Chip Design Toolchain<br/><i>Agentic EDA Tool Rebuilding</i>"]
        retrieve_schedule_reflect["Retrieve, Schedule, Reflect<br/><i>QoR Optimization, Agentic Workflow, RAG</i>"]
        synact["SynAct<br/><i>Adaptive Synthesis Optimization</i>"]
        timingllm["TimingLLM<br/><i>Timing Prediction, RTL Analysis</i>"]
        trigen["TriGen<br/><i>NPU Architecture, SW-HW Co-Design</i>"]
    end
    subgraph digital_rl["Digital · Reinforcement Learning"]
        direction TB
        large_language_model_for_verilog_generat["Large Language Model for Verilog Generation with Code-Structure-Guided<br/><i>Structure-Guided</i>"]
        earl["EARL<br/><i>Entropy-Aware</i>"]
        improving_llm_based_verilog_code_generat["Improving LLM-Based Verilog Code Generation with Data Augmentation<br/><i>Data Augmentation</i>"]
        revolution["REvolution<br/><i>Evolutionary Algo</i>"]
        rtlseek["RTLSeek<br/><i>Diversity-Oriented</i>"]
        verirl["VERIRL<br/><i>RL</i>"]
        verireason["VeriReason<br/><i>RL, Reasoning</i>"]
        pareto_rtl_rl["Pareto-Optimal RTL Generation<br/><i>Multi-Objective PPA Optimization</i>"]
        stepprm_rtl["StepPRM-RTL<br/><i>RTL Generation, Process Reward Model, RAFT</i>"]
    end
    subgraph digital_multiagent["Digital · Multi-Agent & Workflows"]
        direction TB
        asic_agent["ASIC-Agent<br/><i>ASIC Design, Multi-Agent, OpenLane</i>"]
        architect_in_the_loop_agentic_hardware_d["Architect in the Loop Agentic Hardware Design and<br/><i>Agentic Design, Processor Design</i>"]
        cradle["CRADLE<br/><i>DSE, Multi-Agent</i>"]
        david_vs_goliath["David vs. Goliath<br/><i>Agentic AI, Small Models</i>"]
        vflow["VFlow<br/><i>Agentic Workflow</i>"]
        a3d["A3D<br/><i>Accelerator Design, HLS, Multi-Agent</i>"]
        ahrr["AHRR<br/><i>Agentic HLS with RTL Refinement</i>"]
        ai_hardware_design_league["AI Hardware Design League<br/><i>LLM-Assisted Chip Design Education</i>"]
        agentic_architect["Agentic Architect<br/><i>Architecture Optimization, Agentic AI</i>"]
        archagent["ArchAgent<br/><i>Agentic AI, Architecture Discovery</i>"]
        archagent_heterogeneous_systems["ArchAgent Heterogeneous Systems<br/><i>Heterogeneous System Design Exploration</i>"]
        archagent_v2["ArchAgent v2<br/><i>Cascaded Evolution, Prefetching</i>"]
        beacon["Beacon<br/><i>Report-Driven Multi-Chiplet HW-DSE</i>"]
        chia["CHIA<br/><i>HW/SW Co-Design, Agentic Framework</i>"]
        can_ai_agents_really_complete_rtl_to_gds["Can AI Agents Really Complete RTL-to-GDS? Lessons from<br/><i>Agentic EDA, RTL-to-GDS</i>"]
        chipomni["ChipOmni<br/><i>General EDA agent</i>"]
        ds2agent["DS2Agent<br/><i>Embedded board-level design</i>"]
        design_conductor["Design Conductor<br/><i>Agentic Hardware Design</i>"]
        design_conductor_2_0["Design Conductor 2.0<br/><i>Agentic Hardware Design</i>"]
        exploring_the_agentic_frontier_of_verilo["Exploring the Agentic Frontier of Verilog Code Generation<br/><i>Agentic Verilog Generation</i>"]
        fluxeda["FluxEDA<br/><i>Agentic EDA, Stateful Execution</i>"]
        formulaic["Formulaic<br/><i>Agentic Hardware-Software Co-Design</i>"]
        hlsfactory_agent["HLSFactory-Agent<br/><i>Agentic HLS Dataset Curation</i>"]
        horizon["HORIZON<br/><i>Agentic Hardware Design, Repository-Level</i>"]
        hierarchical_ir_hardware_workflow["Hierarchical IR Hardware Workflow<br/><i>Hierarchical IRs, End-to-End Multi-Agent</i>"]
        lace["LACE<br/><i>RISC-V Instruction Extension, Multi-Agent</i>"]
        llm_cpu_fpga_loop["LLM CPU FPGA Loop<br/><i>Human-Supervised CPU Design with FPGA Feedback</i>"]
        rethinking_agentic_kernel_generation_for["Rethinking Agentic Kernel Generation for Emerging Accelerators<br/><i>Agentic Kernel Generation</i>"]
        siliconmind_v1["SiliconMind-V1<br/><i>Multi-Agent, Distillation, Debug-Reasoning</i>"]
        sparsecraft["SparseCraft<br/><i>Agentic Sparse Hardware-Software Co-Optimization</i>"]
        veri_sure["Veri-Sure<br/><i>Multi-Agent, Formal Verification</i>"]
        verigraphi["VeriGraphi<br/><i>Hierarchical RTL Generation, Multi-Agent</i>"]
        veripower["VeriPower<br/><i>Spiral chip design and verification</i>"]
        why_do_prefetchers_fail["Why Do Prefetchers Fail? Let Agents Answer<br/><i>Autoresearch, Prefetcher Design</i>"]
    end
    subgraph digital_reasoning["Digital · Reasoning & Graph"]
        direction TB
        abstractions_of_thought["Abstractions-of-Thought<br/><i>IR, Reasoning</i>"]
        circuit["CIRCUIT<br/><i>Reasoning</i>"]
        chipmind["ChipMind<br/><i>RAG, Knowledge Graph, Reasoning</i>"]
        rtl["RTL++<br/><i>Graph-enhanced</i>"]
        reasoningv["ReasoningV<br/><i>Hybrid Reasoning</i>"]
        wrong_code_right_structure["Wrong Code, Right Structure<br/><i>Netlist Representation Learning</i>"]
    end
    subgraph analog_topology["Analog · Topology & Schematic"]
        direction TB
        lamagic["LaMAGIC<br/><i>Topology Generation</i>"]
        schemato_an_llm_for_netlist_to_schematic["Schemato -- An LLM for Netlist-to-Schematic Conversion<br/><i>Netlist-to-Schematic</i>"]
        autocircuit_rl["AutoCircuit-RL<br/><i>Analog Topology, RL, Instruction Tuning</i>"]
        circuitsynth_rl["CIRCUITSYNTH-RL<br/><i>Analog Topology, RL, Topology Synthesis</i>"]
        diffckt["DiffCkt<br/><i>Diffusion Model</i>"]
        eeschematic["EEschematic<br/><i>MLLM, Schematic</i>"]
        spicemixer["SpiceMixer<br/><i>Netlist Evolution</i>"]
        amschem["AMSchem<br/><i>Verifiable AMS schematic generation</i>"]
        circuitformer["CircuitFormer<br/><i>Analog Topology, Circuit Tokenizer</i>"]
        llm_spicemixer["LLM-SPICEMixer<br/><i>LLM-Guided Genetic Netlist Evolution</i>"]
    end
    subgraph analog_sizing["Analog · Sizing & Optimization"]
        direction TB
        llm_enhanced_bayesian_optimization_for_e["LLM-Enhanced Bayesian Optimization for Efficient Analog Layout Constraint<br/><i>Bayesian Opt</i>"]
        learning_driven_physically_aware_large_s["Learning-driven Physically-aware Large-scale Circuit Gate Sizing<br/><i>Gate Sizing</i>"]
        rose_opt["RoSE-Opt<br/><i>RL, Optimization</i>"]
        eesizer["EEsizer<br/><i>Transistor Sizing</i>"]
        heart["HeaRT<br/><i>Reasoning, Optimization</i>"]
        toposizing["TopoSizing<br/><i>Topology-based</i>"]
        white_box_reasoning["White-Box Reasoning<br/><i>gm/Id, White-Box</i>"]
        agentic_sizing["AgenticSizing<br/><i>Topology-Aware Multi-Agent Sizing</i>"]
        lamp_analog_placement["LAMP<br/><i>LLM-Driven Analog Placement</i>"]
        pvtsizing_2["PVTSizing 2.0<br/><i>PVT-aware analog sizing</i>"]
        rfampdesigner["RFAmpDesigner<br/><i>RF Amplifier Sizing, Multi-Agent</i>"]
        rfchipagent["RFChipAgent<br/><i>Multi-Agent Analog/RF Design Flow</i>"]
        self_calibrating_llm_based_analog_circui["Self-Calibrating LLM-Based Analog Circuit Sizing with Interpretable Design<br/><i>Analog Sizing, Self-Calibration</i>"]
        vlm_cad["VLM-CAD<br/><i>VLM, Collaborative Agent</i>"]
    end
    subgraph analog_workflow["Analog · Workflows & Multi-Agent"]
        direction TB
        a_large_language_model_based_multi_agent["A Large Language Model-based Multi-Agent Framework for Analog<br/><i>Sizing Relationships</i>"]
        anaflow["AnaFlow<br/><i>Workflow</i>"]
        analogcoder_pro["AnalogCoder-Pro<br/><i>MLLM, Unifying</i>"]
        analogsage["AnalogSAGE<br/><i>Multi-Agent, Self-evolving</i>"]
        towards_optimal_circuit_generation["Towards Optimal Circuit Generation<br/><i>Multi-Agent</i>"]
        analogagent["AnalogAgent<br/><i>Multi-Agent, Self-Evolving Memory</i>"]
        analogmaster["AnalogMaster<br/><i>End-to-End Analog Design, Image-to-Netlist</i>"]
        cascode["CASCoDe<br/><i>Analog sizing-layout co-design</i>"]
        panda["PANDA<br/><i>End-to-End Analog Design, Topology, Sizing</i>"]
        sable["SABLE<br/><i>Analog Optimization, Closed-Loop Agent</i>"]
        towards_reliable_ai_assisted_analog_desi["Towards Reliable AI-Assisted Analog Design<br/><i>SAR ADC, Template-Constrained Agents</i>"]
        analog_layout_model_routing["Who Plans, Who Edits?<br/><i>Cost-Aware Analog Layout Repair</i>"]
    end
    subgraph analog_specialized["Analog · Specialized Applications"]
        direction TB
        aicircuit["AICircuit<br/><i>Dataset, Benchmark</i>"]
        de_hnn["DE-HNN<br/><i>Netlist Representation</i>"]
        doceda["DocEDA<br/><i>Document Extraction</i>"]
        analogtester["AnalogTester<br/><i>Testbench Generation</i>"]
        falcon["FALCON<br/><i>Layout-Constrained</i>"]
        limca["LIMCA<br/><i>In-Memory Computing</i>"]
        towards_understanding_fine_tuning_mechan["Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit<br/><i>Circuit Analysis</i>"]
        causal_ai_for_ams_circuit_design["Causal AI For AMS Circuit Design<br/><i>AMS, Causal Inference, Interpretability</i>"]
    end
    subgraph datasets["Datasets & Benchmarks"]
        direction TB
        verilogeval["VerilogEval<br/><i>Verilog Benchmark</i>"]
        verilog_github_dataset["Verilog_GitHub Dataset<br/><i>Verilog Dataset</i>"]
        natural_language_is_not_enough["Natural language is not enough<br/><i>Multi-modal, Verilog Benchmark</i>"]
        pyranet_verilog_dataset["PyraNet-Verilog Dataset<br/><i>Verilog Dataset</i>"]
        rtllm["RTLLM<br/><i>RTL Benchmark</i>"]
        chisel_verilog_pairs["Chisel-Verilog Pairs<br/><i>Chisel Dataset</i>"]
        metrex["MetRex<br/><i>Metric Reasoning</i>"]
        notsotiny["NotSoTiny<br/><i>RTL Benchmark, Tiny Tapeout</i>"]
        pluto["Pluto<br/><i>Efficiency Benchmark</i>"]
        pymtl_verilog_pairs["PyMTL-Verilog Pairs<br/><i>PyMTL Dataset</i>"]
        reasoningv_5k_dataset["ReasoningV-5K Dataset<br/><i>Reasoning Dataset</i>"]
        refining_specs_for_llm_based_rtl_agile_d["Refining Specs For LLM-Based RTL Agile Design<br/><i>Spec Refining</i>"]
        turtle["TuRTLe<br/><i>RTL Evaluation, Unified Benchmark</i>"]
        vhdl_github_deduplicated["VHDL GitHub Deduplicated<br/><i>VHDL Dataset</i>"]
        a_new_benchmark_for_the_appropriate_eval["A New Benchmark for the Appropriate Evaluation of<br/><i>RTL-OPT, PPA Optimization, RTL Benchmark</i>"]
        amsnet_q["AMSnet-q<br/><i>AMS Dataset Construction</i>"]
        analoglayoutworld["AnalogLayoutWorld<br/><i>Analog Layout, Agent Benchmark</i>"]
        assertllm2["AssertLLM2<br/><i>SVA Generation, Assertion Benchmark</i>"]
        bench4hls["Bench4HLS<br/><i>HLS, Benchmark, PPA Analysis</i>"]
        benchmarking_llms_for_verilog_design_flo["Benchmarking LLMs for Verilog Design Flows<br/><i>Verilog Benchmark, End-to-End Validation</i>"]
        bridging_the_last_mile_of_circuit_design["Bridging the Last Mile of Circuit Design<br/><i>Post-EDA Benchmark, PPA Convergence</i>"]
        chipbench["ChipBench<br/><i>Verilog Generation, Debugging</i>"]
        chipverilog["ChipVerilog<br/><i>Verilog Benchmark, OpenCores</i>"]
        cktevo["CktEvo<br/><i>Repo-level RTL, Benchmark, PPA Evolution</i>"]
        evaluating_ai_agents_for_industrial_level_chip["Evaluating AI Agents for Industrial-Level Chip Floorplanning<br/><i>Chip Floorplanning, Agent Evaluation</i>"]
        hls_repair_benchmark["Executable HLS Repair Benchmark<br/><i>Executable HLS Repair Evaluation</i>"]
        grade_rtl["GRADE-RTL<br/><i>Implementation-Aware RTL Evaluation</i>"]
        gatetruth["GateTruth<br/><i>RTL Benchmark Audit, Mutation Testing</i>"]
        hls_eval_agentic["HLS-Eval Agentic<br/><i>Agentic HLS Evaluation</i>"]
        hwe_bench["HWE-Bench<br/><i>Board-level Schematic Design, Benchmark</i>"]
        hardware_mcp_benchmark["Hardware MCP Agent Benchmark<br/><i>Hardware Tool-Calling Agent Evaluation</i>"]
        ic_atlas["IC-Atlas<br/><i>Specification-to-layout benchmark</i>"]
        iclayout_bench["ICLayout-Bench<br/><i>Custom layout benchmark</i>"]
        multmodlm["MultModLM<br/><i>Multi-modal, Schematic Generation</i>"]
        openlayout["OpenLayout<br/><i>VLSI physical design platform</i>"]
        pdagent_bench["PDAgent-Bench<br/><i>Physical Design, Agent Benchmark, VLSI</i>"]
        rtl_failure_generalization["RTL Failure and Generalization<br/><i>RTL Error Taxonomy and Evaluation</i>"]
        ruc["RuC<br/><i>RTL Benchmark Generation, Code Completion</i>"]
        synthesis_in_the_loop_evaluation_of_llms["Synthesis-in-the-Loop Evaluation of LLMs for RTL Generation · Quality,<br/><i>RTL Evaluation, Synthesis-in-the-Loop, HQI</i>"]
        veribench["VERIBENCH<br/><i>Formal Verification</i>"]
        vhdl_repobench["VHDL-REPOBENCH<br/><i>Repository-Level VHDL Benchmark</i>"]
        vhdlsuite["VHDLSuite<br/><i>VHDL Benchmark, Data Synthesis</i>"]
        veribugbench["VeriBugBench<br/><i>Verilog RTL Debugging Benchmark</i>"]
        veriinteresting["VeriInteresting<br/><i>Empirical Study, Prompt Engineering</i>"]
        waveformqa["WaveformQA<br/><i>Waveform Reasoning, Temporal QA</i>"]
    end
    subgraph resources["Resources & Surveys"]
        direction TB
        large_language_model_for_verilog_code_ge["Large Language Model for Verilog Code Generation<br/><i>Verilog Code Generation, LLM</i>"]
        ai_hw_2035["AI+HW 2035<br/><i>AI+HW Co-Design</i>"]
        asic_technology_lecture["ASIC Technology Lecture<br/><i>ASIC</i>"]
        brainwave_npu_microarchitecture_analysis["BrainWave NPU Microarchitecture Analysis<br/><i>NPU Architecture</i>"]
        chatneurosim["ChatNeuroSim<br/><i>CIM Accelerator, Agentic Optimization</i>"]
        croc["Croc<br/><i>Open-Source SoC, VLSI Education, RISC-V</i>"]
        digital_system_design_pdf["Digital System Design PDF<br/><i>Digital Design</i>"]
        eeschematic_presentation["EEschematic Presentation<br/><i>AMS Circuit</i>"]
        energy_efficient_software_hardware_codes["Energy Efficient Software Hardware CoDesign for Machine Learning ·<br/><i>Energy Efficiency, SW-HW Co-Design</i>"]
        llm_for_eda_in_front_end_design["LLM for EDA in Front-End Design<br/><i>Front-End EDA, Agentic AI</i>"]
        llm_hardware_verification_survey["LLM-Integrated Hardware Verification Survey<br/><i>Hardware Verification Survey</i>"]
        llms_in_digital_eda["LLMs in Digital EDA<br/><i>Generator-Agent-Orchestrator Perspective</i>"]
        scale_sim_tpu["SCALE-Sim TPU<br/><i>TPU, Cycle-Accurate Simulation</i>"]
        springer_book["Springer Book<br/><i>Digital Design</i>"]
        ane_llm_measurements["What Actually Runs on the Apple Neural Engine<br/><i>ANE Placement and Decode Measurement</i>"]
    end
```

<!-- LANDSCAPE-CATEGORY-MAP:END -->

</details>

<details>
<summary>How to update the maps</summary>

GitHub **natively renders Mermaid** in README files. The landscape is maintained in [`llm_circuit_agent_landscape/`](llm_circuit_agent_landscape/): **edit YAML → generate Mermaid → sync to README**.

```bash
cd llm_circuit_agent_landscape && make all   # validate + render + sync README
```

[Original cover illustration](assets/cover.png)

</details>

---

## 💻 Digital Circuit Design (RTL)

### 📝 Code Generation & Synthesis

[Specifications and representations](#specifications-and-representations) · [Feedback and refinement](#feedback-and-refinement) · [Training data and model reliability](#training-data-and-model-reliability) · [Retrieval and prompting](#retrieval-and-prompting) · [HLS and specialized designs](#hls-and-specialized-designs)

#### Specifications and representations

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**RTLREX: LLM-Guided Framework for Exact High-Level RTL Recovery**](https://arxiv.org/abs/2611.10798) |Wuqian Tang|Wuqian Tang|National Tsing Hua University; The Chinese University of Hong Kong| arXiv | 2026.11 | [GitHub](https://github.com/wuqian-tang/RTLREX) | RTL Recovery, Tool-Grounded Reasoning, Sequential Equivalence |
| [**SpecLens: LLM-Based Verilog Generation with Specification-Derived Constraints via Behavioral Divergence**](https://arxiv.org/abs/2609.16729) |-|-|-| ASP-DAC 2027 | 2026.09 | [Code](https://anonymous.4open.science/r/SpecLens-4632/) | Verilog Generation, Specification-Derived Constraints, Behavioral Divergence, Spec-to-RTL |
| [**HINT: Toward an Executable Hardware-Intent Representation Layer for LLM-Driven RTL Generation**](https://arxiv.org/abs/2608.07625) |-|-|-| arXiv | 2026.08 | - | Hardware-Intent IR, Pre-RTL Checking, RTL Lowering, Staged Workflow |
| [**CircuitWeave: Topology-Behavior Alignment for Executable Multimodal RTL Generation**](https://arxiv.org/abs/2607.23523) |-|-|-| arXiv | 2026.07 | [Dataset](https://huggingface.co/datasets/fengjiahao0421/CircuitWeave) | Multimodal RTL Generation, Topology-Behavior Alignment, Circuit Contracts |
| [**VClare: Resolving Imperfect Specifications in LLM-Based Verilog Generation**](https://arxiv.org/abs/2607.24854) |-|-|-| arXiv | 2026.07 | [Code](https://anonymous.4open.science/r/VClare/) | Verilog Generation, Specification Repair, Imperfect Specifications |
| [**CPPL: A Circuit Prompt Programming Language**](https://arxiv.org/abs/2605.17892) |-|-|-| arXiv | 2026.05 | [Github](https://github.com/SawyDust1228/CPPL) | RTL Generation, Compiler-Mediated, CIRCT, Circuit IR |
| [**IncreRTL: Traceability-Guided Incremental RTL Generation under Requirement Evolution**](https://arxiv.org/abs/2603.25769) |-|-|-| arXiv | 2026.03 | - | Incremental RTL, Requirement Evolution, Traceability, EvoRTL-Bench |
| [**AutoFSM: A Multi-agent Framework for FSM Code Generation with IR and SystemC-Based Testing**](https://arxiv.org/abs/2512.11398) |-|-|-| arXiv | 2025.12 | - | FSM, Multi-Agent, IR, SystemC |
| [**QiMeng-CRUX: Narrowing the Gap between Natural Language and Verilog via Core Refined Understanding eXpression**](https://arxiv.org/abs/2511.20099) |-|-|-| arXiv | 2025.11 | - | NL2Verilog, CRUX |

#### Feedback and refinement

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**CorrectRTL: Boost RTL Generation Quality Through Automated Self-Correction with Instruction Decomposition**](https://arxiv.org/abs/2610.24977) |-|-|-| ICCAD 2026 | 2026.10 | [Benchmark and Dataset](https://github.com/hkust-zhiyao/CorrectRTL) | RTL Generation, Instruction Decomposition, Assertion-Guided Correction, ScaleBench |
| [**Execution-Anchored Hallucination Calibration Reranking for Verilog Code Generation**](https://arxiv.org/abs/2608.22938) |-|-|-| arXiv | 2026.08 | - | Verilog Generation, Candidate Reranking, Execution Verification, Hallucination Calibration |
| [**SeqFeed: Improving Agentic RTL Code Generation with Sequential Behavior Feedback**](https://arxiv.org/abs/2608.16934) |-|-|-| arXiv | 2026.08 | - | Agentic RTL Generation, Sequential Feedback, Waveform Querying, Dependency Tracing |
| [**VeriRefine: A Progressive Approach to Synthesizable RTL Design Generation Using LLMs**](https://arxiv.org/abs/2607.18519) |-|-|-| arXiv | 2026.07 | - | RTL Generation, Spec Refinement, ASTF, Agentic Repair |
| [**LLM4RTL: Tool-Assisted LLM for RTL Generation**](https://arxiv.org/abs/2606.15500) |-|-|-| arXiv | 2026.06 | - | RTL Generation, Tool-Augmented LLM, JRCRC Pipeline |
| [**EstRTL: Functional Estimation Guided RTL Code Generation**](https://arxiv.org/abs/2606.09867) |-|-|-| arXiv | 2026.06 | - | RTL Generation, Functional Estimation, Multi-Agent |
| [**CASS-RTL: Correctness-Aware Subspace Steering for RTL Generation with LLMs**](https://arxiv.org/abs/2606.05680) |-|-|-| arXiv | 2026.06 | [Github](https://github.com/mhakyash/CASS-RTL) | RTL Generation, Inference-time Steering, Correctness |
| [**ACE-RTL: When Agentic Context Evolution Meets RTL-Specialized LLMs**](https://arxiv.org/abs/2602.10218) |-|-|-| arXiv | 2026.02 | - | Agentic Context Evolution, RTL-Specialized LLM |
| [**Mitigating Hallucinations and Omissions in LLMs for Invertible Problems: An Application to Hardware Logic Design Automation**](https://arxiv.org/pdf/2512.03053) |-|-|-| arXiv | 2025.12 | - | Hallucination Mitigation, LCT, Autoencoder |

#### Training data and model reliability

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Search-Guided Reasoning Trace Curation for Verilog Generation**](https://arxiv.org/abs/2610.37706) |-|-|-| arXiv | 2026.10 | - | Verilog Generation, MCTS, Verifier-Guided Trace Curation, Supervised Fine-Tuning |
| [**RTLGuard: A Lightweight Teacher-Student Defense for Poisoned RTL Code Generation Models**](https://arxiv.org/abs/2608.26049) |-|-|-| ICCAD 2026 | 2026.08 | - | RTL Code Generation, Backdoor Defense, Teacher-Student Learning, Knowledge Distillation |
| [**RTLCurator: Label-Efficient Data Curation for RTL Generation**](https://arxiv.org/abs/2607.29283) |-|-|-| arXiv | 2026.07 | - | RTL Generation, Data Curation, Label Efficiency, Behavior-Aware Filtering |
| [**SafeTune: Mitigating Data Poisoning in LLM Fine-Tuning for RTL Code Generation**](https://arxiv.org/abs/2604.27238) |-|-|-| arXiv | 2026.04 | - | RTL Code Generation, Fine-Tuning Security, Data Poisoning, Hardware Trojan |
| [**Exploring LLM-based Verilog Code Generation with Data-Efficient Fine-Tuning and Testbench Automation**](https://arxiv.org/abs/2604.15388) |-|-|-| arXiv | 2026.04 | - | Verilog Generation, Data-Efficient Fine-Tuning, Testbench Automation |
| [**When Forgetting Builds Reliability: LLM Unlearning for Reliable Hardware Code Generation**](https://arxiv.org/pdf/2512.05341) |-|-|-| arXiv | 2025.12 | - | LLM Unlearning, Hardware Code Generation |
| [**RTL-LLM: Large Language Models for Hardware Design**](https://www2.eecs.berkeley.edu/Pubs/TechRpts/2025/EECS-2025-104.pdf) |-|-|-| UC Berkeley | 2025 | - | Multi-Language |
| [**CodeV: Empowering LLMs with HDL Generation through Multi-Level Summarization**](https://arxiv.org/abs/2407.10424) |-|-|-| arXiv | 2024.07 | [Model](https://huggingface.co/yang-z/CodeV-DS-6.7B) | Summarization |
| [**Data is all you need: Finetuning LLMs for Chip Design via an Automated design-data augmentation framework**](https://arxiv.org/abs/2403.11202) |-|-|-| DAC 2024 | 2024.03 | - | Finetuning |
| [**VeriGen: A Large Language Model for Verilog Code Generation**](https://arxiv.org/abs/2308.00708) |-|-|-| arXiv | 2023.07 | [Model](https://huggingface.co/shailja/fine-tuned-codegen-2B-Verilog) | Finetuning |

#### Retrieval and prompting

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**VeriGRAG: Enhancing LLM-Based Verilog Code Generation with Structure-Aware Soft Prompts**](https://arxiv.org/abs/2510.15914) |-|-|-| arXiv | 2025.10 | - | Structure-Aware |
| [**DeepV: A Model-Agnostic Retrieval-Augmented Framework for Verilog Code Generation**](https://arxiv.org/abs/2510.05327) |-|-|-| arXiv | 2025.10 | [Space](https://huggingface.co/spaces/FICS-LLM/DeepV) | RAG |
| [**LocalV: Exploiting Information Locality for IP-level Verilog Generation**](https://openreview.net/forum?id=jiFcyj5VLe) |-|-|-| ICLR 2026 | 2025.09 | - | Verilog, IP-level |
| [**SPARC-RTL: Stochastic Prompt-Assisted RTL Code Synthesis**](https://openreview.net/forum?id=VdoEQJufI8) |-|-|-| ICLR 2026 | 2025.09 | - | Prompt Engineering |
| [**Chip-Chat: Challenges and Opportunities in Conversational Hardware Design**](https://arxiv.org/pdf/2305.13243v2) |-|-|-| arXiv | 2023.05 | [Github](https://github.com/MJoergen/ChipChatData) | Conversational LLM, Tapeout |

#### HLS and specialized designs

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**GENIE: Letting Coding Agents Out of the Bottle for Hardware Design**](https://arxiv.org/abs/2612.15051) |Maximilian Jakob Heer|-|ETH Zurich| arXiv | 2026.12 | - | Coding Agents, FPGA Accelerators, RTL, HLS, Shell-Based Design |
| [**Programming Domain-Specific FPGA Hardblocks from HLS: An RTL Blackbox Approach**](https://arxiv.org/abs/2606.08380) |-|-|-| arXiv | 2026.06 | - | HLS, FPGA Hardblocks, RTL Blackbox |
| [**Agent Factories for High Level Synthesis: How Far Can General-Purpose Coding Agents Go in Hardware Optimization?**](https://arxiv.org/abs/2603.25719) |-|-|-| arXiv | 2026.03 | - | HLS, Coding Agents, Multi-Agent, Hardware Optimization |
| [**MING: An Automated CNN-to-Edge MLIR HLS framework**](https://arxiv.org/abs/2602.11966) |-|-|-| arXiv | 2026.02 | - | HLS, MLIR, CNN, Edge Computing |
| [**PrefixGPT: Prefix Adder Optimization by a Generative Pre-trained Transformer**](https://arxiv.org/abs/2511.19472) |-|-|-| AAAI 2026 | 2025.11 | [Github](https://github.com/Mightlaus/PrefixGPT-AAAI26) | Prefix Adder, Transformer |

[↑ Back to index](#-table-of-contents)

### ✅ Verification & Testing

[Formal proofs and equivalence](#formal-proofs-and-equivalence) · [Contracts and assertions](#contracts-and-assertions) · [Testbenches and coverage](#testbenches-and-coverage) · [Debugging and repair](#debugging-and-repair) · [Security and assurance](#security-and-assurance) · [Design and verification workflows](#design-and-verification-workflows)

#### Formal proofs and equivalence

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**OptiLean: Trusted and Scalable Agentic Hardware Optimization under Formal Specifications**](https://arxiv.org/abs/2612.16515) |Felix Arnold|-|Huawei Switzerland| arXiv | 2026.12 | - | Agentic Hardware Optimization, Lean Verification, Trusted Admission |
| [**Decomposing Where IC3 Gets Stuck with LLM Agents for Hardware Model Checking**](https://arxiv.org/abs/2612.11771) |Hongtai Zhu|-|East China Normal University| arXiv | 2026.11 | - | Hardware Model Checking, IC3, Formal Verification, Proof Decomposition, LLM Agent |
| [**Agentic AI Meets Formal Verification in the Era of Agentic Hardware Development**](https://arxiv.org/abs/2611.13705) |Wenji Fang|Zhiyao Xie|Hong Kong University of Science and Technology| arXiv | 2026.11 | - | Agentic Formal Verification, Specification, Proof Construction |
| [**NoTB: Oracle-Free Triage of LLM-Generated RTL via Cross-Model Formal Consensus**](https://arxiv.org/abs/2608.21962) |-|-|-| MLCAD 2026 | 2026.08 | - | Oracle-Free Triage, Sequential Equivalence Checking, Cross-Model Consensus |
| [**Open-Source LLM-Driven Formal Verification: A Multi-Agent Pipeline for RTL Repair**](https://arxiv.org/abs/2607.28877) |-|-|-| arXiv | 2026.07 | [Github](https://github.com/trunghafromvietnam/rtl-repair-framework) | Formal Verification, RTL Repair, Multi-Agent, Counterexample-Guided Iteration |
| [**CircuitProver: Agentic Lean 4 Theorem Proving with Reusable Circuit Proof Library for Hardware Verification**](https://arxiv.org/abs/2607.27259) |-|-|-| arXiv | 2026.07 | - | Formal Verification, Lean 4, Theorem Proving, Proof Reuse |
| [**Rtl2lean: Automated RTL-to-Lean Translation with Hierarchical Theorem Generation and Lemma Reuse**](https://arxiv.org/abs/2607.16855) |-|-|-| arXiv | 2026.07 | - | Formal Verification, RTL-to-Lean, Theorem Proving |
| [**SpecLoop: An Agentic RTL-to-Specification Framework with Formal Verification Feedback Loop**](https://arxiv.org/abs/2603.02895) |-|-|-| arXiv | 2026.03 | - | RTL-to-Specification, Formal Verification, Agentic |
| [**FormalRTL: Verified RTL Synthesis at Scale**](https://arxiv.org/abs/2603.08738) |-|-|-| arXiv | 2026.02 | - | Verified RTL Synthesis, Formal Equivalence, Multi-Agent |
| [**VeriSynth: Learning-Based Framework for Formal Verification of Hardware Designs**](https://arxiv.org/pdf/2505.09172) |-|-|-| arXiv | 2025.05 | [Github](https://github.com/eelab-dev/VeriSynth) | Formal Verification |

#### Contracts and assertions

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Spec-Driven Hardware Evolution via Executable Contract Refinement and Proof-Guided RTL Update**](https://arxiv.org/abs/2608.12684) |-|-|-| arXiv | 2026.08 | [Artifact](https://anonymous.4open.science/r/SDHE-3A6C) | RTL Evolution, Executable Contracts, Mutation Probing, Proof-Guided Repair |
| [**From Language to Logic: Bridging LLMs & Formal Representations for RTL Assertion Generation**](https://arxiv.org/abs/2604.23100) |-|-|-| arXiv | 2026.04 | - | SVA Generation, Formal Verification, Solver-in-the-loop |
| [**ChatSVA: Bridging SVA Generation for Hardware Verification via Task-Specific LLMs**](https://arxiv.org/abs/2604.02811) |-|-|-| arXiv | 2026.04 | - | SVA Generation, Hardware Verification, Task-Specific LLMs |
| [**Automated SVA Generation with LLMs**](https://arxiv.org/abs/2604.11044) |-|-|-| arXiv | 2026.04 | - | SVA Generation, Hardware Verification, LLMs |
| [**QiMeng-CodeV-SVA: Training Specialized LLMs for Hardware Assertion Generation via RTL-Grounded Bidirectional Data Synthesis**](https://arxiv.org/abs/2603.14239) |-|-|-| arXiv | 2026.03 | - | Assertion Generation, NL2SVA, Data Synthesis |

#### Testbenches and coverage

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**An Agentic Python Framework for LLM-Driven UVM Testbench Synthesis with Closed-Loop Compiler Feedback**](https://arxiv.org/abs/2611.16202) |Vikash Kumar|Vikash Kumar|Arm| arXiv | 2026.11 | - | UVM Testbench Synthesis, Compiler Feedback, Coverage Closure |
| [**Independent Data-Integrity Verification for LLM-Driven Functional Coverage Closure in Hardware Design**](https://arxiv.org/abs/2610.21570) |-|-|-| arXiv | 2026.10 | [GitHub](https://github.com/KrishnaKumarVedantam/AMBU-CovAgent/) | Coverage Closure, Simulation Reports, Scoreboard, Preliminary Data-Integrity Evaluation |
| [**UVmarvel: an Automated LLM-aided UVM Machine for Subsystem-level RTL Verification**](https://arxiv.org/abs/2605.04704) |-|-|-| arXiv | 2026.05 | - | UVM Verification, Subsystem-level RTL, Stimuli Refinement |
| [**HAVEN: Hybrid Automated Verification ENgine for UVM Testbench Synthesis with LLMs**](https://arxiv.org/abs/2604.27643) |-|-|-| arXiv | 2026.04 | - | UVM Testbench Generation, Verification Automation, Protocol-Aware DSL |
| [**From Indiscriminate to Targeted: Efficient RTL Verification via Functionally Key Signal-Driven LLM Assertion Generation**](https://arxiv.org/abs/2604.08932) |-|-|-| arXiv | 2026.04 | - | RTL Verification, Assertion Generation, Key Signal-Driven |
| [**UCAgent: An End-to-End Agent for Block-Level Functional Verification**](https://arxiv.org/abs/2603.25768) |-|-|-| arXiv | 2026.03 | - | Functional Verification, Block-Level, Multi-Stage Agent |
| [**GRPO with State Mutations: Improving LLM-Based Hardware Test Plan Generation**](https://arxiv.org/abs/2601.07593) |-|-|-| arXiv | 2026.01 | - | Test Plan Generation, GRPO, RL |
| [**TB or Not TB: Coverage-Driven Direct Preference Optimization for Verilog Stimulus Generation**](https://arxiv.org/abs/2511.15767) |-|-|-| arXiv | 2025.11 | - | Stimulus Gen, DPO |

#### Debugging and repair

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**REFORGE: LLM-Assisted RTL Bug Repair with Structured Context and Verification Feedback**](https://arxiv.org/abs/2611.33748) |Tanvir Hossain|-|University of Kansas; University of Florida| arXiv | 2026.11 | - | RTL Bug Repair, Structured Context, Verification Feedback |
| [**Evidence-Guided Repository-Level RTL Repair**](https://arxiv.org/abs/2610.03219) |-|-|-| arXiv | 2026.10 | - | Repository-Level RTL Repair, Failure Reproduction, Waveform Localization, Patch Validation |
| [**Back to the Future: Rethinking EDA Infrastructure for Agentic Systems in Chip Design Verification**](https://arxiv.org/abs/2610.06790) |-|-|-| arXiv | 2026.10 | - | Agentic Verification, Waveform Debugging, SQLite, RTL Traceability |
| [**MechMem-RTL: Reusing Verified Mechanism Memories for LLM-Based RTL Repair**](https://arxiv.org/abs/2607.17053) |-|-|-| arXiv | 2026.07 | - | RTL Repair, Mechanism Memory, Verification Feedback |
| [**VeriPilot: An LLM-Powered Verilog Debugging Framework**](https://arxiv.org/abs/2606.23759) |-|-|-| arXiv | 2026.06 | [Github](https://github.com/YihanWn/VeriPilot) | RTL Debugging, Golden Model, CDFG |
| [**AutoVeriFix+: High-Correctness RTL Generation via Trace-Aware Causal Fix and Semantic Redundancy Pruning**](https://arxiv.org/abs/2603.11489) |-|-|-| arXiv | 2026.03 | - | RTL Fixing, Concolic Testing, Functional Correctness |
| [**R3A: Reliable RTL Repair Framework with Multi-Agent Fault Localization and Stochastic Tree-of-Thoughts Patch Generation**](https://arxiv.org/abs/2511.20090) |-|-|-| arXiv | 2025.11 | - | RTL Repair, Multi-Agent |
| [**BugGen: A Self-Correcting Multi-Agent LLM Pipeline for Realistic RTL Bug Synthesis**](https://arxiv.org/abs/2506.10501) |-|-|-| arXiv | 2025.06 | - | Bug Synthesis, Multi-Agent |
| [**RTL-Repair: Fast Symbolic Repair of Hardware Design Code**](https://kevinlaeufer.com/pdfs/rtl_repair_kevin_laeufer_asplos2024.pdf) |-|-|-| ASPLOS 2024 | 2024.04 | [Github](https://github.com/ekiwi/rtl-repair) | RTL Repair, Symbolic |

#### Security and assurance

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**SecID: An LLM-Guided Framework for Threat-Aware Secondary Asset Identification with Quantitative RTL Analysis**](https://arxiv.org/abs/2611.33453) |Md Ajoad Hasan|-|Auburn University; University of Florida| arXiv | 2026.11 | - | Hardware Security, Asset Identification, Quantitative RTL Analysis |
| [**From FIPS to FPGA with LLM Agents: Measuring What Tests and Reviews Miss in Post-Quantum Cryptographic Hardware**](https://arxiv.org/abs/2611.25339) |Jungmin Park|-|Lucid Motors; EYL Inc.| arXiv | 2026.11 | - | Post-Quantum Cryptography, FPGA, Hardware Verification Gaps |
| [**LLM-Assisted Detection and Repair of Hardware Security Vulnerabilities in Verilog Designs**](https://arxiv.org/abs/2608.04907) |-|-|-| arXiv | 2026.08 | [Github](https://github.com/JazzCat4/LLM-CWE-Detection) | Hardware Security, CWE Detection, Verilog Repair, LLM-Assisted Verification |

#### Design and verification workflows

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**VeriPower: A Spiral Approach to Agentic Chip Design and Verification**](https://arxiv.org/abs/2612.01084) |Haocheng Ma|-|Huawei Technologies| arXiv | 2026.12 | - | Chip Design, Verification, PPA, Agent Harness Plugin |
| [**Inference-Time Scaling in Agentic Hardware Verification Workflows: A Multi-Strategy Characterization Across Protocol Complexity**](https://arxiv.org/abs/2611.23905) |Vikash Kumar|Vikash Kumar|Arm| arXiv | 2026.11 | - | Agentic UVM Verification, Inference-Time Scaling, Protocol Complexity |
| [**Shift-Left High-Level Synthesis Verification via Knowledge-Augmented LLM Agent**](https://arxiv.org/abs/2606.17128) |-|-|-| arXiv | 2026.06 | [Github](https://github.com/cz-5f/HLS-LeVeri) | HLS Verification, Shift-Left, Knowledge Graph |
| [**Duet: Agentic Design Understanding via Experimentation and Testing**](https://arxiv.org/pdf/2512.06247) |-|-|-| arXiv | 2025.12 | - | Design Understanding, Experimentation, EDA Tools |
| [**Automating Hardware Design and Verification from Architectural Papers via a Neural-Symbolic Graph Framework**](https://arxiv.org/abs/2511.06067) |-|-|-| arXiv | 2025.11 | - | Neural-Symbolic |
| [**Think with Self-Decoupling and Self-Verification: Automated RTL Design with Backtrack-ToT**](https://arxiv.org/abs/2511.13139) |-|-|-| arXiv | 2025.11 | - | Self-Verification |
| ![Star](https://img.shields.io/github/stars/AgenticHDL/CorrectHDL.svg?style=social&label=Star) <br> [**CorrectHDL: Agentic HDL Design with LLMs Leveraging High-Level Synthesis as Reference**](https://arxiv.org/abs/2511.16395) |-|-|-| arXiv | 2025.11 | [Github](https://github.com/AgenticHDL/CorrectHDL) | HLS, RAG |

[↑ Back to index](#-table-of-contents)

### 🚀 Optimization (PPA-aware)

[RTL rewriting and power](#rtl-rewriting-and-power) · [Synthesis and EDA tools](#synthesis-and-eda-tools) · [Timing and physical design](#timing-and-physical-design) · [Accelerator architectures](#accelerator-architectures)

#### RTL rewriting and power

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**ARES: Adaptive Reasoning-Effort Steering for PPA- and Cost-Aware RTL Optimization with LLM Agents**](https://arxiv.org/abs/2607.27879) |-|-|-| arXiv | 2026.07 | - | RTL Optimization, PPA, Cost-Aware Agents, Adaptive Reasoning Effort |
| [**AUTOGATE: Automated Clock Gating via Toggling-Aware LLM-based RTL Rewriting**](https://arxiv.org/abs/2606.17461) |-|-|-| arXiv | 2026.06 | - | RTL Optimization, Clock Gating, Power, Multi-Agent |
| [**LongRTL: Graph-Similarity-Guided LLM-driven Long Context RTL Optimization**](https://arxiv.org/abs/2606.08944) |-|-|-| arXiv | 2026.06 | - | RTL Optimization, Long Context, Graph-RAG, Multi-Agent |
| [**Dr. RTL: Autonomous Agentic RTL Optimization through Tool-Grounded Self-Improvement**](https://arxiv.org/abs/2604.14989) |-|-|-| arXiv | 2026.04 | - | RTL Optimization, Agentic Workflow, Tool-Grounded Self-Improvement |
| [**POET: Power-Oriented Evolutionary Tuning for LLM-Based RTL PPA Optimization**](https://arxiv.org/abs/2603.19333) |-|-|-| arXiv | 2026.03 | - | PPA Optimization, Power-Oriented, Evolutionary Tuning |
| [**LLM-VeriPPA: Power, Performance, and Area Optimization aware Verilog Code Generation**](https://arxiv.org/abs/2510.15899) |-|-|-| arXiv | 2025.10 | - | PPA Optimization |
| [**ChipSeek-R1: Generating Human-Surpassing RTL with LLM via Hierarchical Reward-Driven RL**](https://arxiv.org/abs/2507.04736) |-|-|-| arXiv | 2025.07 | - | RL, PPA |
| [**SymRTLO: Enhancing RTL Code Optimization with LLMs and Neuron-Inspired Symbolic Reasoning**](https://arxiv.org/abs/2504.10369) |-|-|-| arXiv | 2025.04 | - | Symbolic Reasoning |
| [**Improving Large Language Model Hardware Generating Quality through Post-LLM Search**](https://mlforsystems.org/assets/papers/neurips2023/paper12.pdf) |-|-|-| NeurIPS 2023 | 2023.12 | - | Post-LLM Search |

#### Synthesis and EDA tools

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Toward Autonomous RTL and Synthesis Optimization: Benchmarking and Self-Improving Agents**](https://arxiv.org/abs/2611.13713) |Wenji Fang|Zhiyao Xie|Hong Kong University of Science and Technology| arXiv | 2026.11 | - | RTL Optimization, Autonomous Benchmarking, Self-Improving Skills |
| [**The Reach and Ceiling of Rebuilding the Chip Design Toolchain with LLM Agents**](https://arxiv.org/abs/2612.17479) |Zhengqi Gao|Zhengqi Gao|Massachusetts Institute of Technology| arXiv | 2026.10 | - | EDA Tool Rebuilding, Coding Agents, Rust, GPU EDA Tools, RTL-to-GDS |
| [**GoalEvolve: From Handcrafted Algorithm Priors to Goal-Driven Evolution of Physical Design Algorithms**](https://arxiv.org/abs/2608.16733) |-|-|-| arXiv | 2026.08 | - | Physical Design, Goal-Driven Evolution, Multi-Agent, Full-Flow QoR, OpenROAD |
| [**SynAct: A Reasoning-Acting Large Language Model Agent for Adaptive Synthesis Optimization**](https://arxiv.org/abs/2608.12751) |-|-|-| arXiv | 2026.08 | - | Logic Synthesis, Closed-Loop Agent, WNS Optimization, Tool-Grounded Reasoning |
| [**RTLScout: Joint Agentic Code and Synthesis Optimization for Efficient Digital Circuits**](https://arxiv.org/abs/2606.06530) |-|-|-| arXiv | 2026.06 | - | RTL Optimization, Agentic Workflow, PPA, Synthesis |
| [**RAG-Enhanced Kernel-Based Heuristic Synthesis (RKHS): A Structured Methodology Using Large Language Models for Hardware Design**](https://arxiv.org/abs/2604.26153) |-|-|-| arXiv | 2026.04 | - | HLS Scheduling, Heuristic Synthesis, RAG, LLM |
| [**Autonomous Evolution of EDA Tools: Multi-Agent Self-Evolved ABC**](https://arxiv.org/abs/2604.15082) |-|-|-| arXiv | 2026.04 | - | EDA Tools, Multi-Agent, Self-Evolution, ABC |
| [**CODMAS: A Dialectic Multi-Agent Collaborative Framework for Structured RTL Optimization**](https://arxiv.org/abs/2603.17204) |-|-|-| arXiv | 2026.03 | - | RTL Optimization, Multi-Agent, PPA |
| [**Retrieve, Schedule, Reflect: LLM Agents for Chip QoR Optimization**](https://arxiv.org/abs/2603.13767) |-|-|-| arXiv | 2026.03 | [Github](https://github.com/YiKangOY/Open-LLM-ECO) | QoR Optimization, Agentic Workflow, RAG |

#### Timing and physical design

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**PipeRTL: Timing-Aware Pipeline Optimization at IR-Level for RTL Generation**](https://arxiv.org/abs/2605.01836) |-|-|-| arXiv | 2026.05 | - | RTL Optimization, Pipeline Optimization, Timing-Aware, CIRCT |
| [**How Can Reinforcement Learning Achieve Expert-level Placement?**](https://arxiv.org/abs/2604.25191) |-|-|-| DAC 2026 | 2026.04 | - | Chip Placement, Reinforcement Learning, Reward Modeling, Expert Imitation |
| [**TimingLLM: A Two-Stage Retrieval-Augmented Framework for Pre-Synthesis Timing Prediction from Verilog**](https://arxiv.org/abs/2604.23602) |-|-|-| arXiv | 2026.04 | - | Timing Prediction, RTL Analysis, Retrieval-Augmented |
| [**Automated QoR improvement in OpenROAD with coding agents**](https://arxiv.org/abs/2601.06268) |-|-|-| arXiv | 2026.01 | - | OpenROAD, Coding Agents, PPA, QoR |
| ![Star](https://img.shields.io/github/stars/ABKGroup/ORFS-Agent.svg?style=social&label=Star) <br> [**ORFS-agent: Tool-Using Agents for Chip Design Optimization**](https://arxiv.org/abs/2506.08332) |-|-|-| arXiv | 2025.06 | [Github](https://github.com/ABKGroup/ORFS-Agent) | Physical Design |

#### Accelerator architectures

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**LUMINA: LLM-Guided GPU Architecture Exploration via Bottleneck Analysis**](https://arxiv.org/abs/2603.05904) |-|-|-| arXiv | 2026.03 | - | GPU DSE, Bottleneck Analysis, LLM-guided |
| [**TriGen: NPU Architecture for End-to-End Acceleration of Large Language Models based on SW-HW Co-Design**](https://arxiv.org/abs/2602.12962) |-|-|-| arXiv | 2026.02 | - | NPU Architecture, SW-HW Co-Design, LLM Acceleration |

[↑ Back to index](#-table-of-contents)

### 🤖 Reinforcement Learning Approaches

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Pareto-Optimal RTL Code Generation via Multi-Objective Reinforcement Learning with Large Language Models**](https://arxiv.org/abs/2610.26904) |-|-|-| COLM 2026 | 2026.10 | - | RTL Generation, Multi-Objective RL, PPA, Pareto Front, Hypervolume Contribution |
| [**StepPRM-RTL: Stepwise Process-Reward Guided LLM Fine-Tuning for Enhanced RTL Synthesis**](https://arxiv.org/abs/2606.04246) |-|-|-| DAC 2026 | 2026.06 | - | RTL Generation, Process Reward Model, RAFT, MCTS |
| [**RTLSeek: Boosting the LLM-Based RTL Generation with Diversity-Oriented RL**](https://openreview.net/forum?id=qO7g1dToiO) |-|-|-| ICLR 2026 | 2025.09 | - | Diversity-Oriented |
| [**EARL: Entropy-Aware RL Alignment of LLMs for Reliable RTL Code Generation**](https://arxiv.org/abs/2511.12033) |-|-|-| arXiv | 2025.11 | - | Entropy-Aware |
| ![Star](https://img.shields.io/github/stars/kmcho2019/REvolution.svg?style=social&label=Star) <br> [**REvolution: An Evolutionary Framework for RTL Generation driven by LLMs**](https://arxiv.org/abs/2510.21407) |-|-|-| ASP-DAC 2026 | 2025.10 | [Github](https://github.com/kmcho2019/REvolution) | Evolutionary Algo |
| ![Star](https://img.shields.io/github/stars/omniAI-Lab/VeriRL.svg?style=social&label=Star) <br> [**VERIRL: Boosting the LLM-based Verilog Code Generation via Reinforcement Learning**](https://arxiv.org/abs/2508.18462) |-|-|-| arXiv | 2025.08 | [Github](https://github.com/omniAI-Lab/VeriRL) | RL |
| ![Star](https://img.shields.io/github/stars/NellyW8/VeriReason.svg?style=social&label=Star) <br> [**VeriReason: Reinforcement Learning with Testbench Feedback for Reasoning-Enhanced Verilog**](https://openreview.net/forum?id=bkU1bQUSQD) |-|-|-| ICLR 2026 | 2025.09 | [Github](https://github.com/NellyW8/VeriReason) | RL, Reasoning |
| [**Improving LLM-Based Verilog Code Generation with Data Augmentation and RL**](https://ieeexplore.ieee.org/document/10992897) |-|-|-| DATE 2025 | 2025.03 | - | Data Augmentation |
| [**Large Language Model for Verilog Generation with Code-Structure-Guided RL**](https://arxiv.org/html/2407.18271v4) |-|-|-| arXiv | 2024.07 | [Code](https://anonymous.4open.science/r/veriseek-6467) | Structure-Guided |

[↑ Back to index](#-table-of-contents)

### 🤝 Multi-Agent Systems & Workflows

[Architecture exploration](#architecture-exploration) · [Hardware and software codesign](#hardware-and-software-codesign) · [Design automation and implementation](#design-automation-and-implementation) · [Agent coordination and debugging](#agent-coordination-and-debugging)

#### Architecture exploration

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Agentic AI for Heterogeneous System Design Across Chip, Scale-Up, and Scale-Out Domains**](https://arxiv.org/abs/2610.23724) |-|-|-| arXiv | 2026.10 | - | Heterogeneous System Design, Agentic Design Space Exploration, Analytical Cost Model |
| [**LLM Agent-Based Design of RISC-V CPUs with FPGA-in-the-Loop Evaluation**](https://arxiv.org/abs/2610.39570) |-|-|-| arXiv | 2026.10 | [Code and Data](https://github.com/kadomoto-lab/llm-cpu-fpga-loop) | CPU Design, LLM Agent, FPGA-in-the-Loop, Human Supervision |
| [**Beacon: LLM Multi-Agent Driven Hardware Design Space Exploration for Heterogeneous Multi-Chiplet Deep Learning Accelerators**](https://arxiv.org/abs/2608.30932) |-|-|-| arXiv | 2026.08 | - | Multi-Chiplet Accelerator, Hardware DSE, Report-Driven Multi-Agent, RAG Memory |
| [**Why Do Prefetchers Fail? Let Agents Answer**](https://arxiv.org/abs/2608.13027) |-|-|-| arXiv | 2026.08 | - | Autoresearch, Performance Anomalies, Simulator-in-the-Loop, Prefetcher Design |
| [**ArchAgent v2: A Case Study with the Data Prefetching Championship**](https://arxiv.org/abs/2608.09874) |-|-|-| arXiv | 2026.08 | - | Architecture Discovery, Cascaded Evolution, Realizability Feedback, Prefetching |
| [**LACE: Large Language Model Aided Multi-Agent Framework for Agile RISC-V Instruction Extension**](https://arxiv.org/abs/2608.02915) |-|-|-| arXiv | 2026.08 | [Github](https://github.com/UMN-ZhaoLab/LACE) | RISC-V Instruction Extension, Multi-Agent, RTL Editing, Formal Verification |
| [**Agentic Architect: An Agentic AI Framework for Architecture Design Exploration and Optimization**](https://arxiv.org/abs/2604.25083) |-|-|-| arXiv | 2026.04 | - | Architecture Optimization, Agentic AI, Design Space Exploration |
| [**ArchAgent: Agentic AI-driven Computer Architecture Discovery**](https://arxiv.org/abs/2602.22425) |-|-|-| arXiv | 2026.02 | - | Agentic AI, Architecture Discovery, Cache Replacement |
| [**CRADLE: Conversational RTL Design Space Exploration with LLM-based Multi-Agent Systems**](https://arxiv.org/abs/2508.08709) |-|-|-| arXiv | 2025.08 | - | DSE, Multi-Agent |

#### Hardware and software codesign

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**DS2Agent: Holistic Device Agents for Accelerated Embedded Board-Level Design**](https://arxiv.org/abs/2611.25774) |Hongbin Yang|-|Guangdong University of Finance & Economics; Shandong University| arXiv | 2026.11 | - | Embedded Board-Level Design, Device Agent, End-to-End Automation |
| [**Learning to Formulate: Agentic Hardware-Software Co-Design of AI Infrastructure through Progressive Optimization and Verification**](https://arxiv.org/abs/2610.39380) |-|-|-| arXiv | 2026.10 | - | Agentic Co-Design, Optimization Formulation, Solvers, Verification, GPU Architecture |
| [**SparseCraft: Agentic Hardware-Software Co-Optimization for Sparse Computing**](https://arxiv.org/abs/2610.05037) |-|-|-| A3 @ MICRO 2026 | 2026.10 | - | Sparse Accelerator, Agentic Co-Optimization, Chisel RTL, Cycle-Accurate Simulation, Bit-Exact Verification |
| [**Can Agents Design Better Chips with a Higher Level Abstraction?**](https://arxiv.org/abs/2609.21157) |-|-|-| ICCAD 2026 | 2026.09 | [GitHub](https://github.com/ZijD/AHRR) | Agentic HLS, RTL Refinement, FPGA Evaluation, Higher-Level Abstraction |
| [**HLSFactory-Agent: Large-Scale Agentic HLS Dataset Construction from Academic and Open-Source Projects**](https://arxiv.org/abs/2609.09519) |-|-|-| OSCAR @ ISCA 2026 | 2026.09 | [GitHub](https://github.com/sharc-lab/hlsfactory-agent) | Agentic HLS Dataset Curation, Repository Extraction, Docker Evaluation |
| [**Rethinking Agentic Kernel Generation for Emerging Accelerators**](https://arxiv.org/abs/2608.00894) |-|-|-| arXiv | 2026.08 | - | Agentic Kernel Generation, Emerging Accelerators, Compiler-Mediated, Verified DSE |
| [**A3D: Agentic AI flow for autonomous Accelerator Design**](https://arxiv.org/abs/2605.15237) |-|-|-| arXiv | 2026.05 | - | Accelerator Design, HLS, Multi-Agent, End-to-End Automation |
| [**Design Conductor 2.0: An agent builds a TurboQuant inference accelerator in 80 hours**](https://arxiv.org/abs/2605.05170) |-|-|-| arXiv | 2026.05 | - | Agentic Hardware Design, Inference Accelerator, End-to-End Workflow |

#### Design automation and implementation

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**ChipOmni: A General-Purpose AI Agent for Electronic Design Automation**](https://arxiv.org/abs/2611.13020) |Pengkun Wang|Pengkun Wang; Yang Wang|University of Science and Technology of China; Suzhou Institute for Advanced Research; Stanford University| arXiv | 2026.11 | - | General EDA Agent, Multimodal Understanding, Verification-Driven Repair |
| [**From Prompts to Silicon: Scaling LLM-Assisted Chip Design with the AI Hardware Design League**](https://arxiv.org/abs/2610.18891) |-|-|-| arXiv | 2026.10 | [Design Artifacts](https://github.com/prismlabarizona/AIHDL-2027/tree/master/AI_HDL_2026_Winner_Designs) | LLM-Assisted Verilog, Education, Physical Design, SKY130 Sign-Off |
| [**LLM-based Hardware Development with Hierarchical IRs and End-to-End Multi-Agent Workflow**](https://arxiv.org/abs/2608.30659) |-|-|-| arXiv | 2026.08 | - | Hierarchical IRs, End-to-End Hardware Development, Multi-Agent Debugging, RTL Verification |
| [**Can AI Agents Really Complete RTL-to-GDS? Lessons from Benchmarking Tool-Interactive EDA Workflows**](https://arxiv.org/abs/2607.17528) |-|-|-| arXiv | 2026.07 | - | Agentic EDA, RTL-to-GDS, Tool-Interactive Workflows |
| [**HORIZON: Agentic Hardware Design as Repository-Level Code Evolution**](https://arxiv.org/abs/2606.28279) |-|-|-| arXiv | 2026.06 | - | Agentic Hardware Design, Repository-Level, Self-Evolution |
| [**CHIA: An Open-Source Framework for Principled, Agentic AI-Driven Hardware/Software Co-Design Research**](https://arxiv.org/abs/2606.27350) |-|-|-| arXiv | 2026.06 | - | HW/SW Co-Design, Agentic Framework, Chipyard, gem5 |
| [**Design Conductor: An agent autonomously builds a 1.5 GHz Linux-capable RISC-V CPU**](https://arxiv.org/abs/2603.08716) |-|-|-| arXiv | 2026.03 | - | Agentic Hardware Design, Autonomous CPU Design, RTL-to-GDSII |
| [**FluxEDA: A Unified Execution Infrastructure for Stateful Agentic EDA**](https://arxiv.org/abs/2603.25243) |-|-|-| arXiv | 2026.03 | - | Agentic EDA, Stateful Execution, Tool Integration |
| [**ASIC-Agent: An Autonomous Multi-Agent System for ASIC Design with Benchmark Evaluation**](https://arxiv.org/abs/2508.15940) |-|-|-| ICLAD 2025 | 2025.08 | - | ASIC Design, Multi-Agent, OpenLane, Caravel |

#### Agent coordination and debugging

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**VeriGraphi: A Multi-Agent Framework of Hierarchical RTL Generation for Large Hardware Designs**](https://arxiv.org/abs/2604.14550) |-|-|-| arXiv | 2026.04 | - | Hierarchical RTL Generation, Multi-Agent, Large Hardware Designs |
| [**Exploring the Agentic Frontier of Verilog Code Generation**](https://arxiv.org/abs/2603.19347) |-|-|-| arXiv | 2026.03 | - | Agentic Verilog Generation, Tool-Using Agents, Empirical Evaluation |
| [**SiliconMind-V1: Multi-Agent Distillation and Debug-Reasoning Workflows for Verilog Code Generation**](https://arxiv.org/abs/2603.08719) |-|-|-| arXiv | 2026.02 | - | Multi-Agent, Distillation, Debug-Reasoning |
| [**Veri-Sure: A Contract-Aware Multi-Agent Framework with Temporal Tracing and Formal Verification for Correct RTL Code Generation**](https://arxiv.org/abs/2601.19747) |-|-|-| arXiv | 2026.01 | - | Multi-Agent, Formal Verification, Contract-Aware |
| [**Architect in the Loop Agentic Hardware Design and Verification**](https://arxiv.org/pdf/2512.00016) |-|-|-| arXiv | 2025.12 | [Github](https://github.com/mmubarek/eda) | Agentic Design, Processor Design, Verification |
| [**David vs. Goliath: Can Small Models Win Big with Agentic AI in Hardware Design?**](https://arxiv.org/abs/2512.05073) |-|-|-| arXiv | 2025.12 | - | Agentic AI, Small Models |
| [**VFlow: Discovering Optimal Agentic Workflows for Verilog Generation**](https://arxiv.org/abs/2504.03723) |-|-|-| arXiv | 2025.04 | - | Agentic Workflow |

[↑ Back to index](#-table-of-contents)

### 🧠 Reasoning & Graph-Based

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Wrong Code, Right Structure: Learning Netlist Representations from Imperfect LLM-Generated RTL**](https://arxiv.org/abs/2603.09161) |-|-|-| arXiv | 2026.03 | - | Netlist Representation Learning, Data Augmentation |
| [**ChipMind: Retrieval-Augmented Reasoning for Long-Context Circuit Design Specifications**](https://arxiv.org/abs/2512.05371) |-|-|-| AAAI 2026 | 2025.12 | - | RAG, Knowledge Graph, Reasoning |
| [**RTL++: Graph-enhanced LLM for RTL Code Generation**](https://arxiv.org/abs/2505.13479) |-|-|-| LAD '25 | 2025.05 | - | Graph-enhanced |
| [**Abstractions-of-Thought: Intermediate Representations for LLM Reasoning in Hardware Design**](https://arxiv.org/abs/2505.15873) |-|-|-| arXiv | 2025.05 | - | IR, Reasoning |
| [**CIRCUIT: A Benchmark for Circuit Interpretation and Reasoning Capabilities of LLMs**](https://arxiv.org/pdf/2502.07980) |-|-|-| arXiv | 2025.02 | - | Reasoning |
| ![Star](https://img.shields.io/github/stars/BUAA-Clab/ReasoningV.svg?style=social&label=Star) <br> [**ReasoningV: Efficient Verilog Code Generation with Adaptive Hybrid Reasoning Model**](https://arxiv.org/abs/2504.14560) |-|-|-| arXiv | 2025.04 | [Github](https://github.com/BUAA-Clab/ReasoningV) | Hybrid Reasoning |

---

[↑ Back to index](#-table-of-contents)

## ⚡ Analog Circuit Design

### 📐 Topology & Schematic Generation

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**AMSchem: Automated Schematic Visualization of AMS Circuits via Verifiable Agentic Generation**](https://arxiv.org/abs/2611.12333) |Yichen Shi|Ting Jung Lin; Lei He|Shanghai Jiao Tong University; Eastern Institute of Technology; Ningbo Institute of Digital Technology| arXiv | 2026.11 | - | AMS Schematic, Netlist Visualization, Verifier-Guided Generation |
| [**Spicing up Genetic Netlist Generation with LLMs**](https://arxiv.org/abs/2608.23317) |-|-|-| MLCAD 2026 | 2026.08 | - | LLM-SPICEMixer, Analog Topology, Genetic Evolution, SPICE-Grounded Evaluation |
| [**CircuitFormer: A Circuit Language Model for Analog Topology Design from Natural Language Prompt**](https://arxiv.org/abs/2605.05773) |-|-|-| arXiv | 2026.05 | - | Analog Topology, Circuit Tokenizer, NL2Netlist |
| [**EEschematic: Multimodal-LLM Based AI Agent for Schematic Generation of Analog Circuit**](https://arxiv.org/abs/2510.17002) |-|-|-| arXiv | 2025.10 | [Github](https://github.com/eelab-dev/EEschematic) | MLLM, Schematic |
| [**DiffCkt: A Diffusion Model-Based Hybrid Neural Network Framework for Automatic Transistor-Level Generation**](https://arxiv.org/pdf/2507.00444) |-|-|-| arXiv | 2025.07 | - | Diffusion Model |
| [**AutoCircuit-RL: Reinforcement Learning-Driven LLM for Automated Circuit Topology Generation**](https://arxiv.org/html/2506.03122v1) |-|-|-| ICML 2025 | 2025.06 | - | Analog Topology, RL, Instruction Tuning |
| [**CIRCUITSYNTH-RL: LLM-Based Circuit Topology Synthesis with RL Refinement**](https://research.ibm.com/publications/circuitsynth-rl-llm-based-circuit-topology-synthesis-with-rl-refinement) |-|-|-| DAC 2025 | 2025.06 | - | Analog Topology, RL, Topology Synthesis |
| [**SpiceMixer: Netlist-Level Circuit Evolution**](https://arxiv.org/pdf/2506.01497) |-|-|-| arXiv | 2025.06 | - | Netlist Evolution |
| [**Schemato -- An LLM for Netlist-to-Schematic Conversion**](https://arxiv.org/pdf/2411.13899) |-|-|-| arXiv | 2024.11 | - | Netlist-to-Schematic |
| [**LaMAGIC: Language-Model-based Topology Generation for Analog Integrated Circuits**](https://arxiv.org/pdf/2407.18269) |-|-|-| arXiv | 2024.07 | - | Topology Generation |

[↑ Back to index](#-table-of-contents)

### 📏 Sizing & Optimization

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**PVTSizing 2.0: A Fast and Reliable Analog Circuit Sizing Operator for Agentic EDA Workflows**](https://arxiv.org/abs/2611.22328) |Zichen Kong|Xiyuan Tang; Yuan Wang|Peking University| arXiv | 2026.11 | - | Analog Sizing, PVT Corners, Human-Agent Workflow |
| [**LAMP: LLM-Driven Analog Placement through Adaptive Tool Composition**](https://arxiv.org/abs/2610.39882) |-|-|-| arXiv | 2026.10 | - | Analog Placement, Tool Composition, Layout Hierarchy, Multimodal Feedback |
| [**RFChipAgent: Multi-Agentic AI Flow for Analog/RF Chip Design**](https://arxiv.org/abs/2610.10858) |-|-|-| arXiv | 2026.10 | - | Analog/RF Design, Multi-Agent, Multimodal RAG, Simulator-in-the-Loop, Hybrid Sizing |
| [**AgenticSizing: A Large Language Model-based Multi-Agent Framework for Analog Circuit Sizing**](https://arxiv.org/abs/2609.25873) |-|-|-| arXiv | 2026.09 | [GitHub](https://github.com/aprilaihub/agentic-analog-sizing) | Analog Sizing, Multi-Agent, Topology Understanding, Knowledge Reuse, Simulation-Driven Optimization |
| [**RFAmpDesigner: A Self-Evolving Multi-Agent LLM Framework for Automated Radio Frequency Amplifier Design**](https://arxiv.org/abs/2605.10093) |-|-|-| arXiv | 2026.05 | - | RF Amplifier Sizing, Multi-Agent, RAG Memory, Automated Optimization |
| [**Self-Calibrating LLM-Based Analog Circuit Sizing with Interpretable Design Equations**](https://arxiv.org/abs/2604.07387) |-|-|-| arXiv | 2026.04 | - | Analog Sizing, Self-Calibration, Interpretable Design Equations |
| [**VLM-CAD: VLM-Optimized Collaborative Agent Design Workflow for Analog Circuit Sizing**](https://arxiv.org/abs/2601.07315) |-|-|-| arXiv | 2026.01 | - | VLM, Collaborative Agent, Bayesian Optimization |
| [**HeaRT: A Hierarchical Circuit Reasoning Tree-Based Agentic Framework for AMS Design Optimization**](https://arxiv.org/abs/2511.19669) |-|-|-| arXiv | 2025.11 | - | Reasoning, Optimization |
| ![Star](https://img.shields.io/github/stars/eelab-dev/EEsizer.svg?style=social&label=Star) <br> [**EEsizer: LLM-Based AI Agent for Sizing of Analog and Mixed Signal Circuit**](https://arxiv.org/pdf/2509.25510) |-|-|-| arXiv | 2025.09 | [Github](https://github.com/eelab-dev/EEsizer) | Transistor Sizing |
| [**TopoSizing: An LLM-aided Framework of Topology-based Understanding and Sizing for AMS Circuits**](https://arxiv.org/pdf/2509.14169) |-|-|-| arXiv | 2025.09 | - | Topology-based |
| [**White-Box Reasoning: Synergizing LLM Strategy and gm/Id Data for Automated Analog Circuit Design**](https://arxiv.org/abs/2508.13172) |-|-|-| arXiv | 2025.08 | - | gm/Id, White-Box |
| [**RoSE-Opt: Robust and Efficient Analog Circuit Parameter Optimization with Knowledge-infused RL**](https://arxiv.org/pdf/2407.19150) |-|-|-| arXiv | 2024.07 | - | RL, Optimization |
| [**LLM-Enhanced Bayesian Optimization for Efficient Analog Layout Constraint Generation**](https://arxiv.org/pdf/2406.05250) |-|-|-| arXiv | 2024.06 | - | Bayesian Opt |
| [**Learning-driven Physically-aware Large-scale Circuit Gate Sizing**](https://arxiv.org/pdf/2403.08193) |-|-|-| arXiv | 2024.03 | - | Gate Sizing |

[↑ Back to index](#-table-of-contents)

### 🔄 Workflows & Multi-Agent

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**CASCoDe: A Closed-Loop Agentic Framework for Analog Sizing and Layout Co-Design**](https://arxiv.org/abs/2611.11710) |Ziming Wei|-|The University of Texas at Austin| arXiv | 2026.11 | - | Analog Sizing, Layout Co-Design, Hierarchical Action Space |
| [**Who Plans, Who Edits? Verified, Cost-Aware Division of Labor for LLM-Driven Analog Layout Repair**](https://arxiv.org/abs/2610.24234) |-|-|-| arXiv | 2026.10 | - | Analog Layout Repair, Model Routing, DRC, LVS, Post-Layout Verification |
| [**AnalogAgent: Self-Improving Analog Circuit Design Automation with LLM Agents**](https://arxiv.org/abs/2603.23910) |-|-|-| arXiv | 2026.03 | - | Multi-Agent, Self-Evolving Memory, Cross-Task Transfer, Analog Design Automation |
| [**Towards Reliable AI-Assisted Analog Design: Template-Constrained LLM Agents for SAR ADC Generation**](https://arxiv.org/abs/2607.14165) |-|-|-| arXiv | 2026.07 | - | SAR ADC, Template-Constrained Agents, Analog Generation |
| [**SABLE: An NDA-Safe Closed-Loop LLM Framework for Analog Circuit Optimization in Industrial EDA Flows**](https://arxiv.org/abs/2607.03701) |-|-|-| ACM TODAES | 2026.07 | - | Analog Optimization, Closed-Loop Agent, NDA-Safe EDA |
| [**PANDA: An LLM-Enhanced Performance-Driven Analog Design Framework Bridging Design Intent and Layout Generation**](https://arxiv.org/abs/2606.15052) |-|-|-| DAC 2025 | 2026.06 | [Github](https://github.com/PKU-IDEA/PANDA) | End-to-End Analog Design, Topology, Sizing, Layout |
| [**AnalogMaster: Large Language Model-based Automated Analog IC Design Framework from Image to Layout**](https://arxiv.org/abs/2604.20916) |-|-|-| arXiv | 2026.04 | - | End-to-End Analog Design, Image-to-Netlist, Layout Automation |
| [**VLM-CAD: VLM-Optimized Collaborative Agent Design Workflow for Analog Circuit Sizing**](https://arxiv.org/abs/2601.07315) |-|-|-| arXiv | 2026.01 | - | VLM, Collaborative Agent, Workflow |
| [**AnalogSAGE: Self-evolving Analog Design Multi-Agents with Stratified Memory and Grounded Experience**](https://arxiv.org/abs/2512.22435) |-|-|-| arXiv | 2025.12 | - | Multi-Agent, Self-evolving, Stratified Memory |
| [**AnaFlow: Agentic LLM-based Workflow for Reasoning-Driven Explainable and Sample-Efficient Analog Circuit Sizing**](https://arxiv.org/pdf/2511.03697) |-|-|-| arXiv | 2025.11 | - | Workflow |
| ![Star](https://img.shields.io/github/stars/laiyao1/AnalogCoderPro.svg?style=social&label=Star) <br> [**AnalogCoder-Pro: Unifying Analog Circuit Generation and Optimization via Multi-modal LLMs**](https://arxiv.org/abs/2508.02518) |-|-|-| arXiv | 2025.08 | [Github](https://github.com/laiyao1/AnalogCoderPro) | MLLM, Unifying |
| [**A Large Language Model-based Multi-Agent Framework for Analog Circuits' Sizing Relationships Extraction**](https://arxiv.org/pdf/2506.18424) |-|-|-| arXiv | 2025.06 | - | Sizing Relationships |
| [**Towards Optimal Circuit Generation: Multi-Agent Collaboration Meets Collective Intelligence**](https://arxiv.org/abs/2504.14625) |-|-|-| arXiv | 2025.04 | - | Multi-Agent |

[↑ Back to index](#-table-of-contents)

### 🔬 Specialized Applications

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Causal AI For AMS Circuit Design: Interpretable Parameter Effects Analysis**](https://arxiv.org/abs/2603.24618) |-|-|-| arXiv | 2026.03 | - | AMS, Causal Inference, Interpretability, SPICE |
| [**AnalogTester: A Large Language Model-Based Framework for Automatic Testbench Generation**](https://arxiv.org/abs/2507.09965) |-|-|-| arXiv | 2025.07 | - | Testbench Generation |
| [**LIMCA: LLM for Automating Analog In-Memory Computing Architecture Design Exploration**](https://arxiv.org/abs/2503.13301) |-|-|-| arXiv | 2025.03 | - | In-Memory Computing |
| [**FALCON: An ML Framework for Fully Automated Layout-Constrained Analog Circuit Design**](https://arxiv.org/pdf/2505.21923) |-|-|-| arXiv | 2025.05 | - | Layout-Constrained |
| [**DocEDA: Automated Extraction and Design of Analog Circuits from Documents with Large Language Model**](https://arxiv.org/pdf/2412.05301) |-|-|-| arXiv | 2024.12 | - | Document Extraction |
| [**AICircuit: A Multi-Level Dataset and Benchmark for AI-Driven Analog Integrated Circuit Design**](https://arxiv.org/pdf/2407.18272) |-|-|-| arXiv | 2024.07 | - | Dataset, Benchmark |
| [**DE-HNN: An effective neural model for Circuit Netlist representation**](https://arxiv.org/pdf/2404.00477) |-|-|-| arXiv | 2024.04 | - | Netlist Representation |
| [**Towards Understanding Fine-Tuning Mechanisms of LLMs via Circuit Analysis**](https://arxiv.org/pdf/2502.11812) |-|-|-| arXiv | 2025.02 | - | Circuit Analysis |

---

[↑ Back to index](#-table-of-contents)

## 📊 Datasets & Benchmarks

[RTL generation and generalization](#rtl-generation-and-generalization) · [Bugs and formal checks](#bugs-and-formal-checks) · [Efficiency and synthesis](#efficiency-and-synthesis) · [Physical and analog design](#physical-and-analog-design) · [Tools and multimodal tasks](#tools-and-multimodal-tasks) · [Training datasets](#training-datasets)

#### RTL generation and generalization

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**How LLMs Fail and Generalize in RTL Coding for Hardware Design?**](https://aclanthology.org/2026.emnlp-industry.29/) |-|-|-| EMNLP Industry 2026 | 2026.10 | - | RTL Error Taxonomy, VerilogEval, Functional Failures, Model Generalization |
| [**VHDL-REPOBENCH: A Repository-Level Benchmark for Evaluating Large Language Models on VHDL Design Generation**](https://arxiv.org/abs/2610.05380) |-|-|-| IEEE LAD 2026 | 2026.10 | - | VHDL Benchmark, Repository-Level, Cross-File Reasoning, Functional Verification |
| [**GRADE-RTL: Evaluating LLM-Generated RTL Beyond Compilation**](https://arxiv.org/abs/2609.25335) |-|-|-| arXiv | 2026.09 | [GitHub](https://github.com/hsc-research/GRADE-RTL) | RTL Evaluation, Functional Equivalence, Module Completeness, FPGA/ASIC QoR |
| [**Benchmarking LLMs for Verilog Design Flows**](https://arxiv.org/abs/2607.22759) |-|-|-| arXiv | 2026.07 | [Github](https://github.com/Ganglet/Benchmarking-Generative-AI-in-EDA-Workflows) | Verilog Benchmark, End-to-End Validation, Semantic-Aware Refinement |
| [**ChipVerilog: A Large-Scale OpenCores-Derived Benchmark for LLM-Based Verilog RTL Generation**](https://arxiv.org/abs/2607.13079) |-|-|-| arXiv | 2026.07 | - | Verilog Benchmark, OpenCores, Hierarchical RTL |
| [**VHDLSuite: Unified Pipeline for LLM VHDL Generation with Data Synthesis and Evaluation**](https://arxiv.org/abs/2606.13735) |-|-|-| arXiv | 2026.06 | - | VHDL Benchmark, Data Synthesis, Multi-Language HDL |
| [**CktEvo: Repository-Level RTL Code Benchmark for Design Evolution**](https://arxiv.org/abs/2603.08718) |-|-|-| arXiv | 2026.02 | - | Repo-level RTL, Benchmark, PPA Evolution |
| [**VeriInteresting: An Empirical Study of Model Prompt Interactions in Verilog Code Generation**](https://arxiv.org/abs/2603.08715) |-|-|-| arXiv | 2026.02 | - | Empirical Study, Prompt Engineering, Verilog Generation |
| [**NotSoTiny: A Large, Living Benchmark for RTL Code Generation**](https://arxiv.org/abs/2512.20823) |-|-|-| arXiv | 2025.12 | [Github](https://github.com/HPAI-BSC/TuRTLe) | RTL Benchmark, Tiny Tapeout |
| [**Refining Specs For LLM-Based RTL Agile Design**](https://openreview.net/forum?id=1FADg2UNPn) |-|-|-| ICLR 2026 | 2025.09 | - | Spec Refining |
| ![Star](https://img.shields.io/github/stars/HPAI-BSC/TuRTLe.svg?style=social&label=Star) [**TuRTLe: A Unified Evaluation of LLMs for RTL Generation**](https://arxiv.org/abs/2504.01986) |-|-|-| MLCAD 2025 | 2025.04 | [Github](https://github.com/HPAI-BSC/TuRTLe) | RTL Evaluation, Unified Benchmark |
| ![Star](https://img.shields.io/github/stars/hkust-zhiyao/RTLLM.svg?style=social&label=Star) <br> [**RTLLM: An Open-Source Benchmark for Design RTL Generation with Large Language Model**](https://arxiv.org/abs/2402.03375) |-|-|-| ASP-DAC 2024 | 2024.01 | [Github](https://github.com/hkust-zhiyao/RTLLM) | RTL Benchmark |
| ![Star](https://img.shields.io/github/stars/NVlabs/verilog-eval.svg?style=social&label=Star) <br> [**VerilogEval: Evaluating Large Language Models for Verilog Code Generation**](https://arxiv.org/abs/2308.05345) |-|-|-| ICCAD 2023 | 2023.10 | [Github](https://github.com/NVlabs/verilog-eval) | Verilog Benchmark |

#### Bugs and formal checks

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**VeriBugBench: An Empirically Grounded Framework for Constructing Verilog RTL Debugging Benchmarks**](https://arxiv.org/abs/2609.18022) |-|-|-| arXiv | 2026.09 | [GitHub](https://github.com/wndif/VeriBugBench) | RTL Debugging Benchmark, Empirical Mutations, LLM Testbench Enhancement, Execution-Based Filtering |
| [**GateTruth: Auditing the Rigor of RTL Design Benchmarks via Mutation Testing**](https://arxiv.org/abs/2608.12635) |-|-|-| arXiv | 2026.08 | - | RTL Benchmark Audit, Mutation Testing, Testbench Rigor, Correctness Gates |
| [**WaveformQA: Benchmarking LLM Temporal Reasoning on Digital Waveforms**](https://arxiv.org/abs/2607.20638) |-|-|-| arXiv | 2026.07 | [Github](https://github.com/tenstorrent/waveformqa) | Waveform Reasoning, Temporal QA, Verification Benchmark |
| [**AssertLLM2: A Comprehensive LLM Benchmark for Assertion Generation from Design Specifications**](https://arxiv.org/abs/2605.27472) |-|-|-| arXiv | 2026.05 | - | SVA Generation, Assertion Benchmark, Formal Verification |
| [**RuC: HDL-Agnostic Rule Completion Benchmark Generation**](https://arxiv.org/abs/2604.27780) |-|-|-| arXiv | 2026.04 | - | RTL Benchmark Generation, Code Completion, Grammar-driven Evaluation |
| [**VERIBENCH: End-to-End Formal Verification Benchmark for AI Code Generation in Lean 4**](https://openreview.net/pdf/f24bd52a5b9139e4311109bdeee80b27c311d838.pdf) |-|-|-| ICLR 2026 | 2025 | - | Formal Verification |

#### Efficiency and synthesis

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**An Executable Benchmark for LLM-Based HLS Repair: Design Complexity and Repair Underconstraint**](https://arxiv.org/abs/2610.03971) |-|-|-| arXiv | 2026.10 | - | HLS Repair, Executable Benchmark, Functional Oracles, Repair Underconstraint |
| [**Benchmarking Agentic HLS Design Tasks With HLS-Eval**](https://arxiv.org/abs/2609.09526) |-|-|-| Architecture 2.0 @ ISCA 2026 | 2026.09 | [GitHub](https://github.com/sharc-lab/HLS-Eval) | Agentic HLS Evaluation, Compiler Self-Verification, Trajectory Analysis |
| [**Synthesis-in-the-Loop Evaluation of LLMs for RTL Generation: Quality, Reliability, and Failure Modes**](https://arxiv.org/abs/2603.11287) |-|-|-| arXiv | 2026.03 | - | RTL Evaluation, Synthesis-in-the-Loop, HQI |
| [**Bench4HLS: End-to-End Evaluation of LLMs in High-Level Synthesis Code Generation**](https://arxiv.org/abs/2601.19941) |-|-|-| DATE 2026 | 2026.01 | - | HLS, Benchmark, PPA Analysis |
| [**A New Benchmark for the Appropriate Evaluation of RTL Code Optimization**](https://arxiv.org/abs/2601.01765) |-|-|-| arXiv | 2026.01 | - | RTL-OPT, PPA Optimization, RTL Benchmark |
| [**Pluto: A Benchmark for Evaluating Efficiency of LLM-generated Hardware Code**](https://openreview.net/forum?id=2LmXLuCDsY) |-|-|-| ICLR 2026 | 2025.09 | - | Efficiency Benchmark |
| ![Star](https://img.shields.io/github/stars/scale-lab/MetRex.svg?style=social&label=Star) <br> [**MetRex: A Benchmark for Verilog Code Metric Reasoning Using LLMs**](https://arxiv.org/abs/2411.03471) |-|-|-| ASP-DAC 2025 | 2025.01 | [Github](https://github.com/scale-lab/MetRex) | Metric Reasoning |

#### Physical and analog design

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**IC-Atlas: Benchmarking AI Agents for Chip Design from Specifications to Physical Layout**](https://arxiv.org/abs/2612.04375) |Qingyao Yang|-|The University of Hong Kong; UniPat AI| arXiv | 2026.11 | - | Specification-to-Layout, Digital and Analog Tasks, Physical Verification, Agent Benchmark |
| [**OpenLayout: An Open and Agentic-Driven Platform for Holistic VLSI Physical Design and Benchmarking**](https://arxiv.org/abs/2611.18517) |Qiufeng Li|Qiufeng Li; Weidong Cao|The George Washington University; Brown University; University of California, Riverside| arXiv | 2026.11 | - | VLSI Physical Design, Open Platform, Benchmarking |
| [**ICLayout-Bench: Benchmarking LLM Agents for Custom Circuit Layout Design**](https://arxiv.org/abs/2611.12982) |Zhangmai Li|Tianrui Ma|Institute of Computing Technology, CAS; University of Chinese Academy of Sciences; University of Science and Technology of China| arXiv | 2026.11 | - | Custom Layout, Physical Verification, Post-Layout Simulation, 13 PDKs |
| [**AnalogLayoutWorld: An Open Benchmark for Agentic Analog Layout Design**](https://arxiv.org/abs/2611.16991) |NovaSilicon Team|-|Nova-Silicon| arXiv | 2026.11 | - | Analog Layout, Agent Benchmark, Physical Verification |
| [**Evaluating AI Agents for Industrial-Level Chip Floorplanning: A Framework and Empirical Study**](https://arxiv.org/abs/2611.12048) |Nova-Silicon Team|-|Nova-Silicon| arXiv | 2026.11 | - | Chip Floorplanning, Agent Evaluation, Physical Design |
| [**PDAgent-Bench: Characterizing, Grounding, and Architecting LLM Agents for VLSI Physical Design**](https://arxiv.org/abs/2606.17253) |-|-|-| arXiv | 2026.06 | - | Physical Design, Agent Benchmark, VLSI |
| [**Bridging the Last Mile of Circuit Design: PostEDA-Bench, a Hierarchical Benchmark for PPA Convergence and DRC Fixing**](https://arxiv.org/abs/2605.06936) |-|-|-| arXiv | 2026.05 | - | Post-EDA Benchmark, PPA Convergence, DRC Fixing, Agent Evaluation |
| [**AMSnet-q: Unsupervised Circuit Identification and Performance Labeling for AMS Circuits**](https://arxiv.org/abs/2605.01404) |-|-|-| arXiv | 2026.05 | - | AMS Dataset Construction, Unsupervised Labeling, Performance Annotation |
| [**HWE-Bench: Can Language Models Perform Board-level Schematic Designs?**](https://arxiv.org/abs/2603.18102) |-|-|-| arXiv | 2026.03 | - | Board-level Schematic Design, Benchmark, EDA Evaluation |

#### Tools and multimodal tasks

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**Benchmarking AI Agents for Hardware Design Automation via MCP Tool Calling**](https://aclanthology.org/2026.emnlp-industry.120/) |-|-|-| EMNLP Industry 2026 | 2026.10 | - | Hardware Design Agents, MCP, Tool-Calling Benchmark, Stateful Workflow Replica |
| [**MultModLM: A Multi-Modal Benchmark for Large-Language Model Based Hardware Schematic Generation**](https://arxiv.org/abs/2606.27666) |-|-|-| arXiv | 2026.06 | - | Multi-modal, Schematic Generation, RTL-to-Schematic, Benchmark |
| [**ChipBench: A Next-Step Benchmark for Evaluating LLM Performance in AI-Aided Chip Design**](https://arxiv.org/abs/2601.21448) |-|-|-| arXiv | 2026.01 | - | Verilog Generation, Debugging, Reference Model |
| [**Natural language is not enough: Benchmarking multi-modal generative AI for Verilog generation**](https://arxiv.org/pdf/2407.08473) |-|-|-| ICCAD 2024 | 2024.07 | [Github](https://github.com/aichipdesign/chipgptv) | Multi-modal, Verilog Benchmark |

#### Training datasets

| Title | First author | Corresponding author | Affiliation | Venue | Date | Code | Topic |
| --- | --- | --- | --- | --- | --- | --- | --- |
| [**PyMTL-Verilog Pairs**](https://huggingface.co/datasets/rtl-llm/PyMTL_Verilog_pairs) |-|-|-| HuggingFace | 2025.05 | [Dataset](https://huggingface.co/datasets/rtl-llm/PyMTL_Verilog_pairs) | PyMTL Dataset |
| [**ReasoningV-5K Dataset**](https://huggingface.co/datasets/GipAI/ReaoningV) |-|-|-| HuggingFace | 2025.04 | [Dataset](https://huggingface.co/datasets/GipAI/ReaoningV) | Reasoning Dataset |
| [**VHDL GitHub Deduplicated**](https://huggingface.co/datasets/rtl-llm/vhdl_github_deduplicated) |-|-|-| HuggingFace | 2025 | [Dataset](https://huggingface.co/datasets/rtl-llm/vhdl_github_deduplicated) | VHDL Dataset |
| [**Chisel-Verilog Pairs**](https://huggingface.co/datasets/rtl-llm/chisel-verilog-pairs) |-|-|-| HuggingFace | 2025 | [Dataset](https://huggingface.co/datasets/rtl-llm/chisel-verilog-pairs) | Chisel Dataset |
| [**PyraNet-Verilog Dataset**](https://huggingface.co/datasets/bnadimi/PyraNet-Verilog) |-|-|-| HuggingFace | 2024.07 | [Dataset](https://huggingface.co/datasets/bnadimi/PyraNet-Verilog) | Verilog Dataset |
| [**Verilog_GitHub Dataset**](https://huggingface.co/datasets/shailja/Verilog_GitHub) |-|-|-| HuggingFace | 2023.07 | [Dataset](https://huggingface.co/datasets/shailja/Verilog_GitHub) | Verilog Dataset |

---

[↑ Back to index](#-table-of-contents)

## 🧠 Analog Mind Series (Behzad Razavi)

A series of articles by Prof. Behzad Razavi published in IEEE Solid-State Circuits Magazine (SSCM), exploring fundamental concepts and advanced topics in analog circuit design.

| Title | Venue | Date | Link | Topic |
|:------|:-----:|:----:|:----:|:------|
| [**Analog Mind (Part 1)**](https://ieeexplore.ieee.org/document/10410055) | IEEE SSCM | 2024.Q1 | [IEEE](https://ieeexplore.ieee.org/document/10410055) | Analog Design Fundamentals |
| [**Analog Mind (Part 2)**](https://ieeexplore.ieee.org/document/10645490) | IEEE SSCM | 2024.Q2 | [IEEE](https://ieeexplore.ieee.org/document/10645490) | Analog Design Concepts |
| [**Analog Mind (Part 3)**](https://www.seas.ucla.edu/brweb/papers/Journals/BR_SSCM_3_2024.pdf) | IEEE SSCM | 2024.Q3 | [PDF](https://www.seas.ucla.edu/brweb/papers/Journals/BR_SSCM_3_2024.pdf) | Advanced Analog Topics |
| [**Analog Mind (Part 4)**](https://www.seas.ucla.edu/brweb/papers/Journals/BR_SSCM_4_2025.pdf) | IEEE SSCM | 2025.Q1 | [PDF](https://www.seas.ucla.edu/brweb/papers/Journals/BR_SSCM_4_2025.pdf) | Advanced Analog Topics |
| [**Analog Mind (Part 5)**](https://ieeexplore.ieee.org/document/10752795) | IEEE SSCM | 2024.Q4 | [IEEE](https://ieeexplore.ieee.org/document/10752795) | Analog Design Insights |
| [**Analog Mind (Part 6)**](https://ieeexplore.ieee.org/document/10857808) | IEEE SSCM | 2025.Q1 | [IEEE](https://ieeexplore.ieee.org/document/10857808) | Analog Design Insights |
| [**Analog Mind (Part 7)**](https://ieeexplore.ieee.org/document/11044975) | IEEE SSCM | 2025.Q2 | [IEEE](https://ieeexplore.ieee.org/document/11044975) | Analog Design Insights |
| [**Analog Mind (Part 8)**](https://ieeexplore.ieee.org/document/11262742) | IEEE SSCM | 2025.Q3 | [IEEE](https://ieeexplore.ieee.org/document/11262742) | Analog Design Insights |

*For complete list of Analog Mind articles, see [Behzad Razavi's IEEE Author Page](https://ieeexplore.ieee.org/author/37275476000)*

---

[↑ Back to index](#-table-of-contents)

## 📚 Resources & Learning

| Title | Type | Topic |
|:------|:----:|:------|
| [**A Survey on LLM-Integrated Hardware Design Verification**](https://arxiv.org/abs/2610.10580) | Survey | Hardware Verification, Assertions, Testbenches, Formal Methods, Agentic Workflows |
| [**What Actually Runs: A Measurement Study of Language Model Placement and Decode Speed on the Apple Neural Engine**](https://arxiv.org/abs/2608.22110) | Measurement Study | [Code](https://github.com/shershah1024/ane-llm-measurements) · Apple Neural Engine, Core ML Placement, Decode Performance, Quantization |
| [**LLMs in Digital EDA: A Perspective on Shifting Roles from Generation to Orchestration**](https://arxiv.org/abs/2608.27184) | Perspective | Digital EDA, Generator-Agent-Orchestrator Hierarchy, Physics-Aware Orchestration |
| [**LLM for EDA in Front-End Design: Challenges and Opportunities**](https://arxiv.org/abs/2607.09616) | DAC 2026 Survey | Front-End EDA, Agentic AI, Challenges and Opportunities |
| [**Croc: Training the Next Generation Chip Designers on Domain-Specific End-to-End Open Source Silicon**](https://arxiv.org/abs/2606.25673) | Platform | Open-Source SoC, VLSI Education, RISC-V, Tapeout |
| [**Large Language Model for Verilog Code Generation: Literature Review and the Road Ahead**](https://arxiv.org/html/2512.00020v1) | Survey | Verilog Code Generation, LLM, Systematic Literature Review |
| [**Energy Efficient Software Hardware CoDesign for Machine Learning: From TinyML to Large Language Models**](https://arxiv.org/abs/2603.23668) | Survey | Energy Efficiency, SW-HW Co-Design, ML Systems |
| [**SCALE-Sim TPU: Validating and Extending SCALE-Sim for TPUs**](https://arxiv.org/abs/2603.22535) | Paper | TPU, Cycle-Accurate Simulation, ML Compiler |
| [**AI+HW 2035: Shaping the Next Decade**](https://arxiv.org/abs/2603.05225) | Vision Paper | AI+HW Co-Design |
| [**ChatNeuroSim: An LLM Agent Framework for Automated Compute-in-Memory Accelerator Deployment and Optimization**](https://arxiv.org/abs/2603.08745) | Paper | CIM Accelerator, Agentic Optimization |
| [**BrainWave NPU Microarchitecture Analysis**](https://github.com/dzwduan/fpga-npu/tree/main/doc) | Docs | NPU Architecture |
| [**EEschematic Presentation**](https://docs.google.com/presentation/d/e/2PACX-1vROdrVB1vpGM1tqHSvA2HpPmH6B2HpILzLM8kaqnePEtZ8UP_To8q5GsWh90YOtBjYZCUov2rnOzis7/pub?start=false&loop=false&delayms=3000&slide=id.p1) | Slides | AMS Circuit |
| [**ASIC Technology Lecture**](https://schaumont.dyn.wpi.edu/ece574f24/01asictechnology.html) | Course | ASIC |
| [**Digital System Design PDF**](https://d1.amobbs.com/bbs_upload782111/files_19/ourdev_489875.pdf) | PDF | Digital Design |
| [**Springer Book: Digital System Design**](https://link.springer.com/book/10.1007/978-3-031-41085-7?utm_medium=referral) | Book | Digital Design |

---

## 🤝 Contributing

We welcome contributions! If you know of a paper, tool, or resource that should be included, please:

1. **Fork** this repository
2. **Add** your entry following the existing format
3. **Submit** a pull request with a brief description

### Contribution Guidelines

- Ensure the paper/resource is relevant to LLM-based circuit design (RTL/Analog) or hardware automation
- Include proper citation with title, venue, date, and links
- Add appropriate topic tags
- Choose the closest research question and sort by date within that group (newest first)
- Check for duplicates before submitting

---

## 📄 Citation

For the [survey and reanalysis](survey/main.pdf), use the following entry.

```bibtex
@misc{qin2026circuitagents,
  author = {Haiyan Qin},
  title = {When Does a Passing Circuit Stay Valid? A Survey and Empirical Reanalysis of {LLM} Agents for Circuit Design},
  year = {2026},
  note = {Preprint, Beihang University},
  url = {https://github.com/qhy991/Awesome-LLM-Circuit-Agent/tree/main/survey}
}
```

For the curated collection, use the original entry.

```bibtex
@misc{awesome-llm-circuit-agent,
  author = {Haiyan Qin},
  title = {Awesome LLM Circuit Agent: A Curated Collection of LLM-Driven Circuit Design Research},
  year = {2025},
  publisher = {GitHub},
  url = {https://github.com/qhy991/Awesome-LLM-Circuit-Agent}
}
```

---

## 📜 License

[![CC0](https://licensebuttons.net/p/zero/1.0/88x31.png)](https://creativecommons.org/publicdomain/zero/1.0/)

The curated list is licensed under a [Creative Commons Zero v1.0 Universal](https://creativecommons.org/publicdomain/zero/1.0/) license.

---

<div align="center">

**⭐ If you find this repository helpful, please consider giving it a star! ⭐**

Maintained with ❤️ by the community

*Last Updated: December 2026*

</div>
