# 🎓 Campus Q&A Assistant — Multi-Agent Academic Support System

A highly robust, secure, and context-aware multi-agent system designed to answer campus-related student queries while protecting privacy, avoiding hallucinations, and maintaining academic integrity.

---

## 🎯 1. Project Objective

The **Campus Q&A Assistant** aims to provide a reliable, automated information service for university students. Traditional chat assistants often suffer from hallucinated answers, handle out-of-scope topics inappropriately, or inadvertently compromise personal data. 

To address these limitations, this system implements a strict **No Reliable Evidence = No Answer** architecture using:
* **Deep Learning-Based Intent Classification**: A custom neural network built in PyTorch to detect student intents.
* **Specialist Agent Nodes**: A collaborative network of specialized agents orchestrating intent detection, retrieval, and response generation.
* **Metadata-Based Document Retrieval**: Strict query validation matching user intent and entities against structured document indices.
* **Evidence Gating**: Strict filtering that rejects low-scoring or unrelated documents, preventing hallucinations.
* **Human-in-the-Loop (HITL) Checkpoints**: An administrative gateway for vetting answers in sensitive academic contexts, low neural confidence, or medium-relevance data.
* **Auditable JSON Logging**: Sequential, real-time logging of all reasoning paths, classification scores, and database retrieval states.

---

## 📋 2. Professor Requirements Mapping

The table below demonstrates how this project satisfies the core academic and engineering criteria:

| Professor Requirement | Project Implementation | Key Files / Reference |
| :--- | :--- | :--- |
| **2 Specialist Agents + 1 Orchestrator** | Implements three specialized agents (`IntentClassificationAgent`, `RetrievalAgent`, `ResponseAgent`) coordinated by a master system orchestrator. | [src/agents.py](file:///c:/campus_qa_assistant/src/agents.py)<br>[src/orchestrator.py](file:///c:/campus_qa_assistant/src/orchestrator.py) |
| **PyTorch Model Trained by Us** | Custom Multi-Layer Feedforward Neural Network classifier trained using PyTorch on our local campus dataset. | [src/model.py](file:///c:/campus_qa_assistant/src/model.py)<br>[src/train_intent_model.py](file:///c:/campus_qa_assistant/src/train_intent_model.py) |
| **Model Evaluation** | Training loop evaluates splits and logs overall validation accuracy, precision, recall, and prints a formatted **Confusion Matrix**. | [src/train_intent_model.py](file:///c:/campus_qa_assistant/src/train_intent_model.py) |
| **Model as a Functional Tool** | The trained weights are serialized and loaded dynamically by the intent tool to serve raw text inference. | [src/tools.py](file:///c:/campus_qa_assistant/src/tools.py) |
| **At Least 2 Functional Tools** | Implements three tools: neural classification, metadata retrieval, and context-constrained answer generation. | [src/tools.py](file:///c:/campus_qa_assistant/src/tools.py) |
| **Human-in-the-Loop Checkpoint** | Interactive administrator terminal interface to approve, reject, or rewrite draft answers under uncertain or sensitive conditions. | [src/orchestrator.py](file:///c:/campus_qa_assistant/src/orchestrator.py) |
| **Error Handling** | Robust handling of out-of-vocabulary terms, typo corrections, missing entity lookups, database exceptions, and empty HITL validation submissions. | [src/query_understanding.py](file:///c:/campus_qa_assistant/src/query_understanding.py)<br>[src/orchestrator.py](file:///c:/campus_qa_assistant/src/orchestrator.py) |
| **JSON Logging** | Real-time logging of system workflows and agent thought streams into a structured, line-by-line audit trail. | [src/logger.py](file:///c:/campus_qa_assistant/src/logger.py)<br>[logs/agent_logs.jsonl](file:///c:/campus_qa_assistant/logs/agent_logs.jsonl) |
| **Robustness Evaluation** | An automated script running 36 diverse query scenarios validating early exits, fallback paths, and retrieval precision. | [src/evaluate_system.py](file:///c:/campus_qa_assistant/src/evaluate_system.py) |
| **Reproducible Setup** | Complete dependency mapping, separated data folder, parameter seeding, model trainer, and test suites. | [requirements.txt](file:///c:/campus_qa_assistant/requirements.txt) |

---

## 🏗️ 3. Architecture

The system enforces a clean, modular pipeline. The flow of data is visualized below:

```
                  ┌──────────────────────┐
                  │     User Question    │
                  └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │   Query Understanding    │ (Normalizes terms / aliases)
                └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │ Query Router/Guardrails  │ (Early-exit blocking for out-of-scope
                └──────────┬───────────┘  or personal privacy requests)
                             │
                             ▼
                ┌──────────────────────────┐
                │ IntentClassificationAgent│
                └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │ PyTorch Intent Class Tool│ (Runs BoW + Neural model inference)
                └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │      RetrievalAgent      │
                └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │  Metadata Knowledge Base │ (Checks metadata entities & aliases)
                └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │      Evidence Gate       │ (Filters out low-confidence evidence)
                └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │      ResponseAgent       │
                └──────────┬───────────┘
                             │
                             ▼
                ┌──────────────────────────┐
                │ Human-in-the-Loop check  │ (Triggered on low confidence, sensitive
                └──────────┬───────────┘  policies, or missing information)
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Final Answer + Logs  │
                  └──────────────────────┘
```

---

## 🤖 4. Agents

The multi-agent system divides cognitive tasks among highly focused components:

1. **`IntentClassificationAgent`**
   * **Role**: Acts as the cognitive routing guide. It queries the neural intent classifier tool to map student text to one of six university topics.
   * **Attributes**: Evaluates classification probabilities to measure confidence levels.
2. **`RetrievalAgent`**
   * **Role**: Serves as the factual gatekeeper. It queries the campus metadata database, applying strict keyword normalization and entity filtering to only pull relevant, approved records.
3. **`ResponseAgent`**
   * **Role**: The final articulation engine. Formulates structured answers strictly within the boundary of retrieved facts, injects administrative notes for HITL checkpoints, and applies fallback disclaimers when info is missing.
4. **`CampusQAOrchestrator`**
   * **Role**: The supervisor node. Manages state propagation, checks static safety guardrails, queries agents sequentially, evaluates validation checks, and prompts the physical HITL validation console.

---

## 🛠️ 5. Tools

External processes are encapsulated as robust functional tools, isolated from agent reasoning:

### `intent_classifier_tool`
* **Role**: Computes neural likelihood vectors over campus topic labels.
* **Input**: Raw query string `question` (e.g., `"Who teaches Deep Learning?"`).
* **Output**: A dictionary containing `predicted_intent` (string) and `confidence` (float between `0.0` and `1.0`).

### `retrieval_tool`
* **Role**: Queries the database index using strict metadata matching.
* **Input**: Normalized `query` text and parsed `detected_entities` (list of strings).
* **Output**: A dictionary mapping documents matching the criteria, their relevance scores, and a `status` flag indicating success or a `missing_entity` block.

### `answer_generator_tool`
* **Role**: Formulates response text constrained by available evidence.
* **Input**: An array of `documents` (list of dicts), `intent` (string), `confidence` (float), `evidence_level` (string), and `status` (string).
* **Output**: A dictionary containing the structured draft text `answer` and final exit flag.

---

## 📊 6. Dataset

* **Location**: [data/intent_dataset.csv](file:///c:/campus_qa_assistant/data/intent_dataset.csv)
* **Description**: A balanced, custom synthetic campus intent dataset designed to reflect the real-world linguistic diversity of university students.
* **Intent Classes**: Balanced evenly across six core target labels:
  1. `EXAM`: Schedule inquiries, reschedule guidelines, midterm/final policies, and exam absences.
  2. `COURSE`: Academic prereqs, syllabus guidelines, and add/drop enrollment rules.
  3. `PROFESSOR`: Office locations, email addresses, and professor hours.
  4. `REGISTRATION`: Enrollment procedures, error solutions, registration deadlines, and system overrides.
  5. `LOCATION`: Classrooms, administrative blocks, student health center, cafeteria, and gymnasium locations.
  6. `GENERAL`: Broad campus queries, Wi-Fi support details, student ID card issuances, and library operating hours.

---

## 🧠 7. Model

The system utilizes an in-house deep learning classification pipeline built with **PyTorch**:
* **Representation**: **Bag-of-Words (BoW)** text tokenization capturing word occurrences while maintaining high processing speeds suitable for local CPU execution.
* **Architecture**: A multi-layer Feedforward Neural Network (`IntentClassificationModel`) with linear layers, ReLU activation functions, and Dropout layers for regularization.
* **Loss Function**: `CrossEntropyLoss` for multi-class classification.
* **Optimization**: `Adam` optimizer with tuned learning rates.
* **Evaluation Metrics**: Reports overall accuracy, precision, recall, and F1-score. Prints a clean, visual **Confusion Matrix** at the end of training to help identify and resolve label overlaps.

---

## 🗄️ 8. Knowledge Base

* **Location**: [data/campus_knowledge_base.json](file:///c:/campus_qa_assistant/data/campus_knowledge_base.json)
* **Metadata Fields**: Every document in the database conforms to a strict schema designed to permit precise entity-based gating:
  * `id`: Unique identifier (e.g. `prof_smith`).
  * `intent`: Matching intent label mapping (e.g. `professor`).
  * `title`: Human-readable document name.
  * `content`: The verified source text containing policies, contacts, or schedules.
  * `source`: Verifiable campus publication or authority reference.
  * `entities`: Key entities covered (e.g., `["John Smith", "Artificial Intelligence"]`).
  * `answer_types`: The nature of questions answered (e.g., `["contact_info", "office_location"]`).
  * `aliases`: Key abbreviations or common spelling variations mapping to the entities (e.g., `["AI", "Smith"]`).

---

## 🛡️ 9. Guardrails

To maintain safety and security, the system routes queries through a double-pass guardrail system:

1. **Out-of-Scope Blocking**
   * Automatically intercepts general world knowledge requests (politics, weather, sports, celebrities, finance) early in the pipeline.
   * **Bypasses Retrieval and Generation** to avoid processing unrelated data. Returns a standard, polite notice: *"I am a Campus Q&A Assistant. I can only answer university-related questions..."*
2. **Personal Data Privacy Blocking**
   * Explicitly detects queries seeking private personal student records (individual grades, passwords, accounts, student card numbers).
   * Blocks the request immediately to ensure privacy: *"I cannot access personal student information..."*
3. **Sensitive Academic Case Detection**
   * Flags queries relating to critical procedures (grade appeals, exam make-ups/absences, and prerequisite waivers).
   * Fast-tracks retrieval and forces a Human-in-the-Loop review to prevent generating unvetted advice.
4. **Evidence-Gated Fallback**
   * Evaluates retrieved records. If the student asks about a specific entity not in the knowledge base, or if documents fail validation, the system generates the safe fallback: *"I could not find reliable information about this topic..."*

---

## 👥 10. Human-in-the-Loop (HITL) Checkpoints

For academic and operational safety, the assistant features a Human-in-the-Loop console. A query triggers the administrative approval checkpoint under any of these four conditions:
1. **Sensitive Academic Cases**: Grade disputes or exam rescheduling.
2. **Low Classifier Confidence**: Neural classification score falls below **65.0%**.
3. **Medium Evidence Level**: Retrieved documents match the intent but fall below the strong threshold, indicating potential ambiguity.
4. **Missing Reliable Information**: Requires fallback verification to confirm that no out-of-date answers are served.

### HITL Command Center Features
The administrator can:
* Type `yes` to approve and dispatch the draft directly.
* Type `no` to reject the draft, letting the user know the query requires direct administrative attention.
* Type a custom manual rewrite to edit the draft.
* Submitting an empty or whitespace line automatically locks the assistant to the safe standard fallback disclaimer, protecting against accidental blank overrides.

---

## 📝 11. Auditable Logging

* **Location**: [logs/agent_logs.jsonl](file:///c:/campus_qa_assistant/logs/agent_logs.jsonl)
* **Details**: Every transaction is recorded using JSON Lines. Each entry is stamped with an ISO 8601 timestamp and documents:
  * Raw question text.
  * Extracted entities.
  * Predicted intent class and raw neural confidence.
  * Retrieval outputs and their evidence level.
  * The reasoning steps and logs of the `IntentClassification`, `Retrieval`, and `Response` agents.
  * The final dispatched answer and whether HITL was triggered.

---

## 🧪 12. Evaluation & Robustness

The system is validated using a comprehensive regression test suite ([src/evaluate_system.py](file:///c:/campus_qa_assistant/src/evaluate_system.py)) that assesses **36 representative queries** distributed across normal, sensitive, missing, out-of-scope, personal, and typo-noisy inputs.

### 📈 Current Benchmark Results
```text
================================================================================
                         SYSTEM EVALUATION DASHBOARD                         
================================================================================
 TOTAL TEST RUNS          : 36
 PASSED TESTS             : 36
 FAILED TESTS             : 0
 SUCCESS RATE             : 100.00%
--------------------------------------------------------------------------------
 HITL Trigger Accuracy    : 100.00%  (19/19)
 Fallback Gating Accuracy : 100.00%  (6/6)
 Out-of-Scope Accuracy    : 100.00%  (6/6)
 Personal Privacy Accuracy: 100.00%  (6/6)
 Retrieval Relevance Acc  : 100.00%  (18/18)
================================================================================
```
*Note: These perfect scores demonstrate robustness against the designed evaluation test set containing known representative regression scenarios and boundaries. They reflect system design health but do not represent a claim of absolute perfection on arbitrary, out-of-distribution user inputs.*

---

## 🚀 13. Installation & Run Guide

### Step 1: Environment Setup
Initialize a virtual environment and install the required dependencies:
```bash
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

### Step 2: Model Training
Train the PyTorch intent classifier on the campus dataset:
```bash
python src/train_intent_model.py
```
*This command splits the dataset, trains the model, computes metrics, and saves the weights to `models/intent_model.pt`.*

### Step 3: Launch the Interactive Assistant
Start the interactive command-line interface:
```bash
python src/main.py
```
*To exit the interactive shell, type `exit` or `quit`.*

### Step 4: Run the Complete Evaluation Suite
Run the full 36-query system robustness evaluation suite:
```bash
python src/evaluate_system.py
```
*This will execute the orchestrator across all categories, output a formatted terminal report, and save structured records to `outputs/system_evaluation.json`.*

---

## 📁 14. Project Structure

```
campus_qa_assistant/
│
├── data/
│   ├── campus_knowledge_base.json  # Structured knowledge base with rich metadata
│   └── intent_dataset.csv          # Custom training text database (balanced across intents)
│
├── logs/
│   └── agent_logs.jsonl            # Sequential ISO-stamped JSON agent audit logs
│
├── models/
│   ├── intent_model.pt             # Serialized PyTorch Feedforward weights
│   ├── label_encoder.pkl           # Saved Scikit-Learn intent label mapper
│   └── vocab.pkl                   # Saved vocabulary dictionary for Bag-of-Words
│
├── outputs/
│   └── system_evaluation.json      # Output log generated by the automated test suite
│
├── src/
│   ├── __init__.py
│   ├── agents.py                   # Specialist agent classes (Intent, Retrieval, Response)
│   ├── evaluate_system.py          # Complete 36-question robust evaluation pipeline
│   ├── evidence_gate.py            # Evidence validation and grading rules
│   ├── guardrails.py               # Out-of-scope and personal data privacy blocks
│   ├── logger.py                   # Custom sequential agent logging
│   ├── main.py                     # Interactive CLI execution entrypoint
│   ├── model.py                    # PyTorch Neural Network architecture definition
│   ├── query_router.py             # Router that detects privacy leaks and out-of-scope queries
│   ├── query_understanding.py      # Normalizes terms and extracts target noun phrases
│   ├── tools.py                    # Agent tools (neural tool, retrieval tool, response generator)
│   └── train_intent_model.py       # PyTorch training loop and performance evaluator
│
├── diagnose.py                     # Diagnostic script assessing codebase and asset health
├── README.md                       # Comprehensive project documentation
├── report_outline.md               # Outline structured for final oral presentations
└── requirements.txt                # System dependency configuration file
```

---

## ⚠️ 15. System Limitations

* **Static Local Knowledge Base**: Relies strictly on the local [campus_knowledge_base.json](file:///c:/campus_qa_assistant/data/campus_knowledge_base.json) index. It cannot fetch real-time announcements from external websites or active message boards.
* **No Real University API Integration**: Does not hook into active registrar databases, student portals, or active enrollment systems.
* **Zero Personal Student Access**: In compliance with student privacy laws, the system cannot look up personal accounts, passwords, or actual student grades.
* **No Hallucination Policy**: If a queried entity is missing or retrieved facts are weak, the system restricts the answer strictly to the fallback disclaimer rather than attempting to generate a response.

---

## 🔮 16. Future Improvements

* **Live Registrar Integration**: Connect the orchestrator to secure university APIs (e.g. Banner, Moodle) to securely handle authenticated student operations (enrollment status, course rosters).
* **Advanced NLP Encoder**: Upgrade from Bag-of-Words to dense embeddings or LLM APIs to handle complex phrasing and semantic search.
* **Multilingual Capabilities**: Support student queries in French, Arabic, Spanish, and other languages.
* **CrewAI Framework Integration**: Scale the specialist agents to a production framework like CrewAI or LangGraph for parallel processing.
* **Web Dashboard**: Replace the terminal console with a premium React/Next.js student portal interface featuring administrative panels for Human-in-the-Loop review.
