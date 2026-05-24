# Campus Q&A Assistant

A multi-agent QA system designed for university campuses.

## Project Structure

```
campus_qa_assistant/
│
├── data/                    # Dataset storage (raw, processed)
├── models/                  # Saved models & weights
├── logs/                    # Execution & evaluation JSON logs
├── outputs/                 # Evaluation outputs & reports
│
├── src/                     # Source code
│   ├── __init__.py
│   ├── model.py             # PyTorch Intent Classification Model
│   ├── train_intent_model.py# Training loop
│   ├── tools.py             # External tools (DB query, search, etc.)
│   ├── agents.py            # Multi-agent system nodes
│   ├── orchestrator.py      # Agent orchestration logic
│   ├── logger.py            # Custom JSON logging
│   └── main.py              # Main execution entrypoint
│
├── README.md                # Project documentation
├── report_outline.md        # Academic report structure & contents
└── requirements.txt         # Project dependencies
```

## Features
- **Multi-Agent System**: Structured dialogue & action execution.
- **PyTorch Intent Classifier**: Neural network intent detection.
- **Agent Tools**: Database lookup, web search, etc.
- **Human-in-the-Loop (HITL)**: Direct query escalation and verification.
- **Evaluation**: Performance metrics and benchmarks.
- **JSON Logging**: Detailed execution records.
