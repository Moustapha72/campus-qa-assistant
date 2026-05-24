"""
JSON Logging Utility for the Campus Q&A Assistant.

Provides structured logging to 'logs/agent_logs.jsonl' for tracking 
agent activities, tool execution, performance metrics, and HITL evaluations.
Designed with error resilience and easy-to-explain logic for oral defense.
"""

import os
import json
from datetime import datetime
from typing import Dict, Any

def log_event(agent: str, action: str, status: str, details: Dict[str, Any]) -> None:
    """
    Logs an agent or system event in structured JSON Lines (JSONL) format.
    
    Args:
        agent (str): The name of the agent or system component triggering the event.
        action (str): The specific operation or task being performed.
        status (str): Outcome of the operation ('success', 'error', 'pending', etc.).
        details (dict): Contextual metadata (e.g. confidence, question, documents count).
    """
    logs_dir = "logs"
    log_file_path = os.path.join(logs_dir, "agent_logs.jsonl")
    
    # 1. Error Handling: Automatically create logs folder if missing
    try:
        os.makedirs(logs_dir, exist_ok=True)
    except Exception as e:
        # Prevent logging crashes from crashing the main application flow
        print(f"[Logger Warning] Failed to create logs directory: {e}")
        return

    # Build the structured log dictionary
    log_entry = {
        "timestamp": datetime.now().isoformat(),
        "agent": agent,
        "action": action,
        "status": status,
        "details": details
    }
    
    # 2. Error Handling: Safely append to the JSONL log file without crashing
    try:
        with open(log_file_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(log_entry) + "\n")
    except Exception as e:
        print(f"[Logger Warning] Failed to write log event: {e}")
