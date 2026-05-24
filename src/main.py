"""
Interactive Console Interface for the Campus Q&A Assistant.

Acts as the main entry point for the user. Provides an execution loop 
to receive student queries, invokes the multi-agent orchestrator,
handles input exceptions, and renders outcomes (intent, confidence, 
retrieved documents, and final answers) inside a clean terminal view.
"""

import sys
from typing import Dict, Any

# Robust import handling for package vs direct script executions
try:
    from src.orchestrator import CampusQAOrchestrator
    from src.logger import log_event
except ModuleNotFoundError:
    from orchestrator import CampusQAOrchestrator
    from logger import log_event


def main() -> None:
    """
    Main loop hosting the interactive terminal Q&A interface.
    """
    # ANSI escape sequences for premium terminal coloring (fully supported on modern Windows/Unix)
    c_blue = "\033[94m"
    c_cyan = "\033[96m"
    c_green = "\033[92m"
    c_yellow = "\033[93m"
    c_red = "\033[91m"
    c_bold = "\033[1m"
    c_reset = "\033[0m"

    print(f"{c_bold}{c_blue}" + "=" * 60)
    print("***       WELCOME TO THE CAMPUS Q&A ASSISTANT (UIR)       ***")
    print("=" * 60 + f"{c_reset}")
    print(f"Multi-Agent System powered by a PyTorch Neural Intent Classifier.")
    print(f"Type '{c_bold}exit{c_reset}' to shut down the interface.\n")

    # Initialize the Orchestration system
    try:
        orchestrator = CampusQAOrchestrator()
        log_event("MainCLI", "system_startup", "success", {})
    except Exception as e:
        print(f"{c_red}{c_bold}[ERROR] System Initialization Error:{c_reset} {e}")
        log_event("MainCLI", "system_startup", "failed", {"error": str(e)})
        return

    while True:
        try:
            print(f"\n{c_cyan}" + "-" * 50 + f"{c_reset}")
            # Request student question
            question = input(f"{c_bold}Ask your university question:{c_reset}\n> ").strip()

            # 1. Error Handling: Empty questions
            if not question:
                print(f"{c_yellow}[WARNING] Input warning: Please enter a non-empty question.{c_reset}")
                continue

            # Check termination command
            if question.lower() == "exit":
                print(f"\n{c_green}Thank you for utilizing the Campus Q&A Assistant. Goodbye!{c_reset}")
                log_event("MainCLI", "system_shutdown", "success", {})
                break

            print(f"\n{c_blue}Processing query through Agent network...{c_reset}")
            
            # Run the multi-agent pipeline
            result = orchestrator.process_query(question)

            # Check if query is out of scope or personal data request (Query Router clean display)
            if result.get("status") in ["out_of_scope", "personal_data_request"]:
                print(f"\n{c_bold}Final Generated Response:{c_reset}")
                print(result.get("answer"))
                continue

            # 2. Error Handling: Pipeline failure propagation
            if result.get("status") == "error":
                print(f"{c_red}{c_bold}[ERROR] Pipeline Execution Failed:{c_reset} {result.get('message')}")
                continue

            # Render Pipeline Results
            print("\n" + "=" * 55)
            print(f"{c_bold}{c_cyan}                    PIPELINE RESULTS                    {c_reset}")
            print("=" * 55)
            
            print(f"{c_bold}Classified Intent:{c_reset} {c_green}{result.get('intent').upper()}{c_reset}")
            print(f"{c_bold}Neural Confidence:{c_reset} {c_green}{result.get('confidence') * 100:.2f}%{c_reset}")
            
            docs = result.get("documents", [])
            print(f"{c_bold}Knowledge Retrieval:{c_reset} {len(docs)} documents matched")
            if docs:
                for idx, doc in enumerate(docs[:2], 1):  # display top 2 records
                    print(f"   [{idx}] Source title: '{doc.get('title')}'")
            
            print(f"\n{c_bold}Final Generated Response:{c_reset}")
            # If HITL was triggered, validation notification is already printed inside the orchestrator
            print(result.get("answer"))
            print("=" * 55)

        # 3. Error Handling: Keyboard Interrupt (Ctrl+C)
        except KeyboardInterrupt:
            print(f"\n\n{c_yellow}[WARNING] Operation interrupted by supervisor. Shutting down. Goodbye!{c_reset}")
            log_event("MainCLI", "keyboard_interrupt", "success", {})
            break

        # 4. Error Handling: General safety fallback to prevent application crashes
        except Exception as e:
            print(f"\n{c_red}[ERROR] An unexpected application error occurred: {e}{c_reset}")
            log_event("MainCLI", "unexpected_exception", "error", {"error": str(e)})


if __name__ == "__main__":
    main()
