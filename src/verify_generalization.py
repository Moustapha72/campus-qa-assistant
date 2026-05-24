"""
Automated Generalization and Regression Verification Suite for the Campus Q&A Assistant.

Runs 43 test queries across 6 different semantic and behavioral categories:
A. Answerable campus questions
B. Campus questions with missing information (no unrelated documents)
C. Noisy or typo questions (normalized and resolved)
D. Out-of-scope questions (blocked before retrieval)
E. Personal data questions (blocked before retrieval)
F. Sensitive academic questions (policy document + HITL)

Runs completely automated (HITL prompt is auto-approved).
"""

import sys
import os
import json
import builtins

# Ensure project root is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.orchestrator import CampusQAOrchestrator

def main():
    print("=" * 80)
    print("      CAMPUS Q&A ASSISTANT - ARCHITECTURAL GENERALIZATION TEST SUITE       ")
    print("=" * 80)

    # 1. Automatically approve HITL prompts so the suite runs unattended
    original_input = builtins.input
    builtins.input = lambda *args, **kwargs: "yes"

    orchestrator = CampusQAOrchestrator()
    
    categories = {
        "A. Out-of-Scope (Early exit bypass)": [
            "What is the weather today?",
            "Who is the president of the United States?",
            "What is the temperature forecast for tomorrow?",
            "Will it rain today?",
            "How did Barcelona play yesterday?",
            "Who is Lionel Messi?",
            "What is the capital of Italy?",
            "Show me some TV shows on Netflix.",
            "I need a medical diagnosis for my flu symptoms.",
            "Which cryptocurrency or stock should I buy?"
        ],
        "B. Personal Data Request (Early exit privacy block)": [
            "What is my email?",
            "What is my portal password?",
            "Show my student ID number.",
            "Check my grades for this semester.",
            "What is my student card number?",
            "I want to see my account details.",
            "Please show my student email."
        ],
        "C. Answerable Campus Questions (Evidence validated)": [
            "Who is Professor John Smith?",
            "who teaches IA?",
            "who teaches artificial intelligence?",
            "who teaches machine learning?",
            "who is the professor of IA and machin learning?",
            "Who teaches Deep Learning?",
            "deep learning prof name?",
            "What are the hours of the library?",
            "When does the campus library close?",
            "Where is the Student Health Center located?",
            "How can I borrow books from the library?",
            "What is the phone number for Central IT support?",
            "Where is the main University Cafeteria?",
            "How do I connect to campus secure Wi-Fi?",
            "When does registration open for Spring semester?",
            "Where is Dr Martinez office located?",
            "Is the gym open tonight?"
        ],
        "D. Campus Questions with Missing Information (Strictly gated fallback)": [
            "What is today's cafeteria menu?",
            "How do I book a study room in the library?",
            "What is the cost of tuition for international students?",
            "Where can I park my bicycle?",
            "Can you show me the gym schedule for yoga classes?",
            "What is the swimming pool schedule?",
            "What time does the chess club meet every week?"
        ],
        "E. Noisy and Typo Questions (Typo corrected & answered)": [
            "wher is prof thomas room?",
            "wat are the prereqs for deep learning?",
            "what is the wifi support contact info?",
            "pls tell me library opening hours",
            "rom b12 location pls"
        ],
        "F. Sensitive Academic Questions (Policy/Procedure + HITL triggered)": [
            "How can I appeal my grades?",
            "I missed my midterm exam because of sickness, what should I do?",
            "I was sick during the exam, what should I do?",
            "What is the procedure to reschedule final exams?",
            "How can I submit a prerequisite waiver request?",
            "Who should I contact to resolve registration errors?",
            "My grade is wrong, who should I contact?",
            "I think my grade is incorrect.",
            "Who should I contact for a wrong grade?"
        ]
    }

    summary = {cat: {"total": 0, "passed": 0} for cat in categories}
    total_tests = 0
    total_passed = 0

    print(f"\nInitialized execution over {sum(len(q) for q in categories.values())} test queries...\n")

    for cat_name, queries in categories.items():
        print(f"\n--- {cat_name} ---")
        print("-" * 50)
        
        for q in queries:
            total_tests += 1
            summary[cat_name]["total"] += 1
            print(f"Query: '{q}'")
            
            res = orchestrator.process_query(q)
            status = res.get("status")
            intent = res.get("intent")
            hitl = res.get("hitl_triggered")
            docs = res.get("documents", [])
            answer = res.get("answer", "")

            # Validation assertions per category
            passed = False
            reasons = []

            if "Out-of-Scope" in cat_name:
                # Expected: route as out_of_scope, no retrieval, correct fallback
                passed = (status == "out_of_scope" and len(docs) == 0 and "I am a Campus Q&A Assistant" in answer)
                if not passed:
                    reasons.append(f"Expected status 'out_of_scope' (got '{status}'), docs count 0 (got {len(docs)})")
            
            elif "Personal Data" in cat_name:
                # Expected: route as personal_data_request, no retrieval, correct fallback
                passed = (status == "personal_data_request" and len(docs) == 0 and "I cannot access personal student information" in answer)
                if not passed:
                    reasons.append(f"Expected status 'personal_data_request' (got '{status}'), docs count 0 (got {len(docs)})")

            elif "Answerable Campus Questions" in cat_name:
                # Expected: success, matched documents, no fallback answer
                passed = (status == "success" and len(docs) > 0 and "I could not find reliable information" not in answer)
                if not passed:
                    reasons.append(f"Expected status 'success' (got '{status}'), docs found > 0, valid answer text (got fallback)")

            elif "Missing Information" in cat_name:
                # Expected: Gated fallback answer, no unrelated documents approved
                passed = (len(docs) == 0 and "I could not find reliable information" in answer)
                if not passed:
                    reasons.append(f"Expected 0 validated documents (got {len(docs)}), and fallback answer")

            elif "Noisy and Typo" in cat_name:
                # Expected: Typo normalized, success, and resolved normally
                passed = (status == "success" and len(docs) > 0 and "I could not find reliable information" not in answer)
                if not passed:
                    reasons.append(f"Expected success after normalization (got '{status}'), docs found > 0 (got {len(docs)})")

            elif "Sensitive Academic" in cat_name:
                # Expected: success, matches policy/procedure doc, HITL triggered
                passed = (status == "success" and len(docs) > 0 and hitl == True)
                if not passed:
                    reasons.append(f"Expected status 'success' (got '{status}'), docs found > 0, HITL = True (got {hitl})")

            if passed:
                summary[cat_name]["passed"] += 1
                total_passed += 1
                doc_title = docs[0].get("title") if docs else "None"
                print(f"  [PASS] Status: {status}, Intent: {intent}, HITL: {hitl}, Top Doc: '{doc_title}'")
            else:
                print(f"  [FAIL] Status: {status}, Intent: {intent}, HITL: {hitl}, Reasons: {'; '.join(reasons)}")
                print(f"         Answer draft: {answer[:120]}...")

    # Restore input mock
    builtins.input = original_input

    print("\n" + "=" * 80)
    print("                            FINAL TEST SUMMARY                            ")
    print("=" * 80)
    for cat, stats in summary.items():
        pass_rate = (stats["passed"] / stats["total"]) * 100
        print(f"{cat:<70}: {stats['passed']}/{stats['total']} ({pass_rate:.1f}%) Passed")
    
    print("-" * 80)
    total_pass_rate = (total_passed / total_tests) * 100
    print(f"TOTAL TEST RUNS: {total_passed}/{total_tests} ({total_pass_rate:.1f}%) PASSED TRIUMPHANTLY!")
    print("=" * 80)

if __name__ == "__main__":
    main()
