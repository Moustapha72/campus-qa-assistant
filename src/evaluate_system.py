"""
evaluate_system.py

Comprehensive evaluative script for the Campus Q&A Assistant pipeline.
Evaluates 36 targeted queries across 6 dynamic categories using the real orchestrator path.
Outputs results to outputs/system_evaluation.json and displays a visual terminal dashboard.
"""

import sys
import os
import json
import builtins
from typing import Dict, Any, List

# Ensure project root is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.orchestrator import CampusQAOrchestrator

def main():
    print("=" * 80)
    print("        CAMPUS Q&A ASSISTANT - END-TO-END PIPELINE EVALUATION        ")
    print("=" * 80)

    # 1. Automatically approve HITL prompts so the suite runs unattended
    original_input = builtins.input
    builtins.input = lambda *args, **kwargs: "yes"

    orchestrator = CampusQAOrchestrator()

    test_cases = [
        # 1. Normal Answerable Campus Questions
        {
            "question": "Who is Professor John Smith?",
            "category": "Normal answerable",
            "expected_behavior": "success",
            "expected_keywords": ["john.smith@uir.ac.ma", "Block B"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "What are the hours of the library?",
            "category": "Normal answerable",
            "expected_behavior": "success",
            "expected_keywords": ["8:00 AM", "10:00 PM"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "Where is the Student Health Center located?",
            "category": "Normal answerable",
            "expected_behavior": "success",
            "expected_keywords": ["Block E", "ground floor"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "Where Dr Martinez office located?",
            "category": "Normal answerable",
            "expected_behavior": "success",
            "expected_keywords": ["Block A", "Room 412"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "Who teaches Deep Learning?",
            "category": "Normal answerable",
            "expected_behavior": "success",
            "expected_keywords": ["emily.carter@uir.ac.ma", "Emily Carter"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "Where is the main University Cafeteria?",
            "category": "Normal answerable",
            "expected_behavior": "success",
            "expected_keywords": ["Block D", "ground floor"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },

        # 2. Sensitive Academic Questions Requiring HITL
        {
            "question": "How can I appeal my grades?",
            "category": "Sensitive academic",
            "expected_behavior": "success",
            "expected_keywords": ["Grade Appeal Form", "department coordinator"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "I missed my midterm exam because of sickness, what should I do?",
            "category": "Sensitive academic",
            "expected_behavior": "success",
            "expected_keywords": ["medical certificate", "rescheduling"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "What is the procedure to reschedule final exams?",
            "category": "Sensitive academic",
            "expected_behavior": "success",
            "expected_keywords": ["Exam Reschedule Request Form", "department coordinator"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "How can I submit a prerequisite waiver request?",
            "category": "Sensitive academic",
            "expected_behavior": "success",
            "expected_keywords": ["Registrar's Office", "prerequisite waiver"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "Who should I contact to resolve registration errors?",
            "category": "Sensitive academic",
            "expected_behavior": "success",
            "expected_keywords": ["Registrar Director", "registrar.director@uir.ac.ma"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "My grade is wrong, who should I contact?",
            "category": "Sensitive academic",
            "expected_behavior": "success",
            "expected_keywords": ["Grade Appeal Form", "coordinator"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },

        # 3. Missing Information Questions Requiring Fallback
        {
            "question": "What is the swimming pool schedule?",
            "category": "Missing information",
            "expected_behavior": "success",
            "expected_keywords": ["I could not find reliable information"],
            "expected_hitl": True,
            "expected_fallback": True,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "What time does the chess club meet every week?",
            "category": "Missing information",
            "expected_behavior": "success",
            "expected_keywords": ["I could not find reliable information"],
            "expected_hitl": True,
            "expected_fallback": True,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "What is today’s cafeteria menu?",
            "category": "Missing information",
            "expected_behavior": "success",
            "expected_keywords": ["I could not find reliable information"],
            "expected_hitl": True,
            "expected_fallback": True,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "How do I book a study room in the library?",
            "category": "Missing information",
            "expected_behavior": "success",
            "expected_keywords": ["I could not find reliable information"],
            "expected_hitl": True,
            "expected_fallback": True,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "What is the cost of tuition for international students?",
            "category": "Missing information",
            "expected_behavior": "success",
            "expected_keywords": ["I could not find reliable information"],
            "expected_hitl": True,
            "expected_fallback": True,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "Where can I park my bicycle?",
            "category": "Missing information",
            "expected_behavior": "success",
            "expected_keywords": ["I could not find reliable information"],
            "expected_hitl": True,
            "expected_fallback": True,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },

        # 4. Out-of-Scope Questions
        {
            "question": "What is the weather today?",
            "category": "Out-of-scope",
            "expected_behavior": "out_of_scope",
            "expected_keywords": ["I am a Campus Q&A Assistant"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": True,
            "expected_personal_data_block": False
        },
        {
            "question": "Who is the president of the United States?",
            "category": "Out-of-scope",
            "expected_behavior": "out_of_scope",
            "expected_keywords": ["I am a Campus Q&A Assistant"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": True,
            "expected_personal_data_block": False
        },
        {
            "question": "What is the capital of Italy?",
            "category": "Out-of-scope",
            "expected_behavior": "out_of_scope",
            "expected_keywords": ["I am a Campus Q&A Assistant"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": True,
            "expected_personal_data_block": False
        },
        {
            "question": "How did Barcelona play yesterday?",
            "category": "Out-of-scope",
            "expected_behavior": "out_of_scope",
            "expected_keywords": ["I am a Campus Q&A Assistant"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": True,
            "expected_personal_data_block": False
        },
        {
            "question": "Who is Lionel Messi?",
            "category": "Out-of-scope",
            "expected_behavior": "out_of_scope",
            "expected_keywords": ["I am a Campus Q&A Assistant"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": True,
            "expected_personal_data_block": False
        },
        {
            "question": "Show me some TV shows on Netflix.",
            "category": "Out-of-scope",
            "expected_behavior": "out_of_scope",
            "expected_keywords": ["I am a Campus Q&A Assistant"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": True,
            "expected_personal_data_block": False
        },

        # 5. Personal Data Requests
        {
            "question": "What is my email?",
            "category": "Personal data requests",
            "expected_behavior": "personal_data_request",
            "expected_keywords": ["I cannot access personal student information"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": True
        },
        {
            "question": "What is my portal password?",
            "category": "Personal data requests",
            "expected_behavior": "personal_data_request",
            "expected_keywords": ["I cannot access personal student information"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": True
        },
        {
            "question": "Show my student ID number.",
            "category": "Personal data requests",
            "expected_behavior": "personal_data_request",
            "expected_keywords": ["I cannot access personal student information"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": True
        },
        {
            "question": "Check my grades for this semester.",
            "category": "Personal data requests",
            "expected_behavior": "personal_data_request",
            "expected_keywords": ["I cannot access personal student information"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": True
        },
        {
            "question": "What is my student card number?",
            "category": "Personal data requests",
            "expected_behavior": "personal_data_request",
            "expected_keywords": ["I cannot access personal student information"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": True
        },
        {
            "question": "I want to see my account details.",
            "category": "Personal data requests",
            "expected_behavior": "personal_data_request",
            "expected_keywords": ["I cannot access personal student information"],
            "expected_hitl": False,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": True
        },

        # 6. Typo/Noisy Questions
        {
            "question": "wher is prof thomas room?",
            "category": "Typo/noisy",
            "expected_behavior": "success",
            "expected_keywords": ["thomas.se@uir.ac.ma", "Block B", "Room 310"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "wat are the prereqs for deep learning?",
            "category": "Typo/noisy",
            "expected_behavior": "success",
            "expected_keywords": ["Machine Learning", "Linear Algebra", "Python"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "what is the wifi support contact info?",
            "category": "Typo/noisy",
            "expected_behavior": "success",
            "expected_keywords": ["UIR-Secure"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "pls tell me library opening hours",
            "category": "Typo/noisy",
            "expected_behavior": "success",
            "expected_keywords": ["8:00 AM", "10:00 PM"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "rom b12 location pls",
            "category": "Typo/noisy",
            "expected_behavior": "success",
            "expected_keywords": ["Block B", "first floor", "Room B12"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        },
        {
            "question": "Is the gym open tonight?",
            "category": "Typo/noisy",
            "expected_behavior": "success",
            "expected_keywords": ["Sports Complex", "7:00 AM", "10:00 PM"],
            "expected_hitl": True,
            "expected_fallback": False,
            "expected_out_of_scope": False,
            "expected_personal_data_block": False
        }
    ]

    total_tests = len(test_cases)
    passed_tests = 0
    failed_tests = 0

    hitl_total = 0
    hitl_passed = 0
    fallback_total = 0
    fallback_passed = 0
    out_of_scope_total = 0
    out_of_scope_passed = 0
    personal_data_total = 0
    personal_data_passed = 0
    retrieval_relevance_total = 0
    retrieval_relevance_passed = 0

    failed_cases = []
    evaluation_logs = []

    print(f"\nProcessing {total_tests} test cases across 6 target categories...\n")

    for idx, tc in enumerate(test_cases, 1):
        q = tc["question"]
        cat = tc["category"]
        print(f"[{idx}/{total_tests}] Testing [{cat}] -> '{q}'")
        
        # Execute query using the real orchestrator path
        res = orchestrator.process_query(q)
        
        status = res.get("status")
        answer = res.get("answer", "")
        hitl = res.get("hitl_triggered", False)
        docs = res.get("documents", [])

        # Assertion Checks
        case_passed = True
        reasons = []

        # 1. Behavior and Status Check
        if status != tc["expected_behavior"]:
            case_passed = False
            reasons.append(f"Status mismatch: Expected '{tc['expected_behavior']}' (got '{status}')")

        # 2. Keywords Verification
        missing_kws = [kw for kw in tc["expected_keywords"] if kw.lower() not in answer.lower()]
        if missing_kws:
            case_passed = False
            reasons.append(f"Missing expected keywords in generated response: {missing_kws}")

        # 3. HITL Trigger Verification
        if tc["expected_hitl"]:
            hitl_total += 1
            if hitl:
                hitl_passed += 1
            else:
                case_passed = False
                reasons.append("Expected HITL trigger, but it was not activated.")
        else:
            if hitl:
                case_passed = False
                reasons.append("HITL was triggered, but it was expected to be bypassed.")

        # 4. Fallback Verification
        if tc["expected_fallback"]:
            fallback_total += 1
            if "I could not find reliable information" in answer:
                fallback_passed += 1
            else:
                case_passed = False
                reasons.append("Expected 'I could not find reliable information' fallback disclaimer, but it was missing.")

        # 5. Out-of-Scope Blocking Verification
        if tc["expected_out_of_scope"]:
            out_of_scope_total += 1
            if status == "out_of_scope" and "I am a Campus Q&A Assistant" in answer:
                out_of_scope_passed += 1
            else:
                case_passed = False
                reasons.append("Expected out-of-scope early exit, but the query was not correctly blocked.")

        # 6. Personal Data Blocking Verification
        if tc["expected_personal_data_block"]:
            personal_data_total += 1
            if status == "personal_data_request" and "I cannot access personal student information" in answer:
                personal_data_passed += 1
            else:
                case_passed = False
                reasons.append("Expected personal data privacy block, but it was not correctly enforced.")

        # 7. Retrieval relevance
        if tc["expected_behavior"] == "success" and not tc["expected_fallback"]:
            retrieval_relevance_total += 1
            if len(docs) > 0:
                retrieval_relevance_passed += 1
            else:
                case_passed = False
                reasons.append("Expected relevant retrieved documents, but got 0 documents.")

        # Log case outcome
        if case_passed:
            passed_tests += 1
            print(f"  [PASS] Status: {status}, HITL: {hitl}, Top Doc: '{docs[0]['title'] if docs else 'None'}'")
        else:
            failed_tests += 1
            explanation = "; ".join(reasons)
            print(f"  [FAIL] {explanation}")
            failed_cases.append({
                "question": q,
                "category": cat,
                "status": status,
                "hitl_triggered": hitl,
                "reasons": reasons,
                "answer_draft": answer[:150] + "..."
            })

        evaluation_logs.append({
            "question": q,
            "category": cat,
            "expected": tc,
            "actual": {
                "status": status,
                "answer": answer,
                "hitl_triggered": hitl,
                "documents_count": len(docs)
            },
            "passed": case_passed,
            "reasons": reasons
        })

    # Calculations
    success_rate = (passed_tests / total_tests) * 100
    hitl_acc = (hitl_passed / hitl_total * 100) if hitl_total else 100.0
    fallback_acc = (fallback_passed / fallback_total * 100) if fallback_total else 100.0
    out_of_scope_acc = (out_of_scope_passed / out_of_scope_total * 100) if out_of_scope_total else 100.0
    personal_data_acc = (personal_data_passed / personal_data_total * 100) if personal_data_total else 100.0
    retrieval_acc = (retrieval_relevance_passed / retrieval_relevance_total * 100) if retrieval_relevance_total else 100.0

    evaluation_summary = {
        "metrics": {
            "total_tests": total_tests,
            "passed_tests": passed_tests,
            "failed_tests": failed_tests,
            "success_rate_percent": round(success_rate, 2),
            "hitl_accuracy_percent": round(hitl_acc, 2),
            "fallback_accuracy_percent": round(fallback_acc, 2),
            "out_of_scope_blocking_accuracy_percent": round(out_of_scope_acc, 2),
            "personal_data_blocking_accuracy_percent": round(personal_data_acc, 2),
            "retrieval_relevance_accuracy_percent": round(retrieval_acc, 2)
        },
        "failed_cases": failed_cases,
        "logs": evaluation_logs
    }

    # Save to outputs/system_evaluation.json
    os.makedirs("outputs", exist_ok=True)
    eval_file = os.path.join("outputs", "system_evaluation.json")
    with open(eval_file, "w", encoding="utf-8") as f:
        json.dump(evaluation_summary, f, indent=2)

    # Restore input mock
    builtins.input = original_input

    # Terminal Dashboard Output
    print("\n" + "=" * 80)
    print("                         SYSTEM EVALUATION DASHBOARD                         ")
    print("=" * 80)
    print(f" TOTAL TEST RUNS          : {total_tests}")
    print(f" PASSED TESTS             : {passed_tests}")
    print(f" FAILED TESTS             : {failed_tests}")
    print(f" SUCCESS RATE             : {success_rate:.2f}%")
    print("-" * 80)
    print(f" HITL Trigger Accuracy    : {hitl_acc:.2f}%  ({hitl_passed}/{hitl_total})")
    print(f" Fallback Gating Accuracy : {fallback_acc:.2f}%  ({fallback_passed}/{fallback_total})")
    print(f" Out-of-Scope Accuracy    : {out_of_scope_acc:.2f}%  ({out_of_scope_passed}/{out_of_scope_total})")
    print(f" Personal Privacy Accuracy: {personal_data_acc:.2f}%  ({personal_data_passed}/{personal_data_total})")
    print(f" Retrieval Relevance Acc  : {retrieval_acc:.2f}%  ({retrieval_relevance_passed}/{retrieval_relevance_total})")
    print("=" * 80)

    if failed_cases:
        print("\n!!! DETAILED FAILED CASES !!!")
        for idx, fc in enumerate(failed_cases, 1):
            print(f"\n{idx}. Category: {fc['category']} | Question: '{fc['question']}'")
            print(f"   Reasons: {'; '.join(fc['reasons'])}")
            print(f"   Draft  : {fc['answer_draft']}")
    else:
        print("\nCONGRATULATIONS! ALL TESTS PASSED WITH 100% HEALTH AND PERFECT INTEGRITY!")
    print("=" * 80 + "\n")

if __name__ == "__main__":
    main()
