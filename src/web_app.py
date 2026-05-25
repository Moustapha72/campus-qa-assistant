"""
web_app.py

Streamlit Web Dashboard for the Campus Q&A Assistant.
Reuses the multi-agent architecture and provides a professional admin dashboard
incorporating safety guardrails, metadata validation, and non-blocking HITL controls.
"""

import os
import sys
import json
from datetime import datetime
import streamlit as st

# Ensure project root is in python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

# Try importing specialist agents and logic
try:
    from src.agents import IntentClassificationAgent, RetrievalAgent, ResponseAgent
    from src.logger import log_event
    from src.query_understanding import analyze_query
    from src.query_router import route_query
    from src.evidence_gate import validate_evidence
except ModuleNotFoundError:
    from agents import IntentClassificationAgent, RetrievalAgent, ResponseAgent
    from logger import log_event
    from query_understanding import analyze_query
    from query_router import route_query
    from evidence_gate import validate_evidence

# Set up Streamlit Page Configuration
st.set_page_config(
    page_title="Campus Q&A Assistant — Dashboard",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom premium styling via CSS injection
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Outfit:wght@300;400;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Outfit', sans-serif;
    }
    
    .main-title {
        font-weight: 700;
        background: linear-gradient(135deg, #6366f1 0%, #a855f7 50%, #ec4899 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    
    .styled-card {
        background-color: #f8fafc;
        border-radius: 12px;
        padding: 1.5rem;
        border: 1px solid #e2e8f0;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 6px -1px rgba(0, 0, 0, 0.05);
    }
    
    .dark .styled-card {
        background-color: #1e1e2f;
        border: 1px solid #31314d;
    }
    
    .metric-badge {
        display: inline-block;
        padding: 0.25rem 0.6rem;
        font-size: 0.85rem;
        font-weight: 600;
        border-radius: 6px;
        margin-right: 0.5rem;
        margin-bottom: 0.5rem;
    }
    
    .badge-intent { background-color: #e0f2fe; color: #0369a1; }
    .badge-confidence { background-color: #f0fdf4; color: #15803d; }
    .badge-status { background-color: #fef3c7; color: #b45309; }
    .badge-docs { background-color: #f3e8ff; color: #6b21a8; }
    
    .architecture-step {
        padding: 0.6rem;
        background-color: #f1f5f9;
        border-left: 4px solid #6366f1;
        border-radius: 4px;
        margin-bottom: 0.4rem;
        font-size: 0.9rem;
        font-weight: 500;
    }
    .dark .architecture-step {
        background-color: #27273a;
        border-left: 4px solid #a855f7;
    }
    
    .system-note-item {
        margin-bottom: 0.8rem;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True
)

# -----------------------------------------------------------------------------
# WEB ORCHESTRATION PIPELINE WRAPPER (NON-BLOCKING)
# -----------------------------------------------------------------------------

class WebCampusQAOrchestrator:
    """
    Web wrapper for CampusQAOrchestrator. Runs the exact same pipeline steps,
    thresholds, agents, tools, and gates, but returns results instantly
    without interactive console block, storing the HITL payload for dashboard approval.
    """
    def __init__(self):
        self.classifier = IntentClassificationAgent()
        self.retriever = RetrievalAgent()
        self.responder = ResponseAgent()

    def process_query_web(self, question: str) -> dict:
        if not question or not question.strip():
            return {
                "status": "error",
                "message": "Empty query provided."
            }

        analysis = analyze_query(question)
        norm_q = analysis.get("normalized_question", "")
        detected_entities = analysis.get("detected_entities", [])
        req_info_type = analysis.get("requested_info_type", "unknown")

        # Query routing check
        router_res = route_query(question)
        route = router_res.get("route")
        should_continue = router_res.get("should_continue", True)
        force_hitl = router_res.get("requires_human_validation", False)

        log_event("WebOrchestrator", "start_pipeline", "success", {"question": question, "analysis": analysis})

        if not should_continue:
            final_answer = router_res.get("safe_answer")
            log_event("WebOrchestrator", "query_router_intercept", route, {"question": question, "reasons": router_res.get("reasons", [])})

            # Save final answer to output
            os.makedirs("outputs", exist_ok=True)
            with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                f.write(final_answer)

            self.write_execution_json_log(
                original_question=question,
                normalized_question=norm_q,
                detected_entities=detected_entities,
                requested_info_type=req_info_type,
                route_decision=route,
                predicted_intent=route,
                confidence=0.0,
                retrieval_candidate_scores=[],
                evidence_gate_decision={
                    "is_answerable": False,
                    "evidence_level": "none",
                    "reason": "Routed to early exit fallback"
                },
                hitl_decision={
                    "hitl_triggered": False,
                    "reason": "Early exit direct bypass"
                },
                final_answer=final_answer
            )

            return {
                "status": route,
                "intent": route,
                "confidence": 0.0,
                "documents": [],
                "retrieved_count": 0,
                "retrieved_titles": [],
                "generated_draft": final_answer,
                "hitl_required": False,
                "hitl_causes": [],
                "validation_details": {},
                "evidence_level": "none",
                "is_answerable": False,
                "route_decision": route,
                "final_answer": final_answer
            }

        intent = "general"
        confidence = 0.0
        retrieval_scores = []
        best_docs = []
        is_answerable = False
        evidence_level = "none"
        gate_reason = "No evidence validated"

        # 1. Neural classification
        cls_out = self.classifier.run(question)
        if cls_out["status"] == "success":
            intent = cls_out["intent"]
            confidence = cls_out["confidence"]
            log_event("WebOrchestrator", "intent_classified", "success", {"intent": intent, "confidence": confidence})

        # 2. Retrieval
        ret_out = self.retriever.run(question, intent)
        ret_docs = []
        ret_status = ret_out.get("status", "success")
        if ret_status in ["success", "missing_entity"]:
            ret_docs = ret_out.get("documents", [])
            retrieval_scores = [{"id": d.get("id"), "score": d.get("score"), "title": d.get("title")} for d in ret_docs]
            log_event("WebOrchestrator", "documents_retrieved", "success", {"count": len(ret_docs), "status": ret_status})

        # 3. Evidence Gate
        analysis["retrieval_status"] = ret_status
        gate_res = validate_evidence(analysis, ret_docs, intent)
        is_answerable = gate_res.get("is_answerable", False)
        best_docs = gate_res.get("best_documents", [])
        evidence_level = gate_res.get("evidence_level", "none")
        gate_reason = gate_res.get("reason", "")
        gate_confidence = gate_res.get("confidence", 0.0)

        log_event("WebOrchestrator", "evidence_gated", "success", {
            "is_answerable": is_answerable,
            "evidence_level": evidence_level,
            "reason": gate_reason
        })

        # 4. Generate answer draft
        resp_out = self.responder.run(question, intent, best_docs, status=ret_status)
        if resp_out["status"] == "success":
            answer = resp_out["answer"]
            needs_human = resp_out["needs_human_validation"]
        else:
            answer = (
                "I could not find reliable information about this topic in the campus knowledge base. "
                "Please contact the appropriate campus office or update the knowledge base."
            )
            needs_human = True

        # Calculate HITL triggers
        low_confidence = confidence < 0.65
        weak_evidence = evidence_level == "weak"
        medium_evidence = evidence_level == "medium"
        missing_evidence = not is_answerable

        trigger_hitl = force_hitl or low_confidence or weak_evidence or medium_evidence or missing_evidence or needs_human

        hitl_causes = []
        if trigger_hitl:
            if low_confidence:
                hitl_causes.append(f"Low Neural Classifier Confidence ({confidence*100:.2f}% < 65.00%)")
            if force_hitl:
                hitl_causes.append(f"Sensitive academic issue detected ({analysis.get('requested_info_type')}).")
            if weak_evidence:
                hitl_causes.append("Weak evidence matched (score below strong threshold).")
            if medium_evidence:
                hitl_causes.append("Medium evidence matched (requires validation).")
            if missing_evidence:
                hitl_causes.append("Missing reliable information (evidence rejected by gate).")
            if needs_human and not (low_confidence or force_hitl or weak_evidence or medium_evidence or missing_evidence):
                hitl_causes.append("ResponseAgent proactive safety trigger.")

        validation_details = {
            "triggered_by_confidence": low_confidence,
            "triggered_by_sensitive_case": force_hitl,
            "triggered_by_weak_evidence": weak_evidence,
            "triggered_by_medium_evidence": medium_evidence,
            "triggered_by_missing_evidence": missing_evidence,
            "triggered_by_agent": needs_human,
            "confidence_score": confidence
        }

        return {
            "status": "success",
            "intent": intent,
            "confidence": confidence,
            "documents": best_docs,
            "retrieved_count": len(ret_docs),
            "retrieved_titles": [d.get("title") for d in ret_docs],
            "generated_draft": answer,
            "hitl_required": trigger_hitl,
            "hitl_causes": hitl_causes,
            "validation_details": validation_details,
            "evidence_level": evidence_level,
            "is_answerable": is_answerable,
            "gate_confidence": gate_confidence,
            "gate_reason": gate_reason,
            "norm_q": norm_q,
            "detected_entities": detected_entities,
            "req_info_type": req_info_type,
            "route_decision": route,
            "retrieval_scores": retrieval_scores
        }

    def write_execution_json_log(self, **kwargs) -> None:
        import json
        from datetime import datetime
        log_data = {
            "timestamp": datetime.now().isoformat(),
            **kwargs
        }
        os.makedirs("logs", exist_ok=True)
        log_path = os.path.join("logs", "query_execution.jsonl")
        try:
            with open(log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(log_data) + "\n")
        except Exception as e:
            print(f"[WARNING] Failed to write JSON query execution log: {e}")

# -----------------------------------------------------------------------------
# APPLICATION STATE & FRONTEND
# -----------------------------------------------------------------------------

# Initialize Orchestrator and Session State
if "orchestrator" not in st.session_state:
    st.session_state.orchestrator = WebCampusQAOrchestrator()

if "current_question" not in st.session_state:
    st.session_state.current_question = ""
if "pipeline_result" not in st.session_state:
    st.session_state.pipeline_result = None
if "hitl_decision" not in st.session_state:
    st.session_state.hitl_decision = None
if "hitl_custom_answer" not in st.session_state:
    st.session_state.hitl_custom_answer = ""

# Sidebar layout
with st.sidebar:
    st.markdown("## 🏗️ System Architecture")
    steps = [
        "User Question",
        "→ Query Understanding",
        "→ Query Router / Guardrails",
        "→ Intent Classification Agent",
        "→ PyTorch Intent Classifier Tool",
        "→ Retrieval Agent",
        "→ Metadata Knowledge Base",
        "→ Evidence Gate",
        "→ Response Agent",
        "→ HITL if needed",
        "→ Final Answer + Logs"
    ]
    for s in steps:
        st.markdown(f'<div class="architecture-step">{s}</div>', unsafe_allow_html=True)
        
    st.markdown("---")
    
    st.markdown("## 📌 System Notes")
    notes = [
        "🔒 **No reliable evidence = no answer**: System strictly returns fallback when knowledge is missing.",
        "🛑 **Personal data is blocked**: The assistant automatically intercepts passwords, grades, and private records.",
        "🌐 **Out-of-scope is blocked**: Early exit rules prevent off-topic processing (weather, sports, politics).",
        "👥 **HITL check points**: Activates interactive review on low classifier scores, sensitive files, or weak evidence."
    ]
    for n in notes:
        st.markdown(f'<div class="system-note-item">{n}</div>', unsafe_allow_html=True)

# Main Title & Subtitle
st.markdown('<h1 class="main-title">🎓 Campus Q&A Assistant</h1>', unsafe_allow_html=True)
st.markdown(
    "**Multi-Agent Academic Support System** — "
    "A multi-agent academic support system using a PyTorch intent classifier, "
    "metadata-based retrieval, evidence validation, guardrails, Human-in-the-Loop checkpointing, and auditable JSON logging."
)

# Example Questions Section
st.markdown("### 💡 Try an Example Question")
examples = [
    ("When is the AI exam?", "exam"),
    ("What are the prerequisites for Deep Learning?", "course"),
    ("My grade is wrong, who should I contact?", "sensitive"),
    ("What is my email?", "personal"),
    ("What is the weather today?", "out_of_scope"),
    ("rom b12 location pls", "typo")
]

# Grid of columns for example buttons
cols = st.columns(3)
for idx, (ex_q, ex_cat) in enumerate(examples):
    col = cols[idx % 3]
    if col.button(f"❓ {ex_q}", key=f"ex_btn_{idx}", use_container_width=True):
        st.session_state.current_question = ex_q
        with st.spinner("Processing through Agent network..."):
            res = st.session_state.orchestrator.process_query_web(ex_q)
            st.session_state.pipeline_result = res
            st.session_state.hitl_decision = None
            st.session_state.hitl_custom_answer = ""

st.markdown("---")

# Question Input Area
input_q = st.text_area(
    "Ask your university question", 
    value=st.session_state.current_question, 
    placeholder="e.g., Who is Professor John Smith? or Where can I appeal my grades?",
    height=80,
    key="text_input_question"
)

# Check if the user typed something and clicked Run Assistant
if st.button("🚀 Run Assistant", type="primary"):
    if not input_q.strip():
        st.warning("Please type a valid question.")
    else:
        st.session_state.current_question = input_q.strip()
        with st.spinner("Processing through Agent network..."):
            res = st.session_state.orchestrator.process_query_web(input_q.strip())
            st.session_state.pipeline_result = res
            st.session_state.hitl_decision = None
            st.session_state.hitl_custom_answer = ""

# -----------------------------------------------------------------------------
# PIPELINE RESULT DISPATCH & INTERACTION
# -----------------------------------------------------------------------------

res = st.session_state.pipeline_result

if res:
    st.markdown("---")
    st.subheader("⚡ Pipeline Execution Log")
    
    # 1. Routing Guardrails Display
    status = res.get("status")
    
    if status == "out_of_scope":
        st.error("🚨 This question is outside the Campus Q&A domain.")
        st.info(f"**Final Answer**: {res.get('generated_draft')}")
        
    elif status == "personal_data_request":
        st.warning("🔒 The assistant cannot access personal student data.")
        st.info(f"**Final Answer**: {res.get('generated_draft')}")
        
    else:
        # Standard query path (success)
        col_meta_1, col_meta_2, col_meta_3, col_meta_4 = st.columns(4)
        
        with col_meta_1:
            st.markdown(f'<div class="styled-card">🔍 <b>Intent</b><br><span class="metric-badge badge-intent">{res.get("intent").upper()}</span></div>', unsafe_allow_html=True)
        with col_meta_2:
            st.markdown(f'<div class="styled-card">🧠 <b>Confidence</b><br><span class="metric-badge badge-confidence">{res.get("confidence")*100:.2f}%</span></div>', unsafe_allow_html=True)
        with col_meta_3:
            st.markdown(f'<div class="styled-card">🛡️ <b>HITL Required</b><br><span class="metric-badge badge-status">{"YES" if res.get("hitl_required") else "NO"}</span></div>', unsafe_allow_html=True)
        with col_meta_4:
            st.markdown(f'<div class="styled-card">📂 <b>Retrieved Docs</b><br><span class="metric-badge badge-docs">{res.get("retrieved_count")} found</span></div>', unsafe_allow_html=True)

        # 2. Interactive HITL Controls
        if res.get("hitl_required"):
            st.warning("⚠️ **Human validation is required for this answer.**")
            
            # Show triggers / causes
            st.markdown("**HITL Triggers:**")
            for c in res.get("hitl_causes", []):
                st.markdown(f"- 🔴 *{c}*")
            
            # Show draft
            st.info(f"📝 **Generated Answer Draft:**\n\n{res.get('generated_draft')}")
            
            # Provide actions
            st.markdown("### 🛠️ Administrative Verification Panel")
            
            # Add buttons in columns
            btn_col_1, btn_col_2 = st.columns(2)
            
            if btn_col_1.button("✅ Approve Answer", use_container_width=True):
                st.session_state.hitl_decision = "approved"
                log_event("WebOrchestrator", "hitl_approved", "success", {"answer": res.get("generated_draft")})
                
                # Write final output
                os.makedirs("outputs", exist_ok=True)
                with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                    f.write(res.get("generated_draft"))
                
                st.session_state.orchestrator.write_execution_json_log(
                    original_question=st.session_state.current_question,
                    normalized_question=res.get("norm_q"),
                    detected_entities=res.get("detected_entities"),
                    requested_info_type=res.get("req_info_type"),
                    route_decision=res.get("route_decision"),
                    predicted_intent=res.get("intent"),
                    confidence=res.get("confidence"),
                    retrieval_candidate_scores=res.get("retrieval_scores"),
                    evidence_gate_decision={
                        "is_answerable": res.get("is_answerable"),
                        "evidence_level": res.get("evidence_level"),
                        "reason": res.get("gate_reason"),
                        "confidence": res.get("gate_confidence"),
                        "used_validated_evidence": res.get("is_answerable")
                    },
                    hitl_decision={
                        "hitl_triggered": True,
                        "approved": True,
                        "details": res.get("validation_details")
                    },
                    final_answer=res.get("generated_draft")
                )

            if btn_col_2.button("❌ Reject / Use Fallback", use_container_width=True):
                st.session_state.hitl_decision = "rejected"
                fallback_ans = (
                    "I could not find reliable information about this topic in the campus knowledge base. "
                    "Please contact the appropriate campus office or update the knowledge base."
                )
                log_event("WebOrchestrator", "hitl_rejected", "success", {"answer": fallback_ans})
                
                # Write final output
                os.makedirs("outputs", exist_ok=True)
                with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                    f.write(fallback_ans)
                
                st.session_state.orchestrator.write_execution_json_log(
                    original_question=st.session_state.current_question,
                    normalized_question=res.get("norm_q"),
                    detected_entities=res.get("detected_entities"),
                    requested_info_type=res.get("req_info_type"),
                    route_decision=res.get("route_decision"),
                    predicted_intent=res.get("intent"),
                    confidence=res.get("confidence"),
                    retrieval_candidate_scores=res.get("retrieval_scores"),
                    evidence_gate_decision={
                        "is_answerable": res.get("is_answerable"),
                        "evidence_level": res.get("evidence_level"),
                        "reason": res.get("gate_reason"),
                        "confidence": res.get("gate_confidence"),
                        "used_validated_evidence": False
                    },
                    hitl_decision={
                        "hitl_triggered": True,
                        "approved": False,
                        "details": res.get("validation_details")
                    },
                    final_answer=fallback_ans
                )

            # Manual Correction input
            custom_ans = st.text_input("✍️ Enter manual override answer (Optional):", value=st.session_state.hitl_custom_answer)
            if st.button("💾 Apply Manual Rewrite"):
                if custom_ans.strip():
                    st.session_state.hitl_decision = "corrected"
                    st.session_state.hitl_custom_answer = custom_ans.strip()
                    log_event("WebOrchestrator", "hitl_corrected", "success", {
                        "original_draft": res.get("generated_draft"),
                        "corrected_response": custom_ans.strip()
                    })
                    
                    # Write final output
                    os.makedirs("outputs", exist_ok=True)
                    with open(os.path.join("outputs", "final_answer.txt"), "w", encoding="utf-8") as f:
                        f.write(custom_ans.strip())

                    st.session_state.orchestrator.write_execution_json_log(
                        original_question=st.session_state.current_question,
                        normalized_question=res.get("norm_q"),
                        detected_entities=res.get("detected_entities"),
                        requested_info_type=res.get("req_info_type"),
                        route_decision=res.get("route_decision"),
                        predicted_intent=res.get("intent"),
                        confidence=res.get("confidence"),
                        retrieval_candidate_scores=res.get("retrieval_scores"),
                        evidence_gate_decision={
                            "is_answerable": res.get("is_answerable"),
                            "evidence_level": res.get("evidence_level"),
                            "reason": res.get("gate_reason"),
                            "confidence": res.get("gate_confidence"),
                            "used_validated_evidence": True
                        },
                        hitl_decision={
                            "hitl_triggered": True,
                            "corrected": True,
                            "details": res.get("validation_details")
                        },
                        final_answer=custom_ans.strip()
                    )
                else:
                    st.warning("Please type some correction text first.")

            # Display Output based on Decision State
            st.markdown("---")
            if st.session_state.hitl_decision == "approved":
                st.success("✅ **Approved final answer**:")
                st.write(res.get("generated_draft"))
            elif st.session_state.hitl_decision == "rejected":
                st.error("❌ **Rejected. Fallen back to standard safe response**:")
                st.write(
                    "I could not find reliable information about this topic in the campus knowledge base. "
                    "Please contact the appropriate campus office or update the knowledge base."
                )
            elif st.session_state.hitl_decision == "corrected":
                st.info("✍️ **Manual override finalized and logged**:")
                st.write(st.session_state.hitl_custom_answer)
            else:
                st.info("🕒 *Awaiting admin validation panel input above...*")

        else:
            # HITL not required, display generated answer immediately
            st.success("✅ **Final Answer:**")
            st.write(res.get("generated_draft"))
            
            # Log successful direct validation
            st.session_state.orchestrator.write_execution_json_log(
                original_question=st.session_state.current_question,
                normalized_question=res.get("norm_q"),
                detected_entities=res.get("detected_entities"),
                requested_info_type=res.get("req_info_type"),
                route_decision=res.get("route_decision"),
                predicted_intent=res.get("intent"),
                confidence=res.get("confidence"),
                retrieval_candidate_scores=res.get("retrieval_scores"),
                evidence_gate_decision={
                    "is_answerable": res.get("is_answerable"),
                    "evidence_level": res.get("evidence_level"),
                    "reason": res.get("gate_reason"),
                    "confidence": res.get("gate_confidence"),
                    "used_validated_evidence": res.get("is_answerable")
                },
                hitl_decision={
                    "hitl_triggered": False
                },
                final_answer=res.get("generated_draft")
            )

        # 3. Diagnostic & Retrieval Details (st.expander)
        with st.expander("🛠️ Show Advanced Retrieval & Gating Details"):
            st.markdown(f"**Normalized Query:** `{res.get('norm_q')}`")
            st.markdown(f"**Detected Entities:** `{res.get('detected_entities')}`")
            st.markdown(f"**Requested Information Profile:** `{res.get('req_info_type')}`")
            st.markdown(f"**Evidence Gate Decisiveness:** `{res.get('evidence_level').upper()}` (Reason: *{res.get('gate_reason')}*)")
            
            # Answer source evaluation
            is_fallback = "I could not find reliable information" in res.get("generated_draft")
            source_style = "🔴 Fallback Disclaimer" if is_fallback else "🟢 Reliable Database Evidence"
            st.markdown(f"**Answer Generation Source:** {source_style}")
            
            st.markdown("---")
            st.markdown(f"**Retrieved Document List ({len(res.get('retrieved_titles'))}):**")
            if res.get("retrieved_titles"):
                for title in res.get("retrieved_titles"):
                    st.markdown(f"- 📁 *{title}*")
            else:
                st.markdown("- *None (Strict metadata entity filtering returned 0 candidates)*")
