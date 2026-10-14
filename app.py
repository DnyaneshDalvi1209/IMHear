import os
import sys
from pathlib import Path
import tempfile
import streamlit as st

# Ensure project root is in python path
BASE_DIR = Path(__file__).resolve().parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

import config
from pipeline.conversation import ConversationPipeline
from memory.database import DatabaseManager
from memory.search import MemorySearchEngine
from memory.models import SearchFilter

# Page configuration
st.set_page_config(
    page_title="IMHear | Cognitive Memory Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
    <style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #4A90E2;
        margin-bottom: 0px;
    }
    .sub-header {
        font-size: 1.0rem;
        color: #888888;
        margin-bottom: 20px;
    }
    .metric-box {
        background-color: #1E1E2F;
        border-radius: 8px;
        padding: 15px;
        border: 1px solid #2E2E42;
    }
    .badge-category {
        background-color: #2D3748;
        color: #63B3ED;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .badge-importance {
        background-color: #742A2A;
        color: #FEB2B2;
        padding: 4px 10px;
        border-radius: 12px;
        font-size: 0.85rem;
        font-weight: 600;
    }
    .speaker-label {
        font-weight: bold;
        color: #3182CE;
    }
    </style>
""", unsafe_allow_html=True)

# Singletons initialization
@st.cache_resource
def get_database_manager():
    return DatabaseManager()

@st.cache_resource
def get_pipeline():
    return ConversationPipeline(db_manager=get_database_manager())

db_manager = get_database_manager()
search_engine = MemorySearchEngine(db_manager)

# Sidebar Information & Privacy Status
with st.sidebar:
    st.image("https://img.icons8.com/isometric/100/brain.png", width=64)
    st.markdown("## **IMHear Assistant**")
    st.caption("Privacy-First Cognitive Memory System")
    st.divider()

    st.markdown("### ⚙️ Fixed Engine Specs")
    st.markdown(f"- **STT Model:** `Faster-Whisper (Large-v3)`")
    st.markdown(f"- **LLM Engine:** `{config.OLLAMA_MODEL}` (Local)")
    st.markdown(f"- **Diarization:** Pyannote 3.1")
    
    st.divider()
    st.markdown("### 🔒 Privacy Status")
    st.success("100% Local Inference Active")
    st.info("Zero Cloud Transmission")

# Header
st.markdown('<div class="main-header">IMHear: Wearable Cognitive Memory Assistant</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Local Speech Recognition • Diarization • LLM Conversation Analysis • Structured Memory</div>', unsafe_allow_html=True)

# Main Navigation Tabs
tab_process, tab_explore, tab_search, tab_benchmark = st.tabs([
    "🎙️ Process Audio",
    "📚 Memory Explorer",
    "🔍 Search & Filter",
    "📊 Hardware Diagnostics"
])

# -----------------------------------------------------------------------------
# TAB 1: PROCESS AUDIO
# -----------------------------------------------------------------------------
with tab_process:
    st.markdown("### Upload Conversation Recording")
    uploaded_file = st.file_uploader(
        "Choose an audio file (WAV, MP3, M4A, FLAC)",
        type=["wav", "mp3", "m4a", "flac"]
    )

    if uploaded_file is not None:
        st.audio(uploaded_file, format=uploaded_file.type)
        
        col_btn, col_opt = st.columns([1, 3])
        with col_btn:
            process_btn = st.button("🚀 Process Memory", type="primary", use_container_width=True)

        if process_btn:
            with st.spinner("Processing conversation with Whisper Large (STT -> Diarization -> LLM Analysis)..."):
                # Save uploaded file to temp file
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(uploaded_file.name).suffix) as tmp_file:
                    tmp_file.write(uploaded_file.getbuffer())
                    temp_audio_path = tmp_file.name

                try:
                    pipeline = get_pipeline()
                    pipeline.stt_engine.model_size = config.WHISPER_MODEL

                    result = pipeline.process_conversation(temp_audio_path, save_to_db=True)
                    st.session_state["last_result"] = result
                    st.success("✅ Conversation memory successfully processed and stored!")

                except Exception as e:
                    st.error(f"❌ Error during processing: {e}")
                finally:
                    if os.path.exists(temp_audio_path):
                        try:
                            os.unlink(temp_audio_path)
                        except Exception:
                            pass

    # Display Last Processed Result
    if "last_result" in st.session_state:
        res = st.session_state["last_result"]
        mem = res["memory_record"]
        metrics = res["metrics"]

        st.divider()
        st.markdown("## 🧠 Extracted Structured Memory")

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Category", mem.category)
        with col2:
            st.metric("Audio Duration", f"{mem.duration:.1f}s")
        with col3:
            st.metric("Pipeline RTF", f"{metrics['real_time_factor']}x")

        st.markdown("#### Summary")
        st.info(mem.summary)

        col_left, col_right = st.columns(2)

        with col_left:
            st.markdown("#### 📋 Extracted Tasks")
            if mem.tasks:
                for t in mem.tasks:
                    completed_icon = "✅" if t.completed else "📌"
                    person_str = f" ({t.person})" if t.person else ""
                    deadline_str = f" - *Due: {t.deadline}*" if t.deadline else ""
                    st.markdown(f"- {completed_icon} **{t.task}**{person_str}{deadline_str}")
            else:
                st.caption("No actionable tasks detected.")

            st.markdown("#### 🎯 Decisions Made")
            if mem.decisions:
                for d in mem.decisions:
                    st.markdown(f"- 💡 {d}")
            else:
                st.caption("No explicit decisions detected.")

        with col_right:
            st.markdown("#### 👥 People Mentioned")
            if mem.people:
                st.write(", ".join([f"`{p}`" for p in mem.people]))
            else:
                st.caption("None")

            st.markdown("#### ⏰ Deadlines Identified")
            if mem.deadlines:
                for dl in mem.deadlines:
                    st.markdown(f"- ⏳ {dl}")
            else:
                st.caption("None")

        st.divider()
        st.markdown("#### 🗣️ Speaker-Labelled Transcript")
        if res.get("diarization_failed"):
            st.warning("⚠️ Note: Speaker diarization fell back to default label.")

        for u in mem.utterances:
            st.markdown(f"**[{u.start_time:.1f}s - {u.end_time:.1f}s] {u.speaker}:** {u.text}")

# -----------------------------------------------------------------------------
# TAB 2: MEMORY EXPLORER
# -----------------------------------------------------------------------------
with tab_explore:
    st.markdown("### 📚 Stored Cognitive Memories")
    memories = db_manager.get_all_memories(limit=50)

    if not memories:
        st.info("No memories stored yet. Upload and process a conversation in the 'Process Audio' tab.")
    else:
        for m in memories:
            with st.expander(f"📌 Memory #{m.id} | {m.category} | {m.timestamp}"):
                st.markdown(f"**Summary:** {m.summary}")
                st.caption(f"Duration: {m.duration}s | Created: {m.created_at}")

                if m.tasks:
                    st.markdown("**Tasks:**")
                    for t in m.tasks:
                        checked = st.checkbox(f"{t.task} (Person: {t.person or 'N/A'}, Deadline: {t.deadline or 'N/A'})", value=t.completed, key=f"t_{t.id}")
                        if checked != t.completed and t.id:
                            db_manager.toggle_task_completion(t.id, checked)

                if m.decisions:
                    st.markdown(f"**Decisions:** {', '.join(m.decisions)}")

                st.divider()
                st.markdown("**Transcript:**")
                for u in m.utterances:
                    st.text(f"{u.speaker} ({u.start_time:.1f}s - {u.end_time:.1f}s): {u.text}")

                if st.button(f"🗑️ Delete Memory #{m.id}", key=f"del_{m.id}"):
                    db_manager.delete_memory(m.id)
                    st.rerun()

# -----------------------------------------------------------------------------
# TAB 3: SEARCH & FILTER
# -----------------------------------------------------------------------------
with tab_search:
    st.markdown("### 🔍 Search Stored Memories")
    
    col_q, col_cat = st.columns([3, 1])
    with col_q:
        search_query = st.text_input("Search Keyword", placeholder="e.g. rover, simulation, report, meeting")
    with col_cat:
        category_filter = st.selectbox("Category Filter", ["All"] + config.MEMORY_CATEGORIES)

    if st.button("Search", type="primary"):
        s_filter = SearchFilter(
            query=search_query if search_query.strip() else None,
            category=category_filter if category_filter != "All" else None
        )
        st.session_state["search_results"] = search_engine.search(s_filter)

    if "search_results" in st.session_state:
        search_results = st.session_state["search_results"]
        st.markdown(f"**Found {len(search_results)} matching memories:**")
        
        if not search_results:
            st.info("No matching conversations found.")
        else:
            for m in search_results:
                with st.expander(f"💬 Memory #{m.id}: {m.summary} | Category: {m.category} | {m.timestamp}", expanded=False):
                    st.markdown("#### Summary")
                    st.info(m.summary)
                    st.caption(f"Duration: {m.duration:.1f}s | Date: {m.timestamp}")

                    col_s_left, col_s_right = st.columns(2)
                    with col_s_left:
                        st.markdown("#### 📋 Tasks")
                        if m.tasks:
                            for t in m.tasks:
                                checked = st.checkbox(
                                    f"{t.task} (Person: {t.person or 'N/A'}, Deadline: {t.deadline or 'N/A'})",
                                    value=t.completed,
                                    key=f"st_{m.id}_{t.id}"
                                )
                                if checked != t.completed and t.id:
                                    db_manager.toggle_task_completion(t.id, checked)
                        else:
                            st.caption("No tasks")

                        st.markdown("#### 🎯 Decisions")
                        if m.decisions:
                            for d in m.decisions:
                                st.markdown(f"- 💡 {d}")
                        else:
                            st.caption("No decisions")

                    with col_s_right:
                        st.markdown("#### 👥 People")
                        st.write(", ".join([f"`{p}`" for p in m.people]) if m.people else "None")

                        st.markdown("#### ⏰ Deadlines")
                        st.write(", ".join([f"`{dl}`" for dl in m.deadlines]) if m.deadlines else "None")

                    st.divider()
                    st.markdown("#### 🗣️ Full Speaker-Labelled Conversation Transcript")
                    for u in m.utterances:
                        st.markdown(f"**[{u.start_time:.1f}s - {u.end_time:.1f}s] {u.speaker}:** {u.text}")

# -----------------------------------------------------------------------------
# TAB 4: HARDWARE DIAGNOSTICS & BENCHMARKING
# -----------------------------------------------------------------------------
with tab_benchmark:
    st.markdown("### 📊 Hardware & Resource Diagnostics")
    st.caption("Real-time telemetry and benchmark metrics for edge hardware evaluation.")

    if "last_result" in st.session_state and "metrics" in st.session_state["last_result"]:
        metrics = st.session_state["last_result"]["metrics"]

        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Pipeline Latency", f"{metrics['total_pipeline_time_seconds']}s")
        with col2:
            st.metric("Audio Duration", f"{metrics['audio_duration_seconds']}s")
        with col3:
            st.metric("Real-Time Factor (RTF)", f"{metrics['real_time_factor']}x")

        st.markdown("#### Latency Breakdown by Stage")
        step_times = metrics.get("step_times_seconds", {})
        st.bar_chart(step_times)

        st.markdown("#### Hardware Memory Allocation")
        col_m1, col_m2 = st.columns(2)
        with col_m1:
            st.metric("System RAM Used", f"{metrics['ram_used_mb']} MB / {metrics['ram_total_mb']} MB")
        with col_m2:
            st.metric("Peak GPU VRAM Allocated", f"{metrics['vram_peak_allocated_mb']} MB" if metrics['cuda_available'] else "N/A (CPU Mode)")
    else:
        st.info("Run a conversation processing pipeline in Tab 1 to generate benchmark profile telemetry.")
