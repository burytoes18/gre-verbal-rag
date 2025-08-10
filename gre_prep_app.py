import streamlit as st
import os
import time
import re  # ONLY FIX: Added missing import
from typing import Optional
from tc_solver import GRETCSolver

# Modern CSS styling
st.markdown("""
""", unsafe_allow_html=True)

def rules_and_pivots_panel():
    if "open_rule" not in st.session_state:
        st.session_state.open_rule = ""

    rules = [
        ("Rule 1: 6-Step TC Solving Process", """
**Step 1:** Read sentence without looking at choices
**Step 2:** Spot the *clue* (key descriptive words)
**Step 3:** Identify the *pivot* (relationship indicator)
**Step 4:** Target meaning and tone required
**Step 5:** Write rough fill-in prediction
**Step 6:** Apply systematic POE elimination"""),
        ("Rule 2: Idea Chunks & Polarity", """
Break text into logical **idea chunks** with polarity (+/-).
Apply pivot multiplication: opposite pivots flip polarity.
Same direction pivots maintain polarity."""), 
        ("Rule 3: Time Contrasts", """
Identify temporal shift signals comparing different periods.
Look for: early vs recent, past vs present, then vs now.
Use time markers to guide answer selection."""), 
        ("All Pivot Words - COMPREHENSIVE LIST", """
**Contrast/Opposition:** although, though, even though, while, whereas, despite, in spite of, however, nevertheless, nonetheless, yet, but, still, rather, instead, on the contrary, conversely, alternatively, in contrast, unlike, different from, opposed to, contrary to, paradox, paradoxical, ironic, ironically, surprising, surprisingly, unexpected, unexpectedly, unfortunately, regrettably, sadly, disappointingly

**Support/Continuation:** because, since, as, for, due to, owing to, given that, therefore, thus, hence, consequently, as a result, accordingly, so, then, indeed, in fact, actually, certainly, clearly, obviously, evidently, undoubtedly, surely, definitely, absolutely, furthermore, moreover, additionally, also, likewise, similarly, in the same way, equally, correspondingly

**Time/Sequence:** before, after, previously, formerly, initially, originally, subsequently, later, eventually, finally, ultimately, recently, nowadays, currently, presently, once, formerly, traditionally, historically, in the past, until now, so far, hitherto

**Degree/Intensity:** extremely, highly, very, quite, rather, somewhat, slightly, barely, hardly, scarcely, almost, nearly, virtually, essentially, particularly, especially, notably, remarkably, exceptionally, uncommonly, unusually, extraordinarily, unprecedented

**Cause/Effect:** leads to, results in, causes, produces, generates, creates, brings about, gives rise to, stems from, derives from, originates from, is due to, is caused by, is the result of, follows from

**Condition/Possibility:** if, unless, provided that, assuming that, suppose, whether, possibly, perhaps, maybe, might, could, would, should, potentially, conceivably, presumably, apparently, seemingly""")
    ]

    for rule_title, rule_content in rules:
        with st.expander(rule_title, expanded=(st.session_state.open_rule == rule_title)):
            st.markdown(rule_content)
            if st.button(f"🔖 Pin {rule_title}", key=f"pin_{rule_title}"):
                st.session_state.open_rule = rule_title if st.session_state.open_rule != rule_title else ""

def solve_panel():
    st.header("🎯 GRE Text Completion Solver")
    
    # Default question
    default_question = """The wayfarer, with no companion but his staff, paused to exchange a word with the innkeeper so that the sense of (i) ____________ might not utterly overwhelm him before he could reach the first house in the valley.

A. rancor
B. fatigue
C. seclusion
D. camaraderie
E. companionship"""

    question = st.text_area(
        "📝 Enter your GRE Text Completion question:",
        value=default_question,
        height=150,
        help="Supports multiple formats: (A), A., A), A:, A], A-, or any other choice format"
    )

    # Mode selection with better descriptions
    mode = st.radio(
        "🧠 Processing Mode:",
        ["auto", "rule", "llm"],
        format_func=lambda x: {
            "auto": "🔄 Auto (Smart Routing - Rule-based for simple, LLM for complex)",
            "rule": "⚡ Rule-Based Only (Fast, Pattern-based)",
            "llm": "🤖 LLM Only (Advanced AI Analysis)"
        }[x],
        help="Auto mode intelligently routes based on question complexity"
    )

    if st.button("🚀 Solve Question", type="primary"):
        if not question.strip():
            st.warning("Please enter a question to solve.")
            return

        # Check if question has choice structure
        if not has_multiple_choice_structure(question):
            st.warning("⚠️ This doesn't appear to be a multiple choice question. Please include answer choices in any format: (A), A., A), etc.")
            return

        # Initialize solver
        api_key = get_api_key()
        solver = GRETCSolver(api_key=api_key)

        # Show complexity analysis
        complexity_info = assess_question_complexity(question)
        
        with st.expander("🧠 Question Complexity Analysis", expanded=True):
            col1, col2 = st.columns([1, 1])
            
            with col1:
                if complexity_info['is_complex']:
                    st.error(f"**Complex Question** (Score: {complexity_info['score']}/{complexity_info['threshold']}+)")
                    st.info("Recommended: LLM processing")
                else:
                    st.success(f"**Standard Question** (Score: {complexity_info['score']}/{complexity_info['threshold']})")
                    st.info("Recommended: Rule-based processing")
            
            with col2:
                st.write("**Complexity Factors:**")
                for reason in complexity_info['reasons']:
                    st.write(f"• {reason}")

        with st.spinner("🔍 Analyzing question..."):
            try:
                result = solver.solve(question, mode=mode)
                
                if result.get("final_choice") == "error":
                    st.error(result.get("answer", "Unknown error occurred"))
                    return

                # Display results
                st.success("✅ Analysis Complete!")
                
                # Show final answer prominently
                if result.get("final_choice"):
                    st.subheader("🎯 Final Answer")
                    final_choice = result["final_choice"]
                    if isinstance(final_choice, dict):
                        for blank, choice in final_choice.items():
                            st.success(f"**Blank {blank}: {choice}**")
                    else:
                        st.success(f"**{final_choice}**")

                # Show detailed analysis
                if result.get("answer"):
                    with st.expander("📖 Detailed Analysis", expanded=True):
                        st.write(result["answer"])

                # Show metadata with FIXED font sizes
                col1, col2, col3 = st.columns(3)

                with col1:
                    method_val = result.get("method", "unknown").title()
                    st.markdown(f"**Method:** `{method_val}`")  # Fixed font size

                with col2:
                    time_val = result.get('elapsed', 0)
                    st.markdown(f"**Time:** `{time_val:.2f}s`")  # Fixed font size

                with col3:
                    framework = result.get("detected_framework", "Unknown")
                    # Truncate long framework names for readability
                    if len(framework) > 20:
                        framework_display = framework[:17] + "..."
                    else:
                        framework_display = framework
                    st.markdown(f"**Framework:** `{framework_display}`")  # Fixed font size with truncation

            except Exception as e:
                st.error(f"❌ Error during processing: {str(e)}")
                st.write("Please check your question format and try again.")

def has_multiple_choice_structure(question: str) -> bool:
    """Enhanced detection for ANY choice format"""
    if not question:
        return False
    
    # Count potential choice indicators
    choice_patterns = [
        r'\([A-E]\)',                    # (A) format
        r'(^|\n)\s*[A-E][\.\)]\s',      # A. or A) format
        r'(^|\n)\s*[A-E]:\s',           # A: format
        r'(^|\n)\s*[A-E]\]\s',          # A] format
        r'(^|\n)\s*[A-E]-\s',           # A- format
        r'(^|\n)\s*[A-E]\s+[a-zA-Z]',   # A followed by space and letter
    ]
    
    total_indicators = 0
    for pattern in choice_patterns:
        matches = len(re.findall(pattern, question, re.MULTILINE))
        total_indicators += matches
    
    return total_indicators >= 3

def assess_question_complexity(question: str) -> dict:
    """Enhanced complexity assessment"""
    complexity_score = 0
    reasons = []
    
    # Length complexity
    char_count = len(question)
    if char_count > 300:
        complexity_score += 3
        reasons.append(f"Very long question ({char_count} chars)")
    elif char_count > 200:
        complexity_score += 2
        reasons.append(f"Long question ({char_count} chars)")
    
    # Multiple blanks
    blank_patterns = [
        r'_{3,}',
        r'\bblank\s*\([ivxl]+\)',
        r'\bblank\s*\(\d+\)',
    ]
    
    total_blanks = 0
    for pattern in blank_patterns:
        blanks = len(re.findall(pattern, question, re.I))
        total_blanks += blanks
    
    if total_blanks > 1:
        complexity_score += 2
        reasons.append(f"Multiple blanks ({total_blanks})")
    
    # Advanced vocabulary (expanded)
    advanced_vocab = [
        "paradox", "paradoxical", "ironic", "ironically", "unprecedented",
        "dichotom", "juxtapos", "ambiguous", "nuanced", "multifaceted",
        "convoluted", "labyrinthine", "byzantine", "dialectical",
        "esoteric", "arcane", "enigmatic", "cryptic", "abstruse", 
        "recondite", "inscrutable", "ineffable", "quintessential",
        "synthesis", "antithesis", "oxymoron", "synecdoche", "metonym",
        "allegory", "metaphorical", "analogous", "paradigmatic",
        "anachronistic", "incongruous", "idiosyncratic", "ubiquitous",
        "ephemeral", "immutable", "inexorable", "intractable"
    ]
    
    found_advanced = [word for word in advanced_vocab 
                     if word in question.lower()]
    if found_advanced:
        complexity_score += len(found_advanced)
        reasons.append(f"Advanced vocabulary: {', '.join(found_advanced[:3])}{'...' if len(found_advanced) > 3 else ''}")
    
    # Sentence structure
    if question.count(';') >= 2:
        complexity_score += 2
        reasons.append("Complex punctuation")
    
    if question.count(',') >= 6:
        complexity_score += 1
        reasons.append("Many clauses")
    
    # Determine complexity
    is_complex = complexity_score >= 4
    
    return {
        "is_complex": is_complex,
        "score": complexity_score,
        "reasons": reasons,
        "threshold": 4
    }

def get_api_key() -> Optional[str]:
    """Get API key from secrets or environment"""
    try:
        if 'openai_api_key' in st.secrets:
            return st.secrets['openai_api_key']
        else:
            return os.getenv('OPENAI_API_KEY')
    except:
        return os.getenv('OPENAI_API_KEY')

def main():
    st.set_page_config(
        page_title="GRE Text Completion Solver",
        page_icon="🎯",
        layout="wide",
        initial_sidebar_state="expanded"
    )

    st.title("🎯 GRE Text Completion Solver")
    st.markdown("*Hybrid RAG System: Rule-based Heuristics + LLM Intelligence*")

    # Sidebar
    with st.sidebar:
        st.header("📚 GRE Strategy Reference")
        rules_and_pivots_panel()
        
        # API Status
        st.header("🔧 System Status")
        api_key = get_api_key()
        if api_key:
            st.success("✅ OpenAI API Available")
        else:
            st.warning("⚠️ OpenAI API Not Found")
            with st.expander("Setup Instructions"):
                st.code("""
# .streamlit/secrets.toml
openai_api_key = "your-key-here"
                """)

    # Main content
    solve_panel()

if __name__ == "__main__":
    main()
