import streamlit as st
from langgraph_tool_backend import chatbot, retrieve_all_threads
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage
import uuid

# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="LangGraph AI Assistant",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>

.block-container{
    padding-top:2rem;
    padding-bottom:1rem;
    max-width: 900px;
}

.main-title{
    font-size:42px;
    font-weight:800;
    text-align:center;
    background: linear-gradient(90deg,#4F46E5,#06B6D4);
    -webkit-background-clip:text;
    -webkit-text-fill-color:transparent;
    margin-bottom:0px;
}

.sub-title{
    text-align:center;
    color:gray;
    margin-top:-10px;
    margin-bottom:30px;
}

section[data-testid="stSidebar"]{
    border-right:1px solid #e5e7eb;
}

div[data-testid="stChatInput"]{
    padding-top:15px;
}

</style>
""", unsafe_allow_html=True)


# ---------------- HELPERS ---------------- #

def generate_thread_id():
    return uuid.uuid4()


def add_thread(thread_id):
    if thread_id not in st.session_state["chat_threads"]:
        st.session_state["chat_threads"].append(thread_id)


def reset_chat():
    thread_id = generate_thread_id()
    st.session_state["thread_id"] = thread_id
    add_thread(thread_id)
    st.session_state["message_history"] = []


def load_conversation(thread_id):
    state = chatbot.get_state(
        config={"configurable": {"thread_id": thread_id}}
    )
    return state.values.get("messages", [])


# ---------------- SESSION STATE ---------------- #

if "message_history" not in st.session_state:
    st.session_state["message_history"] = []

if "thread_id" not in st.session_state:
    st.session_state["thread_id"] = generate_thread_id()

if "chat_threads" not in st.session_state:
    st.session_state["chat_threads"] = retrieve_all_threads()

add_thread(st.session_state["thread_id"])


# ---------------- SIDEBAR ---------------- #

st.sidebar.title("🤖 LangGraph AI")
st.sidebar.caption("Powered by Gemini + LangGraph")

if st.sidebar.button("➕ New Chat", use_container_width=True):
    reset_chat()

st.sidebar.markdown("---")
st.sidebar.markdown("## 💬 Conversations")

threads = st.session_state["chat_threads"][::-1]

for index, thread_id in enumerate(threads):

    thread_name = f"💬 Chat {len(threads)-index}"

    if st.sidebar.button(
        thread_name,
        key=str(thread_id),
        use_container_width=True,
    ):
        st.session_state["thread_id"] = thread_id

        messages = load_conversation(thread_id)

        temp_messages = []

        for msg in messages:

            if isinstance(msg, HumanMessage):
                role = "user"

            elif isinstance(msg, AIMessage):
                role = "assistant"

            else:
                continue

            temp_messages.append(
                {
                    "role": role,
                    "content": msg.content,
                }
            )

        st.session_state["message_history"] = temp_messages


# ---------------- HEADER ---------------- #

st.markdown(
    '<div class="main-title">🤖 LangGraph AI Assistant</div>',
    unsafe_allow_html=True,
)

st.markdown(
    '<div class="sub-title">Powered by Google Gemini • LangGraph • Streamlit</div>',
    unsafe_allow_html=True,
)


# ---------------- EMPTY SCREEN ---------------- #

if len(st.session_state["message_history"]) == 0:

    st.info(
        """
### 👋 Welcome!

Ask me anything.

I can help you with:

- 🌐 Web Search
- 📈 Live Stock Prices
- 🧮 Calculations
- 💻 Programming
- 📚 General Knowledge

Start by typing your question below.
"""
    )


# ---------------- CHAT HISTORY ---------------- #

for message in st.session_state["message_history"]:

    with st.chat_message(message["role"]):
        st.markdown(message["content"])


# ---------------- INPUT ---------------- #

user_input = st.chat_input("💬 Ask me anything...")

if user_input:

    st.session_state["message_history"].append(
        {
            "role": "user",
            "content": user_input,
        }
    )

    with st.chat_message("user"):
        st.markdown(user_input)

    CONFIG = {
        "configurable": {
            "thread_id": st.session_state["thread_id"]
        },
        "metadata": {
            "thread_id": st.session_state["thread_id"]
        },
        "run_name": "chat_turn",
    }

    with st.chat_message("assistant"):

        status_holder = {
            "box": None
        }

        def ai_only_stream():

            for message_chunk, metadata in chatbot.stream(
                {"messages": [HumanMessage(content=user_input)]},
                config=CONFIG,
                stream_mode="messages",
            ):

                if isinstance(message_chunk, ToolMessage):

                    tool_name = getattr(
                        message_chunk,
                        "name",
                        "tool",
                    )

                    if status_holder["box"] is None:

                        status_holder["box"] = st.status(
                            f"🔧 Using `{tool_name}`...",
                            expanded=True,
                        )

                    else:

                        status_holder["box"].update(
                            label=f"🔧 Using `{tool_name}`...",
                            state="running",
                            expanded=True,
                        )

                if isinstance(message_chunk, AIMessage):
                    yield message_chunk.content

        ai_message = st.write_stream(ai_only_stream())

        if status_holder["box"] is not None:

            status_holder["box"].update(
                label="✅ Tool finished",
                state="complete",
                expanded=False,
            )

    st.session_state["message_history"].append(
        {
            "role": "assistant",
            "content": ai_message,
        }
    )