"""Personal Chef - Streamlit interface.

Run from the repository root:
    uv run streamlit run introduction-course01/app.py
"""

import uuid

import streamlit as st

from chef_agent import MODEL_NAME, ask_chef, build_agent, get_memory

st.set_page_config(page_title="Personal Chef", page_icon="🍳", layout="wide")


@st.cache_resource
def get_agent():
    """Build the agent once. The InMemorySaver inside it keeps every thread's
    memory while the Streamlit server is running."""
    return build_agent()


agent = get_agent()

# Session values survive Streamlit reruns (each click reruns the script).
if "thread_id" not in st.session_state:
    st.session_state.thread_id = str(uuid.uuid4())
    st.session_state.history = []  # what we show in the chat: (role, text, images)
if "uploader_key" not in st.session_state:
    st.session_state.uploader_key = 0

# --------------------------------------------------------------------------- #
# Sidebar: memory (custom state) and controls
# --------------------------------------------------------------------------- #
with st.sidebar:
    st.header("🧠 Chef memory")
    memory = get_memory(agent, st.session_state.thread_id)

    st.subheader("Ingredients")
    if memory["ingredients"]:
        st.write(", ".join(memory["ingredients"]))
    else:
        st.caption("Nothing yet. Upload a fridge photo!")

    st.subheader("Dietary preferences")
    if memory["dietary_preferences"]:
        st.write(", ".join(memory["dietary_preferences"]))
    else:
        st.caption("None saved.")

    st.divider()
    if st.button("🆕 New conversation", use_container_width=True):
        st.session_state.thread_id = str(uuid.uuid4())
        st.session_state.history = []
        st.rerun()
    st.caption(f"Model: `{MODEL_NAME}`")
    st.caption(f"Thread: `{st.session_state.thread_id[:8]}`")

# --------------------------------------------------------------------------- #
# Main area: chat
# --------------------------------------------------------------------------- #
st.title("🍳 Personal Chef")
st.write(
    "Send a photo of your fridge or your ingredients, and ask for a recipe. "
    "You can also tell me about your diet or allergies."
)

for role, text, images in st.session_state.history:
    with st.chat_message(role):
        for data in images:
            st.image(data, width=300)
        st.markdown(text)

uploaded = st.file_uploader(
    "📷 Attach images (optional)",
    type=["png", "jpg", "jpeg", "webp", "gif"],
    accept_multiple_files=True,
    key=f"uploader_{st.session_state.uploader_key}",
)

prompt = st.chat_input("What would you like to cook today?")

if prompt:
    images = [(f.getvalue(), f.type) for f in uploaded or []]

    with st.chat_message("user"):
        for data, _ in images:
            st.image(data, width=300)
        st.markdown(prompt)

    with st.chat_message("assistant"):
        with st.spinner("The chef is thinking..."):
            try:
                answer = ask_chef(agent, st.session_state.thread_id, prompt, images)
            except Exception as error:  # show API errors in the UI
                answer = f"⚠️ Something went wrong: `{error}`"
        st.markdown(answer)

    st.session_state.history.append(("user", prompt, [d for d, _ in images]))
    st.session_state.history.append(("assistant", answer, []))
    st.session_state.uploader_key += 1  # clear the uploader for the next message
    st.rerun()  # refresh the sidebar memory
