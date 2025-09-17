import streamlit as st
from transformers import pipeline

# --- Initialize the model pipeline once ---
@st.cache_resource
def load_pipeline():
    return pipeline("text-generation", model="ibm-granite/granite-3.2-2b-instruct")

pipe = load_pipeline()

# --- Streamlit UI ---
st.set_page_config(page_title="Granite Chatbot", page_icon="🤖")
st.title("💬 Granite 3.2 Chatbot")

# Session state to store chat history
if "messages" not in st.session_state:
    st.session_state.messages = [
        {"role": "system", "content": "You are a helpful AI assistant."}
    ]

# Display chat history
for msg in st.session_state.messages:
    if msg["role"] == "user":
        with st.chat_message("user"):
            st.markdown(msg["content"])
    elif msg["role"] == "assistant":
        with st.chat_message("assistant"):
            st.markdown(msg["content"])

# Chat input
if prompt := st.chat_input("Type your message…"):
    # Add user message
    st.session_state.messages.append({"role": "user", "content": prompt})

    # Show user message immediately
    with st.chat_message("user"):
        st.markdown(prompt)

    # --- Generate a response ---
    # Combine the conversation into one string (simple method)
    conversation_text = "\n".join(
        [f"{m['role'].capitalize()}: {m['content']}" for m in st.session_state.messages]
    )

    # Generate text
    with st.spinner("Thinking…"):
        output = pipe(
            conversation_text,
            max_new_tokens=256,
            do_sample=True,
            temperature=0.7,
            top_p=0.9
        )

    # Hugging Face pipelines return a list of dicts
    response_text = output[0]["generated_text"][len(conversation_text):].strip()

    # Add assistant message to history
    st.session_state.messages.append({"role": "assistant", "content": response_text})

    # Display assistant message
    with st.chat_message("assistant"):
        st.markdown(response_text)
