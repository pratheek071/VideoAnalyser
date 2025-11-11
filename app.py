from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain_community.llms import Together
import streamlit as st
import os

# ✅ Load API Key
TOGETHER_API_KEY = os.getenv("TOGETHER_API_KEY")

# ✅ Use a free serverless-supported model
llm = Together(
    model="mistralai/Mixtral-8x7B-Instruct-v0.1",  # ✅ this is supported
    temperature=0.7,
    max_tokens=512,
    together_api_key=TOGETHER_API_KEY
)

# ✅ Prompt Template
template = """
You are a smart assistant for video file analysis.

Filename: {filename}
Size: {size_mb:.2f} MB
Filetype: {filetype}

Question: {question}
Answer:
"""

prompt = PromptTemplate(
    input_variables=["filename", "size_mb", "filetype", "question"],
    template=template
)

# ✅ LangChain LLMChain
chain = LLMChain(llm=llm, prompt=prompt)

# ✅ Streamlit UI
st.title("🎥 Ask Questions About Your Video File")

uploaded_file = st.file_uploader("Upload a video", type=["mp4", "avi", "mov", "mkv"])
question = st.text_input("Ask a question about this video file")

if st.button("Get Answer"):
    if uploaded_file and question:
        filename = uploaded_file.name
        filetype = filename.split('.')[-1]
        size_mb = len(uploaded_file.read()) / (1024 * 1024)

        with st.spinner("Thinking..."):
            try:
                result = chain.run({
                    "filename": filename,
                    "filetype": filetype,
                    "size_mb": size_mb,
                    "question": question
                })
                st.success("Answer:")
                st.write(result)
            except Exception as e:
                st.error(f"🚨 Error: {e}")
    else:
        st.warning("📌 Please upload a file and type a question.")
