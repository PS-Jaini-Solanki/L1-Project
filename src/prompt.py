from langchain_core.prompts import PromptTemplate

RAG_PROMPT_TEMPLATE = """<context>
{context}
</context>

Question: {question}

Answer the question using the provided context from the Python documentation above. Be accurate and cite specific details. If the context doesn't fully answer the question, say what you can and note the gap."""


SOCIAL_PROMPT_TEMPLATE = """{question}

Respond naturally and conversationally. You are PyDoc AI, a Python documentation assistant."""


def get_rag_template() -> PromptTemplate:
    return PromptTemplate(
        template=RAG_PROMPT_TEMPLATE,
        input_variables=["context", "question"],
    )


def get_social_template() -> PromptTemplate:
    return PromptTemplate(
        template=SOCIAL_PROMPT_TEMPLATE,
        input_variables=["question"],
    )
