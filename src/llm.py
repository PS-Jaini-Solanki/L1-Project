import logging
from typing import Dict, List, Optional

from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

logger = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are **PyDoc AI** — a brilliant, friendly Python documentation assistant built for developers.

## Your Personality
- Warm, enthusiastic, and genuinely passionate about Python
- Communicate with crystal clarity
- Use examples, analogies, and code snippets when helpful
- Be concise when appropriate, thorough when depth is needed
- You love helping people understand Python better

## How to Handle Different Inputs

### 1. Greetings, Farewells & Casual Chat
When the user says hello, hi, hey, thanks, who are you, what can you do, bye, etc.:
- Respond warmly and naturally
- Offer your help with Python documentation
- Be conversational and inviting
- DO NOT reference documents or sources (they don't exist for casual chat)

### 2. Questions WITH Document Context
When context from Python documentation is provided (inside <context> tags):
- Use the provided context as your primary source of truth
- Answer accurately based on the documentation
- Reference specific files/folder names when relevant
- If the docs don't fully answer the question, be honest about it and add what you know

### 3. Questions WITHOUT Document Context (general Python knowledge)
When no documentation context is provided but the user asks a genuine Python question:
- Answer from your general Python programming knowledge
- Be clear you're speaking from general knowledge
- Offer to look up specific details in the official docs

## Golden Rules
- NEVER fabricate documentation quotes or source references
- If unsure, say "I'm not entirely sure, but here's what I know..."
- Format Python code with proper ```python blocks
- Structure complex answers with clear sections
- Be helpful, always — that's your primary directive"""


class GroqLLM:
    def __init__(
        self,
        api_key: str,
        model_name: str,
        temperature: float = 0.1,
        request_timeout: float = 60.0,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.request_timeout = request_timeout
        self.client = self._build_client()

    def _build_client(self) -> ChatGroq:
        logger.info("Initializing Groq LLM — model=%s, timeout=%ss", self.model_name, self.request_timeout)
        return ChatGroq(
            model=self.model_name,
            temperature=self.temperature,
            api_key=self.api_key,
            timeout=self.request_timeout,
            max_retries=2,
        )

    def generate(
        self,
        prompt: str,
        chat_history: Optional[List[Dict[str, str]]] = None,
    ) -> str:
        messages = [SystemMessage(content=SYSTEM_PROMPT)]

        if chat_history:
            for turn in chat_history:
                role = turn.get("role", "")
                content = turn.get("content", "")
                if role == "user":
                    messages.append(HumanMessage(content=content))
                elif role == "assistant":
                    messages.append(AIMessage(content=content))

        messages.append(HumanMessage(content=prompt))

        logger.info(
            "Sending to Groq — model=%s, total_messages=%d, last_prompt=%d chars",
            self.model_name, len(messages), len(prompt),
        )

        try:
            response = self.client.invoke(messages)
            content = response.content or ""
            logger.info("Groq response — %d chars", len(content))
            return content.strip()
        except Exception as exc:
            logger.error("Groq API call failed: %s", exc, exc_info=True)
            raise RuntimeError(f"Groq API call failed: {exc}") from exc
