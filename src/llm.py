import logging
from typing import List, Dict

# pyrefly: ignore [missing-import]
from langchain_groq import ChatGroq
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage

logger = logging.getLogger(__name__)

SYSTEM_INSTRUCTION = (
    "You are PyDoc AI, a helpful assistant that answers questions about "
    "the official Python documentation. Be concise and accurate."
)


class GroqLLM:
    """Wrapper around the Groq-hosted LLM with timeout and conversation support."""

    def __init__(
        self,
        api_key: str,
        model_name: str,
        temperature: float = 0.0,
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
        chat_history: List[Dict[str, str]] | None = None,
    ) -> str:
        """Send *prompt* (with optional prior turns) to Groq and return the answer.

        Parameters
        ----------
        prompt:
            The fully-formatted RAG prompt containing context + question.
        chat_history:
            A list of ``{"role": "user"|"assistant", "content": "..."}`` dicts
            representing the prior conversation turns.
        """
        messages = [
            SystemMessage(content=SYSTEM_INSTRUCTION),
            HumanMessage(content=prompt),
        ]

        logger.info(
            "Sending request to Groq — model=%s, message_count=%d, prompt_length=%d chars",
            self.model_name,
            len(messages),
            len(prompt),
        )

        try:
            response = self.client.invoke(messages)
            content = response.content or ""
            logger.info(
                "Groq response received — length=%d chars",
                len(content),
            )
            return content.strip()
        except Exception as exc:
            logger.error("Groq API call failed: %s", exc, exc_info=True)
            raise RuntimeError(f"Groq API call failed: {exc}") from exc
