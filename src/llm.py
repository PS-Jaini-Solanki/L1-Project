import logging
from langchain.chat_models import Groq
from langchain_core.messages import HumanMessage, SystemMessage
from typing import List

logger = logging.getLogger(__name__)


class GroqLLM:
    def __init__(self, api_key: str, model_name: str, temperature: float = 0.0):
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.client = self._build_client()

    def _build_client(self) -> Groq:
        logger.info("Initializing Groq LLM with model %s", self.model_name)
        return Groq(model=self.model_name, temperature=self.temperature, api_key=self.api_key)

    def generate(self, prompt: str) -> str:
        messages = [
            SystemMessage(content="You are a helpful assistant for Python documentation."),
            HumanMessage(content=prompt),
        ]
        response = self.client(messages)
        return response.content
