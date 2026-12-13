from signvoice.llm.prompts.gloss_to_english import get_prompt


class LLMService:
    """Service for converting sign-language glosses into English."""

    def __init__(self, client, prompt_version="1.0"):
        self.client = client
        self.prompt_version = prompt_version

    def translate_gloss(self, glosses: list[str]) -> str:
        """Translate a sequence of glosses into English.

        Args:z
            glosses: Recognized sign-language gloss sequence.

        Returns:
            Grammatically correct English translation.
        """
        if not glosses:
            raise ValueError("Gloss sequence cannot be empty.")

        prompt = get_prompt(self.prompt_version)

        user_prompt = prompt.USER_PROMPT.format(
            glosses=" ".join(glosses)
        )

        return self.client.generate(
            prompt=user_prompt,
            system_prompt=prompt.SYSTEM_PROMPT,
        )