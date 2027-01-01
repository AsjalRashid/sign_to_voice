from signvoice.llm.prompts.gloss_to_english import get_prompt


class LLMService:
    """Service for converting sign-language glosses into English."""

    def __init__(self, client, prompt_version="1.0"):
        self.client = client
        self.prompt_version = prompt_version


    def translate_gloss(
        self,
        glosses: list[str],
        corrections: str = "",
    ) -> str:
        """Translate recognized glosses and optional corrections into English.

        Args:
            glosses: Recognized dynamic sign glosses.
            corrections: Text spelled using the static MLP.

        Returns:
            Natural English translation.
        """
        if not glosses and not corrections:
            raise ValueError("No glosses or corrections provided.")

        prompt = get_prompt(self.prompt_version)

        user_prompt = prompt.USER_PROMPT.format(
            glosses=" ".join(glosses) if glosses else "(none)",
            corrections=corrections if corrections else "(none)",
        )

        return self.client.generate(
            prompt=user_prompt,
            system_prompt=prompt.SYSTEM_PROMPT,
        )
