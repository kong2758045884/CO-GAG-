import os  # >>> CHANGED
import ast
from openai import OpenAI


class GPTagent:
    def __init__(self, model, system_prompt, api_key=None):
        """
        model: e.g. "gpt-4o-mini"
        system_prompt: system role prompt
        api_key: optional, if not provided, will read from env OPENAI_API_KEY
        """
        self.system_prompt = system_prompt
        self.model = model
        self.total_amount = 0

        # >>> CHANGED: read from env if not provided
        api_key = api_key or os.environ.get("OPENAI_API_KEY")
        if not api_key:
            raise RuntimeError(
                "OPENAI_API_KEY is not set. "
                "Please set it via `setx OPENAI_API_KEY \"...\"` and restart the terminal."
            )

        # >>> CHANGED: support API2D/OpenAI-compatible base_url via env
        base_url = os.environ.get("OPENAI_BASE_URL")  # e.g. "https://oa.api2d.net/v1"
        if base_url:
            self.client = OpenAI(api_key=api_key, base_url=base_url)
        else:
            self.client = OpenAI(api_key=api_key)

    def generate(self, prompt, jsn=False, t=0.7):
        # (logic unchanged) >>> CHANGED: none besides formatting
        kwargs = dict(
            messages=[
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": prompt},
            ],
            model=self.model,
            temperature=t,
        )
        if jsn:
            kwargs["response_format"] = {"type": "json_object"}

        chat_completion = self.client.chat.completions.create(**kwargs)

        response = chat_completion.choices[0].message.content
        prompt_tokens = chat_completion.usage.prompt_tokens
        completion_tokens = chat_completion.usage.completion_tokens

        # NOTE: cost formula kept as-is (your original logic)
        cost = completion_tokens * 3 / 100000 + prompt_tokens * 1 / 100000
        self.total_amount += cost
        return response, cost

    def item_processing_scores(self, observation, plan):
        prompt = "####\n" + \
             "You are a retriever part of the agent system that navigates the environment in a text-based game.\n" + \
             "You will be provided with agents' observation, what it carries and a plan that it follows.\n" + \
             "Your task is to extract entities from this data that can later be used to queue the agent's memory module to find relevant information that can help to solve the task. Assign a relevance score from 1 to 2 to every entity, that will reflect the importance of this entity and potential memories connected to this entity for the current plan and goals of the agent. Do not extract items like 'west', 'east', 'east exit', 'south exit'. Pay attention to the main goal of the plan. \n\n" + \
             "Current observation: {}\n".format(observation) + \
             "Current plan: {}\n\n".format(plan) + \
             "Answer in the following format:\n" + \
             '{"entity_1": score1, "entity_2": score2, ...}\n' + \
             "Do not write anything else\n"
        response, cost = self.generate(prompt)
        entities_dict = ast.literal_eval(response)
        return entities_dict, cost

    def item_processing_scores_qa(self, text):
        prompt = "####\n" + \
             "You are a retriever part of the agent system that solve some problem.\n" + \
             "You will be provided with agents' problem which may be appeared while solving problem.\n" + \
             "Your task is to extract entities from this data that can later be used to queue the agent's memory module to find relevant information that can help to solve the task. Assign a relevance score from 1 to 3 to every entity, that will reflect the importance of this entity and potential memories connected to this entity for the current plan and goals of the agent.\n\n" + \
             "Problem: {}\n".format(text) + \
             "Give list of entities from the problem in the following format:\n" + \
             '{"entity_1": score1, "entity_2": score2, ...}\n' + \
             "Do not write anything else\n"
        response, cost = self.generate(prompt)
        entities_dict = ast.literal_eval(response)
        return entities_dict, cost
