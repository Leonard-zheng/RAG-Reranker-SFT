from src.client.llm_client import llm_client,llm_client2
from src.config.settings import settings
import time
import random

def chat(prompt, max_retry=3, debug=False,client=llm_client,temperature=0.85, top_p=0.95):
    def do_chat(prompt):
        completion = client.chat.completions.create(
            model=settings.gemini_model_name,
            messages=[
                {"role": "user", "content": prompt}
            ],
            top_p=top_p,
            temperature=temperature
        )
        return completion.choices[0].message.content

    while max_retry > 0:
        try:
            return do_chat(prompt)
        except Exception as e:
            max_retry -= 1
            sleep_seconds = 10
            if debug:
                print(f"{str(e)}, remain retry:{max_retry},sleeping {sleep_seconds} s ")
            time.sleep(sleep_seconds)
    return None