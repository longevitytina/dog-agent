from smolagents import AgentImage, CodeAgent,DuckDuckGoSearchTool, HfApiModel,load_tool,tool
from io import BytesIO
from PIL import Image
import datetime
import requests
import pytz
import yaml
from tools.final_answer import FinalAnswerTool
from Gradio_UI import GradioUI

@tool
def random_dog_image(breed: str) -> AgentImage:  # <- use AgentImage, not `image`
    """A tool that returns a random image of a dog from the Dog API.
    Args:
        breed: A string of specific dog breed, e.g. 'retriever/golden'.
    """
    # Call Dog API
    resp = requests.get(f"https://dog.ceo/api/breed/{breed}/images/random", timeout=10)
    resp.raise_for_status()
    data = resp.json()

    if data.get("status") != "success":
        raise ValueError(f"Dog API error: {data}")

    image_url = data["message"]

    # Download the image
    img_resp = requests.get(image_url, timeout=10)
    img_resp.raise_for_status()

    pil_img = Image.open(BytesIO(img_resp.content)).convert("RGB")

    # Wrap it in AgentImage so smolagents knows it's an image
    return AgentImage(pil_img)


@tool
def get_current_time_in_timezone(timezone: str) -> str:
    """A tool that fetches the current local time in a specified timezone.
    Args:
        timezone: A string representing a valid timezone (e.g., 'America/New_York').
    """
    try:
        # Create timezone object
        tz = pytz.timezone(timezone)
        # Get current time in that timezone
        local_time = datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
        return f"{timezone},{local_time}"
    except Exception as e:
        return f"Error fetching time for timezone '{timezone}': {str(e)}"


final_answer = FinalAnswerTool()

# If the agent does not answer, the model is overloaded, please use another model or the following Hugging Face Endpoint that also contains qwen2.5 coder:
# model_id='https://pflgm2locj2t89co.us-east-1.aws.endpoints.huggingface.cloud'

model = HfApiModel(
max_tokens=2096,
temperature=0.5,
model_id='Qwen/Qwen2.5-Coder-32B-Instruct',# it is possible that this model may be overloaded
custom_role_conversions=None,
)




with open("prompts.yaml", 'r') as stream:
    prompt_templates = yaml.safe_load(stream)

agent = CodeAgent(
    model=model,
    tools=[get_current_time_in_timezone, random_dog_image, final_answer], ## add your tools here (don't remove final answer)
    max_steps=6,
    verbosity_level=1,
    grammar=None,
    planning_interval=None,
    name=None,
    description=None,
    prompt_templates=prompt_templates
)


GradioUI(agent).launch()
