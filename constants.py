import os 
from dotenv import load_dotenv
load_dotenv()

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
DESCIPTION_MODEL_NAME = "gemini-2.5-flash"

IMAGE_MODEL_NAME = "gemini-2.5-flash-image"