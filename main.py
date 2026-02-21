import constants
from pathlib import Path
from google import genai
from google.genai import types
from prompts import (
    SPORT_DESCRIPTION_USER_PROMPT,
    IMAGE_GENERATION_USER_PROMPT,
    WINNING_PROMPT,
    LOSING_PROMPT,
)


def generate_sportsman_win_loss_images(output_dir="generated_imgs", pair_index=1):
    client = genai.Client(api_key=constants.GEMINI_API_KEY)

    # Generate a comprehensive description of the scene
    identity_response = client.models.generate_content(
        model=constants.DESCIPTION_MODEL_NAME,
        contents=SPORT_DESCRIPTION_USER_PROMPT,
        config=types.GenerateContentConfig(
            response_modalities=["TEXT"],
            temperature=2,
        ),
    )
    identity_line = (identity_response.text or "").strip()

    print(f"{pair_index}. {identity_line}\n---\n\n")
    if not identity_line:
        raise RuntimeError("Failed to generate athlete identity.")

    base_image_prompt = IMAGE_GENERATION_USER_PROMPT.format(
        identity=identity_line
    )
    prompts = [
        base_image_prompt + LOSING_PROMPT,
        base_image_prompt + WINNING_PROMPT,
    ]

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    saved_paths: list[str] = []

    # Separately generating images for the same scene for win and lose cases
    for image_index, prompt in enumerate(prompts, start=1):
        response = client.models.generate_content(
            model=constants.IMAGE_MODEL_NAME,
            contents=prompt,
            config=types.GenerateContentConfig(
                response_modalities=["IMAGE"],
                temperature=1.5,
                image_config=types.ImageConfig(
                    aspect_ratio="3:4",
                ),
            ),
        )

        image_bytes = None
        for candidate in response.candidates or []:
            for part in candidate.content.parts or []:
                if part.inline_data and part.inline_data.data:
                    image_bytes = part.inline_data.data
                    break
            if image_bytes:
                break

        if not image_bytes:
            raise RuntimeError(f"Image {image_index} was not generated.")

        path = out / f"sportsman_pair_{pair_index}_{image_index}.png"
        path.write_bytes(image_bytes)
        saved_paths.append(str(path))

    return saved_paths


def generate_k_pairs(k=10, output_dir="generated_imgs"):
    all_pairs: list[list[str]] = []
    for pair_index in range(1, k+1):
        all_pairs.append(
            generate_sportsman_win_loss_images(
                output_dir=output_dir, pair_index=pair_index
            )
        )
    return all_pairs


if __name__ == "__main__":
    generate_k_pairs(k=10)
