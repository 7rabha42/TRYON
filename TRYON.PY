
import os
import shutil
import httpx
from gradio_client import Client, handle_file

token = os.environ.get("HF_TOKEN")

if not token:
    raise RuntimeError("HF_TOKEN is missing.")

client = Client(
    "fashn-ai/fashn-vton-1.5",
    token=token,
    httpx_kwargs={
        "timeout": httpx.Timeout(180.0, connect=30.0)
    }
)

print("Connected to FASHN.")
print("Uploading images and submitting try-on...")

try:
    result = client.predict(
        person_image=handle_file(person_image_path),
        garment_image=handle_file(garment_image_path),
        category="tops",
        garment_photo_type="flat-lay",
        num_timesteps=30,
        guidance_scale=1.5,
        seed=42,
        segmentation_free=True,
        api_name="/try_on"
    )

    print("Generation completed!")
    print("Result:", result)

    if isinstance(result, dict) and result.get("path"):
        shutil.copyfile(result["path"], "tryon_result.png")
        print("Saved: tryon_result.png")
    else:
        print("Check the returned result for the image location.")

except Exception as error:
    print("Try-on failed:", type(error).__name__)
    print(str(error)[:1000])
