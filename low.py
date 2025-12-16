from PIL import Image
import os

INPUT_IMAGE = "code_artifact.png"

def generate_efficiency_test():
    if not os.path.exists(INPUT_IMAGE):
        print(f"Please run the first script to generate {INPUT_IMAGE} first!")
        return

    # Open original high-res master
    img = Image.open(INPUT_IMAGE).convert("RGB")
    print(f"Original Size: {img.size}")

    # 1. The "Half-Res" (DeepSeek Tiny Mode equivalent)
    # 512x512 pixels.
    # Standard ViT patches (~14x14) would create ~1300 tokens here.
    img_512 = img.resize((512, 512), resample=Image.LANCZOS)
    img_512.save("eff_test_512px.png")
    print("Saved eff_test_512px.png")

    # 2. The "ViT Native" Resolution
    # 384x384 pixels.
    # This is the native resolution for many models (SigLIP, CLIP).
    # Patch count ~750. This is the "Break Even" point with text tokens.
    img_384 = img.resize((384, 384), resample=Image.LANCZOS)
    img_384.save("eff_test_384px.png")
    print("Saved eff_test_384px.png")

    # 3. The "Extreme Compression"
    # 256x256 pixels.
    # Patch count ~330.
    # If I can read this, we are strictly MORE efficient than text.
    img_256 = img.resize((256, 256), resample=Image.LANCZOS)
    img_256.save("eff_test_256px.png")
    print("Saved eff_test_256px.png")

if __name__ == "__main__":
    generate_efficiency_test()
