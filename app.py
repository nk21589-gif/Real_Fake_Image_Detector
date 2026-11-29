import os
import time
import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageDraw
from train import CNN, MODEL_PATH

st.title("Real/AI-Generated Image Detector")


@st.cache_resource
def load_model():
    model = CNN()
    state_dict = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def preprocess_image(img: Image.Image) -> torch.Tensor:
    small = img.convert("RGB").resize((32, 32))
    x = torch.tensor(np.array(small), dtype=torch.float32).permute(2, 0, 1).unsqueeze(0)
    return (x / 255.0 - 0.5) / 0.5


def build_scan_frame(base_rgb: np.ndarray, y_pos: int, band_height: int = 18) -> Image.Image:
    h, w, _ = base_rgb.shape
    frame = base_rgb.astype(np.float32)

    top = max(0, y_pos - band_height)
    bottom = min(h, y_pos)
    for row in range(top, bottom):
        strength = 0.35 * ((row - top + 1) / max(1, bottom - top))
        frame[row, :, 1] = np.clip(frame[row, :, 1] + 90 * strength, 0, 255)
        frame[row, :, 0] = np.clip(frame[row, :, 0] * (1.0 - 0.2 * strength), 0, 255)

    out = Image.fromarray(frame.astype(np.uint8))
    draw = ImageDraw.Draw(out)
    beam_y = min(h - 1, max(0, y_pos))
    draw.line([(0, beam_y), (w, beam_y)], fill=(0, 255, 150), width=3)
    return out


def run_scan_animation(img: Image.Image, placeholder, steps: int = 24, delay: float = 0.035):
    preview = img.convert("RGB").resize((300, 300))
    base_rgb = np.array(preview)
    h = base_rgb.shape[0]

    for step in range(1, steps + 1):
        y_pos = int((step / steps) * (h - 1))
        placeholder.image(
            build_scan_frame(base_rgb, y_pos),
            caption=f"Scanning... {int((step / steps) * 100)}%",
            width=300,
        )
        time.sleep(delay)

    placeholder.image(preview, caption="Scan complete", width=300)


def get_quality_warnings(img: Image.Image) -> list[str]:
    warnings = []
    w, h = img.size
    fmt = (img.format or "").upper()

    if w < 64 or h < 64:
        warnings.append(
            f"Low resolution ({w}x{h} px): fine texture details are limited before resizing to 32x32."
        )
    elif max(w, h) >= 1024:
        warnings.append(
            f"High-resolution image ({w}x{h} px) will be downsampled to 32x32, which may smooth subtle AI artifacts."
        )

    aspect_ratio = max(w / max(1, h), h / max(1, w))
    if aspect_ratio > 3.0:
        warnings.append(
            f"Extreme aspect ratio ({w}x{h}, {aspect_ratio:.1f}:1): squashing to 32x32 can distort shapes."
        )

    if fmt == "JPEG":
        q_tables = getattr(img, "quantization", None) or {}
        if 0 in q_tables and len(q_tables[0]) > 0:
            avg_q = sum(q_tables[0]) / len(q_tables[0])
            if avg_q > 25:
                warnings.append(
                    f"Heavy JPEG compression detected (avg luma quantizer ~{avg_q:.0f}); compression artifacts can skew scores."
                )
        else:
            warnings.append("JPEG format detected: lossy compression may introduce blocking artifacts.")
    elif fmt == "WEBP":
        warnings.append("WEBP format detected: check whether lossy compression altered fine pixel noise.")

    return warnings


def extract_crops(img: Image.Image, crop_frac: float = 0.65) -> dict[str, Image.Image]:
    rgb = img.convert("RGB")
    w, h = rgb.size
    cw = max(16, int(w * crop_frac))
    ch = max(16, int(h * crop_frac))

    cx0 = max(0, (w - cw) // 2)
    cy0 = max(0, (h - ch) // 2)

    return {
        "Full Image": rgb,
        "Center Crop": rgb.crop((cx0, cy0, cx0 + cw, cy0 + ch)),
        "Top-Left": rgb.crop((0, 0, cw, ch)),
        "Top-Right": rgb.crop((w - cw, 0, w, ch)),
        "Bottom-Left": rgb.crop((0, h - ch, cw, h)),
        "Bottom-Right": rgb.crop((w - cw, h - ch, w, h)),
    }


def predict_crops(model: CNN, img: Image.Image, threshold: float) -> list[dict]:
    crops = extract_crops(img)
    results = []
    with torch.no_grad():
        for name, crop_img in crops.items():
            tensor = preprocess_image(crop_img)
            p_real = torch.sigmoid(model(tensor)).item()
            p_fake = 1.0 - p_real
            label = "REAL" if p_real >= threshold else "FAKE"
            results.append(
                {
                    "Region": name,
                    "Prediction": label,
                    "P(REAL)": round(p_real * 100, 1),
                    "P(FAKE)": round(p_fake * 100, 1),
                }
            )
    return results


if not os.path.exists(MODEL_PATH):
    st.error(f"Model not found at '{MODEL_PATH}'. Run `train.py` first.")
    st.stop()

model = load_model()

threshold = st.slider(
    "REAL Classification Threshold",
    min_value=0.10,
    max_value=0.90,
    value=0.50,
    step=0.05,
    help="Images with P(REAL) at or above this value are classified as REAL; otherwise FAKE.",
)

file = st.file_uploader("Upload an image", type=["jpg", "jpeg", "png", "gif", "webp"])

if file is not None:
    raw_image = Image.open(file)
    warnings = get_quality_warnings(raw_image)
    for msg in warnings:
        st.warning(msg)

    image = raw_image.convert("RGB")
    view_slot = st.empty()
    view_slot.image(image.resize((300, 300)), caption="Uploaded image", width=300)

    if st.button("Scan Image", type="primary"):
        progress = st.progress(0, text="Starting scan...")

        progress.progress(25, text="Scanning image regions...")
        run_scan_animation(image, view_slot, steps=24, delay=0.035)

        progress.progress(70, text="Running full-image and patch checks...")
        crop_results = predict_crops(model, image, threshold)
        full_row = crop_results[0]
        p_real = full_row["P(REAL)"] / 100.0
        p_fake = full_row["P(FAKE)"] / 100.0
        is_real = p_real >= threshold

        progress.progress(100, text="Analysis complete")

        if is_real:
            st.success(f"REAL image ({p_real:.1%} P(REAL) >= {threshold:.0%} threshold)")
        else:
            st.error(f"AI-GENERATED (FAKE) image ({p_fake:.1%} P(FAKE) > {(1 - threshold):.0%} fake cutoff)")

        col1, col2 = st.columns(2)
        col1.metric("REAL", f"{p_real:.1%}")
        col2.metric("FAKE", f"{p_fake:.1%}")

        # Multi-crop consistency summary
        primary_label = "REAL" if is_real else "FAKE"
        matching_crops = sum(1 for r in crop_results if r["Prediction"] == primary_label)
        total_crops = len(crop_results)

        st.subheader("Multi-Crop / Patch Consistency")
        st.write(
            f"**{matching_crops}/{total_crops}** regions agree on **{primary_label}** "
            f"(65% patch size evaluated at 32x32)."
        )
        st.dataframe(crop_results, use_container_width=True, hide_index=True)