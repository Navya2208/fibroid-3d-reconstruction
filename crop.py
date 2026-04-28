"""
Interactive Ultrasound Cropper
==============================
Draw a crop box on the first image, then applies the SAME crop
to all remaining images automatically.

This works because ultrasound machines always put the scan
in the same position on every image.

Usage:
    python3 crop_ultrasound.py

Controls:
    - Click and drag to draw crop box
    - Press ENTER to confirm and apply to all images
    - Press R to redraw
    - Press Q to quit
"""

import cv2
import numpy as np
from pathlib import Path
import shutil
from tqdm import tqdm

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
INPUT_DIR  = "data/ultrasound"   # your original US images
OUTPUT_DIR = "data/ultrasound/cropped"  # cropped images saved here
# ─────────────────────────────────────────────

# Global variables for mouse callback
drawing    = False
start_x    = start_y = end_x = end_y = 0
crop_box   = None   # (x1, y1, x2, y2)
img_display = None


def mouse_callback(event, x, y, flags, param):
    global drawing, start_x, start_y, end_x, end_y, crop_box, img_display

    if event == cv2.EVENT_LBUTTONDOWN:
        drawing = True
        start_x, start_y = x, y
        end_x,   end_y   = x, y

    elif event == cv2.EVENT_MOUSEMOVE and drawing:
        end_x, end_y = x, y
        # Redraw image with rectangle
        temp = img_display.copy()
        cv2.rectangle(temp, (start_x, start_y), (end_x, end_y), (0, 255, 0), 2)
        # Show crop dimensions
        w = abs(end_x - start_x)
        h = abs(end_y - start_y)
        cv2.putText(temp, f"{w} x {h}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
        cv2.imshow("Crop Tool", temp)

    elif event == cv2.EVENT_LBUTTONUP:
        drawing = False
        end_x, end_y = x, y
        crop_box = (
            min(start_x, end_x),
            min(start_y, end_y),
            max(start_x, end_x),
            max(start_y, end_y)
        )
        # Draw final box
        temp = img_display.copy()
        cv2.rectangle(temp, (crop_box[0], crop_box[1]),
                             (crop_box[2], crop_box[3]), (0, 255, 0), 2)
        w = crop_box[2] - crop_box[0]
        h = crop_box[3] - crop_box[1]
        cv2.putText(temp, f"{w} x {h} — ENTER to confirm, R to redo",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Crop Tool", temp)


def get_image_paths(directory):
    exts = ["*.png", "*.jpg", "*.jpeg", "*.PNG", "*.JPG", "*.JPEG"]
    paths = []
    for ext in exts:
        paths += list(Path(directory).glob(ext))
    return sorted(set(paths))


def interactive_crop(first_image_path):
    """Show first image, let user draw crop box, return (x1,y1,x2,y2)."""
    global img_display, crop_box

    img = cv2.imread(str(first_image_path))
    if img is None:
        raise ValueError(f"Could not load image: {first_image_path}")

    h, w = img.shape[:2]

    # Scale down for display if image is very large
    max_display = 900
    scale = min(max_display / w, max_display / h, 1.0)
    display_w = int(w * scale)
    display_h = int(h * scale)
    img_display = cv2.resize(img, (display_w, display_h))

    print(f"\nImage size: {w} x {h} pixels")
    print(f"Display size: {display_w} x {display_h} (scale: {scale:.2f})")
    print("\n─────────────────────────────────────────")
    print("  INSTRUCTIONS:")
    print("  Click and drag to draw the crop box")
    print("  around the actual ultrasound scan area")
    print("  (exclude machine UI, text, borders)")
    print()
    print("  ENTER = confirm crop")
    print("  R     = redraw")
    print("  Q     = quit")
    print("─────────────────────────────────────────\n")

    cv2.namedWindow("Crop Tool", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("Crop Tool", display_w, display_h)
    cv2.setMouseCallback("Crop Tool", mouse_callback)
    cv2.imshow("Crop Tool", img_display)

    while True:
        key = cv2.waitKey(1) & 0xFF

        if key == 13 or key == ord('\r'):  # ENTER
            if crop_box is None:
                print("  Draw a box first!")
                continue
            x1, y1, x2, y2 = crop_box
            # Scale back to original image coordinates
            x1 = int(x1 / scale)
            y1 = int(y1 / scale)
            x2 = int(x2 / scale)
            y2 = int(y2 / scale)
            # Clamp to image bounds
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)
            print(f"\n  Crop box confirmed: ({x1}, {y1}) → ({x2}, {y2})")
            print(f"  Crop size: {x2-x1} x {y2-y1} pixels")
            cv2.destroyAllWindows()
            return (x1, y1, x2, y2)

        elif key == ord('r') or key == ord('R'):
            crop_box = None
            img_display_reset = cv2.resize(img, (display_w, display_h))
            cv2.imshow("Crop Tool", img_display_reset)
            print("  Cleared — draw again")

        elif key == ord('q') or key == ord('Q'):
            cv2.destroyAllWindows()
            return None


def preview_crop(image_path, box, scale=1.0):
    """Show a preview of the crop on a few sample images."""
    img = cv2.imread(str(image_path))
    x1, y1, x2, y2 = box
    cropped = img[y1:y2, x1:x2]

    h, w = cropped.shape[:2]
    max_display = 600
    s = min(max_display / w, max_display / h, 1.0)
    preview = cv2.resize(cropped, (int(w*s), int(h*s)))

    cv2.imshow("Crop Preview — press any key", preview)
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def apply_crop_to_all(image_paths, box, output_dir):
    """Apply the same crop box to every image and save."""
    x1, y1, x2, y2 = box
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    failed = []
    for path in tqdm(image_paths, desc="Cropping"):
        try:
            img = cv2.imread(str(path))
            if img is None:
                failed.append(path.name)
                continue

            ih, iw = img.shape[:2]

            # Adjust box if this image has different dimensions
            cx1 = min(x1, iw)
            cy1 = min(y1, ih)
            cx2 = min(x2, iw)
            cy2 = min(y2, ih)

            cropped = img[cy1:cy2, cx1:cx2]
            out_path = out / path.name
            cv2.imwrite(str(out_path), cropped)

        except Exception as e:
            print(f"  Failed: {path.name} — {e}")
            failed.append(path.name)

    return failed


def main():
    input_dir = Path(INPUT_DIR)
    if not input_dir.exists():
        print(f"ERROR: Input directory not found: {INPUT_DIR}")
        print(f"Update INPUT_DIR in the CONFIG section of this script.")
        return

    image_paths = get_image_paths(INPUT_DIR)
    if not image_paths:
        print(f"ERROR: No images found in {INPUT_DIR}")
        return

    print(f"Found {len(image_paths)} images in {INPUT_DIR}")
    print(f"Output will be saved to: {OUTPUT_DIR}")

    # Step 1 — Interactive crop on first image
    print(f"\nOpening first image for crop selection...")
    print(f"File: {image_paths[0].name}")

    box = interactive_crop(image_paths[0])
    if box is None:
        print("Cancelled.")
        return

    # Step 2 — Preview on a few random images
    print(f"\nShowing preview on 3 random images to verify crop looks good...")
    samples = [image_paths[0]] + list(
        np.random.choice(image_paths[1:], min(2, len(image_paths)-1), replace=False)
    )
    for sample in samples:
        print(f"  Preview: {sample.name} — press any key to continue")
        preview_crop(sample, box)

    # Step 3 — Confirm
    confirm = input(f"\nApply this crop to all {len(image_paths)} images? (y/n): ")
    if confirm.lower() != 'y':
        print("Cancelled. Re-run to try again.")
        return

    # Step 4 — Apply to all
    print(f"\nCropping all {len(image_paths)} images...")
    failed = apply_crop_to_all(image_paths, box, OUTPUT_DIR)

    # Step 5 — Summary
    success = len(image_paths) - len(failed)
    print(f"\n{'='*50}")
    print(f"DONE!")
    print(f"  Cropped: {success}/{len(image_paths)} images")
    print(f"  Saved to: {OUTPUT_DIR}/")
    if failed:
        print(f"  Failed ({len(failed)}): {failed[:5]}{'...' if len(failed)>5 else ''}")
    print(f"\nNext step:")
    print(f"  Update train_cyclegan.py:")
    print(f"  US_DIR = '{OUTPUT_DIR}'")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()