import os
from PIL import Image, ImageDraw, ImageFont

def create_heatmap(img, mask):
    # Ensure images are in same size
    mask = mask.resize(img.size).convert('L')
    
    # Create a red overlay for the landslide areas and blue for non-landslide
    # Following the referral image style: blueish background, reddish mask
    red_overlay = Image.new('RGB', img.size, (255, 0, 0))
    blue_overlay = Image.new('RGB', img.size, (0, 0, 255))
    
    # Create the heatmap
    # Blend image with blue for non-landslide, and with red for landslide
    heatmap = Image.composite(red_overlay, blue_overlay, mask)
    final_heatmap = Image.blend(img, heatmap, 0.4)
    return final_heatmap

def combine_directory(dir_name, samples, output_name, title):
    # Constants for layout
    IMG_SIZE = 256
    MARGIN = 5
    LABEL_WIDTH = 150
    BOTTOM_MARGIN = 60
    
    cols = len(samples)
    labels = ["RGB", "Ground Truth", "Prediction", "Heatmap"]
    rows = len(labels)
    
    # Calculate canvas size
    canvas_width = LABEL_WIDTH + cols * (IMG_SIZE + MARGIN)
    canvas_height = rows * (IMG_SIZE + MARGIN) + BOTTOM_MARGIN
    
    canvas = Image.new('RGB', (canvas_width, canvas_height), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    
    # Load a font
    font = None
    title_font = None
    font_paths = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/Library/Fonts/Arial.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        "Arial.ttf"
    ]
    for path in font_paths:
        try:
            font = ImageFont.truetype(path, 24)
            title_font = ImageFont.truetype(path, 32)
            break
        except:
            continue
            
    if font is None:
        font = ImageFont.load_default()
        title_font = ImageFont.load_default()

    for r, label in enumerate(labels):
        # Create a small image for the label, rotate it, and paste
        label_img = Image.new('RGB', (IMG_SIZE, LABEL_WIDTH), (255, 255, 255))
        ldraw = ImageDraw.Draw(label_img)
        ldraw.text((IMG_SIZE//2, LABEL_WIDTH//2), label, fill=(0,0,0), font=font, anchor="mm")
        label_img = label_img.rotate(90, expand=True)
        canvas.paste(label_img, (0, r * (IMG_SIZE + MARGIN)))

    for c, sample in enumerate(samples):
        img_path = os.path.join(dir_name, f"{sample}_image.png")
        gt_path = os.path.join(dir_name, f"{sample}_mask_gt.png")
        pred_path = os.path.join(dir_name, f"{sample}_mask_pred.png")
        
        try:
            img = Image.open(img_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            gt = Image.open(gt_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            pred = Image.open(pred_path).convert('RGB').resize((IMG_SIZE, IMG_SIZE))
            heatmap = create_heatmap(img, Image.open(pred_path))
            
            x = LABEL_WIDTH + c * (IMG_SIZE + MARGIN)
            canvas.paste(img, (x, 0 * (IMG_SIZE + MARGIN)))
            canvas.paste(gt, (x, 1 * (IMG_SIZE + MARGIN)))
            canvas.paste(pred, (x, 2 * (IMG_SIZE + MARGIN)))
            canvas.paste(heatmap, (x, 3 * (IMG_SIZE + MARGIN)))
        except Exception as e:
            print(f"Error processing {sample} in {dir_name}: {e}")
        
    # Draw title at the bottom
    draw.text((canvas_width // 2, canvas_height - 30), title, fill=(0,0,0), font=title_font, anchor="mm")
    
    canvas.save(output_name)
    print(f"Saved {output_name}")

def main():
    dirs = {
        "bijie_landslide": "Bijie Landslide Dataset",
        "bijie_non_landslide": "Bijie Non-Landslide Dataset",
        "landslide4sense": "LandSlide4Sense Dataset"
    }
    
    for dir_name, title in dirs.items():
        sample_list_path = os.path.join(dir_name, "samples_list.txt")
        samples = []
        if os.path.exists(sample_list_path):
            with open(sample_list_path, 'r') as f:
                for line in f:
                    line = line.strip()
                    if line and not line.startswith('#'):
                        samples.append(line)
        
        if samples:
            output_name = f"combined_{dir_name}.png"
            tag = "(a)" if dir_name == "bijie_landslide" else "(b)" if dir_name == "bijie_non_landslide" else "(c)"
            combine_directory(dir_name, samples, output_name, f"{tag} {title}")

if __name__ == "__main__":
    main()
