from PIL import Image, ImageStat
import numpy as np

img = Image.open('main_example.png').convert('RGB')
data = np.array(img)

# Calculate mean lightness per row
means = np.mean(data, axis=(1, 2))

# Find rows where mean is less than 220 (images are much darker than text)
image_rows = np.where(means < 220)[0]
if len(image_rows) > 0:
    # We want the longest contiguous block of such rows
    diffs = np.diff(image_rows)
    split_indices = np.where(diffs > 10)[0] + 1
    blocks = np.split(image_rows, split_indices)
    
    longest_block = max(blocks, key=len)
    
    top = longest_block[0]
    bottom = longest_block[-1]
    
    print(f"Longest block: {top} to {bottom}")
    
    # We also want the caption, which is below the grid. Let's add 150 pixels but ensure we don't go past the "Abstract" heading.
    # Abstract heading will be darker than regular text, maybe we just add a fixed 130 pixels for the caption.
    crop_bottom = min(img.height, bottom + 130)
    
    cropped = img.crop((0, max(0, top-20), img.width, crop_bottom))
    cropped.save('main_example_crop.png')
    print(f"Cropped from {max(0, top-20)} to {crop_bottom}")
else:
    print("Could not find image rows")
